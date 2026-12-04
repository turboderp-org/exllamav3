from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F
from .module import Module
from .rmsnorm import RMSNorm
from ..model.config import Config
from ..ext import exllamav3_ext as ext
from ..util.backend import HC_FOLD, HC_FOLD_MAX_R, ROCM
from ..util.tensor import g_tensor_cache
from ..util.device_copy import to_device
from .attention_fn.smem import NoFittingConfig
import os
import math
import warnings

# Prefill-sized GatedResidual mixes run the tiled deterministic kernel (rank-consistent under
# TP, see hc_mix_tiled.cu); 0 falls back to the cuBLAS GEMM path
_gr_mix_tiled_enable = os.environ.get("EXL3_GR_MIX_TILED", "1") != "0"

# Non-TP prefill-sized GatedResidual mixes run the fp16 Tensor-Core Triton fast path
# (gated_residual_triton.py) and fold the previous site's apply_ into the next mix;
# 0 forces the deterministic int8 gr_mix_tiled path even on single GPU
_gr_mix_fast_enable = os.environ.get("EXL3_GR_MIX_FAST", "1") != "0"
# EXL3_TP_GR_MIX_FAST=1: the EXL3_GR_MIX_FAST fast paths on tensor-parallel ranks as well — fp16
# Tensor-Core Triton kernels in prefill and folding hc_apply into the next site's gr_mix in decode
# (R <= DECODE_FOLD_MAX_R). The ranks replicate the gated residual, and on identical GPUs the same
# kernels give the same bits on every rank
_gr_mix_fast_tp = os.environ.get("EXL3_TP_GR_MIX_FAST", "0") == "1"

# Row slab size for bounding GatedResidual tiled/cuBLAS prefill scratch on long chunks; 0 disables
_gr_sub_chunk = int(os.environ.get("EXL3_PREFILL_SUB_CHUNK", "4096"))

# Decode row counts: launch-count folds for the mHC sites (hc_mix_fused, hc_fuse.cuh). apply_ defers its
# residual update into the next site's mix, and the RMSNorm a block runs after a mix executes inside its
# finalize. Bit-identical to the unfused launches; EXL3_HC_FOLD selects (per-backend default in util/backend.py)
_hc_fold = HC_FOLD
_HC_FOLD_MAX_R = HC_FOLD_MAX_R


_hc_mismatch_warned = False


def _warn_hc_pending_mismatch(pend, streams: torch.Tensor):
    global _hc_mismatch_warned
    if (
        not _hc_mismatch_warned
        and pend[0].device == streams.device
        and pend[0].shape == streams.shape
        and pend[0].data_ptr() != streams.data_ptr()
    ):
        _hc_mismatch_warned = True
        warnings.warn(
            "Deferred hyperconnection residual update (params['hc_pending']) did not match the "
            "incoming stream tensor's storage and was flushed into the replaced buffer; its "
            "sublayer contribution will be lost on the new tensor. Call hc_flush(params) before "
            "replacing or inspecting streams outside a Module.forward override.",
            RuntimeWarning,
            stacklevel = 3,
        )


def hc_flush(params: dict):
    """Run a deferred HyperConnection/GatedResidual apply_ (held in params["hc_pending"]) before
    anything other than the next site's mix reads its streams"""
    p = params.pop("hc_pending", None)
    if p is not None:
        x, y, post, comb = p
        b, s, H, D = x.shape
        R = b * s
        ext.hc_apply(
            x.view(R, H, D), y.view(R, D), post.view(R, H),
            comb.view(R, H, H) if comb is not None else None, None, None
        )

# mHC (manifold-constrained hyper-connections, DeepSeek-V4): the residual is carried as
# hc_mult parallel fp32 streams shaped (bsz, seq, hc_mult, hidden). ExpandStreams broadcasts
# the embedding into the streams, each sublayer site mixes them through a HyperConnection
# (sigmoid pre/post weights + Sinkhorn-normalized combine matrix), and HyperHead collapses
# them before the final norm. TransformerBlock consumes HyperConnection via optional
# attn_hc/mlp_hc parameters.


class ExpandStreams(Module):
    """Broadcast the embedding into hc_mult parallel residual streams, fp32."""

    def __init__(self, config: Config, key: str, hc_mult: int):
        super().__init__(config = config, key = key, qmap = None)
        self.hc_mult = hc_mult

    @override
    def optimizer_targets(self):
        return []

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        return x.float().unsqueeze(2).expand(-1, -1, self.hc_mult, -1).contiguous()

    def tp_export(self, plan, producer):
        # Stateless stream broadcast; the residual (and its stream stack) is replicated
        return {
            "cls": ExpandStreams,
            "kwargs": {
                "key": self.key,
                "hc_mult": self.hc_mult,
            },
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        module = ExpandStreams(config = None, **exported["kwargs"])
        module.device = local_context["device"]
        return module


class HyperConnection(Module):
    """mHC mixer for one sublayer site. Owns raw fp32 tensors {key}_fn ((2 + H) * H rows,
    H * hidden cols), {key}_base, {key}_scale. Not a standalone graph module: TransformerBlock
    calls mix() around its attn/mlp sites."""

    def __init__(
        self,
        config: Config | None,
        key: str,                    # e.g. "layers.{idx}.hc_attn"; tensors at "{key}_fn" etc.
        hc_mult: int,
        hidden_size: int,
        sinkhorn_iters: int,
        hc_eps: float,
        rms_norm_eps: float,
        carry_pre: bool = False,
        comb: bool = True,
        post_scale: float = 2.0,
        post_eps: float = 0.0,
        key_fn_suffix: str = "_fn",
        key_base_suffix: str = "_base",
        key_scale_suffix: str | None = "_scale",
        transpose_comb: bool = True,
        pre_scale: float = 1.0,
    ):
        super().__init__(config = config, key = key, qmap = None)
        self.hc_mult = hc_mult
        # comb False (Hy4 identity hyper-connections): no stream mixing matrix, the site only adds its
        # output to every stream (x <- x + post (x) y) and {key}_fn holds the 2H pre/post rows.
        # post = post_scale * sigmoid(.) + post_eps
        self.comb = comb
        self.post_scale = post_scale
        self.post_eps = post_eps
        self.key_fn_suffix = key_fn_suffix
        self.key_base_suffix = key_base_suffix
        self.key_scale_suffix = key_scale_suffix
        self.transpose_comb = transpose_comb
        self.pre_scale = pre_scale
        assert comb or not carry_pre
        # V4.1: a site collapses its streams with the PREVIOUS site's pre weights (the first site
        # takes stream 0) and publishes its own through params["hc_pre"] for the next one
        self.carry_pre = carry_pre
        self.hidden_size = hidden_size
        self.sinkhorn_iters = sinkhorn_iters
        self.hc_eps = hc_eps
        self.rms_eps = rms_norm_eps
        self.norm = RMSNorm(config, f"{key}.norm", rms_norm_eps, unweighted = True,
                            out_dtype = torch.float)
        self.register_submodule(self.norm)
        self.fn = None
        self.fn_h = None
        self.base = None
        self.scale = None
        self.ws_cache = None

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        self.fn = stc.get_tensor(f"{self.key}{self.key_fn_suffix}", device, no_defer = True, arena = False).float().contiguous()
        self.base = stc.get_tensor(f"{self.key}{self.key_base_suffix}", device, no_defer = True, arena = False).float().contiguous()
        if self.key_scale_suffix is not None:
            self.scale = stc.get_tensor(f"{self.key}{self.key_scale_suffix}", device, no_defer = True, arena = False).float().contiguous()
        else:
            self.scale = torch.ones((3 if self.comb else 2,), dtype = torch.float, device = device)

    @override
    def unload(self):
        super().unload()
        self.fn = self.fn_h = self.base = self.scale = None
        self.ws_cache = None

    @override
    def get_tensors(self):
        t = {
            f"{self.key}{self.key_fn_suffix}": self.fn.contiguous(),
            f"{self.key}{self.key_base_suffix}": self.base.contiguous(),
        }
        if self.key_scale_suffix is not None:
            t[f"{self.key}{self.key_scale_suffix}"] = self.scale.contiguous()
        return t

    @override
    def weights_numel(self):
        h = self.hc_mult
        n_scale = (2 if not self.comb else 3) if self.key_scale_suffix is not None else 0
        if not self.comb:
            return 2 * h * (h * self.hidden_size + 1) + n_scale
        return (2 * h + h * h) * (h * self.hidden_size + 1) + n_scale

    @override
    def optimizer_targets(self):
        return []

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        raise RuntimeError("HyperConnection is not a standalone module; use mix()")

    def _mix_identity(self, streams: torch.Tensor):
        """Comb-less mix: (post (b, s, H), None, collapsed (b, s, D) fp32)"""
        hc = self.hc_mult
        b, s, H, D = streams.shape
        if hc in (2, 4) and streams.dtype == torch.float and D % 4 == 0 and streams.is_contiguous() \
                and self.post_scale == 2.0 and self.pre_scale == 1.0:
            # Fused pair of launches, as the comb form in _mix_unfused (same workspace policy)
            R = b * s
            dev = streams.device
            # Decode row counts reuse the views of the shared static workspaces from the last call
            ws_key = (R, D) if R <= g_tensor_cache.SCRATCH_STATIC_ROWS else None
            if ws_key is not None and self.ws_cache is not None and self.ws_cache[0] == ws_key:
                partials, post, collapsed = self.ws_cache[1]
            else:
                chunks = ext.hc_mix_num_chunks(R, H * D)
                def ws(numel, dtype, tag):
                    return g_tensor_cache.get_scratch(dev, numel, dtype, tag, R)
                partials = ws(R * chunks * (2 * H + 1), torch.float, "hc_mix_partials").view(R, chunks, 2 * H + 1)
                post = ws(R * H, torch.float, "hc_post").view(R, H)
                collapsed = ws(R * D, torch.float, "hc_coll").view(R, D)
                self.ws_cache = (ws_key, (partials, post, collapsed)) if ws_key is not None else None
            if R <= 32:
                if self.fn_h is None:
                    self.fn_h = self.fn.half()
                fn = self.fn_h
            else:
                fn = self.fn
            ext.hc_mix_nocomb(streams.view(R, H, D), fn, self.base, self.scale, self.rms_eps, self.hc_eps,
                              self.post_eps, partials, post, collapsed)
            return post.view(b, s, H), None, collapsed.view(b, s, D)
        flat = streams.flatten(2)
        inv = torch.rsqrt(flat.square().mean(dim = -1, keepdim = True) + self.rms_eps)
        mix = F.linear(flat, self.fn) * inv
        pre = torch.sigmoid(mix[..., :hc] * self.scale[0] + self.base[:hc]) + self.hc_eps
        post = self.post_scale * torch.sigmoid(mix[..., hc:] * self.scale[1] + self.base[hc:]) + self.post_eps
        collapsed = torch.matmul(pre.unsqueeze(-2), streams).squeeze(-2)
        if self.pre_scale != 1.0:
            collapsed = collapsed * self.pre_scale
        return post, None, collapsed

    def mix(self, streams: torch.Tensor, params: dict):
        """streams (b, s, H, D) fp32 -> (post (b,s,H), comb (b,s,H,H), collapsed (b,s,D)).
        Fused ext path (2 kernel launches, see benchmarks/hc_mix/) returns collapsed as HALF
        (both block consumers cast it immediately); the torch fallback keeps fp32."""
        post, comb, y, _ = self.mix_norm(streams, params, None)
        return post, comb, y

    def _fold_norm_ok(self, norm, D: int) -> bool:
        from .rmsnorm import RMSNorm
        return isinstance(norm, RMSNorm) and not norm.span_heads and norm.groups == 1 and D // 4 <= 1024 \
            and (norm.weight is None or (norm.weight.dtype in (torch.half, torch.bfloat16) and norm.weight.numel() == D))

    def mix_norm(self, streams: torch.Tensor, params: dict, norm):
        """mix() followed by norm (the block's RMSNorm on the collapsed output, half out), returning (post,
        comb, y, normed): y is the normed output when the norm could be folded into the mix (normed True),
        otherwise the collapsed output for the caller to normalize. A deferred apply_ on these streams is
        consumed here; any other pending apply is flushed first"""
        hc = self.hc_mult
        b, s, H, D = streams.shape
        if not self.comb:
            hc_flush(params)
            post, comb, y = self._mix_identity(streams)
            return post, comb, y, False
        pend = params.get("hc_pending")
        if pend is not None and pend[0] is not streams:
            _warn_hc_pending_mismatch(pend, streams)
            hc_flush(params)
            pend = None
        if _hc_fold and hc in (2, 4) and b * s <= _HC_FOLD_MAX_R and streams.dtype == torch.float and D % 4 == 0 \
                and streams.is_contiguous() and not self.carry_pre and self.pre_scale == 1.0:
            fold_norm = norm is not None and self._fold_norm_ok(norm, D)
            if pend is not None or fold_norm:
                params.pop("hc_pending", None)
                R = b * s
                chunks = ext.hc_mix_num_chunks(R, H * D)
                M1 = 2 * H + H * H + 1
                dev = streams.device
                partials = g_tensor_cache.get_scratch(dev, R * chunks * M1, torch.float, "hc_mix_partials", R, _HC_FOLD_MAX_R).view(R, chunks, M1)
                post = g_tensor_cache.get_scratch(dev, R * H, torch.float, "hc_post", R, _HC_FOLD_MAX_R).view(R, H)
                comb = g_tensor_cache.get_scratch(dev, R * H * H, torch.float, "hc_comb", R, _HC_FOLD_MAX_R).view(R, H, H)
                collapsed = g_tensor_cache.get_scratch(dev, R * D, torch.half, "hc_coll", R, _HC_FOLD_MAX_R).view(R, D)
                normed = g_tensor_cache.get_scratch(dev, R * D, torch.half, "hc_normed", R, _HC_FOLD_MAX_R).view(R, D) if fold_norm else None
                if self.fn_h is None:
                    self.fn_h = self.fn.half()
                py, ppost, pcomb = (pend[1].view(R, D), pend[2].view(R, H), pend[3].view(R, H, H)) if pend else (None, None, None)
                ext.hc_mix_fused(
                    streams.view(R, H, D), py, ppost, pcomb, self.fn_h, self.base, self.scale,
                    self.rms_eps, self.hc_eps, self.sinkhorn_iters, partials, post, comb, collapsed,
                    norm.weight if fold_norm else None, normed,
                    norm.rms_norm_eps if fold_norm else 0.0,
                    norm.constant_bias if fold_norm else 0.0,
                    norm.constant_scale if fold_norm else 1.0,
                    transpose_comb = self.transpose_comb,
                )
                if fold_norm:
                    if norm.key in params.get("export_state_norm_keys", ()):
                        states = params.get("export_states")
                        if states is None:
                            states = params["export_states"] = []
                        states.append(normed.half())
                    return post.view(b, s, H), comb.view(b, s, H, H), normed.view(b, s, D), True
                return post.view(b, s, H), comb.view(b, s, H, H), collapsed.view(b, s, D), False
        if pend is not None:
            hc_flush(params)
        post, comb, y = self._mix_unfused(streams, params)
        if self.carry_pre and "quant_preserve" in params:
            # Conversion: the next module's passes start from what this one published
            params["quant_preserve"]["hc_pre"] = params["hc_pre"]
        return post, comb, y, False

    def _mix_unfused(self, streams: torch.Tensor, params: dict):
        hc = self.hc_mult
        b, s, H, D = streams.shape
        if hc in (2, 4) and streams.dtype == torch.float and D % 4 == 0 and streams.is_contiguous() \
                and self.pre_scale == 1.0:
            R = b * s
            st = streams.view(R, H, D)
            chunks = ext.hc_mix_num_chunks(R, H * D)
            M1 = 2 * H + H * H + 1
            dev = streams.device
            # Decode-class row counts take the static workspaces (allocation latency matters and
            # the graphed callers rely on them); prefill chunks allocate per call so the static
            # cache holds only small buffers
            def ws(numel, dtype, tag):
                return g_tensor_cache.get_scratch(dev, numel, dtype, tag, R)
            partials = ws(R * chunks * M1, torch.float, "hc_mix_partials").view(R, chunks, M1)
            post = ws(R * H, torch.float, "hc_post").view(R, H)
            comb = ws(R * H * H, torch.float, "hc_comb").view(R, H, H)
            # The collapse stays fp32 on the carry path: the residual streams can carry values past the
            # fp16 range at a few positions (massive activations), and the block normalizes from here
            collapsed = ws(R * D, torch.float if self.carry_pre else torch.half, "hc_coll").view(R, D)
            # Small R (decode): fn in fp16 -- the (M, H * D) matrix is the partials kernel's
            # dominant traffic and the kernel dots it in fp32 either way
            if R <= 32:
                if self.fn_h is None:
                    self.fn_h = self.fn.half()
                fn = self.fn_h
            else:
                fn = self.fn
            if self.carry_pre:
                # The kernel collapses with the previous site's pre weights (stream 0 at the first site)
                # and hands this site's own on. Conversion keeps what it publishes per row, so it gets a
                # fresh tensor rather than the per-site static
                prev = params.get("hc_pre")
                pre_in = to_device(prev, dev).reshape(R, H).contiguous() if prev is not None else None
                if "capture" in params or "quant_preserve" in params:
                    pre_out = torch.empty((R, H), dtype = torch.float, device = dev)
                else:
                    pre_out = g_tensor_cache.get_scratch(dev, R * H, torch.float, f"hc_pre:{self.key}", R).view(R, H)
                ext.hc_mix_carry(st, fn, self.base, self.scale, self.rms_eps, self.hc_eps,
                                 self.sinkhorn_iters, partials, post, comb, collapsed, pre_in, pre_out)
                params["hc_pre"] = pre_out.view(b, s, H)
                return post.view(b, s, H), comb.view(b, s, H, H), collapsed.view(b, s, D)
            ext.hc_mix(st, fn, self.base, self.scale, self.rms_eps, self.hc_eps,
                       self.sinkhorn_iters, partials, post, comb, collapsed,
                       transpose_comb = self.transpose_comb)
            return post.view(b, s, H), comb.view(b, s, H, H), collapsed.view(b, s, D)
        flat = self.norm.forward(streams.flatten(2), params)
        mix = F.linear(flat, self.fn)
        pre_w, post_w, comb_w = mix.split([hc, hc, hc * hc], dim = -1)
        pre_b, post_b, comb_b = self.base.split([hc, hc, hc * hc])
        pre_s, post_s, comb_s = self.scale.unbind(0)

        pre = torch.sigmoid(pre_w * pre_s + pre_b) + self.hc_eps
        post = 2.0 * torch.sigmoid(post_w * post_s + post_b)
        comb = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_s + comb_b.view(hc, hc)
        if self.hc_eps == 0.0:
            for _ in range(self.sinkhorn_iters):
                comb = comb - torch.logsumexp(comb, dim = -1, keepdim = True)
                comb = comb - torch.logsumexp(comb, dim = -2, keepdim = True)
            comb = comb.exp()
        else:
            comb = torch.softmax(comb, dim = -1) + self.hc_eps
            comb = comb / (comb.sum(dim = -2, keepdim = True) + self.hc_eps)
            for _ in range(self.sinkhorn_iters - 1):
                comb = comb / (comb.sum(dim = -1, keepdim = True) + self.hc_eps)
                comb = comb / (comb.sum(dim = -2, keepdim = True) + self.hc_eps)
        if not self.transpose_comb:
            comb = comb.transpose(-1, -2).contiguous()
        collapsed = self._carry(streams, pre, params) if self.carry_pre else (pre.unsqueeze(-1) * streams).sum(dim = 2)
        if self.pre_scale != 1.0:
            collapsed = collapsed * self.pre_scale
        return post, comb, collapsed

    def _carry(self, streams: torch.Tensor, pre: torch.Tensor, params: dict):
        """Collapse with the previous site's pre weights (stream 0 at the first site) and publish
        this site's for the next"""
        prev, params["hc_pre"] = params.get("hc_pre"), pre
        if prev is None:
            return streams[:, :, 0]
        return torch.matmul(to_device(prev, streams.device).unsqueeze(-2), streams).squeeze(-2)

    def apply_(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        params: dict
    ):
        """Residual update for one sublayer site: x <- post ⊗ y + combᵀ x. Fused ext path
        updates x IN PLACE (each output column depends only on the same column of the H
        stream rows); the torch fallback allocates. Conversion must NOT run the in-place
        path: the capture and advance passes forward the SAME stored input states twice."""
        b, s, H, D = x.shape
        converting = "quant_preserve" in params or "capture" in params
        hc_flush(params)
        if comb is None:
            # Identity form: every stream takes post[h] * y
            if H in (2, 4) and x.dtype == torch.float and x.is_contiguous() and D % 4 == 0 \
                    and y.dtype in (torch.float, torch.half) and y.is_contiguous() \
                    and post.dtype == torch.float and post.is_contiguous():
                if converting:
                    x = x.clone()
                ext.hc_apply(x.view(b * s, H, D), y.view(b * s, D), post.view(b * s, H), None, None, None)
                return x
            return post.unsqueeze(-1) * y.float().unsqueeze(-2) + x
        if H in (2, 4) and x.dtype == torch.float and x.is_contiguous() and D % 4 == 0 \
                and y.dtype in (torch.float, torch.half) and y.is_contiguous() \
                and post.dtype == torch.float and post.is_contiguous() and comb.is_contiguous():
            R = b * s
            if converting:
                # The stored input state stays as it is: the fused update runs on a copy (one stream-sized
                # allocation, against the three full-width fp32 temporaries of the torch expression below)
                x = x.clone()
            else:
                # ROCm, decode rows: hand the update to the next site's mix (mix_norm), which runs it inside its
                # partials kernel. Not while states are exported or under TP, where other readers see the streams
                if _hc_fold and R <= _HC_FOLD_MAX_R and not params.get("export_state_layers") and "backend" not in params:
                    params["hc_pending"] = (x, y, post, comb)
                    return x
            ext.hc_apply(x.view(R, H, D), y.view(R, D), post.view(R, H), comb.view(R, H, H), None, None)
            return x
        return post.unsqueeze(-1) * y.float().unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), x) ###

    def tp_export(self, plan, producer):
        # Streams are replicated across TP workers (like the residual), so plain replication
        return {
            "cls": HyperConnection,
            "kwargs": {
                "key": self.key,
                "hc_mult": self.hc_mult,
                "hidden_size": self.hidden_size,
                "sinkhorn_iters": self.sinkhorn_iters,
                "hc_eps": self.hc_eps,
                "rms_norm_eps": self.rms_eps,
                "carry_pre": self.carry_pre,
                "comb": self.comb,
                "post_scale": self.post_scale,
                "post_eps": self.post_eps,
                "key_fn_suffix": self.key_fn_suffix,
                "key_base_suffix": self.key_base_suffix,
                "key_scale_suffix": self.key_scale_suffix,
                "transpose_comb": self.transpose_comb,
                "pre_scale": self.pre_scale,
            },
            "fn": producer.send(self.fn),
            "base": producer.send(self.base),
            "scale": producer.send(self.scale),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        module = HyperConnection(config = None, **exported["kwargs"])
        module.fn = consumer.recv(exported["fn"], cuda = True)
        module.base = consumer.recv(exported["base"], cuda = True)
        module.scale = consumer.recv(exported["scale"], cuda = True)
        module.device = local_context["device"]
        return module


class GatedResidual(Module):
    """
    Qwen4Exp-style gated residual: the low-rank, elementwise cousin of mHC. The residual is the
    same (bsz, seq, hc_mult, hidden) fp32 stream stack, but mixing is per-channel instead of a
    stream-mixing matrix: per-stream grouped RMSNorm (zero-init weight, applied as 1 + w), a
    low-rank sigmoid gate over the normed stack picks what each stream contributes to the
    elementwise MEAN that feeds the sublayer, and the sublayer output is injected back into the
    raw streams with a per-stream scalar 2*sigmoid gate. No Sinkhorn, no combine matrix.

    Site form (use_combine = True): TransformerBlock calls mix() / apply_() like HyperConnection,
    with comb = None. Final-mixer form (use_combine = False, HF hyper_connection_mixer): a
    standalone module whose forward() collapses the stack.

    Three compute paths: small R (decode) runs the fused ext.gr_mix pair (per-stream partial
    dots on the unnormalized streams + a finalize that derives the low-rank gate inline); large
    R (prefill) runs the tiled ext.gr_mix_tiled kernels (hc_mix_tiled.cu: int8 tensor-core
    tiles over the row stack with exact integer accumulation and a fixed fp32 combination, so
    replicated TP ranks of any sm_80+ architecture produce identical streams and any
    replicated decision downstream agrees — the tiled int8 kernels need cp.async and
    mma.m16n8k32 s8, both sm_80+, so pre-Ampere devices take the cuBLAS path below
    (device-dependent, but uniform within a single-arch fleet),
    or, where the shape does not fit that kernel or EXL3_GR_MIX_TILED=0, half cuBLAS GEMMs +
    a few elementwise ops. apply_() is ext.hc_apply without a comb (x[h] += post[h] * y),
    shared with mHC. _mix_ref() keeps the fp32 torch reference the parity tests compare
    against.

    One resident table set serves both kernel paths: the fp16 projection (proj_h, unfolded) and
    the repacked up table. The tiled path derives its int8 hi/lo tables from them per call (a
    deterministic per-row split, so the tables are the same bytes every call), and the decode
    kernel takes the norm weight on the stream side instead of folded into the table: apply_()
    of the preceding site writes the next site's weighted stream copy while the updated streams
    are in its registers (link_sites wires the successors), handed over through params; a mix
    that finds no copy for itself (first site after the stream expansion, a PLE layer or device
    boundary in between, MTP drafts) lets the kernel apply the weight in its inner loop.

    Tensors: {key}.hc_norm.weight, {key}.input_mix_weight_down.weight,
    {key}.input_mix_weight_up.weight and, for the site form, {key}.block_inject_weight.weight.
    """

    FUSED_MAX_R = 8             # the fused decode pair; beyond this the tiled/Triton prefill path is cheaper
    DECODE_FOLD_MAX_R = 8       # decode row counts where folding hc_apply into gr_mix beats the separate launch

    def __init__(
        self,
        config: Config | None,
        key: str,
        hc_mult: int,
        hidden_size: int,
        rms_norm_eps: float,
        use_combine: bool = True,
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__(config = config, key = key, qmap = None)
        self.hc_mult = hc_mult
        self.hidden_size = hidden_size
        self.rms_eps = rms_norm_eps
        self.use_combine = use_combine
        self.out_dtype = out_dtype
        self.norm_w_raw = None
        self.norm_w = None          # (hc_mult, hidden) fp32, includes the + 1.0 (reference path)
        self.w_h = None             # (hc_mult * hidden) half, includes the + 1.0
        self.down_h = None          # (rank, hc_mult * hidden) half
        self.up_h = None            # (hc_mult * hidden, rank) half, checkpoint orientation
        self.upx_h = None           # (hc_mult, hidden / 4, rank, 4) half (fused-kernel layout)
        self.inject_h = None        # (hc_mult, hc_mult * hidden) half (site form)
        self.proj_h = None          # cat(down, inject) half, zero-padded to a multiple of 64
                                    # rows for the tiled path (other paths use [:proj_m])
        self.proj_m = 0             # rows of proj_h in use: rank (+ hc_mult in the site form)
        self.rank = 0
        self.tiled = False          # prefill mixes take the tiled deterministic kernel
        self.next_site = None       # GatedResidual whose mix follows this site's apply_ (link_sites)
        self._ws_cache = None       # cached decode-class workspace views from g_tensor_cache
        self._xw_cache = None       # cached decode-class weighted stream view from g_tensor_cache

    @staticmethod
    def _load_proj_weight(config: Config, key_prefix: str, device: torch.device | str) -> torch.Tensor:
        stc = config.stc
        w_key = f"{key_prefix}.weight"
        if stc.has_tensor(w_key) or not stc.has_tensor_group(key_prefix, [["sv", "svh"], ["su", "suh"], "trellis"]):
            return stc.get_tensor(w_key, device, no_defer = True, arena = False)

        # Fallback for checkpoints with EXL3-quantized hyper-connection projections
        from .linear import Linear
        dev = torch.device(device)
        trellis_key = f"{key_prefix}.trellis"
        shape = stc.find_stc(trellis_key).get_tensor_meta(trellis_key)[trellis_key]["shape"]
        in_f, out_f = shape[0] * 16, shape[1] * 16
        recon_dev = dev if dev.type != "cpu" else (
            torch.device("cuda") if torch.cuda.is_available() else dev
        )
        with stc.eager_load():
            lin = Linear(config, key_prefix, in_f, out_f, qmap = None, pad_to = 16)
            lin.load(recon_dev)
            try:
                w = lin.inner.get_weight_tensor().T.to(device = dev, dtype = torch.half).contiguous()
            finally:
                lin.unload()
        return w

    @override
    def load(self, device: torch.device, keep_source_weights: bool = False, **kwargs):
        """keep_source_weights: keep the fp16 projection tables after the kernel-layout copies
        are built. Conversion needs them (get_tensors exports the original weights); inference
        does not, and they are a third copy of 1.3 GB on Qwen3.8-class models."""
        super().load(device, **kwargs)
        stc = self.config.stc
        self.norm_w_raw = stc.get_tensor(f"{self.key}.hc_norm.weight", device, no_defer = True)
        # Sources only: _prepare copies them into the kernel layouts, so keep them out of the
        # loader's slab blocks or the dead copies stay resident
        down = self._load_proj_weight(self.config, f"{self.key}.input_mix_weight_down", device)
        up = self._load_proj_weight(self.config, f"{self.key}.input_mix_weight_up", device)
        inject = stc.get_tensor(f"{self.key}.block_inject_weight.weight", device,
                                no_defer = True, arena = False) if self.use_combine else None
        self._prepare(down, up, inject, keep_source_weights)

    def _prepare(self, down, up, inject, keep_source_weights: bool = False):
        # Derived buffers are deduplicated: down/inject live as views of proj_h, up is kept in
        # its checkpoint orientation (the GEMM path transposes by view) only while the sources
        # are wanted, and the fused decode kernel reads the repacked copy
        dev = down.device
        H, Dh = self.hc_mult, self.hidden_size
        self.norm_w = (self.norm_w_raw.float() + 1.0).view(H, Dh).contiguous()
        self.w_h = self.norm_w.flatten().half().contiguous()
        self.rank = down.shape[0]
        M = self.rank + (0 if inject is None else inject.shape[0])
        Mpad = -(-M // 64) * 64
        self.proj_m = M
        self.proj_h = torch.zeros((Mpad, H * Dh), dtype = torch.half, device = dev)
        self.proj_h[: self.rank].copy_(down)
        if inject is None:
            self.inject_h = None
        else:
            self.proj_h[self.rank : M].copy_(inject)
            self.inject_h = self.proj_h[self.rank : M]
        self.down_h = self.proj_h[: self.rank]
        # Tiled kernel constraints (hc_mix_tiled.cu): H = 4, D a multiple of 128, rank of 64,
        # at most 512 padded proj rows. Its int8 tensor-core path takes the projection tables
        # pre-quantized per row (14-bit fixed point split into two int8 slices, det_quant_weight)
        # (the TP loader stages modules on the CPU in the parent process; workers rebuild them
        # on their devices, so the int8 tables are only prepared for CUDA-resident copies)
        # The tiled int8 kernels use cp.async and mma.m16n8k32 s8 — sm_80+
        # instructions — so on CUDA the path is Ampere+ only (ROCm runs it on RDNA's int8
        # WMMA, rocm/det_gemm_rocm.cuh); elsewhere the cuBLAS fallback serves the projection.
        self.tiled = _gr_mix_tiled_enable and H == 4 and Dh % 128 == 0 and self.rank % 64 == 0 \
            and Mpad <= 512 and ext.HAS_GR_MIX_TILED and dev.type == "cuda" \
            and torch.cuda.get_device_capability(dev)[0] >= 8
        self.up_h = up.half().contiguous()          # (H * D, rank), checkpoint orientation
        # up repacked (H, D/4, rank, 4) so the fused kernel's rank loop reads lane-contiguous
        self.upx_h = self.up_h.view(H, Dh // 4, 4, self.rank) \
            .permute(0, 1, 3, 2).contiguous()
        if self.tiled and not keep_source_weights:
            # Every inference consumer reads proj_h directly or the repacked up (the tiled path
            # derives its int8 tables per call, _tiled_tables): release the checkpoint-layout up
            self.up_h = None

    @override
    def unload(self):
        super().unload()
        self.norm_w_raw = self.norm_w = self.w_h = None
        self.down_h = self.up_h = self.upx_h = self.inject_h = self.proj_h = None
        self._ws_cache = self._xw_cache = None

    @override
    def get_tensors(self):
        self._require_source_weights("get_tensors")
        t = {
            f"{self.key}.hc_norm.weight": self.norm_w_raw.contiguous(),
            f"{self.key}.input_mix_weight_down.weight": self.down_h.contiguous(),
            f"{self.key}.input_mix_weight_up.weight": self.up_h.contiguous(),
        }
        if self.use_combine:
            t[f"{self.key}.block_inject_weight.weight"] = self.inject_h.contiguous()
        return t

    @override
    def weights_numel(self):
        n = self.hc_mult * self.hidden_size
        return n + 2 * self.rank * n + (self.hc_mult * n if self.use_combine else 0)

    @override
    def optimizer_targets(self):
        return []

    def _require_source_weights(self, what):
        assert self.up_h is not None, \
            f"GatedResidual {self.key}: {what} needs the fp16 source weights, released after load " \
            f"(load with keep_source_weights = True, as conversion does)"

    def _mix_ref(self, streams: torch.Tensor):
        """fp32 torch reference of the mix (the parity tests' ground truth): returns
        (post (b, s, H) or None, mixed (b, s, D)), both fp32."""
        self._require_source_weights("the reference path")
        x = streams.float()
        normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + self.rms_eps) * self.norm_w
        flat = normed.flatten(-2)
        t = F.silu(F.linear(flat, self.down_h.float()) / self.hc_mult)
        w = torch.sigmoid(F.linear(t, self.up_h.float()))
        mixed = (w.unflatten(-1, (self.hc_mult, self.hidden_size)) * normed).mean(dim = -2)
        post = 2.0 * torch.sigmoid(F.linear(flat, self.inject_h.float()) / self.hc_mult) \
            if self.use_combine else None
        return post, mixed

    @staticmethod
    def link_sites(modules: list):
        """Wire each site's successor for the weighted-copy handoff (apply_ -> next mix), from
        the model's module list in forward order: the two sites of a block, the mlp site to the
        next block's attn site, the last to the final mixer. Any other module between two sites
        (PLE layers add into the streams in place) breaks the chain, so that site's successor
        falls back to the in-kernel weighting."""
        prev = None
        for m in modules:
            attn_hc, mlp_hc = getattr(m, "attn_hc", None), getattr(m, "mlp_hc", None)
            if isinstance(m, GatedResidual):
                sites = [m]
            elif isinstance(attn_hc, GatedResidual) or isinstance(mlp_hc, GatedResidual):
                sites = [hc for hc in (attn_hc, mlp_hc) if isinstance(hc, GatedResidual)]
            else:
                if prev is not None:
                    prev.next_site = None
                prev = None
                continue
            for site in sites:
                if prev is not None:
                    prev.next_site = site
                prev = site
        if prev is not None:
            prev.next_site = None

    def _weighted_copy(self, s3: torch.Tensor, params: dict | None):
        """The weighted stream copy the previous site's apply_ left for this mix, or None. The
        entry is consumed either way (a mix without its copy would otherwise leave a stale one
        behind) and only honored for the same stream tensor on the same device."""
        if params is None:
            return None
        ent = params.pop("gr_weighted", None)
        if ent is None or ent[0] is not self or ent[1] != s3.data_ptr():
            return None
        xw = ent[2]
        if xw.device != s3.device or xw.shape != s3.shape:
            return None
        return xw

    def _tiled_tables(self, ws):
        """Per-call int8 hi/lo tables (+ per-row fp32 scales) for the tiled kernel, derived from
        the resident fp16 tables: det_quant_weight / det_quant_upx are deterministic per-row splits,
        so the bytes match a stored copy."""
        H, Dh = self.hc_mult, self.hidden_size
        Mpad = self.proj_h.shape[0]
        proj_i8 = ws((2, Mpad, H * Dh), torch.int8)
        proj_sb = ws((Mpad,), torch.float)
        ext.det_quant_weight(self.proj_h, proj_i8, proj_sb)
        up_i8 = ws((2, H * Dh, self.rank), torch.int8)
        up_sb = ws((H * Dh,), torch.float)
        ext.det_quant_upx(self.upx_h, up_i8, up_sb)
        return proj_i8, proj_sb, up_i8, up_sb

    def _use_fast_mix(self, params: dict | None) -> bool:
        """Non-TP prefill fast path (fp16 Tensor-Core Triton kernels); TP keeps the deterministic
        int8 gr_mix_tiled path so replicated routing stays bit-identical across GPUs."""
        return _gr_mix_fast_enable and self.tiled and (params is None or "backend" not in params or _gr_mix_fast_tp)

    def _mix(self, streams: torch.Tensor, cached: bool = True, params: dict | None = None):
        """streams (b, s, H, D) fp32 -> (post (R, H) fp32 or None, mixed (R, D) half).
        cached: small-R outputs may come from the per-device static workspaces (see below);
        callers that hold the result across another mix on the device pass False."""
        H, Dh = self.hc_mult, self.hidden_size
        R = streams.shape[0] * streams.shape[1]
        s3 = streams.reshape(R, H, Dh)
        if s3.dtype != torch.float:
            s3 = s3.float()          # MTP sample_from_state passes the half draft stack
        if not s3.is_contiguous():
            s3 = s3.contiguous()
        dev = s3.device
        xw = self._weighted_copy(s3, params)

        pend = params.get("hc_pending") if params is not None else None
        if R > self.FUSED_MAX_R and self._use_fast_mix(params):
            from .gated_residual_triton import gr_mix_triton
            y_prev = post_prev = None
            can_fold = (
                pend is not None and pend[3] is None
                and pend[0].data_ptr() == s3.data_ptr()
                and pend[0].device == dev and pend[0].shape == streams.shape
            )
            if can_fold:
                y_prev, post_prev = pend[1], pend[2]
            elif pend is not None:
                if pend[0].data_ptr() != s3.data_ptr():
                    _warn_hc_pending_mismatch(pend, streams)
                hc_flush(params)
            try:
                post, mixed = gr_mix_triton(
                    s3, self.w_h, self.proj_h, self.upx_h,
                    self.rms_eps, self.rank, self.proj_m, self.use_combine,
                    y_prev = y_prev, post_prev = post_prev,
                )
                if can_fold:
                    params.pop("hc_pending", None)
                return post, mixed
            except NoFittingConfig:
                if can_fold:
                    hc_flush(params)
                pend = None

        if R <= self.FUSED_MAX_R:
            # Decode/MTP-class row counts (the fused path's whole domain) take bucketed
            # workspaces from the per-device static cache, shared by every GatedResidual site
            # on the device: a site's outputs are consumed (block input, apply_) before the
            # next site mixes on the same stream, so one set per device suffices. Cache the
            # sliced views per site (invalidated on cache drop/replacement) to avoid ~380
            # g_tensor_cache string-key lookups per decode token. Two tiny post slots ping-pong
            # so a folded post_prev from the previous site never aliases this site's post out.
            y_prev = post_prev = None
            if pend is not None:
                can_fold = (
                    _gr_mix_fast_enable
                    and R <= self.DECODE_FOLD_MAX_R
                    and self.rank > 0 and self.rank % 2 == 0
                    and xw is None and pend[3] is None
                    and pend[0].data_ptr() == s3.data_ptr()
                    and pend[0].device == dev and pend[0].shape == streams.shape
                )
                if can_fold:
                    y_prev, post_prev = pend[1], pend[2]
                    params.pop("hc_pending", None)
                else:
                    if pend[0].data_ptr() != s3.data_ptr():
                        _warn_hc_pending_mismatch(pend, streams)
                    hc_flush(params)
            M = self.proj_m + 1
            if cached:
                ws_key = (g_tensor_cache.gen, id(g_tensor_cache.cache), R, Dh, M, self.use_combine, dev)
                wc = self._ws_cache
                if wc is not None and wc[0] == ws_key:
                    dots, post0, post1, mixed = wc[1]
                else:
                    rmax = self.FUSED_MAX_R
                    dots = g_tensor_cache.get(dev, (rmax, M, H), torch.float, "gr_mix_dots")[:R]
                    if self.use_combine:
                        post0 = g_tensor_cache.get(dev, (rmax, H), torch.float, "gr_mix_post")[:R]
                        post1 = g_tensor_cache.get(dev, (rmax, H), torch.float, "gr_mix_post_b")[:R]
                    else:
                        post0 = post1 = None
                    mixed = g_tensor_cache.get(dev, (rmax, Dh), torch.half, "gr_mix_mixed")[:R]
                    self._ws_cache = (ws_key, (dots, post0, post1, mixed))
                if post0 is None:
                    post = None
                elif post_prev is not None and post0.data_ptr() == post_prev.data_ptr():
                    post = post1
                else:
                    post = post0
            else:
                dots = torch.empty((R, M, H), dtype = torch.float, device = dev)
                post = torch.empty((R, H), dtype = torch.float, device = dev) if self.use_combine else None
                mixed = torch.empty((R, Dh), dtype = torch.half, device = dev)
            ext.gr_mix(s3, xw, self.proj_h[: self.proj_m], self.upx_h, self.w_h, self.rms_eps, dots, post, mixed,
                       y_prev, post_prev)
        else:
            sub = _gr_sub_chunk if (_gr_sub_chunk > 0 and R > _gr_sub_chunk) else R
            if self.tiled:
                y_prev = post_prev = None
                can_fold = (
                    pend is not None and pend[3] is None
                    and pend[0].data_ptr() == s3.data_ptr()
                    and pend[0].device == dev and pend[0].shape == streams.shape
                )
                if can_fold:
                    y_prev, post_prev = pend[1], pend[2]
                    params.pop("hc_pending", None)
                elif pend is not None:
                    if pend[0].data_ptr() != s3.data_ptr():
                        _warn_hc_pending_mismatch(pend, streams)
                    hc_flush(params)
                # Prefill-shaped workspaces are per-call (pow2-rounded so the caching allocator
                # reuses segments across chunk sizes), never statics
                def ws(shape, dtype):
                    numel = math.prod(shape)
                    buf = torch.empty((1 << (numel - 1).bit_length(),), dtype = dtype, device = dev)
                    return buf[: numel].view(shape)
                Mpad = self.proj_h.shape[0]
                proj_i8, proj_sb, up_i8, up_sb = self._tiled_tables(ws)
                post = ws((R, H), torch.float) if self.use_combine else None
                mixed = ws((R, Dh), torch.half)
                for r0 in range(0, R, sub):
                    r1 = min(r0 + sub, R)
                    Rn = r1 - r0
                    S = ext.gr_mix_tiled_slices(Rn, Dh, Mpad)
                    Rpad = -(-Rn // 64) * 64
                    ext.gr_mix_tiled(
                        s3[r0:r1], self.w_h, proj_i8, proj_sb, up_i8, up_sb, self.rms_eps, self.proj_m,
                        ws((S, Rpad, Mpad), torch.float), ws((S, Rpad), torch.float), ws((Rn, H), torch.float),
                        ws((2, Rn, self.rank), torch.int8), ws((Rn, self.rank // 64), torch.float),
                        post[r0:r1] if post is not None else None, mixed[r0:r1],
                        y_prev[r0:r1] if y_prev is not None else None,
                        post_prev[r0:r1] if post_prev is not None else None,
                    )
            else:
                if pend is not None:
                    if pend[0].data_ptr() != s3.data_ptr():
                        _warn_hc_pending_mismatch(pend, streams)
                    hc_flush(params)
                self._require_source_weights("the cuBLAS path")
                post = torch.empty((R, H), dtype = torch.float, device = dev) \
                    if self.use_combine else None
                mixed = torch.empty((R, Dh), dtype = torch.half, device = dev)
                for r0 in range(0, R, sub):
                    r1 = min(r0 + sub, R)
                    Rn = r1 - r0
                    normed = torch.empty((Rn * H, Dh), dtype = torch.half, device = dev)
                    ext.rms_norm(s3[r0:r1].view(Rn * H, Dh), self.w_h, normed,
                                 self.rms_eps, 0.0, 1.0, False, False, H)
                    dm = torch.matmul(normed.view(Rn, H * Dh), self.proj_h[: self.proj_m].t())  # (Rn, rank [+ H])
                    t = F.silu(dm[:, : self.rank] / H)
                    if self.use_combine:
                        post[r0:r1].copy_(2.0 * torch.sigmoid(dm[:, self.rank :].float() / H))
                    g = torch.matmul(t, self.up_h.t())                             # (Rn, H * Dh)
                    mixed[r0:r1].copy_((torch.sigmoid(g.float()).view(Rn, H, Dh)
                                        * normed.float().view(Rn, H, Dh)).mean(dim = -2).half())
        return post, mixed

    def mix(self, streams: torch.Tensor, params: dict):
        """(b, s, H, D) fp32 -> (inject gates (b, s, H) fp32, None, collapsed (b, s, D) half)."""
        b, s = streams.shape[:2]
        post, mixed = self._mix(streams, params = params)
        mixed = mixed.view(b, s, self.hidden_size)
        if params is not None and params.get("_gr_export_next") is self:
            params.pop("_gr_export_next", None)
            states = params.get("export_states")
            if states is None:
                states = params["export_states"] = []
            states.append(mixed.to(torch.half, copy = True).clamp_(-65504.0, 65504.0))
        return post.view(b, s, self.hc_mult), None, mixed

    def mix_norm(self, streams: torch.Tensor, params: dict, norm):
        """HyperConnection.mix_norm interface: the norm is never folded here (normed False)"""
        post, comb, y = self.mix(streams, params)
        return post, comb, y, False

    def apply_(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor | None,
        params: dict
    ):
        """Residual update for one sublayer site, in place: x <- x + post (x) y (comb unused).
        Conversion must NOT run the in-place path: the capture and advance passes forward the
        SAME stored input states twice (mHC apply_ has the same guard)."""
        if "quant_preserve" in params or "capture" in params:
            if "hc_pending" in params:
                hc_flush(params)
            return x + post.unsqueeze(-1) * y.float().unsqueeze(-2)
        if "hc_pending" in params:
            hc_flush(params)
        b, s = x.shape[:2]
        R = b * s
        y2 = y.reshape(R, self.hidden_size)
        if y2.dtype not in (torch.half, torch.float):
            y2 = y2.half()
        x3 = x.view(R, self.hc_mult, self.hidden_size)
        nxt = self.next_site
        # Prefill (Triton fast path or deterministic tiled path, including TP) and decode
        # (R <= DECODE_FOLD_MAX_R, non-TP or EXL3_TP_GR_MIX_FAST=1): defer the residual update into
        # the next linked GatedResidual site's mix so hc_apply is fused (no separate launch or xw
        # copy). Any non-GatedResidual reader, device boundary, or MTP state tap flushes
        # params["hc_pending"] via hc_flush().
        can_defer_prefill = (
            R > self.FUSED_MAX_R
            and nxt is not None and nxt.w_h is not None and nxt.w_h.device == x.device
            and nxt.tiled
        )
        can_defer_decode = (
            _gr_mix_fast_enable
            and R <= self.DECODE_FOLD_MAX_R
            and nxt is not None and nxt.w_h is not None and nxt.w_h.device == x.device
            and nxt.rank > 0 and nxt.rank % 2 == 0
            and ("backend" not in params or _gr_mix_fast_tp)
        )
        if (
            (can_defer_prefill or can_defer_decode)
            and not params.get("export_state_layers")
            and x.is_contiguous() and x.dtype == torch.float
        ):
            params["hc_pending"] = (x, y2.contiguous(), post.reshape(R, self.hc_mult).contiguous(), None)
            return x
        # Decode-class rows: also emit the successor's weighted stream copy for its fused mix
        # (the prefill path applies the weight itself). Same static bucket for every site on
        # the device: the copy is consumed by the very next mix on the stream.
        xw = None
        if nxt is not None and R <= self.FUSED_MAX_R and nxt.w_h is not None and nxt.w_h.device == x.device:
            xw_key = (g_tensor_cache.gen, id(g_tensor_cache.cache), R, self.hc_mult, self.hidden_size, x.device)
            xc = self._xw_cache
            if xc is not None and xc[0] == xw_key:
                xw = xc[1]
            else:
                xw = g_tensor_cache.get(x.device, (self.FUSED_MAX_R, self.hc_mult, self.hidden_size), torch.float, "gr_apply_xw")[:R]
                self._xw_cache = (xw_key, xw)
        ext.hc_apply(
            x3,
            y2.contiguous(),
            post.reshape(R, self.hc_mult).contiguous(),
            None,
            nxt.w_h if xw is not None else None,
            xw,
        )
        if xw is not None:
            params["gr_weighted"] = (nxt, x3.data_ptr(), xw)
        return x

    @override
    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        if "hc_pending" in params and x.device != self.device:
            hc_flush(params)
        return super().prepare_for_device(x, params)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        """Final-mixer form only: collapse the stream stack."""
        assert not self.use_combine, "site-form GatedResidual is consumed via mix()/apply_()"
        # MTP trunk tap: models without a final norm export the PRE-collapse stream stack here
        # (flattened), the analog of the RMSNorm export hook
        if self.key in params.get("export_state_norm_keys", ()):
            hc_flush(params)
            states = params.get("export_states")
            if states is None:
                states = params["export_states"] = []
            states.append(x.flatten(-2).half())
        b, s = x.shape[:2]
        # Conversion passes hold this output while other modules run; give them fresh tensors
        _, mixed = self._mix(x, cached = "capture" not in params and "quant_preserve" not in params, params = params)
        mixed = mixed.view(b, s, self.hidden_size)
        if params.get("_gr_export_next") is self:
            params.pop("_gr_export_next", None)
            states = params.get("export_states")
            if states is None:
                states = params["export_states"] = []
            states.append(mixed.to(torch.half, copy = True).clamp_(-65504.0, 65504.0))
        dt = out_dtype or self.out_dtype
        return mixed if dt is None else mixed.to(dt)

    def tp_export(self, plan, producer):
        # Streams are replicated across TP workers (like the residual), so plain replication
        # The parent loads on the CPU (no kernel tables built there), so the sources are present
        self._require_source_weights("tp_export")
        return {
            "cls": GatedResidual,
            "kwargs": {
                "key": self.key,
                "hc_mult": self.hc_mult,
                "hidden_size": self.hidden_size,
                "rms_norm_eps": self.rms_eps,
                "use_combine": self.use_combine,
                "out_dtype": self.out_dtype,
            },
            "norm_w_raw": producer.send(self.norm_w_raw),
            "down": producer.send(self.down_h),
            "up": producer.send(self.up_h),
            "inject": producer.send(self.inject_h) if self.use_combine else None,
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        module = GatedResidual(config = None, **exported["kwargs"])
        module.norm_w_raw = consumer.recv(exported["norm_w_raw"], cuda = True)
        down = consumer.recv(exported["down"], cuda = True)
        up = consumer.recv(exported["up"], cuda = True)
        inject = consumer.recv(exported["inject"], cuda = True) if module.use_combine else None
        module._prepare(down, up, inject)
        module.device = local_context["device"]
        return module


class HyperHead(Module):
    """Final mHC stream collapse before the model norm. Top-level raw tensors {key}_fn etc.
    mean = True (GLM5.3): parameterless unweighted mean over the streams, no tensors."""

    def __init__(self, config: Config, key: str, hc_mult: int, rms_norm_eps: float, hc_eps: float,
                 mean: bool = False, carry_pre: bool = False):
        super().__init__(config = config, key = key, qmap = None)
        self.hc_mult = hc_mult
        self.rms_eps = rms_norm_eps
        self.hc_eps = hc_eps
        # carry_pre (V4.1): collapse with the last site's pre weights, no tensors of its own (as mean)
        self.mean = mean or carry_pre
        self.carry_pre = carry_pre
        self.norm = RMSNorm(config, f"{key}.norm", rms_norm_eps, unweighted = True,
                            out_dtype = torch.float)
        self.register_submodule(self.norm)
        self.fn = None
        self.fn_h = None
        self.base = None
        self.scale = None

    def _tensor_names(self):
        return [f"{self.key}_fn", f"{self.key}_base", f"{self.key}_scale"]

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        if self.mean:
            return
        stc = self.config.stc
        self.fn = stc.get_tensor(f"{self.key}_fn", device, no_defer = True, arena = False).float().contiguous()
        self.base = stc.get_tensor(f"{self.key}_base", device, no_defer = True, arena = False).float().contiguous()
        self.scale = stc.get_tensor(f"{self.key}_scale", device, no_defer = True, arena = False).float().contiguous()

    @override
    def unload(self):
        super().unload()
        self.fn = self.fn_h = self.base = self.scale = None

    @override
    def get_tensors(self):
        if self.mean:
            return {}
        return {
            f"{self.key}_fn": self.fn,
            f"{self.key}_base": self.base,
            f"{self.key}_scale": self.scale,
        }

    # The compile step enumerates a module's output tensors by "{key}." prefix; this module's
    # tensor names are underscore-joined at the top level (hc_head_fn etc.), so the prefix trie
    # never matches them and they would be silently dropped from the compiled shards
    @override
    def get_compile_sizes(self, stc):
        if self.mean:
            return []
        return [stc.get_tensor_size(k) for k in self._tensor_names()]

    @override
    def get_compile_tensors(self, stc):
        if self.mean:
            return {}
        return {k: stc.get_tensor(k, allow_bf16 = True) for k in self._tensor_names()}

    @override
    def optimizer_targets(self):
        return []

    def tp_export(self, plan, producer):
        # Stream collapse runs on the replicated stream stack: plain replication
        return {
            "cls": HyperHead,
            "kwargs": {
                "key": self.key,
                "hc_mult": self.hc_mult,
                "rms_norm_eps": self.rms_eps,
                "hc_eps": self.hc_eps,
                # GLM5.3: parameterless mean over the streams (fn/base/scale are None)
                "mean": self.mean,
                "carry_pre": self.carry_pre,
            },
            "fn": producer.send(self.fn),
            "base": producer.send(self.base),
            "scale": producer.send(self.scale),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        module = HyperHead(config = None, **exported["kwargs"])
        module.fn = consumer.recv(exported["fn"], cuda = True)
        module.base = consumer.recv(exported["base"], cuda = True)
        module.scale = consumer.recv(exported["scale"], cuda = True)
        module.device = local_context["device"]
        return module

    @override
    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        hc_flush(params)
        return super().prepare_for_device(x, params)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        hc_flush(params)
        if self.carry_pre:
            return torch.matmul(to_device(params["hc_pre"], x.device).unsqueeze(-2), x).squeeze(-2)
        if self.mean:
            return x.mean(dim = 2)
        b, s, H, D = x.shape
        if H == 4 and x.dtype == torch.float and D % 4 == 0 and x.is_contiguous():
            R = b * s
            chunks = ext.hc_mix_num_chunks(R, H * D)
            # Decode-class row counts take the static workspaces (same rule as _mix); prefill
            # chunks allocate per call, or the collapsed rows alone would pin 64 MiB per device
            def ws(numel, tag):
                return g_tensor_cache.get_scratch(x.device, numel, torch.float, tag, R)
            partials = ws(R * chunks * (H + 1), "hc_head_partials").view(R, chunks, H + 1)
            collapsed = ws(R * D, "hc_head_coll").view(R, D)
            if R <= 32:
                if self.fn_h is None:
                    self.fn_h = self.fn.half()
                fn = self.fn_h
            else:
                fn = self.fn
            ext.hc_head(x.view(R, H, D), fn, self.base, self.scale,
                        self.rms_eps, self.hc_eps, partials, collapsed)
            return collapsed.view(b, s, D)
        flat = self.norm.forward(x.flatten(2), params)
        mixes = F.linear(flat, self.fn)
        pre = torch.sigmoid(mixes * self.scale + self.base) + self.hc_eps
        return (pre.unsqueeze(-1) * x).sum(dim = 2)


class WideResidual(Module):
    """Static-weight multi-stream residual (NemoChonk / Mistral 5 Wide Residual):
      - Read (mix_norm / forward): alpha = sigmoid(read_logit); y = sum_s alpha[s] * streams[:, :, s]
      - Write (apply_):            w = 2 * sigmoid(write_logit)
                                   gamma = 1 - max_forget * sigmoid(-retention_logit)
                                   streams[:, :, s] = gamma[s] * streams[:, :, s] + w[s] * y

    Implements the same TransformerBlock attn_hc/mlp_hc site interface as HyperConnection and
    GatedResidual. With use_write=False it acts as the final stream readout module (forward()).
    Supports split read/write tensor keys (e.g. shortcut_moe_reader.read_logit +
    ffn_connection.writer.*) so compilation preserves all tensors.
    """

    def __init__(
        self,
        config: Config | None,
        key: str,
        hc_mult: int,
        max_forget: float = 0.1,
        key_read: str | None = None,
        key_write: str | None = None,
        key_retention: str | None = None,
        use_write: bool = True,
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__(config = config, key = key, qmap = None)
        self.hc_mult = hc_mult
        self.max_forget = max_forget
        self.use_write = use_write
        self.key_read = key_read if key_read is not None else (
            f"{key}.reader.read_logit" if use_write else f"{key}.read_logit"
        )
        self.key_write = (key_write if key_write is not None else f"{key}.writer.write_logit") if use_write else None
        self.key_retention = (
            key_retention if key_retention is not None else f"{key}.writer.retention_logit"
        ) if use_write else None
        self.out_dtype = out_dtype
        self.read_logit = None
        self.write_logit = None
        self.retention_logit = None
        self._alpha = None
        self._w = None
        self._gamma = None

    def _tensor_names(self):
        return [k for k in (self.key_read, self.key_write, self.key_retention) if k is not None]

    def _precompute(self):
        self._alpha = torch.sigmoid(self.read_logit.float()).view(1, 1, self.hc_mult, 1).contiguous()
        if self.use_write:
            self._w = (2.0 * torch.sigmoid(self.write_logit.float())).view(1, 1, self.hc_mult, 1).contiguous()
            self._gamma = (
                1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.float())
            ).view(1, 1, self.hc_mult, 1).contiguous()

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        self.read_logit = stc.get_tensor(self.key_read, device, allow_bf16 = True, no_defer = True)
        if self.use_write:
            self.write_logit = stc.get_tensor(self.key_write, device, allow_bf16 = True, no_defer = True)
            self.retention_logit = stc.get_tensor(self.key_retention, device, allow_bf16 = True, no_defer = True)
        self._precompute()

    @override
    def unload(self):
        super().unload()
        self.read_logit = self.write_logit = self.retention_logit = None
        self._alpha = self._w = self._gamma = None

    @override
    def get_tensors(self):
        t = {}
        if self.read_logit is not None:
            t[self.key_read] = self.read_logit.contiguous()
        if self.write_logit is not None and self.key_write is not None:
            t[self.key_write] = self.write_logit.contiguous()
        if self.retention_logit is not None and self.key_retention is not None:
            t[self.key_retention] = self.retention_logit.contiguous()
        return t

    @override
    def weights_numel(self):
        return self.hc_mult * (3 if self.use_write else 1)

    @override
    def get_compile_sizes(self, stc):
        return [stc.get_tensor_size(k) for k in self._tensor_names()]

    @override
    def get_compile_tensors(self, stc):
        return {k: stc.get_tensor(k, allow_bf16 = True) for k in self._tensor_names()}

    @override
    def optimizer_targets(self):
        return []

    def mix_norm(self, streams: torch.Tensor, params: dict, norm):
        if "hc_pending" in params:
            hc_flush(params)
        y = (streams * self._alpha).sum(dim = 2)
        return self._w, self._gamma, y, False

    def apply_(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor | None,
        params: dict,
    ):
        if "hc_pending" in params:
            hc_flush(params)
        delta = post * y.float().unsqueeze(2)
        if "quant_preserve" in params or "capture" in params:
            return x * comb + delta
        x.mul_(comb).add_(delta)
        return x

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        assert not self.use_write, "site-form WideResidual is consumed via mix_norm()/apply_()"
        if "hc_pending" in params:
            hc_flush(params)
        out = (x * self._alpha).sum(dim = 2)
        dt = out_dtype or self.out_dtype
        return out if dt is None else out.to(dt)

    def tp_export(self, plan, producer):
        return {
            "cls": WideResidual,
            "kwargs": {
                "key": self.key,
                "hc_mult": self.hc_mult,
                "max_forget": self.max_forget,
                "key_read": self.key_read,
                "key_write": self.key_write,
                "key_retention": self.key_retention,
                "use_write": self.use_write,
                "out_dtype": self.out_dtype,
            },
            "read_logit": producer.send(self.read_logit),
            "write_logit": producer.send(self.write_logit) if self.use_write else None,
            "retention_logit": producer.send(self.retention_logit) if self.use_write else None,
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        module = WideResidual(config = None, **exported["kwargs"])
        module.read_logit = consumer.recv(exported["read_logit"], cuda = True)
        if module.use_write:
            module.write_logit = consumer.recv(exported["write_logit"], cuda = True)
            module.retention_logit = consumer.recv(exported["retention_logit"], cuda = True)
        module._precompute()
        module.device = local_context["device"]
        return module
