from __future__ import annotations
from typing_extensions import override
import torch
from .mla_attn import MLAttention
from ..util.rope import RopeSettings, RopeStyle, RoPE


class Ernie5_5DSAAttention(MLAttention):
    """
    ERNIE 5.5 DSA layers (compress_ratios <= 0): MLAttention with three ERNIE-specific
    additions, all through the base class's extension points:

      - hadacore: a fixed orthonormal Hadamard transform on the roped indexer queries and
        keys (applied after rope, before scoring; orthonormal, so the folded scale stands)
      - softmax_offset: a per-head sink logit folded into the sparse softmax denominator
        (the checkpoint name for what the kernels call attn_sink)
      - sliding window: the indexer selects over [0, seq - window) and the trailing window
        merges back into the selection (see _indexer_topk's index_window support)

    The main attention rope is interleaved (GPT-J) plain RoPE at rope_theta; the indexer
    rope is NEOX over the same 64-dim slice at the same theta -- a different style, so this
    class carries its own RoPE instance for the indexer.
    """

    def __init__(
        self,
        config,
        key: str,
        layer_idx: int,
        index_window: int = 0,
        indexer_rope_settings: RopeSettings | None = None,
        o_gate = None,
        **kwargs
    ):
        super().__init__(config, key, layer_idx, **kwargs)
        self.index_window = index_window
        self.indexer_rope_settings = indexer_rope_settings
        self.idx_rope = None
        self.idx_had = None
        self.attn_sink = None
        # ERNIE additions (both layer kinds): o_gate = Linear(q_lora -> H * v_head_dim),
        # sigmoid gate multiplied into the o_proj input; vha_mix = precomputed (H, H) head
        # mixing matrix m = I + V @ U^T, applied on the head axis before the gate
        self.o_gate = o_gate
        self.vha_u = None
        self.vha_v = None
        self.vha_mix = None
        self.vha_mix_h = None
        if o_gate is not None:
            self.register_submodule(o_gate)


    @override
    def optimizer_targets(self):
        targets = super().optimizer_targets()
        if self.o_gate is not None:
            og = self.o_gate.optimizer_targets()
            if og:
                targets[0][0] = targets[0][0] + og
        return targets


    def load_local(self, device = None, **kwargs):
        super().load_local(device, **kwargs)
        device = device or self.device

        # Per-head sink logit, checkpoint name core_attention.softmax_offset (fp32 for kernels)
        stc = getattr(self.config, "stc", None)
        if stc is not None and self.attn_sink is None:
            sink = stc.get_tensor(
                f"{self.key}.core_attention.softmax_offset", device,
                no_defer = True, allow_bf16 = True, arena = False, optional = True,
            )
            if sink is None:
                sink = stc.get_tensor(
                    f"{self.key}.softmax_offset", device,
                    no_defer = True, allow_bf16 = True, arena = False, optional = True,
                )
            if sink is not None:
                self.attn_sink = sink.float().contiguous()
        if self.attn_sink is not None:
            self.sinks = self.attn_sink

        # VHA postmix: load raw U/V (kept for get_tensors() during conversion) and fold
        # m = I + V @ U^T (H, H) fp32 on device
        if stc is not None and self.vha_mix is None:
            u = stc.get_tensor(
                f"{self.key}.vha_postmix_U", device,
                no_defer = True, allow_bf16 = True, arena = False, optional = True,
            )
            v = stc.get_tensor(
                f"{self.key}.vha_postmix_V", device,
                no_defer = True, allow_bf16 = True, arena = False, optional = True,
            )
            if u is not None and v is not None:
                self.vha_u = u.contiguous()
                self.vha_v = v.contiguous()
                m = v.float() @ u.float().t()
                m = m + torch.eye(m.shape[0], dtype = torch.float, device = device)
                self.vha_mix = m.contiguous()
                self.vha_mix_h = self.vha_mix.half().contiguous()

        # Indexer rope: NEOX over the rope slice (the main rope is interleaved), plain
        # RoPE at rope_theta. head_dim = the rope slice width, matching the reference's
        # partial-rope semantics (a full rotation of the leading rotary dim)
        if self.indexer_rope_settings is not None:
            self.idx_rope = RoPE(device, self.indexer_rope_settings)

        # Orthonormal Hadamard on the indexer head dim
        if self.index_head_dim:
            from ..util.hadamard import get_hadamard_dt
            d = self.index_head_dim
            self.idx_had = get_hadamard_dt(d, device, torch.half, scale = d ** -0.5)


    @override
    def unload(self):
        super().unload()
        self.idx_rope = None
        self.idx_had = None
        self.attn_sink = None
        self.vha_u = None
        self.vha_v = None
        self.vha_mix = None
        self.vha_mix_h = None


    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.attn_sink is not None:
            t[f"{self.key}.core_attention.softmax_offset"] = self.attn_sink.contiguous()
        if self.vha_u is not None and self.vha_v is not None:
            t[f"{self.key}.vha_postmix_U"] = self.vha_u.contiguous()
            t[f"{self.key}.vha_postmix_V"] = self.vha_v.contiguous()
        return t


    def _indexer_rope_(self, x4, position, positions, position_ids, inv_freq):
        if self.idx_rope is None:
            return super()._indexer_rope_(x4, position, positions, position_ids, inv_freq)
        from ..ext import exllamav3_ext as ext
        if self.qk_rope_head_dim == 0:
            return
        rope = self.idx_rope
        v = x4[..., : self.qk_rope_head_dim]
        ext.rope(
            v, v, None, None,
            rope.inv_freq if inv_freq is None else inv_freq,
            position,
            positions.contiguous() if positions is not None else None,
            position_ids.contiguous() if position_ids is not None else None,
            int(rope.rope_settings.rope_style),
            rope.attn_factor,
            None, None, self.norm_eps, 0.0,
            rope.llama_4_scaling_beta, rope.llama_4_scaling_original,
            rope.rope_settings.rotate_dims, 0,
        )


    def _indexer_post_rope_(self, x4):
        if self.idx_had is None:
            return x4
        # (..., D_i) @ (D_i, D_i): the Sylvester Hadamard is symmetric, so no transpose
        shape = x4.shape
        xf = x4.reshape(-1, shape[-1])
        xf.copy_(torch.matmul(xf, self.idx_had).to(xf.dtype))
        return x4


    def project_q(self, x: torch.Tensor, params: dict, return_resid: bool = False):
        q, q_resid = super().project_q(x, params, return_resid = True)
        if self.o_gate is not None:
            params[f"ernie_o_gate:{self.key}"] = torch.sigmoid(
                self.o_gate.forward(q_resid, params, out_dtype = torch.half))
        return (q, q_resid) if return_resid else q


    def _out(self, o: torch.Tensor, params: dict) -> torch.Tensor:
        gate = params.pop(f"ernie_o_gate:{self.key}", None)
        if self.vha_mix is not None:
            shape = o.shape
            if o.dtype == torch.half and self.vha_mix_h is not None and o.numel() == self.num_q_heads * self.v_head_dim:
                o = torch.matmul(self.vha_mix_h, o.view(self.num_q_heads, self.v_head_dim)).view(shape)
            else:
                oh = o.view(*shape[:-1], self.num_q_heads, self.v_head_dim)
                # o[h] <- sum_g m[h, g] * o[g] on the head axis (commutes with the latent
                # unfold's per-head structure; applied before the gate and o_proj)
                m = self.vha_mix_h if (o.dtype == torch.half and self.vha_mix_h is not None) else self.vha_mix.to(oh.dtype)
                oh = torch.einsum("hg,...gd->...hd", m, oh)
                o = oh.reshape(shape)
        if gate is not None:
            o = o * gate.to(o.dtype)
        return self.o_proj.forward(o, params)


    def bc_mla_step(self, x, params, layer, block_table, cache_seqlens):
        if (self.sinks is not None or self.o_gate is not None or self.vha_mix is not None
                or self.index_window > 0 or self.idx_had is not None):
            return None
        return super().bc_mla_step(x, params, layer, block_table, cache_seqlens)


    def make_tp_allocation(self, options: dict):
        tpas = super().make_tp_allocation(options)
        if self.o_gate is not None:
            tpas[0].storage_to_split += self.o_gate.storage_size()
            tpas[0].recons_temp = max(tpas[0].recons_temp, self.o_gate.recons_size())
        return tpas


    def tp_export(self, plan, producer):
        e = super().tp_export(plan, producer)
        e["cls"] = Ernie5_5DSAAttention
        e["kwargs"]["index_window"] = self.index_window
        e["kwargs"]["indexer_rope_settings"] = self.indexer_rope_settings
        e["o_gate"] = self.o_gate.tp_export(plan, producer) if self.o_gate is not None else None
        e["attn_sink"] = producer.send(self.attn_sink) if self.attn_sink is not None else None
        e["vha_mix"] = producer.send(self.vha_mix) if self.vha_mix is not None else None
        return e


    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        kw = exported["kwargs"]
        key = kw["key"]
        device = local_context["device"]
        consumer = local_context["consumer"]
        first, last, unit = plan[key]
        assert unit == "heads"
        num_q_heads = last - first
        assert num_q_heads in (0, exported["num_q_heads"]), \
            "Ernie5_5DSAAttention runs whole on one device (allocation max_devices = 1)"

        def _import(name):
            e = exported.get(name)
            return e["cls"].tp_import(local_context, e, plan) if (e and num_q_heads) else None

        submodules = {name: _import(name) for name in MLAttention._tp_submodules}
        module = Ernie5_5DSAAttention(
            config = None,
            **kw,
            num_q_heads = num_q_heads,
            submodules = submodules,
            o_gate = _import("o_gate"),
        )
        module.device = device

        if num_q_heads:
            for name in MLAttention._tp_tensors:
                e = exported.get(name)
                setattr(module, name, consumer.recv(e, cuda = True) if e is not None else None)
            if exported.get("attn_sink") is not None:
                module.attn_sink = consumer.recv(exported["attn_sink"], cuda = True)
                module.sinks = module.attn_sink
            if exported.get("vha_mix") is not None:
                module.vha_mix = consumer.recv(exported["vha_mix"], cuda = True)
                module.vha_mix_h = module.vha_mix.half().contiguous()
            cache_layers = exported["cache_layers"]
            if len(cache_layers):
                module.has_split_cache = True
                for cl in cache_layers:
                    cli = cl["cls"](None, module, **cl["args"])
                    module.cache_layers.append(cli)
                    module.tp_cache_lookup[cl["args"]["cache_id"]] = cli

        if not kwargs.get("skip_reduction"):
            module.tp_reduce = True
            module.tp_owner = module.tp_single_owner(local_context, key)

        module.load_local(device)
        torch.cuda.synchronize()
        return module