from __future__ import annotations
from typing_extensions import override
import math
import torch
from ..model.config import Config
from ..util.tensor import get_for_device, to2
from ..ext import exllamav3_ext as ext
from . import Module, Linear

# Attention pieces of the Inkling2 family (reference: transformers models/inkling2, Inkling2ScaledL2Clip,
# Inkling2LogScale, Inkling2RelativePositionBias). There is no rotary embedding: position enters through a
# bias on the logits of the nearest keys, computed from the query's own hidden state, and through a scale on
# queries far into the context.


def query_positions(params: dict, bsz: int, seq_len: int, device: torch.device) -> torch.Tensor:
    """Absolute position of every query row, (bsz, seq_len), from whichever position argument the forward
    carries (see the attention modes in attn.py)"""
    position_ids = get_for_device(params, "position_ids", device, None)
    if position_ids is not None:
        return position_ids.long()
    steps = torch.arange(seq_len, device = device)
    positions = get_for_device(params, "positions", device, None)
    if positions is not None:
        return positions.long().view(-1, 1) + steps
    return (params.get("position", 0) + steps).view(1, -1).expand(bsz, -1)


def query_positions_cached(params: dict, bsz: int, seq_len: int, device: torch.device) -> torch.Tensor:
    """query_positions as one contiguous int64 tensor, built once per forward and device (the positions are
    read-only for the lifetime of params, as with get_for_device)"""
    cache = params.get("dev_cache")
    if cache is None:
        cache = params["dev_cache"] = {}
    k = ("query_positions", device, bsz, seq_len)
    pos = cache.get(k)
    if pos is None:
        pos = cache[k] = query_positions(params, bsz, seq_len, device).contiguous()
    return pos


class HeadClip(Module):
    """
    Per-head L2 clip, in place of a head norm: a vector longer than `threshold` is scaled down to it, shorter
    ones pass unchanged. Optionally preceded by a learned (heads, dim) scale, and followed by the log position
    scale tau = 1 + alpha * log(max((position + 1) / floor, 1)). Input (bsz, seq, heads, dim).
    """

    def __init__(
        self,
        config: Config | None,
        key: str,
        threshold: float,
        scaled: bool = False,
        log_alpha: float = 0.0,
        log_floor: int = 0,
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__(config, key, None)
        self.threshold = threshold
        self.scaled = scaled
        self.log_alpha = log_alpha
        self.log_floor = log_floor
        self.out_dtype = out_dtype
        self.scale = None
        self._numel = 0

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        if self.scaled:
            scale = self.config.stc.get_tensor(f"{self.key}.scale", device, allow_bf16 = True, no_defer = True)
            self._numel = scale.numel()
            self.scale = scale.float().contiguous()

    @override
    def unload(self):
        self.device = None
        self.scale = None

    @override
    def get_tensors(self):
        return {f"{self.key}.scale": self.scale.half().contiguous()} if self.scaled else {}

    @override
    def weights_numel(self):
        return self._numel

    def forward_reference(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        """Torch form, fp32: the reference for the kernel, and the path of a module on the CPU"""
        bsz, seq_len = x.shape[:2]
        x = x.float()
        if self.scale is not None:
            x = x * self.scale
        norm = torch.linalg.vector_norm(x, dim = -1, keepdim = True)
        x = x * (self.threshold / (norm + 1e-6)).clamp(max = 1.0)
        if self.log_alpha:
            pos = query_positions(params, bsz, seq_len, x.device)
            tau = 1.0 + self.log_alpha * torch.log(((pos + 1).float() / self.log_floor).clamp(min = 1.0))
            x = x * tau.view(pos.shape[0], seq_len, 1, 1)
        return x

    def clip(self, x: torch.Tensor, params: dict, bank: torch.Tensor | None = None) -> torch.Tensor:
        """One launch (ext.head_clip): scale, clip and position scale, fp16 out; with bank (dim, extent) the
        clipped vectors are projected through it, (bsz, seq, heads, extent)"""
        bsz, seq_len, heads, dim = x.shape
        if x.dtype not in (torch.half, torch.float):
            x = x.float()
        x = x.contiguous()
        out = torch.empty((bsz, seq_len, heads, bank.shape[1] if bank is not None else dim), dtype = torch.half, device = x.device)
        pos = query_positions_cached(params, bsz, seq_len, x.device) if self.log_alpha else None
        ext.head_clip(x, self.scale, pos, bank, out, self.threshold, log_alpha = self.log_alpha, log_floor = float(self.log_floor))
        return out

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        if not x.is_cuda:
            return to2(self.forward_reference(x, params), out_dtype, self.out_dtype)
        return to2(self.clip(x, params), out_dtype, self.out_dtype)

    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        return {
            "cls": HeadClip,
            "kwargs": {
                "key": self.key,
                "threshold": self.threshold,
                "scaled": self.scaled,
                "log_alpha": self.log_alpha,
                "log_floor": self.log_floor,
                "out_dtype": self.out_dtype,
            },
            "scale": producer.send(self.scale),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        return HeadClip.tp_import_split(local_context, exported, plan, None)

    @staticmethod
    def tp_import_split(local_context, exported, plan, split):
        """split: (first, last) heads, None for all of them"""
        module = HeadClip(config = None, **exported["kwargs"])
        module.device = local_context["device"]
        scale = local_context["consumer"].recv(exported["scale"], cuda = True)
        if scale is not None and split is not None:
            # One row of scales per head
            first, last = split
            scale = scale.view(-1, scale.shape[-1])[first : last].contiguous()
        module.scale = scale
        return module


# Rows above which the bias table is a matrix product; decode-sized steps take ext.head_clip's bank projection,
# one launch with the clip
PRODUCT_MIN_SEQ_LEN = 16


class RelativeBias(Module):
    """
    Query-conditioned relative position bias. A projection of the query's hidden state gives each head a
    small state (d_rel wide, clipped like the queries), which mixes a trained bank of bias-over-distance
    profiles into one bias per backward distance: (bsz, seq, heads, extent), entry d for the key d positions
    back. Keys further back than the extent get none. Nothing is stored per key.

    Tensor-parallel: split by query head with the attention module it belongs to (tp_import_split). The bank is
    shared by the heads and goes to every rank that has any.
    """

    def __init__(
        self,
        config: Config | None,
        key: str,
        hidden_size: int,
        num_heads: int,
        d_rel: int,
        extent: int,
        clip: HeadClip,
        key_proj: str | None = None,
        key_bank: str | None = None,
        qmap: str | None = None,
        select_hq_bits: int = 0,
        qbits_key: str = "bits",
        proj: Linear | Module | None = None,
    ):
        super().__init__(config, key, None)
        self.num_heads = num_heads
        self.d_rel = d_rel
        self.extent = extent
        self.proj = proj or Linear(
            config,
            f"{key}.{key_proj}",
            hidden_size,
            num_heads * d_rel,
            qmap = qmap,
            out_dtype = torch.half,
            select_hq_bits = select_hq_bits,
            qbits_key = qbits_key,
        )
        # First of this module's states in the projection's output: a tensor-parallel shard's projection is cut
        # on 128-channel blocks, which may start ahead of its first head
        self.proj_first = 0
        self.clip = clip
        self.register_submodule(self.proj)
        self.register_submodule(self.clip)
        self.key_bank = f"{key}.{key_bank}" if key_bank else None
        self.bank = None
        self.bank_half = None
        self.bank_rev = None

    @override
    def optimizer_targets(self):
        return self.proj.optimizer_targets()

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        bank = self.config.stc.get_tensor(self.key_bank, device, allow_bf16 = True, no_defer = True)
        assert tuple(bank.shape) == (self.d_rel, self.extent), f"{self.key_bank}: unexpected shape {tuple(bank.shape)}"
        self.bank = bank.float().contiguous()
        self.bank_half = self.bank.half().contiguous()
        self.bank_rev = self.bank_half.flip(-1).contiguous()

    @override
    def unload(self):
        super().unload()
        self.bank = None
        self.bank_half = None
        self.bank_rev = None

    @override
    def get_tensors(self):
        return {self.key_bank: self.bank.half().contiguous()}

    @override
    def weights_numel(self):
        return super().weights_numel() + self.d_rel * self.extent

    def forward_factored(self, x: torch.Tensor, params: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Clipped relative states (bsz, seq, heads, d_rel) fp16 alongside (bank_half, bank_rev), letting
        the attention kernels compute the bias on the fly without materializing the (bsz, seq, heads, extent) table."""
        bsz, seq_len, _ = x.shape
        states = self.proj.forward(x, params)[..., self.proj_first : self.proj_first + self.num_heads * self.d_rel]
        states = states.view(bsz, seq_len, self.num_heads, self.d_rel)
        r_states = self.clip.clip(states, params)
        return r_states, self.bank_half, self.bank_rev

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        states = self.proj.forward(x, params)[..., self.proj_first : self.proj_first + self.num_heads * self.d_rel]
        states = states.view(bsz, seq_len, self.num_heads, self.d_rel)
        if not states.is_cuda:
            return torch.matmul(self.clip.forward_reference(states, params), self.bank).to(out_dtype or torch.half)
        if seq_len > PRODUCT_MIN_SEQ_LEN:
            # A chunk's table as one matrix product of the clipped states with the bank
            table = torch.matmul(self.clip.clip(states, params).view(-1, self.d_rel), self.bank_half)
            return to2(table.view(bsz, seq_len, self.num_heads, self.extent), out_dtype)
        return to2(self.clip.clip(states, params, bank = self.bank), out_dtype)

    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        return {
            "cls": RelativeBias,
            "kwargs": {
                "key": self.key,
                "hidden_size": self.proj.in_features,
                "d_rel": self.d_rel,
                "extent": self.extent,
            },
            "proj": self.proj.tp_export(plan, producer),
            "clip": self.clip.tp_export(plan, producer),
            "bank": producer.send(self.bank),
            "device": self.device,
        }

    @staticmethod
    def tp_import_split(local_context, exported, plan, split):
        """split: (first, last) query heads"""
        first, last = split
        d_rel = exported["kwargs"]["d_rel"]
        # EXL3 tensors split on 128-channel boundaries, and a head's d_rel states need not end on one: the rank
        # takes the blocks its heads' states fall in
        lo = first * d_rel // 128 * 128
        hi = min(-(-last * d_rel // 128) * 128, exported["proj"]["kwargs"]["out_features"])
        module = RelativeBias(
            config = None,
            **exported["kwargs"],
            num_heads = last - first,
            clip = exported["clip"]["cls"].tp_import_split(local_context, exported["clip"], plan, split),
            proj = exported["proj"]["cls"].tp_import_split(local_context, exported["proj"], plan, (True, lo, hi)),
        )
        module.proj_first = first * d_rel - lo
        module.device = local_context["device"]
        module.bank = local_context["consumer"].recv(exported["bank"], cuda = True)
        module.bank_half = module.bank.half().contiguous()
        module.bank_rev = module.bank_half.flip(-1).contiguous()
        return module
