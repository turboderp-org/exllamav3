from __future__ import annotations
from typing_extensions import override
import os
import torch
from ..model.config import Config
from ..util.device_copy import host_to_device
from ..util.rope import RopeSettings, RoPE
from ..util.tensor import get_for_device, to2, g_tensor_cache
from . import Module, Linear, RMSNorm, LayerNorm
from .linear import has_runtime_lora, lora_graphed, lora_epoch
from ..constants import PAGE_SIZE
from .attention_fn.triton_paged import paged_attn_triton_decode, paged_attn_triton_prefill
from .attention_fn.bc_attn import bc_attn_enable as _bc_attn_enable, build_bc_swa, split_form, step_extras as _bc_step_extras, MAX_BSZ as _bc_max_bsz, MAX_QLEN as _bc_max_qlen, decode_slot_ok as _bc_slot_ok
from .multilinear import MultiLinear, SlicedMultiLinear
from ..ext import exllamav3_ext as ext
from ..util.backend import QKV_SLICE
from ..cache import Cache
from ..cache.recurrent import (
    mp_cache_recurrent_stash,
    mp_cache_recurrent_unstash,
    mp_cache_recurrent_clear,
    new_checkpoint_handle,
)
from ..model.model_tp_alloc import TPAllocation
from ..util import profile_opt
from ..cache.recurrent import host_copy
from .short_conv import assign_conv_tails, make_tail_bank, tail_bank_tp_stash_spec, mp_cache_short_conv_recurrent_rewind

# Sliced Q/K/V(/G) projection bundle at decode (see attn.py); EXL3_QKV_SLICE=0 disables it
# (off by default on ROCm: the RDNA multi-matrix GEMVs do not take sliced bundles, which would fall back to
# the cooperative GEMM)
_qkv_slice_enable = QKV_SLICE
# Prefill internal sub-chunk size (tokens across batch) for cached causal sliding-window
# attention, bounding Q/K/V/G/O scratch on large chunks with zero extra KV traffic; 0 disables
_swa_sub_chunk = int(os.environ.get("EXL3_PREFILL_SUB_CHUNK", "4096"))


class SWAExportedState:
    """Lightweight stand-in for an SWAState in TP worker processes: carries the fields the module
    reads during a forward plus the wshift it writes, which the parent reads back after the pass
    (the pseudo worker for the output device shares the parent's address space)"""

    exported = True

    def __init__(self, cache: int, slot: int, position: int, window_beg: int):
        self.cache = cache
        self.slot = slot
        self.position = position
        self.window_beg = window_beg
        self.wshift = 0

class SWAState:

    exported = False

    # The state ring stores at least one page of history before the attention window at all times (kv_state_size
    # rounds window + overprocessing up to whole pages), so in-place rollback of at least this many tokens is
    # always possible
    guaranteed_rollback = PAGE_SIZE

    # The checkpoint for the last page boundary of a job comes from rolling the ring back when the job ends
    stash_by_rollback = True

    def __init__(
        self,
        cache: Cache,
        slot: int,
        position: int,
        clear: bool = True,
        stashed: dict = None,
        test_state: bool = False,
    ):
        assert test_state or position == 0 or stashed is not None, \
            "State must be new, restored from checkpoint or marked as a test state."

        self.slot = slot
        self.position = position
        self.cache = cache
        self.last_history = 0
        self.window_beg = position // PAGE_SIZE * PAGE_SIZE
        self.wshift = 0

        if stashed is not None:
            self.unstash(stashed)

        self.checkpoint_size = sum(
            l.get_checkpoint_size()
            for l in self.cache.get_all_recurrent_layers().values()
        )


    def free(self):
        self.cache.release_state(self)


    def rewind(self, num_tokens: int):
        assert num_tokens <= self.position - self.window_beg
        self.position -= num_tokens
        self.last_history = 0


    def rollback_capacity(self):
        """
        Number of tokens the state can rewind in place. K/V for all positions from window_beg are still stored in
        the ring, so rewinding is just moving the position back; overwritten future slots don't matter.
        """
        return self.position - self.window_beg


    def can_stash_at(self, position: int) -> bool:
        """Whether rolling back to position leaves every layer's attention window for it in the ring"""
        if not 0 <= self.position - position <= self.rollback_capacity():
            return False
        cache_pos = position - self.window_beg
        return all(
            cache_pos >= min(l.module.sliding_window, position)
            for l in self.cache.get_all_recurrent_layers().values()
        )


    def stash_header(self):
        return {
            "position": self.position,
            "checkpoint_size": self.checkpoint_size,
            "window_beg": self.window_beg,
        }


    def stash_layers(self, layers: dict):
        cache_pos = self.position - self.window_beg
        return {k: l.stash(self.slot, cache_pos) for k, l in layers.items()}


    def stash(self):
        stashed = self.stash_header()
        cache_pos = self.position - self.window_beg
        if not self.cache.model.loaded_tp:
            stashed.update(self.stash_layers(self.cache.get_all_recurrent_layers()))
        else:
            cp_handle = new_checkpoint_handle()
            self.cache.model.tp_dispatch_all(mp_cache_recurrent_stash, (id(self.cache), cp_handle, self.slot, cache_pos))
            stashed["tp_handle"] = cp_handle
        return stashed


    def unstash(self, stashed: dict):
        assert self.position == stashed["position"]
        self.window_beg = stashed["window_beg"]
        cache_pos = self.position - self.window_beg
        if not self.cache.model.loaded_tp:
            for k, l in self.cache.get_all_recurrent_layers().items():
                l.unstash(self.slot, stashed[k], cache_pos)
        else:
            cp_handle = stashed["tp_handle"]
            self.cache.model.tp_dispatch_all(mp_cache_recurrent_unstash, (id(self.cache), cp_handle, self.slot, cache_pos))


    def post_advance(self):
        self.window_beg += self.wshift


    def tp_export(self):
        return SWAExportedState(
            cache = id(self.cache),
            slot = self.slot,
            position = self.position,
            window_beg = self.window_beg,
        )


    def tp_readback(self, exported: SWAExportedState):
        # The forward pass decides the per-step window shift; under TP it runs on the exported
        # handle (in the parent's address space via the output device's pseudo worker), and
        # post_advance() applies the shift parent-side afterwards
        self.wshift = exported.wshift


    def reset(self):
        self.position = 0
        self.window_beg = 0
        self.wshift = 0

class SWATailState(SWAState):
    """
    Job-level state of a model whose layers also carry conv tails (ConvTailBank), on sliding-window layers
    next to the ring and on paged layers alone (TailLayerState). The rings still roll back in place; the tails
    only hold what a speculative pass recorded, so the state as a whole settles and rewinds like ShortConvState
    and anything further back goes through a checkpoint.
    """

    guaranteed_rollback = 0
    stash_by_rollback = False

    def __init__(self, cache: Cache, slot: int, position: int, clear: bool = True, stashed: dict = None,
                 test_state: bool = False):
        if clear and stashed is None:
            if not cache.model.loaded_tp:
                for l in cache.get_all_recurrent_layers().values():
                    l.clear(slot)
            else:
                cache.model.tp_dispatch_all(mp_cache_recurrent_clear, (id(cache), slot))
        super().__init__(cache, slot, position, clear = clear, stashed = stashed, test_state = test_state)

    def rewind(self, num_tokens: int):
        if not self.cache.model.loaded_tp:
            # One launch per device for the tails of every layer (as GDNState does for its conv states)
            jobs = {}
            for l in self.cache.get_all_recurrent_layers().values():
                job = l.tails.rewind_job(self.slot, self.last_history, num_tokens) if l.tails else None
                if job is not None:
                    jobs.setdefault(torch.device(l.device).index, []).append(job)
            for device_index, device_jobs in jobs.items():
                ext.batched_conv_rewind(device_jobs, device_index)
        else:
            self.cache.model.tp_dispatch_all(
                mp_cache_short_conv_recurrent_rewind,
                (id(self.cache), self.slot, self.last_history, num_tokens)
            )
        super().rewind(num_tokens)

    def rollback_capacity(self):
        # Only a rewind right after a pass that recorded history is possible (ShortConvState)
        return 0


class SWALayerState:

    def __init__(
        self,
        module: SlidingAttention,
        max_batch_size: int,
        max_history: int,
        cache_id: int,
    ):
        assert module.kv_state_size % 256 == 0
        self.module = module
        self.k_state = torch.empty(
            (max_batch_size, module.kv_state_size, module.num_kv_heads, module.head_dim),
            dtype = torch.half,
            device = "meta"
        )
        self.v_state = torch.empty(
            (max_batch_size, module.kv_state_size, module.num_kv_heads, module.head_dim),
            dtype = torch.half,
            device = "meta"
        )
        self.device = None
        self.max_history = max_history
        self.max_batch_size = max_batch_size
        self.cache_id = cache_id
        # Tails of the layer's causal convolutions, when it has any (see ConvTailBank)
        self.tails = make_tail_bank(module, max_batch_size, max_history)


    def get_checkpoint_size(self):
        return (
            self.module.sliding_window * self.module.num_kv_heads * self.module.head_dim * 2 +
            self.module.sliding_window * self.module.num_kv_heads * self.module.head_dim * 2 +
            (self.tails.checkpoint_size() if self.tails else 0)
        )


    def storage_size(self):
        return sum(t.numel() * t.element_size() for t in (self.k_state, self.v_state)) + \
            (self.tails.storage_size() if self.tails else 0)


    def tp_export(self, plan):
        return {
            "cls": SWALayerState,
            "args": {
                "cache_id": self.cache_id,
                "max_history": self.max_history,
                "max_batch_size": self.max_batch_size,
            }
        }


    def alloc(self, device):
        self.k_state = torch.zeros_like(self.k_state, device = device)
        self.v_state = torch.zeros_like(self.v_state, device = device)
        if self.tails:
            self.tails.alloc(device)
        self.device = device


    def free(self):
        self.k_state = torch.empty_like(self.k_state, device = "meta")
        self.v_state = torch.empty_like(self.v_state, device = "meta")
        if self.tails:
            self.tails.free()
        self.device = None


    def clear(self, idx: int):
        if self.tails:
            self.tails.clear(idx)


    def get_state_tensors(self):
        return (
            self.k_state,
            self.v_state,
        )


    def rewind(self, slot: int, last_history: int, num_tokens: int):
        if self.tails:
            self.tails.rewind(slot, last_history, num_tokens)


    def stash(self, slot, cache_pos):
        # The window ends at the state's ring row, which sits short of the ring's end after a rollback across a
        # shift
        b = cache_pos
        a = max(0, b - self.module.sliding_window)
        stashed = (
            host_copy(self.k_state[slot, a:b]),
            host_copy(self.v_state[slot, a:b])
        )
        return stashed + (self.tails.stash(slot),) if self.tails else stashed


    def tp_stash_pieces(self):
        """Disk tier checkpoint layout: both window slices are split by kv head (dim 1 of the stashed rows),
        followed by the conv tail bank if present."""
        m = self.module
        first = getattr(m, "tp_kv_first", None)
        if first is None:
            return [None, None] + ([None] if self.tails else [])
        pieces = [(0, m.num_kv_heads, first)] if m.num_kv_heads else []
        out = [
            {"dim": 1, "total": m.tp_kv_total, "pieces": pieces},
            {"dim": 1, "total": m.tp_kv_total, "pieces": list(pieces)},
        ]
        if self.tails:
            out.append(tail_bank_tp_stash_spec(m))
        return out


    def unstash(self, slot, stashed, cache_pos):
        b = cache_pos
        a = max(0, b - self.module.sliding_window)
        k, v = stashed[:2]
        if self.tails:
            self.tails.unstash(slot, stashed[2])
        self.k_state[slot].zero_()
        self.v_state[slot].zero_()
        self.k_state[slot, a:b].copy_(k)
        self.v_state[slot, a:b].copy_(v)


class SlidingAttention(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        hidden_size: int,
        head_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        rope_settings: RopeSettings | None,
        v_head_dim: int | None = None,
        sm_scale: float | None = None,
        key_q: str | None = None,
        key_k: str | None = None,
        key_v: str | None = None,
        key_fused_qkv: str | None = None,
        key_o: str | None = None,
        key_g: str | None = None,
        key_sinks: str | None = None,
        qmap: str | None = None,
        out_dtype: torch.dtype | None = None,
        sliding_window: int = -1,
        sliding_window_overp: int = 2 * PAGE_SIZE,
        window_right: int = 0,
        logit_softcapping: float = 0.0,
        q_norm: RMSNorm | LayerNorm | None = None,
        k_norm: RMSNorm | LayerNorm | None = None,
        v_norm: RMSNorm | LayerNorm | None = None,
        q_proj: Linear | Module | None = None,
        k_proj: Linear | Module | None = None,
        v_proj: Linear | Module | None = None,
        o_proj: Linear | Module | None = None,
        g_proj: Linear | Module | None = None,
        full_gate: bool = False,
        gate_softplus: bool = False,
        transpose_qkv: bool = True,
        select_hq_bits: int = 0,
        qbits_key: str = "bits",
        k_conv: Module | None = None,
        v_conv: Module | None = None,
        rel_bias: Module | None = None,
        sink_proj: Linear | None = None,
        conv_tails: list | None = None,
    ):
        super().__init__(config, key, None)
        assert sliding_window > 0
        assert not gate_softplus or not full_gate, \
            "SlidingAttention: gate_softplus is only implemented for the headwise gate"

        self.q_priority = 2 + select_hq_bits
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        # Asymmetric V head dim (MiMo-V2: QK 192, V 128), mirroring Attention. The window ring,
        # the paged-attention kernels and the block tables all carry a single head dim, so V is
        # stored at head_dim with its top head_dim - v_head_dim lanes zero-filled by the loader
        # and trimmed back off in project_o, which keeps o_proj sized on v_head_dim.
        self.v_head_dim = v_head_dim if v_head_dim is not None else head_dim
        assert self.v_head_dim <= head_dim, "SlidingAttention: v_head_dim > head_dim is not supported"
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.gqa = (num_q_heads != num_kv_heads)
        self.sm_scale = sm_scale or self.head_dim ** (-0.5)
        self.rope_settings = rope_settings
        self.rope = None
        self.out_dtype = out_dtype
        self.sliding_window = sliding_window
        self.sliding_window_overp = sliding_window_overp
        # Keys ahead of the query a row may see (block-diffusion drafters attend bidirectionally
        # within their block); the block's rows are appended to the ring before the step runs
        self.window_right = window_right
        # The state buffer holds the window plus overprovisioned history so speculative decoding can
        # roll back rejected drafts without recompute; the shift logic drops up to a page at a time,
        # so round UP to whole pages to preserve at least the requested slack after a shift
        self.kv_state_size = -(-(sliding_window + sliding_window_overp) // PAGE_SIZE) * PAGE_SIZE
        self.logit_softcapping = logit_softcapping
        self.full_gate = full_gate
        self.gate_softplus = gate_softplus
        self.bt_cache = {}

        # Set before the zero-heads early return: forward()/unload() and the TP import touch these
        # on ranks that hold none of this layer's heads
        self.multi_kv = None
        self.multi_qg = None
        self.q_norm_tensor = None
        self.k_norm_tensor = None
        self.has_split_cache = False
        self.prealloc_qgh_1 = None
        self.prealloc_qg_1 = None
        self.prealloc_kvh_1 = None
        self.prealloc_kv_1 = None
        self.multi_qkv = None
        self.multi_qkv_bc = None
        self.prealloc_qkvh_1 = None
        self.prealloc_qkv_out_1 = None
        self.prealloc_qkv_cptrs_1 = None
        self.prealloc_qkv_carrier = None
        self.recurrent_layers = []
        self.tp_recurrent_lookup = {}
        self.tp_reduce = False
        self.bc_attn = {}
        self.headwise_gate = False
        # Runtime LoRA routing, refreshed when an adapter is attached or detached (_lora_refresh)
        self._lora_epoch = -1
        self._lora_qkvg = self._lora_qg = self._lora_kv = False
        self._lora_bc = True
        self.g_proj = None
        self.key_sinks = key_sinks
        self.sinks = None
        # Inkling2 family, as in Attention: key / value convolutions, relative bias and projected sinks, and
        # (bsz, seq, 3, hidden) inputs. conv_tails: every CausalConv of this layer; their tails ride in this
        # module's layer state next to the ring (SWALayerState.tails)
        self.k_conv = k_conv
        self.v_conv = v_conv
        self.rel_bias = rel_bias
        self.sink_proj = sink_proj
        assert (k_conv is None) == (v_conv is None)
        assert sink_proj is None or key_sinks is None, "SlidingAttention: learned and projected sinks are exclusive"
        for m in (k_conv, v_conv, rel_bias, sink_proj):
            self.register_submodule(m)
        self.conv_tails = assign_conv_tails(conv_tails, self.tp_recurrent_lookup)

        if self.num_kv_heads == 0:
            if self.conv_tails:
                self.caps.update({"recurrent_cache": True})
                self.layer_state_cls = SWALayerState
            return

        # Create q, k, v projections
        if key_fused_qkv:
            assert not (q_proj is not None or k_proj is not None or v_proj is not None), \
                "SlidingAttention: fused QKV tensor is not supported with pre-made projections"
            fkey = f"{key}.{key_fused_qkv}"
            frange_q = (0, num_q_heads * head_dim)
            frange_k = (frange_q[1], frange_q[1] + num_kv_heads * head_dim)
            frange_v = (frange_k[1], frange_k[1] + num_kv_heads * head_dim)
        else:
            fkey, frange_q, frange_k, frange_v = None, None, None, None

        if key_q or frange_q:
            f = 1
            self.q_proj = Linear(
                config,
                f"{key}.{key_q}" if key_q else f"{key}.q_proj",
                hidden_size,
                num_q_heads * head_dim * f,
                qmap = qmap + ".input" if qmap is not None else None,
                fkey = fkey,
                frange = frange_q,
                select_hq_bits = select_hq_bits,
                qgroup = key + ".qkv",
                ftranspose_after_load = transpose_qkv,
                trim_padded_out = True,
                qbits_key = qbits_key,
            )
            self.register_submodule(self.q_proj)
        else:
            assert q_proj
            self.q_proj = q_proj
            self.register_submodule(self.q_proj)

        if key_k or frange_k:
            self.k_proj = Linear(
                config,
                f"{key}.{key_k}" if key_k else f"{key}.k_proj",
                hidden_size,
                num_kv_heads * head_dim,
                qmap =  qmap + ".input" if qmap is not None else None,
                fkey = fkey,
                frange = frange_k,
                select_hq_bits = select_hq_bits,
                qgroup = key + ".qkv",
                ftranspose_after_load = transpose_qkv,
                trim_padded_out = True,
                qbits_key = qbits_key,
            )
            self.v_proj = Linear(
                config,
                f"{key}.{key_v}" if key_v else f"{key}.v_proj",
                hidden_size,
                num_kv_heads * head_dim,
                qmap =  qmap + ".input" if qmap is not None else None,
                fkey = fkey,
                frange = frange_v,
                select_hq_bits = select_hq_bits,
                qgroup = key + ".qkv",
                ftranspose_after_load = transpose_qkv,
                trim_padded_out = True,
                qbits_key = qbits_key,
            )
            self.register_submodule(self.k_proj)
            self.register_submodule(self.v_proj)
        else:
            assert k_proj and v_proj
            self.k_proj = k_proj
            self.v_proj = v_proj
            self.register_submodule(self.k_proj)
            self.register_submodule(self.v_proj)

        # Create o proj
        if key_o:
            self.o_proj = Linear(
                config,
                f"{key}.{key_o}",
                num_q_heads * self.v_head_dim,
                hidden_size,
                qmap =  qmap + ".o" if qmap is not None else None,
                out_dtype = out_dtype,
                select_hq_bits = select_hq_bits,
                qbits_key = qbits_key,
                qgroup = key + ".o" if qmap is not None else None,
                trim_padded_out = True,
            )
            self.register_submodule(self.o_proj)
        else:
            assert o_proj
            self.o_proj = o_proj
            self.register_submodule(self.o_proj)

        # Register q/k norms
        if q_norm:
            assert k_norm, "Must have both Q and K norms, or neither"
            self.q_norm = q_norm
            self.k_norm = k_norm
            self.register_submodule(self.q_norm)
            self.register_submodule(self.k_norm)
            if isinstance(q_norm, RMSNorm):
                self.norm_eps = q_norm.rms_norm_eps
                self.norm_constant_bias = q_norm.constant_bias
                assert self.norm_eps == k_norm.rms_norm_eps
            else:
                self.norm_eps = getattr(q_norm, "layernorm_eps", 1e-6)
                self.norm_constant_bias = 0.0
        else:
            self.q_norm = None
            self.k_norm = None
            self.norm_eps = 1e-6
            self.norm_constant_bias = 0.0

        # Register v norm
        if v_norm:
            self.v_norm = v_norm
            self.register_submodule(self.v_norm)
        else:
            self.v_norm = None

        # Register headwise gate
        if key_g:
            gate_features = num_q_heads * head_dim if full_gate else num_q_heads
            _qmap = ".input" if full_gate else None
            self.g_proj = Linear(
                config,
                f"{key}.{key_g}",
                hidden_size,
                gate_features,
                qmap = _qmap,
                out_dtype = torch.half,
                pad_to = 1,
                select_hq_bits = select_hq_bits,
                qbits_key = qbits_key,
            )
            self.headwise_gate = not full_gate
            self.register_submodule(self.g_proj)
        else:
            if g_proj:
                self.g_proj = g_proj
                self.headwise_gate = not full_gate
                self.register_submodule(self.g_proj)
            else:
                self.g_proj = None
                self.headwise_gate = False

        self.caps.update({
            "recurrent_cache": True,
            "sliding_window_overp": sliding_window_overp
        })
        self.layer_state_cls = SWALayerState


    @override
    def optimizer_targets(self):
        q = self.q_proj.optimizer_targets()
        k = self.k_proj.optimizer_targets()
        v = self.v_proj.optimizer_targets()
        o = self.o_proj.optimizer_targets()
        if self.rel_bias is not None:
            q = q + self.rel_bias.optimizer_targets()
        return [[q, k + v, o]]


    def load_local(self, device, **kwargs):

        # Recurrent states (may exist on a 0-head TP rank via block-level site convs)
        for rl in self.recurrent_layers:
            rl.alloc(device)

        if self.num_kv_heads == 0:
            return

        if self.rope_settings:
            self.rope = RoPE(
                device,
                self.rope_settings,
            )

        if self.key_sinks:
            self.sinks = self.config.stc.get_tensor(
                f"{self.key}.{self.key_sinks}", device, no_defer = True
            ).float().contiguous()

        # Test if K and V proj can be fused
        if (
            not self.config.infer_params.no_reconstruct and
            device != torch.device("cpu") and
            self.k_proj.quant_type == "exl3" and
            self.v_proj.quant_type == "exl3" and
            self.k_proj.out_features == self.v_proj.out_features and
            self.k_proj.inner.K == self.v_proj.inner.K and
            self.k_proj.inner.bias is None and
            self.v_proj.inner.bias is None and
            self.config.infer_params.use_mgemm(
                self.k_proj.inner.K, self.k_proj.out_features,
                self.k_proj.inner.mul1 and self.v_proj.inner.mul1,
                device,
            )
        ):
            self.multi_kv = MultiLinear(self. device, [self.k_proj, self.v_proj])
            # Staging buffers span the padded K, not hidden_size (see attn.py)
            self.prealloc_kvh_1 = g_tensor_cache.get(device, (2, 1, self.k_proj.in_features), torch.half, "kvh_1")
            self.prealloc_kv_1 = g_tensor_cache.get(device, (2, 1, self.num_kv_heads * self.head_dim), torch.half, "kv_1")

        # Test if Q and G proj can be fused
        if (
            not self.config.infer_params.no_reconstruct and
            self.g_proj is not None and
            device != torch.device("cpu") and
            self.q_proj.quant_type == "exl3" and
            self.g_proj.quant_type == "exl3" and
            self.q_proj.out_features == self.g_proj.out_features and
            self.q_proj.inner.K == self.g_proj.inner.K and
            self.q_proj.inner.bias is None and
            self.g_proj.inner.bias is None and
            self.config.infer_params.use_mgemm(
                self.q_proj.inner.K, self.q_proj.out_features,
                self.q_proj.inner.mul1 and self.g_proj.inner.mul1,
                device,
            )
        ):
            self.multi_qg = MultiLinear(self. device, [self.q_proj, self.g_proj])
            self.prealloc_qgh_1 = g_tensor_cache.get(device, (2, 1, self.q_proj.in_features), torch.half, "qgh_1")
            self.prealloc_qg_1 = g_tensor_cache.get(device, (2, 1, self.num_q_heads * self.head_dim), torch.half, "qg_1")

        # Sliced Q/K/V(/G) bundle: all attention projections as one launch of equal-width column
        # slices (SlicedMultiLinear, see attn.py). Takes precedence over the pairwise bundles at
        # decode. A gate projection must ride along (full, quantized, same K) or there is no bundle
        self.multi_qkv = None
        self.multi_qkv_bc = None
        gate_ok = self.g_proj is None or (
            self.full_gate and self.g_proj.quant_type == "exl3" and self.g_proj.inner.bias is None
        )
        if (
            _qkv_slice_enable and
            not self.config.infer_params.no_reconstruct and
            device != torch.device("cpu") and
            gate_ok and
            all(p.quant_type == "exl3" and p.inner.bias is None for p in (self.q_proj, self.k_proj, self.v_proj)) and
            all(p.inner.K == self.q_proj.inner.K for p in (self.k_proj, self.v_proj)) and
            all(p.in_features == self.q_proj.in_features for p in (self.k_proj, self.v_proj))
        ):
            linears = [self.q_proj, self.k_proj, self.v_proj] + ([self.g_proj] if self.g_proj is not None else [])
            try:
                self.multi_qkv = SlicedMultiLinear(self.device, linears)
            except (ValueError, AssertionError):
                self.multi_qkv = None
            # The unfusing policy (int8 GEMV vs batched MGEMM) judges whether a matrix is wide
            # enough to fill the GPU on its own: for the bundle that is a slice, not the widest
            # projection, since equal-width slices are what restore utilization
            if self.multi_qkv is not None and not self.config.infer_params.use_mgemm(
                self.multi_qkv.K, self.multi_qkv.width, self.multi_qkv.mul1, device,
            ):
                self.multi_qkv = None
            # The graph path's bundle takes the relative-state projection along, as one more, narrower slice
            self.multi_qkv_bc = self.multi_qkv
            rel = getattr(self.rel_bias, "proj", None)
            if self.multi_qkv is not None and rel is not None and rel.quant_type == "exl3":
                try:
                    self.multi_qkv_bc = SlicedMultiLinear(self.device, linears, extra = [rel])
                except (ValueError, AssertionError):
                    pass
        if self.multi_qkv is not None:
            mq = self.multi_qkv
            n_q, n_kv = self.num_q_heads * self.head_dim, self.num_kv_heads * self.head_dim
            self.prealloc_qkvh_1 = g_tensor_cache.get(device, (mq.num_src, 1, self.q_proj.in_features), torch.half, "qkvh_1")
            qg_1 = g_tensor_cache.get(device, (2, 1, n_q), torch.half, "qg_1")
            kv_1 = g_tensor_cache.get(device, (2, 1, n_kv), torch.half, "kv_1")
            outs = [qg_1[0], kv_1[0], kv_1[1]] + ([qg_1[1]] if self.g_proj is not None else [])
            self.prealloc_qkv_out_1 = (qg_1, kv_1)
            self.prealloc_qkv_cptrs_1 = mq.c_ptrs(outs)
            self.prealloc_qkv_carrier = g_tensor_cache.get(device, (mq.num_slices, 1, mq.width), torch.half, "qkvc_1")

        # Head norm
        if self.q_norm and isinstance(self.q_norm, RMSNorm) and not self.q_norm.span_heads:
            if self.q_norm.unweighted:
                # Unweighted head norm == weighted norm with all-ones scale; synthesize the weight so
                # the fused rope+norm kernel and the BC graph path still apply
                ones = torch.ones(self.head_dim, dtype = torch.half, device = device)
                self.q_norm_tensor = ones
                self.k_norm_tensor = ones
            else:
                self.q_norm_tensor = self.q_norm.weight.data
                self.k_norm_tensor = self.k_norm.weight.data



    @override
    def load(self, device: torch.Device, **kwargs):
        super().load(device, **kwargs)
        self.load_local(device, **kwargs)


    @override
    def unload(self):
        super().unload()

        for rl in self.recurrent_layers:
            rl.free()
        self.bc_attn = {}
        self.rope = None
        self.sinks = None

        if self.multi_kv is not None:
            self.multi_kv.unload()
            self.multi_kv = None

        if self.multi_qg is not None:
            self.multi_qg.unload()
            self.multi_qg = None

        self.q_norm_tensor = None
        self.k_norm_tensor = None

        self.prealloc_qgh_1 = None
        self.prealloc_qg_1 = None
        self.prealloc_kvh_1 = None
        self.prealloc_kv_1 = None
        self.multi_qkv = None
        self.multi_qkv_bc = None
        self.prealloc_qkvh_1 = None
        self.prealloc_qkv_out_1 = None
        self.prealloc_qkv_cptrs_1 = None
        self.prealloc_qkv_carrier = None
        self.bt_cache = {}


    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.sinks is not None:
            # bf16 -> fp16 is exact at sink-logit magnitudes; stored as loaded
            t[f"{self.key}.{self.key_sinks}"] = self.sinks.half().contiguous()
        return t


    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        if self.num_kv_heads == 0:
            x = x[0] if isinstance(x, tuple) else x[:, :, 0] if x.dim() == 4 else x
            x = torch.zeros_like(x, dtype = self.out_dtype)
            if self.tp_reduce:
                self.tp_collect(params["backend"], x, False)
        else:
            if self._lora_epoch != lora_epoch.value:
                self._lora_refresh()
            if not isinstance(x, tuple) and x.dim() == 4:
                # Separate query, key and value inputs, (bsz, seq, 3, hidden): one contiguous tensor each
                x = tuple(t.contiguous() for t in x.unbind(2))
            bsz, seqlen = (x[0] if isinstance(x, tuple) else x).shape[:2]
            attn_mode = params.get("attn_mode", "flash_attn_nc")
            match attn_mode:
                case "flash_attn":
                    x = self.decode_flash_attn(x, bsz, seqlen, params)
                case "flash_attn_nc":
                    x = self.decode_flash_attn_nc(x, bsz, seqlen, params)
                case _:
                    raise ValueError(f"Unknown attn_mode: {attn_mode}")
            if self.tp_reduce:
                self.tp_collect(params["backend"], x)

        return to2(x, out_dtype, self.out_dtype)


    def _lora_refresh(self):
        # Runtime LoRA routing for this block, recomputed only when an adapter was attached or
        # detached (lora_epoch): the sliced q/k/v bundle carries no adapter and the pairwise
        # bundles add the q/g and k/v deltas themselves (project_qkv); the graphed decode path
        # needs every adapter handed to the C++ linears (lora_graphed syncs them)
        self._lora_epoch = lora_epoch.value
        self._lora_qkvg = has_runtime_lora(self.q_proj, self.k_proj, self.v_proj, self.g_proj)
        self._lora_qg = has_runtime_lora(self.q_proj, self.g_proj)
        self._lora_kv = has_runtime_lora(self.k_proj, self.v_proj)
        self._lora_bc = (
            lora_graphed(
                self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.g_proj,
                getattr(self.rel_bias, "proj", None),
            ) and
            not has_runtime_lora(self.sink_proj)
        )

    def project_qkv(self, x: torch.Tensor, params: dict) -> tuple:
        if isinstance(x, tuple):
            # Separate query, key and value inputs: plain projections, the bundles share one input
            xq, xk, xv = x
            bsz, q_len, _ = xq.shape
            q = self.q_proj.forward(xq, params)
            g = self.g_proj.forward(xq, params) if self.g_proj else None
            k = self.k_proj.forward(xk, params)
            v = self.v_proj.forward(xv, params)
            return self.finish_qkv(q, k, v, g, bsz, q_len, params, (xk, xv))

        bsz, q_len, dim = x.shape
        x_in = (x, x)

        use_lora = params.get("use_lora", True)

        if (
            self.multi_qkv is not None and bsz * q_len <= 32 and not (use_lora and self._lora_qkvg)
        ):
            q, k, v, g = self.project_qkv_sliced(x, bsz, q_len)
            return self.finish_qkv(q, k, v, g, bsz, q_len, params, x_in)

        if self.multi_qg is None or bsz * q_len > 32:
            q = self.q_proj.forward(x, params)
            if self.g_proj:
                g = self.g_proj.forward(x, params)
            else:
                g = None
        else:
            # The fused path doesn't zero-extend the input for padded in_features: do it here (K is the
            # padded width the mgemm kernel reads)
            if x.shape[-1] < self.q_proj.in_features:
                x = torch.nn.functional.pad(x, (0, self.q_proj.in_features - x.shape[-1]))
            x = x.view(1, bsz * q_len, self.q_proj.in_features)
            if bsz * q_len == 1:
                qgh = self.prealloc_qgh_1
                qg = self.prealloc_qg_1
            else:
                qgh = torch.empty((2, bsz * q_len, self.q_proj.in_features), dtype = torch.half, device = x.device)
                qg = torch.empty((2, bsz * q_len, self.num_q_heads * self.head_dim), dtype = torch.half, device = x.device)
            ext.exl3_mgemm(
                x,
                self.multi_qg.ptrs_trellis,
                qg,
                self.multi_qg.ptrs_suh,
                qgh,
                self.multi_qg.ptrs_svh,
                None,
                None,
                self.multi_qg.K,
                -1,
                self.multi_qg.mcg,
                self.multi_qg.mul1,
                -1,
                -1,
                0,
                1, None, None)
            q = qg[0].view(bsz, q_len, self.num_q_heads * self.head_dim)
            g = qg[1].view(bsz, q_len, self.num_q_heads * self.head_dim)
            if use_lora and self._lora_qg:
                xf = x.view(bsz * q_len, -1)
                if xf.shape[-1] != dim:
                    xf = xf[:, :dim].contiguous()
                self.q_proj.apply_lora(xf, q.view(bsz * q_len, -1))
                self.g_proj.apply_lora(xf, g.view(bsz * q_len, -1))

        if self.multi_kv is None or bsz * q_len > 32:
            k = self.k_proj.forward(x, params)
            v = self.v_proj.forward(x, params)

        else:
            if x.shape[-1] < self.k_proj.in_features:
                x = torch.nn.functional.pad(x, (0, self.k_proj.in_features - x.shape[-1]))
            x = x.view(1, bsz * q_len, self.k_proj.in_features)
            if bsz * q_len == 1:
                kvh = self.prealloc_kvh_1
                kv = self.prealloc_kv_1
            else:
                kvh = torch.empty((2, bsz * q_len, self.k_proj.in_features), dtype = torch.half, device = x.device)
                kv = torch.empty((2, bsz * q_len, self.num_kv_heads * self.head_dim), dtype = torch.half, device = x.device)
            ext.exl3_mgemm(
                x,
                self.multi_kv.ptrs_trellis,
                kv,
                self.multi_kv.ptrs_suh,
                kvh,
                self.multi_kv.ptrs_svh,
                None,
                None,
                self.multi_kv.K,
                -1,
                self.multi_kv.mcg,
                self.multi_kv.mul1,
                -1,
                -1,
                0,
                1, None, None)
            k = kv[0].view(bsz, q_len, self.num_kv_heads * self.head_dim)
            v = kv[1].view(bsz, q_len, self.num_kv_heads * self.head_dim)
            if use_lora and self._lora_kv:
                xf = x.view(bsz * q_len, -1)
                if xf.shape[-1] != dim:
                    xf = xf[:, :dim].contiguous()
                self.k_proj.apply_lora(xf, k.view(bsz * q_len, -1))
                self.v_proj.apply_lora(xf, v.view(bsz * q_len, -1))

        return self.finish_qkv(q, k, v, g, bsz, q_len, params, x_in)


    def query_extras(self, x: torch.Tensor, params: dict) -> tuple:
        """(rel_bias, sinks) for the attention call, see Attention.query_extras"""
        if self.rel_bias is None and self.sink_proj is None:
            return None, self.sinks
        xq = x[0] if isinstance(x, tuple) else x
        if self.rel_bias is not None:
            rel = self.rel_bias.forward_factored(xq, params) if xq.is_cuda else self.rel_bias.forward(xq, params)
        else:
            rel = None
        sinks = self.sinks
        if self.sink_proj is not None:
            sinks = self.sink_proj.forward(xq, params)[..., : self.num_q_heads].float()
        return rel, sinks


    def finish_qkv(self, q, k, v, g, bsz: int, q_len: int, params: dict, kv_inputs: tuple | None = None) -> tuple:
        if self.k_conv is not None:
            n = self.num_kv_heads * self.head_dim
            k = self.k_conv.forward(k.view(bsz, q_len, n), params, out_dtype = torch.half, dyn_input = kv_inputs[0])
            v = self.v_conv.forward(v.view(bsz, q_len, n), params, out_dtype = torch.half, dyn_input = kv_inputs[1])
        q = q.view(bsz, q_len, self.num_q_heads, self.head_dim)
        k = k.view(bsz, q_len, self.num_kv_heads, self.head_dim)
        v = v.view(bsz, q_len, self.num_kv_heads, self.head_dim)

        if self.v_norm is not None:
            v = self.v_norm.forward(v, params, out_dtype = torch.half)

        return q, k, v, g


    def project_qkv_sliced(self, x: torch.Tensor, bsz: int, q_len: int) -> tuple:
        """All attention projections as one sliced mgemm (see SlicedMultiLinear); m <= 32 rows"""
        mq = self.multi_qkv
        m = bsz * q_len
        n_q, n_kv = self.num_q_heads * self.head_dim, self.num_kv_heads * self.head_dim
        # The fused path doesn't zero-extend the input for padded in_features
        if x.shape[-1] < self.q_proj.in_features:
            x = torch.nn.functional.pad(x, (0, self.q_proj.in_features - x.shape[-1]))
        x = x.view(1, m, self.q_proj.in_features)
        if m == 1:
            qkvh = self.prealloc_qkvh_1
            qg, kv = self.prealloc_qkv_out_1
            c_ptrs = self.prealloc_qkv_cptrs_1
        else:
            qkvh = torch.empty((mq.num_src, m, self.q_proj.in_features), dtype = torch.half, device = x.device)
            qg = torch.empty((2, m, n_q), dtype = torch.half, device = x.device)
            kv = torch.empty((2, m, n_kv), dtype = torch.half, device = x.device)
            c_ptrs = mq.c_ptrs([qg[0], kv[0], kv[1]] + ([qg[1]] if self.g_proj is not None else []))
        ext.exl3_mgemm(
            x,
            mq.ptrs_trellis,
            self.prealloc_qkv_carrier.expand(mq.num_slices, m, mq.width),
            mq.ptrs_suh,
            qkvh,
            mq.ptrs_svh,
            None,
            None,
            mq.K,
            -1,
            mq.mcg,
            mq.mul1,
            -1,
            -1,
            0,
            1,
            mq.size_n_list,
            c_ptrs,
            mq.n_stride_list,
            mq.had_src_list,
            mq.num_src,
        )
        q = qg[0].view(bsz, q_len, n_q)
        g = qg[1].view(bsz, q_len, n_q) if self.g_proj is not None else None
        k = kv[0].view(bsz, q_len, n_kv)
        v = kv[1].view(bsz, q_len, n_kv)
        return q, k, v, g


    def project_o(self, o: torch.Tensor, bsz: int, seqlen: int, params: dict) -> torch.Tensor:
        if self.v_head_dim != self.head_dim:
            # Drop the zero lanes V was padded into so o_proj sees num_q_heads * v_head_dim
            o = o.view(bsz, seqlen, self.num_q_heads, self.head_dim)[..., : self.v_head_dim]
            o = o.reshape(bsz, seqlen, self.num_q_heads * self.v_head_dim).contiguous()
        else:
            o = o.reshape(bsz, seqlen, self.num_q_heads * self.head_dim)
        x = self.o_proj.forward(o, params)
        return x


    def plan_state_rows(self, rsg, positions: list[int], lengths: list[int] | None, n_default: int):
        """Ring geometry for rows written outside a forward (a DFlash-family drafter projects K/V from the
        target's hidden states): row i's lengths[i] rows (default n_default) go at absolute position
        positions[i], after rolling the state back to it in place (dropping the provisional block the
        draft forward appended). When the run passes the end of the buffer, whole pages drop from the
        front as in the prefill path. One SWAState serves every sliding layer, so the plan is taken from
        the states before any layer writes (write_state_rows) and the states move once (commit_state_rows).
        Returns per row (slot, pos0, cache_pos, n, shift), or None for a row with nothing to write"""
        S = self.kv_state_size
        plan = []
        for i, rs in enumerate(rsg):
            n = n_default if lengths is None else lengths[i]
            if n <= 0:
                plan.append(None)
                continue
            pos0 = positions[i]
            assert rs.window_beg <= pos0 <= rs.position, \
                f"SlidingAttention.plan_state_rows: position {pos0} outside the state's window [{rs.window_beg}, {rs.position}]"
            cache_pos = pos0 - rs.window_beg
            shift = 0 if cache_pos + n <= S else (cache_pos + n + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE - S
            plan.append((rs.slot, pos0, cache_pos, n, shift))
        return plan


    def write_state_rows(self, rsg, plan: list, k: torch.Tensor, v: torch.Tensor):
        """Write this layer's rows per plan_state_rows into its window rings"""
        layer_instance = (self.layer_idx, 0)
        rsl = rsg[0].cache.get_recurrent_layer(layer_instance)
        k_states, v_states = rsl.get_state_tensors()
        for i, p in enumerate(plan):
            if p is None:
                continue
            slot, _, cache_pos, n, shift = p
            if shift == 0:
                k_states[slot, cache_pos : cache_pos + n].copy_(k[i, :n])
                v_states[slot, cache_pos : cache_pos + n].copy_(v[i, :n])
                continue
            # Keep what fits of the old run (moved down by the dropped pages), then append
            n_keep = cache_pos - shift
            if n_keep > 0:
                k_states[slot, :n_keep].copy_(k_states[slot, shift : cache_pos].clone())
                v_states[slot, :n_keep].copy_(v_states[slot, shift : cache_pos].clone())
                k_states[slot, n_keep : n_keep + n].copy_(k[i, :n])
                v_states[slot, n_keep : n_keep + n].copy_(v[i, :n])
            else:
                skip = -n_keep
                k_states[slot, : n - skip].copy_(k[i, skip : n])
                v_states[slot, : n - skip].copy_(v[i, skip : n])


    @staticmethod
    def commit_state_rows(rsg, plan: list):
        """Move the states past the rows every layer wrote"""
        for rs, p in zip(rsg, plan):
            if p is None:
                continue
            _, pos0, _, n, shift = p
            rs.window_beg += shift
            rs.position = pos0 + n
            rs.last_history = 0
            rs.wshift = 0


    def _decode_state_prep(self, rsg, k_states, v_states, seqlen, params):
        """Per-row page shift when the window run reaches the end of the state buffer, cached
        per-slot block table, and the in-state sequence lengths for a decode step. The lengths are
        the same for every layer with this state size, so a step uploads them once per device."""
        S = self.kv_state_size
        pps = S // PAGE_SIZE
        positions_l = []
        for rs in rsg:
            cache_pos = rs.position - rs.window_beg
            if cache_pos + seqlen > S:
                shift = (seqlen + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE
                k_states[rs.slot, :-shift].copy_(k_states[rs.slot, shift:].clone())
                v_states[rs.slot, :-shift].copy_(v_states[rs.slot, shift:].clone())
                rs.wshift = shift
                cache_pos -= shift
            else:
                rs.wshift = 0
            positions_l.append(cache_pos)

        slots = tuple(rs.slot for rs in rsg)
        bt = self.bt_cache.get(slots)
        if bt is None:
            bt = torch.tensor(
                [[slot * pps + j for j in range(pps)] for slot in slots],
                dtype = torch.int32, device = self.device
            )
            self.bt_cache[slots] = bt
        dev_cache = params.get("dev_cache")
        if dev_cache is None:
            dev_cache = params["dev_cache"] = {}
        key = ("swa_seqlens", self.device, tuple(positions_l))
        cache_seqlens = dev_cache.get(key)
        if cache_seqlens is None:
            cache_seqlens = host_to_device(torch.tensor(positions_l, dtype = torch.int32), self.device)
            dev_cache[key] = cache_seqlens
        return bt, cache_seqlens


    def bc_swa_step(self, x, rsg, params, seqlen, causal = True):
        """Graph-captured decode step over the sliding-window state (projections through
        o_proj as one replayed CUDA graph). Returns the block output, or None when the
        configuration is unsupported."""
        # Separate query, key and value inputs: the first is the query input
        xs = x if isinstance(x, tuple) else (x,)
        if any(t.dtype != torch.float16 or not t.is_contiguous() for t in xs):
            return None
        x, xk, xv = xs if len(xs) == 3 else (xs[0], None, None)
        extras = _bc_step_extras(self, params, x.shape[0], seqlen)
        if extras is None:
            return None
        layer_instance = (self.layer_idx, params.get("layer_instance", 0))
        if rsg[0].exported:
            rsl = self.tp_recurrent_lookup[rsg[0].cache][layer_instance[1]]
        else:
            rsl = rsg[0].cache.get_recurrent_layer(layer_instance)
        # One graph instance per state layer and input form
        key = id(rsl) if xk is None else (id(rsl), split_form(x, xk, xv))
        bca = self.bc_attn.get(key)
        if bca is None:
            bca = self.bc_attn[key] = (build_bc_swa(self, rsl, split_inputs = xk is not None) or False)
        if bca is False:
            return None

        positions = get_for_device(params, "positions", self.device, None)
        position_ids = get_for_device(params, "position_ids", self.device, None)
        inv_freq = get_for_device(params, "inv_freq", self.device, None)
        tree_mask = get_for_device(params, "tree_mask", self.device, None)
        pos_offsets = get_for_device(params, "pos_offsets", self.device, None)
        position = params.get("position", 0)

        k_states, v_states = rsl.get_state_tensors()
        bt, cache_seqlens = self._decode_state_prep(rsg, k_states, v_states, seqlen, params)
        return bca.step(x, cache_seqlens, bt, position, positions, position_ids, inv_freq, causal = causal,
                        xk = xk, xv = xv, use_lora = params.get("use_lora", True),
                        tree_mask = tree_mask, pos_offsets = pos_offsets, **extras)


    def decode_flash_attn_nc(
        self,
        x: torch.Tensor,
        bsz: int,
        seqlen: int,
        params: dict,
    ):
        causal = params.get("causal", True)
        position = params.get("position", 0)
        positions = get_for_device(params, "positions", self.device, None)
        position_ids = get_for_device(params, "position_ids", self.device, None)
        inv_freq = get_for_device(params, "inv_freq", self.device, None)

        q, k, v, g = self.project_qkv(x, params)
        rel_bias, sinks = self.query_extras(x, params)

        if self.q_norm:
            if not self.rope or self.q_norm_tensor is None:
                q = self.q_norm.forward(q, params, out_dtype = torch.half)
                k = self.k_norm.forward(k, params, out_dtype = torch.half)

        if self.rope:
            q, k = self.rope.apply(
                q, k,
                position,
                positions,
                position_ids,
                True,
                self.q_norm_tensor,
                self.k_norm_tensor,
                self.norm_eps,
                self.norm_constant_bias,
                inv_freq,
            )

        o = paged_attn_triton_prefill(
            q, None, None, None, None, None, None,
            causal = causal,
            softmax_scale = self.sm_scale,
            window_size = (self.sliding_window, self.sliding_window),
            softcap = self.logit_softcapping,
            sinks = sinks,
            rel_bias = rel_bias,
            k_new = k,
            v_new = v,
        )

        # (the gate kernels of the cached path: the gate in half precision ops rounds twice, and the two paths
        # then differ by more than a rounding, which the output projection amplifies)
        if self.headwise_gate:
            if self.gate_softplus: ext.mul_softplus_broadcast_(o, g)
            else: ext.mul_sigmoid_broadcast_(o, g)
        o = o.view((bsz, seqlen, self.num_q_heads * self.head_dim))
        if self.full_gate: ext.mul_sigmoid_(o, g)
        o = self.project_o(o, bsz, seqlen, params)
        return o


    def decode_flash_attn(
        self,
        x: torch.Tensor,
        bsz: int,
        seqlen: int,
        params: dict,
    ):
        position = params.get("position", 0)
        positions = get_for_device(params, "positions", self.device, None)
        position_ids = get_for_device(params, "position_ids", self.device, None)
        inv_freq = get_for_device(params, "inv_freq", self.device, None)
        causal = params.get("causal", True)
        non_causal_spans = params.get("non_causal_spans")

        # Graph-captured C++ path for the whole decode step
        # The graph kernels take the module's (left, right) window: a non-causal block qualifies when
        # its right window covers the whole block (the only keys past a row are the block's own)
        if (
            _bc_attn_enable and non_causal_spans is None and (causal or self.window_right >= seqlen - 1) and
            _bc_slot_ok(bsz, seqlen) and (self._lora_bc or not params.get("use_lora", True))
        ):
            rsg = params.get("recurrent_states")
            if rsg is not None:
                o = self.bc_swa_step(x, rsg, params, seqlen, causal = causal)
                if o is not None:
                    return o

        # Recurrent state: a short contiguous fp16 K/V span per sequence, viewed as a paged
        # cache (kv_state_size is a multiple of the page size) so the batch runs as one kernel
        # call with per-row block tables and sequence lengths
        rsg = params.get("recurrent_states")
        assert rsg is not None, "SlidingAttention.forward() called in flash_attn mode with no recurrent states"
        layer_instance = (self.layer_idx, params.get("layer_instance", 0))
        if rsg[0].exported:
            rsl = self.tp_recurrent_lookup[rsg[0].cache][layer_instance[1]]
        else:
            rsl = rsg[0].cache.get_recurrent_layer(layer_instance)
        k_states, v_states = rsl.get_state_tensors()

        # Subdivide long cached causal prefill chunks into bounded blocks, maintaining local
        # ring cursors (position, window_beg) across sub-chunks so rs is never mutated mid-layer
        # and every SWA layer computes the exact same cumulative rs.wshift.
        sub = _swa_sub_chunk
        if (
            sub > 0 and bsz * seqlen > sub and seqlen > 1 and
            causal and non_causal_spans is None and
            self.window_right == 0 and
            self.k_conv is None and self.v_conv is None and
            self.rel_bias is None and
            not params.get("recurrent_history", False) and
            "capture" not in params and "capture_sens" not in params
        ):
            cur_pos = [rs.position for rs in rsg]
            cur_wbeg = [rs.window_beg for rs in rsg]
            sub_seq = max(1, sub // bsz)
            out = None
            for t0 in range(0, seqlen, sub_seq):
                t1 = min(t0 + sub_seq, seqlen)
                dt = t1 - t0
                if isinstance(x, tuple):
                    x_sub = tuple(t[:, t0:t1].contiguous() for t in x)
                else:
                    x_sub = x[:, t0:t1]
                    if not x_sub.is_contiguous():
                        x_sub = x_sub.contiguous()
                pos_sub = position + t0
                poss_sub = None if positions is None else (positions if t0 == 0 else positions + t0)
                pids_sub = None if position_ids is None else position_ids[:, t0:t1].contiguous()
                o_sub = self._decode_flash_attn_chunk(
                    x_sub, bsz, dt, params, rsg, k_states, v_states,
                    pos_sub, poss_sub, pids_sub, inv_freq,
                    True, None, cur_pos, cur_wbeg, force_prefill = True,
                )
                if out is None:
                    out = torch.empty((bsz, seqlen, o_sub.shape[-1]), dtype = o_sub.dtype, device = o_sub.device)
                out[:, t0:t1].copy_(o_sub)
                del o_sub
            for i, rs in enumerate(rsg):
                rs.wshift = cur_wbeg[i] - rs.window_beg
            return out

        return self._decode_flash_attn_chunk(
            x, bsz, seqlen, params, rsg, k_states, v_states,
            position, positions, position_ids, inv_freq,
            causal, non_causal_spans, None, None, force_prefill = False,
        )


    def _decode_flash_attn_chunk(
        self,
        x: torch.Tensor,
        bsz: int,
        seqlen: int,
        params: dict,
        rsg: list,
        k_states: torch.Tensor,
        v_states: torch.Tensor,
        position,
        positions,
        position_ids,
        inv_freq,
        causal: bool,
        non_causal_spans,
        cur_pos: list[int] | None,
        cur_wbeg: list[int] | None,
        force_prefill: bool = False,
    ):
        q, k, v, g = self.project_qkv(x, params)
        rel_bias, sinks = self.query_extras(x, params)

        if self.q_norm:
            if not self.rope or self.q_norm_tensor is None:
                q = self.q_norm.forward(q, params, out_dtype = torch.half)
                k = self.k_norm.forward(k, params, out_dtype = torch.half)

        if self.rope:
            q, k = self.rope.apply(
                q, k,
                position,
                positions,
                position_ids,
                True,
                self.q_norm_tensor,
                self.k_norm_tensor,
                self.norm_eps,
                self.norm_constant_bias,
                inv_freq,
            )

        S = self.kv_state_size
        pps = S // PAGE_SIZE
        k_pages = k_states.view(-1, PAGE_SIZE, self.num_kv_heads, self.head_dim)
        v_pages = v_states.view(-1, PAGE_SIZE, self.num_kv_heads, self.head_dim)
        sw = self.sliding_window

        def pad(z):
            return (z + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE

        if not force_prefill and seqlen <= 32 and not non_causal_spans:
            # Decode: append into the state (shifting it left first on the rare step where the
            # window run reaches the end of the buffer) and attend over the pages
            bt, cache_seqlens = self._decode_state_prep(rsg, k_states, v_states, seqlen, params)

            o = paged_attn_triton_decode(
                q, k, v, k_pages, v_pages, bt, cache_seqlens,
                causal = causal,
                softmax_scale = self.sm_scale,
                window_size = (sw, self.window_right),
                softcap = self.logit_softcapping,
                sinks = sinks,
                rel_bias = rel_bias,
                tree_mask = get_for_device(params, "tree_mask", self.device, None),
                pos_offsets = get_for_device(params, "pos_offsets", self.device, None),
                max_kv_len = S,
            )

        else:
            # Prefill: attend over [hot window of the state || new K/V], reading the new tokens
            # straight from the projection output (nothing staged, the state is untouched until
            # after), then rebase the state onto the tail
            hots, wposs = [], []
            for i, rs in enumerate(rsg):
                cpos = cur_pos[i] if cur_pos is not None else rs.position
                cwbeg = cur_wbeg[i] if cur_wbeg is not None else rs.window_beg
                cache_pos = cpos - cwbeg
                cache_wpos = max(cache_pos - sw, 0) // PAGE_SIZE * PAGE_SIZE
                wposs.append(cache_wpos)
                hots.append(cache_pos - cache_wpos)

            bt = torch.tensor(
                [[rs.slot * pps + wposs[i] // PAGE_SIZE + j for j in range(pps)] for i, rs in enumerate(rsg)],
                dtype = torch.int32, device = self.device
            )
            cache_seqlens = host_to_device(torch.tensor(hots, dtype = torch.int32), self.device)

            if not non_causal_spans:
                o = paged_attn_triton_prefill(
                    q, None, None, k_pages, v_pages, bt, cache_seqlens,
                    causal = causal,
                    softmax_scale = self.sm_scale,
                    window_size = (sw, self.window_right),
                    softcap = self.logit_softcapping,
                    sinks = sinks,
                    rel_bias = rel_bias,
                    k_new = k,
                    v_new = v,
                )
            else:
                assert rel_bias is None and (sinks is None or sinks.dim() == 1), \
                    "SlidingAttention: per-query logit terms are not implemented for non-causal spans"
                # Spans tile the chunk; each attends over the state plus the new tokens up to its
                # own end, bidirectionally within itself when flagged non-causal
                o = []
                for span in non_causal_spans:
                    a, b, c = span[:3]
                    # pre-chunk extent of a re-fed span suffix: widen the left window as if the
                    # whole span were in the chunk
                    pre = span[3] if len(span) > 3 else 0
                    l = b - a
                    o_ = paged_attn_triton_prefill(
                        q[:, a : b].contiguous(), None, None, k_pages, v_pages, bt, cache_seqlens,
                        causal = not c,
                        softmax_scale = self.sm_scale,
                        window_size = (max(sw, l + pre), l - 1) if c else (sw, 0),
                        softcap = self.logit_softcapping,
                        sinks = self.sinks,
                        k_new = k[:, : b].contiguous(),
                        v_new = v[:, : b].contiguous(),
                    )
                    o.append(o_)
                o = torch.cat(o, dim = 1)

            # State update: keep the last window (page-aligned base) of [old || new] per row
            for i, rs in enumerate(rsg):
                cpos = cur_pos[i] if cur_pos is not None else rs.position
                cwbeg = cur_wbeg[i] if cur_wbeg is not None else rs.window_beg
                cache_pos = cpos - cwbeg
                if cache_pos + seqlen <= S:
                    k_states[rs.slot, cache_pos : cache_pos + seqlen].copy_(k[i])
                    v_states[rs.slot, cache_pos : cache_pos + seqlen].copy_(v[i])
                    wshift = 0
                else:
                    cache_wpos, cache_hot = wposs[i], hots[i]
                    shift = pad(cache_hot + seqlen) - S
                    wshift = shift + cache_wpos
                    n_keep = cache_hot - shift
                    if n_keep > 0:
                        k_states[rs.slot, :n_keep].copy_(k_states[rs.slot, cache_wpos + shift : cache_wpos + cache_hot].clone())
                        v_states[rs.slot, :n_keep].copy_(v_states[rs.slot, cache_wpos + shift : cache_wpos + cache_hot].clone())
                        k_states[rs.slot, n_keep : n_keep + seqlen].copy_(k[i])
                        v_states[rs.slot, n_keep : n_keep + seqlen].copy_(v[i])
                    else:
                        skip = shift - cache_hot
                        k_states[rs.slot, : seqlen - skip].copy_(k[i, skip:])
                        v_states[rs.slot, : seqlen - skip].copy_(v[i, skip:])
                if cur_pos is not None:
                    cur_pos[i] = cpos + seqlen
                    cur_wbeg[i] = cwbeg + wshift
                else:
                    rs.wshift = wshift

        if self.headwise_gate:
            if self.gate_softplus: ext.mul_softplus_broadcast_(o, g)
            else: ext.mul_sigmoid_broadcast_(o, g)
        o = o.view((bsz, seqlen, self.num_q_heads * self.head_dim))
        if self.full_gate: ext.mul_sigmoid_(o, g)

        o = self.project_o(o, bsz, seqlen, params)
        return o


    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        storage = 0
        storage += self.q_proj.storage_size()
        storage += self.k_proj.storage_size()
        storage += self.v_proj.storage_size()
        storage += self.o_proj.storage_size()
        if self.g_proj is not None:
            storage += self.g_proj.storage_size()
        if self.rel_bias is not None:
            storage += self.rel_bias.proj.storage_size()
        for rl in self.recurrent_layers:
            storage += rl.storage_size()
        overhead_d = 0
        overhead_d += self.hidden_size * (self.out_dtype or torch.half).itemsize
        overhead_s = 0
        overhead_s += 2 * self.num_q_heads * self.head_dim * torch.half.itemsize  # q, o
        overhead_s += 2 * self.num_kv_heads * self.head_dim * torch.half.itemsize  # k, v
        recons = max(
            self.q_proj.recons_size(),
            self.k_proj.recons_size(),
            self.v_proj.recons_size(),
            self.o_proj.recons_size(),
        )
        channel_width = 1
        channels_to_split = self.num_kv_heads
        # EXL3 tensors split on 128-channel boundaries: widen the unit to as many K/V heads as
        # it takes for the K/V slice width to be a multiple of 128 (e.g. head_dim 192 -> pairs)
        while (channel_width * self.head_dim) % 128 != 0:
            assert channels_to_split % 2 == 0, \
                "Model's K/V heads cannot divide into 128-channel tensors"
            channel_width *= 2
            channels_to_split //= 2
        assert (channel_width * self.head_dim) % 128 == 0, \
            "Model's K/V heads cannot divide into 128-channel tensors"
        tpa = TPAllocation(
            key = self.key,
            channel_width = channel_width,
            channel_unit = "heads",
            storage_per_device = 0,
            storage_to_split = storage,
            overhead_per_device = overhead_d,
            overhead_to_split = overhead_s,
            recons_temp = recons,
            channels_to_split = channels_to_split,
            limit_key = "attn"
        )
        return [tpa]


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        assert not (self.q_norm is not None and isinstance(self.q_norm, RMSNorm) and self.q_norm.span_heads), \
            "TP export of SlidingAttention with span_heads norms is not implemented"

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        return {
            "cls": SlidingAttention,
            "kwargs": {
                "key": self.key,
                "layer_idx": self.layer_idx,
                "hidden_size": self.hidden_size,
                "head_dim": self.head_dim,
                "v_head_dim": self.v_head_dim,
                "rope_settings": self.rope_settings,
                "sm_scale": self.sm_scale,
                "out_dtype": self.out_dtype,
                "sliding_window": self.sliding_window,
                "sliding_window_overp": self.sliding_window_overp,
                "window_right": self.window_right,
                "logit_softcapping": self.logit_softcapping,
                "full_gate": self.full_gate,
                "gate_softplus": self.gate_softplus,
            },
            "num_kv_heads": self.num_kv_heads,
            "n_gqa": self.num_q_heads // self.num_kv_heads,
            **{name: _export(getattr(self, name, None)) for name in (
                "q_norm",
                "k_norm",
                "v_norm",
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "g_proj",
                "k_conv",
                "v_conv",
                "rel_bias",
                "sink_proj",
            )},
            # Learned attention sinks (gpt-oss): one logit per query head, sliced to the local heads on import
            "sinks": producer.send(self.sinks) if self.sinks is not None else None,
            "device": self.device,
            "recurrent_layers": [
                rl.tp_export(plan) for rl in self.recurrent_layers
            ],
        }


    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        key = exported["kwargs"]["key"]
        head_dim = exported["kwargs"]["head_dim"]
        full_gate = exported["kwargs"]["full_gate"]
        n_gqa = exported["n_gqa"]
        device = local_context["device"]
        first, last, unit = plan[key]
        assert unit == "heads"
        num_kv_heads = last - first
        num_q_heads = num_kv_heads * n_gqa

        q_split = (True, first * head_dim * n_gqa, last * head_dim * n_gqa) \
            if num_kv_heads else None
        kv_split = (True, first * head_dim, last * head_dim) \
            if num_kv_heads else None
        v_head_dim = exported["kwargs"].get("v_head_dim") or head_dim
        o_split = (False, first * v_head_dim * n_gqa, last * v_head_dim * n_gqa) \
            if num_kv_heads else None
        # Full gate spans head_dim channels per q head, headwise gate is one channel per q head
        if full_gate:
            g_split = (True, first * head_dim * n_gqa, last * head_dim * n_gqa) \
                if num_kv_heads else None
        else:
            g_split = (True, first * n_gqa, last * n_gqa) \
                if num_kv_heads else None

        def _import(name):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan) \
                if exported.get(name) else None

        def _import_split(name, split):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import_split(local_context, exported[name], plan, split) \
                if split and exported.get(name) else None

        k_conv = _import_split("k_conv", (first, last) if num_kv_heads else None)
        v_conv = _import_split("v_conv", (first, last) if num_kv_heads else None)
        qh_split = (first * n_gqa, last * n_gqa) if num_kv_heads else None
        sink_split = (True, first * n_gqa, last * n_gqa) if num_kv_heads else None

        module = SlidingAttention(
            config = None,
            **exported["kwargs"],
            num_q_heads = num_q_heads,
            num_kv_heads = num_kv_heads,
            # Head-dim-wide norm weights import whole; per-head weights / scales (HeadClip) split by head
            q_norm = _import_split("q_norm", qh_split),
            k_norm = _import_split("k_norm", (first, last) if num_kv_heads else None),
            v_norm = _import("v_norm") if num_kv_heads else None,
            q_proj = _import_split("q_proj", q_split),
            k_proj = _import_split("k_proj", kv_split),
            v_proj = _import_split("v_proj", kv_split),
            o_proj = _import_split("o_proj", o_split),
            g_proj = _import_split("g_proj", g_split),
            k_conv = k_conv,
            v_conv = v_conv,
            rel_bias = _import_split("rel_bias", qh_split),
            sink_proj = _import_split("sink_proj", sink_split),
            conv_tails = [k_conv, v_conv, *kwargs.get("conv_tails", ())],
        )

        # Attention sinks are one logit per query head; each rank keeps its local head range
        if exported.get("sinks") is not None and num_kv_heads:
            consumer = local_context["consumer"]
            module.sinks = consumer.recv(
                exported["sinks"], cuda = True, slice_dim = 0, first = first * n_gqa, last = last * n_gqa
            )

        if module.caps.get("recurrent_cache"):
            recurrent_layers = exported["recurrent_layers"]
            if len(recurrent_layers):
                module.has_split_cache = True
                for rl in recurrent_layers:
                    rli = rl["cls"](module, **rl["args"])
                    module.recurrent_layers.append(rli)
                    module.tp_recurrent_lookup.setdefault(rl["args"]["cache_id"], []).append(rli)

        # This rank's kv head range within the layer, for the disk tier's canonical checkpoint layout
        module.tp_kv_first = first
        module.tp_kv_total = exported["num_kv_heads"]
        module.tp_has_k_conv = exported.get("k_conv") is not None
        module.tp_has_v_conv = exported.get("v_conv") is not None
        module.device = device
        if not kwargs.get("skip_reduction"):
            module.tp_reduce = True
            module.tp_owner = module.tp_single_owner(local_context, key)

        module.load_local(device)
        torch.cuda.synchronize()
        return module
