from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F
from ..model.config import Config
from ..util.tensor import get_for_device, to2
from . import Module, Linear
from .linear import has_runtime_lora, lora_graphed, lora_epoch
from ..ext import exllamav3_ext as ext
from ..util.backend import QKV_SLICE
from ..model.model_tp_alloc import TPAllocation
from .gated_rmsnorm import GatedRMSNorm
from ..cache import (
    Cache, FP32_STATE_FORMAT, RecurrentState, is_packed_state_format, state_format_dtype,
)
from ..util.tensor import g_tensor_cache
from .multilinear import SlicedMultiLinear
import os

# Sliced qkv+z projection bundle at decode for the split-projection GDN (Qwen3.5 / Qwen3.8 style):
# one mgemm over equal-width column slices, see attn.py. EXL3_QKV_SLICE=0 disables it
# (off by default on ROCm: the RDNA multi-matrix GEMVs do not take sliced bundles, which would fall back to
# the cooperative GEMM)
_qkv_slice_enable = QKV_SLICE
# EXL3_BC_GDN=0 disables the graph-captured decode paths (torch path only), for A/B testing
_bc_gdn_enable = os.environ.get("EXL3_BC_GDN", "1") != "0"
# Prefill projections (qkv, z, forget/beta gates) come out of the GEMM in fp16 rather than fp32.
# EXL3_GDN_PROJ_FP32=1 restores fp32
_proj_dtype = torch.float if os.environ.get("EXL3_GDN_PROJ_FP32", "0") != "0" else torch.half
# KDA's per-channel forget gate and beta logits: separate knob, the decay chain they feed is
# where fp16 rounding compounds (see the A/B in the docs)
_gate_dtype = torch.float if os.environ.get("EXL3_GDN_GATE_FP32", "1") != "0" else torch.half
# Prefill conv reads the projection output in place (token-major) instead of a transposed bf16 copy
_conv_token_major = os.environ.get("EXL3_GDN_CONV_TOKEN_MAJOR", "1") != "0"
# Prefill internal sub-chunk size (tokens across batch) for bounding projection/conv/norm scratch
# on large chunks (e.g. 32k -> 8x4k); 0 disables
_gdn_sub_chunk = int(os.environ.get("EXL3_PREFILL_SUB_CHUNK", "4096"))
from ..model.model_tp_shared import TPTensorWrapper
from .gated_delta_net_fn import causal_conv1d_update, gated_delta_rule_fn
from ..cache.recurrent import (
    mp_cache_recurrent_stash,
    mp_cache_recurrent_unstash,
    mp_cache_recurrent_clear,
    mp_recurrent_layers,
    new_checkpoint_handle,
)
from ..util import profile_opt
from .attention_fn.bc_attn import MAX_BSZ as _BC_MAX_BSZ, MAX_QLEN as _BC_MAX_QLEN, decode_slot_ok as _bc_slot_ok
from ..cache.recurrent import host_copy


def _rewind_layers(layers, slot: int, last_history: int, num_tokens: int,
                   spec_row: int | None, spec_shape: tuple | None, base_row: int, scratch_row: int):
    """Roll one sequence's recurrent layer states back `num_tokens` tokens after a speculative
    pass that recorded `last_history` tokens of history, in a handful of launches per device.
    With layer-split loading a single cache's GDN, KDA and Mamba2 layers span multiple devices, so
    jobs are grouped by the device each layer's state lives on (launching them all under one device
    index dereferences foreign pointers).
    Only GDNLayerState instances (GDN, KDA and Mamba2 alike) are batched. Any other recurrent-state
    type sharing the same cache (e.g. SWA, short-conv) falls back to its own .rewind() call,
    unchanged.

    Two halves. The conv ring is copied back (batched_conv_rewind). The recurrent state has no
    per-token snapshots: the pass advanced the scratch row from the untouched base row, so the
    state after the accepted prefix is rebuilt by replaying the scan over the staged inputs of
    that pass (batched_scan_replay, one launch per device and kernel geometry). A rewind of the
    whole pass (prefix 0) never happens: the first token of a pass is always kept"""
    rewind_layers = []
    for l in layers:
        if not isinstance(l, GDNLayerState):
            l.rewind(slot, last_history, num_tokens)
        elif last_history > 0:
            assert num_tokens == 0 or l.spec_shape == spec_shape, \
                f"GDN replay: staged inputs are from a pass of shape {l.spec_shape}, rewind expects {spec_shape}"
            rewind_layers.append(l.rewind_layer())
    if rewind_layers:
        if num_tokens > 0:
            assert spec_shape is not None and spec_row is not None, \
                "GDN rewind: history was recorded but the pass staged no scan inputs to replay"
            bsz, seqlen, tstride = spec_shape
            row = spec_row
        else:
            bsz, seqlen, tstride = spec_shape if spec_shape is not None else (0, 0, 1)
            row = spec_row if spec_row is not None else 0
        ext.rewind_recurrent_layers(rewind_layers, slot, last_history, num_tokens, row, bsz, seqlen, tstride,
                                    base_row, scratch_row)


def mp_cache_recurrent_rewind(local_context: dict, cache_id: int, slot: int, last_history, num_tokens,
                              spec_row, spec_shape, base_row, scratch_row):
    layers = mp_recurrent_layers(local_context, cache_id)
    _rewind_layers(layers, slot, last_history, num_tokens, spec_row, spec_shape, base_row, scratch_row)


def mp_cache_recurrent_stash_gdn(local_context: dict, cache_id: int, cp_handle: int, slot: int, position: int, parity: int):
    recurrent_cache = local_context["recurrent_cache"]
    stashed = []
    for l in mp_recurrent_layers(local_context, cache_id):
        stashed.append(l.stash(slot, position, parity) if isinstance(l, GDNLayerState) else l.stash(slot, position))
    recurrent_cache[cp_handle] = stashed


def mp_cache_recurrent_unstash_gdn(local_context: dict, cache_id: int, cp_handle: int, slot: int, position: int, parity: int):
    recurrent_cache = local_context["recurrent_cache"]
    stashed = recurrent_cache[cp_handle]
    for l, st in zip(mp_recurrent_layers(local_context, cache_id), stashed):
        if isinstance(l, GDNLayerState):
            l.unstash(slot, st, position, parity)
        else:
            l.unstash(slot, st, position)


class GDNState:
    """One sequence's recurrent state across every recurrent layer of a cache. The layer pools
    hold two rows per sequence slot; `parity` names the live (base) row, 2 * slot + parity. A
    speculative pass reads the base row and advances the other (scratch) row, and rewind()
    settles it: a full accept flips the parity, a partial accept replays the accepted prefix
    from the base row into the scratch row and then flips. Until rewind() runs, the base row is
    the committed state and the scratch row is provisional"""

    def __init__(
        self,
        cache: Cache,
        slot: int,
        position: int,
        clear: bool = True,
        stashed: dict = None,
        test_state: bool = False,
        exported: bool = False,
    ):
        self.slot = slot
        self.position = position
        self.cache = cache
        self.last_history = 0
        self.parity = 0
        # Batch row and (bsz, seqlen) of the last speculative pass: the staged scan inputs the
        # rewind replays are batch-indexed (set by advance_recurrent_states)
        self.spec_row = None
        self.spec_shape = None
        self.exported = exported

        if not exported:
            assert test_state or position == 0 or stashed is not None, \
                "State must be new, restored from checkpoint or marked as a test state."

            if clear and stashed is None:
                if not self.cache.model.loaded_tp:
                    for l in self.cache.get_all_recurrent_layers().values():
                        l.clear(slot)
                else:
                    self.cache.model.tp_dispatch_all(mp_cache_recurrent_clear, (id(self.cache), self.slot))

            if stashed is not None:
                self.unstash(stashed)

            self.checkpoint_size = sum(
                l.get_checkpoint_size()
                for l in self.cache.get_all_recurrent_layers().values()
            )


    def free(self):
        self.cache.release_state(self)


    def base_row(self) -> int:
        return 2 * self.slot + self.parity


    def scratch_row(self) -> int:
        return 2 * self.slot + 1 - self.parity


    def rewind(self, num_tokens: int):
        """Settle the state after the last forward pass, keeping its first (last_history + 1 -
        num_tokens) tokens. After a pass without history (no speculative tokens) this is a
        position correction only: nothing was provisional, and re-fed tokens land on the same
        state again"""
        assert num_tokens >= 0, f"GDN rewind: negative num_tokens {num_tokens}"
        last_history = self.last_history
        if last_history > 0:
            assert num_tokens <= last_history, \
                f"GDN rewind: {num_tokens} tokens exceeds the recorded history of {last_history}"
            args = (self.slot, last_history, num_tokens, self.spec_row, self.spec_shape,
                    self.base_row(), self.scratch_row())
            if not self.cache.model.loaded_tp:
                _rewind_layers(self.cache.get_all_recurrent_layers().values(), *args)
            else:
                # Queue the rewind to ride along on the next forward_tp/prefill_tp (or flush before
                # any other TP recurrent-cache RPC), avoiding a dedicated pipe round-trip every step
                self.cache.model.tp_pending_rewinds.append((id(self.cache),) + args)
            # The scratch row now holds the committed state: the whole pass, or the replayed
            # accepted prefix. It becomes the base row
            self.parity = 1 - self.parity
        self.position -= num_tokens
        self.last_history = 0
        self.spec_row = None
        self.spec_shape = None


    def discard(self):
        """Discard the entire last speculative pass (prefix 0): restore conv rings from history,
        leave the untouched base row as the live recurrent state (do not flip parity), and restore
        position. Used by self-speculative drafters (SoloSpec) whose draft pass runs through the
        target's GDN layers before causal verification."""
        last_history = self.last_history
        if last_history > 0:
            num_tokens = last_history + 1
            args = (self.slot, last_history, num_tokens, self.spec_row, self.spec_shape,
                    self.base_row(), self.scratch_row())
            assert not self.cache.model.loaded_tp, "GDN discard: tensor-parallel not supported"
            _rewind_layers(self.cache.get_all_recurrent_layers().values(), *args)
            self.position -= num_tokens
        self.last_history = 0
        self.spec_row = None
        self.spec_shape = None


    def rollback_capacity(self):
        # The state advances destructively; rewinding is only possible immediately after a forward pass that
        # recorded per-token history (speculative decoding), never at an arbitrary later point
        return 0


    def stash_header(self):
        # A speculative pass whose outcome was never settled has its committed state in the
        # base row still, but its position already includes the provisional tokens
        assert self.last_history == 0, "GDN stash: state has an unsettled speculative pass (rewind() first)"
        return {
            "position": self.position,
            "checkpoint_size": self.checkpoint_size
        }


    def stash_layers(self, layers: dict):
        return {
            k: l.stash(self.slot, self.position, self.parity) if isinstance(l, GDNLayerState)
            else l.stash(self.slot, self.position)
            for k, l in layers.items()
        }


    def stash(self):
        stashed = self.stash_header()
        if not self.cache.model.loaded_tp:
            stashed.update(self.stash_layers(self.cache.get_all_recurrent_layers()))
        else:
            cp_handle = new_checkpoint_handle()
            self.cache.model.tp_dispatch_all(mp_cache_recurrent_stash_gdn,
                                             (id(self.cache), cp_handle, self.slot, self.position, self.parity))
            stashed["tp_handle"] = cp_handle
        return stashed


    def unstash(self, stashed: dict):
        assert self.position == stashed["position"]
        if not self.cache.model.loaded_tp:
            for k, l in self.cache.get_all_recurrent_layers().items():
                if isinstance(l, GDNLayerState):
                    l.unstash(self.slot, stashed[k], self.position, self.parity)
                else:
                    l.unstash(self.slot, stashed[k], self.position)
        else:
            cp_handle = stashed["tp_handle"]
            self.cache.model.tp_dispatch_all(mp_cache_recurrent_unstash_gdn,
                                             (id(self.cache), cp_handle, self.slot, self.position, self.parity))


    def post_advance(self):
        pass


    def tp_export(self):
        return GDNState(
            cache = id(self.cache),
            slot = self.slot,
            position = self.position,
            exported = True,
        )


    def reset(self):
        self.position = 0


class GDNLayerState:
    """One recurrent layer's state for every sequence slot of a cache (GDN, KDA and Mamba2 share it):
    the conv ring (conv_kernel_size + max_history columns, so a speculative pass of up to
    max_history + 1 tokens can be rolled back), the recurrent-state pool with two rows per slot
    (see GDNState), and the staged scan inputs of the last speculative pass, which a rewind
    replays. The staging buffers are sized for max_batch_size passes of max_history + 1 tokens
    and allocated with the rest of the state, so a long speculative pass never allocates at
    run time. Packed formats store an fp16 scale pool with the same two rows per slot."""

    def __init__(
        self,
        module: GatedDeltaNet,
        max_batch_size: int,
        max_history: int,
        cache_id: int,
        state_format: int = FP32_STATE_FORMAT,
    ):
        self.module = module
        self.device = None
        self.max_history = max_history
        self.max_batch_size = max_batch_size
        self.cache_id = cache_id
        # Storage dtype follows the state format. Scan kernels compute in fp32.
        self.set_state_format(state_format)
        self.conv_state = torch.empty(
            (max_batch_size, module.fdim_qkv, module.conv_kernel_size + max_history),
            dtype = torch.bfloat16,
            device = "meta"
        )
        # Staged scan inputs, flat rows. A pass of (bsz, seqlen) stages row-major: the first
        # bsz * seqlen rows as its contiguous (bsz, seqlen, ...) conv output / beta / g, batch row
        # b's token t at row b * seqlen + t. A pass fed one token at a time (a recurrent draft
        # model drafting) stages token-major: step t writes rows [t * bsz, (t + 1) * bsz), so each
        # step's inputs are contiguous and row b's token t is at t * bsz + b. The replay walks a
        # row's tokens with the matching stride (spec_shape). g is per head (GDN, Mamba2) or per
        # k-channel (KDA)
        self.num_householder = getattr(module, "num_householder", 1)
        self.step_qkv_dim = getattr(module, "step_qkv_dim", module.fdim_qkv)
        rows = max_batch_size * (max_history + 1) * self.num_householder
        self.g_width = module.num_v_heads * (module.k_head_dim if getattr(module, "kda", False) else 1)
        self.spec_conv = torch.empty((rows, self.step_qkv_dim), dtype = torch.bfloat16, device = "meta")
        self.spec_beta = torch.empty((rows, module.num_v_heads), dtype = torch.bfloat16, device = "meta")
        self.spec_g = torch.empty((rows, self.g_width), dtype = torch.float, device = "meta")
        # (bsz, tokens, token stride) of the pass the staging buffers currently hold
        self.spec_shape = None
        self._rewind_layer = None


    @property
    def packed(self) -> bool:
        return is_packed_state_format(self.state_format)


    def set_state_format(self, state_format: int):
        """Set the state format before alloc(): pins Mamba2 to fp32, validates packed scan geometry, and builds or
        replaces the meta state and scale pools."""
        assert self.device is None, "recurrent state format must be set before state allocation"
        m = self.module
        if getattr(m, "mamba2", False):
            state_format = FP32_STATE_FORMAT
        dtype = state_format_dtype(state_format)
        if is_packed_state_format(state_format):
            ext.check_gdn_scan_geometry(m.num_k_heads, m.num_v_heads, m.k_head_dim, m.v_head_dim)
        self.state_format = state_format
        rows = 2 * self.max_batch_size
        if self.packed:
            # Packed pool: int8 [rows, 1, nv, dk / 32, bits, dv, word_bytes] with fp16 scales [rows, 1, nv, dk / 32, dv]
            slices = m.k_head_dim // ext.GDN_K_SLICE_SIZE
            word_bytes = ext.GDN_PACKING_WORD_BYTES
            bits = state_format
            state_shape = (rows, 1, m.num_v_heads, slices, bits, m.v_head_dim, word_bytes)
            scales_shape = (rows, 1, m.num_v_heads, slices, m.v_head_dim)
            self.recurrent_scales = torch.empty(scales_shape, dtype = torch.half, device = "meta")
        else:
            state_shape = (rows, 1, m.num_v_heads, m.k_head_dim, m.v_head_dim)
            self.recurrent_scales = None
        self.recurrent_state = torch.empty(state_shape, dtype = dtype, device = "meta")


    def get_checkpoint_size(self):
        size = (self.module.fdim_qkv * self.module.conv_kernel_size * 2 +
                self.recurrent_state[0].numel() * self.recurrent_state.element_size())
        if self.packed:
            size += self.recurrent_scales[0].numel() * self.recurrent_scales.element_size()
        return size


    def scan_state(self):
        return RecurrentState(
            state_format = self.state_format,
            state = self.recurrent_state,
            scales = self.recurrent_scales,
        )


    def _storage_tensors(self):
        tensors = list(self.get_state_tensors())
        if self.packed:
            tensors.append(self.recurrent_scales)
        tensors += [self.spec_conv, self.spec_beta, self.spec_g]
        return tensors


    def storage_size(self):
        return sum(t.numel() * t.element_size() for t in self._storage_tensors())


    def alloc(self, device):
        self.conv_state = torch.empty_like(self.conv_state, device = device)
        self.recurrent_state = torch.empty_like(self.recurrent_state, device = device)
        if self.packed:
            self.recurrent_scales = torch.empty_like(self.recurrent_scales, device = device)
        self.spec_conv = torch.empty_like(self.spec_conv, device = device)
        self.spec_beta = torch.empty_like(self.spec_beta, device = device)
        self.spec_g = torch.empty_like(self.spec_g, device = device)
        self.conv_state.zero_()
        self.recurrent_state.zero_()
        if self.packed:
            self.recurrent_scales.zero_()
        self.spec_shape = None
        self._rewind_layer = None
        self.device = device


    def free(self):
        self.conv_state = torch.empty_like(self.conv_state, device = "meta")
        self.recurrent_state = torch.empty_like(self.recurrent_state, device = "meta")
        if self.packed:
            self.recurrent_scales = torch.empty_like(self.recurrent_scales, device = "meta")
        self.spec_conv = torch.empty_like(self.spec_conv, device = "meta")
        self.spec_beta = torch.empty_like(self.spec_beta, device = "meta")
        self.spec_g = torch.empty_like(self.spec_g, device = "meta")
        self.spec_shape = None
        self._rewind_layer = None
        self.device = None


    def clear(self, idx: int):
        if self.device is not None:
            self.conv_state[idx].zero_()
            self.recurrent_state[2 * idx : 2 * idx + 2].zero_()
            if self.packed:
                self.recurrent_scales[2 * idx : 2 * idx + 2].zero_()


    def get_state_tensors(self):
        """Conv ring and recurrent state buffers used by other modules. Packed scales are exposed through scan_state()."""
        return self.conv_state, self.recurrent_state


    def staged_views(self, bsz: int, seqlen: int):
        """The (bsz, seqlen, ...) conv output, beta and g buffers a speculative pass of that
        shape writes its scan inputs into (contiguous views over the staging rows), and the
        record of that shape for the rewind"""
        assert seqlen <= self.max_history + 1 and bsz <= self.max_batch_size, \
            f"speculative pass of {seqlen} tokens x {bsz} rows exceeds the cache's max_history {self.max_history} / max_batch_size {self.max_batch_size}"
        P = self.num_householder
        n = bsz * seqlen * P
        self.spec_shape = (bsz, seqlen, 1)
        return (
            self.spec_conv[:n].view(bsz, seqlen * P, -1),
            self.spec_beta[:n].view(bsz, seqlen * P, -1),
            self.spec_g[:n].view(bsz, seqlen * P, -1),
        )


    def staged_step_views(self, bsz: int, step: int):
        """The (bsz, 1, ...) buffers step `step` of a pass fed one token at a time writes its scan
        inputs into (token-major rows), and the record of the pass so far for the rewind. Step 0
        is the same rows as a one-token pass, so it may run through the one-token speculative
        graph slot"""
        assert step <= self.max_history and bsz <= self.max_batch_size, \
            f"step {step} of a token-by-token speculative pass exceeds the cache's max_history {self.max_history} / max_batch_size {self.max_batch_size}"
        if step > 0:
            assert self.spec_shape == (bsz, step, bsz), \
                f"step {step} continues a pass staged as {self.spec_shape}, expected ({bsz}, {step}, {bsz})"
        a, b = step * bsz, (step + 1) * bsz
        self.spec_shape = (bsz, step + 1, bsz)
        return (
            self.spec_conv[a:b].view(bsz, 1, -1),
            self.spec_beta[a:b].view(bsz, 1, -1),
            self.spec_g[a:b].view(bsz, 1, -1),
        )


    def rewind_layer(self):
        """Addresses and geometry of this layer's buffers for ext.rewind_recurrent_layers, which a rewind calls over
        every recurrent layer of the model: the torch accessors cost several us per layer, so they're read once per
        allocation. Built on the first rewind, since Mamba2 allocates its skip scales after the state"""
        if self._rewind_layer is None:
            m = self.module
            D = getattr(m, "d_skip_f", None)
            # device may be a plain string ("cuda:0") in some TP contexts
            self._rewind_layer = ext.RewindLayer(
                device_index = torch.device(self.device).index,
                conv = self.conv_state.data_ptr(),
                conv_cols = self.conv_state.shape[-1],
                conv_k = m.conv_kernel_size,
                qkv = self.spec_conv.data_ptr(),
                g = self.spec_g.data_ptr(),
                beta = self.spec_beta.data_ptr(),
                qkv_dim = m.fdim_qkv,
                g_dim = self.g_width,
                state = self.recurrent_state.data_ptr(),
                D = D.data_ptr() if D is not None else 0,
                kind = 2 if getattr(m, "kda", False) else (1 if getattr(m, "mamba2", False) else 0),
                num_k_heads = m.num_k_heads,
                num_v_heads = m.num_v_heads,
                k_head_dim = m.k_head_dim,
                v_head_dim = m.v_head_dim,
                state_format = self.state_format,
                scales = self.recurrent_scales.data_ptr() if self.packed else 0,
                step_qkv_dim = self.step_qkv_dim,
                steps_per_token = self.num_householder,
            )
        return self._rewind_layer


    def stash(self, slot, position: int = 0, parity: int = 0):
        """(state, conv) for unpacked states, (state, scales, conv) for packed states."""
        cdim = self.module.conv_kernel_size
        row = 2 * slot + parity
        state = host_copy(self.recurrent_state[row : row + 1])
        conv = host_copy(self.conv_state[slot, :, :cdim])
        if not self.packed:
            return state, conv
        return state, host_copy(self.recurrent_scales[row : row + 1]), conv


    def unstash(self, slot, stashed, position: int = 0, parity: int = 0):
        cdim = self.module.conv_kernel_size
        row = 2 * slot + parity
        if not self.packed:
            state, conv = stashed
        else:
            state, scales, conv = stashed
            self.recurrent_scales[row : row + 1].copy_(scales)
        self.recurrent_state[row : row + 1].copy_(state)
        self.conv_state[slot, :, :cdim].copy_(conv)


    def tp_stash_pieces(self):
        """Map this rank's stash into the checkpoint, one entry per tensor in stash() order.

        Packed states stash (state, scales, conv), unpacked states (state, conv). None entries when the module is not split across ranks."""
        m = self.module
        first = getattr(m, "tp_kv_first", None)
        if first is None:
            return [None] * (3 if self.packed else 2)
        nk, nv, kd, vd = m.num_k_heads, m.num_v_heads, m.k_head_dim, m.v_head_dim
        gk = m.tp_k_heads_total
        G = nv // nk
        P = getattr(m, "num_householder", 1)
        assert m.fdim_qkv == (1 + P) * nk * kd + P * nv * vd, "conv channel layout differs from q|k|v, cannot map the stash"

        state_mapping = {"dim": 2, "total": gk * G, "pieces": [(0, nv, first * G)]}
        conv_mapping = {"dim": 0, "total": (1 + P) * gk * kd + P * gk * G * vd, "pieces": [
            (0, nk * kd, first * kd),
            (nk * kd, (1 + P) * nk * kd, (gk + first * P) * kd),
            ((1 + P) * nk * kd, m.fdim_qkv, (1 + P) * gk * kd + first * G * P * vd),
        ]}
        return [state_mapping, state_mapping, conv_mapping] if self.packed else [state_mapping, conv_mapping]


    def tp_export(self, plan):
        return {
            "cls": GDNLayerState,
            "args": {
                "cache_id": self.cache_id,
                "max_history": self.max_history,
                "max_batch_size": self.max_batch_size,
                "state_format": self.state_format,
            }
        }


class GatedDeltaNet(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        hidden_size: int,
        k_head_dim: int,
        v_head_dim: int,
        num_k_heads: int,
        num_v_heads: int,
        rms_norm_eps: float,
        conv_kernel_size: int,
        beta_scale: float = 1.0,
        num_householder: int = 1,
        key_a_log: str | None = None,
        key_dt_bias: str | None = None,
        key_conv1d: str | None = None,
        key_conv1d_q: str | None = None,
        key_conv1d_k: str | None = None,
        key_conv1d_v: str | None = None,
        key_fused_ba: str | None = None,
        key_fused_qkvz: str | None = None,
        key_qkv: str | None = None,
        key_qkv_alt: list | None = None,
        key_q: str | None = None,
        key_k: str | None = None,
        key_v: str | None = None,
        key_z: str | None = None,
        key_b: str | None = None,
        key_a: str | None = None,
        key_f_a: str | None = None,
        key_f_b: str | None = None,
        key_g_a: str | None = None,
        key_g_b: str | None = None,
        key_f: str | None = None,
        key_g: str | None = None,
        gate_lower_bound: float | None = None,
        key_norm: str | None = None,
        norm_gate_first: bool = False,
        norm_groups: int = 1,
        key_o: str | None = None,
        a_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        conv1d_weight: torch.Tensor | None = None,
        conv1d_bias: torch.Tensor | None = None,
        qkv_proj: Linear | None = None,
        q_proj: Linear | None = None,
        k_proj: Linear | None = None,
        v_proj: Linear | None = None,
        z_proj: Linear | None = None,
        b_proj: Linear | None = None,
        a_proj: Linear | None = None,
        norm: GatedRMSNorm | None = None,
        o_proj: Linear | None = None,
        f_a_proj: Linear | None = None,
        f_b_proj: Linear | None = None,
        g_a_proj: Linear | None = None,
        g_b_proj: Linear | None = None,
        qmap: str | None = None,
        out_dtype: torch.dtype | None = None,
        select_hq_bits: int = 0,
        qbits_key: str = "bits",
    ):
        super().__init__(config, key, None)
        self.module_name = "GatedDeltaNet"

        self.q_priority = 1 + select_hq_bits
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.k_head_dim = k_head_dim
        self.v_head_dim = v_head_dim
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.num_v_groups = num_v_heads // num_k_heads if num_k_heads else 0
        self.rms_norm_eps = rms_norm_eps
        self.conv_kernel_size = conv_kernel_size
        self.k_dim = self.k_head_dim * self.num_k_heads
        self.v_dim = self.v_head_dim * self.num_v_heads
        self.beta_scale = beta_scale
        self.num_householder = num_householder
        self.norm_gate_first = norm_gate_first
        self.norm_groups = norm_groups

        self.out_dtype = out_dtype

        # Standard GDN has P=1; Gated DeltaProduct (NemoChonk / Mistral 5) has P=3 Householder
        # updates per token, folded into length seqlen * P over standard GDN kernels.
        self.step_qkv_dim = 2 * self.num_k_heads * self.k_head_dim + self.num_v_heads * self.v_head_dim
        self.fdim_qkv = (1 + num_householder) * self.num_k_heads * self.k_head_dim + num_householder * self.num_v_heads * self.v_head_dim
        self.fdim_qkvz = self.fdim_qkv + self.num_v_heads * self.v_head_dim
        self.fdim_ba = (1 + num_householder) * self.num_v_heads

        # KDA mode (GLM5.3/Kimi linear attention): per-k-channel decay from a low-rank forget
        # gate (f_a/f_b + per-channel dt_bias + per-head A_log, "safe gate" when
        # gate_lower_bound is set), a low-rank sigmoid output gate (g_a/g_b) in place of z,
        # and in-kernel q/k l2norm. Shares the conv, projections, cache and rewind machinery
        # Direct form (Ling 3.x, no_kda_lora): full-rank forget- and output-gate projections
        # (key_f/key_g), quantized like the other projections
        self.kda = key_f_a is not None or key_f is not None
        self.kda_direct = key_f is not None
        self.gate_lower_bound = gate_lower_bound
        self.key_f_a = key_f_a
        self.key_f_b = key_f_b
        self.key_g_a = key_g_a
        self.key_g_b = key_g_b

        if self.num_k_heads == 0:
            return

        if self.kda_direct:
            assert key_g and not (key_f_a or key_f_b or key_g_a or key_g_b), \
                "Direct KDA gates take key_f and key_g alone"
        elif self.kda:
            assert key_f_b and key_g_a and key_g_b, \
                "KDA mode requires key_f_a, key_f_b, key_g_a and key_g_b"
            assert (key_b or b_proj is not None) and not key_a, \
                "KDA mode takes key_b for beta; decay comes from the f projections"
            assert num_k_heads == num_v_heads and k_head_dim == v_head_dim, \
                "KDA mode requires uniform head geometry"

        if key_qkv or (key_z and not key_q):
            assert key_qkv and (key_z or self.kda), \
                "GatedDeltaNet split qkv/z projections require both key_qkv and key_z"
        if key_q or key_k or key_v:
            assert key_q and key_k and key_v and key_z, \
                "GatedDeltaNet separate q/k/v projections require key_q, key_k, key_v, and key_z"
        if (key_b or key_a) and not self.kda:
            assert key_b and key_a, \
                "GatedDeltaNet split b/a projections require both key_b and key_a"

        self.q_proj = None
        self.k_proj = None
        self.v_proj = None
        if key_fused_qkvz:
            self.qkvz_proj = Linear(
                config,
                f"{key}.{key_fused_qkvz}",
                hidden_size,
                self.fdim_qkvz,
                qmap = qmap + ".input",
                out_dtype = torch.float,
                select_hq_bits = select_hq_bits,
                qbits_key = qbits_key,
                qgroup = key + ".qkvz",
            )
            self.qkv_proj = None
            self.z_proj = None
            self.register_submodule(self.qkvz_proj)
        elif q_proj is not None:
            self.q_proj = q_proj
            self.k_proj = k_proj
            self.v_proj = v_proj
            self.z_proj = z_proj
            self.qkvz_proj = None
            self.qkv_proj = None
            for m in (self.q_proj, self.k_proj, self.v_proj, self.z_proj):
                self.register_submodule(m)
        elif key_q:
            qmap_in = qmap + ".input" if qmap else None
            self.q_proj = Linear(
                config, f"{key}.{key_q}", hidden_size, self.k_dim,
                qmap = qmap_in, out_dtype = torch.half, trim_padded_out = True,
                select_hq_bits = select_hq_bits, qbits_key = qbits_key,
            )
            self.k_proj = Linear(
                config, f"{key}.{key_k}", hidden_size, self.k_dim * num_householder,
                qmap = qmap_in, out_dtype = torch.half, trim_padded_out = True,
                select_hq_bits = select_hq_bits, qbits_key = qbits_key,
            )
            self.v_proj = Linear(
                config, f"{key}.{key_v}", hidden_size, self.v_dim * num_householder,
                qmap = qmap_in, out_dtype = torch.half, trim_padded_out = True,
                select_hq_bits = select_hq_bits, qbits_key = qbits_key,
            )
            self.z_proj = Linear(
                config, f"{key}.{key_z}", hidden_size, self.v_dim,
                qmap = qmap_in, out_dtype = torch.float, trim_padded_out = True,
                select_hq_bits = select_hq_bits, qbits_key = qbits_key,
            )
            self.qkvz_proj = None
            self.qkv_proj = None
            for m in (self.q_proj, self.k_proj, self.v_proj, self.z_proj):
                self.register_submodule(m)
        elif qkv_proj:
            self.qkv_proj = qkv_proj
            self.z_proj = z_proj
            self.qkvz_proj = None
            self.register_submodule(self.qkv_proj)
            self.register_submodule(self.z_proj)
        elif key_qkv:
            self.qkv_proj = Linear(
                config,
                f"{key}.{key_qkv}",
                hidden_size,
                self.fdim_qkv,
                qmap = qmap + ".input",
                out_dtype = torch.float,
                alt_key = None if not key_qkv_alt else [f"{key}.{x}" for x in key_qkv_alt],
                select_hq_bits = select_hq_bits,
                qbits_key = qbits_key,
                qgroup = key + ".qkvz",
            )
            self.qkvz_proj = None
            self.register_submodule(self.qkv_proj)
            if key_z:
                self.z_proj = Linear(
                    config,
                    f"{key}.{key_z}",
                    hidden_size,
                    self.v_dim,
                    qmap = qmap + ".input",
                    out_dtype = torch.float,
                    select_hq_bits = select_hq_bits,
                    qbits_key = qbits_key,
                    qgroup = key + ".qkvz",
                )
                self.register_submodule(self.z_proj)
            else:
                self.z_proj = None
        else:
            self.qkvz_proj = None
            self.qkv_proj = None
            self.z_proj = None

        if key_fused_ba:
            self.ba_proj = Linear(config, f"{key}.{key_fused_ba}", hidden_size, self.fdim_ba, qmap = None, out_dtype = torch.float, pad_to = 1)
            self.b_proj = None
            self.a_proj = None
            self.register_submodule(self.ba_proj)
        elif b_proj:
            self.b_proj = b_proj
            self.a_proj = a_proj
            self.ba_proj = None
            self.register_submodule(self.b_proj)
            self.register_submodule(self.a_proj)
        elif key_b and self.kda:
            self.b_proj = Linear(config, f"{key}.{key_b}", hidden_size, self.num_v_heads, qmap = None, out_dtype = torch.float, pad_to = 1)
            self.a_proj = None
            self.ba_proj = None
            self.register_submodule(self.b_proj)
        elif key_b:
            self.b_proj = Linear(config, f"{key}.{key_b}", hidden_size, self.num_v_heads * num_householder, qmap = None, out_dtype = torch.float, pad_to = 1)
            self.a_proj = Linear(config, f"{key}.{key_a}", hidden_size, self.num_v_heads, qmap = None, out_dtype = torch.float, pad_to = 1)
            self.ba_proj = None
            self.register_submodule(self.b_proj)
            self.register_submodule(self.a_proj)
        else:
            self.b_proj = None
            self.a_proj = None
            self.ba_proj = None

        # KDA low-rank forget-gate and output-gate projections. Kept in fp16 (qmap = None):
        # the reference fp8 checkpoints exclude them from quantization, which is a strong
        # sensitivity signal
        self.f_proj = self.g_proj = None
        if self.kda_direct:
            self.f_proj = Linear(config, f"{key}.{key_f}", hidden_size, self.k_dim, qmap = qmap, out_dtype = torch.float, select_hq_bits = select_hq_bits)
            self.g_proj = Linear(config, f"{key}.{key_g}", hidden_size, self.v_dim, qmap = qmap, out_dtype = torch.float, select_hq_bits = select_hq_bits)
            self.register_submodule(self.f_proj)
            self.register_submodule(self.g_proj)
            self.f_a_proj = self.f_b_proj = self.g_a_proj = self.g_b_proj = None
        elif self.kda and f_a_proj is not None:
            # Prebuilt (TP import)
            self.f_a_proj = f_a_proj
            self.f_b_proj = f_b_proj
            self.g_a_proj = g_a_proj
            self.g_b_proj = g_b_proj
            for m in (self.f_a_proj, self.f_b_proj, self.g_a_proj, self.g_b_proj):
                self.register_submodule(m)
        elif self.kda:
            self.f_a_proj = Linear(config, f"{key}.{key_f_a}", hidden_size, self.k_head_dim, qmap = None, out_dtype = torch.float, pad_to = 1)
            self.f_b_proj = Linear(config, f"{key}.{key_f_b}", self.k_head_dim, self.k_dim, qmap = None, out_dtype = torch.float, pad_to = 1)
            self.g_a_proj = Linear(config, f"{key}.{key_g_a}", hidden_size, self.v_head_dim, qmap = None, out_dtype = torch.float, pad_to = 1)
            self.g_b_proj = Linear(config, f"{key}.{key_g_b}", self.v_head_dim, self.v_dim, qmap = None, out_dtype = torch.float, pad_to = 1)
            for m in (self.f_a_proj, self.f_b_proj, self.g_a_proj, self.g_b_proj):
                self.register_submodule(m)
        else:
            self.f_a_proj = self.f_b_proj = self.g_a_proj = self.g_b_proj = None

        if o_proj:
            self.o_proj = o_proj
            self.register_submodule(self.o_proj)
        else:
            self.o_proj = Linear(
                config,
                f"{key}.{key_o}",
                self.v_head_dim * self.num_v_heads,
                hidden_size,
                qmap = qmap + ".output" if qmap else None,
                out_dtype = self.out_dtype,
                select_hq_bits = select_hq_bits,
                qbits_key = qbits_key,
                qgroup = key + ".o",
                allow_input_padding = key_q is not None,
                trim_padded_out = key_q is not None,
            )
            self.register_submodule(self.o_proj)

        if norm is not None:
            self.norm = norm
            self.register_submodule(self.norm)
        else:
            self.norm = GatedRMSNorm(
                config, f"{key}.{key_norm}", self.rms_norm_eps, out_dtype = torch.half,
                groups = norm_groups, gate_first = norm_gate_first,
                gate_activation = "sigmoid" if self.kda else "silu")
            self.register_submodule(self.norm)

        self.a_log = None
        self.dt_bias = None
        self.dt_bias_bc = None
        self.dt_bias_bc_filled = False
        self.conv1d_weight = None
        self.conv1d_weight_flat = None
        self.conv1d_bias = None
        self.conv1d_q_weight = None
        self.conv1d_k_weight = None
        self.conv1d_v_weight = None

        if dt_bias is not None:
            self.a_log = a_log
            self.dt_bias = dt_bias
            self.key_a_log = None
            self.key_dt_bias = None
        else:
            self.key_a_log = f"{key}.{key_a_log}"
            self.key_dt_bias = f"{key}.{key_dt_bias}"
        if conv1d_weight is not None:
            self.conv1d_weight = conv1d_weight
            self.conv1d_bias = conv1d_bias
            self.key_conv1d_weight = None
            self.key_conv1d_bias = None
            self.key_conv1d_q_weight = None
            self.key_conv1d_k_weight = None
            self.key_conv1d_v_weight = None
        else:
            conv_key = key_conv1d or "conv1d"
            self.key_conv1d_weight = f"{key}.{conv_key}.weight"
            self.key_conv1d_bias = f"{key}.{conv_key}.bias"
            self.key_conv1d_q_weight = f"{key}.{key_conv1d_q}" if key_conv1d_q else None
            self.key_conv1d_k_weight = f"{key}.{key_conv1d_k}" if key_conv1d_k else None
            self.key_conv1d_v_weight = f"{key}.{key_conv1d_v}" if key_conv1d_v else None

        self.conv_dim = self.k_head_dim * self.num_k_heads

        self.caps.update({
            "recurrent_cache": True
        })
        self.layer_state_cls = GDNLayerState

        self.bc = None
        self.bc_split = False
        # Runtime LoRA routing, refreshed when an adapter is attached or detached (_lora_refresh)
        self._lora_epoch = -1
        self._lora_bc = True
        self._lora_qkvz = False
        self.bsz1_pa_args = []
        self.ba_weight_t = None
        self.ba_bias = None
        self.ba_weight_filled = False

        self.recurrent_layers = []
        self.tp_recurrent_lookup = {}
        self.tp_reduce = False
        self.has_split_cache = False


    @override
    def optimizer_targets(self):
        if self.qkvz_proj is not None:
            return [[
                self.qkvz_proj.optimizer_targets(),
                self.o_proj.optimizer_targets(),
            ]]

        if self.q_proj is not None:
            in_group = (
                self.q_proj.optimizer_targets()
                + self.k_proj.optimizer_targets()
                + self.v_proj.optimizer_targets()
                + (self.z_proj.optimizer_targets() if self.z_proj is not None else [])
            )
            return [[in_group, self.o_proj.optimizer_targets()]]

        targets = []
        if self.qkv_proj is not None:
            targets.append(self.qkv_proj.optimizer_targets())
        if self.z_proj is not None:
            targets.append(self.z_proj.optimizer_targets())
        if self.kda_direct:
            targets.append(self.f_proj.optimizer_targets())
            targets.append(self.g_proj.optimizer_targets())
        targets.append(self.o_proj.optimizer_targets())
        return [targets]


    def load_local(self, device, **kwargs):

        if self.num_k_heads == 0:
            return

        # Recurrent states
        for rl in self.recurrent_layers:
            rl.alloc(device)

        is_quantized = (
            self.qkvz_proj is not None and self.qkvz_proj.quant_format_id() == "exl3" and
            self.ba_proj is not None and self.ba_proj.quant_format_id() is None and
            self.o_proj is not None and self.o_proj.quant_format_id() == "exl3"
        )

        if is_quantized:
            self.bsz1_pa_args = [
                (device, (1, self.fdim_qkv, 1), torch.bfloat16),
                (device, (1, 1, self.num_v_heads, self.v_head_dim), torch.bfloat16, "a"),
                (device, (1, 1, self.num_v_heads), torch.bfloat16),
                (device, (1, 1, self.num_v_heads), torch.float),
                (device, (1, 1, self.fdim_qkvz), torch.float),
                (device, (1, 1, self.fdim_ba), torch.float),
                (device, (1, self.fdim_qkv, self.conv_kernel_size + 1), torch.bfloat16, "a"),
                (device, (1, self.fdim_qkv, 2), torch.bfloat16, "b"),
                (device, (1, 1, self.num_v_heads, self.v_head_dim), torch.bfloat16, "b"),
                (device, (1, 1, self.num_v_heads * self.v_head_dim), torch.half),
            ]

            self.bc = ext.BC_GatedDeltaNet(
                *(g_tensor_cache.get(*arg) for arg in self.bsz1_pa_args),
                self.qkvz_proj.inner.bc,
                self.ba_proj.inner.bc,
                self.dt_bias,
                self.a_log,
                self.num_k_heads,
                self.num_v_heads,
                self.k_head_dim,
                self.v_head_dim,
                self.conv1d_weight,
                self.conv1d_bias,
                self.norm.bc,
                self.o_proj.inner.bc,
                self.beta_scale
            )

        # Fuse conv1d weights and cache the flattened weight (normally done lazily in forward,
        # needed here for the split-projection batched call)
        if self.conv1d_weight is None and self.conv1d_q_weight is not None:
            self.conv1d_weight = torch.cat([
                self.conv1d_q_weight,
                self.conv1d_k_weight,
                self.conv1d_v_weight,
            ], dim = 0)
            self.conv1d_q_weight = None
            self.conv1d_k_weight = None
            self.conv1d_v_weight = None
        if self.conv1d_weight_flat is None and self.conv1d_weight is not None:
            self.conv1d_weight_flat = self.conv1d_weight.squeeze(1).contiguous()

        is_quantized_split = (
            _bc_gdn_enable and device != torch.device("cpu") and
            self.qkvz_proj is None and self.ba_proj is None and
            self.qkv_proj is not None and self.qkv_proj.quant_type == "exl3" and
            self.z_proj is not None and self.z_proj.quant_type == "exl3" and
            self.b_proj is not None and self.b_proj.quant_type == "fp16" and
            self.a_proj is not None and self.a_proj.quant_type == "fp16" and
            self.o_proj is not None and self.o_proj.quant_type == "exl3" and
            self.conv1d_weight_flat is not None and
            self.conv1d_weight_flat.dtype == torch.bfloat16 and
            (self.conv1d_bias is None or self.conv1d_bias.dtype == torch.bfloat16) and
            self.dt_bias is not None and self.dt_bias.dtype in (torch.bfloat16, torch.float32)
        )

        # Fused GDN ops read dt_bias as bf16; checkpoints like SenseNova-Loop store it in fp32.
        # Allocate the bf16 shadow here and fill on first forward (dt_bias may still be deferred).
        if self.dt_bias is not None and self.dt_bias.dtype != torch.bfloat16:
            self.dt_bias_bc = torch.empty_like(self.dt_bias, dtype = torch.bfloat16)
            self.dt_bias_bc_filled = False
        else:
            self.dt_bias_bc = None
            self.dt_bias_bc_filled = True

        if is_quantized_split:
            # Merge the small unquantized b/a projections into a single fp16 GEMV. The weights may
            # not be materialized yet (deferred load), so only allocate here — the BC keeps a
            # reference — and copy the actual values in on the first forward pass
            nv, hv = self.num_v_heads, self.v_head_dim
            self.ba_weight_t = torch.empty((2 * nv, self.hidden_size), dtype = torch.half, device = device)
            has_bias = (
                self.b_proj.inner.get_bias_tensor() is not None or
                self.a_proj.inner.get_bias_tensor() is not None
            )
            self.ba_bias = torch.empty((2 * nv,), dtype = torch.half, device = device) if has_bias else None
            self.ba_weight_filled = False

            self.bc = ext.BC_GatedDeltaNetSplit(
                self.qkv_proj.inner.bc,
                self.z_proj.inner.bc,
                self.o_proj.inner.bc,
                self.ba_weight_t,
                self.ba_bias,
                # the b/a linears behind the merged GEMV, for their runtime LoRA deltas
                self.b_proj.inner.bc,
                self.a_proj.inner.bc,
                self.dt_bias_bc if self.dt_bias_bc is not None else self.dt_bias,
                self.a_log,
                self.num_k_heads,
                nv,
                self.k_head_dim,
                hv,
                self.conv1d_weight_flat,
                self.conv1d_bias,
                self.norm.bc,
                self.beta_scale
            )
            self.bc_split = True

            # Sliced qkv+z bundle: both projections read x and are cut into equal-width column
            # slices run as one launch (SlicedMultiLinear); the graph object gets the tables, the
            # eager path (m <= 32) uses them directly
            self.multi_qkvz = None
            if (
                _qkv_slice_enable and
                self.qkv_proj.inner.bias is None and self.z_proj.inner.bias is None and
                self.qkv_proj.inner.K == self.z_proj.inner.K and
                self.qkv_proj.in_features == self.z_proj.in_features
            ):
                try:
                    self.multi_qkvz = SlicedMultiLinear(self.device, [self.qkv_proj, self.z_proj])
                except (ValueError, AssertionError):
                    self.multi_qkvz = None
                # Unfusing policy judged on the slice width (see attn.py)
                if self.multi_qkvz is not None and not self.config.infer_params.use_mgemm(
                    self.multi_qkvz.K, self.multi_qkvz.width, self.multi_qkvz.mul1, device,
                ):
                    self.multi_qkvz = None
            if self.multi_qkvz is not None:
                mq = self.multi_qkvz
                self.bc.set_qkvz_bundle(mq.ptrs_trellis, mq.ptrs_suh, mq.ptrs_svh, mq.meta, mq.K, bool(mq.mcg), bool(mq.mul1))
                # fp32 outputs: the mgemm C argument carries the dtype and slice width only
                self.prealloc_qkvz_carrier = g_tensor_cache.get(device, (mq.num_slices, 1, mq.width), torch.float, "qkvzc_1")

        is_quantized_gdp = (
            _bc_gdn_enable and device != torch.device("cpu") and not self.kda and
            self.qkvz_proj is None and self.qkv_proj is None and self.ba_proj is None and
            self.q_proj is not None and self.q_proj.quant_type == "exl3" and
            self.k_proj is not None and self.k_proj.quant_type == "exl3" and
            self.v_proj is not None and self.v_proj.quant_type == "exl3" and
            self.z_proj is not None and self.z_proj.quant_type == "exl3" and
            self.b_proj is not None and self.b_proj.quant_type == "fp16" and
            self.a_proj is not None and self.a_proj.quant_type == "fp16" and
            self.o_proj is not None and self.o_proj.quant_type == "exl3" and
            self.q_proj.out_features == self.k_dim and
            self.k_proj.out_features == self.k_dim * self.num_householder and
            self.v_proj.out_features == self.v_dim * self.num_householder and
            self.z_proj.out_features == self.v_dim and
            self.o_proj.in_features == self.v_dim and
            self.o_proj.out_features == self.hidden_size and
            self.conv1d_weight_flat is not None and
            self.conv1d_weight_flat.dtype == torch.bfloat16 and
            (self.conv1d_bias is None or self.conv1d_bias.dtype == torch.bfloat16) and
            self.dt_bias is not None and self.dt_bias.dtype in (torch.bfloat16, torch.float32)
        )

        if is_quantized_gdp:
            nv, hv, P = self.num_v_heads, self.v_head_dim, self.num_householder
            self.ba_weight_t = torch.empty(((P + 1) * nv, self.hidden_size), dtype = torch.half, device = device)
            has_bias = (
                self.b_proj.inner.get_bias_tensor() is not None or
                self.a_proj.inner.get_bias_tensor() is not None
            )
            self.ba_bias = torch.empty(((P + 1) * nv,), dtype = torch.half, device = device) if has_bias else None
            self.ba_weight_filled = False

            self.bc = ext.BC_GatedDeltaNetSplit(
                self.q_proj.inner.bc,
                self.k_proj.inner.bc,
                self.v_proj.inner.bc,
                self.z_proj.inner.bc,
                self.o_proj.inner.bc,
                self.ba_weight_t,
                self.ba_bias,
                self.b_proj.inner.bc,
                self.a_proj.inner.bc,
                self.dt_bias_bc if self.dt_bias_bc is not None else self.dt_bias,
                self.a_log,
                self.num_k_heads,
                nv,
                self.k_head_dim,
                hv,
                P,
                self.gate_lower_bound is not None,
                float(self.gate_lower_bound or 0.0),
                self.conv1d_weight_flat,
                self.conv1d_bias,
                self.norm.bc,
                self.beta_scale,
            )
            self.bc_split = True

            self.multi_qkvz = None
            projs = [self.q_proj, self.k_proj, self.v_proj, self.z_proj]
            if (
                _qkv_slice_enable and
                all(p.inner.bias is None for p in projs) and
                len({p.inner.K for p in projs}) == 1 and
                len({p.in_features for p in projs}) == 1
            ):
                try:
                    self.multi_qkvz = SlicedMultiLinear(self.device, projs)
                except (ValueError, AssertionError):
                    self.multi_qkvz = None
                if self.multi_qkvz is not None and not self.config.infer_params.use_mgemm(
                    self.multi_qkvz.K, self.multi_qkvz.width, self.multi_qkvz.mul1, device,
                ):
                    self.multi_qkvz = None
            if self.multi_qkvz is not None:
                mq = self.multi_qkvz
                self.bc.set_qkvz_bundle(mq.ptrs_trellis, mq.ptrs_suh, mq.ptrs_svh, mq.meta, mq.K, bool(mq.mcg), bool(mq.mul1))
                self.prealloc_qkvz_carrier = g_tensor_cache.get(device, (mq.num_slices, 1, mq.width), torch.float, "qkvzc_1")

        is_quantized_kda = (
            _bc_gdn_enable and device != torch.device("cpu") and self.kda and
            self.qkv_proj is not None and self.qkv_proj.quant_type == "exl3" and
            self.o_proj is not None and self.o_proj.quant_type == "exl3" and
            all(p is not None and p.quant_type == "fp16" for p in
                (self.b_proj, self.f_a_proj, self.f_b_proj, self.g_a_proj, self.g_b_proj)) and
            self.conv1d_weight_flat is not None and
            self.conv1d_weight_flat.dtype == torch.bfloat16 and
            (self.conv1d_bias is None or self.conv1d_bias.dtype == torch.bfloat16) and
            self.dt_bias is not None
        )

        if is_quantized_kda:
            # The gate op reads dt_bias as bf16; converted models may round-trip it as fp32
            # (exact for originally-bf16 values). Allocated here, FILLED in the deferred-fill
            # block on the first forward: at this point dt_bias may still be an unfilled
            # deferred tensor, and a .to() would copy garbage
            self.dt_bias_bc = torch.empty_like(self.dt_bias, dtype = torch.bfloat16)
            # Transposed fp16 copies of the small projections for the graph GEMVs; weights may
            # not be materialized yet (deferred load) so only allocate here and fill on the
            # first forward (the BC keeps references)
            nv, hk, hv = self.num_v_heads, self.k_head_dim, self.v_head_dim
            hs = self.hidden_size
            self.kda_b_t = torch.empty((nv, hs), dtype = torch.half, device = device)
            self.kda_fa_t = torch.empty((hk, hs), dtype = torch.half, device = device)
            self.kda_fb_t = torch.empty((nv * hk, hk), dtype = torch.half, device = device)
            self.kda_ga_t = torch.empty((hv, hs), dtype = torch.half, device = device)
            self.kda_gb_t = torch.empty((nv * hv, hv), dtype = torch.half, device = device)
            self.ba_weight_filled = False

            self.bc = ext.BC_GatedDeltaNetSplit(
                self.qkv_proj.inner.bc,
                self.o_proj.inner.bc,
                self.kda_b_t,
                self.kda_fa_t,
                self.kda_fb_t,
                self.kda_ga_t,
                self.kda_gb_t,
                self.dt_bias_bc,
                self.a_log,
                float(self.gate_lower_bound or 0.0),
                self.num_k_heads,
                nv,
                self.k_head_dim,
                hv,
                self.conv1d_weight_flat,
                self.conv1d_bias,
                self.norm.bc,
                self.beta_scale
            )
            self.bc_split = True


    @override
    def load(self, device: torch.Device, **kwargs):
        super().load(device, **kwargs)
        if self.key_a_log is not None:
            self.a_log = self.config.stc.get_tensor(self.key_a_log, self.device, optional = False, allow_bf16 = True)
            # Kimi Linear stores A_log as (1, 1, H, 1); the kernels take it as (H,)
            self.a_log = self.a_log.reshape(-1)
            self.dt_bias = self.config.stc.get_tensor(self.key_dt_bias, self.device, optional = False, allow_bf16 = True)
        if self.key_conv1d_weight is not None:
            # no_defer: load_local concatenates/flattens (copies) these immediately, which a
            # deferred (unfilled) tensor would corrupt
            self.conv1d_weight = self.config.stc.get_tensor(self.key_conv1d_weight, self.device, optional = True, allow_bf16 = True, no_defer = True)
            self.conv1d_bias = self.config.stc.get_tensor(self.key_conv1d_bias, self.device, optional = True, allow_bf16 = True, no_defer = True)
            if self.conv1d_weight is None:
                def _load_conv_part(k):
                    t = self.config.stc.get_tensor(f"{k}.weight", self.device, optional = True, allow_bf16 = True, no_defer = True)
                    if t is None:
                        t = self.config.stc.get_tensor(k, self.device, optional = False, allow_bf16 = True, no_defer = True)
                    return t.unsqueeze(1) if t.dim() == 2 else t
                self.conv1d_q_weight = _load_conv_part(self.key_conv1d_q_weight)
                self.conv1d_k_weight = _load_conv_part(self.key_conv1d_k_weight)
                self.conv1d_v_weight = _load_conv_part(self.key_conv1d_v_weight)
        self.norm.load(device, **kwargs)
        self.load_local(device, **kwargs)


    @override
    def unload(self):
        if self.bc is not None:
            # for arg in self.bsz1_pa_args:
            #     g_tensor_cache.drop(*arg)
            self.bc = None
            self.bc_split = False
            self.bsz1_pa_args = []
        self.ba_weight_t = None
        self.ba_bias = None
        self.ba_weight_filled = False
        self.multi_qkvz = None
        self.prealloc_qkvz_carrier = None
        self.a_log = None
        self.dt_bias = None
        self.dt_bias_bc = None
        self.dt_bias_bc_filled = False
        self.conv1d_weight = None
        self.conv1d_weight_flat = None
        self.conv1d_bias = None
        self.conv1d_q_weight = None
        self.conv1d_k_weight = None
        self.conv1d_v_weight = None
        self.norm.unload()
        for cl in self.recurrent_layers:
            cl.free()
        super().unload()


    def split_fused_inputs(self, mixed_qkvz, mixed_ba):
        # mixed_qkvz and mixed_ba have same (bsz, seqlen)
        # both are contiguous
        bsz, seqlen, _ = mixed_qkvz.shape

        mixed_qkvz = mixed_qkvz.view(
            bsz,
            seqlen,
            self.num_k_heads,
            2 * self.k_head_dim + 2 * self.v_head_dim * self.num_v_heads // self.num_k_heads,
        )
        mixed_ba = mixed_ba.view(
            bsz,
            seqlen,
            self.num_k_heads,
            2 * self.num_v_heads // self.num_k_heads
        )

        split_arg_list_qkvz = [
            self.k_head_dim,
            self.k_head_dim,
            (self.num_v_groups * self.v_head_dim),
            (self.num_v_groups * self.v_head_dim),
        ]
        split_arg_list_ba = [
            self.num_v_heads // self.num_k_heads,
            self.num_v_heads // self.num_k_heads
        ]
        q, k, v, z = torch.split(mixed_qkvz, split_arg_list_qkvz, dim = 3)
        b, a = torch.split(mixed_ba, split_arg_list_ba, dim = 3)

        q = q.reshape(bsz, seqlen, -1)
        k = k.reshape(bsz, seqlen, -1)
        v = v.reshape(bsz, seqlen, -1)
        z = z.reshape(bsz, seqlen, -1, self.v_head_dim)
        b = b.reshape(bsz, seqlen, self.num_v_heads)
        a = a.reshape(bsz, seqlen, self.num_v_heads)
        mixed_qkv = torch.cat((q, k, v), dim = -1)
        mixed_qkv = mixed_qkv.transpose(1, 2)
        return mixed_qkv, z, b, a


    def _bc_configure_slot_kda(self, bsz: int, seqlen: int, history: bool, rsl = None):
        device = self.device
        f = self.fdim_qkv
        nv, hk, hv = self.num_v_heads, self.k_head_dim, self.v_head_dim
        qkv             = g_tensor_cache.get(device, (bsz, seqlen, f), torch.float, "s_qkv")
        z               = g_tensor_cache.get(device, (bsz, seqlen, nv, hv), torch.float, "s_z")
        b_out           = g_tensor_cache.get(device, (bsz, seqlen, nv), torch.float, "s_kb")
        fa_out          = g_tensor_cache.get(device, (bsz, seqlen, hk), torch.float, "s_kfa")
        fb_out          = g_tensor_cache.get(device, (bsz, seqlen, nv * hk), torch.float, "s_kfb")
        ga_out          = g_tensor_cache.get(device, (bsz, seqlen, hv), torch.float, "s_kga")
        if history:
            # Speculative-pass slot: the scan inputs land in the cache's staging buffers, which
            # the rewind replays from (see GDNLayerState); the slot is bound to that cache
            conv_out, beta, g = rsl.staged_views(bsz, seqlen)
            g = g.view(bsz, seqlen, nv, hk)
        else:
            beta            = g_tensor_cache.get(device, (bsz, seqlen, nv), torch.bfloat16, "s_beta")
            g               = g_tensor_cache.get(device, (bsz, seqlen, nv, hk), torch.float, "s_kg4")
            conv_out        = g_tensor_cache.get(device, (bsz, seqlen, f), torch.bfloat16, "s_conv")
        mixed_qkv       = g_tensor_cache.get(device, (bsz, f, seqlen), torch.bfloat16, "s_mqkv")
        core_attn_out   = g_tensor_cache.get(device, (bsz, seqlen, nv, hv), torch.bfloat16, "s_cao")
        core_attn_out_f = g_tensor_cache.get(device, (bsz, seqlen, nv * hv), torch.half, "s_caof")
        qkv_xh = g_tensor_cache.get(device, (bsz, seqlen, self.hidden_size), torch.half, "s_qkv_xh")
        o_xh   = g_tensor_cache.get(device, (bsz, seqlen, nv * hv), torch.half, "s_o_xh")
        self.bc.configure_slot_kda(
            bsz, seqlen, history,
            qkv, z, b_out, fa_out, fb_out, ga_out, beta, g, mixed_qkv, conv_out,
            core_attn_out, core_attn_out_f, qkv_xh, o_xh,
        )
        if history:
            self.bc.set_stage_key(bsz, seqlen, True, id(rsl))

    def project_qkvz_sliced(self, x: torch.Tensor, bsz: int, seqlen: int) -> tuple:
        """qkv and z projections as one sliced mgemm (fp32 outputs, like the Linears); m <= 32"""
        mq = self.multi_qkvz
        m = bsz * seqlen
        hidden = self.qkv_proj.in_features
        x = x.half()
        if x.shape[-1] < hidden:
            x = torch.nn.functional.pad(x, (0, hidden - x.shape[-1]))
        x = x.contiguous().view(1, m, hidden)
        xh = torch.empty((mq.num_src, m, hidden), dtype = torch.half, device = x.device)
        qkv = torch.empty((bsz, seqlen, self.qkv_proj.out_features), dtype = torch.float, device = x.device)
        z = torch.empty((bsz, seqlen, self.z_proj.out_features), dtype = torch.float, device = x.device)
        c_ptrs = mq.c_ptrs([qkv.view(m, -1), z.view(m, -1)])
        ext.exl3_mgemm(
            x,
            mq.ptrs_trellis,
            self.prealloc_qkvz_carrier.expand(mq.num_slices, m, mq.width),
            mq.ptrs_suh,
            xh,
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
        return qkv, z


    def _bc_configure_slot(self, bsz: int, seqlen: int, history: bool, rsl = None):
        """Allocate (or fetch, if already cached at this exact shape) the per-(bsz, seqlen)
        statics for the BC_GatedDeltaNetSplit graph slot and hand them to C++. Called at most
        once per (bsz, seqlen, history) combination per layer instance, and again for a
        speculative-pass slot when a different cache's state runs through it"""
        device = self.device
        f = self.fdim_qkv
        nv, hv = self.num_v_heads, self.v_head_dim
        qkv             = g_tensor_cache.get(device, (bsz, seqlen, f), torch.float, "s_qkv")
        z               = g_tensor_cache.get(device, (bsz, seqlen, nv, hv), torch.float, "s_z")
        ba              = g_tensor_cache.get(device, (bsz, seqlen, 2 * nv), torch.float, "s_ba")
        if history:
            # Speculative-pass slot: the scan inputs land in the cache's staging buffers, which
            # the rewind replays from (see GDNLayerState); the slot is bound to that cache
            conv_out, beta, g = rsl.staged_views(bsz, seqlen)
        else:
            beta            = g_tensor_cache.get(device, (bsz, seqlen, nv), torch.bfloat16, "s_beta")
            g               = g_tensor_cache.get(device, (bsz, seqlen, nv), torch.float, "s_g")
            conv_out        = g_tensor_cache.get(device, (bsz, seqlen, f), torch.bfloat16, "s_conv")
        mixed_qkv       = g_tensor_cache.get(device, (bsz, f, seqlen), torch.bfloat16, "s_mqkv")
        core_attn_out   = g_tensor_cache.get(device, (bsz, seqlen, nv, hv), torch.bfloat16, "s_cao")
        core_attn_out_f = g_tensor_cache.get(device, (bsz, seqlen, nv * hv), torch.half, "s_caof")
        qkv_xh = g_tensor_cache.get(device, (bsz, seqlen, self.hidden_size), torch.half, "s_qkv_xh")
        z_xh   = g_tensor_cache.get(device, (bsz, seqlen, self.hidden_size), torch.half, "s_z_xh")
        o_xh   = g_tensor_cache.get(device, (bsz, seqlen, nv * hv), torch.half, "s_o_xh")
        self.bc.configure_slot(
            bsz, seqlen, history,
            qkv, z, ba, beta, g, mixed_qkv, conv_out, core_attn_out, core_attn_out_f,
            qkv_xh, z_xh, o_xh,
        )
        if history:
            self.bc.set_stage_key(bsz, seqlen, True, id(rsl))


    def _bc_configure_slot_gdp(self, bsz: int, seqlen: int, history: bool, rsl = None):
        device = self.device
        P = self.num_householder
        f = self.fdim_qkv
        nv, hv = self.num_v_heads, self.v_head_dim
        q_tmp           = g_tensor_cache.get(device, (bsz, seqlen, self.k_dim), torch.float, "sg_q")
        k_tmp           = g_tensor_cache.get(device, (bsz, seqlen, self.k_dim * P), torch.float, "sg_k")
        v_tmp           = g_tensor_cache.get(device, (bsz, seqlen, self.v_dim * P), torch.float, "sg_v")
        qkv             = g_tensor_cache.get(device, (bsz, seqlen, f), torch.float, "s_qkv")
        z               = g_tensor_cache.get(device, (bsz, seqlen, nv, hv), torch.float, "s_z")
        ba              = g_tensor_cache.get(device, (bsz, seqlen, (P + 1) * nv), torch.float, "sg_ba")
        conv_raw        = g_tensor_cache.get(device, (bsz, seqlen, f), torch.bfloat16, "sg_conv_raw")
        if history:
            conv_out, beta, g = rsl.staged_views(bsz, seqlen)
        else:
            beta        = g_tensor_cache.get(device, (bsz, seqlen * P, nv), torch.bfloat16, "sg_beta")
            g           = g_tensor_cache.get(device, (bsz, seqlen * P, nv), torch.float, "sg_g")
            conv_out    = g_tensor_cache.get(device, (bsz, seqlen * P, self.step_qkv_dim), torch.bfloat16, "sg_conv")
        core_attn_exp   = g_tensor_cache.get(device, (bsz, seqlen * P, nv, hv), torch.bfloat16, "sg_cao_exp")
        core_attn_out   = g_tensor_cache.get(device, (bsz, seqlen, nv, hv), torch.bfloat16, "s_cao")
        core_attn_out_f = g_tensor_cache.get(device, (bsz, seqlen, nv * hv), torch.half, "s_caof")
        q_xh = g_tensor_cache.get(device, (bsz, seqlen, self.hidden_size), torch.half, "sg_q_xh")
        k_xh = g_tensor_cache.get(device, (bsz, seqlen, self.hidden_size), torch.half, "sg_k_xh")
        v_xh = g_tensor_cache.get(device, (bsz, seqlen, self.hidden_size), torch.half, "sg_v_xh")
        z_xh = g_tensor_cache.get(device, (bsz, seqlen, self.hidden_size), torch.half, "s_z_xh")
        o_xh = g_tensor_cache.get(device, (bsz, seqlen, nv * hv), torch.half, "s_o_xh")
        self.bc.configure_slot_gdp(
            bsz, seqlen, history,
            q_tmp, k_tmp, v_tmp, qkv, z, ba, beta, g, conv_raw, conv_out,
            core_attn_exp, core_attn_out, core_attn_out_f,
            q_xh, k_xh, v_xh, z_xh, o_xh,
        )
        if history:
            self.bc.set_stage_key(bsz, seqlen, True, id(rsl))


    def _lora_refresh(self):
        # Runtime LoRA routing for this layer, recomputed only when an adapter was attached or
        # detached (lora_epoch): the graphed decode path needs the qkv/q/k/v/z/b/a/o adapters handed
        # to the C++ linears (lora_graphed syncs them) and, in KDA mode, none at all; the sliced
        # qkv/z bundle carries no adapter
        self._lora_epoch = lora_epoch.value
        self._lora_qkvz = has_runtime_lora(self.qkv_proj, self.q_proj, self.k_proj, self.v_proj, self.z_proj)
        self._lora_bc = (
            lora_graphed(self.qkv_proj, self.q_proj, self.k_proj, self.v_proj,
                         self.z_proj, self.b_proj, self.a_proj, self.o_proj)
            if not self.kda else
            not has_runtime_lora(self.qkv_proj, self.z_proj, self.b_proj, self.a_proj, self.o_proj,
                                 self.f_a_proj, self.f_b_proj, self.g_a_proj, self.g_b_proj,
                                 self.f_proj, self.g_proj)
        )

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        if self.num_k_heads == 0:
            x = torch.zeros_like(x, dtype = self.out_dtype)
            if self.tp_reduce:
                self.tp_collect(params["backend"], x, False)
            return to2(x, out_dtype, self.out_dtype)

        if self._lora_epoch != lora_epoch.value:
            self._lora_refresh()

        bsz, seqlen, _ = x.shape
        save_history = params.get("recurrent_history", False)
        # A speculative pass fed one token at a time (recurrent draft models): step 0 is a plain
        # one-token speculative pass, later steps continue it in place on the scratch row with
        # incremental conv and token-major staging (GDNLayerState.staged_step_views)
        spec_step = params.get("recurrent_spec_step") if save_history else None
        scan_history = save_history and not spec_step

        # Post load, fuse conv1d weights if needed
        if self.conv1d_weight is None:
            self.conv1d_weight = torch.cat([
                self.conv1d_q_weight,
                self.conv1d_k_weight,
                self.conv1d_v_weight,
            ], dim = 0)
            self.conv1d_q_weight = None
            self.conv1d_k_weight = None
            self.conv1d_v_weight = None
        if self.conv1d_weight_flat is None:
            self.conv1d_weight_flat = self.conv1d_weight.squeeze(1).contiguous()


        # Previous state
        rsg = params.get("recurrent_states")
        if rsg:
            # Three slot tensors (prepare_for_recurrence): the cache slot for the conv ring, the
            # pool row the scan writes, and on a speculative pass the base row it starts from
            recurrent_slots = get_for_device(params, "recurrent_slots", self.device)
            slots_scan = get_for_device(params, "recurrent_slots_scan", self.device)
            slots_scan_in = get_for_device(params, "recurrent_slots_scan_in", self.device) if scan_history else None
            layer_instance = (self.layer_idx, params.get("layer_instance", 0))
            if rsg[0].exported:
                rsl = self.tp_recurrent_lookup[rsg[0].cache][layer_instance[1]]
            else:
                rsl = rsg[0].cache.get_recurrent_layer(layer_instance)
            scan_state = rsl.scan_state()
            conv_state = rsl.conv_state
            save_state = True
        else:
            recurrent_slots = slots_scan = slots_scan_in = None
            rsl = None
            conv_state = None
            scan_state = None
            save_state = False
            save_history = False  # no SD without prior state, for simplicity
            scan_history = False
            spec_step = None

        def stage(bsz, seqlen):
            # Staging rows (and their record for the rewind) of this pass
            return rsl.staged_step_views(bsz, spec_step) if spec_step is not None else rsl.staged_views(bsz, seqlen)

        # Deferred fill of the bf16 dt_bias shadow and merged b/a projection (weights are materialized by now)
        if self.dt_bias_bc is not None and not self.dt_bias_bc_filled:
            self.dt_bias_bc.copy_(self.dt_bias)
            self.dt_bias_bc_filled = True
        if self.bc_split and not self.ba_weight_filled and self.kda:
            self.dt_bias_bc.copy_(self.dt_bias)
            self.kda_b_t.copy_(self.b_proj.inner.get_weight_tensor().T)
            self.kda_fa_t.copy_(self.f_a_proj.inner.get_weight_tensor().T)
            self.kda_fb_t.copy_(self.f_b_proj.inner.get_weight_tensor().T)
            self.kda_ga_t.copy_(self.g_a_proj.inner.get_weight_tensor().T)
            self.kda_gb_t.copy_(self.g_b_proj.inner.get_weight_tensor().T)
            self.ba_weight_filled = True
        elif self.bc_split and not self.ba_weight_filled:
            self.ba_weight_t.copy_(torch.cat([
                self.b_proj.inner.get_weight_tensor(),
                self.a_proj.inner.get_weight_tensor(),
            ], dim = -1).T)
            if self.ba_bias is not None:
                nv = self.num_v_heads
                b_bias = self.b_proj.inner.get_bias_tensor()
                a_bias = self.a_proj.inner.get_bias_tensor()
                if b_bias is None: b_bias = torch.zeros(nv * self.num_householder, dtype = torch.half, device = self.device)
                if a_bias is None: a_bias = torch.zeros(nv, dtype = torch.half, device = self.device)
                self.ba_bias.copy_(torch.cat([b_bias, a_bias]))
            self.ba_weight_filled = True

        # Fused C++ path for decode with split projections, generalized over (bsz, seqlen) up to
        # (_BC_MAX_BSZ, _BC_MAX_QLEN) and over save_history (needed for MTP draft/verify). Runs
        # the entire layer in one call, replayed through an internal CUDA graph per (bsz, seqlen,
        # history) shape from the third invocation of that shape on
        use_lora = params.get("use_lora", True)
        if (
            self.bc_split and save_state and
            recurrent_slots is not None and
            bsz >= 1 and seqlen >= 1 and _bc_slot_ok(bsz, seqlen) and
            not spec_step and (self._lora_bc or not use_lora)
        ):
            stage_key = id(rsl) if save_history else 0
            if self.bc.needs_configure(bsz, seqlen, save_history, stage_key):
                if self.kda:
                    self._bc_configure_slot_kda(bsz, seqlen, save_history, rsl)
                elif self.q_proj is not None:
                    self._bc_configure_slot_gdp(bsz, seqlen, save_history, rsl)
                else:
                    self._bc_configure_slot(bsz, seqlen, save_history, rsl)
            if save_history:
                stage(bsz, seqlen)   # records the pass shape for the rewind (step 0 shares the one-token slot's rows)
            y = torch.empty_like(x, dtype = self.out_dtype or torch.half)
            self.bc.run_bszN(x, y, conv_state, scan_state.state, recurrent_slots, slots_scan, save_history,
                             slots_scan_in, use_lora, recurrent_scales = scan_state.scales,
                             state_format = scan_state.state_format)
            if self.tp_reduce:
                self.tp_collect(params["backend"], y)
            return to2(y, out_dtype, self.out_dtype)

        # Torch path. Subdivide long prefill chunks into bounded row blocks carrying the conv and
        # recurrent states across blocks so projection/conv/norm scratch stays flat above the
        # sub-chunk size while keeping identical math (FLA scan already sub-chunks at 2048).
        sub = _gdn_sub_chunk
        if (
            sub > 0 and bsz * seqlen > sub and seqlen > 1 and
            not save_history and not spec_step and
            "capture" not in params and "capture_sens" not in params
        ):
            sub_seq = max(1, sub // bsz)
            if not save_state:
                # Carry temporary per-call state across sub-chunks for stateless forwards / autosplit_measure
                conv_state = torch.zeros(
                    (bsz, self.fdim_qkv, self.conv1d_weight_flat.shape[-1]),
                    dtype = torch.bfloat16,
                    device = self.device,
                )
                scan_state = RecurrentState(
                    state_format = FP32_STATE_FORMAT,
                    state = torch.zeros(
                        (bsz, 1, self.num_v_heads, self.k_head_dim, self.v_head_dim),
                        dtype = torch.float,
                        device = self.device,
                    ),
                    scales = None,
                )
                recurrent_slots = torch.arange(bsz, dtype = torch.int32, device = self.device)
                slots_scan = recurrent_slots
            out = None
            for t0 in range(0, seqlen, sub_seq):
                t1 = min(t0 + sub_seq, seqlen)
                xs = x[:, t0:t1]
                if not xs.is_contiguous():
                    xs = xs.contiguous()
                osub = self._forward_chunk(
                    xs, params,
                    conv_state, scan_state, recurrent_slots, slots_scan, None,
                    True, False, False, None, stage,
                )
                if out is None:
                    out = torch.empty((bsz, seqlen, osub.shape[-1]), dtype = osub.dtype, device = osub.device)
                out[:, t0:t1].copy_(osub)
                del osub
            x = out
        else:
            x = self._forward_chunk(
                x, params,
                conv_state, scan_state, recurrent_slots, slots_scan, slots_scan_in,
                save_state, save_history, scan_history, spec_step, stage,
            )

        # TP reduction
        if self.tp_reduce:
            self.tp_collect(params["backend"], x)

        return to2(x, out_dtype, self.out_dtype)


    def _forward_chunk(
        self,
        x: torch.Tensor,
        params: dict,
        conv_state,
        scan_state,
        recurrent_slots,
        slots_scan,
        slots_scan_in,
        save_state: bool,
        save_history: bool,
        scan_history: bool,
        spec_step,
        stage,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        conv_token_major = False

        # Torch path. A speculative pass writes its scan inputs (conv output, beta, g) into the
        # cache's staging buffers for the rewind's replay; the gates are produced there directly,
        # the conv output is copied in
        if save_history:
            staged_conv, beta, g = stage(bsz, seqlen)
            if self.kda:
                g = g.view(bsz, seqlen, self.num_v_heads, self.k_head_dim)
        else:
            staged_conv = None
            beta = torch.empty((bsz, seqlen, self.num_v_heads), dtype = torch.bfloat16, device = self.device)
            g = torch.empty((bsz, seqlen, self.num_v_heads), dtype = torch.float, device = self.device)
        # Qwen3.5 uses split projections (in_proj_qkv/in_proj_z/in_proj_b/in_proj_a),
        # while Qwen3-Next uses fused projections. The fused C++ helper expects the
        # packed layout used by fused projections; applying it to split qkv tensors
        # causes incorrect head ordering and broken generations.
        if self.qkvz_proj is not None and self.ba_proj is not None:
            qkvz = self.qkvz_proj.forward(x, params)
            ba = self.ba_proj.forward(x, params)

            mixed_qkv = torch.empty((bsz, self.fdim_qkv, seqlen), dtype = torch.bfloat16, device = self.device)
            z = torch.empty((bsz, seqlen, self.num_v_heads, self.v_head_dim), dtype = torch.bfloat16, device = self.device)

            ext.gated_delta_net_fused_op(
                qkvz, ba,
                self.dt_bias_bc if self.dt_bias_bc is not None else self.dt_bias,
                self.a_log,
                mixed_qkv, z, beta, g,
                self.num_k_heads,
                self.num_v_heads,
                self.k_head_dim,
                self.v_head_dim,
                self.beta_scale
            )
            del qkvz, ba
        elif self.q_proj is not None:
            P = self.num_householder
            H = self.num_v_heads
            qkv = torch.cat((
                self.q_proj.forward(x, params, out_dtype = _proj_dtype),
                self.k_proj.forward(x, params, out_dtype = _proj_dtype),
                self.v_proj.forward(x, params, out_dtype = _proj_dtype),
            ), dim = -1)
            z = self.z_proj.forward(x, params).view(bsz, seqlen, H, self.v_head_dim)
            b = self.b_proj.forward(x, params)
            a = self.a_proj.forward(x, params)

            if _conv_token_major and bsz * seqlen > 32:
                mixed_qkv, conv_token_major = qkv, True
            else:
                mixed_qkv = qkv.transpose(1, 2).to(torch.bfloat16).contiguous()
            del qkv

            if not save_history and P > 1:
                beta = torch.empty((bsz, seqlen * P, H), dtype = torch.bfloat16, device = self.device)
                g = torch.empty((bsz, seqlen * P, H), dtype = torch.float, device = self.device)
            ext.gdp_ba_gate_op(
                b, a, self.dt_bias, self.a_log, beta, g,
                P, float(self.beta_scale),
                self.gate_lower_bound is not None, float(self.gate_lower_bound or 0.0),
            )
            del b, a
        elif self.kda:
            qkv = self.qkv_proj.forward(x, params, out_dtype = _proj_dtype)
            if _conv_token_major:
                mixed_qkv, conv_token_major = qkv, True   # read in place by the conv
            else:
                mixed_qkv = qkv.transpose(1, 2).to(torch.bfloat16).contiguous()
            del qkv

            # Low-rank sigmoid output gate stands in for z (applied by the gated norm)
            # (z stays fp32: the gated norm takes a bf16 or fp32 gate, not fp16)
            if self.kda_direct:
                z = self.g_proj.forward(x, params).view(bsz, seqlen, self.num_v_heads, self.v_head_dim)
            else:
                z = self.g_b_proj.forward(self.g_a_proj.forward(x, params, out_dtype = torch.half), params) \
                    .view(bsz, seqlen, self.num_v_heads, self.v_head_dim)

            # beta_scale multiplies after the sigmoid, as in the kernels and the reference (beta in [0, 2] for
            # negative eigenvalues)
            beta_k = (torch.sigmoid(self.b_proj.forward(x, params, out_dtype = _gate_dtype).float()) * self.beta_scale) \
                .to(torch.bfloat16)

            # Per-k-channel log decay from the low-rank forget gate: "safe gate" form when a
            # lower bound is configured, else softplus (per the Kimi/GLM5.3 reference)
            if self.kda_direct:
                f = self.f_proj.forward(x, params, out_dtype = _gate_dtype)
            else:
                f = self.f_b_proj.forward(self.f_a_proj.forward(x, params, out_dtype = torch.half), params,
                                          out_dtype = _gate_dtype)
            # One fp32 (rows, v_heads, k_head_dim) tensor for the whole chain: F.softplus with the
            # threshold is the where/log1p/exp expression in one kernel, and the decay scaling is
            # in place. The op-by-op form held five of these (2.5 GB per 16k rows on GLM-5.3)
            gf = f.float() if f.dtype != torch.float else f.clone()
            del f
            gf = gf.add_(self.dt_bias.float().view(1, 1, -1)).view(bsz, seqlen, self.num_v_heads, self.k_head_dim)
            decay = torch.exp(self.a_log.float()).view(1, 1, self.num_v_heads, 1)
            if self.gate_lower_bound is not None:
                gk = torch.sigmoid(gf.mul_(decay)).mul_(self.gate_lower_bound)
            else:
                gk = F.softplus(gf, threshold = 20.0).mul_(-decay)
            del gf
            if save_history:
                g.copy_(gk)
            else:
                g = gk
            del gk
            # beta: into the staging view on a speculative pass
            beta = beta.copy_(beta_k) if save_history else beta_k
            del beta_k
        else:
            if (
                getattr(self, "multi_qkvz", None) is not None and bsz * seqlen <= 32 and
                not (self._lora_qkvz and params.get("use_lora", True))
            ):
                qkv, z = self.project_qkvz_sliced(x, bsz, seqlen)
            else:
                qkv = self.qkv_proj.forward(x, params, out_dtype = _proj_dtype)
                z = self.z_proj.forward(x, params)   # fp32: the gated norm takes a bf16 or fp32 gate
            z = z.view(bsz, seqlen, self.num_v_heads, self.v_head_dim)
            b = self.b_proj.forward(x, params)
            a = self.a_proj.forward(x, params)

            if _conv_token_major and bsz * seqlen > 32:
                mixed_qkv, conv_token_major = qkv, True   # the decode kernel wants channel-major bf16
            else:
                mixed_qkv = qkv.transpose(1, 2).to(torch.bfloat16).contiguous()
            del qkv

            ext.gated_delta_net_fused_op_2(
                b, a,
                self.dt_bias_bc if self.dt_bias_bc is not None else self.dt_bias,
                self.a_log,
                beta, g,
                self.beta_scale
            )

        # Convolution
        mixed_qkv = causal_conv1d_update(
            mixed_qkv = mixed_qkv,
            conv_state = conv_state,
            recurrent_slots = recurrent_slots,
            conv1d_weight = self.conv1d_weight_flat,
            conv1d_bias = self.conv1d_bias,
            history = save_history,
            params = params,
            token_major = conv_token_major,
            incremental = bool(spec_step),
        )
        qkv_tuple = None
        if self.num_householder > 1:
            P = self.num_householder
            T_exp = seqlen * P
            if not save_history and T_exp >= self.num_v_heads and not self.kda:
                # Chunked FLA prefill path: expand directly into contiguous (q, k, v) tensors,
                # avoiding the packed mixed_qkv cat + split round-trip
                q_exp = torch.empty((bsz, T_exp, self.num_k_heads, self.k_head_dim), dtype = torch.bfloat16, device = self.device)
                k_exp = torch.empty((bsz, T_exp, self.num_k_heads, self.k_head_dim), dtype = torch.bfloat16, device = self.device)
                v_exp = torch.empty((bsz, T_exp, self.num_v_heads, self.v_head_dim), dtype = torch.bfloat16, device = self.device)
                ext.gdp_expand_qkv(
                    mixed_qkv, q_exp, k_exp, v_exp,
                    self.num_k_heads, self.num_v_heads, self.k_head_dim, self.v_head_dim, P,
                )
                del mixed_qkv
                mixed_qkv = None
                qkv_tuple = (q_exp, k_exp, v_exp)
            else:
                conv_exp = staged_conv if save_history else torch.empty(
                    (bsz, T_exp, self.step_qkv_dim), dtype = torch.bfloat16, device = self.device,
                )
                ext.gdp_expand_conv(
                    mixed_qkv, conv_exp,
                    self.num_k_heads, self.num_v_heads, self.k_head_dim, self.v_head_dim, P,
                )
                mixed_qkv = conv_exp
        elif save_history:
            mixed_qkv = staged_conv.copy_(mixed_qkv)

        # Delta rule
        core_attn_out = gated_delta_rule_fn(
            mixed_qkv = mixed_qkv,
            beta = beta,
            g = g,
            scan_state = scan_state,
            recurrent_slots = slots_scan,
            slots_in = slots_scan_in,
            history = scan_history,
            save_state = save_state,
            num_k_heads = self.num_k_heads,
            num_v_heads = self.num_v_heads,
            k_dim = self.k_dim,
            v_dim = self.v_dim,
            k_head_dim = self.k_head_dim,
            v_head_dim = self.v_head_dim,
            params = params,
            channelwise_g = self.kda,
            qkv_tuple = qkv_tuple,
        )
        del mixed_qkv, qkv_tuple, beta, g
        if self.num_householder > 1:
            core_attn_out = core_attn_out[:, self.num_householder - 1 :: self.num_householder].contiguous()

        # Norm (gated_rms_norm accepts bf16 or fp32 gate directly)
        if z.dtype not in (torch.bfloat16, torch.float):
            z = z.to(torch.bfloat16).contiguous()
        core_attn_out = self.norm.forward(core_attn_out, params, gate = z)
        core_attn_out = core_attn_out.view(bsz, seqlen, self.num_v_heads * self.v_head_dim)
        del z

        # Output projection
        return self.o_proj.forward(core_attn_out, params)


    @override
    def get_tensors(self):
        t = super().get_tensors()
        for x, k in [
            (self.a_log, self.key_a_log),
            (self.dt_bias, self.key_dt_bias),
            (self.conv1d_weight, self.key_conv1d_weight),
            (self.conv1d_bias, self.key_conv1d_bias),
        ]:
            if x is not None:
                t[k] = x
        return t


    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        assert self.qkv_proj is not None or self.q_proj is not None
        assert self.b_proj is not None
        assert not self.kda_direct, "Tensor parallelism does not split direct KDA gates yet"
        # Head-split projections. KDA has no z/a projections; its low-rank gate pairs split on
        # the expanding side (f_b/g_b) while the contracting side (f_a/g_a) is replicated
        if self.kda:
            split_projs = [self.qkv_proj, self.b_proj, self.f_b_proj, self.g_b_proj, self.o_proj]
            storage_dev = self.f_a_proj.storage_size() + self.g_a_proj.storage_size()
        elif self.q_proj is not None:
            assert self.z_proj is not None and self.a_proj is not None
            split_projs = [self.q_proj, self.k_proj, self.v_proj, self.z_proj, self.b_proj, self.a_proj, self.o_proj]
            storage_dev = 0
        else:
            assert self.z_proj is not None
            assert self.a_proj is not None
            split_projs = [self.qkv_proj, self.z_proj, self.b_proj, self.a_proj, self.o_proj]
            storage_dev = 0
        storage = sum(p.storage_size() for p in split_projs)
        for cl in self.recurrent_layers:
            storage += cl.storage_size()
        overhead_d = 0
        overhead_d += self.hidden_size * (self.out_dtype or torch.half).itemsize
        overhead_s = 0
        overhead_s += 2 * self.num_k_heads * self.k_head_dim * torch.half.itemsize
        overhead_s += 2 * self.num_v_heads * self.v_head_dim * torch.half.itemsize
        recons = max(p.recons_size() for p in split_projs)
        channel_width = 1
        channels_to_split = self.num_k_heads
        assert self.num_v_heads % self.num_k_heads == 0, \
            "num_k_heads doesn't divide num_v_heads"
        while channel_width * self.k_head_dim < 128:
            assert channels_to_split % 2 == 0, \
                "Model's K/V heads cannot divide into 128-channel tensors"
            channel_width *= 2
            channels_to_split //= 2
        assert (channel_width * self.k_head_dim) % 128 == 0 and (channel_width * self.v_head_dim) % 128 == 0, \
            "Model's K/V heads cannot divide into 128-channel tensors"
        tpa = TPAllocation(
            key = self.key,
            channel_width = channel_width,
            channel_unit = "K-heads",
            storage_per_device = storage_dev,
            storage_to_split = storage,
            overhead_per_device = overhead_d,
            overhead_to_split = overhead_s,
            recons_temp = recons,
            channels_to_split = channels_to_split,
            limit_key = "linear_attn"
        )
        return [tpa]


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."

        def _export(child):
            nonlocal producer
            if child is None:
                return None
            if isinstance(child, torch.Tensor):
                return TPTensorWrapper.tp_export(child, plan, producer)
            else:
                return child.tp_export(plan, producer)

        return {
            "cls": GatedDeltaNet,
            "kwargs": {
                "key": self.key,
                "layer_idx": self.layer_idx,
                "hidden_size": self.hidden_size,
                "k_head_dim": self.k_head_dim,
                "v_head_dim": self.v_head_dim,
                "rms_norm_eps": self.rms_norm_eps,
                "conv_kernel_size": self.conv_kernel_size,
                "beta_scale": self.beta_scale,
                "num_householder": self.num_householder,
                "norm_gate_first": self.norm_gate_first,
                "norm_groups": self.norm_groups,
                "out_dtype": self.out_dtype,
                # KDA mode is keyed on key_f_a; the projections themselves arrive prebuilt
                "key_f_a": self.key_f_a,
                "key_f_b": self.key_f_b,
                "key_g_a": self.key_g_a,
                "key_g_b": self.key_g_b,
                "gate_lower_bound": self.gate_lower_bound,
            },
            "num_k_heads": self.num_k_heads,
            "num_v_heads": self.num_v_heads,
            "num_kv_group": self.num_v_heads // self.num_k_heads,
            **{name: _export(getattr(self, name, None)) for name in (
                "qkv_proj",
                "q_proj",
                "k_proj",
                "v_proj",
                "z_proj",
                "b_proj",
                "a_proj",
                "o_proj",
                "norm",
                "conv1d_weight",
                "conv1d_bias",
                "a_log",
                "dt_bias",
                "f_a_proj",
                "f_b_proj",
                "g_a_proj",
                "g_b_proj",
            )},
            "device": self.device,
            "recurrent_layers": [
                rl.tp_export(plan) for rl in self.recurrent_layers
            ]
        }


    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        key = exported["kwargs"]["key"]
        k_head_dim = exported["kwargs"]["k_head_dim"]
        v_head_dim = exported["kwargs"]["v_head_dim"]
        G = exported["num_kv_group"]
        global_num_k_heads = exported["num_k_heads"]
        device = local_context["device"]
        first, last, unit = plan[key]
        assert unit == "K-heads"
        num_k_heads = last - first
        num_v_heads = (last - first) * G

        P = exported["kwargs"].get("num_householder", 1)
        q_split = (True, first * k_head_dim, last * k_head_dim) \
            if num_k_heads else None
        k_split = (True, (global_num_k_heads + first * P) * k_head_dim, (global_num_k_heads + last * P) * k_head_dim) \
            if num_k_heads else None
        k_proj_split = (True, first * P * k_head_dim, last * P * k_head_dim) \
            if num_k_heads else None
        # V rows follow the q and k rows, which are k_head_dim wide
        v_base = global_num_k_heads * (1 + P) * k_head_dim
        v_split = (True, v_base + first * G * P * v_head_dim, v_base + last * G * P * v_head_dim) \
            if num_k_heads else None
        v_proj_split = (True, first * G * P * v_head_dim, last * G * P * v_head_dim) \
            if num_k_heads else None
        z_split = (True, first * v_head_dim * G, last * v_head_dim * G) \
            if num_k_heads else None
        o_split = (False, first * v_head_dim * G, last * v_head_dim * G) \
            if num_k_heads else None
        a_split = (True, first * G, last * G) \
            if num_k_heads else None
        b_split = (True, first * G * P, last * G * P) \
            if num_k_heads else None
        # KDA: f_b/g_b expand a head_dim-wide latent to the per-channel k/v widths (column split
        # by head range), f_a/g_a are replicated, and dt_bias is per k-channel, not per head
        kda = exported["kwargs"].get("key_f_a") is not None
        fb_split = (True, first * k_head_dim, last * k_head_dim) \
            if num_k_heads else None
        gb_split = (True, first * v_head_dim * G, last * v_head_dim * G) \
            if num_k_heads else None
        dt_split = fb_split if kda else a_split
        norm_groups = exported["kwargs"].get("norm_groups", 1)

        def _import(name):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan) \
                if exported.get(name) else None

        def _import_split(name, split):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import_split(local_context, exported[name], plan, split) \
                if split and exported.get(name) else None

        def _import_split_3(name, split_0, split_1, split_2):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import_split_3(local_context, exported[name], plan, split_0, split_1, split_2) \
                if split_0 and exported.get(name) else None

        if norm_groups > 1 and num_k_heads:
            norm = _import_split("norm", (first * G * v_head_dim, last * G * v_head_dim))
            norm.groups = num_v_heads
            norm.bc = ext.BC_GatedRMSNorm(
                norm.weight, norm.rms_norm_eps, norm.constant_bias,
                norm.groups, norm.gate_first, 1 if norm.gate_activation == "sigmoid" else 0,
            )
        else:
            norm = _import("norm")

        kw = dict(exported["kwargs"])
        if norm_groups > 1:
            kw["norm_groups"] = num_v_heads

        module = GatedDeltaNet(
            config = None,
            **kw,
            num_k_heads = num_k_heads,
            num_v_heads = num_v_heads,
            conv1d_weight = _import_split_3("conv1d_weight", q_split, k_split, v_split),
            conv1d_bias = _import_split_3("conv1d_bias", q_split, k_split, v_split),
            qkv_proj = _import_split_3("qkv_proj", q_split, k_split, v_split),
            q_proj = _import_split("q_proj", q_split),
            k_proj = _import_split("k_proj", k_proj_split),
            v_proj = _import_split("v_proj", v_proj_split),
            z_proj = _import_split("z_proj", z_split),
            o_proj = _import_split("o_proj", o_split),
            b_proj = _import_split("b_proj", b_split),
            a_proj = _import_split("a_proj", a_split),
            norm = norm,
            a_log = _import_split("a_log", a_split),
            dt_bias = _import_split("dt_bias", dt_split),
            f_a_proj = _import("f_a_proj") if num_k_heads else None,
            f_b_proj = _import_split("f_b_proj", fb_split),
            g_a_proj = _import("g_a_proj") if num_k_heads else None,
            g_b_proj = _import_split("g_b_proj", gb_split),
        )

        if num_k_heads:
            recurrent_layers = exported["recurrent_layers"]
            if len(recurrent_layers):
                module.has_split_cache = True
                for rl in exported["recurrent_layers"]:
                    rli = rl["cls"](module, **rl["args"])
                    module.recurrent_layers.append(rli)
                    module.tp_recurrent_lookup.setdefault(rl["args"]["cache_id"], []).append(rli)

        # This rank's k-head range within the layer, for the disk tier's canonical checkpoint layout
        module.tp_kv_first = first
        module.tp_k_heads_total = global_num_k_heads
        module.device = device
        if not kwargs.get("skip_reduction"):
            module.tp_reduce = True
            module.tp_owner = module.tp_single_owner(local_context, key)

        module.load_local(device)
        torch.cuda.synchronize()
        return module
