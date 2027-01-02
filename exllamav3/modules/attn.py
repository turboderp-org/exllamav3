from __future__ import annotations
from typing_extensions import override
import torch
from ..model.config import Config
from ..util.rope import RopeSettings, RoPE
from ..util.tensor import get_for_device, to2
from . import Module, Linear, RMSNorm, LayerNorm
from .linear import has_runtime_lora, lora_graphed, lora_epoch
from ..constants import PAGE_SIZE
from .multilinear import MultiLinear, SlicedMultiLinear
from ..ext import exllamav3_ext as ext
from ..util.backend import QKV_SLICE
from ..model.model_tp_alloc import TPAllocation
from ..util import profile_opt
import os
from .attention_fn.bc_attn import bc_attn_enable as _bc_attn_enable, build_bc_attn, split_form, step_extras as _bc_step_extras, MAX_BSZ as _bc_max_bsz, MAX_QLEN as _bc_max_qlen, decode_slot_ok as _bc_slot_ok, BCKernelTooLarge
from .short_conv import assign_conv_tails, TailLayerState

# Sliced Q/K/V(/G) projection bundle at decode (one mgemm over equal-width column slices);
# EXL3_QKV_SLICE=0 falls back to the pairwise K/V and Q/G bundles
# (off by default on ROCm: the RDNA multi-matrix GEMVs do not take sliced bundles, which would fall back to
# the cooperative GEMM)
_qkv_slice_enable = QKV_SLICE
# Prefill internal sub-chunk size (tokens across batch) for cached causal attention, bounding
# Q/K/V/G/O peak scratch on large chunks while doing identical causal attention FLOPs; 0 disables
_attn_sub_chunk = int(os.environ.get("EXL3_PREFILL_SUB_CHUNK", "4096"))


def _sim_kvq_inplace(t: torch.Tensor, bits: int | None, compand_a: float):
    """
    Round one K or V tensor through cache quantization in place (quantize to a temporary buffer,
    dequantize back), so an fp16 cache downstream holds exactly what a quantized cache would
    reproduce.
    """
    if bits is None or bits >= 16:
        return
    assert t.dtype == torch.half and t.size(-1) % 32 == 0
    tc = t.contiguous()
    blocks = t.size(-1) // 32
    q = torch.empty(t.shape[:-1] + (blocks * bits,), dtype = torch.int, device = t.device)
    scales = torch.empty(t.shape[:-1] + (blocks,), dtype = torch.half, device = t.device)
    ext.quant_cache_cont(tc, q, scales, compand_a)
    ext.dequant_cache_cont(q, scales, tc, compand_a)
    if tc is not t:
        t.copy_(tc)

from ..util.tensor import g_tensor_cache
from .attention_fn import attn_dispatch

"""
                   
Flash Attention:
                
    attn_mode: "flash_attn"
    batch_shape: tuple of (bsz, max_seq_len)
    cache: Cache with capacity of at least bsz*max_seq_len tokens
    past_len: int, *OR*
    cache_seqlens: shape (bsz) 
    position: int (overrides past_len for position emb)
    positions: shape (bsz) (overrides cache_seqlens for position emb) *OR*
    position_ids: shape (bsz, seq_len) (overrides cache_seqlens for position emb)
    - max_seq_len must be divisible by 256
    
    attn_mode: "flash_attn"
    block_table: list of page indices, shape (bsz, pages_per_seq)
    cache: Paged cache
    cache_seqlens: shape (bsz)
    positions: shape (bsz) (overrides cache_seqlens for position emb) *OR*
    position_ids: shape (bsz, seq_len) (overrides cache_seqlens for position emb)

    attn_mode: "flash_attn_nc"
    position (optional, default = 0): int *OR*
    positions: shape (bsz) *OR*
    position_ids: shape (bsz, seq_len)    
    - no cache
    - no chunking
    - batch shape is determined by shape of input_ids
"""

def prepare_flash_attn_nc(input_ids: torch.Tensor, params: dict) -> torch.Tensor:
    assert "cache" not in params, \
        f"Cache provided for attn_mode: flash_attn_nc"
    return input_ids


# Rectangular (batch_shape mode) block tables are static per shape; cache them with persistent
# device copies so they aren't rebuilt and re-uploaded every forward pass
_block_tables = {}

def _get_block_table(cache_bsz: int, pages_per_seq: int) -> torch.Tensor:
    key = (cache_bsz, pages_per_seq)
    bt = _block_tables.get(key)
    if bt is None:
        bt = torch.arange(cache_bsz * pages_per_seq, dtype = torch.int32).view(cache_bsz, pages_per_seq)
        bt._static_dev_cache = True
        _block_tables[key] = bt
    return bt


def prepare_flash_attn(input_ids: torch.Tensor, params: dict) -> torch.Tensor:
    bsz, seq_len = input_ids.shape

    if "batch_shape" in params:
        cache = params["cache"]
        cache_bsz, cache_max_seq_len = params["batch_shape"]
        past_len = params.get("past_len")
        cache_seqlens = params.get("cache_seqlens") if past_len is None else None
        position = params.get("position") if past_len is None else None
        positions = params.get("positions") if past_len is None else None
        position_ids = params.get("position_ids") if past_len is None else None
        assert cache_bsz >= bsz, "batch size too large for cache"
        assert cache_max_seq_len % PAGE_SIZE == 0, f"cache seq len must be a multiple of {PAGE_SIZE}"
        # assert (past_len is not None) ^ (cache_seqlens is not None), "Need either past_len or cache_seqlens"
        assert bsz * cache_max_seq_len <= cache.max_num_tokens, "Cache too small for batch shape"
        cache_bsz = min(bsz, cache_bsz)
        block_table = _get_block_table(cache_bsz, cache_max_seq_len // PAGE_SIZE)
        if past_len is not None:
            cache_seqlens = torch.tensor([past_len], dtype = torch.int32).repeat(bsz)
            if position is None: position = past_len
        else:
            if positions is None and position_ids is None: positions = cache_seqlens
        if position is None: position = 0
        params["block_table"] = block_table
        params["cache_seqlens"] = cache_seqlens
        params["position"] = position
        params["positions"] = positions
        params["position_ids"] = position_ids

    elif "block_table" in params:
        positions = params.get("positions")
        position_ids = params.get("position_ids")
        cache_seqlens = params.get("cache_seqlens")
        if positions is None and position_ids is None: positions = cache_seqlens
        params["cache_seqlens"] = cache_seqlens
        params["positions"] = positions
        params["position_ids"] = position_ids

    return input_ids


def prepare_for_attn(input_ids: torch.Tensor, params: dict) -> torch.Tensor:
    """
    Add attn parameters to state
    """
    attn_mode = params.get("attn_mode", "flash_attn_nc")
    match attn_mode:
        case "flash_attn":
            return prepare_flash_attn(input_ids, params)
        case "flash_attn_nc":
            return prepare_flash_attn_nc(input_ids, params)
        case _:
            raise ValueError(f"Unknown attn_mode: {attn_mode}")


class Attention(Module):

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
        key_o: str | None = None,
        key_g: str | None = None,
        key_fused_qkv: str | None = None,
        key_sinks: str | None = None,
        qmap: str | None = None,
        out_dtype: torch.dtype | None = None,
        sliding_window: int = -1,
        window_right: int = 0,
        sink_key0: bool = False,
        logit_softcapping: float = 0.0,
        q_norm: RMSNorm | LayerNorm | None = None,
        k_norm: RMSNorm | LayerNorm | None = None,
        v_norm: RMSNorm | LayerNorm | None = None,
        q_proj: Linear | Module | None = None,
        k_proj: Linear | Module | None = None,
        v_proj: Linear | Module | None = None,
        kv_proj: Linear | Module | None = None,
        o_proj: Linear | Module | None = None,
        g_proj: Linear | Module | None = None,
        interleaved_gate: bool = False,
        use_k_as_v: bool = False,
        transpose_qkv: bool = True,
        use_cu_seqlens: bool = False,
        full_gate: bool = False,
        gate_softplus: bool = False,
        tp_split_norm: bool = True,
        select_hq_bits: int = 0,
        qbits_key: str = "bits",
        qsa_indexer: Module | None = None,
        k_conv: Module | None = None,
        v_conv: Module | None = None,
        rel_bias: Module | None = None,
        sink_proj: Linear | None = None,
        conv_tails: list | None = None,
    ):
        super().__init__(config, key, None)

        self.q_priority = 2 + select_hq_bits
        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        # Asymmetric V head dim (MiMo-V2: QK 192, V 128). The cache, the attention kernels and
        # AttnArgs all carry a single head dim, so V rides along at head_dim with the top
        # head_dim - v_head_dim lanes zero-filled by the loader, and the attention output is
        # trimmed back to v_head_dim before o_proj (which is sized on v_head_dim, so no
        # quantization waste there -- only the V half of the cache is oversized)
        self.v_head_dim = v_head_dim if v_head_dim is not None else head_dim
        assert self.v_head_dim <= head_dim, "Attn: v_head_dim > head_dim is not supported"
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.gqa = (num_q_heads != num_kv_heads)
        self.sm_scale = sm_scale or self.head_dim ** (-0.5)
        self.rope_settings = rope_settings
        self.rope = None
        self.qsa_indexer = qsa_indexer
        self.register_submodule(qsa_indexer)
        self.out_dtype = out_dtype
        self.sliding_window = sliding_window
        # Keys ahead of the query a windowed row may attend to; 0 = the usual past-only window
        self.window_right = window_right
        # Sinks as a bias on the first key of each (varlen) segment rather than an extra logit
        self.sink_key0 = sink_key0
        self.logit_softcapping = logit_softcapping
        self.interleaved_gate = interleaved_gate
        self.use_cu_seqlens = use_cu_seqlens
        self.tp_split_norm = tp_split_norm
        self.use_k_as_v = use_k_as_v
        self.full_gate = full_gate
        self.gate_softplus = gate_softplus
        assert not gate_softplus or not (full_gate or interleaved_gate), \
            "Attn: gate_softplus is only implemented for the headwise gate"
        self.key_sinks = key_sinks
        self.sinks = None
        # Inkling2 family (see rel_bias.py, short_conv.CausalConv): convolutions on the key and value
        # projections ahead of the head view, a bias on the logits of the nearest keys and a sink logit, both
        # computed from the query input. The module then also takes separate query / key / value inputs as
        # (bsz, seq, 3, hidden). conv_tails: every CausalConv of this layer, the block's included; their
        # recurrent state lives in this module's tail bank (TailLayerState)
        self.k_conv = k_conv
        self.v_conv = v_conv
        self.rel_bias = rel_bias
        self.sink_proj = sink_proj
        assert (k_conv is None) == (v_conv is None)
        assert sink_proj is None or key_sinks is None, "Attn: learned and projected sinks are exclusive"
        for m in (k_conv, v_conv, rel_bias, sink_proj):
            self.register_submodule(m)
        self.recurrent_layers = []
        self.tp_recurrent_lookup = {}
        self.conv_tails = assign_conv_tails(conv_tails, self.tp_recurrent_lookup)
        if self.conv_tails:
            self.caps.update({"recurrent_cache": True})
            self.layer_state_cls = TailLayerState

        # Runtime and TP bookkeeping; set before the zero-head early return below (forward(), unload()
        # and the TP import glue touch these on ranks that hold none of this layer's heads)
        self.cache_layers = []
        self.tp_cache_lookup = {}
        self.multi_kv = None
        self.multi_qg = None
        self.tp_reduce = False
        self.dispatch_cache = {}
        self.bc_attn = {}
        # Runtime LoRA routing, refreshed when an adapter is attached or detached (_lora_refresh)
        self._lora_epoch = -1
        self._lora_qkvg = self._lora_qg = self._lora_kv = False
        self._lora_bc = True

        self.q_norm_tensor = None
        self.k_norm_tensor = None

        self.has_split_cache = False

        # TP-aware span_heads norm support
        self.tp_span_heads_norm = False
        self.q_global_dim = 0
        self.k_global_dim = 0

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

        if self.num_kv_heads == 0:
            return

        # Create q, k, v projections
        if key_fused_qkv:
            assert not interleaved_gate, "Attn: interleaved_gate not implemented for fused QKV tensor"
            fkey = f"{key}.{key_fused_qkv}"
            frange_q = (0, num_q_heads * head_dim)
            frange_k = (frange_q[1], frange_q[1] + num_kv_heads * head_dim)
            frange_v = (frange_k[1], frange_k[1] + num_kv_heads * head_dim)
        else:
            fkey, frange_q, frange_k, frange_v = None, None, None, None

        if key_q or frange_q:
            f = 2 if interleaved_gate else 1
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
            assert key_v or frange_v or use_k_as_v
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
            ) if not use_k_as_v else None
            self.register_submodule(self.k_proj)
            self.register_submodule(self.v_proj)
        else:
            if kv_proj:
                self.kv_proj = kv_proj
                self.register_submodule(self.kv_proj)
            else:
                self.k_proj = k_proj
                self.v_proj = v_proj
                self.register_submodule(self.k_proj)
                if self.v_proj:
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
                qgroup = key + ".o" if qmap is not None else None,
                trim_padded_out = True,
                qbits_key = qbits_key,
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
            assert not interleaved_gate, \
                "Cannot apply both interleaved and headwise gate"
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
            "kv_cache": True
        })


    @override
    def optimizer_targets(self):
        q = self.q_proj.optimizer_targets()
        k = self.k_proj.optimizer_targets()
        v = self.v_proj.optimizer_targets() if self.v_proj is not None else []   # use_k_as_v: no V projection
        o = self.o_proj.optimizer_targets()
        if self.rel_bias is not None:
            q = q + self.rel_bias.optimizer_targets()
        return [[q, k + v, o]]


    def load_local(self, device, **kwargs):

        # Conv tails (may exist on a 0-head TP rank via block-level site convs)
        for rl in self.recurrent_layers:
            rl.alloc(device)

        if self.num_kv_heads == 0:
            return

        # Cache
        for cl in self.cache_layers:
            cl.alloc(device)

        if self.rope_settings:
            self.rope = RoPE(
                device,
                self.rope_settings,
            )

        if self.key_sinks:
            self.sinks = self.config.stc.get_tensor(
                f"{self.key}.{self.key_sinks}", device, no_defer = True, arena = False
            ).float().contiguous()

        # Test if K and V proj can be fused
        if (
            not self.config.infer_params.no_reconstruct and
            not self.use_k_as_v and
            device != torch.device("cpu") and
            self.k_proj.quant_type == "exl3" and
            self.v_proj is not None and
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
            # Staging buffers span the padded K, not hidden_size (e.g. NemotronH 3136 -> 3200)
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
        # slices (SlicedMultiLinear). Takes precedence over the pairwise bundles at decode. A gate
        # projection must ride along (full, quantized, same K) or there is no bundle
        self.multi_qkv = None
        self.multi_qkv_bc = None
        # Gate: none, interleaved in q_proj (the bundle writes the full q+g row, deinterleaved
        # after), or a full quantized g_proj riding along; a headwise (fp16) gate excludes it
        gate_ok = self.g_proj is None or (
            self.full_gate and not self.interleaved_gate and
            self.g_proj.quant_type == "exl3" and self.g_proj.inner.bias is None
        )
        if self.interleaved_gate and not (self.head_dim % 8 == 0 and self.g_proj is None):
            gate_ok = False
        if (
            _qkv_slice_enable and
            not self.use_k_as_v and
            device != torch.device("cpu") and
            gate_ok and
            self.k_proj is not None and self.v_proj is not None and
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
            # The graph path's bundle takes the relative-state projection (target 4) or QSA indexer
            # qk projection (target 5) along as narrower slices sharing the same input x
            self.multi_qkv_bc = self.multi_qkv
            rel = getattr(self.rel_bias, "proj", None)
            qsa_proj = getattr(self.qsa_indexer, "index_qk_proj", None)
            if self.multi_qkv is not None and rel is not None and rel.quant_type == "exl3":
                try:
                    self.multi_qkv_bc = SlicedMultiLinear(self.device, linears, extra = [rel])
                except (ValueError, AssertionError):
                    pass
            elif (
                os.environ.get("EXL3_QSA_QKV_BUNDLE", "1") != "0" and
                self.multi_qkv is not None and
                qsa_proj is not None and qsa_proj.quant_type == "exl3" and
                qsa_proj.inner.bias is None and qsa_proj.in_features == self.q_proj.in_features
            ):
                try:
                    mq_qsa = SlicedMultiLinear(self.device, linears, extra = [qsa_proj])
                    extra_tid = len(linears)
                    mq_qsa.meta[0] = torch.where(mq_qsa.meta[0] == extra_tid, 5, mq_qsa.meta[0])
                    self.multi_qkv_bc = mq_qsa
                except (ValueError, AssertionError):
                    pass
        if self.multi_qkv is not None:
            mq = self.multi_qkv
            n_q, n_kv = self.num_q_heads * self.head_dim, self.num_kv_heads * self.head_dim
            self.prealloc_qkvh_1 = g_tensor_cache.get(device, (mq.num_src, 1, self.q_proj.in_features), torch.half, "qkvh_1")
            # Static m = 1 outputs: q (and g) as a (2, 1, n_q) pair so q can alias qg[0], k/v as the
            # (2, 1, n_kv) pair the existing K/V bundle uses. Interleaved gate: q_proj emits the
            # (1, 2 * n_q) q/g row, deinterleaved into q and g afterwards
            if self.interleaved_gate:
                qg_1 = g_tensor_cache.get(device, (1, 1, 2 * n_q), torch.half, "qgi_1")
                q_out = qg_1[0]
            else:
                qg_1 = g_tensor_cache.get(device, (2, 1, n_q), torch.half, "qg_1")
                q_out = qg_1[0]
            kv_1 = g_tensor_cache.get(device, (2, 1, n_kv), torch.half, "kv_1")
            outs = [q_out, kv_1[0], kv_1[1]] + ([qg_1[1]] if self.g_proj is not None else [])
            self.prealloc_qkv_out_1 = (qg_1, kv_1)
            self.prealloc_qkv_cptrs_1 = mq.c_ptrs(outs)
            # The mgemm C argument only carries the dtype and slice width in sliced mode: one row,
            # expanded to the call's row count
            self.prealloc_qkv_carrier = g_tensor_cache.get(device, (mq.num_slices, 1, mq.width), torch.half, "qkvc_1")

        # Head norm
        if self.q_norm and isinstance(self.q_norm, RMSNorm) and not self.q_norm.span_heads:
            if self.q_norm.unweighted:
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
    def get_tensors(self):
        t = {}
        if self.sinks is not None:
            # bf16 -> fp16 is exact at sink-logit magnitudes; stored as loaded
            t[f"{self.key}.{self.key_sinks}"] = self.sinks.half().contiguous()
        return t


    @override
    def unload(self):
        super().unload()

        self.bc_attn = {}

        for cl in self.cache_layers:
            cl.free()
        for rl in self.recurrent_layers:
            rl.free()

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
        # needs every adapter handed to the C++ linears (lora_graphed syncs them) and none on
        # kv_proj / sink_proj
        self._lora_epoch = lora_epoch.value
        self._lora_qkvg = has_runtime_lora(self.q_proj, self.k_proj, self.v_proj, self.g_proj)
        self._lora_qg = has_runtime_lora(self.q_proj, self.g_proj)
        self._lora_kv = has_runtime_lora(self.k_proj, self.v_proj)
        self._lora_bc = (
            lora_graphed(
                self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.g_proj,
                getattr(self.qsa_indexer, "index_qk_proj", None),
                getattr(self.rel_bias, "proj", None),
            ) and
            not has_runtime_lora(getattr(self, "kv_proj", None), self.sink_proj)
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

        # The fused mgemm paths bypass Linear.forward, which applies a runtime LoRA.
        # The sliced Q/K/V(/G) bundle carries no LoRA epilogue, so while an adapter is
        # active decode falls through to the pairwise bundles below, which add the delta
        # onto their output directly.
        if (
            self.multi_qkv is not None and bsz * q_len <= 32 and not (use_lora and self._lora_qkvg)
        ):
            q, k, v, g = self.project_qkv_sliced(x, bsz, q_len)
            return self.finish_qkv(q, k, v, g, bsz, q_len, params, x_in)

        if self.multi_qg is None or bsz * q_len > 32:
            q = self.q_proj.forward(x, params)
            if self.interleaved_gate:
                if self.head_dim % 8 == 0 and q.dtype == torch.half:
                    qg = q
                    q = torch.empty((bsz, q_len, self.num_q_heads, self.head_dim), dtype = torch.half, device = qg.device)
                    g = torch.empty((bsz, q_len, self.num_q_heads * self.head_dim), dtype = torch.half, device = qg.device)
                    ext.deinterleave_qg(qg, q, g, self.head_dim)
                else:
                    q, g = torch.chunk(q.view(bsz, q_len, -1, self.head_dim * 2), 2, dim = -1)
                    g = g.reshape(bsz, q_len, -1)
            elif self.g_proj:
                g = self.g_proj.forward(x, params)
            else:
                g = None

        else:
            # Unlike Linear.forward, the fused path doesn't zero-extend the input for padded
            # in_features, so do it here (K is the padded width the mgemm kernel reads)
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
            v = self.v_proj.forward(x, params) if not self.use_k_as_v else k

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


    def query_extras(self, x: torch.Tensor, params: dict) -> tuple:
        """(rel_bias, sinks) for the attention call: the bias table and per-query sink logits projected from
        the query input, or the learned per-head sinks"""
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
            if self.interleaved_gate:
                qg = torch.empty((1, m, 2 * n_q), dtype = torch.half, device = x.device)
            else:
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
        if self.interleaved_gate:
            q = torch.empty((bsz, q_len, self.num_q_heads, self.head_dim), dtype = torch.half, device = x.device)
            g = torch.empty((bsz, q_len, n_q), dtype = torch.half, device = x.device)
            ext.deinterleave_qg(qg[0].view(bsz, q_len, 2 * n_q), q, g, self.head_dim)
        else:
            q = qg[0].view(bsz, q_len, n_q)
            g = qg[1].view(bsz, q_len, n_q) if self.g_proj is not None else None
        k = kv[0].view(bsz, q_len, n_kv)
        v = kv[1].view(bsz, q_len, n_kv)
        return q, k, v, g


    def project_o(self, o: torch.Tensor, bsz: int, seqlen: int, params: dict) -> torch.Tensor:
        # o = o.reshape(bsz, seqlen, self.num_q_heads * self.head_dim)
        if self.v_head_dim != self.head_dim:
            # Drop the zero lanes V was padded into so o_proj sees num_q_heads * v_head_dim
            o = o.view(bsz, seqlen, self.num_q_heads, self.head_dim)[..., : self.v_head_dim]
            o = o.reshape(bsz, seqlen, self.num_q_heads * self.v_head_dim).contiguous()
        x = self.o_proj.forward(o, params)
        return x


    def apply_qk_norms_tp(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        params: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply Q/K RMSNorm with TP-aware variance reduction.
        Used when span_heads=True and tp_reduce=True.

        The variance is computed locally, then all-reduced across TP ranks
        to get the true global variance.
        """
        backend = params["backend"]
        orig_q_shape = q.shape
        orig_k_shape = k.shape
        bsz, seq_len = q.shape[0], q.shape[1]

        # Flatten head dimension for norm computation: (bsz, seq, num_heads*head_dim)
        q_flat = q.view(bsz, seq_len, -1).float()
        k_flat = k.view(bsz, seq_len, -1).float()

        # Compute local sum of squares
        q_sq_sum = q_flat.pow(2).sum(dim=-1, keepdim=True)
        k_sq_sum = k_flat.pow(2).sum(dim=-1, keepdim=True)

        # Native TP backend requires data_size (numel * 2 bytes) to be multiple of 16.
        # So numel must be multiple of 8. We have 2 values (q, k) per position.
        # Flatten to 1D and pad to multiple of 8 elements.
        qk_sq_sum = torch.cat([q_sq_sum.view(-1), k_sq_sum.view(-1)])  # (bsz*seq_len*2,)
        numel = qk_sq_sum.numel()
        pad_to = (numel + 7) // 8 * 8
        if pad_to > numel:
            qk_sq_sum = torch.nn.functional.pad(qk_sq_sum, (0, pad_to - numel))
        backend.all_reduce(qk_sq_sum)
        # Extract back (first half is q, second half is k)
        half = bsz * seq_len
        q_sq_sum = qk_sq_sum[:half].view(bsz, seq_len, 1)
        k_sq_sum = qk_sq_sum[half:half*2].view(bsz, seq_len, 1)

        # Compute global variance (sum / global_dim)
        q_var = q_sq_sum / self.q_global_dim
        k_var = k_sq_sum / self.k_global_dim

        # Compute normalization factors
        q_rmf = torch.rsqrt(q_var + self.norm_eps)
        k_rmf = torch.rsqrt(k_var + self.norm_eps)

        # Get weights (handle constant_bias if needed)
        q_w = self.q_norm.weight
        k_w = self.k_norm.weight
        if self.norm_constant_bias != 0.0:
            q_w = q_w + self.norm_constant_bias
            k_w = k_w + self.norm_constant_bias

        # Apply normalization and reshape back
        q = (q_flat * q_rmf * q_w).half().view(orig_q_shape)
        k = (k_flat * k_rmf * k_w).half().view(orig_k_shape)

        return q, k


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
        cu_seqlens = get_for_device(params, "cu_seqlens", self.device, None) if self.use_cu_seqlens else None
        max_seqlen = params["max_seqlen"] if cu_seqlens is not None else None
        simulate_kv_quant = params.get("sim_kvq", None)

        # QSA: Above sparse threshold, project/pool/select and attend through the gathered-GQA kernel
        # (flat-K/V variant of the BC sparse kernels)
        qsa_q_idx = qsa_pooled = None
        if self.qsa_indexer is not None:
            assert cu_seqlens is None, "QSA indexer: cu_seqlens batching not supported in nc mode"
            assert causal and position == 0 and positions is None
            if seqlen > self.qsa_indexer.sparse_threshold():
                qsa_q_idx, raw_k = self.qsa_indexer.project(x, self.rope, params)
                qsa_pooled = self.qsa_indexer.pool_keys(raw_k, self.rope, params)

        q, k, v, g = self.project_qkv(x, params)
        rel_bias, sinks = self.query_extras(x, params)

        if self.q_norm:
            if self.tp_span_heads_norm:
                # TP-aware path for span_heads=True
                q, k = self.apply_qk_norms_tp(q, k, params)
            elif not self.rope or self.q_norm_tensor is None:
                q = self.q_norm.forward(q, params, out_dtype = torch.half)
                k = self.k_norm.forward(k, params, out_dtype = torch.half)

        if self.rope:
            q, k = self.rope.apply(
                q, k,
                position,
                positions,
                position_ids,
                True,
                self.q_norm_tensor if not self.tp_span_heads_norm else None,
                self.k_norm_tensor if not self.tp_span_heads_norm else None,
                self.norm_eps,
                self.norm_constant_bias,
                inv_freq,
            )

        if simulate_kv_quant:
            # (k_bits, v_bits) or (k_bits, v_bits, compand_a)
            sq_ca = simulate_kv_quant[2] if len(simulate_kv_quant) > 2 else 0.0
            _sim_kvq_inplace(k, simulate_kv_quant[0], sq_ca)
            _sim_kvq_inplace(v, simulate_kv_quant[1], sq_ca)

        if qsa_q_idx is not None:
            o = self.qsa_indexer.sparse_attend_nc(self, q, k, v, qsa_q_idx, qsa_pooled)
        else:
            o = attn_dispatch(
                q = q,
                k = k,
                v = v,
                cu_seqlens = cu_seqlens,
                max_seqlen = max_seqlen,
                causal = causal,
                sm_scale = self.sm_scale,
                window_size = self.sliding_window,
                window_right = self.window_right,
                sink_key0 = self.sink_key0,
                softcap = self.logit_softcapping,
                sinks = sinks,
                rel_bias = rel_bias,
                dispatch_cache = self.dispatch_cache,
            )

        if self.headwise_gate:
            if self.gate_softplus: ext.mul_softplus_broadcast_(o, g)
            else: ext.mul_sigmoid_broadcast_(o, g)
        o = o.reshape((bsz, seqlen, self.num_q_heads * self.head_dim))
        if self.full_gate or self.interleaved_gate: ext.mul_sigmoid_(o, g)

        o = self.project_o(o, bsz, seqlen, params)
        return o


    def bc_attn_step(self, x, cache, params, block_table, cache_seqlens, host_seqlens = None):
        """
        Graph-captured decode attention block (projections through o_proj as one C++ call,
        replayed as one CUDA graph after warmup). Returns the block output, or None when the
        call must take the regular python path.
        """
        from ..cache import CacheLayer

        # Separate query, key and value inputs: the first is the query input
        xs = x if isinstance(x, tuple) else (x,)
        if cache is None or any(t.dtype != torch.float16 or not t.is_contiguous() for t in xs):
            return None
        if params.get("sim_kvq") is not None:
            return None
        x, xk, xv = xs if len(xs) == 3 else (xs[0], None, None)
        extras = _bc_step_extras(self, params, x.shape[0], x.shape[1])
        if extras is None:
            return None
        positions = get_for_device(params, "positions", self.device, None)
        position_ids = get_for_device(params, "position_ids", self.device, None)
        inv_freq = get_for_device(params, "inv_freq", self.device, None)
        tree_mask = get_for_device(params, "tree_mask", self.device, None)
        pos_offsets = get_for_device(params, "pos_offsets", self.device, None)
        position = params.get("position", 0)

        layer = cache if isinstance(cache, CacheLayer) else cache.layers[self.layer_idx, params.get("layer_instance") or 0]
        # One graph instance per cache layer and input form
        key = id(layer) if xk is None else (id(layer), split_form(x, xk, xv))
        bca = self.bc_attn.get(key)
        if bca is None:
            bca = self.bc_attn[key] = (build_bc_attn(self, layer, split_inputs = xk is not None) or False)
        if bca is False:
            return None
        return bca.step(
            x, cache_seqlens, block_table, position, positions, position_ids, inv_freq,
            causal = params.get("causal", True), host_seqlens = host_seqlens,
            xk = xk, xv = xv, use_lora = params.get("use_lora", True),
            tree_mask = tree_mask, pos_offsets = pos_offsets, **extras
        )


    def cache_layer_type(self, default, kwargs: dict):
        """QSA modules need the indexer side planes on their cache layer: map the requested
        K/V layer type to its planes-carrying variant (fp16 or quantized)."""
        if self.qsa_indexer is None:
            return default, kwargs
        from ..cache.fp16 import CacheLayer_fp16
        from ..cache.quant import CacheLayer_quant
        from ..cache.qsa import CacheLayer_qsa, CacheLayer_qsa_quant
        if issubclass(default, CacheLayer_quant):
            return CacheLayer_qsa_quant, kwargs
        assert issubclass(default, CacheLayer_fp16), \
            f"{default.__name__} is not supported for QSA layers; use CacheLayer_fp16 or CacheLayer_quant"
        return CacheLayer_qsa, kwargs


    def _autosplit_layer(self, params):
        if os.environ.get("EXL3_AUTOSPLIT_WORSTCASE", "1") == "0":
            return None
        if self.device is None:
            return None
        cache = params.get("cache")
        if cache is None:
            return None
        from ..cache import CacheLayer, CacheLayer_quant
        from ..cache.qsa import QSAPlanes
        layer = cache if isinstance(cache, CacheLayer) else \
            cache.layers[self.layer_idx, params.get("layer_instance") or 0]
        quant = isinstance(layer, CacheLayer_quant)
        return layer, quant

    def autosplit_prepare(self, params):
        """QSA decode slot statics for the whole (bsz, q_len) family, allocated before the
        loader's measuring window (they stay resident)"""
        found = self._autosplit_layer(params)
        if found is None:
            return
        layer, quant = found
        from ..cache.qsa import QSAPlanes
        if self.qsa_indexer is None or not isinstance(layer, QSAPlanes):
            return

        # Decode statics: every buffer the (bsz <= MAX_BSZ, q_len <= MAX_QLEN) slot family
        # can request, both regimes (sparse slots are single-job, and the regime-1 score
        # statics are sized to the full pooled-plane capacity at configure time). Backings
        # are bucketed and shared across slots and layers, so configuring the largest and
        # smallest shapes bounds the whole family
        key = id(layer)
        bca = self.bc_attn.get(key)
        if bca is None:
            bca = self.bc_attn[key] = (build_bc_attn(self, layer) or False)
        if bca:
            try:
                bca.autosplit_prepare()
            except BCKernelTooLarge:
                # A baked tile does not fit this device's shared-memory grant. Decline the
                # BC path for the module, as build_bc_attn returning None already does, rather
                # than leaving a half-armed slot: the dispatch path serves the layer, and a
                # graph missing its indexer kernels would let the key planes go stale
                self.bc_attn[key] = False


    def autosplit_extra_measure(self, params):
        found = self._autosplit_layer(params)
        if found is None:
            return
        layer, quant = found
        from ..cache.qsa import QSAPlanes

        # Quantized cache, unbounded prefill: the two-pass prefill stages the referenced window
        # as fp16 K/V in a per-call transient of one fixed size, _qc_staging_pages pages per
        # sequence. The (1, chunk)-at-context-0 measuring pass runs that allocation like any
        # other prefill chunk, and it always touches the accumulator of the sliced (wider-window)
        # form too, so the budget holds whichever chunk shape the loader measures with. QSA
        # bounds its dense prefill and stages a small window; MLA/DSA caches have their own measure
        if quant and not isinstance(layer, QSAPlanes) and self.qsa_indexer is None:
            from .attention_fn.triton_paged import _qc_staging, _qc_staging_pages
            if _qc_staging == 1:
                shape = (_qc_staging_pages, PAGE_SIZE, layer.token_dim)
                kd = torch.empty(shape, dtype = torch.half, device = self.device)
                vd = torch.empty(shape, dtype = torch.half, device = self.device)
                # sliced staging carries an fp32 accumulator: one BLOCK_M x hd_pad tile per
                # (q block, head); the round-up is to 128, the largest BLOCK_M the prefill tile
                # ladder picks
                chunk = params["batch_shape"][1]
                if _attn_sub_chunk > 0:
                    chunk = min(chunk, _attn_sub_chunk)
                hd_pad = 1 << (self.head_dim - 1).bit_length()
                acc = torch.empty((((chunk + 127) // 128) * 128, self.num_q_heads, hd_pad),
                                  dtype = torch.float32, device = self.device)
                del kd, vd, acc
            return

        if self.qsa_indexer is None or not isinstance(layer, QSAPlanes):
            return
        # Dynamic QSA/DSA score backings (above the static threshold): touch the worst-case
        # (cap_r, qsa_scores_cap) transient inside autosplit's measuring window so full-capacity
        # sparse decode is budgeted while sharing the transient VRAM pool with prefill/MoE buffers
        bca = self.bc_attn.get(id(layer))
        if bca:
            bca.autosplit_extra_measure()
        chunk = params["batch_shape"][1]
        # Sparse prefill at maximum context. Synthetic state: every block-table entry aliases
        # page 0, zeroed so the math stays finite
        num_pages = (layer.qk if quant else layer.k).shape[0]
        t_syn = num_pages * PAGE_SIZE - chunk
        if t_syn + chunk <= self.qsa_indexer.sparse_threshold():
            return   # cache too small to ever reach the sparse regime
        for t in ((layer.qk, layer.qv, layer.sk, layer.sv) if quant else (layer.k, layer.v)):
            t[0].zero_()
        layer.raw_k[0].zero_()
        layer.pooled[0].zero_()
        p2 = {k2: v2 for k2, v2 in params.items() if k2 not in
              ("dev_cache", "positions", "position_ids")}
        p2["cache_seqlens"] = torch.tensor([t_syn], dtype = torch.int32)
        p2["block_table"] = torch.zeros((1, num_pages), dtype = torch.int32)
        p2["position"] = t_syn
        x = torch.zeros((1, chunk, self.hidden_size), dtype = torch.half, device = self.device)
        self.forward(x, p2)

        # Because the synthetic block_table aliases page 0 and x is zero, sparse union staging
        # only sees a handful of unique blocks above. Explicitly touch the worst-case bounded
        # FP16 staging + multi-slice FP32 accumulator transients so autosplit budgets headroom
        # for long-context prefills (sharing the transient pool with MoE / dense prefill).
        max_tok = num_pages * PAGE_SIZE
        is_sysmem = bool(getattr(layer, "sysmem", False))
        deq_tok = self.qsa_indexer.DEQUANT_TOKENS
        if (quant and (deq_tok > 0 or layer.compand_a != 0.0)) or (not quant and is_sysmem):
            budget_tok = deq_tok if deq_tok > 0 else 131072
            if is_sysmem or max_tok > budget_tok:
                cap_tok = min(max_tok, budget_tok)
                tdim = layer.token_dim if quant else (self.num_kv_heads * self.head_dim)
                kd = torch.empty((cap_tok, tdim), dtype = torch.half, device = self.device)
                vd = torch.empty((cap_tok, tdim), dtype = torch.half, device = self.device)
                extra = []
                if quant:
                    piece_tok = min(self.qsa_indexer.DEQUANT_PIECE_TOKENS, cap_tok)
                    for src in (layer.qk, layer.qv, layer.sk, layer.sv):
                        extra.append(torch.empty((piece_tok, *src.shape[2:]), dtype = src.dtype, device = self.device))
                if max_tok > budget_tok and (not quant or deq_tok > 0):
                    c_eff = min(chunk, _attn_sub_chunk) if _attn_sub_chunk > 0 else chunk
                    extra.append(torch.empty((c_eff, self.num_q_heads, self.head_dim), dtype = torch.float32, device = self.device))
                    extra.append(torch.empty((2, c_eff, self.num_q_heads), dtype = torch.float32, device = self.device))
                del kd, vd, extra


    def decode_flash_attn(
        self,
        x: torch.Tensor,
        bsz: int,
        seqlen: int,
        params: dict,
    ):
        cache = params.get("cache")
        # In TP child processes the cache param arrives as an opaque id; resolve it to the local split
        # CacheLayer before anything (like the BC-attn graph path) inspects it
        if self.has_split_cache:
            cache = self.tp_cache_lookup[cache][params.get("layer_instance") or 0]
        block_table = get_for_device(params, "block_table", self.device)
        cache_seqlens = get_for_device(params, "cache_seqlens", self.device)
        position = params.get("position", 0)
        positions = get_for_device(params, "positions", self.device, None)
        position_ids = get_for_device(params, "position_ids", self.device, None)
        inv_freq = get_for_device(params, "inv_freq", self.device, None)
        causal = params.get("causal", True)
        non_causal_spans = params.get("non_causal_spans")
        simulate_kv_quant = params.get("sim_kvq", None)

        # QSA: the indexer's raw/pooled key planes must be maintained on every cached forward.
        # The BC graph path below maintains them in-graph (both regimes) and runs the gathered
        # sparse attention once some query position exceeds the threshold below which dense
        # attention is exactly equivalent (top-k cannot exclude anything); when BC declines,
        # the eager fallback does both
        qsa_sparse = False
        qsa_q_idx = None
        qsa_layer = None
        qsa_seqlens_cpu = None
        if self.qsa_indexer is not None:
            from ..cache import CacheLayer as _CL
            qsa_layer = cache if isinstance(cache, _CL) else cache.layers[self.layer_idx, params.get("layer_instance") or 0]
            qsa_seqlens_cpu = get_for_device(params, "cache_seqlens", "cpu")
            qsa_sparse = int(qsa_seqlens_cpu.max().item()) + seqlen > self.qsa_indexer.sparse_threshold()

        # Graph-captured C++ path for the whole decode attention block (causality is baked
        # into the slot kernels, so non-causal callers like the DFlash draft graph too)
        if (
            _bc_attn_enable and non_causal_spans is None and
            _bc_slot_ok(bsz, seqlen) and (self._lora_bc or not params.get("use_lora", True))
        ):
            o = self.bc_attn_step(x, cache, params, block_table, cache_seqlens,
                                  host_seqlens = qsa_seqlens_cpu)
            if o is not None:
                return o

        # Subdivide long cached causal prefill chunks into bounded row blocks, advancing
        # cache_seqlens / positions across blocks so Q/K/V/G/O (and QSA indexer) scratch stays
        # flat above the sub-chunk size with identical causal attention FLOPs and KV traffic.
        sub = _attn_sub_chunk
        if (
            sub > 0 and bsz * seqlen > sub and seqlen > 1 and
            causal and non_causal_spans is None and
            self.k_conv is None and self.v_conv is None and
            self.rel_bias is None and
            not params.get("recurrent_history", False) and
            "capture" not in params and "capture_sens" not in params
        ):
            cs_host = params.get("cache_seqlens")
            base_max_kv_len = int(cs_host.max()) if (
                isinstance(cs_host, torch.Tensor) and cs_host.device.type == "cpu" and cs_host.numel()
            ) else None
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
                cs_sub = cache_seqlens if t0 == 0 else (cache_seqlens + t0)
                pos_sub = position + t0
                poss_sub = None if positions is None else (positions if t0 == 0 else positions + t0)
                pids_sub = None if position_ids is None else position_ids[:, t0:t1].contiguous()
                if self.qsa_indexer is not None:
                    qsa_cs_cpu_sub = qsa_seqlens_cpu if t0 == 0 else (qsa_seqlens_cpu + t0)
                    qsa_max = int(qsa_cs_cpu_sub.max().item())
                    qsa_sparse_sub = qsa_max + dt > self.qsa_indexer.sparse_threshold()
                    qsa_q_idx_sub = self.qsa_indexer.update_planes(
                        qsa_layer, x_sub, self.rope, block_table, qsa_cs_cpu_sub, params, seqlens = cs_sub,
                    )
                    mkv_sub = None if qsa_sparse_sub else qsa_max
                    staging_sub = None if qsa_sparse_sub else -(-(self.qsa_indexer.sparse_threshold() + dt) // PAGE_SIZE)
                else:
                    qsa_cs_cpu_sub = None
                    qsa_sparse_sub = False
                    qsa_q_idx_sub = None
                    mkv_sub = None if base_max_kv_len is None else (base_max_kv_len + t0)
                    staging_sub = None
                o_sub = self._decode_flash_attn_chunk(
                    x_sub, bsz, dt, params, cache, block_table, cs_sub,
                    pos_sub, poss_sub, pids_sub, inv_freq,
                    True, None, simulate_kv_quant,
                    qsa_sparse_sub, qsa_q_idx_sub, qsa_layer, qsa_cs_cpu_sub, mkv_sub, staging_sub,
                )
                del qsa_q_idx_sub
                if out is None:
                    out = torch.empty((bsz, seqlen, o_sub.shape[-1]), dtype = o_sub.dtype, device = o_sub.device)
                out[:, t0:t1].copy_(o_sub)
                del o_sub
            return out

        if self.qsa_indexer is not None:
            qsa_q_idx = self.qsa_indexer.update_planes(qsa_layer, x, self.rope, block_table, qsa_seqlens_cpu, params)

        max_kv_len = None
        staging_pages = None
        if not qsa_sparse:
            # QSA dense regime: the past is bounded by the sparse threshold, which lets the
            # quantized-cache prefill dequantize the window instead of the job's pages and size
            # its fixed staging scratch to that bound instead of the pool
            max_kv_len = int(qsa_seqlens_cpu.max().item()) if qsa_seqlens_cpu is not None else None
            if self.qsa_indexer is not None:
                staging_pages = -(-(self.qsa_indexer.sparse_threshold() + seqlen) // PAGE_SIZE)
            # Otherwise take the bound from the host copy of cache_seqlens when the caller has one
            # (the generator and batch_shape mode build it on the CPU, so no sync): the kernels' fallback
            # bound is the block table's width plus the chunk, which counts the chunk twice once the
            # table covers it and starves decode splits when the block table is wider than the live context
            if max_kv_len is None:
                cs_host = params.get("cache_seqlens")
                if isinstance(cs_host, torch.Tensor) and cs_host.device.type == "cpu" and cs_host.numel():
                    max_kv_len = int(cs_host.max())

        return self._decode_flash_attn_chunk(
            x, bsz, seqlen, params, cache, block_table, cache_seqlens,
            position, positions, position_ids, inv_freq,
            causal, non_causal_spans, simulate_kv_quant,
            qsa_sparse, qsa_q_idx, qsa_layer, qsa_seqlens_cpu, max_kv_len, staging_pages,
        )


    def _decode_flash_attn_chunk(
        self,
        x: torch.Tensor,
        bsz: int,
        seqlen: int,
        params: dict,
        cache,
        block_table,
        cache_seqlens,
        position,
        positions,
        position_ids,
        inv_freq,
        causal: bool,
        non_causal_spans,
        simulate_kv_quant,
        qsa_sparse: bool,
        qsa_q_idx,
        qsa_layer,
        qsa_seqlens_cpu,
        max_kv_len: int | None,
        staging_pages: int | None,
    ):
        q, k, v, g = self.project_qkv(x, params)
        rel_bias, sinks = self.query_extras(x, params)

        if self.q_norm:
            if self.tp_span_heads_norm:
                # TP-aware path for span_heads=True
                q, k = self.apply_qk_norms_tp(q, k, params)
            elif not self.rope or self.q_norm_tensor is None:
                q = self.q_norm.forward(q, params, out_dtype = torch.half)
                k = self.k_norm.forward(k, params, out_dtype = torch.half)

        if self.rope:
            q, k = self.rope.apply(
                q, k,
                position,
                positions,
                position_ids,
                True,
                self.q_norm_tensor if not self.tp_span_heads_norm else None,
                self.k_norm_tensor if not self.tp_span_heads_norm else None,
                self.norm_eps,
                self.norm_constant_bias,
                inv_freq,
            )

        if simulate_kv_quant:
            # (k_bits, v_bits) or (k_bits, v_bits, compand_a)
            sq_ca = simulate_kv_quant[2] if len(simulate_kv_quant) > 2 else 0.0
            _sim_kvq_inplace(k, simulate_kv_quant[0], sq_ca)
            _sim_kvq_inplace(v, simulate_kv_quant[1], sq_ca)

        if qsa_sparse:
            qsa_layer.update_kv_direct(cache_seqlens, block_table, k, v, seqlen)
            o = self.qsa_indexer.sparse_attend(qsa_layer, self, q, qsa_q_idx, block_table, qsa_seqlens_cpu)
        elif (
            qsa_layer is not None and getattr(qsa_layer, "sysmem", False) and
            seqlen > 1 and not hasattr(qsa_layer, "qk")
        ):
            # Dense FP16 QSA prefill (total_len <= sparse_threshold, <= 9 pages): write to pinned
            # cache once, then attend from VRAM so multi-block prefill doesn't re-read uncached PCIe
            qsa_layer.update_kv_direct(cache_seqlens, block_table, k, v, seqlen)
            max_past = int(qsa_seqlens_cpu.max().item())
            if max_past == 0:
                o = attn_dispatch(
                    q = q, k = k, v = v, cache = None, causal = causal,
                    sm_scale = self.sm_scale, window_size = self.sliding_window,
                    window_right = self.window_right, softcap = self.logit_softcapping,
                    non_causal_spans = non_causal_spans, sinks = sinks, rel_bias = rel_bias,
                    dispatch_cache = self.dispatch_cache,
                )
            else:
                from ..cache.fp16 import CacheLayer_fp16
                max_pages = (max_past + seqlen + PAGE_SIZE - 1) // PAGE_SIZE
                bt_act = block_table[:, :max_pages]
                uniq_p, inv = torch.unique(bt_act.reshape(-1), return_inverse = True)
                stage_layer = object.__new__(CacheLayer_fp16)
                stage_layer.k = qsa_layer.k.index_select(0, uniq_p.long())
                stage_layer.v = qsa_layer.v.index_select(0, uniq_p.long())
                stage_layer.device = q.device
                stage_layer.shape = tuple(stage_layer.k.shape)
                o = attn_dispatch(
                    q = q, k = k, v = v, cache = stage_layer,
                    block_table = inv.to(torch.int32).view_as(bt_act),
                    cache_seqlens = cache_seqlens, causal = causal,
                    sm_scale = self.sm_scale, window_size = self.sliding_window,
                    window_right = self.window_right, softcap = self.logit_softcapping,
                    non_causal_spans = non_causal_spans, sinks = sinks, rel_bias = rel_bias,
                    dispatch_cache = self.dispatch_cache,
                    max_kv_len = max_kv_len, staging_pages = staging_pages,
                )
        else:
            o = attn_dispatch(
                q = q,
                k = k,
                v = v,
                cache = cache,
                cache_idx = self.layer_idx,
                cache_instance = params.get("layer_instance"),
                block_table = block_table,
                cache_seqlens = cache_seqlens,
                causal = causal,
                sm_scale = self.sm_scale,
                window_size = self.sliding_window,
                window_right = self.window_right,
                softcap = self.logit_softcapping,
                non_causal_spans = non_causal_spans,
                sinks = sinks,
                rel_bias = rel_bias,
                tree_mask = get_for_device(params, "tree_mask", self.device, None),
                pos_offsets = get_for_device(params, "pos_offsets", self.device, None),
                dispatch_cache = self.dispatch_cache,
                max_kv_len = max_kv_len,
                staging_pages = staging_pages,
            )

        if self.headwise_gate:
            if self.gate_softplus: ext.mul_softplus_broadcast_(o, g)
            else: ext.mul_sigmoid_broadcast_(o, g)
        o = o.reshape((bsz, seqlen, self.num_q_heads * self.head_dim))
        if self.full_gate or self.interleaved_gate: ext.mul_sigmoid_(o, g)

        o = self.project_o(o, bsz, seqlen, params)
        return o


    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        storage = 0
        storage += self.q_proj.storage_size()
        storage += self.k_proj.storage_size()
        storage += self.v_proj.storage_size() if self.v_proj else 0
        storage += self.o_proj.storage_size()
        if self.rel_bias is not None:
            storage += self.rel_bias.proj.storage_size()
        for cl in self.cache_layers:
            storage += cl.storage_size()
        for rl in self.recurrent_layers:
            storage += rl.storage_size()
        overhead_d = 0
        overhead_d += self.hidden_size * (self.out_dtype or torch.half).itemsize
        overhead_s = 0
        for cl in self.cache_layers:
            overhead_s += cl.overhead_size()
        overhead_s += 2 * self.num_q_heads * self.head_dim * torch.half.itemsize  # q, o
        overhead_s += 2 * self.num_kv_heads * self.head_dim * torch.half.itemsize  # k, v
        recons = max(
            self.q_proj.recons_size(),
            self.k_proj.recons_size(),
            self.v_proj.recons_size() if self.v_proj else 0,
            self.o_proj.recons_size(),
        )
        channel_width = 1
        channels_to_split = self.num_kv_heads
        max_devices = None
        if self.qsa_indexer is not None:
            # QSA: the indexer's raw/pooled key planes and block selection are per token, and the
            # sparse decode path reads all heads of a query row, so the layer runs whole on one
            # rank (see MLAttention); the other ranks hold head-less stubs
            storage += self.qsa_indexer.storage_size()
            channel_width = self.num_kv_heads
            channels_to_split = 1
            max_devices = 1
        else:
            # EXL3 tensors split on 128-channel boundaries: widen the unit to as many K/V heads as
            # it takes for the K/V slice width to be a multiple of 128 (e.g. head_dim 192 -> pairs)
            while (channel_width * self.head_dim) % 128 != 0:
                assert channels_to_split % 2 == 0, \
                    "Model's K/V heads cannot divide into 128-channel tensors"
                channel_width *= 2
                channels_to_split //= 2
            assert (channel_width * self.head_dim) % 128 == 0, \
                "Model's K/V heads cannot divide into 128-channel tensors"
        # TODO: Account for flash-attn temp VRAM usage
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
            limit_key = "attn",
            max_devices = max_devices,
        )
        return [tpa]


    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."

        def _export(child):
            nonlocal producer
            return child.tp_export(plan, producer) if child is not None else None

        # Check if q_norm uses span_heads
        q_norm_span_heads = (
            self.q_norm is not None and
            isinstance(self.q_norm, RMSNorm) and
            self.q_norm.span_heads
        )

        return {
            "cls": Attention,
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
                "window_right": self.window_right,
                "sink_key0": self.sink_key0,
                "logit_softcapping": self.logit_softcapping,
                "tp_split_norm": self.tp_split_norm,
                "use_k_as_v": self.use_k_as_v,
                "interleaved_gate": self.interleaved_gate,
                "full_gate": self.full_gate,
                "gate_softplus": self.gate_softplus,
                "use_cu_seqlens": self.use_cu_seqlens,
            },
            "num_kv_heads": self.num_kv_heads,
            **{name: _export(getattr(self, name, None)) for name in (
                "q_norm",
                "k_norm",
                "v_norm",
                "q_proj",
                "k_proj",
                "v_proj",
                "kv_proj",
                "o_proj",
                "g_proj",
                "k_conv",
                "v_conv",
                "rel_bias",
                "sink_proj",
            )},
            # QSA indexer (Qwen3.8): replicated whole on the owning rank
            "qsa_indexer": _export(self.qsa_indexer),
            # Learned attention sinks (gpt-oss): one logit per query head, sliced to the local heads on import
            "sinks": producer.send(self.sinks) if self.sinks is not None else None,
            "device": self.device,
            "cache_layers": [
                cl.tp_export(plan) for cl in self.cache_layers
            ],
            "recurrent_layers": [
                rl.tp_export(plan) for rl in self.recurrent_layers
            ],
            "n_gqa": self.num_q_heads // self.num_kv_heads,
            # For TP-aware span_heads norm
            "q_norm_span_heads": q_norm_span_heads,
            "q_global_dim": self.num_q_heads * self.head_dim if self.q_norm else 0,
            "k_global_dim": self.num_kv_heads * self.head_dim if self.k_norm else 0,
        }


    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        key = exported["kwargs"]["key"]
        interleaved_gate = exported["kwargs"]["interleaved_gate"]
        head_dim = exported["kwargs"]["head_dim"]
        n_gqa = exported["n_gqa"]
        device = local_context["device"]
        tp_split_norm = exported["kwargs"]["tp_split_norm"]
        first, last, unit = plan[key]
        assert unit == "heads"
        num_kv_heads = last - first
        num_q_heads = num_kv_heads * n_gqa

        q_split = (True, first * head_dim * n_gqa, last * head_dim * n_gqa) \
            if num_kv_heads else None
        if interleaved_gate and num_kv_heads:
            q_split = q_split[0], q_split[1] * 2, q_split[2] * 2
        # Full gate spans head_dim channels per q head, headwise gate is one channel per q head
        if exported["kwargs"].get("full_gate", False):
            qh_split = (True, first * head_dim * n_gqa, last * head_dim * n_gqa) \
                if num_kv_heads else None
        else:
            qh_split = (True, first * n_gqa, last * n_gqa) \
                if num_kv_heads else None
        kv_split = (True, first * head_dim, last * head_dim) \
            if num_kv_heads else None
        # o_proj consumes v_head_dim lanes per query head (asymmetric V is zero-padded to head_dim
        # only inside the cache)
        v_head_dim = exported["kwargs"].get("v_head_dim") or head_dim
        o_split = (False, first * v_head_dim * n_gqa, last * v_head_dim * n_gqa) \
            if num_kv_heads else None
        # For span_heads norms, we need element indices (head_idx * head_dim)
        # For regular norms, we use head indices
        q_norm_span_heads = exported.get("q_norm_span_heads", False)
        if q_norm_span_heads:
            # span_heads=True: norm weight is 1D with shape (num_heads * head_dim,)
            norm_q_split = (first * head_dim * n_gqa, last * head_dim * n_gqa) \
                if num_kv_heads else None
            norm_k_split = (first * head_dim, last * head_dim) \
                if num_kv_heads else None
        else:
            # span_heads=False: norm weight is 2D with shape (num_heads, head_dim)
            norm_q_split = (first * n_gqa, last * n_gqa) \
                if num_kv_heads else None
            norm_k_split = (first, last) \
                if num_kv_heads else None

        def _import(name):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import(local_context, exported[name], plan) \
                if exported.get(name) else None

        def _import_split(name, split):
            nonlocal exported, plan
            return exported[name]["cls"].tp_import_split(local_context, exported[name], plan, split) \
                if split and exported.get(name) else None

        qsa_indexer = None
        if exported.get("qsa_indexer") is not None and num_kv_heads:
            assert num_kv_heads == exported["num_kv_heads"], "QSA attention layers run whole on one device"
            qsa_indexer = _import("qsa_indexer")

        k_conv = _import_split("k_conv", (first, last) if num_kv_heads else None)
        v_conv = _import_split("v_conv", (first, last) if num_kv_heads else None)
        rel_split = (first * n_gqa, last * n_gqa) if num_kv_heads else None
        sink_split = (True, first * n_gqa, last * n_gqa) if num_kv_heads else None

        module = Attention(
            config = None,
            **exported["kwargs"],
            num_q_heads = num_q_heads,
            num_kv_heads = num_kv_heads,
            qsa_indexer = qsa_indexer,
            q_norm = _import_split("q_norm", norm_q_split) if tp_split_norm else _import("q_norm"),
            k_norm = _import_split("k_norm", norm_k_split) if tp_split_norm else _import("k_norm"),
            # V norm shares the K/V head geometry (gemma4: unweighted, so the split is a no-op there)
            v_norm = _import_split("v_norm", norm_k_split) if tp_split_norm else _import("v_norm"),
            q_proj = _import_split("q_proj", q_split),
            k_proj = _import_split("k_proj", kv_split),
            v_proj = _import_split("v_proj", kv_split),
            kv_proj = _import_split("kv_proj", kv_split),
            o_proj = _import_split("o_proj", o_split),
            g_proj = _import_split("g_proj", qh_split),
            k_conv = k_conv,
            v_conv = v_conv,
            rel_bias = _import_split("rel_bias", rel_split),
            sink_proj = _import_split("sink_proj", sink_split),
            conv_tails = [k_conv, v_conv, *kwargs.get("conv_tails", ())],
        )

        # Attention sinks are one logit per query head; each rank keeps its local head range
        if exported.get("sinks") is not None and num_kv_heads:
            consumer = local_context["consumer"]
            module.sinks = consumer.recv(
                exported["sinks"], cuda = True, slice_dim = 0, first = first * n_gqa, last = last * n_gqa
            )

        if num_kv_heads:
            cache_layers = exported["cache_layers"]
            if len(cache_layers):
                module.has_split_cache = True
                for cl in exported["cache_layers"]:
                    cli = cl["cls"](None, module, **cl["args"])
                    module.cache_layers.append(cli)
                    module.tp_cache_lookup.setdefault(cl["args"]["cache_id"], []).append(cli)

        if module.caps.get("recurrent_cache"):
            for rl in exported.get("recurrent_layers", ()):
                rli = module.layer_state_cls(module, **rl["args"])
                module.recurrent_layers.append(rli)
                module.tp_recurrent_lookup.setdefault(rl["args"]["cache_id"], []).append(rli)

        module.device = device
        # This rank's kv heads within the layer's full head range: what the CPU/disk cache tiers need to place
        # the shard of a cache page into the layout-independent (canonical) page image
        module.tp_kv_first = first
        module.tp_kv_total = exported["num_kv_heads"]
        module.tp_has_k_conv = exported.get("k_conv") is not None
        module.tp_has_v_conv = exported.get("v_conv") is not None
        if not kwargs.get("skip_reduction"):
            module.tp_reduce = True
            module.tp_owner = module.tp_single_owner(local_context, key)

        # Set up TP-aware span_heads norm if needed
        if exported.get("q_norm_span_heads", False):
            module.tp_span_heads_norm = True
            module.q_global_dim = exported.get("q_global_dim", 0)
            module.k_global_dim = exported.get("k_global_dim", 0)

        module.load_local(device)
        torch.cuda.synchronize()
        return module
