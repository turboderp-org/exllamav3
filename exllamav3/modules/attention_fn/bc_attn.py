import math
import os

import torch
from ...util.backend import ROCM, ATTN_SPLIT_WARPS_STAGES, DECODE_MAX_BSZ, attn_decode_config

from ...ext import exllamav3_ext as ext
from ...constants import PAGE_SIZE
from ...util.tensor import g_tensor_cache, get_for_device
from .smem import smem_limit, halving_ladder
from . import cuda_paged, rdna_paged

"""
Graph-captured decode attention (BC_Attention): the whole attention block for a decode step --
q/k/v projections, fused head norm + RoPE, cache append and the flash-decoding kernels, then
o_proj -- runs as one C++ call, captured as one CUDA graph per (bsz, q_len) slot after a warmup
run and replayed with only the input/output/seqlens/block-table/positions pointers patched.

The attention kernels are the same Triton kernels the dispatch path JITs, compiled ahead of time
(triton.compile -> cubin) with the slot shapes and split configuration baked as constexprs, and
launched from C++ through the TritonKernel ext class. The block-table width and split length are
runtime kernel arguments frozen at capture, so when the generator's block table grows the slot
is recaptured without recompiling (a new split count does recompile; Triton's disk cache makes
that cheap after the first run).

Instances are keyed per cache layer, since the cache tensors are baked into the captured
graphs. Static intermediates come from g_tensor_cache and are shared between layers of the same
shape on the same device.

QSA (Qwen3.8-Flash-Next): modules with a qsa_indexer arm the sparse-selection stages
(set_qsa), following the DSA-on-MLA pattern in bc_mla.py. Armed instances maintain the
indexer's raw/pooled key planes in-graph on every step (dense slots included, so the planes
stay complete below the sparse threshold) and regime-1 slots (single-job, q_len 1..16,
context past the threshold) run scoring / top-k / expansion / gathered GQA attention instead 
of the dense flash-decoding kernels. Scoring and expansion reuse the DSA kernels (QSA's 
uniform-head-weight relu score and forced tail block match them exactly); the stage, pool-update
and gathered split kernels live in qsa_triton.py. A module with an indexer that cannot be armed
declines the BC path outright: an unarmed graph would let the planes go stale under dense decode
and poison later sparse selection.

Inkling2 family: modules with head clips in place of head norms, key / value convolutions, or a relative
position bias and sinks projected per query arm the matching stage groups (set_head_clip, set_kv_conv,
set_query_terms), and their slots take the per-query forms of the attention kernels. Such a module may be
handed separate query, key and value inputs; an instance serves one input form (the builders' callers key
on it). The conv mode of a step (settled, speculative pass, incremental speculative step) selects the slot
regime.

Enabled by default; EXL3_BC_ATTN=0 disables the path. Unsupported module/cache configurations
fall back to the dispatch path by design (build_bc_attn returns None); unexpected failures
while building the path raise.
"""

bc_attn_enable = os.environ.get("EXL3_BC_ATTN", "1") != "0"

# EXL3_BC_ATTN_TRACE=1: print build/decline per module/layer (activation check for A/B tests)
_bc_trace = os.environ.get("EXL3_BC_ATTN_TRACE", "0") != "0"

def _trace_build(m, result, kind):
    if _bc_trace:
        print(f" -- BC-{kind}: {'built' if result is not None else 'DECLINED'}"
              f" layer {getattr(m, 'layer_idx', '?')} device {m.device}")

MAX_BSZ = 8
MAX_QLEN = 32
MAX_R = 128

def decode_slot_ok(bsz: int, q_len: int) -> bool:
    """Slots of BC_Attention and BC_GatedDeltaNetSplit: batches past MAX_BSZ at shorter queries, with the row
    count within MAX_R, which is what the statics are sized for"""
    return bsz <= DECODE_MAX_BSZ and q_len <= MAX_QLEN and bsz * q_len <= MAX_R
_CONV_MAX_K = 16    # taps of the conv update kernel (CONV1D_MAX_K)

_kernel_cache = {}
_ladder_cache = {}
_sm_count = {}


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _qsa_kp_pool(block_topk: int) -> int:
    """Width of the per-row selected block list (pool_idx)"""
    return -(-block_topk // 32) * 32


class BCKernelTooLarge(RuntimeError):
    """An AOT-compiled BC kernel needs more shared memory than the device grants. The BC kernels
    bake their tiles in as constexprs sized for Ampere-class shared memory; the eager Triton path
    walks a config ladder per device instead, so the builders decline and let it run."""


# Split-decode attention launch config (util/backend.py); the pair serves the QSA sparse split kernel
_SPLIT_WARPS, _SPLIT_STAGES = ATTN_SPLIT_WARPS_STAGES


def signature_to_ast(fn, signature: dict, pointer_range_32: bool = False) -> tuple[dict, dict]:
    """Convert a ":16"-suffixed BC signature into the plain signature + specialization attrs for
    ASTSource. A ":16" suffix declares the argument 16-byte divisible (pointer alignment /
    scalar divisibility), matching the JIT's specialization -- without it the AOT kernel loses
    vectorized global loads (~1.5x on bandwidth-heavy kernels), and on some AMD parts the
    unspecialized compile of wide-K tiles miscompiles outright (gfx1100, triton 3.7.1). Every
    launch MUST then honor the alignment."""
    attrs = {}
    sig = {}
    for name, ty in signature.items():
        if isinstance(ty, str) and ty.endswith(":16"):
            sig[name] = ty[:-3]
            attrs[(fn.arg_names.index(name),)] = [["tt.divisibility", 16]]
        else:
            sig[name] = ty
        if pointer_range_32 and isinstance(sig[name], str) and sig[name].startswith("*"):
            attrs.setdefault((fn.arg_names.index(name),), []).append(["tt.pointer_range", 32])
    return sig, attrs


def _compile_kernel(device: torch.device, fn, signature: dict, constexprs: dict,
                    num_warps: int, num_stages: int, pointer_range_32: bool = False):
    """pointer_range_32 (AMD backend): every pointer argument addresses an allocation under 2 GB, which lets
    the compiler use buffer loads/stores; the caller must have checked the allocations"""
    limit = smem_limit(device)
    key = (device.index, limit, fn.__name__, tuple(sorted(constexprs.items())), num_warps, num_stages,
           tuple(sorted(signature.items())), pointer_range_32)
    k = _kernel_cache.get(key)
    if k is None:
        import triton
        from triton.compiler import ASTSource
        sig, attrs = signature_to_ast(fn, signature, pointer_range_32)
        with torch.cuda.device(device):
            src = ASTSource(fn = fn, signature = sig, constexprs = constexprs, attrs = attrs)
            ck = triton.compile(src, options = {"num_warps": num_warps, "num_stages": num_stages})
            if ck.metadata.shared > limit:
                if os.environ.get("EXL3_TRITON_SMEM_DEBUG"):
                    print(f" -- smem: BC {fn.__name__} {ck.metadata.shared} B over {limit} B, declining to eager", flush = True)
                raise BCKernelTooLarge(
                    f"{fn.__name__}: {ck.metadata.shared} B of shared memory exceeds the device's {limit} B")
            # The compiled module: a cubin from the CUDA backend, an hsaco code object from the AMD one
            image = ck.asm["hsaco" if ROCM else "cubin"]
            k = ext.TritonKernel(image, ck.metadata.name, ck.metadata.num_warps, ck.metadata.shared)
        _kernel_cache[key] = k
    return k


def _compile_kernel_ladder(device: torch.device, fn, signature: dict, constexprs: dict,
                           param: str, candidates, num_warps: int, num_stages: int,
                           pointer_range_32: bool = False):
    """Compile `fn` for the first value of `constexprs[param]` in `candidates` that fits the
    device's shared memory. Reuses `_compile_kernel`'s cache so each candidate compiles at most
    once, and caches the chosen value (or miss) per device and launch shape. Returns
    `(kernel, chosen_value)` or raises `BCKernelTooLarge` if no candidate fits."""
    cands = tuple(candidates)
    limit = smem_limit(device)
    lkey = (device.index, limit, fn.__name__, param, cands,
            tuple(sorted((k, v) for k, v in constexprs.items() if k != param)),
            num_warps, num_stages, tuple(sorted(signature.items())), pointer_range_32)
    chosen = _ladder_cache.get(lkey, ...)
    if chosen is None:
        raise BCKernelTooLarge(
            f"{fn.__name__}: no {param} in {cands} fits the device's {limit} B of shared memory")
    if chosen is not ...:
        return _compile_kernel(device, fn, signature, {**constexprs, param: chosen},
                               num_warps, num_stages, pointer_range_32 = pointer_range_32), chosen
    for val in cands:
        try:
            k = _compile_kernel(device, fn, signature, {**constexprs, param: val},
                                num_warps, num_stages, pointer_range_32 = pointer_range_32)
            _ladder_cache[lkey] = val
            return k, val
        except BCKernelTooLarge:
            continue
    _ladder_cache[lkey] = None
    raise BCKernelTooLarge(
        f"{fn.__name__}: no {param} in {cands} fits the device's {limit} B of shared memory")


def _get_sm_count(device: torch.device | int) -> int:
    # TP shards store their device as a plain index
    idx = device.index if hasattr(device, "index") else device
    if idx not in _sm_count:
        _sm_count[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _sm_count[idx]


class BCAttn:
    """Python-side owner of one ext.BC_Attention (per attention module and cache layer):
    collects the projection/norm/rope/cache handles at construction and compiles + registers the
    per-slot attention kernels lazily."""

    @staticmethod
    def _has_bc(proj):
        return proj is not None and proj.quant_type == "exl3" and proj.inner.bc is not None

    @staticmethod
    def _fp16_gate_weight(proj):
        """Weight of an unquantized full-gate projection the graph can run through cublas
        (input staged through a static, so the captured node needs no patching), or None."""
        if proj is None or proj.quant_type != "fp16":
            return None
        w = proj.inner.weight
        if w.dtype != torch.half or not w.is_contiguous() or proj.inner.bias is not None:
            return None
        return w

    def __init__(self, module, cache_k, cache_v, k_scales = None, v_scales = None,
                 k_bits = 0, v_bits = 0, qsa_layer = None, hot = None):
        self.module = module
        self.device = torch.device(module.device)
        self.head_dim = module.head_dim
        self.v_head_dim = getattr(module, "v_head_dim", module.head_dim)
        self.num_q_heads = module.num_q_heads
        self.num_kv_heads = module.num_kv_heads
        self.hidden_size = module.hidden_size
        self.sm_scale = module.sm_scale
        wr = getattr(module, "window_right", 0)
        self.window_size = (module.sliding_window, wr) if wr and module.sliding_window >= 0 else module.sliding_window
        self.softcap = module.logit_softcapping

        self.quant = k_bits > 0
        self.cache_k, self.cache_v = cache_k, cache_v
        self.k_scales, self.v_scales = k_scales, v_scales
        self.k_bits, self.v_bits = k_bits, v_bits
        if self.quant:
            from .triton_paged import _get_h32
            h32 = _get_h32(self.device)
        else:
            h32 = g_tensor_cache.get(self.device, (1,), torch.half, "bca_dummy")
        for name, t in (("cache_k", self.cache_k), ("cache_v", self.cache_v),
                        ("k_scales", self.k_scales), ("v_scales", self.v_scales), ("h32", h32)):
            if t is not None:
                assert t.data_ptr() % 16 == 0, f"BC_Attention: {name} must be 16-byte aligned"
        self.max_pages = self.cache_k.shape[0]

        # Padded hidden dim (gpt-oss): the quantized projections' K is the 128-aligned width;
        # the graph stages x through a zero-padded static and trims the o_proj output
        self.hidden_padded = module.q_proj.in_features
        self.sinks = getattr(module, "sinks", None)

        rope = module.rope
        mkv = module.multi_kv
        mqg = module.multi_qg
        mqkv = getattr(module, "multi_qkv_bc", None) or getattr(module, "multi_qkv", None)
        w = max(self.hidden_padded, self.num_q_heads * self.head_dim)
        n_src = max(2, mqkv.num_src if mqkv is not None else 2)
        xh_elems = max(2 * MAX_R * w, n_src * MAX_R * self.hidden_padded)
        xh = g_tensor_cache.get(self.device, (xh_elems,), torch.half, "bca_xh")

        self.o_dtype = module.o_proj.inner.default_out_dtype
        self.use_k_as_v = getattr(module, "use_k_as_v", False)

        # 0 = none, 1 = headwise (one gate per head, always an unquantized fp16 projection, run
        # as a captured cublas gemm over the staged input; sigmoid or softplus by gate_softplus),
        # 2 = full (o *= sigmoid(g)), 3 = interleaved q/g projection
        if getattr(module, "interleaved_gate", False):
            self.gate_mode = 3
        elif module.g_proj is not None:
            self.gate_mode = 1 if getattr(module, "headwise_gate", False) else 2
        else:
            self.gate_mode = 0
        self.gate_softplus = getattr(module, "gate_softplus", False)

        # Unquantized gate weight: the headwise gate is always fp16 (too narrow to quantize);
        # a full gate is fp16 only in older quants that stored g_proj unquantized. Either runs
        # as a captured cublas gemm over the statically staged input instead of an exl3 kernel
        self.g_weight = None
        if self.gate_mode == 1:
            self.g_weight = self._fp16_gate_weight(module.g_proj)
            assert self.g_weight is not None, "BC_Attention: headwise gate requires an fp16 g_proj"
        elif self.gate_mode == 2 and mqg is None and not self._has_bc(module.g_proj):
            self.g_weight = self._fp16_gate_weight(module.g_proj)

        self.bc = ext.BC_Attention(
            num_q_heads = self.num_q_heads,
            num_kv_heads = self.num_kv_heads,
            head_dim = self.head_dim,
            v_head_dim = self.v_head_dim,
            hidden_size = self.hidden_size,
            hidden_size_padded = self.hidden_padded,
            page_size = PAGE_SIZE,
            q_proj = module.q_proj.inner.bc,
            k_proj = module.k_proj.inner.bc if self._has_bc(module.k_proj) else None,
            v_proj = module.v_proj.inner.bc if (not self.use_k_as_v and self._has_bc(module.v_proj)) else None,
            kv_ptrs_trellis = mkv.ptrs_trellis if mkv is not None else None,
            kv_ptrs_suh = mkv.ptrs_suh if mkv is not None else None,
            kv_ptrs_svh = mkv.ptrs_svh if mkv is not None else None,
            kv_K = mkv.K if mkv is not None else 0,
            kv_mcg = bool(mkv.mcg) if mkv is not None else False,
            kv_mul1 = bool(mkv.mul1) if mkv is not None else False,
            o_proj = module.o_proj.inner.bc,
            use_k_as_v = self.use_k_as_v,
            gate_mode = self.gate_mode,
            gate_softplus = self.gate_softplus,
            g_proj = module.g_proj.inner.bc if (self.gate_mode == 2 and self._has_bc(module.g_proj)) else None,
            g_weight = self.g_weight,
            # the fp16 gate's linear, for its runtime LoRA (the gemm reads g_weight directly)
            g_proj_fp16 = module.g_proj.inner.bc if self.g_weight is not None else None,
            qg_ptrs_trellis = mqg.ptrs_trellis if mqg is not None else None,
            qg_ptrs_suh = mqg.ptrs_suh if mqg is not None else None,
            qg_ptrs_svh = mqg.ptrs_svh if mqg is not None else None,
            qg_K = mqg.K if mqg is not None else 0,
            qg_mcg = bool(mqg.mcg) if mqg is not None else False,
            qg_mul1 = bool(mqg.mul1) if mqg is not None else False,
            qkv_ptrs_trellis = mqkv.ptrs_trellis if mqkv is not None else None,
            qkv_ptrs_suh = mqkv.ptrs_suh if mqkv is not None else None,
            qkv_ptrs_svh = mqkv.ptrs_svh if mqkv is not None else None,
            qkv_meta = mqkv.meta if mqkv is not None else None,
            qkv_K = mqkv.K if mqkv is not None else 0,
            qkv_mcg = bool(mqkv.mcg) if mqkv is not None else False,
            qkv_mul1 = bool(mqkv.mul1) if mqkv is not None else False,
            q_norm = module.q_norm_tensor,
            k_norm = module.k_norm_tensor,
            norm_eps = module.norm_eps,
            norm_constant_bias = module.norm_constant_bias,
            v_norm = module.v_norm is not None,
            v_norm_w = module.v_norm.weight.data if (module.v_norm is not None and module.v_norm.weight is not None) else None,
            v_norm_eps = module.v_norm.rms_norm_eps if module.v_norm is not None else 1e-6,
            v_norm_constant_bias = module.v_norm.constant_bias if module.v_norm is not None else 0.0,
            v_norm_constant_scale = module.v_norm.constant_scale if module.v_norm is not None else 1.0,
            # NoPE (rope is None): the rope stage is omitted from the graph
            inv_freq = rope.inv_freq if rope is not None else None,
            rope_style = int(rope.rope_settings.rope_style) if rope is not None else 0,
            attn_factor = rope.attn_factor if rope is not None else 1.0,
            l4_scaling_beta = rope.llama_4_scaling_beta if rope is not None else 0.0,
            l4_scaling_original = rope.llama_4_scaling_original if rope is not None else 0,
            rotate_dims = rope.rope_settings.rotate_dims if rope is not None else 0,
            quant_cache = self.quant,
            cache_k = self.cache_k,
            cache_v = self.cache_v,
            cache_k_scales = self.k_scales,
            cache_v_scales = self.v_scales,
            xh = xh,
            h32 = h32,
            sinks = self.sinks,
        )

        # QSA indexer (Qwen3.8-Flash-Next) / NoPE DSA Lightning Indexer (NemoChonk): arm the
        # sparse-selection stages. The armed instance maintains the key planes in-graph on every
        # step (both regimes), so the caller must not also run the eager plane upkeep
        self.qsa = qsa_layer is not None
        self.qsa_dsa = False
        if self.qsa:
            from ..qsa_indexer import DSAIndexer
            idx = module.qsa_indexer
            self.qsa_idx = idx
            self.qsa_layer = qsa_layer
            self.qsa_threshold = idx.sparse_threshold()
            self.qsa_dsa = isinstance(idx, DSAIndexer)
            qsa_pool_plane = qsa_layer.pooled.view(-1, idx.head_dim)
            if self.qsa_dsa:
                dsa_q_in_norm_w = idx.q_input_norm.weight.data.half().contiguous()
                dsa_q_in_norm_b = (
                    idx.q_input_norm.bias.data.half().contiguous()
                    if idx.q_input_norm.bias is not None else None
                )
                dsa_k_norm_w = idx.k_norm.weight.data.half().contiguous()
                dsa_k_norm_b = (
                    idx.k_norm.bias.data.half().contiguous()
                    if idx.k_norm.bias is not None else None
                )
                dsa_wq_w = self._fp16_gate_weight(idx.wq_b)
                dsa_wk_w = self._fp16_gate_weight(idx.wk)
                dsa_weights_w = self._fp16_gate_weight(idx.weights_proj)
                for name, t in (("dsa_q_in_norm_w", dsa_q_in_norm_w), ("dsa_q_in_norm_b", dsa_q_in_norm_b),
                                ("dsa_k_norm_w", dsa_k_norm_w), ("dsa_k_norm_b", dsa_k_norm_b),
                                ("qsa_pool_plane", qsa_pool_plane)):
                    if t is not None:
                        assert t.data_ptr() % 16 == 0, f"BC_Attention: {name} must be 16-byte aligned"
                self.bc.set_dsa(
                    q_in_norm_w = dsa_q_in_norm_w,
                    q_in_norm_b = dsa_q_in_norm_b,
                    wq_b_w = dsa_wq_w,
                    wk_w = dsa_wk_w,
                    k_norm_w = dsa_k_norm_w,
                    k_norm_b = dsa_k_norm_b,
                    weights_w = dsa_weights_w,
                    norm_eps = float(idx.norm_eps),
                    n_heads = idx.n_heads,
                    head_dim = idx.head_dim,
                    topk = idx.block_topk,
                    pool_plane = qsa_pool_plane,
                )
            else:
                qsa_q_norm_w = idx.q_layernorm.weight.data.half().contiguous()
                qsa_k_norm_w = idx.k_layernorm.weight.data.half().contiguous()
                qsa_raw_plane = qsa_layer.raw_k.view(-1, idx.head_dim)
                for name, t in (("qsa_q_norm_w", qsa_q_norm_w), ("qsa_k_norm_w", qsa_k_norm_w),
                                ("qsa_raw_plane", qsa_raw_plane), ("qsa_pool_plane", qsa_pool_plane),
                                ("inv_freq", rope.inv_freq if rope is not None else None)):
                    if t is not None:
                        assert t.data_ptr() % 16 == 0, f"BC_Attention: {name} must be 16-byte aligned"
                self.bc.set_qsa(
                    qk_proj = idx.index_qk_proj.inner.bc,
                    q_norm_w = qsa_q_norm_w,
                    k_norm_w = qsa_k_norm_w,
                    norm_eps = idx.q_layernorm.rms_norm_eps,
                    n_heads = idx.n_heads,
                    head_dim = idx.head_dim,
                    topk = idx.block_topk,
                    compress_ratio = idx.compress_ratio,
                    raw_plane = qsa_raw_plane,
                    pool_plane = qsa_pool_plane,
                )
        # Sysmem-offloaded QSA layer with a VRAM hot block cache: attention kernels read hot.hot
        # through a block -> slot table rebuilt in-graph each step; appends and plane updates keep
        # writing to the authoritative host planes
        self.hot = hot
        if hot is not None:
            assert self.qsa, "BC_Attention: hot block cache requires a QSA layer"
            self.qsa_kp_pool = _qsa_kp_pool(idx.block_topk)
            hosts = [cache_k, cache_v] + ([k_scales, v_scales] if self.quant else [])
            assert len(hot.host) == len(hosts) and all(
                h.data_ptr() == t.data_ptr() for h, t in zip(hot.host, hosts)), \
                "BC_Attention: hot block cache must front this layer's K/V planes"
            assert hot.block == idx.compress_ratio
            rows = _hot_rows(hot, self.qsa_threshold, self.qsa_kp_pool)
            assert rows > 0, "BC_Attention: hot block cache too small for any decode step"
            self.hot_vbt = g_tensor_cache.get(self.device, (rows, hot.slot_of.numel()), torch.int32, "bca_qsa_vbt")
            for t in hot.hot + [self.hot_vbt]:
                assert t.data_ptr() % 16 == 0, "BC_Attention: hot planes must be 16-byte aligned"
            self.bc.set_hot(
                hot_k = hot.hot[0],
                hot_v = hot.hot[1],
                hot_k_scales = hot.hot[2] if self.quant else None,
                hot_v_scales = hot.hot[3] if self.quant else None,
                slot_of = hot.slot_of,
                owner = hot.owner,
                stamp = hot.stamp,
                claim = hot.claim,
                state = hot.state,
                misses = hot.misses,
                vbt = self.hot_vbt,
            )
        # Inkling2 family: head clips, key / value convolutions, per-query logit terms
        from ..rel_bias import HeadClip
        self.clip = isinstance(module.q_norm, HeadClip)
        self.kv_conv = getattr(module, "k_conv", None) is not None
        self.per_query = getattr(module, "rel_bias", None) is not None
        self.log_scale = False
        if self.clip:
            qc, kc = module.q_norm, module.k_norm
            self.bc.set_head_clip(
                q_scale = qc.scale, q_threshold = qc.threshold,
                q_log_alpha = qc.log_alpha, q_log_floor = float(qc.log_floor),
                k_scale = kc.scale, k_threshold = kc.threshold,
                k_log_alpha = kc.log_alpha, k_log_floor = float(kc.log_floor),
            )
            self.log_scale = bool(qc.log_alpha or kc.log_alpha)
        if self.kv_conv:
            kc, vc = module.k_conv, module.v_conv
            self.bc.set_kv_conv(
                k_weight = kc.weight, v_weight = vc.weight,
                k_dyn = kc.dyn_proj, v_dyn = vc.dyn_proj,
                k_offset = kc.tail_offset, v_offset = vc.tail_offset,
                groups = kc.num_heads,
            )
        if self.per_query:
            rb = module.rel_bias
            assert rb.bank_rev.data_ptr() % 16 == 0, "BC_Attention: rel_bank must be 16-byte aligned"
            sink_w, sink_b = _sink_weights(module)
            self.bc.set_query_terms(
                rel_proj = rb.proj.inner.bc,
                rel_scale = rb.clip.scale, rel_bank = rb.bank_rev, rel_threshold = rb.clip.threshold,
                rel_log_alpha = rb.clip.log_alpha, rel_log_floor = float(rb.clip.log_floor),
                sink_weight = sink_w, sink_bias = sink_b,
            )
            self.log_scale = self.log_scale or bool(rb.clip.log_alpha)
        self.slot_widths = {}
        self._init_static_caps()

    def _init_static_caps(self):
        """Fixed max-capacity bounds across all served (bsz, q_len, regime) slots so every slot slices from
        one static backing per tag (no multi-bucket growth and predictable upfront VRAM)."""
        regimes = (0, 1) if self.qsa else (0,)
        if self.hot is None:
            self._cap_r = MAX_R
            corners = ((1, 1), (1, MAX_QLEN), (MAX_BSZ, 1), (MAX_BSZ, MAX_QLEN))
            sizes = [self._partial_sizes(b, q, r) for r in regimes for b, q in corners]
        else:
            served = [
                (b, q, r) for r in regimes
                for b in range(1, DECODE_MAX_BSZ + 1) for q in range(1, MAX_QLEN + 1)
                if decode_slot_ok(b, q) and self._hot_serves(b, q, r)
            ]
            self._cap_r = max((b * q for b, q, _ in served), default = 1)
            sizes = [self._partial_sizes(b, q, r) for b, q, r in served] or [(1, 1)]
        self._cap_po = max(po for po, _ in sizes)
        self._cap_ml = max(ml for _, ml in sizes)
        if self.qsa:
            cap = self.qsa_layer.pooled.shape[0] * self.qsa_layer.pooled.shape[1]
            self.qsa_scores_cap = -(-cap // 128) * 128
            # Score backings above the static threshold (default 16 MiB; EXL3_QSA_STATIC_SCORE_MB)
            # are allocated transiently per step from PyTorch's caching allocator so they share the
            # transient VRAM pool with prefill/MoE buffers instead of pinning up to 512 MiB/GPU.
            # autosplit_extra_measure() still touches the worst-case (cap_r, qsa_scores_cap) size
            # inside autosplit's transient window so growing context/batch cannot OOM later.
            static_limit = int(os.environ.get("EXL3_QSA_STATIC_SCORE_MB", "16")) << 20
            score_bytes = self._cap_r * self.qsa_scores_cap * self.qsa_idx.SCORE_DTYPE.itemsize
            self.qsa_dynamic_scores = score_bytes > static_limit
        else:
            self.qsa_scores_cap = 0
            self.qsa_dynamic_scores = False

    def autosplit_extra_measure(self):
        """Touch the worst-case dynamic score buffer inside autosplit's transient peak window so
        full-capacity sparse decode is guaranteed to fit without pinning VRAM resident."""
        if self.qsa and self.qsa_dynamic_scores:
            t = torch.empty((self._cap_r, self.qsa_scores_cap), dtype = self.qsa_idx.SCORE_DTYPE, device = self.device)
            del t

    def autosplit_prepare(self):
        """Configure slots whose statics bound every served decode shape before autosplit measures."""
        regimes = (0, 1) if self.qsa else (0,)
        if self.hot is None:
            for r in regimes:
                for b, q in ((1, 1), (MAX_BSZ, MAX_QLEN)):
                    self._configure(b, q, True, r)
            return
        slots = []
        for r in regimes:
            served = [
                (b, q) for b in range(1, DECODE_MAX_BSZ + 1) for q in range(1, MAX_QLEN + 1)
                if decode_slot_ok(b, q) and self._hot_serves(b, q, r)
            ]
            for key in (lambda s: (s[0] * s[1], s[0]), lambda s: (s[0], s[0] * s[1])):
                slot = (*max(served, key = key), r) if served else None
                if slot is not None and slot not in slots:
                    slots.append(slot)
        for b, q, r in sorted(slots, key = lambda s: -s[0] * s[1]):
            self._configure(b, q, True, r)

    def _rtc_decode_backend(self, q_len: int, causal: bool, block_rows: int = 16, regime: int = 0) -> str | None:
        """Return 'cuda', 'rdna', or None for the runtime-compiled quantized decode split kernel."""
        if not self.quant or self.qsa or self.per_query or self.hot is not None or regime == 3:
            return None
        from .triton_paged import _normalize_window
        wl, wr = _normalize_window(self.window_size)
        if not ROCM and cuda_paged.serves_decode(
            self.device, self.head_dim, self.k_bits, self.v_bits,
            q_len = q_len, n_q_heads = self.num_q_heads, n_kv_heads = self.num_kv_heads,
            page_size = PAGE_SIZE, causal = causal,
            window_left = wl, window_right = wr, softcap = float(self.softcap or 0.0),
        ):
            return "cuda"
        if ROCM and rdna_paged.serves_decode(
            self.device, self.head_dim, self.k_bits, self.v_bits, block_rows,
            q_len = q_len, n_q_heads = self.num_q_heads, n_kv_heads = self.num_kv_heads,
            page_size = PAGE_SIZE, causal = causal,
            window_left = wl, window_right = wr,
        ):
            return "rdna"
        return None

    def _dense_geometry(self, bsz: int, q_len: int, causal: bool = True, regime: int = 0):
        import triton
        from .triton_paged import decode_row_layout, decode_wide_config
        hd_pad = triton.next_power_of_2(self.head_dim)
        kvh = self.num_kv_heads
        wide = decode_wide_config(
            self.device, q_len, self.num_q_heads // kvh, hd_pad,
            self.k_bits, self.v_bits, self.softcap or 0.0,
            per_query = self.per_query, hot = (self.hot is not None or self.qsa),
        )
        if wide is not None:
            block_rows, h_blocks, block_n, split_warps, split_stages, target_mult, fp16_qk, fp16_pv = wide
        else:
            block_n, split_warps, split_stages = attn_decode_config(self.device, hd_pad)
            block_rows, h_blocks = decode_row_layout(q_len, self.num_q_heads // kvh, hd_pad)
            target_mult, fp16_qk, fp16_pv = 2, False, False
        rtc_backend = self._rtc_decode_backend(q_len, causal, block_rows, regime)
        if rtc_backend == "cuda":
            rows = q_len * (self.num_q_heads // kvh)
            block_n, block_rows = cuda_paged.TILE, cuda_paged.decode_rows(rows, self.head_dim)
            h_blocks = triton.cdiv(rows, block_rows)
            target_mult = cuda_paged.per_sm(self.device, block_rows, self.head_dim)
        programs = bsz * kvh * h_blocks
        target = target_mult * _get_sm_count(self.device)
        splits_cap = max(1, min(target // programs, 128))
        if rtc_backend == "rdna":
            block_n, splits_cap = rdna_paged.decode_geometry(
                self.device, self.head_dim, programs, _get_sm_count(self.device)
            )
        return hd_pad, block_n, split_warps, split_stages, block_rows, programs, splits_cap, fp16_qk, fp16_pv

    def _partial_sizes(self, bsz: int, q_len: int, regime: int) -> tuple[int, int]:
        if self.qsa and regime == 1:
            return self._qsa_partial_sizes(bsz * q_len)
        hd_pad, _, _, _, block_rows, programs, splits_cap, _, _ = self._dense_geometry(bsz, q_len, regime != 2, regime)
        return programs * splits_cap * block_rows * hd_pad, programs * splits_cap * block_rows * 2

    def _static_flat(self, tag: str, numel: int, cap: int, dtype: torch.dtype) -> torch.Tensor:
        return g_tensor_cache.get(self.device, (max(numel, cap),), dtype, tag)[:numel]

    def _static_r(self, tag: str, shape: tuple, r: int, dtype: torch.dtype) -> torch.Tensor:
        numel = math.prod(shape)
        cap = (numel // r) * max(r, self._cap_r)
        return g_tensor_cache.get(self.device, (cap,), dtype, tag)[:numel].view(shape)

    def _pointer_range_32(self) -> bool:
        """Whether the split kernels may assume 32-bit buffer offsets (AMD buffer loads): every
        allocation they address is under 2 GB. The caches (and QSA planes) are the only ones that
        can be larger; the rest are graph statics, partials and the block table"""
        if not ROCM or (self.qsa and getattr(self.qsa_layer, "sysmem", False)):
            return False
        caches = [self.cache_k, self.cache_v, self.k_scales, self.v_scales]
        if self.qsa:
            caches += [self.qsa_layer.raw_k, self.qsa_layer.pooled]
        return all(t.untyped_storage().nbytes() < 2 ** 31 for t in caches if isinstance(t, torch.Tensor))

    def _configure(self, bsz: int, q_len: int, causal: bool, regime: int):
        import triton
        from .triton_paged import (
            _HAS_GATHER,
            combine_subtiles,
            decode_row_layout,
            _paged_attn_decode_split_kernel,
            _paged_attn_decode_split_kernel_tree,
            _paged_attn_decode_combine_kernel,
            _paged_attn_decode_split_kernel_pq,
            _paged_attn_decode_combine_kernel_pq,
            _paged_kv_update_kernel,
            _normalize_window,
        )

        dev = self.device
        hd = self.head_dim
        qh, kvh = self.num_q_heads, self.num_kv_heads
        hd_pad, block_n, split_warps, split_stages, block_rows, programs, splits_cap, fp16_qk, fp16_pv = \
            self._dense_geometry(bsz, q_len, causal, regime)
        window_left, window_right = _normalize_window(self.window_size)

        cache_t = "*i32" if self.quant else "*fp16"
        # These pointers are whole allocations (cache tensors, graph statics, bucketed partials, the
        # generator's block table), so the 16-byte divisibility the JIT would infer holds
        cache_t += ":16"
        sig = {
            "q": "*fp16:16", "k_cache": cache_t, "v_cache": cache_t,
            "block_table": "*i32:16", "cache_seqlens": "*i32", "out": "*fp16:16",
            "partial_o": "*fp32:16", "partial_ml": "*fp32:16",
            "k_scales": "*fp16:16", "v_scales": "*fp16:16", "h32": "*fp16:16",
            "split_len": "i32", "num_pages_per_seq": "i32", "num_splits": "i32",
            "sinks": "*fp32",
        } | {n: "constexpr" for n in (
            "QCK", "QCV", "q_len", "kv_append_len", "n_q_heads", "n_kv_heads",
            "page_size", "head_dim", "HD_PAD", "scale", "CAUSAL", "WINDOW_LEFT", "WINDOW_RIGHT",
            "SOFTCAP", "FINAL", "HAS_SINKS", "BLOCK_ROWS", "BLOCK_N")}
        consts = dict(
            QCK = self.k_bits, QCV = self.v_bits,
            q_len = q_len, kv_append_len = q_len, n_q_heads = qh, n_kv_heads = kvh,
            page_size = PAGE_SIZE if self.hot is None else self.hot.block,
            head_dim = hd, HD_PAD = hd_pad, scale = float(self.sm_scale),
            CAUSAL = bool(causal), WINDOW_LEFT = window_left, WINDOW_RIGHT = window_right,
            SOFTCAP = float(self.softcap or 0.0), FINAL = False, HAS_SINKS = False,
            BLOCK_ROWS = block_rows, BLOCK_N = block_n,
        )
        split_kernel, combine_kernel = _paged_attn_decode_split_kernel, _paged_attn_decode_combine_kernel
        if regime == 3:
            split_kernel = _paged_attn_decode_split_kernel_tree
            sig = sig | {"tree_mask": "*i32", "pos_offsets": "*i32"}
        elif self.per_query:
            # Per-query forms: factored relative states + flipped fp16 bank, sinks per (row, head) in the combine
            rb = self.module.rel_bias
            d_rel = rb.d_rel
            d_rel_pad = max(16, triton.next_power_of_2(d_rel))
            if q_len > 1 and not _HAS_GATHER:
                raise BCKernelTooLarge("BC_Attention: factored rel_bias with q_len > 1 requires tl.gather")
            t_w = triton.next_power_of_2(block_n + max(q_len - 1, 0)) if q_len > 1 else 16
            if q_len > 1 and not ROCM:
                split_warps, split_stages = 8, 1
            split_kernel, combine_kernel = _paged_attn_decode_split_kernel_pq, _paged_attn_decode_combine_kernel_pq
            sig = sig | {
                "rel": "*fp16:16", "rel_bank": "*fp16:16",
                "SINK_ROWS": "constexpr", "REL_EXTENT": "constexpr",
                "D_REL": "constexpr", "D_REL_PAD": "constexpr", "T_W": "constexpr",
            }
            consts = consts | dict(
                SINK_ROWS = True, REL_EXTENT = rb.extent,
                D_REL = d_rel, D_REL_PAD = d_rel_pad, T_W = t_w,
            )
        else:
            sig = sig | {"FP16_QK": "constexpr", "FP16_PV": "constexpr"}
            consts = consts | dict(FP16_QK = fp16_qk, FP16_PV = fp16_pv)
        rtc_backend = self._rtc_decode_backend(q_len, causal, block_rows, regime)
        if rtc_backend == "cuda":
            k_split = cuda_paged.compile_decode(dev, consts)
            if k_split is None:
                return self._configure(bsz, q_len, causal, regime)
        elif rtc_backend == "rdna":
            k_split = rdna_paged.compile_decode(dev, consts)
            if k_split is None:
                return self._configure(bsz, q_len, causal, regime)
        else:
            k_split = _compile_kernel(dev, split_kernel, sig, consts, split_warps, split_stages,
                                      pointer_range_32 = self._pointer_range_32())

        sig_c = {
            "partial_o": "*fp32:16", "partial_ml": "*fp32:16", "out": "*fp16:16", "h32": "*fp16:16",
            "num_splits": "i32", "sinks": "*fp32",
        } | {n: "constexpr" for n in (
            "QCV", "HAS_SINKS", "q_len", "n_q_heads", "n_kv_heads", "head_dim", "HD_PAD", "V_DIM",
            "BLOCK_ROWS", "ROWS_SUB", "D_SUB")}
        rows_sub, d_sub = combine_subtiles(block_rows, hd_pad)
        consts_c = dict(
            QCV = self.v_bits, HAS_SINKS = self.sinks is not None, q_len = q_len,
            n_q_heads = qh, n_kv_heads = kvh, head_dim = hd, HD_PAD = hd_pad, V_DIM = self.v_head_dim,
            BLOCK_ROWS = block_rows, ROWS_SUB = rows_sub, D_SUB = d_sub,
        )
        if self.per_query or self.gate_mode in (2, 3):
            # A full output gate (gate_mode 2/3) is fused directly into the combine epilogue
            # (BC_Attention skips its separate mul_sigmoid launch). gate is gate_a[1] (mode 2)
            # or gate_b (mode 3), 16-byte aligned whenever (qh * hd) % 8 == 0
            combine_kernel = _paged_attn_decode_combine_kernel_pq
            gate_t = "*fp16:16" if (qh * hd) % 8 == 0 else "*fp16"
            sig_c = sig_c | {"SINK_ROWS": "constexpr", "gate": gate_t, "HAS_GATE": "constexpr"}
            consts_c = consts_c | dict(
                HAS_SINKS = True if self.per_query else (self.sinks is not None),
                SINK_ROWS = self.per_query,
                HAS_GATE = self.gate_mode in (2, 3),
            )
        k_combine = _compile_kernel(dev, combine_kernel, sig_c, consts_c, 4, 1, pointer_range_32 = ROCM)
        k_combine.grid_y = (block_rows // rows_sub) * (hd_pad // d_sub)

        k_update = None
        if not self.quant:
            # v is kv[1] at byte offset R * kvh * hd * 2: 16-byte aligned whenever hd % 8 == 0
            v_t = "*fp16:16" if hd % 8 == 0 else "*fp16"
            sig_u = {
                "k": "*fp16:16", "v": v_t, "k_cache": "*fp16:16", "v_cache": "*fp16:16",
                "block_table": "*i32:16", "cache_seqlens": "*i32", "num_pages_per_seq": "i32",
            } | {n: "constexpr" for n in (
                "kv_append_len", "n_kv_heads", "page_size", "head_dim", "BLOCK_D")}
            consts_u = dict(
                kv_append_len = q_len, n_kv_heads = kvh, page_size = PAGE_SIZE,
                head_dim = hd, BLOCK_D = triton.next_power_of_2(hd),
            )
            k_update = _compile_kernel(dev, _paged_kv_update_kernel, sig_u, consts_u, 2, 3,
                                       pointer_range_32 = self._pointer_range_32())

        # Static intermediates, shared between layers with the same shapes on the same device
        R = bsz * q_len
        gate_a = gate_b = None
        if self.gate_mode == 2:
            # Full gate: one (2, R, n) buffer; q is its first slice so the fused q+g mgemm can
            # write both halves in one pass
            gate_a = self._static_r("bca_qg", (2, R, qh * hd), R, torch.half)
            if (qh * hd) % 8 == 0:
                assert gate_a[1].data_ptr() % 16 == 0, "BC_Attention: gate slice must be 16-byte aligned"
            q = gate_a[0].view(bsz, q_len, qh, hd)
        else:
            q = self._static_r("bca_q", (bsz, q_len, qh, hd), R, torch.half)
            if self.gate_mode == 1:
                # Headwise gate: one fp16 value per head
                gate_a = self._static_r("bca_gh", (R, qh), R, torch.half)
            elif self.gate_mode == 3:
                gate_a = self._static_r("bca_qgi", (R, 2 * qh * hd), R, torch.half)
                gate_b = self._static_r("bca_g", (R, qh * hd), R, torch.half)
        kv = self._static_r("bca_kv", (2, R, kvh * hd), R, torch.half)
        if not self.quant:
            assert kv[0].data_ptr() % 16 == 0, "BC_Attention: k slice must be 16-byte aligned"
            if hd % 8 == 0:
                assert kv[1].data_ptr() % 16 == 0, "BC_Attention: v slice must be 16-byte aligned"
        # Attention output in o_proj's input layout: v_head_dim lanes per head (the combine
        # kernel drops the padded V lanes of an asymmetric module)
        o = self._static_r("bca_o", (bsz, q_len, qh, self.v_head_dim), R, torch.half)
        pn_o, pn_ml = self._partial_sizes(bsz, q_len, regime)
        partial_o = self._static_flat("bca_po", pn_o, self._cap_po, torch.float)
        partial_ml = self._static_flat("bca_ml", pn_ml, self._cap_ml, torch.float)

        # Padded hidden dim: zero-padded input staging and padded o_proj output. The pad columns
        # of xp are zeroed here and never written afterwards (the graph copies only the exact
        # hidden width into it). An fp16 gate or DSAIndexer also stages the input (static operand
        # for captured cublas nodes), without the padded output
        xp, yp = None, None
        if self.hidden_padded != self.hidden_size or self.g_weight is not None or self.qsa_dsa:
            xp = self._static_r("bca_xp", (R, self.hidden_padded), R, torch.half)
            xp.zero_()
        if self.hidden_padded != self.hidden_size:
            yp = self._static_r("bca_yp", (R, self.hidden_padded), R, self.o_dtype or torch.half)

        self.bc.configure_slot(
            bsz, q_len, regime,
            q, kv, o, partial_o, partial_ml,
            gate_a, gate_b,
            k_split, k_combine, k_update,
            block_n, splits_cap, programs,
            xp, yp,
        )

        if self.qsa:
            self._configure_qsa(bsz, q_len, regime)
        if self.hot is not None and self._hot_serves(bsz, q_len, regime):
            self._configure_hot(bsz, q_len, regime)

        if self.kv_conv or self.per_query:
            kvc = dyn = rel_st = rel = qsinks = None
            if self.kv_conv:
                kc = self.module.k_conv
                kvc = self._static_r("bca_kvc", (2, R, kvh * hd), R, torch.half)
                if kc.dynamic:
                    dyn = self._static_r("bca_dyn", (2, R, kc.num_heads * kc.kernel_size), R, torch.float)
            if self.per_query:
                rb = self.module.rel_bias
                rel_st = self._static_r("bca_relst", (R, qh * rb.d_rel), R, torch.half)
                qsinks = self._static_r("bca_qsinks", (R, qh), R, torch.float)
            self.bc.configure_slot_extras(bsz, q_len, regime, kvc, dyn, rel_st, rel, qsinks)

    # ---- QSA -----------------------------------------------------------------------------------

    def _qsa_sparse_geometry(self, rows: int):
        """Static selection/gather widths and the sparse split configuration; rows = bsz *
        q_len query rows (the gather kernel's batch axis)."""
        import triton
        idx = self.qsa_idx
        cr = idx.compress_ratio
        sel = idx.block_topk
        k_pad = -(-(sel * cr + cr - 1) // 32) * 32
        kp_pool = -(-sel // 32) * 32
        group = self.num_q_heads // self.num_kv_heads
        block_h = 16
        h_blocks = triton.cdiv(group, block_h)
        programs = rows * self.num_kv_heads * h_blocks
        block_n = 32
        target = 2 * _get_sm_count(self.device)
        splits = max(1, min(target // programs, -(-k_pad // (1 * block_n)), 128))
        per_split = -(-k_pad // splits)
        split_len = -(-per_split // block_n) * block_n
        return k_pad, kp_pool, block_h, h_blocks, programs, block_n, splits, split_len

    def _qsa_partial_sizes(self, rows: int):
        k_pad, kp_pool, block_h, h_blocks, programs, block_n, splits, split_len = \
            self._qsa_sparse_geometry(rows)
        return programs * splits * block_h * self.head_dim, programs * splits * block_h * 2

    def _configure_qsa(self, bsz: int, q_len: int, regime: int):
        import triton
        from .mla_triton import _mla_plane_update_kernel
        from .dsa_triton import _dsa_indexer_fewq_kernel, _dsa_pool_expand_kernel, fewq_grid_y
        from .qsa_triton import (
            _qsa_stage_kernel,
            _qsa_pool_update_kernel,
            _qsa_prep_kernel,
            _qsa_sparse_split_kernel,
            _dsa_layernorm_kernel,
        )
        from .triton_paged import _paged_attn_decode_combine_kernel, _paged_attn_decode_combine_kernel_pq, combine_subtiles

        dev = self.device
        idx = self.qsa_idx
        Hi, Di, cr = idx.n_heads, idx.head_dim, idx.compress_ratio
        R = bsz * q_len

        def sbuf(tag, *shape, dtype = torch.half):
            return self._static_r(tag, shape, R, dtype)

        pr32 = self._pointer_range_32()
        dsa_qin = dsa_knorm = None
        k_dsa_q_norm = k_dsa_k_norm = None
        if self.qsa_dsa:
            rotate_dims = 0
            qk = torch.empty((0,), dtype = torch.half, device = dev)
            q = sbuf("bca_qsa_q", R, Hi, Di)
            kraw = sbuf("bca_qsa_kraw", R, Di)
            dsa_knorm = sbuf("bca_dsa_knorm", R, Di)
            ln_sig = {
                "x_ptr": "*fp16:16", "w_ptr": "*fp16:16", "b_ptr": "*fp16:16",
                "y_ptr": "*fp16:16", "R": "i32",
            } | {n: "constexpr" for n in ("eps", "D", "BLOCK_D", "HAS_BIAS")}
            k_dsa_k_norm = _compile_kernel(
                dev, _dsa_layernorm_kernel, ln_sig,
                dict(eps = float(idx.k_norm.layernorm_eps), D = Di,
                     BLOCK_D = min(4096, triton.next_power_of_2(Di)),
                     HAS_BIAS = 1 if idx.k_norm.bias is not None else 0),
                2 if Di <= 256 else 4, 1, pointer_range_32 = ROCM,
            )
            k_stage = None
            k_raw_append = _compile_kernel(dev, _mla_plane_update_kernel,
                {"rows_new": "*fp16:16", "plane_cache": "*fp16:16", "block_table": "*i32:16",
                 "cache_seqlens": "*i32", "num_pages_per_seq": "i32", "append_len": "i32"}
                | {n: "constexpr" for n in ("page_size", "D", "DST_D", "DST_OFF")},
                dict(page_size = PAGE_SIZE, D = Di, DST_D = 0, DST_OFF = 0), 2, 2, pointer_range_32 = pr32)
            k_pool_update = None
            if regime == 1:
                dsa_qin = sbuf("bca_dsa_qin", R, self.hidden_size)
                k_dsa_q_norm = _compile_kernel(
                    dev, _dsa_layernorm_kernel, ln_sig,
                    dict(eps = float(idx.q_input_norm.layernorm_eps), D = self.hidden_size,
                         BLOCK_D = min(4096, triton.next_power_of_2(self.hidden_size)),
                         HAS_BIAS = 1 if idx.q_input_norm.bias is not None else 0),
                    8 if self.hidden_size >= 1024 else 4, 1, pointer_range_32 = ROCM,
                )
        else:
            rope = self.module.rope
            # The rotary width (sin/cos table width): the C++ side narrows the query rope view to
            # it and the pool kernel rotates its leading segment
            rotate_dims = 2 * rope.inv_freq.numel()

            qk = sbuf("bca_qsa_qk", R, (Hi + 1) * Di)
            q = sbuf("bca_qsa_q", R, Hi, Di)
            kraw = sbuf("bca_qsa_kraw", R, Di)

            fuse_prep = (
                os.environ.get("EXL3_QSA_FUSE_PREP", "1") != "0" and
                int(rope.rope_settings.rope_style) == 2
            )
            if fuse_prep:
                k_stage = _compile_kernel(dev, _qsa_prep_kernel,
                    {"qk": "*fp16:16", "q_norm_w": "*fp16:16", "k_norm_w": "*fp16:16",
                     "q_out": "*fp16:16", "raw_plane": "*fp16:16", "pool_plane": "*fp16:16",
                     "inv_freq": "*fp32:16", "block_table": "*i32:16", "cache_seqlens": "*i32",
                     "num_pages_per_row": "i32"}
                    | {n: "constexpr" for n in (
                        "page_size", "P", "H_i", "D", "ROPE_R", "attn_factor",
                        "q_eps", "k_eps", "Q_LEN", "HAS_Q")},
                    dict(page_size = PAGE_SIZE, P = cr, H_i = Hi, D = Di, ROPE_R = rotate_dims,
                         attn_factor = float(rope.attn_factor),
                         q_eps = float(idx.q_layernorm.rms_norm_eps),
                         k_eps = float(idx.k_layernorm.rms_norm_eps),
                         Q_LEN = q_len, HAS_Q = (regime == 1)),
                    2, 1, pointer_range_32 = pr32)
                k_raw_append = None
                k_pool_update = None
            else:
                k_stage = _compile_kernel(dev, _qsa_stage_kernel,
                    {"qk": "*fp16:16", "q_norm_w": "*fp16:16", "q_out": "*fp16:16", "k_out": "*fp16:16", "R": "i32"}
                    | {n: "constexpr" for n in ("eps", "H_i", "D")},
                    dict(eps = float(idx.q_layernorm.rms_norm_eps), H_i = Hi, D = Di), 2, 1, pointer_range_32 = ROCM)

                k_raw_append = _compile_kernel(dev, _mla_plane_update_kernel,
                    {"rows_new": "*fp16:16", "plane_cache": "*fp16:16", "block_table": "*i32:16",
                     "cache_seqlens": "*i32", "num_pages_per_seq": "i32", "append_len": "i32"}
                    | {n: "constexpr" for n in ("page_size", "D", "DST_D", "DST_OFF")},
                    dict(page_size = PAGE_SIZE, D = Di, DST_D = 0, DST_OFF = 0), 2, 2, pointer_range_32 = pr32)

                k_pool_update = _compile_kernel(dev, _qsa_pool_update_kernel,
                    {"raw_plane": "*fp16:16", "pool_plane": "*fp16:16", "k_norm_w": "*fp16:16",
                     "inv_freq": "*fp32:16", "block_table": "*i32:16", "cache_seqlens": "*i32",
                     "num_pages_per_row": "i32", "append_len": "i32"}
                    | {n: "constexpr" for n in (
                        "page_size", "P", "D", "ROPE_R", "attn_factor", "eps", "MAXPOOLS")},
                    dict(page_size = PAGE_SIZE, P = cr, D = Di, ROPE_R = rotate_dims,
                         attn_factor = float(rope.attn_factor),
                         eps = float(idx.k_layernorm.rms_norm_eps), MAXPOOLS = q_len // cr + 1), 2, 1,
                    pointer_range_32 = pr32)

        wts = scores = pool_idx = indices = dsa_arr = None
        k_fewq = k_expand = k_sp_split = k_sp_combine = None
        fewq_gy = splits = split_len = programs = 0
        if regime == 1:
            mr = 1 if bsz > 1 else 0
            bnd_t = "*i32:16" if mr else "i32"
            if mr:
                dsa_arr = g_tensor_cache.get(dev, (2, DECODE_MAX_BSZ), torch.int32, "bca_qsa_arr")
            k_pad, kp_pool, block_h, h_blocks, programs, block_n, splits, split_len = \
                self._qsa_sparse_geometry(R)
            wts = sbuf("bca_qsa_wts", R, Hi)
            if not self.qsa_dsa:
                wts.fill_(1.0)
            s_max = self.qsa_scores_cap
            if self.qsa_dynamic_scores:
                scores = None
            else:
                scores = sbuf("bca_qsa_scores", R, s_max, dtype = idx.SCORE_DTYPE)
                # The scoring kernel writes only [0, T); the graphed warmup top-k scans the full
                # static width, so the tail must hold -inf from this one-time fill (the captured
                # graph patches the top-k scan width to T afterwards; eager calls narrow it to T)
                scores.fill_(-float("inf"))
            pool_idx = sbuf("bca_qsa_pool_idx", R, kp_pool, dtype = torch.int32)
            indices = None if self.qsa_dsa else sbuf("bca_qsa_indices", R, k_pad, dtype = torch.int32)

            fewq_sig = {
                "q_idx": "*fp16:16", "w": "*fp16:16", "k_idx": "*fp16:16",
                "scores": "*fp32:16" if idx.SCORE_DTYPE == torch.float else "*fp16:16",
                "T": bnd_t, "R": "i32", "q_pos0": bnd_t,
                "bound_max": bnd_t, "block_table": "*i32:16", "num_pages_per_row": "i32",
                "S_stride": "i32",
            } | {n: "constexpr" for n in (
                "H_i", "H_pad", "D_i", "compress_rate", "scale", "BLOCK_N",
                "SEQ", "MULTIROW", "EPP", "DEBUG_BOUNDS", "DEBUG_PAGES")}
            fewq_consts = dict(
                H_i = Hi, H_pad = max(16, 1 << (Hi - 1).bit_length()), D_i = Di,
                compress_rate = cr, scale = float(idx.scale),
                SEQ = q_len, MULTIROW = mr, EPP = PAGE_SIZE // cr,
                DEBUG_BOUNDS = 0, DEBUG_PAGES = 0,
            )
            # Halve BLOCK_N until the key tile fits shared memory (e.g. Turing sm_75: 65536 B
            # without cp.async needs 64 instead of 128). The kernel grid-strides its tiles and
            # s_max is a multiple of 128, so every value in the ladder divides it evenly.
            k_fewq, fewq_block_n = _compile_kernel_ladder(
                dev, _dsa_indexer_fewq_kernel, fewq_sig, fewq_consts,
                "BLOCK_N", halving_ladder(128, 32), 8, 2, pointer_range_32 = pr32)
            fewq_gy = fewq_grid_y(dev, R, s_max // fewq_block_n)

            if not self.qsa_dsa:
                k_expand = _compile_kernel(dev, _dsa_pool_expand_kernel,
                    {"pool_idx": "*i32:16", "out": "*i32:16", "q_pos0": bnd_t}
                    | {n: "constexpr" for n in (
                        "P", "SEL", "K_pad", "KP_pool", "TAIL", "SEQ", "MULTIROW", "BLOCK")},
                    dict(P = cr, SEL = idx.block_topk, K_pad = k_pad, KP_pool = kp_pool,
                         TAIL = 1, SEQ = q_len, MULTIROW = mr, BLOCK = 256), 4, 1, pointer_range_32 = ROCM)

            # Quantized K/V: the gather reads the packed pages through the shared QC
            # loaders (scales + H32 appended to the runtime args, same as the dense slots)
            ct = "*i32:16" if self.quant else "*fp16:16"
            k_sp_split = _compile_kernel(dev, _qsa_sparse_split_kernel,
                {"q": "*fp16:16", "k_cache": ct, "v_cache": ct, "block_table": "*i32:16",
                 "indices": "*i32:16", "partial_o": "*fp32:16", "partial_ml": "*fp32:16",
                 "k_len": "i32", "num_pages_per_seq": "i32", "num_splits": "i32",
                 "split_len": "i32", "k_scales": "*fp16:16", "v_scales": "*fp16:16", "h32": "*fp16:16"}
                | {n: "constexpr" for n in (
                    "n_q_heads", "n_kv_heads", "page_size", "head_dim", "K_pad", "scale",
                    "BLOCK_H", "BLOCK_N", "PAGED", "QCK", "QCV", "FINAL", "SEQ")},
                dict(n_q_heads = self.num_q_heads, n_kv_heads = self.num_kv_heads,
                     page_size = PAGE_SIZE if self.hot is None else self.hot.block,
                     head_dim = self.head_dim, K_pad = k_pad,
                     scale = float(self.sm_scale), BLOCK_H = block_h, BLOCK_N = block_n,
                     PAGED = 1, QCK = self.k_bits, QCV = self.v_bits, FINAL = False, SEQ = q_len),
                _SPLIT_WARPS, _SPLIT_STAGES, pointer_range_32 = pr32)

            sp_rows_sub, sp_d_sub = combine_subtiles(block_h, self.head_dim)
            sp_sig_c = {
                "partial_o": "*fp32:16", "partial_ml": "*fp32:16", "out": "*fp16:16", "h32": "*fp16:16",
                "num_splits": "i32", "sinks": "*fp32",
            } | {n: "constexpr" for n in (
                "QCV", "HAS_SINKS", "q_len", "n_q_heads", "n_kv_heads", "head_dim", "HD_PAD", "V_DIM",
                "BLOCK_ROWS", "ROWS_SUB", "D_SUB")}
            # q_len 1: the sparse gather treats every query row as a batch (programs =
            # R * kv_heads * h_blocks), so the combine's output row is the batch index
            # alone -- compiling the true q_len here would scatter row r to row r * q_len
            sp_consts_c = dict(
                QCV = self.v_bits, HAS_SINKS = False, q_len = 1,
                n_q_heads = self.num_q_heads, n_kv_heads = self.num_kv_heads,
                head_dim = self.head_dim, HD_PAD = self.head_dim, V_DIM = self.v_head_dim,
                BLOCK_ROWS = block_h, ROWS_SUB = sp_rows_sub, D_SUB = sp_d_sub,
            )
            sp_combine_kernel = _paged_attn_decode_combine_kernel
            if self.gate_mode in (2, 3):
                sp_combine_kernel = _paged_attn_decode_combine_kernel_pq
                gate_t = "*fp16:16" if (self.num_q_heads * self.head_dim) % 8 == 0 else "*fp16"
                sp_sig_c = sp_sig_c | {"SINK_ROWS": "constexpr", "gate": gate_t, "HAS_GATE": "constexpr"}
                sp_consts_c = sp_consts_c | dict(SINK_ROWS = False, HAS_GATE = True)
            k_sp_combine = _compile_kernel(dev, sp_combine_kernel, sp_sig_c, sp_consts_c, 4, 1, pointer_range_32 = ROCM)
            k_sp_combine.grid_y = (block_h // sp_rows_sub) * (self.head_dim // sp_d_sub)

        self.bc.configure_slot_qsa(
            bsz, q_len, regime,
            qk, q, kraw,
            k_stage, k_raw_append, k_pool_update,
            rotate_dims,
            wts, scores, pool_idx, indices,
            k_fewq, k_expand, k_sp_split, k_sp_combine,
            fewq_gy, splits, split_len, programs,
            dsa_arr,
            dsa_qin, dsa_knorm, k_dsa_q_norm, k_dsa_k_norm,
            self.qsa_scores_cap if regime == 1 else 0,
        )

    # ---- Hot block cache (sysmem-offloaded QSA layer) ------------------------------------------

    def _hot_entries(self, bsz: int, q_len: int, regime: int) -> int:
        from .qsa_hot import step_entries
        return step_entries(bsz, q_len, regime == 1, self.qsa_threshold, self.qsa_kp_pool, self.hot.block)

    def _hot_serves(self, bsz: int, q_len: int, regime: int) -> bool:
        return bsz <= self.hot_vbt.shape[0] and 2 * self._hot_entries(bsz, q_len, regime) <= self.hot.num_slots

    def _configure_hot(self, bsz: int, q_len: int, regime: int):
        from .qsa_hot import (
            _qsa_hot_claim_kernel, _qsa_hot_fill_kernel, _qsa_hot_map_kernel,
            CLAIM_SIG, FILL_SIG, MAP_SIG, CLAIM_WARPS, FILL_WARPS,
            entry_consts, fill_consts, map_consts, entry_grid,
        )
        dev, hot, kp = self.device, self.hot, self.qsa_kp_pool
        sparse = regime == 1
        k_claim = _compile_kernel(dev, _qsa_hot_claim_kernel, CLAIM_SIG,
                                  entry_consts(hot, bsz, q_len, sparse, kp), CLAIM_WARPS, 1)
        k_fill = _compile_kernel(dev, _qsa_hot_fill_kernel, FILL_SIG, fill_consts(hot), FILL_WARPS, 1)
        k_map = _compile_kernel(dev, _qsa_hot_map_kernel, MAP_SIG,
                                map_consts(hot, bsz, q_len, sparse, kp, self.hot_vbt.shape[1]), CLAIM_WARPS, 1)
        gx, gy = entry_grid(bsz, q_len, sparse, self.qsa_threshold, kp, hot.block)
        fill_programs = min(self._hot_entries(bsz, q_len, regime), hot.num_slots)
        self.bc.configure_slot_hot(bsz, q_len, regime, k_claim, k_fill, k_map, gx, gy, fill_programs)

    def step(
        self,
        x: torch.Tensor,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        position: int,
        positions: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        inv_freq: torch.Tensor | None,
        causal: bool = True,
        host_seqlens: torch.Tensor | None = None,
        xk: torch.Tensor | None = None,
        xv: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
        conv_slots: torch.Tensor | None = None,
        conv_mode: int = 0,
        clip_positions: torch.Tensor | None = None,
        use_lora: bool = True,
        tree_mask: torch.Tensor | None = None,
        pos_offsets: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        bsz, q_len, _ = x.shape

        # QSA regime: dense below the sparse threshold (top-k cannot exclude anything there, so
        # dense attention is exact), gathered sparse above it. Sparse slots are decode-only;
        # other shapes fall back to the eager path, which maintains the planes identically
        regime, t_total = 0, 0
        if self.qsa:
            assert host_seqlens is not None, "BC_Attention: QSA step requires host seqlens"
            t_total = int(host_seqlens.max().item()) + q_len
            if t_total > self.qsa_threshold:
                if not causal or position_ids is not None or tree_mask is not None:
                    return None
                regime = 1
                if bsz == 1:
                    # The generator usually passes positions as a tensor and leaves the scalar at
                    # 0; the single-job scoring/expansion bounds consume the scalar
                    position = int(host_seqlens[0].item())
        if tree_mask is not None:
            if self.kv_conv or self.per_query or not causal:
                return None
            if pos_offsets is None:
                pos_offsets = torch.arange(q_len, dtype = torch.int32, device = x.device).unsqueeze(0).expand(bsz, q_len).contiguous()
            regime = 3
        elif self.kv_conv:
            # The conv mode picks the convolution kernel, so each mode has its own slots
            regime = conv_mode
        elif not causal and regime == 0:
            # Dedicated non-causal dense slot so bidirectional drafting (SoloSpec) and causal
            # verification at the same (bsz, q_len) keep separate captured graphs without thrashing
            regime = 2
        if self.hot is not None and not self._hot_serves(bsz, q_len, regime):
            return None

        # The captured graph freezes the inv_freq table geometry (table flag, stride, partial
        # head dim) and the causality of the attention kernels, so either changing means
        # reconfigure (in practice constant per model). Everything else that varies per call --
        # position source, block-table pointer/width, split configuration -- is a runtime
        # argument patched into the graph
        skey = (tuple(inv_freq.shape) if inv_freq is not None else None, causal)
        if self.slot_widths.get((bsz, q_len, regime), ...) != skey:
            try:
                self._configure(bsz, q_len, causal, regime)
            except BCKernelTooLarge:
                return None   # eager path sizes its own tiles
            self.slot_widths[(bsz, q_len, regime)] = skey
        # The decode kernels are compiled with 16-byte divisibility on their pointers (vectorized
        # loads); the block table is the only one bound per call rather than a whole static, and
        # the generator uploads it fresh each step. A caller passing a row slice of a device
        # table could break the assumption silently, so fail here instead
        assert block_table.data_ptr() % 16 == 0, \
            "BC_Attention: block_table must be 16-byte aligned (pass a whole tensor, not a sliced view)"
        qsa_scores = None
        if self.qsa and regime == 1 and self.qsa_dynamic_scores:
            t_scan = max(1, t_total // self.qsa_idx.compress_ratio)
            s_stride = min(self.qsa_scores_cap, max(128, 1 << (t_scan - 1).bit_length()))
            qsa_scores = torch.empty((bsz * q_len, s_stride), dtype = self.qsa_idx.SCORE_DTYPE, device = x.device)
        y = torch.empty((bsz, q_len, self.hidden_size), dtype = self.o_dtype, device = x.device)
        self.bc.run(bsz, q_len, x, y, cache_seqlens, block_table, position, positions,
                    position_ids, inv_freq, regime, t_total, xk, xv, conv_state, conv_slots, clip_positions,
                    use_lora = use_lora, qsa_scores = qsa_scores, tree_mask = tree_mask, pos_offsets = pos_offsets)
        return y


def _qsa_module_eligible(m):
    """QSA/DSA-indexer requirements (Qwen3.8-Flash-Next QSAIndexer and NemoChonk DSAIndexer).
    A module WITH an indexer must be fully armable or the BC path declines outright: an unarmed
    graph would let the key planes go stale under dense decode and poison later sparse selection."""
    from ..qsa_indexer import DSAIndexer
    idx = getattr(m, "qsa_indexer", None)
    if idx is None:
        return True
    common_ok = (
        _is_pow2(idx.head_dim) and
        PAGE_SIZE % idx.compress_ratio == 0 and
        # The gathered sparse kernels support none of these
        (m.sliding_window is None or m.sliding_window < 0) and not m.logit_softcapping and
        getattr(m, "sinks", None) is None
    )
    if not common_ok:
        return False
    if isinstance(idx, DSAIndexer):
        return (
            m.rope is None and
            idx.compress_ratio == 1 and
            m.hidden_size == m.q_proj.in_features and
            m.hidden_size % 8 == 0 and
            idx.head_dim % 8 == 0 and
            idx.q_input_norm.weight is not None and
            idx.k_norm.weight is not None and
            BCAttn._fp16_gate_weight(idx.wq_b) is not None and
            BCAttn._fp16_gate_weight(idx.wk) is not None and
            BCAttn._fp16_gate_weight(idx.weights_proj) is not None
        )
    p = getattr(idx, "index_qk_proj", None)
    # The rotary width is the sin/cos table width, 2 * len(inv_freq) (rope_settings.rotate_dims
    # is the rotation-section count, not a width)
    rd = 2 * m.rope.inv_freq.numel() if (m.rope is not None and m.rope.inv_freq is not None) else 0
    return (
        m.rope is not None and
        p is not None and p.quant_type == "exl3" and p.inner.bc is not None and
        p.inner.bias is None and
        getattr(p, "out_features_unpadded", p.out_features) == p.out_features ==
            (idx.n_heads + 1) * idx.head_dim and
        idx.q_layernorm.weight is not None and idx.k_layernorm.weight is not None and
        idx.q_layernorm.constant_bias == 1.0 and idx.k_layernorm.constant_bias == 1.0 and
        # The pool-update kernel splits rows into (rope lo, rope hi, pass) segments, each a
        # power-of-two tl.arange
        rd % 2 == 0 and 2 <= rd <= idx.head_dim and _is_pow2(rd // 2) and
        (idx.head_dim == rd or _is_pow2(idx.head_dim - rd)) and
        m.rope.rope_settings.rotate_dims == 1
    )


def _sink_weights(m):
    """Projected sinks (sink_proj): fp32 (q heads, hidden) weight and bias for the graph's row projection, one
    copy per module (kept in its bc_attn dict, which unload clears)"""
    w = m.bc_attn.get("sink_weights")
    if w is None:
        inner = m.sink_proj.inner
        n = m.num_q_heads
        w = m.bc_attn["sink_weights"] = (
            inner.weight[:, :n].T.float().contiguous(),
            inner.bias[..., :n].reshape(-1).float().contiguous() if inner.bias is not None else None,
        )
    return w


def split_form(x: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor) -> str:
    """The form of separate query, key and value inputs, by which graph instances are keyed: "stacked" for three
    consecutive slabs of one tensor (as a residual site hands over its mixes), which go through the sliced
    projection bundle, else "split". Same test as BC_Attention's"""
    n, sz = x.numel(), x.element_size()
    px = x.data_ptr()
    base = px - x.storage_offset() * sz
    stacked = (
        xk.numel() == n and xv.numel() == n and
        xk.data_ptr() == px + n * sz and xv.data_ptr() == px + 2 * n * sz and
        xk.data_ptr() - xk.storage_offset() * sz == base and xv.data_ptr() - xv.storage_offset() * sz == base
    )
    return "stacked" if stacked else "split"


def _inkling_stages_eligible(m, split_inputs: bool):
    """Requirements of the Inkling2-family stage groups: head clips, key / value convolutions, per-query
    logit terms, and separate query / key / value inputs"""
    from ..rel_bias import HeadClip
    from ..short_conv import CausalConv
    kc, vc = getattr(m, "k_conv", None), getattr(m, "v_conv", None)
    rb, sp = getattr(m, "rel_bias", None), getattr(m, "sink_proj", None)
    clip = isinstance(m.q_norm, HeadClip)
    plain = kc is None and rb is None and sp is None and not clip
    if plain:
        return not split_inputs
    return (
        # Clips take the place of the head norms and the rope stage they would run in
        (not clip or (isinstance(m.k_norm, HeadClip) and m.rope is None)) and
        (kc is None or (
            isinstance(kc, CausalConv) and isinstance(vc, CausalConv) and kc.weight is not None and
            kc.dynamic == vc.dynamic and kc.kernel_size == vc.kernel_size <= _CONV_MAX_K and
            kc.num_heads == vc.num_heads and not getattr(m, "use_k_as_v", False)
        )) and
        # The per-query kernels take the bias table and the sinks together
        (rb is None) == (sp is None) and
        (rb is None or (
            getattr(m, "sinks", None) is None and getattr(m, "qsa_indexer", None) is None and
            rb.proj.quant_type == "exl3" and rb.proj.inner.bc is not None and rb.proj.inner.bias is None and
            rb.proj.in_features == m.hidden_size and rb.proj.out_features == m.num_q_heads * rb.d_rel and
            getattr(rb, "proj_first", 0) == 0 and
            rb.d_rel <= 128 and rb.bank_rev is not None and
            sp.quant_type == "fp16" and sp.inner.weight.dtype == torch.half and sp.in_features == m.hidden_size
        )) and
        # Separate inputs go to separate projections, unpadded and unstaged
        (not split_inputs or (
            m.q_proj.in_features == m.hidden_size and
            all(p is not None and p.quant_type == "exl3" and p.inner.bc is not None for p in (m.k_proj, m.v_proj)) and
            (m.g_proj is None or BCAttn._fp16_gate_weight(m.g_proj) is None)
        ))
    )


def _module_eligible(m, split_inputs: bool = False):
    """Module-level requirements shared by the global-attention and SWA builders."""
    from ..rel_bias import HeadClip
    clip = isinstance(m.q_norm, HeadClip)
    return (
        bc_attn_enable and
        _qsa_module_eligible(m) and
        _inkling_stages_eligible(m, split_inputs) and
        # NoPE is supported: without head norms the rope stage is skipped; with head RMSNorm
        # (q_norm_tensor / k_norm_tensor checked below, unit constant_scale) BC_Attention runs
        # in-place rms_norm_gr on s.q4 and s.k4 directly
        (
            m.rope is not None or m.q_norm is None or clip or (
                getattr(m.q_norm, "constant_scale", 1.0) == 1.0 and
                getattr(m.k_norm, "constant_scale", 1.0) == 1.0
            )
        ) and
        # Gates: interleaved, full and headwise are all graphed; the headwise (always-fp16)
        # projection runs as a captured cublas gemm over the statically staged input, so it
        # needs a weight that passes the fp16-gate checks
        (not m.headwise_gate or BCAttn._fp16_gate_weight(m.g_proj) is not None) and
        (not getattr(m, "interleaved_gate", False) or m.head_dim % 8 == 0) and
        (not m.full_gate or m.g_proj is None or m.multi_qg is not None or
            (m.g_proj.quant_type == "exl3" and m.g_proj.inner.bc is not None) or
            BCAttn._fp16_gate_weight(m.g_proj) is not None) and
        (m.v_norm is None or (type(m.v_norm).__name__ == "RMSNorm" and not m.v_norm.span_heads)) and
        # Asymmetric V head dim (MiMo-V2): the combine kernel writes the trimmed V lanes into
        # the o_proj input directly; the gate stages and the QSA sparse kernels assume the full
        # head width, so those combinations stay on the eager path
        (getattr(m, "v_head_dim", m.head_dim) == m.head_dim or (
            m.g_proj is None and not getattr(m, "interleaved_gate", False) and
            getattr(m, "qsa_indexer", None) is None)) and
        # TP shards are eligible: the shard owns its split cache layers directly (the opaque cache
        # handle is resolved before bc_attn_step) and the output all-reduce runs after the captured
        # block returns. Span-heads norms stay declined (cross-rank norm inside the block)
        not getattr(m, "tp_span_heads_norm", False) and
        (m.q_norm is None or m.q_norm_tensor is not None or clip) and
        # Non-power-of-two head dims run zero-padded to the next power of two in the graph
        # kernels; quantized caches need 32-value groups
        m.head_dim <= 512 and m.head_dim % 8 == 0 and
        m.num_q_heads % m.num_kv_heads == 0 and
        # Padded dims: the projection inputs stage through a zero-padded static and the o_proj
        # output is trimmed, but the q/k/v/gate outputs and the o_proj input must be the exact
        # head dims (the attention statics are sized to them)
        all(p is None or getattr(p, "out_features_unpadded", None) in (None, p.out_features)
            for p in (m.q_proj, getattr(m, "k_proj", None), getattr(m, "v_proj", None),
                      getattr(m, "g_proj", None))) and
        (not hasattr(m.o_proj, "in_features_unpadded") or
            m.o_proj.in_features == m.o_proj.in_features_unpadded) and
        m.q_proj is not None and m.q_proj.quant_type == "exl3" and m.q_proj.inner.bc is not None and
        m.o_proj is not None and m.o_proj.quant_type == "exl3" and m.o_proj.inner.bc is not None and
        (m.multi_kv is not None or (
            m.k_proj is not None and m.k_proj.quant_type == "exl3" and m.k_proj.inner.bc is not None and
            (getattr(m, "use_k_as_v", False) or (
                m.v_proj is not None and m.v_proj.quant_type == "exl3" and m.v_proj.inner.bc is not None
            ))
        ))
    )


def step_extras(m, params: dict, bsz: int, seqlen: int) -> dict | None:
    """Per-call arguments of the Inkling2-family stages for BCAttn.step: the layer's conv tails, the batch's
    slots in them and the conv mode, and the query positions for log position scales. None when the step
    cannot take the graph path (convolutions without recurrent states)."""
    a = {}
    if getattr(m, "k_conv", None) is not None:
        rsg = params.get("recurrent_states")
        if not rsg:
            return None
        a["conv_state"] = m.k_conv.tails(params).buf
        a["conv_slots"] = get_for_device(params, "recurrent_slots", m.device)
        history = bool(params.get("recurrent_history"))
        a["conv_mode"] = 2 if history and params.get("recurrent_spec_step") else 1 if history else 0
    clips = [c for c in (m.q_norm, m.k_norm, getattr(getattr(m, "rel_bias", None), "clip", None))
             if getattr(c, "log_alpha", 0.0)]
    if clips:
        from ..rel_bias import query_positions_cached
        a["clip_positions"] = query_positions_cached(params, bsz, seqlen, torch.device(m.device))
    return a


def build_bc_swa(module, layer_state, split_inputs: bool = False):
    """Build a BCAttn over a sliding-window recurrent state: the per-slot fp16 K/V span pool
    viewed as a paged cache (state size is a multiple of the page size, so the geometry is fixed
    and each slot captures exactly once). Returns None when unsupported."""
    m = module
    k_states, v_states = layer_state.get_state_tensors()
    if not (
        _module_eligible(m, split_inputs) and
        getattr(m, "qsa_indexer", None) is None and
        k_states is not None and
        k_states.device == torch.device(m.device) and
        m.kv_state_size % PAGE_SIZE == 0
    ):
        _trace_build(m, None, "swa")
        return None
    k_pages = k_states.view(-1, PAGE_SIZE, m.num_kv_heads, m.head_dim)
    v_pages = v_states.view(-1, PAGE_SIZE, m.num_kv_heads, m.head_dim)
    bca = BCAttn(m, k_pages, v_pages)
    _trace_build(m, bca, "swa")
    return bca


def _hot_rows(hot, threshold: int, kp_pool: int) -> int:
    """Largest batch of single-token steps the hot block cache can serve in either regime."""
    from .qsa_hot import step_entries
    per_job = min(step_entries(1, 1, sparse, threshold, kp_pool, hot.block) for sparse in (False, True))
    return min(hot.num_slots // (2 * per_job), DECODE_MAX_BSZ)


def build_bc_attn(module, layer, split_inputs: bool = False):
    """Build a BCAttn for the module/cache-layer pair, or return None when the configuration
    is not supported (caller falls back to the dispatch path)."""
    from ...cache import CacheLayer_quant, CacheLayer_fp16
    from ...cache.qsa import QSAPlanes

    m = module
    qsa_idx = getattr(m, "qsa_indexer", None)
    if not (
        _module_eligible(m, split_inputs) and
        isinstance(layer, (CacheLayer_quant, CacheLayer_fp16)) and
        (not isinstance(layer, CacheLayer_quant) or (
            layer.compand_a == 0.0 and layer.qk is not None and
            layer.qk.device == torch.device(m.device)
        )) and
        (not isinstance(layer, CacheLayer_fp16) or (
            layer.k is not None and layer.k.device == torch.device(m.device)
        )) and
        # A QSA module needs the side planes on this layer (fp16 or quantized K/V)
        (qsa_idx is None or (
            isinstance(layer, QSAPlanes) and layer.raw_k is not None and
            layer.raw_k.device == torch.device(m.device)
        ))
    ):
        _trace_build(m, None, "attn")
        return None
    hot = layer.hot if (qsa_idx is not None and layer.sysmem and layer.hot is not None) else None
    if hot is not None and _hot_rows(hot, qsa_idx.sparse_threshold(), _qsa_kp_pool(qsa_idx.block_topk)) == 0:
        hot = None
    if isinstance(layer, CacheLayer_quant):
        bca = BCAttn(m, layer.qk, layer.qv, layer.sk, layer.sv, layer.k_bits, layer.v_bits,
                     qsa_layer = layer if qsa_idx is not None else None, hot = hot)
    else:
        bca = BCAttn(m, layer.k, layer.v,
                     qsa_layer = layer if qsa_idx is not None else None, hot = hot)
    _trace_build(m, bca, "attn")
    return bca
