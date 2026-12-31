import torch
from ...util.backend import ROCM, DSA_SPLIT_WARPS, DSA_MQA
from . import dsa_mqa
from ...util.device_copy import to_device

from ...ext import exllamav3_ext as ext
from ...constants import PAGE_SIZE
from ...util.tensor import g_tensor_cache
from .bc_attn import bc_attn_enable, _trace_build, _compile_kernel, _compile_kernel_ladder, _get_sm_count, _is_pow2, BCKernelTooLarge, \
    signature_to_ast, MAX_BSZ, MAX_QLEN
from .smem import halving_ladder


def mla_absorb_signature() -> tuple[dict, bool]:
    """Signature and pointer_range_32 flag for the AOT compile of _mla_absorb_kernel. Every pointer
    is tagged ":16" (all operands are whole allocations), and on HIP pointer_range_32 is set as well
    (all allocations are MB-scale statics/weights). The specializations compile to three different
    binaries on gfx1100/triton 3.7.1: bare is a 64 KB-LDS 277-spill variant that emits NaN/garbage
    (surfaced downstream as all-NaN logits and a "!!!!!" generation loop), divisibility-only is
    finite-but-wrong by up to ~0.4 in rare elements, and both attrs together are exact (32 KB, 41
    spills). test_mla.py's wide-NoPE graph-vs-dispatch case covers the shape."""
    sig = {"q": "*fp16:16", "w_uk_flat": "*fp16:16", "out": "*fp16:16", "R": "i32"}
    return sig, ROCM

"""
Graph-captured decode attention for MLA (BC_MLAttention): the whole decode block -- q
projections (direct or LoRA), the latent projection, kv_a norm + rope-key/rope-query staging,
partial RoPE, W_UK absorption, cache append and the absorbed flash-decoding kernels, W_UV
unfold and o_proj -- runs as one C++ call, captured as one CUDA graph per (bsz, q_len) slot
after a warmup run and replayed with only the input/output/seqlens/block-table/positions
pointers patched. The Triton kernels are the same ones the dispatch path JITs, compiled ahead
of time with the slot shapes baked as constexprs; the block-table width and split configuration
are runtime kernel arguments patched per call, so context growth never recaptures.

Follows bc_attn.py; shares its enable flag (EXL3_BC_ATTN=0 disables both). Unsupported
module/cache configurations fall back to the dispatch path by design (build_bc_mla returns
None); unexpected failures while building raise.
"""


class BCMLA:
    """Python-side owner of one ext.BC_MLAttention (per attention module and cache layer):
    collects the projection/norm/rope/cache/flat handles at construction and compiles +
    registers the per-slot kernels lazily."""

    def __init__(self, module, layer):
        from ...cache.mla import CacheLayer_MLA_quant

        self.module = module
        # module.device may be a plain string or int; normalize (torch.device is idempotent)
        self.device = torch.device(module.device)
        m = module

        self.num_q_heads = m.num_q_heads
        self.hidden_size = m.hidden_size
        self.kv_lora_rank = m.kv_lora_rank
        self.qk_rope_head_dim = m.qk_rope_head_dim
        self.qk_nope_head_dim = m.qk_nope_head_dim
        self.qk_head_dim = m.qk_head_dim
        self.v_head_dim = m.v_head_dim
        self.q_lora_rank = m.q_lora_rank or 0
        self.sm_scale = m.sm_scale
        self.o_dtype = m.o_proj.inner.default_out_dtype

        # Padded projection widths: the statics carry the projections' actual N, the staging and
        # absorb kernels read at the true offsets (Q_STRIDE/CKV_STRIDE)
        self.w_q = m.q_proj.out_features
        self.w_kv = m.kv_a_proj_with_mqa.out_features

        self.sysmem = bool(getattr(layer, "sysmem", False))
        self.dsa_block_h = 16
        self.quant = isinstance(layer, CacheLayer_MLA_quant)
        if self.quant:
            self.cache_ckv, self.cache_scales, self.cache_kpe, self.k_bits = layer.get_qc()
            from .triton_paged import _get_h32
            h32 = _get_h32(self.device)
        else:
            self.cache_ckv, self.cache_kpe = layer.k, layer.v
            self.cache_scales, self.k_bits = None, 0
            h32 = g_tensor_cache.get(self.device, (1,), torch.half, "bcm_dummy")
        self.h32 = h32

        # Hadamard scratch for the EXL3 GEMMs, sized for the widest input among them
        w = max(self.hidden_size, self.q_lora_rank, self.num_q_heads * self.v_head_dim)
        xh = g_tensor_cache.get(self.device, (MAX_BSZ * MAX_QLEN * w,), torch.half, "bcm_xh")

        # The staging kernel reads the norm weight as fp16; checkpoints usually store it bf16
        # (fp16-exact at weight magnitudes). The ext object keeps the converted copy alive
        kv_norm_w = m.kv_a_layernorm.weight.data.half().contiguous()

        # NoPE models (GLM5.3: qk_rope_head_dim 0) have no rope instance; the rope stages are
        # compiled out of the graph and the ext object gets inert placeholders
        rope = m.rope
        if rope is None or self.qk_rope_head_dim == 0:
            rope_inv_freq = torch.zeros((1,), dtype = torch.float, device = self.device)
            rope_style, attn_factor, rotate_dims = 0, 1.0, 0
        else:
            rope_inv_freq = rope.inv_freq
            rope_style = int(rope.rope_settings.rope_style)
            attn_factor = rope.attn_factor
            rotate_dims = rope.rope_settings.rotate_dims
        self.rope_inv_freq = rope_inv_freq
        self.bc = ext.BC_MLAttention(
            num_q_heads = self.num_q_heads,
            hidden_size = self.hidden_size,
            page_size = PAGE_SIZE,
            kv_lora_rank = self.kv_lora_rank,
            qk_rope_head_dim = self.qk_rope_head_dim,
            qk_nope_head_dim = self.qk_nope_head_dim,
            v_head_dim = self.v_head_dim,
            q_lora_rank = self.q_lora_rank,
            q_proj = m.q_proj.inner.bc,
            q_a_proj = m.q_a_proj.inner.bc if m.q_a_proj is not None else None,
            q_a_norm_w = m.q_a_layernorm.weight.data if m.q_a_proj is not None else None,
            kv_a_proj = m.kv_a_proj_with_mqa.inner.bc,
            o_proj = m.o_proj.inner.bc,
            kv_norm_w = kv_norm_w,
            norm_eps = m.norm_eps,
            inv_freq = rope_inv_freq,
            rope_style = rope_style,
            attn_factor = attn_factor,
            rotate_dims = rotate_dims,
            # The module zeroes the beta on its RoPE instance (the rope stage must not scale
            # k_pe, and only sees the q_pe slice anyway); the graph applies the full-query
            # scale as its own stage on q_full
            l4_scaling_beta = m.l4_beta,
            l4_scaling_original = m.l4_original,
            w_uk_flat = m.w_uk_flat,
            w_uv_flat = m.w_uv_flat,
            quant_cache = self.quant,
            cache_ckv = self.cache_ckv,
            cache_kpe = self.cache_kpe,
            cache_scales = self.cache_scales,
            xh = xh,
            h32 = h32,
        )

        # Layers with attention sinks or a sliding window (Hy4) run on the gathered kernels at any
        # context length: the module hands over the selection each step (its window or visible
        # prefix, or its own indexer's picks), so to the graph they are shared-indexer layers that
        # are always in the selection regime. The elementwise output gate is one more projection
        # of the block input, applied before o_proj
        self.gathered = m.key_sinks is not None or m.window > 0
        if self.gathered:
            self.indexer_mode = "shared"
            self.index_topk = m.window or m.index_topk
            self.index_kpool = 0
            self.cache_kidx = None
            self.k_pad = -(-self.index_topk // 32) * 32
            self.bc.set_indexer(
                mode = 2, wq_b = None, wk_w = None, k_norm_w = None, k_norm_b = None,
                weights_w = None, kidx = None,
                n_heads = m.index_n_heads, head_dim = m.index_head_dim, topk = self.index_topk,
            )
            self.sinks = m.sinks.float().contiguous() if m.sinks is not None else None
            self.bc.set_gathered(
                sinks = self.sinks,
                out_gate = m.out_gate.inner.bc if m.out_gate is not None else None,
            )
            self.slot_indices = {}
            self.configured = set()
            return

        # DSA lightning indexer (GLM-5.2). Full layers project/norm/rope/append keys every
        # step and score + select in the sparse regime; shared layers gather through an
        # externally produced index list (patched pointer). See mla_attention.h
        self.sinks = None
        self.indexer_mode = m.indexer_mode
        self.index_topk = m.index_topk
        # kpool (GLM5.3): the key plane packs [k || gate_scores] rows and selection runs over
        # pooled keys in a second plane; only full-indexer layers do kpool work
        self.index_kpool = m.index_kpool if m.indexer_mode == "full" else 0
        if m.indexer_mode == "full":
            self.cache_kidx = layer.get_idx()
            self.idx_norm_eps = m.idx_k_norm.layernorm_eps
            if self.index_kpool:
                self.cache_kpool = layer.get_pool()
                # the checkpoint gate weight is (D_i, hidden); hgemm consumes (in, out)
                self.idx_gate_w = m.idx_kpool_gate.data.T.contiguous()
            else:
                self.cache_kpool = self.idx_gate_w = None
            self.bc.set_indexer(
                mode = 1,
                wq_b = m.idx_wq_b.inner.bc,
                wk_w = m.idx_wk.inner.weight,
                k_norm_w = m.idx_k_norm.weight.data.half().contiguous(),
                k_norm_b = m.idx_k_norm.bias.data.half().contiguous(),
                weights_w = m.idx_weights.inner.weight,
                kidx = self.cache_kidx.view(-1, m.idx_plane_dim),
                n_heads = m.index_n_heads,
                head_dim = m.index_head_dim,
                topk = m.index_topk,
                kpool = self.index_kpool,
                kpool_tail = m.index_kpool_tail,
                gate_w = self.idx_gate_w,
                kpool_ape = m.idx_kpool_ape if self.index_kpool else None,
                kpool_plane = self.cache_kpool.view(-1, m.index_head_dim)
                    if self.index_kpool else None,
            )
        elif m.indexer_mode == "shared":
            self.cache_kidx = None
            self.bc.set_indexer(
                mode = 2, wq_b = None, wk_w = None, k_norm_w = None, k_norm_b = None,
                weights_w = None, kidx = None,
                n_heads = m.index_n_heads, head_dim = m.index_head_dim, topk = m.index_topk,
            )
        else:
            self.cache_kidx = None

        self.slot_indices = {}
        self.configured = set()

    def _pointer_range_32(self) -> bool:
        """ROCm: whether every cache/plane allocation addressed by the MLA/DSA kernels fits under 2 GB
        (enables 32-bit buffer loads/stores; statics and weights are always well under 2 GB)."""
        if not ROCM or self.sysmem:
            return False
        caches = (
            self.cache_ckv, self.cache_kpe, self.cache_scales,
            getattr(self, "cache_kidx", None), getattr(self, "cache_kpool", None),
        )
        return all(t.untyped_storage().nbytes() < 2 ** 31 for t in caches if isinstance(t, torch.Tensor))

    def _configure(self, bsz: int, q_len: int, regime: int):
        import triton
        from .mla_triton import (
            _mla_stage_kernel,
            _mla_absorb_kernel,
            _mla_kv_update_kernel,
            _mla_kv_quant_scatter_kernel,
            _mla_decode_split_kernel,
            _mla_decode_combine_kernel,
            _mla_unfold_kernel,
            mla_unfold_block_k,
        )

        dev = self.device
        m = self.module
        H = self.num_q_heads
        D_c, D_r = self.kv_lora_rank, self.qk_rope_head_dim
        D_nope, D_v, QK = self.qk_nope_head_dim, self.v_head_dim, self.qk_head_dim
        R = bsz * q_len
        pr32 = self._pointer_range_32()

        k_stage = _compile_kernel(dev, _mla_stage_kernel,
            {n: "*fp16:16" for n in ("q_full", "ckv_kpe", "kv_norm_w", "q_pe", "ckv", "kpe")}
            | {n: "constexpr" for n in (
                "eps", "n_q_heads", "QK_DIM", "Q_STRIDE", "CKV_STRIDE", "D_nope", "D_c", "D_r", "BLOCK_H")},
            dict(eps = float(m.norm_eps), n_q_heads = H, QK_DIM = QK, Q_STRIDE = self.w_q,
                 CKV_STRIDE = self.w_kv, D_nope = D_nope, D_c = D_c, D_r = D_r, BLOCK_H = 8),
            4, 2, pointer_range_32 = ROCM)

        absorb_bm = min(64, triton.next_power_of_2(max(R, 16)))
        _absorb_sig, _absorb_range = mla_absorb_signature()
        # pointer_range_32 is part of the compile contract -- see mla_absorb_signature()
        k_absorb = _compile_kernel(dev, _mla_absorb_kernel,
            _absorb_sig
            | {n: "constexpr" for n in (
                "n_q_heads", "QK_DIM", "Q_STRIDE", "D_nope", "NOPE_PAD", "D_c", "BLOCK_M", "BLOCK_N", "BLOCK_K")},
            dict(n_q_heads = H, QK_DIM = QK, Q_STRIDE = self.w_q, D_nope = D_nope,
                 NOPE_PAD = triton.next_power_of_2(D_nope), D_c = D_c,
                 BLOCK_M = absorb_bm, BLOCK_N = 128, BLOCK_K = 64),
            4, 2,
            pointer_range_32 = _absorb_range)

        if self.quant:
            groups = D_c // 32
            w_tot = groups * self.k_bits
            k_append = _compile_kernel(dev, _mla_kv_quant_scatter_kernel,
                {"tmp_q": "*i32:16", "tmp_s": "*fp16:16", "kpe_new": "*fp16:16", "qk": "*i32:16",
                 "sk": "*fp16:16", "kpe_cache": "*fp16:16", "block_table": "*i32:16",
                 "cache_seqlens": "*i32", "num_pages_per_seq": "i32", "append_len": "i32"}
                | {n: "constexpr" for n in ("page_size", "W_TOT", "W_PAD", "N_G", "D_r")},
                dict(page_size = PAGE_SIZE, W_TOT = w_tot,
                     W_PAD = triton.next_power_of_2(w_tot), N_G = groups, D_r = D_r),
                2, 2, pointer_range_32 = pr32)
        else:
            k_append = _compile_kernel(dev, _mla_kv_update_kernel,
                {"ckv_new": "*fp16:16", "kpe_new": "*fp16:16", "ckv_cache": "*fp16:16",
                 "kpe_cache": "*fp16:16", "block_table": "*i32:16", "cache_seqlens": "*i32",
                 "num_pages_per_seq": "i32", "append_len": "i32"}
                | {n: "constexpr" for n in ("page_size", "D_c", "D_r")},
                dict(page_size = PAGE_SIZE, D_c = D_c, D_r = D_r),
                4, 2, pointer_range_32 = pr32)

        # Same tuning as the dispatch wrapper (mla_attn_triton_decode)
        block_m = triton.next_power_of_2(q_len)
        block_h = max(16 // block_m, 1)
        block_h = min(block_h, max(1, triton.next_power_of_2(H)))
        block_rows = block_m * block_h
        block_n = 64 if self.quant else (32 if D_c <= 512 else 16)
        n_warps = 8 if self.quant else 4
        n_stages = 1 if self.quant else 3
        h_blocks = triton.cdiv(H, block_h)
        programs = bsz * h_blocks

        # The live split count and length are runtime arguments derived from the block-table
        # bound per call (patched into the graph); the grid is sized to the cap. FINAL = False:
        # the combine pass always runs, so the split count can vary freely at replay
        target = 2 * _get_sm_count(dev)
        splits_cap = max(1, min(target // programs, 128))

        # A gathered layer never runs the dense flash-decoding pair
        dense = not self.gathered
        cache_t = "*i32:16" if self.quant else "*fp16:16"
        k_split = dense and _compile_kernel(dev, _mla_decode_split_kernel,
            {"q_lat": "*fp16:16", "q_pe": "*fp16:16", "ckv_cache": cache_t, "kpe_cache": "*fp16:16",
             "ckv_scales": "*fp16:16", "h32": "*fp16:16", "block_table": "*i32:16",
             "cache_seqlens": "*i32", "out": "*fp16:16", "partial_o": "*fp32:16",
             "partial_ml": "*fp32:16", "split_len": "i32", "num_pages_per_seq": "i32",
             "num_splits": "i32"}
            | {n: "constexpr" for n in (
                "QC", "QC_TRANS", "Q_PE_TM", "bsz", "q_len", "pre_appended_len", "n_q_heads",
                "page_size", "D_c", "D_r", "scale", "CAUSAL", "FINAL",
                "BLOCK_M", "BLOCK_H", "BLOCK_ROWS", "BLOCK_N")},
            dict(QC = self.k_bits, QC_TRANS = True, Q_PE_TM = True, bsz = bsz, q_len = q_len,
                 pre_appended_len = q_len, n_q_heads = H, page_size = PAGE_SIZE, D_c = D_c,
                 D_r = D_r, scale = float(self.sm_scale), CAUSAL = True, FINAL = False,
                 BLOCK_M = block_m, BLOCK_H = block_h, BLOCK_ROWS = block_rows,
                 BLOCK_N = block_n),
            n_warps, n_stages, pointer_range_32 = pr32) or None

        combine_bd = min(64, D_c)
        k_combine = dense and _compile_kernel(dev, _mla_decode_combine_kernel,
            {"partial_o": "*fp32:16", "partial_ml": "*fp32:16", "out": "*fp16:16", "h32": "*fp16:16",
             "num_splits": "i32"}
            | {n: "constexpr" for n in (
                "QC", "bsz", "q_len", "n_q_heads", "D_c", "BLOCK_M", "BLOCK_H", "BLOCK_ROWS", "BLOCK_D")},
            dict(QC = self.k_bits, bsz = bsz, q_len = q_len, n_q_heads = H, D_c = D_c,
                 BLOCK_M = block_m, BLOCK_H = block_h, BLOCK_ROWS = block_rows, BLOCK_D = combine_bd),
            4, 1, pointer_range_32 = ROCM) or None

        unfold_bm = min(64, triton.next_power_of_2(max(R, 16)))
        k_unfold = _compile_kernel(dev, _mla_unfold_kernel,
            {"o_lat": "*fp16:16", "w_uv_flat": "*fp16:16", "out": "*fp16:16", "R": "i32"}
            | {n: "constexpr" for n in ("n_q_heads", "D_c", "D_v", "BLOCK_M", "BLOCK_K")},
            dict(n_q_heads = H, D_c = D_c, D_v = D_v, BLOCK_M = unfold_bm,
                 BLOCK_K = mla_unfold_block_k(dev, H, D_c, D_v, unfold_bm)),
            4, 2, pointer_range_32 = ROCM)

        # Static intermediates, shared between layers on the same device: each tag allocates once
        # at the fixed max slot capacity and every (bsz, q_len) slot slices its view from it.
        max_r = MAX_QLEN if self.index_kpool else MAX_BSZ * MAX_QLEN
        def sbuf(tag, *shape, dtype = torch.half):
            n = 1
            for s in shape: n *= s
            cap = (n // R) * max(R, max_r)
            return g_tensor_cache.get(dev, (cap,), dtype, tag)[:n].view(*shape)
        q_full = sbuf("bcm_qfull", R, self.w_q)
        q_a = sbuf("bcm_qa", R, self.q_lora_rank) if self.q_lora_rank else None
        ckv_kpe = sbuf("bcm_ckvkpe", R, self.w_kv)
        ckv = sbuf("bcm_ckv", R, D_c)
        kpe = sbuf("bcm_kpe", R, D_r)
        q_pe = sbuf("bcm_qpe", R, H, D_r)
        q_lat = sbuf("bcm_qlat", H, R, D_c)
        o_lat = sbuf("bcm_olat", H, R, D_c)
        o = sbuf("bcm_o", R, H * D_v)
        if dense:
            def _mla_po(b, ql):
                bm = triton.next_power_of_2(ql)
                bh = min(max(16 // bm, 1), max(1, triton.next_power_of_2(H)))
                pr = b * triton.cdiv(H, bh)
                return pr * max(1, min(target // pr, 128)) * bm * bh
            max_b = 1 if self.index_kpool else MAX_BSZ
            p_cur = programs * splits_cap * block_rows
            p_cap = max(p_cur, *(_mla_po(b, ql) for b, ql in ((1, 1), (1, MAX_QLEN), (max_b, 1), (max_b, MAX_QLEN))))
            partial_o = g_tensor_cache.get(dev, (p_cap * D_c,), torch.float, "bcm_po")[:p_cur * D_c]
            partial_ml = g_tensor_cache.get(dev, (p_cap * 2,), torch.float, "bcm_ml")[:p_cur * 2]
        else:
            partial_o = g_tensor_cache.get(dev, (1,), torch.float, "bcm_po")
            partial_ml = g_tensor_cache.get(dev, (1,), torch.float, "bcm_ml")
        if self.quant:
            qtmp = sbuf("bcm_qtmp", R, D_c // 32 * self.k_bits, dtype = torch.int)
            stmp = sbuf("bcm_stmp", R, D_c // 32)
        else:
            qtmp = stmp = None

        self.bc.configure_slot(
            bsz, q_len, regime,
            q_full, q_a, ckv_kpe, ckv, kpe, q_pe, q_lat, o_lat, o, partial_o, partial_ml,
            qtmp, stmp,
            k_stage, k_absorb, k_append, k_split, k_combine, k_unfold,
            block_n, splits_cap, programs,
            triton.cdiv(R, absorb_bm), D_c // 128, triton.cdiv(R, unfold_bm),
        )

        if self.indexer_mode is not None:
            self._configure_dsa(bsz, q_len, regime)
        if m.out_gate is not None:
            self.bc.configure_slot_gate(bsz, q_len, regime, sbuf("bcm_gate", R, H * D_v))

    def _configure_dsa(self, bsz: int, q_len: int, regime: int):
        from .mla_triton import (
            _mla_idx_norm_kernel,
            _mla_plane_update_kernel,
        )
        from .dsa_triton import (
            _dsa_indexer_fewq_kernel,
            fewq_grid_y,
            _dsa_attn_split_kernel,
            _dsa_attn_combine_kernel,
        )

        dev = self.device
        m = self.module
        H = self.num_q_heads
        D_c, D_r = self.kv_lora_rank, self.qk_rope_head_dim
        R = bsz * q_len
        R_pad = max(R, 8)   # cuBLASLt picks a ~13x slower kernel below M = 8 (bc_dsa pattern)
        max_r = MAX_QLEN if self.index_kpool else MAX_BSZ * MAX_QLEN
        max_r_pad = max(max_r, 8)
        full = self.indexer_mode == "full"
        BLOCK_H = 16
        hb = -(-H // BLOCK_H)
        # kpool: selection picks topk/P pools, expansion emits raw indices plus up to P-1
        # tail tokens per query row
        P = self.index_kpool
        if P:
            sel = self.index_topk // P
            kp = -(-(sel * P + (P - 1 if m.index_kpool_tail else 0)) // 32) * 32
            kp_pool = -(-sel // 32) * 32
        else:
            sel = kp_pool = 0
            kp = -(-self.index_topk // 32) * 32

        def sbuf(tag, *shape, dtype = torch.half, r = R, cap_r = max_r):
            n = 1
            for s in shape: n *= s
            cap = (n // r) * max(r, cap_r)
            return g_tensor_cache.get(dev, (cap,), dtype, tag)[:n].view(*shape)

        k_idx_norm = k_plane_append = k_fewq = None
        x_st = kidx = kidx_n = qidx = wts = scores = None
        fewq_gy = 0
        pr32 = self._pointer_range_32()
        if full:
            Hi, Di = m.index_n_heads, m.index_head_dim
            x_st = sbuf("bcm_xst", R_pad, self.hidden_size, r = R_pad, cap_r = max_r_pad)
            x_st.zero_()
            kidx = sbuf("bcm_kidxr", R_pad, Di, r = R_pad, cap_r = max_r_pad)
            kidx_n = sbuf("bcm_kidxn", R, Di)
            k_idx_norm = _compile_kernel(dev, _mla_idx_norm_kernel,
                {"k_raw": "*fp16:16", "w": "*fp16:16", "b": "*fp16:16", "k_out": "*fp16:16", "R": "i32"}
                | {n: "constexpr" for n in ("eps", "D")},
                dict(eps = float(self.idx_norm_eps), D = Di), 2, 1, pointer_range_32 = ROCM)
            plane_sig = {"rows_new": "*fp16:16", "plane_cache": "*fp16:16", "block_table": "*i32:16",
                 "cache_seqlens": "*i32", "num_pages_per_seq": "i32", "append_len": "i32"} \
                | {n: "constexpr" for n in ("page_size", "D", "DST_D", "DST_OFF")}
            k_plane_append = _compile_kernel(dev, _mla_plane_update_kernel, plane_sig,
                dict(page_size = PAGE_SIZE, D = Di,
                     DST_D = 2 * Di if P else 0, DST_OFF = 0), 2, 2, pointer_range_32 = pr32)

        gidx = pool_idx = None
        k_gate_append = k_pool_update = k_pool_expand = None
        if full and P:
            from .dsa_triton import _dsa_pool_update_kernel
            gidx = sbuf("bcm_gidx", R_pad, Di, r = R_pad, cap_r = max_r_pad)
            gidx.zero_()
            k_gate_append = _compile_kernel(dev, _mla_plane_update_kernel, plane_sig,
                dict(page_size = PAGE_SIZE, D = Di, DST_D = 2 * Di, DST_OFF = Di), 2, 2,
                pointer_range_32 = pr32)
            k_pool_update = _compile_kernel(dev, _dsa_pool_update_kernel,
                {"plane": "*fp16:16", "pool_plane": "*fp16:16", "ape": "*fp32:16",
                 "block_table": "*i32:16", "cache_seqlens": "*i32",
                 "num_pages_per_row": "i32", "append_len": "i32"}
                | {n: "constexpr" for n in ("page_size", "P", "D", "MAXPOOLS")},
                dict(page_size = PAGE_SIZE, P = P, D = Di, MAXPOOLS = q_len // P + 1), 2, 1,
                pointer_range_32 = pr32)

        indices = dsa_arr = ws_ml = ws_acc = None
        k_dsa_split = k_dsa_combine = None
        N_SPLITS = 0
        if regime >= 1:
            if full:
                Hi, Di = m.index_n_heads, m.index_head_dim
                qidx = sbuf("bcm_qidx", R, Hi * Di)
                wts = sbuf("bcm_wts", R_pad, Hi, r = R_pad, cap_r = max_r_pad)
                wts.zero_()
                # Scoring covers the full plane capacity every step (bounds written -inf in
                # kernel), so no stale scores survive from longer contexts
                if P:
                    # Pool capacity padded up to the tile width: tiles past T retire and the
                    # store mask covers the pad, so the -inf fill survives in the tail
                    cap = self.cache_kpool.view(-1, Di).shape[0]
                    s_max = -(-cap // 128) * 128
                else:
                    s_max = self.cache_kidx.view(-1, Di).shape[0]
                    assert s_max % 128 == 0
                scores = sbuf("bcm_scores", R, s_max)
                # The scoring kernel writes only [0, T); the warmup top-k scans the full
                # static width, so the tail must hold -inf from this one-time fill (the
                # captured graph patches the top-k scan width to T afterwards)
                scores.fill_(-float("inf"))
                # Batched slots score in MULTIROW mode: T / q_pos0 / bound_max are per-job
                # device pointers into the seq-state array, the block table one row per job
                mr = 1 if bsz > 1 else 0
                bnd_t = "*i32:16" if mr else "i32"
                sig = {
                    "q_idx": "*fp16:16", "w": "*fp16:16", "k_idx": "*fp16:16",
                    "scores": "*fp16:16", "T": bnd_t, "R": "i32", "q_pos0": bnd_t,
                    "bound_max": bnd_t, "block_table": "*i32:16", "num_pages_per_row": "i32",
                } | {n: "constexpr" for n in (
                    "H_i", "H_pad", "D_i", "S_stride", "compress_rate", "scale", "BLOCK_N",
                    "SEQ", "MULTIROW", "EPP", "DEBUG_BOUNDS", "DEBUG_PAGES")}
                consts = dict(
                    H_i = Hi, H_pad = max(16, 1 << (Hi - 1).bit_length()), D_i = Di,
                    S_stride = s_max, compress_rate = P if P else 1,
                    scale = Di ** -0.5 * Hi ** -0.5,
                    SEQ = q_len, MULTIROW = mr, EPP = PAGE_SIZE // P if P else PAGE_SIZE,
                    DEBUG_BOUNDS = 0, DEBUG_PAGES = 0,
                )
                k_fewq, fewq_block_n = _compile_kernel_ladder(
                    dev, _dsa_indexer_fewq_kernel, sig, consts,
                    "BLOCK_N", halving_ladder(128, 32), 8, 2, pointer_range_32 = pr32)
                fewq_gy = fewq_grid_y(dev, R, s_max // fewq_block_n)

            # The indices static is deliberately SHARED between layers (one tag): layers run
            # in order on one stream, so a full layer's selection is in place when its shared
            # consumers gather through it, exactly like the eager params flow
            indices = sbuf("bcm_dsa_idx", R, kp, dtype = torch.int32)
            if full and P:
                from .dsa_triton import _dsa_pool_expand_kernel
                pool_idx = sbuf("bcm_pool_idx", R, kp_pool, dtype = torch.int32)
                k_pool_expand = _compile_kernel(dev, _dsa_pool_expand_kernel,
                    {"pool_idx": "*i32:16", "out": "*i32:16", "q_pos0": "i32"}
                    | {n: "constexpr" for n in (
                        "P", "SEL", "K_pad", "KP_pool", "TAIL", "SEQ", "MULTIROW", "BLOCK")},
                    dict(P = P, SEL = sel, K_pad = kp, KP_pool = kp_pool,
                         TAIL = 1 if m.index_kpool_tail else 0, SEQ = q_len,
                         MULTIROW = 0, BLOCK = 256), 4, 1, pointer_range_32 = ROCM)
            if bsz > 1:
                dsa_arr = g_tensor_cache.get(dev, (2, MAX_BSZ), torch.int32, "bcm_dsa_arr")

            # Packed latent cache: the gather kernel reads the int32 pages through the
            # shared QC loaders (scales + H32 appended to the runtime args)
            sig_s = {
                "q": "*fp16:16", "ring": "*fp16:16", "kv_chunk": "*fp16:16",
                "pool_c": "*i32:16" if self.quant else "*fp16:16", "pool_r": "*fp16:16",
                "block_table": "*i32:16",
                "indices": "*i32:16", "ws_ml": "*fp32:16", "ws_acc": "*fp32:16",
                "k_len": "i32", "win_len": "i32", "pool_len": "i32",
                "num_pages_per_row": "i32", "q_pos0": "i32", "win_floor": "i32",
                "ring_beg": "i32", "slot_ids": "i32", "ring_stride": "i32",
                "pool_s": "*fp16:16", "h32": "*fp16:16",
            } | {n: "constexpr" for n in (
                "H", "page_size", "D_c", "D_c_pad", "D_r", "K_pad", "compress_rate", "scale",
                "HAS_WINDOW", "DENSE_POOL", "BLOCK_H", "BLOCK_N", "BLOCK_W", "SEQ",
                "MULTIROW", "DEBUG_BOUNDS", "DEBUG_PAGES", "Q_SPLIT", "OUT_LATENT", "QC")}
            sig_c = {
                "ws_ml": "*fp32:16", "ws_acc": "*fp32:16", "sinks": "*fp32:16",
                "derot_inv_freq": "*fp32:16",
                "out": "*fp16:16", "q_pos0": "i32", "R": "i32", "n_splits": "i32",
                "h32": "*fp16:16",
            } | {n: "constexpr" for n in (
                "H", "D_c", "D_r", "HAS_SINKS", "DEROTATE", "HPG", "BLOCK_H", "BLOCK_D",
                "SEQ", "MULTIROW", "OUT_LATENT", "QC")}

            use_sysmem_h32 = regime == 1 and self.sysmem and H >= 32
            if use_sysmem_h32:
                # Host-backed pools bypass GPU L2: merge 32 heads into one head-block when shared
                # memory fits so each split halves its PCIe cache reads without changing math.
                # Skip the ROCm MQA decode kernel here (it splits D_c into two BD=256 blocks that
                # each re-read the full key latent over PCIe).
                dsa_ladder = ((32, 32, 2), (32, 32, 1), (16, 32, 2))
            else:
                dsa_ladder = ((16, 32, 2),)
            mqa_probe = dsa_mqa.decode_eligible(dict(
                H = H, D_c = D_c, D_r = D_r, BLOCK_H = dsa_mqa.DECODE_BLOCK_H,
                HAS_WINDOW = False, Q_SPLIT = 1, OUT_LATENT = 1,
                QC = self.k_bits if self.quant else 0,
            )) if (DSA_MQA and not use_sysmem_h32) else None
            if mqa_probe is not None:
                dsa_ladder = ((dsa_mqa.DECODE_BLOCK_H, dsa_mqa.DECODE_BLOCK_N, 1),) + dsa_ladder

            split_pr32 = ROCM if regime == 2 else pr32
            for idx_cfg, (bh, bn, ns) in enumerate(dsa_ladder):
                consts_s = dict(
                    H = H, page_size = PAGE_SIZE, D_c = D_c,
                    D_c_pad = 1 << (D_c - 1).bit_length(), D_r = D_r, K_pad = kp,
                    compress_rate = 1, scale = float(self.sm_scale),
                    HAS_WINDOW = False, DENSE_POOL = False,
                    BLOCK_H = bh, BLOCK_N = bn, BLOCK_W = 16,
                    # MULTIROW under Q_SPLIT only routes each job to its own block-table row;
                    # the per-job state args stay scalar (causality lives in the selection)
                    SEQ = q_len, MULTIROW = 1 if bsz > 1 else 0,
                    DEBUG_BOUNDS = 0, DEBUG_PAGES = 0,
                    Q_SPLIT = 1, OUT_LATENT = 1,
                    QC = self.k_bits if self.quant else 0,
                )
                consts_c = dict(
                    H = H, D_c = D_c, D_r = D_r, HAS_SINKS = self.sinks is not None, DEROTATE = False,
                    HPG = 0, BLOCK_H = bh, BLOCK_D = 128,
                    SEQ = 1, MULTIROW = 0, OUT_LATENT = 1,
                    QC = self.k_bits if self.quant else 0,
                )
                try:
                    mqa = mqa_probe if (idx_cfg == 0 and mqa_probe is not None) else None
                    if mqa is not None:
                        sig_mqa = sig_s | {n: "constexpr" for n in ("HP", "BD", "KC", "KSTAGES")}
                        k_dsa_split = _compile_kernel(
                            dev, dsa_mqa._dsa_decode_mqa_kernel, sig_mqa,
                            dsa_mqa.decode_consts(consts_s, mqa), dsa_mqa.DECODE_WARPS, 1,
                            pointer_range_32 = split_pr32,
                        )
                    else:
                        # ROCm: 8 warps spill far less to scratch on these parts
                        k_dsa_split = _compile_kernel(dev, _dsa_attn_split_kernel, sig_s, consts_s, DSA_SPLIT_WARPS, ns,
                                                      pointer_range_32 = split_pr32)
                    k_dsa_combine = _compile_kernel(dev, _dsa_attn_combine_kernel, sig_c, consts_c, 4, 2,
                                                    pointer_range_32 = ROCM)
                    BLOCK_H = bh
                    break
                except BCKernelTooLarge:
                    if idx_cfg == len(dsa_ladder) - 1:
                        raise

            hb = -(-H // BLOCK_H)
            self.dsa_block_h = BLOCK_H
            sms2 = 2 * _get_sm_count(dev)
            N_SPLITS = max(1, min(16, sms2 // max(R * hb, 1)))
            max_ws_units = max(
                r_ * hb * max(1, min(16, sms2 // max(r_ * hb, 1)))
                for r_ in range(1, max(R, max_r) + 1)
            )
            # ws_acc rows are D_c wide: OUT_LATENT never accumulates the rope half
            ws_ml = g_tensor_cache.get(dev, (max_ws_units * BLOCK_H * 2,), torch.float, "bcm_dsa_wsml")[:R * hb * N_SPLITS * BLOCK_H * 2]
            ws_acc = g_tensor_cache.get(dev, (max_ws_units * BLOCK_H * D_c,), torch.float, "bcm_dsa_wsacc")[:R * hb * N_SPLITS * BLOCK_H * D_c]
            self.slot_indices[(bsz, q_len)] = indices

        self.bc.configure_slot_dsa(
            bsz, q_len, regime, x_st, kidx, kidx_n, qidx, wts, scores, indices,
            dsa_arr, ws_ml, ws_acc, k_idx_norm, k_plane_append, k_fewq,
            k_dsa_split, k_dsa_combine, hb, N_SPLITS, fewq_gy,
            gidx, pool_idx, k_gate_append, k_pool_update, k_pool_expand,
        )

        if regime == 2:
            from .mla_triton import _mla_stage_external_kv_kernel
            npw = -(-kp // PAGE_SIZE)
            if self.quant:
                groups = D_c // 32
                w_tot = groups * self.k_bits
                stage_ckv = g_tensor_cache.get(dev, (kp, w_tot), torch.int, "bcm_stage_ckv_q")
                stage_scales = g_tensor_cache.get(dev, (kp, groups), torch.half, "bcm_stage_sc")
                c_ptr_t = "*i32:16"
            else:
                stage_ckv = g_tensor_cache.get(dev, (kp, D_c), torch.half, "bcm_stage_ckv")
                stage_scales = None
                c_ptr_t = "*fp16:16"
            stage_kpe = g_tensor_cache.get(dev, (kp, D_r), torch.half, "bcm_stage_kpe") if D_r > 0 else None
            stage_bt = g_tensor_cache.get(dev, (npw,), torch.int32, "bcm_stage_bt")
            stage_bt.copy_(torch.arange(npw, dtype = torch.int32, device = dev))
            stage_indices = sbuf("bcm_stage_idx", R, kp, dtype = torch.int32)

            sig_stage = {
                "ext_indices": "*i32:16", "block_table": "*i32:16",
                "cache_ckv": c_ptr_t, "cache_scales": "*fp16:16", "cache_kpe": "*fp16:16",
                "own_ckv": c_ptr_t, "own_scales": "*fp16:16", "own_kpe": "*fp16:16",
                "stage_ckv": c_ptr_t, "stage_scales": "*fp16:16", "stage_kpe": "*fp16:16",
                "stage_indices": "*i32:16",
                "shared_hw": "i32", "ext_k_len": "i32",
            } | {n: "constexpr" for n in (
                "page_size", "D_c", "D_c_pad", "D_r", "K_pad", "Q_LEN", "Q_PAD", "QC")}
            consts_stage = dict(
                page_size = PAGE_SIZE, D_c = D_c, D_c_pad = 1 << (D_c - 1).bit_length(),
                D_r = D_r, K_pad = kp, Q_LEN = q_len, Q_PAD = 1 << (q_len - 1).bit_length(),
                QC = self.k_bits if self.quant else 0,
            )
            k_stage_ext = _compile_kernel(
                dev, _mla_stage_external_kv_kernel, sig_stage, consts_stage,
                2, 1, pointer_range_32 = pr32,
            )
            self.bc.configure_slot_staged(
                bsz, q_len, regime, stage_ckv, stage_scales, stage_kpe,
                stage_bt, stage_indices, k_stage_ext, kp,
            )

    def step(
        self,
        x: torch.Tensor,
        params: dict,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        position: int,
        positions: torch.Tensor | None,
        position_ids: torch.Tensor | None,
    ) -> torch.Tensor | None:
        bsz, q_len, _ = x.shape
        shared_hw = int(params.pop("mla_shared_history", 0) or 0)

        # kpool slots are single-job only: the batched scoring path derives token-unit
        # bounds on device, and the pooled scan counts pools
        if self.index_kpool and bsz > 1:
            return None

        ext_k_len = 0
        ext_shared_hw = 0
        if self.gathered:
            sel = params.get("mla_selection")
            if sel is None or sel[0].shape[1] != self.k_pad:
                return None
            ext_indices, ext_k_len = sel
            ext_indices = to_device(ext_indices, x.device)
            use_staged = (
                self.sysmem and
                self.module.indexer_mode == "external" and
                bsz == 1 and
                q_len > 1 and
                shared_hw > 0 and
                shared_hw + q_len <= self.k_pad and
                ext_k_len <= shared_hw + q_len
            )
            regime = 2 if use_staged else 1
            if use_staged:
                ext_shared_hw = shared_hw
            t_total = 0
            if bsz == 1:
                position = params["_mla_host_seqlens"][0]
        elif self.indexer_mode is None:
            regime, t_total, ext_indices = 0, 0, None
        else:
            host_seqlens = params.get("_mla_host_seqlens")
            assert host_seqlens is not None
            t_total = max(host_seqlens) + q_len
            regime = 1 if t_total > self.index_topk else 0
            ext_indices = None
            if regime:
                # Single job: the scalar position drives the scoring bounds (the generator
                # usually passes positions as a tensor and leaves the scalar at 0). Batched
                # slots derive their per-job bounds on device from cache_seqlens instead
                if bsz == 1:
                    position = host_seqlens[0]
                if self.indexer_mode == "shared":
                    ext_indices = params.get("dsa_topk_indices")
                    if ext_indices is None:
                        return None
                    ext_indices = to_device(ext_indices, x.device)

        if (bsz, q_len, regime) not in self.configured:
            try:
                self._configure(bsz, q_len, regime)
            except BCKernelTooLarge:
                return None   # eager path sizes its own tiles
            self.configured.add((bsz, q_len, regime))
        assert block_table.data_ptr() % 16 == 0, \
            "BC_MLAttention: block_table must be 16-byte aligned (pass a whole tensor, not a sliced view)"
        assert ext_indices is None or ext_indices.data_ptr() % 16 == 0, \
            "BC_MLAttention: ext_indices must be 16-byte aligned"
        y = torch.empty((bsz, q_len, self.hidden_size), dtype = self.o_dtype, device = x.device)
        self.bc.run(bsz, q_len, x, y, cache_seqlens, block_table, position, positions,
                    position_ids, regime, t_total, ext_indices, ext_k_len, ext_shared_hw)
        if regime and self.indexer_mode == "full":
            params["dsa_topk_indices"] = self.slot_indices[(bsz, q_len)]
        return y


def _proj_ok(p, in_features = None, out_features = None):
    """Quantized projection usable inside the graph: EXL3 with a bound BC class, no bias, and
    (where required) exact unpadded widths."""
    return (
        p is not None and p.quant_type == "exl3" and p.inner.bc is not None and
        p.inner.bias is None and
        (in_features is None or p.in_features == in_features) and
        (out_features is None or p.out_features_unpadded == out_features == p.out_features)
    )


def build_bc_mla(module, layer):
    """Build a BCMLA for the module/cache-layer pair, or return None when the configuration is
    not supported (caller falls back to the dispatch path)."""
    from ...cache.mla import CacheLayer_MLA_fp16, CacheLayer_MLA_quant
    from ...util.rope import RopeStyle

    m = module
    H, D_c, D_r, D_v = m.num_q_heads, m.kv_lora_rank, m.qk_rope_head_dim, m.v_head_dim
    dev = torch.device(m.device)
    gathered = m.key_sinks is not None or m.window > 0
    if not (
        bc_attn_enable and
        # NoPE models (D_r 0) compile the rope stages out, as do models whose pe slices are
        # never rotated (Kimi Linear: D_r > 0 without a rope instance); otherwise a rope instance
        # with a supported style is required
        (D_r == 0 or (
            (m.rope is None or m.rope.rope_settings.rope_style != RopeStyle.NONE) and
            _is_pow2(D_r)
        )) and
        # The staging/attention kernels index with tl.arange over these widths
        _is_pow2(D_c) and _is_pow2(D_v) and D_c % 128 == 0 and
        # Projections read x directly (no padded-input staging) and write the statics; the q and
        # kv widths may pad (the kernels read at true offsets), the rest must be exact
        _proj_ok(m.q_proj, in_features = m.q_lora_rank or m.hidden_size) and
        (m.q_a_proj is None or (
            _proj_ok(m.q_a_proj, in_features = m.hidden_size, out_features = m.q_lora_rank) and
            m.q_a_layernorm.weight is not None
        )) and
        _proj_ok(m.kv_a_proj_with_mqa, in_features = m.hidden_size) and
        _proj_ok(m.o_proj, in_features = H * D_v, out_features = m.hidden_size) and
        m.kv_a_layernorm.weight is not None and
        m.w_uk_flat is not None and
        # The graph runs attention straight into o_proj; a head-wise output gate (Ling 3.x)
        # sits between them and is only applied by the dispatch path
        m.head_gate is None and
        # The elementwise output gate (Hy4) is one more graph projection of the block input, wired
        # into the gathered form of the graph only
        (m.out_gate is None or (
            gathered and _proj_ok(m.out_gate, in_features = m.hidden_size, out_features = H * D_v)
        )) and
        # Attention sinks and sliding windows (Hy4) run on the gathered kernels through a selection
        # of fixed stride, which takes a window or an indexer budget to bound it
        (not gathered or (
            (m.key_sinks is None or m.sinks is not None) and (m.window > 0 or m.indexer_mode is not None)
        )) and
        # A caller-made selection (a drafter reusing its target's) enters the graph the same way
        (m.indexer_mode != "external" or gathered) and
        # DSA indexer layers (GLM-5.2): full layers need the quantized wq_b, the fp16 key/
        # weight heads, the biased key norm and the paged key plane on this cache layer. A gathered
        # layer's indexer stays with the module, which hands the graph its selection
        (m.indexer_mode is None or gathered or (
            _is_pow2(m.index_head_dim) and m.qk_rope_head_dim <= m.index_head_dim and
            m.index_kpool_mode == "gate" and
            # kpool (GLM5.3): pools never straddle pages, selection counts whole pools, and
            # full layers need the gate/APE tensors and the pooled plane
            (not m.index_kpool or (
                PAGE_SIZE % m.index_kpool == 0 and
                m.index_topk % m.index_kpool == 0 and
                (m.indexer_mode == "shared" or (
                    m.idx_kpool_ape is not None and m.idx_kpool_gate is not None and
                    layer.get_pool() is not None
                ))
            )) and
            (m.indexer_mode == "shared" or (
                m.q_lora_rank and _proj_ok(m.idx_wq_b, in_features = m.q_lora_rank) and
                getattr(m.idx_wk.inner, "weight", None) is not None and
                m.idx_wk.inner.weight.dtype == torch.half and
                getattr(m.idx_weights.inner, "weight", None) is not None and
                m.idx_weights.inner.weight.dtype == torch.half and
                m.idx_k_norm.weight is not None and getattr(m.idx_k_norm, "bias", None) is not None and
                layer.get_idx() is not None
            ))
        )) and
        # A TP rank holds the whole layer and its whole cache layer (MLA is never head-split),
        # so the graph captures the local cache layer exactly as in single-process mode
        isinstance(layer, (CacheLayer_MLA_fp16, CacheLayer_MLA_quant)) and
        (not isinstance(layer, CacheLayer_MLA_quant) or (
            layer.qk is not None and layer.qk.device == dev
        )) and
        (not isinstance(layer, CacheLayer_MLA_fp16) or (
            layer.k is not None and layer.k.device == dev
        ))
    ):
        _trace_build(m, None, "mla")
        return None
    bcm = BCMLA(m, layer)
    _trace_build(m, bcm, "mla")
    return bcm
