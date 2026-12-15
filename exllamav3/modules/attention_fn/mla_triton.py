"""
Triton kernels for multi-head latent attention (DeepSeek-V2/V3, Kimi-Linear).

The cache holds the compressed latent and the shared RoPE key, one "kv head" each:

    ckv  (num_pages, page_size, 1, kv_lora_rank)      e.g. 512
    kpe  (num_pages, page_size, 1, qk_rope_head_dim)  e.g. 64

Attention runs in absorbed form throughout: queries are multiplied by W_UK before they get here,
so they live in the latent space and nothing per-head is ever materialized for K or V.

    scores = q_lat @ ckv^T + q_pe @ kpe^T
    o_lat  = softmax(scale * scores) @ ckv

Three differences from the regular paged kernels in triton_paged.py:

  - The QK contraction spans kv_lora_rank + qk_rope_head_dim, which is not a power of two (576 for
    every current model) and so cannot index with a single tl.arange. It runs as two tl.dots
    accumulating into one score tile, which also keeps the RoPE half in its own tensor where it can
    stay fp16 while the latent half is quantized later.
  - V *is* K. In fp16 the latent tile is loaded once in the (BLOCK_N, D_c) orientation and
    transposed for the score dot; the quantized path instead runs the shared plane loaders from
    triton_paged.py once per orientation -- still fewer DRAM bytes than one fp16 load at any width.
  - There is one kv head, so the head axis carries the tl.dot M dimension in the decode kernel and
    BLOCK_H (heads per program) decides whether the kernel is compute- or bandwidth-bound.

The quantized cache (CacheLayer_MLA_quant) reuses the whole MHA cache-quant stack: the packed
format is exactly CacheLayer_quant's (32-value groups, absmax midpoint grid, power-of-two bit
planes, values stored in the H32-rotated domain), written by the same CUDA quantizer
(quant_cache_cont) and read by the same Triton plane loaders (_qc_load_kt/_qc_load_v with one kv
head). The H32 fold works as in the MHA kernels: q_lat is pre-rotated in-kernel (32-blocks never
cross the 512-wide latent's group boundaries), scores come out exact because H32 is orthogonal,
and the PV accumulator lives in the rotated domain until a single post-rotation at the final
normalization (split partials stay rotated; the combine kernel rotates). The RoPE key is small
and shared by every head, so it stays fp16 unconditionally.

Everything else follows triton_paged.py: cache_seqlens is read on the device, the split count and
block-table width are runtime arguments, and the grid derives from allocation-time constants, so
these kernels stay CUDA-graph-safe.
"""

import math
import os

import torch

from ...util.tensor import g_tensor_cache
from .smem import pick_config, shared_bytes, halving_ladder

# Debug aid: synchronize and error-check after every MLA kernel launch, so an async illegal
# memory access is attributed to the kernel that caused it instead of a later sync point
_debug_sync = os.environ.get("EXL3_MLA_DEBUG_SYNC", "0") != "0"

# Temporary debug overrides for the qc decode config (unset = tuned defaults)
_qc_bn_override = int(os.environ.get("EXL3_MLA_QC_BN", "0") or "0")
_qc_trans_override = os.environ.get("EXL3_MLA_QC_TRANS")

def _dbg_sync(tag, device):
    # NOTE: must sync the device the kernel launched on -- torch.cuda.synchronize() without an
    # argument syncs the ambient current device, which in a multi-device layer split is usually
    # NOT the layer's device, and the attribution becomes meaningless
    if _debug_sync:
        try:
            torch.cuda.synchronize(device)
        except Exception as e:
            raise RuntimeError(f"MLA debug sync failed after {tag} on {device}: {e}") from e

import triton
import triton.language as tl

from .triton_paged import _qc_load_kt, _qc_load_v, _rot_h32

@triton.jit(do_not_specialize = ["append_len", "num_pages_per_seq"])
def _mla_kv_quant_scatter_kernel(
    tmp_q,               # (rows, N_G * BITS) int32, packed by quant_cache_cont
    tmp_s,               # (rows, N_G) fp16 group scales
    kpe_new,             # (rows, D_r) fp16
    qk,                  # (pages, page_size, N_G * BITS) int32
    sk,                  # (pages, page_size, N_G) fp16
    kpe_cache,           # (pages, page_size, 1, D_r) fp16
    block_table,
    cache_seqlens,
    num_pages_per_seq,
    append_len,          # runtime: chunk lengths vary freely without recompiling
    page_size: tl.constexpr,
    W_TOT: tl.constexpr,     # N_G * BITS packed words per row
    W_PAD: tl.constexpr,     # next pow2 (tl.arange needs it; W_TOT = 48/80/96/112 for odd widths)
    N_G: tl.constexpr,
    D_r: tl.constexpr,
):
    """Scatter contiguously quantized latent rows plus their fp16 rope keys into the paged
    cache. Quantization itself runs in the CUDA kernel (same packed format as the MHA cache);
    this only places the rows."""
    row = tl.program_id(0)
    batch = row // append_len
    pos = row - batch * append_len

    abs_pos = tl.load(cache_seqlens + batch) + pos
    page = abs_pos // page_size
    page_off = abs_pos - page * page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page)
    tok = phys * page_size + page_off

    w = tl.arange(0, W_PAD)
    mask_w = w < W_TOT
    tl.store(qk + tok * W_TOT + w, tl.load(tmp_q + row * W_TOT + w, mask = mask_w), mask = mask_w)
    g = tl.arange(0, N_G)
    tl.store(sk + tok * N_G + g, tl.load(tmp_s + row * N_G + g))
    if D_r > 0:
        r = tl.arange(0, D_r)
        tl.store(kpe_cache + tok * D_r + r, tl.load(kpe_new + row * D_r + r))


@triton.jit(do_not_specialize = ["append_len", "num_pages_per_seq"])
def _mla_kv_update_kernel(
    ckv_new,             # (bsz, len, D_c)
    kpe_new,             # (bsz, len, D_r)
    ckv_cache,           # (pages, page_size, D_c)
    kpe_cache,           # (pages, page_size, D_r)
    block_table,
    cache_seqlens,
    num_pages_per_seq,
    append_len,          # runtime: chunk lengths vary freely without recompiling
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_r: tl.constexpr,
):
    """Append one chunk of latent + rope rows to the paged cache. Both widths move in one
    launch; the ext fp16 append kernel requires K and V to be the same shape, which they are
    not here."""
    row = tl.program_id(0)
    batch = row // append_len
    pos = row - batch * append_len

    abs_pos = tl.load(cache_seqlens + batch) + pos
    page = abs_pos // page_size
    page_off = abs_pos - page * page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page)
    tok = phys * page_size + page_off

    offs_c = tl.arange(0, D_c)
    tl.store(ckv_cache + tok * D_c + offs_c,
             tl.load(ckv_new + row * D_c + offs_c))
    if D_r > 0:
        offs_r = tl.arange(0, D_r)
        tl.store(kpe_cache + tok * D_r + offs_r,
                 tl.load(kpe_new + row * D_r + offs_r))


@triton.jit(do_not_specialize = ["append_len", "num_pages_per_seq"])
def _mla_plane_update_kernel(
    rows_new,            # (bsz, len, D)
    plane_cache,         # (pages, page_size, DST_D)
    block_table,
    cache_seqlens,
    num_pages_per_seq,
    append_len,
    page_size: tl.constexpr,
    D: tl.constexpr,
    DST_D: tl.constexpr = 0,   # plane row width when packing (0 = D); rows land at DST_OFF
    DST_OFF: tl.constexpr = 0,
):
    """Single-plane variant of _mla_kv_update_kernel, for the per-token indexer-key rows
    of DSA-on-MLA layers (GLM-5.2). The DST_D/DST_OFF variant packs a D-wide source into
    a slice of a wider plane row (GLM5.3 kpool: [k || gate_scores])."""
    row = tl.program_id(0)
    batch = row // append_len
    pos = row - batch * append_len

    abs_pos = tl.load(cache_seqlens + batch) + pos
    page = abs_pos // page_size
    page_off = abs_pos - page * page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page)
    tok = phys * page_size + page_off

    offs = tl.arange(0, D)
    dst_d = DST_D if DST_D > 0 else D
    tl.store(plane_cache + tok * dst_d + DST_OFF + offs, tl.load(rows_new + row * D + offs))


@triton.jit
def _mla_stage_copy_row(
    src_ckv, src_scales, src_kpe, src_row,
    dst_ckv, dst_scales, dst_kpe, dst_row,
    D_c: tl.constexpr, D_c_pad: tl.constexpr, D_r: tl.constexpr, QC: tl.constexpr,
):
    if QC > 0:
        N_G: tl.constexpr = D_c // 32
        N_G_PAD: tl.constexpr = 1 << (N_G - 1).bit_length()
        W_Q: tl.constexpr = N_G * QC
        W_Q_PAD: tl.constexpr = 1 << (W_Q - 1).bit_length()
        offs_wq = tl.arange(0, W_Q_PAD)
        mask_wq = offs_wq < W_Q
        tl.store(dst_ckv + dst_row * W_Q + offs_wq,
                 tl.load(src_ckv + src_row * W_Q + offs_wq, mask = mask_wq, other = 0),
                 mask = mask_wq)
        offs_s = tl.arange(0, N_G_PAD)
        mask_s = offs_s < N_G
        tl.store(dst_scales + dst_row * N_G + offs_s,
                 tl.load(src_scales + src_row * N_G + offs_s, mask = mask_s, other = 0.0),
                 mask = mask_s)
    else:
        offs_c = tl.arange(0, D_c_pad)
        mask_c = offs_c < D_c
        tl.store(dst_ckv + dst_row * D_c + offs_c,
                 tl.load(src_ckv + src_row * D_c + offs_c, mask = mask_c, other = 0.0),
                 mask = mask_c)
    if D_r > 0:
        offs_r = tl.arange(0, D_r if D_r > 0 else 1)
        tl.store(dst_kpe + dst_row * D_r + offs_r,
                 tl.load(src_kpe + src_row * D_r + offs_r))


@triton.jit(do_not_specialize = ["shared_hw", "ext_k_len"])
def _mla_stage_external_kv_kernel(
    ext_indices,         # (Q_LEN, K_pad) int32
    block_table,         # (1, bt_stride) int32
    cache_ckv,           # (pages, page_size, ...) fp16 or int32 (QC > 0)
    cache_scales,        # (pages, page_size, D_c // 32) fp16 (QC > 0, else dummy)
    cache_kpe,           # (pages, page_size, D_r) fp16 (D_r > 0, else dummy)
    own_ckv,             # (Q_LEN, ...) fp16 (s.ckv) or int32 (s.qtmp) in VRAM
    own_scales,          # (Q_LEN, D_c // 32) fp16 (s.stmp, QC > 0, else dummy)
    own_kpe,             # (Q_LEN, D_r) fp16 (s.kpe, D_r > 0, else dummy)
    stage_ckv,           # (K_pad, ...) fp16 or int32 VRAM scratch
    stage_scales,        # (K_pad, D_c // 32) fp16 VRAM scratch (QC > 0, else dummy)
    stage_kpe,           # (K_pad, D_r) fp16 VRAM scratch (D_r > 0, else dummy)
    stage_indices,       # (Q_LEN, K_pad) int32 VRAM scratch
    shared_hw,           # int32: prefix columns shared by all Q_LEN rows
    ext_k_len,           # int32: live columns (<= K_pad)
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_c_pad: tl.constexpr,
    D_r: tl.constexpr,
    K_pad: tl.constexpr,
    Q_LEN: tl.constexpr,
    Q_PAD: tl.constexpr,
    QC: tl.constexpr,
):
    """Single-gather VRAM staging for external-selection MLA slots with a shared history prefix:
    columns [0, shared_hw) are gathered once from cache (pinned sysmem) and mapped identically
    for every query row in stage_indices; columns [shared_hw, ext_k_len) copy the step's own
    appended rows from VRAM (s.ckv/s.qtmp, s.stmp, s.kpe) while preserving each row's mask."""
    col = tl.program_id(0)
    if col >= ext_k_len:
        return

    offs_q = tl.arange(0, Q_PAD)
    q_mask = offs_q < Q_LEN
    col64 = col.to(tl.int64)

    if col < shared_hw:
        idx = tl.load(ext_indices + col)
        valid = idx >= 0
        tl.store(stage_indices + offs_q * K_pad + col, tl.where(valid, col, -1), mask = q_mask)
        if not valid:
            return
        page = idx // page_size
        phys = tl.load(block_table + page)
        src_row = phys.to(tl.int64) * page_size + (idx % page_size)
        _mla_stage_copy_row(
            cache_ckv, cache_scales, cache_kpe, src_row,
            stage_ckv, stage_scales, stage_kpe, col64,
            D_c, D_c_pad, D_r, QC,
        )
    else:
        own_r = col - shared_hw
        if own_r >= Q_LEN:
            tl.store(stage_indices + offs_q * K_pad + col, -1, mask = q_mask)
            return
        idx_r = tl.load(ext_indices + offs_q * K_pad + col, mask = q_mask, other = -1)
        tl.store(stage_indices + offs_q * K_pad + col, tl.where(idx_r >= 0, col, -1), mask = q_mask)
        _mla_stage_copy_row(
            own_ckv, own_scales, own_kpe, own_r.to(tl.int64),
            stage_ckv, stage_scales, stage_kpe, col64,
            D_c, D_c_pad, D_r, QC,
        )


@triton.jit(do_not_specialize = ["R"])
def _mla_idx_norm_kernel(
    k_raw,               # (R, D) fp16
    w,                   # (D,) fp16
    b,                   # (D,) fp16
    k_out,               # (R, D) fp16
    R,
    eps: tl.constexpr,
    D: tl.constexpr,
):
    """Biased LayerNorm for the DSA indexer keys (GLM-5.2 k_norm), fp32 math. One program
    per row; D is a power of two (128)."""
    row = tl.program_id(0)
    offs = tl.arange(0, D)
    x = tl.load(k_raw + row * D + offs).to(tl.float32)
    mean = tl.sum(x, axis = 0) / D
    xc = x - mean
    var = tl.sum(xc * xc, axis = 0) / D
    xn = xc * tl.rsqrt(var + eps)
    y = xn * tl.load(w + offs).to(tl.float32) + tl.load(b + offs).to(tl.float32)
    tl.store(k_out + row * D + offs, y.to(tl.float16))




@triton.jit(do_not_specialize = ["split_len", "num_pages_per_seq", "num_splits", "bsz", "pre_appended_len"])
def _mla_decode_split_kernel(
    q_lat,               # (H, bsz * q_len, D_c) absorbed queries, head-major
    q_pe,                # (H, bsz * q_len, D_r)
    ckv_cache,           # fp16 latent pages, or packed int32 when QC > 0
    kpe_cache,           # always fp16
    ckv_scales,          # fp16 group scales when QC > 0 (dummy otherwise)
    h32,                 # 32x32 Hadamard/sqrt(32) when QC > 0 (dummy otherwise)
    block_table,
    cache_seqlens,
    out,                 # (H, bsz * q_len, D_c) latent output, head-major
    partial_o,
    partial_ml,
    split_len,           # runtime: derived from the block-table bound, changes as it grows
    num_pages_per_seq,   # runtime: block-table width can grow without recompiling
    num_splits,          # runtime: the grid may be launched wider; extra splits idle
    QC: tl.constexpr,    # latent cache bits (2-8), 0 = fp16
    QC_TRANS: tl.constexpr,  # 0: expand both orientations; 1: expand V once, trans for K^T
    Q_PE_TM: tl.constexpr,   # q_pe layout: 0 = head-major (H, R, D_r), 1 = token-major
                             # (R, H, D_r) as staged by the BC graph (no permute stage)
    bsz,                 # runtime on JIT; constexpr on AOT (bc_mla)
    q_len: tl.constexpr,
    pre_appended_len,    # runtime on JIT; constexpr on AOT (bc_mla)
    n_q_heads: tl.constexpr,
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_r: tl.constexpr,
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    FINAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Flash-decoding phase 1: one program per (batch, head block, kv split). Query positions
    and sibling heads share the row axis so the latent tile is read once per program."""
    pid = tl.program_id(0)
    split = tl.program_id(1)

    h_blocks = tl.cdiv(n_q_heads, BLOCK_H)
    h_block = pid % h_blocks
    batch = pid // h_blocks

    rows = tl.arange(0, BLOCK_ROWS)
    total_k_len = tl.load(cache_seqlens + batch) + pre_appended_len
    n_start = split * split_len
    n_end = tl.minimum(n_start + split_len, total_k_len)

    # Idle split: skip Q load, H32 rotation, and partial_o write; combine skips -inf splits
    if not FINAL and n_start >= n_end:
        if split < num_splits:
            ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
            tl.store(partial_ml + ml_base + rows * 2, tl.full((BLOCK_ROWS,), -float("inf"), tl.float32))
            tl.store(partial_ml + ml_base + rows * 2 + 1, tl.zeros((BLOCK_ROWS,), tl.float32))
        return

    row_q = rows % BLOCK_M
    row_h = h_block * BLOCK_H + (rows // BLOCK_M)
    valid_row = (row_q < q_len) & (row_h < n_q_heads)

    offs_c = tl.arange(0, D_c)
    offs_r = tl.arange(0, D_r if D_r > 0 else 1)

    # Head-major: the absorbed queries arrive straight from a batched GEMM over heads, and the
    # latent output feeds the next one, so neither D_c-wide tensor is ever permuted
    q_row = row_h * (bsz * q_len) + batch * q_len + row_q
    q_c = tl.load(q_lat + q_row[:, None] * D_c + offs_c[None, :],
                  mask = valid_row[:, None], other = 0.0)
    if Q_PE_TM:
        qpe_row = (batch * q_len + row_q) * n_q_heads + row_h
    else:
        qpe_row = q_row
    if D_r > 0:
        q_r = tl.load(q_pe + qpe_row[:, None] * D_r + offs_r[None, :],
                      mask = valid_row[:, None], other = 0.0)
    if QC > 0:
        # Packed values live in the rotated domain; rotating q here keeps the score dot exact
        # (H32 is orthogonal and block-diagonal per 32, so dot(Hq, Hk) == dot(q, k))
        q_c = _rot_h32(q_c, h32, BLOCK_ROWS, D_c)

    q_abs = total_k_len - q_len + row_q
    qk_scale_log2e = scale * 1.4426950408889634
    offs_n_base = tl.arange(0, BLOCK_N)
    block_table_b = block_table + batch * num_pages_per_seq
    gpt = D_c // 32

    m = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_ROWS,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_ROWS, D_c), tl.float32)

    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + offs_n_base
        in_range = offs_n < n_end
        if page_size % BLOCK_N == 0:
            phys = tl.load(block_table_b + n0 // page_size)
            base_row = phys.to(tl.int64) * page_size + (n0 % page_size)
            if QC > 0:
                ckv_b = ckv_cache + base_row * (gpt * QC)
                sc_b = ckv_scales + base_row * gpt
                if QC_TRANS:
                    v_tile = _qc_load_v(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    kt = tl.trans(v_tile)
                else:
                    kt = _qc_load_kt(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    v_tile = _qc_load_v(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
            else:
                v_tile = tl.load(ckv_cache + base_row * D_c + offs_n_base[:, None] * D_c + offs_c[None, :],
                                 mask = in_range[:, None], other = 0.0)
                kt = tl.trans(v_tile)
            scores = tl.dot(q_c, kt)
            if D_r > 0:
                k_pe = tl.load(kpe_cache + base_row * D_r + offs_n_base[:, None] * D_r + offs_r[None, :],
                               mask = in_range[:, None], other = 0.0)
                scores = tl.dot(q_r, tl.trans(k_pe), acc = scores)
        else:
            page = offs_n // page_size
            page_off = offs_n - page * page_size
            phys = tl.load(block_table_b + page, mask = in_range, other = 0)
            tok = phys * page_size + page_off
            if QC > 0:
                if QC_TRANS:
                    v_tile = _qc_load_v(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    kt = tl.trans(v_tile)
                else:
                    kt = _qc_load_kt(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    v_tile = _qc_load_v(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
            else:
                v_tile = tl.load(ckv_cache + tok[:, None] * D_c + offs_c[None, :],
                                 mask = in_range[:, None], other = 0.0)
                kt = tl.trans(v_tile)
            scores = tl.dot(q_c, kt)
            if D_r > 0:
                k_pe = tl.load(kpe_cache + tok[:, None] * D_r + offs_r[None, :],
                               mask = in_range[:, None], other = 0.0)
                scores = tl.dot(q_r, tl.trans(k_pe), acc = scores)
        scores = scores * qk_scale_log2e

        valid = valid_row[:, None] & in_range[None, :]
        if CAUSAL and q_len > 1:
            valid = valid & (offs_n[None, :] <= q_abs[:, None])
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis = 1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l = l * alpha + tl.sum(p, axis = 1)
        acc *= alpha[:, None]
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        m = m_new

    if FINAL:
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        if QC > 0:
            # The accumulator is in the rotated domain (rotated V); one inverse rotation at
            # the end recovers the latent (H32 is symmetric, so the same helper serves)
            out_tile = _rot_h32(out_tile, h32, BLOCK_ROWS, D_c)
        tl.store(out + q_row[:, None] * D_c + offs_c[None, :], out_tile,
                 mask = valid_row[:, None])
    else:
        if split < num_splits:
            po_base = (pid * num_splits + split) * BLOCK_ROWS * D_c
            tl.store(partial_o + po_base + rows[:, None] * D_c + offs_c[None, :], acc)
            ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
            tl.store(partial_ml + ml_base + rows * 2, m)
            tl.store(partial_ml + ml_base + rows * 2 + 1, l)


@triton.jit(do_not_specialize = ["num_splits", "bsz"])
def _mla_decode_combine_kernel(
    partial_o,
    partial_ml,
    out,
    h32,
    num_splits,
    QC: tl.constexpr,
    bsz,
    q_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    D_c: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr = 64,
):
    """Flash-decoding phase 2: reduce the per-split partial accumulators, tiled along D_c
    so combine fans out across SMs with low register pressure (BLOCK_D is a multiple of 32
    so the H32 inverse rotation stays strictly local to each tile)."""
    pid = tl.program_id(0)
    pid_d = tl.program_id(1)
    h_blocks = tl.cdiv(n_q_heads, BLOCK_H)
    h_block = pid % h_blocks
    batch = pid // h_blocks

    rows = tl.arange(0, BLOCK_ROWS)
    row_q = rows % BLOCK_M
    row_h = h_block * BLOCK_H + (rows // BLOCK_M)
    valid_row = (row_q < q_len) & (row_h < n_q_heads)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    S_BLK: tl.constexpr = 16
    offs_s = tl.arange(0, S_BLK)
    m_max = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    for s0 in range(0, num_splits, S_BLK):
        sidx = s0 + offs_s
        s_mask = sidx < num_splits
        ml_idx = ((pid * num_splits + sidx)[:, None] * BLOCK_ROWS + rows[None, :]) * 2
        m_s = tl.load(partial_ml + ml_idx, mask = s_mask[:, None], other = -float("inf"))
        m_max = tl.maximum(m_max, tl.max(m_s, axis = 0))

    m_safe = tl.where(m_max == -float("inf"), 0.0, m_max)
    l_sum = tl.zeros((BLOCK_ROWS,), tl.float32)
    acc = tl.zeros((BLOCK_ROWS, BLOCK_D), tl.float32)
    for s0 in range(0, num_splits, S_BLK):
        sidx = s0 + offs_s
        s_mask = sidx < num_splits
        ml_idx = ((pid * num_splits + sidx)[:, None] * BLOCK_ROWS + rows[None, :]) * 2
        m_s = tl.load(partial_ml + ml_idx, mask = s_mask[:, None], other = -float("inf"))
        l_s = tl.load(partial_ml + ml_idx + 1, mask = s_mask[:, None], other = 0.0)
        active = s_mask[:, None] & (m_s != -float("inf"))
        w = tl.where(active, tl.exp2(m_s - m_safe[None, :]), 0.0)
        po_idx = (pid * num_splits + sidx)[:, None, None] * (BLOCK_ROWS * D_c) \
            + rows[None, :, None] * D_c + offs_d[None, None, :]
        o_s = tl.load(partial_o + po_idx, mask = active[:, :, None], other = 0.0)
        acc += tl.sum(o_s * w[:, :, None], axis = 0)
        l_sum += tl.sum(l_s * w, axis = 0)

    out_tile = acc / tl.where(l_sum[:, None] == 0.0, 1.0, l_sum[:, None])
    if QC > 0:
        # Split partials stay in the rotated domain; the single inverse rotation happens here
        out_tile = _rot_h32(out_tile, h32, BLOCK_ROWS, BLOCK_D)
    q_row = row_h * (bsz * q_len) + batch * q_len + row_q
    tl.store(out + q_row[:, None] * D_c + offs_d[None, :], out_tile, mask = valid_row[:, None])


@triton.jit(do_not_specialize = ["num_pages_per_seq", "q_len", "n_rows", "pre_appended_len"])
def _mla_prefill_kernel(
    q_lat,
    q_pe,
    ckv_cache,
    kpe_cache,
    ckv_scales,
    h32,
    block_table,
    cache_seqlens,
    out,
    num_pages_per_seq,
    q_len,
    n_rows,
    QC: tl.constexpr,
    QC_TRANS: tl.constexpr,
    pre_appended_len,
    n_q_heads: tl.constexpr,
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_r: tl.constexpr,
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Long-query MLA attention, still absorbed. One program per (q block, batch, head); the
    accumulator is D_c wide rather than a normal head dim, so BLOCK_M has to stay small."""
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0) if CAUSAL else tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // n_q_heads
    head = bh - batch * n_q_heads

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid_row = offs_m < q_len

    offs_c = tl.arange(0, D_c)
    offs_r = tl.arange(0, D_r if D_r > 0 else 1)

    q_row = head * n_rows + batch * q_len + offs_m
    q_c = tl.load(q_lat + q_row[:, None] * D_c + offs_c[None, :],
                  mask = valid_row[:, None], other = 0.0)
    if D_r > 0:
        q_r = tl.load(q_pe + q_row[:, None] * D_r + offs_r[None, :],
                      mask = valid_row[:, None], other = 0.0)
    if QC > 0:
        q_c = _rot_h32(q_c, h32, BLOCK_M, D_c)

    past = tl.load(cache_seqlens + batch) + pre_appended_len - q_len
    total_k_len = past + q_len
    q_abs = past + offs_m
    qk_scale_log2e = scale * 1.4426950408889634
    offs_n_base = tl.arange(0, BLOCK_N)
    block_table_b = block_table + batch * num_pages_per_seq
    gpt = D_c // 32

    n_end = total_k_len
    if CAUSAL:
        # No kv tile past the last query row of this block can contribute
        n_end = tl.minimum(n_end, past + (pid_m + 1) * BLOCK_M)

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_M, D_c), tl.float32)

    for n0 in range(0, n_end, BLOCK_N):
        offs_n = n0 + offs_n_base
        in_range = offs_n < n_end
        if page_size % BLOCK_N == 0:
            phys = tl.load(block_table_b + n0 // page_size)
            base_row = phys.to(tl.int64) * page_size + (n0 % page_size)
            if QC > 0:
                ckv_b = ckv_cache + base_row * (gpt * QC)
                sc_b = ckv_scales + base_row * gpt
                if QC_TRANS:
                    v_tile = _qc_load_v(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    kt = tl.trans(v_tile)
                else:
                    kt = _qc_load_kt(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    v_tile = _qc_load_v(ckv_b, sc_b, offs_n_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
            else:
                v_tile = tl.load(ckv_cache + base_row * D_c + offs_n_base[:, None] * D_c + offs_c[None, :],
                                 mask = in_range[:, None], other = 0.0)
                kt = tl.trans(v_tile)
            scores = tl.dot(q_c, kt)
            if D_r > 0:
                k_pe = tl.load(kpe_cache + base_row * D_r + offs_n_base[:, None] * D_r + offs_r[None, :],
                               mask = in_range[:, None], other = 0.0)
                scores = tl.dot(q_r, tl.trans(k_pe), acc = scores)
        else:
            page = offs_n // page_size
            page_off = offs_n - page * page_size
            phys = tl.load(block_table_b + page, mask = in_range, other = 0)
            tok = phys * page_size + page_off
            if QC > 0:
                if QC_TRANS:
                    v_tile = _qc_load_v(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    kt = tl.trans(v_tile)
                else:
                    kt = _qc_load_kt(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
                    v_tile = _qc_load_v(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
            else:
                v_tile = tl.load(ckv_cache + tok[:, None] * D_c + offs_c[None, :],
                                 mask = in_range[:, None], other = 0.0)
                kt = tl.trans(v_tile)
            scores = tl.dot(q_c, kt)
            if D_r > 0:
                k_pe = tl.load(kpe_cache + tok[:, None] * D_r + offs_r[None, :],
                               mask = in_range[:, None], other = 0.0)
                scores = tl.dot(q_r, tl.trans(k_pe), acc = scores)
        scores = scores * qk_scale_log2e

        valid = valid_row[:, None] & in_range[None, :]
        if CAUSAL:
            valid = valid & (offs_n[None, :] <= q_abs[:, None])
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis = 1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l = l * alpha + tl.sum(p, axis = 1)
        acc *= alpha[:, None]
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        m = m_new

    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    if QC > 0:
        out_tile = _rot_h32(out_tile, h32, BLOCK_M, D_c)
    tl.store(out + q_row[:, None] * D_c + offs_c[None, :], out_tile, mask = valid_row[:, None])


@triton.jit(do_not_specialize = ["tile_start", "tile_len", "num_pages_per_seq", "batch"])
def _mla_gather_tile_kernel(
    ckv_cache,           # fp16 latent pages, or packed int32 when QC > 0
    kpe_cache,           # fp16 rope pages
    ckv_scales,
    h32,
    block_table,
    out_ckv,             # (tile_len, D_c) fp16, plain latent domain
    out_kpe,             # (tile_len, D_r) fp16
    tile_start,          # runtime: absolute kv index of the tile's first row
    tile_len,            # runtime
    num_pages_per_seq,   # runtime
    batch,               # runtime
    QC: tl.constexpr,
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_r: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Gather one contiguous tile of past latent + rope rows out of the paged cache, with
    online dequantization (and the inverse H32 rotation -- the packed values live in the
    rotated domain) when the cache is quantized. Feeds the up-projection GEMMs of the
    MHA-form prefill path."""
    pid = tl.program_id(0)
    r_base = tl.arange(0, BLOCK_R)
    r = pid * BLOCK_R + r_base
    in_range = r < tile_len
    pos0 = tile_start + pid * BLOCK_R
    offs_c = tl.arange(0, D_c)
    block_table_b = block_table + batch * num_pages_per_seq

    if page_size % BLOCK_R == 0 and (pos0 % BLOCK_R == 0):
        phys_s = tl.load(block_table_b + pos0 // page_size)
        base_row = phys_s.to(tl.int64) * page_size + (pos0 % page_size)
        if QC > 0:
            gpt = D_c // 32
            tile = _qc_load_v(ckv_cache + base_row * (gpt * QC), ckv_scales + base_row * gpt,
                              r_base, 0, offs_c, in_range, QC, 1, D_c, D_c)
            tile = _rot_h32(tile, h32, BLOCK_R, D_c)
        else:
            tile = tl.load(ckv_cache + base_row * D_c + r_base[:, None] * D_c + offs_c[None, :],
                           mask = in_range[:, None], other = 0.0)
        tl.store(out_ckv + r[:, None] * D_c + offs_c[None, :], tile, mask = in_range[:, None])
        if D_r > 0:
            offs_r2 = tl.arange(0, D_r)
            kpe = tl.load(kpe_cache + base_row * D_r + r_base[:, None] * D_r + offs_r2[None, :],
                          mask = in_range[:, None], other = 0.0)
            tl.store(out_kpe + r[:, None] * D_r + offs_r2[None, :], kpe, mask = in_range[:, None])
    else:
        pos = tile_start + r
        page = pos // page_size
        off = pos - page * page_size
        phys_v = tl.load(block_table_b + page, mask = in_range, other = 0)
        tok = phys_v * page_size + off
        if QC > 0:
            tile = _qc_load_v(ckv_cache, ckv_scales, tok, 0, offs_c, in_range, QC, 1, D_c, D_c)
            # h32 is symmetric orthonormal, so the same multiply that rotates also unrotates
            tile = _rot_h32(tile, h32, BLOCK_R, D_c)
        else:
            tile = tl.load(ckv_cache + tok[:, None] * D_c + offs_c[None, :],
                           mask = in_range[:, None], other = 0.0)
        tl.store(out_ckv + r[:, None] * D_c + offs_c[None, :], tile, mask = in_range[:, None])
        if D_r > 0:
            offs_r2 = tl.arange(0, D_r)
            kpe = tl.load(kpe_cache + tok[:, None] * D_r + offs_r2[None, :],
                          mask = in_range[:, None], other = 0.0)
            tl.store(out_kpe + r[:, None] * D_r + offs_r2[None, :], kpe, mask = in_range[:, None])


@triton.jit(do_not_specialize = ["R"])
def _mla_absorb_kernel(
    q,                  # (R, H, QK_DIM) fp16 token-major; nope part read per head
    w_uk_flat,          # (D_c, H * D_nope) fp16
    out,                # (H, R, D_c) fp16 head-major (the decode kernels' q layout)
    R,                  # runtime
    n_q_heads: tl.constexpr,
    QK_DIM: tl.constexpr,
    Q_STRIDE: tl.constexpr,   # row stride of q; > H * QK_DIM when the projection is padded
    D_nope: tl.constexpr,
    NOPE_PAD: tl.constexpr,   # kept for AOT signature compatibility; K-loop uses BLOCK_K
    D_c: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr = 64,
):
    """Per-head absorb q_lat_h = q_nope_h @ W_UK_h, reading W_UK straight out of the flat
    (D_c, H*D_nope) layout the MHA prefill uses -- one stored form serves both paths, and no
    cuBLAS batched GEMM (with its contiguity demands and the SM120 nvjet TMA fault) is
    involved anywhere in the MLA module."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    head = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid_m = offs_m < R
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    for k0 in range(0, D_nope, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        if D_nope % BLOCK_K != 0:
            valid_k = offs_k < D_nope
            q_t = tl.load(q + offs_m[:, None] * Q_STRIDE + head * QK_DIM + offs_k[None, :],
                          mask = valid_m[:, None] & valid_k[None, :], other = 0.0)
            w_t = tl.load(w_uk_flat + offs_n[:, None] * (n_q_heads * D_nope) + head * D_nope + offs_k[None, :],
                          mask = valid_k[None, :], other = 0.0)
        else:
            q_t = tl.load(q + offs_m[:, None] * Q_STRIDE + head * QK_DIM + offs_k[None, :],
                          mask = valid_m[:, None], other = 0.0)
            w_t = tl.load(w_uk_flat + offs_n[:, None] * (n_q_heads * D_nope) + head * D_nope + offs_k[None, :])
        acc = tl.dot(q_t, tl.trans(w_t), acc = acc)
    tl.store(out + (head * R + offs_m[:, None]) * D_c + offs_n[None, :],
             acc.to(tl.float16), mask = valid_m[:, None])


@triton.jit(do_not_specialize = ["R"])
def _mla_unfold_kernel(
    o_lat,              # (H, R, D_c) fp16 head-major latent attention output
    w_uv_flat,          # (D_c, H * D_v) fp16
    out,                # (R, H, D_v) fp16 token-major (direct o_proj input)
    R,                  # runtime
    n_q_heads: tl.constexpr,
    D_c: tl.constexpr,
    D_v: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Per-head unfold o_h = o_lat_h @ W_UV_h from the flat layout, emitting token-major
    output so o_proj consumes it without a permute."""
    pid_m = tl.program_id(0)
    head = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid_m = offs_m < R
    offs_v = tl.arange(0, D_v)

    acc = tl.zeros((BLOCK_M, D_v), tl.float32)
    for k0 in range(0, D_c, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        o_t = tl.load(o_lat + (head * R + offs_m[:, None]) * D_c + offs_k[None, :],
                      mask = valid_m[:, None], other = 0.0)
        w_t = tl.load(w_uv_flat + offs_k[:, None] * (n_q_heads * D_v) + head * D_v + offs_v[None, :])
        acc = tl.dot(o_t, w_t, acc = acc)
    tl.store(out + (offs_m[:, None] * n_q_heads + head) * D_v + offs_v[None, :],
             acc.to(tl.float16), mask = valid_m[:, None])


@triton.jit
def _mla_stage_kernel(
    q_full,             # (R, >= H * QK_DIM) fp16 q projection output
    ckv_kpe,            # (R, >= D_c + D_r) fp16 kv_a projection output
    kv_norm_w,          # (D_c,) kv_a_layernorm weight
    q_pe,               # out: (R, H, D_r) fp16 token-major rope queries
    ckv,                # out: (R, D_c) fp16 normalized latent (append input)
    kpe,                # out: (R, D_r) fp16 rope key (append input, pre-rope)
    eps: tl.constexpr,
    n_q_heads: tl.constexpr,
    QK_DIM: tl.constexpr,
    Q_STRIDE: tl.constexpr,    # q_full row stride (the projection's padded width)
    CKV_STRIDE: tl.constexpr,  # ckv_kpe row stride (576 pads to 640 in EXL3)
    D_nope: tl.constexpr,
    D_c: tl.constexpr,     # must be a power of 2 (tl.arange)
    D_r: tl.constexpr,
    BLOCK_H: tl.constexpr = 8,
):
    """Staging between the projections and the rope/attention kernels for the graph-captured
    decode path: applies kv_a_layernorm to the latent, splits off the rope key and gathers
    the rope columns of every query head into a dense token-major tensor.
    Grid: (R, 1 + cdiv(H, BLOCK_H) if D_r > 0 else 1); pid_y == 0 handles ckv/kpe, the
    remaining CTAs gather BLOCK_H query heads in parallel."""
    row = tl.program_id(0)
    pid_y = tl.program_id(1)

    if pid_y == 0:
        offs_c = tl.arange(0, D_c)
        x = tl.load(ckv_kpe + row * CKV_STRIDE + offs_c).to(tl.float32)
        rmf = tl.rsqrt(tl.sum(x * x) / D_c + eps)
        w = tl.load(kv_norm_w + offs_c).to(tl.float32)
        tl.store(ckv + row * D_c + offs_c, (x * w * rmf).to(tl.float16))
        if D_r > 0:
            offs_r = tl.arange(0, D_r)
            tl.store(kpe + row * D_r + offs_r,
                     tl.load(ckv_kpe + row * CKV_STRIDE + D_c + offs_r))
    elif D_r > 0:
        offs_h = (pid_y - 1) * BLOCK_H + tl.arange(0, BLOCK_H)
        valid_h = offs_h < n_q_heads
        offs_r = tl.arange(0, D_r)
        v = tl.load(q_full + row * Q_STRIDE + offs_h[:, None] * QK_DIM + D_nope + offs_r[None, :],
                    mask = valid_h[:, None], other = 0.0)
        tl.store(q_pe + (row * n_q_heads + offs_h[:, None]) * D_r + offs_r[None, :],
                 v, mask = valid_h[:, None])


@triton.jit(do_not_specialize = [
    "q_row0", "s_len", "tile_start", "tile_len", "past0",
    "tile_init", "tile_final", "tile_masked",
])
def _mla_prefill_mha_kernel(
    q,                  # (R, H, QK_DIM) fp16, token-major: [nope | pe] per head
    k_nope,             # (TS, H * D_nope) fp16, up-projected tile
    v,                  # (TS, H * D_v) fp16, up-projected tile
    k_pe,               # (TS, D_r) fp16, shared by all heads
    state_m,            # (H, S) fp32 running max, carried across tile launches
    state_l,            # (H, S) fp32 running denominator
    state_acc,          # (H, S, D_v) fp32 running numerator
    out,                # (R, H, D_v) fp16, token-major
    q_row0,             # runtime: first q row of this batch item within R
    s_len,              # runtime: q rows for this batch item
    tile_start,         # runtime: absolute kv index of the tile's first row
    tile_len,           # runtime
    past0,              # runtime: total_kv - s_len (absolute position of q row 0)
    tile_init,          # runtime: first tile -- initialize the running state
    tile_final,         # runtime: last tile -- normalize and emit fp16 output
    tile_masked,        # runtime: tile crosses the causal boundary
    n_q_heads: tl.constexpr,
    QK_DIM: tl.constexpr,
    D_nope: tl.constexpr,
    D_nope_hi: tl.constexpr,    # largest power-of-2 <= D_nope (128 for both 128 and 192)
    D_nope_lo_pad: tl.constexpr,  # next power-of-2 of (D_nope - D_nope_hi), 0 when D_nope is pow2
    D_r: tl.constexpr,
    D_v: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """MHA-form prefill over one up-projected past tile. The compressed cache stays the
    source of truth; each tile of it is expanded to per-head K/V once per chunk, and this
    kernel attends over the expansion -- ~2.8x fewer FLOPs per (query, past token) than
    absorbed-form attention, because the contraction widths are the true head dims rather
    than the latent width. The softmax state lives in global memory between tile launches
    (same-stream ordering makes the read-modify-write safe), so no combine pass is needed.

    The tile-position flags are RUNTIME values, deliberately: one compiled kernel serves
    every tile at every chunk depth, so warming any single-tile prefill warms the whole
    prefill path (perf.py's warmup, and the generator's first long prompt, rely on kernel
    specialization being independent of past_len)."""
    pid_m = tl.program_id(0)
    head = tl.program_id(1)

    if tile_masked != 0:
        n_hi = tl.maximum(
            tl.minimum(tile_len, past0 + tl.minimum((pid_m + 1) * BLOCK_M, s_len) - tile_start),
            0,
        )
    else:
        n_hi = tile_len

    # Queries strictly before this tile have no causal keys here; if this is an intermediate
    # tile their running softmax state is unchanged.
    if n_hi == 0 and tile_init == 0 and tile_final == 0:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    valid_m = offs_m < s_len
    q_abs = past0 + offs_m

    offs_hi = tl.arange(0, D_nope_hi)
    D_nope_lo: tl.constexpr = D_nope - D_nope_hi
    offs_lo = tl.arange(0, D_nope_lo_pad if D_nope_lo_pad > 0 else 1)
    lo_ok = offs_lo < D_nope_lo
    offs_r = tl.arange(0, D_r if D_r > 0 else 1)
    offs_v = tl.arange(0, D_v)
    qk_scale_log2e = scale * 1.4426950408889634

    sb = head * s_len + offs_m
    if tile_init != 0:
        m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        l = tl.full((BLOCK_M,), 0.0, tl.float32)
        acc = tl.zeros((BLOCK_M, D_v), tl.float32)
    else:
        m = tl.load(state_m + sb, mask = valid_m, other = -float("inf"))
        l = tl.load(state_l + sb, mask = valid_m, other = 0.0)
        acc = tl.load(state_acc + sb[:, None] * D_v + offs_v[None, :],
                      mask = valid_m[:, None], other = 0.0)

    if n_hi > 0:
        qb = q + ((q_row0 + offs_m[:, None]) * n_q_heads + head) * QK_DIM
        q_n0 = tl.load(qb + offs_hi[None, :], mask = valid_m[:, None], other = 0.0)
        if D_nope_lo_pad > 0:
            if D_nope_lo_pad > D_nope_lo:
                q_n1 = tl.load(qb + D_nope_hi + offs_lo[None, :],
                               mask = valid_m[:, None] & lo_ok[None, :], other = 0.0)
            else:
                q_n1 = tl.load(qb + D_nope_hi + offs_lo[None, :], mask = valid_m[:, None], other = 0.0)
        if D_r > 0:
            q_p = tl.load(qb + D_nope + offs_r[None, :], mask = valid_m[:, None], other = 0.0)

        for n0 in range(0, n_hi, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            in_r = offs_n < n_hi

            k_n0 = tl.load(k_nope + offs_n[:, None] * (n_q_heads * D_nope) + head * D_nope + offs_hi[None, :],
                           mask = in_r[:, None], other = 0.0)
            scores = tl.dot(q_n0, tl.trans(k_n0))
            if D_nope_lo_pad > 0:
                if D_nope_lo_pad > D_nope_lo:
                    k_n1 = tl.load(k_nope + offs_n[:, None] * (n_q_heads * D_nope) + head * D_nope + D_nope_hi + offs_lo[None, :],
                                   mask = in_r[:, None] & lo_ok[None, :], other = 0.0)
                else:
                    k_n1 = tl.load(k_nope + offs_n[:, None] * (n_q_heads * D_nope) + head * D_nope + D_nope_hi + offs_lo[None, :],
                                   mask = in_r[:, None], other = 0.0)
                scores = tl.dot(q_n1, tl.trans(k_n1), acc = scores)
            if D_r > 0:
                k_p = tl.load(k_pe + offs_n[:, None] * D_r + offs_r[None, :],
                              mask = in_r[:, None], other = 0.0)
                scores = tl.dot(q_p, tl.trans(k_p), acc = scores)
            scores = scores * qk_scale_log2e

            valid = valid_m[:, None] & in_r[None, :]
            if tile_masked != 0:
                valid = valid & ((tile_start + offs_n)[None, :] <= q_abs[:, None])
            scores = tl.where(valid, scores, -float("inf"))

            m_new = tl.maximum(m, tl.max(scores, axis = 1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
            l = l * alpha + tl.sum(p, axis = 1)

            v_t = tl.load(v + offs_n[:, None] * (n_q_heads * D_v) + head * D_v + offs_v[None, :],
                          mask = in_r[:, None], other = 0.0)
            acc *= alpha[:, None]
            acc = tl.dot(p.to(v_t.dtype), v_t, acc)
            m = m_new

    if tile_final != 0:
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        ob = out + ((q_row0 + offs_m[:, None]) * n_q_heads + head) * D_v
        tl.store(ob + offs_v[None, :], out_tile, mask = valid_m[:, None])
    else:
        tl.store(state_m + sb, m, mask = valid_m)
        tl.store(state_l + sb, l, mask = valid_m)
        tl.store(state_acc + sb[:, None] * D_v + offs_v[None, :], acc, mask = valid_m[:, None])


_sm_count = {}

# Largest MHA-prefill q tile that fits in shared memory, probed per (device, dims); see
# mla_attn_triton_prefill_mha
_mha_block_m = {}


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if hasattr(device, "index") else device
    if idx not in _sm_count:
        _sm_count[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _sm_count[idx]


def mla_kv_append(
    ckv_new: torch.Tensor,      # (bsz, length, D_c)
    kpe_new: torch.Tensor,      # (bsz, length, D_r)
    ckv_cache: torch.Tensor,    # (pages, page_size, 1, D_c)
    kpe_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
):
    bsz, length, D_c = ckv_new.shape
    D_r = kpe_new.shape[-1]
    page_size = ckv_cache.shape[1]
    if length == 0:
        return
    with torch.cuda.device(ckv_new.device):
        _mla_kv_update_kernel[(bsz * length,)](
            ckv_new, kpe_new, ckv_cache, kpe_cache, block_table, cache_seqlens,
            block_table.shape[1], length, page_size, D_c, D_r,
            num_warps = 4, num_stages = 2,
        )
    _dbg_sync("mla_kv_append", ckv_new.device)


def mla_plane_append(
    rows_new: torch.Tensor,     # (bsz, length, D)
    plane_cache: torch.Tensor,  # (pages, page_size, D) or any layout flattening to that
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
):
    """Append per-token rows to a paged fp16 side plane (DSA indexer keys)."""
    bsz, length, D = rows_new.shape
    page_size = plane_cache.shape[1]
    if length == 0:
        return
    with torch.cuda.device(rows_new.device):
        _mla_plane_update_kernel[(bsz * length,)](
            rows_new.contiguous(), plane_cache, block_table, cache_seqlens,
            block_table.shape[1], length, page_size, D,
            num_warps = 2, num_stages = 2,
        )
    _dbg_sync("mla_plane_append", rows_new.device)


def mla_kv_quant_append(
    ckv_new: torch.Tensor,      # (bsz, length, D_c) fp16
    kpe_new: torch.Tensor,      # (bsz, length, D_r) fp16
    qk: torch.Tensor,           # (pages, page_size, D_c // 32 * bits) int32
    sk: torch.Tensor,           # (pages, page_size, D_c // 32) fp16
    kpe_cache: torch.Tensor,    # (pages, page_size, 1, D_r) fp16
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    bits: int,
    scratch: dict | None = None,
):
    """Quantize new latent rows straight into the paged cache and copy their rope keys.

    The quantization runs through the same CUDA kernel as the MHA quantized cache
    (quant_cache_cont: H32 rotation, absmax midpoint grid, bit-plane packing), into contiguous
    row temporaries that a small Triton kernel then scatters to pages. That keeps the packed
    format bit-identical to CacheLayer_quant's, so the shared plane loaders read it as-is."""
    from ...ext import exllamav3_ext as ext
    bsz, length, D_c = ckv_new.shape
    D_r = kpe_new.shape[-1]
    page_size = qk.shape[1]
    if length == 0:
        return
    rows = bsz * length
    groups = D_c // 32
    w_tot = groups * bits

    tmp_q = g_tensor_cache.get(ckv_new.device, (rows, w_tot), torch.int, "mla_qtmp")
    tmp_s = g_tensor_cache.get(ckv_new.device, (rows, groups), torch.half, "mla_stmp")

    _dbg_sync(f"upstream-of-append rows={rows} (not an MLA kernel)", ckv_new.device)
    ext.quant_cache_cont(ckv_new.reshape(rows, D_c).contiguous(), tmp_q, tmp_s, 0.0)
    _dbg_sync(f"quant_cache_cont rows={rows} bits={bits}", ckv_new.device)
    with torch.cuda.device(ckv_new.device):
        _mla_kv_quant_scatter_kernel[(rows,)](
            tmp_q, tmp_s, kpe_new.reshape(rows, D_r).contiguous(),
            qk, sk, kpe_cache, block_table, cache_seqlens,
            block_table.shape[1], length, page_size,
            w_tot, triton.next_power_of_2(w_tot), groups, D_r,
            num_warps = 2, num_stages = 2,
        )
    _dbg_sync("mla_kv_quant_scatter", ckv_new.device)


def mla_attn_triton_decode(
    q_lat: torch.Tensor,        # (H, bsz * q_len, D_c) fp16, absorbed, head-major
    q_pe: torch.Tensor,         # (H, bsz * q_len, D_r) fp16, head-major
    ckv_cache: torch.Tensor,    # (pages, page_size, 1, D_c)
    kpe_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    bsz: int,
    q_len: int,
    causal: bool = True,
    softmax_scale: float | None = None,
    pre_appended_len: int = 0,
    out: torch.Tensor | None = None,
    block_h: int | None = None,
    block_n: int | None = None,
    num_splits: int | None = None,
    max_kv_len: int | None = None,
    scratch: dict | None = None,
    qc: tuple | None = None,    # (scales, bits): ckv_cache is the packed int32 tensor
    qc_trans: bool = True,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> torch.Tensor:
    n_q_heads, n_rows, D_c = q_lat.shape
    D_r = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    assert n_rows == bsz * q_len

    if qc is not None:
        from .triton_paged import _get_h32
        ckv_scales, qc_bits = qc
        assert ckv_cache.shape[-1] == D_c // 32 * qc_bits
        h32 = _get_h32(q_lat.device)
        if _qc_trans_override is not None:
            qc_trans = _qc_trans_override != "0"
    else:
        ckv_scales, qc_bits, h32 = q_lat, 0, q_lat

    if out is None:
        out = torch.empty_like(q_lat)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D_c + D_r)

    block_m = triton.next_power_of_2(q_len)
    if block_h is None:
        # 16 rows fills the tl.dot M axis; more heads per program means fewer redundant passes
        # over the latent cache, which is what keeps large-head-count models compute-bound
        block_h = max(16 // block_m, 1)
    block_h = min(block_h, max(1, triton.next_power_of_2(n_q_heads)))
    block_rows = block_m * block_h
    if block_n is None:
        # qc: one big expanded tile per iteration, no pipelining (the expansion is ALU work the
        # scheduler overlaps anyway); swept best on Ampere/Ada/Blackwell at 512-wide latents.
        # fp16: smaller tiles, deeper pipeline. Small-smem devices step down the ladder (smem.py)
        bn0 = (32 if D_c <= 512 else 16) if qc is None else (_qc_bn_override or 64)
    else:
        bn0 = block_n
    if num_stages is None:
        num_stages = 3 if qc is None else 1
    if num_warps is None:
        num_warps = 4 if qc is None else 8
    # kv tile first, then head tile, then pipeline depth (smem.py); the stock config leads
    if block_n is None:
        candidates = [(bh, bn, ns) for ns in range(num_stages, 0, -1)
                      for bh in halving_ladder(block_h, 1) for bn in halving_ladder(bn0)]
    else:
        candidates = [(block_h, block_n, num_stages)]
    num_pages_per_seq = block_table.shape[1]

    max_k_len = num_pages_per_seq * page_size
    if max_kv_len is not None:
        max_k_len = min(max_k_len, max_kv_len)

    # Workspace is sized to the device cap, NOT the live split count: num_splits tracks
    # max_k_len (context), and sizing the buffers to it would keep a new tensor-cache entry
    # for every 4*block_n tokens of context growth (hundreds of MB of dead workspace over a
    # long session). The kernels only touch the first programs * num_splits * block_rows
    # rows of the cap-sized buffers
    target = 2 * _get_sm_count(q_lat.device)

    def prepare(cfg):
        """Head-block count, split count, workspace and the split kernel's argument list for
        one (head tile, kv tile, stages) config."""
        block_h, block_n, _ = cfg
        block_rows = block_m * block_h
        h_blocks = triton.cdiv(n_q_heads, block_h)
        programs = bsz * h_blocks
        splits_cap = max(1, min(target // programs, 128))
        splits = num_splits
        if splits is None:
            splits = max(1, min(splits_cap, triton.cdiv(max_k_len, 4 * block_n)))
        else:
            splits_cap = max(splits_cap, splits)
        split_len = triton.cdiv(triton.cdiv(max_k_len, splits), block_n) * block_n
        if splits > 1:
            n_o = programs * splits_cap * block_rows * D_c
            n_ml = programs * splits_cap * block_rows * 2
            if scratch is not None:
                buf = scratch.get(n_o)
                if buf is None:
                    buf = scratch[n_o] = (
                        torch.empty(n_o, dtype = torch.float32, device = q_lat.device),
                        torch.empty(n_ml, dtype = torch.float32, device = q_lat.device),
                    )
                partial_o, partial_ml = buf
            else:
                # Shared across layers on the device (sequential use on one stream)
                partial_o = g_tensor_cache.get(q_lat.device, (n_o,), torch.float, "mla_dec_po")
                partial_ml = g_tensor_cache.get(q_lat.device, (n_ml,), torch.float, "mla_dec_ml")
        else:
            partial_o = partial_ml = q_lat
        args = (
            q_lat, q_pe, ckv_cache, kpe_cache, ckv_scales, h32, block_table, cache_seqlens, out,
            partial_o, partial_ml,
            split_len, num_pages_per_seq, splits,
            qc_bits, bool(qc_trans), False, bsz, q_len, pre_appended_len, n_q_heads, page_size, D_c, D_r, float(softmax_scale),
            bool(causal), splits == 1,
            block_m, block_h, block_rows, block_n,
        )
        return args, splits, split_len, partial_o, partial_ml, programs, block_rows

    with torch.cuda.device(q_lat.device):
        pick_key = (D_c, D_r, qc_bits, bool(qc_trans), q_len, bool(causal), num_warps, candidates[0])
        block_h, block_n, num_stages = pick_config(
            q_lat.device, "mla_attn_decode", pick_key, candidates,
            lambda cfg: shared_bytes(_mla_decode_split_kernel, prepare(cfg)[0], num_warps = num_warps, num_stages = cfg[2]))
    args, num_splits, split_len, partial_o, partial_ml, programs, block_rows = prepare((block_h, block_n, num_stages))

    if _debug_sync:
        _dbg_sync("upstream-of-decode (not an MLA kernel)", q_lat.device)
        _dbg_snap = (cache_seqlens.cpu().tolist(), block_table.cpu())
    with torch.cuda.device(q_lat.device):
        _mla_decode_split_kernel[(programs, num_splits)](
            *args, num_warps = num_warps, num_stages = num_stages,
        )
        try:
            _dbg_sync("mla_decode_split", q_lat.device)
        except RuntimeError:
            print(f" !! mla_decode_split fault: grid=({programs},{num_splits}) bsz={bsz} q_len={q_len} "
                  f"H={n_q_heads} D_c={D_c} D_r={D_r} qc_bits={qc_bits} qc_trans={qc_trans} "
                  f"block m/h/rows/n={block_m}/{block_h}/{block_rows}/{block_n} "
                  f"split_len={split_len} npps={num_pages_per_seq} max_k_len={max_k_len} "
                  f"warps={num_warps} stages={num_stages} dev={q_lat.device} "
                  f"pre_app={pre_appended_len} causal={causal} "
                  f"cache={tuple(ckv_cache.shape)} kpe={tuple(kpe_cache.shape)} "
                  f"bt={tuple(block_table.shape)} out={tuple(out.shape)}")
            # The device context is poisoned, but host-side copies made BEFORE the launch may
            # still be readable on some driver states; try to dump the invariants
            try:
                sl, bt = _dbg_snap
                print(f" !! seqlens={sl} (+pre_app={pre_appended_len}; capacity npps*ps={num_pages_per_seq * page_size})")
                print(f" !! bt min={int(bt.min())} max={int(bt.max())} total_pages={ckv_cache.shape[0]}")
                print(f" !! invariant seqlen: {all(x + pre_appended_len <= num_pages_per_seq * page_size for x in sl)}")
                used = [bt[i, : (sl[i] + pre_appended_len + page_size - 1) // page_size] for i in range(bsz)]
                print(f" !! used-page ids in range: "
                      f"{all(int(u.min()) >= 0 and int(u.max()) < ckv_cache.shape[0] for u in used if u.numel())}")
                print(f" !! used pages per row: {[u.tolist() for u in used]}")
            except Exception as e2:
                print(f" !! dump failed: {e2}")
            raise
        if num_splits > 1:
            block_d = min(64, D_c)
            _mla_decode_combine_kernel[(programs, D_c // block_d)](
                partial_o, partial_ml, out, h32, num_splits,
                qc_bits, bsz, q_len, n_q_heads, D_c, block_m, block_h, block_rows, block_d,
                num_warps = 4, num_stages = 1,
            )
            _dbg_sync("mla_decode_combine", q_lat.device)
    return out


def mla_absorb(q: torch.Tensor, w_uk_flat: torch.Tensor, n_q_heads: int, qk_nope_head_dim: int):
    """(R, H, qk_head_dim) token-major queries -> (H, R, kv_lora_rank) head-major absorbed
    queries, W_UK read from the flat layout."""
    R, H, qk_dim = q.shape
    D_c = w_uk_flat.shape[0]
    out = torch.empty((H, R, D_c), dtype = torch.half, device = q.device)
    block_m = min(64, triton.next_power_of_2(max(R, 16)))
    with torch.cuda.device(q.device):
        _mla_absorb_kernel[(triton.cdiv(R, block_m), D_c // 128, H)](
            q, w_uk_flat, out, R,
            H, qk_dim, H * qk_dim, qk_nope_head_dim, triton.next_power_of_2(qk_nope_head_dim), D_c,
            block_m, 128,
            num_warps = 4, num_stages = 2,
        )
    _dbg_sync("mla_absorb", q.device)
    return out


def mla_unfold_block_k(device, n_q_heads: int, D_c: int, v_head_dim: int, block_m: int) -> int:
    """K tile of _mla_unfold_kernel: 128 where it fits the device's shared memory, halved until it does
    otherwise (64 KB parts at D_v 256: the W_UV tile alone is BLOCK_K x D_v halves). A loop tile only: the
    grid and output are unchanged"""
    def probe(bk):
        R = block_m
        o_lat = torch.empty((n_q_heads, R, D_c), dtype = torch.half, device = device)
        w = torch.empty((D_c, n_q_heads * v_head_dim), dtype = torch.half, device = device)
        out = torch.empty((R, n_q_heads, v_head_dim), dtype = torch.half, device = device)
        return shared_bytes(_mla_unfold_kernel, (o_lat, w, out, R, n_q_heads, D_c, v_head_dim, block_m, bk),
                            num_warps = 4, num_stages = 2)
    return pick_config(device, "mla_unfold", (n_q_heads, D_c, v_head_dim, block_m), halving_ladder(128), probe)


def mla_unfold(o_lat: torch.Tensor, w_uv_flat: torch.Tensor, v_head_dim: int):
    """(H, R, kv_lora_rank) head-major latent output -> (R, H, v_head_dim) token-major."""
    H, R, D_c = o_lat.shape
    out = torch.empty((R, H, v_head_dim), dtype = torch.half, device = o_lat.device)
    block_m = min(64, triton.next_power_of_2(max(R, 16)))
    with torch.cuda.device(o_lat.device):
        block_k = mla_unfold_block_k(o_lat.device, H, D_c, v_head_dim, block_m)
        _mla_unfold_kernel[(triton.cdiv(R, block_m), H)](
            o_lat, w_uv_flat, out, R,
            H, D_c, v_head_dim,
            block_m, block_k,
            num_warps = 4, num_stages = 2,
        )
    _dbg_sync("mla_unfold", o_lat.device)
    return out


def mla_attn_triton_prefill_mha(
    q: torch.Tensor,            # (R, H, qk_head_dim) fp16, token-major, R = bsz * q_len
    w_uk_flat: torch.Tensor,    # (D_c, H * D_nope) fp16
    w_uv_flat: torch.Tensor,    # (D_c, H * D_v) fp16
    ckv_cache: torch.Tensor,    # fp16 pages or packed int32
    kpe_cache: torch.Tensor,
    block_table: torch.Tensor,
    host_seqlens: list,         # per-batch PRE-append lengths (host ints; prefill is not graphed)
    bsz: int,
    q_len: int,
    v_head_dim: int,
    qk_nope_head_dim: int,
    softmax_scale: float,
    pre_appended_len: int = 0,
    qc: tuple | None = None,
    scratch: dict | None = None,
    tile_size: int = 4096,
    block_m: int = 128,
    block_n: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> torch.Tensor:
    """MHA-form prefill: the past is up-projected from the compressed cache in tiles (gather +
    dequant, then two plain GEMMs against the flattened kv_b halves), and a per-tile kernel
    attends with running softmax state. Returns (R, H, v_head_dim) fp16 token-major, the
    direct o_proj input; neither absorb nor unfold bmm is involved on this path."""
    R, H, qk_dim = q.shape
    assert R == bsz * q_len
    D_c = w_uk_flat.shape[0]
    D_r = qk_dim - qk_nope_head_dim
    page_size = kpe_cache.shape[1]
    dev = q.device

    # 99KB-smem devices (SM120 / consumer Ampere+) cannot hold the default 128-row q tile at
    # these head dims, and 64 KB parts (RDNA, Turing) at head dims of 256 not even the kv tiles
    # beside a 32-row one; pick the largest config that fits once via smem.pick_config
    d_nope_hi = 1 << (qk_nope_head_dim.bit_length() - 1)
    d_nope_lo = qk_nope_head_dim - d_nope_hi
    d_nope_lo_pad = triton.next_power_of_2(d_nope_lo) if d_nope_lo > 0 else 0

    if qc is not None:
        from .triton_paged import _get_h32
        ckv_scales, qc_bits = qc
        h32 = _get_h32(dev)
    else:
        ckv_scales, qc_bits, h32 = q, 0, q

    # Workspace is bounded by (tile_size, chunk length), NOT by context length, and only ONE tile
    # of up-projected K/V ever exists at a time. These are prefill-sized (128 MiB per buffer at a
    # 2048-row tile), so they are allocated per call from the caching allocator rather than kept
    # in g_tensor_cache, which is reserved for small buffers; a caller that runs the same shape
    # repeatedly can pass its own scratch dict
    def sbuf(key, shape, dtype):
        if scratch is not None:
            buf = scratch.get(key)
            if buf is None or buf.shape != torch.Size(shape):
                buf = scratch[key] = torch.empty(shape, dtype = dtype, device = dev)
            return buf
        return torch.empty(shape, dtype = dtype, device = dev)

    ts = tile_size
    ckv_t = sbuf("mha_ckv", (ts, D_c), torch.half)
    kpe_t = sbuf("mha_kpe", (ts, D_r), torch.half)
    k_nope_t = sbuf("mha_kn", (ts, H * qk_nope_head_dim), torch.half)
    v_t = sbuf("mha_v", (ts, H * v_head_dim), torch.half)
    qb = -(-q_len // 2048) * 2048
    state_m = sbuf("mha_m", (H * qb,), torch.float)[: H * q_len].view(H, q_len)
    state_l = sbuf("mha_l", (H * qb,), torch.float)[: H * q_len].view(H, q_len)
    state_acc = sbuf("mha_acc", (H * qb * v_head_dim,), torch.float) \
        [: H * q_len * v_head_dim].view(H, q_len, v_head_dim)
    out = torch.empty((R, H, v_head_dim), dtype = torch.half, device = dev)

    npps = block_table.shape[1]
    ladder = []
    bm_, bn_, ns_ = block_m, block_n, num_stages
    while True:
        ladder.append((bm_, bn_, ns_))
        if bm_ > 32:
            bm_ //= 2
        elif ns_ > 1:
            ns_ = 1
        elif bn_ > 16:
            bn_ //= 2
        else:
            break
    with torch.cuda.device(dev):
        pick_key = (qk_dim, v_head_dim, qk_nope_head_dim, D_r, block_m, block_n, num_warps, num_stages)
        block_m, block_n, num_stages = pick_config(
            dev, "mla_prefill_mha", pick_key, ladder,
            lambda cfg: shared_bytes(
                _mla_prefill_mha_kernel,
                (q, k_nope_t, v_t, kpe_t, state_m, state_l, state_acc, out,
                 0, q_len, 0, ts, 0, 1, 1, 1,
                 H, qk_dim, qk_nope_head_dim, d_nope_hi, d_nope_lo_pad,
                 D_r, v_head_dim, float(softmax_scale), cfg[0], cfg[1]),
                num_warps = num_warps, num_stages = cfg[2],
            ),
        )
        for b in range(bsz):
            total = int(host_seqlens[b]) + pre_appended_len
            past0 = total - q_len
            tiles = [(a, min(a + ts, total)) for a in range(0, total, ts)]
            for ti, (a, e) in enumerate(tiles):
                tl_len = e - a
                _mla_gather_tile_kernel[(triton.cdiv(tl_len, 64),)](
                    ckv_cache, kpe_cache, ckv_scales, h32, block_table,
                    ckv_t, kpe_t, a, tl_len, npps, b,
                    qc_bits, page_size, D_c, D_r, 64,
                    num_warps = 4, num_stages = 2,
                )
                # Up-projection as two plain contiguous GEMMs (never the strided-batched form)
                torch.mm(ckv_t[:tl_len], w_uk_flat, out = k_nope_t[:tl_len])
                torch.mm(ckv_t[:tl_len], w_uv_flat, out = v_t[:tl_len])
                _mla_prefill_mha_kernel[(triton.cdiv(q_len, block_m), H)](
                    q, k_nope_t, v_t, kpe_t,
                    state_m, state_l, state_acc, out,
                    b * q_len, q_len, a, tl_len, past0,
                    int(ti == 0), int(ti == len(tiles) - 1), int(e - 1 > past0),
                    H, qk_dim, qk_nope_head_dim, d_nope_hi, d_nope_lo_pad,
                    D_r, v_head_dim, float(softmax_scale),
                    block_m, block_n,
                    num_warps = num_warps, num_stages = num_stages,
                )
    _dbg_sync("mla_prefill_mha", dev)
    return out


def mla_attn_triton_prefill(
    q_lat: torch.Tensor,        # (H, bsz * q_len, D_c) head-major
    q_pe: torch.Tensor,         # (H, bsz * q_len, D_r) head-major
    ckv_cache: torch.Tensor,
    kpe_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    bsz: int,
    q_len: int,
    causal: bool = True,
    softmax_scale: float | None = None,
    pre_appended_len: int = 0,
    out: torch.Tensor | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    qc: tuple | None = None,    # (scales, bits): ckv_cache is the packed int32 tensor
    qc_trans: bool = True,
    num_warps: int = 8,
    num_stages: int | None = None,
) -> torch.Tensor:
    n_q_heads, n_rows, D_c = q_lat.shape
    D_r = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    assert n_rows == bsz * q_len

    if qc is not None:
        from .triton_paged import _get_h32
        ckv_scales, qc_bits = qc
        assert ckv_cache.shape[-1] == D_c // 32 * qc_bits
        h32 = _get_h32(q_lat.device)
    else:
        ckv_scales, qc_bits, h32 = q_lat, 0, q_lat

    if block_n is None:
        block_n = 32 if qc is None else 64
    if num_stages is None:
        num_stages = 2 if qc is None else 1
    # q tile, then kv tile, stepped down on small-smem devices (smem.py)
    if block_m is None:
        bm0 = 32 if qc is None else 16
        candidates = [(bm0, block_n, num_stages)] + [
            (bm, bn, ns) for ns in range(num_stages, 0, -1) for bn in halving_ladder(block_n)
            for bm in halving_ladder(bm0) if (bm, bn, ns) != (bm0, block_n, num_stages)]
    else:
        candidates = [(block_m, block_n, num_stages)]

    if out is None:
        out = torch.empty_like(q_lat)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D_c + D_r)

    def args_for(cfg):
        bm, bn, _ = cfg
        return (
            q_lat, q_pe, ckv_cache, kpe_cache, ckv_scales, h32, block_table, cache_seqlens, out,
            block_table.shape[1], q_len, n_rows,
            qc_bits, bool(qc_trans), pre_appended_len, n_q_heads, page_size, D_c, D_r, float(softmax_scale),
            bool(causal), bm, bn,
        )

    with torch.cuda.device(q_lat.device):
        pick_key = (D_c, D_r, qc_bits, bool(qc_trans), bool(causal), num_warps, candidates[0])
        block_m, block_n, num_stages = pick_config(
            q_lat.device, "mla_attn_prefill", pick_key, candidates,
            lambda cfg: shared_bytes(_mla_prefill_kernel, args_for(cfg), num_warps = num_warps, num_stages = cfg[2]))
        _mla_prefill_kernel[(triton.cdiv(q_len, block_m), bsz * n_q_heads)](
            *args_for((block_m, block_n, num_stages)), num_warps = num_warps, num_stages = num_stages,
        )
    _dbg_sync("mla_prefill", q_lat.device)
    return out
