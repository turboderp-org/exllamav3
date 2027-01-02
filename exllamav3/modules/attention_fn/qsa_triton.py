"""
Triton kernels for the QSA indexer stages of the graph-captured decode path (BC_Attention,
Qwen3.8-Flash-Next). The selection machinery is shared with the DSA/kpool stack: the raw-key
plane append reuses _mla_plane_update_kernel, scoring reuses _dsa_indexer_fewq_kernel over the
pooled plane (QSA's relu(q.k).sum(heads) * dk**-0.5 is the DSA weighted-relu score with uniform
head weights), top-k is the capture-safe radix top-k, and the block->token expansion reuses
_dsa_pool_expand_kernel. Its tail convention (the query's incomplete pool as raw tokens)
matches QSA's forced tail block.

QSA-specific:

  - _qsa_stage_kernel: split the fused index_qk_proj output into compact per-head RMS-normed
    queries and compact raw keys (the projection emits [q_heads || raw_k] in one row).
  - _qsa_pool_update_kernel: (re)build the pooled block keys touched by an append: fp32 mean
    over the block's raw keys, RMS norm, partial NEOX rope at the block START position, computed
    on the fly from inv_freq (no cached sin/cos tables). Partial blocks are written but never
    selected (the scoring bound admits only complete blocks), and the write that completes a
    block sees all its members. Every write is idempotent and capture/warmup-safe.
  - _qsa_sparse_split_kernel: gathered GQA flash-decoding over the selected token indices.
    Structure and partial layout follow _paged_attn_decode_split_kernel (one program per
    (batch, kv_head, h_block, split), same partial_o/partial_ml layout), so the standard
    _paged_attn_decode_combine_kernel reduces the splits unchanged. Causality lives in
    the selection: -1 indices mask out, everything else was emitted <= the query position.
    PAGED = 0 drops the block-table indirection: indices address flat (rows, kvh, hd) K/V
    directly (the nc path, where each "batch" is one query row of a from-scratch forward).

The sparse kernels assume one index list per query row (rows cannot share K/V tiles): the
paged/BC form runs decode rows (q_len == 1), the flat form any (B * S) row set. All bounds are
runtime arguments or derived on device, so the kernels are CUDA-graph-safe.
"""

import os
import torch

import triton
import triton.language as tl

from ...util.backend import ROCM
from ...util.tensor import g_tensor_cache
from .smem import pick_config, pick_fastest_config, cached_config, shared_bytes, halving_ladder, NoFittingConfig
from .triton_paged import combine_subtiles, _qc_load_kt, _qc_load_v, _rot_h32, _get_h32, _get_dummy_f32

# Exact union-grouped QSA sparse prefill: groups G consecutive query rows so shared selected
# blocks are loaded once from K/V cache into SRAM and masked per (query, block). 0 disables.
_qsa_union_enable = os.environ.get("EXL3_QSA_UNION", "1") != "0"
_QSA_UNION_MIN_R = 256

@triton.jit(do_not_specialize = ["R"])
def _qsa_stage_kernel(
    qk,                  # (R, (H_i + 1) * D) fp16 fused index_qk_proj output
    q_norm_w,            # (D,) fp16
    q_out,               # (R, H_i, D) fp16, RMS-normed (rope is applied afterwards)
    k_out,               # (R, D) fp16 raw keys, unnormed/unroped
    R,
    eps: tl.constexpr,
    H_i: tl.constexpr,
    D: tl.constexpr,
):
    """One program per (row, head): heads 0..H_i-1 are query heads (normed with the
    RMSNorm's +1 constant bias), head H_i is the raw key (plain copy-out)."""
    row = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, D)
    x = tl.load(qk + row * ((H_i + 1) * D) + h * D + offs)
    if h < H_i:
        xf = x.to(tl.float32)
        var = tl.sum(xf * xf, axis = 0) / D
        y = xf * tl.rsqrt(var + eps) * (tl.load(q_norm_w + offs).to(tl.float32) + 1.0)
        tl.store(q_out + (row * H_i + h) * D + offs, y.to(tl.float16))
    else:
        tl.store(k_out + row * D + offs, x)


@triton.jit(do_not_specialize = ["num_pages_per_row", "append_len"])
def _qsa_pool_update_kernel(
    raw_plane,           # flat (pages * page_size, D) fp16 raw indexer keys
    pool_plane,          # flat (pages * page_size // P, D) fp16 pooled keys
    k_norm_w,            # (D,) fp16
    inv_freq,            # (ROPE_R // 2,) fp32
    block_table,         # (bsz, num_pages_per_row) i32
    cache_seqlens,       # (bsz,) i32, pre-append counts
    num_pages_per_row,
    append_len,
    page_size: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    ROPE_R: tl.constexpr,        # partial rotary width (the main attention's rotate_dims)
    attn_factor: tl.constexpr,
    eps: tl.constexpr,
    MAXPOOLS: tl.constexpr,      # grid height: append_len // P + 1
):
    """(Re)build the pooled keys of the blocks touched by this append: fp32 mean of the
    present raw keys, RMS norm (+1 constant bias), partial NEOX rope at the block start.
    The fp16 rounding points match the eager path (mean -> fp16, norm -> fp16, rope math in
    fp16 with fp16-rounded sin/cos). The three segments (rope lo/hi halves, pass-through)
    are separate register vectors so the NEOX pair rotation needs no in-register shuffle."""
    b = tl.program_id(0)
    pi = tl.program_id(1)
    pos0 = tl.load(cache_seqlens + b)
    t_end = pos0 + append_len
    pool = pos0 // P + pi
    if pool * P >= t_end:
        return

    HALF: tl.constexpr = ROPE_R // 2
    PASS: tl.constexpr = D - ROPE_R
    # The pass-through lanes as their own vector where their count is a power of two, else as the whole row
    # masked down to them
    PS_W: tl.constexpr = PASS if (PASS & (PASS - 1)) == 0 else D
    offs_h = tl.arange(0, HALF)
    if PASS > 0:
        offs_p = D - PS_W + tl.arange(0, PS_W)
        ps_ok = offs_p >= ROPE_R
    bt = block_table + b * num_pages_per_row
    # Pools never straddle pages (page_size % P == 0): one scalar page lookup per pool
    phys0 = tl.load(bt + (pool * P) // page_size)
    row0 = phys0.to(tl.int64) * page_size + (pool * P) % page_size

    if (P & (P - 1)) == 0:
        offs_j = tl.arange(0, P)
        valid_j = (pool * P + offs_j) < t_end
        rows = row0 + offs_j
        acc_lo = tl.sum(tl.load(raw_plane + rows[:, None] * D + offs_h[None, :],
                                mask = valid_j[:, None], other = 0.0).to(tl.float32), axis = 0)
        acc_hi = tl.sum(tl.load(raw_plane + rows[:, None] * D + HALF + offs_h[None, :],
                                mask = valid_j[:, None], other = 0.0).to(tl.float32), axis = 0)
        if PASS > 0:
            acc_ps = tl.sum(tl.load(raw_plane + rows[:, None] * D + offs_p[None, :],
                                    mask = valid_j[:, None] & ps_ok[None, :], other = 0.0).to(tl.float32), axis = 0)
        cnt = tl.sum(valid_j.to(tl.float32), axis = 0)
    else:
        acc_lo = tl.zeros((HALF,), tl.float32)
        acc_hi = tl.zeros((HALF,), tl.float32)
        if PASS > 0:
            acc_ps = tl.zeros((PS_W,), tl.float32)
        cnt = 0.0
        for j in range(P):
            if pool * P + j < t_end:
                row = raw_plane + (row0 + j) * D
                acc_lo += tl.load(row + offs_h).to(tl.float32)
                acc_hi += tl.load(row + HALF + offs_h).to(tl.float32)
                if PASS > 0:
                    acc_ps += tl.load(row + offs_p, mask = ps_ok, other = 0.0).to(tl.float32)
                cnt += 1.0

    # fp32 mean -> fp16 (the norm reads the rounded values, like the eager path)
    m_lo = (acc_lo / cnt).to(tl.float16).to(tl.float32)
    m_hi = (acc_hi / cnt).to(tl.float16).to(tl.float32)
    ssq = tl.sum(m_lo * m_lo, axis = 0) + tl.sum(m_hi * m_hi, axis = 0)
    if PASS > 0:
        m_ps = (acc_ps / cnt).to(tl.float16).to(tl.float32)
        ssq += tl.sum(m_ps * m_ps, axis = 0)
    rstd = tl.rsqrt(ssq / D + eps)
    y_lo = (m_lo * rstd * (tl.load(k_norm_w + offs_h).to(tl.float32) + 1.0)).to(tl.float16)
    y_hi = (m_hi * rstd * (tl.load(k_norm_w + HALF + offs_h).to(tl.float32) + 1.0)).to(tl.float16)

    # Partial NEOX rope at the block start: pair (d, d + HALF) shares frequency d
    pos_f = (pool * P).to(tl.float32)
    fr = tl.load(inv_freq + offs_h) * pos_f
    cosv = (tl.cos(fr) * attn_factor).to(tl.float16)
    sinv = (tl.sin(fr) * attn_factor).to(tl.float16)
    r_lo = y_lo * cosv - y_hi * sinv
    r_hi = y_hi * cosv + y_lo * sinv

    prow = pool_plane + (phys0.to(tl.int64) * (page_size // P) + pool % (page_size // P)) * D
    tl.store(prow + offs_h, r_lo)
    tl.store(prow + HALF + offs_h, r_hi)
    if PASS > 0:
        y_ps = (m_ps * rstd * (tl.load(k_norm_w + offs_p, mask = ps_ok, other = 0.0).to(tl.float32) + 1.0)).to(tl.float16)
        tl.store(prow + offs_p, y_ps, mask = ps_ok)


@triton.jit(do_not_specialize = ["num_pages_per_row"])
def _qsa_prep_kernel(
    qk,                  # (bsz * Q_LEN, (H_i + 1) * D) fp16 fused index_qk_proj output
    q_norm_w,            # (D,) fp16
    k_norm_w,            # (D,) fp16
    q_out,               # (bsz * Q_LEN, H_i, D) fp16 normed + partial-NEOX roped (unused when HAS_Q == 0)
    raw_plane,           # flat (pages * page_size, D) fp16 raw indexer keys
    pool_plane,          # flat (pages * page_size // P, D) fp16 pooled keys
    inv_freq,            # (ROPE_R // 2,) fp32
    block_table,         # (bsz, num_pages_per_row) i32
    cache_seqlens,       # (bsz,) i32, pre-append counts
    num_pages_per_row,
    page_size: tl.constexpr,
    P: tl.constexpr,
    H_i: tl.constexpr,
    D: tl.constexpr,
    ROPE_R: tl.constexpr,
    attn_factor: tl.constexpr,
    q_eps: tl.constexpr,
    k_eps: tl.constexpr,
    Q_LEN: tl.constexpr,
    HAS_Q: tl.constexpr,
):
    """Consolidated QSA indexer prep: replaces _qsa_stage_kernel + _mla_plane_update_kernel +
    _qsa_pool_update_kernel + query rope_gr with ONE launch.
    Grid: (bsz, Q_PROGS + Q_LEN + MAXPOOLS) where Q_PROGS = Q_LEN * H_i if HAS_Q else 0.
    Three disjoint CTA roles (zero cross-CTA sync, race-free for any bsz and Q_LEN):
      1) [0, Q_PROGS): query heads -> RMSNorm (+1) + partial NEOX RoPE at cache_seqlens[b] + s -> q_out
      2) [Q_PROGS, Q_PROGS + Q_LEN): raw_k direct paged scatter -> raw_plane
      3) [Q_PROGS + Q_LEN, ...): pool block update reading pre-existing tokens (t < pos0) from
         raw_plane and current-step tokens (t >= pos0) directly from read-only qk -> pool_plane."""
    b = tl.program_id(0)
    p = tl.program_id(1)
    Q_PROGS: tl.constexpr = (Q_LEN * H_i) if HAS_Q else 0

    HALF: tl.constexpr = ROPE_R // 2
    PASS: tl.constexpr = D - ROPE_R
    PS_W: tl.constexpr = PASS if (PASS & (PASS - 1)) == 0 else D
    offs_h = tl.arange(0, HALF)
    if PASS > 0:
        offs_p = D - PS_W + tl.arange(0, PS_W)
        ps_ok = offs_p >= ROPE_R

    pos0 = tl.load(cache_seqlens + b)

    if HAS_Q and p < Q_PROGS:
        s = p // H_i
        h = p % H_i
        src = qk + ((b * Q_LEN + s) * (H_i + 1) + h) * D
        x_lo = tl.load(src + offs_h).to(tl.float32)
        x_hi = tl.load(src + HALF + offs_h).to(tl.float32)
        ssq = tl.sum(x_lo * x_lo, axis = 0) + tl.sum(x_hi * x_hi, axis = 0)
        if PASS > 0:
            x_ps = tl.load(src + offs_p, mask = ps_ok, other = 0.0).to(tl.float32)
            ssq += tl.sum(x_ps * x_ps, axis = 0)
        rstd = tl.rsqrt(ssq / D + q_eps)
        y_lo = (x_lo * rstd * (tl.load(q_norm_w + offs_h).to(tl.float32) + 1.0)).to(tl.float16).to(tl.float32)
        y_hi = (x_hi * rstd * (tl.load(q_norm_w + HALF + offs_h).to(tl.float32) + 1.0)).to(tl.float16).to(tl.float32)

        pos_f = (pos0 + s).to(tl.float32)
        fr = tl.load(inv_freq + offs_h) * pos_f
        cosv = tl.cos(fr) * attn_factor
        sinv = tl.sin(fr) * attn_factor
        r_lo = (y_lo * cosv - y_hi * sinv).to(tl.float16)
        r_hi = (y_hi * cosv + y_lo * sinv).to(tl.float16)

        dst = q_out + ((b * Q_LEN + s) * H_i + h) * D
        tl.store(dst + offs_h, r_lo)
        tl.store(dst + HALF + offs_h, r_hi)
        if PASS > 0:
            y_ps = (x_ps * rstd * (tl.load(q_norm_w + offs_p, mask = ps_ok, other = 0.0).to(tl.float32) + 1.0)).to(tl.float16)
            tl.store(dst + offs_p, y_ps, mask = ps_ok)
    elif p < Q_PROGS + Q_LEN:
        s = p - Q_PROGS
        pos = pos0 + s
        bt = block_table + b * num_pages_per_row
        phys = tl.load(bt + pos // page_size)
        src = qk + ((b * Q_LEN + s) * (H_i + 1) + H_i) * D
        dst = raw_plane + (phys.to(tl.int64) * page_size + pos % page_size) * D
        offs_d = tl.arange(0, D)
        tl.store(dst + offs_d, tl.load(src + offs_d))
    else:
        pi = p - Q_PROGS - Q_LEN
        t_end = pos0 + Q_LEN
        pool = pos0 // P + pi
        if pool * P >= t_end:
            return
        bt = block_table + b * num_pages_per_row
        phys0 = tl.load(bt + (pool * P) // page_size)
        row0 = phys0.to(tl.int64) * page_size + (pool * P) % page_size

        acc_lo = tl.zeros((HALF,), tl.float32)
        acc_hi = tl.zeros((HALF,), tl.float32)
        if PASS > 0:
            acc_ps = tl.zeros((PS_W,), tl.float32)
        cnt = 0.0
        for j in range(P):
            t = pool * P + j
            if t < t_end:
                if t < pos0:
                    src = raw_plane + (row0 + j) * D
                else:
                    src = qk + ((b * Q_LEN + (t - pos0)) * (H_i + 1) + H_i) * D
                acc_lo += tl.load(src + offs_h).to(tl.float32)
                acc_hi += tl.load(src + HALF + offs_h).to(tl.float32)
                if PASS > 0:
                    acc_ps += tl.load(src + offs_p, mask = ps_ok, other = 0.0).to(tl.float32)
                cnt += 1.0

        m_lo = (acc_lo / cnt).to(tl.float16).to(tl.float32)
        m_hi = (acc_hi / cnt).to(tl.float16).to(tl.float32)
        ssq = tl.sum(m_lo * m_lo, axis = 0) + tl.sum(m_hi * m_hi, axis = 0)
        if PASS > 0:
            m_ps = (acc_ps / cnt).to(tl.float16).to(tl.float32)
            ssq += tl.sum(m_ps * m_ps, axis = 0)
        rstd = tl.rsqrt(ssq / D + k_eps)
        y_lo = (m_lo * rstd * (tl.load(k_norm_w + offs_h).to(tl.float32) + 1.0)).to(tl.float16)
        y_hi = (m_hi * rstd * (tl.load(k_norm_w + HALF + offs_h).to(tl.float32) + 1.0)).to(tl.float16)

        pos_f = (pool * P).to(tl.float32)
        fr = tl.load(inv_freq + offs_h) * pos_f
        cosv = (tl.cos(fr) * attn_factor).to(tl.float16)
        sinv = (tl.sin(fr) * attn_factor).to(tl.float16)
        r_lo = y_lo * cosv - y_hi * sinv
        r_hi = y_hi * cosv + y_lo * sinv

        prow = pool_plane + (phys0.to(tl.int64) * (page_size // P) + pool % (page_size // P)) * D
        tl.store(prow + offs_h, r_lo)
        tl.store(prow + HALF + offs_h, r_hi)
        if PASS > 0:
            y_ps = (m_ps * rstd * (tl.load(k_norm_w + offs_p, mask = ps_ok, other = 0.0).to(tl.float32) + 1.0)).to(tl.float16)
            tl.store(prow + offs_p, y_ps, mask = ps_ok)


@triton.jit(do_not_specialize = ["k_len", "num_pages_per_seq", "num_splits", "split_len"])
def _qsa_sparse_split_kernel(
    q,                   # (bsz, 1, n_q_heads, head_dim) fp16, normed + roped
    k_cache,             # fp16 (pages, page_size, n_kv_heads, head_dim)
    v_cache,
    block_table,
    indices,             # (bsz, K_pad) i32 selected token positions, -1 padded
    partial_o,
    partial_ml,
    k_len,               # runtime: valid width of the index rows
    num_pages_per_seq,
    num_splits,
    split_len,
    k_scales,            # (rows, token_dim // 32) fp16 group scales (QCK > 0)
    v_scales,            # same for V (QCV > 0)
    h32,                 # (32, 32) fp16 H32 / sqrt(32) (QCK or QCV > 0)
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    K_pad: tl.constexpr,
    scale: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGED: tl.constexpr = 1,
    QCK: tl.constexpr = 0,   # packed quantized K pages (bits), 0 = fp16
    QCV: tl.constexpr = 0,   # packed quantized V pages (bits), 0 = fp16
    FINAL: tl.constexpr = False, # single-split direct fp16 write to partial_o (skips combine)
    SEQ: tl.constexpr = 1,   # query rows per job (block_table has one row per job)
):
    """Gathered GQA flash-decoding phase 1 over an index list, q_len == 1: one program per
    (batch, kv_head, h_block, split), iterating the row's indices instead of the sequential
    kv range. Same partial layout as _paged_attn_decode_split_kernel, so the standard
    combine kernel reduces the splits. When FINAL=True (num_splits == 1), normalizes,
    inverse-rotates (if QCV > 0), and stores fp16 directly to partial_o."""
    pid = tl.program_id(0)
    split = tl.program_id(1)

    group_size = n_q_heads // n_kv_heads
    h_blocks = tl.cdiv(group_size, BLOCK_H)
    h_block = pid % h_blocks
    bh = pid // h_blocks
    batch = bh // n_kv_heads
    kv_head = bh - batch * n_kv_heads

    rows = tl.arange(0, BLOCK_H)
    row_h_local = h_block * BLOCK_H + rows
    q_head = kv_head * group_size + row_h_local
    valid_row = row_h_local < group_size

    n_start = split * split_len
    n_end = tl.minimum(n_start + split_len, k_len)

    offs_d = tl.arange(0, head_dim)
    q_base = (batch.to(tl.int64) * n_q_heads + q_head) * head_dim

    if n_start >= n_end:
        if FINAL:
            tl.store(partial_o + q_base[:, None] + offs_d[None, :],
                     tl.zeros((BLOCK_H, head_dim), tl.float16),
                     mask = valid_row[:, None])
        else:
            if split < num_splits:
                ml_base = (pid * num_splits + split) * BLOCK_H * 2
                tl.store(partial_ml + ml_base + rows * 2, tl.full((BLOCK_H,), -float("inf"), tl.float32))
                tl.store(partial_ml + ml_base + rows * 2 + 1, tl.zeros((BLOCK_H,), tl.float32))
        return

    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask = valid_row[:, None], other = 0.0)
    if QCK > 0:
        # Packed keys live in the H32-rotated domain: rotate q once, scores stay exact
        q_tile = _rot_h32(q_tile, h32, BLOCK_H, head_dim)

    qk_scale_log2e = scale * 1.4426950408889634
    m = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_H,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_H, head_dim), tl.float32)

    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        idx = tl.load(indices + batch * K_pad + offs_n, mask = offs_n < n_end, other = -1)
        # On the single-split prefill path (FINAL=True), skipping all-(-1) padded tiles
        # yields ~1.7-2x on padded rows and improves occupancy; on split-decode (FINAL=False,
        # 1-2 tiles/split) keep the loop branch-free so pipelining stays intact.
        has_any = (tl.max(idx, axis = 0) >= 0) if FINAL else True
        if has_any:
            valid_n = idx >= 0
            idx_c = tl.where(valid_n, idx, 0)
            if PAGED:
                phys = tl.load(block_table + (batch // SEQ) * num_pages_per_seq + idx_c // page_size,
                               mask = valid_n, other = 0)
                tok = phys.to(tl.int64) * page_size + idx_c % page_size
            else:
                tok = idx_c.to(tl.int64)

            if QCK > 0:
                k_tile = _qc_load_kt(k_cache, k_scales, tok, kv_head, offs_d, valid_n, QCK, n_kv_heads, head_dim, head_dim)
            else:
                k_ptrs = k_cache + ((tok[:, None] * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
                k_tile = tl.trans(tl.load(k_ptrs, mask = valid_n[:, None], other = 0.0))
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

            valid = valid_row[:, None] & valid_n[None, :]
            scores = tl.where(valid, scores, -float("inf"))

            m_new = tl.maximum(m, tl.max(scores, axis = 1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
            l = l * alpha + tl.sum(p, axis = 1)

            if QCV > 0:
                # Rotated-domain values: partials stay rotated when FINAL=False
                v_tile = _qc_load_v(v_cache, v_scales, tok, kv_head, offs_d, valid_n, QCV, n_kv_heads, head_dim, head_dim)
            else:
                v_ptrs = v_cache + ((tok[:, None] * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
                v_tile = tl.load(v_ptrs, mask = valid_n[:, None], other = 0.0)
            acc *= alpha[:, None]
            acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
            m = m_new

    if FINAL:
        denom = tl.where(l == 0.0, 1.0, l)
        o_tile = (acc / denom[:, None]).to(tl.float16)
        if QCV > 0:
            o_tile = _rot_h32(o_tile, h32, BLOCK_H, head_dim)
        tl.store(partial_o + q_base[:, None] + offs_d[None, :], o_tile, mask = valid_row[:, None])
    else:
        if split < num_splits:
            po_base = (pid * num_splits + split) * BLOCK_H * head_dim
            tl.store(partial_o + po_base + rows[:, None] * head_dim + offs_d[None, :], acc)
            ml_base = (pid * num_splits + split) * BLOCK_H * 2
            tl.store(partial_ml + ml_base + rows * 2, m)
            tl.store(partial_ml + ml_base + rows * 2 + 1, l)


_sm_counts = {}

def _get_sms(dev):
    if dev.index not in _sm_counts:
        _sm_counts[dev.index] = torch.cuda.get_device_properties(dev.index).multi_processor_count
    return _sm_counts[dev.index]


def qsa_sparse_attend_rows(
    q: torch.Tensor,               # (R, n_q_heads, head_dim) fp16, normed + roped
    k: torch.Tensor,               # (rows, n_kv_heads, head_dim) fp16 (paged: flat cache view)
    v: torch.Tensor,
    indices: torch.Tensor,         # (R, K_pad) int32, -1 padded: flat k/v row indices, or
                                   # per-sequence cache positions in the paged form
    sm_scale: float,
    block_table: torch.Tensor | None = None,   # (R, num_pages) int32, one row per query row
    page_size: int = 0,
    qc: tuple | None = None,       # (k_scales, v_scales, k_bits, v_bits): k / v are the packed
                                   # int32 pages (CacheLayer_quant), dequantized online
    n_kv_heads: int | None = None, # required with qc (the packed rows carry no head axis)
) -> torch.Tensor:
    """Eager gathered GQA attention, one index list per query row: the sparse prefill /
    eager-fallback form of the BC sparse decode kernels. block_table = None runs the flat
    (non-paged) variant over contiguous K/V (the nc path); with a block table, indices are
    cache positions mapped through it (the cached path). Splits size to the grid, so few
    rows (decode fallback) still fill the device. Returns (R, n_q_heads, head_dim) fp16."""
    from .triton_paged import _paged_attn_decode_combine_kernel
    R, H, hd = q.shape
    if qc is not None:
        k_scales, v_scales, k_bits, v_bits = qc
        assert n_kv_heads is not None and block_table is not None, \
            "qsa_sparse_attend_rows: packed K/V requires n_kv_heads and a block table"
        kvh = n_kv_heads
        h32 = _get_h32(q.device)
    else:
        k_scales, v_scales, k_bits, v_bits = q, q, 0, 0
        kvh = k.shape[1]
        h32 = q
    group = H // kvh
    BLOCK_H = 16
    BLOCK_N = 32
    h_blocks = triton.cdiv(group, BLOCK_H)
    programs = R * kvh * h_blocks
    K_pad = indices.shape[1]
    dev = q.device
    paged = block_table is not None
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous() \
        and indices.is_contiguous() and k_scales.is_contiguous() and v_scales.is_contiguous()
    assert not paged or (block_table.is_contiguous() and (block_table.ndim == 1 or block_table.shape[0] == R))

    splits = max(1, min(2 * _get_sms(dev) // programs, -(-K_pad // BLOCK_N), 128))
    final = splits == 1
    o = torch.empty((R, H, hd), dtype = torch.half, device = dev)
    bt_arg = block_table if paged else indices
    npr = (block_table.shape[1] if block_table.ndim == 2 else 0) if paged else 0
    ps = page_size if paged else 1

    # Triton JIT launches on the CURRENT device; with a model split across GPUs this
    # layer's device need not be current
    with torch.cuda.device(dev):
        ladder = [(bn, ns) for ns in (2, 1) for bn in halving_ladder(BLOCK_N)]
        pick_key = (H, kvh, hd, K_pad, paged, k_bits, v_bits, final, BLOCK_H, ladder[0])
        dummy_f = _get_dummy_f32(dev)
        block_n, num_stages = pick_config(
            dev, "qsa_sparse_split", pick_key, ladder,
            lambda cfg: shared_bytes(
                _qsa_sparse_split_kernel,
                (q, k, v, bt_arg, indices, o if final else dummy_f, dummy_f,
                 K_pad, npr, splits, K_pad, k_scales, v_scales, h32),
                n_q_heads = H, n_kv_heads = kvh, page_size = ps,
                head_dim = hd, K_pad = K_pad, scale = float(sm_scale),
                BLOCK_H = BLOCK_H, BLOCK_N = cfg[0], PAGED = 1 if paged else 0,
                QCK = k_bits, QCV = v_bits, FINAL = final,
                num_warps = 4, num_stages = cfg[1],
            ),
        )
        per_split = -(-K_pad // splits)
        split_len = -(-per_split // block_n) * block_n
        if final:
            _qsa_sparse_split_kernel[(programs, 1)](
                q, k, v, bt_arg, indices, o, dummy_f,
                K_pad, npr, 1, split_len,
                k_scales, v_scales, h32,
                n_q_heads = H, n_kv_heads = kvh, page_size = ps,
                head_dim = hd, K_pad = K_pad, scale = float(sm_scale),
                BLOCK_H = BLOCK_H, BLOCK_N = block_n, PAGED = 1 if paged else 0,
                QCK = k_bits, QCV = v_bits, FINAL = True,
                num_warps = 4, num_stages = num_stages,
            )
        else:
            partial_o = g_tensor_cache.get_scratch(dev, programs * splits * BLOCK_H * hd, torch.float, "qsa_part_o", R)
            partial_ml = g_tensor_cache.get_scratch(dev, programs * splits * BLOCK_H * 2, torch.float, "qsa_part_ml", R)
            _qsa_sparse_split_kernel[(programs, splits)](
                q, k, v, bt_arg, indices, partial_o, partial_ml,
                K_pad, npr, splits, split_len,
                k_scales, v_scales, h32,
                n_q_heads = H, n_kv_heads = kvh, page_size = ps,
                head_dim = hd, K_pad = K_pad, scale = float(sm_scale),
                BLOCK_H = BLOCK_H, BLOCK_N = block_n, PAGED = 1 if paged else 0,
                QCK = k_bits, QCV = v_bits, FINAL = False,
                num_warps = 4, num_stages = num_stages,
            )
            rows_sub, d_sub = combine_subtiles(BLOCK_H, hd)
            _paged_attn_decode_combine_kernel[(programs, (BLOCK_H // rows_sub) * (hd // d_sub))](
                partial_o, partial_ml, o, h32, splits, partial_ml,
                QCV = v_bits, HAS_SINKS = False, q_len = 1, n_q_heads = H, n_kv_heads = kvh,
                head_dim = hd, HD_PAD = hd, V_DIM = hd, BLOCK_ROWS = BLOCK_H,
                ROWS_SUB = rows_sub, D_SUB = d_sub,
                num_warps = 4, num_stages = 1,
            )
    return o


# ----------------------------------------------------------------------------------------------
# Exact union-grouped QSA sparse prefill (fp16 and 2..8-bit quantized K/V, R >= 256)
#
# Consecutive query tokens select heavily overlapping sets of compressed blocks (~60-75%
# overlap for G=5 tokens on Qwen3.8). Packing G * group_size query heads into BM=64 and
# iterating the sorted union of their selected blocks loads each shared K/V block once instead
# of G times while keeping exact per-(query, block) selection + causal masking.
# ----------------------------------------------------------------------------------------------

@triton.jit(do_not_specialize = ["R", "pos0", "nb"])
def _qsa_union_pack_kernel(
    pool_idx,       # (R, KP_pool) i32 selected complete pool ids, -1 padded
    keys,           # (n_groups, G * (K_sel + 1)) i32 out: (blk << 3) | j, or 0x7FFFFFFF
    R,
    pos0,           # absolute cache position of row 0
    nb,             # total blocks visible to the last row (including any incomplete tail block)
    K_sel: tl.constexpr,    # valid columns in pool_idx (block_topk)
    KP_pool: tl.constexpr,  # row stride of pool_idx
    CR: tl.constexpr,       # compress_ratio
    G: tl.constexpr,        # query rows per group (<= 8)
    BK: tl.constexpr,
):
    """Pack each group's selected block ids + query lane into a fixed-size int32 array
    independent of context length: key = (blk << 3) | j for valid blocks, 0x7FFFFFFF otherwise."""
    g = tl.program_id(0)
    j = tl.program_id(1)
    row = g * G + j
    STRIDE_Q: tl.constexpr = K_sel + 1
    L: tl.constexpr = G * STRIDE_Q
    k_base = keys + g.to(tl.int64) * L + j * STRIDE_Q
    SENTINEL: tl.constexpr = 0x7FFFFFFF

    if row >= R:
        for k0 in range(0, STRIDE_Q, BK):
            ok = k0 + tl.arange(0, BK)
            tl.store(k_base + ok, tl.full((BK,), SENTINEL, tl.int32), mask = ok < STRIDE_Q)
        return

    p_base = pool_idx + row.to(tl.int64) * KP_pool
    for k0 in range(0, K_sel, BK):
        ok = k0 + tl.arange(0, BK)
        in_k = ok < K_sel
        blk = tl.load(p_base + ok, mask = in_k, other = -1)
        valid = in_k & (blk >= 0) & (blk < nb)
        packed = tl.where(valid, (blk << 3) | j, SENTINEL)
        tl.store(k_base + ok, packed, mask = in_k)

    # Mark the incomplete tail block iff this query does not finish a complete pool
    # (matches _dsa_pool_expand_kernel: vis = pos + 1, tcount = vis % CR)
    vis = pos0 + row + 1
    tb = vis // CR
    has_tail = ((vis % CR) != 0) & (tb < nb)
    tl.store(k_base + K_sel, tl.where(has_tail, (tb << 3) | j, SENTINEL))


@triton.jit(do_not_specialize = ["max_u"])
def _qsa_union_dedup_kernel(
    sorted_keys,     # (n_groups, L) i32 sorted ascending: (blk << 3) | j, 0x7FFFFFFF padded
    block_table,     # (num_pages,) i32 (unused when PAGED == 0)
    union_phys,      # (n_groups, max_u) i32 physical start token of each block
    union_blks,      # (n_groups, max_u) i32 logical block id (strictly ascending)
    union_masks_i32, # (n_groups, max_u // 4) i32 zeroed; 4 uint8 bitmasks packed per int32
    union_len,       # (n_groups,) i32 compacted count per group
    any_blk,         # (nb,) u8 zeroed (written when MARK_ANY == 1)
    max_u,           # multiple of 4
    L: tl.constexpr,
    CR: tl.constexpr,
    page_size: tl.constexpr,
    PAGED: tl.constexpr,
    MARK_ANY: tl.constexpr,
    BC: tl.constexpr,
):
    """Deduplicate one group's sorted packed keys in O(L) work (independent of context length),
    emitting strictly ascending block ids, their physical token starts, and OR-reduced query masks."""
    g = tl.program_id(0)
    SENTINEL: tl.constexpr = 0x7FFFFFFF
    sk_base = sorted_keys + g.to(tl.int64) * L
    up_base = union_phys + g.to(tl.int64) * max_u
    ub_base = union_blks + g.to(tl.int64) * max_u
    um_base = union_masks_i32 + g.to(tl.int64) * (max_u // 4)
    out_pos = 0
    op = tl.arange(0, BC)
    for p0 in range(0, L, BC):
        p = p0 + op
        in_rng = p < L
        key = tl.load(sk_base + p, mask = in_rng, other = SENTINEL)
        valid = in_rng & (key != SENTINEL)
        if tl.max(valid.to(tl.int32), axis = 0) > 0:
            blk = key >> 3
            bit = 1 << (key & 7)
            prev_key = tl.load(sk_base + p - 1, mask = valid & (p > 0), other = SENTINEL)
            is_head = valid & ((p == 0) | ((prev_key >> 3) != blk))
            dst = out_pos + tl.cumsum(is_head.to(tl.int32), axis = 0) - 1
            cnt = tl.sum(is_head.to(tl.int32), axis = 0)
            if cnt > 0:
                tok0 = blk * CR
                if PAGED:
                    phys = tl.load(block_table + tok0 // page_size, mask = is_head, other = 0)
                    ptok0 = phys * page_size + tok0 % page_size
                else:
                    ptok0 = tok0
                tl.store(up_base + dst, ptok0, mask = is_head)
                tl.store(ub_base + dst, blk, mask = is_head)
                if MARK_ANY:
                    tl.store(any_blk + blk, tl.full((BC,), 1, tl.uint8), mask = is_head)
            tl.atomic_or(um_base + (dst >> 2), bit << ((dst & 3) * 8), mask = valid)
            out_pos += cnt
    tl.store(union_len + g, out_pos)


@triton.jit(do_not_specialize = ["max_u", "n_groups"])
def _qsa_union_slice_bounds_kernel(
    union_blks,     # (n_groups, max_u) i32 strictly ascending in [0, union_len[g])
    union_len,      # (n_groups,) i32
    cutoffs,        # (n_slices + 1,) i32: cutoffs[0]=0, cutoffs[s]=uniq_blks[s*cap], cutoffs[n_slices]=nb
    u_cuts,         # (n_slices + 1, n_groups) i32 out
    max_u,
    n_groups,
    STEPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    """Binary-search each group's sorted union_blks for the KV-slice boundary cutoffs."""
    g = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
    s = tl.program_id(1)
    valid_g = g < n_groups
    U = tl.load(union_len + g, mask = valid_g, other = 0)
    target = tl.load(cutoffs + s)
    ub_base = union_blks + g.to(tl.int64) * max_u
    lo = tl.zeros((BLOCK_G,), tl.int32)
    hi = U
    for _ in tl.static_range(STEPS):
        active = valid_g & (lo < hi)
        mid = (lo + hi) >> 1
        val = tl.load(ub_base + mid, mask = active, other = 0)
        go_right = active & (val < target)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(active & ~go_right, mid, hi)
    tl.store(u_cuts + s.to(tl.int64) * n_groups + g, lo, mask = valid_g)


@triton.jit(do_not_specialize = ["R", "pos0", "kv_rows", "max_u", "slice_first", "slice_last"])
def _qsa_union_attn_kernel(
    q,              # (R, n_q_heads, head_dim) fp16
    k_cache,        # (kv_rows, n_kv_heads, head_dim) fp16
    v_cache,        # (kv_rows, n_kv_heads, head_dim) fp16
    union_phys,     # (n_groups, max_u) i32
    union_blks,     # (n_groups, max_u) i32
    union_masks,    # (n_groups, max_u) u8
    union_len,      # (n_groups,) i32
    o,              # (R, n_q_heads, head_dim) fp16
    R,
    pos0,
    kv_rows,
    max_u,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    CR: tl.constexpr,
    scale: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BLOCK_BLKS: tl.constexpr,
    SPLIT_D: tl.constexpr,
    k_scales = None,
    v_scales = None,
    h32 = None,
    QCK: tl.constexpr = 0,
    QCV: tl.constexpr = 0,
    acc_buf = None,             # (R, n_q_heads, head_dim) fp32 (SLICE_MODE == 1 only)
    ml_buf = None,              # (2, R, n_q_heads) fp32 (SLICE_MODE == 1 only)
    u_lo_ptr = None,            # (n_groups,) i32 (SLICE_MODE == 1 only)
    u_hi_ptr = None,            # (n_groups,) i32 (SLICE_MODE == 1 only)
    slice_first = 1,            # runtime 0/1 (SLICE_MODE == 1 only)
    slice_last = 1,             # runtime 0/1 (SLICE_MODE == 1 only)
    SLICE_MODE: tl.constexpr = 0,
    PARTS: tl.constexpr = 1,    # > 1: head_dim as a batch of parts shared by the warps, FP16 only
):
    kv_head = tl.program_id(0)
    g = tl.program_id(1)
    GROUP_SIZE: tl.constexpr = n_q_heads // n_kv_heads
    BLOCK_N: tl.constexpr = BLOCK_BLKS * CR
    HD2: tl.constexpr = head_dim // 2
    # Sorted union_blks: only the trailing blocks can hold any query's incomplete tail block
    TAIL_GUARD: tl.constexpr = (G + CR - 1) // CR + 1

    U = tl.load(union_len + g)
    if SLICE_MODE:
        u_lo = tl.load(u_lo_ptr + g)
        u_hi = tl.load(u_hi_ptr + g)
        if (u_lo >= u_hi) & (slice_first == 0) & (slice_last == 0):
            return
    else:
        u_lo = 0
        u_hi = U

    om = tl.arange(0, BM)
    q_local = om // GROUP_SIZE
    h_local = om - q_local * GROUP_SIZE
    q_row = g * G + q_local
    valid_m = (q_local < G) & (q_row < R)
    q_head = kv_head * GROUP_SIZE + h_local
    q_bit = (1 << tl.minimum(q_local, 7)).to(tl.uint8)
    q_pos = pos0 + q_row
    qk_scale_log2e: tl.constexpr = scale * 1.4426950408889634
    q_base = q + (q_row[:, None].to(tl.int64) * n_q_heads + q_head[:, None]) * head_dim

    if PARTS > 1:
        HDP: tl.constexpr = head_dim // PARTS
        offs_p = tl.arange(0, PARTS)[:, None, None] * HDP + tl.arange(0, HDP)[None, None, :]
        valid_p = valid_m[None, :, None]
        q_tile = tl.load(q_base[None, :, :] + offs_p, mask = valid_p, other = 0.0)
        if SLICE_MODE and slice_first == 0:
            acc_base = acc_buf + (q_row[:, None].to(tl.int64) * n_q_heads + q_head[:, None]) * head_dim
            acc = tl.load(acc_base[None, :, :] + offs_p, mask = valid_p, other = 0.0)
        else:
            acc = tl.zeros((PARTS, BM, HDP), tl.float32)
    elif SPLIT_D:
        od0 = tl.arange(0, HD2)
        od1 = HD2 + od0
        q0 = tl.load(q_base + od0[None, :], mask = valid_m[:, None], other = 0.0)
        q1 = tl.load(q_base + od1[None, :], mask = valid_m[:, None], other = 0.0)
        if QCK > 0:
            q0 = _rot_h32(q0, h32, BM, HD2)
            q1 = _rot_h32(q1, h32, BM, HD2)
        if SLICE_MODE and slice_first == 0:
            acc_base = acc_buf + (q_row[:, None].to(tl.int64) * n_q_heads + q_head[:, None]) * head_dim
            acc0 = tl.load(acc_base + od0[None, :], mask = valid_m[:, None], other = 0.0)
            acc1 = tl.load(acc_base + od1[None, :], mask = valid_m[:, None], other = 0.0)
        else:
            acc0 = tl.zeros((BM, HD2), tl.float32)
            acc1 = tl.zeros((BM, HD2), tl.float32)
    else:
        offs_d = tl.arange(0, head_dim)
        q_tile = tl.load(q_base + offs_d[None, :], mask = valid_m[:, None], other = 0.0)
        if QCK > 0:
            q_tile = _rot_h32(q_tile, h32, BM, head_dim)
        if SLICE_MODE and slice_first == 0:
            acc_base = acc_buf + (q_row[:, None].to(tl.int64) * n_q_heads + q_head[:, None]) * head_dim
            acc = tl.load(acc_base + offs_d[None, :], mask = valid_m[:, None], other = 0.0)
        else:
            acc = tl.zeros((BM, head_dim), tl.float32)

    up_base = union_phys + g.to(tl.int64) * max_u
    ub_base = union_blks + g.to(tl.int64) * max_u
    um_base = union_masks + g.to(tl.int64) * max_u

    if SLICE_MODE and slice_first == 0:
        ml_off = q_row.to(tl.int64) * n_q_heads + q_head
        ml_stride = R.to(tl.int64) * n_q_heads
        m = tl.load(ml_buf + ml_off, mask = valid_m, other = -float("inf"))
        l = tl.load(ml_buf + ml_stride + ml_off, mask = valid_m, other = 0.0)
    else:
        m = tl.full((BM,), -float("inf"), tl.float32)
        l = tl.full((BM,), 0.0, tl.float32)
    on = tl.arange(0, BLOCK_N)
    ob_idx = on // CR
    or_idx = on - ob_idx * CR

    for u0 in range(u_lo, u_hi, BLOCK_BLKS):
        u_off = u0 + ob_idx
        u_valid = u_off < u_hi
        ptok = tl.load(up_base + u_off, mask = u_valid, other = 0).to(tl.int64) + or_idx
        kv_valid = u_valid & (ptok < kv_rows)
        bmask = tl.load(um_base + u_off, mask = u_valid, other = 0)
        kv_row_base = (ptok[:, None] * n_kv_heads + kv_head) * head_dim

        if PARTS > 1:
            k_tile = tl.load(k_cache + kv_row_base[None, :, :] + offs_p, mask = kv_valid[None, :, None], other = 0.0)
            scores = tl.sum(tl.dot(q_tile, tl.permute(k_tile, (0, 2, 1))), axis = 0) * qk_scale_log2e
        elif SPLIT_D and QCK > 0:
            # Each half of a packed head is a run of whole 32-value groups, so it loads as a head of
            # its own (head_dim / 2, twice the heads per row)
            k0 = _qc_load_kt(k_cache, k_scales, ptok, kv_head * 2, od0, kv_valid, QCK, n_kv_heads * 2, HD2, HD2)
            scores = tl.dot(q0, k0)
            k1 = _qc_load_kt(k_cache, k_scales, ptok, kv_head * 2 + 1, od0, kv_valid, QCK, n_kv_heads * 2, HD2, HD2)
            scores = tl.dot(q1, k1, scores) * qk_scale_log2e
        elif QCK > 0:
            k_tile = _qc_load_kt(
                k_cache, k_scales, ptok, kv_head, offs_d, kv_valid,
                QCK, n_kv_heads, head_dim, head_dim,
            )
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e
        elif SPLIT_D:
            k0 = tl.trans(tl.load(k_cache + kv_row_base + od0[None, :], mask = kv_valid[:, None], other = 0.0))
            scores = tl.dot(q0, k0)
            k1 = tl.trans(tl.load(k_cache + kv_row_base + od1[None, :], mask = kv_valid[:, None], other = 0.0))
            scores = tl.dot(q1, k1, scores) * qk_scale_log2e
        else:
            k_tile = tl.trans(tl.load(k_cache + kv_row_base + offs_d[None, :], mask = kv_valid[:, None], other = 0.0))
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

        valid = valid_m[:, None] & kv_valid[None, :] & ((bmask[None, :] & q_bit[:, None]) != 0)
        if u0 + BLOCK_BLKS + TAIL_GUARD >= U:
            blk = tl.load(ub_base + u_off, mask = u_valid, other = 0)
            valid = valid & ((blk * CR + or_idx)[None, :] <= q_pos[:, None])
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis = 1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l = l * alpha + tl.sum(p, axis = 1)
        ph = p.to(tl.float16)

        if PARTS > 1:
            v_tile = tl.load(v_cache + kv_row_base[None, :, :] + offs_p, mask = kv_valid[None, :, None], other = 0.0)
            acc = tl.dot(tl.broadcast_to(ph[None, :, :], (PARTS, BM, BLOCK_N)), v_tile, acc * alpha[None, :, None])
        elif SPLIT_D and QCV > 0:
            v0 = _qc_load_v(v_cache, v_scales, ptok, kv_head * 2, od0, kv_valid, QCV, n_kv_heads * 2, HD2, HD2)
            acc0 = tl.dot(ph, v0, acc0 * alpha[:, None])
            v1 = _qc_load_v(v_cache, v_scales, ptok, kv_head * 2 + 1, od0, kv_valid, QCV, n_kv_heads * 2, HD2, HD2)
            acc1 = tl.dot(ph, v1, acc1 * alpha[:, None])
        elif QCV > 0:
            v_tile = _qc_load_v(
                v_cache, v_scales, ptok, kv_head, offs_d, kv_valid,
                QCV, n_kv_heads, head_dim, head_dim,
            )
            acc = tl.dot(ph, v_tile, acc * alpha[:, None])
        elif SPLIT_D:
            v0 = tl.load(v_cache + kv_row_base + od0[None, :], mask = kv_valid[:, None], other = 0.0)
            acc0 = tl.dot(ph, v0, acc0 * alpha[:, None])
            v1 = tl.load(v_cache + kv_row_base + od1[None, :], mask = kv_valid[:, None], other = 0.0)
            acc1 = tl.dot(ph, v1, acc1 * alpha[:, None])
        else:
            v_tile = tl.load(v_cache + kv_row_base + offs_d[None, :], mask = kv_valid[:, None], other = 0.0)
            acc = tl.dot(ph, v_tile, acc * alpha[:, None])
        m = m_new

    if SLICE_MODE and slice_last == 0:
        ml_off = q_row.to(tl.int64) * n_q_heads + q_head
        acc_base = acc_buf + ml_off[:, None] * head_dim
        ml_stride = R.to(tl.int64) * n_q_heads
        if PARTS > 1:
            tl.store(acc_base[None, :, :] + offs_p, acc, mask = valid_p)
        elif SPLIT_D:
            tl.store(acc_base + od0[None, :], acc0, mask = valid_m[:, None])
            tl.store(acc_base + od1[None, :], acc1, mask = valid_m[:, None])
        else:
            tl.store(acc_base + offs_d[None, :], acc, mask = valid_m[:, None])
        tl.store(ml_buf + ml_off, m, mask = valid_m)
        tl.store(ml_buf + ml_stride + ml_off, l, mask = valid_m)
    else:
        denom = tl.where(l == 0.0, 1.0, l)
        o_base = o + (q_row[:, None].to(tl.int64) * n_q_heads + q_head[:, None]) * head_dim
        if PARTS > 1:
            tl.store(o_base[None, :, :] + offs_p, (acc / denom[None, :, None]).to(tl.float16), mask = valid_p)
        elif SPLIT_D:
            o0 = (acc0 / denom[:, None]).to(tl.float16)
            o1 = (acc1 / denom[:, None]).to(tl.float16)
            if QCV > 0:
                o0 = _rot_h32(o0, h32, BM, HD2)
                o1 = _rot_h32(o1, h32, BM, HD2)
            tl.store(o_base + od0[None, :], o0, mask = valid_m[:, None])
            tl.store(o_base + od1[None, :], o1, mask = valid_m[:, None])
        else:
            o_tile = (acc / denom[:, None]).to(tl.float16)
            if QCV > 0:
                o_tile = _rot_h32(o_tile, h32, BM, head_dim)
            tl.store(o_base + offs_d[None, :], o_tile, mask = valid_m[:, None])


# ---- Dequantize-once staging of a quantized cache's selected blocks (QSAIndexer._union_dequant_slabs) -------------
# Block = compress_ratio tokens; physical block pb = page * blocks_per_page + block_in_page

@triton.jit(do_not_specialize = ["n_cols", "stride", "pos0", "row0"])
def _qsa_block_mark_kernel(
    pool_idx,       # (rows, stride) i32 logical block ids, -1 padded
    n_cols,         # leading columns of each row to scan
    stride,
    block_table,    # (pages,) i32, one sequence
    pos0,           # absolute position of row 0
    row0,           # first row of the launch
    mark,           # (num_pages * BPP,) u8, set to 1 for every physical block read
    CR: tl.constexpr,
    BPP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Marks the blocks rows row0 + program_id read: their selected blocks and their own (tail) block."""
    r = row0 + tl.program_id(0)
    base = pool_idx + r.to(tl.int64) * stride
    for c0 in range(0, n_cols, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        blk = tl.load(base + c, mask = c < n_cols, other = -1)
        ok = blk >= 0
        blk = tl.where(ok, blk, 0)
        page = tl.load(block_table + blk // BPP, mask = ok, other = 0)
        tl.store(mark + page.to(tl.int64) * BPP + blk % BPP, 1, mask = ok)
    blk = (pos0 + r) // CR
    page = tl.load(block_table + blk // BPP)
    tl.store(mark + page.to(tl.int64) * BPP + blk % BPP, 1)


@triton.jit(do_not_specialize = ["nb"])
def _qsa_block_table_kernel(
    block_table,    # (pages,) i32, one sequence
    slot_end,       # (num_pages * BPP,) i32 inclusive count of staged blocks: pb is staged at slot_end[pb] - 1
    table,          # (nb,) i32 out: logical block -> staged block
    nb,
    BPP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    blk = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = blk < nb
    page = tl.load(block_table + blk // BPP, mask = m, other = 0)
    s = tl.load(slot_end + page.to(tl.int64) * BPP + blk % BPP, mask = m, other = 0)
    tl.store(table + blk, s - 1, mask = m)


def qsa_union_eligible(
    R: int,
    pos0: int,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    cr: int,
    page_size: int = 0,
) -> bool:
    """Whether a single-sequence QSA sparse prefill qualifies for the exact union-grouped path."""
    if not _qsa_union_enable or R < _QSA_UNION_MIN_R:
        return False
    if cr < 1 or (cr & (cr - 1)) != 0 or cr > 32:
        return False
    if head_dim < 32 or (head_dim & (head_dim - 1)) != 0:
        return False
    if page_size > 0 and page_size % cr != 0:
        return False
    group_size = n_q_heads // n_kv_heads
    G = min(8, 64 // group_size)
    if G < 2:
        return False
    nb = triton.cdiv(pos0 + R, cr)
    if nb >= (1 << 28):
        return False
    return True


def qsa_union_bm(
    device,
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    cr: int,
    k_bits: int = 0,
    v_bits: int = 0,
) -> int:
    """Picked BM for (device, shape, quant), or the geometric default before the first union launch."""
    pick_key = (n_q_heads, n_kv_heads, head_dim, cr, head_dim >= 256, k_bits, v_bits)
    cfg = cached_config(device, "qsa_union_attn", pick_key)
    if cfg is not None:
        return cfg[0]
    return 32 if (n_q_heads // n_kv_heads) <= 4 else 64


def qsa_sparse_attend_union(
    q: torch.Tensor,               # (R, n_q_heads, head_dim) fp16 contiguous
    k: torch.Tensor | None,        # (rows, n_kv_heads, head_dim) fp16 contiguous (or None with dequant_layer)
    v: torch.Tensor | None,        # (rows, n_kv_heads, head_dim) fp16 contiguous (or None with dequant_layer)
    pool_idx: torch.Tensor,        # (R, KP_pool) i32 contiguous, -1 padded
    pos0: int,
    k_sel: int,                    # block_topk
    cr: int,                       # compress_ratio
    sm_scale: float,
    block_table: torch.Tensor | None = None,   # (num_pages,) i32 contiguous (PAGED=1) or None
    page_size: int = 0,
    out: torch.Tensor | None = None,
    qc: tuple | None = None,
    n_kv_heads: int | None = None,
    stage_unique: bool = False,
    stage_budget: int = 0,         # max CR-token blocks staged per KV slice (0 = uncapped)
    dequant_layer = None,          # optional CacheLayer_quant: stage & dequantize unique blocks to fp16
    dequant_piece_blocks: int = 4096,
    slabs_out: list | None = None, # optional diagnostics list: receives (R, slice_blocks) per slice
) -> torch.Tensor:
    """Exact union-grouped QSA sparse attention for one sequence of R consecutive query rows.
    qc: optional (k_scales, v_scales, k_bits, v_bits) for online dequantization of packed pages.
    dequant_layer: optional quantized cache layer whose referenced unique blocks are staged and
    dequantized to fp16 once per disjoint KV slice (1.0x PCIe / dequant within stage_budget)."""
    R, H, hd = q.shape
    dev = q.device
    if dequant_layer is not None:
        assert block_table is not None, \
            "qsa_sparse_attend_union: dequant_layer requires a block table"
        k_bits = v_bits = 0
        k_scales = v_scales = h32 = _get_dummy_f32(dev)
        kvh = n_kv_heads if n_kv_heads is not None else dequant_layer.token_dim // hd
        kv_rows = 0
    elif qc is not None:
        assert block_table is not None, \
            "qsa_sparse_attend_union: packed K/V requires a block table"
        k_scales, v_scales, k_bits, v_bits = qc
        h32 = _get_h32(dev)
        kvh = n_kv_heads if n_kv_heads is not None else (k_scales.shape[-1] * 32) // hd
        kv_rows = k.shape[0] * k.shape[1]
    else:
        k_bits = v_bits = 0
        k_scales = v_scales = h32 = _get_dummy_f32(dev)
        kvh = n_kv_heads if n_kv_heads is not None else k.shape[1]
        kv_rows = k.shape[0]
    kp_pool = pool_idx.shape[1]
    group_size = H // kvh
    nb = triton.cdiv(pos0 + R, cr)
    paged = block_table is not None
    bt_arg = block_table if paged else pool_idx
    ps = page_size if paged else 1
    o = out if out is not None else torch.empty((R, H, hd), dtype = torch.half, device = dev)

    is_quant = k_bits > 0 or v_bits > 0
    split_d = hd >= 256

    # Candidate tuples: (BM, BLOCK_BLKS, num_warps, num_stages, waves_per_eu[, PARTS]).
    # pick_fastest_config() filters by shared memory (automatically dropping BM=64 on sm_75
    # Turing's 64 KB limit) and microbenchmarks all fitting configs across both BM=64 and BM=32
    # once per (arch, limit, shape, quant). For group_size <= 4, G is already capped at 8 at
    # BM=32 so BM=64 would only add dead zero rows; skip BM=32 when halving leaves G < 2.
    if group_size <= 4:
        bm_list = (32,)
    elif 32 // group_size >= 2:
        bm_list = (64, 32)
    else:
        bm_list = (64,)

    cands = []
    for bm in bm_list:
        if ROCM:
            # ROCm/RDNA: num_stages=1 avoids 1.7x-3.5x regressions and cold-compile bloat;
            # include num_warps=2 for compact BM=32 tiles and waves_per_eu=2 for FP16 split-D.
            if bm == 32:
                bn_cands = [(16, 2, 1, 0), (32, 2, 1, 0), (32, 4, 1, 0), (64, 4, 1, 0)]
                if split_d and not is_quant:
                    bn_cands.extend([(16, 2, 1, 2), (32, 2, 1, 2)])
            else:
                bn_cands = [(16, 4, 1, 0), (32, 4, 1, 0), (64, 4, 1, 0), (64, 8, 1, 0)]
                if split_d and not is_quant:
                    bn_cands.append((32, 4, 1, 2))
                elif not split_d:
                    bn_cands.append((32, 2, 1, 0))
        else:
            if bm == 32:
                bn_cands = [(16, 4, 1, 0), (32, 4, 1, 0), (64, 4, 1, 0), (64, 8, 1, 0), (128, 8, 1, 0)]
            else:
                bn_cands = [(16, 4, 1, 0), (32, 4, 1, 0), (32, 8, 1, 0), (64, 4, 1, 0), (64, 8, 1, 0), (128, 8, 1, 0)]
            if not split_d:
                bn_cands.append((64, 4, 2, 0))
        if bm == 32 and split_d and not is_quant:
            # Parts need fewer registers, which pays off where q and acc would otherwise spill
            bn_cands.append((16, 4, 1, 0, 4))
        for bn, *rest in bn_cands:
            if bn >= cr and bn % cr == 0:
                cands.append((bm, bn // cr, *rest))

    pick_key = (H, kvh, hd, cr, split_d, k_bits, v_bits)
    base_kw = dict(
        n_q_heads = H, n_kv_heads = kvh, head_dim = hd, CR = cr,
        scale = float(sm_scale), SPLIT_D = split_d,
        h32 = h32, QCK = k_bits, QCV = v_bits,
    )

    def _cfg_kw(c):
        bm, bb, nw, ns, wpe, *parts = c
        kw = dict(BM = bm, G = min(8, bm // group_size), BLOCK_BLKS = bb, num_warps = nw, num_stages = ns)
        if parts:
            kw["PARTS"] = parts[0]
        if wpe > 0:
            kw["waves_per_eu"] = wpe
        return kw

    with torch.cuda.device(dev):
        bk_sc = min(256, triton.next_power_of_2(max(k_sel + 1, 32)))
        mark_any = bool((stage_unique or dequant_layer is not None) and paged)
        built = {}
        staged = [None]
        probe_dummies = [None]
        bench_state = {}

        def _init_staging(any_blk):
            uniq_blks = torch.nonzero(any_blk).flatten().to(torch.int32)
            u_cnt = int(uniq_blks.numel())
            if u_cnt == 0:
                return dict(u_cnt = 0, n_slices = 0)
            cap_blks = min(u_cnt, stage_budget) if stage_budget > 0 else u_cnt
            n_slices = triton.cdiv(u_cnt, cap_blks)
            bpp = ps // cr
            remap = torch.empty((nb,), dtype = torch.int32, device = dev)
            idx_seq = torch.arange(u_cnt, dtype = torch.int32, device = dev)
            remap[uniq_blks] = (idx_seq if n_slices == 1 else (idx_seq % cap_blks)) * cr
            cutoffs = None
            if n_slices > 1:
                cut_idx = torch.arange(1, n_slices, dtype = torch.long, device = dev) * cap_blks
                cutoffs = torch.empty((n_slices + 1,), dtype = torch.int32, device = dev)
                cutoffs[0] = 0
                cutoffs[1 : n_slices] = uniq_blks[cut_idx]
                cutoffs[n_slices] = nb

            if dequant_layer is not None:
                from ...ext import exllamav3_ext as ext
                source = (dequant_layer.qk, dequant_layer.qv, dequant_layer.sk, dequant_layer.sv)
                n_phys = source[0].shape[0] * bpp
                piece = max(1, min(dequant_piece_blocks, cap_blks))
                packed = [torch.empty((piece, cr, *p.shape[2:]), dtype = p.dtype, device = dev) for p in source]
                qk_p, qv_p, sk_p, sv_p = packed
                fp16_k = torch.empty((cap_blks, cr, dequant_layer.token_dim), dtype = torch.half, device = dev)
                fp16_v = torch.empty((cap_blks, cr, dequant_layer.token_dim), dtype = torch.half, device = dev)
                compand_a = dequant_layer.compand_a

                def _fill(s_idx):
                    s0 = s_idx * cap_blks
                    s1 = min(s0 + cap_blks, u_cnt)
                    d = s1 - s0
                    sb = uniq_blks[s0 : s1]
                    phys = block_table[sb // bpp].long() * bpp + (sb % bpp).long()
                    for c0 in range(0, d, piece):
                        n = min(piece, d - c0)
                        ph = phys[c0 : c0 + n]
                        for p, st in zip(source, packed):
                            torch.index_select(p.view(n_phys, -1), 0, ph, out = st.view(piece, -1)[:n])
                        ext.dequant_cache_cont(qk_p[:n], sk_p[:n], fp16_k[c0 : c0 + n], compand_a)
                        ext.dequant_cache_cont(qv_p[:n], sv_p[:n], fp16_v[c0 : c0 + n], compand_a)
                    return fp16_k.view(-1, kvh, hd), fp16_v.view(-1, kvh, hd), k_scales, v_scales, d * cr, d
            elif is_quant:
                k_s = torch.empty((cap_blks, cr, k.shape[-1]), dtype = k.dtype, device = dev)
                v_s = torch.empty((cap_blks, cr, v.shape[-1]), dtype = v.dtype, device = dev)
                ks_s = torch.empty((cap_blks, cr, k_scales.shape[-1]), dtype = k_scales.dtype, device = dev)
                vs_s = torch.empty((cap_blks, cr, v_scales.shape[-1]), dtype = v_scales.dtype, device = dev)

                def _fill(s_idx):
                    s0 = s_idx * cap_blks
                    s1 = min(s0 + cap_blks, u_cnt)
                    d = s1 - s0
                    sb = uniq_blks[s0 : s1]
                    phys = block_table[sb // bpp].long() * bpp + (sb % bpp).long()
                    torch.index_select(k.view(-1, cr, k.shape[-1]), 0, phys, out = k_s[:d])
                    torch.index_select(v.view(-1, cr, v.shape[-1]), 0, phys, out = v_s[:d])
                    torch.index_select(k_scales.view(-1, cr, k_scales.shape[-1]), 0, phys, out = ks_s[:d])
                    torch.index_select(v_scales.view(-1, cr, v_scales.shape[-1]), 0, phys, out = vs_s[:d])
                    return k_s, v_s, ks_s, vs_s, d * cr, d
            else:
                k_s = torch.empty((cap_blks, cr, kvh, hd), dtype = k.dtype, device = dev)
                v_s = torch.empty((cap_blks, cr, kvh, hd), dtype = v.dtype, device = dev)

                def _fill(s_idx):
                    s0 = s_idx * cap_blks
                    s1 = min(s0 + cap_blks, u_cnt)
                    d = s1 - s0
                    sb = uniq_blks[s0 : s1]
                    phys = block_table[sb // bpp].long() * bpp + (sb % bpp).long()
                    torch.index_select(k.view(-1, cr, kvh, hd), 0, phys, out = k_s[:d])
                    torch.index_select(v.view(-1, cr, kvh, hd), 0, phys, out = v_s[:d])
                    return k_s.view(-1, kvh, hd), v_s.view(-1, kvh, hd), k_scales, v_scales, d * cr, d

            s0_data = _fill(0)
            return dict(
                u_cnt = u_cnt, cap_blks = cap_blks, n_slices = n_slices,
                remap = remap, cutoffs = cutoffs, fill = _fill, s0_data = s0_data,
            )

        def _build_union(bm):
            entry = built.get(bm)
            if entry is not None:
                return entry
            G = min(8, bm // group_size)
            n_groups = triton.cdiv(R, G)
            L = G * (k_sel + 1)
            max_u = triton.cdiv(max(1, min(nb, L)), 4) * 4

            keys = torch.empty((n_groups, L), dtype = torch.int32, device = dev)
            union_phys = torch.empty((n_groups, max_u), dtype = torch.int32, device = dev)
            union_blks = torch.empty((n_groups, max_u), dtype = torch.int32, device = dev)
            union_masks_i32 = torch.zeros((n_groups, max_u // 4), dtype = torch.int32, device = dev)
            union_masks = union_masks_i32.view(torch.uint8)
            union_len = torch.empty((n_groups,), dtype = torch.int32, device = dev)

            _qsa_union_pack_kernel[(n_groups, G)](
                pool_idx, keys, R, pos0, nb,
                K_sel = k_sel, KP_pool = kp_pool, CR = cr, G = G, BK = bk_sc,
                num_warps = 4,
            )
            sorted_keys = torch.sort(keys, dim = 1).values
            del keys
            do_mark = mark_any and staged[0] is None
            any_blk = torch.zeros((nb,), dtype = torch.uint8, device = dev) if do_mark else union_len
            _qsa_union_dedup_kernel[(n_groups,)](
                sorted_keys, bt_arg, union_phys, union_blks, union_masks_i32, union_len, any_blk,
                max_u, L = L, CR = cr, page_size = ps, PAGED = 1 if paged else 0,
                MARK_ANY = 1 if do_mark else 0, BC = 512,
                num_warps = 4,
            )
            del sorted_keys
            k_use, v_use, ks_use, vs_use, kv_rows_use = k, v, k_scales, v_scales, kv_rows
            u_cuts = None
            if mark_any:
                # Stage unique CR-token blocks referenced by the chunk into contiguous VRAM,
                # sliced across disjoint KV subsets within stage_budget so each block is read
                # and (if quantized) dequantized exactly once. Unique blocks are independent of
                # BM, so a cold-start BM=64/32 bench reuses slice 0's staging.
                if staged[0] is None:
                    staged[0] = _init_staging(any_blk)
                st_info = staged[0]
                if st_info["n_slices"] > 0:
                    k_use, v_use, ks_use, vs_use, kv_rows_use, _ = st_info["s0_data"]
                    union_phys = st_info["remap"][union_blks.clamp(0, nb - 1)]
                    if st_info["n_slices"] > 1:
                        n_sl = st_info["n_slices"]
                        u_cuts = torch.empty((n_sl + 1, n_groups), dtype = torch.int32, device = dev)
                        steps = max(16, max_u.bit_length())
                        _qsa_union_slice_bounds_kernel[(triton.cdiv(n_groups, 64), n_sl + 1)](
                            union_blks, union_len, st_info["cutoffs"], u_cuts,
                            max_u, n_groups, STEPS = steps, BLOCK_G = 64,
                            num_warps = 2,
                        )
            attn_len = u_cuts[1] if u_cuts is not None else union_len
            attn_args = (q, k_use, v_use, union_phys, union_blks, union_masks, attn_len, o,
                         R, pos0, kv_rows_use, max_u)
            attn_kw = dict(k_scales = ks_use, v_scales = vs_use, **base_kw)
            entry = (G, n_groups, max_u, union_phys, union_blks, union_masks, union_len, u_cuts,
                     k_use, v_use, kv_rows_use, attn_args, attn_kw)
            built[bm] = entry
            return entry

        def _probe(c):
            if probe_dummies[0] is None:
                up0 = torch.empty((1, 1), dtype = torch.int32, device = dev)
                um0 = torch.empty((1, 1), dtype = torch.uint8, device = dev)
                ul0 = torch.empty((1,), dtype = torch.int32, device = dev)
                kp0 = torch.empty((1, kvh, hd), dtype = torch.half, device = dev) if dequant_layer is not None else k
                vp0 = kp0 if dequant_layer is not None else v
                probe_dummies[0] = (
                    (q, kp0, vp0, up0, up0, um0, ul0, o, R, pos0, kv_rows, 64),
                    dict(k_scales = k_scales, v_scales = v_scales, **base_kw),
                )
            p_args, p_kw = probe_dummies[0]
            return shared_bytes(_qsa_union_attn_kernel, p_args, **_cfg_kw(c), **p_kw)

        # Benchmark on a saturated grid (>= 4 CTAs/SM at the largest BM) using the SAME row
        # replication factor across BM=64 and BM=32 so both process the exact same number of
        # query rows when pick_fastest_config() compares them, while keeping one consistent
        # (BM, BLOCK_N) per (shape, quant) so window and slab paths stay bit-identical.
        G_max = min(8, max(bm_list) // group_size)
        base_groups = triton.cdiv(R, G_max)
        min_groups = triton.cdiv(4 * _get_sms(dev), kvh)
        bench_rep = triton.cdiv(min_groups, base_groups) if base_groups < min_groups else 1

        def _bench(c):
            bm = c[0]
            st = bench_state.get(bm)
            if st is None:
                (G, n_groups, max_u, union_phys, union_blks, union_masks, _ulen, u_cuts,
                 k_use, v_use, kv_rows_use, attn_args, attn_kw) = _build_union(bm)
                b_len = u_cuts[1] if u_cuts is not None else _ulen
                if bench_rep > 1:
                    try:
                        pad = n_groups * G - R
                        q_pad = torch.nn.functional.pad(q, (0, 0, 0, 0, 0, pad)) if pad else q
                        q_b = q_pad.repeat(bench_rep, 1, 1)
                        o_b = torch.empty_like(q_b)
                        st = (
                            n_groups * bench_rep,
                            (q_b, k_use, v_use, union_phys.repeat(bench_rep, 1), union_blks.repeat(bench_rep, 1),
                             union_masks.repeat(bench_rep, 1), b_len.repeat(bench_rep), o_b,
                             q_b.shape[0], pos0, kv_rows_use, max_u),
                            attn_kw,
                        )
                    except torch.OutOfMemoryError:
                        st = (n_groups, attn_args, attn_kw)
                else:
                    st = (n_groups, attn_args, attn_kw)
                bench_state[bm] = st
            bg, bargs, bkw = st
            _qsa_union_attn_kernel[(kvh, bg)](*bargs, **_cfg_kw(c), **bkw)

        best_cfg = pick_fastest_config(dev, "qsa_union_attn", pick_key, cands, _probe, _bench)
        bench_state.clear()
        probe_dummies[0] = None
        (_, n_groups, max_u, union_phys, union_blks, union_masks, union_len, u_cuts,
         k_use, v_use, kv_rows_use, attn_args, attn_kw) = _build_union(best_cfg[0])

        st_info = staged[0]
        if st_info is not None and st_info["n_slices"] == 0:
            o.zero_()
            return o
        if st_info is None or st_info["n_slices"] == 1:
            if slabs_out is not None and st_info is not None:
                slabs_out.append((R, st_info["u_cnt"]))
            _qsa_union_attn_kernel[(kvh, n_groups)](*attn_args, **_cfg_kw(best_cfg), **attn_kw)
        else:
            n_sl = st_info["n_slices"]
            acc_buf = torch.empty((R, H, hd), dtype = torch.float32, device = dev)
            ml_buf = torch.empty((2, R, H), dtype = torch.float32, device = dev)
            # Verify SLICE_MODE=1 fits device shared memory (same BM so union_blks stay valid);
            # cached per (arch, limit, shape, quant, BM) so paid once.
            sliced_cands = [best_cfg] + [c for c in cands if c != best_cfg and c[0] == best_cfg[0]]
            s0_k, s0_v, s0_ks, s0_vs, s0_r, _ = st_info["s0_data"]
            sliced_cfg = pick_config(
                dev, "qsa_union_attn_sliced", (*pick_key, best_cfg[0]), sliced_cands,
                lambda c: shared_bytes(
                    _qsa_union_attn_kernel,
                    (q, s0_k, s0_v, union_phys, union_blks, union_masks, union_len, o,
                     R, pos0, s0_r, max_u),
                    k_scales = s0_ks, v_scales = s0_vs,
                    acc_buf = acc_buf, ml_buf = ml_buf,
                    u_lo_ptr = u_cuts[0], u_hi_ptr = u_cuts[1],
                    slice_first = 1, slice_last = 0, SLICE_MODE = 1,
                    **_cfg_kw(c), **base_kw,
                ),
            )
            cfg_kw = _cfg_kw(sliced_cfg)
            for s_idx in range(n_sl):
                if s_idx == 0:
                    k_s, v_s, ks_s, vs_s, kv_r, d_s = st_info["s0_data"]
                else:
                    k_s, v_s, ks_s, vs_s, kv_r, d_s = st_info["fill"](s_idx)
                if slabs_out is not None:
                    slabs_out.append((R, d_s))
                _qsa_union_attn_kernel[(kvh, n_groups)](
                    q, k_s, v_s, union_phys, union_blks, union_masks, union_len, o,
                    R, pos0, kv_r, max_u,
                    k_scales = ks_s, v_scales = vs_s,
                    acc_buf = acc_buf, ml_buf = ml_buf,
                    u_lo_ptr = u_cuts[s_idx], u_hi_ptr = u_cuts[s_idx + 1],
                    slice_first = 1 if s_idx == 0 else 0,
                    slice_last = 1 if s_idx == n_sl - 1 else 0,
                    SLICE_MODE = 1,
                    **cfg_kw, **base_kw,
                )
    return o


@triton.jit(do_not_specialize = ["R"])
def _dsa_layernorm_kernel(
    x_ptr,               # (R, D) fp16
    w_ptr,               # (D,) fp16
    b_ptr,               # (D,) fp16 (dead when HAS_BIAS == 0)
    y_ptr,               # (R, D) fp16
    R,
    eps: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """FP32 LayerNorm for DSAIndexer (q_input_norm and k_norm) inside BC_Attention graphs.
    One program per row; loops over D in BLOCK_D chunks when D > BLOCK_D so arbitrary hidden
    sizes (including non-power-of-two widths like 3072) are supported."""
    row = tl.program_id(0)
    base = row.to(tl.int64) * D
    if D <= BLOCK_D:
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + base + offs, mask = mask, other = 0.0).to(tl.float32)
        mean = tl.sum(x, axis = 0) / D
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis = 0) / D
        xn = xc * tl.rsqrt(var + eps)
        w = tl.load(w_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
        y = xn * w
        if HAS_BIAS:
            y = y + tl.load(b_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
        tl.store(y_ptr + base + offs, y.to(tl.float16), mask = mask)
    else:
        acc_sum = 0.0
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            x = tl.load(x_ptr + base + offs, mask = mask, other = 0.0).to(tl.float32)
            acc_sum += tl.sum(x, axis = 0)
        mean = acc_sum / D
        acc_var = 0.0
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            x = tl.load(x_ptr + base + offs, mask = mask, other = 0.0).to(tl.float32)
            xc = tl.where(mask, x - mean, 0.0)
            acc_var += tl.sum(xc * xc, axis = 0)
        inv_std = tl.rsqrt(acc_var / D + eps)
        for d0 in range(0, D, BLOCK_D):
            offs = d0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            x = tl.load(x_ptr + base + offs, mask = mask, other = 0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
            y = (x - mean) * inv_std * w
            if HAS_BIAS:
                y = y + tl.load(b_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
            tl.store(y_ptr + base + offs, y.to(tl.float16), mask = mask)
