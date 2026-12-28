"""
Production DSA (DeepSeek Sparse Attention) Triton kernels.

Constexpr toggles on the core sparse attention kernel:

  HAS_WINDOW   include a sliding-window phase over raw K=V rows before the gathered phase
               (V4: window 128 from the ring; V3.2-on-MLA: off)
  HAS_SINKS    per-head learnable sink logit folded into the softmax state init (gpt-oss
               style; V4: on)
  DENSE_POOL   attend to ALL pool entries with a per-query causal entry bound instead of a
               gathered index list (V4 HCA; also the short-context fast path for CSA when
               the pool is smaller than index_topk)
  DEROTATE     eq. 26 output de-rotation fused into the epilogue: the output's trailing
               D_r slice is GPT-J-rotated at the query's absolute position using a caller
               frequency table (pass the NEGATED table for de-rotation). One program = one
               query row, so this is a single theta vector broadcast over heads
  HPG          heads-per-group > 0 stores the output group-major, (H / HPG, R, HPG * D),
               so each group's wo_a GEMM reads a contiguous slice with no host permute
               (V4 grouped output projection); 0 = token-major (R, H, D)

The score is always two-dot: D_c-wide nope part + D_r-wide rope part, V IS K. For V4 the
cache rows are (448 nope | 64 rotated rope) split across two tensors exactly like the MLA
ckv/kpe layout; for V3.2-on-MLA they are (512 latent | 64 rope) and the same kernel serves
with DEROTATE=0, HAS_WINDOW=0.

The lightning-indexer scoring kernel is shared as-is between raw-token (V3.2) and pooled
(V4 CSA) keys -- only the key tensor differs.
"""

import math
import os
import torch
from ...util.backend import DSA_MQA
from ...util.tensor import g_tensor_cache

# EXL3_DSA_DEBUG_BOUNDS=1: compile the JIT DSA kernels with device-side bounds asserts on
# every block-table page read and gathered pool index (names the kernel and traps at the
# bad index instead of faulting downstream). Triton only emits device_assert when kernels
# compile in debug mode, so force TRITON_DEBUG before any compilation
dsa_debug_bounds = os.environ.get("EXL3_DSA_DEBUG_BOUNDS", "0") != "0"

import triton
import triton.language as tl

from .triton_paged import _rot_h32, _qc_load_v, _get_h32, _get_identity_bt
from .smem import pick_config, shared_bytes, halving_ladder
from . import dsa_mqa

_sm_counts = {}

def _get_sms(dev: torch.device) -> int:
    idx = dev.index
    if idx not in _sm_counts:
        _sm_counts[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _sm_counts[idx]

@triton.jit(do_not_specialize = [
    "k_len", "win_len", "pool_len", "num_pages_per_row", "q_pos0", "R",
    "win_floor", "ring_beg",
], debug = dsa_debug_bounds)
def _dsa_attn_kernel(
    q,                   # (R, H, D_c + D_r) fp16 token-major, rope slice pre-rotated
    ring,                # (ring_rows, D_c + D_r) fp16: rows at abs < q_pos0, linearly
                         # addressed as abs - ring_beg (HAS_WINDOW)
    kv_chunk,            # (R, D_c + D_r) fp16: this chunk's K = V rows, abs >= q_pos0
    pool_c,              # paged pool, nope part: (pages * page_size, D_c) fp16
    pool_r,              # paged pool, rope part: (pages * page_size, D_r) fp16
    block_table,         # (R, num_pages_per_row) int32
    indices,             # (R, K_pad) int32 pool-entry indices, -1 padded (not DENSE_POOL)
    sinks,               # (H,) fp32 (HAS_SINKS)
    derot_inv_freq,      # (D_r // 2,) fp32 epilogue frequency table (DEROTATE)
    out,                 # (R, H, D_c + D_r) fp16, or (H / HPG, R, HPG * D) when HPG > 0
    k_len,               # runtime: valid gathered entries per row
    win_len,             # runtime: sliding window width
    pool_len,            # runtime: pool entry count (DENSE_POOL bound base)
    num_pages_per_row,   # runtime
    q_pos0,              # runtime: absolute position of query row 0 (window/DENSE_POOL
                         # bounds and DEROTATE query position base)
    R,                   # runtime: query row count (HPG group stride)
    win_floor,           # runtime: lowest absolute position visible to the window
    ring_beg,            # runtime: absolute position of ring row 0
    pool_s,              # (pages * page_size, D_c // 32) fp16 group scales (QC > 0)
    h32,                 # (32, 32) fp16 H32 / sqrt(32) (QC > 0)
    H: tl.constexpr,
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_c_pad: tl.constexpr,
    D_r: tl.constexpr,
    K_pad: tl.constexpr,
    compress_rate: tl.constexpr,   # DENSE_POOL causal bound: entry w < (pos + 1) // m
    scale: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    DENSE_POOL: tl.constexpr,
    DEROTATE: tl.constexpr,
    HPG: tl.constexpr,             # heads per output group; 0 = token-major store
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_W: tl.constexpr,         # window tile; smaller than BLOCK_N (two-source smem)
    DEBUG_BOUNDS: tl.constexpr = 0,
    DEBUG_PAGES: tl.constexpr = 0,
    NC_BLOCK: tl.constexpr = 0,    # DSpark draft mode: every row sees the SAME range
                                   # [win_floor, q_pos0 + R) (window history ++ whole
                                   # chunk, non-causal); history rows come from the ring
    NC_CHUNK: tl.constexpr = 0,    # non-causal image chunk (DeepSeek-V4 vision): every
                                   # row sees the WHOLE chunk plus its own causal window
                                   # of NC_HIST history rows from the ring; win_len is
                                   # the scan length (NC_HIST - 1 + R), top = chunk end
    NC_HIST: tl.constexpr = 0,
    Q_SPLIT: tl.constexpr = 0,     # GLM-5.2 absorbed queries: q is the HEAD-MAJOR latent
                                   # (H, R, D_c) and the (unused, windowless) ring slot
                                   # carries the token-major rope queries (R, H, D_r)
    OUT_LATENT: tl.constexpr = 0,  # store only the latent half, head-major (H, R, D_c),
                                   # the exact mla_unfold input; the rope half of the
                                   # weighted sum is never accumulated
    QC: tl.constexpr = 0,          # pool_c is the packed quantized pool (QC bits per
                                   # value, 32-value groups, H32-rotated domain)
):
    """One program per (query row, head block); heads are the MMA M dim. Consecutive
    programs cover one query's head blocks so gathers stay L2-resident. Two KV phases:
    the sliding ring (dense, short) and the pool (gathered via per-query index list, or
    dense with a causal entry bound when DENSE_POOL)."""
    pid = tl.program_id(0)
    h_blocks = tl.cdiv(H, BLOCK_H)
    row = pid // h_blocks
    h_block = pid % h_blocks

    offs_h = h_block * BLOCK_H + tl.arange(0, BLOCK_H)
    valid_h = offs_h < H
    offs_c = tl.arange(0, D_c_pad)
    valid_c = offs_c < D_c
    offs_r = tl.arange(0, D_r if D_r > 0 else 1)
    D = D_c + D_r

    if Q_SPLIT:
        qc = tl.load(q + (offs_h * R + row)[:, None] * D_c + offs_c[None, :],
                     mask = valid_h[:, None] & valid_c[None, :], other = 0.0)
        if D_r > 0:
            qr = tl.load(ring + (row * H + offs_h)[:, None] * D_r + offs_r[None, :],
                         mask = valid_h[:, None], other = 0.0)
    else:
        q_base = q + (row * H + offs_h)[:, None] * D
        qc = tl.load(q_base + offs_c[None, :], mask = valid_h[:, None] & valid_c[None, :], other = 0.0)
        if D_r > 0:
            qr = tl.load(q_base + D_c + offs_r[None, :], mask = valid_h[:, None], other = 0.0)

    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale_log2e = scale * LOG2E

    if HAS_SINKS:
        sink = tl.load(sinks + offs_h, mask = valid_h, other = -float("inf")) * LOG2E
        m_state = sink
        l = tl.full((BLOCK_H,), 1.0, tl.float32)
    else:
        m_state = tl.full((BLOCK_H,), -float("inf"), tl.float32)
        l = tl.zeros((BLOCK_H,), tl.float32)
    acc_c = tl.zeros((BLOCK_H, D_c_pad), tl.float32)
    acc_r = tl.zeros((BLOCK_H, D_r if D_r > 0 else 1), tl.float32)

    # Phase 1: sliding-window rows, split into separate contiguous kv_chunk and ring loops
    # so each tile does a single coalesced load (no dual-source sum) and can pipeline cleanly.
    # For QC > 0, Phase 1 runs in the unrotated fp16 domain; qc and acc_c are H32-rotated
    # once before Phase 2 instead of rotating every window tile.
    if HAS_WINDOW:
        q_abs = q_pos0 + row
        if NC_BLOCK or NC_CHUNK:
            top = q_pos0 + R - 1
        else:
            top = q_abs
        win_lo = tl.maximum(win_floor, top - win_len + 1)

        # 1a. This chunk's rows (abs_pos in [max(win_lo, q_pos0), top])
        c_lo = tl.maximum(win_lo, q_pos0) - q_pos0
        c_hi = top - q_pos0 + 1
        for n0 in tl.range(c_lo, c_hi, BLOCK_W, num_stages = 1):
            offs_w = n0 + tl.arange(0, BLOCK_W)
            in_range = offs_w < c_hi
            vc = tl.load(kv_chunk + offs_w[:, None].to(tl.int64) * D + offs_c[None, :],
                         mask = in_range[:, None] & valid_c[None, :], other = 0.0)
            scores = tl.dot(qc, tl.trans(vc))
            if D_r > 0:
                vr = tl.load(kv_chunk + offs_w[:, None].to(tl.int64) * D + D_c + offs_r[None, :],
                             mask = in_range[:, None], other = 0.0)
                scores = tl.dot(qr, tl.trans(vr), acc = scores)
            scores = scores * qk_scale_log2e
            scores = tl.where(in_range[None, :], scores, -float("inf"))
            m_new = tl.maximum(m_state, tl.max(scores, axis = 1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            alpha = tl.where(m_state == -float("inf"), 0.0, tl.exp2(m_state - m_exp))
            l = l * alpha + tl.sum(p, axis = 1)
            pv = p.to(vc.dtype)
            acc_c *= alpha[:, None]
            acc_c = tl.dot(pv, vc, acc_c)
            if (not OUT_LATENT) and D_r > 0:
                acc_r *= alpha[:, None]
                acc_r = tl.dot(pv, vr, acc_r)
            m_state = m_new

        # 1b. Ring history rows (abs_pos in [r_lo_abs, min(top + 1, q_pos0)))
        if NC_CHUNK:
            r_lo_abs = tl.maximum(win_lo, q_abs - NC_HIST + 1)
        else:
            r_lo_abs = win_lo
        r_hi_abs = tl.minimum(top + 1, q_pos0)
        r_lo = r_lo_abs - ring_beg
        r_hi = r_hi_abs - ring_beg
        for n0 in tl.range(r_lo, r_hi, BLOCK_W, num_stages = 1):
            offs_w = n0 + tl.arange(0, BLOCK_W)
            in_range = offs_w < r_hi
            vc = tl.load(ring + offs_w[:, None].to(tl.int64) * D + offs_c[None, :],
                         mask = in_range[:, None] & valid_c[None, :], other = 0.0)
            scores = tl.dot(qc, tl.trans(vc))
            if D_r > 0:
                vr = tl.load(ring + offs_w[:, None].to(tl.int64) * D + D_c + offs_r[None, :],
                             mask = in_range[:, None], other = 0.0)
                scores = tl.dot(qr, tl.trans(vr), acc = scores)
            scores = scores * qk_scale_log2e
            scores = tl.where(in_range[None, :], scores, -float("inf"))
            m_new = tl.maximum(m_state, tl.max(scores, axis = 1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            alpha = tl.where(m_state == -float("inf"), 0.0, tl.exp2(m_state - m_exp))
            l = l * alpha + tl.sum(p, axis = 1)
            pv = p.to(vc.dtype)
            acc_c *= alpha[:, None]
            acc_c = tl.dot(pv, vc, acc_c)
            if (not OUT_LATENT) and D_r > 0:
                acc_r *= alpha[:, None]
                acc_r = tl.dot(pv, vr, acc_r)
            m_state = m_new

    if QC > 0:
        # Packed pool values live in the H32-rotated domain (orthonormal, block-diagonal
        # per 32 values): rotate qc once and rotate Phase 1's accumulated output once
        # (normalized before fp16 rotation to avoid overflow/underflow) into the H32 domain.
        qc = _rot_h32(qc, h32, BLOCK_H, D_c_pad)
        if HAS_WINDOW:
            inv_l = tl.where(l > 0.0, 1.0 / l, 0.0)
            acc_c = _rot_h32(acc_c * inv_l[:, None], h32, BLOCK_H, D_c_pad).to(tl.float32) * l[:, None]

    # Phase 2: pool entries -- gathered by index list, or dense with causal bound
    if DENSE_POOL:
        bound = (q_pos0 + row + 1) // compress_rate
        n_end = tl.minimum(bound, pool_len)
    else:
        n_end = k_len
    for n0 in range(0, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        if DENSE_POOL:
            in_range = offs_n < n_end
            idx_s = tl.where(in_range, offs_n, 0)
        else:
            idx = tl.load(indices + row * K_pad + offs_n, mask = offs_n < n_end, other = -1)
            in_range = idx >= 0
            idx_s = tl.where(in_range, idx, 0)
        if DENSE_POOL and (page_size % BLOCK_N == 0):
            phys = tl.load(block_table + row * num_pages_per_row + n0 // page_size)
            if DEBUG_BOUNDS:
                tl.device_assert(tl.where(in_range, idx_s < pool_len, True), "dsa_attn: entry idx >= pool_len")
                tl.device_assert((phys >= 0) & (phys < DEBUG_PAGES), "dsa_attn: pool page OOB")
            tok = phys.to(tl.int64) * page_size + (n0 % page_size) + tl.arange(0, BLOCK_N)
        else:
            page = idx_s // page_size
            phys = tl.load(block_table + row * num_pages_per_row + page, mask = in_range, other = 0)
            if DEBUG_BOUNDS:
                tl.device_assert(tl.where(in_range, idx_s < pool_len, True), "dsa_attn: entry idx >= pool_len")
                tl.device_assert(tl.where(in_range, (phys >= 0) & (phys < DEBUG_PAGES), True), "dsa_attn: pool page OOB")
            tok = phys.to(tl.int64) * page_size + idx_s % page_size
        if QC > 0:
            vc = _qc_load_v(pool_c, pool_s, tok, 0, offs_c, in_range, QC, 1, D_c, D_c_pad)
        else:
            vc = tl.load(pool_c + tok[:, None] * D_c + offs_c[None, :],
                         mask = in_range[:, None] & valid_c[None, :], other = 0.0)
        scores = tl.dot(qc, tl.trans(vc))
        if D_r > 0:
            vr = tl.load(pool_r + tok[:, None] * D_r + offs_r[None, :],
                         mask = in_range[:, None], other = 0.0)
            scores = tl.dot(qr, tl.trans(vr), acc = scores)
        scores = scores * qk_scale_log2e
        scores = tl.where(in_range[None, :], scores, -float("inf"))
        m_new = tl.maximum(m_state, tl.max(scores, axis = 1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        alpha = tl.where(m_state == -float("inf"), 0.0, tl.exp2(m_state - m_exp))
        l = l * alpha + tl.sum(p, axis = 1)
        pv = p.to(vc.dtype)
        acc_c *= alpha[:, None]
        acc_c = tl.dot(pv, vc, acc_c)
        if (not OUT_LATENT) and D_r > 0:
            acc_r *= alpha[:, None]
            acc_r = tl.dot(pv, vr, acc_r)
        m_state = m_new

    denom = tl.where(l == 0.0, 1.0, l)
    oc = acc_c / denom[:, None]
    if QC > 0:
        # Accumulated in the rotated domain: one inverse rotation (H32 is involutory)
        oc = _rot_h32(oc, h32, BLOCK_H, D_c_pad).to(tl.float32)

    if OUT_LATENT:
        ob = out + (offs_h * R + row)[:, None] * D_c
        tl.store(ob + offs_c[None, :], oc.to(tl.float16),
                 mask = valid_h[:, None] & valid_c[None, :])
        return

    o_r = acc_r / denom[:, None]

    if DEROTATE:
        # eq. 26: rotate the output's rope slice at the query's absolute position (the
        # caller passes a negated table for de-rotation). Rotation is linear, so applying
        # it after the softmax-weighted sum equals summing rotated rows. Standard GPT-J
        # pairs (2i, 2i+1) via split/rotate/interleave, all in registers, fp32
        theta = tl.load(derot_inv_freq + tl.arange(0, D_r // 2)) * (q_pos0 + row)
        cos = tl.cos(theta)[None, :]
        sin = tl.sin(theta)[None, :]
        o_e, o_o = tl.split(tl.reshape(o_r, (BLOCK_H, D_r // 2, 2)))
        o_r = tl.interleave(o_e * cos - o_o * sin, o_o * cos + o_e * sin)

    D_out = D_c + D_r
    if HPG > 0:
        # Group-major: out[h // HPG, row, (h % HPG) * D + d]
        base_h = (offs_h // HPG) * (R * HPG * D_out) + row * (HPG * D_out) + (offs_h % HPG) * D_out
    else:
        base_h = (row * H + offs_h) * D_out
    out_base = out + base_h[:, None]
    tl.store(out_base + offs_c[None, :], oc.to(tl.float16), mask = valid_h[:, None] & valid_c[None, :])
    tl.store(out_base + D_c + offs_r[None, :], o_r.to(tl.float16), mask = valid_h[:, None])


@triton.jit(do_not_specialize = [
    "k_len", "win_len", "pool_len", "num_pages_per_row", "q_pos0",
    "win_floor", "ring_beg", "ring_stride",
], debug = dsa_debug_bounds)
def _dsa_attn_split_kernel(
    q,                   # (R, H, D_c + D_r) fp16
    ring,                # (ring_rows, D) fp16, rows at abs - ring_beg
    kv_chunk,            # (R, D) fp16, rows at abs - q_pos0
    pool_c,              # (pages * page_size, D_c) fp16
    pool_r,              # (pages * page_size, D_r) fp16
    block_table,         # (R, num_pages_per_row) int32
    indices,             # (R, K_pad) int32, -1 padded (not DENSE_POOL)
    ws_ml,               # (R * HB * S * BLOCK_H * 2) fp32 partial m / l
    ws_acc,              # (R * HB * S * BLOCK_H * D) fp32 partial numerators
    k_len,
    win_len,
    pool_len,
    num_pages_per_row,
    q_pos0,
    win_floor,
    ring_beg,
    slot_ids,            # MULTIROW: (B,) i32 ring slot per job (else ignored, pass 0)
    ring_stride,         # MULTIROW: ring slot stride in elements
    pool_s,              # (pages * page_size, D_c // 32) fp16 group scales (QC > 0)
    h32,                 # (32, 32) fp16 H32 / sqrt(32) (QC > 0)
    H: tl.constexpr,
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_c_pad: tl.constexpr,
    D_r: tl.constexpr,
    K_pad: tl.constexpr,
    compress_rate: tl.constexpr,
    scale: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    DENSE_POOL: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_W: tl.constexpr,
    SEQ: tl.constexpr = 1,
    MULTIROW: tl.constexpr = 0,
    DEBUG_BOUNDS: tl.constexpr = 0,
    DEBUG_PAGES: tl.constexpr = 0,
    Q_SPLIT: tl.constexpr = 0,     # GLM-5.2 absorbed queries: q is the HEAD-MAJOR latent
                                   # (H, R, D_c), ring carries the token-major rope
                                   # queries (R, H, D_r) and ring_stride carries R (both
                                   # slots are free: Q_SPLIT excludes windows, and under
                                   # MULTIROW keeps the per-job state args scalar)
    OUT_LATENT: tl.constexpr = 0,  # accumulate/store only the latent half; ws_acc rows
                                   # are D_c wide and the combine emits (H, R, D_c)
    QC: tl.constexpr = 0,          # packed quantized pool (see _dsa_attn_kernel); the
                                   # partials stay in the rotated domain
):
    """Flash-decoding split phase: each program covers one (query row, head block) and a
    contiguous slice of that row's VIRTUAL key sequence [window keys ++ pool entries],
    writing softmax partials (m, l, acc) to the workspace. Sinks, normalization, the
    eq. 26 de-rotation and the output store all live in the combine kernel."""
    pid = tl.program_id(0)
    split = tl.program_id(1)
    n_splits = tl.num_programs(1)
    h_blocks: tl.constexpr = (H + BLOCK_H - 1) // BLOCK_H
    row = pid // h_blocks

    # MULTIROW: rows are B jobs x SEQ; the position/window/ring state args are per-job
    # i32 arrays, the ring is the stacked (slots, rows, D) tensor addressed by slot, and
    # the block table holds one row per JOB (paged pools). Under Q_SPLIT (gathered mode,
    # no window) the per-job state is dead -- causality lives in the selection and k_len
    # is the uniform K_pad -- so only the job's block-table row matters and the state
    # args stay scalars
    if MULTIROW:
        job = row // SEQ
        loc = row % SEQ
        if not Q_SPLIT:
            q_pos0 = tl.load(q_pos0 + job)
            win_floor = tl.load(win_floor + job)
            ring_beg = tl.load(ring_beg + job)
            pool_len = tl.load(pool_len + job)
            k_len = tl.load(k_len + job)
            slot = tl.load(slot_ids + job)
            ring = ring + slot.to(tl.int64) * ring_stride
        bt_row = job
        cbase = job * SEQ
    else:
        loc = row
        cbase = 0
        bt_row = row

    # This row's virtual key range for this split (aligned to BLOCK_N)
    if DENSE_POOL:
        n_pool = tl.minimum((q_pos0 + loc + 1) // compress_rate, pool_len)
    else:
        n_pool = k_len
    n_win = win_len if HAS_WINDOW else 0
    n_tot = n_win + n_pool
    chunk = tl.cdiv(tl.cdiv(n_tot, n_splits), BLOCK_N) * BLOCK_N
    j0 = split * chunk
    j1 = tl.minimum(j0 + chunk, n_tot)

    hloc = tl.arange(0, BLOCK_H)
    if j0 >= j1:
        base = ((pid * n_splits + split) * BLOCK_H + hloc) * 2
        tl.store(ws_ml + base, tl.full((BLOCK_H,), -float("inf"), tl.float32))
        tl.store(ws_ml + base + 1, tl.zeros((BLOCK_H,), tl.float32))
        return

    offs_h = (pid % h_blocks) * BLOCK_H + hloc
    valid_h = offs_h < H
    offs_c = tl.arange(0, D_c_pad)
    valid_c = offs_c < D_c
    offs_r = tl.arange(0, D_r if D_r > 0 else 1)
    D = D_c + D_r

    if Q_SPLIT:
        qc = tl.load(q + (offs_h * ring_stride + row)[:, None] * D_c + offs_c[None, :],
                     mask = valid_h[:, None] & valid_c[None, :], other = 0.0)
        if D_r > 0:
            qr = tl.load(ring + (row * H + offs_h)[:, None] * D_r + offs_r[None, :],
                         mask = valid_h[:, None], other = 0.0)
    else:
        q_base = q + (row * H + offs_h)[:, None] * D
        qc = tl.load(q_base + offs_c[None, :], mask = valid_h[:, None] & valid_c[None, :], other = 0.0)
        if D_r > 0:
            qr = tl.load(q_base + D_c + offs_r[None, :], mask = valid_h[:, None], other = 0.0)

    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale_log2e = scale * LOG2E
    m_state = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    l = tl.zeros((BLOCK_H,), tl.float32)
    acc_c = tl.zeros((BLOCK_H, D_c_pad), tl.float32)
    acc_r = tl.zeros((BLOCK_H, D_r if D_r > 0 else 1), tl.float32)

    if HAS_WINDOW:
        q_abs = q_pos0 + loc
        w1 = tl.minimum(j1, n_win)
        if j0 < w1:
            hi_excl = q_abs - j0 + 1
            lo_abs = tl.maximum(q_abs - w1 + 1, win_floor)

            # 1a. This chunk's rows (abs_pos in [max(lo_abs, q_pos0), hi_excl))
            c_lo = cbase + (tl.maximum(lo_abs, q_pos0) - q_pos0)
            c_hi = cbase + (hi_excl - q_pos0)
            for n0 in tl.range(c_lo, c_hi, BLOCK_W, num_stages = 1):
                offs_w = n0 + tl.arange(0, BLOCK_W)
                in_range = offs_w < c_hi
                vc = tl.load(kv_chunk + offs_w[:, None].to(tl.int64) * D + offs_c[None, :],
                             mask = in_range[:, None] & valid_c[None, :], other = 0.0)
                scores = tl.dot(qc, tl.trans(vc))
                if D_r > 0:
                    vr = tl.load(kv_chunk + offs_w[:, None].to(tl.int64) * D + D_c + offs_r[None, :],
                                 mask = in_range[:, None], other = 0.0)
                    scores = tl.dot(qr, tl.trans(vr), acc = scores)
                scores = scores * qk_scale_log2e
                scores = tl.where(in_range[None, :], scores, -float("inf"))
                m_new = tl.maximum(m_state, tl.max(scores, axis = 1))
                m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
                p = tl.exp2(scores - m_exp[:, None])
                alpha = tl.where(m_state == -float("inf"), 0.0, tl.exp2(m_state - m_exp))
                l = l * alpha + tl.sum(p, axis = 1)
                pv = p.to(vc.dtype)
                acc_c *= alpha[:, None]
                acc_c = tl.dot(pv, vc, acc_c)
                if (not OUT_LATENT) and D_r > 0:
                    acc_r *= alpha[:, None]
                    acc_r = tl.dot(pv, vr, acc_r)
                m_state = m_new

            # 1b. Ring history rows (abs_pos in [lo_abs, min(hi_excl, q_pos0)))
            r_lo = lo_abs - ring_beg
            r_hi = tl.minimum(hi_excl, q_pos0) - ring_beg
            for n0 in tl.range(r_lo, r_hi, BLOCK_W, num_stages = 1):
                offs_w = n0 + tl.arange(0, BLOCK_W)
                in_range = offs_w < r_hi
                vc = tl.load(ring + offs_w[:, None].to(tl.int64) * D + offs_c[None, :],
                             mask = in_range[:, None] & valid_c[None, :], other = 0.0)
                scores = tl.dot(qc, tl.trans(vc))
                if D_r > 0:
                    vr = tl.load(ring + offs_w[:, None].to(tl.int64) * D + D_c + offs_r[None, :],
                                 mask = in_range[:, None], other = 0.0)
                    scores = tl.dot(qr, tl.trans(vr), acc = scores)
                scores = scores * qk_scale_log2e
                scores = tl.where(in_range[None, :], scores, -float("inf"))
                m_new = tl.maximum(m_state, tl.max(scores, axis = 1))
                m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
                p = tl.exp2(scores - m_exp[:, None])
                alpha = tl.where(m_state == -float("inf"), 0.0, tl.exp2(m_state - m_exp))
                l = l * alpha + tl.sum(p, axis = 1)
                pv = p.to(vc.dtype)
                acc_c *= alpha[:, None]
                acc_c = tl.dot(pv, vc, acc_c)
                if (not OUT_LATENT) and D_r > 0:
                    acc_r *= alpha[:, None]
                    acc_r = tl.dot(pv, vr, acc_r)
                m_state = m_new

    p0 = tl.maximum(j0 - n_win, 0)
    p1 = j1 - n_win
    if QC > 0:
        if HAS_WINDOW:
            if j0 < w1:
                inv_l = tl.where(l > 0.0, 1.0 / l, 0.0)
                acc_c = _rot_h32(acc_c * inv_l[:, None], h32, BLOCK_H, D_c_pad).to(tl.float32) * l[:, None]
            if p0 < p1:
                qc = _rot_h32(qc, h32, BLOCK_H, D_c_pad)
        else:
            qc = _rot_h32(qc, h32, BLOCK_H, D_c_pad)

    for n0 in range(p0, p1, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        if DENSE_POOL:
            in_range = offs_n < p1
            idx_s = tl.where(in_range, offs_n, 0)
        else:
            idx = tl.load(indices + row * K_pad + offs_n, mask = offs_n < p1, other = -1)
            in_range = idx >= 0
            idx_s = tl.where(in_range, idx, 0)
        if DENSE_POOL and (page_size % BLOCK_N == 0):
            if (n0 % page_size) + BLOCK_N <= page_size:
                phys_s = tl.load(block_table + bt_row * num_pages_per_row + n0 // page_size)
                if DEBUG_BOUNDS:
                    tl.device_assert(tl.where(in_range, idx_s < pool_len, True), "dsa_split: entry idx >= pool_len")
                    tl.device_assert((phys_s >= 0) & (phys_s < DEBUG_PAGES), "dsa_split: pool page OOB")
                tok = phys_s.to(tl.int64) * page_size + (n0 % page_size) + tl.arange(0, BLOCK_N)
            else:
                page = idx_s // page_size
                phys_v = tl.load(block_table + bt_row * num_pages_per_row + page, mask = in_range, other = 0)
                if DEBUG_BOUNDS:
                    tl.device_assert(tl.where(in_range, idx_s < pool_len, True), "dsa_split: entry idx >= pool_len")
                    tl.device_assert(tl.where(in_range, (phys_v >= 0) & (phys_v < DEBUG_PAGES), True), "dsa_split: pool page OOB")
                tok = phys_v.to(tl.int64) * page_size + idx_s % page_size
        else:
            page = idx_s // page_size
            phys = tl.load(block_table + bt_row * num_pages_per_row + page, mask = in_range, other = 0)
            if DEBUG_BOUNDS:
                tl.device_assert(tl.where(in_range, idx_s < pool_len, True), "dsa_split: entry idx >= pool_len")
                tl.device_assert(tl.where(in_range, (phys >= 0) & (phys < DEBUG_PAGES), True), "dsa_split: pool page OOB")
            tok = phys.to(tl.int64) * page_size + idx_s % page_size
        if QC > 0:
            vc = _qc_load_v(pool_c, pool_s, tok, 0, offs_c, in_range, QC, 1, D_c, D_c_pad)
        else:
            vc = tl.load(pool_c + tok[:, None] * D_c + offs_c[None, :],
                         mask = in_range[:, None] & valid_c[None, :], other = 0.0)
        scores = tl.dot(qc, tl.trans(vc))
        if D_r > 0:
            vr = tl.load(pool_r + tok[:, None] * D_r + offs_r[None, :],
                         mask = in_range[:, None], other = 0.0)
            scores = tl.dot(qr, tl.trans(vr), acc = scores)
        scores = scores * qk_scale_log2e
        scores = tl.where(in_range[None, :], scores, -float("inf"))
        m_new = tl.maximum(m_state, tl.max(scores, axis = 1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        alpha = tl.where(m_state == -float("inf"), 0.0, tl.exp2(m_state - m_exp))
        l = l * alpha + tl.sum(p, axis = 1)
        pv = p.to(vc.dtype)
        acc_c *= alpha[:, None]
        acc_c = tl.dot(pv, vc, acc_c)
        if (not OUT_LATENT) and D_r > 0:
            acc_r *= alpha[:, None]
            acc_r = tl.dot(pv, vr, acc_r)
        m_state = m_new

    # Partials out (fp32)
    base = ((pid * n_splits + split) * BLOCK_H + hloc) * 2
    tl.store(ws_ml + base, m_state)
    tl.store(ws_ml + base + 1, l)
    if OUT_LATENT:
        abase = ((pid * n_splits + split) * BLOCK_H + hloc)[:, None] * D_c
        tl.store(ws_acc + abase + offs_c[None, :], acc_c, mask = valid_c[None, :])
    else:
        abase = ((pid * n_splits + split) * BLOCK_H + hloc)[:, None] * D
        tl.store(ws_acc + abase + offs_c[None, :], acc_c, mask = valid_c[None, :])
        tl.store(ws_acc + abase + D_c + offs_r[None, :], acc_r)

@triton.jit(do_not_specialize = ["q_pos0", "R", "n_splits"])
def _dsa_attn_combine_kernel(
    ws_ml,               # (R * HB * S * BLOCK_H * 2) fp32
    ws_acc,              # (R * HB * S * BLOCK_H * D) fp32
    sinks,               # (H,) fp32 (HAS_SINKS)
    derot_inv_freq,      # (D_r // 2,) fp32 (DEROTATE)
    out,                 # (R, H, D) fp16 or (H / HPG, R, HPG * D) when HPG > 0
    q_pos0,
    R,
    n_splits,
    h32,                 # (32, 32) fp16 H32 / sqrt(32) (QC > 0)
    H: tl.constexpr,
    D_c: tl.constexpr,
    D_r: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    DEROTATE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,       # even; D_c is even so rope pairs never straddle tiles
    SEQ: tl.constexpr = 1,
    MULTIROW: tl.constexpr = 0,  # q_pos0 is a per-job i32 array when set
    OUT_LATENT: tl.constexpr = 0,  # ws rows are D_c wide; emit head-major (H, R, D_c)
    QC: tl.constexpr = 0,          # split partials came from a packed pool (rotated)
):
    """Combine phase: 2-pass log2-domain merge of the split partials (sink folded in as
    one more partial), normalize, de-rotate (skipped for pure-latent D tiles) and store.
    One program per (row, head block, D tile)."""
    pid = tl.program_id(0)
    dtile = tl.program_id(1)
    h_blocks: tl.constexpr = (H + BLOCK_H - 1) // BLOCK_H
    row = pid // h_blocks
    offs_h = (pid % h_blocks) * BLOCK_H + tl.arange(0, BLOCK_H)
    valid_h = offs_h < H
    hloc = tl.arange(0, BLOCK_H)
    D: tl.constexpr = D_c if OUT_LATENT else D_c + D_r
    offs_d = dtile * BLOCK_D + tl.arange(0, BLOCK_D)
    valid_d = offs_d < D

    LOG2E: tl.constexpr = 1.4426950408889634
    if HAS_SINKS:
        m_sink = tl.load(sinks + offs_h, mask = valid_h, other = -float("inf")) * LOG2E
        m_max = m_sink
    else:
        m_sink = tl.full((BLOCK_H,), -float("inf"), tl.float32)
        m_max = m_sink

    # Pass 1: global max across all splits (no ws_acc reads)
    for s in range(n_splits):
        base = (pid * n_splits + s) * BLOCK_H + hloc
        m_s = tl.load(ws_ml + base * 2)
        m_max = tl.maximum(m_max, m_s)

    m_exp = tl.where(m_max == -float("inf"), 0.0, m_max)
    if HAS_SINKS:
        l_run = tl.where(m_sink == -float("inf"), 0.0, tl.exp2(m_sink - m_exp))
    else:
        l_run = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

    # Pass 2: weighted accumulate, skipping empty splits
    for s in range(n_splits):
        base = (pid * n_splits + s) * BLOCK_H + hloc
        m_s = tl.load(ws_ml + base * 2)
        if tl.max(m_s, axis = 0) > -float("inf"):
            l_s = tl.load(ws_ml + base * 2 + 1)
            w_s = tl.where(m_s == -float("inf"), 0.0, tl.exp2(m_s - m_exp))
            a_s = tl.load(ws_acc + base[:, None] * D + offs_d[None, :],
                          mask = (m_s > -float("inf"))[:, None] & valid_d[None, :], other = 0.0)
            l_run += l_s * w_s
            acc += a_s * w_s[:, None]

    denom = tl.where(l_run == 0.0, 1.0, l_run)
    o = acc / denom[:, None]

    if QC > 0:
        # Partials from a packed pool are in the rotated domain: one inverse rotation per
        # 32-group of the latent columns (rope columns are never rotated; D_c % 32 == 0).
        if dtile * BLOCK_D < D_c:
            o_rot = _rot_h32(o, h32, BLOCK_H, BLOCK_D).to(tl.float32)
            if (dtile + 1) * BLOCK_D > D_c:
                o = tl.where(offs_d[None, :] < D_c, o_rot, o)
            else:
                o = o_rot

    if DEROTATE:
        # Pair rotation only needed for tiles intersecting the rope columns [D_c, D)
        if (dtile + 1) * BLOCK_D > D_c:
            offs_p = (dtile * BLOCK_D) // 2 + tl.arange(0, BLOCK_D // 2)
            col_e = offs_p * 2
            in_rope = col_e >= D_c
            fr = tl.load(derot_inv_freq + tl.where(in_rope, (col_e - D_c) // 2, 0),
                         mask = in_rope, other = 0.0)
            if MULTIROW:
                qp = tl.load(q_pos0 + row // SEQ) + row % SEQ
            else:
                qp = q_pos0 + row
            theta = fr * qp
            cos = tl.cos(theta)[None, :]
            sin = tl.sin(theta)[None, :]
            o_e, o_o = tl.split(tl.reshape(o, (BLOCK_H, BLOCK_D // 2, 2)))
            o = tl.interleave(o_e * cos - o_o * sin, o_o * cos + o_e * sin)

    if OUT_LATENT:
        base_h = (offs_h * R + row) * D_c
    elif HPG > 0:
        base_h = (offs_h // HPG) * (R * HPG * D) + row * (HPG * D) + (offs_h % HPG) * D
    else:
        base_h = (row * H + offs_h) * D
    tl.store(out + base_h[:, None] + offs_d[None, :], o.to(tl.float16),
             mask = valid_h[:, None] & valid_d[None, :])

@triton.jit(do_not_specialize = ["T", "R", "q_pos0", "bound_max", "S_stride"],
            debug = dsa_debug_bounds)
def _dsa_indexer_kernel(
    q_idx,               # (R, H_i, D_i) fp16, rope applied
    w,                   # (R, H_i) fp16 raw head weights (scales folded into `scale`)
    k_idx,               # (T, D_i) fp16 indexer keys, rope applied; paged when EPP > 0
    scores,              # (R, S_stride) fp16 or fp32 out (the accumulation is fp32 either way)
    T,                   # runtime: valid keys
    R,                   # runtime: valid query rows
    q_pos0,              # runtime: absolute position of query row 0
    bound_max,           # runtime: entry count clamp; bound[r] =
                         #   min((q_pos0 + r + 1) // compress_rate, bound_max)
    block_table,         # EPP > 0: (npr,) i32 page table of the (single) job
    H_i: tl.constexpr,
    D_i: tl.constexpr,
    S_stride,
    compress_rate: tl.constexpr,
    scale: tl.constexpr,             # D_i ** -0.5 * H_i ** -0.5
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EPP: tl.constexpr = 0,           # pool entries per page; 0 = contiguous k_idx
    DEBUG_BOUNDS: tl.constexpr = 0,
    DEBUG_PAGES: tl.constexpr = 0,
):
    """Lightning-indexer scoring: scores[r, s] = sum_h w[r, h] * relu(q[r, h] . k[s]) * scale.
    GEMM-shaped with a per-head ReLU epilogue; the head loop runs H_i full MMA dots against
    a resident key tile. Shared between raw-token keys (V3.2-on-MLA) and pooled keys (V4
    CSA), only the key tensor differs. Causal entry bound applied in the epilogue."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_m = offs_m < R
    valid_n = offs_n < T

    # Causal tile early-exit: every valid row in this block has bound <= block_bound,
    # so tiles strictly past block_bound are all -inf (skip key load and H_i head dots).
    block_bound = tl.minimum((q_pos0 + tl.minimum((pid_m + 1) * BLOCK_M, R)) // compress_rate, bound_max)
    if pid_n * BLOCK_N >= block_bound:
        neg_inf = tl.full((BLOCK_M, BLOCK_N), -float("inf"), scores.dtype.element_ty)
        tl.store(scores + offs_m[:, None].to(tl.int64) * S_stride + offs_n[None, :], neg_inf,
                 mask = valid_m[:, None] & valid_n[None, :])
        return

    offs_d = tl.arange(0, D_i)

    if EPP > 0:
        if EPP % BLOCK_N == 0:
            phys = tl.load(block_table + (pid_n * BLOCK_N) // EPP)
            if DEBUG_BOUNDS:
                tl.device_assert((phys >= 0) & (phys < DEBUG_PAGES), "dsa_indexer: pool page OOB")
            k_rows = phys.to(tl.int64) * EPP + (pid_n * BLOCK_N) % EPP + tl.arange(0, BLOCK_N)
        else:
            phys = tl.load(block_table + offs_n // EPP, mask = valid_n, other = 0)
            if DEBUG_BOUNDS:
                tl.device_assert(tl.where(valid_n, (phys >= 0) & (phys < DEBUG_PAGES), True), "dsa_indexer: pool page OOB")
            k_rows = phys.to(tl.int64) * EPP + offs_n % EPP
    else:
        k_rows = offs_n.to(tl.int64)
    k = tl.load(k_idx + k_rows[:, None] * D_i + offs_d[None, :],
                mask = valid_n[:, None], other = 0.0)
    kt = tl.trans(k)

    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for h in range(H_i):
        qh = tl.load(q_idx + (offs_m * H_i + h)[:, None] * D_i + offs_d[None, :],
                     mask = valid_m[:, None], other = 0.0)
        logits = tl.dot(qh, kt)
        wh = tl.load(w + offs_m * H_i + h, mask = valid_m, other = 0.0)
        acc += tl.maximum(logits, 0.0) * wh[:, None].to(tl.float32)

    acc = acc * scale
    bound = tl.minimum((q_pos0 + offs_m + 1) // compress_rate, bound_max)
    acc = tl.where(offs_n[None, :] < bound[:, None], acc, -float("inf"))
    tl.store(scores + offs_m[:, None].to(tl.int64) * S_stride + offs_n[None, :], acc.to(scores.dtype.element_ty),
             mask = valid_m[:, None] & valid_n[None, :])


_FEWQ_SMS: dict[int, int] = {}


def fewq_grid_y(device, R: int, max_tiles: int) -> int:
    """Cap the y-grid of _dsa_indexer_fewq_kernel for fixed-grid CUDA graphs on large caches
    (e.g. 1M tokens -> 2048 tiles/row) so short contexts avoid launching tens of thousands of
    early-exiting blocks, while keeping >= 4 blocks/SM to saturate long contexts."""
    if max_tiles <= 1:
        return max(max_tiles, 1)
    idx = device.index if isinstance(device, torch.device) else int(device)
    sms = _FEWQ_SMS.get(idx)
    if sms is None:
        sms = torch.cuda.get_device_properties(idx).multi_processor_count
        _FEWQ_SMS[idx] = sms
    cap = max((4 * sms + R - 1) // R, 16)
    return min(max_tiles, cap)


@triton.jit(do_not_specialize = ["T", "R", "q_pos0", "bound_max", "num_pages_per_row", "S_stride"],
            debug = dsa_debug_bounds)
def _dsa_indexer_fewq_kernel(
    q_idx,               # (R, H_i, D_i) fp16, rope applied
    w,                   # (R, H_i) fp16 raw head weights
    k_idx,               # (T, D_i) fp16 indexer keys, rope applied; paged when EPP > 0
    scores,              # (R, S_stride) fp16 or fp32 out (the accumulation is fp32 either way)
    T,
    R,
    q_pos0,
    bound_max,
    block_table,         # EPP > 0: i32 page table, one row per job (row 0 if not MULTIROW)
    num_pages_per_row,   # EPP > 0, MULTIROW: block table row stride
    H_i: tl.constexpr,
    H_pad: tl.constexpr,
    D_i: tl.constexpr,
    S_stride,
    compress_rate: tl.constexpr,
    scale: tl.constexpr,             # D_i ** -0.5 * H_i ** -0.5
    BLOCK_N: tl.constexpr,
    SEQ: tl.constexpr = 1,
    MULTIROW: tl.constexpr = 0,      # T/q_pos0/bound_max are per-job i32 arrays
    EPP: tl.constexpr = 0,           # pool entries per page; 0 = contiguous k_idx
    DEBUG_BOUNDS: tl.constexpr = 0,
    DEBUG_PAGES: tl.constexpr = 0,
):
    """Few-query variant (decode): grid-strided along key tiles per query row with HEADS as
    the MMA M dim. A single dot replaces the head loop, which is a serial latency chain
    when the row tile is nearly empty; grid-striding caps the fixed graph launch grid on
    large caches while reusing q/w in registers across tiles at long contexts."""
    r = tl.program_id(0)
    pid_n0 = tl.program_id(1)
    num_n = tl.num_programs(1)
    if MULTIROW:
        job = r // SEQ
        loc = r % SEQ
        T = tl.load(T + job)
        q_pos0 = tl.load(q_pos0 + job)
        bound_max = tl.load(bound_max + job)
        block_table = block_table + job * num_pages_per_row
    else:
        loc = r
    T = tl.maximum(T, 0)
    n_tiles = tl.cdiv(T, BLOCK_N)
    # In a captured graph the grid is fixed across replays with T patched per call;
    # programs past n_tiles retire immediately (the tail of scores holds -inf from init).
    if pid_n0 >= n_tiles:
        return
    bound = tl.maximum(tl.minimum((q_pos0 + loc + 1) // compress_rate, bound_max), 0)
    active_tiles = tl.minimum(n_tiles, tl.cdiv(bound, BLOCK_N))
    r_stride = r.to(tl.int64) * S_stride

    if pid_n0 < active_tiles:
        offs_d = tl.arange(0, D_i)
        offs_h = tl.arange(0, H_pad)
        valid_h = offs_h < H_i
        qh = tl.load(q_idx + (r * H_i + offs_h)[:, None] * D_i + offs_d[None, :],
                     mask = valid_h[:, None], other = 0.0)                     # (H_pad, D)
        wh = tl.load(w + r * H_i + offs_h, mask = valid_h, other = 0.0).to(tl.float32)

        for pid_n in range(pid_n0, active_tiles, num_n):
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            valid_n = offs_n < T
            if EPP > 0:
                if EPP % BLOCK_N == 0:
                    phys = tl.load(block_table + (pid_n * BLOCK_N) // EPP)
                    if DEBUG_BOUNDS:
                        tl.device_assert((phys >= 0) & (phys < DEBUG_PAGES), "dsa_fewq: pool page OOB")
                    k_rows = phys.to(tl.int64) * EPP + (pid_n * BLOCK_N) % EPP + tl.arange(0, BLOCK_N)
                else:
                    phys = tl.load(block_table + offs_n // EPP, mask = valid_n, other = 0)
                    if DEBUG_BOUNDS:
                        tl.device_assert(tl.where(valid_n, (phys >= 0) & (phys < DEBUG_PAGES), True), "dsa_fewq: pool page OOB")
                    k_rows = phys.to(tl.int64) * EPP + offs_n % EPP
            else:
                k_rows = offs_n.to(tl.int64)
            k = tl.load(k_idx + k_rows[:, None] * D_i + offs_d[None, :],
                        mask = valid_n[:, None], other = 0.0)                  # (N, D)
            logits = tl.dot(qh, tl.trans(k))                                   # (H_pad, N)
            acc = tl.sum(tl.maximum(logits, 0.0) * wh[:, None], axis = 0) * scale
            acc = tl.where(offs_n < bound, acc, -float("inf"))
            tl.store(scores + r_stride + offs_n, acc.to(scores.dtype.element_ty), mask = valid_n)

    # Tiles within [active_tiles, n_tiles) are causally masked for this query row: fill -inf
    # directly (scores may hold stale values from a longer prior context).
    mask_start = pid_n0 + tl.cdiv(tl.maximum(active_tiles - pid_n0, 0), num_n) * num_n
    if mask_start < n_tiles:
        neg_inf = tl.full((BLOCK_N,), -float("inf"), scores.dtype.element_ty)
        for pid_n in range(mask_start, n_tiles, num_n):
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            tl.store(scores + r_stride + offs_n, neg_inf, mask = offs_n < T)


@triton.jit(do_not_specialize = ["num_pages_per_row", "append_len"])
def _dsa_pool_update_kernel(
    plane,               # flat (pages * page_size, 2 * D) packed [k || gate] rows
    pool_plane,          # flat (pages * EPP_POOL, D) pooled keys
    ape,                 # (P, D) fp16 learned in-pool position embedding
    block_table,         # (bsz, num_pages_per_row) i32
    cache_seqlens,       # (bsz,) i32, pre-append counts
    num_pages_per_row,
    append_len,
    page_size: tl.constexpr,
    P: tl.constexpr,     # tokens per pool
    D: tl.constexpr,
    MAXPOOLS: tl.constexpr,   # grid height: append_len // P + 1
):
    """(Re)build the pooled keys touched by this append: softmax(gate + ape) over the
    pool's present members, weighted mean of their keys. Branch-free w.r.t. pool
    completion: partially filled pools are written too but never selected (the causal
    bound admits only complete pools), and the write that completes a pool sees all P
    members. Pools never straddle pages (page_size % P == 0)."""
    b = tl.program_id(0)
    pi = tl.program_id(1)
    pos0 = tl.load(cache_seqlens + b)
    t_end = pos0 + append_len
    pool = pos0 // P + pi
    if pool * P >= t_end:
        return

    LOG2E: tl.constexpr = 1.4426950408889634
    offs_d = tl.arange(0, D)
    bt = block_table + b * num_pages_per_row
    phys0 = tl.load(bt + (pool * P) // page_size)
    row0 = phys0.to(tl.int64) * page_size + (pool * P) % page_size

    # Per-dim softmax over the present members (j: token pool*P + j < t_end)
    if (P & (P - 1)) == 0:
        offs_j = tl.arange(0, P)
        valid_j = (pool * P + offs_j) < t_end
        rows = row0 + offs_j
        gv = tl.load(plane + rows[:, None] * (2 * D) + D + offs_d[None, :],
                     mask = valid_j[:, None], other = 0.0).to(tl.float32) \
           + tl.load(ape + offs_j[:, None] * D + offs_d[None, :],
                     mask = valid_j[:, None], other = 0.0).to(tl.float32)
        gv = tl.where(valid_j[:, None], gv, -float("inf"))
        m = tl.max(gv, axis = 0)
        e = tl.exp2((gv - m[None, :]) * LOG2E)
        den = tl.sum(e, axis = 0)
        kv = tl.load(plane + rows[:, None] * (2 * D) + offs_d[None, :],
                     mask = valid_j[:, None], other = 0.0).to(tl.float32)
        pk = tl.sum(e * kv, axis = 0) / den
    else:
        m = tl.full((D,), -float("inf"), tl.float32)
        for j in range(P):
            if pool * P + j < t_end:
                row = row0 + j
                gv = tl.load(plane + row * (2 * D) + D + offs_d).to(tl.float32) \
                   + tl.load(ape + j * D + offs_d).to(tl.float32)
                m = tl.maximum(m, gv)
        den = tl.zeros((D,), tl.float32)
        acc = tl.zeros((D,), tl.float32)
        for j in range(P):
            if pool * P + j < t_end:
                row = row0 + j
                gv = tl.load(plane + row * (2 * D) + D + offs_d).to(tl.float32) \
                   + tl.load(ape + j * D + offs_d).to(tl.float32)
                e = tl.exp2((gv - m) * LOG2E)
                den += e
                acc += e * tl.load(plane + row * (2 * D) + offs_d).to(tl.float32)
        pk = acc / den

    prow = phys0.to(tl.int64) * (page_size // P) + pool % (page_size // P)
    tl.store(pool_plane + prow * D + offs_d, pk.to(tl.float16))


@triton.jit(do_not_specialize = ["q_pos0"])
def _dsa_pool_expand_kernel(
    pool_idx,            # (R, KP_pool) i32 selected pool ids, -1 padded
    out,                 # (R, K_pad) i32 raw token indices
    q_pos0,              # scalar (patched) or per-job i32 array (MULTIROW)
    P: tl.constexpr,
    SEL: tl.constexpr,   # pools selected per row (topk // P)
    K_pad: tl.constexpr,
    KP_pool: tl.constexpr,
    TAIL: tl.constexpr,
    SEQ: tl.constexpr = 1,
    MULTIROW: tl.constexpr = 0,
    BLOCK: tl.constexpr = 256,
):
    """Expand selected pools to raw token indices (pool * P + j) and append the query's
    incomplete tail pool as raw tokens. -1 entries pass through; unwritten columns pad
    with -1."""
    r = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK
    offs = c0 + tl.arange(0, BLOCK)
    if MULTIROW:
        job = r // SEQ
        loc = r % SEQ
        q_pos = tl.load(q_pos0 + job) + loc
    else:
        q_pos = q_pos0 + r % SEQ
    vis = q_pos + 1

    # Expanded region [0, SEL * P)
    pool = tl.load(pool_idx + r * KP_pool + offs // P, mask = offs < SEL * P, other = -1)
    v = tl.where(pool >= 0, pool * P + offs % P, -1)

    # Tail region [SEL * P, SEL * P + P - 1)
    if TAIL:
        tcount = vis % P
        tstart = vis - tcount
        ti = offs - SEL * P
        tv = tl.where(ti < tcount, tstart + ti, -1)
        v = tl.where((ti >= 0) & (ti < P - 1), tv, v)

    v = tl.where(offs < SEL * P + (P - 1 if TAIL else 0), v, -1)
    tl.store(out + r * K_pad + offs, v, mask = offs < K_pad)

# Packed-pool prefill staging: the gathered kernel dequantizes every selected entry per query
# row, so a prefill chunk of R rows re-expands R * k entries per layer (R = 4096, k = 2048:
# 8.4M expansions), several times the whole context. From EXL3_DSA_QC_STAGE_MIN_R rows on, the
# referenced pool window (pool_len entries, i.e. the actual context, never the cache pool) is
# gathered and dequantized once into a per-call fp16 transient and the fp16 kernel runs over
# it: measured 3.9x faster attention at 16k context (GLM-5.3, q6). EXL3_DSA_QC_STAGE=0 keeps
# the online path; _MAX_ENTRIES bounds the transient (1M entries * 576 dims ~ 1.2 GB)
_dsa_qc_stage = os.environ.get("EXL3_DSA_QC_STAGE", "1") != "0"
_dsa_qc_stage_min_r = int(os.environ.get("EXL3_DSA_QC_STAGE_MIN_R", "64"))
_dsa_qc_stage_max_entries = int(os.environ.get("EXL3_DSA_QC_STAGE_MAX_ENTRIES", str(1 << 20)))
# Dense page-copy fast path threshold for stage_host on small, heavily oversampled pools (avoids
# torch.unique() over millions of indices, its host sync, and index remapping)
_DSA_STAGE_DENSE_MAX = 65536


@triton.jit
def _dsa_stage_packed_pool_kernel(
    pool_c,              # flat (pages * page_size, G * BITS) int32
    pool_s,              # flat (pages * page_size, G) fp16
    pool_r,              # flat (pages * page_size, D_r) fp16 (when D_r > 0)
    block_table,         # (npw,) int32 page indices
    h32,                 # (32, 32) fp16 H32 / sqrt(32)
    out_c,               # (npw * page_size, D_c) fp16
    out_r,               # (npw * page_size, D_r) fp16 (when D_r > 0)
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_c_pad: tl.constexpr,
    D_r: tl.constexpr,
    BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASKED: tl.constexpr,
):
    """Fused gather + QC dequant + inverse H32 rotation (+ optional rope page copy) for
    prefill staging: avoids intermediate contiguous pc/ps/pages copies."""
    page_idx = tl.program_id(0)
    tile_in_page = tl.program_id(1)
    phys = tl.load(block_table + page_idx)
    offs = tile_in_page * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_n = offs < page_size
    tok = phys.to(tl.int64) * page_size + tl.where(valid_n, offs, 0) if MASKED else (phys.to(tl.int64) * page_size + offs)
    offs_c = tl.arange(0, D_c_pad)
    valid_c = offs_c < D_c
    vc = _qc_load_v(pool_c, pool_s, tok, 0, offs_c, valid_n, BITS, 1, D_c, D_c_pad, MASKED = MASKED)
    vc = _rot_h32(vc, h32, BLOCK_N, D_c_pad)
    dst_row = page_idx.to(tl.int64) * page_size + offs
    if MASKED:
        tl.store(out_c + dst_row[:, None] * D_c + offs_c[None, :], vc, mask = valid_n[:, None] & valid_c[None, :])
    else:
        tl.store(out_c + dst_row[:, None] * D_c + offs_c[None, :], vc, mask = valid_c[None, :])
    if D_r > 0:
        offs_r = tl.arange(0, D_r)
        if MASKED:
            vr = tl.load(pool_r + tok[:, None] * D_r + offs_r[None, :], mask = valid_n[:, None], other = 0.0)
            tl.store(out_r + dst_row[:, None] * D_r + offs_r[None, :], vr, mask = valid_n[:, None])
        else:
            vr = tl.load(pool_r + tok[:, None] * D_r + offs_r[None, :])
            tl.store(out_r + dst_row[:, None] * D_r + offs_r[None, :], vr)


def _stage_packed_pool(pool_c, qc, pool_r, block_table, page_size, pool_len, D_c, D_r):
    """Gather the pages holding entries [0, pool_len) of a packed pool and dequantize them into
    a contiguous fp16 pool with an identity block table in a single fused kernel. Returns
    (pool_c, pool_r, block_table) for the fp16 kernel path."""
    pool_s, bits = qc
    G = D_c // 32
    npw = -(-pool_len // page_size)
    n_rows = npw * page_size
    # pow2: few distinct sizes, but never past the pool itself: the rounding alone would
    # double a 2049-page window to 4096 pages. MLAttention.autosplit_extra_measure stages a
    # window spanning the pool (pools within the staging limit), so its reserve follows the
    # same cap
    pool_rows = pool_c.numel() // (G * bits)
    rows_alloc = min(max(page_size, 1 << (n_rows - 1).bit_length()), max(n_rows, pool_rows))
    dev = pool_c.device
    out_c = torch.empty((rows_alloc, D_c), dtype = torch.half, device = dev)
    out_r = torch.empty((n_rows, D_r), dtype = torch.half, device = dev) if D_r > 0 else pool_r
    h32 = _get_h32(dev)
    bn = 32 if page_size >= 32 else max(16, triton.next_power_of_2(page_size))
    masked = (page_size % bn) != 0
    with torch.cuda.device(dev):
        _dsa_stage_packed_pool_kernel[(npw, triton.cdiv(page_size, bn))](
            pool_c, pool_s,
            pool_r.reshape(-1, D_r) if D_r > 0 else pool_r,
            block_table[0], h32,
            out_c, out_r,
            page_size = page_size, D_c = D_c, D_c_pad = triton.next_power_of_2(D_c),
            D_r = D_r, BITS = bits, BLOCK_N = bn, MASKED = masked,
            num_warps = 4, num_stages = 2,
        )
    bt = _get_identity_bt(dev, npw).unsqueeze(0)
    return out_c[:n_rows].view(npw, page_size, D_c), (out_r.view(npw, page_size, D_r) if D_r > 0 else pool_r), bt


def dsa_attn(
    q,                       # (R, H, D_c + D_r) fp16, rope slice pre-rotated
    pool_c,                  # (pages, page_size, D_c) or (rows, D_c) fp16
    pool_r,                  # matching rope-part tensor, D_r wide
    block_table,             # (R, num_pages_per_row) int32
    sinks = None,            # (H,) fp32 or None
    ring = None,             # (ring_rows, D_c + D_r) fp16: rows at abs - ring_beg (window)
    kv_chunk = None,         # (R, D_c + D_r) fp16: this chunk's rows at abs - q_pos0
    win_len = 0,
    win_floor = 0,           # lowest absolute position visible to the window
    ring_beg = 0,            # absolute position of ring row 0
    indices = None,          # (R, K_pad) int32, -1 padded (gathered mode)
    k_len = 0,
    pool_len = 0,            # dense mode: pool entry count
    q_pos0 = 0,              # dense mode: absolute position of query row 0
    compress_rate = 1,       # dense mode causal bound divisor
    scale = None,
    derot_inv_freq = None,   # (D_r // 2,) fp32: fuse eq. 26 output rotation at q_pos0 + row
                             # (pass the NEGATED frequency table for de-rotation)
    groups = 1,              # > 1: store output group-major (groups, R, (H // groups) * D)
    group_major = None,      # force group-major layout even at groups == 1 (TP shard
                             # holding a single o_group); default = (groups > 1)
    out = None,
    n_splits = 0,            # flash-decoding splits; 0 = auto (few queries -> split path)
    block_h = 32,
    block_n = 32,
    num_warps = 4,
    num_stages = 3,
    page_size = 256,         # pool entries per block-table page (PAGE_SIZE // m for the
                             # paged pools; 256 with an identity table for contiguous pools)
    nc_block = False,        # DSpark draft mode: non-causal chunk + window history from the
                             # ring (single job per call; forces the one-shot kernel)
    nc_chunk = False,        # non-causal image chunk (DeepSeek-V4 vision): every query sees
                             # the whole chunk (bidirectional) plus its own win_len-wide
                             # causal window into the ring history; pool phases unchanged
                             # (single job, one-shot kernel)
    multirow = None,         # batched jobs: dict(q_pos, win_floor, ring_beg, pool_len,
                             # k_len (B,) i32; slot_ids (B,) i32; ring_stride int; seq int)
                             # -- scalar args of the same names are ignored, ring is the
                             # stacked (slots, rows, D) tensor, block_table holds one row
                             # per JOB, R = B * seq
    q_pe = None,             # GLM-5.2 absorbed form: q is the HEAD-MAJOR latent (H, R, D_c)
                             # and q_pe the token-major rope queries (R, H, D_r); the kernel
                             # reads both directly, no packed copy exists anywhere
    out_latent = False,      # emit only the latent half, head-major (H, R, D_c): the exact
                             # mla_unfold input, with the rope half never accumulated
    qc = None,               # (scales, bits): pool_c is the packed quantized pool (pages,
                             # page_size, D_c // 32 * bits) int32 with fp16 group scales
                             # (pages, page_size, D_c // 32); read online in the kernels
    stage_host = False,      # pool_c/pool_r live in pinned host RAM (pinned_cuda_view): stage
                             # the referenced entries once into VRAM for multi-query prefills
):
    """Core DSA attention over [sliding ring ++ pool entries], V IS K. Gathered mode when
    `indices` is given, dense-pool mode otherwise (per-query causal entry bound). With
    derot_inv_freq the eq. 26 output de-rotation is fused into the epilogue (otherwise the
    output's rope slice is still rotated and de-rotation is the caller's epilogue); with
    groups > 1 the output is written group-major for the grouped o_proj."""
    q_split = q_pe is not None
    if q_split:
        # Split absorbed queries exclude every feature that would touch the packed layout
        assert not (win_len and kv_chunk is not None) and \
            derot_inv_freq is None and groups == 1 and not group_major and \
            multirow is None and not nc_block and out_latent
        H, R, D_c = q.shape
        D_r = q_pe.shape[-1]
        D = D_c + D_r
        assert q_pe.shape == (R, H, D_r) and q_pe.is_contiguous() and q.is_contiguous()
    else:
        R, H, D = q.shape
        D_r = pool_r.shape[-1]
        D_c = D - D_r
    if scale is None:
        scale = D ** -0.5
    dense_pool = indices is None
    assert H % groups == 0
    if group_major is None:
        group_major = groups > 1
    hpg = H // groups if group_major else 0
    assert out_latent or q_pe is None or q_pe.shape[-1] > 0, \
        "dsa_attn: D_r == 0 requires out_latent"
    if out_latent:
        out_shape = (H, R, D_c)
        if out is None:
            # Owned by the caller (results may be held across calls); not cached
            out = torch.empty(out_shape, dtype = torch.half, device = q.device)
        else:
            assert out.shape == out_shape
    else:
        out_shape = (groups, R, hpg * D) if group_major else (R, H, D)
        if out is None:
            out = g_tensor_cache.get_scratch(q.device, math.prod(out_shape), torch.half, "dsa_out", R).view(out_shape)
        else:
            assert out.shape == out_shape

    dummy_i = block_table  # any valid int32 pointer for unused int args
    if (stage_host and multirow is None and not nc_block and R >= 8
            and block_table.shape[0] == 1 and pool_len > 0):
        # Host-backed pools bypass GPU L2: stage the unique referenced entries (sparse) or active
        # pages (dense, <= index_topk) once into contiguous VRAM, keeping page_size fixed so
        # Triton does not recompile per chunk. When the pool is small enough and the chunk's
        # selections heavily oversample it (e.g. R=4096 x K=2048 over <=65k entries), copying all
        # active pages directly avoids torch.unique(), its host sync, and index remapping.
        eff_k = k_len or (indices.shape[1] if indices is not None else 0)
        use_sparse_stage = (
            indices is not None
            and not (pool_len <= _DSA_STAGE_DENSE_MAX and R * eff_k >= 4 * pool_len)
        )
        if use_sparse_stage:
            valid = indices >= 0
            uniq_e = torch.unique(indices[valid])
            u_cnt = int(uniq_e.numel())
            if u_cnt > 0:
                phys_e = block_table[0, uniq_e // page_size].long() * page_size + (uniq_e % page_size).long()
                npw = -(-u_cnt // page_size)
                pad_rows = npw * page_size
                if qc is not None:
                    pool_s, qc_bits = qc
                    pc_s = torch.empty((pad_rows, pool_c.shape[-1]), dtype = pool_c.dtype, device = q.device)
                    ps_s = torch.empty((pad_rows, pool_s.shape[-1]), dtype = pool_s.dtype, device = q.device)
                    pc_s[:u_cnt] = pool_c.reshape(-1, pool_c.shape[-1]).index_select(0, phys_e)
                    ps_s[:u_cnt] = pool_s.reshape(-1, pool_s.shape[-1]).index_select(0, phys_e)
                    if pad_rows > u_cnt:
                        ps_s[u_cnt:].zero_()
                    pool_c = pc_s
                    qc = (ps_s, qc_bits)
                else:
                    pc_s = torch.empty((pad_rows, D_c), dtype = pool_c.dtype, device = q.device)
                    pc_s[:u_cnt] = pool_c.reshape(-1, D_c).index_select(0, phys_e)
                    pool_c = pc_s
                if D_r > 0:
                    pr_s = torch.empty((pad_rows, D_r), dtype = pool_r.dtype, device = q.device)
                    pr_s[:u_cnt] = pool_r.reshape(-1, D_r).index_select(0, phys_e)
                    pool_r = pr_s
                remap = torch.empty((pool_len,), dtype = torch.int32, device = q.device)
                remap[uniq_e] = torch.arange(u_cnt, dtype = torch.int32, device = q.device)
                indices = torch.where(valid, remap[indices.clamp(0, pool_len - 1)], indices)
                block_table = _get_identity_bt(q.device, npw).unsqueeze(0)
                pool_len = u_cnt
                dummy_i = block_table
        elif qc is None or not (_dsa_qc_stage and R >= _dsa_qc_stage_min_r and pool_len <= _dsa_qc_stage_max_entries):
            npw = -(-pool_len // page_size)
            phys_p = block_table[0, :npw].long()
            if qc is not None:
                pool_s, qc_bits = qc
                pool_c = pool_c.reshape(-1, page_size, pool_c.shape[-1]).index_select(0, phys_p).reshape(npw * page_size, -1)
                pool_s = pool_s.reshape(-1, page_size, pool_s.shape[-1]).index_select(0, phys_p).reshape(npw * page_size, -1)
                qc = (pool_s, qc_bits)
            else:
                pool_c = pool_c.reshape(-1, page_size, D_c).index_select(0, phys_p)
            if D_r > 0:
                pool_r = pool_r.reshape(-1, page_size, D_r).index_select(0, phys_p)
            block_table = _get_identity_bt(q.device, npw).unsqueeze(0)
            dummy_i = block_table
    if (qc is not None and _dsa_qc_stage and multirow is None and not nc_block
            and R >= _dsa_qc_stage_min_r and block_table.shape[0] == 1
            and 0 < pool_len <= _dsa_qc_stage_max_entries):
        pool_c, pool_r, block_table = _stage_packed_pool(
            pool_c, qc, pool_r, block_table, page_size, pool_len, D_c, D_r)
        qc = None
        dummy_i = block_table
    if qc is not None:
        pool_s, qc_bits = qc
        assert D_c % 32 == 0 and pool_c.dtype == torch.int32 and pool_s.dtype == torch.half
        h32_t = _get_h32(q.device)
        pc_arg = pool_c
    else:
        pool_s, qc_bits, h32_t = q, 0, q   # any valid fp16 pointers for the unused args
        pc_arg = pool_c.reshape(-1, D_c)
    has_window = win_len > 0 and kv_chunk is not None
    if q_split:
        # The windowless ring slot carries q_pe; kv_chunk stays a dummy pointer
        ring, kv_chunk = q_pe, q
    elif not has_window:
        ring, kv_chunk = q, q
    elif ring is None:
        ring = kv_chunk    # window fully inside the chunk (win_floor >= q_pos0)
    if indices is None:
        indices, K_pad = dummy_i, 32
    else:
        K_pad = indices.shape[1]
        k_len = k_len or K_pad
    if sinks is None:
        sinks_t, has_sinks = q, False
    else:
        sinks_t, has_sinks = sinks, True
    if derot_inv_freq is None:
        derot_t, derotate = q, False   # any valid fp pointer for the unused arg
    else:
        derot_t, derotate = derot_inv_freq, True

    # A single-row block table is shared by every query row (contiguous per-slot pools):
    # stride 0 makes the kernel's bt[row * npr + page] hit row 0 for all rows
    npr = block_table.shape[1] if block_table.shape[0] > 1 else 0
    dbg = 1 if dsa_debug_bounds else 0
    if dsa_debug_bounds:
        # Debug codegen inflates the one-shot kernel's smem footprint past 99 KB devices;
        # halve the head tile (perf is irrelevant with asserts on)
        num_stages = min(num_stages, 2)
        block_h = min(block_h, 16)
    if dsa_debug_bounds:
        pool_rows = pool_s.numel() // (D_c // 32) if qc is not None else pool_c.numel() // max(D_c, 1)
        dbg_pages = -(-pool_rows // max(page_size, 1))
    else:
        dbg_pages = 0
    if nc_block:
        n_splits = 1
    nc_hist = 0
    if nc_chunk:
        assert has_window and not nc_block and multirow is None, "nc_chunk: single windowed job only"
        n_splits = 1
        # Scan the whole chunk plus (win_len - 1) history rows below it; the kernel keeps
        # only each row's own history window
        nc_hist = win_len
        win_len = win_len + R - 1
    if multirow is not None:
        n_splits = n_splits or 8
    if n_splits == 0:
        if R <= 8:
            est = (win_len if has_window else 0) + \
                  (k_len if indices is not dummy_i else min(pool_len, (q_pos0 + R) // max(compress_rate, 1)))
            hb_est = triton.cdiv(H, min(block_h, 16))
            sms = _get_sms(q.device)
            max_by_work = max(1, triton.cdiv(est, block_n))
            target = max(1, (2 * sms) // max(R * hb_est, 1))
            n_splits = min(target, max_by_work, 24)
        else:
            n_splits = 1

    if n_splits > 1:
        block_h = min(block_h, 16)   # more head-blocks: the split path wants parallelism
        # Head tile and kv tile, then pipeline depth, against the device's shared memory
        # (smem.py); the workspace below follows the picked head tile
        hb_ladder = [(bh, bn, ns) for ns in (2, 1) for bh in halving_ladder(block_h, 8) for bn in halving_ladder(block_n)]
        # Flash-decoding split: the monolithic kernel at R = 1 is 2 blocks walking the key
        # tiles serially (pure latency); the split phase spreads the keys over
        # R * h_blocks * n_splits programs and the combine folds sinks/derot/store
        D_out = D_c if out_latent else D
        def workspace(bh):
            hb = triton.cdiv(H, bh)
            ws_ml = g_tensor_cache.get_scratch(q.device, R * hb * n_splits * bh * 2, torch.float, "dsa_ws_ml", R)
            ws_acc = g_tensor_cache.get_scratch(q.device, R * hb * n_splits * bh * D_out, torch.float, "dsa_ws_acc", R)
            return hb, ws_ml, ws_acc
        if multirow is not None:
            mr = multirow
            a_klen, a_pool = mr["k_len"], mr["pool_len"]
            a_qpos, a_floor, a_beg = mr["q_pos"], mr["win_floor"], mr["ring_beg"]
            a_slots, a_rstride, a_seq = mr["slot_ids"], mr["ring_stride"], mr["seq"]
            npr = block_table.shape[1]     # one block-table row per job
        else:
            a_klen, a_pool, a_qpos, a_floor, a_beg = k_len, pool_len, q_pos0, win_floor, ring_beg
            # ring_stride carries R for the head-major q_lat load in split-q mode
            a_slots, a_rstride, a_seq = 0, (R if q_split else 0), 1
        def s_args(ws_ml, ws_acc):
            return (
                q, ring, kv_chunk, pc_arg, (pool_r.reshape(-1, D_r) if D_r > 0 else pool_r.reshape(-1)),
                block_table, indices, ws_ml, ws_acc,
                a_klen, win_len, a_pool, npr, a_qpos, a_floor, a_beg,
                a_slots, a_rstride, pool_s, h32_t,
            )
        def s_consts(bh, bn):
            return dict(
                H = H, page_size = page_size, D_c = D_c, D_c_pad = triton.next_power_of_2(D_c),
                D_r = D_r, K_pad = K_pad, compress_rate = compress_rate, scale = scale,
                HAS_WINDOW = has_window, DENSE_POOL = dense_pool,
                BLOCK_H = bh, BLOCK_N = bn, BLOCK_W = 16,
                SEQ = a_seq, MULTIROW = multirow is not None,
                DEBUG_BOUNDS = dbg, DEBUG_PAGES = dbg_pages,
                Q_SPLIT = 1 if q_split else 0, OUT_LATENT = 1 if out_latent else 0,
                QC = qc_bits,
            )
        with torch.cuda.device(q.device):
            pick_key = (H, D_c, D_r, K_pad, has_window, dense_pool, a_seq, multirow is not None,
                        dbg, bool(q_split), bool(out_latent), qc_bits, num_warps, hb_ladder[0])
            def probe(cfg):
                bh, bn, ns = cfg
                _, ws_ml, ws_acc = workspace(bh)
                return shared_bytes(_dsa_attn_split_kernel, s_args(ws_ml, ws_acc), **s_consts(bh, bn), num_warps = num_warps, num_stages = ns)
            # ROCm: the MQA decode kernel (dsa_mqa.py) where the shape allows it, at its own tiling
            mqa = dsa_mqa.decode_eligible(s_consts(dsa_mqa.DECODE_BLOCK_H, dsa_mqa.DECODE_BLOCK_N)) if DSA_MQA else None
            if mqa is not None:
                block_h = dsa_mqa.DECODE_BLOCK_H
                hb, ws_ml, ws_acc = workspace(block_h)
                dsa_mqa._dsa_decode_mqa_kernel[(R * hb, n_splits)](
                    *s_args(ws_ml, ws_acc), **dsa_mqa.decode_consts(s_consts(block_h, dsa_mqa.DECODE_BLOCK_N), mqa),
                    num_warps = dsa_mqa.DECODE_WARPS, num_stages = 1,
                )
            else:
                block_h, block_n, s_stages = pick_config(q.device, "dsa_attn_split", pick_key, hb_ladder, probe)
                hb, ws_ml, ws_acc = workspace(block_h)
                _dsa_attn_split_kernel[(R * hb, n_splits)](
                    *s_args(ws_ml, ws_acc), **s_consts(block_h, block_n), num_warps = num_warps, num_stages = s_stages,
                )
            _dsa_attn_combine_kernel[(R * hb, triton.cdiv(D_out, 128))](
                ws_ml, ws_acc, sinks_t, derot_t, out,
                a_qpos, R, n_splits, h32_t,
                H = H, D_c = D_c, D_r = D_r,
                HAS_SINKS = has_sinks, DEROTATE = derotate, HPG = hpg,
                BLOCK_H = block_h, BLOCK_D = 128,
                SEQ = a_seq, MULTIROW = multirow is not None,
                OUT_LATENT = 1 if out_latent else 0,
                QC = qc_bits,
                num_warps = 4, num_stages = 2,
            )
        return out

    m_args = (
        q, ring, kv_chunk, pc_arg, (pool_r.reshape(-1, D_r) if D_r > 0 else pool_r.reshape(-1)),
        block_table, indices, sinks_t, derot_t, out,
        k_len, win_len, pool_len, npr, q_pos0, R, win_floor, ring_beg, pool_s, h32_t,
    )
    def m_consts(cfg):
        bh, bn, _ = cfg
        return dict(
            H = H, page_size = page_size, D_c = D_c, D_c_pad = triton.next_power_of_2(D_c),
            D_r = D_r, K_pad = K_pad, compress_rate = compress_rate,
            scale = scale,
            HAS_WINDOW = has_window,
            HAS_SINKS = has_sinks,
            DENSE_POOL = dense_pool,
            DEROTATE = derotate,
            HPG = hpg,
            BLOCK_H = bh, BLOCK_N = bn, BLOCK_W = 16,
            DEBUG_BOUNDS = dbg, DEBUG_PAGES = dbg_pages,
            NC_BLOCK = 1 if nc_block else 0,
            NC_CHUNK = 1 if nc_chunk else 0, NC_HIST = nc_hist,
            Q_SPLIT = 1 if q_split else 0, OUT_LATENT = 1 if out_latent else 0,
            QC = qc_bits,
        )
    # ROCm: the MQA prefill kernel (dsa_mqa.py) where the shape allows it, at its own tiling
    if DSA_MQA:
        c = m_consts((block_h, block_n, num_stages))
        mqa = dsa_mqa.prefill_eligible(c)
        if mqa is not None:
            D_out = D_c if out_latent else (D_c + D_r)
            with torch.cuda.device(q.device):
                grid = (R * triton.cdiv(H, mqa[0]) * (D_out // mqa[1]),)
                warps = dsa_mqa.prefill_warps(q_split, mqa)
                dsa_mqa._dsa_prefill_mqa_kernel[grid](
                    *m_args, **dsa_mqa.prefill_consts(c, mqa), num_warps = warps, num_stages = 1,
                )
            return out

    # Head tile, then kv tile, then pipeline depth (smem.py); the stock config leads
    ladder = [(block_h, block_n, num_stages)]
    for ns in range(num_stages, 0, -1):
        for bh in halving_ladder(block_h, 8):
            for bn in halving_ladder(block_n):
                if (bh, bn, ns) not in ladder:
                    ladder.append((bh, bn, ns))
    with torch.cuda.device(q.device):   # layer split: launch on the tensor's device
        pick_key = (H, D_c, D_r, K_pad, has_window, has_sinks, dense_pool, derotate, hpg, dbg,
                    bool(nc_block), bool(nc_chunk), nc_hist, bool(q_split), bool(out_latent), qc_bits,
                    num_warps, ladder[0])
        block_h, block_n, num_stages = pick_config(
            q.device, "dsa_attn", pick_key, ladder,
            lambda cfg: shared_bytes(_dsa_attn_kernel, m_args, **m_consts(cfg), num_warps = num_warps, num_stages = cfg[2]))
        grid = (R * triton.cdiv(H, block_h),)
        _dsa_attn_kernel[grid](
            *m_args, **m_consts((block_h, block_n, num_stages)), num_warps = num_warps, num_stages = num_stages,
        )
    return out


def dsa_indexer_scores(
    q_idx,                   # (R, H_i, D_i) fp16, rope applied
    weights,                 # (R, H_i) fp16 raw head weights (H_i ** -0.5 folded in-kernel)
    k_idx,                   # (T, D_i) fp16 key pool, rope applied; contiguous rows, or the
                             # flat paged pool when block_table is given
    q_pos0,                  # absolute position of query row 0
    compress_rate,
    bound_max,               # entry count clamp (valid pool entries)
    scores = None,
    block_m = 64,
    block_n = 128,
    num_warps = 8,
    num_stages = 2,
    block_table = None,      # (npr,) or (1, npr) i32 page table of the (single) job
    epp = 0,                 # pool entries per page (paged mode)
    scale = None,            # None: D_i ** -0.5 * H_i ** -0.5 (DSA); QSA passes dk ** -0.5
):
    """Indexer scores (R, T) with -inf past each query's causal entry bound
    min((q_pos0 + r + 1) // compress_rate, bound_max); feed to topk. fp16 unless the caller
    hands in an fp32 backing, which keeps the scores unrounded (ext.dsa_topk takes either)."""
    R, H_i, D_i = q_idx.shape
    if scale is None:
        scale = D_i ** -0.5 * H_i ** -0.5
    T = bound_max
    if block_table is None:
        T = k_idx.shape[0]
        bt, epp = 0, 0
    else:
        bt = block_table.reshape(-1)
    dbg = 1 if (dsa_debug_bounds and epp) else 0
    dbg_pages = -(-k_idx.shape[0] // epp) if dbg else 0
    # S_stride is a runtime (do_not_specialize) row stride of the score matrix, so varying
    # context lengths reuse a single compiled kernel.
    T_pad = triton.cdiv(max(T, 1), block_n) * block_n
    if scores is None:
        # Deliberately a per-call allocation: the shape grows with the visible context, so it
        # is not tensor-cache material.
        # TODO: The buffer should disappear entirely once scoring and top-k are fused into a streaming kernel
        S_stride = max(block_n, T_pad)
        scores = torch.empty((R, S_stride), dtype = torch.half, device = q_idx.device)
    else:
        S_stride = scores.shape[1]
        assert scores.shape[0] >= R and S_stride >= T_pad and S_stride % 8 == 0 \
            and scores.stride(1) == 1 and scores.stride(0) == S_stride, \
            "dsa_indexer_scores: score backing must be a row-contiguous (>= R, >= T rounded to the tile) view"
    with torch.cuda.device(q_idx.device):
        if R <= 4:
            # Few-query (decode) shape: heads as the MMA M dim, one dot per key tile --
            # the query-tiled kernel degenerates to a serial head loop over padding here
            f_args = (q_idx, weights, k_idx, scores, T, R, q_pos0, bound_max, bt, 0)
            def f_consts(bn):
                return dict(
                    H_i = H_i, H_pad = max(triton.next_power_of_2(H_i), 16), D_i = D_i,
                    S_stride = S_stride, compress_rate = compress_rate,
                    scale = scale,
                    BLOCK_N = bn, EPP = epp,
                    DEBUG_BOUNDS = dbg, DEBUG_PAGES = dbg_pages,
                )
            # kv tile ladder (smem.py); the score stride stays the caller's, tiles only shrink
            block_n = pick_config(
                q_idx.device, "dsa_indexer_fewq", (H_i, D_i, compress_rate, epp, dbg, num_warps, num_stages, block_n),
                halving_ladder(block_n),
                lambda bn: shared_bytes(_dsa_indexer_fewq_kernel, f_args, **f_consts(bn), num_warps = num_warps, num_stages = num_stages))
            grid = (R, triton.cdiv(max(T, 1), block_n))
            _dsa_indexer_fewq_kernel[grid](*f_args, **f_consts(block_n), num_warps = num_warps, num_stages = num_stages)
        else:
            t_args = (q_idx, weights, k_idx, scores, T, R, q_pos0, bound_max, bt)
            def t_consts(cfg):
                bm, bn = cfg
                return dict(
                    H_i = H_i, D_i = D_i, S_stride = S_stride, compress_rate = compress_rate,
                    scale = scale,
                    BLOCK_M = bm, BLOCK_N = bn, EPP = epp,
                    DEBUG_BOUNDS = dbg, DEBUG_PAGES = dbg_pages,
                )
            ladder = [(block_m, block_n)] + [(bm, bn) for bn in halving_ladder(block_n) for bm in halving_ladder(block_m) if (bm, bn) != (block_m, block_n)]
            block_m, block_n = pick_config(
                q_idx.device, "dsa_indexer", (H_i, D_i, compress_rate, epp, dbg, num_warps, num_stages, ladder[0]),
                ladder,
                lambda cfg: shared_bytes(_dsa_indexer_kernel, t_args, **t_consts(cfg), num_warps = num_warps, num_stages = num_stages))
            grid = (triton.cdiv(R, block_m), triton.cdiv(max(T, 1), block_n))
            _dsa_indexer_kernel[grid](*t_args, **t_consts((block_m, block_n)), num_warps = num_warps, num_stages = num_stages)
    return scores[:, :T]
