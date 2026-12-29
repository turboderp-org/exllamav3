"""
MQA-specialized DSA attention kernels for RDNA. The upstream kernels give every program BLOCK_H heads and the whole
output width, so the fp32 accumulator spans BLOCK_H x D next to a resident q tile, which RDNA3's WMMA replicates
across the two half-waves as its A operand. Both compile at the VGPR ceiling with heavy spilling to scratch on these
parts. Here one program owns HP heads (the MMA M dimension) and one BD-wide column block of the output:

  scores = sum_kc q[HP, kc:kc+KC] . K[BN, kc:kc+KC]^T     the score reduction over D is a RUNTIME loop of KC-wide
                                                           chunks with q re-read per chunk (cache hits): a loop-
                                                           invariant q would be kept resident as the A operand,
                                                           which is exactly what spilled
  acc   += p[HP, BN] . V[BN, BD]                           V = K, only this program's columns

The virtual key row is [c (D_c) | r (D_r)]: ring / chunk rows are contiguous, pool rows are pool_c ++ pool_r.
Scores are recomputed per column block. Packed pools (QC > 0) work in upstream's H32-rotated domain: q and window
tiles are rotated per 32-group on the latent columns, decode partials stay rotated (the combine rotates back), and
the prefill epilogue rotates back itself.

Decode grid contract (dsv4_attn.cpp / dsa_attn): (rows * cdiv(H, BLOCK_H), n_splits), BLOCK_H being the combine's
head block; a program reads its index modulo HB_C as (head group, column block) with NHG * (D_out / BD) == HB_C and
NHG * HP <= HB_C * BLOCK_H. m / l are identical in every column block of a head group; column block 0 writes them.
The prefill kernel takes one program per (query row, head group, column block).

Q_SPLIT + OUT_LATENT (DSA on MLA, e.g. Hy4.1-flash / GLM-5.2) is supported with streamed split-q scoring over
head-major q_c and token-major q_r, optional tail masking (offs_h < H) for non-power-of-two head counts (e.g.
head-split TP ranks), and HP * BD <= 16384 prefill tiling at 8 warps so RDNA stays at zero scratch spill.

Not covered (the callers keep the upstream kernels): non-power-of-two D_out, D_r == 0, non-MLA shapes where the
tiling does not divide H, and Q_SPLIT combined with sliding windows / derotation / HPG > 0.
"""

import os
import triton
import triton.language as tl

from .triton_paged import _rot_h32

DSA_MQA_MLA = os.environ.get("EXL3_DSA_MQA_MLA", "1") != "0"


@triton.jit
def _qc_plane_cols(qw, row_words, mask_n, g0, n_g, pbase,
                   W: tl.constexpr, BITS: tl.constexpr, NG: tl.constexpr):
    """One bit plane of 32-groups [g0, g0 + NG) of packed rows, (BN, NG * 32) int32;
    groups at or past n_g (relative) read as zero."""
    VPW: tl.constexpr = 32 // W
    garr = tl.arange(0, NG * W)
    grp = garr // W
    cols = (g0 + grp) * BITS + pbase + (garr % W)
    w = tl.load(qw + row_words[:, None] + cols[None, :],
                mask = mask_n[:, None] & (grp < n_g)[None, :], other = 0)
    nib = (w[:, :, None] >> (tl.arange(0, VPW) * W)[None, None, :]) & ((1 << W) - 1)
    return tl.reshape(nib, (w.shape[0], NG * 32))


@triton.jit
def _qc_load_cols(qwords, scales, tok, mask_n, g0, G: tl.constexpr,
                  BITS: tl.constexpr, NG: tl.constexpr):
    """(BN, NG * 32) fp16 tile of columns [g0 * 32, (g0 + NG) * 32) of a packed pool with G
    groups per row (rotated domain, same grid as triton_paged._qc_load_v); zero past G."""
    n_g = G - g0
    row_words = tok * (G * BITS)
    raw = tl.zeros((1, 1), tl.int32)
    pbase = 0
    first = True
    if BITS & 8:
        raw = _qc_plane_cols(qwords, row_words, mask_n, g0, n_g, pbase, 8, BITS, NG)
        pbase += 8
        first = False
    if BITS & 4:
        p = _qc_plane_cols(qwords, row_words, mask_n, g0, n_g, pbase, 4, BITS, NG)
        raw = p if first else (raw << 4) | p
        pbase += 4
        first = False
    if BITS & 2:
        p = _qc_plane_cols(qwords, row_words, mask_n, g0, n_g, pbase, 2, BITS, NG)
        raw = p if first else (raw << 2) | p
        pbase += 2
        first = False
    if BITS & 1:
        p = _qc_plane_cols(qwords, row_words, mask_n, g0, n_g, pbase, 1, BITS, NG)
        raw = p if first else (raw << 1) | p
    garr = tl.arange(0, NG)
    sc = tl.load(scales + tok[:, None] * G + (g0 + garr)[None, :],
                 mask = mask_n[:, None] & (garr < n_g)[None, :], other = 0.0)
    mh = (1 << (BITS - 1)) - 0.5
    inv_m = 1.0 / (1 << (BITS - 1))
    sc_f = sc.to(tl.float32) * inv_m
    scx = tl.reshape(tl.broadcast_to(sc_f[:, :, None], (sc.shape[0], NG, 32)), (sc.shape[0], NG * 32))
    return ((raw.to(tl.float32) - mh) * scx).to(tl.float16)


@triton.jit
def _pool_c_tile(pool_c, pool_s, tok, in_range, cols, c0,
                 D_c: tl.constexpr, QC: tl.constexpr, NC: tl.constexpr):
    """(BN, NC) fp16 tile of latent columns strictly within [0, D_c)."""
    if QC > 0:
        return _qc_load_cols(pool_c, pool_s, tok, in_range, c0 // 32, D_c // 32, QC, NC // 32)
    else:
        return tl.load(pool_c + tok[:, None] * D_c + cols[None, :],
                       mask = in_range[:, None], other = 0.0)


@triton.jit
def _pool_r_tile(pool_r, tok, in_range, cols, D_c: tl.constexpr, D_r: tl.constexpr):
    """(BN, NC) fp16 tile of rope columns strictly within [D_c, D_c + D_r)."""
    return tl.load(pool_r + tok[:, None] * D_r + (cols - D_c)[None, :],
                   mask = in_range[:, None], other = 0.0)


@triton.jit
def _pool_tile(pool_c, pool_r, pool_s, tok, in_range, cols, c0,
               D_c: tl.constexpr, D_r: tl.constexpr, QC: tl.constexpr, NC: tl.constexpr):
    """(BN, NC) fp16 tile of virtual pool rows [c | r], columns c0 + [0, NC) (cols = c0 +
    arange(NC)); latent part from the fp16 or packed pool, rope part from pool_r."""
    if c0 + NC <= D_c:
        t = _pool_c_tile(pool_c, pool_s, tok, in_range, cols, c0, D_c, QC, NC)
    elif c0 >= D_c:
        t = _pool_r_tile(pool_r, tok, in_range, cols, D_c, D_r)
    else:
        if QC > 0:
            t = _qc_load_cols(pool_c, pool_s, tok, in_range, c0 // 32, D_c // 32, QC, NC // 32)
        else:
            t = tl.load(pool_c + tok[:, None] * D_c + cols[None, :],
                        mask = in_range[:, None] & (cols < D_c)[None, :], other = 0.0)
        t += tl.load(pool_r + tok[:, None] * D_r + (cols - D_c)[None, :],
                     mask = in_range[:, None] & (cols >= D_c)[None, :], other = 0.0)
    return t


@triton.jit
def _rot_cols(x, h32, cols, D_c: tl.constexpr, ROWS: tl.constexpr, W: tl.constexpr):
    """H32-rotate the latent columns (cols < D_c) of an fp16 tile; rope columns pass."""
    xr = _rot_h32(x, h32, ROWS, W)
    return tl.where((cols < D_c)[None, :], xr, x)


@triton.jit
def _pool_scores(q_rows, pool_c, pool_r, pool_s, h32, tok, in_range, kcols0,
                 D: tl.constexpr, D_c: tl.constexpr, D_r: tl.constexpr,
                 QC: tl.constexpr, HP: tl.constexpr, BN: tl.constexpr,
                 KC: tl.constexpr, KSTAGES: tl.constexpr):
    """Streamed score dot product over [pool_c | pool_r], split at D_c so latent chunks
    never touch pool_r and rope chunks never touch pool_c / QC dequant / H32."""
    scores = tl.zeros((HP, BN), tl.float32)
    if D_c % KC == 0:
        for kc in tl.range(0, D_c, KC, num_stages = KSTAGES):
            kcols = kc + kcols0
            qk = tl.load(q_rows + kcols[None, :])
            if QC > 0:
                qk = _rot_h32(qk, h32, HP, KC)
            k = _pool_c_tile(pool_c, pool_s, tok, in_range, kcols, kc, D_c, QC, KC)
            scores = tl.dot(qk, tl.trans(k), acc = scores)
        for kc in tl.range(D_c, D, KC, num_stages = KSTAGES):
            kcols = kc + kcols0
            qk = tl.load(q_rows + kcols[None, :])
            k = _pool_r_tile(pool_r, tok, in_range, kcols, D_c, D_r)
            scores = tl.dot(qk, tl.trans(k), acc = scores)
    else:
        for kc in tl.range(0, D, KC, num_stages = KSTAGES):
            kcols = kc + kcols0
            qk = tl.load(q_rows + kcols[None, :])
            if QC > 0:
                qk = _rot_cols(qk, h32, kcols, D_c, HP, KC)
            k = _pool_tile(pool_c, pool_r, pool_s, tok, in_range, kcols, kc, D_c, D_r, QC, KC)
            scores = tl.dot(qk, tl.trans(k), acc = scores)
    return scores


@triton.jit
def _pool_scores_split(q_c_rows, q_r_rows, pool_c, pool_r, pool_s, h32, tok, in_range, kcols0, valid_h,
                       D_c: tl.constexpr, D_r: tl.constexpr,
                       QC: tl.constexpr, HP: tl.constexpr, BN: tl.constexpr,
                       KC: tl.constexpr, KSTAGES: tl.constexpr, HAS_HEAD_TAIL: tl.constexpr):
    """Streamed score dot product for Q_SPLIT=1 (head-major q_c, token-major q_r)."""
    scores = tl.zeros((HP, BN), tl.float32)
    for kc in tl.range(0, D_c, KC, num_stages = KSTAGES):
        kcols = kc + kcols0
        if HAS_HEAD_TAIL:
            qk = tl.load(q_c_rows + kcols[None, :], mask = valid_h[:, None], other = 0.0)
        else:
            qk = tl.load(q_c_rows + kcols[None, :])
        if QC > 0:
            qk = _rot_h32(qk, h32, HP, KC)
        k = _pool_c_tile(pool_c, pool_s, tok, in_range, kcols, kc, D_c, QC, KC)
        scores = tl.dot(qk, tl.trans(k), acc = scores)
    if D_r > 0:
        KC_R: tl.constexpr = KC if D_r >= KC else D_r
        rcols0 = tl.arange(0, KC_R)
        for kc in tl.range(0, D_r, KC_R, num_stages = KSTAGES):
            rcols = kc + rcols0
            if HAS_HEAD_TAIL:
                qk = tl.load(q_r_rows + rcols[None, :], mask = valid_h[:, None], other = 0.0)
            else:
                qk = tl.load(q_r_rows + rcols[None, :])
            k = tl.load(pool_r + tok[:, None] * D_r + rcols[None, :],
                        mask = in_range[:, None], other = 0.0)
            scores = tl.dot(qk, tl.trans(k), acc = scores)
    return scores


@triton.jit
def _softmax_step(scores, in_range, m_state, l, acc, v, scale_log2e):
    scores = scores * scale_log2e
    scores = tl.where(in_range[None, :], scores, -float("inf"))
    m_new = tl.maximum(m_state, tl.max(scores, axis = 1))
    m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
    p = tl.exp2(scores - m_exp[:, None])
    alpha = tl.where(m_state == -float("inf"), 0.0, tl.exp2(m_state - m_exp))
    l = l * alpha + tl.sum(p, axis = 1)
    acc *= alpha[:, None]
    acc = tl.dot(p.to(tl.float16), v, acc)
    return m_new, l, acc


@triton.jit(do_not_specialize = [
    "k_len", "win_len", "pool_len", "num_pages_per_row", "q_pos0",
    "win_floor", "ring_beg", "ring_stride",
])
def _dsa_decode_mqa_kernel(
    q, ring, kv_chunk, pool_c, pool_r, block_table, indices, ws_ml, ws_acc,
    k_len, win_len, pool_len, num_pages_per_row, q_pos0, win_floor, ring_beg,
    slot_ids, ring_stride, pool_s, h32,
    H: tl.constexpr,
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_c_pad: tl.constexpr,         # unused (upstream signature)
    D_r: tl.constexpr,
    K_pad: tl.constexpr,
    compress_rate: tl.constexpr,
    scale: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    DENSE_POOL: tl.constexpr,
    BLOCK_H: tl.constexpr,         # combine head block: workspace layout + grid basis
    BLOCK_N: tl.constexpr,
    BLOCK_W: tl.constexpr,
    SEQ: tl.constexpr = 1,
    MULTIROW: tl.constexpr = 0,
    DEBUG_BOUNDS: tl.constexpr = 0,
    DEBUG_PAGES: tl.constexpr = 0,
    Q_SPLIT: tl.constexpr = 0,
    OUT_LATENT: tl.constexpr = 0,
    QC: tl.constexpr = 0,
    HP: tl.constexpr = 32,         # heads per program (MMA M)
    BD: tl.constexpr = 256,        # output columns per program
    KC: tl.constexpr = 64,         # score reduction chunk over D (runtime loop)
    KSTAGES: tl.constexpr = 1,     # software-pipeline depth of the KC loop
):
    D: tl.constexpr = D_c + D_r
    D_out: tl.constexpr = D_c if OUT_LATENT else D
    HB_C: tl.constexpr = (H + BLOCK_H - 1) // BLOCK_H
    NHG: tl.constexpr = (H + HP - 1) // HP
    NDB: tl.constexpr = D_out // BD
    HAS_HEAD_TAIL: tl.constexpr = H % HP != 0
    tl.static_assert(NHG * NDB == HB_C)
    tl.static_assert(NHG * HP <= HB_C * BLOCK_H)
    tl.static_assert(not Q_SPLIT or not HAS_WINDOW)
    if HAS_HEAD_TAIL:
        tl.static_assert(Q_SPLIT != 0)
        tl.static_assert(OUT_LATENT != 0)

    pid = tl.program_id(0)
    split = tl.program_id(1)
    n_splits = tl.num_programs(1)
    row = pid // HB_C
    sub = pid % HB_C
    hgrp = sub // NDB
    dblk = sub % NDB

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

    offs_h = hgrp * HP + tl.arange(0, HP)
    valid_h = offs_h < H
    c0 = dblk * BD
    vcols = c0 + tl.arange(0, BD)

    # This row's virtual key range [window ++ pool] for this split (aligned to BLOCK_N)
    if DENSE_POOL:
        n_pool = tl.minimum((q_pos0 + loc + 1) // compress_rate, pool_len)
    else:
        n_pool = k_len
    n_win = win_len if HAS_WINDOW else 0
    n_tot = n_win + n_pool
    chunk = tl.cdiv(tl.cdiv(n_tot, n_splits), BLOCK_N) * BLOCK_N
    j0 = split * chunk
    j1 = tl.minimum(j0 + chunk, n_tot)

    if j0 >= j1:
        if dblk == 0:
            pidc = row * HB_C + offs_h // BLOCK_H
            base = (pidc * n_splits + split) * BLOCK_H + offs_h % BLOCK_H
            tl.store(ws_ml + base * 2, tl.full((HP,), -float("inf"), tl.float32))
            tl.store(ws_ml + base * 2 + 1, tl.zeros((HP,), tl.float32))
        return

    if Q_SPLIT:
        q_c_rows = q + (offs_h * ring_stride + row)[:, None] * D_c
        q_r_rows = ring + (row * H + offs_h)[:, None] * D_r
        q_rows = q_c_rows
    else:
        q_rows = q + (row * H + offs_h)[:, None] * D
        q_c_rows = q_rows
        q_r_rows = q_rows
    kcols0 = tl.arange(0, KC)
    LOG2E: tl.constexpr = 1.4426950408889634
    scale_log2e = scale * LOG2E

    m_state = tl.full((HP,), -float("inf"), tl.float32)
    l = tl.zeros((HP,), tl.float32)
    acc = tl.zeros((HP, BD), tl.float32)

    if HAS_WINDOW:
        q_abs = q_pos0 + loc
        w1 = tl.minimum(j1, n_win)
        if j0 < w1:
            hi_excl = q_abs - j0 + 1
            lo_abs = tl.maximum(q_abs - w1 + 1, win_floor)

            # 1a. This step's kv_chunk rows (unrotated; rotated once after Phase 1 if QC > 0)
            c_lo = cbase + (tl.maximum(lo_abs, q_pos0) - q_pos0)
            c_hi = cbase + (hi_excl - q_pos0)
            for n0 in tl.range(c_lo, c_hi, BLOCK_W, num_stages = 1):
                offs_w = n0 + tl.arange(0, BLOCK_W)
                in_range = offs_w < c_hi
                rows_w = offs_w.to(tl.int64)
                scores = tl.zeros((HP, BLOCK_W), tl.float32)
                for kc in tl.range(0, D, KC, num_stages = KSTAGES):
                    kcols = kc + kcols0
                    qk = tl.load(q_rows + kcols[None, :])
                    k = tl.load(kv_chunk + rows_w[:, None] * D + kcols[None, :],
                                mask = in_range[:, None], other = 0.0)
                    scores = tl.dot(qk, tl.trans(k), acc = scores)
                v = tl.load(kv_chunk + rows_w[:, None] * D + vcols[None, :],
                            mask = in_range[:, None], other = 0.0)
                m_state, l, acc = _softmax_step(scores, in_range, m_state, l, acc, v, scale_log2e)

            # 1b. Ring history rows
            r_lo = lo_abs - ring_beg
            r_hi = tl.minimum(hi_excl, q_pos0) - ring_beg
            for n0 in tl.range(r_lo, r_hi, BLOCK_W, num_stages = 1):
                offs_w = n0 + tl.arange(0, BLOCK_W)
                in_range = offs_w < r_hi
                rows_w = offs_w.to(tl.int64)
                scores = tl.zeros((HP, BLOCK_W), tl.float32)
                for kc in tl.range(0, D, KC, num_stages = KSTAGES):
                    kcols = kc + kcols0
                    qk = tl.load(q_rows + kcols[None, :])
                    k = tl.load(ring + rows_w[:, None] * D + kcols[None, :],
                                mask = in_range[:, None], other = 0.0)
                    scores = tl.dot(qk, tl.trans(k), acc = scores)
                v = tl.load(ring + rows_w[:, None] * D + vcols[None, :],
                            mask = in_range[:, None], other = 0.0)
                m_state, l, acc = _softmax_step(scores, in_range, m_state, l, acc, v, scale_log2e)

            if QC > 0:
                if c0 < D_c:
                    inv_l = tl.where(l > 0.0, 1.0 / l, 0.0)
                    acc_r = _rot_h32((acc * inv_l[:, None]).to(tl.float16), h32, HP, BD).to(tl.float32) * l[:, None]
                    if c0 + BD > D_c:
                        acc = tl.where((vcols < D_c)[None, :], acc_r, acc)
                    else:
                        acc = acc_r

    p0 = tl.maximum(j0 - n_win, 0)
    p1 = j1 - n_win
    for n0 in tl.range(p0, p1, BLOCK_N, num_stages = 1):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        if DENSE_POOL:
            in_range = offs_n < p1
            idx_s = tl.where(in_range, offs_n, 0)
            has_any = True
        else:
            idx = tl.load(indices + row * K_pad + offs_n, mask = offs_n < p1, other = -1)
            in_range = idx >= 0
            idx_s = tl.where(in_range, idx, 0)
            has_any = tl.max(idx, axis = 0) >= 0
        if has_any:
            if DENSE_POOL and (page_size % BLOCK_N == 0):
                if (n0 % page_size) + BLOCK_N <= page_size:
                    phys_s = tl.load(block_table + bt_row * num_pages_per_row + n0 // page_size)
                    if DEBUG_BOUNDS:
                        tl.device_assert(tl.where(in_range, idx_s < pool_len, True), "dsa_mqa: entry idx >= pool_len")
                        tl.device_assert((phys_s >= 0) & (phys_s < DEBUG_PAGES), "dsa_mqa: pool page OOB")
                    tok = phys_s.to(tl.int64) * page_size + (n0 % page_size) + tl.arange(0, BLOCK_N)
                else:
                    phys_v = tl.load(block_table + bt_row * num_pages_per_row + idx_s // page_size,
                                     mask = in_range, other = 0)
                    if DEBUG_BOUNDS:
                        tl.device_assert(tl.where(in_range, idx_s < pool_len, True), "dsa_mqa: entry idx >= pool_len")
                        tl.device_assert(tl.where(in_range, (phys_v >= 0) & (phys_v < DEBUG_PAGES), True), "dsa_mqa: pool page OOB")
                    tok = phys_v.to(tl.int64) * page_size + idx_s % page_size
            else:
                phys = tl.load(block_table + bt_row * num_pages_per_row + idx_s // page_size,
                               mask = in_range, other = 0)
                if DEBUG_BOUNDS:
                    tl.device_assert(tl.where(in_range, idx_s < pool_len, True), "dsa_mqa: entry idx >= pool_len")
                    tl.device_assert(tl.where(in_range, (phys >= 0) & (phys < DEBUG_PAGES), True), "dsa_mqa: pool page OOB")
                tok = phys.to(tl.int64) * page_size + idx_s % page_size
            if Q_SPLIT:
                scores = _pool_scores_split(q_c_rows, q_r_rows, pool_c, pool_r, pool_s, h32, tok, in_range, kcols0, valid_h,
                                            D_c, D_r, QC, HP, BLOCK_N, KC, KSTAGES, HAS_HEAD_TAIL)
            else:
                scores = _pool_scores(q_rows, pool_c, pool_r, pool_s, h32, tok, in_range, kcols0,
                                      D, D_c, D_r, QC, HP, BLOCK_N, KC, KSTAGES)
            if OUT_LATENT:
                v = _pool_c_tile(pool_c, pool_s, tok, in_range, vcols, c0, D_c, QC, BD)
            else:
                v = _pool_tile(pool_c, pool_r, pool_s, tok, in_range, vcols, c0, D_c, D_r, QC, BD)
            m_state, l, acc = _softmax_step(scores, in_range, m_state, l, acc, v, scale_log2e)

    # Partials in the combine's layout: ((row * HB_C + h // BLOCK_H) * S + split) * BLOCK_H
    # + h % BLOCK_H
    pidc = row * HB_C + offs_h // BLOCK_H
    base = (pidc * n_splits + split) * BLOCK_H + offs_h % BLOCK_H
    if dblk == 0:
        tl.store(ws_ml + base * 2, m_state)
        tl.store(ws_ml + base * 2 + 1, l)
    tl.store(ws_acc + base[:, None] * D_out + vcols[None, :], acc)




@triton.jit(do_not_specialize = [
    "k_len", "win_len", "pool_len", "num_pages_per_row", "q_pos0", "R",
    "win_floor", "ring_beg",
])
def _dsa_prefill_mqa_kernel(
    q, ring, kv_chunk, pool_c, pool_r, block_table, indices, sinks, derot_inv_freq, out,
    k_len, win_len, pool_len, num_pages_per_row, q_pos0, R, win_floor, ring_beg,
    pool_s, h32,
    H: tl.constexpr,
    page_size: tl.constexpr,
    D_c: tl.constexpr,
    D_c_pad: tl.constexpr,         # unused (upstream signature)
    D_r: tl.constexpr,
    K_pad: tl.constexpr,
    compress_rate: tl.constexpr,
    scale: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    DENSE_POOL: tl.constexpr,
    DEROTATE: tl.constexpr,
    HPG: tl.constexpr,
    BLOCK_H: tl.constexpr,         # unused (upstream signature)
    BLOCK_N: tl.constexpr,
    BLOCK_W: tl.constexpr,
    DEBUG_BOUNDS: tl.constexpr = 0,
    DEBUG_PAGES: tl.constexpr = 0,
    NC_BLOCK: tl.constexpr = 0,
    NC_CHUNK: tl.constexpr = 0,
    NC_HIST: tl.constexpr = 0,
    Q_SPLIT: tl.constexpr = 0,
    OUT_LATENT: tl.constexpr = 0,
    QC: tl.constexpr = 0,
    HP: tl.constexpr = 32,         # heads per program (MMA M)
    BD: tl.constexpr = 256,        # output columns per program
    KC: tl.constexpr = 64,         # score reduction chunk over D (runtime loop)
    KSTAGES: tl.constexpr = 1,
):
    D: tl.constexpr = D_c + D_r
    D_out: tl.constexpr = D_c if OUT_LATENT else D
    NHG: tl.constexpr = (H + HP - 1) // HP
    NDB: tl.constexpr = D_out // BD
    HAS_HEAD_TAIL: tl.constexpr = H % HP != 0
    tl.static_assert(not Q_SPLIT or (not HAS_WINDOW and not DEROTATE and HPG == 0))
    if HAS_HEAD_TAIL:
        tl.static_assert(Q_SPLIT != 0)
        tl.static_assert(OUT_LATENT != 0)

    pid = tl.program_id(0)
    row = pid // (NHG * NDB)
    sub = pid % (NHG * NDB)
    hgrp = sub // NDB
    dblk = sub % NDB

    offs_h = hgrp * HP + tl.arange(0, HP)
    valid_h = offs_h < H
    c0 = dblk * BD
    vcols = c0 + tl.arange(0, BD)
    if Q_SPLIT:
        q_c_rows = q + (offs_h * R + row)[:, None] * D_c
        q_r_rows = ring + (row * H + offs_h)[:, None] * D_r
        q_rows = q_c_rows
    else:
        q_rows = q + (row * H + offs_h)[:, None] * D
        q_c_rows = q_rows
        q_r_rows = q_rows
    kcols0 = tl.arange(0, KC)

    LOG2E: tl.constexpr = 1.4426950408889634
    scale_log2e = scale * LOG2E
    if HAS_SINKS:
        if HAS_HEAD_TAIL:
            m_state = tl.load(sinks + offs_h, mask = valid_h, other = -float("inf")) * LOG2E
        else:
            m_state = tl.load(sinks + offs_h) * LOG2E
        l = tl.full((HP,), 1.0, tl.float32)
    else:
        m_state = tl.full((HP,), -float("inf"), tl.float32)
        l = tl.zeros((HP,), tl.float32)
    acc = tl.zeros((HP, BD), tl.float32)

    # Phase 1: sliding-window rows, split into contiguous kv_chunk and ring loops
    # (unrotated when QC > 0; acc is rotated once before Phase 2)
    if HAS_WINDOW:
        q_abs = q_pos0 + row
        if NC_BLOCK or NC_CHUNK:
            top = q_pos0 + R - 1
        else:
            top = q_abs
        win_lo = tl.maximum(win_floor, top - win_len + 1)

        # 1a. This chunk's rows
        c_lo = tl.maximum(win_lo, q_pos0) - q_pos0
        c_hi = top - q_pos0 + 1
        for n0 in tl.range(c_lo, c_hi, BLOCK_W, num_stages = 1):
            offs_w = n0 + tl.arange(0, BLOCK_W)
            in_range = offs_w < c_hi
            rows_w = offs_w.to(tl.int64)
            scores = tl.zeros((HP, BLOCK_W), tl.float32)
            for kc in tl.range(0, D, KC, num_stages = KSTAGES):
                kcols = kc + kcols0
                qk = tl.load(q_rows + kcols[None, :])
                k = tl.load(kv_chunk + rows_w[:, None] * D + kcols[None, :],
                            mask = in_range[:, None], other = 0.0)
                scores = tl.dot(qk, tl.trans(k), acc = scores)
            v = tl.load(kv_chunk + rows_w[:, None] * D + vcols[None, :],
                        mask = in_range[:, None], other = 0.0)
            m_state, l, acc = _softmax_step(scores, in_range, m_state, l, acc, v, scale_log2e)

        # 1b. Ring history rows (linearly addressed at abs_pos - ring_beg, including NC_BLOCK)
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
            rows_w = offs_w.to(tl.int64)
            scores = tl.zeros((HP, BLOCK_W), tl.float32)
            for kc in tl.range(0, D, KC, num_stages = KSTAGES):
                kcols = kc + kcols0
                qk = tl.load(q_rows + kcols[None, :])
                k = tl.load(ring + rows_w[:, None] * D + kcols[None, :],
                            mask = in_range[:, None], other = 0.0)
                scores = tl.dot(qk, tl.trans(k), acc = scores)
            v = tl.load(ring + rows_w[:, None] * D + vcols[None, :],
                        mask = in_range[:, None], other = 0.0)
            m_state, l, acc = _softmax_step(scores, in_range, m_state, l, acc, v, scale_log2e)

        if QC > 0:
            if c0 < D_c:
                inv_l = tl.where(l > 0.0, 1.0 / l, 0.0)
                acc_r = _rot_h32((acc * inv_l[:, None]).to(tl.float16), h32, HP, BD).to(tl.float32) * l[:, None]
                if c0 + BD > D_c:
                    acc = tl.where((vcols < D_c)[None, :], acc_r, acc)
                else:
                    acc = acc_r

    # Phase 2: pool entries -- gathered by index list, or dense with causal bound
    if DENSE_POOL:
        n_end = tl.minimum((q_pos0 + row + 1) // compress_rate, pool_len)
    else:
        n_end = k_len
    for n0 in tl.range(0, n_end, BLOCK_N, num_stages = 1):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        if DENSE_POOL:
            in_range = offs_n < n_end
            idx_s = tl.where(in_range, offs_n, 0)
            has_any = True
        else:
            idx = tl.load(indices + row * K_pad + offs_n, mask = offs_n < n_end, other = -1)
            in_range = idx >= 0
            idx_s = tl.where(in_range, idx, 0)
            has_any = tl.max(idx, axis = 0) >= 0
        if has_any:
            if DENSE_POOL and (page_size % BLOCK_N == 0):
                phys = tl.load(block_table + row * num_pages_per_row + n0 // page_size)
                if DEBUG_BOUNDS:
                    tl.device_assert(tl.where(in_range, idx_s < pool_len, True), "dsa_prefill: entry idx >= pool_len")
                    tl.device_assert((phys >= 0) & (phys < DEBUG_PAGES), "dsa_prefill: pool page OOB")
                tok = phys.to(tl.int64) * page_size + (n0 % page_size) + tl.arange(0, BLOCK_N)
            else:
                phys = tl.load(block_table + row * num_pages_per_row + idx_s // page_size,
                               mask = in_range, other = 0)
                if DEBUG_BOUNDS:
                    tl.device_assert(tl.where(in_range, idx_s < pool_len, True), "dsa_prefill: entry idx >= pool_len")
                    tl.device_assert(tl.where(in_range, (phys >= 0) & (phys < DEBUG_PAGES), True), "dsa_prefill: pool page OOB")
                tok = phys.to(tl.int64) * page_size + idx_s % page_size
            if Q_SPLIT:
                scores = _pool_scores_split(q_c_rows, q_r_rows, pool_c, pool_r, pool_s, h32, tok, in_range, kcols0, valid_h,
                                            D_c, D_r, QC, HP, BLOCK_N, KC, KSTAGES, HAS_HEAD_TAIL)
            else:
                scores = _pool_scores(q_rows, pool_c, pool_r, pool_s, h32, tok, in_range, kcols0,
                                      D, D_c, D_r, QC, HP, BLOCK_N, KC, KSTAGES)
            if OUT_LATENT:
                v = _pool_c_tile(pool_c, pool_s, tok, in_range, vcols, c0, D_c, QC, BD)
            else:
                v = _pool_tile(pool_c, pool_r, pool_s, tok, in_range, vcols, c0, D_c, D_r, QC, BD)
            m_state, l, acc = _softmax_step(scores, in_range, m_state, l, acc, v, scale_log2e)

    # Epilogue: normalize, rotate packed-pool columns back, de-rotate the rope pairs, store
    denom = tl.where(l == 0.0, 1.0, l)
    o = acc / denom[:, None]
    if QC > 0:
        if c0 < D_c:
            o_rot = _rot_h32(o.to(tl.float16), h32, HP, BD).to(tl.float32)
            if c0 + BD > D_c:
                o = tl.where((vcols < D_c)[None, :], o_rot, o)
            else:
                o = o_rot
    if DEROTATE:
        if c0 + BD > D_c:
            pc = c0 + 2 * tl.arange(0, BD // 2)
            is_r = pc >= D_c
            fi = tl.where(is_r, (pc - D_c) // 2, 0)
            theta = tl.load(derot_inv_freq + fi, mask = is_r, other = 0.0) * (q_pos0 + row)
            cos = tl.cos(theta)[None, :]
            sin = tl.sin(theta)[None, :]
            o_e, o_o = tl.split(tl.reshape(o, (HP, BD // 2, 2)))
            o = tl.interleave(o_e * cos - o_o * sin, o_o * cos + o_e * sin)

    if OUT_LATENT:
        if HAS_HEAD_TAIL:
            tl.store(out + (offs_h * R + row)[:, None] * D_c + vcols[None, :], o.to(tl.float16), mask = valid_h[:, None])
        else:
            tl.store(out + (offs_h * R + row)[:, None] * D_c + vcols[None, :], o.to(tl.float16))
    else:
        if HPG > 0:
            base_h = (offs_h // HPG) * (R * HPG * D) + row * (HPG * D) + (offs_h % HPG) * D
        else:
            base_h = (row * H + offs_h) * D
        tl.store(out + base_h[:, None] + vcols[None, :], o.to(tl.float16))


# Production tilings (see the kernels): the decode split kernel and the one-shot prefill kernel
DECODE_BLOCK_H = 16     # the combine's head block: workspace layout and grid basis
DECODE_HP = 32
DECODE_BLOCK_N = 32
DECODE_BLOCK_W = 32
DECODE_KC = 64
DECODE_KSTAGES = 1
DECODE_WARPS = 4
DECODE_SPLITS = 8       # graphed decode (bc_dsa)

PREFILL_HP = 64
PREFILL_BD = 512
PREFILL_KC = 32
PREFILL_BLOCK_N = 64
PREFILL_BLOCK_W = 64
PREFILL_WARPS = 16
PREFILL_WARPS_MLA = 8       # MLA (HP * BD == 16384): 8 warps avoids scratch spill
PREFILL_WARPS_MLA_16 = 4    # MLA (HP == 16, HP * BD <= 8192): 4 warps doubles CU occupancy
PREFILL_KSTAGES = 1


def prefill_warps(q_split: bool, t) -> int:
    if not q_split:
        return PREFILL_WARPS
    return PREFILL_WARPS_MLA_16 if t[0] <= 16 else PREFILL_WARPS_MLA


def _decode_tiling(H, D, block_h, hp, allow_tail = False):
    """(HP, BD) for a combine head block, or None when the decode kernel cannot tile the shape"""
    if D & (D - 1) or hp & (hp - 1) or hp < 16:
        return None
    if not allow_tail:
        if H % block_h or hp > H or H % hp:
            return None
        hb_c = H // block_h
        nhg = H // hp
    else:
        hb_c = (H + block_h - 1) // block_h
        nhg = (H + hp - 1) // hp
        if nhg * hp > hb_c * block_h:
            return None
    if hb_c % nhg:
        return None
    ndb = hb_c // nhg
    if D % ndb or (D // ndb) % 32 or D // ndb < 16:
        return None
    return hp, D // ndb


def decode_eligible(consts: dict):
    """(HP, BD) when a _dsa_attn_split_kernel constexpr set (with its BLOCK_H) can run on the MQA decode kernel"""
    q_split = bool(consts.get("Q_SPLIT", 0))
    out_latent = bool(consts.get("OUT_LATENT", 0))
    if q_split or out_latent:
        if not DSA_MQA_MLA or not (q_split and out_latent) or consts.get("HAS_WINDOW", False):
            return None
    H, D_c, D_r = consts["H"], consts["D_c"], consts["D_r"]
    D_out = D_c if out_latent else (D_c + D_r)
    if D_r <= 0 or (consts.get("QC", 0) and D_c % 32):
        return None
    if q_split and (D_c % DECODE_KC or (D_r & (D_r - 1)) or D_r < 16):
        return None
    allow_tail = q_split and out_latent
    if allow_tail:
        hp_max = min(DECODE_HP, max(16, triton.next_power_of_2(H)))
        candidates = (hp_max, 16) if hp_max != 16 else (16,)
    else:
        candidates = (min(DECODE_HP, H), 16)
    for hp in candidates:
        if allow_tail or hp <= H:
            t = _decode_tiling(H, D_out, consts["BLOCK_H"], hp, allow_tail = allow_tail)
            if t is not None:
                return t
    return None


def decode_consts(consts: dict, t) -> dict:
    """The decode kernel's constexprs for an upstream split-kernel constexpr set and its tiling"""
    c = dict(consts)
    c.update(HP = t[0], BD = t[1], KC = DECODE_KC, KSTAGES = DECODE_KSTAGES,
             BLOCK_N = DECODE_BLOCK_N, BLOCK_W = DECODE_BLOCK_W)
    return c


def prefill_eligible(consts: dict):
    """(HP, BD) when a _dsa_attn_kernel constexpr set can run on the MQA prefill kernel"""
    q_split = bool(consts.get("Q_SPLIT", 0))
    out_latent = bool(consts.get("OUT_LATENT", 0))
    if q_split or out_latent:
        if (not DSA_MQA_MLA or not (q_split and out_latent) or consts.get("HAS_WINDOW", False)
                or consts.get("DEROTATE", False) or consts.get("HPG", 0)):
            return None
    H, D_c, D_r = consts["H"], consts["D_c"], consts["D_r"]
    D_out = D_c if out_latent else (D_c + D_r)
    if D_r <= 0 or D_out & (D_out - 1) or (consts.get("QC", 0) and D_c % 32):
        return None
    if q_split and (D_c % PREFILL_KC or (D_r & (D_r - 1)) or D_r < 16):
        return None
    allow_tail = q_split and out_latent
    hp = min(PREFILL_HP, max(16, triton.next_power_of_2(H))) if allow_tail else min(PREFILL_HP, H)
    if hp & (hp - 1):
        return None
    # Keep HP * BD <= 16384 for MLA (Q_SPLIT/OUT_LATENT) so RDNA4 stays at 0 scratch spill
    # (H=64 -> HP=64, BD=256; H=32/22/20 -> HP=32, BD=512; H=16/12/8 -> HP=16, BD=512)
    bd_cap = max(128, 16384 // hp) if q_split else PREFILL_BD
    bd = min(PREFILL_BD, bd_cap, D_out)
    if (not allow_tail and H % hp) or hp < 16 or D_out % bd or bd % 32 or (not q_split and (D_c + D_r) % PREFILL_KC):
        return None
    return hp, bd


def prefill_consts(consts: dict, t) -> dict:
    c = dict(consts)
    c.update(HP = t[0], BD = t[1], KC = PREFILL_KC, KSTAGES = PREFILL_KSTAGES,
             BLOCK_N = PREFILL_BLOCK_N, BLOCK_W = PREFILL_BLOCK_W)
    return c
