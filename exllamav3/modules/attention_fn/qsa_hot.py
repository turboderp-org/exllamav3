"""
VRAM block cache stages of an offloaded QSA layer (cache/qsa.py: QSAHotCache) for the graph-captured decode path
(BC_Attention). The layer's K/V planes live in mapped pinned host memory; each step the attention kernels read the
blocks they need from a small pool of num_slots VRAM blocks instead, through a block-granular table vbt (one row per
job, one entry per logical block of compress_ratio tokens), with the stock paged kernels compiled for page_size = block.

Per step, after the cache append (and, in the sparse regime, after the selection), three launches rebuild vbt over
the step's entries E = (job b, logical block j):

  dense regime:  j in [0, cdiv(seqlen_b + q_len, block)) for every job
  sparse regime: every valid pool_idx[r, :] entry (job r // q_len), plus each job's write range
                 [seqlen_b // block, (seqlen_b + q_len - 1) // block], which holds every row's tail block and the
                 blocks this step's tokens complete (selected or not, they must not stay stale)

A block is fresh when it overlaps [seqlen_b, seqlen_b + q_len): this step wrote its host rows, so any slot holding it
is stale and it is always refetched. pb = block_table[b, j // BPP] * BPP + j % BPP is the physical block.

  claim  (grid over E): a non-fresh resident block (s = slot_of[pb] >= 0, owner[s] == pb) is a hit, its slot stamped
         with the step's epoch (never evicted this step). Every other entry claims pb (atomic exchange of claim[pb]
         with the epoch); the first claimant per block appends it to the miss list
  fill   (one program per possible miss): takes the next ring slot whose stamp is not the epoch (exchange to the
         epoch), drops the evicted block's residency (CAS, since a fresh block's own fill may be repointing it
         concurrently), copies the block's host rows of every plane into the slot, then points slot_of at it
  map    (grid over E): vbt[b, j] = slot_of[pb]; one program advances the epoch and resets the miss count

Capacity: a step stamps at most one slot per distinct entry (hits plus fills). The ring cursor hands out each slot
once per revolution, so while hits + fills <= num_slots the first revolution already offers every fill a free slot
(the 2 * num_slots probe bound per program is never reached; state[5] counts fills that found none). BCAttn serves
only shapes with 2 * |E| <= num_slots, which leaves half the pool to carry blocks over from earlier steps.

state: [epoch (from 1), ring cursor, step miss count, cumulative misses, cumulative lookups, fill failures, -, -]
"""

import torch

import triton
import triton.language as tl

# Entries per claim / map program
HOT_BLOCK = 256


@triton.jit
def _hot_entries(
    block_table,
    cache_seqlens,
    pool_idx,
    num_pages_per_seq,
    SPARSE: tl.constexpr,
    SEQ: tl.constexpr,       # query rows per job (q_len)
    R: tl.constexpr,         # query rows (sparse: pool_idx rows; write-range programs follow them)
    KP: tl.constexpr,        # pool_idx row width
    BLOCK: tl.constexpr,
    BLK: tl.constexpr,       # tokens per block (compress ratio)
    BPP: tl.constexpr,       # blocks per page
):
    """This program's entries: job, logical block (0 where invalid), validity, freshness, physical block"""
    p0 = tl.program_id(0)
    lanes = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if SPARSE:
        if p0 < R:
            b = p0 // SEQ
            j = tl.load(pool_idx + p0 * KP + lanes, mask = lanes < KP, other = -1)
            valid = j >= 0
        else:
            b = p0 - R
            sw = tl.load(cache_seqlens + b)
            # A write range spans at most q_len // BLK + 2 blocks, fewer than BLOCK
            j = sw // BLK + lanes
            valid = j <= (sw + SEQ - 1) // BLK
    else:
        b = p0
        sd = tl.load(cache_seqlens + b)
        j = lanes
        valid = j < (sd + SEQ + BLK - 1) // BLK
    s = tl.load(cache_seqlens + b)
    fresh = valid & (j >= s // BLK) & (j <= (s + SEQ - 1) // BLK)
    jc = tl.where(valid, j, 0)
    page = tl.load(block_table + b * num_pages_per_seq + jc // BPP, mask = valid, other = 0)
    pb = page * BPP + jc % BPP
    return b, jc, valid, fresh, pb


@triton.jit
def _qsa_hot_claim_kernel(
    block_table,
    cache_seqlens,
    pool_idx,            # (R, KP) i32 selected blocks, -1 padded (sparse regime; unused dense)
    slot_of,
    owner,
    stamp,
    claim,
    state,
    misses,
    num_pages_per_seq,   # runtime: live block-table width
    SPARSE: tl.constexpr,
    SEQ: tl.constexpr,
    R: tl.constexpr,
    KP: tl.constexpr,
    BLOCK: tl.constexpr,
    BLK: tl.constexpr,
    BPP: tl.constexpr,
):
    b, j, valid, fresh, pb = _hot_entries(
        block_table, cache_seqlens, pool_idx, num_pages_per_seq, SPARSE, SEQ, R, KP, BLOCK, BLK, BPP
    )
    epoch = tl.load(state)
    s = tl.load(slot_of + pb, mask = valid & ~fresh, other = -1)
    own = tl.load(owner + tl.maximum(s, 0), mask = s >= 0, other = -1)
    hit = (s >= 0) & (own == pb)
    epochs = tl.zeros_like(pb) + epoch
    tl.store(stamp + tl.maximum(s, 0), epochs, mask = hit)
    need = valid & ~hit
    old = tl.atomic_xchg(claim + pb, epochs, mask = need)
    new = (need & (old != epoch)).to(tl.int32)
    n_new = tl.sum(new, axis = 0)
    if n_new > 0:
        base = tl.atomic_add(state + 2, n_new)
        tl.store(misses + base + tl.cumsum(new, axis = 0) - 1, pb, mask = new != 0)
        tl.atomic_add(state + 3, n_new)
    tl.atomic_add(state + 4, tl.sum(valid.to(tl.int32), axis = 0))


@triton.jit
def _hot_load(src, pb, W: tl.constexpr, P: tl.constexpr):
    """One block (W int32 words) of a plane, from host block pb"""
    offs = tl.arange(0, P)
    if W == 0:
        v = tl.zeros((P,), tl.int32)
    elif P == W:
        v = tl.load(src + pb.to(tl.int64) * W + offs)
    else:
        v = tl.load(src + pb.to(tl.int64) * W + offs, mask = offs < W)
    return v


@triton.jit
def _hot_store(dst, c, v, W: tl.constexpr, P: tl.constexpr):
    """Store one block (W int32 words) into hot slot c"""
    offs = tl.arange(0, P)
    if W > 0:
        if P == W:
            tl.store(dst + c.to(tl.int64) * W + offs, v)
        else:
            tl.store(dst + c.to(tl.int64) * W + offs, v, mask = offs < W)


@triton.jit
def _qsa_hot_fill_kernel(
    src0, dst0, src1, dst1, src2, dst2, src3, dst3,   # host / hot planes as int32 words (absent: any pointer)
    slot_of,
    owner,
    stamp,
    state,
    misses,
    S: tl.constexpr,     # slots
    W0: tl.constexpr, W1: tl.constexpr, W2: tl.constexpr, W3: tl.constexpr,   # words per block, 0 = no plane
    P0: tl.constexpr, P1: tl.constexpr, P2: tl.constexpr, P3: tl.constexpr,   # next_power_of_2(W)
):
    i = tl.program_id(0)
    n = tl.load(state + 2)
    if i < n:
        epoch = tl.load(state)
        pb = tl.load(misses + i)
        # Issue host PCIe reads first so their latency overlaps the victim search
        v0 = _hot_load(src0, pb, W0, P0)
        v1 = _hot_load(src1, pb, W1, P1)
        v2 = _hot_load(src2, pb, W2, P2)
        v3 = _hot_load(src3, pb, W3, P3)
        c = tl.zeros_like(pb) - 1
        probes = tl.zeros_like(pb)
        while (c < 0) & (probes < 2 * S):
            cand = tl.atomic_add(state + 1, 1) % S
            taken = tl.atomic_xchg(stamp + cand, epoch)
            c = tl.where(taken != epoch, cand, c)
            probes += 1
        if c >= 0:
            q = tl.load(owner + c)
            if q >= 0:
                tl.atomic_cas(slot_of + q, c, tl.zeros_like(c) - 1)
            tl.store(owner + c, pb)
            _hot_store(dst0, c, v0, W0, P0)
            _hot_store(dst1, c, v1, W1, P1)
            _hot_store(dst2, c, v2, W2, P2)
            _hot_store(dst3, c, v3, W3, P3)
            tl.atomic_xchg(slot_of + pb, c)
        else:
            tl.atomic_add(state + 5, 1)


@triton.jit
def _qsa_hot_map_kernel(
    block_table,
    cache_seqlens,
    pool_idx,
    slot_of,
    state,
    vbt,                 # (rows, VBT_STRIDE) i32 block -> slot table the attention kernels read
    num_pages_per_seq,
    SPARSE: tl.constexpr,
    SEQ: tl.constexpr,
    R: tl.constexpr,
    KP: tl.constexpr,
    BLOCK: tl.constexpr,
    BLK: tl.constexpr,
    BPP: tl.constexpr,
    VBT_STRIDE: tl.constexpr,
    S: tl.constexpr,
):
    b, j, valid, fresh, pb = _hot_entries(
        block_table, cache_seqlens, pool_idx, num_pages_per_seq, SPARSE, SEQ, R, KP, BLOCK, BLK, BPP
    )
    s = tl.load(slot_of + pb, mask = valid, other = -1)
    tl.store(vbt + b.to(tl.int64) * VBT_STRIDE + j, s, mask = valid)
    if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
        e = tl.load(state)
        tl.store(state, e + 1)
        tl.store(state + 2, 0)
        cur = tl.load(state + 1)
        tl.store(state + 1, cur % S)


# ---- Launch configuration (shared by BCAttn and the eager test launcher) -----------------------------------------

def plane_words(hot) -> list[int]:
    """int32 words per block of each plane (host and hot alike)"""
    words = []
    for p in hot.hot:
        nbytes = p[0].numel() * p.element_size()
        assert nbytes % 4 == 0, "QSA hot cache: plane blocks must be whole int32 words"
        words.append(nbytes // 4)
    assert 1 <= len(words) <= 4
    return words


def dense_entries(threshold: int, q_len: int, block: int) -> int:
    """Entries per job of a dense-regime step, bounded through the regime's context limit"""
    return -(-(threshold + q_len) // block) + 1


def step_entries(bsz: int, q_len: int, sparse: bool, threshold: int, kp_pool: int, block: int) -> int:
    """Upper bound on the entries, hence the distinct blocks (misses), of one step"""
    if sparse:
        return bsz * (q_len * kp_pool + q_len // block + 2)
    return bsz * dense_entries(threshold, q_len, block)


def entry_grid(bsz: int, q_len: int, sparse: bool, threshold: int, kp_pool: int, block: int) -> tuple[int, int]:
    """Claim / map grid"""
    if sparse:
        return bsz * q_len + bsz, triton.cdiv(kp_pool, HOT_BLOCK)
    return bsz, triton.cdiv(dense_entries(threshold, q_len, block), HOT_BLOCK)


def entry_consts(hot, bsz: int, q_len: int, sparse: bool, kp_pool: int) -> dict:
    return dict(
        SPARSE = bool(sparse), SEQ = q_len, R = bsz * q_len if sparse else 0, KP = kp_pool if sparse else 0,
        BLOCK = HOT_BLOCK, BLK = hot.block, BPP = hot.blocks_per_page,
    )


def fill_consts(hot) -> dict:
    w = plane_words(hot) + [0] * (4 - len(hot.hot))
    return dict(
        S = hot.num_slots,
        W0 = w[0], W1 = w[1], W2 = w[2], W3 = w[3],
        P0 = triton.next_power_of_2(max(w[0], 1)), P1 = triton.next_power_of_2(max(w[1], 1)),
        P2 = triton.next_power_of_2(max(w[2], 1)), P3 = triton.next_power_of_2(max(w[3], 1)),
    )


def map_consts(hot, bsz: int, q_len: int, sparse: bool, kp_pool: int, vbt_stride: int) -> dict:
    return entry_consts(hot, bsz, q_len, sparse, kp_pool) | dict(VBT_STRIDE = vbt_stride, S = hot.num_slots)


_ENTRY_SIG = {
    "block_table": "*i32:16", "cache_seqlens": "*i32", "pool_idx": "*i32:16",
}
_ENTRY_CONSTS = ("SPARSE", "SEQ", "R", "KP", "BLOCK", "BLK", "BPP")

CLAIM_SIG = _ENTRY_SIG | {
    "slot_of": "*i32:16", "owner": "*i32:16", "stamp": "*i32:16", "claim": "*i32:16", "state": "*i32:16",
    "misses": "*i32:16", "num_pages_per_seq": "i32",
} | {n: "constexpr" for n in _ENTRY_CONSTS}

FILL_SIG = {f"{d}{i}": "*i32:16" for i in range(4) for d in ("src", "dst")} | {
    "slot_of": "*i32:16", "owner": "*i32:16", "stamp": "*i32:16", "state": "*i32:16", "misses": "*i32:16",
} | {n: "constexpr" for n in ("S", "W0", "W1", "W2", "W3", "P0", "P1", "P2", "P3")}

MAP_SIG = _ENTRY_SIG | {
    "slot_of": "*i32:16", "state": "*i32:16", "vbt": "*i32:16", "num_pages_per_seq": "i32",
} | {n: "constexpr" for n in _ENTRY_CONSTS + ("VBT_STRIDE", "S")}

CLAIM_WARPS = 4
FILL_WARPS = 4


# ---- Eager launcher (tests) ---------------------------------------------------------------------------------------

def hot_step(
    hot,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    q_len: int,
    vbt: torch.Tensor,
    pool_idx: torch.Tensor | None = None,
    threshold: int = 0,
    capacity: int | None = None,
):
    """Run the claim / fill / map stages eagerly on the current stream."""
    bsz, width = block_table.shape
    sparse = pool_idx is not None
    kp = int(pool_idx.shape[1]) if sparse else 0
    pi = pool_idx if sparse else hot.state
    gx, gy = entry_grid(bsz, q_len, sparse, threshold, kp, hot.block)
    ec = entry_consts(hot, bsz, q_len, sparse, kp)
    _qsa_hot_claim_kernel[(gx, gy)](
        block_table, cache_seqlens, pi,
        hot.slot_of, hot.owner, hot.stamp, hot.claim, hot.state, hot.misses,
        width, num_warps = CLAIM_WARPS, **ec,
    )
    dead = hot.state
    pairs = []
    for i in range(4):
        if i < len(hot.hot):
            pairs.extend((hot.host[i].view(torch.int32), hot.hot[i].view(torch.int32)))
        else:
            pairs.extend((dead, dead))
    cap = hot.num_slots if capacity is None else min(capacity, hot.num_slots)
    _qsa_hot_fill_kernel[(cap,)](
        *pairs, hot.slot_of, hot.owner, hot.stamp, hot.state, hot.misses,
        num_warps = FILL_WARPS, **fill_consts(hot),
    )
    _qsa_hot_map_kernel[(gx, gy)](
        block_table, cache_seqlens, pi, hot.slot_of, hot.state, vbt,
        width, num_warps = CLAIM_WARPS, **map_consts(hot, bsz, q_len, sparse, kp, int(vbt.shape[1])),
    )
