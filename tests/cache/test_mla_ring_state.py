"""
MLA window rings (cache/mla.py, MLAttention.decode_ring) without a GPU.

Runs the real plan, ring storage and states with the append and gather kernels replaced by index arithmetic, and
checks that every query row reads the same cache rows, in the same order, as it would from a paged cache layer.
"""

import random
from types import SimpleNamespace

import pytest
import torch

from exllamav3.cache import Cache, CacheLayer_MLA_fp16, MLARingLayerState, MLARingState
from exllamav3.cache.mla import RING_MARGIN, ring_drop, ring_pieces, ring_rows, ring_shift
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules import MLAttention

pytestmark = pytest.mark.nogpu

H, D_C, D_R = 2, 8, 4
CPU = torch.device("cpu")


def make_module(window: int, ring: bool = True) -> MLAttention:
    """MLAttention without weights"""
    m = object.__new__(MLAttention)
    m.key = "model.layers.0.self_attn"
    m.layer_idx = 0
    m.device = CPU
    m.num_q_heads = H
    m.kv_lora_rank = D_C
    m.qk_rope_head_dim = D_R
    m.window = window
    m.window_ring = ring
    m.indexer_mode = None
    m.index_topk = 0
    m.index_kpool = 0
    m.idx_plane_dim = None
    m.sinks = None
    m.cache_layers = []
    m.recurrent_layers = []
    m._attend_sparse = lambda *args, **kwargs: gather(m, *args, **kwargs)
    m.gathered = []
    return m


def make_cache(module, slots: int) -> Cache:
    model = SimpleNamespace(
        config = None,
        cache_weakrefs = {},
        recurrent_state_cls = MLARingState,
        loaded_tp = False,
        get_cache_layers = lambda: [],
        get_recurrent_layers = lambda: [module],
        get_layer_instances = lambda idx: [(idx, 0)],
    )
    cache = Cache(model, 4 * PAGE_SIZE, max_batch_size = slots)
    for rl in module.recurrent_layers:
        rl.alloc(CPU)
    return cache


@pytest.fixture(autouse = True)
def torch_append(monkeypatch):
    """Paged append kernel as index arithmetic"""
    from exllamav3.modules.attention_fn import mla_triton

    def mla_kv_append(ckv_new, kpe_new, ckv_cache, kpe_cache, block_table, cache_seqlens):
        bsz, length, _ = ckv_new.shape
        page_size = ckv_cache.shape[1]
        for b in range(bsz):
            for i in range(length):
                pos = int(cache_seqlens[b]) + i
                phys = int(block_table[b, pos // page_size])
                ckv_cache[phys, pos % page_size, 0] = ckv_new[b, i]
                kpe_cache[phys, pos % page_size, 0] = kpe_new[b, i]

    monkeypatch.setattr(mla_triton, "mla_kv_append", mla_kv_append)


def gather(module, q_lat, q_pe, bsz, seqlen, params, ckv_cache, kpe_cache, block_table, indices, qc,
           pool_len = 0, k_len = 0):
    """Gathered attention kernel stand-in: records the cache rows each query selects, returns the queries"""
    R = bsz * seqlen
    idx = indices.view(R, -1)[:, :k_len].long()
    job = torch.arange(R).div(seqlen, rounding_mode = "floor").view(R, 1)
    valid = idx >= 0
    assert int(idx.max()) < pool_len, "selection past the rows the cache holds"
    safe = idx.clamp_min(0)
    phys = block_table.long()[job, safe // PAGE_SIZE]
    rows = torch.cat((ckv_cache[phys, safe % PAGE_SIZE, 0], kpe_cache[phys, safe % PAGE_SIZE, 0]), dim = -1).float()
    rows[~valid] = float("nan")
    module.gathered.append(rows.view(bsz, seqlen, k_len, D_C + D_R))
    return q_lat.float().add(1).half()


class Paged:
    """Reference: a paged cache layer as long as the sequences"""

    def __init__(self, module, bsz: int, max_tokens: int):
        self.module = module
        self.pages = max_tokens // PAGE_SIZE
        self.layer = CacheLayer_MLA_fp16(None, module, 0, bsz * max_tokens)
        self.layer.alloc(CPU)
        self.bt = torch.arange(bsz * self.pages, dtype = torch.int32).view(bsz, self.pages)

    def forward(self, positions: list, ckv, kpe):
        bsz, n, _ = ckv.shape
        m = self.module
        seqlens = torch.tensor(positions, dtype = torch.int32)
        self.layer.update_kv_direct(seqlens, self.bt, ckv, kpe, n)
        indices, k_len = m._visible_indices(bsz, n, positions, CPU, {}, seqlens)
        m.gathered = []
        gather(m, torch.zeros(1), None, bsz, n, {}, self.layer.k, self.layer.v, self.bt, indices, None,
               pool_len = max(positions) + n, k_len = k_len)
        return m.gathered[0], k_len


def ring_forward(module, cache, states: list, ckv, kpe):
    """One chunk through the ring layer. Returns the gathered rows (bsz, n, k_len, D) and k_len"""
    bsz, n, _ = ckv.shape
    positions = [s.position for s in states]
    seqlens = torch.tensor(positions, dtype = torch.int32)
    params = {"recurrent_states": states, "cache_seqlens": seqlens}
    rsl = cache.get_recurrent_layer((0, 0))
    plan = module._ring_plan(params, states, rsl, bsz, n, positions, seqlens)
    q_lat = torch.randn((H, bsz * n, D_C)).half()
    q_pe = torch.randn((bsz, n, H, D_R)).half()
    want = q_lat.float().add(1).half()
    module.gathered = []
    out = module._attend_ring((rsl, states, plan, False), q_lat, q_pe, ckv, kpe.view(bsz, n, 1, D_R), bsz, n, params)
    assert torch.equal(out, want), "output rows of a chunk taken in pieces are out of order"
    assert sum(g.shape[1] for g in module.gathered) == n
    for s in states:
        s.position += n
        s.last_history = 0
        s.post_advance()
    return torch.cat(module.gathered, dim = 1), plan[2]


def rows_for(gen, bsz, n):
    ckv = torch.randn((bsz, n, D_C), generator = gen).half()
    kpe = torch.randn((bsz, n, D_R), generator = gen).half()
    return ckv, kpe


def same(a, b):
    return a.shape == b.shape and torch.equal(a.nan_to_num(nan = 1e9), b.nan_to_num(nan = 1e9))


def check_chunk(module, cache, paged, states, gen, n):
    bsz = len(states)
    ckv, kpe = rows_for(gen, bsz, n)
    ref, ref_k = paged.forward([s.position for s in states], ckv, kpe)
    got, got_k = ring_forward(module, cache, states, ckv, kpe)
    assert got_k == ref_k, "ring and paged layers disagree on the columns in use"
    assert same(got, ref), f"ring layer gathered other rows than the paged layer ({n} rows up to {states[0].position})"


CHUNKS = {
    "decode": [1] * 700,
    "prefill-then-decode": [300, 1, 1, 6, 1, 200, 1, 513, 1, 1],
    "chunks": [2048, 2048, 512, 1, 33, 2048],
    "odd": [511, 1, 512, 513, 514, 1023, 1024, 1025, 7, 255, 256, 257],
    "short": [17, 1, 1, 100, 1],
}


@pytest.mark.parametrize("window", [1, 64, 512])
@pytest.mark.parametrize("schedule", list(CHUNKS))
def test_ring_reads_what_paged_reads(window, schedule):
    module = make_module(window)
    cache = make_cache(module, 2)
    chunks = CHUNKS[schedule]
    paged = Paged(module, 1, -(-sum(chunks) // PAGE_SIZE) * PAGE_SIZE)
    gen = torch.Generator().manual_seed(1)
    state = cache.get_new_state()
    for n in chunks:
        check_chunk(module, cache, paged, [state], gen, n)
    assert state.position == sum(chunks)


def test_batch_rows_at_different_positions():
    """Three sequences in one batch, each at its own position"""
    module = make_module(64)
    cache = make_cache(module, 4)
    gen = torch.Generator().manual_seed(2)
    lead = [900, 40, 0]
    paged = Paged(module, 3, 2048)
    states = [cache.get_new_state() for _ in lead]
    for b, n in enumerate(lead):
        if n:
            ckv, kpe = rows_for(gen, 1, n)
            ring_forward(module, cache, [states[b]], ckv, kpe)
            paged.layer.update_kv_direct(torch.zeros((1,), dtype = torch.int32), paged.bt[b : b + 1], ckv, kpe, n)
    assert states[0].window_beg > 0 and states[1].window_beg == 0
    for n in [1, 6, 1, 300, 1, 33, 1, 1, 600, 1]:
        check_chunk(module, cache, paged, states, gen, n)


@pytest.mark.parametrize("window", [64, 512])
def test_rejected_drafts_are_rewound(window):
    """Draft passes with a rejected tail: the state rewinds in place and the next pass overwrites the rows"""
    module = make_module(window)
    cache = make_cache(module, 1)
    paged = Paged(module, 1, 8 * 2048)
    gen = torch.Generator().manual_seed(3)
    rng = random.Random(3)
    state = cache.get_new_state()
    check_chunk(module, cache, paged, [state], gen, 2048)
    moves = 0
    for _ in range(1200):
        q = rng.choice([1, 6, 6, 6, 17, 33])
        beg = state.window_beg
        check_chunk(module, cache, paged, [state], gen, q)
        moves += state.window_beg != beg
        rejected = rng.randrange(q)
        assert state.rollback_capacity() >= q, "a pass must always be rewindable in whole"
        state.rewind(rejected)
    assert moves >= 4, "the ring was meant to move several times under the passes"


def test_rewind_past_what_the_ring_holds_is_refused():
    module = make_module(64)
    cache = make_cache(module, 1)
    gen = torch.Generator().manual_seed(4)
    state = cache.get_new_state()
    ring_forward(module, cache, [state], *rows_for(gen, 1, 2048))
    capacity = state.rollback_capacity()
    assert RING_MARGIN <= capacity < 2048
    assert not state.can_stash_at(state.position - capacity - 1)
    with pytest.raises(AssertionError, match = "exceeds capacity"):
        state.rewind(capacity + 1)
    state.rewind(capacity)


@pytest.mark.parametrize("window", [64, 512])
@pytest.mark.parametrize("boundary", [256, 512, 1024, 4096])
def test_checkpoint_restores_into_another_slot(window, boundary):
    """Prefix reuse: a checkpoint at a page boundary, restored into another slot"""
    module = make_module(window)
    cache = make_cache(module, 3)
    paged = Paged(module, 1, boundary + 4096)
    gen = torch.Generator().manual_seed(5)
    state = cache.get_new_state()
    done = 0
    while done < boundary:
        n = min(2048, boundary - done)
        check_chunk(module, cache, paged, [state], gen, n)
        done += n
    stashed = state.stash()
    assert stashed["position"] == boundary
    (kept,) = [v for k, v in stashed.items() if k not in ("position", "checkpoint_size")]
    assert all(t.shape[0] == min(window - 1, boundary) for t in kept), "a checkpoint is one window of rows"
    # First job carries on and overwrites its ring
    ring_forward(module, cache, [state], *rows_for(torch.Generator().manual_seed(99), 1, 2048))
    state.free()
    blocker = cache.get_new_state()
    other = cache.new_from_stashed(stashed, boundary)
    assert other.slot != blocker.slot and other.position == boundary
    for n in [1, 1, 6, 300, 1, 2048, 1]:
        check_chunk(module, cache, paged, [other], gen, n)
    # Second job from the same checkpoint
    third = cache.new_from_stashed(stashed, boundary)
    for n in [33, 1, 700]:
        check_chunk(module, cache, paged, [third], gen, n)


@pytest.mark.parametrize("tail", [1, 100, 255])
@pytest.mark.parametrize("lead", [[300], [2048, 1, 1], [2048] + [1] * 400])
def test_job_end_checkpoint_by_rollback(lead, tail):
    """A job ending mid-page checkpoints the last page boundary by rolling back (stash_by_rollback)"""
    module = make_module(512)
    cache = make_cache(module, 2)
    paged = Paged(module, 1, 8192)
    gen = torch.Generator().manual_seed(6)
    state = cache.get_new_state()
    for n in lead:
        check_chunk(module, cache, paged, [state], gen, n)
    boundary = -(-state.position // PAGE_SIZE) * PAGE_SIZE
    while state.position < boundary + tail:
        check_chunk(module, cache, paged, [state], gen, 1)
    assert MLARingState.stash_by_rollback and state.can_stash_at(boundary)
    state.rewind(state.position - boundary)
    stashed = state.stash()
    state.free()
    resumed = cache.new_from_stashed(stashed, boundary)
    for n in [tail, 1, 6, 2048, 1]:
        check_chunk(module, cache, paged, [resumed], gen, n)


def test_what_stays_in_reach_of_a_rewind():
    """Random walks of passes and rewinds: the ring never overflows, always holds the window, a one-piece pass
    can be rewound whole, and the last page boundary stays in reach"""
    rng = random.Random(7)
    for window in (1, 64, 512):
        rows = ring_rows(window)
        room = rows - (window - 1)
        for _ in range(300):
            pos = rng.choice([0, PAGE_SIZE * rng.randrange(1, 40)])
            beg = max(0, pos - (window - 1))
            for _ in range(60):
                n = rng.choice([1, 1, 1, 6, 33, 200, 256, 257, room, room + 1, 2048, rng.randrange(1, 4096)])
                fill, first = pos - beg, beg
                for m in ring_pieces(n, rows, window):
                    drop = ring_drop(fill, m, rows, window)
                    assert 0 <= drop <= fill
                    fill -= drop
                    first += drop
                    assert first == 0 or fill >= window - 1, "window not in the ring"
                    assert fill + m <= rows, "ring overflow"
                    fill += m
                beg += ring_shift(pos - beg, n, rows, window)
                assert beg == first and pos + n - beg == fill, "ring_shift disagrees with the pieces"
                floor = beg + window - 1 if beg else 0
                assert floor <= (pos + n) // PAGE_SIZE * PAGE_SIZE
                if n <= room:
                    assert floor <= pos
                if n <= PAGE_SIZE:
                    assert floor <= pos // PAGE_SIZE * PAGE_SIZE
                pos += n
                if n <= 33 and rng.random() < 0.5:
                    pos -= rng.randrange(0, n)


def test_ring_arithmetic():
    rows = ring_rows(512)
    assert rows == 1024 and rows % PAGE_SIZE == 0
    assert ring_rows(1) == 512 and ring_rows(128) == 768
    # A draft pass wider than a page gets its own room
    assert ring_rows(512, 5) == ring_rows(512, 256) == 1024 and ring_rows(512, 257) == ring_rows(512, 511) == 1280
    for history in (0, 5, 31, 255, 256, 257, 700):
        wide = ring_rows(512, history)
        assert ring_pieces(history + 1, wide, 512) == [history + 1]
        assert ring_drop(wide, history + 1, wide, 512) <= wide - 511
    assert ring_pieces(1, rows, 512) == [1]
    assert ring_pieces(513, rows, 512) == [513]
    assert ring_pieces(514, rows, 512) == [257, 257]
    assert ring_pieces(2048, rows, 512) == [512] * 4
    for n in range(1, 5000, 37):
        pieces = ring_pieces(n, rows, 512)
        assert sum(pieces) == n and max(pieces) <= 513 and max(pieces) - min(pieces) <= 1
    # Nothing dropped while the rows fit; otherwise window and margin are kept
    assert ring_drop(1023, 1, rows, 512) == 0
    assert ring_drop(1024, 1, rows, 512) == 1024 - (511 + RING_MARGIN)
    # A long piece keeps less than the margin but never less than the window
    assert ring_drop(1024, 513, rows, 512) == 1024 - 511


def test_cache_builds_ring_layers_next_to_paged_ones():
    """A Cache gives a window-ring module a ring per slot and no paged layer; size follows slots, not context"""
    module = make_module(512)
    cache = make_cache(module, 4)
    assert cache.layers == {} and list(cache.recurrent_layers) == [(0, 0)]
    rl = cache.recurrent_layers[0, 0]
    assert isinstance(rl, MLARingLayerState) and isinstance(rl.layer, CacheLayer_MLA_fp16)
    assert rl.storage_size() == 4 * 1024 * (D_C + D_R) * 2
    assert rl.get_checkpoint_size() == 511 * (D_C + D_R) * 2
    assert tuple(rl.block_table((2, 0)).flatten().tolist()) == (8, 9, 10, 11, 0, 1, 2, 3)
    state = cache.get_new_state()
    assert isinstance(state, MLARingState) and state.checkpoint_size == rl.get_checkpoint_size()
    assert MLARingState.guaranteed_rollback == 0


def test_hy4_cache_bytes():
    """Hy4 Flash: 42 MLA layers, 30 sliding (window 512), 12 indexed"""
    latent, rope, idx, pool = 512, 64, 128, 128 // 4
    indexed = (latent + rope + idx + pool) * 2
    sliding = (latent + rope) * 2
    assert 42 * sliding + 12 * (idx + pool) * 2 == 52224 and 12 * indexed == 17664
    gib = 1024 ** 3
    assert round(393216 * 12 * indexed / gib, 2) == 6.47
    assert round(1048576 * 12 * indexed / gib, 2) == 17.25
    assert round(393216 * (30 * sliding + 12 * indexed) / gib, 2) == 19.12
    assert round(1048576 * (30 * sliding + 12 * indexed) / gib, 2) == 51.0
    # Rings: 30 layers of 1024 rows per job slot
    assert 30 * ring_rows(512) * sliding == 35389440
