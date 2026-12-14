"""
RowTable RAM cache (EXL3_NGRAM_CACHE_MB) and the async disk-gather handle protocol, on the CPU. The table's shards are
DiskTensorHandles whose "fd" indexes an in-memory tensor of a fake extension, which keeps the native contract that
matters here: ngram_gather_start_cpu returns a one-use handle whose read lands in `out` only when
ngram_gather_wait_cpu consumes it, and a failed wait raises. Every stored row carries its own row id in its first
three columns, so a row returned for the wrong id cannot match by coincidence.
"""

import threading
import numpy as np
import pytest
import torch

from exllamav3.loader.safetensors import DiskTensorHandle
from exllamav3.modules import row_table as rt

pytestmark = pytest.mark.nogpu

ROWS = 65536        # rows per shard, two shards
WORDS = 32


@pytest.fixture(scope = "module", autouse = True)
def _inference_mode():
    # the staging sets are inference tensors, as in the model's forward
    with torch.inference_mode():
        yield


class FakeGather:
    """Deferred gather handles over in-memory shards. Handles are numbered from 1 in start order"""

    def __init__(self):
        self._lock = threading.Lock()
        self.shards = {}
        self.jobs = {}
        self.starts = 0
        self.waited = []
        self.failures = {}

    def register(self, data: torch.Tensor) -> int:
        fd = 1000 + len(self.shards)
        self.shards[fd] = data
        return fd

    def _read(self, fd, uids, base, out):
        out.copy_(self.shards[fd][uids - base])

    def ngram_gather_start_cpu(self, fd, abs_offset, row_bytes, uids, base, num_rows, out):
        assert bool(((uids >= base) & (uids < base + num_rows)).all())
        with self._lock:
            self.starts += 1
            h = self.starts
            self.jobs[h] = (fd, uids.clone(), base, out)
            return h

    def ngram_gather_wait_cpu(self, handle):
        with self._lock:
            fd, uids, base, out = self.jobs.pop(handle)
            self.waited.append(handle)
            exc = self.failures.get(handle)
        if exc is not None:
            raise exc
        self._read(fd, uids, base, out)

    def ngram_gather_cpu(self, fd, abs_offset, row_bytes, uids, base, out):
        self._read(fd, uids, base, out)


class MemHandle(DiskTensorHandle):
    def __init__(self, gather: FakeGather, key: str, data: torch.Tensor):
        super().__init__(key = key, filename = key, abs_offset = 0, shape = list(data.shape), dtype = data.dtype)
        self.fd = gather.register(data)

    def close(self):
        self.fd = None


def shard_data(shard: int, dtype: torch.dtype) -> torch.Tensor:
    ids = torch.arange(ROWS) + shard * ROWS
    data = ((torch.arange(ROWS * WORDS).reshape(ROWS, WORDS) + 71 * shard) % 127).to(dtype)
    for col in range(3):
        data[:, col] = ((ids // (128 ** col)) % 128).to(dtype)
    return data


@pytest.fixture
def make_table(monkeypatch):
    made = []

    def make(cache_mb = 1, dtype = torch.int16):
        gather = FakeGather()
        monkeypatch.setattr(rt, "ext", gather)
        monkeypatch.setattr(rt, "_WINDOWS", False)   # FakeGather returns deferred handles
        monkeypatch.setenv("EXL3_NGRAM_CACHE_MB", str(cache_mb))
        # staging sets are pinned in production; this test runs without a device
        def grow(pin, n, row_words, row_dtype):
            if pin.uids is None or pin.uids.numel() < n or pin.packed.shape[1] != row_words \
                    or pin.packed.dtype != row_dtype:
                pin.packed = torch.empty((n, row_words), dtype = row_dtype)
                pin.inverse = torch.empty(n, dtype = torch.int64)
                pin.heads = torch.empty(n, dtype = torch.int32)
                pin.uids = torch.empty(n, dtype = torch.int64)
        monkeypatch.setattr(rt._PinSet, "grow", grow)
        data = [shard_data(s, dtype) for s in range(2)]
        table = rt.RowTable("test_ngram", ["shard_0", "shard_1"])
        table._set_stores([MemHandle(gather, f"shard_{s}", d) for s, d in enumerate(data)])
        if cache_mb > 0:
            table.enable_cache(cache_mb = cache_mb)
        assert table.on_disk and (table._rc is not None) == (cache_mb > 0)
        made.append((table, gather))
        return table, gather, torch.cat(data)

    yield make
    for table, gather in made:
        leaked = sorted(gather.jobs)
        gather.failures = {}
        for h in leaked:
            gather.ngram_gather_wait_cpu(h)
        table.close()
        assert not leaked, f"gather handles never waited: {leaked}"


def gather_rows(table, ids, dtype = torch.int16):
    out = torch.empty((ids.numel(), WORDS), dtype = dtype)
    table._gather_rows(ids, out)
    return out


def resolve(ids, pin):
    return ids, True


def decode(rows, pin, U):
    return rows


@pytest.mark.parametrize("cache_mb", [0, 1], ids = ["nocache", "cache"])
@pytest.mark.parametrize("dtype", [torch.int16, torch.uint8, torch.float16])
def test_rows_match_with_and_without_cache(make_table, cache_mb, dtype):
    table, gather, ref = make_table(cache_mb, dtype)
    ids = torch.tensor([0, 2, ROWS + 1, ROWS + 3])
    assert torch.equal(gather_rows(table, ids, dtype), ref[ids])
    starts = gather.starts
    assert torch.equal(gather_rows(table, ids, dtype), ref[ids])
    # the second pass is served from RAM when the cache is on
    assert (gather.starts == starts) == (cache_mb > 0)


def test_slot_collisions_keep_keys_and_rows_paired(make_table):
    # 1 MiB holds ~15K rows of 64 B: 4096-row batches over 128K rows collide within and across batches
    table, gather, ref = make_table(1)
    rng = np.random.default_rng(0)
    for _ in range(12):
        ids = torch.from_numpy(np.sort(rng.choice(2 * ROWS, 4096, replace = False)))
        assert torch.equal(gather_rows(table, ids), ref[ids])


@pytest.mark.parametrize("bad", [-1, 2 * ROWS])
def test_out_of_range_id_raises_before_any_read(make_table, bad):
    table, gather, _ = make_table(1)
    with pytest.raises(IndexError):
        gather_rows(table, torch.tensor([bad]))
    assert gather.starts == 0


@pytest.mark.parametrize("cache_mb", [0, 1], ids = ["nocache", "cache"])
def test_windows_decode_prefetch_counts_only_cache_hits(make_table, monkeypatch, cache_mb):
    table, gather, ref = make_table(cache_mb)
    monkeypatch.setattr(rt, "_WINDOWS", True)
    caller = threading.get_ident()
    reads = []

    def start(fd, abs_offset, row_bytes, uids, base, num_rows, out):
        reads.append(threading.get_ident())
        gather._read(fd, uids, base, out)
        return 0

    monkeypatch.setattr(gather, "ngram_gather_start_cpu", start)
    ids = torch.tensor([3, 5])
    for _ in range(5):
        table.prefetch_decode(ids, 2, resolve)
        assert torch.equal(table.lookup(ids, 2, resolve, decode, "cpu"), ref[ids])
    assert table._decode_warm_streak == (4 if cache_mb else 0)
    assert len(reads) == (1 if cache_mb else 5)
    assert caller not in reads

    # A partial miss after the warm cutoff must restart prefetching.
    mixed = torch.tensor([3, 7])
    table.prefetch_decode(mixed, 2, resolve)
    assert bool(table._pending) == (not cache_mb)
    assert torch.equal(table.lookup(mixed, 2, resolve, decode, "cpu"), ref[mixed])
    assert table._decode_warm_streak == 0
    cold = torch.tensor([11, 13])
    table.prefetch_decode(cold, 2, resolve)
    assert torch.equal(table.lookup(cold, 2, resolve, decode, "cpu"), ref[cold])
    assert reads[-1] != caller
    assert not any(pin.held for pin in table._pins)


def test_windows_decode_prefetch_mismatch_and_error(make_table, monkeypatch):
    table, gather, ref = make_table(0)
    monkeypatch.setattr(rt, "_WINDOWS", True)

    def start(fd, abs_offset, row_bytes, uids, base, num_rows, out):
        if uids[0] == 3:
            raise OSError("short read")
        gather._read(fd, uids, base, out)
        return 0

    monkeypatch.setattr(gather, "ngram_gather_start_cpu", start)
    bad, good = torch.tensor([3]), torch.tensor([7])
    table.prefetch_decode(bad, 1, resolve)
    assert torch.equal(table.lookup(good, 1, resolve, decode, "cpu"), ref[good])
    with pytest.raises(OSError, match = "short read"):
        table.lookup(bad, 1, resolve, decode, "cpu")
    table.prefetch_decode(good, 1, resolve)
    table.drain_prefetch()
    assert not table._pending and not any(pin.held for pin in table._pins)


def test_decode_prefetch_stays_async_and_fills_cache(make_table):
    table, gather, ref = make_table(1)
    ids = torch.tensor([5, 9, ROWS + 7])
    table.prefetch_decode(ids, ids.numel(), resolve)
    # cold rows leave their handles in flight and do not count as a warm step
    assert table._decode_pending["handles"] and table._decode_warm_streak == 0
    assert torch.equal(table.lookup(ids, ids.numel(), resolve, decode, torch.device("cpu")), ref[ids])
    starts = gather.starts
    table.prefetch_decode(ids, ids.numel(), resolve)
    assert not table._decode_pending["handles"] and table._decode_warm_streak == 1
    assert torch.equal(table.lookup(ids, ids.numel(), resolve, decode, torch.device("cpu")), ref[ids])
    assert gather.starts == starts


def test_retired_decode_prefetch_fills_cache_only(make_table):
    table, gather, ref = make_table(1)
    ids = torch.tensor([0, 2])
    table.prefetch_decode(ids, ids.numel(), resolve)
    pin = table._decode_pending["pin"]
    pin.packed[:2].fill_(-333)
    table._retire_decode()
    # the discarded staging rows are left alone, the rows read for it still reach the cache
    assert torch.all(pin.packed[:2] == -333) and not pin.held
    starts = gather.starts
    assert torch.equal(gather_rows(table, ids), ref[ids])
    assert gather.starts == starts


class Interrupt(BaseException):
    """Stands in for KeyboardInterrupt (a BaseException, not an Exception) without ending the pytest session"""


@pytest.mark.parametrize("consumer", ["gather", "lookup", "retire"])
@pytest.mark.parametrize("error", [OSError, Interrupt])
@pytest.mark.parametrize("cache_mb", [0, 1], ids = ["nocache", "cache"])
def test_failed_wait_drains_every_handle(make_table, consumer, error, cache_mb):
    # The native job writes through a raw pointer into `out` (or the cache's miss buffer) until it is waited, so a
    # wait that raises must not leave the other shard's handle behind
    table, gather, _ = make_table(cache_mb)
    ids = torch.tensor([0, 2, ROWS + 1, ROWS + 3])
    exc = error("short read")
    gather.failures = {1: exc}
    if consumer == "gather":
        with pytest.raises(error) as caught:
            gather_rows(table, ids)
        assert caught.value is exc
    else:
        table.prefetch_decode(ids, ids.numel(), resolve)
        pin = table._decode_pending["pin"]
        assert len(table._decode_pending["handles"]) == 2
        if consumer == "lookup":
            with pytest.raises(error) as caught:
                table.lookup(ids, ids.numel(), resolve, decode, torch.device("cpu"))
            assert caught.value is exc
        else:
            table._retire_decode()      # speculative: errors stay quiet
        assert not pin.held and table._decode_pending is None
    assert not gather.jobs and gather.waited == [1, 2]


def test_two_failed_waits_raise_the_first(make_table):
    table, gather, _ = make_table(0)
    first, second = OSError("shard 0"), RuntimeError("shard 1")
    gather.failures = {1: first, 2: second}
    with pytest.raises(OSError) as caught:
        gather_rows(table, torch.tensor([0, ROWS + 1]))
    assert caught.value is first
    assert not gather.jobs and gather.waited == [1, 2]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_exotic_dtypes_round_trip(make_table, dtype):
    table, gather, ref = make_table(1, dtype = dtype)
    ids = torch.tensor([0, 7, ROWS + 3, ROWS + 19])
    out1 = gather_rows(table, ids, dtype = dtype)
    assert torch.equal(out1.view(torch.uint8), ref[ids].view(torch.uint8))
    starts = gather.starts
    out2 = gather_rows(table, ids, dtype = dtype)
    assert torch.equal(out2.view(torch.uint8), ref[ids].view(torch.uint8))
    assert gather.starts == starts


def test_partial_hit_and_miss_across_shards(make_table):
    table, gather, ref = make_table(1)
    warm = torch.tensor([1, 5, ROWS + 2])
    assert torch.equal(gather_rows(table, warm), ref[warm])
    starts = gather.starts

    mixed = torch.tensor([1, 3, 5, ROWS + 2, ROWS + 9])
    assert torch.equal(gather_rows(table, mixed), ref[mixed])
    # Both shards still had one miss each, while the 3 warm rows came from cache
    assert gather.starts == starts + 2
    assert table.cache_stats["hit"] == 3
    assert table.cache_stats["miss"] == 5

    # Now all 5 rows are hot
    starts2 = gather.starts
    assert torch.equal(gather_rows(table, mixed), ref[mixed])
    assert gather.starts == starts2
    assert table.cache_stats["hit"] == 8


def test_duplicate_ids_in_single_gather(make_table):
    # Single-shard TableEmbedding in_order=True can pass duplicate row IDs in one gather
    table, gather, ref = make_table(1)
    table._set_stores([table.stores[0]])
    table.enable_cache(cache_mb = 1)
    ids = torch.tensor([5, 5, 2, 5, 2, 9])
    assert torch.equal(gather_rows(table, ids), ref[ids])
    starts = gather.starts
    assert torch.equal(gather_rows(table, ids), ref[ids])
    assert gather.starts == starts


def test_budget_clamped_to_num_rows_uses_direct_indexing(make_table):
    # 128K rows * (64 + 4) B = ~8.3 MiB; asking for 1024 MiB must clamp cap == num_rows, not allocate 1 GiB
    table, gather, ref = make_table(0)
    cap = table.enable_cache(cache_mb = 1024)
    assert cap == 2 * ROWS
    assert table._rc_cap == 2 * ROWS
    assert table._rc_direct is True
    ids = torch.arange(0, 2 * ROWS, 17, dtype = torch.int64)
    assert torch.equal(gather_rows(table, ids), ref[ids])
    starts = gather.starts
    assert torch.equal(gather_rows(table, ids), ref[ids])
    assert gather.starts == starts


def test_budget_clamped_to_host_memory_available(make_table, monkeypatch):
    from exllamav3.util import memory as mem
    table, _, _ = make_table(0)
    # Only 2050 MiB free with 2048 MiB reserve -> budget clamps to 2 MiB instead of raising or OOMing
    monkeypatch.setenv("EXL3_HOST_MEM_RESERVE_MB", "2048")
    monkeypatch.setattr(mem, "host_memory_available", lambda: 2050 << 20)
    cap = table.enable_cache(cache_mb = 512)
    assert 0 < cap <= (2 << 20) // (WORDS * 2 + 4)

    # Below reserve -> cleanly disabled (cap == 0)
    monkeypatch.setattr(mem, "host_memory_available", lambda: 1024 << 20)
    cap0 = table.enable_cache(cache_mb = 512)
    assert cap0 == 0 and table._rc is None


def test_set_stores_and_from_export_ram_never_allocate_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("EXL3_NGRAM_CACHE_MB", "64")
    # Build a tiny real binary file backing a DiskTensorHandle
    n, w = 2048, 16
    raw = torch.arange(n * w, dtype = torch.int16).reshape(n, w)
    path = tmp_path / "shard.bin"
    path.write_bytes(raw.numpy().tobytes())
    exported = {
        "key": "test_export",
        "keys": ["test_export.weight"],
        "handles": [("test_export.weight", str(path), 0, [n, w], "torch.int16")],
    }
    # _set_stores must not read EXL3_NGRAM_CACHE_MB on its own
    alloc_calls = []
    orig_enable = rt.RowTable.enable_cache
    def spy_enable(self, *args, **kwargs):
        alloc_calls.append((args, kwargs))
        return orig_enable(self, *args, **kwargs)
    monkeypatch.setattr(rt.RowTable, "enable_cache", spy_enable)

    t_ram = rt.RowTable.from_export(exported, ram = True, cache_mb = 64)
    assert not t_ram.on_disk and t_ram._rc is None and not alloc_calls
    t_ram.close()

    t_disk = rt.RowTable.from_export(exported, ram = False, cache_mb = 64)
    assert t_disk.on_disk and t_disk._rc is not None and t_disk._rc_cap == n and len(alloc_calls) == 1
    t_disk.close()


def test_ngram_embedding_splits_budget_between_table_and_scale(make_table):
    from exllamav3.modules.ngram_embedding import NGramEmbedding
    table, gather, _ = make_table(0, dtype = torch.uint8)
    # Value table: 128K rows x 32 B = 4 MiB; Scale table: 128K rows x 2 B = 0.25 MiB
    scale_data = [torch.full((ROWS, 2), 127, dtype = torch.uint8) for _ in range(2)]
    scale = rt.RowTable("test_ngram.scale", ["s0", "s1"])
    scale._set_stores([MemHandle(gather, f"s{s}", d) for s, d in enumerate(scale_data)])
    try:
        mod = NGramEmbedding(
            config = None, key = "test_ngram", ngram_size = 2, heads_per_ngram = 1,
            ple_embed_dim = 32, eos_token_id = 0, head_vocab_sizes = [2 * ROWS], layer_multipliers = [1],
        )
        mod.table = table
        mod.scale = scale
        mod._enable_ram_cache(cache_mb = 2)
        used = table._rc.total_bytes + scale._rc.total_bytes
        assert table._rc_cap > 0 and scale._rc_cap > 0
        assert used <= 2 * 1024 * 1024
        # Scale must not blow up to the full 2 MiB budget
        assert scale._rc.total_bytes < 512 * 1024
    finally:
        scale.close()


def test_concurrent_prefetch_and_decode_stress(make_table):
    # Stress concurrent ThreadPoolExecutor prefetch() + main-thread lookup()/prefetch_decode() under 1 MiB contention
    table, gather, ref = make_table(1)
    rng = np.random.default_rng(123)
    for step in range(40):
        big = torch.from_numpy(np.sort(rng.choice(2 * ROWS, 1024, replace = False)))
        small = torch.from_numpy(np.sort(rng.choice(2 * ROWS, 8, replace = False)))
        table.prefetch(big, big.numel(), resolve)
        if step % 2 == 0:
            table.prefetch_decode(small, small.numel(), resolve)
        got_small = table.lookup(small, small.numel(), resolve, decode, torch.device("cpu"))
        assert torch.equal(got_small, ref[small])
        got_big = table.lookup(big, big.numel(), resolve, decode, torch.device("cpu"))
        assert torch.equal(got_big, ref[big])
    table.drain_prefetch()


def test_advise_skips_cached_rows(make_table, monkeypatch):
    import os
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("posix_fadvise unavailable on this OS")
    table, _, ref = make_table(1)
    advised = []
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, ln, adv: advised.append((fd, off)))
    # Warm row 5 and row ROWS+7 into cache
    warm = torch.tensor([5, ROWS + 7])
    assert torch.equal(gather_rows(table, warm), ref[warm])
    # Advise 2 cached + 2 uncached + 1 out-of-range
    table.advise([5, 11, ROWS + 7, ROWS + 13, -1])
    assert len(advised) == 2


def test_native_extension_disk_gather_with_cache(tmp_path, monkeypatch):
    # Real DiskTensorHandle + real C++ ext.ngram_gather_start_cpu / ngram_gather_wait_cpu over real files
    from exllamav3.ext import exllamav3_ext as real_ext
    if not hasattr(real_ext, "ngram_gather_start_cpu"):
        pytest.skip("native ngram_gather extension unavailable")
    # Use unpinned staging so this test remains nogpu-safe
    def grow(pin, n, row_words, row_dtype):
        if pin.uids is None or pin.uids.numel() < n or pin.packed.shape[1] != row_words \
                or pin.packed.dtype != row_dtype:
            pin.packed = torch.empty((n, row_words), dtype = row_dtype)
            pin.inverse = torch.empty(n, dtype = torch.int64)
            pin.heads = torch.empty(n, dtype = torch.int32)
            pin.uids = torch.empty(n, dtype = torch.int64)
    monkeypatch.setattr(rt._PinSet, "grow", grow)

    n_shard = 16384
    w = 33  # 66 B/row (matches Qwen4-35B-A3B trellis row size)
    shards = []
    handles = []
    for s in range(2):
        ids = torch.arange(n_shard) + s * n_shard
        d = ((torch.arange(n_shard * w).reshape(n_shard, w) + 37 * s) % 30000).to(torch.int16)
        d[:, 0] = (ids & 0x7FFF).to(torch.int16)
        d[:, 1] = ((ids >> 15) & 0x7FFF).to(torch.int16)
        p = tmp_path / f"shard_{s}.bin"
        p.write_bytes(d.numpy().tobytes())
        shards.append(d)
        handles.append(DiskTensorHandle(
            key = f"s{s}", filename = str(p), abs_offset = 0, shape = [n_shard, w], dtype = torch.int16
        ))
    ref = torch.cat(shards, dim = 0)
    table = rt.RowTable("native_ngram", ["s0", "s1"])
    table._set_stores(handles)
    # 1 MiB cache over ~2.1 MiB table -> forces collisions with real C++ async GatherPool
    cap = table.enable_cache(cache_mb = 1)
    assert 0 < cap < 2 * n_shard
    try:
        rng = np.random.default_rng(7)
        for _ in range(15):
            big = torch.from_numpy(np.sort(rng.choice(2 * n_shard, 2048, replace = False)))
            small = torch.from_numpy(np.sort(rng.choice(2 * n_shard, 12, replace = False)))
            table.prefetch(big, big.numel(), resolve)
            table.prefetch_decode(small, small.numel(), resolve)
            assert torch.equal(table.lookup(small, small.numel(), resolve, decode, torch.device("cpu")), ref[small])
            assert torch.equal(table.lookup(big, big.numel(), resolve, decode, torch.device("cpu")), ref[big])
        # After heavy random traffic, warming a hot batch past the TinyLFU threshold keeps it resident
        hot = torch.tensor([0, 1, 2, n_shard, n_shard + 1])
        for _ in range(4):
            assert torch.equal(table.lookup(hot, hot.numel(), resolve, decode, torch.device("cpu")), ref[hot])
        hits_before = table.cache_stats["hit"]
        misses_before = table.cache_stats["miss"]
        assert torch.equal(table.lookup(hot, hot.numel(), resolve, decode, torch.device("cpu")), ref[hot])
        assert table.cache_stats["hit"] == hits_before + hot.numel()
        assert table.cache_stats["miss"] == misses_before
    finally:
        table.close()
        for h in handles:
            h.close()


def test_tinylfu_scan_resistance_and_lfu_retention(make_table):
    # A small 256 KiB cache (~3.5K slots) warmed with 256 hot rows must keep them resident across a
    # 50K-row one-off cold scan (direct-mapped or LRU would evict >99% of them)
    table, gather, ref = make_table(0)
    cap = table.enable_cache(budget_bytes = 256 * 1024)
    assert 0 < cap < 4096 and not table._rc_direct
    assert table._rc.total_bytes <= 256 * 1024

    hot = torch.arange(0, 256 * 3, 3, dtype = torch.int64)
    for _ in range(8):
        assert torch.equal(gather_rows(table, hot), ref[hot])

    # Cold scan of 50,000 distinct one-off rows (>12x cache capacity)
    cold = torch.arange(2000, 52000, dtype = torch.int64)
    for start in range(0, cold.numel(), 2048):
        batch = cold[start : start + 2048]
        assert torch.equal(gather_rows(table, batch), ref[batch])

    # Hot rows must remain almost entirely resident in cache
    hits_before = table.cache_stats["hit"]
    misses_before = table.cache_stats["miss"]
    assert torch.equal(gather_rows(table, hot), ref[hot])
    hot_hits = table.cache_stats["hit"] - hits_before
    hot_misses = table.cache_stats["miss"] - misses_before
    assert hot_hits + hot_misses == hot.numel()
    assert hot_hits >= int(0.95 * hot.numel()), f"TinyLFU retained only {hot_hits}/{hot.numel()} hot rows"


def test_tinylfu_cms_decay_allows_working_set_shift(make_table):
    # Tiny 16 KiB cache (~200 slots, cms_decay_period ~ 2000 ops): shifting to a brand-new working set B
    # after warming set A must decay A's counts and admit B cleanly
    table, _, ref = make_table(0)
    cap = table.enable_cache(budget_bytes = 16 * 1024)
    assert 64 <= cap <= 512 and not table._rc_direct
    assert table._rc.total_bytes <= 16 * 1024

    hot_a = torch.arange(0, 128, dtype = torch.int64)
    for _ in range(10):
        assert torch.equal(gather_rows(table, hot_a), ref[hot_a])

    # Drive enough hits on working set B to pass multiple CMS halving periods
    hot_b = torch.arange(10000, 10128, dtype = torch.int64)
    for _ in range(30):
        assert torch.equal(gather_rows(table, hot_b), ref[hot_b])

    hits_before = table.cache_stats["hit"]
    assert torch.equal(gather_rows(table, hot_b), ref[hot_b])
    b_hits = table.cache_stats["hit"] - hits_before
    assert b_hits >= int(0.95 * hot_b.numel()), f"Working set B only got {b_hits}/{hot_b.numel()} hits after decay"


def test_ngram_row_cache_64bit_keys_and_budget_bounds():
    # Exercise 64-bit key storage (num_rows > INT32_MAX) directly without allocating a giant table
    from exllamav3.ext import exllamav3_ext as real_ext
    num_rows = (1 << 32) + 100
    row_bytes = 64
    budget = 64 * 1024
    rc = real_ext.NgramRowCache(num_rows, row_bytes, budget)
    assert rc.cap > 0 and not rc.direct
    assert rc.total_bytes <= budget

    ids = torch.tensor([0, (1 << 31) + 7, (1 << 32) + 42], dtype = torch.int64)
    src = torch.arange(ids.numel() * row_bytes, dtype = torch.uint8).reshape(ids.numel(), row_bytes)
    out = torch.empty_like(src)
    miss_idx, miss_uids = rc.lookup(ids, out)
    assert torch.equal(miss_uids, ids)
    rc.commit(miss_idx, miss_uids, src, out)
    assert torch.equal(out, src)

    out2 = torch.zeros_like(src)
    miss_idx2, miss_uids2 = rc.lookup(ids, out2)
    assert miss_uids2.numel() == 0
    assert torch.equal(out2, src)

    # Out-of-range id above 64-bit num_rows must raise IndexError
    with pytest.raises(IndexError):
        rc.lookup(torch.tensor([num_rows], dtype = torch.int64), torch.empty((1, row_bytes), dtype = torch.uint8))
    rc.clear()
    assert rc.cap == 0 and rc.total_bytes == 0


def test_default_ngram_cache_mb_by_platform(monkeypatch):
    import os
    from exllamav3.model.config import InferParams
    monkeypatch.delenv("EXL3_NGRAM_CACHE_MB", raising = False)

    monkeypatch.setattr(os, "name", "posix")
    assert InferParams().ngram_cache_mb == 0
    monkeypatch.setenv("EXL3_NGRAM_CACHE_MB", "512")
    assert InferParams().ngram_cache_mb == 512

    monkeypatch.delenv("EXL3_NGRAM_CACHE_MB", raising = False)
    monkeypatch.setattr(os, "name", "nt")
    assert InferParams().ngram_cache_mb == 256
    monkeypatch.setenv("EXL3_NGRAM_CACHE_MB", "0")
    assert InferParams().ngram_cache_mb == 0
