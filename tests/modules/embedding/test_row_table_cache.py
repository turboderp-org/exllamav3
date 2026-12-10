"""
RowTable RAM cache (EXL3_NGRAM_CACHE_MB) and the async disk-gather handle protocol, on the CPU. The table's shards are
DiskTensorHandles whose "fd" indexes an in-memory tensor of a fake extension, which keeps the native contract that
matters here: ngram_gather_start_cpu returns a one-use handle whose read lands in `out` only when
ngram_gather_wait_cpu consumes it, and a failed wait raises. Every stored row carries its own row id in its first
three columns, so a row returned for the wrong id cannot match by coincidence.
"""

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
        self.starts += 1
        self.jobs[self.starts] = (fd, uids.clone(), base, out)
        return self.starts

    def ngram_gather_wait_cpu(self, handle):
        fd, uids, base, out = self.jobs.pop(handle)
        self.waited.append(handle)
        if handle in self.failures:
            raise self.failures[handle]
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
        assert table.on_disk and (table._rc_keys is not None) == (cache_mb > 0)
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
