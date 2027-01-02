"""
Read-path safety for DiskPageCache (generator/disk_cache.py):
- concurrent eviction of a checkpoint from disk.states while read_state() is reading it from disk
  must not raise KeyError when updating LRU metadata;
- a page file truncated inside its token section (including at 0 bytes or an 8-byte boundary) must be
  rejected and dropped by _read_tokens() / read_page_into() even when slab is None (TP rank without
  local CPU-tier slab);
- a TP promotion whose local read_page_into() fails (e.g. CRC mismatch) must not count as a completed
  page read in metrics when the rank markers finish.
"""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.disk_cache import DiskPageCache
from testlib.cache import FakeCacheLayer, phash

pytestmark = pytest.mark.nogpu


@pytest.fixture(autouse = True)
def inference_mode():
    with torch.inference_mode():
        yield


class _FakePageTier:
    def __init__(self, tensors, tp_groups = None):
        self.tp_groups = tp_groups or []
        self.max_slots = 4
        self.segments = []
        offset = 0
        for t in tensors:
            self.segments.append((t, offset, tuple(t.shape), t.dtype))
            offset += t.numel() * t.element_size()
        self.slab_size = offset
        self._slabs = {}

    def __contains__(self, phash):
        return False

    def slab_view(self, slot):
        return self._slabs.get(slot)


class _ImmediateMarkerTPModel:
    """Fake TP model whose ranks complete mp_disk_read immediately by writing marker files."""

    loaded_tp = True
    active_devices = [1]

    def tp_worker_dispatch_wait_multi(self, devices, fn, args, dev_args = None):
        name = getattr(fn, "__name__", "")
        if name == "mp_disk_layout":
            (cache_ids,) = args
            return [[{
                "cache_id": cid,
                "key": None,
                "idx": 0,
                "rows": 4 * 32,
                "canonical_row_bytes": 4 * 8 * 2,
                "dtype": "half",
            } for cid in cache_ids] for _ in devices]
        if name == "mp_disk_set_layout":
            return [None for _ in devices]
        raise NotImplementedError(name)

    def tp_dispatch_all(self, fn, args):
        name = getattr(fn, "__name__", "")
        if name in ("mp_disk_read", "mp_disk_write"):
            _slot, path, _offset = args
            for dev in self.active_devices:
                with open(f"{path}.d{dev}", "wb") as f:
                    f.write(b"ok")


def _build_disk(tmp_path, *, with_slab = False, with_tp = False):
    k = torch.zeros((4, 32, 4, 8), dtype = torch.half)
    cache = SimpleNamespace(layers = {0: FakeCacheLayer([k])})
    tp_groups = []
    if with_tp:
        tp_groups = [(_ImmediateMarkerTPModel(), [id(cache)])]
    tier = _FakePageTier([k], tp_groups = tp_groups)
    if with_slab:
        tier._slabs[0] = torch.zeros((tier.slab_size,), dtype = torch.uint8)
    disk = DiskPageCache(str(tmp_path), [cache], tier, 1 << 30,
                         fingerprint = "read-safety", min_state_distance = 0)
    return disk, tier


def test_read_state_survives_concurrent_eviction_during_disk_read(tmp_path, monkeypatch):
    """If the background writer evicts a checkpoint while read_state() is reading its file,
    read_state() must return the loaded checkpoint instead of crashing with KeyError on _touch()."""
    disk, _ = _build_disk(tmp_path)
    try:
        h = phash(1)
        stashed = {
            "position": 32,
            "checkpoint_size": 1 << 16,
            "target": {"conv": torch.arange(16, dtype = torch.half)},
        }
        assert disk.write_state(h, stashed, force = True)
        disk.flush()
        assert h in disk.states

        orig_read_header = disk._read_state_header
        evicted = False

        def evict_during_read(path):
            nonlocal evicted
            meta = orig_read_header(path)
            if not evicted:
                evicted = True
                with disk._lock:
                    disk._drop("state", h)
            return meta

        monkeypatch.setattr(disk, "_read_state_header", evict_during_read)

        loaded = disk.read_state(h)
        assert evicted
        assert loaded is not None
        assert loaded["position"] == 32
        assert torch.equal(loaded["target"]["conv"], stashed["target"]["conv"])
        assert h not in disk.states
    finally:
        disk.close()


def test_read_page_into_rejects_page_truncated_in_tokens_section(tmp_path):
    """A .kv page file truncated at 0 bytes or an 8-byte boundary inside the tokens section must
    be rejected and dropped even when slab is None (TP rank without a slab)."""
    for tag, trunc_bytes in [(10, 0), (11, 16)]:
        disk, _ = _build_disk(tmp_path / f"case_{tag}")
        try:
            h = phash(tag)
            full_tokens = torch.full((PAGE_SIZE,), tag, dtype = torch.long)
            assert disk.write_page(h, None, full_tokens, slot = 0, events = [])
            disk.flush()
            assert h in disk.pages

            page_path = disk._page_path(h)
            meta = disk._read_page_header(page_path)
            assert meta is not None
            data_offset = meta["data_offset"]
            orig_tokens_len = meta["tokens_len"]

            # Rewrite the file with a valid header whose declared tokens_len is truncated
            # at a multiple of 8 bytes (0 or 16 bytes), matching a truncated write on disk.
            raw = open(page_path, "rb").read()
            truncated = raw[:data_offset + trunc_bytes]
            with open(page_path, "wb") as f:
                f.write(truncated)

            tokens = disk.read_page_into(h, None)
            assert tokens is None, f"expected None for {trunc_bytes}/{orig_tokens_len}-byte truncated tokens, got shape {None if tokens is None else tuple(tokens.shape)}"
            assert h not in disk.pages
            assert disk.metrics["page_reads"] == 0
        finally:
            disk.close()


def test_tp_promotion_failed_local_read_does_not_increment_page_reads(tmp_path):
    """When TP submit_promotion uses a local slab and read_page_into() rejects the page,
    _poll_tp_waits() must not count the failed promotion in page_reads or page_read_bytes."""
    disk, tier = _build_disk(tmp_path, with_slab = True, with_tp = True)
    try:
        h = phash(20)
        full_tokens = torch.full((PAGE_SIZE,), 20, dtype = torch.long)
        assert disk.write_page(h, None, full_tokens, slot = 0, events = [])
        disk.flush()
        assert h in disk.pages

        # Truncate the on-disk image section so local read_page_into() fails with short read.
        page_path = disk._page_path(h)
        meta = disk._read_page_header(page_path)
        assert meta is not None
        with open(page_path, "r+b") as f:
            f.truncate(meta["data_offset"] + meta["tokens_len"] + 16)

        results = []
        disk.submit_promotion(h, 0, lambda t: results.append(t))
        disk.flush()

        assert results == [None]
        assert h not in disk.pages
        assert disk.metrics["page_reads"] == 0
        assert disk.metrics["page_read_bytes"] == 0
    finally:
        disk.close()
