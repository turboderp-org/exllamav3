"""
CPUPageCache (generator/cpu_cache.py), the pinned host tier behind the paged KV cache: eviction under a protect
set larger than the order-rebuild interval must terminate without taking a protected page, the tier must
release its pinned arena and the GPU cache tensors when closed or dropped, occupy exactly its budget outside
torch's host allocator, and round-trip every slot bit-exactly through pinned views.

The eviction policy is plain host-side bookkeeping over the slot table, so it is driven directly with a
stand-in cache (testlib.cache): one paged tensor on the test device gives the tier a slot size and something
to copy. Pages carry a distinct fill value, checked against what comes back.
"""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from exllamav3.generator.cpu_cache import CPUPageCache
from testlib.cache import FakeCacheLayer, page, phash

NUM_PAGES = 8


@pytest.fixture(autouse = True)
def inference_mode():
    # The generator drives the tier under inference mode, and the slabs the background thread pins are
    # inference tensors; writing to them outside the mode is a RuntimeError
    with torch.inference_mode():
        yield


def build(slots, device):
    tensor = torch.zeros((NUM_PAGES, 64), dtype = torch.float16, device = device)
    cache_obj = SimpleNamespace(layers = {0: FakeCacheLayer([tensor, None])})
    cache = CPUPageCache([cache_obj], slots * 4096)
    assert cache.max_slots == slots
    return cache


def test_a_large_protect_set_does_not_livelock_a_full_cache(device):
    # A restore protects every page of the chain it is bringing back. When that set is larger than the eviction
    # order's rebuild interval, _evict_one used to defer a page, hit the rebuild threshold, forget it had
    # deferred anything, and start over -- spinning on the GIL forever with the GPU idle. At the interval's
    # floor of 64 pages, any prompt over ~16k tokens is enough once the tier is full.
    slots = 200
    cache = build(slots, device)

    for tag in range(slots):
        cache.store(page(tag, tag % NUM_PAGES), serial = tag)
    assert len(cache.entries) == slots, "test needs a saturated cache to be meaningful"

    # Larger than _order_rebuild, which is what made the deferral counter reset before it could terminate
    protect = {phash(tag) for tag in range(slots)}
    assert len(protect) > cache._order_rebuild

    # Everything is protected, so the policy has to give up and take one anyway rather than spin
    slot = cache._evict_one(protect)

    assert 0 <= slot < slots
    assert len(cache.entries) == slots - 1
    assert cache.metrics["evictions"] == 1


def test_a_large_protect_set_does_not_claim_protected_pages(device):
    # The counterpart of the livelock test: the protect set again outlasts the rebuild interval, but this time
    # unprotected entries exist behind the protected run. The loop must walk past the whole run and take one of
    # those -- not trip the rebuild threshold on deferrals and eventually give up on a page the restore in
    # progress is about to fetch.
    slots = 400
    n_protect = 300
    cache = build(slots, device)

    # The protected chain is oldest (lowest serials), so the eviction order leads with it
    prev = None
    for tag in range(n_protect):
        cache.store(page(tag, tag % NUM_PAGES, prev), serial = tag)
        prev = phash(tag)
    for tag in range(n_protect, slots):
        cache.store(page(tag, tag % NUM_PAGES), serial = tag)
    assert len(cache.entries) == slots

    protect = {phash(tag) for tag in range(n_protect)}
    assert len(protect) > cache._order_rebuild

    cache._evict_one(protect)

    assert all(h in cache.entries for h in protect), "evicted a page the allocation in progress claimed"
    assert len(cache.entries) == slots - 1
    assert cache.metrics["evictions"] == 1


def test_dropped_tier_releases_cache_tensors_and_arena(device):
    # A tier dropped without close() (the Generator going away) must not keep the GPU cache tensors in its
    # segment table or its pinned arena alive
    cache = build(8, device)
    cache.store(page(1, 0), serial = 1)
    tensor = cache.segments[0][0]
    unregister = cache.arena._unregister
    ref_cache, ref_tensor, ref_arena = weakref.ref(cache), weakref.ref(tensor), weakref.ref(cache.arena)
    del cache, tensor
    gc.collect()
    assert ref_cache() is None, "tier kept alive after its last reference was dropped"
    assert ref_tensor() is None, "GPU cache tensor kept alive by a dropped tier"
    assert ref_arena() is None and not unregister.alive, "arena still locked after the tier was collected"


def test_close_releases_arena(device):
    cache = build(8, device)
    cache.store(page(1, 0), serial = 1)
    arena = cache.arena
    cache.close()
    assert arena.map is None and not arena.pinned
    assert cache.arena is None and not cache.slot_views and not cache.segments and not cache.entries


def test_tier_occupies_exactly_its_budget(device):
    # The slabs are slices of one registered arena. Pinned tensors from torch's allocator would each be
    # rounded up to a power of two (and kept by it after the tier is gone), so none may come from there
    torch._C._host_emptyCache()
    before = torch.cuda.host_memory_stats()["allocated_bytes.current"]
    tensor = torch.zeros((NUM_PAGES, 1536 + 64), dtype = torch.float16, device = device)   # 3200-byte pages
    cache = CPUPageCache([SimpleNamespace(layers = {0: FakeCacheLayer([tensor, None])})], 5 * 4096)
    assert cache.arena.size == cache.max_slots * cache.slab_size == 5 * 4096
    for i in range(cache.max_slots + 2):   # past the budget: slots are recycled, never added
        cache.store(page(i + 1, i % NUM_PAGES), serial = i + 1)
    assert len(cache.slot_views) == cache.max_slots
    assert torch.cuda.host_memory_stats()["allocated_bytes.current"] == before
    cache.close()


def test_slots_are_pinned_and_round_trip(device):
    # Views into the arena must take the asynchronous copy path, and every slot must come back intact
    tensor = torch.zeros((NUM_PAGES, 64), dtype = torch.float16, device = device)
    cache = CPUPageCache([SimpleNamespace(layers = {0: FakeCacheLayer([tensor, None])})], NUM_PAGES * 4096)
    for i in range(NUM_PAGES):
        tensor[i] = i + 1
        cache.store(page(i + 1, i), serial = i + 1)
    assert cache.arena.pinned and all(v.is_pinned() for views in cache.slot_views for v in views)
    tensor.zero_()
    for i in range(NUM_PAGES):
        cache.fetch(page(i + 1, i).phash, NUM_PAGES - 1 - i, serial = 100 + i)
    torch.cuda.synchronize(device)
    assert torch.equal(tensor[:, 0].cpu(), torch.arange(NUM_PAGES, 0, -1, dtype = torch.float16))
    cache.close()


class _UnsubmittableDisk:
    """Disk tier stand-in that has every page but fails to queue the read"""
    def has_page(self, phash):
        return True

    def page_prev_hash(self, phash):
        return None

    def submit_promotion(self, phash, slot, done, events):
        raise RuntimeError("submit failed")


def test_a_promotion_that_cannot_be_submitted_does_not_block_fetch(device):
    # begin_promote() registers the entry with a pending event before it queues the disk read. When queuing
    # raised (under TP: a dispatch error on the output rank), nothing ever set the event, and the next fetch() of
    # the page, from a later job with the same prefix, waited on it forever with the generator stalled. The entry
    # must end up failed instead, so fetch() drops it and the page is prefilled
    cache = build(8, device)
    cache.disk_tier = _UnsubmittableDisk()
    h = phash(1)
    with pytest.raises(RuntimeError, match = "submit failed"):
        cache.begin_promote(h, serial = 1)
    e = cache.entries[h]
    assert e["pending"].is_set() and e["failed"]
    assert cache.fetch(h, 0, serial = 2) is None
    assert h not in cache.entries
