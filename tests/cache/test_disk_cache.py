"""
DiskPageCache (generator/disk_cache.py), the persistent tier behind the CPU page tier: pages written through
from the CPU tier must come back bit-exact in a fresh tier (a new process in effect), the chain metadata the
resumability walk needs must survive with them, multimodal pages must never be written, the directory must
stay within its budget by the tree policy, checkpoints must round-trip through pooled buffers with their
container structure intact, a stash whose write is still queued must not return its buffers to the pool, and
a fingerprint mismatch must land in a different directory.

Driven with the stand-in cache of testlib.cache, as the CPU tier tests are: one paged tensor gives the tiers a
slot size and something to copy. The fingerprint is overridden so no model is needed.
"""

import errno
import os
import shutil
import time
from types import SimpleNamespace

import pytest
import torch

from exllamav3.cache.recurrent import host_pool
from exllamav3.generator.cpu_cache import CPUPageCache
from exllamav3.generator.disk_cache import DiskPageCache
from exllamav3.tokenizer.mm_embedding import FIRST_MM_EMBEDDING_INDEX
from testlib.cache import FakeCacheLayer, page, phash, PAGE_SIZE

NUM_PAGES = 8


@pytest.fixture(autouse = True)
def inference_mode():
    with torch.inference_mode():
        yield


def build(slots, device, root, disk_size = 1 << 30, fingerprint = "test", width = 64):
    tensor = torch.zeros((NUM_PAGES, width), dtype = torch.float16, device = device)
    cache_obj = SimpleNamespace(layers = {0: FakeCacheLayer([tensor, None])})
    tier = CPUPageCache([cache_obj], slots * max(4096, width * 2))
    # Checkpoint spacing off unless a test sets it: the small positions used here would otherwise be refused
    disk = DiskPageCache(str(root), [cache_obj], tier, disk_size, fingerprint = fingerprint, min_state_distance = 0)
    tier.attach_disk(disk)
    return tier, disk, tensor


def fill(tensor, page_index, value):
    tensor[page_index].fill_(value)


def test_pages_round_trip_through_a_fresh_tier(device, tmp_path):
    tier, disk, tensor = build(4, device, tmp_path)
    prev = None
    for tag in range(1, 4):
        fill(tensor, tag, float(tag))
        tier.store(page(tag, tag, prev), serial = tag)
        prev = phash(tag)
    disk.flush()
    assert disk.metrics["page_writes"] == 3 and len(disk) == 3
    assert not disk.pending_pages
    disk.close()
    tier.close()

    # A new process: nothing in VRAM or RAM, everything on disk
    tier2, disk2, tensor2 = build(4, device, tmp_path)
    assert len(disk2) == 3
    assert disk2.page_prev_hash(phash(2)) == phash(1) and disk2.page_prev_hash(phash(1)) is None
    for tag in range(1, 4):
        e = tier2.promote(phash(tag), serial = 10 + tag)
        assert e is not None and torch.equal(e["tokens"], torch.full((PAGE_SIZE,), tag, dtype = torch.long))
        tier2.fetch(phash(tag), 0, serial = 10 + tag)
        torch.cuda.synchronize()
        assert torch.all(tensor2[0] == float(tag)), f"page {tag} did not restore bit-exact from disk"
    assert tier2.metrics["promotions"] == 3 and disk2.metrics["page_reads"] == 3
    disk2.close()
    tier2.close()


def test_prefetch_promotes_asynchronously_and_fetch_waits(device, tmp_path):
    tier, disk, tensor = build(8, device, tmp_path)
    for tag in range(1, 6):
        fill(tensor, tag, float(tag))
        tier.store(page(tag, tag), serial = tag)
    disk.flush()
    tier.close()
    disk.close()

    tier2, disk2, tensor2 = build(8, device, tmp_path)
    disk2.prefetch([phash(t) for t in range(1, 6)], serial = 1)
    # Entries exist from the moment the read is queued, pending or not; the prefetch stops at its in-flight
    # bound and the allocation promotes the rest itself
    queued = sum(phash(t) in tier2 for t in range(1, 6))
    assert 2 <= queued <= 5
    for tag in range(1, 6):
        if phash(tag) not in tier2:
            assert tier2.promote(phash(tag), serial = 20) is not None
        e = tier2.fetch(phash(tag), 0, serial = 20)
        assert e is not None and e["pending"].is_set()
        torch.cuda.synchronize()
        assert torch.all(tensor2[0] == float(tag))
    disk2.close()
    tier2.close()


def test_a_slot_with_a_queued_write_is_not_recycled(device, tmp_path):
    # Two slots, writer paused: the second store would have to evict the first, whose write is still queued
    tier, disk, tensor = build(2, device, tmp_path)
    tier.max_slots = 1     # force eviction on the second store
    with disk._cv:
        disk._queue.append(("block",))      # unknown op: the writer logs an error and moves on, but first...
    tier.store(page(1, 1), serial = 1)
    assert phash(1) in disk.pending_pages
    # Eviction must not hand out slot 0 while its write is pending: it waits for the flush instead
    tier.store(page(2, 2), serial = 2)
    assert phash(1) not in disk.pending_pages, "store returned before the pending write completed"
    disk.flush()
    assert disk.has_page(phash(1)) and disk.has_page(phash(2))
    disk.close()
    tier.close()


def test_multimodal_chains_are_not_written(device, tmp_path):
    # A sequence flags every page from the first one whose chain holds a placeholder id (the image page and all
    # text pages behind it): placeholder ids start again in each process, so after a restart a different image
    # can give those pages the same hashes. They stay in the in-process tiers only.
    from exllamav3.constants import PAGE_SIZE as REAL_PAGE_SIZE      # the page table's, not testlib's small one
    from exllamav3.generator.pagetable import Sequence
    ids = torch.zeros((1, 5 * REAL_PAGE_SIZE), dtype = torch.long)
    ids[0, 2 * REAL_PAGE_SIZE + 3] = FIRST_MM_EMBEDDING_INDEX + 7
    assert Sequence(ids, ids).mm_first_page == 2
    assert Sequence(ids, torch.zeros_like(ids)).mm_first_page is None

    tier, disk, tensor = build(8, device, tmp_path)
    tier.store(page(1, 1), serial = 1)
    image = page(2, 2, phash(1))._replace(persistable = False)
    image.sequence[3] = FIRST_MM_EMBEDDING_INDEX + 7
    tier.store(image, serial = 2)
    tier.store(page(3, 3, phash(2))._replace(persistable = False), serial = 3)
    disk.flush()
    assert disk.has_page(phash(1)) and not disk.has_page(phash(2)) and not disk.has_page(phash(3))
    assert disk.metrics["skipped_mm"] == 2
    assert phash(2) in tier and phash(3) in tier     # still perfectly good CPU-tier entries
    disk.close()
    tier.close()


def test_budget_evicts_tail_first_oldest_root_first(device, tmp_path):
    tier, disk, tensor = build(16, device, tmp_path)
    page_bytes = disk.image_size + 512
    # Room for about six pages: two chains of four would overflow by two
    disk.max_size = 6 * page_bytes
    prev = None
    for tag in range(1, 5):                 # chain A, older
        tier.store(page(tag, tag % NUM_PAGES, prev), serial = tag)
        prev = phash(tag)
    disk.flush()
    prev = None
    for tag in range(11, 15):               # chain B, newer
        tier.store(page(tag, tag % NUM_PAGES, prev), serial = tag)
        prev = phash(tag)
    disk.flush()
    assert disk.total_size <= disk.max_size
    kept = {h for h in disk.pages}
    # Chain B intact; chain A lost its tail, never its root
    assert all(phash(t) in kept for t in range(11, 15))
    assert phash(1) in kept
    assert phash(4) not in kept
    disk.close()
    tier.close()


def test_state_round_trip_and_deferred_release(device, tmp_path):
    tier, disk, tensor = build(4, device, tmp_path)
    stashed = {
        "position": 2048,
        "checkpoint_size": 4096,
        "layer.a": (torch.arange(16, dtype = torch.float32).reshape(1, 16), torch.ones(4, 3, dtype = torch.bfloat16)),
        "layer.b": [torch.full((8,), 3.0), torch.full((2, 2), 5.0)],
        "layer.c": torch.full((5,), 9, dtype = torch.int32),
    }
    key = phash(7)
    released = []
    disk.write_state(key, stashed)
    assert disk.has_state(key)
    # Released before the write is done: must be deferred, not run
    disk.release_after_write(stashed, lambda s: released.append(s))
    disk.flush()
    disk.drain_deferred_releases()
    assert released == [stashed], "release did not run after the write completed"
    disk.close()
    tier.close()

    tier2, disk2, _ = build(4, device, tmp_path)
    assert disk2.has_state(key)
    back = disk2.read_state(key)
    assert back["position"] == 2048 and back["checkpoint_size"] == 4096
    assert isinstance(back["layer.a"], tuple) and isinstance(back["layer.b"], list)
    for k in ("layer.a", "layer.b"):
        for a, b in zip(stashed[k], back[k]):
            assert a.dtype == b.dtype and torch.equal(a, b)
    assert torch.equal(stashed["layer.c"], back["layer.c"])
    # Buffers came from the stash pool so RecurrentCache can give them back
    host_pool.give(back)
    assert host_pool.free
    disk2.close()
    tier2.close()


def test_fingerprint_selects_the_directory(device, tmp_path):
    tier, disk, _ = build(4, device, tmp_path, fingerprint = "aaaa")
    tier2, disk2, _ = build(4, device, tmp_path, fingerprint = "bbbb")
    assert disk.dir != disk2.dir and os.path.isdir(disk.dir) and os.path.isdir(disk2.dir)
    for d in (disk, disk2):
        with open(os.path.join(d.dir, "manifest.json")) as f:
            assert f.read().count(d.fingerprint) >= 1
    disk.close(); tier.close(); disk2.close(); tier2.close()


def test_index_is_rebuilt_from_files(device, tmp_path):
    tier, disk, tensor = build(4, device, tmp_path)
    for tag in range(1, 3):
        tier.store(page(tag, tag), serial = tag)
    disk.flush()
    disk.close()
    tier.close()
    os.remove(os.path.join(disk.dir, "index.sqlite"))
    tier2, disk2, _ = build(4, device, tmp_path)
    assert len(disk2) == 2 and disk2.has_page(phash(1)) and disk2.has_page(phash(2))
    disk2.close()
    tier2.close()


def test_pages_and_checkpoints_of_another_process_are_adopted_without_a_reopen(device, tmp_path):
    # Two tiers open on one directory, as two processes sharing a root. What the first writes after the second
    # opened is found by the hashes of a coming allocation: the pages, their chain metadata and the checkpoint
    # they anchor; a hash not asked for stays unknown, and the adopted pages restore like any other
    tier_a, disk_a, tensor_a = build(8, device, tmp_path)
    tier_b, disk_b, tensor_b = build(8, device, tmp_path)
    for tag in range(1, 4):
        fill(tensor_a, tag, float(tag))
        tier_a.store(page(tag, tag, prev = phash(tag - 1) if tag > 1 else None), serial = tag)
    stashed = {"position": 96, "checkpoint_size": 4096, "layer.a": torch.full((8,), 2.0)}
    disk_a.write_state(phash(3), stashed)
    disk_a.flush()
    assert not disk_b.has_page(phash(1)) and not disk_b.has_state(phash(3))

    disk_b.prefetch([phash(1), phash(2)], serial = 1)
    assert disk_b.has_page(phash(1)) and disk_b.has_page(phash(2)) and not disk_b.has_page(phash(3))
    assert disk_b.page_prev_hash(phash(2)) == phash(1) and disk_b.chain_prev(phash(2)) == phash(1)
    assert disk_b.metrics["pages_adopted"] == 2 and disk_b.metrics["states_adopted"] == 0
    assert disk_b.total_size == disk_a.pages[phash(1)]["size"] + disk_a.pages[phash(2)]["size"]
    for tag in (1, 2):
        if phash(tag) not in tier_b:
            assert tier_b.promote(phash(tag), serial = 20) is not None
        e = tier_b.fetch(phash(tag), 0, serial = 20)
        assert e is not None and e["pending"].is_set()
        torch.cuda.synchronize()
        assert torch.all(tensor_b[0] == float(tag))

    disk_b.prefetch([phash(3)], serial = 2)
    assert disk_b.has_page(phash(3)) and disk_b.has_state(phash(3))
    assert disk_b.metrics["states_adopted"] == 1
    back = disk_b.read_state(phash(3))
    assert back["position"] == 96 and torch.equal(back["layer.a"], stashed["layer.a"])
    host_pool.give(back)
    # Asking again finds nothing new
    assert disk_b.adopt([phash(1), phash(2), phash(3)]) == 0
    for disk, tier in ((disk_a, tier_a), (disk_b, tier_b)):
        disk.close()
        tier.close()


def test_root_budget_evicts_least_recently_used_sibling_directories(device, tmp_path):
    # Three configurations share one root. The budget is the root's; the newest open removes the oldest
    # sibling whole and keeps the one used more recently
    tier_a, disk_a, _ = build(8, device, tmp_path, disk_size = 1 << 40, fingerprint = "aaaa")
    for tag in range(1, 5):
        tier_a.store(page(tag, tag), serial = tag)
    disk_a.flush(); size_a = disk_a.total_size; disk_a.close(); tier_a.close()
    os.utime(os.path.join(disk_a.dir, "index.sqlite"), (1, 1))     # used long ago

    tier_b, disk_b, _ = build(8, device, tmp_path, disk_size = 1 << 40, fingerprint = "bbbb")
    for tag in range(1, 5):
        tier_b.store(page(tag, tag), serial = tag)
    disk_b.flush(); size_b = disk_b.total_size; disk_b.close(); tier_b.close()
    dir_size_b = DiskPageCache._dir_size(disk_b.dir)      # pages plus the index files, which count too

    # Room for about two directories' worth of pages, not three
    tier_c, disk_c, _ = build(8, device, tmp_path, disk_size = size_a + size_b + size_b // 2, fingerprint = "cccc")
    assert not os.path.isdir(disk_a.dir), "oldest sibling should have been removed"
    assert os.path.isdir(disk_b.dir), "more recently used sibling should survive"
    assert disk_c.max_size == disk_c.root_size - dir_size_b
    assert disk_c.metrics["dirs_evicted"] == 1
    disk_c.close(); tier_c.close()


def test_a_full_disk_pauses_writes_and_frees_the_slots(device, tmp_path, monkeypatch):
    tier, disk, tensor = build(4, device, tmp_path)
    tier.store(page(1, 1), serial = 1)
    disk.flush()
    assert disk.has_page(phash(1))
    size_before = disk.total_size

    # Every later write hits a full disk
    def no_space(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(DiskPageCache, "_do_write_page", no_space)
    monkeypatch.setattr(DiskPageCache, "_do_write_state", no_space)
    for tag in range(2, 5):
        tier.store(page(tag, tag), serial = tag)
    disk.write_state(phash(9), {"position": 256, "checkpoint_size": 64, "x": torch.ones(16)})
    disk.flush()

    # Paused, not disabled: space comes back when files are removed
    assert not disk.write_disabled and disk._space_pause_until > 0 and disk.metrics["write_errors"] >= 1
    assert not disk.pending_pages and not disk.pending_states, "failed writes left slots or stashes pinned"
    assert disk.total_size == size_before, "reservations of failed writes were not rolled back"
    assert not any(n.endswith(".tmp") for _, _, names in os.walk(disk.dir) for n in names)
    # During the pause nothing is queued, the higher tiers are untouched
    assert disk.write_page(phash(6), None, torch.zeros(PAGE_SIZE, dtype = torch.long), 0, []) is False
    assert all(phash(t) in tier for t in range(1, 5))

    # The disk has space again and the pause is over: writes start again
    monkeypatch.undo()
    disk._space_pause_until = 0.0
    tier.store(page(7, 7), serial = 7)
    disk.flush()
    assert disk.has_page(phash(7))
    tier.close()
    disk.close()
    tier2, disk2, tensor2 = build(4, device, tmp_path)
    assert tier2.promote(phash(1), serial = 5) is not None
    disk2.close()
    tier2.close()


def test_no_writes_below_min_free(device, tmp_path):
    tier, disk, tensor = build(4, device, tmp_path)
    disk.min_free = 1 << 62
    disk._space_checked = 0.0
    tier.store(page(1, 1), serial = 1)
    disk.flush()
    assert not disk.has_page(phash(1)) and disk.metrics["skipped_low_space"] >= 1 and not disk.write_disabled
    disk.min_free = 0
    disk._space_checked = 0.0
    tier.store(page(2, 2), serial = 2)
    disk.flush()
    assert disk.has_page(phash(2))
    disk.close()
    tier.close()


def _fake_disk_usage(free, total):
    return SimpleNamespace(free = free, total = total, used = total - free)


@pytest.mark.parametrize("total, expected_min_free", [
    (100 * 2**30, 2 * 2**30),        # 2% of the file system
    (1000 * 2**30, 16 * 2**30),      # capped at 16 GiB
])
def test_opens_where_statvfs_does_not_exist(monkeypatch, device, tmp_path, total, expected_min_free):
    """os.statvfs is POSIX-only, so on Windows the tier must still open and take its default free-space
    margin from the cross-platform query rather than aborting the model load"""
    monkeypatch.delattr(os, "statvfs", raising = False)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _fake_disk_usage(4 * 2**30, total))
    tier, disk, tensor = build(4, device, tmp_path)
    assert disk.min_free == expected_min_free
    disk.close()
    tier.close()


def test_no_writes_below_min_free_where_statvfs_does_not_exist(monkeypatch, device, tmp_path):
    monkeypatch.delattr(os, "statvfs", raising = False)
    usage = _fake_disk_usage(4 * 2**30, 100 * 2**30)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage)
    tier, disk, tensor = build(4, device, tmp_path)
    disk.min_free = 8 * 2**30        # more than the 4 GiB the stub reports free
    disk._space_checked = 0.0
    tier.store(page(1, 1), serial = 1)
    disk.flush()
    assert not disk.has_page(phash(1)) and disk.metrics["skipped_low_space"] >= 1
    usage.free = 16 * 2**30          # space came back
    disk._space_checked = 0.0
    tier.store(page(2, 2), serial = 2)
    disk.flush()
    assert disk.has_page(phash(2))
    disk.close()
    tier.close()


def test_checkpoints_follow_their_pages_and_are_pruned_by_spacing(device, tmp_path):
    tier, disk, tensor = build(16, device, tmp_path)

    def state(pos):
        return {"position": pos, "checkpoint_size": 64, "x": torch.full((16,), float(pos))}

    # The user's example: one chain of 36 pages (9216 tokens at PAGE_SIZE 256 in the real tier; here the
    # positions are what matter), checkpoints at 768, 2048, 2560, 4096, 4352, 9216 anchored on pages.
    # Written with spacing off, so the prune has something to decide
    disk.min_state_distance = 0
    positions = {3: 768, 8: 2048, 10: 2560, 16: 4096, 17: 4352, 36: 9216}
    # A candidate offered before its page exists is held, not written; it is written once the page lands
    held = state(768)
    assert disk.note_state(phash(3), held)
    assert phash(3) in disk.state_candidates and not disk.has_state(phash(3))
    prev = None
    for tag in range(1, 37):
        tier.store(page(tag, tag % NUM_PAGES, prev), serial = tag)
        prev = phash(tag)
        if tag in positions and tag != 3:
            assert disk.note_state(phash(tag), state(positions[tag]))
    disk.flush()
    disk.drain_ready_states()
    disk.flush()
    assert disk.has_state(phash(3)), "candidate not written after its page was published"
    assert all(disk.has_state(phash(t)) for t in positions)
    # An orphan: a checkpoint whose page is not on disk
    assert disk.write_state(phash(99), state(5000))
    disk.flush()

    disk.min_state_distance = 4096
    dropped = disk.prune_states()
    kept = sorted(positions[t] for t in positions if disk.has_state(phash(t)))
    # Counted from the root: 768, 2048, 2560 are within the first interval, 4096 is the first kept, 4352 is
    # too close behind it, 9216 is the next; the same answer for every leaf through this prefix
    assert kept == [4096, 9216], f"kept {kept}"
    assert not disk.has_state(phash(99)) and dropped == 5

    # The same rule at write time: offered again, the pruned positions are refused outright and a new one
    # far enough past 9216 is taken
    for tag in (3, 8, 10, 17):
        assert not disk.note_state(phash(tag), state(positions[tag]))
    tier.store(page(60, 4, phash(36)), serial = 60)
    assert disk.note_state(phash(60), state(9216 + 4096))
    disk.flush()
    disk.drain_ready_states()
    disk.flush()
    assert disk.has_state(phash(60)) and len(disk.states) == 3
    disk.close()
    tier.close()


def test_candidate_dropped_when_released_before_its_page(device, tmp_path):
    tier, disk, tensor = build(4, device, tmp_path)
    released = []
    st = {"position": 256, "checkpoint_size": 64, "x": torch.ones(8)}
    assert disk.note_state(phash(5), st)
    disk.release_after_write(st, lambda s: released.append(s))
    assert released == [st] and phash(5) not in disk.state_candidates and not disk.has_state(phash(5))
    assert disk.metrics["state_candidates_dropped"] == 1
    disk.close()
    tier.close()


def test_open_discards_leftovers_of_interrupted_transfers(device, tmp_path):
    tier, disk, _ = build(4, device, tmp_path)
    tier.store(page(1, 1), serial = 1)
    disk.write_state(phash(2), {"position": 256, "checkpoint_size": 64, "x": torch.ones(8)})
    disk.flush()
    disk.close()
    tier.close()
    # What a process killed mid-write leaves behind: partial temp files and rank markers, in both directories.
    # They are old. A new temporary file can belong to a write of an other process and must stay
    def leftover(path, old = True):
        open(path, "w").close()
        if old:
            os.utime(path, (1, 1))
    h = phash(7).hex()
    for name in (f"{h}.rs.123.tmp", f"{h}.rs.123.tmp.d0", f"{h}.rs.123.tmp.d1.err", "junk"):
        leftover(os.path.join(disk.states_dir, name))
    pdir = os.path.join(disk.pages_dir, phash(7)[:1].hex())
    os.makedirs(pdir, exist_ok = True)
    for name in (f"{h}.kv.123.tmp", f"{h}.kv.123.tmp.d0", "junk"):
        leftover(os.path.join(pdir, name))
    fresh = os.path.join(pdir, f"{h}.kv.456.tmp")
    leftover(fresh, old = False)

    tier2, disk2, _ = build(4, device, tmp_path)
    assert disk2.has_page(phash(1)) and disk2.has_state(phash(2))
    assert sorted(os.listdir(disk2.states_dir)) == [phash(2).hex() + ".rs"]
    assert [n for n in os.listdir(pdir) if not n.endswith(".kv")] == [os.path.basename(fresh)]
    disk2.close()
    tier2.close()


def test_unreadable_checkpoint_falls_back_to_a_lower_one():
    # has() also counts checkpoints on disk, and a disk read can fail. Then the allocation must use the next
    # lower checkpoint, and not stop with an assertion error.
    from exllamav3.constants import PAGE_SIZE      # the real page size, not the small one of testlib
    from exllamav3.generator.pagetable import Sequence
    hashes = [bytes([i]) * 16 for i in range(6)]

    class Recurrent:
        good = {hashes[1]: {"position": 2 * PAGE_SIZE}}
        def has(self, h):
            return h in (hashes[1], hashes[3])        # the checkpoint at page 3 is on disk, but damaged
        def get_stashed(self, h):
            return self.good.get(h)

    class Table:
        metrics = {"alloc_cached_pages": 0, "alloc_kv_only_pages": 0}
        def allocate_pages(self, page_hashes, new_unique_pages, recurrent_pages, protected, restore_limit, salt_hash = None):
            assert recurrent_pages == [1, 3]
            self.metrics["alloc_cached_pages"] += 4
            return [SimpleNamespace(page_index = i) for i in range(6)], 4 * PAGE_SIZE, 4, 0

    seq = Sequence.__new__(Sequence)
    seq.page_hashes = hashes
    seq.max_cached_pages = None
    seq.mm_first_page = None
    seq.new_unique_pages = 0
    seq.salt_hash = None
    table = Table()
    _, cached_pages, _, stashed = seq.allocate_pages(table, Recurrent())
    assert cached_pages == 2 and seq.kv_position == 2 * PAGE_SIZE and stashed["position"] == 2 * PAGE_SIZE
    assert table.metrics == {"alloc_cached_pages": 2, "alloc_kv_only_pages": 2}

    # No readable checkpoint at all: start from the beginning
    Recurrent.good = {}
    table = Table()
    _, cached_pages, _, stashed = seq.allocate_pages(table, Recurrent())
    assert cached_pages == 0 and seq.kv_position == 0 and stashed is None


def test_abort_stops_all_writes(device, tmp_path):
    # After a generator error the cache contents are not known to be correct. abort() removes the queued
    # writes and refuses new ones. Files on disk stay readable.
    tier, disk, tensor = build(8, device, tmp_path)
    tier.store(page(1, 1), serial = 1)
    disk.flush()
    # The writer takes ops under this lock, so page 2 stays in the queue until abort() removes it
    with disk._cv:
        tier.store(page(2, 2, phash(1)), serial = 2)
        assert phash(2) in disk.pending_pages
        disk.abort()
    assert disk.write_disabled and not disk.pending_pages
    tier.store(page(3, 3, phash(2)), serial = 3)
    disk.flush()
    assert disk.has_page(phash(1)) and not disk.has_page(phash(2)) and not disk.has_page(phash(3))
    disk.close()
    tier.close()


def test_model_identity_sees_new_weights_with_the_same_header(tmp_path):
    # A requantization at the same bitrate can keep the header and the file size. The weight samples must
    # still give a different identity.
    import json, struct
    from exllamav3.generator.disk_cache import model_identity
    header = json.dumps({"w": {"dtype": "F16", "shape": [1 << 20], "data_offsets": [0, 2 << 20]}}).encode()
    def write(d, fill):
        d.mkdir()
        with open(d / "model.safetensors", "wb") as f:
            f.write(struct.pack("<Q", len(header)) + header + bytes([fill]) * (2 << 20))
        return SimpleNamespace(config_dict = {"a": 1}, directory = str(d))
    a, b, c = write(tmp_path / "a", 1), write(tmp_path / "b", 2), write(tmp_path / "c", 1)
    assert model_identity(a) != model_identity(b)
    assert model_identity(a) == model_identity(c)


def test_model_identity_includes_nemosand_identity():
    from exllamav3.generator.disk_cache import model_identity
    identity = {
        "version": 1,
        "manifest_sha256": "manifest-a",
        "source_revision": "8108c1f477ea07125394e8be834696f6f9b13cfe",
        "adapter": {"kv_f16_sha256": "kv-a", "gate_f32_sha256": "gate-a", "alpha": 0.8, "tau": 0.05, "stream_mask": [0.0, 0.0, 1.0]},
    }
    base = SimpleNamespace(config_dict = {"a": 1}, directory = None)
    sidecar = SimpleNamespace(config_dict = {"a": 1}, directory = None, nemosand_identity = identity)
    same = SimpleNamespace(config_dict = {"a": 1}, directory = None, nemosand_identity = dict(identity))
    changed_manifest = {
        **identity,
        "manifest_sha256": "manifest-b",
    }
    changed_adapter = {
        **identity,
        "adapter": {**identity["adapter"], "kv_f16_sha256": "kv-b"},
    }
    assert model_identity(base) != model_identity(sidecar)
    assert model_identity(sidecar) == model_identity(same)
    assert model_identity(sidecar) != model_identity(
        SimpleNamespace(config_dict = {"a": 1}, directory = None, nemosand_identity = changed_manifest)
    )
    assert model_identity(sidecar) != model_identity(
        SimpleNamespace(config_dict = {"a": 1}, directory = None, nemosand_identity = changed_adapter)
    )


def test_a_damaged_page_file_fails_the_checksum(device, tmp_path):
    # The file gets its full size before the image is written, so a crash can leave a file of correct size
    # with zeros in place of data. The checksum must find this.
    tier, disk, tensor = build(4, device, tmp_path)
    fill(tensor, 1, 1.0)
    tier.store(page(1, 1), serial = 1)
    disk.flush()
    path = disk._page_path(phash(1))
    disk.close()
    tier.close()
    size = os.path.getsize(path)
    with open(path, "r+b") as f:
        f.seek(size - 64)
        f.write(b"\xff" * 16)

    tier2, disk2, tensor2 = build(4, device, tmp_path)
    assert disk2.has_page(phash(1))
    assert tier2.promote(phash(1), serial = 2) is None
    assert disk2.metrics["page_read_failures"] == 1 and not disk2.has_page(phash(1))
    disk2.close()
    tier2.close()



def test_root_budget_keeps_a_directory_in_use(device, tmp_path):
    # An other process can use a sibling directory now (its index changed recently). The budget counts its
    # size, but must not remove it
    tier_a, disk_a, _ = build(8, device, tmp_path, disk_size = 1 << 40, fingerprint = "aaaa")
    for tag in range(1, 5):
        tier_a.store(page(tag, tag), serial = tag)
    disk_a.flush(); disk_a.close(); tier_a.close()
    size_a = DiskPageCache._dir_size(disk_a.dir)
    tier_b, disk_b, _ = build(8, device, tmp_path, disk_size = 1, fingerprint = "bbbb")
    assert os.path.isdir(disk_a.dir) and disk_b.metrics.get("dirs_evicted", 0) == 0
    assert disk_b.max_size == 0
    disk_b.close(); tier_b.close()


def test_activity_is_logged_when_it_stops(device, tmp_path, caplog):
    import logging
    caplog.set_level(logging.INFO, logger = "exllamav3.generator.disk_cache")
    tier, disk, tensor = build(4, device, tmp_path)
    tier.store(page(1, 1), serial = 1)
    tier.store(page(2, 2, phash(1)), serial = 2)
    disk.flush()
    disk.close()
    tier.close()
    lines = [r.getMessage() for r in caplog.records if "Disk cache tier: saved" in r.getMessage()]
    assert len(lines) == 1 and "saved 2 pages" in lines[0], lines


def test_rekey_of_a_queued_state_writes_it_under_the_new_hash(device, tmp_path):
    tier, disk, tensor = build(4, device, tmp_path)
    tier.store(page(1, 1), serial = 1)
    tier.store(page(2, 2), serial = 2)
    disk.flush()
    stashed = {"position": 256, "checkpoint_size": 64, "x": torch.ones(16)}
    # The writer takes ops under this lock, so the first write is still queued when the key changes
    with disk._cv:
        assert disk.write_state(phash(1), stashed)
        disk.rekey_state(phash(1), phash(2), stashed)
    disk.flush()
    assert disk.has_state(phash(2)) and not disk.has_state(phash(1))
    assert disk.read_state(phash(2))["position"] == 256
    disk.close()
    tier.close()


def test_prune_keeps_the_last_checkpoint_of_each_chain(device, tmp_path):
    # A conversation continues from the end of its chain. The last checkpoint must stay, also when it is
    # closer than min_state_distance to the checkpoint before it
    tier, disk, tensor = build(16, device, tmp_path)
    disk.min_state_distance = 0
    def state(pos):
        return {"position": pos, "checkpoint_size": 64, "x": torch.full((16,), float(pos))}
    positions = {16: 4096, 32: 8192, 40: 10240}
    prev = None
    for tag in range(1, 41):
        tier.store(page(tag, tag % NUM_PAGES, prev), serial = tag)
        prev = phash(tag)
    disk.flush()
    for tag, pos in positions.items():
        assert disk.write_state(phash(tag), state(pos))
    disk.flush()
    disk.min_state_distance = 4096
    disk.prune_states()
    kept = sorted(positions[t] for t in positions if disk.has_state(phash(t)))
    assert kept == [4096, 8192, 10240], f"kept {kept}"
    # The write-time test refuses a close checkpoint, but force writes it (the generator uses force for the
    # last checkpoint of a chain)
    tier.store(page(41, 1, phash(40)), serial = 41)
    disk.flush()
    assert not disk.write_state(phash(41), state(10496))
    assert disk.write_state(phash(41), state(10496), force = True)
    disk.flush()
    assert disk.has_state(phash(41))
    disk.close()
    tier.close()


def test_make_room_terminates_when_only_anchored_checkpoints_remain(device, tmp_path):
    # A checkpoint whose page is in the CPU tier but not on disk is not in any chain the order walks; with no
    # budget left it must still be evictable, and _make_room must return instead of spinning
    tier, disk, tensor = build(4, device, tmp_path)
    tier.store(page(1, 1), serial = 1)
    disk.flush()
    stashed = {"position": 256, "checkpoint_size": 64, "x": torch.ones(16)}
    assert disk.write_state(phash(1), stashed)
    disk.flush()
    with disk._lock:
        disk._drop("page", phash(1))          # page leaves the disk, stays in the CPU tier: the state is anchored there
    disk.flush()
    assert disk.has_state(phash(1)) and not disk.has_page(phash(1))
    disk.max_size = 0
    with disk._lock:
        fits = disk._make_room(1)
    assert not fits
    disk.flush()
    assert disk.total_size == 0 and not disk.has_state(phash(1))
    disk.close()
    tier.close()


def test_root_budget_reclaims_least_recently_used_pages_of_a_live_sibling(device, tmp_path):
    # Directory A is in use (its tier is open) and holds a chain of four. B opens with a root budget that
    # leaves it no share; its writes make room by taking A's least recently used leaf pages, tail first, and
    # A's owner finds the taken page gone on its next read. Pages are 64 KiB here so SQLite's open -shm/-wal
    # files (~50 KiB) on B do not exceed A's remaining share when A refreshes before B closes
    w = 32768
    tier_a, disk_a, _ = build(8, device, tmp_path, disk_size = 1 << 40, fingerprint = "aaaa", width = w)
    prev = None
    for tag in range(1, 5):
        tier_a.store(page(tag, tag, prev), serial = tag)
        prev = phash(tag)
    disk_a.flush()
    page_bytes = disk_a.image_size + 512
    # Root: what A holds plus half a page, so B's share cannot take a page until something of A's goes. Processes
    # on one root must agree on the budget: A's declaration is set to the root B will use, as if A had been
    # started with it (a reopen would change A's directory size through the WAL checkpoint)
    root = DiskPageCache._dir_size(disk_a.dir) + page_bytes // 2
    disk_a._retract_budget()
    disk_a.root_size = disk_a.max_size = root
    disk_a._declare_budget()
    tier_b, disk_b, _ = build(8, device, tmp_path, disk_size = root, fingerprint = "bbbb", width = w)
    assert os.path.isdir(disk_a.dir) and 0 <= disk_b.max_size < page_bytes
    # Over B's share but within the reclaim chunk: written, with the reclaim queued behind it
    tier_b.store(page(11, 11 % NUM_PAGES), serial = 11)
    disk_b.flush()                                                  # the reclaim has run
    assert disk_b.metrics.get("skipped_budget", 0) == 0 and disk_b.has_page(phash(11))
    assert disk_b.metrics.get("pages_reclaimed", 0) >= 1
    assert disk_b.max_size >= disk_b.total_size + page_bytes        # back within the root, with room for more
    tier_b.store(page(12, 12 % NUM_PAGES), serial = 12)
    disk_b.flush()
    assert disk_b.has_page(phash(12))
    # A lost its tail, never its root; the files and the index rows went together
    assert not os.path.exists(disk_a._page_path(phash(4)))
    assert os.path.exists(disk_a._page_path(phash(1)))
    assert disk_a.has_page(phash(4))                                # A's mirror has not noticed yet
    assert disk_a.read_page_into(phash(4), None) is None            # ... and drops it when the read misses
    assert not disk_a.has_page(phash(4))
    disk_a.flush()                                                  # refresh while B is still open must keep A's root
    disk_b.close(); tier_b.close()
    disk_a.close(); tier_a.close()
    # Reopened, A's index agrees with its files
    tier_a2, disk_a2, _ = build(8, device, tmp_path, disk_size = root, fingerprint = "aaaa", width = w)
    assert not disk_a2.has_page(phash(4)) and disk_a2.has_page(phash(1))
    disk_a2.close(); tier_a2.close()


def _chain(tier, tags, prev = None):
    for tag in tags:
        tier.store(page(tag, tag % NUM_PAGES, prev), serial = tag)
        prev = phash(tag)
    return prev


def test_new_directory_takes_the_siblings_older_space_before_its_own(device, tmp_path):
    # A holds a chain of four from earlier. B opens with a share of about two pages and writes four: the
    # least recently used entries of the root are A's, so B keeps all of its pages and A gives up its tail,
    # instead of B evicting its own newer pages to stay within the share it was given at open
    tier_a, disk_a, _ = build(8, device, tmp_path, disk_size = 1 << 40, fingerprint = "aaaa")
    _chain(tier_a, range(1, 5))
    disk_a.flush()
    disk_a.close(); tier_a.close()
    time.sleep(0.01)
    page_bytes = disk_a.image_size + 512
    root = DiskPageCache._dir_size(disk_a.dir) + 2 * page_bytes
    tier_b, disk_b, _ = build(8, device, tmp_path, disk_size = root, fingerprint = "bbbb")
    assert disk_b._sibling_oldest is not None
    prev = None
    for tag in range(11, 15):
        prev = _chain(tier_b, [tag], prev)
        disk_b.flush()
    assert all(disk_b.has_page(phash(t)) for t in range(11, 15))
    assert disk_b.metrics["evictions"] == 0 and disk_b.metrics.get("pages_reclaimed", 0) >= 2
    assert not os.path.exists(disk_a._page_path(phash(4))) and os.path.exists(disk_a._page_path(phash(1)))
    # Back within the root once the reclaims have run
    assert disk_b.total_size <= disk_b.max_size
    disk_b.close(); tier_b.close()


def test_directory_evicts_its_own_entries_when_the_siblings_hold_newer_ones(device, tmp_path):
    # B's pages are from an earlier session; A wrote its pages since. B is over its share, and its own least
    # recently used page is older than anything of A's, so B evicts that one and leaves A alone
    tier_b, disk_b, _ = build(8, device, tmp_path, disk_size = 1 << 40, fingerprint = "bbbb")
    _chain(tier_b, range(11, 13))
    disk_b.flush()
    disk_b.close(); tier_b.close()
    time.sleep(0.01)
    tier_a, disk_a, _ = build(8, device, tmp_path, disk_size = 1 << 40, fingerprint = "aaaa")
    _chain(tier_a, range(1, 3))
    disk_a.flush()
    tier_b, disk_b, _ = build(8, device, tmp_path, disk_size = 1 << 40, fingerprint = "bbbb")
    assert len(disk_b) == 2 and disk_b._sibling_oldest is not None
    # Shrink the root so that B's share leaves room for half a page beyond what it holds (the index files
    # make a budget from directory sizes imprecise)
    others = disk_b.root_size - disk_b.max_size
    disk_b.max_size = disk_b.total_size + disk_b.page_file_size // 2
    disk_b.root_size = others + disk_b.max_size
    tier_b.store(page(13, 13 % NUM_PAGES), serial = 13)
    disk_b.flush()
    assert disk_b.has_page(phash(13)) and disk_b.metrics["evictions"] >= 1
    assert disk_b.metrics.get("pages_reclaimed", 0) == 0
    assert disk_a.has_page(phash(1)) and disk_a.has_page(phash(2))
    assert os.path.exists(disk_a._page_path(phash(2)))
    disk_b.close(); tier_b.close()
    disk_a.close(); tier_a.close()


def test_idle_flush_ends_when_vram_holds_more_pages_than_the_disk_budget(device, tmp_path):
    # Twelve complete pages in VRAM, a CPU tier of four slots and a disk budget of three pages. Each flush
    # step used to list the VRAM pages again, find the ones the disk tier had just evicted, and write them
    # again: the idle flush never ended and rewrote the same pages for as long as the server sat idle. One
    # pass over a list taken at its start ends, and writes no more than the budget holds
    from exllamav3.constants import PAGE_SIZE as KV_PAGE_SIZE
    from exllamav3.generator.generator import Generator

    tier, disk, _ = build(4, device, tmp_path, disk_size = 1 << 40)
    root = 3 * disk.page_file_size + 4096
    disk.close(); tier.close()
    tier, disk, _ = build(4, device, tmp_path, disk_size = root)

    def vram_page(tag):
        p = page(tag, tag % NUM_PAGES)
        return SimpleNamespace(phash = p.phash, prev_hash = None, page_index = p.page_index, sequence = p.sequence,
                               persistable = True, kv_position = KV_PAGE_SIZE, access_serial = tag)

    pages = {phash(t): vram_page(t) for t in range(1, 13)}
    gen = Generator.__new__(Generator)
    gen.disk_page_cache, gen.cpu_page_cache, gen.recurrent_cache = disk, tier, None
    gen.pagetable = SimpleNamespace(unreferenced_pages = pages, referenced_pages = {}, access_serial = 100)
    gen.pending_jobs, gen.active_jobs = [], []
    gen._flush_pass = None

    gen.flush_cache_to_disk(max_pages = 1)
    steps = 0
    while gen.has_idle_work() and steps < 100:
        gen.idle_work()
        disk.flush()
        steps += 1
    assert not gen.has_idle_work(), "the idle flush did not end"
    assert disk.metrics["page_writes"] <= 3
    # The pages the pass kept are the most recently used ones
    assert all(disk.has_page(phash(t)) or phash(t) in tier for t in (10, 11, 12))
    disk.close(); tier.close()


def test_processes_sharing_a_root_must_agree_on_the_budget(device, tmp_path):
    # Each directory records the budget of the process using it. A second tier on the root with a different budget
    # is refused while the first is open (same directory or a sibling), accepted with the same budget; a closed
    # tier retracts its declaration, and a declaration of a process that no longer runs does not count
    import json
    tier_a, disk_a, _ = build(8, device, tmp_path, disk_size = 1 << 30, fingerprint = "model_a")
    with pytest.raises(ValueError, match = "same disk cache size"):
        build(8, device, tmp_path, disk_size = 1 << 29, fingerprint = "model_a")
    with pytest.raises(ValueError, match = "same disk cache size"):
        build(8, device, tmp_path, disk_size = 1 << 29, fingerprint = "model_b")
    tier_b, disk_b, _ = build(8, device, tmp_path, disk_size = 1 << 30, fingerprint = "model_b")
    disk_b.close(); tier_b.close()
    assert not os.path.exists(os.path.join(tmp_path, "model_b", "budget.json"))
    disk_a.close(); tier_a.close()
    tier_c, disk_c, _ = build(8, device, tmp_path, disk_size = 1 << 29, fingerprint = "model_c")
    disk_c.close(); tier_c.close()
    # A declaration left by a process that died (a pid nothing runs under, fresh file) is ignored
    with open(os.path.join(tmp_path, "model_a", "budget.json"), "w") as f:
        json.dump({"root_size": 1 << 20, "pid": 2 ** 22 - 1, "time": time.time()}, f)
    tier_d, disk_d, _ = build(8, device, tmp_path, disk_size = 1 << 29, fingerprint = "model_d")
    disk_d.close(); tier_d.close()


def test_adopt_does_not_take_back_an_entry_whose_delete_is_queued(device, tmp_path):
    # An eviction drops a page from the mirror and queues the delete of its file and index row. A prefetch that
    # asks for the page before the writer gets there must not adopt the row back, and a write of the same page
    # queued meanwhile (it came back through the CPU tier) must leave one entry counted once. Before the fix,
    # each such round added a page's size to total_size for good, until the tier thought itself full while
    # holding almost nothing
    import sqlite3
    tier, disk, tensor = build(8, device, tmp_path)
    prev = None
    for tag in range(1, 4):
        fill(tensor, tag, float(tag))
        tier.store(page(tag, tag, prev), serial = tag)
        prev = phash(tag)
    disk.flush()

    def index_size():
        conn = sqlite3.connect(os.path.join(disk.dir, "index.sqlite"))
        try:
            return conn.execute("SELECT COALESCE(SUM(size), 0) FROM pages").fetchone()[0]
        finally:
            conn.close()

    size = index_size()
    assert disk.total_size == size
    h = phash(3)
    e = tier.entries[h]
    for _ in range(3):
        with disk._lock:                        # holds the writer thread before its next operation
            disk._drop("page", h)
            assert disk.write_page(h, phash(2), e["tokens"], e["slot"], [])
            assert disk.adopt([h]) == 0
        disk.flush()
        assert disk.total_size == index_size() == size
        assert disk.has_page(h) and os.path.exists(disk._page_path(h))
    assert not disk.pending_deletes

    # A dropped checkpoint is not adopted back either
    stashed = {"position": 96, "checkpoint_size": 4096, "layer.a": torch.full((8,), 1.0)}
    assert disk.write_state(h, stashed)
    disk.flush()
    with disk._lock:
        disk._drop("state", h)
        assert disk.adopt([h]) == 0
    disk.flush()
    assert not disk.has_state(h) and disk.total_size == index_size() == size
    disk.close()
    tier.close()


def test_state_roundtrip_with_zero_sized_multidim_and_scalar_tensors(device, tmp_path):
    # A stashed recurrent/sliding-window/DSA checkpoint can include >=2D zero-length slices (e.g.
    # (0, kv_heads, head_dim) at position 0 or (rows, 0, head_dim) on an empty TP shard) or 0-D scalars.
    # Previously _raw() preserved the multi-dim shape and _write_bg()'s memoryview.cast("B") failed with
    # TypeError("memoryview: cannot cast view with zeros in shape or strides").
    tier, disk, _ = build(4, device, tmp_path)
    try:
        h = phash(1)
        stashed = {
            "position": 0,
            "checkpoint_size": 4096,
            "layer.swa": (
                torch.empty((0, 8, 128), dtype = torch.bfloat16),
                torch.empty((4, 0, 128), dtype = torch.float16),
            ),
            "layer.scalar": torch.tensor(3.5, dtype = torch.float32),
            "layer.live": torch.arange(64, dtype = torch.float32).reshape(2, 4, 8).to(torch.bfloat16),
        }
        assert disk.write_state(h, stashed)
        disk.flush()
        assert disk.has_state(h)

        restored = disk.read_state(h)
        assert restored is not None
        assert restored["layer.swa"][0].shape == (0, 8, 128) and restored["layer.swa"][0].dtype == torch.bfloat16
        assert restored["layer.swa"][1].shape == (4, 0, 128) and restored["layer.swa"][1].dtype == torch.float16
        assert restored["layer.scalar"].shape == () and restored["layer.scalar"].item() == 3.5
        assert torch.equal(restored["layer.live"], stashed["layer.live"])
    finally:
        disk.close()
        tier.close()
