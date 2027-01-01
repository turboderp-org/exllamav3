"""
A disk that is slower than the page traffic (a download running on the same drive, background I/O priority) must
not hold up the generator: idle flush steps stay short, and an eviction out of a tier whose slots all wait for the
writer waits for one page and not for the whole backlog.
"""

import time
from types import SimpleNamespace

import pytest

from exllamav3.constants import PAGE_SIZE as KV_PAGE_SIZE
from exllamav3.generator.generator import Generator
from test_disk_cache import NUM_PAGES, build, page, phash

WRITE_S = 0.15


@pytest.fixture
def slow(tmp_path, device, monkeypatch):
    tier, disk, _ = build(4, device, tmp_path)
    write = disk._do_write_page

    def slow_write(*args, **kwargs):
        time.sleep(WRITE_S)
        write(*args, **kwargs)

    monkeypatch.setattr(disk, "_do_write_page", slow_write)
    yield tier, disk
    disk.close()
    tier.close()


def test_idle_steps_do_not_block_on_the_writer(slow):
    tier, disk = slow

    def vram_page(tag):
        p = page(tag, tag % NUM_PAGES)
        return SimpleNamespace(phash = p.phash, prev_hash = None, page_index = p.page_index, sequence = p.sequence,
                               persistable = True, kv_position = KV_PAGE_SIZE, access_serial = tag)

    pages = {phash(t): vram_page(t) for t in range(1, 11)}
    gen = Generator.__new__(Generator)
    gen.disk_page_cache, gen.cpu_page_cache, gen.recurrent_cache = disk, tier, None
    gen.pagetable = SimpleNamespace(unreferenced_pages = pages, referenced_pages = {}, access_serial = 100)
    gen.pending_jobs, gen.active_jobs = [], []
    gen._flush_pass = None

    longest = 0.0
    gen.flush_cache_to_disk(max_pages = gen._idle_flush_budget())
    end = time.monotonic() + 20.0
    while gen.has_idle_work() and time.monotonic() < end:
        t = time.monotonic()
        gen.idle_work()
        longest = max(longest, time.monotonic() - t)
    assert not gen.has_idle_work(), "the idle flush did not end"
    assert longest < WRITE_S, f"an idle step took {longest * 1000:.0f} ms"
    disk.flush()
    assert disk.metrics["page_writes"] == 10
    assert all(disk.has_page(h) for h in pages)


def test_full_tier_waits_for_one_page_only(slow):
    tier, disk = slow
    for tag in range(1, 5):
        tier.store(page(tag, tag), serial = tag)
    assert len(disk.pending_pages) == 4
    t = time.monotonic()
    tier.store(page(5, 5), serial = 5)
    took = time.monotonic() - t
    # The write in progress and the one that was moved to the front, of four queued
    assert took < WRITE_S * 2.7, f"the eviction took {took * 1000:.0f} ms"
    assert disk.pending_pages and disk._urgent == 0
    disk.flush()
    assert disk.metrics["page_writes"] == 5 and disk.metrics["write_errors"] == 0
