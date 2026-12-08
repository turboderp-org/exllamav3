import unittest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.pagetable import (
    PageTable,
    Sequence,
    cache_salt_hash,
    tensor_hash_checksum,
)
from exllamav3.generator.job import Job


class _DummyCache:
    def __init__(self, max_pages: int):
        self.max_num_tokens = max_pages * PAGE_SIZE
        self.num_pages = max_pages


class _DummyGenerator:
    def __init__(self, max_pages: int = 16):
        self.cache = _DummyCache(max_pages)
        self.draft_cache = None
        self.cpu_page_cache = None
        self.disk_page_cache = None
        self.recurrent_cache = None
        self.tokenizer = None


class TestCacheSalt(unittest.TestCase):

    def test_cache_salt_hash_basics(self):
        self.assertIsNone(cache_salt_hash(None))
        self.assertIsNone(cache_salt_hash(""))
        h_a1 = cache_salt_hash("tenant-a")
        h_a2 = cache_salt_hash("tenant-a")
        h_b = cache_salt_hash("tenant-b")
        self.assertEqual(h_a1, h_a2)
        self.assertNotEqual(h_a1, h_b)
        self.assertEqual(len(h_a1), 16)

    def test_unsalted_matches_legacy_hash(self):
        page0 = torch.arange(PAGE_SIZE, dtype=torch.long).unsqueeze(0)
        self.assertEqual(
            tensor_hash_checksum(page0, None),
            tensor_hash_checksum(page0, None, None),
        )
        self.assertNotEqual(
            tensor_hash_checksum(page0, None, cache_salt_hash("tenant-a")),
            tensor_hash_checksum(page0, None, None),
        )

    def test_sequence_hashes_isolated_by_salt(self):
        ids = torch.arange(PAGE_SIZE * 4 + 17, dtype=torch.long).unsqueeze(0)
        s_none = Sequence(ids, ids.clone(), salt_hash=None)
        s_a1 = Sequence(ids, ids.clone(), salt_hash=cache_salt_hash("org-a"))
        s_a2 = Sequence(ids, ids.clone(), salt_hash=cache_salt_hash("org-a"))
        s_b = Sequence(ids, ids.clone(), salt_hash=cache_salt_hash("org-b"))

        for s in (s_none, s_a1, s_a2, s_b):
            s.prepare(has_prefix_token=False, max_new_tokens=64)

        self.assertEqual(len(s_a1.page_hashes), 4)
        self.assertEqual(s_a1.page_hashes, s_a2.page_hashes)
        self.assertTrue(set(s_a1.page_hashes).isdisjoint(set(s_b.page_hashes)))
        self.assertTrue(set(s_a1.page_hashes).isdisjoint(set(s_none.page_hashes)))
        self.assertTrue(set(s_b.page_hashes).isdisjoint(set(s_none.page_hashes)))

    def test_pagetable_isolation_and_eviction_root(self):
        gen = _DummyGenerator(max_pages=16)
        pt = PageTable(gen, gen.cache)
        ids = torch.arange(PAGE_SIZE * 2 + 10, dtype=torch.long).unsqueeze(0)

        # Populate org-a's 2 context pages as completed
        s_a1 = Sequence(ids, ids.clone(), salt_hash=cache_salt_hash("org-a"))
        s_a1.prepare(has_prefix_token=False, max_new_tokens=16)
        s_a1.allocate_pages(pt, recurrent_cache=None)
        for i in range(2):
            p = s_a1.allocated_pages[i]
            p.sequence.copy_(ids[:, i * PAGE_SIZE : (i + 1) * PAGE_SIZE])
            p.prev_hash = None if i == 0 else s_a1.allocated_pages[i - 1].phash
            p.salt_hash = s_a1.salt_hash if i == 0 else None
            p.kv_position = PAGE_SIZE
            p.update_hash()
        for p in s_a1.allocated_pages:
            p.sub_ref()

        # Page 0 must remain a root (prev_hash is None) and pass integrity check
        self.assertIsNone(s_a1.allocated_pages[0].prev_hash)
        self.assertEqual(s_a1.allocated_pages[0].salt_hash, cache_salt_hash("org-a"))
        pt.validate_pagetable([])

        # Same salt hits both pages (512 tokens)
        s_a2 = Sequence(ids, ids.clone(), salt_hash=cache_salt_hash("org-a"))
        s_a2.prepare(has_prefix_token=False, max_new_tokens=16)
        s_a2.allocate_pages(pt, recurrent_cache=None)
        self.assertEqual(s_a2.kv_position, 2 * PAGE_SIZE)
        for p in s_a2.allocated_pages:
            p.sub_ref()

        # Different salt misses completely (0 pages)
        s_b = Sequence(ids, ids.clone(), salt_hash=cache_salt_hash("org-b"))
        s_b.prepare(has_prefix_token=False, max_new_tokens=16)
        s_b.allocate_pages(pt, recurrent_cache=None)
        self.assertEqual(s_b.kv_position, 0)
        for p in s_b.allocated_pages:
            p.sub_ref()

        # Unsalted misses completely (0 pages)
        s_none = Sequence(ids, ids.clone(), salt_hash=None)
        s_none.prepare(has_prefix_token=False, max_new_tokens=16)
        s_none.allocate_pages(pt, recurrent_cache=None)
        self.assertEqual(s_none.kv_position, 0)
        for p in s_none.allocated_pages:
            p.sub_ref()

    def test_job_stores_cache_salt(self):
        ids = torch.arange(32, dtype=torch.long).unsqueeze(0)
        j = Job(input_ids=ids, max_new_tokens=16, cache_salt="org-42")
        self.assertEqual(j.cache_salt, "org-42")
        self.assertEqual(j.salt_hash, cache_salt_hash("org-42"))
        self.assertEqual(j.sequences[0].salt_hash, j.salt_hash)


if __name__ == "__main__":
    unittest.main()
