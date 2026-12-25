import random
import unittest
from unittest.mock import patch

import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.async_generator import AsyncJob
from exllamav3.generator.job import Job
from exllamav3.generator.pagetable import (
    PageTable,
    Sequence,
    cache_salt_hash,
    random_hash,
    tensor_hash_checksum,
)

pytestmark = pytest.mark.nogpu

_UNSET = object()


class _TrackedCache:
    """In-memory stand-in for Cache that tracks per-token KV ownership and copies."""

    def __init__(self, max_pages: int):
        self.max_num_tokens = max_pages * PAGE_SIZE
        self.num_pages = max_pages
        self.align = 1
        self.model = _FakeModel(self)
        # Per-(page, offset) KV provenance: salt_hash (bytes | None) or _UNSET, and token id
        self.owners = [[_UNSET] * PAGE_SIZE for _ in range(max_pages)]
        self.tokens = [[-1] * PAGE_SIZE for _ in range(max_pages)]
        self.copy_log = []

    def copy_align(self) -> int:
        return self.align

    def copy_page(self, dst_cache, src_page: int, dst_page: int, num_tokens: int):
        assert dst_cache is self
        self.copy_log.append((src_page, dst_page, num_tokens))
        self.owners[dst_page][:num_tokens] = self.owners[src_page][:num_tokens]
        self.tokens[dst_page][:num_tokens] = self.tokens[src_page][:num_tokens]

    def rotate(self, rotations: list[int]):
        """Apply PageTable.defrag() rotation encoding to owners/tokens."""
        i = 0
        buf_owners = None
        buf_tokens = None
        while i < len(rotations):
            dst, src = rotations[i], rotations[i + 1]
            i += 2
            if dst == -1:
                buf_owners = list(self.owners[src])
                buf_tokens = list(self.tokens[src])
            elif src == -1:
                self.owners[dst] = buf_owners
                self.tokens[dst] = buf_tokens
            else:
                self.owners[dst] = list(self.owners[src])
                self.tokens[dst] = list(self.tokens[src])

    def write_token(self, page_index: int, offset: int, owner, token_id: int):
        self.owners[page_index][offset] = owner
        self.tokens[page_index][offset] = int(token_id)

    def get_all_tensors(self):
        return [torch.zeros((self.num_pages, PAGE_SIZE), dtype = torch.long)]

    def pages_rewritten(self, pages = None):
        pass


class _FakeModel:
    def __init__(self, cache: _TrackedCache):
        self.cache = cache
        self.loaded_tp = False
        self.caps = {}
        self.current_salt_hash = _UNSET
        self.prefill_calls = []

    def _run(self, input_ids: torch.Tensor, params: dict):
        assert self.current_salt_hash is not _UNSET, "Test must set model.current_salt_hash before prefill"
        bt = params["block_table"][0].tolist()
        start = int(params["cache_seqlens"][0].item())
        ids = input_ids[0].tolist()
        self.prefill_calls.append((start, len(ids), self.current_salt_hash))
        for i, tok in enumerate(ids):
            pos = start + i
            page_idx = bt[pos // PAGE_SIZE]
            off = pos % PAGE_SIZE
            self.cache.write_token(page_idx, off, self.current_salt_hash, tok)

    def prefill(self, input_ids: torch.Tensor, params: dict):
        self._run(input_ids, params)

    def forward(self, input_ids: torch.Tensor, params: dict):
        self._run(input_ids, params)


class _FakeTokenizer:
    def __init__(self):
        self.eos_token_id = 2

    def decode(self, ids: torch.Tensor, decode_special_tokens: bool = False) -> str:
        return " ".join(str(int(x)) for x in ids.view(-1).tolist())

    def get_id_to_piece_list(self, special: bool = False):
        return [f"t{i}" for i in range(16384)]


class _FakeDiskTier:
    def __init__(self):
        self.pages = {}

    def has_page(self, phash: bytes) -> bool:
        return phash in self.pages

    def store(self, phash: bytes, prev_hash: bytes | None, tokens: torch.Tensor, owners: list, kv_tokens: list):
        self.pages[phash] = {
            "prev_hash": prev_hash,
            "tokens": tokens.clone(),
            "owners": list(owners),
            "kv_tokens": list(kv_tokens),
        }


class _FakeCPUTier:
    """In-memory CPU/disk tier matching PageTable's store/fetch/promote contract."""

    def __init__(self, cache: _TrackedCache, disk_tier: _FakeDiskTier | None = None):
        self.cache = cache
        self.disk_tier = disk_tier
        self.entries = {}

    def __contains__(self, phash: bytes) -> bool:
        return phash in self.entries

    def store(self, page, serial: int, protect = None):
        if page.phash in self.entries:
            self.entries[page.phash]["access_serial"] = serial
            return
        owners = list(self.cache.owners[page.page_index])
        kv_tokens = list(self.cache.tokens[page.page_index])
        self.entries[page.phash] = {
            "prev_hash": page.prev_hash,
            "access_serial": serial,
            "tokens": page.sequence.clone(),
            "owners": owners,
            "kv_tokens": kv_tokens,
            "from_disk": False,
        }
        if self.disk_tier is not None and page.persistable:
            self.disk_tier.store(page.phash, page.prev_hash, page.sequence, owners, kv_tokens)

    def promote(self, phash: bytes, serial: int, protect = None):
        if self.disk_tier is None or phash not in self.disk_tier.pages:
            return None
        d = self.disk_tier.pages[phash]
        e = {
            "prev_hash": d["prev_hash"],
            "access_serial": serial,
            "tokens": d["tokens"].clone(),
            "owners": list(d["owners"]),
            "kv_tokens": list(d["kv_tokens"]),
            "from_disk": True,
        }
        self.entries[phash] = e
        return e

    def fetch(self, phash: bytes, dst_page_index: int, serial: int):
        e = self.entries.get(phash)
        if e is None:
            return None
        self.cache.owners[dst_page_index] = list(e["owners"])
        self.cache.tokens[dst_page_index] = list(e["kv_tokens"])
        e["access_serial"] = serial
        return e


class _FakeRecurrentCache:
    """Minimal RecurrentCache stand-in for PageTable/Sequence/audit_recurrent_sync."""

    def __init__(self):
        self._stashes = {}

    def has(self, phash: bytes) -> bool:
        return phash in self._stashes

    def stash(self, phash: bytes, payload: dict):
        self._stashes[phash] = dict(payload)

    def get_stashed(self, phash: bytes):
        return self._stashes.get(phash)

    def rekey(self, old_hash: bytes, new_hash: bytes):
        if old_hash in self._stashes:
            self._stashes[new_hash] = self._stashes.pop(old_hash)

    def items(self):
        return self._stashes.items()

    def __contains__(self, phash: bytes) -> bool:
        return phash in self._stashes


class _StubGenerator:
    """Lightweight Generator stand-in that drives real Job + PageTable logic on CPU."""

    def __init__(
        self,
        max_pages: int = 16,
        max_chunk_size: int = 2048,
        mtp_draft: bool = False,
        with_cpu_tier: bool = False,
        with_disk_tier: bool = False,
        with_recurrent: bool = False,
    ):
        self.cache = _TrackedCache(max_pages)
        self.model = self.cache.model
        self.draft_cache = None
        self.draft_model = None
        self.dflash_draft = False
        self.solospec_draft = False
        self.mtp_draft = mtp_draft
        self.pipeline = None
        self.tokenizer = _FakeTokenizer()
        self.max_chunk_size = max_chunk_size
        self.max_total_tokens = max_pages * PAGE_SIZE
        self.max_draft_tokens = 0
        self.max_batch_size = 8
        self.padded_vocab_size = 32
        self.ngram_match_min = 0
        self.hybrid_draft_tokens = 0
        self.ngram_corpus = None
        self.prev_ids = 0
        self.enable_defrag = True
        self.recurrent_checkpoint_interval = PAGE_SIZE
        self.disk_page_cache = _FakeDiskTier() if with_disk_tier else None
        self.cpu_page_cache = _FakeCPUTier(self.cache, self.disk_page_cache) if (with_cpu_tier or with_disk_tier) else None
        self.recurrent_cache = _FakeRecurrentCache() if with_recurrent else None
        self.pagetable = PageTable(self, self.cache)
        self.pagetable.cpu_tier = self.cpu_page_cache
        self._serial = 0

    def next_serial(self) -> int:
        self._serial += 1
        return self._serial

    def start_job(
        self,
        input_ids: torch.Tensor,
        *,
        cache_salt: str | None = None,
        max_new_tokens: int = 16,
        max_rq_tokens: int | None = None,
    ) -> Job:
        job = Job(
            input_ids = input_ids,
            max_new_tokens = max_new_tokens,
            max_rq_tokens = max_rq_tokens,
            cache_salt = cache_salt,
        )
        job.prepare_for_queue(self, self.next_serial())
        job.allocate_pages()
        return job

    def prefill_job(self, job: Job, chunk_size: int | None = None) -> list:
        results = []
        self.model.current_salt_hash = job.salt_hash
        try:
            job.prefill(results, chunk_size = chunk_size)
        finally:
            self.model.current_salt_hash = _UNSET
        return results

    def prefill_all(self, job: Job, chunk_size: int | None = None):
        while not job.is_prefill_done():
            self.prefill_job(job, chunk_size = chunk_size)

    def decode_one_token(self, job: Job, next_token_id: int) -> list:
        """Simulate one decode step (mirrors Generator.iterate_gen + Job.receive_token)."""
        seq = job.sequences[0]
        assert job.is_prefill_done()
        pos = seq.kv_position
        page = seq.allocated_pages[pos // PAGE_SIZE]
        assert page.ref_count == 1
        tok_in = int(seq.sequence_ids.torch_slice(pos, pos + 1).item())
        page.sequence[0, page.kv_position] = tok_in
        self.cache.write_token(page.page_index, page.kv_position, job.salt_hash, tok_in)
        page.kv_position += 1
        page.can_revert = False

        if job.time_first_prefill is None:
            job.time_first_prefill = job.time_enqueue
        if job.time_first_token is None:
            job.time_first_token = job.time_first_prefill
        results = []
        job.receive_sample(
            logits = None,
            next_token = torch.tensor([[next_token_id]], dtype = torch.long),
            next_k_tokens = None,
            next_k_probs = None,
            next_prob = None,
            results = results,
        )
        return results

    def assert_job_kv_owned_by_self(self, job: Job):
        """Verify every cached/computed KV slot for `job` belongs exclusively to `job.salt_hash`."""
        seq = job.sequences[0]
        expected_ids = seq.sequence_ids.torch()[0].tolist()
        for pos in range(seq.kv_position):
            page = seq.allocated_pages[pos // PAGE_SIZE]
            off = pos % PAGE_SIZE
            owner = self.cache.owners[page.page_index][off]
            tok = self.cache.tokens[page.page_index][off]
            assert owner == seq.salt_hash, (
                f"Cross-tenant KV leak at pos={pos} (page={page.page_index}, off={off}): "
                f"expected owner {seq.salt_hash!r}, got {owner!r}"
            )
            assert tok == expected_ids[pos], (
                f"KV token mismatch at pos={pos}: expected {expected_ids[pos]}, got {tok}"
            )


def _prompt(length: int, offset: int = 100) -> torch.Tensor:
    return torch.arange(offset, offset + length, dtype = torch.long).unsqueeze(0)


class TestCacheSalt(unittest.TestCase):

    def test_cache_salt_hash_basics(self):
        self.assertIsNone(cache_salt_hash(None))
        self.assertIsNone(cache_salt_hash(""))
        h_a1 = cache_salt_hash("tenant-a")
        h_a2 = cache_salt_hash("tenant-a")
        h_b = cache_salt_hash("tenant-b")
        h_u = cache_salt_hash("tenant-\u2603-\0-x")
        self.assertEqual(h_a1, h_a2)
        self.assertNotEqual(h_a1, h_b)
        self.assertNotEqual(h_a1, h_u)
        self.assertEqual(len(h_a1), 16)
        self.assertEqual(len(h_u), 16)

    def test_unsalted_matches_legacy_hash(self):
        page0 = torch.arange(PAGE_SIZE, dtype = torch.long).unsqueeze(0)
        self.assertEqual(
            tensor_hash_checksum(page0, None),
            tensor_hash_checksum(page0, None, None),
        )
        self.assertNotEqual(
            tensor_hash_checksum(page0, None, cache_salt_hash("tenant-a")),
            tensor_hash_checksum(page0, None, None),
        )

    def test_sequence_hashes_isolated_by_salt(self):
        ids = torch.arange(PAGE_SIZE * 4 + 17, dtype = torch.long).unsqueeze(0)
        s_none = Sequence(ids, ids.clone(), salt_hash = None)
        s_a1 = Sequence(ids, ids.clone(), salt_hash = cache_salt_hash("org-a"))
        s_a2 = Sequence(ids, ids.clone(), salt_hash = cache_salt_hash("org-a"))
        s_b = Sequence(ids, ids.clone(), salt_hash = cache_salt_hash("org-b"))

        for s in (s_none, s_a1, s_a2, s_b):
            s.prepare(has_prefix_token = False, max_new_tokens = 64)

        self.assertEqual(len(s_a1.page_hashes), 4)
        self.assertEqual(s_a1.page_hashes, s_a2.page_hashes)
        self.assertTrue(set(s_a1.page_hashes).isdisjoint(set(s_b.page_hashes)))
        self.assertTrue(set(s_a1.page_hashes).isdisjoint(set(s_none.page_hashes)))
        self.assertTrue(set(s_b.page_hashes).isdisjoint(set(s_none.page_hashes)))

    def test_pagetable_isolation_and_eviction_root(self):
        gen = _StubGenerator(max_pages = 16)
        pt = gen.pagetable
        ids = _prompt(PAGE_SIZE * 2 + 10)

        job_a1 = gen.start_job(ids, cache_salt = "org-a")
        gen.prefill_all(job_a1)
        gen.assert_job_kv_owned_by_self(job_a1)
        pt.validate_pagetable([job_a1])
        page0 = job_a1.sequences[0].allocated_pages[0]
        self.assertIsNone(page0.prev_hash)
        self.assertEqual(page0.salt_hash, cache_salt_hash("org-a"))
        job_a1.deallocate_pages()
        pt.validate_pagetable([])

        # Same salt hits both full pages (512 tokens) + 10 partial tokens on page 2
        job_a2 = gen.start_job(ids, cache_salt = "org-a")
        self.assertEqual(job_a2.sequences[0].kv_position, 2 * PAGE_SIZE)
        gen.prefill_all(job_a2)
        gen.assert_job_kv_owned_by_self(job_a2)
        pt.validate_pagetable([job_a2])
        job_a2.deallocate_pages()

        # Different salt misses completely (0 full pages, 0 partial tokens)
        gen.cache.copy_log.clear()
        job_b = gen.start_job(ids, cache_salt = "org-b")
        self.assertEqual(job_b.sequences[0].kv_position, 0)
        gen.prefill_all(job_b)
        self.assertEqual(job_b.cached_tokens, 0)
        self.assertEqual(gen.cache.copy_log, [])
        gen.assert_job_kv_owned_by_self(job_b)
        pt.validate_pagetable([job_b])
        job_b.deallocate_pages()

        # Unsalted misses completely (0 full pages, 0 partial tokens)
        gen.cache.copy_log.clear()
        job_none = gen.start_job(ids, cache_salt = None)
        self.assertEqual(job_none.sequences[0].kv_position, 0)
        gen.prefill_all(job_none)
        self.assertEqual(job_none.cached_tokens, 0)
        self.assertEqual(gen.cache.copy_log, [])
        gen.assert_job_kv_owned_by_self(job_none)
        pt.validate_pagetable([job_none])
        job_none.deallocate_pages()
        pt.validate_pagetable([])

    def test_job_stores_cache_salt_and_async_forwarding(self):
        ids = _prompt(32)
        j = Job(input_ids = ids, max_new_tokens = 16, cache_salt = "org-42")
        self.assertEqual(j.cache_salt, "org-42")
        self.assertEqual(j.salt_hash, cache_salt_hash("org-42"))
        self.assertEqual(j.sequences[0].salt_hash, j.salt_hash)

        # AsyncJob forwards cache_salt via *args/**kwargs
        enqueued = []
        fake_async_gen = type("FakeAsyncGen", (), {"enqueue": lambda self, aj: enqueued.append(aj)})()
        aj = AsyncJob(fake_async_gen, input_ids = ids, max_new_tokens = 16, cache_salt = "org-async")
        self.assertEqual(len(enqueued), 1)
        self.assertEqual(aj.job.cache_salt, "org-async")
        self.assertEqual(aj.job.salt_hash, cache_salt_hash("org-async"))
        self.assertEqual(aj.job.sequences[0].salt_hash, cache_salt_hash("org-async"))

    def test_concurrent_page0_completion_propagates_salt_hash(self):
        """
        Regression test for hash_completed_page() when another active same-salt job already holds
        page 0's content hash in referenced_pages with kv_position < PAGE_SIZE.
        """
        gen = _StubGenerator(max_pages = 16)
        pt = gen.pagetable
        ids = _prompt(PAGE_SIZE + 5)

        # Job 2 pre-allocates page 0 under its salted content hash (kv_position == 0, not prefilled yet)
        job_a2 = gen.start_job(ids, cache_salt = "org-a", max_new_tokens = 16)
        other_page0 = job_a2.sequences[0].allocated_pages[0]
        self.assertEqual(other_page0.kv_position, 0)
        self.assertEqual(other_page0.salt_hash, cache_salt_hash("org-a"))

        # Job 1 starts with a shorter prompt (< PAGE_SIZE) and decodes up to token PAGE_SIZE with the
        # exact same page-0 tokens, so hash_completed_page() hits the `other` branch in referenced_pages
        short_ids = ids[:, :PAGE_SIZE - 2]
        job_a1 = gen.start_job(short_ids, cache_salt = "org-a", max_new_tokens = 16)
        gen.prefill_all(job_a1)
        gen.decode_one_token(job_a1, int(ids[0, PAGE_SIZE - 2].item()))
        gen.decode_one_token(job_a1, int(ids[0, PAGE_SIZE - 1].item()))
        gen.decode_one_token(job_a1, int(ids[0, PAGE_SIZE].item()))  # completes page 0 -> merges into other_page0

        self.assertIs(job_a1.sequences[0].allocated_pages[0], other_page0)
        self.assertEqual(other_page0.kv_position, PAGE_SIZE)
        self.assertEqual(other_page0.salt_hash, cache_salt_hash("org-a"))
        self.assertIsNone(other_page0.prev_hash)
        pt.validate_pagetable([job_a1, job_a2])

        # Neither unsalted nor another tenant may partial-match or reuse other_page0
        gen.cache.copy_log.clear()
        job_none = gen.start_job(ids[:, :100], cache_salt = None)
        gen.prefill_all(job_none)
        self.assertEqual(job_none.cached_tokens, 0)
        self.assertEqual(gen.cache.copy_log, [])
        gen.assert_job_kv_owned_by_self(job_none)
        pt.validate_pagetable([job_a1, job_a2, job_none])

        job_b = gen.start_job(ids[:, :100], cache_salt = "org-b")
        gen.prefill_all(job_b)
        self.assertEqual(job_b.cached_tokens, 0)
        self.assertEqual(gen.cache.copy_log, [])
        gen.assert_job_kv_owned_by_self(job_b)
        pt.validate_pagetable([job_a1, job_a2, job_none, job_b])

        for j in (job_a1, job_a2, job_none, job_b):
            j.deallocate_pages()
        pt.validate_pagetable([])

    def test_partial_copy_ends_on_copy_align(self):
        gen = _StubGenerator(max_pages = 16)
        gen.cache.align = 4
        ids = _prompt(64)

        job_a = gen.start_job(ids)
        gen.prefill_all(job_a)
        job_a.deallocate_pages()

        gen.model.prefill_calls.clear()
        job_b = gen.start_job(ids)
        gen.prefill_all(job_b)
        self.assertEqual(gen.cache.copy_log[-1][2], 60)
        self.assertEqual(job_b.cached_tokens, 60)
        self.assertEqual(gen.model.prefill_calls[0][:2], (60, 3))
        gen.pagetable.validate_pagetable([job_b])
        job_b.deallocate_pages()

    def test_partial_copy_align_with_target_cache_draft(self):
        class _TargetCacheDraft:
            caps = {"draft_uses_target_cache": True}
            draft_verifier_params = {}
            def prefill(self, input_ids, params):
                pass

        gen = _StubGenerator(max_pages = 16)
        gen.cache.align = 4
        gen.draft_model = _TargetCacheDraft()
        gen.draft_cache = None
        ids = _prompt(64)

        job_a = gen.start_job(ids)
        gen.prefill_all(job_a)
        job_a.deallocate_pages()

        gen.model.prefill_calls.clear()
        job_b = gen.start_job(ids)
        gen.prefill_all(job_b)
        self.assertEqual(gen.cache.copy_log[-1][2], 60)
        self.assertEqual(job_b.cached_tokens, 60)
        self.assertEqual(gen.model.prefill_calls[0][:2], (60, 3))
        gen.pagetable.validate_pagetable([job_b])
        job_b.deallocate_pages()

    def test_partial_page0_full_copy_preserves_salt_hash(self):
        """
        Regression test for prefill() partial page-0 copy when best_match consumes the entire chunk
        (skipping the forward pass and the post-forward loop).
        """
        gen = _StubGenerator(max_pages = 16)
        pt = gen.pagetable
        ids = _prompt(64)

        # Tenant A runs short prompt -> partial page 0 (kv_position == 63)
        job_a1 = gen.start_job(ids, cache_salt = "org-a")
        gen.prefill_all(job_a1)
        gen.assert_job_kv_owned_by_self(job_a1)
        pt.validate_pagetable([job_a1])
        job_a1.deallocate_pages()

        # Tenant A runs exact same short prompt -> full partial copy, 0 forward tokens
        gen.model.prefill_calls.clear()
        gen.cache.copy_log.clear()
        job_a2 = gen.start_job(ids, cache_salt = "org-a")
        gen.prefill_all(job_a2)
        self.assertEqual(job_a2.cached_tokens, 63)
        self.assertEqual(gen.model.prefill_calls, [])
        self.assertEqual(len(gen.cache.copy_log), 1)
        p0_a2 = job_a2.sequences[0].allocated_pages[0]
        self.assertEqual(p0_a2.salt_hash, cache_salt_hash("org-a"))
        self.assertEqual(p0_a2.kv_position, 63)
        gen.assert_job_kv_owned_by_self(job_a2)
        pt.validate_pagetable([job_a2])
        job_a2.deallocate_pages()
        pt.validate_pagetable([])

        # Unsalted and Tenant B must NOT match either of Tenant A's partial page-0 copies
        for other_salt in (None, "org-b"):
            gen.cache.copy_log.clear()
            gen.model.prefill_calls.clear()
            job_other = gen.start_job(ids, cache_salt = other_salt)
            gen.prefill_all(job_other)
            self.assertEqual(job_other.cached_tokens, 0)
            self.assertEqual(gen.cache.copy_log, [])
            self.assertEqual(len(gen.model.prefill_calls), 1)
            self.assertEqual(gen.model.prefill_calls[0][1], 63)
            gen.assert_job_kv_owned_by_self(job_other)
            pt.validate_pagetable([job_other])
            job_other.deallocate_pages()

        # Extended prompt for Tenant A should partial-copy 63 tokens and prefill only the tail
        ids_ext = _prompt(90)
        gen.cache.copy_log.clear()
        gen.model.prefill_calls.clear()
        job_a3 = gen.start_job(ids_ext, cache_salt = "org-a")
        gen.prefill_all(job_a3)
        self.assertEqual(job_a3.cached_tokens, 63)
        self.assertEqual(len(gen.model.prefill_calls), 1)
        self.assertEqual(gen.model.prefill_calls[0][:2], (63, 26))
        gen.assert_job_kv_owned_by_self(job_a3)
        pt.validate_pagetable([job_a3])
        job_a3.deallocate_pages()
        pt.validate_pagetable([])

    def test_single_token_prompt_decode_isolated_before_page0_completion(self):
        """
        Regression test for 1-token prompts: prefill runs 0 tokens, so page 0 must already carry
        salt_hash from allocation before decode writes into it.
        """
        gen = _StubGenerator(max_pages = 16)
        pt = gen.pagetable
        ids = _prompt(1, offset = 500)

        job_a = gen.start_job(ids, cache_salt = "org-a", max_new_tokens = 64)
        self.assertTrue(job_a.is_prefill_done())
        self.assertEqual(job_a.sequences[0].allocated_pages[0].salt_hash, cache_salt_hash("org-a"))
        pt.validate_pagetable([job_a])

        for step in range(30):
            gen.decode_one_token(job_a, 501 + step)
        gen.assert_job_kv_owned_by_self(job_a)
        pt.validate_pagetable([job_a])

        # While job_a is still active, an unsalted job with the exact same generated prefix must NOT copy it
        probe_ids = _prompt(30, offset = 500)
        gen.cache.copy_log.clear()
        job_none = gen.start_job(probe_ids, cache_salt = None)
        gen.prefill_all(job_none)
        self.assertEqual(job_none.cached_tokens, 0)
        self.assertEqual(gen.cache.copy_log, [])
        gen.assert_job_kv_owned_by_self(job_none)
        pt.validate_pagetable([job_a, job_none])

        # Same-salt job DOES partial-copy job_a's page 0
        gen.cache.copy_log.clear()
        job_a2 = gen.start_job(probe_ids, cache_salt = "org-a")
        gen.prefill_all(job_a2)
        self.assertEqual(job_a2.cached_tokens, 29)
        gen.assert_job_kv_owned_by_self(job_a2)
        pt.validate_pagetable([job_a, job_none, job_a2])

        for j in (job_a, job_none, job_a2):
            j.deallocate_pages()
        pt.validate_pagetable([])

    def test_sub_ref_revert_and_revert_collision_do_not_leak(self):
        """
        Regression test for CachePage.sub_ref():
        1) Unwritten unique page reverts cleanly, restoring salt_hash and phash.
        2) If the reverted hash collides with a recreated copy, kv_position is cleared to 0 so the
           discarded page cannot match unsalted partial page-0 searches.
        """
        # Use a tiny 3-page table so unique allocations deterministically reuse unreferenced page 0
        gen = _StubGenerator(max_pages = 3)
        pt = gen.pagetable
        ids = _prompt(PAGE_SIZE + 1)

        # 1) Non-collision revert: Tenant A populates page 0 (P1)
        job_a1 = gen.start_job(ids, cache_salt = "org-a", max_new_tokens = 2)
        gen.prefill_all(job_a1)
        p1 = job_a1.sequences[0].allocated_pages[0]
        h_a = p1.phash
        job_a1.deallocate_pages()

        # Occupy the other 2 empty pages and force a third unique allocation onto P1 (backup + can_revert=True)
        # By using a 3-page job with short prompt, the 3rd unique page must take P1 without writing to it
        filler = gen.start_job(_prompt(10, offset = 900), cache_salt = "org-b", max_new_tokens = 2 * PAGE_SIZE)
        self.assertIn(p1, filler.sequences[0].allocated_pages)
        self.assertTrue(p1.can_revert)
        # Cancel filler without writing to P1 -> P1 reverts to Tenant A's page 0
        filler.deallocate_pages()
        self.assertEqual(p1.phash, h_a)
        self.assertEqual(p1.salt_hash, cache_salt_hash("org-a"))
        self.assertEqual(p1.kv_position, PAGE_SIZE)
        pt.validate_pagetable([])

        # 2) Collision on revert: hold P1 as an unwritten unique page while another Tenant A job recreates H_A
        gen2 = _StubGenerator(max_pages = 4)
        pt2 = gen2.pagetable
        job_a = gen2.start_job(ids, cache_salt = "org-a", max_new_tokens = 2)
        gen2.prefill_all(job_a)
        p_orig = job_a.sequences[0].allocated_pages[0]
        h_a2 = p_orig.phash
        job_a.deallocate_pages()

        # Put a different page into cache so p_orig is the oldest or force p_orig into a unique slot directly
        # Allocate 2 jobs so p_orig gets backed up as an unwritten unique page
        holder = gen2.start_job(_prompt(10, offset = 700), cache_salt = "org-b", max_new_tokens = 3 * PAGE_SIZE - 20)
        # Find p_orig in holder's pages (since 4 pages total and holder took 4 unique pages? No, 3 unique pages)
        if p_orig not in holder.sequences[0].allocated_pages:
            # Make p_orig the only unreferenced page and take it with a 1-page job
            holder2 = gen2.start_job(_prompt(10, offset = 800), cache_salt = "org-b", max_new_tokens = 2)
            self.assertIn(p_orig, holder2.sequences[0].allocated_pages)
            holder.deallocate_pages()
            holder = holder2
        self.assertTrue(p_orig.can_revert)
        self.assertEqual(p_orig.phash_revert, h_a2)
        self.assertEqual(p_orig.salt_hash_revert, cache_salt_hash("org-a"))

        # Recreate H_A in a fresh page while p_orig is still held unwritten
        job_a_recreate = gen2.start_job(ids, cache_salt = "org-a", max_new_tokens = 2)
        gen2.prefill_all(job_a_recreate)
        p_new = job_a_recreate.sequences[0].allocated_pages[0]
        self.assertIsNot(p_new, p_orig)
        self.assertEqual(p_new.phash, h_a2)

        # Now release holder without writing to p_orig -> p_orig reverts to h_a2, collides with p_new!
        holder.deallocate_pages()
        self.assertEqual(p_orig.kv_position, 0)
        self.assertIsNone(p_orig.prev_hash)
        self.assertIsNone(p_orig.salt_hash)
        pt2.validate_pagetable([job_a_recreate])
        job_a_recreate.deallocate_pages()

        # Unsalted job must NOT partial-match the discarded p_orig!
        gen2.cache.copy_log.clear()
        job_none = gen2.start_job(ids[:, :128], cache_salt = None, max_new_tokens = 2)
        gen2.prefill_all(job_none)
        self.assertEqual(job_none.cached_tokens, 0)
        self.assertEqual(gen2.cache.copy_log, [])
        gen2.assert_job_kv_owned_by_self(job_none)
        pt2.validate_pagetable([job_none])
        job_none.deallocate_pages()
        pt2.validate_pagetable([])

    def test_deferred_page0_checkpoint_and_rewind_preserve_salt_hash(self):
        """
        Verify banned-string deferred page-0 hashing and rewind both keep salt_hash intact so
        unsalted jobs cannot partial-match a deferred or rewound salted page 0.
        """
        gen = _StubGenerator(max_pages = 16)
        pt = gen.pagetable
        ids = _prompt(PAGE_SIZE - 4, offset = 200)
        job_a = gen.start_job(ids, cache_salt = "org-a", max_new_tokens = 32)
        gen.prefill_all(job_a)

        # Start a banned-string hold right before page 0 completes: the text so far is always its prefix
        new_ids = [200 + PAGE_SIZE - 4 + k for k in range(6)]
        job_a.set_banned_strings(["".join(f"t{i}" for i in new_ids) + "!"])
        for i in new_ids:
            gen.decode_one_token(job_a, i)

        # Page 0 completed while deferred: random hash, kv_position == PAGE_SIZE, salt_hash == org-a
        p0 = job_a.sequences[0].allocated_pages[0]
        p1 = job_a.sequences[0].allocated_pages[1]
        self.assertEqual(len(job_a.deferred_pages), 1)
        self.assertEqual(p0.kv_position, PAGE_SIZE)
        self.assertEqual(p0.salt_hash, cache_salt_hash("org-a"))
        self.assertIsNone(p0.prev_hash)
        self.assertEqual(p1.prev_hash, p0.phash)
        self.assertIsNone(p1.salt_hash)
        pt.validate_pagetable([job_a])

        # Unsalted job must NOT partial-match the deferred page 0
        gen.cache.copy_log.clear()
        job_none = gen.start_job(_prompt(128, offset = 200), cache_salt = None)
        gen.prefill_all(job_none)
        self.assertEqual(job_none.cached_tokens, 0)
        self.assertEqual(gen.cache.copy_log, [])
        none_p0 = job_none.sequences[0].allocated_pages[0]
        job_none.deallocate_pages()
        none_p0.clear()

        # Release checkpoint -> deferred page 0 receives salted content hash, p1 relinks to it
        job_a.hash_deferred_pages()
        job_a.checkpoint = None
        self.assertEqual(p0.salt_hash, cache_salt_hash("org-a"))
        self.assertEqual(p1.prev_hash, p0.phash)
        pt.validate_pagetable([job_a])

        # Simulate rewind into page 0 (as rewind_checkpoint does): update_hash(random_hash) + truncate kv_position
        p0.update_hash(random_hash())
        p0.kv_position = 150
        p1.kv_position = 0
        job_a.sequences[0].kv_position = 150
        self.assertEqual(p0.salt_hash, cache_salt_hash("org-a"))
        pt.validate_pagetable([job_a])

        # Neither unsalted nor another tenant can partial-match the rewound page 0
        for other_salt in (None, "org-b"):
            gen.cache.copy_log.clear()
            job_other = gen.start_job(_prompt(128, offset = 200), cache_salt = other_salt)
            gen.prefill_all(job_other)
            self.assertEqual(job_other.cached_tokens, 0)
            self.assertEqual(gen.cache.copy_log, [])
            gen.assert_job_kv_owned_by_self(job_other)
            other_p0 = job_other.sequences[0].allocated_pages[0]
            job_other.deallocate_pages()
            other_p0.clear()

        job_a.deallocate_pages()
        pt.validate_pagetable([])

    def test_requeue_preserves_cache_salt_and_hits_own_cache(self):
        gen = _StubGenerator(max_pages = 16)
        pt = gen.pagetable
        ids = _prompt(PAGE_SIZE + 10, offset = 300)

        job = gen.start_job(ids, cache_salt = "org-rq", max_new_tokens = 64, max_rq_tokens = 32)
        gen.prefill_all(job)
        for i in range(5):
            gen.decode_one_token(job, 1000 + i)
        gen.assert_job_kv_owned_by_self(job)
        pt.validate_pagetable([job])

        # Deallocate and requeue (mirrors Generator.iterate_gen requeue path)
        job.deallocate_pages()
        rq_job = job.prepare_for_requeue()
        self.assertEqual(rq_job.cache_salt, "org-rq")
        self.assertEqual(rq_job.salt_hash, cache_salt_hash("org-rq"))
        self.assertEqual(rq_job.sequences[0].salt_hash, cache_salt_hash("org-rq"))

        rq_job.allocate_pages()
        # Requeued job hits page 0 by salted hash
        self.assertEqual(rq_job.sequences[0].kv_position, PAGE_SIZE)
        gen.prefill_all(rq_job)
        gen.assert_job_kv_owned_by_self(rq_job)
        pt.validate_pagetable([rq_job])
        rq_job.deallocate_pages()

        # Unsalted job with the exact same prompt + generated prefix still misses completely
        gen.cache.copy_log.clear()
        job_none = gen.start_job(rq_job.sequences[0].input_ids.torch(), cache_salt = None)
        self.assertEqual(job_none.sequences[0].kv_position, 0)
        gen.prefill_all(job_none)
        self.assertEqual(job_none.cached_tokens, 0)
        self.assertEqual(gen.cache.copy_log, [])
        gen.assert_job_kv_owned_by_self(job_none)
        job_none.deallocate_pages()
        pt.validate_pagetable([])

    def test_mtp_omitted_page0_preserves_salt_and_hashes_cleanly(self):
        """
        With MTP, a (PAGE_SIZE + 1)-token prompt sets max_cached_pages = 0 so page 0 is allocated
        via add_ref_unique(), partial-copied up to PAGE_SIZE - 1, finished by 1 forward token, and
        then hashed via hash_completed_page() inside prefill().
        """
        gen = _StubGenerator(max_pages = 16, mtp_draft = True)
        pt = gen.pagetable
        ids = _prompt(PAGE_SIZE + 1, offset = 400)

        job_a1 = gen.start_job(ids, cache_salt = "org-mtp")
        self.assertEqual(job_a1.sequences[0].max_cached_pages, 0)
        self.assertEqual(job_a1.sequences[0].allocated_pages[0].salt_hash, cache_salt_hash("org-mtp"))
        gen.prefill_all(job_a1)
        p0 = job_a1.sequences[0].allocated_pages[0]
        self.assertEqual(p0.kv_position, PAGE_SIZE)
        self.assertEqual(p0.phash, job_a1.sequences[0].page_hashes[0])
        self.assertEqual(p0.salt_hash, cache_salt_hash("org-mtp"))
        gen.assert_job_kv_owned_by_self(job_a1)
        pt.validate_pagetable([job_a1])
        job_a1.deallocate_pages()

        # Same-salt MTP job reuses 255 tokens via partial copy and prefills only 1 token
        gen.model.prefill_calls.clear()
        job_a2 = gen.start_job(ids, cache_salt = "org-mtp")
        gen.prefill_all(job_a2)
        self.assertEqual(job_a2.cached_tokens, PAGE_SIZE - 1)
        self.assertEqual(len(gen.model.prefill_calls), 1)
        self.assertEqual(gen.model.prefill_calls[0][:2], (PAGE_SIZE - 1, 1))
        gen.assert_job_kv_owned_by_self(job_a2)
        pt.validate_pagetable([job_a2])
        job_a2.deallocate_pages()

        # Unsalted and other-salt MTP jobs get 0 cached tokens
        for other_salt in (None, "org-other"):
            gen.cache.copy_log.clear()
            job_other = gen.start_job(ids, cache_salt = other_salt)
            gen.prefill_all(job_other)
            self.assertEqual(job_other.cached_tokens, 0)
            self.assertEqual(gen.cache.copy_log, [])
            gen.assert_job_kv_owned_by_self(job_other)
            pt.validate_pagetable([job_other])
            job_other.deallocate_pages()
        pt.validate_pagetable([])

    def test_cpu_and_disk_tier_isolation_and_restore(self):
        gen = _StubGenerator(max_pages = 4, with_cpu_tier = True, with_disk_tier = True)
        pt = gen.pagetable
        ids = _prompt(PAGE_SIZE * 2 + 5, offset = 600)

        # Populate Tenant A's 2 pages in VRAM, then evict them into CPU + disk tiers via Tenant B
        job_a = gen.start_job(ids, cache_salt = "org-a", max_new_tokens = 2)
        gen.prefill_all(job_a)
        gen.assert_job_kv_owned_by_self(job_a)
        job_a.deallocate_pages()

        # Tenant B uses all 4 VRAM pages, evicting Tenant A's 2 completed pages into CPU + disk tiers
        job_b = gen.start_job(_prompt(PAGE_SIZE * 3 + 5, offset = 2000), cache_salt = "org-b", max_new_tokens = 2)
        gen.prefill_all(job_b)
        job_b.deallocate_pages()
        self.assertEqual(len(gen.cpu_page_cache.entries), 2)
        self.assertEqual(len(gen.disk_page_cache.pages), 2)

        # Tenant B and unsalted with Tenant A's tokens must miss VRAM, CPU tier, and disk tier
        for other_salt in ("org-b", None):
            before_tier = pt.metrics["alloc_tier_pages"]
            job_other = gen.start_job(ids, cache_salt = other_salt, max_new_tokens = 2)
            self.assertEqual(job_other.sequences[0].kv_position, 0)
            self.assertEqual(pt.metrics["alloc_tier_pages"], before_tier)
            job_other.deallocate_pages()

        # Tenant A restores both pages from CPU tier with proper salt_hash on page 0 only
        before_tier = pt.metrics["alloc_tier_pages"]
        job_a_cpu = gen.start_job(ids, cache_salt = "org-a", max_new_tokens = 2)
        self.assertEqual(job_a_cpu.sequences[0].kv_position, 2 * PAGE_SIZE)
        self.assertEqual(pt.metrics["alloc_tier_pages"], before_tier + 2)
        self.assertEqual(job_a_cpu.sequences[0].allocated_pages[0].salt_hash, cache_salt_hash("org-a"))
        self.assertIsNone(job_a_cpu.sequences[0].allocated_pages[0].prev_hash)
        self.assertIsNone(job_a_cpu.sequences[0].allocated_pages[1].salt_hash)
        gen.assert_job_kv_owned_by_self(job_a_cpu)
        pt.validate_pagetable([job_a_cpu])
        job_a_cpu.deallocate_pages()

        # Evict again, drop CPU tier entries so only disk tier holds Tenant A's pages -> restore from disk
        job_evict = gen.start_job(_prompt(PAGE_SIZE * 3 + 5, offset = 3000), cache_salt = "org-c", max_new_tokens = 2)
        gen.prefill_all(job_evict)
        job_evict.deallocate_pages()
        gen.cpu_page_cache.entries.clear()

        before_disk = pt.metrics["alloc_disk_pages"]
        job_a_disk = gen.start_job(ids, cache_salt = "org-a", max_new_tokens = 2)
        self.assertEqual(job_a_disk.sequences[0].kv_position, 2 * PAGE_SIZE)
        self.assertEqual(pt.metrics["alloc_disk_pages"], before_disk + 2)
        self.assertEqual(job_a_disk.sequences[0].allocated_pages[0].salt_hash, cache_salt_hash("org-a"))
        self.assertIsNone(job_a_disk.sequences[0].allocated_pages[1].salt_hash)
        gen.assert_job_kv_owned_by_self(job_a_disk)
        pt.validate_pagetable([job_a_disk])
        job_a_disk.deallocate_pages()
        pt.validate_pagetable([])

    def test_recurrent_cache_isolation_and_audit_sync(self):
        gen = _StubGenerator(max_pages = 16, with_recurrent = True)
        pt = gen.pagetable
        rc = gen.recurrent_cache
        ids = _prompt(PAGE_SIZE * 2 + 10, offset = 700)

        # Populate Tenant A's 2 pages and stash recurrent checkpoints under Tenant A's salted page hashes
        s_a1 = Sequence(ids, ids.clone(), salt_hash = cache_salt_hash("org-a"))
        s_a1.prepare(has_prefix_token = False, max_new_tokens = 16)
        s_a1.allocate_pages(pt, recurrent_cache = rc)
        for i in range(2):
            p = s_a1.allocated_pages[i]
            p.sequence.copy_(ids[:, i * PAGE_SIZE : (i + 1) * PAGE_SIZE])
            p.prev_hash = None if i == 0 else s_a1.allocated_pages[i - 1].phash
            p.salt_hash = s_a1.salt_hash if i == 0 else None
            p.kv_position = PAGE_SIZE
            p.update_hash()
            rc.stash(p.phash, {"tenant": "org-a", "page": i, "checkpoint_size": 1024})
        pt.deallocate_pages(s_a1.allocated_pages)
        pt.validate_pagetable([])

        # audit_recurrent_sync walks prev_hash to root (None); salted root must be recognized as anchored
        audit = pt.audit_recurrent_sync(rc)
        self.assertEqual(audit["stashes_anchored"], 2)
        self.assertEqual(audit["stashes_stranded"], 0)

        # Same salt resumes at page 2 with Tenant A's checkpoint
        s_a2 = Sequence(ids, ids.clone(), salt_hash = cache_salt_hash("org-a"))
        s_a2.prepare(has_prefix_token = False, max_new_tokens = 16)
        _, cached_pages, _, stashed = s_a2.allocate_pages(pt, recurrent_cache = rc)
        self.assertEqual(cached_pages, 2)
        self.assertEqual(s_a2.kv_position, 2 * PAGE_SIZE)
        self.assertEqual(stashed["tenant"], "org-a")
        self.assertEqual(stashed["page"], 1)
        pt.deallocate_pages(s_a2.allocated_pages)

        # Different salt and unsalted get 0 cached pages and no stashed recurrent state
        for other_salt in (cache_salt_hash("org-b"), None):
            s_other = Sequence(ids, ids.clone(), salt_hash = other_salt)
            s_other.prepare(has_prefix_token = False, max_new_tokens = 16)
            _, cached_pages, _, stashed = s_other.allocate_pages(pt, recurrent_cache = rc)
            self.assertEqual(cached_pages, 0)
            self.assertEqual(s_other.kv_position, 0)
            self.assertIsNone(stashed)
            pt.deallocate_pages(s_other.allocated_pages)
        pt.validate_pagetable([])

    def test_eviction_order_and_defrag_preserve_salted_trees(self):
        gen = _StubGenerator(max_pages = 12)
        pt = gen.pagetable
        ids = _prompt(PAGE_SIZE * 2 + 10, offset = 800)

        # Interleave identical-token 2-page chains for org-a, org-b, and unsalted
        for salt in ("org-a", "org-b", None):
            j = gen.start_job(ids, cache_salt = salt, max_new_tokens = 2)
            gen.prefill_all(j)
            j.deallocate_pages()

        # Tree eviction must prune tails (page 1) before their roots (page 0) for every tenant
        order = list(pt.build_eviction_order())
        by_salt_pos = {}
        for pos, p in enumerate(order):
            if p.kv_position == PAGE_SIZE:
                if p.prev_hash is None:
                    by_salt_pos[(p.salt_hash, 0)] = pos
                else:
                    parent = pt.unreferenced_pages[p.prev_hash]
                    by_salt_pos[(parent.salt_hash, 1)] = pos
        for s in (cache_salt_hash("org-a"), cache_salt_hash("org-b"), None):
            self.assertLess(by_salt_pos[(s, 1)], by_salt_pos[(s, 0)])

        # Force defragmenter to rotate pages and verify all salted trees remain intact & isolated
        pt.access_serial = pt.last_defrag_serial + pt.max_pages * 16
        with patch("exllamav3.generator.pagetable.ext.cache_rotate",
                   side_effect = lambda cache, rots, buf: gen.cache.rotate(rots.tolist())):
            pt.defrag()
        pt.validate_pagetable([])

        for salt in ("org-a", "org-b", None):
            j = gen.start_job(ids, cache_salt = salt, max_new_tokens = 2)
            self.assertEqual(j.sequences[0].kv_position, 2 * PAGE_SIZE)
            gen.prefill_all(j)
            gen.assert_job_kv_owned_by_self(j)
            pt.validate_pagetable([j])
            j.deallocate_pages()
        pt.validate_pagetable([])

    def _run_multitenant_stress(self, seed: int, steps: int, mtp_draft: bool):
        rng = random.Random(seed)
        gen = _StubGenerator(
            max_pages = 14,
            max_chunk_size = 512,
            mtp_draft = mtp_draft,
            with_cpu_tier = True,
            with_disk_tier = True,
        )
        pt = gen.pagetable
        tenants = ["tenant-a", "tenant-b", None]
        # Shared prompt pool intentionally includes boundary lengths (1, <256, 255, 256, 257, >512)
        base_seq = torch.arange(1000, 1800, dtype = torch.long).unsqueeze(0)
        alt_seq = torch.arange(2000, 2800, dtype = torch.long).unsqueeze(0)
        lengths = [1, 8, 64, 254, 255, 256, 257, 300, 512, 520]

        active: list[Job] = []
        next_tok = 5000
        defrags = 0
        partial_copies_before = len(gen.cache.copy_log)

        def total_used_pages():
            return len(pt.referenced_pages)

        for _ in range(steps):
            action = rng.choices(
                ["start", "prefill", "decode", "finish", "requeue", "drop_cpu_tier"],
                weights = [30, 35, 30, 22, 10, 4],
            )[0]

            if action == "start" and len(active) < 3:
                salt = rng.choice(tenants)
                src = base_seq if rng.random() < 0.75 else alt_seq
                length = rng.choice(lengths)
                max_new = rng.choice([4, 16, 64])
                needed = (length + max_new + PAGE_SIZE - 1) // PAGE_SIZE + 1
                if total_used_pages() + needed <= pt.max_pages - 1:
                    ids = src[:, :length].clone()
                    job = gen.start_job(ids, cache_salt = salt, max_new_tokens = max_new, max_rq_tokens = 32)
                    active.append(job)
                    gen.assert_job_kv_owned_by_self(job)

            elif action == "prefill" and active:
                job = rng.choice(active)
                if not job.is_prefill_done():
                    chunk = rng.choice([None, 256, 512])
                    gen.prefill_job(job, chunk_size = chunk)
                    gen.assert_job_kv_owned_by_self(job)

            elif action == "decode" and active:
                ready = [j for j in active if j.is_prefill_done()]
                if ready:
                    job = rng.choice(ready)
                    seq = job.sequences[0]
                    if seq.kv_position < len(seq.allocated_pages) * PAGE_SIZE - 1 and job.new_tokens < job.max_new_tokens - 1:
                        next_tok += 1
                        tok = int(base_seq[0, seq.kv_position % base_seq.shape[-1]].item()) if rng.random() < 0.5 else next_tok
                        gen.decode_one_token(job, tok)
                        gen.assert_job_kv_owned_by_self(job)

            elif action == "requeue" and active:
                ready = [j for j in active if j.is_prefill_done() and j.new_tokens > 0 and j.new_tokens < j.max_new_tokens]
                if ready:
                    job = rng.choice(ready)
                    active.remove(job)
                    job.deallocate_pages()
                    rq_job = job.prepare_for_requeue()
                    needed = (len(rq_job.sequences[0].input_ids) + rq_job.max_rq_tokens + PAGE_SIZE) // PAGE_SIZE
                    if total_used_pages() + needed <= pt.max_pages - 1:
                        rq_job.allocate_pages()
                        active.append(rq_job)
                        gen.assert_job_kv_owned_by_self(rq_job)

            elif action == "finish" and active:
                job = rng.choice(active)
                active.remove(job)
                job.deallocate_pages()
                # Exercise defrag when the cache drains to idle
                if not active and rng.random() < 0.5:
                    pt.access_serial = pt.last_defrag_serial + pt.max_pages * 16
                    with patch("exllamav3.generator.pagetable.ext.cache_rotate",
                               side_effect = lambda cache, rots, buf: gen.cache.rotate(rots.tolist())):
                        pt.defrag()
                    defrags += 1

            elif action == "drop_cpu_tier":
                # Force subsequent restores to promote from disk tier
                gen.cpu_page_cache.entries.clear()

            pt.validate_pagetable(active)
            for j in active:
                gen.assert_job_kv_owned_by_self(j)

        for j in active:
            j.deallocate_pages()
        pt.validate_pagetable([])

        # Confirm the stress run actually exercised evictions, cache hits, and partial copies
        self.assertGreater(pt.metrics["evictions_live"], 0)
        self.assertGreater(pt.metrics["alloc_cached_pages"], 0)
        self.assertGreater(len(gen.cache.copy_log) - partial_copies_before, 0)

    def test_randomized_multitenant_stress_no_kv_leak(self):
        """
        Randomized multi-tenant stress test over a tight page table exercising concurrent jobs,
        chunked prefill, partial page-0 reuse, decode crossing page boundaries, cancellations
        (reverts + revert collisions), requeues, defrag, and CPU/disk tier evictions/restores.
        """
        self._run_multitenant_stress(seed = 20261209, steps = 500, mtp_draft = False)
        self._run_multitenant_stress(seed = 20261210, steps = 300, mtp_draft = True)


if __name__ == "__main__":
    unittest.main()
