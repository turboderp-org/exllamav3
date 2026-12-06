from types import SimpleNamespace

import pytest
import torch

from exllamav3 import Generator, Job
from exllamav3.constants import PAGE_SIZE

pytestmark = pytest.mark.nogpu


@pytest.fixture
def gen():
    gen = Generator.__new__(Generator)
    gen.tokenizer = SimpleNamespace(
        encode = lambda text, **kwargs: torch.zeros((1, len(text)), dtype = torch.long),
    )
    gen.model = SimpleNamespace(caps = {})
    gen.pagetable = SimpleNamespace(max_pages = 1, access_serial = 0)
    gen.max_total_tokens = PAGE_SIZE
    gen.max_batch_size = 1
    gen.max_draft_tokens = 0
    gen.padded_vocab_size = 32
    gen.recurrent_cache = gen.disk_page_cache = gen.ngram_corpus = None
    gen.mtp_draft = gen.ngram_match_min = gen.hybrid_draft_tokens = 0
    gen.job_serial = 0
    gen.pending_jobs = []
    gen.active_jobs = []
    return gen


def test_generate_rejected_batch_preserves_existing_jobs(gen):
    existing = Job(input_ids = torch.tensor([[1, 2]]), max_new_tokens = 1)
    gen.enqueue(existing)

    with pytest.raises(AssertionError, match="cannot be enqueued"):
        gen.generate(["short", "x" * (PAGE_SIZE + 1)], max_new_tokens = 1)

    assert gen.pending_jobs == [existing]


def test_generate_retries_after_rejected_batch(gen):
    drained = []
    gen.on_queue_drained = lambda: drained.append(True)

    with pytest.raises(AssertionError, match="cannot be enqueued"):
        gen.generate(["short", "x" * (PAGE_SIZE + 1)], max_new_tokens = 1)

    assert gen.num_remaining_jobs() == 0
    assert drained == [True]

    def iterate():
        job = gen.pending_jobs.pop(0)
        return [{"stage": "streaming", "eos": True, "serial": job.serial_number, "text": " result"}]

    gen.iterate = iterate
    assert gen.generate("retry", max_new_tokens = 1) == "retry result"


def test_generate_build_failure_does_not_enqueue(gen):
    with pytest.raises(AssertionError, match="Unexpected type"):
        gen.generate(["short", 123], max_new_tokens = 1)

    assert gen.num_remaining_jobs() == gen.job_serial == 0


def test_generate_single_rejection_does_not_cancel(gen):
    def cancel(job):
        pytest.fail("A job that was never queued was cancelled")

    gen.cancel = cancel
    with pytest.raises(AssertionError, match="cannot be enqueued"):
        gen.generate("x" * (PAGE_SIZE + 1), max_new_tokens = 1)


def test_generate_rolls_back_job_if_prefetch_fails_after_append(gen):
    def prefetch(hashes, serial):
        raise RuntimeError("prefetch failed")

    gen.disk_page_cache = SimpleNamespace(prefetch = prefetch)
    gen.on_queue_drained = lambda: None
    with pytest.raises(RuntimeError, match="prefetch failed"):
        gen.generate("short", max_new_tokens = 1)

    assert gen.num_remaining_jobs() == 0
