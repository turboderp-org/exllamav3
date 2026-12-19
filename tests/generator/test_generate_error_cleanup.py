"""
Regression tests for Generator.generate() sibling-job cleanup on contained per-job errors.

When one job in a generate() batch fails and reap_failed_job() emits a stage="error" result,
remaining active and pending jobs from that batch must be cancelled before the error is raised
so they do not stay queued and trigger KeyError on order[serial] in a subsequent generate() call.
"""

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
    gen.pagetable = SimpleNamespace(max_pages = 8, access_serial = 0)
    gen.max_total_tokens = 8 * PAGE_SIZE
    gen.max_batch_size = 2
    gen.max_draft_tokens = 0
    gen.padded_vocab_size = 32
    gen.recurrent_cache = gen.disk_page_cache = gen.ngram_corpus = None
    gen.mtp_draft = gen.ngram_match_min = gen.hybrid_draft_tokens = 0
    gen.job_serial = 0
    gen.pending_jobs = []
    gen.active_jobs = []
    gen.drained_calls = 0
    gen.on_queue_drained = lambda: setattr(gen, "drained_calls", gen.drained_calls + 1)
    return gen


def test_generate_contained_error_cancels_siblings_and_allows_retry(gen):
    cleaned = []

    def iterate_fail():
        # Batch of 3: job 0 and job 1 activate, job 2 stays pending; job 1 fails in prefill
        # and is reaped while job 0 remains active.
        j0 = gen.pending_jobs.pop(0)
        j1 = gen.pending_jobs.pop(0)
        j0.commit_recurrent_checkpoint = lambda: cleaned.append(("checkpoint", j0.serial_number))
        j0.deallocate_pages = lambda: cleaned.append(("deallocate", j0.serial_number))
        gen.active_jobs.append(j0)
        return [
            {"stage": "started", "eos": False, "serial": j0.serial_number, "job": j0},
            {"stage": "started", "eos": False, "serial": j1.serial_number, "job": j1},
            {"stage": "error", "eos": True, "serial": j1.serial_number, "job": j1,
             "error": RuntimeError("simulated prefill OOM")},
        ]

    gen.iterate = iterate_fail
    with pytest.raises(RuntimeError, match = "simulated prefill OOM"):
        gen.generate(["aaa", "bbb", "ccc"], max_new_tokens = 1)

    assert gen.active_jobs == []
    assert gen.pending_jobs == []
    assert cleaned == [("checkpoint", 0), ("deallocate", 0)]
    assert gen.drained_calls == 1

    # Subsequent generate() must not see leftover jobs or raise KeyError on order[r["serial"]].
    def iterate_ok():
        job = gen.pending_jobs.pop(0)
        return [{"stage": "streaming", "eos": True, "serial": job.serial_number, "text": " ok"}]

    gen.iterate = iterate_ok
    assert gen.generate("next", max_new_tokens = 1) == "next ok"


def test_generate_contained_error_preserves_preexisting_jobs(gen):
    existing = Job(input_ids = torch.tensor([[1, 2]]), max_new_tokens = 1)
    gen.enqueue(existing)
    deallocated = []

    def iterate_fail():
        # Activate this batch's two jobs while leaving the pre-existing job untouched.
        j0 = gen.pending_jobs.pop(1)
        j1 = gen.pending_jobs.pop(1)
        j0.commit_recurrent_checkpoint = lambda: None
        j0.deallocate_pages = lambda: deallocated.append(j0.serial_number)
        gen.active_jobs.append(j0)
        return [
            {"stage": "error", "eos": True, "serial": j1.serial_number, "job": j1,
             "error": RuntimeError("batch failure")},
        ]

    gen.iterate = iterate_fail
    with pytest.raises(RuntimeError, match = "batch failure"):
        gen.generate(["aaa", "bbb"], max_new_tokens = 1)

    assert gen.active_jobs == []
    assert gen.pending_jobs == [existing]
    assert deallocated == [1]
    assert gen.drained_calls == 0
