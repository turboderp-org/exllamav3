"""Unit & wiring tests for upgraded hybrid_draft_tokens (BC_SAM pre-draft skip and local edit resync)."""

from types import SimpleNamespace
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.generator.generator import Generator
from exllamav3.generator.job import Job
from exllamav3.util.tensor import SeqTensor


def _make_job(seq_ids: list[int], kv_position: int | None = None):
    job = Job.__new__(Job)
    st = SeqTensor.from_tensor(torch.tensor([seq_ids], dtype=torch.long), seq_dim=-1)
    job.sequences = [SimpleNamespace(sequence_ids=st, kv_position=(len(seq_ids) - 1 if kv_position is None else kv_position))]
    job.sam = ext.BC_SAM()
    job.sam_match = None
    job._hybrid_last_end = None
    job._hybrid_pending_end = None
    job.checkpoint = None
    job.forced_ids = None
    job.new_tokens = 10
    job.min_new_tokens = 0
    job.filters = []
    job.sampler = SimpleNamespace(reqs_past_ids=False)
    job.time_first_token = 1.0
    job.is_prefill_done = lambda: True
    return job


def test_hybrid_cold_match_and_local_edit_resync():
    prompt = list(range(100, 220))
    # Cold match: 8 matching tokens from prompt[10:18] triggers a 31-token burst
    job = _make_job(prompt + list(range(110, 118)))
    cont, matched, ok = job.match_hybrid_draft(31, min_match=8)
    assert ok is True
    assert matched >= 8
    assert cont[0].tolist() == list(range(118, 149))
    assert job._hybrid_pending_end == 18

    # Simulate partial acceptance of 10 draft tokens (cursor advances to 28, not 18+31=49)
    job._hybrid_last_end = job._hybrid_pending_end + 10
    job._hybrid_pending_end = None

    # Small edit: replace 2 tokens (rename), then 4 matching tokens -> resyncs in 4
    edited = prompt + list(range(110, 128)) + [9991, 9992] + list(range(130, 134))
    job.sequences[0].sequence_ids = SeqTensor.from_tensor(torch.tensor([edited], dtype=torch.long), seq_dim=-1)
    cont2, matched2, ok2 = job.match_hybrid_draft(31, min_match=8)
    assert ok2 is True
    assert matched2 == 4
    assert cont2[0].tolist() == list(range(134, 165))


def test_hybrid_cold_match_rejects_short_noise():
    prompt = list(range(100, 220))
    # Only 4 matching tokens with no prior lock-on should NOT fire when min_match=8
    job = _make_job(prompt + list(range(110, 114)))
    cont, matched, ok = job.match_hybrid_draft(31, min_match=8)
    assert ok is False
    assert matched == 4
    assert cont.numel() == 0


def test_pre_hybrid_skips_neural_draft_and_handles_batch():
    gen = Generator.__new__(Generator)
    gen.hybrid_draft_tokens = 31
    gen.hybrid_min_match = 8
    gen._hybrid_can_skip_draft = True
    gen._hybrid_skipped_draft = False
    gen._draft_conf_round = None
    gen.hybrid_rounds = 0

    prompt = list(range(100, 220))
    j1 = _make_job(prompt + list(range(110, 118)))
    j2 = _make_job(prompt + list(range(120, 128)))
    gen.active_jobs = [j1, j2]

    # Batched bsz=2 pre-draft skip when both jobs lock on
    out = gen._try_pre_hybrid_gen(31)
    assert out is not None and tuple(out.shape) == (2, 31)
    assert out[0].tolist() == list(range(118, 149))
    assert out[1].tolist() == list(range(128, 159))
    assert gen._hybrid_skipped_draft is True
    assert gen.hybrid_rounds == 1

    # Partial batch (j2 does not match): pre-draft returns None so post-draft iterate_hybrid_gen handles it
    j_miss = _make_job(prompt + list(range(500, 520)))
    gen.active_jobs = [j1, j_miss]
    gen._hybrid_skipped_draft = False
    assert gen._try_pre_hybrid_gen(31) is None
    assert gen._hybrid_skipped_draft is False

    # Unsettled sequence (token healing: >1 uncached tokens) skips cleanly
    j1.sequences[0].kv_position = len(j1.sequences[0].sequence_ids) - 3
    gen.active_jobs = [j1]
    assert gen._try_pre_hybrid_gen(31) is None
