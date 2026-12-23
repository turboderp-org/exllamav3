"""Wiring tests for Job.receive_logits taped sampling (CPU-only)."""

import random
import types

import pytest
import torch

from exllamav3.generator.job import Job
from exllamav3.generator.sampler.tape import tape_rand_u32


class FakeSampler:
    fused_only = False
    reqs_torch_seed = False
    reqs_past_ids = False

    def __init__(self, token=7):
        self.token = token
        self.rand_u32s = []

    def forward(self, logits, sequence_ids=None, rand_u32=None, tokenizer=None,
                logit_mask=None, return_state=False):
        self.rand_u32s.append(rand_u32)
        return torch.tensor([[self.token]], dtype=torch.long)


def make_job(seed=42, spec_mode="ze", seq_len=10, sampler=None):
    job = object.__new__(Job)
    job.seed = seed
    job.spec_mode = spec_mode
    job.rng = random.Random(seed) if seed is not None else random.Random()
    job.new_tokens = 1
    job.forced_ids = None
    job.sampler = sampler or FakeSampler()
    job.current_device_ids = None
    job.generator = types.SimpleNamespace(tokenizer=None)
    job.device_logit_mask = None
    job.return_probs = False
    job.return_top_tokens = 0
    job.sequences = [types.SimpleNamespace(sequence_ids=list(range(seq_len)))]
    return job


def test_taped_sampling_uses_position_derived_rand_u32():
    job = make_job(seed=42, spec_mode="ze", seq_len=10)
    logits = torch.zeros(1, 8)
    job.receive_logits(logits)
    job.receive_logits(logits, position_offset=1)
    job.receive_logits(logits, position_offset=2)
    assert job.sampler.rand_u32s == [
        tape_rand_u32(42, 10), tape_rand_u32(42, 11), tape_rand_u32(42, 12)
    ]
    assert job.rng.getstate() == random.Random(42).getstate()


def test_standard_mode_uses_sequential_rng():
    job = make_job(seed=42, spec_mode="standard", seq_len=10)
    logits = torch.zeros(1, 8)
    job.receive_logits(logits)
    job.receive_logits(logits, position_offset=1)
    rng = random.Random(42)
    assert job.sampler.rand_u32s == [rng.randint(0, (1 << 32) - 1) for _ in range(2)]


def test_taped_mode_without_seed_falls_back_to_rng():
    job = make_job(seed=None, spec_mode="ze", seq_len=3)
    assert job.tape_enabled is False
    job.receive_logits(torch.zeros(1, 4))
    assert job.sampler.rand_u32s[0] is not None
