"""CPU-only tests for banned-string buffering at generation termination.

The job is driven directly with a small tokenizer and no model/cache. This exercises
``Job.receive_sample`` without requiring a GPU.
"""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.generator.job import Job
from exllamav3.util.tensor import SeqTensor

pytestmark = pytest.mark.nogpu


STOP_TOKEN = 2


class _Tokenizer:
    pieces = {0: "a", 1: "b", 2: "<eos>", 3: "c", 4: "x"}

    def get_id_to_piece_list(self, decode_special_tokens):
        if decode_special_tokens:
            return self.pieces
        return {token: "" if token == STOP_TOKEN else piece for token, piece in self.pieces.items()}

    def decode(self, ids, decode_special_tokens=False):
        pieces = self.get_id_to_piece_list(decode_special_tokens)
        return ["".join(pieces[int(token)] for token in ids.flatten())]


def _make_job(decode_special_tokens=False):
    job = Job(
        input_ids=torch.tensor([[0]], dtype=torch.long),
        max_new_tokens=10,
        stop_conditions=[STOP_TOKEN],
        banned_strings=["abc"],
        decode_special_tokens=decode_special_tokens,
    )
    job.generator = SimpleNamespace(
        tokenizer=_Tokenizer(),
        recurrent_cache=None,
        draft_model=None,
        ngram_match_min=0,
        hybrid_draft_tokens=0,
    )
    job.sequences[0].kv_position = 0
    job.sequences[0].allocated_pages = []
    job.held_tokens = SeqTensor((1, 0), dtype=torch.long, seq_dim=-1)
    job.held_k_tokens = SeqTensor((1, 0, 0), dtype=torch.long, seq_dim=1)
    job.held_k_probs = SeqTensor((1, 0, 0), dtype=torch.float, seq_dim=1)
    job.held_probs = SeqTensor((1, 0), dtype=torch.float, seq_dim=-1)
    job.held_logits = SeqTensor((1, 0, 5), dtype=torch.float, seq_dim=1)
    job.max_rq_tokens = 1000
    job.rq_margin = 0
    job.time_first_prefill = job.time_first_token = job.time_enqueue = 0.0
    job.rq_prompt_tokens = 1
    job.cached_pages = job.cached_tokens = 0
    return job


def _sample(job, token):
    results = []
    job.receive_sample(
        None,
        torch.tensor([[token]], dtype=torch.long),
        None,
        None,
        None,
        results,
    )
    assert len(results) == 1
    return results[0]


def test_stop_token_flushes_unresolved_banned_prefix():
    # "a" is only a prefix of the banned string "abc", so it is held back.
    # Decoding special tokens also verifies that the EOS piece itself is not flushed.
    job = _make_job(decode_special_tokens = True)
    assert "text" not in _sample(job, 0)
    final = _sample(job, STOP_TOKEN)

    assert final["eos"] is True
    assert final["eos_reason"] == "stop_token"
    assert final["text"] == "a"
    assert final["full_completion"] == "a"
    assert final["token_ids"].tolist() == [[0]]
    assert "<eos>" not in final["text"]
    assert job.held_text == ""
    assert len(job.held_tokens) == 0


def test_complete_banned_string_is_still_suppressed():
    job = _make_job()
    _sample(job, 0)
    _sample(job, 1)
    final = _sample(job, 3)

    assert final["suppressed_text"] == "abc"
    assert final["suppressed_tokens"].tolist() == [[0, 1, 3]]
    assert "text" not in final
    assert job.full_completion == ""
    assert len(job.sequences[0].sequence_ids) == 1
    assert job.new_tokens == 0
