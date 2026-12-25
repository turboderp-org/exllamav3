"""CPU-only tests for banned-string buffering at generation termination and at cache page boundaries.

The job is driven directly with a small tokenizer and no model/cache. This exercises
``Job.receive_sample`` without requiring a GPU.
"""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.job import Job
from exllamav3.util.tensor import SeqTensor

pytestmark = pytest.mark.nogpu


STOP_TOKEN = 2


class _Tokenizer:
    pieces = {0: "a", 1: "b", 2: "<eos>", 3: "c", 4: "x", 5: "\ufffd"}

    def get_id_to_piece_list(self, decode_special_tokens):
        if decode_special_tokens:
            return self.pieces
        return {token: "" if token == STOP_TOKEN else piece for token, piece in self.pieces.items()}

    def decode(self, ids, decode_special_tokens=False):
        pieces = self.get_id_to_piece_list(decode_special_tokens)
        return ["".join(pieces[int(token)] for token in ids.flatten())]


def _make_job(
    decode_special_tokens=False,
    return_probs=False,
    return_top_tokens=0,
    return_logits=False,
    max_new_tokens=10,
    stop_conditions=(STOP_TOKEN,),
    banned_strings=("abc",),
    filters=None,
):
    job = Job(
        input_ids=torch.tensor([[0]], dtype=torch.long),
        max_new_tokens=max_new_tokens,
        stop_conditions=list(stop_conditions) if stop_conditions is not None else None,
        banned_strings=list(banned_strings) if banned_strings is not None else None,
        decode_special_tokens=decode_special_tokens,
        return_probs=return_probs,
        return_top_tokens=return_top_tokens,
        return_logits=return_logits,
        filters=filters,
    )
    job.generator = SimpleNamespace(
        tokenizer=_Tokenizer(),
        recurrent_cache=None,
        draft_model=None,
        ngram_match_min=0,
        hybrid_draft_tokens=0,
        padded_vocab_size=5,
    )
    job.sequences[0].kv_position = 0
    job.sequences[0].allocated_pages = []
    job.held_tokens = SeqTensor((1, 0), dtype=torch.long, seq_dim=-1)
    job.held_k_tokens = SeqTensor((1, 0, return_top_tokens), dtype=torch.long, seq_dim=1)
    job.held_k_probs = SeqTensor((1, 0, return_top_tokens), dtype=torch.float, seq_dim=1)
    job.held_probs = SeqTensor((1, 0), dtype=torch.float, seq_dim=-1)
    job.held_logits = SeqTensor((1, 0, 5), dtype=torch.float, seq_dim=1)
    job.max_rq_tokens = 1000
    job.rq_margin = 0
    job.time_first_prefill = job.time_first_token = job.time_enqueue = 0.0
    job.rq_prompt_tokens = 1
    job.cached_pages = job.cached_tokens = 0
    return job


def _sample(job, token, logits=None, k_tokens=None, k_probs=None, prob=None):
    results = []
    job.receive_sample(
        logits,
        torch.tensor([[token]], dtype=torch.long),
        k_tokens,
        k_probs,
        prob,
        results,
    )
    assert len(results) == 1
    return results[0]


def test_stop_token_flushes_unresolved_banned_prefix():
    # "a" is only a prefix of the banned string "abc", so it is held back.
    # Decoding special tokens also verifies that the EOS piece itself is not flushed.
    job = _make_job(decode_special_tokens = True, return_probs = True, return_top_tokens = 2, return_logits = True)
    logits_a = torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0]]])
    k_tok_a = torch.tensor([[[0, 1]]])
    k_prob_a = torch.tensor([[[0.7, 0.3]]])
    prob_a = torch.tensor([[0.7]])
    assert "text" not in _sample(job, 0, logits=logits_a, k_tokens=k_tok_a, k_probs=k_prob_a, prob=prob_a)

    logits_eos = torch.tensor([[[9.0, 8.0, 7.0, 6.0, 5.0]]])
    k_tok_eos = torch.tensor([[[STOP_TOKEN, 0]]])
    k_prob_eos = torch.tensor([[[0.9, 0.1]]])
    prob_eos = torch.tensor([[0.9]])
    final = _sample(job, STOP_TOKEN, logits=logits_eos, k_tokens=k_tok_eos, k_probs=k_prob_eos, prob=prob_eos)

    assert final["eos"] is True
    assert final["eos_reason"] == "stop_token"
    assert final["text"] == "a"
    assert final["full_completion"] == "a"
    assert final["token_ids"].tolist() == [[0]]
    assert torch.equal(final["token_probs"], prob_a)
    assert torch.equal(final["top_k_tokens"], k_tok_a)
    assert torch.equal(final["top_k_probs"], k_prob_a)
    assert torch.equal(final["logits"], logits_a)
    assert "<eos>" not in final["text"]
    assert "held" not in final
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


def test_stop_string_completed_at_max_new_tokens():
    job = _make_job(max_new_tokens=2, stop_conditions=["b"], banned_strings=None)
    r1 = _sample(job, 0)
    assert r1["text"] == "a"
    assert r1["eos"] is False

    final = _sample(job, 1)
    assert final["eos"] is True
    assert final["eos_reason"] == "stop_string"
    assert final["eos_triggering_string"] == "b"
    assert "text" not in final
    assert final["full_completion"] == "a"
    assert final["held"]["text"] == "b"

    # Multi-token stop string completed on the last allowed token
    job2 = _make_job(max_new_tokens=2, stop_conditions=["ab"], banned_strings=None)
    assert "text" not in _sample(job2, 0)
    final2 = _sample(job2, 1)
    assert final2["eos"] is True
    assert final2["eos_reason"] == "stop_string"
    assert final2["eos_triggering_string"] == "ab"
    assert "text" not in final2
    assert final2["full_completion"] == ""
    assert final2["held"]["text"] == "ab"


def test_partial_stop_string_flushes_at_max_new_tokens():
    job = _make_job(max_new_tokens=2, stop_conditions=["abc"], banned_strings=None)
    assert "text" not in _sample(job, 0)
    final = _sample(job, 1)

    assert final["eos"] is True
    assert final["eos_reason"] == "max_new_tokens"
    assert final["text"] == "ab"
    assert final["full_completion"] == "ab"
    assert final["new_tokens"] == 2


def test_banned_string_completed_at_max_new_tokens_rewinds():
    job = _make_job(max_new_tokens=3, stop_conditions=None, banned_strings=["abc"])
    assert "text" not in _sample(job, 0)
    assert "text" not in _sample(job, 1)
    rewound = _sample(job, 3)

    assert rewound["eos"] is False
    assert rewound["suppressed_text"] == "abc"
    assert rewound["suppressed_tokens"].tolist() == [[0, 1, 3]]
    assert job.new_tokens == 0
    assert job.full_completion == ""

    r = _sample(job, 4)
    assert r["eos"] is False
    assert r["text"] == "x"
    assert job.new_tokens == 1


def test_partial_banned_string_flushes_at_max_new_tokens():
    job = _make_job(max_new_tokens=2, stop_conditions=None, banned_strings=["abc"])
    assert "text" not in _sample(job, 0)
    final = _sample(job, 1)

    assert final["eos"] is True
    assert final["eos_reason"] == "max_new_tokens"
    assert final["text"] == "ab"
    assert final["full_completion"] == "ab"
    assert job.checkpoint is None


def test_stop_string_completed_on_end_filter():
    class _EndOnB:
        def feed(self, token):
            return token == 1
        def rewind(self, n):
            pass

    job = _make_job(max_new_tokens=10, stop_conditions=["b"], banned_strings=None, filters=[_EndOnB()])
    assert _sample(job, 0)["text"] == "a"
    final = _sample(job, 1)

    assert final["eos"] is True
    assert final["eos_reason"] == "stop_string"
    assert final["eos_triggering_string"] == "b"
    assert "text" not in final
    assert final["full_completion"] == "a"


def _page_boundary_job():
    # One full page of context, whose last token has been fed: the next sample completes the page
    job = _make_job()
    seq = job.sequences[0]
    seq.sequence_ids.append(torch.full((1, PAGE_SIZE - 1), 4, dtype=torch.long))
    seq.kv_position = PAGE_SIZE - 1
    seq.allocated_pages = [
        SimpleNamespace(kv_position=PAGE_SIZE, phash=b"0", prev_hash=None, can_revert=False, update_hash=lambda h: None),
        SimpleNamespace(kv_position=0, phash=b"1", prev_hash=None, can_revert=False),
    ]
    hashed = []
    job.hash_completed_page = lambda seq, page_idx: hashed.append(page_idx)
    return job, hashed


def test_page_completed_as_hold_starts_is_not_hashed_before_rewind():
    # Hashing the page can merge it with another job's identical page, which a rewind may not truncate
    job, hashed = _page_boundary_job()
    for token in (0, 1, 3):
        r = _sample(job, token)
        assert hashed == []
    assert r["suppressed_text"] == "abc"
    seq = job.sequences[0]
    assert seq.kv_position == seq.allocated_pages[0].kv_position == PAGE_SIZE - 1

    # The page completes again with the next token, which holds nothing
    seq.allocated_pages[0].kv_position = PAGE_SIZE
    _sample(job, 4)
    assert hashed == [0]


def test_page_completed_by_incomplete_character_is_hashed_after_rewind():
    # A rewind keeps the checkpoint with offset 0. Nothing is held then, so the page must not stay deferred
    job, hashed = _page_boundary_job()
    for token in (0, 1, 3):
        _sample(job, token)
    job.sequences[0].allocated_pages[0].kv_position = PAGE_SIZE
    assert "text" not in _sample(job, 5)
    assert job.checkpoint["offset"] == 0
    assert hashed == [0]


@pytest.mark.parametrize("tokens", [(4,), (0, 4), (0, STOP_TOKEN)])
def test_completed_page_is_hashed_once_nothing_is_held(tokens):
    job, hashed = _page_boundary_job()
    for token in tokens:
        assert hashed == []
        _sample(job, token)
    assert hashed == [0]
