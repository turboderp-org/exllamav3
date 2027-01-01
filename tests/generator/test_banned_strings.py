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
    # A rewind keeps the checkpoint with offset 0. Accepting a non-banned incomplete UTF-8 token
    # advances past that frontier, so the deferred page must be hashed and the stale checkpoint cleared
    job, hashed = _page_boundary_job()
    for token in (0, 1, 3):
        _sample(job, token)
    job.sequences[0].allocated_pages[0].kv_position = PAGE_SIZE
    assert "text" not in _sample(job, 5)
    assert job.checkpoint is None
    assert hashed == [0]


@pytest.mark.parametrize("tokens", [(4,), (0, 4), (0, STOP_TOKEN)])
def test_completed_page_is_hashed_once_nothing_is_held(tokens):
    job, hashed = _page_boundary_job()
    for token in tokens:
        assert hashed == []
        _sample(job, token)
    assert hashed == [0]


class _PieceTokenizer:
    def __init__(self, pieces, decode_fn=None):
        self.pieces = pieces
        self._decode_fn = decode_fn

    def get_id_to_piece_list(self, decode_special_tokens):
        return self.pieces

    def decode(self, ids, decode_special_tokens=False):
        toks = [int(token) for token in ids.flatten()]
        if self._decode_fn is not None:
            return [self._decode_fn(toks)]
        return ["".join(self.pieces[t] for t in toks)]


def _make_piece_job(
    pieces,
    banned_strings,
    stop_conditions=None,
    max_new_tokens=20,
    return_probs=False,
    return_top_tokens=0,
    return_logits=False,
    filters=None,
    decode_fn=None,
):
    vocab_size = max(pieces) + 1
    job = _make_job(
        max_new_tokens=max_new_tokens,
        stop_conditions=stop_conditions,
        banned_strings=banned_strings,
        return_probs=return_probs,
        return_top_tokens=return_top_tokens,
        return_logits=return_logits,
        filters=filters,
    )
    job.generator.tokenizer = _PieceTokenizer(pieces, decode_fn=decode_fn)
    job.generator.padded_vocab_size = vocab_size
    job.held_logits = SeqTensor((1, 0, vocab_size), dtype=torch.float, seq_dim=1)
    # Pre-allocate an unpinned CPU mask so nogpu tests can exercise prepare_logit_mask without CUDA
    job.pinned_logit_mask = torch.empty((1, vocab_size), dtype=torch.half, device="cpu")
    job.logits_device = torch.device("cpu")
    return job


def _blocked_ids(job):
    job.prepare_logit_mask()
    if job.device_logit_mask is None:
        return []
    return torch.nonzero(torch.isneginf(job.device_logit_mask[0]), as_tuple=False).flatten().tolist()


def test_partial_rewind_preserves_innocent_banned_prefix():
    # Issue #882: "oto" partially matches "ozone", then " hum" completes the separate banned string " hum".
    # Only " hum" may be rewound and blocked; "oto" must stay held until resolved.
    pieces = {0: "Mik", 1: "oto", 2: " hum", 3: " walked"}
    job = _make_piece_job(pieces, banned_strings=[" hum", "ozone"])

    r0 = _sample(job, 0)
    assert r0["text"] == "Mik"
    assert job.checkpoint is None

    r1 = _sample(job, 1)
    assert "text" not in r1
    assert job.checkpoint["offset"] == 1
    assert job.checkpoint["explored_tokens"] == []
    assert _blocked_ids(job) == []

    r2 = _sample(job, 2)
    assert r2["suppressed_text"] == " hum"
    assert r2["suppressed_tokens"].tolist() == [[2]]
    assert "text" not in r2
    assert job.held_text == "oto"
    assert job.new_tokens == 2
    assert job.sequences[0].sequence_ids.torch().tolist() == [[0, 0, 1]]
    assert job.checkpoint["offset"] == 1
    assert job.checkpoint["explored_tokens"] == [2]
    assert _blocked_ids(job) == [2]

    r3 = _sample(job, 3)
    assert r3["text"] == "oto walked"
    assert job.full_completion == "Mikoto walked"
    assert job.new_tokens == 3
    assert job.checkpoint is None


def test_partial_rewind_keeps_prefix_held_so_earlier_ban_still_catches():
    pieces = {0: "Mik", 1: "oto", 2: " hum", 3: "zone", 4: "i", 5: "ono"}
    job = _make_piece_job(pieces, banned_strings=[" hum", "ozone"])

    assert _sample(job, 0)["text"] == "Mik"
    assert "text" not in _sample(job, 1)

    r_hum = _sample(job, 2)
    assert r_hum["suppressed_text"] == " hum"
    assert r_hum["suppressed_tokens"].tolist() == [[2]]
    assert "text" not in r_hum
    assert _blocked_ids(job) == [2]

    # Resampling "zone" completes "ozone" starting inside the still-held "oto"
    r_zone = _sample(job, 3)
    assert r_zone["suppressed_text"] == "otozone"
    assert r_zone["suppressed_tokens"].tolist() == [[1, 3]]
    assert "text" not in r_zone
    assert job.held_text == ""
    assert job.new_tokens == 1
    assert job.sequences[0].sequence_ids.torch().tolist() == [[0, 0]]
    assert job.checkpoint["offset"] == 0
    assert job.checkpoint["explored_tokens"] == [1]
    assert _blocked_ids(job) == [1]

    # Retrying another "o"-ending token at frame 0 accumulates into explored_tokens
    assert "text" not in _sample(job, 5)
    r_zone2 = _sample(job, 3)
    assert r_zone2["suppressed_text"] == "onozone"
    assert r_zone2["suppressed_tokens"].tolist() == [[5, 3]]
    assert job.checkpoint["offset"] == 0
    assert job.checkpoint["explored_tokens"] == [1, 5]
    assert _blocked_ids(job) == [1, 5]

    r_ok = _sample(job, 4)
    assert r_ok["text"] == "i"
    assert job.full_completion == "Miki"
    assert job.checkpoint is None


def test_partial_rewind_accumulates_explored_tokens_and_rewinds_filters():
    class _RecordingFilter:
        def __init__(self):
            self.is_active = False
            self.tokens = []

        def feed(self, token):
            self.tokens.append(token)
            return False

        def rewind(self, n):
            del self.tokens[-n:]

    filt = _RecordingFilter()
    pieces = {0: "oto", 1: " hum", 2: " hum2", 3: " walked"}
    job = _make_piece_job(pieces, banned_strings=[" hum", "ozone"], filters=[filt])

    assert "text" not in _sample(job, 0)
    assert filt.tokens == [0]

    assert _sample(job, 1)["suppressed_tokens"].tolist() == [[1]]
    assert job.checkpoint["explored_tokens"] == [1]
    assert filt.tokens == [0]

    assert _sample(job, 2)["suppressed_tokens"].tolist() == [[2]]
    assert job.checkpoint["explored_tokens"] == [1, 2]
    assert _blocked_ids(job) == [1, 2]
    assert filt.tokens == [0]

    r_ok = _sample(job, 3)
    assert r_ok["text"] == "oto walked"
    assert filt.tokens == [0, 3]
    assert job.checkpoint is None


def test_chained_partial_rewinds_across_nested_matches():
    pieces = {0: "oto", 1: "ab", 2: "xy", 3: "q", 4: "xyz", 5: "zone", 6: "ok"}
    job = _make_piece_job(pieces, banned_strings=["ozone", "abxyz", "xy"])

    for tok in (0, 1, 2):
        assert "text" not in _sample(job, tok)

    # "q" kills "abxyz" (start 3), leaving full match "xy" (start 5) -> rewind ["xy", "q"] only
    r1 = _sample(job, 3)
    assert r1["suppressed_text"] == "xyq"
    assert r1["suppressed_tokens"].tolist() == [[2, 3]]
    assert "text" not in r1
    assert job.held_text == "otoab"
    assert job.new_tokens == 2
    assert _blocked_ids(job) == [2]

    # "xyz" completes "abxyz" (start 3) -> rewind ["ab", "xyz"], keep "oto" held
    r2 = _sample(job, 4)
    assert r2["suppressed_text"] == "abxyz"
    assert r2["suppressed_tokens"].tolist() == [[1, 4]]
    assert "text" not in r2
    assert job.held_text == "oto"
    assert job.new_tokens == 1
    assert _blocked_ids(job) == [1]

    # "zone" completes "ozone" (start 2) -> rewind ["oto", "zone"] to offset 0
    r3 = _sample(job, 5)
    assert r3["suppressed_text"] == "otozone"
    assert r3["suppressed_tokens"].tolist() == [[0, 5]]
    assert "text" not in r3
    assert job.held_text == ""
    assert job.new_tokens == 0
    assert _blocked_ids(job) == [0]

    assert _sample(job, 6)["text"] == "ok"
    assert job.checkpoint is None


@pytest.mark.parametrize("follow_token, expect_hashed", [(3, [0]), (2, [])])
def test_deferred_page_kept_on_partial_rewind_until_resolved(follow_token, expect_hashed):
    pieces = {0: "oto", 1: " hum", 2: "zone", 3: " walked"}
    job = _make_piece_job(pieces, banned_strings=[" hum", "ozone"])
    seq = job.sequences[0]
    seq.sequence_ids.append(torch.full((1, PAGE_SIZE - 1), 3, dtype=torch.long))
    seq.kv_position = PAGE_SIZE - 1
    seq.allocated_pages = [
        SimpleNamespace(kv_position=PAGE_SIZE, phash=b"0", prev_hash=None, can_revert=False, update_hash=lambda h: None),
        SimpleNamespace(kv_position=0, phash=b"1", prev_hash=None, can_revert=False),
    ]
    hashed = []
    job.hash_completed_page = lambda s, page_idx: hashed.append(page_idx)

    # "oto" completes page 0 (deferred); " hum" lands on page 1 and rewinds only page 1
    assert "text" not in _sample(job, 0)
    assert hashed == []
    r_hum = _sample(job, 1)
    assert r_hum["suppressed_text"] == " hum"
    assert hashed == []
    assert job.deferred_pages == [(seq, 0)]
    assert seq.kv_position == PAGE_SIZE

    r_next = _sample(job, follow_token)
    assert hashed == expect_hashed
    if follow_token == 3:
        assert r_next["text"] == "oto walked"
        assert job.deferred_pages == []
    else:
        assert r_next["suppressed_text"] == "otozone"
        assert seq.kv_position == seq.allocated_pages[0].kv_position == PAGE_SIZE - 1
        assert job.deferred_pages == []


def test_partial_rewind_keeps_optional_buffers_aligned():
    pieces = {0: "oto", 1: " hum", 2: " walked"}
    job = _make_piece_job(
        pieces,
        banned_strings=[" hum", "ozone"],
        return_probs=True,
        return_top_tokens=2,
        return_logits=True,
    )
    l0 = torch.tensor([[[1.0, 2.0, 3.0]]])
    l1 = torch.tensor([[[4.0, 5.0, 6.0]]])
    l2 = torch.tensor([[[7.0, 8.0, 9.0]]])
    p0, p1, p2 = torch.tensor([[0.8]]), torch.tensor([[0.5]]), torch.tensor([[0.9]])
    kt0, kt1, kt2 = torch.tensor([[[0, 1]]]), torch.tensor([[[1, 2]]]), torch.tensor([[[2, 0]]])
    kp0, kp1, kp2 = torch.tensor([[[0.8, 0.2]]]), torch.tensor([[[0.5, 0.5]]]), torch.tensor([[[0.9, 0.1]]])

    assert "text" not in _sample(job, 0, logits=l0, k_tokens=kt0, k_probs=kp0, prob=p0)
    r1 = _sample(job, 1, logits=l1, k_tokens=kt1, k_probs=kp1, prob=p1)
    assert r1["suppressed_tokens"].tolist() == [[1]]

    r2 = _sample(job, 2, logits=l2, k_tokens=kt2, k_probs=kp2, prob=p2)
    assert r2["text"] == "oto walked"
    assert r2["token_ids"].tolist() == [[0, 2]]
    assert torch.equal(r2["token_probs"], torch.cat([p0, p2], dim=-1))
    assert torch.equal(r2["top_k_tokens"], torch.cat([kt0, kt2], dim=1))
    assert torch.equal(r2["top_k_probs"], torch.cat([kp0, kp2], dim=1))
    assert torch.equal(r2["logits"], torch.cat([l0, l2], dim=1))


def test_partial_rewind_skips_empty_piece_and_handles_lower_expansion():
    # Empty token between "oto" and " hum" must be preserved when rewinding " hum"
    pieces = {0: "oto", 1: "", 2: " hum", 3: " ok"}
    job = _make_piece_job(pieces, banned_strings=[" hum", "ozone"])
    assert "text" not in _sample(job, 0)
    assert "text" not in _sample(job, 1)
    r_hum = _sample(job, 2)
    assert r_hum["suppressed_text"] == " hum"
    assert r_hum["suppressed_tokens"].tolist() == [[2]]
    assert job.held_text == "oto"
    assert job.new_tokens == 2
    r_ok = _sample(job, 3)
    assert r_ok["text"] == "oto ok"
    assert r_ok["token_ids"].tolist() == [[0, 1, 3]]

    # "İ".lower() is "i\u0307" (length 2 vs 1): match at lowered index 1 rewinds "İ",
    # while match at lowered index 2 preserves "İ".
    cf_pieces = {0: "\u0130", 1: "x", 2: " hum"}
    job_cf1 = _make_piece_job(cf_pieces, banned_strings=["i\u0307z", "\u0307x"])
    assert "text" not in _sample(job_cf1, 0)
    r_cf1 = _sample(job_cf1, 1)
    assert r_cf1["suppressed_text"] == "\u0130x"
    assert r_cf1["suppressed_tokens"].tolist() == [[0, 1]]
    assert job_cf1.new_tokens == 0

    job_cf2 = _make_piece_job(cf_pieces, banned_strings=["i\u0307z", " hum"])
    assert "text" not in _sample(job_cf2, 0)
    r_cf2 = _sample(job_cf2, 2)
    assert r_cf2["suppressed_text"] == " hum"
    assert r_cf2["suppressed_tokens"].tolist() == [[2]]
    assert job_cf2.held_text == "\u0130"
    assert job_cf2.new_tokens == 1


def test_partial_rewind_at_max_new_tokens_continues():
    pieces = {0: "oto", 1: " hum", 2: "x"}
    job = _make_piece_job(pieces, banned_strings=[" hum", "ozone"], max_new_tokens=2)

    assert "text" not in _sample(job, 0)
    r_hum = _sample(job, 1)
    assert r_hum["eos"] is False
    assert r_hum["suppressed_text"] == " hum"
    assert r_hum["suppressed_tokens"].tolist() == [[1]]
    assert job.held_text == "oto"
    assert job.new_tokens == 1

    final = _sample(job, 2)
    assert final["eos"] is True
    assert final["eos_reason"] == "max_new_tokens"
    assert final["text"] == "otox"
    assert final["full_completion"] == "otox"


@pytest.mark.parametrize(
    "banned_strings, expected_text, expected_tokens, expected_held",
    [
        (["ozone", "oz\u00e9"], "oz\u00e9", [[0, 1, 2]], ""),
        (["ozone", "\u00e9"], "\u00e9", [[1, 2]], "oz"),
    ],
)
def test_incomplete_utf8_during_banned_hold(banned_strings, expected_text, expected_tokens, expected_held):
    pieces = {0: "oz", 1: "\ufffd", 2: "\ufffd"}

    def decode_fn(toks):
        out = ""
        i = 0
        while i < len(toks):
            if toks[i:i + 2] == [1, 2]:
                out += "\u00e9"
                i += 2
            else:
                out += pieces[toks[i]]
                i += 1
        return out

    job = _make_piece_job(pieces, banned_strings=banned_strings, decode_fn=decode_fn)
    assert "text" not in _sample(job, 0)
    assert job.checkpoint["offset"] == 1
    assert "text" not in _sample(job, 1)
    assert job.checkpoint["offset"] == 2

    r = _sample(job, 2)
    assert r["suppressed_text"] == expected_text
    assert r["suppressed_tokens"].tolist() == expected_tokens
    assert job.held_text == expected_held


def test_stop_string_prefix_stays_held_after_full_banned_rewind():
    pieces = {0: "S", 1: "hum", 2: "T"}
    job = _make_piece_job(pieces, banned_strings=["hum"], stop_conditions=["ST"])

    assert "text" not in _sample(job, 0)
    r_hum = _sample(job, 1)
    assert r_hum["suppressed_text"] == "hum"
    assert r_hum["suppressed_tokens"].tolist() == [[1]]
    assert "text" not in r_hum
    assert job.held_text == "S"
    assert job.checkpoint["offset"] == 0
    assert job.checkpoint["explored_tokens"] == [1]

    final = _sample(job, 2)
    assert final["eos"] is True
    assert final["eos_reason"] == "stop_string"
    assert final["eos_triggering_string"] == "ST"
    assert "text" not in final
    assert final["held"]["text"] == "ST"


@pytest.mark.parametrize(
    "banned_strings, expected_text, expected_tokens, expected_held, expected_explored, expected_offset",
    [
        (["ozone", " hum"], "\u20ac hum", [[3]], "o\ufffd", [3], 3),
        (["ozone", "\u20ac"], "\u20ac hum", [[1, 2, 3]], "o", [1], 1),
    ],
)
def test_three_byte_incomplete_utf8_collapses_lower_len_during_banned_hold(
    banned_strings, expected_text, expected_tokens, expected_held, expected_explored, expected_offset
):
    raw_bytes = {0: b"o", 1: b"\xe2", 2: b"\x82", 3: b"\xac hum", 4: b"ok"}
    pieces = {k: v.decode("utf-8", errors="replace") for k, v in raw_bytes.items()}

    def decode_fn(toks):
        return b"".join(raw_bytes[t] for t in toks).decode("utf-8", errors="replace")

    job = _make_piece_job(pieces, banned_strings=banned_strings, decode_fn=decode_fn)
    assert "text" not in _sample(job, 0)
    assert "text" not in _sample(job, 1)
    assert "text" not in _sample(job, 2)
    assert job.held_text == "o\ufffd"

    r = _sample(job, 3)
    assert r["suppressed_text"] == expected_text
    assert r["suppressed_tokens"].tolist() == expected_tokens
    assert job.held_text == expected_held
    assert job.checkpoint["explored_tokens"] == expected_explored
    assert job.checkpoint["offset"] == expected_offset
    assert job.new_tokens == expected_offset


def test_partial_rewind_leaving_trailing_utf8_keeps_frames_and_deferred_page():
    raw_bytes = {0: b"o", 1: b"\xc3", 2: b"\xa9 hum", 3: b"\xa9x", 4: b"ok"}
    pieces = {k: v.decode("utf-8", errors="replace") for k, v in raw_bytes.items()}

    def decode_fn(toks):
        return b"".join(raw_bytes[t] for t in toks).decode("utf-8", errors="replace")

    job = _make_piece_job(pieces, banned_strings=["o\u00e9x", " hum"], decode_fn=decode_fn)
    seq = job.sequences[0]
    seq.sequence_ids.append(torch.full((1, PAGE_SIZE - 1), 4, dtype=torch.long))
    seq.kv_position = PAGE_SIZE - 1
    seq.allocated_pages = [
        SimpleNamespace(kv_position=PAGE_SIZE, phash=b"0", prev_hash=None, can_revert=False, update_hash=lambda h: None),
        SimpleNamespace(kv_position=0, phash=b"1", prev_hash=None, can_revert=False),
    ]
    hashed = []
    job.hash_completed_page = lambda s, page_idx: hashed.append(page_idx)

    assert "text" not in _sample(job, 0)
    assert "text" not in _sample(job, 1)
    assert job.checkpoint["offset"] == 2
    assert hashed == []

    # Rewinding " hum" leaves trailing incomplete "\ufffd": frames and deferred page 0 must survive
    r_hum = _sample(job, 2)
    assert r_hum["suppressed_text"] == "\u00e9 hum"
    assert r_hum["suppressed_tokens"].tolist() == [[2]]
    assert "text" not in r_hum
    assert job.held_text == "o\ufffd"
    assert job.checkpoint["offset"] == 2
    assert job.deferred_pages == [(seq, 0)]
    assert hashed == []

    # Completing the split character into "o\u00e9x" must still rewind tokens 0 and 1 too
    r_ban = _sample(job, 3)
    assert r_ban["suppressed_text"] == "o\u00e9x"
    assert r_ban["suppressed_tokens"].tolist() == [[0, 1, 3]]
    assert job.held_text == ""
    assert job.held_tokens.torch().numel() == 0
    assert job.checkpoint["offset"] == 0
    assert job.checkpoint["explored_tokens"] == [0]
    assert seq.kv_position == seq.allocated_pages[0].kv_position == PAGE_SIZE - 1
    assert job.deferred_pages == []
    assert hashed == []


@pytest.mark.parametrize("action", ["stop_token", "requeue", "constrain_output_now", "set_banned_strings"])
def test_partial_rewind_then_release_hashes_deferred_pages(action):
    pieces = {0: "oto", 1: " hum", 2: "<eos>", 3: " ok"}
    job = _make_piece_job(pieces, banned_strings=[" hum", "ozone"], stop_conditions=[2])
    seq = job.sequences[0]
    seq.sequence_ids.append(torch.full((1, PAGE_SIZE - 1), 3, dtype=torch.long))
    seq.kv_position = PAGE_SIZE - 1
    seq.allocated_pages = [
        SimpleNamespace(kv_position=PAGE_SIZE, phash=b"0", prev_hash=None, can_revert=False, update_hash=lambda h: None),
        SimpleNamespace(kv_position=0, phash=b"1", prev_hash=None, can_revert=False),
    ]
    hashed = []
    job.hash_completed_page = lambda s, page_idx: hashed.append(page_idx)

    assert "text" not in _sample(job, 0)
    assert hashed == []

    if action == "requeue":
        # With ending=True, match_banned still runs and requeue triggers immediately after rewind
        job.max_new_tokens = 2
        job.max_rq_tokens = 0
        r_hum = _sample(job, 1)
        assert r_hum["requeue"] is True
        assert r_hum["suppressed_text"] == " hum"
        assert r_hum["text"] == "oto"
        assert job.checkpoint is None
        assert hashed == [0]
        assert job.deferred_pages == []
        return

    assert _sample(job, 1)["suppressed_text"] == " hum"
    assert job.deferred_pages == [(seq, 0)]
    assert hashed == []

    if action == "stop_token":
        final = _sample(job, 2)
        assert final["eos"] is True
        assert final["eos_reason"] == "stop_token"
        assert final["text"] == "oto"
        assert hashed == [0]
        assert job.deferred_pages == []
    elif action == "constrain_output_now":
        job.constrain_output_now(torch.tensor([[3]], dtype=torch.long))
        assert job.checkpoint is None
        assert hashed == [0]
        assert job.deferred_pages == []
    else:
        job.set_banned_strings(None)
        assert job.checkpoint is None
        assert hashed == [0]
        assert job.deferred_pages == []
