"""
Tokenizer.decode_ EOS truncation (with left-padded batches and decode_special_tokens=False vs True) and
Tokenizer.encode([]) empty-list handling (CPU, synthetic tokenizer).
"""

import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer as HFTokenizer, decoders, models, pre_tokenizers

from exllamav3 import Tokenizer

pytestmark = pytest.mark.nogpu


def _make_tokenizer(tmp_path, pad_token_id = 0, eos_token_id = 2):
    backend = HFTokenizer(models.BPE(
        vocab = {"a": 1, "b": 3, "c": 4, "Ġ": 5, "Ċ": 6},
        merges = [],
    ))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "added_tokens_decoder": {
            "0": {"content": "<pad>", "special": True},
            "2": {"content": "</s>", "special": True},
        },
    }))
    return Tokenizer(SimpleNamespace(
        directory = tmp_path,
        bos_token_id = None,
        eos_token_id = eos_token_id,
        pad_token_id = pad_token_id,
        eos_token_id_list = [eos_token_id] if eos_token_id is not None else [],
    ))


def test_encode_empty_list_returns_empty_batch_and_decodes(tmp_path):
    tok = _make_tokenizer(tmp_path)
    ids = tok.encode([])
    assert ids.shape == (0, 0)
    assert ids.dtype == torch.int64
    assert tok.decode(ids) == []

    ids2, offsets = tok.encode([], add_bos = True, add_eos = True, return_offsets = True)
    assert ids2.shape == (0, 0)
    assert ids2.dtype == torch.int64
    assert offsets.shape == (0,)
    assert offsets.dtype == torch.int32


def test_decode_truncates_after_eos_when_decode_special_tokens_false(tmp_path):
    tok = _make_tokenizer(tmp_path, pad_token_id = 0, eos_token_id = 2)
    # 1 = "a", 3 = "b", 4 = "c", 2 = "</s>" (eos), 0 = "<pad>"
    ids = torch.tensor([[1, 3, 2, 4, 1]])
    assert tok.decode(ids, decode_special_tokens = False) == ["ab"]


def test_decode_truncates_after_eos_with_leading_padding(tmp_path):
    tok = _make_tokenizer(tmp_path, pad_token_id = 0, eos_token_id = 2)
    ids = torch.tensor([[0, 0, 1, 3, 2, 4]])
    assert tok.decode(ids, decode_special_tokens = False) == ["ab"]


def test_decode_leading_eos_without_pad_collision_truncates(tmp_path):
    tok = _make_tokenizer(tmp_path, pad_token_id = 0, eos_token_id = 2)
    ids = torch.tensor([[2, 1, 3]])
    assert tok.decode(ids, decode_special_tokens = False) == [""]


def test_decode_left_padded_batch_preserves_text_when_pad_falls_back_to_eos(tmp_path):
    # Models without a dedicated <pad> reuse eos_token_id as pad_token_id and left-pad batches with it
    tok = _make_tokenizer(tmp_path, pad_token_id = 2, eos_token_id = 2)
    ids = tok.encode(["a", "ab"])
    assert ids.tolist() == [[2, 1], [1, 3]]
    assert tok.decode(ids, decode_special_tokens = False) == ["a", "ab"]

    # Trailing tokens after an interior EOS are still truncated after leading pad is stripped
    ids_trailing = torch.tensor([[2, 2, 1, 2, 3]])
    assert tok.decode(ids_trailing, decode_special_tokens = False) == ["a"]

    # Right-padding with EOS after content still decodes only content
    ids_right_pad = torch.tensor([[1, 3, 2, 2]])
    assert tok.decode(ids_right_pad, decode_special_tokens = False) == ["ab"]


def test_decode_truncates_at_zero_eos_token_id(tmp_path):
    tok = _make_tokenizer(tmp_path, pad_token_id = 5, eos_token_id = 0)
    ids = torch.tensor([[1, 0, 3]])
    assert tok.decode(ids, decode_special_tokens = False) == ["a"]


def test_decode_preserves_eos_and_trailing_tokens_when_decode_special_tokens_true(tmp_path):
    tok = _make_tokenizer(tmp_path, pad_token_id = 0, eos_token_id = 2)
    ids = torch.tensor([[0, 1, 2, 3]])
    assert tok.decode(ids, decode_special_tokens = True) == ["a</s>b"]
