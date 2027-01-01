"""
Tokenizer regex delimiter and multimodal-alias splits must prefer the longest matching token
when one delimiter or alias is a prefix of another, regardless of dictionary insertion order.
"""

import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer as HFTokenizer, decoders, models, pre_tokenizers

from exllamav3 import Tokenizer
from exllamav3.tokenizer.mm_embedding import MMEmbedding

pytestmark = pytest.mark.nogpu


def _make_tokenizer(tmp_path, added_tokens_decoder: dict):
    backend = HFTokenizer(models.BPE(vocab = {"a": 0, "b": 1, "Ġ": 2, "Ċ": 3}, merges = []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "added_tokens_decoder": added_tokens_decoder,
    }))
    return Tokenizer(SimpleNamespace(
        directory = tmp_path,
        bos_token_id = None,
        eos_token_id = None,
        pad_token_id = None,
        eos_token_id_list = [],
    ))


def test_unspecial_delimiters_prefer_longer_token_regardless_of_order(tmp_path):
    """unspecial_piece_to_id must match '<|end|>\\n' as a single token even when '<|end|>'
    appears earlier in added_tokens_decoder."""
    tok = _make_tokenizer(tmp_path, {
        "10": {"content": "<|end|>", "special": False},
        "11": {"content": "<|end|>\n", "special": False},
    })
    ids = tok.encode("a<|end|>\nb")
    assert ids.tolist() == [[0, 11, 1]]


def test_missing_special_delimiters_prefer_longer_token_regardless_of_order(tmp_path):
    """missing_special_piece_to_id (config-only special tokens) must match '<|tool|>\\n' as a
    single token even when '<|tool|>' appears earlier in added_tokens_decoder."""
    tok = _make_tokenizer(tmp_path, {
        "20": {"content": "<|tool|>", "special": True},
        "21": {"content": "<|tool|>\n", "special": True},
    })
    ids = tok.encode("a<|tool|>\nb", encode_special_tokens = True)
    assert ids.tolist() == [[0, 21, 1]]


def test_embedding_aliases_prefer_longer_alias_regardless_of_order():
    """encode_special_or_unspecial must match the longer embedding alias first when one alias
    is a prefix of another (e.g. '<img' before '<img_end>')."""
    class _StubTokenizer(Tokenizer):
        def __init__(self):
            pass

        def encode_part(self, text: str, special: bool) -> list[int]:
            return [100 + ord(c) for c in text]

    tok = _StubTokenizer()
    emb_short = MMEmbedding(
        embeddings = torch.zeros((2, 4)),
        token_string = torch.tensor([[-1, -1]], dtype = torch.long),
        text_alias = "<img",
    )
    emb_long = MMEmbedding(
        embeddings = torch.zeros((3, 4)),
        token_string = torch.tensor([[-1, -1, -1]], dtype = torch.long),
        text_alias = "<img_end>",
    )

    # Short alias is registered before long alias
    out = tok.encode_special_or_unspecial("x<img_end>y<img z", special = False, embeddings = [emb_short, emb_long])
    expected = (
        [100 + ord("x")]
        + emb_long.token_list
        + [100 + ord("y")]
        + emb_short.token_list
        + [100 + ord(" "), 100 + ord("z")]
    )
    assert out == expected
