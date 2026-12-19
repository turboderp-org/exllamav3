import json
from types import SimpleNamespace

import pytest
import torch

from exllamav3 import Tokenizer
from tokenizers import Tokenizer as HFTokenizer, decoders, models, pre_tokenizers

pytestmark = pytest.mark.nogpu


@pytest.fixture
def tokenizer(tmp_path):
    backend = HFTokenizer(models.BPE(vocab = {"t": 0, "Ġ": 1, "Ċ": 2}, merges = []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "added_tokens_decoder": {
            "10": {"content": "<|marker|>", "special": True},
            "11": {"content": "<ordinary>", "special": False},
            "12": {"content": "<pad>", "special": True},
        },
    }))
    return Tokenizer(SimpleNamespace(
        directory = tmp_path, bos_token_id = None, eos_token_id = None, pad_token_id = 12,
        eos_token_id_list = [],
    ))


def test_decode_special_token_declared_only_in_config(tokenizer):
    special = "<|marker|>"
    ids = tokenizer.encode(f"t{special}t", encode_special_tokens = True)
    assert ids.tolist() == [[0, 10, 0]]
    assert tokenizer.decode(ids, decode_special_tokens = True) == [f"t{special}t"]
    assert tokenizer.decode(ids) == ["tt"]


def test_decode_ordinary_token_declared_only_in_config(tokenizer):
    ids = tokenizer.encode("t<ordinary>t")
    assert ids.tolist() == [[0, 11, 0]]
    assert tokenizer.decode(ids) == ["t<ordinary>t"]
    assert tokenizer.decode(ids, decode_special_tokens = True) == ["t<ordinary>t"]


@pytest.mark.parametrize("decode_special_tokens", [False, True])
def test_decode_ignores_config_only_pad_and_unknown_id(tokenizer, decode_special_tokens):
    ids = torch.tensor([[12, 0, 99, 0]])
    assert tokenizer.decode(ids, decode_special_tokens = decode_special_tokens) == ["tt"]


@pytest.mark.parametrize("source", ["tokenizer", "generation"])
def test_zero_eos_id_is_registered_as_a_stop_token(tmp_path, source):
    backend = HFTokenizer(models.BPE(vocab = {"<|endoftext|>": 0, "Ġ": 1, "Ċ": 2, "</s>": 3}, merges = []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(tmp_path / "tokenizer.json"))

    config = SimpleNamespace(
        directory = tmp_path, bos_token_id = None, pad_token_id = 12,
        eos_token_id = 3, eos_token_id_list = [3],
    )
    if source == "tokenizer":
        (tmp_path / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|endoftext|>"}))
    else:
        (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": 0}))

    Tokenizer(config)
    assert config.eos_token_id_list == [3, 0]
    assert config.eos_token_id == (0 if source == "tokenizer" else 3)


def test_config_unions_generation_config_eos_ids_without_tokenizer(tmp_path):
    from exllamav3.model.config import Config

    class _DummyConfig(Config):
        arch_string = "DummyArch"

    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["DummyArch"],
        "text_config": {"eos_token_id": 200001, "vocab_size": 202048},
    }))
    (tmp_path / "generation_config.json").write_text(json.dumps({
        "eos_token_id": [200001, 200008],
    }))

    cfg = _DummyConfig(str(tmp_path), {})
    assert cfg.eos_token_id == 200001
    assert cfg.eos_token_id_list == [200001, 200008]
