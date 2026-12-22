import json
import math
import re
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer as HFTokenizer, decoders, models, pre_tokenizers, processors

from exllamav3 import Tokenizer
from testlib.repo_scripts import load_repo_script

pytestmark = pytest.mark.nogpu


def _make_tokenizer(
    tmp_path,
    *,
    config_bos_id = None,
    tokenizer_config = None,
    post_processor = None,
    tokenizer_class = None,
):
    vocab = {
        "<|endoftext|>": 0,
        "<s>": 1,
        "</s>": 2,
        "Ġ": 3,
        "Ċ": 4,
        "<|bos|>": 5,
        "a": 6,
        "b": 7,
        "c": 8,
        "d": 9,
        "e": 10,
        "f": 11,
        "g": 12,
        "h": 13,
        "<bos>": 14,
    }
    backend = HFTokenizer(models.BPE(vocab = vocab, merges = []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    if post_processor is not None:
        backend.post_processor = post_processor
    backend.save(str(tmp_path / "tokenizer.json"))

    tcfg = dict(tokenizer_config) if isinstance(tokenizer_config, dict) else tokenizer_config
    if tokenizer_class is not None:
        if tcfg is None:
            tcfg = {}
        tcfg["tokenizer_class"] = tokenizer_class
    if tcfg is not None:
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(tcfg))

    config = SimpleNamespace(
        directory = str(tmp_path),
        bos_token_id = config_bos_id,
        eos_token_id = 2,
        pad_token_id = None,
        eos_token_id_list = [2],
    )
    return Tokenizer(config)


def _deterministic_forward_fn(
    vocab_size: int,
    tokens: list[int],
    n_ctx: int,
    captured: list[list[int]],
    *,
    expected_first_token: int | None = None,
    match_boost: float = 2.0,
    mismatch_boost: float = -2.0,
):
    """
    Record every chunk passed to the model and return deterministic logits whose confidence on
    scored positions depends on whether input_ids[0, 0] matches the expected leading token
    (expected_first_token when BOS is enabled, or tokens[start] when BOS is disabled).
    """
    def forward_fn(_model, input_ids: torch.Tensor) -> torch.Tensor:
        chunk = input_ids[0].tolist()
        chunk_idx = len(captured)
        captured.append(chunk)
        start = chunk_idx * n_ctx
        want_pos0 = tokens[start] if expected_first_token is None else expected_first_token
        boost = match_boost if chunk[0] == want_pos0 else mismatch_boost
        logits = torch.zeros((1, n_ctx, vocab_size), dtype = torch.float32)
        for pos in range(n_ctx - 1):
            target = tokens[start + pos + 1]
            logits[0, pos, target] = boost
        return logits

    return forward_fn


def _expected_uniform_boost_ppl(vocab_size: int, boost: float = 2.0) -> float:
    log_p = boost - math.log(math.exp(boost) + (vocab_size - 1))
    return math.exp(-log_p)


@pytest.mark.parametrize("config_bos_id, tokenizer_config, expected", [
    # Granite / Phi-3.5 / Nemotron-Nano-9B-v2: BOS defined, add_bos_token explicitly false
    (5, {"bos_token": "<|bos|>", "add_bos_token": False}, None),
    (0, {"bos_token": "<|endoftext|>", "add_bos_token": False}, None),
    # config.json omits bos_token_id, tokenizer_config defines bos_token with add_bos_token=false
    (None, {"bos_token": "<|endoftext|>", "add_bos_token": False}, None),
    # Qwen2.5 / Qwen3 / Qwen3.6 / Qwen4: config sets bos_token_id, tokenizer_config sets bos_token=null + add_bos_token=false
    (5, {"bos_token": None, "add_bos_token": False}, None),
    # Qwen1.5 / Qwen2: add_bos_token omitted, tokenizer_config explicitly disables or empties bos_token
    (5, {"bos_token": None}, None),
    (5, {"bos_token": ""}, None),
    (5, {"bos_token": {"content": None}}, None),
    (5, {"bos_token": {"content": ""}}, None),
    # Explicit bos_token=null/empty disables BOS even if config has bos_token_id and add_bos_token=true
    (1, {"bos_token": None, "add_bos_token": True}, None),
    (1, {"bos_token": "", "add_bos_token": True}, None),
    # GLM-4-9B-0414 / GLM-4.5-Air / GLM-5: BOS omitted from both config.json and tokenizer_config.json;
    # Tokenizer.__init__ fabricates bos_token_id=1 which must not be emitted
    (None, {}, None),
    (None, None, None),
    (None, {"add_bos_token": True}, None),
    # DeepSeek-V3: falsy BOS token ID 0 with add_bos_token=true
    (0, {"bos_token": {"content": "<|endoftext|>"}, "add_bos_token": True}, 0),
    # Llama 2 / Mistral / Llama 3.1 / Llama 3.2 / Gemma 3 / LFM2: add_bos_token=true
    (1, {"bos_token": "<s>", "add_bos_token": True}, 1),
    # config.json omits bos_token_id, tokenizer_config defines bos_token with add_bos_token=true
    (None, {"bos_token": "<|bos|>", "add_bos_token": True}, 5),
    # Unigram / SentencePiece / legacy: add_bos_token omitted, bos_token defined, no post_processor
    (1, {"bos_token": "<s>"}, 1),
    # No tokenizer_config.json but config.json explicitly sets bos_token_id: keep existing behavior
    (1, None, 1),
    # Qwen3.5-9B: no bos_token_id anywhere
    (None, {"bos_token": None}, None),
    # add_bos_token=true cannot emit BOS when bos_token_id is None
    (None, {"bos_token": None, "add_bos_token": True}, None),
])
def test_gguf_bos_token_id_matrix(tmp_path, config_bos_id, tokenizer_config, expected):
    ppl = load_repo_script("eval/ppl.py")
    tokenizer = _make_tokenizer(tmp_path, config_bos_id = config_bos_id, tokenizer_config = tokenizer_config)
    assert ppl.gguf_bos_token_id(tokenizer) == expected


@pytest.mark.parametrize("config_bos_id, tokenizer_config, post_processor, tokenizer_class, expected", [
    # gpt-oss-20b / Seed-OSS-36B-Instruct: ByteLevel post_processor with add_bos_token omitted -> no BOS
    (
        5,
        {"bos_token": "<|bos|>"},
        processors.ByteLevel(trim_offsets = False),
        "PreTrainedTokenizerFast",
        None,
    ),
    # DeepSeek-V3 / DeepSeek-R1: ByteLevel post_processor WITH explicit add_bos_token=true -> keep BOS
    (
        0,
        {"bos_token": {"content": "<|endoftext|>"}, "add_bos_token": True},
        processors.ByteLevel(trim_offsets = False),
        "LlamaTokenizerFast",
        0,
    ),
    # Llama-3 / LFM2: Sequence([ByteLevel, TemplateProcessing(BOS)]) with add_bos_token omitted -> BOS
    (
        5,
        {"bos_token": "<|bos|>"},
        processors.Sequence([
            processors.ByteLevel(trim_offsets = False),
            processors.TemplateProcessing(single = "<|bos|> $A", special_tokens = [("<|bos|>", 5)]),
        ]),
        "PreTrainedTokenizerFast",
        5,
    ),
    # Llama-3.1 explicit add_bos_token=true alongside Sequence([ByteLevel, TemplateProcessing(BOS)]) -> BOS
    (
        5,
        {"bos_token": "<|bos|>", "add_bos_token": True},
        processors.Sequence([
            processors.ByteLevel(trim_offsets = False),
            processors.TemplateProcessing(single = "<|bos|> $A", special_tokens = [("<|bos|>", 5)]),
        ]),
        "PreTrainedTokenizerFast",
        5,
    ),
    # Reverse order Sequence([TemplateProcessing(BOS), ByteLevel]): ByteLevel must not clobber True
    (
        5,
        {"bos_token": "<|bos|>"},
        processors.Sequence([
            processors.TemplateProcessing(single = "<|bos|> $A", special_tokens = [("<|bos|>", 5)]),
            processors.ByteLevel(trim_offsets = False),
        ]),
        "PreTrainedTokenizerFast",
        5,
    ),
    # Sequence([ByteLevel, TemplateProcessing(no leading BOS)]) -> no BOS
    (
        5,
        {"bos_token": "<|bos|>"},
        processors.Sequence([
            processors.ByteLevel(trim_offsets = False),
            processors.TemplateProcessing(single = "$A", special_tokens = []),
        ]),
        "PreTrainedTokenizerFast",
        None,
    ),
    # TinyLlama: TemplateProcessing(BOS) with add_bos_token omitted -> BOS
    (
        1,
        {"bos_token": "<s>"},
        processors.TemplateProcessing(single = "<s> $A", special_tokens = [("<s>", 1)]),
        "LlamaTokenizer",
        1,
    ),
    # RobertaProcessing with add_bos_token omitted -> BOS
    (
        1,
        {"bos_token": "<s>"},
        processors.RobertaProcessing(("</s>", 2), ("<s>", 1)),
        "RobertaTokenizerFast",
        1,
    ),
    # Gemma-4: GemmaTokenizer + TemplateProcessing(single=[Sequence("A")]) with add_bos_token omitted -> BOS
    (
        14,
        {"bos_token": "<bos>"},
        processors.TemplateProcessing(single = "$A", special_tokens = []),
        "GemmaTokenizer",
        14,
    ),
    # phi-4 / MiniMax-M2 / SmolLM2 / OLMo-2: GPT2/Qwen2 tokenizer class with post_processor=None and add_bos_token omitted -> no BOS
    (0, {"bos_token": "<|endoftext|>"}, None, "GPT2Tokenizer", None),
    (0, {"bos_token": "<|endoftext|>"}, None, "GPT2TokenizerFast", None),
    (0, {"bos_token": "<|endoftext|>"}, None, "Qwen2Tokenizer", None),
    (0, {"bos_token": "<|endoftext|>"}, None, "Qwen2TokenizerFast", None),
    # GPT2Tokenizer with TemplateProcessing(non-BOS leading special token) -> no BOS
    (
        5,
        {"bos_token": "<|bos|>"},
        processors.TemplateProcessing(single = "</s> $A", special_tokens = [("</s>", 2)]),
        "GPT2TokenizerFast",
        None,
    ),
    # LlamaTokenizer with post_processor=None and add_bos_token omitted -> BOS
    (1, {"bos_token": "<s>"}, None, "LlamaTokenizer", 1),
    # Nemotron-Nano-9B-v2: explicit add_bos_token=false overrides TemplateProcessing(BOS)
    (
        1,
        {"bos_token": "<s>", "add_bos_token": False},
        processors.TemplateProcessing(single = "<s> $A", special_tokens = [("<s>", 1)]),
        "LlamaTokenizer",
        None,
    ),
])
def test_gguf_bos_token_id_post_processor_and_class(
    tmp_path,
    config_bos_id,
    tokenizer_config,
    post_processor,
    tokenizer_class,
    expected,
):
    ppl = load_repo_script("eval/ppl.py")
    tokenizer = _make_tokenizer(
        tmp_path,
        config_bos_id = config_bos_id,
        tokenizer_config = tokenizer_config,
        post_processor = post_processor,
        tokenizer_class = tokenizer_class,
    )
    assert ppl.gguf_bos_token_id(tokenizer) == expected


def test_gguf_bos_token_id_path_tokenizer_json_fallback(tmp_path):
    ppl = load_repo_script("eval/ppl.py")
    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text(json.dumps({
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": True,
        }
    }))
    stub = SimpleNamespace(
        bos_token_id = 5,
        bos_token = "<|bos|>",
        tokenizer_config_dict = {"bos_token": "<|bos|>"},
        path_tokenizer_json = str(tok_json),
    )
    assert ppl.gguf_bos_token_id(stub) is None


@pytest.mark.parametrize("tokenizer, expected", [
    (SimpleNamespace(bos_token_id = 1), 1),
    (SimpleNamespace(bos_token_id = 0), 0),
    (SimpleNamespace(bos_token_id = 1, tokenizer_config_dict = None), 1),
    (SimpleNamespace(bos_token_id = 1, tokenizer_config_dict = "not-a-dict"), 1),
    (SimpleNamespace(bos_token_id = 1, tokenizer_config_dict = ["unexpected"]), 1),
    (SimpleNamespace(bos_token_id = 0, tokenizer_config_dict = {"add_bos_token": True}), 0),
    (SimpleNamespace(bos_token_id = 0, tokenizer_config_dict = {"add_bos_token": False}), None),
    (SimpleNamespace(bos_token_id = None, tokenizer_config_dict = {"add_bos_token": True}), None),
    (SimpleNamespace(bos_token_id = 5, tokenizer_config_dict = {"bos_token": None}), None),
    (SimpleNamespace(bos_token_id = 5, tokenizer_config_dict = {"bos_token": ""}), None),
    (SimpleNamespace(bos_token_id = 5, tokenizer_config_dict = {"bos_token": {"content": None}}), None),
    (SimpleNamespace(bos_token_id = 5, tokenizer_config_dict = {"bos_token": {"content": ""}}), None),
    (SimpleNamespace(bos_token_id = 1, config = SimpleNamespace(bos_token_id = None), tokenizer_config_dict = {}), None),
    (SimpleNamespace(bos_token_id = 1, config = SimpleNamespace(bos_token_id = 1), tokenizer_config_dict = {}), 1),
])
def test_gguf_bos_token_id_minimal_stub(tokenizer, expected):
    ppl = load_repo_script("eval/ppl.py")
    assert ppl.gguf_bos_token_id(tokenizer) == expected


@pytest.mark.parametrize("config_bos_id, tokenizer_config, post_processor, tokenizer_class", [
    (5, {"bos_token": "<|bos|>", "add_bos_token": False}, None, None),
    (5, {"bos_token": None, "add_bos_token": False}, None, None),
    (5, {"bos_token": None}, None, None),
    (None, {}, None, None),
    (5, {"bos_token": "<|bos|>"}, processors.ByteLevel(trim_offsets = False), None),
    (0, {"bos_token": "<|endoftext|>"}, None, "GPT2Tokenizer"),
])
def test_eval_gguf_skips_bos_overwrite_when_disabled(
    tmp_path,
    monkeypatch,
    capsys,
    config_bos_id,
    tokenizer_config,
    post_processor,
    tokenizer_class,
):
    ppl = load_repo_script("eval/ppl.py")
    tokenizer = _make_tokenizer(
        tmp_path,
        config_bos_id = config_bos_id,
        tokenizer_config = tokenizer_config,
        post_processor = post_processor,
        tokenizer_class = tokenizer_class,
    )
    tokens = [6, 7, 8, 9, 10, 11, 12, 13, 6, 7, 8, 9]
    n_ctx = 4
    captured = []

    monkeypatch.setattr(ppl, "get_test_tokens_gguf", lambda _tok: list(tokens))
    args = SimpleNamespace(ctx_size = n_ctx)
    forward_fn = _deterministic_forward_fn(
        tokenizer.actual_vocab_size,
        tokens,
        n_ctx,
        captured,
        expected_first_token = None,
    )
    ppl.eval_gguf(None, None, tokenizer, args, forward_fn)

    assert captured == [
        [6, 7, 8, 9],
        [10, 11, 12, 13],
        [6, 7, 8, 9],
    ]
    out = capsys.readouterr().out
    assert "bos_id=None" in out
    m = re.search(r"Final estimate: PPL = ([0-9.]+)", out)
    assert m is not None
    assert float(m.group(1)) == pytest.approx(_expected_uniform_boost_ppl(tokenizer.actual_vocab_size), rel = 1e-4)


@pytest.mark.parametrize("config_bos_id, tokenizer_config, post_processor, tokenizer_class", [
    (0, {"bos_token": {"content": "<|endoftext|>"}, "add_bos_token": True}, processors.ByteLevel(trim_offsets = False), "LlamaTokenizerFast"),
    (1, {"bos_token": "<s>", "add_bos_token": True}, None, "LlamaTokenizer"),
    (1, {"bos_token": "<s>"}, processors.TemplateProcessing(single = "<s> $A", special_tokens = [("<s>", 1)]), "LlamaTokenizer"),
    (14, {"bos_token": "<bos>"}, processors.TemplateProcessing(single = "$A", special_tokens = []), "GemmaTokenizer"),
])
def test_eval_gguf_overwrites_chunk_start_when_bos_enabled(
    tmp_path,
    monkeypatch,
    capsys,
    config_bos_id,
    tokenizer_config,
    post_processor,
    tokenizer_class,
):
    ppl = load_repo_script("eval/ppl.py")
    tokenizer = _make_tokenizer(
        tmp_path,
        config_bos_id = config_bos_id,
        tokenizer_config = tokenizer_config,
        post_processor = post_processor,
        tokenizer_class = tokenizer_class,
    )
    source_tokens = [6, 7, 8, 9, 10, 11, 12, 13, 6, 7, 8, 9]
    n_ctx = 4
    captured = []

    monkeypatch.setattr(ppl, "get_test_tokens_gguf", lambda _tok: source_tokens)
    args = SimpleNamespace(ctx_size = n_ctx)
    forward_fn = _deterministic_forward_fn(
        tokenizer.actual_vocab_size,
        source_tokens,
        n_ctx,
        captured,
        expected_first_token = config_bos_id,
    )
    ppl.eval_gguf(None, None, tokenizer, args, forward_fn)

    assert captured == [
        [config_bos_id, 7, 8, 9],
        [config_bos_id, 11, 12, 13],
        [config_bos_id, 7, 8, 9],
    ]
    # Original token stream must not be mutated
    assert source_tokens == [6, 7, 8, 9, 10, 11, 12, 13, 6, 7, 8, 9]
    out = capsys.readouterr().out
    assert f"bos_id={config_bos_id}" in out
    m = re.search(r"Final estimate: PPL = ([0-9.]+)", out)
    assert m is not None
    assert float(m.group(1)) == pytest.approx(_expected_uniform_boost_ppl(tokenizer.actual_vocab_size), rel = 1e-4)
