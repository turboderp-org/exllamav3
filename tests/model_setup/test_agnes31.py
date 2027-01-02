"""
Agnes-3.1-Flash (AgnesMoeForConditionalGeneration) and Agnes-3.1-Pro (AgnesProForConditionalGeneration)
config parsing, layer_types aliasing, YaRN MRoPE, weightless MTP drop, module wiring, and tokenizer-compat/
resolution across Tokenizer, SparseHead, NgramCorpus, and compile_model. Synthetic fixtures only (no GPU).
"""

import copy
import hashlib
import json
import math
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer as HFTokenizer, decoders, models, pre_tokenizers

from exllamav3 import Config, Model, Tokenizer
from exllamav3.architecture.qwen3_vl import Qwen3VLVisionModel
from exllamav3.architecture.qwen4_exp import AgnesMoeVLConfig, AgnesMoeVLModel, AgnesProVLConfig, AgnesProVLModel
from exllamav3.architecture.qwen4_exp_mtp import Qwen4ExpMTPModel
from exllamav3.conversion.compile import compile_model
from exllamav3.generator.ngram import NgramCorpus
from exllamav3.loader.safetensors import SafetensorsCollection
from exllamav3.modules import Attention, GatedDeltaNet, GatedResidual, PLELayer, sparse_head
from exllamav3.util.file import resolve_tokenizer_dir
from exllamav3.util.rope import RoPE

pytestmark = pytest.mark.nogpu

FLASH_CFG = {
    "architectures": ["AgnesMoeForConditionalGeneration"], "model_type": "agnes_moe",
    "image_token_id": 200, "video_token_id": 201, "vision_start_token_id": 202, "vision_end_token_id": 203,
    "text_config": {
        "model_type": "agnes_moe_text", "vocab_size": 256, "hidden_size": 128, "head_dim": 256,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "full_attention_interval": 4,
        "layer_types": ["agnes_delta_attention"] * 3 + ["agnes_global_attention"],
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 64, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_value_head_dim": 64, "output_gate_type": "sigmoid",
        "hc_count": 4, "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
        "indexer_budget": 2048, "indexer_compress_ratio": 4,
        "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64, "num_experts": 4, "num_experts_per_tok": 2,
        "ple_layer_ids": [2], "ple_embed_dim": 128, "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 8,
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
        "mtp": {"layer_types": ["agnes_global_attention"], "num_hidden_layers": 1, "rope_theta": 10000000},
        "bos_token_id": 3, "eos_token_id": 3, "rms_norm_eps": 1e-6, "max_position_embeddings": 1048576,
        "partial_rotary_factor": 0.25, "tie_word_embeddings": False,
        "rope_parameters": {
            "mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
            "rope_theta": 10000000, "rope_type": "default",
        },
    },
    "vision_config": {
        "model_type": "agnes_moe_vision", "depth": 2, "hidden_size": 64, "intermediate_size": 128,
        "hidden_act": "gelu_pytorch_tanh", "in_channels": 3, "num_heads": 4, "out_hidden_size": 128,
        "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2, "num_position_embeddings": 2304,
    },
}

PRO_CFG = copy.deepcopy(FLASH_CFG)
PRO_CFG.update({"architectures": ["AgnesProForConditionalGeneration"], "model_type": "agnes_pro"})
PRO_CFG["text_config"].update({
    "model_type": "agnes_pro_text", "max_position_embeddings": 1000000,
    "rope_parameters": {
        "mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_type": "yarn", "rope_theta": 10000000,
        "partial_rotary_factor": 0.25, "factor": 4.0, "original_max_position_embeddings": 262144,
    },
})
PRO_CFG["vision_config"]["model_type"] = "agnes_pro_vision"


def _write_dir(path, cfg: dict, processor: str | None = None, has_mtp_weights: bool = False):
    path.mkdir(parents = True, exist_ok = True)
    (path / "config.json").write_text(json.dumps(cfg))
    if processor is not None:
        (path / "preprocessor_config.json").write_text(json.dumps({
            "size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2,
            "merge_size": 2, "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "image_processor_type": processor,
        }))
    marker = "mtp.pre_fc_norm_hidden.weight" if has_mtp_weights else "lm_head.weight"
    save_file({marker: torch.zeros((1,), dtype = torch.bfloat16)}, str(path / "model.safetensors"))


def _make_bpe_tokenizer(path):
    backend = HFTokenizer(models.BPE(vocab = {"t": 0, "Ġ": 1, "Ċ": 2, "<|endoftext|>": 3, "<|im_end|>": 5}, merges = []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space = False)
    backend.decoder = decoders.ByteLevel()
    backend.save(str(path))


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_agnes_flash_config_and_model_wiring(tmp_path):
    _write_dir(tmp_path, FLASH_CFG, "AgnesMoeImageProcessor", has_mtp_weights = True)
    cfg = Config.from_directory(str(tmp_path))
    assert isinstance(cfg, AgnesMoeVLConfig)
    assert cfg.layer_types == ["linear_attention"] * 3 + ["full_attention"]
    assert (cfg.hc_mult, cfg.output_gate_type, cfg.ple_layer_ids, cfg.ple_eos_token_id) == (4, "sigmoid", [2], 3)
    assert (cfg.indexer_n_heads, cfg.indexer_kv_heads, cfg.indexer_head_dim, cfg.indexer_budget) == (4, 1, 128, 2048)
    assert cfg.model_classes == {"text": AgnesMoeVLModel, "vision": Qwen3VLVisionModel, "mtp": Qwen4ExpMTPModel}

    model = Model.from_config(cfg)
    ple_mods = [m for m in model.modules if isinstance(m, PLELayer)]
    assert len(ple_mods) == 1
    assert ple_mods[0].key == "model.language_model.layers.1.ple"
    blocks = [m for m in model.modules if hasattr(m, "attn")]
    assert [type(b.attn) for b in blocks] == [GatedDeltaNet, GatedDeltaNet, GatedDeltaNet, Attention]
    assert blocks[3].attn.qsa_indexer is not None
    assert isinstance(model.modules[model.logit_layer_idx - 1], GatedResidual)
    assert model.modules[model.logit_layer_idx - 1].use_combine is False
    mtp = Model.from_config(cfg, component = "mtp")
    mtp.attach_to(model)
    assert isinstance(mtp, Qwen4ExpMTPModel)
    assert isinstance(Model.from_config(cfg, component = "vision"), Qwen3VLVisionModel)


def test_agnes_pro_config_yarn_and_weightless_mtp(tmp_path):
    _write_dir(tmp_path, PRO_CFG, "AgnesProImageProcessor", has_mtp_weights = False)
    _make_bpe_tokenizer(tmp_path / "tokenizer.json")
    cfg = Config.from_directory(str(tmp_path))
    assert isinstance(cfg, AgnesProVLConfig)
    assert cfg.layer_types == ["linear_attention"] * 3 + ["full_attention"]
    assert cfg.mtp_num_hidden_layers == 1
    assert cfg.model_classes == {"text": AgnesProVLModel, "vision": Qwen3VLVisionModel}

    rope = RoPE("cpu", cfg.rope_settings)
    assert rope.mrope_interleaved is True
    assert rope.mrope_section == [11, 11, 10]
    assert rope.inv_freq.numel() == 32
    assert rope.attn_factor == pytest.approx(0.1 * math.log(4.0) + 1.0)
    assert isinstance(Model.from_config(cfg), AgnesProVLModel)
    assert isinstance(Model.from_config(cfg, component = "vision"), Qwen3VLVisionModel)
    with pytest.raises((AssertionError, KeyError)):
        Model.from_config(cfg, component = "mtp")
    assert Tokenizer.from_config(cfg).tokenizer_dir == str(tmp_path)


def test_agnes_text_only_and_indexer_defaults(tmp_path):
    flash_no_idx = copy.deepcopy(FLASH_CFG)
    for k in ("indexer_n_heads", "indexer_head_dim", "indexer_budget"):
        del flash_no_idx["text_config"][k]
    _write_dir(tmp_path / "flash", flash_no_idx)
    cfg = Config.from_directory(str(tmp_path / "flash"))
    assert cfg.vision is None
    assert "vision" not in cfg.model_classes
    assert (cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_budget) == (4, 256, 2048)

    pro_no_idx = copy.deepcopy(PRO_CFG)
    del pro_no_idx["text_config"]["indexer_n_heads"]
    _write_dir(tmp_path / "pro", pro_no_idx)
    with pytest.raises(ValueError):
        Config.from_directory(str(tmp_path / "pro"))


def test_tokenizer_compat_resolution_and_sparse_head(tmp_path, monkeypatch):
    _write_dir(tmp_path, FLASH_CFG, "AgnesMoeImageProcessor", has_mtp_weights = True)
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [5, 3]}))
    compat = tmp_path / "tokenizer-compat"
    compat.mkdir()
    _make_bpe_tokenizer(compat / "tokenizer.json")
    (compat / "tokenizer_config.json").write_text(json.dumps({
        "eos_token": "<|im_end|>", "added_tokens_decoder": {"10": {"content": "<think>", "special": True}},
    }))
    assert resolve_tokenizer_dir(str(tmp_path)) == str(compat)
    cfg = Config.from_directory(str(tmp_path))
    tok = Tokenizer.from_config(cfg)
    assert tok.tokenizer_dir == str(compat)
    assert cfg.eos_token_id == 5
    assert {3, 5} <= set(cfg.eos_token_id_list)
    assert tok.path_generation_config_json == os.path.join(str(tmp_path), "generation_config.json")
    assert tok.encode("t<think>t", encode_special_tokens = True).tolist() == [[0, 10, 0]]

    monkeypatch.setattr(sparse_head, "TOKEN_STATS_DIR", str(tmp_path / "stats"))
    assert sparse_head.token_stats_path(str(tmp_path), 256) == sparse_head.token_stats_path(str(compat), 256)

    (compat / "tokenizer_config.json").unlink()
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": {"10": {"content": "<|m|>", "special": True}}}))
    tok_partial = Tokenizer.from_config(cfg)
    assert tok_partial.path_tokenizer_config_json == os.path.join(str(tmp_path), "tokenizer_config.json")
    assert tok_partial.encode("t<|m|>t", encode_special_tokens = True).tolist() == [[0, 10, 0]]

    _make_bpe_tokenizer(tmp_path / "tokenizer.json")
    assert resolve_tokenizer_dir(str(tmp_path)) == str(tmp_path)


def test_ngram_check_tokenizer_compat(tmp_path):
    _write_dir(tmp_path, FLASH_CFG, "AgnesMoeImageProcessor", has_mtp_weights = True)
    compat = tmp_path / "tokenizer-compat"
    compat.mkdir()
    _make_bpe_tokenizer(compat / "tokenizer.json")
    compat_cfg = json.dumps({"eos_token": "<|im_end|>"})
    root_cfg = json.dumps({"eos_token": "<|endoftext|>"})
    compat_added = json.dumps({"<think>": 10})
    (compat / "tokenizer_config.json").write_text(compat_cfg)
    (tmp_path / "tokenizer_config.json").write_text(root_cfg)
    (compat / "added_tokens.json").write_text(compat_added)

    cfg = Config.from_directory(str(tmp_path))
    tok = Tokenizer.from_config(cfg)
    stub_tok = SimpleNamespace(config = SimpleNamespace(directory = str(tmp_path)))

    h_tok = _sha(compat / "tokenizer.json")
    h_compat_cfg = _sha(compat / "tokenizer_config.json")
    h_root_cfg = _sha(tmp_path / "tokenizer_config.json")
    h_added = _sha(compat / "added_tokens.json")

    posix_files = {
        "tokenizer-compat/tokenizer.json": h_tok,
        "tokenizer-compat/tokenizer_config.json": h_compat_cfg,
        "tokenizer-compat/added_tokens.json": h_added,
        "tokenizer_config.json": h_root_cfg,
    }
    win_files = {k.replace("/", "\\"): v for k, v in posix_files.items()}
    flat_files = {"tokenizer.json": h_tok, "tokenizer_config.json": h_compat_cfg, "added_tokens.json": h_added}

    for files in (posix_files, win_files, flat_files):
        corpus = object.__new__(NgramCorpus)
        corpus.metadata = {"tokenizer": {"files": files}}
        corpus.check_tokenizer(tok)
        corpus.check_tokenizer(stub_tok)

    bad_corpus = object.__new__(NgramCorpus)
    bad_corpus.metadata = {"tokenizer": {"files": {"tokenizer-compat/tokenizer.json": "bad"}}}
    with pytest.raises(ValueError, match = "tokenizer mismatch"):
        bad_corpus.check_tokenizer(tok)

    # Deleting tokenizer-compat/tokenizer_config.json must not silently pass via root fallback
    (compat / "tokenizer_config.json").unlink()
    corpus = object.__new__(NgramCorpus)
    corpus.metadata = {"tokenizer": {"files": posix_files}}
    for target in (Tokenizer.from_config(cfg), stub_tok):
        with pytest.raises(ValueError, match = "tokenizer_config.json"):
            corpus.check_tokenizer(target)

    # Deleting tokenizer-compat/added_tokens.json must fail when recorded in corpus
    (compat / "tokenizer_config.json").write_text(compat_cfg)
    (compat / "added_tokens.json").unlink()
    for target in (Tokenizer.from_config(cfg), stub_tok):
        with pytest.raises(ValueError, match = "added_tokens.json"):
            corpus.check_tokenizer(target)


def test_compile_copies_tokenizer_compat(tmp_path):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_dir(in_dir, FLASH_CFG)
    (in_dir / "tokenizer-compat").mkdir()
    _make_bpe_tokenizer(in_dir / "tokenizer-compat" / "tokenizer.json")
    cfg = SimpleNamespace(stc = SafetensorsCollection(str(in_dir)), model_classes = {})
    args = {"in_dir": str(in_dir), "out_dir": str(out_dir), "model_stc": True, "shard_size": 100, "final_bits": 4.0, "head_bits": 6}
    compile_model(args, SimpleNamespace(modules = []), cfg, None)
    assert (out_dir / "tokenizer-compat" / "tokenizer.json").is_file()
