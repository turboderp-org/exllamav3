"""
External Engram shard loading via Config.from_directory(..., engram_dir=...) and EXL3_ENGRAM_DIR:

- Registers only layers.<id>.engram.embed.{weight,scale} for configured engram_layer_ids
- Derives layer IDs dynamically from config instead of hardcoding [1, 14]
- Never overwrites quantized/dequantized engram.{q_weight,k_weight,wkv.weight} or leaks FP8 wkv.scale
- Invalidates SafetensorsCollection trie caches after adding filtered external shards
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from exllamav3 import Config
from exllamav3.loader import SafetensorsCollection

pytestmark = pytest.mark.nogpu

_DTYPE_BYTES = {
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
}


def write_synthetic_safetensors(path: Path, specs: dict[str, tuple[str, list[int]]]) -> None:
    """Write a valid synthetic .safetensors file with zero-filled tensor payloads."""
    header: dict[str, dict] = {}
    offset = 0
    for name, (dtype, shape) in specs.items():
        numel = 1
        for dim in shape:
            numel *= dim
        nbytes = numel * _DTYPE_BYTES[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes

    header_bytes = json.dumps(header, separators = (",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(b"\x00" * offset)


def make_deepseek_v41_config(engram_layer_ids: list[int]) -> dict:
    num_layers = max(16, max(engram_layer_ids, default = 0) + 1)
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "vocab_size": 1024,
            "hidden_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "q_lora_rank": 64,
            "num_hidden_layers": num_layers,
            "moe_intermediate_size": 128,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "kv_source_layer_ids": [2, 8, 14],
            "index_source_layer_ids": [2, 8, 14],
            "compress_ratios": [0, 0] + [2] * (num_layers - 2),
            "engram_layer_ids": engram_layer_ids,
            "engram_compressed_vocab_size": 512,
        },
    }


class TestExternalEngramDir(unittest.TestCase):

    def test_explicit_engram_dir_registers_only_embed_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            engram_dir = root / "engram"
            model_dir.mkdir()
            engram_dir.mkdir()

            (model_dir / "config.json").write_text(
                json.dumps(make_deepseek_v41_config([1, 14])),
                encoding = "utf-8",
            )

            main_shard = model_dir / "model-00001-of-00041.safetensors"
            write_synthetic_safetensors(
                main_shard,
                {
                    "embed.weight": ("BF16", [8, 8]),
                    "layers.1.engram.q_weight": ("BF16", [4, 8]),
                    "layers.1.engram.k_weight": ("BF16", [4, 8]),
                    "layers.1.engram.wkv.weight": ("F16", [8, 8]),
                    "layers.14.engram.q_weight": ("BF16", [4, 8]),
                    "layers.14.engram.k_weight": ("BF16", [4, 8]),
                    "layers.14.engram.wkv.weight": ("F16", [8, 8]),
                },
            )

            ext_47 = engram_dir / "model-00047-of-00048.safetensors"
            write_synthetic_safetensors(
                ext_47,
                {
                    "layers.1.engram.embed.weight": ("F8_E4M3", [16, 8]),
                    "layers.1.engram.embed.scale": ("F8_E8M0", [16, 1]),
                    "layers.1.engram.q_weight": ("BF16", [4, 8]),
                    "layers.1.engram.k_weight": ("BF16", [4, 8]),
                    "layers.1.engram.wkv.weight": ("F8_E4M3", [8, 8]),
                    "layers.1.engram.wkv.scale": ("F8_E8M0", [8, 1]),
                },
            )

            ext_48 = engram_dir / "model-00048-of-00048.safetensors"
            write_synthetic_safetensors(
                ext_48,
                {
                    "layers.14.engram.embed.weight": ("F8_E4M3", [16, 8]),
                    "layers.14.engram.embed.scale": ("F8_E8M0", [16, 1]),
                    "layers.14.engram.q_weight": ("BF16", [4, 8]),
                    "layers.14.engram.k_weight": ("BF16", [4, 8]),
                    "layers.14.engram.wkv.weight": ("F8_E4M3", [8, 8]),
                    "layers.14.engram.wkv.scale": ("F8_E8M0", [8, 1]),
                },
            )

            unrelated = engram_dir / "model-00001-of-00048.safetensors"
            write_synthetic_safetensors(unrelated, {"embed.weight": ("BF16", [8, 8])})

            cfg = Config.from_directory(str(model_dir), engram_dir = engram_dir)
            stc = cfg.stc

            self.assertEqual(stc.tensor_file_map["layers.1.engram.embed.weight"], str(ext_47))
            self.assertEqual(stc.tensor_file_map["layers.1.engram.embed.scale"], str(ext_47))
            self.assertEqual(stc.tensor_file_map["layers.14.engram.embed.weight"], str(ext_48))
            self.assertEqual(stc.tensor_file_map["layers.14.engram.embed.scale"], str(ext_48))

            # Quantized/dequantized projections in model_dir must never be clobbered
            for lid in (1, 14):
                self.assertEqual(stc.tensor_file_map[f"layers.{lid}.engram.q_weight"], str(main_shard))
                self.assertEqual(stc.tensor_file_map[f"layers.{lid}.engram.k_weight"], str(main_shard))
                self.assertEqual(stc.tensor_file_map[f"layers.{lid}.engram.wkv.weight"], str(main_shard))
                self.assertNotIn(f"layers.{lid}.engram.wkv.scale", stc.tensor_file_map)

            self.assertNotIn(str(unrelated), stc.tensor_files)

            listed = stc.list_tensors("layers.1.engram", only_serializable = True)
            self.assertEqual(
                sorted(listed.keys()),
                [
                    "layers.1.engram.embed.scale",
                    "layers.1.engram.embed.weight",
                    "layers.1.engram.k_weight",
                    "layers.1.engram.q_weight",
                    "layers.1.engram.wkv.weight",
                ],
            )

    def test_env_var_fallback_uses_dynamic_engram_layer_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            engram_dir = root / "engram"
            model_dir.mkdir()
            engram_dir.mkdir()

            (model_dir / "config.json").write_text(
                json.dumps(make_deepseek_v41_config([2, 7])),
                encoding = "utf-8",
            )
            write_synthetic_safetensors(
                model_dir / "model-00001-of-00041.safetensors",
                {
                    "layers.2.engram.wkv.weight": ("F16", [8, 8]),
                    "layers.7.engram.wkv.weight": ("F16", [8, 8]),
                },
            )
            ext_shard = engram_dir / "engram-custom.safetensors"
            write_synthetic_safetensors(
                ext_shard,
                {
                    "layers.1.engram.embed.weight": ("F8_E4M3", [8, 8]),
                    "layers.1.engram.embed.scale": ("F8_E8M0", [8, 1]),
                    "layers.2.engram.embed.weight": ("F8_E4M3", [8, 8]),
                    "layers.2.engram.embed.scale": ("F8_E8M0", [8, 1]),
                    "layers.7.engram.embed.weight": ("F8_E4M3", [8, 8]),
                    "layers.7.engram.embed.scale": ("F8_E8M0", [8, 1]),
                    "layers.2.engram.wkv.scale": ("F8_E8M0", [8, 1]),
                },
            )

            with patch.dict(os.environ, {"EXL3_ENGRAM_DIR": str(engram_dir)}):
                cfg = Config.from_directory(str(model_dir))

            self.assertEqual(cfg.stc.tensor_file_map["layers.2.engram.embed.weight"], str(ext_shard))
            self.assertEqual(cfg.stc.tensor_file_map["layers.7.engram.embed.scale"], str(ext_shard))
            self.assertNotIn("layers.1.engram.embed.weight", cfg.stc.tensor_file_map)
            self.assertNotIn("layers.2.engram.wkv.scale", cfg.stc.tensor_file_map)

    def test_trie_cache_invalidated_when_filtered_files_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            engram_dir = root / "engram"
            model_dir.mkdir()
            engram_dir.mkdir()

            write_synthetic_safetensors(
                model_dir / "model-00001.safetensors",
                {"layers.1.engram.wkv.weight": ("F16", [8, 8])},
            )
            write_synthetic_safetensors(
                engram_dir / "engram.safetensors",
                {
                    "layers.1.engram.embed.weight": ("F8_E4M3", [8, 8]),
                    "layers.1.engram.embed.scale": ("F8_E8M0", [8, 1]),
                    "layers.1.engram.wkv.scale": ("F8_E8M0", [8, 1]),
                },
            )

            stc = SafetensorsCollection(str(model_dir))
            before_keys = stc.get_tensor_file_map_trie().keys("layers.1.engram.")
            self.assertEqual(before_keys, ["layers.1.engram.wkv.weight"])

            registered = stc.add_filtered_tensor_files(
                engram_dir,
                ["layers.1.engram.embed.weight", "layers.1.engram.embed.scale"],
            )
            self.assertEqual(
                sorted(registered),
                ["layers.1.engram.embed.scale", "layers.1.engram.embed.weight"],
            )
            after_keys = sorted(stc.get_tensor_file_map_trie().keys("layers.1.engram."))
            self.assertEqual(
                after_keys,
                [
                    "layers.1.engram.embed.scale",
                    "layers.1.engram.embed.weight",
                    "layers.1.engram.wkv.weight",
                ],
            )

    def test_non_engram_model_ignores_env_and_missing_explicit_dir_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qwen_dir = root / "qwen"
            dsv_dir = root / "dsv"
            qwen_dir.mkdir()
            dsv_dir.mkdir()

            (qwen_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen3ForCausalLM"],
                        "head_dim": 64,
                        "hidden_act": "silu",
                        "hidden_size": 256,
                        "intermediate_size": 512,
                        "max_position_embeddings": 4096,
                        "num_attention_heads": 4,
                        "num_hidden_layers": 2,
                        "num_key_value_heads": 2,
                        "rms_norm_eps": 1e-6,
                        "rope_theta": 1000000,
                        "tie_word_embeddings": False,
                        "vocab_size": 1024,
                    }
                ),
                encoding = "utf-8",
            )
            (dsv_dir / "config.json").write_text(
                json.dumps(make_deepseek_v41_config([1, 14])),
                encoding = "utf-8",
            )

            missing = root / "does_not_exist"
            with patch.dict(os.environ, {"EXL3_ENGRAM_DIR": str(missing)}):
                cfg = Config.from_directory(str(qwen_dir))
                self.assertEqual(cfg.architecture, "Qwen3ForCausalLM")

                with self.assertRaises(FileNotFoundError):
                    Config.from_directory(str(dsv_dir), engram_dir = missing)

    def test_config_json_engram_dir_relative_absolute_and_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "model"
            rel_dir = root / "shared_engram"
            abs_dir = root / "abs_engram"
            env_dir = root / "env_engram"
            for d in (model_dir, rel_dir, abs_dir, env_dir):
                d.mkdir()

            def write_engram(folder: Path, filename: str) -> Path:
                p = folder / filename
                write_synthetic_safetensors(
                    p,
                    {
                        "layers.1.engram.embed.weight": ("F8_E4M3", [8, 8]),
                        "layers.1.engram.embed.scale": ("F8_E8M0", [8, 1]),
                        "layers.14.engram.embed.weight": ("F8_E4M3", [8, 8]),
                        "layers.14.engram.embed.scale": ("F8_E8M0", [8, 1]),
                        "layers.1.engram.wkv.scale": ("F8_E8M0", [8, 1]),
                    },
                )
                return p

            rel_shard = write_engram(rel_dir, "rel.safetensors")
            abs_shard = write_engram(abs_dir, "abs.safetensors")
            write_engram(env_dir, "env.safetensors")
            write_synthetic_safetensors(
                model_dir / "model-00001.safetensors",
                {"layers.1.engram.wkv.weight": ("F16", [8, 8])},
            )

            # Relative path in config.json overrides EXL3_ENGRAM_DIR
            cfg_data = make_deepseek_v41_config([1, 14])
            cfg_data["engram_dir"] = "../shared_engram"
            (model_dir / "config.json").write_text(json.dumps(cfg_data), encoding = "utf-8")
            with patch.dict(os.environ, {"EXL3_ENGRAM_DIR": str(env_dir)}):
                cfg = Config.from_directory(str(model_dir))
            self.assertEqual(cfg.stc.tensor_file_map["layers.1.engram.embed.weight"], str(rel_shard))
            self.assertNotIn("layers.1.engram.wkv.scale", cfg.stc.tensor_file_map)

            # Explicit engram_dir argument overrides config.json
            cfg_arg = Config.from_directory(str(model_dir), engram_dir = abs_dir)
            self.assertEqual(cfg_arg.stc.tensor_file_map["layers.1.engram.embed.weight"], str(abs_shard))

            # Absolute path in config.json works cleanly
            cfg_data["engram_dir"] = str(abs_dir)
            (model_dir / "config.json").write_text(json.dumps(cfg_data), encoding = "utf-8")
            cfg_abs = Config.from_directory(str(model_dir))
            self.assertEqual(cfg_abs.stc.tensor_file_map["layers.14.engram.embed.scale"], str(abs_shard))

            # Missing config.json engram_dir raises explicitly
            cfg_data["engram_dir"] = str(root / "missing")
            (model_dir / "config.json").write_text(json.dumps(cfg_data), encoding = "utf-8")
            with self.assertRaises(FileNotFoundError):
                Config.from_directory(str(model_dir))


if __name__ == "__main__":
    unittest.main()
