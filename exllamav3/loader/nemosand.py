from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from .safetensors import SafetensorsCollection

"""
Pass nemosand_dir to Model.from_config for NemoChonk. Keep the M4-Sparse release files in that
directory and add the pinned DeepSeek-V4.1 tokenizer.json and model-00047-of-00048.safetensors
(links work). Optional config.json overrides the released alpha, tau and stream_mask.
Only layer 1 of the FP8 donor is used.
"""

SOURCE_REVISION = "8108c1f477ea07125394e8be834696f6f9b13cfe"
TABLE = "layers.1.engram.embed"
EMBED_DIM = 24 * 256
PAD = 2


def _read_json(path):
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError) as e:
        raise ValueError(f"Invalid NemoSand file {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _layer_values(meta, key, count):
    values = meta.get(key)
    values = values[:count] if isinstance(values, list) else []
    if len(values) != count or not all(type(v) is int and 0 < v < 1 << 63 for v in values):
        raise ValueError(f"NemoSand {key} must start with {count} positive int64 values")
    return values


class NemoSandAdapter:
    @classmethod
    def load(cls, directory: str | os.PathLike, hidden_size: int) -> NemoSandAdapter | None:
        if not isinstance(directory, (str, os.PathLike)) or not directory or not os.path.isdir(directory):
            raise ValueError(f"Expected a NemoSand adapter directory, got {directory!r}")
        root = Path(directory).absolute()
        path = root / "config.json"
        config = _read_json(path) if os.path.lexists(path) else {}
        if config.get("source_revision", SOURCE_REVISION) != SOURCE_REVISION:
            raise ValueError(f"NemoSand source_revision must be {SOURCE_REVISION}")
        alpha = config.get("alpha", 0.8)
        tau = config.get("tau", 0.05)
        mask = config.get("stream_mask", [0, 0, 1])
        if not _finite(alpha) or alpha < 0:
            raise ValueError("NemoSand alpha must be finite and non-negative")
        if not _finite(tau) or tau < 0:
            raise ValueError("NemoSand tau must be finite and non-negative")
        if not isinstance(mask, list) or len(mask) != 3 or not all(map(_finite, mask)):
            raise ValueError("NemoSand stream_mask must contain three finite numbers")
        if not alpha or not any(mask):
            return None
        return cls(root, hidden_size, alpha, tau, mask)

    def __init__(self, root, hidden_size, alpha, tau, mask):
        self.alpha = alpha
        self.tau = tau
        self.stream_mask = mask
        meta = _read_json(root / "ds41_engram_meta.json")
        if _layer_values(meta, "ple_layers", 1) != [1]:
            raise ValueError("NemoSand ple_layers must start with layer 1")
        for key, expected in (("ngram_size", 4), ("heads_per_ngram", 8)):
            if type(meta.get(key)) is not int or meta[key] != expected:
                raise ValueError(f"NemoSand {key} must be {expected}")
        self.head_vocab_sizes = _layer_values(meta, "head_vocab_sizes", 24)
        self.layer_multipliers = _layer_values(meta, "layer_multipliers_u64", 4)

        def asset(name, size = None):
            path = root / name
            if not path.is_file():
                raise ValueError(f"Missing NemoSand file: {path}")
            if size is not None and path.stat().st_size != size:
                raise ValueError(f"Expected {size} bytes in {path}")
            return str(path)

        self.tokenizer = asset("tokenizer.json")
        self.kv = asset("adapter_m4mx_slot0_kv_f16.bin", 4 * hidden_size * EMBED_DIM * 2)
        self.gate = asset("adapter_m4mx_slot0_gate_f32.bin", 3 * hidden_size * 4)
        path = asset("ds41_token_map.bin", 129280 * 8)
        self.token_map = np.fromfile(path, dtype = np.int64)
        if self.token_map.size != 129280 or self.token_map[PAD] != PAD or np.any(self.token_map < -1):
            raise ValueError(f"Invalid {path}: expected 129280 ids >= -1 with pad id 2 mapped to 2")

        shard = asset("model-00047-of-00048.safetensors")
        self.stc = SafetensorsCollection(shard)
        header = self.stc.file_headers[shard]
        weight, scale = TABLE + ".weight", TABLE + ".scale"
        rows = None
        for key, dtype, width in ((weight, "F8_E4M3", 256), (scale, "F8_E8M0", 8)):
            tensor = header.get(key)
            if tensor is None or tensor["dtype"] != dtype:
                raise ValueError(f"Expected {dtype} tensor {key} in {shard}")
            shape = tensor["shape"]
            if len(shape) != 2 or shape[1] != width or (rows is not None and shape[0] != rows):
                raise ValueError(f"Expected {key} shape [{rows or 'rows'}, {width}], got {shape}")
            rows = shape[0]
        if rows < sum(self.head_vocab_sizes):
            raise ValueError(f"Too few rows in {weight}: {rows}")
        self.stc.tensor_file_map = {weight: shard, scale: shard}

        self.identity = self._fingerprint(shard, header)

    def _fingerprint(self, shard, header):
        # v0.2 changed which suffixes inject a residual. Don't reuse older cached prefixes.
        settings = ["nemosand-v0.2", SOURCE_REVISION, self.alpha, self.tau, self.stream_mask]
        h = hashlib.sha256(json.dumps([settings, self.head_vocab_sizes, self.layer_multipliers]).encode())
        h.update(self.token_map)
        for path in (self.tokenizer, self.kv, self.gate):
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(8 << 20), b""):
                    h.update(chunk)
        # Sample each tensor separately so the small scale table can't fall between weight samples.
        with open(shard, "rb") as f:
            base = header["_header_offset"]
            h.update(f.read(base))
            h.update(str(os.fstat(f.fileno()).st_size).encode())
            for key in self.stc.tensor_file_map:
                start, end = header[key]["data_offsets"]
                size = end - start
                if size <= 7 * 65536:
                    f.seek(base + start)
                    h.update(f.read(size))
                else:
                    for i in range(7):
                        f.seek(base + start + (size - 65536) * i // 6)
                        h.update(f.read(65536))
        return h.digest()
