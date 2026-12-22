from __future__ import annotations

import copy
import hashlib
import json
import math
import os

import numpy as np

"""
External NemoSand Engram sidecar manifest for NemoChonk: validates the pinned DeepSeek-V4.1
layer-1 source artifacts without loading the full Engram table, then registers only
`layers.1.engram.embed.weight` and `layers.1.engram.embed.scale` as disk-backed tensors on the
recipient collection.

The manifest is a JSON object naming the donor safetensors shard, donor tokenizer, int64 token
map, folded adapter `kv_f16` and `gate_f32` files, and the layer-1 n-gram hash parameters. Paths
are relative to the manifest unless absolute. Assets are never discovered or downloaded.

The cache identity hashes the manifest, tokenizer, token map and adapter payloads. For the donor
shard it includes the header, file size and samples of both layer-1 tensors. Limits: layer 1 only,
no slot 1, no layer maps, no MTP, no vision and no tensor parallel.
"""


class NemoSandManifest:
    SOURCE_REVISION = "8108c1f477ea07125394e8be834696f6f9b13cfe"
    LAYER = 1
    NGRAM_SIZE = 4
    HEADS_PER_NGRAM = 8
    NUM_HEADS = 24
    NUM_MULTIPLIERS = 4
    EMBED_DIM = 256
    SCALE_DIM = 8
    KV_ROWS = 12288
    GATE_ROWS = 3
    GATE_DIM = 3072
    KV_BYTES = KV_ROWS * 6144 * 2
    GATE_BYTES = GATE_ROWS * GATE_DIM * 4
    TOKEN_MAP_SIZE = 129280
    PAD_TOKEN_ID = 2
    PAD_MAPPED_ID = 2
    WEIGHT_KEY = "layers.1.engram.embed.weight"
    SCALE_KEY = "layers.1.engram.embed.scale"

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self.directory = os.path.dirname(self.path)
        self._identity = None

    @classmethod
    def load(cls, path: str) -> NemoSandManifest:
        obj = cls(path)
        obj._read()
        return obj

    @staticmethod
    def _sha256_file(path: str) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _is_number(v) -> bool:
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

    @staticmethod
    def _is_int(v) -> bool:
        return isinstance(v, int) and not isinstance(v, bool)

    def _resolve(self, field: str, value) -> str:
        if not isinstance(value, str) or not value:
            raise ValueError(f"Manifest field {field!r} must be a non-empty path")
        path = value if os.path.isabs(value) else os.path.join(self.directory, value)
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            raise ValueError(f"Manifest field {field!r}: file not found: {path}")
        return path

    def _read(self) -> None:
        try:
            with open(self.path, "rb") as f:
                raw = f.read()
            doc = json.loads(raw.decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as e:
            raise ValueError(f"Invalid NemoSand manifest {self.path}: {e}") from e
        if not isinstance(doc, dict):
            raise ValueError(f"Invalid NemoSand manifest {self.path}: expected a JSON object")
        self._manifest_sha256 = hashlib.sha256(raw).hexdigest()

        if not self._is_int(doc.get("version")) or doc.get("version") != 1:
            raise ValueError("Manifest field 'version' must be 1")
        rev = doc.get("source_revision")
        if not isinstance(rev, str) or rev != self.SOURCE_REVISION:
            raise ValueError(
                f"Manifest field 'source_revision' must be {self.SOURCE_REVISION!r}, got {rev!r}"
            )
        self.source_revision = rev

        self.donor_shard = self._resolve("donor_shard", doc.get("donor_shard"))
        self.donor_tokenizer = self._resolve("donor_tokenizer", doc.get("donor_tokenizer"))
        self.token_map_path = self._resolve("token_map", doc.get("token_map"))
        self._validate_token_map()

        ngram_size = doc.get("ngram_size")
        if not self._is_int(ngram_size) or ngram_size != self.NGRAM_SIZE:
            raise ValueError(f"Manifest field 'ngram_size' must be {self.NGRAM_SIZE}")
        heads_per_ngram = doc.get("heads_per_ngram")
        if not self._is_int(heads_per_ngram) or heads_per_ngram != self.HEADS_PER_NGRAM:
            raise ValueError(f"Manifest field 'heads_per_ngram' must be {self.HEADS_PER_NGRAM}")
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram

        sizes = doc.get("head_vocab_sizes")
        if not (isinstance(sizes, list) and len(sizes) == self.NUM_HEADS
                and all(self._is_int(v) and v > 0 for v in sizes)):
            raise ValueError(f"Manifest field 'head_vocab_sizes' must be {self.NUM_HEADS} positive integers")
        mults = doc.get("layer_multipliers")
        if not (isinstance(mults, list) and len(mults) == self.NUM_MULTIPLIERS
                and all(self._is_int(v) and 0 < v <= (1 << 63) - 1 for v in mults)):
            raise ValueError(f"Manifest field 'layer_multipliers' must be {self.NUM_MULTIPLIERS} positive int64 values")
        self.head_vocab_sizes = list(sizes)
        self.layer_multipliers = list(mults)
        self.rows = self._validate_donor_shard()

        adapter = doc.get("adapter")
        if not isinstance(adapter, dict):
            raise ValueError("Manifest field 'adapter' must be an object")
        self.kv_f16_path = self._resolve("adapter.kv_f16", adapter.get("kv_f16"))
        self.gate_f32_path = self._resolve("adapter.gate_f32", adapter.get("gate_f32"))
        kv_size = os.path.getsize(self.kv_f16_path)
        if kv_size != self.KV_BYTES:
            raise ValueError(
                f"Manifest field 'adapter.kv_f16' has {kv_size} bytes, expected {self.KV_BYTES}"
            )
        gate_size = os.path.getsize(self.gate_f32_path)
        if gate_size != self.GATE_BYTES:
            raise ValueError(
                f"Manifest field 'adapter.gate_f32' has {gate_size} bytes, expected {self.GATE_BYTES}"
            )
        alpha = adapter.get("alpha")
        tau = adapter.get("tau")
        stream_mask = adapter.get("stream_mask")
        if not self._is_number(alpha) or alpha < 0:
            raise ValueError("Manifest field 'adapter.alpha' must be a finite non-negative number")
        if not self._is_number(tau):
            raise ValueError("Manifest field 'adapter.tau' must be a finite number")
        if not (isinstance(stream_mask, list) and len(stream_mask) == 3
                and all(self._is_number(v) for v in stream_mask)):
            raise ValueError("Manifest field 'adapter.stream_mask' must be three finite numbers")
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.stream_mask = [float(v) for v in stream_mask]

    def _validate_token_map(self) -> None:
        expected = self.TOKEN_MAP_SIZE * 8
        size = os.path.getsize(self.token_map_path)
        if size != expected:
            raise ValueError(
                f"Manifest field 'token_map' has {size} bytes, expected {expected} "
                f"({self.TOKEN_MAP_SIZE} int64 entries)"
            )
        token_map = np.fromfile(self.token_map_path, dtype = np.int64)
        if token_map.shape != (self.TOKEN_MAP_SIZE,):
            raise ValueError(f"Manifest field 'token_map' must contain {self.TOKEN_MAP_SIZE} int64 entries")
        if int(token_map[self.PAD_TOKEN_ID]) != self.PAD_MAPPED_ID:
            raise ValueError(
                f"Manifest field 'token_map' pad token {self.PAD_TOKEN_ID} maps to "
                f"{int(token_map[self.PAD_TOKEN_ID])}, expected {self.PAD_MAPPED_ID}"
            )
        if np.any(token_map < -1):
            raise ValueError("Manifest field 'token_map' contains values below -1")
        self.token_map = token_map
        self.pad_mapped = int(token_map[self.PAD_TOKEN_ID])

    def _validate_donor_shard(self) -> int:
        from ..loader.safetensors import read_header
        try:
            header = read_header(self.donor_shard, None)
        except (OSError, ValueError) as e:
            raise ValueError(f"Invalid NemoSand donor shard {self.donor_shard}: {e}") from e
        weight = header.get(self.WEIGHT_KEY)
        if not isinstance(weight, dict):
            raise ValueError(f"Donor shard is missing required tensor {self.WEIGHT_KEY}")
        scale = header.get(self.SCALE_KEY)
        if not isinstance(scale, dict):
            raise ValueError(f"Donor shard is missing required tensor {self.SCALE_KEY}")
        if weight.get("dtype") != "F8_E4M3":
            raise ValueError(f"Donor tensor {self.WEIGHT_KEY} must have dtype F8_E4M3, got {weight.get('dtype')!r}")
        if scale.get("dtype") != "F8_E8M0":
            raise ValueError(f"Donor tensor {self.SCALE_KEY} must have dtype F8_E8M0, got {scale.get('dtype')!r}")
        wshape = weight.get("shape")
        sshape = scale.get("shape")
        if not (isinstance(wshape, list) and len(wshape) == 2 and wshape[1] == self.EMBED_DIM
                and self._is_int(wshape[0]) and wshape[0] > 0):
            raise ValueError(f"Donor tensor {self.WEIGHT_KEY} must have shape [rows, {self.EMBED_DIM}], got {wshape}")
        if not (isinstance(sshape, list) and len(sshape) == 2 and sshape[1] == self.SCALE_DIM
                and self._is_int(sshape[0]) and sshape[0] > 0):
            raise ValueError(f"Donor tensor {self.SCALE_KEY} must have shape [rows, {self.SCALE_DIM}], got {sshape}")
        if wshape[0] != sshape[0]:
            raise ValueError(
                f"Donor tensor {self.WEIGHT_KEY} rows {wshape[0]} do not match "
                f"{self.SCALE_KEY} rows {sshape[0]}"
            )
        rows = int(wshape[0])
        required_rows = sum(self.head_vocab_sizes)
        if rows < required_rows:
            raise ValueError(
                f"Donor tensor {self.WEIGHT_KEY} has {rows} rows, fewer than the {required_rows} "
                "rows required by head_vocab_sizes"
            )
        self._data_offset = header["_header_offset"]
        self._donor_ranges = (weight["data_offsets"], scale["data_offsets"])
        return rows

    def identity(self) -> dict:
        if self._identity is not None:
            return copy.deepcopy(self._identity)
        # Sample each tensor separately so the much smaller scale table can't fall between samples.
        donor_hash = hashlib.sha256()
        chunk = 65536
        with open(self.donor_shard, "rb") as f:
            donor_hash.update(f.read(self._data_offset))
            donor_hash.update(str(os.fstat(f.fileno()).st_size).encode("ascii"))
            for start, end in self._donor_ranges:
                size = end - start
                if size <= 7 * chunk:
                    f.seek(self._data_offset + start)
                    donor_hash.update(f.read(size))
                else:
                    for i in range(7):
                        f.seek(self._data_offset + start + (size - chunk) * i // 6)
                        donor_hash.update(f.read(chunk))
        self._identity = {
            "version": 1,
            "manifest_sha256": self._manifest_sha256,
            "source_revision": self.source_revision,
            "layer": self.LAYER,
            "donor_shard": {
                "rows": self.rows,
                "sampled_sha256": donor_hash.hexdigest(),
            },
            "donor_tokenizer_sha256": self._sha256_file(self.donor_tokenizer),
            "token_map_sha256": self._sha256_file(self.token_map_path),
            "pad_mapped": self.pad_mapped,
            "ngram": {
                "ngram_size": self.ngram_size,
                "heads_per_ngram": self.heads_per_ngram,
                "head_vocab_sizes": list(self.head_vocab_sizes),
                "layer_multipliers": list(self.layer_multipliers),
            },
            "adapter": {
                "kv_f16_sha256": self._sha256_file(self.kv_f16_path),
                "gate_f32_sha256": self._sha256_file(self.gate_f32_path),
                "alpha": self.alpha,
                "tau": self.tau,
                "stream_mask": list(self.stream_mask),
            },
        }
        return copy.deepcopy(self._identity)

    def prepare_config(self, config):
        """Keep donor tensors and the cache identity private to the enabled model."""
        infer = getattr(config, "infer_params", None)
        if infer is not None and getattr(infer, "ngram_lock", False):
            raise ValueError("NemoSand Engram donor table must stream from disk; EXL3_NGRAM_LOCK is not supported")
        existing = getattr(config, "nemosand_identity", None)
        if existing is not None:
            if existing != self.identity():
                raise ValueError("Config already has a different NemoSand manifest registered")
            return config

        from ..loader.safetensors import SafetensorsCollection, VariantSafetensorsCollection
        donor = SafetensorsCollection(self.donor_shard)
        required = (self.WEIGHT_KEY, self.SCALE_KEY)
        missing = [key for key in required if key not in donor.tensor_file_map]
        if missing:
            raise ValueError(f"Donor shard is missing required tensor(s): {', '.join(missing)}")
        donor.tensor_file_map = {key: donor.tensor_file_map[key] for key in required}
        donor.__dict__.pop("_get_tensor_file_map_trie", None)
        for key in required:
            handle = donor.get_tensor_handle(key, optional = True)
            if handle is None:
                raise ValueError(f"Donor tensor {key} cannot be streamed from disk")
            if os.path.abspath(handle.filename) != self.donor_shard:
                raise ValueError(f"Donor tensor {key} is not backed by {self.donor_shard}")

        config = copy.copy(config)
        stc = config.stc
        if isinstance(stc, VariantSafetensorsCollection):
            config.stc = VariantSafetensorsCollection(stc.main)
            config.stc.stcs.extend(stc.stcs)
        else:
            config.stc = VariantSafetensorsCollection(stc)
        config.stc.add_stc(list(required), donor)
        config.nemosand_identity = self.identity()
        return config
