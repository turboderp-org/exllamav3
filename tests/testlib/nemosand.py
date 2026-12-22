"""Small NemoSand adapter in the release layout, with a synthetic FP8 donor shard."""

import json
import struct

import numpy as np
from tokenizers import Tokenizer, models

WEIGHT_KEY = "layers.1.engram.embed.weight"
SCALE_KEY = "layers.1.engram.embed.scale"
SHARD = "model-00047-of-00048.safetensors"
KV = "adapter_m4mx_slot0_kv_f16.bin"
GATE = "adapter_m4mx_slot0_gate_f32.bin"


def write_shard(path, entries):
    header = {}
    offset = 0
    for key, dtype, shape in entries:
        end = offset + shape[0] * shape[1] * (2 if dtype in ("BF16", "F16") else 1)
        header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        offset = end
    raw = json.dumps(header).encode()
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        f.truncate(8 + len(raw) + offset)
    return 8 + len(raw)


def make_adapter(tmp_path):
    directory = tmp_path / "nemosand"
    directory.mkdir()
    config = {"source_revision": "8108c1f477ea07125394e8be834696f6f9b13cfe", "alpha": 0.8, "tau": 0.05, "stream_mask": [0, 0, 1]}
    meta = {
        "ple_layers": [1, 14], "ngram_size": 4, "heads_per_ngram": 8,
        "head_vocab_sizes": [5] * 23 + [13] + [7] * 24,
        "layer_multipliers_u64": [76632096046245, 4839876093313, 35959672319349, 73987337458391] + [1] * 4,
    }
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "ds41_engram_meta.json").write_text(json.dumps(meta))
    donor = Tokenizer(models.BPE(vocab = {c: i for i, c in enumerate("abcd", 10)}, merges = []))
    donor.save(str(directory / "tokenizer.json"))
    token_map = np.arange(129280, dtype = np.int64) % 128
    token_map[10:14] = [100, 101, 102, 103]
    token_map.tofile(directory / "ds41_token_map.bin")
    offset = write_shard(directory / SHARD, [
        (WEIGHT_KEY, "F8_E4M3", [128, 256]), (SCALE_KEY, "F8_E8M0", [128, 8]),
        ("layers.14.engram.embed.weight", "F8_E4M3", [128, 256]),
    ])
    # One hot FP8 rows and an identity projection make different histories observable in the residual.
    with (directory / SHARD).open("r+b") as f:
        f.seek(offset)
        (np.eye(128, 256, dtype = np.uint8) * 0x38).tofile(f)
        f.write(bytes([127]) * (128 * 8))
    with (directory / KV).open("wb") as f:
        f.seek(3 * 256 * 6144 * 2)
        np.tile(np.eye(256, dtype = np.float16), 24).tofile(f)
    np.ones((3, 256), dtype = np.float32).tofile(directory / GATE)
    return directory
