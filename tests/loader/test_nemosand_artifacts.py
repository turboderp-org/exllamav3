"""
NemoSand sidecar manifest validation and donor tensor registration on CPU.

The donor shard is represented by a synthetic safetensors header whose E4M3 weight and
E8M0 scale payloads are tiny, so the tests exercise validation and disk-handle registration
without ever allocating or reading a real 100 GB Engram table.
"""
from __future__ import annotations

import json
import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exllamav3.loader.safetensors import DiskTensorHandle, SafetensorsCollection, VariantSafetensorsCollection, read_header
from exllamav3.util.nemosand_manifest import NemoSandManifest
from testlib.checkpoint import make_stc

pytestmark = pytest.mark.nogpu

REVISION = "8108c1f477ea07125394e8be834696f6f9b13cfe"
WEIGHT_KEY = "layers.1.engram.embed.weight"
SCALE_KEY = "layers.1.engram.embed.scale"
KV_BYTES = 12288 * 6144 * 2
GATE_BYTES = 3 * 3072 * 4
TOKEN_MAP_SIZE = 129280
HEAD_SIZES = [1] * 24
MULTIPLIERS = [76632096046245, 4839876093313, 35959672319349, 73987337458391]


def write_safetensors(path, entries):
    """entries: list of (name, dtype, shape, nbytes). Payload is zero bytes, sized by header."""
    header = {}
    offset = 0
    for name, dtype, shape, nbytes in entries:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw = json.dumps(header, separators = (",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        # Sparse payload: no need to write the declared bytes for header-only registration tests
        f.truncate(8 + len(raw) + offset)


def sparse_file(path, size, prefix = b""):
    with open(path, "wb") as f:
        f.write(prefix)
        f.truncate(size)


@pytest.fixture
def assets(tmp_path):
    d = tmp_path / "assets"
    d.mkdir()
    shard = d / "donor.safetensors"
    rows = 24
    write_safetensors(shard, [
        (WEIGHT_KEY, "F8_E4M3", [rows, 256], rows * 256),
        (SCALE_KEY, "F8_E8M0", [rows, 8], rows * 8),
        ("layers.14.engram.embed.weight", "F8_E4M3", [rows, 256], rows * 256),
        ("layers.14.engram.embed.scale", "F8_E8M0", [rows, 8], rows * 8),
        ("model.embed_tokens.weight", "F16", [4, 4], 4 * 4 * 2),
    ])
    tokenizer = d / "donor_tokenizer.json"
    tokenizer.write_text("{}")
    token_map = d / "ds41_token_map.bin"
    arr = np.arange(TOKEN_MAP_SIZE, dtype = np.int64) % 24
    arr[2] = 2
    arr.tofile(token_map)
    kv = d / "adapter_kv.bin"
    sparse_file(kv, KV_BYTES)
    gate = d / "adapter_gate.bin"
    sparse_file(gate, GATE_BYTES)
    manifest = {
        "version": 1,
        "source_revision": REVISION,
        "donor_shard": shard.name,
        "donor_tokenizer": tokenizer.name,
        "token_map": token_map.name,
        "ngram_size": 4,
        "heads_per_ngram": 8,
        "head_vocab_sizes": list(HEAD_SIZES),
        "layer_multipliers": list(MULTIPLIERS),
        "adapter": {
            "kv_f16": kv.name,
            "gate_f32": gate.name,
            "alpha": 0.8,
            "tau": 0.05,
            "stream_mask": [0, 0, 1],
        },
    }
    path = d / "nemosand.json"
    path.write_text(json.dumps(manifest))
    return SimpleNamespace(dir = d, path = path, manifest = manifest,
                           shard = shard, tokenizer = tokenizer, token_map = token_map,
                           kv = kv, gate = gate)


def write_manifest(assets, manifest):
    assets.path.write_text(json.dumps(manifest))
    return str(assets.path)


def config_for(tmp_path):
    rec = tmp_path / "recipient"
    rec.mkdir()
    config = SimpleNamespace(stc = make_stc({"recipient.weight": torch.zeros((4, 4), dtype = torch.half)}, rec))
    from exllamav3.model.config import InferParams
    config.infer_params = InferParams()
    return config


def test_valid_manifest_and_exact_layer1_registration(assets, tmp_path):
    manifest = NemoSandManifest.load(str(assets.path))
    config = manifest.prepare_config(config_for(tmp_path))

    assert config.stc.has_tensor(WEIGHT_KEY)
    assert config.stc.has_tensor(SCALE_KEY)
    assert not config.stc.has_tensor("layers.14.engram.embed.weight")
    assert not config.stc.has_tensor("layers.14.engram.embed.scale")
    assert not config.stc.has_tensor("model.embed_tokens.weight")
    assert config.stc.has_tensor("recipient.weight")

    listed = config.stc.list_tensors("layers")
    assert set(listed.keys()) == {WEIGHT_KEY, SCALE_KEY}
    assert listed[WEIGHT_KEY]["shape"] == [24, 256]
    assert listed[WEIGHT_KEY]["dtype"] == "torch.float8_e4m3fn"
    assert listed[SCALE_KEY]["shape"] == [24, 8]
    assert listed[SCALE_KEY]["dtype"] == "torch.uint8"

    for key in (WEIGHT_KEY, SCALE_KEY):
        h = config.stc.get_tensor_handle(key)
        assert isinstance(h, DiskTensorHandle)
        assert h.dtype in (torch.float8_e4m3fn, torch.uint8)
    assert config.nemosand_identity is not None
    ident = manifest.identity()
    assert ident["source_revision"] == REVISION
    assert ident["adapter"]["alpha"] == 0.8
    assert ident["pad_mapped"] == 2
    assert manifest.identity() == ident
    assert manifest.token_map.shape == (TOKEN_MAP_SIZE,)


def test_donor_registration_preserves_existing_overrides(assets, tmp_path):
    config = config_for(tmp_path)
    config.stc = VariantSafetensorsCollection(config.stc)
    override = make_stc({"recipient.weight": torch.ones((4, 4), dtype = torch.half)}, tmp_path / "override")
    config.stc.add_stc(["recipient.weight"], override)
    prepared = NemoSandManifest.load(str(assets.path)).prepare_config(config)
    assert not config.stc.has_tensor(WEIGHT_KEY)
    assert prepared.stc.has_tensor(WEIGHT_KEY)
    assert prepared.stc.find_stc("recipient.weight") is override


def test_manifest_missing_file_fields(assets, tmp_path):
    for field in ("donor_shard", "donor_tokenizer", "token_map"):
        m = json.loads(json.dumps(assets.manifest))
        m[field] = "missing.bin"
        with pytest.raises(ValueError, match = field):
            NemoSandManifest.load(write_manifest(assets, m))
    for field in ("kv_f16", "gate_f32"):
        m = json.loads(json.dumps(assets.manifest))
        m["adapter"][field] = "missing.bin"
        with pytest.raises(ValueError, match = field):
            NemoSandManifest.load(write_manifest(assets, m))


def test_manifest_malformed_json_and_structure(assets):
    assets.path.write_text("{not json")
    with pytest.raises(ValueError, match = "manifest"):
        NemoSandManifest.load(str(assets.path))
    m = json.loads(json.dumps(assets.manifest))
    del m["source_revision"]
    with pytest.raises(ValueError, match = "source_revision"):
        NemoSandManifest.load(write_manifest(assets, m))
    m = json.loads(json.dumps(assets.manifest))
    m["version"] = 2
    with pytest.raises(ValueError, match = "version"):
        NemoSandManifest.load(write_manifest(assets, m))
    m = json.loads(json.dumps(assets.manifest))
    m["adapter"]["stream_mask"] = [0, 1]
    with pytest.raises(ValueError, match = "stream_mask"):
        NemoSandManifest.load(write_manifest(assets, m))


def test_manifest_wrong_revision_and_layer_constraints(assets):
    m = json.loads(json.dumps(assets.manifest))
    m["source_revision"] = "0" * 40
    with pytest.raises(ValueError, match = "source_revision"):
        NemoSandManifest.load(write_manifest(assets, m))
    m = json.loads(json.dumps(assets.manifest))
    m["head_vocab_sizes"] = [1] * 23
    with pytest.raises(ValueError, match = "head_vocab_sizes"):
        NemoSandManifest.load(write_manifest(assets, m))
    m = json.loads(json.dumps(assets.manifest))
    m["layer_multipliers"] = [1, 2, 3]
    with pytest.raises(ValueError, match = "layer_multipliers"):
        NemoSandManifest.load(write_manifest(assets, m))
    m = json.loads(json.dumps(assets.manifest))
    m["ngram_size"] = 5
    with pytest.raises(ValueError, match = "ngram_size"):
        NemoSandManifest.load(write_manifest(assets, m))


def test_manifest_donor_tensor_names(assets):
    shard = assets.dir / "missing.safetensors"
    rows = 24
    write_safetensors(shard, [
        ("layers.14.engram.embed.weight", "F8_E4M3", [rows, 256], rows * 256),
        ("layers.14.engram.embed.scale", "F8_E8M0", [rows, 8], rows * 8),
    ])
    m = json.loads(json.dumps(assets.manifest))
    m["donor_shard"] = shard.name
    with pytest.raises(ValueError, match = "layers.1.engram.embed.weight"):
        NemoSandManifest.load(write_manifest(assets, m))


def test_manifest_donor_shapes_dtypes_and_missing_scale(assets):
    cases = [
        ("weight_second_dim", [(WEIGHT_KEY, "F8_E4M3", [24, 128], 24 * 128), (SCALE_KEY, "F8_E8M0", [24, 8], 24 * 8)], "weight"),
        ("scale_second_dim", [(WEIGHT_KEY, "F8_E4M3", [24, 256], 24 * 256), (SCALE_KEY, "F8_E8M0", [24, 4], 24 * 4)], "scale"),
        ("rows_mismatch", [(WEIGHT_KEY, "F8_E4M3", [24, 256], 24 * 256), (SCALE_KEY, "F8_E8M0", [23, 8], 23 * 8)], "scale"),
        ("too_few_rows", [(WEIGHT_KEY, "F8_E4M3", [16, 256], 16 * 256), (SCALE_KEY, "F8_E8M0", [16, 8], 16 * 8)], "rows"),
        ("weight_dtype", [(WEIGHT_KEY, "BF16", [24, 256], 24 * 256 * 2), (SCALE_KEY, "F8_E8M0", [24, 8], 24 * 8)], "F8_E4M3"),
        ("scale_dtype", [(WEIGHT_KEY, "F8_E4M3", [24, 256], 24 * 256), (SCALE_KEY, "F16", [24, 8], 24 * 8 * 2)], "F8_E8M0"),
        ("missing_scale", [(WEIGHT_KEY, "F8_E4M3", [24, 256], 24 * 256)], "layers.1.engram.embed.scale"),
    ]
    for name, entries, match in cases:
        shard = assets.dir / f"{name}.safetensors"
        write_safetensors(shard, entries)
        m = json.loads(json.dumps(assets.manifest))
        m["donor_shard"] = shard.name
        with pytest.raises(ValueError, match = match):
            NemoSandManifest.load(write_manifest(assets, m))


def test_manifest_adapter_sizes_and_token_map(assets):
    small_kv = assets.dir / "small_kv.bin"
    small_kv.write_bytes(b"\0" * 16)
    m = json.loads(json.dumps(assets.manifest))
    m["adapter"]["kv_f16"] = small_kv.name
    with pytest.raises(ValueError, match = "kv_f16"):
        NemoSandManifest.load(write_manifest(assets, m))

    small_gate = assets.dir / "small_gate.bin"
    small_gate.write_bytes(b"\0" * 16)
    m = json.loads(json.dumps(assets.manifest))
    m["adapter"]["gate_f32"] = small_gate.name
    with pytest.raises(ValueError, match = "gate_f32"):
        NemoSandManifest.load(write_manifest(assets, m))

    truncated = assets.dir / "truncated_map.bin"
    np.arange(10, dtype = np.int64).tofile(truncated)
    m = json.loads(json.dumps(assets.manifest))
    m["token_map"] = truncated.name
    with pytest.raises(ValueError, match = "token_map"):
        NemoSandManifest.load(write_manifest(assets, m))

    bad_pad = assets.dir / "bad_pad_map.bin"
    arr = np.arange(TOKEN_MAP_SIZE, dtype = np.int64) % 24
    arr[2] = 7
    arr.tofile(bad_pad)
    m = json.loads(json.dumps(assets.manifest))
    m["token_map"] = bad_pad.name
    with pytest.raises(ValueError, match = "pad"):
        NemoSandManifest.load(write_manifest(assets, m))


def test_prepare_config_fails_closed_on_locked_ram(assets, tmp_path):
    manifest = NemoSandManifest.load(str(assets.path))
    config = config_for(tmp_path)
    config.infer_params.ngram_lock = True
    with pytest.raises(ValueError, match = "stream"):
        manifest.prepare_config(config)
    assert isinstance(config.stc, SafetensorsCollection)
    assert not config.stc.has_tensor(WEIGHT_KEY)


@pytest.mark.parametrize("rows", [24, 65536])
def test_manifest_identity_tracks_donor_weights_and_scales(assets, rows):
    write_safetensors(assets.shard, [
        (WEIGHT_KEY, "F8_E4M3", [rows, 256], rows * 256),
        (SCALE_KEY, "F8_E8M0", [rows, 8], rows * 8),
    ])
    header = read_header(str(assets.shard), None)
    identity = NemoSandManifest.load(str(assets.path)).identity()
    for key in (WEIGHT_KEY, SCALE_KEY):
        start, end = header[key]["data_offsets"]
        with open(assets.shard, "r+b") as f:
            f.seek(header["_header_offset"] + (start + end) // 2)
            f.write(b"\x01")
        changed = NemoSandManifest.load(str(assets.path)).identity()
        assert changed != identity, key
        identity = changed


def test_manifest_identity_tracks_manifest_and_adapter_changes(assets):
    original = NemoSandManifest.load(str(assets.path))
    ident = original.identity()
    assert NemoSandManifest.load(str(assets.path)).identity() == ident

    changed = json.loads(json.dumps(assets.manifest))
    changed["adapter"]["alpha"] = 0.9
    assets.path.write_text(json.dumps(changed))
    assert NemoSandManifest.load(str(assets.path)).identity() != ident

    assets.path.write_text(json.dumps(assets.manifest))
    with open(assets.kv, "r+b") as f:
        f.seek(KV_BYTES - 1)
        f.write(b"\x01")
    assert NemoSandManifest.load(str(assets.path)).identity() != ident
