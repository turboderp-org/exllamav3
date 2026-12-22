import json

import numpy as np
import pytest
import torch

from exllamav3.loader.nemosand import NemoSandAdapter
from testlib.nemosand import GATE, KV, SCALE_KEY, SHARD, WEIGHT_KEY, make_adapter, write_shard

pytestmark = pytest.mark.nogpu
META = "ds41_engram_meta.json"
MAP = "ds41_token_map.bin"


@pytest.fixture
def directory(tmp_path):
    return make_adapter(tmp_path)


def test_only_layer_1_is_streamed(directory):
    adapter = NemoSandAdapter.load(directory, 256)
    assert adapter.head_vocab_sizes == [5] * 23 + [13]
    assert adapter.layer_multipliers == [76632096046245, 4839876093313, 35959672319349, 73987337458391]
    assert set(adapter.stc.list_tensors("layers")) == {WEIGHT_KEY, SCALE_KEY}
    assert adapter.stc.get_tensor_handle(WEIGHT_KEY).dtype == torch.float8_e4m3fn
    assert adapter.stc.get_tensor_handle(SCALE_KEY).dtype == torch.uint8


def test_release_without_config_shares_explicit_cache_identity(directory):
    explicit = NemoSandAdapter.load(directory, 256)
    (directory / "config.json").unlink()
    released = NemoSandAdapter.load(directory, 256)
    assert released.identity == explicit.identity
    assert (released.alpha, released.tau, released.stream_mask) == (0.8, 0.05, [0, 0, 1])


@pytest.mark.parametrize("name", [META, SHARD, "tokenizer.json", MAP, KV, GATE])
def test_missing_asset(directory, name):
    (directory / name).unlink()
    with pytest.raises(ValueError, match = name):
        NemoSandAdapter.load(directory, 256)


@pytest.mark.parametrize("name", ["config.json", META])
@pytest.mark.parametrize("contents", ["{", "[]"])
def test_bad_json(directory, name, contents):
    (directory / name).write_text(contents)
    with pytest.raises(ValueError, match = name):
        NemoSandAdapter.load(directory, 256)


@pytest.mark.parametrize("name, field, value", [
    ("config.json", "source_revision", "0" * 40), ("config.json", "source_revision", None),
    ("config.json", "alpha", -1), ("config.json", "tau", float("nan")), ("config.json", "tau", -0.1),
    ("config.json", "stream_mask", [0, 1]), ("config.json", "stream_mask", [0, 0, True]),
    (META, "ple_layers", [14, 1]), (META, "ngram_size", 5), (META, "heads_per_ngram", 4),
    (META, "head_vocab_sizes", [1] * 23), (META, "head_vocab_sizes", [0] * 48),
    (META, "layer_multipliers_u64", [1, 2, 3]), (META, "layer_multipliers_u64", [1 << 63] * 8),
])
def test_invalid_settings(directory, name, field, value):
    path = directory / name
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match = field):
        NemoSandAdapter.load(directory, 256)


@pytest.mark.parametrize("name", [KV, GATE, MAP])
def test_truncated_asset(directory, name):
    (directory / name).write_bytes(bytes(16))
    with pytest.raises(ValueError, match = name):
        NemoSandAdapter.load(directory, 256)


@pytest.mark.parametrize("index, value", [(2, 3), (10, -2)])
def test_invalid_token_map(directory, index, value):
    values = np.fromfile(directory / MAP, dtype = np.int64)
    values[index] = value
    values.tofile(directory / MAP)
    with pytest.raises(ValueError, match = MAP):
        NemoSandAdapter.load(directory, 256)


@pytest.mark.parametrize("weight, scale, match", [
    (None, ("F8_E8M0", [128, 8]), WEIGHT_KEY), (("F8_E4M3", [128, 256]), None, SCALE_KEY),
    (("F8_E4M3", [128, 128]), ("F8_E8M0", [128, 8]), WEIGHT_KEY),
    (("F8_E4M3", [128, 256]), ("F8_E8M0", [128, 4]), SCALE_KEY),
    (("F8_E4M3", [128, 256]), ("F8_E8M0", [127, 8]), SCALE_KEY),
    (("F8_E4M3", [127, 256]), ("F8_E8M0", [127, 8]), "rows"),
    (("BF16", [128, 256]), ("F8_E8M0", [128, 8]), "F8_E4M3"),
    (("F8_E4M3", [128, 256]), ("F16", [128, 8]), "F8_E8M0"),
])
def test_invalid_donor(directory, weight, scale, match):
    entries = [(key, *spec) for key, spec in ((WEIGHT_KEY, weight), (SCALE_KEY, scale)) if spec]
    write_shard(directory / SHARD, entries)
    with pytest.raises(ValueError, match = match):
        NemoSandAdapter.load(directory, 256)


@pytest.mark.parametrize("rows", [128, 65536])
def test_identity_tracks_both_donor_tensors(directory, rows):
    path = directory / SHARD
    offset = write_shard(path, [(WEIGHT_KEY, "F8_E4M3", [rows, 256]), (SCALE_KEY, "F8_E8M0", [rows, 8])])
    identity = NemoSandAdapter.load(directory, 256).identity
    for middle in (rows * 128, rows * 256 + rows * 4):
        with path.open("r+b") as f:
            f.seek(offset + middle)
            f.write(b"\x01")
        changed = NemoSandAdapter.load(directory, 256).identity
        assert changed != identity
        identity = changed


def test_identity_tracks_adapter_contents_not_location(directory):
    original = NemoSandAdapter.load(directory, 256).identity
    directory = directory.rename(directory.with_name("moved"))
    assert NemoSandAdapter.load(directory, 256).identity == original
    path = directory / "config.json"
    config = json.loads(path.read_text())
    config["alpha"] = 0.9
    path.write_text(json.dumps(config))
    changed = NemoSandAdapter.load(directory, 256).identity
    assert changed != original
    with (directory / KV).open("r+b") as f:
        f.write(b"\x01")
    assert NemoSandAdapter.load(directory, 256).identity != changed
