"""
layer_map (RYS relayering) indices are checked against the model's layer count when the model is built: an index
past the last layer or a negative one is rejected with a ValueError naming it, instead of failing with a bare
IndexError or, for a negative index, replaying a layer that the cache allocates no instance for.

Synthetic config.json (small dimensions, no weights) read through Config.from_directory.
"""

import json
import re

import pytest

from exllamav3 import Config, Model

pytestmark = pytest.mark.nogpu

LLAMA = {
    "architectures": ["LlamaForCausalLM"],
    "hidden_act": "silu",
    "hidden_size": 256,
    "intermediate_size": 512,
    "max_position_embeddings": 4096,
    "num_attention_heads": 4,
    "num_hidden_layers": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "tie_word_embeddings": False,
    "vocab_size": 1024,
}


def build(tmp_path, layer_map):
    (tmp_path / "config.json").write_text(json.dumps(LLAMA))
    config = Config.from_directory(str(tmp_path), layer_map = layer_map)
    return config, Model.from_config(config)


@pytest.mark.parametrize("layer_map", ["0..3,2..3", [0, 1, 2, 3, 2, 3]])
def test_valid_layer_map(tmp_path, layer_map):
    config, model = build(tmp_path, layer_map)
    assert config.layer_map == [0, 1, 2, 3, 2, 3]
    assert model.get_layer_instances(3) == [(3, 0), (3, 1)]


@pytest.mark.parametrize("layer_map, bad", [
    ("0..5", [4, 5]),
    ("0..3,-1", [-1]),
    ([0, 1, 2, 3, 7], [7]),
])
def test_out_of_range_layer_map_rejected(tmp_path, layer_map, bad):
    with pytest.raises(ValueError, match = re.escape(f"layer_map refers to layers {bad}, model has layers 0..3")):
        build(tmp_path, layer_map)
