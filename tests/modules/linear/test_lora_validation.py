"""
CPU validation tests for PEFT LoRA loading in exllamav3.model.lora:
- Issue #893 repro cases: undersized widths, oversized widths, and sliced TP targets
- Atomic loading: validation failures leave all target modules and runtime_lora_epoch unchanged
- Quantization padding: exact unpadded widths zero-pad to padded dims; already-padded widths pass
- Rank, dimensionality, dtype, pairing, duplicate-key, and adapter_config 'r' validation
- Target identity resolution without arbitrary suffix stripping, plus verbatim skipped_keys
"""

import json

import pytest
import torch
from safetensors.torch import save_file

from exllamav3.model.lora import LoRA
from exllamav3.modules import Linear
from exllamav3.modules.linear import runtime_lora_epoch

pytestmark = pytest.mark.nogpu


class _DummyModel:
    def __init__(self, mods):
        self._mods = mods
        self.modules_dict = None

    def __iter__(self):
        return iter(self._mods)


def _cpu_linear(key: str, in_f: int, out_f: int, **kwargs) -> Linear:
    m = Linear(None, key, in_f, out_f, **kwargs)
    m.device = torch.device("cpu")
    return m


def _write_adapter(
    tmp_path,
    name: str,
    tensors: dict[str, torch.Tensor],
    *,
    r: object = 8,
    alpha: float = 16.0,
) -> str:
    adir = tmp_path / name
    adir.mkdir(parents = True, exist_ok = True)
    save_file(tensors, str(adir / "adapter_model.safetensors"))
    with open(adir / "adapter_config.json", "w", encoding = "utf8") as f:
        json.dump(
            {
                "peft_type": "LORA",
                "r": r,
                "lora_alpha": alpha,
                "fan_in_fan_out": False,
            },
            f,
        )
    return str(adir)


def _assert_untouched(mods, e0: int) -> None:
    assert runtime_lora_epoch() == e0
    for m in mods:
        if isinstance(m, Linear):
            assert not m.lora_a_tensors
            assert not m.lora_b_tensors


@pytest.mark.parametrize("bad_half,a_shape,b_shape,msg", [
    ("undersized_A", (8, 256), (512, 8), "input width 256, expected 512"),
    ("undersized_B", (8, 512), (256, 8), "output width 256, expected 512"),
    ("oversized_B", (8, 512), (1024, 8), "output width 1024, expected 512"),
    ("oversized_A", (8, 1024), (512, 8), "input width 1024, expected 512"),
])
def test_rejects_mismatched_target_width(tmp_path, bad_half, a_shape, b_shape, msg):
    key = "model.layers.0.self_attn.q_proj"
    m = _cpu_linear(key, 512, 512)
    adir = _write_adapter(tmp_path, f"width_{bad_half}", {
        f"base_model.model.{key}.lora_A.weight": torch.randn(*a_shape, dtype = torch.float16),
        f"base_model.model.{key}.lora_B.weight": torch.randn(*b_shape, dtype = torch.float16),
    })
    e0 = runtime_lora_epoch()
    with pytest.raises(ValueError, match = msg):
        LoRA.from_directory(_DummyModel([m]), adir)
    _assert_untouched([m], e0)


def test_rejects_sliced_tp_target_and_truncates_sample_keys(tmp_path):
    mods = []
    tensors = {}
    for i in range(4):
        key = f"model.layers.{i}.mlp.up_proj"
        m = _cpu_linear(key, 512, 512, full_in_features = 512, full_out_features = 1024)
        assert m.is_sliced is True
        mods.append(m)
        tensors[f"base_model.model.{key}.lora_A.weight"] = torch.randn(8, 512, dtype = torch.float16)
        tensors[f"base_model.model.{key}.lora_B.weight"] = torch.randn(512, 8, dtype = torch.float16)
    adir = _write_adapter(tmp_path, "sliced_many", tensors)
    e0 = runtime_lora_epoch()
    with pytest.raises(ValueError, match = r"tensor-parallel sliced targets are not supported \(8 tensors: .*\.\.\.\)") as exc:
        LoRA.from_directory(_DummyModel(mods), adir)
    listed = str(exc.value).split("(8 tensors: ", 1)[1].split(", ...)", 1)[0].split(", ")
    assert len(listed) == 5
    _assert_untouched(mods, e0)


def test_failed_second_adapter_preserves_existing_adapter(tmp_path):
    key = "model.layers.0.self_attn.q_proj"
    m = _cpu_linear(key, 64, 64)
    model = _DummyModel([m])
    good_dir = _write_adapter(tmp_path, "first_good", {
        f"base_model.model.{key}.lora_A.weight": torch.randn(8, 64, dtype = torch.float32),
        f"base_model.model.{key}.lora_B.weight": torch.randn(64, 8, dtype = torch.float32),
    })
    first = LoRA.from_directory(model, good_dir)
    try:
        assert m.lora_a_tensors[first].dtype == torch.float16
        assert m.lora_b_tensors[first].dtype == torch.float16
        orig_a = m.lora_a_tensors[first]
        orig_b = m.lora_b_tensors[first]
        e0 = runtime_lora_epoch()
        bad_dir = _write_adapter(tmp_path, "second_bad", {
            f"base_model.model.{key}.lora_A.weight": torch.randn(8, 32, dtype = torch.float16),
            f"base_model.model.{key}.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
        })
        with pytest.raises(ValueError, match = "input width 32, expected 64"):
            LoRA.from_directory(model, bad_dir)
        assert runtime_lora_epoch() == e0
        assert list(m.lora_a_tensors.keys()) == [first]
        assert list(m.lora_b_tensors.keys()) == [first]
        assert m.lora_a_tensors[first] is orig_a and m.lora_b_tensors[first] is orig_b
    finally:
        first.unload()


@pytest.mark.parametrize("case", [
    "undersized", "oversized_b", "sliced", "rank_mismatch", "orphan_a", "duplicate", "bad_dtype",
])
def test_validation_is_atomic_across_targets(tmp_path, case):
    key0 = "model.layers.0.self_attn.q_proj"
    key1 = "model.layers.0.self_attn.k_proj"
    m0 = _cpu_linear(key0, 512, 512)
    if case == "sliced":
        m1 = _cpu_linear(key1, 512, 512, full_in_features = 512, full_out_features = 1024)
    else:
        m1 = _cpu_linear(key1, 512, 512)

    tensors = {
        f"base_model.model.{key0}.lora_A.weight": torch.randn(8, 512, dtype = torch.float16),
        f"base_model.model.{key0}.lora_B.weight": torch.randn(512, 8, dtype = torch.float16),
    }
    if case == "undersized":
        tensors[f"base_model.model.{key1}.lora_A.weight"] = torch.randn(8, 256, dtype = torch.float16)
        tensors[f"base_model.model.{key1}.lora_B.weight"] = torch.randn(256, 8, dtype = torch.float16)
    elif case == "oversized_b":
        tensors[f"base_model.model.{key1}.lora_A.weight"] = torch.randn(8, 512, dtype = torch.float16)
        tensors[f"base_model.model.{key1}.lora_B.weight"] = torch.randn(1024, 8, dtype = torch.float16)
    elif case == "sliced":
        tensors[f"base_model.model.{key1}.lora_A.weight"] = torch.randn(8, 512, dtype = torch.float16)
        tensors[f"base_model.model.{key1}.lora_B.weight"] = torch.randn(512, 8, dtype = torch.float16)
    elif case == "rank_mismatch":
        tensors[f"base_model.model.{key1}.lora_A.weight"] = torch.randn(4, 512, dtype = torch.float16)
        tensors[f"base_model.model.{key1}.lora_B.weight"] = torch.randn(512, 8, dtype = torch.float16)
    elif case == "orphan_a":
        tensors[f"base_model.model.{key1}.lora_A.weight"] = torch.randn(8, 512, dtype = torch.float16)
    elif case == "duplicate":
        tensors["base_model.model.language_model.layers.0.self_attn.k_proj.lora_A.weight"] = torch.randn(8, 512, dtype = torch.float16)
        tensors[f"base_model.model.{key1}.lora_A.weight"] = torch.randn(8, 512, dtype = torch.float16)
        tensors[f"base_model.model.{key1}.lora_B.weight"] = torch.randn(512, 8, dtype = torch.float16)
    elif case == "bad_dtype":
        tensors[f"base_model.model.{key1}.lora_A.weight"] = torch.randn(8, 512, dtype = torch.float64)
        tensors[f"base_model.model.{key1}.lora_B.weight"] = torch.randn(512, 8, dtype = torch.float64)

    adir = _write_adapter(tmp_path, f"atomic_{case}", tensors)
    e0 = runtime_lora_epoch()
    with pytest.raises(ValueError):
        LoRA.from_directory(_DummyModel([m0, m1]), adir)
    _assert_untouched([m0, m1], e0)


def test_quantized_padding_accepts_unpadded_and_padded_rejects_other_widths(tmp_path):
    key = "model.layers.0.self_attn.q_proj"
    m = _cpu_linear(key, 200, 180, pad_to = 128)
    assert (m.in_features_unpadded, m.in_features) == (200, 256)
    assert (m.out_features_unpadded, m.out_features) == (180, 256)

    torch.manual_seed(0)
    a_unp = torch.randn(8, 200, dtype = torch.float16)
    b_unp = torch.randn(180, 8, dtype = torch.float16)
    adir_unp = _write_adapter(tmp_path, "unpadded", {
        f"base_model.model.{key}.lora_A.weight": a_unp,
        f"base_model.model.{key}.lora_B.weight": b_unp,
    }, r = 8, alpha = 8.0)

    lora = LoRA.from_directory(_DummyModel([m]), adir_unp)
    try:
        a_att = m.lora_a_tensors[lora]
        b_att = m.lora_b_tensors[lora]
        assert a_att.shape == (8, 256)
        assert b_att.shape == (8, 256)
        assert torch.count_nonzero(a_att[:, 200:]) == 0
        assert torch.count_nonzero(b_att[:, 180:]) == 0

        x = torch.randn(3, 200, dtype = torch.float16)
        out = torch.zeros(3, 180, dtype = torch.float16)
        m.apply_lora(x, out)
        ref = (x.float() @ a_unp.float().T) @ b_unp.float().T
        torch.testing.assert_close(out.float(), ref, atol = 2e-2, rtol = 2e-2)
    finally:
        lora.unload()

    for label, a_w, b_w in [("padded", 256, 256), ("mixed_a_unp", 200, 256), ("mixed_b_unp", 256, 180)]:
        adir_ok = _write_adapter(tmp_path, label, {
            f"base_model.model.{key}.lora_A.weight": torch.randn(8, a_w, dtype = torch.float16),
            f"base_model.model.{key}.lora_B.weight": torch.randn(b_w, 8, dtype = torch.float16),
        })
        lora_ok = LoRA.from_directory(_DummyModel([m]), adir_ok)
        try:
            assert key in lora_ok.target_modules
            assert m.lora_a_tensors[lora_ok].shape == (8, 256)
            assert m.lora_b_tensors[lora_ok].shape == (8, 256)
        finally:
            lora_ok.unload()

    for bad_in, bad_out in [(128, 180), (240, 180), (200, 128), (200, 240), (384, 180), (200, 384)]:
        adir_bad = _write_adapter(tmp_path, f"bad_{bad_in}_{bad_out}", {
            f"base_model.model.{key}.lora_A.weight": torch.randn(8, bad_in, dtype = torch.float16),
            f"base_model.model.{key}.lora_B.weight": torch.randn(bad_out, 8, dtype = torch.float16),
        })
        e0 = runtime_lora_epoch()
        with pytest.raises(ValueError, match = r"expected .*unpadded.*padded"):
            LoRA.from_directory(_DummyModel([m]), adir_bad)
        _assert_untouched([m], e0)


def test_rejects_rank_mismatch_and_missing_half(tmp_path):
    key = "model.layers.0.self_attn.q_proj"
    m = _cpu_linear(key, 64, 64)

    adir_rank = _write_adapter(tmp_path, "rank_mismatch", {
        f"base_model.model.{key}.lora_A.weight": torch.randn(4, 64, dtype = torch.float16),
        f"base_model.model.{key}.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
    })
    e0 = runtime_lora_epoch()
    with pytest.raises(ValueError, match = "rank mismatch"):
        LoRA.from_directory(_DummyModel([m]), adir_rank)
    _assert_untouched([m], e0)

    adir_a_only = _write_adapter(tmp_path, "a_only", {
        f"base_model.model.{key}.lora_A.weight": torch.randn(8, 64, dtype = torch.float16),
    })
    with pytest.raises(ValueError, match = "missing lora_B"):
        LoRA.from_directory(_DummyModel([m]), adir_a_only)
    _assert_untouched([m], e0)

    adir_b_only = _write_adapter(tmp_path, "b_only", {
        f"base_model.model.{key}.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
    })
    with pytest.raises(ValueError, match = "missing lora_A"):
        LoRA.from_directory(_DummyModel([m]), adir_b_only)
    _assert_untouched([m], e0)


_BAD_TENSOR_CASES = [
    ("1d", torch.randn(64, dtype = torch.float16), torch.randn(64, 8, dtype = torch.float16), "2D fp16/bf16/fp32"),
    ("3d", torch.randn(1, 8, 64, dtype = torch.float16), torch.randn(64, 8, dtype = torch.float16), "2D fp16/bf16/fp32"),
    ("int32", torch.ones(8, 64, dtype = torch.int32), torch.randn(64, 8, dtype = torch.float16), "2D fp16/bf16/fp32"),
    ("float64", torch.randn(8, 64, dtype = torch.float64), torch.randn(64, 8, dtype = torch.float64), "2D fp16/bf16/fp32"),
    ("bool", torch.ones(8, 64, dtype = torch.bool), torch.randn(64, 8, dtype = torch.float16), "2D fp16/bf16/fp32"),
    ("complex64", torch.randn(8, 64, dtype = torch.complex64), torch.randn(64, 8, dtype = torch.float16), "2D fp16/bf16/fp32"),
    ("zero_rank_a", torch.empty(0, 64, dtype = torch.float16), torch.empty(64, 0, dtype = torch.float16), "positive rank"),
    ("zero_rank_b", torch.randn(8, 64, dtype = torch.float16), torch.empty(64, 0, dtype = torch.float16), "positive rank"),
]
if hasattr(torch, "float8_e4m3fn"):
    _BAD_TENSOR_CASES.append((
        "float8",
        torch.zeros(8, 64, dtype = torch.float8_e4m3fn),
        torch.randn(64, 8, dtype = torch.float16),
        "2D fp16/bf16/fp32",
    ))


@pytest.mark.parametrize("name,a_tensor,b_tensor,msg", _BAD_TENSOR_CASES)
def test_rejects_bad_tensor_ndim_dtype_and_zero_rank(tmp_path, name, a_tensor, b_tensor, msg):
    key = "model.layers.0.self_attn.q_proj"
    m = _cpu_linear(key, 64, 64)
    adir = _write_adapter(tmp_path, f"bad_{name}", {
        f"base_model.model.{key}.lora_A.weight": a_tensor,
        f"base_model.model.{key}.lora_B.weight": b_tensor,
    })
    e0 = runtime_lora_epoch()
    with pytest.raises(ValueError, match = msg):
        LoRA.from_directory(_DummyModel([m]), adir)
    _assert_untouched([m], e0)


def test_rejects_non_tensor_bin_entry(tmp_path):
    key = "model.layers.0.self_attn.q_proj"
    m = _cpu_linear(key, 64, 64)
    adir = tmp_path / "bad_bin"
    adir.mkdir()
    torch.save({
        f"base_model.model.{key}.lora_A.weight": [1, 2, 3],
        f"base_model.model.{key}.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
    }, str(adir / "adapter_model.bin"))
    with open(adir / "adapter_config.json", "w", encoding = "utf8") as f:
        json.dump({"peft_type": "LORA", "r": 8, "lora_alpha": 16.0, "fan_in_fan_out": False}, f)
    e0 = runtime_lora_epoch()
    with pytest.raises(ValueError, match = "2D fp16/bf16/fp32.*list"):
        LoRA.from_directory(_DummyModel([m]), str(adir))
    _assert_untouched([m], e0)


def test_rejects_duplicate_resolved_targets(tmp_path):
    key = "model.language_model.layers.0.self_attn.q_proj"
    m = _cpu_linear(key, 64, 64)
    adir = _write_adapter(tmp_path, "dup", {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 64, dtype = torch.float16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
        f"base_model.model.{key}.lora_A.weight": torch.randn(8, 64, dtype = torch.float16),
        f"base_model.model.{key}.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
    })
    e0 = runtime_lora_epoch()
    with pytest.raises(ValueError, match = "duplicate lora_A"):
        LoRA.from_directory(_DummyModel([m]), adir)
    _assert_untouched([m], e0)


@pytest.mark.parametrize("bad_r", [0, -4, True, 8.0, "8", None])
def test_rejects_invalid_config_r(tmp_path, bad_r):
    key = "model.layers.0.self_attn.q_proj"
    m = _cpu_linear(key, 64, 64)
    adir = _write_adapter(tmp_path, f"bad_r_{bad_r}", {
        f"base_model.model.{key}.lora_A.weight": torch.randn(8, 64, dtype = torch.float16),
        f"base_model.model.{key}.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
    }, r = bad_r)
    e0 = runtime_lora_epoch()
    with pytest.raises(ValueError, match = "positive integer"):
        LoRA.from_directory(_DummyModel([m]), adir)
    _assert_untouched([m], e0)


def test_target_resolution_rejects_arbitrary_suffix_stripping_and_reports_skipped_keys(tmp_path):
    m_layer = _cpu_linear("layers.0.self_attn.q_proj", 64, 64)
    m_head = _cpu_linear("lm_head", 64, 64)
    m_bare = _cpu_linear("q_proj", 64, 64)
    bad_keys = [
        "base_model.model.vision_tower.encoder.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.vision_tower.encoder.layers.0.self_attn.q_proj.lora_B.weight",
        "base_model.model.mtp.0.lm_head.lora_A.weight",
        "base_model.model.mtp.0.lm_head.lora_B.weight",
        "base_model.model..layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model..layers.0.self_attn.q_proj.lora_B.weight",
        "base_model.model.base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.base_model.model.layers.0.self_attn.q_proj.lora_B.weight",
        ".lora_A.weight",
    ]
    tensors = {
        k: torch.randn(8, 64, dtype = torch.float16) if "lora_A" in k else torch.randn(64, 8, dtype = torch.float16)
        for k in bad_keys
    }
    adir = _write_adapter(tmp_path, "suffix_strict", tensors)
    lora = LoRA.from_directory(_DummyModel([m_layer, m_head, m_bare]), adir)
    try:
        assert not lora.target_modules
        assert len(lora.skipped_keys) == len(bad_keys)
        assert set(lora.skipped_keys) == set(bad_keys)
        assert not m_layer.lora_a_tensors and not m_head.lora_a_tensors and not m_bare.lora_a_tensors
    finally:
        lora.unload()

    bare_keys = [
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
    ]
    adir_bare = _write_adapter(tmp_path, "bare_q_proj", {
        bare_keys[0]: torch.randn(8, 64, dtype = torch.float16),
        bare_keys[1]: torch.randn(64, 8, dtype = torch.float16),
    })
    lora_bare = LoRA.from_directory(_DummyModel([m_bare]), adir_bare)
    try:
        assert not lora_bare.target_modules
        assert lora_bare.skipped_keys == bare_keys
        assert not m_bare.lora_a_tensors
    finally:
        lora_bare.unload()


def test_ambiguous_suffix_skipped_and_reverse_or_single_prefix_matches(tmp_path):
    m1 = _cpu_linear("model.layers.0.self_attn.q_proj", 64, 64)
    m2 = _cpu_linear("model.language_model.layers.0.self_attn.q_proj", 64, 64)
    amb_keys = [
        "base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight",
    ]
    adir_amb = _write_adapter(tmp_path, "ambiguous", {
        k: torch.randn(8, 64, dtype = torch.float16) if "lora_A" in k else torch.randn(64, 8, dtype = torch.float16)
        for k in amb_keys
    })
    lora_amb = LoRA.from_directory(_DummyModel([m1, m2]), adir_amb)
    try:
        assert not lora_amb.target_modules
        assert lora_amb.skipped_keys == amb_keys
    finally:
        lora_amb.unload()

    # Reverse bridging (VL adapter -> model.layers.*), single base_model. prefix (base_model.lm_head),
    # and base_model. + model.visual.* fallback (non-layer key starting with "model.")
    m_k = _cpu_linear("model.layers.0.self_attn.k_proj", 64, 64)
    m_head = _cpu_linear("lm_head", 64, 64)
    m_vis = _cpu_linear("model.visual.blocks.0.attn.q_proj", 64, 64)
    adir_ok = _write_adapter(tmp_path, "reverse_and_single", {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 64, dtype = torch.float16),
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
        "base_model.model.layers.0.self_attn.k_proj.lora_A.weight": torch.randn(8, 64, dtype = torch.float16),
        "base_model.model.layers.0.self_attn.k_proj.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
        "base_model.lm_head.lora_A.weight": torch.randn(8, 64, dtype = torch.float16),
        "base_model.lm_head.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
        "base_model.model.visual.blocks.0.attn.q_proj.lora_A.weight": torch.randn(8, 64, dtype = torch.float16),
        "base_model.model.visual.blocks.0.attn.q_proj.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
    })
    lora_ok = LoRA.from_directory(_DummyModel([m1, m_k, m_head, m_vis]), adir_ok)
    try:
        assert set(lora_ok.target_modules.keys()) == {m1.key, m_k.key, m_head.key, m_vis.key}
        assert not lora_ok.skipped_keys
    finally:
        lora_ok.unload()


@pytest.mark.parametrize("model_key", [
    "language_model.model.layers.0.self_attn.q_proj",
    "model.language_model.layers.0.self_attn.q_proj",
    "layers.0.self_attn.q_proj",
])
def test_text_backbone_bridging_and_exact_non_linear_guard(tmp_path, model_key):
    class _NonLinear:
        def __init__(self, key):
            self.key = key

    m_lin = _cpu_linear(model_key, 64, 64)
    m_non = _NonLinear("model.layers.0.self_attn.q_proj")
    extra_key = "base_model.model.unmatched.proj.lora_A.weight"
    qa_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    qb_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    adir = _write_adapter(tmp_path, f"bridge_{model_key.replace('.', '_')}", {
        qa_key: torch.randn(8, 64, dtype = torch.float16),
        qb_key: torch.randn(64, 8, dtype = torch.float16),
        extra_key: torch.randn(8, 64, dtype = torch.float16),
    })
    lora = LoRA.from_directory(_DummyModel([m_lin, m_non]), adir)
    try:
        # Exact match on stripped "model.layers.0.self_attn.q_proj" hits _NonLinear and must NOT fall through
        assert not lora.target_modules
        assert not m_lin.lora_a_tensors
        assert lora.skipped_keys == [qa_key, qb_key, extra_key]
    finally:
        lora.unload()

    adir_clean = _write_adapter(tmp_path, f"bridge_ok_{model_key.replace('.', '_')}", {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(8, 64, dtype = torch.float16),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(64, 8, dtype = torch.float16),
        extra_key: torch.randn(8, 64, dtype = torch.float16),
    })
    lora_ok = LoRA.from_directory(_DummyModel([m_lin]), adir_clean)
    try:
        assert list(lora_ok.target_modules.keys()) == [model_key]
        assert lora_ok.skipped_keys == [extra_key]
    finally:
        lora_ok.unload()
