"""
CPU-only unit tests for the single-device CPU+disk spill in util/yaqa_hessians.py (--offload_folder).

No model is loaded: from_pretrained is mocked, the GPU memory query is mocked, and the tests assert the kwargs
handed to transformers (fill order GPU -> cpu -> disk, budgets, spill folder) plus that the default single-device
and multi-device paths are unchanged.
"""

import types

import pytest
import torch
import unittest.mock as mock

import util.yaqa_hessians as yh

pytestmark = [pytest.mark.nogpu]


def args(**kw):
    base = dict(
        model_dir = "/model",
        offload_folder = None,
        vram_budget = None,
        cpu_budget = None,
        reserve_vram = None,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def fake_model():
    m = types.SimpleNamespace()
    m.hf_device_map = {"": "cuda:0", "model": "cuda:0", "lm_head": "cuda:0"}
    m.eval = lambda: None
    m.parameters = lambda: []
    return m


def test_offload_kwargs_order_and_flags():
    kw = yh.offload_kwargs(0, 6 * 1024**3, 11 * 1024**3, "/spill")
    assert kw["device_map"] == "sequential"
    assert kw["offload_folder"] == "/spill"
    assert kw["low_cpu_mem_usage"] is True
    mm = kw["max_memory"]
    assert set(mm) == {0, "cpu", "disk"}
    assert mm[0] == 6 * 1024**3 and mm["cpu"] == 11 * 1024**3
    assert mm["disk"] >= 2**40  # placeholder only; accelerate treats disk as unlimited


def test_offload_kwargs_other_device_index():
    kw = yh.offload_kwargs(2, 1, 2, "/spill")
    assert set(kw["max_memory"]) == {2, "cpu", "disk"}


def test_default_cpu_budget(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal: 16000000 kB\nMemAvailable: 15000000 kB\n")
    gb = yh.default_cpu_budget_gb(str(p))
    assert gb == pytest.approx(15000000 * 1024 / 1024**3 - 1.5)
    assert yh.default_cpu_budget_gb("/nonexistent/xyz") == 0.0
    # the margin can eat everything; the budget clamps to zero, not negative
    p.write_text("MemAvailable: 1000000 kB\n")
    assert yh.default_cpu_budget_gb(str(p), margin_gb = 2.0) == 0.0
    # the agreed free-RAM floor is 1.5 GB, not the old 3.5
    p.write_text("MemAvailable: 5000000 kB\n")
    assert yh.default_cpu_budget_gb(str(p)) == pytest.approx(5000000 * 1024 / 1024**3 - 1.5)


def test_offload_requires_single_device():
    with pytest.raises(ValueError, match = "single device"):
        yh.load_model(args(offload_folder = "/spill"), [0, 1])


def test_default_single_device_path_unchanged():
    m = fake_model()
    with mock.patch("transformers.AutoModelForCausalLM.from_pretrained", return_value = m) as fp:
        yh.load_model(args(), [0])
    kw = fp.call_args.kwargs
    assert kw["device_map"] == {"": 0}
    assert kw["dtype"] is torch.bfloat16
    assert "max_memory" not in kw
    assert "offload_folder" not in kw
    assert "low_cpu_mem_usage" not in kw


def test_multi_device_path_unchanged():
    m = fake_model()
    with mock.patch("transformers.AutoModelForCausalLM.from_pretrained", return_value = m) as fp, \
         mock.patch("torch.cuda.mem_get_info", return_value = (16 * 1024**3, 16 * 1024**3)):
        yh.load_model(args(reserve_vram = [8.0, 8.0]), [0, 1])
    kw = fp.call_args.kwargs
    assert kw["device_map"] == "sequential"
    assert kw["max_memory"] == {0: int(8 * 1024**3), 1: int(8 * 1024**3)}
    assert "offload_folder" not in kw


def test_offload_path_default_budgets():
    m = fake_model()
    with mock.patch("transformers.AutoModelForCausalLM.from_pretrained", return_value = m) as fp, \
         mock.patch("torch.cuda.mem_get_info", return_value = (16 * 1024**3, 16 * 1024**3)), \
         mock.patch.object(yh, "default_cpu_budget_gb", return_value = 11.0):
        yh.load_model(args(offload_folder = "/spill"), [0])
    kw = fp.call_args.kwargs
    assert kw["device_map"] == "sequential"
    assert kw["offload_folder"] == "/spill"
    assert kw["low_cpu_mem_usage"] is True
    assert kw["max_memory"][0] == int(6 * 1024**3)  # 16 GB free - 10 GB reserve
    assert kw["max_memory"]["cpu"] == int(11 * 1024**3)
    assert kw["max_memory"]["disk"] >= 2**40


def test_offload_path_explicit_budgets_and_vram_clamp():
    m = fake_model()
    with mock.patch("transformers.AutoModelForCausalLM.from_pretrained", return_value = m) as fp, \
         mock.patch("torch.cuda.mem_get_info", return_value = (10 * 1024**3, 10 * 1024**3)), \
         mock.patch.object(yh, "default_cpu_budget_gb", return_value = 5.0):
        # asking for 20 GB on a 10 GB GPU clamps to what is free
        yh.load_model(args(offload_folder = "/spill", vram_budget = 20.0, cpu_budget = 5.0), [0])
    kw = fp.call_args.kwargs
    assert kw["max_memory"][0] == 10 * 1024**3
    assert kw["max_memory"]["cpu"] == int(5 * 1024**3)


def test_offload_placement_summary():
    m = fake_model()
    m.hf_device_map = {
        "": "cuda:0", "embed": "cuda:0", "lm_head": "cuda:0",
        "model.layers.0": "cuda:0", "model.layers.1": "cpu", "model.layers.2": "disk",
    }
    capsys = pytest.MonkeyPatch()
    out = []
    capsys.setattr(yh, "print", lambda *a: out.append(" ".join(map(str, a))), raising = False)
    try:
        with mock.patch("transformers.AutoModelForCausalLM.from_pretrained", return_value = m) as fp, \
             mock.patch("torch.cuda.mem_get_info", return_value = (16 * 1024**3, 16 * 1024**3)), \
             mock.patch.object(yh, "default_cpu_budget_gb", return_value = 11.0):
            yh.load_model(args(offload_folder = "/spill"), [0])
    finally:
        capsys.undo()
    summary = [l for l in out if l.startswith(" -- Offload placement:")]
    assert summary == [" -- Offload placement: cpu: 1 modules, cuda:0: 4 modules, disk: 1 modules"]
    assert not any(l.startswith(" !!") for l in out)  # offloading is intentional, no warning