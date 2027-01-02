"""
save_expert_stats / _expert_stats_path path handling and temp-file cleanup (CPU, no CUDA kernels).
"""

import json
import os
from types import SimpleNamespace

import pytest
import torch

import exllamav3.modules.block_sparse_mlp_cpu as bsm_cpu

pytestmark = pytest.mark.nogpu


def _make_infer_params(model_dir, steps = 256, hist = None):
    if hist is None:
        hist = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype = torch.float32)
    mod = SimpleNamespace(
        _split_step_count = steps,
        _split_hist = hist,
        tid2eid_key = None,
        num_experts = hist.numel(),
        _split_perm = None,
        key = "model.layers.0.mlp",
        config = SimpleNamespace(directory = str(model_dir)),
    )
    return SimpleNamespace(moe_cpu_swap_modules = [mod])


def test_empty_expert_stats_dir_falls_back_to_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(bsm_cpu, "EXPERT_STATS_DIR", "")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    ip = _make_infer_params(tmp_path / "model")

    bsm_cpu.save_expert_stats(ip)

    path = bsm_cpu._expert_stats_path(ip.moe_cpu_swap_modules[0].config, 4)
    assert os.path.isfile(path)
    assert os.path.dirname(path) == os.path.join(str(tmp_path / "xdg_cache"), "exllamav3", "expert_stats")
    loaded = bsm_cpu._expert_stats_load(ip.moe_cpu_swap_modules[0].config, 4)
    assert loaded == {"model.layers.0.mlp": [10.0, 20.0, 30.0, 40.0]}


def test_bare_filename_path_without_dirname(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bsm_cpu, "_expert_stats_path", lambda config, num_experts: "bare_stats.json")
    ip = _make_infer_params(tmp_path / "model")

    bsm_cpu.save_expert_stats(ip)

    target = tmp_path / "bare_stats.json"
    assert target.is_file()
    data = json.loads(target.read_text(encoding = "utf-8"))
    assert data["layers"] == {"model.layers.0.mlp": [10.0, 20.0, 30.0, 40.0]}
    assert list(tmp_path.glob("*.tmp")) == []


def test_json_dump_error_cleans_up_temp_file(monkeypatch, tmp_path):
    out_dir = tmp_path / "nested" / "stats"
    monkeypatch.setattr(bsm_cpu, "EXPERT_STATS_DIR", str(out_dir))
    ip = _make_infer_params(tmp_path / "model")

    def _boom(*args, **kwargs):
        raise TypeError("not JSON serializable")

    monkeypatch.setattr(json, "dump", _boom)

    with pytest.raises(TypeError, match = "not JSON serializable"):
        bsm_cpu.save_expert_stats(ip)

    assert list(out_dir.glob("*.tmp")) == []
    assert list(out_dir.glob("*.json")) == []


def test_json_dump_oserror_cleans_up_temp_file(monkeypatch, tmp_path):
    out_dir = tmp_path / "stats"
    monkeypatch.setattr(bsm_cpu, "EXPERT_STATS_DIR", str(out_dir))
    ip = _make_infer_params(tmp_path / "model")

    def _boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(json, "dump", _boom)

    bsm_cpu.save_expert_stats(ip)

    assert list(out_dir.glob("*.tmp")) == []
    assert list(out_dir.glob("*.json")) == []


def test_os_replace_error_cleans_up_temp_file(monkeypatch, tmp_path):
    out_dir = tmp_path / "stats"
    monkeypatch.setattr(bsm_cpu, "EXPERT_STATS_DIR", str(out_dir))
    ip = _make_infer_params(tmp_path / "model")

    def _boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", _boom)

    bsm_cpu.save_expert_stats(ip)

    assert list(out_dir.glob("*.tmp")) == []
    assert list(out_dir.glob("*.json")) == []
