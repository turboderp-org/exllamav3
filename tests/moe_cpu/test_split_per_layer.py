"""Per-layer non-uniform CPU MoE split allocation (EXL3_MOE_CPU_SPLIT_AUTO / EXL3_MOE_CPU_SPLIT_MAP)."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

try:
    import pytest
    pytestmark = pytest.mark.nogpu
except ImportError:
    pytest = None

from exllamav3.modules.block_sparse_mlp_cpu import _resolve_layer_split_k


def _make_stats():
    # L0: nearly uniform (high entropy); L1: moderately skewed; L2: heavily Zipf-skewed
    e = 32
    return {
        "model.layers.0.mlp": [100] * e,
        "model.layers.1.mlp": [int(1000 / (i + 1)) for i in range(e)],
        "model.layers.2.mlp": [5000 if i < 6 else 1 for i in range(e)],
    }


def _run_with_env(env_overrides, fn):
    saved = {k: os.environ.get(k) for k in env_overrides}
    try:
        for k, v in env_overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return fn()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_default_passthrough():
    ip, cfg = SimpleNamespace(), SimpleNamespace()
    def _check():
        assert _resolve_layer_split_k(ip, cfg, "text", "model.layers.0.mlp", 10, 32, 4) == 10
        assert _resolve_layer_split_k(ip, cfg, "draft", "model.layers.0.mlp", 10, 32, 4) == 10
    _run_with_env({"EXL3_MOE_CPU_SPLIT_AUTO": None, "EXL3_MOE_CPU_SPLIT_MAP": None}, _check)


def test_freq_budget_and_skew():
    stats = _make_stats()
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "stats.json"
        sp.write_text(json.dumps(stats))
        ip, cfg = SimpleNamespace(), SimpleNamespace()
        def _check():
            ks = {k: _resolve_layer_split_k(ip, cfg, "text", k, 10, 32, 4) for k in stats}
            assert sum(ks.values()) == 30
            # High-entropy L0 gets fewer CPU experts than heavily skewed L2
            assert ks["model.layers.0.mlp"] < ks["model.layers.1.mlp"] < ks["model.layers.2.mlp"]
            # Aggregate miss rate strictly beats uniform split=10
            def miss(alloc):
                return sum(sum(sorted(stats[k])[:alloc[k]]) / sum(stats[k]) for k in stats)
            assert miss(ks) < miss({k: 10 for k in stats})
            # Draft component remains unaffected
            assert _resolve_layer_split_k(ip, cfg, "draft", "model.layers.0.mlp", 10, 32, 4) == 10
        _run_with_env(
            {"EXL3_MOE_CPU_SPLIT_AUTO": "freq", "EXL3_MOE_CPU_SPLIT_STATS": str(sp), "EXL3_MOE_CPU_SPLIT_MAP": None},
            _check,
        )


def test_equal_waterfilling_and_bounds():
    stats = _make_stats()
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "stats_wrapped.json"
        # Also verify {"layers": ...} cache wrapper compatibility
        sp.write_text(json.dumps({"model_dir": "/tmp/m", "layers": stats}))
        ip, cfg = SimpleNamespace(), SimpleNamespace()
        def _check():
            ks = {k: _resolve_layer_split_k(ip, cfg, "text", k, 10, 32, 4) for k in stats}
            assert sum(ks.values()) == 30
            assert all(2 <= v <= 18 for v in ks.values())
            assert ks["model.layers.0.mlp"] < ks["model.layers.2.mlp"]
        _run_with_env(
            {
                "EXL3_MOE_CPU_SPLIT_AUTO": "equal:8",
                "EXL3_MOE_CPU_SPLIT_STATS": str(sp),
                "EXL3_MOE_CPU_SPLIT_MIN": "2",
                "EXL3_MOE_CPU_SPLIT_MAX": "18",
                "EXL3_MOE_CPU_SPLIT_MAP": None,
            },
            _check,
        )


def test_explicit_map_override():
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "map.json"
        mp.write_text(json.dumps({"model.layers.0.mlp": 3, "model.layers.2.mlp": 99}))
        ip, cfg = SimpleNamespace(), SimpleNamespace()
        def _check():
            assert _resolve_layer_split_k(ip, cfg, "text", "model.layers.0.mlp", 10, 32, 4) == 3
            assert _resolve_layer_split_k(ip, cfg, "text", "model.layers.1.mlp", 10, 32, 4) == 10
            assert _resolve_layer_split_k(ip, cfg, "text", "model.layers.2.mlp", 10, 32, 4) == 31  # clamped
        _run_with_env({"EXL3_MOE_CPU_SPLIT_MAP": str(mp), "EXL3_MOE_CPU_SPLIT_AUTO": None}, _check)


if __name__ == "__main__":
    for fn in (test_default_passthrough, test_freq_budget_and_skew, test_equal_waterfilling_and_bounds, test_explicit_map_override):
        fn()
        print("PASS:", fn.__name__)
