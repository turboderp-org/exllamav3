"""
Smart CPU MoE tier dispatch and sub-1s mini-benchmark tests:
  - active_tier / active_tier_display / supported_tiers / select_tier API contracts
  - EXL3_MOE_CPU_TIER env var (auto, heuristic, explicit pins, invalid fallback) + MAX_ISA interaction
  - live-layer lock (cannot switch tier or benchmark while a layer is registered; allowed after free)
  - exl3_moe_cpu_benchmark_tiers completes sub-1s, returns valid sorted GB/s for all supported SIMD
    tiers, and activates the winning tier (plus respects select_best=False and swizzled=False)
  - MoeCpuHost parent <-> child auto-tier handshake locks both processes to the winning tier
"""

import os
import time

import pytest
import torch

from testlib.isolated import run_isolated
from testlib.moe_cpu import cpu_runtime, swizzle  # noqa: F401

pytestmark = [pytest.mark.nogpu]


def _query_startup_state():
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.model.moe_cpu_host import MoeCpuTuning
    t = MoeCpuTuning()
    return {
        "active": ext.exl3_moe_cpu_active_tier(),
        "display": ext.exl3_moe_cpu_active_tier_display(),
        "supported": ext.exl3_moe_cpu_supported_tiers(),
        "tier_mode": t.tier_mode,
        "has_avx2": ext.exl3_moe_cpu_has_avx2(),
        "has_bw": ext.exl3_moe_cpu_has_avx512_bw(),
        "has_vnni": ext.exl3_moe_cpu_has_avx512_vnni(),
        "has_vbmi": ext.exl3_moe_cpu_has_avx512_vbmi(),
    }


def _select_and_lock_check():
    from exllamav3.ext import exllamav3_ext as ext
    supported = ext.exl3_moe_cpu_supported_tiers()
    assert "scalar" in supported

    # Switch across every supported tier and verify layout + capability flags track dynamically
    for t in supported:
        ext.exl3_moe_cpu_select_tier(t)
        assert ext.exl3_moe_cpu_active_tier() == t
        if t == "scalar":
            assert ext.exl3_moe_cpu_swizzle_group(4.0) == 0
            assert ext.exl3_moe_cpu_planar_layout(4.0) == 0
            assert not ext.exl3_moe_cpu_has_avx2()
        elif t == "avx2":
            assert ext.exl3_moe_cpu_swizzle_group(4.0) == 2
            assert ext.exl3_moe_cpu_planar_layout(4.0) == 1
            assert ext.exl3_moe_cpu_has_avx2()
            assert not ext.exl3_moe_cpu_has_avx512_bw()
        else:
            assert ext.exl3_moe_cpu_swizzle_group(4.0) == 8
            assert ext.exl3_moe_cpu_planar_layout(4.0) == 0
            assert ext.exl3_moe_cpu_has_avx512_bw()

    # Unknown tier raises
    with pytest.raises(RuntimeError):
        ext.exl3_moe_cpu_select_tier("not_a_real_tier")

    # Reset to heuristic
    ext.exl3_moe_cpu_select_tier("heuristic")
    assert ext.exl3_moe_cpu_active_tier() == supported[-1]

    # Live-layer guard: registering a layer blocks tier changes and benchmarking until freed
    hid, inter = 256, 256
    tr = torch.zeros((hid // 16, inter // 16, 16 * 4), dtype = torch.int16)
    su = torch.ones(hid, dtype = torch.float16)
    sv = torch.ones(inter, dtype = torch.float16)
    tr_s = swizzle(tr)
    h = ext.exl3_moe_cpu_make_layer([tr_s], [su], [sv], [tr_s], [su], [sv], [tr_s], [su], [sv],
                                    [], [], [], 0, 0.0, 0.0, 1)
    try:
        with pytest.raises(RuntimeError):
            ext.exl3_moe_cpu_select_tier("scalar")
        with pytest.raises(RuntimeError):
            ext.exl3_moe_cpu_benchmark_tiers(2, 256, 256, 4.0, True, True)
    finally:
        ext.exl3_moe_cpu_free_layer(h)

    # Allowed again once all layers are freed
    ext.exl3_moe_cpu_select_tier("scalar")
    assert ext.exl3_moe_cpu_active_tier() == "scalar"
    return True


def _run_bench_check(swizzled: bool, K: float):
    from exllamav3.ext import exllamav3_ext as ext
    threads = max(2, min(8, (os.cpu_count() or 2) // 2))
    supported_simd = [t for t in ext.exl3_moe_cpu_supported_tiers() if t != "scalar"]

    # Check select_best=False leaves active tier untouched
    ext.exl3_moe_cpu_select_tier("scalar")
    t0 = time.perf_counter()
    winner, timings = ext.exl3_moe_cpu_benchmark_tiers(threads, 1024, 512, K, swizzled, False)
    dt = time.perf_counter() - t0
    assert ext.exl3_moe_cpu_active_tier() == "scalar"

    # Check select_best=True activates winner and stays sub-1s
    t1 = time.perf_counter()
    winner2, timings2 = ext.exl3_moe_cpu_benchmark_tiers(threads, 1024, 512, K, swizzled, True)
    dt2 = time.perf_counter() - t1
    assert ext.exl3_moe_cpu_active_tier() == winner2
    return {
        "supported_simd": supported_simd,
        "winner": winner,
        "timings": timings,
        "dt": dt,
        "winner2": winner2,
        "timings2": timings2,
        "dt2": dt2,
    }


def test_env_tier_modes():
    # Default: tier_mode == "auto", active starts at heuristic
    base = run_isolated(_query_startup_state, env = {"EXL3_MOE_CPU_TIER": "", "EXL3_MOE_CPU_MAX_ISA": ""})
    assert base["tier_mode"] == "auto"
    assert base["active"] == base["supported"][-1]

    # EXL3_MOE_CPU_TIER=heuristic
    heur = run_isolated(_query_startup_state, env = {"EXL3_MOE_CPU_TIER": "heuristic", "EXL3_MOE_CPU_MAX_ISA": ""})
    assert heur["tier_mode"] == "heuristic"
    assert heur["active"] == base["supported"][-1]

    # EXL3_MOE_CPU_TIER=scalar pins scalar
    sc = run_isolated(_query_startup_state, env = {"EXL3_MOE_CPU_TIER": "scalar", "EXL3_MOE_CPU_MAX_ISA": ""})
    assert sc["tier_mode"] == "scalar"
    assert sc["active"] == "scalar"
    assert not sc["has_avx2"]

    # EXL3_MOE_CPU_MAX_ISA without EXL3_MOE_CPU_TIER defaults tier_mode to heuristic
    cap = run_isolated(_query_startup_state, env = {"EXL3_MOE_CPU_TIER": "", "EXL3_MOE_CPU_MAX_ISA": "scalar"})
    assert cap["tier_mode"] == "heuristic"
    assert cap["active"] == "scalar"
    assert cap["supported"] == ["scalar"]

    # EXL3_MOE_CPU_TIER=auto + EXL3_MOE_CPU_MAX_ISA=avx2 keeps mode "auto" and caps supported_tiers
    if "avx2" in base["supported"]:
        both = run_isolated(_query_startup_state, env = {"EXL3_MOE_CPU_TIER": "auto", "EXL3_MOE_CPU_MAX_ISA": "avx2"})
        assert both["tier_mode"] == "auto"
        assert both["supported"] == ["scalar", "avx2"]


def test_select_tier_and_live_layer_lock():
    assert run_isolated(_select_and_lock_check, env = {"EXL3_MOE_CPU_MAX_ISA": ""}) is True


@pytest.mark.parametrize("swizzled,K", [(True, 4.0), (False, 4.0), (True, 2.5)])
def test_benchmark_tiers_sub_1s(swizzled, K):
    res = run_isolated(_run_bench_check, swizzled, K, env = {"EXL3_MOE_CPU_MAX_ISA": ""})
    simd = res["supported_simd"]
    if len(simd) <= 1:
        expected = simd[0] if simd else "scalar"
        assert res["winner"] == expected
        assert res["winner2"] == expected
        assert res["timings"] == []
    else:
        assert res["winner"] in simd
        assert res["winner2"] in simd
        assert len(res["timings2"]) == len(simd)
        names = [n for n, _ in res["timings2"]]
        gbps = [g for _, g in res["timings2"]]
        assert set(names) == set(simd)
        assert names[0] == res["winner2"]
        assert all(g > 0.0 for g in gbps)
        assert gbps == sorted(gbps, reverse = True)
        # Generous upper bound for CI/loaded machines; target is ~150-400 ms
        assert res["dt2"] < 2.0, f"benchmark took {res['dt2']:.2f}s: {res['timings2']}"


def _parent_child_auto_handshake(tmp_dir: str):
    import exllamav3.model.moe_cpu_host as mch
    from exllamav3.ext import exllamav3_ext as ext

    assert mch.TUNING.tier_mode == "auto"
    assert mch._RESOLVED_TIER is None

    # First host spawn runs the child-side benchmark and locks the parent to the winner
    host = object.__new__(mch.MoeCpuHost)
    host.proc = None
    host.model_dir = tmp_dir
    host.threads = max(2, min(8, (os.cpu_count() or 2) // 2))
    host.stage_threads = 1
    host.pinned = False
    host.component = "text"

    t0 = time.perf_counter()
    host._spawn(bench_spec = (1024, 512, 4.0))
    dt1 = time.perf_counter() - t0
    resolved = mch._RESOLVED_TIER
    timings = list(mch._RESOLVED_TIER_TIMINGS)
    active_after = ext.exl3_moe_cpu_active_tier()

    # Cleanly stop the worker without registering layers
    host._send_queue.put(("quit",))
    host._send_queue.put(None)
    host.proc.join(timeout = 10)
    assert not host.proc.is_alive()
    host.conn.close()

    # Second host spawn in the same process reuses _RESOLVED_TIER without re-benchmarking
    host2 = object.__new__(mch.MoeCpuHost)
    host2.proc = None
    host2.model_dir = tmp_dir
    host2.threads = host.threads
    host2.stage_threads = 1
    host2.pinned = False
    host2.component = "mtp"
    host2._spawn(bench_spec = (1024, 512, 4.0))
    assert mch._RESOLVED_TIER == resolved
    host2._send_queue.put(("quit",))
    host2._send_queue.put(None)
    host2.proc.join(timeout = 10)
    assert not host2.proc.is_alive()
    host2.conn.close()

    return {
        "resolved": resolved,
        "active_after": active_after,
        "timings": timings,
        "supported_simd": [t for t in ext.exl3_moe_cpu_supported_tiers() if t != "scalar"],
        "dt1": dt1,
    }


def test_parent_child_auto_tier_handshake(tmp_path):
    res = run_isolated(_parent_child_auto_handshake, str(tmp_path),
                       env = {"EXL3_MOE_CPU_TIER": "auto", "EXL3_MOE_CPU_MAX_ISA": ""})
    assert res["resolved"] == res["active_after"]
    if len(res["supported_simd"]) >= 2:
        assert res["resolved"] in res["supported_simd"]
        assert len(res["timings"]) == len(res["supported_simd"])
        assert res["timings"][0][0] == res["resolved"]

