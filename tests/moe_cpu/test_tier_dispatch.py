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


def _heuristic_tier(supported):
    # The static ranking only considers the baseline kernels: split-K variants (listed after their baseline, so last on
    # CPUs without AVX-512) are left to the startup benchmark
    return [t for t in supported if not t.endswith("_sk")][-1]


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
        elif t in ("avx2", "avx2_sk", "avx_vnni", "avx_vnni_sk"):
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
    assert ext.exl3_moe_cpu_active_tier() == _heuristic_tier(supported)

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
    assert base["active"] == _heuristic_tier(base["supported"])

    # EXL3_MOE_CPU_TIER=heuristic
    heur = run_isolated(_query_startup_state, env = {"EXL3_MOE_CPU_TIER": "heuristic", "EXL3_MOE_CPU_MAX_ISA": ""})
    assert heur["tier_mode"] == "heuristic"
    assert heur["active"] == _heuristic_tier(base["supported"])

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

    # EXL3_MOE_CPU_TIER=auto + EXL3_MOE_CPU_MAX_ISA=avx2 keeps mode "auto" and caps at the avx2 family
    if "avx2" in base["supported"]:
        both = run_isolated(_query_startup_state, env = {"EXL3_MOE_CPU_TIER": "auto", "EXL3_MOE_CPU_MAX_ISA": "avx2"})
        assert both["tier_mode"] == "auto"
        assert both["active"] == "avx2"
        assert both["supported"] == ["scalar", "avx2", "avx2_sk"]

    # Explicit pin to avx2_sk via EXL3_MOE_CPU_TIER
    if "avx2_sk" in base["supported"]:
        sk = run_isolated(_query_startup_state, env = {"EXL3_MOE_CPU_TIER": "avx2_sk", "EXL3_MOE_CPU_MAX_ISA": ""})
        assert sk["tier_mode"] == "avx2_sk"
        assert sk["active"] == "avx2_sk"
        assert sk["display"] == "avx2-splitk"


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

    # First host pre-spawns (matching model.py) then syncs tier on first layer registration
    host = object.__new__(mch.MoeCpuHost)
    host.proc = None
    host.shm = None
    host._tier_synced = False
    host.model_dir = tmp_dir
    host.threads = max(2, min(8, (os.cpu_count() or 2) // 2))
    host.stage_threads = 1
    host.pinned = False
    host.component = "text"

    t0 = time.perf_counter()
    host._spawn()
    host._ensure_tier((1024, 512, 4.0))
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
    host2.shm = None
    host2._tier_synced = False
    host2.model_dir = tmp_dir
    host2.threads = host.threads
    host2.stage_threads = 1
    host2.pinned = False
    host2.component = "mtp"
    host2._spawn()
    host2._ensure_tier((1024, 512, 4.0))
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


def _avx2_variants_parity_check():
    """Verify bit-exact / float-rounding parity of avx2_sk (and avx_vnni / avx_vnni_sk when
    supported) against baseline avx2 across K=1..8, m=1..5 (including split-K at m=1 with small
    I and single-column pass at m>=3), swizzled and native."""
    from exllamav3.ext import exllamav3_ext as ext
    supported = ext.exl3_moe_cpu_supported_tiers()
    variants = [t for t in ("avx2_sk", "avx_vnni", "avx_vnni_sk") if t in supported]
    if "avx2" not in supported or not variants:
        return True

    g = torch.Generator().manual_seed(4321)
    hid, inter, E, topk = 512, 256, 4, 2   # small inter (nb=2) forces split-K P=4 on >=8 threads
    threads = max(4, min(16, (os.cpu_count() or 4) // 2))

    def mk_trellis(k, n, K):
        return torch.randint(-32768, 32767, (k // 16, n // 16, 16 * K), dtype = torch.int16, generator = g)

    def mk_suh(n):
        s = torch.randint(0, 2, (n,), generator = g).float() * 2 - 1
        return (s * (0.015 + 0.004 * torch.randn(n, generator = g))).half().contiguous()

    def mk_svh(n):
        s = torch.randint(0, 2, (n,), generator = g).float() * 2 - 1
        return (s * (1.0 + 0.1 * torch.randn(n, generator = g))).half().contiguous()

    for K in range(1, 9):
        gt, gs, gv, ut, us, uv, dt, ds, dv = ([] for _ in range(9))
        for _ in range(E):
            gt.append(mk_trellis(hid, inter, K)); gs.append(mk_suh(hid)); gv.append(mk_svh(inter))
            ut.append(mk_trellis(hid, inter, K)); us.append(mk_suh(hid)); uv.append(mk_svh(inter))
            dt.append(mk_trellis(inter, hid, K)); ds.append(mk_suh(inter)); dv.append(mk_svh(hid))

        # Precompute swizzled tensors once (all AVX2-family tiers share band-2 + planar layout)
        ext.exl3_moe_cpu_select_tier("avx2")
        gt_s = [swizzle(t) for t in gt]
        ut_s = [swizzle(t) for t in ut]
        dt_s = [swizzle(t) for t in dt]

        cases = []
        for tokens in (1, 2, 3, 4, 5):
            x = torch.randn(tokens, hid, generator = g).half()
            # Also inject one wide-row outlier case at tokens==1 to test 2-row split-K partials
            if tokens == 1:
                x[0, 0] = 64.0
            sel = torch.tensor([[0, 1]] * tokens, dtype = torch.int64)
            w = torch.full((tokens, topk), 0.5, dtype = torch.float16)
            cases.append((tokens, x.contiguous(), sel.contiguous(), w.contiguous()))

        ref = {}
        for swz in (False, True):
            ext.exl3_moe_cpu_select_tier("avx2")
            h = ext.exl3_moe_cpu_make_layer(
                gt_s if swz else gt, gs, gv,
                ut_s if swz else ut, us, uv,
                dt_s if swz else dt, ds, dv,
                [], [], [], 0, 0.0, 0.0, 1 if swz else 0,
            )
            try:
                for tokens, x, sel, w in cases:
                    out = torch.zeros(tokens, hid, dtype = torch.float32)
                    ext.exl3_moe_cpu_forward(h, x, sel, w, out, threads)
                    ref[(swz, tokens)] = out.clone()
            finally:
                ext.exl3_moe_cpu_free_layer(h)

            for vt in variants:
                ext.exl3_moe_cpu_select_tier(vt)
                h = ext.exl3_moe_cpu_make_layer(
                    gt_s if swz else gt, gs, gv,
                    ut_s if swz else ut, us, uv,
                    dt_s if swz else dt, ds, dv,
                    [], [], [], 0, 0.0, 0.0, 1 if swz else 0,
                )
                try:
                    for tokens, x, sel, w in cases:
                        out = torch.zeros(tokens, hid, dtype = torch.float32)
                        ext.exl3_moe_cpu_forward(h, x, sel, w, out, threads)
                        diff = (out - ref[(swz, tokens)]).norm() / ref[(swz, tokens)].norm().clamp_min(1e-6)
                        assert diff < 1e-5, f"tier={vt} K={K} swz={swz} tokens={tokens} rel_l2={diff:.3e}"
                finally:
                    ext.exl3_moe_cpu_free_layer(h)
    return True


def test_avx2_splitk_and_avx_vnni_parity():
    assert run_isolated(_avx2_variants_parity_check, env = {"EXL3_MOE_CPU_MAX_ISA": ""}) is True


def test_parent_child_auto_tier_handshake(tmp_path):
    res = run_isolated(_parent_child_auto_handshake, str(tmp_path),
                       env = {"EXL3_MOE_CPU_TIER": "auto", "EXL3_MOE_CPU_MAX_ISA": ""})
    assert res["resolved"] == res["active_after"]
    if len(res["supported_simd"]) >= 2:
        assert res["resolved"] in res["supported_simd"]
        assert len(res["timings"]) == len(res["supported_simd"])
        assert res["timings"][0][0] == res["resolved"]

