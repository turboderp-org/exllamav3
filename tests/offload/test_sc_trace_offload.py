"""
CPU-only wiring tests for sc_trace's 3-tier offload entry point (_offload_load) and its CLI
helpers. sc_offload's placement/streaming logic is covered in test_sc_offload.py; here we check
that the offload hook reserves the KV cache, marks the cache initialized, stores the uninstall
hook, and enforces the no-draft / no-TP constraints. sc_offload is mocked so no weights load.
"""

import argparse
import types

import pytest

import sc_offload as so
import sc_trace

pytestmark = [pytest.mark.nogpu]


def test_parse_bytes():
    assert sc_trace._parse_bytes(None) is None
    assert sc_trace._parse_bytes(5) == 5
    assert sc_trace._parse_bytes("512M") == 512 * 1024 ** 2
    assert sc_trace._parse_bytes("2G") == 2 * 1024 ** 3
    assert sc_trace._parse_bytes("2GiB") == 2 * 1024 ** 3
    assert sc_trace._parse_bytes("1.5K") == 1536
    assert sc_trace._parse_bytes("1000000") == 1000000
    with pytest.raises(ValueError):
        sc_trace._parse_bytes("abc")


def test_offload_args_default_off():
    parser = argparse.ArgumentParser(allow_abbrev = False)
    sc_trace.add_offload_args(parser)
    a = parser.parse_args([])
    assert a.offload is False
    assert a.vram_budget is None and a.ram_budget is None


def _patch_offload(monkeypatch, kv=0, rec=0, recurrent_keys=(), x_cpu=None, plan=None):
    """Patch every sc_offload dependency of _offload_load; returns a capture dict for plan_tiers."""
    captured = {}
    monkeypatch.setattr(so, "kv_bytes", lambda m: kv)
    monkeypatch.setattr(so, "recurrent_bytes", lambda m: rec)
    monkeypatch.setattr(so, "has_kv_cache", lambda m: m.key in recurrent_keys)
    monkeypatch.setattr(so, "has_recurrent_cache", lambda m: m.key in recurrent_keys)
    monkeypatch.setattr(so, "host_resident_split", lambda stc, m, stored: (x_cpu or {}).get(m.key, (0, 0)))
    monkeypatch.setattr(so, "hotness_by_size", lambda mods, bytes_fn=None: list(range(len(mods))))
    monkeypatch.setattr(so, "print_plan", lambda *a, **k: None)
    monkeypatch.setattr(so, "stc_module_stored_bytes",
                        lambda stc, mods: {m.key: 1 for m in mods})

    def fake_plan(modules, vram_budget, ram_budget, kv_reserve, headroom, hotness, no_disk,
                 bytes_fn=None, fixed_host=None):
        captured["kv_reserve"] = kv_reserve
        captured["no_disk"] = no_disk
        captured["fixed_host"] = fixed_host
        return plan if plan is not None else {"a": "vram", "attn": "ram", "b": "disk"}

    monkeypatch.setattr(so, "plan_tiers", fake_plan)

    def fake_apply(model, plan, device, stc, prefetch = None):
        captured["plan"] = plan
        captured["stc"] = stc
        captured["prefetch"] = prefetch
        return ["disk_mod"], (lambda: None)

    monkeypatch.setattr(so, "apply_plan", fake_apply)
    return captured


def test_offload_load_marks_cache_and_stores_uninstall(monkeypatch):
    captured = _patch_offload(monkeypatch, kv=1000, rec=500, recurrent_keys=("attn",))

    def _mod(key):
        return types.SimpleNamespace(key = key)

    model = types.SimpleNamespace(modules = [_mod("a"), _mod("attn"), _mod("b")])
    config = types.SimpleNamespace(stc = "STC")
    cache = types.SimpleNamespace(initialized = False)
    args = types.SimpleNamespace(vram_budget = "1G", ram_budget = "2G", kv_headroom = None, hot_indices = None)

    sc_trace._offload_load(model, config, cache, args)

    assert cache.initialized is True
    assert model._offload_uninstall is not None
    # the VRAM reserve is KV + recurrent state pool
    assert captured["kv_reserve"] == 1500
    # the cache/state module ("attn") is protected from the disk tier
    assert "attn" in captured["no_disk"] and "a" not in captured["no_disk"]
    assert captured["stc"] == "STC"
    assert captured["plan"] == {"a": "vram", "attn": "ram", "b": "disk"}
    # a disk module in the plan -> a prefetcher is built and handed to apply_plan
    assert isinstance(captured["prefetch"], so.DiskPrefetcher)


def test_offload_load_none_cache_ok(monkeypatch):
    _patch_offload(monkeypatch, plan={"a": "vram"})
    monkeypatch.setattr(so, "apply_plan", lambda *a, **k: ([], lambda: None))
    model = types.SimpleNamespace(modules = [types.SimpleNamespace(key = "a")])
    config = types.SimpleNamespace(stc = "STC")
    # explicit budgets: _free_vram_bytes() is 0 on a CPU-only box, which the feasibility check
    # (correctly) rejects
    args = types.SimpleNamespace(vram_budget = "8G", ram_budget = "8G", kv_headroom = None, hot_indices = None)
    # cache is None: no crash, cache.initialized not touched
    sc_trace._offload_load(model, config, None, args)
    assert model._offload_uninstall is not None


def test_offload_load_fixed_host_counted_against_ram(monkeypatch):
    # an x_cpu module's host bytes (trellis) count against the RAM budget, its device bytes
    # (signs) against VRAM; both must fit
    captured = _patch_offload(monkeypatch, x_cpu={"emb": (200, 8 * 1024 ** 3)},
                              plan={"emb": "ram"})
    applied = []
    monkeypatch.setattr(so, "apply_plan", lambda *a, **k: applied.append(1) or ([], lambda: None))
    model = types.SimpleNamespace(modules = [types.SimpleNamespace(key = "emb")])
    config = types.SimpleNamespace(stc = "STC")
    # 8 GiB of host bytes vs a 1 GiB RAM budget -> infeasible before any load
    args = types.SimpleNamespace(vram_budget = "8G", ram_budget = "1G", kv_headroom = None, hot_indices = None)
    with pytest.raises(ValueError, match="RAM infeasible"):
        sc_trace._offload_load(model, config, None, args)
    assert not applied
    assert captured["fixed_host"] == {"emb": (200, 8 * 1024 ** 3)}


def test_offload_load_infeasible_vram(monkeypatch):
    # KV + recurrent reserve alone exceeds the VRAM budget: infeasible before anything loads
    _patch_offload(monkeypatch, kv=4 * 1024 ** 3, rec=1024 ** 3)
    applied = []
    monkeypatch.setattr(so, "apply_plan", lambda *a, **k: applied.append(1) or ([], lambda: None))
    model = types.SimpleNamespace(modules = [types.SimpleNamespace(key = "a")])
    config = types.SimpleNamespace(stc = "STC")
    args = types.SimpleNamespace(vram_budget = "500M", ram_budget = "8G", kv_headroom = None, hot_indices = None)
    with pytest.raises(ValueError, match="VRAM infeasible"):
        sc_trace._offload_load(model, config, None, args)
    assert not applied  # rejected before any load


def test_offload_load_infeasible_ram(monkeypatch):
    # The RAM tier's bytes exceed the RAM budget (cache/state modules can't go to disk)
    captured = _patch_offload(monkeypatch, recurrent_keys=("a",), plan={"a": "ram"})
    monkeypatch.setattr(so, "stc_module_stored_bytes",
                        lambda stc, mods: {m.key: 2 * 1024 ** 3 for m in mods})
    applied = []
    monkeypatch.setattr(so, "apply_plan", lambda *a, **k: applied.append(1) or ([], lambda: None))
    model = types.SimpleNamespace(modules = [types.SimpleNamespace(key = "a")])
    config = types.SimpleNamespace(stc = "STC")
    args = types.SimpleNamespace(vram_budget = "8G", ram_budget = "1G", kv_headroom = None, hot_indices = None)
    with pytest.raises(ValueError, match="RAM infeasible"):
        sc_trace._offload_load(model, config, None, args)
    assert not applied  # rejected before any load
    assert "a" in captured["no_disk"]


def test_assert_offload_constraints_draft():
    args = types.SimpleNamespace(draft_model_dir = "x", mtp = False, tensor_parallel = False)
    with pytest.raises(AssertionError, match="target model only"):
        sc_trace._assert_offload_constraints(args)


def test_assert_offload_constraints_tp():
    args = types.SimpleNamespace(draft_model_dir = None, mtp = False, tensor_parallel = True)
    with pytest.raises(AssertionError, match="layer-split"):
        sc_trace._assert_offload_constraints(args)


def test_assert_offload_constraints_multi_device_split():
    args = types.SimpleNamespace(draft_model_dir = None, mtp = False, tensor_parallel = False,
                                 gpu_split = "20,20")
    with pytest.raises(AssertionError, match="single compute device"):
        sc_trace._assert_offload_constraints(args)


def test_assert_offload_constraints_single_device_split_ok():
    # a single-device split (no comma) is fine; so is none/auto
    for gpu_split in (None, "auto", "40"):
        args = types.SimpleNamespace(draft_model_dir = None, mtp = False, tensor_parallel = False,
                                     gpu_split = gpu_split)
        sc_trace._assert_offload_constraints(args)  # no raise


def test_assert_offload_constraints_ok():
    args = types.SimpleNamespace(draft_model_dir = None, mtp = False, tensor_parallel = False)
    sc_trace._assert_offload_constraints(args)  # no raise


def test_free_ram_bytes_margin_1_5_gib(monkeypatch):
    # the pinned tier gets MemAvailable minus the agreed 1.5 GiB free-RAM floor
    monkeypatch.setattr(sc_trace, "_mem_available_bytes", lambda: 12 * 1024 ** 3)
    assert sc_trace._free_ram_bytes() == 12 * 1024 ** 3 - int(1.5 * 1024 ** 3)
    # low availability floors at 2 GiB, never below
    monkeypatch.setattr(sc_trace, "_mem_available_bytes", lambda: 3 * 1024 ** 3)
    assert sc_trace._free_ram_bytes() == 2 * 1024 ** 3
    # unknown availability (0) floors at 2 GiB too
    monkeypatch.setattr(sc_trace, "_mem_available_bytes", lambda: 0)
    assert sc_trace._free_ram_bytes() == 2 * 1024 ** 3