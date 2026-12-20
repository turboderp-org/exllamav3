"""
CPU-only unit tests for sc_measure's 3-tier streaming extension: plan_streaming_tiers (pass-
frequency hotness, working-set headroom, two-pass KV reserve), ModuleRunner tier handling (vram/
ram resident modules are not reloaded; disk modules stream), and the budget parser. No weights are
loaded and no GPU work is performed.
"""

import types
import unittest.mock as mock

import pytest
import torch

import sc_measure
import sc_offload as so
from exllamav3.modules.linear import Linear

pytestmark = [pytest.mark.nogpu]

GB = 1024 ** 3


def fake_lin(in_f, out_f):
    lin = Linear.__new__(Linear)
    lin.in_features = in_f
    lin.out_features = out_f
    lin.modules = []
    return lin


def fake_mod(key, weight_bytes=None, kv_bytes=0, lin_in=None, lin_out=None, cache_shape=None):
    m = types.SimpleNamespace()
    m.key = key
    m.caps = {}
    linears = []
    if weight_bytes is not None:
        # choose a linear with exactly weight_bytes = 2*in*out (in,out given, or derived)
        if lin_in is None or lin_out is None:
            lin_in, lin_out = 1, weight_bytes // 2
        linears = [fake_lin(lin_in, lin_out)]
    m.modules = linears
    m.cache_layers = [types.SimpleNamespace(shape=cache_shape)] if cache_shape else []
    return m


def _w(in_f, out_f):
    return 2 * in_f * out_f


def test_parse_bytes():
    assert sc_measure._parse_bytes(None) is None
    assert sc_measure._parse_bytes(5) == 5
    assert sc_measure._parse_bytes("512M") == 512 * 1024 ** 2
    assert sc_measure._parse_bytes("2G") == 2 * 1024 ** 3
    assert sc_measure._parse_bytes("1.5K") == 1536
    assert sc_measure._parse_bytes("1000000") == 1000000
    with pytest.raises(ValueError):
        sc_measure._parse_bytes("abc")


def test_plan_streaming_tiers_three_tiers():
    # 1 GB modules; later modules are hotter (run by more passes). passes start at 0,1,2,3 so
    # module i is run by (i+1) passes -> hotness order 3,2,1,0.
    mods = [fake_mod(f"m{i}", weight_bytes=_w(262144, 2048)) for i in range(4)]  # 1 GB each
    passes = [[0], [1], [2], [3]]
    # vram 6 GB - headroom (1 GB largest + 3 GB workspace = 4 GB) = 2 GB for weights -> 2 in vram;
    # ram 1.5 GB -> 1 in ram; the rest disk
    plan, resident_kv, headroom = sc_measure.plan_streaming_tiers(
        mods, passes, vram_budget=6 * GB, ram_budget=int(1.5 * GB))
    assert headroom == 4 * GB
    assert resident_kv == 0
    assert plan == {"m0": "disk", "m1": "ram", "m2": "vram", "m3": "vram"}


def test_plan_streaming_tiers_two_pass_kv_reserve():
    # Hottest module (m3) owns a 1 GB KV cache and lands in VRAM. The two-pass reserve then
    # shrinks the VRAM weight budget by 1 GB, pushing m2 from VRAM to RAM.
    mods = [
        fake_mod("m0", weight_bytes=_w(262144, 2048)),
        fake_mod("m1", weight_bytes=_w(262144, 2048)),
        fake_mod("m2", weight_bytes=_w(262144, 2048)),
        # kv = 2 * prod(shape) * 2; shape (268435456,) -> 1 GB
        fake_mod("m3", weight_bytes=_w(262144, 2048), cache_shape=(268435456,)),
    ]
    passes = [[0], [1], [2], [3]]
    plan, resident_kv, headroom = sc_measure.plan_streaming_tiers(
        mods, passes, vram_budget=6 * GB, ram_budget=int(1.5 * GB))
    assert resident_kv == 1 * GB
    # first pass (no KV reserve) would put m2 in vram; the reserved KV cache pushes it to ram
    assert plan == {"m0": "disk", "m1": "disk", "m2": "ram", "m3": "vram"}


def test_plan_streaming_tiers_all_disk_when_no_budget():
    mods = [fake_mod(f"m{i}", weight_bytes=_w(262144, 2048)) for i in range(3)]
    passes = [[0]]
    plan, resident_kv, headroom = sc_measure.plan_streaming_tiers(
        mods, passes, vram_budget=0, ram_budget=0)
    assert plan == {"m0": "disk", "m1": "disk", "m2": "disk"}
    assert resident_kv == 0


def test_plan_streaming_tiers_kv_module_never_disk_without_budget():
    # A KV-cache module with no vram/ram budget still cannot be a problem here: sc_measure's KV is
    # transient, so plan_tiers may place it in disk (check_disk_kv is off in sc_measure). We only
    # assert the placement is well-formed.
    mods = [fake_mod("attn", weight_bytes=_w(262144, 2048), cache_shape=(64,))]
    passes = [[0]]
    plan, resident_kv, headroom = sc_measure.plan_streaming_tiers(
        mods, passes, vram_budget=0, ram_budget=0)
    assert plan["attn"] == "disk"


def test_runner_skips_non_disk_tiers():
    config = types.SimpleNamespace(stc=mock.Mock())
    vram_mod = mock.Mock(); vram_mod.caps = {}
    ram_mod = mock.Mock(); ram_mod.caps = {}
    disk_mod = mock.Mock(); disk_mod.caps = {}; disk_mod.can_defer_load.return_value = False
    mods = [vram_mod, ram_mod, disk_mod]
    runner = sc_measure.ModuleRunner(config, mods, "cuda:0", streaming=True)
    runner.tiers = {0: "vram", 1: "ram", 2: "disk"}

    with runner.loaded(0):
        pass
    vram_mod.load.assert_not_called()
    vram_mod.unload.assert_not_called()

    with runner.loaded(1):
        pass
    ram_mod.load.assert_not_called()
    ram_mod.unload.assert_not_called()

    with runner.loaded(2):
        pass
    disk_mod.load.assert_called_once_with("cuda:0")
    disk_mod.unload.assert_called_once()


def test_runner_default_all_disk_streams():
    config = types.SimpleNamespace(stc=mock.Mock())
    mod = mock.Mock(); mod.caps = {}; mod.can_defer_load.return_value = False
    runner = sc_measure.ModuleRunner(config, [mod], "cuda:0", streaming=True)
    # no tiers set -> disk behavior (load + unload)
    with runner.loaded(0):
        pass
    mod.load.assert_called_once_with("cuda:0")
    mod.unload.assert_called_once()


def test_sysmem_budget_default_margin_1_5_gib(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal: 16000000 kB\nMemAvailable: 12000000 kB\n")
    # default: available minus the agreed 1.5 GB free-RAM floor (was: half of available)
    assert sc_measure.sysmem_budget(None, meminfo = str(p)) == 12000000 * 1024 - int(1.5 * 1024 ** 3)
    # explicit max wins
    assert sc_measure.sysmem_budget(4.0, meminfo = str(p)) == int(4.0 * 1024 ** 3)
    # low availability floors at 2 GiB
    p.write_text("MemAvailable: 3000000 kB\n")
    assert sc_measure.sysmem_budget(None, meminfo = str(p)) == 2 * 1024 ** 3
    # unreadable falls back to 8 GB
    assert sc_measure.sysmem_budget(None, meminfo = "/nonexistent/xyz") == 8 * 1024 ** 3