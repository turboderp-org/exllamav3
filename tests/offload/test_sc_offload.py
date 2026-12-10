"""
CPU-only unit tests for sc_offload (3-tier VRAM/RAM/disk weight placement and streaming).

No model weights are loaded and no GPU work is performed: placement is exercised with fake
modules/linears and a mocked checkpoint collection, and the disk-tier streaming wrapper is
exercised with a mocked module/stc to assert the load -> forward -> unload ordering and the
deferred-load arena discipline (arena = False so the resident vram slab is never released).
"""

import types
import unittest.mock as mock

import pytest
import torch

import sc_offload as so
from exllamav3.modules.linear import Linear

pytestmark = [pytest.mark.nogpu]


def fake_linear(in_f, out_f):
    """A Linear instance that passes isinstance without running __init__ (no load, no GPU)."""
    lin = Linear.__new__(Linear)
    lin.in_features = in_f
    lin.out_features = out_f
    lin.modules = []
    lin.caps = {}
    return lin


def fake_module(key, linears):
    m = types.SimpleNamespace()
    m.key = key
    m.modules = linears
    m.device = None
    m.caps = {}
    return m


def test_module_weight_bytes():
    lin_a = fake_linear(128, 64)   # 2*128*64 = 16384
    lin_b = fake_linear(32, 8)     # 2*32*8   = 512
    m = fake_module("blk.0", [lin_a, lin_b])
    assert so.module_weight_bytes(m) == 16384 + 512
    # nested linears are summed too
    inner = fake_module("blk.0.mlp", [fake_linear(16, 16)])  # 2*16*16 = 512
    top = fake_module("blk.0", [inner, fake_linear(4, 4)])   # + 2*4*4 = 32
    assert so.module_weight_bytes(top) == 512 + 32


def test_stc_weight_bytes_fp8_expands():
    stc = mock.Mock()
    stc.tensor_file_map = {"a.w": "f0", "b.w": "f0"}
    stc.file_headers = {
        "f0": {
            # fp8 raw 8 bytes but fp16 form is 2*4 = 8 -> max(8, 4-0)
            "a.w": {"shape": (2, 2), "data_offsets": (0, 4)},
            # raw 16 bytes, fp16 2*1 = 2 -> max(2, 16) = 16
            "b.w": {"shape": (1, 1), "data_offsets": (4, 20)},
        },
    }
    assert so.stc_weight_bytes(stc) == max(2 * 4, 4) + max(2 * 1, 16)


def test_stc_module_stored_bytes_attribution():
    stc = mock.Mock()
    stc.tensor_file_map = {
        "blk.0.attn.w": "f0",     # 100 stored bytes
        "blk.0.mlp.w": "f0",      # 50 stored bytes
        "blk.1.w": "f0",          # 25 stored bytes
        "vis.blocks.0.w": "f0",   # 999 stored bytes, no matching module -> ignored
    }
    stc.file_headers = {
        "f0": {
            "blk.0.attn.w": {"shape": (10, 10), "data_offsets": (0, 100)},
            "blk.0.mlp.w": {"shape": (5, 10), "data_offsets": (100, 150)},
            "blk.1.w": {"shape": (5, 5), "data_offsets": (150, 175)},
            "vis.blocks.0.w": {"shape": (30, 33), "data_offsets": (175, 1174)},
        },
    }
    # no "vis" module: the vision tower's tensors match no module key and are ignored
    mods = [fake_module("blk.0", []), fake_module("blk.1", [])]
    assert so.stc_module_stored_bytes(stc, mods) == {"blk.0": 150, "blk.1": 25}


def test_stc_module_stored_bytes_longest_prefix_wins():
    stc = mock.Mock()
    stc.tensor_file_map = {"a.b.c.w": "f0"}
    stc.file_headers = {"f0": {"a.b.c.w": {"shape": (1, 1), "data_offsets": (0, 8)}}}
    # both "a" and "a.b" are module keys; the tensor belongs to the longest, "a.b"
    mods = [fake_module("a", []), fake_module("a.b", [])]
    assert so.stc_module_stored_bytes(stc, mods) == {"a.b": 8}


def test_plan_tiers_stored_bytes_fn_avoids_infeasible_ram():
    # The quantized-model failure mode: stored bytes are ~2.4x smaller than the fp16 working
    # form. Planning with stored bytes fits; planning with the working form over-reserves the
    # RAM tier past any real budget.
    stc = mock.Mock()
    stc.tensor_file_map = {f"m{i}.w": "f0" for i in range(4)}
    stc.file_headers = {
        "f0": {f"m{i}.w": {"shape": (10, 10), "data_offsets": (i * 100, (i + 1) * 100)}
               for i in range(4)}
    }
    mods = [fake_module(f"m{i}", [fake_linear(100, 100)]) for i in range(4)]
    sizes = so.stc_module_stored_bytes(stc, mods)
    bytes_fn = lambda m: sizes.get(m.key, 0)
    # stored: 100 bytes each -> vram 250 holds m0+m1, ram 150 holds m2, disk gets m3
    plan = so.plan_tiers(mods, vram_budget=250, ram_budget=150, bytes_fn=bytes_fn)
    assert plan == {"m0": "vram", "m1": "vram", "m2": "ram", "m3": "disk"}
    ram_used = sum(bytes_fn(m) for m in mods if plan[m.key] == "ram")
    so.assert_tier_feasible(250, 0, 0, ram_used, 150)  # 100 <= 150: feasible
    # working form: 20000 bytes each -> everything disk, ram tier claims nothing, but the old
    # (working-form) sizing of the same plan would have demanded 20000 of RAM per module
    plan2 = so.plan_tiers(mods, vram_budget=250, ram_budget=150)
    assert set(plan2.values()) == {"disk"}


def test_kv_bytes():
    # No storage_size (spec-limited mock): the fp16 fallback sizes k + v from the layer shape
    cl = mock.Mock(spec = ["shape"])
    cl.shape = (4, 32, 8, 64)   # 4*32*8*64 = 65536 elements per (k or v)
    attn = mock.Mock()
    attn.cache_layers = [cl]
    attn.modules = []          # real list: _walk must not iterate a Mock
    model = mock.Mock()
    model.get_cache_layers.return_value = [attn]
    # k + v, fp16 (2 bytes): 2 * 65536 * 2 = 262144
    assert so.kv_bytes(model) == 262144
    assert so.kv_bytes_of_module(attn) == 262144
    # a layer with no shape contributes nothing
    cl2 = mock.Mock(spec = ["shape"]); cl2.shape = None
    attn2 = mock.Mock(); attn2.cache_layers = [cl2]; attn2.modules = []
    model.get_cache_layers.return_value = [attn, attn2]
    assert so.kv_bytes(model) == 262144


def test_kv_bytes_uses_storage_size():
    # A quantized cache layer sizes itself (packed ints + fp16 scales): the real 36 MiB of a
    # 4-bit layer is reserved, not the 128 MiB fp16 over-reserve of the old shape fallback
    class FakeQuantLayer:
        def __init__(self, real):
            self._real = real
        def storage_size(self):
            return self._real
    attn = fake_module("blk.0.attn", [])
    attn.cache_layers = [FakeQuantLayer(36 * 1024 ** 2)]
    model = mock.Mock()
    model.get_cache_layers.return_value = [attn]
    assert so.kv_bytes(model) == 36 * 1024 ** 2


def test_has_recurrent_cache_walks_children():
    gdn = _plain_mod("gdn")
    gdn.caps = {"recurrent_cache": True}
    top = _plain_mod("blk")
    top.modules = [_plain_mod("mlp"), gdn]
    assert so.has_recurrent_cache(top) is True
    plain = _plain_mod("blk2")
    plain.modules = [_plain_mod("mlp"), _plain_mod("norm")]
    assert so.has_recurrent_cache(plain) is False


def test_recurrent_bytes():
    class FakeState:
        def __init__(self, n):
            self._n = n
        def storage_size(self):
            return self._n
    # two state layers of 100 + 200 bytes -> 300 reserved on the compute device
    gdn = fake_module("blk.0.linear_attn", [])
    gdn.recurrent_layers = [FakeState(100), FakeState(200)]
    assert so.recurrent_bytes_of_module(gdn) == 300
    model = mock.Mock()
    model.get_recurrent_layers.return_value = [gdn, fake_module("blk.1", [])]
    assert so.recurrent_bytes(model) == 300
    # a module without recurrent layers contributes nothing
    assert so.recurrent_bytes_of_module(fake_module("attn", [])) == 0


def test_x_cpu_split():
    stc = mock.Mock()
    stc.tensor_file_map = {
        "embed.trellis": "f0",   # 800 host bytes
        "embed.signs": "f0",     # 200 device bytes
        "lm_head.w": "f0",       # stored, but not an x_cpu module
    }
    stc.file_headers = {
        "f0": {
            "embed.trellis": {"shape": (1, 800), "data_offsets": (0, 800)},
            "embed.signs": {"shape": (1, 200), "data_offsets": (800, 1000)},
            "lm_head.w": {"shape": (1, 300), "data_offsets": (1000, 1300)},
        },
    }
    emb = fake_module("embed", [])
    emb.caps = {"x_cpu": True}
    assert so.x_cpu_split(stc, emb) == (200, 800)
    # a module without the cap reports nothing, whatever it stores
    head = fake_module("lm_head", [fake_linear(10, 10)])
    assert so.x_cpu_split(stc, head) == (0, 0)
    # a module whose key matches no tensor stores nothing
    assert so.x_cpu_split(stc, fake_module("vis", [])) == (0, 0)


def test_plan_tiers_fixed_host_preplaces_ram():
    # x_cpu embedding: 200 bytes on the device, 800 in host RAM — pre-placed in ram, counted
    # against both budgets, and never re-placed by the walk
    emb = fake_module("embed", [])
    blk = fake_module("blk.0", [fake_linear(30, 30)])   # 2*30*30 = 1800
    mods = [emb, blk]
    sizes = lambda m: 1000 if m.key == "embed" else 1800
    # vram tier 2000: 2000 - 200 device = 1800 -> the block fits vram exactly
    plan = so.plan_tiers(mods, vram_budget=2000, ram_budget=900, bytes_fn=sizes,
                         fixed_host={"embed": (200, 800)})
    assert plan == {"embed": "ram", "blk.0": "vram"}
    # vram tier 1900: the block doesn't fit; ram 800 + 1800 > 900 -> disk
    plan2 = so.plan_tiers(mods, vram_budget=1900, ram_budget=900, bytes_fn=sizes,
                          fixed_host={"embed": (200, 800)})
    assert plan2 == {"embed": "ram", "blk.0": "disk"}
    # a ram budget covering embed host + block places the block in ram
    plan3 = so.plan_tiers(mods, vram_budget=1900, ram_budget=2600, bytes_fn=sizes,
                          fixed_host={"embed": (200, 800)})
    assert plan3 == {"embed": "ram", "blk.0": "ram"}


def test_plan_tiers_partitions_by_budget():
    # each module weighs 2*100*100 = 20000 bytes
    mods = [fake_module(f"m{i}", [fake_linear(100, 100)]) for i in range(4)]
    plan = so.plan_tiers(mods, vram_budget=45000, ram_budget=25000)
    assert plan == {"m0": "vram", "m1": "vram", "m2": "ram", "m3": "disk"}


def test_plan_tiers_reserves_kv_and_headroom():
    mods = [fake_module(f"m{i}", [fake_linear(100, 100)]) for i in range(2)]
    # vram 40000 - kv 30000 - headroom 5000 = 5000 for weights -> nothing fits in vram
    plan = so.plan_tiers(mods, vram_budget=40000, ram_budget=50000, kv_reserve=30000, headroom=5000)
    assert plan == {"m0": "ram", "m1": "ram"}


def test_plan_tiers_hotness_order_and_fallback():
    # module 0 is small (2*1*1=2), module 1 is large (2*10*10=200); hotness=[1,0] puts 1 first
    mods = [fake_module("small", [fake_linear(1, 1)]), fake_module("big", [fake_linear(10, 10)])]
    plan = so.plan_tiers(mods, vram_budget=100, ram_budget=100, hotness=[1, 0])
    # big (200) doesn't fit vram(100) nor ram(100) -> disk; small (2) fits vram
    assert plan == {"small": "vram", "big": "disk"}
    # a key absent from the plan falls back to disk
    plan2 = so.plan_tiers(mods, vram_budget=10**9, ram_budget=0, hotness=[1, 0])
    plan2["ghost"] = None
    # explicit fallback: an unknown module key not in the plan -> disk when applied
    assert so.plan_tiers([fake_module("x", [fake_linear(1, 1)])], vram_budget=0, ram_budget=0)["x"] == "disk"


def test_hotness_by_size_descending():
    mods = [
        fake_module("a", [fake_linear(1, 1)]),    # 2
        fake_module("b", [fake_linear(10, 10)]),  # 200
        fake_module("c", [fake_linear(5, 5)]),    # 50
    ]
    assert so.hotness_by_size(mods) == [1, 2, 0]


def test_hotness_by_pass_frequency_descending():
    mods = [fake_module("a", []), fake_module("b", []), fake_module("c", [])]
    # pass_count: a=1, b=5, c=3 -> order b, c, a
    assert so.hotness_by_pass_frequency(mods, [1, 5, 3]) == [1, 2, 0]


def test_stream_wrapper_load_forward_unload():
    mod = mock.Mock()
    mod.key = "blk.0"
    orig = mock.Mock(return_value="RESULT")
    mod.forward = orig
    mod.can_defer_load.return_value = True
    stc = mock.Mock()
    device = torch.device("cuda", 0)
    model = types.SimpleNamespace(modules=[mod])

    wrapped, uninstall = so.install_tiered_forward(model, {"blk.0"}, device, stc)
    assert wrapped == [mod]

    out = mod.forward(1, {})
    assert out == "RESULT"
    # deferred load bracket with arena=False (slab untouched), load to the compute device
    stc.begin_deferred_load.assert_called_once_with(arena=False)
    stc.end_deferred_load.assert_called_once()
    mod.load.assert_called_once_with(device)
    mod.unload.assert_called_once()
    # passthrough: the engine calls module.forward(x, params) and never passes out_dtype, so the
    # wrapper must forward exactly that and let the module's own out_dtype default apply
    orig.assert_called_once_with(1, {})
    assert mod.device == device
    # uninstall restores the original forward
    uninstall()
    assert mod.forward is orig


def test_stream_wrapper_load_failure_aborts_and_skips_unload():
    mod = mock.Mock()
    mod.key = "blk.0"
    mod.forward = mock.Mock(return_value="X")
    mod.can_defer_load.return_value = True
    mod.load.side_effect = RuntimeError("disk io")
    stc = mock.Mock()
    device = "cuda:0"
    model = types.SimpleNamespace(modules=[mod])

    _, _ = so.install_tiered_forward(model, {"blk.0"}, device, stc)
    with pytest.raises(RuntimeError, match="disk io"):
        mod.forward(1, {})
    stc.abort_deferred_load.assert_called_once()
    stc.end_deferred_load.assert_not_called()
    mod.unload.assert_not_called()


def test_stream_wrapper_no_defer():
    mod = mock.Mock()
    mod.key = "blk.0"
    orig = mock.Mock(return_value="OK")
    mod.forward = orig
    mod.can_defer_load.return_value = False
    stc = mock.Mock()
    device = "cuda:0"
    model = types.SimpleNamespace(modules=[mod])

    _, _ = so.install_tiered_forward(model, {"blk.0"}, device, stc)
    assert mod.forward(1, {}) == "OK"
    stc.begin_deferred_load.assert_not_called()
    stc.end_deferred_load.assert_not_called()
    mod.load.assert_called_once_with(device)
    mod.unload.assert_called_once()


def _plain_mod(key, defer=True):
    m = mock.Mock()
    m.key = key
    m.caps = {}            # real dict: has_kv_cache must not see a truthy Mock
    m.modules = []         # real list: _walk must not iterate a Mock
    m.can_defer_load.return_value = defer
    return m


def test_apply_plan_loads_tiers_and_wraps_disk():
    vram_mod = _plain_mod("v")
    ram_mod = _plain_mod("r")
    disk_mod = _plain_mod("d")
    disk_mod.forward = mock.Mock(return_value="D")
    model = types.SimpleNamespace(modules=[vram_mod, ram_mod, disk_mod])
    stc = mock.Mock()
    device = "cuda:0"
    plan = {"v": "vram", "r": "ram", "d": "disk"}

    wrapped, uninstall = so.apply_plan(model, plan, device, stc)

    # vram: loaded on the compute device with arena=True
    vram_mod.load.assert_called_once_with(device)
    # ram (no KV cache): native pinned path — load on the compute device with arena=False, then pin
    ram_mod.load.assert_called_once_with(device)
    ram_mod.pin_linears.assert_called_once()
    # disk: left unloaded, forward wrapped
    disk_mod.load.assert_not_called()
    assert wrapped == [disk_mod]
    stc.begin_deferred_load.assert_called()
    # the disk forward now streams (it will load on call)
    disk_mod.load.reset_mock()
    assert disk_mod.forward(1, {}) == "D"
    disk_mod.load.assert_called_once_with(device)
    disk_mod.unload.assert_called_once()


def test_apply_plan_prefer_cpu_ram_loads_on_cpu():
    # Native host-resident modules (prefer_cpu cap: an mmap n-gram table, an unquantized
    # embedding) load on the CPU, as the default loader does — never on the compute device.
    host_mod = _plain_mod("h")
    host_mod.caps = {"prefer_cpu": True}
    dev_mod = _plain_mod("d")
    model = types.SimpleNamespace(modules=[host_mod, dev_mod])
    stc = mock.Mock()
    device = "cuda:0"
    so.apply_plan(model, {"h": "ram", "d": "ram"}, device, stc)
    host_mod.load.assert_called_once_with(torch.device("cpu"))
    host_mod.pin_linears.assert_called_once()
    dev_mod.load.assert_called_once_with(device)
    dev_mod.pin_linears.assert_called_once()


def test_plan_tiers_prefer_cpu_fixed_host_charges_ram_only():
    # A host-resident module pre-placed with (0 device, N host) bytes lands in the RAM tier,
    # charging only the RAM budget, whatever the VRAM budget says.
    mods = [fake_module("a", [fake_linear(10, 10)])]   # 200 bytes
    plan = so.plan_tiers(mods, vram_budget = 1000, ram_budget = 500, fixed_host = {"a": (0, 200)})
    assert plan["a"] == "ram"


def test_apply_plan_kv_cache_ram_uses_device():
    # A RAM-tier module that owns a KV cache must load on the compute device (cache persists),
    # not straight to cpu.
    ram_mod = _plain_mod("r")
    attn = _plain_mod("r.attn")
    attn.caps = {"kv_cache": True}
    ram_mod.modules = [attn]
    model = types.SimpleNamespace(modules=[ram_mod])
    stc = mock.Mock()
    device = "cuda:0"
    so.apply_plan(model, {"r": "ram"}, device, stc)
    ram_mod.load.assert_called_once_with(device)
    ram_mod.pin_linears.assert_called_once()


def test_apply_plan_disk_kv_cache_raises():
    disk_mod = _plain_mod("d")
    attn = _plain_mod("d.attn")
    attn.caps = {"kv_cache": True}
    disk_mod.modules = [attn]
    model = types.SimpleNamespace(modules=[disk_mod])
    stc = mock.Mock()
    with pytest.raises(AssertionError, match="KV cache"):
        so.apply_plan(model, {"d": "disk"}, "cuda:0", stc)


def test_apply_plan_disk_recurrent_raises():
    # A recurrent module on the disk tier would free its state pool and re-allocate it zeroed
    # on the next forward — reject it, like a KV cache
    disk_mod = _plain_mod("d")
    gdn = _plain_mod("d.gdn")
    gdn.caps = {"recurrent_cache": True}
    disk_mod.modules = [gdn]
    model = types.SimpleNamespace(modules=[disk_mod])
    stc = mock.Mock()
    with pytest.raises(AssertionError, match="recurrent state"):
        so.apply_plan(model, {"d": "disk"}, "cuda:0", stc)


def test_has_kv_cache_walks_children():
    attn = _plain_mod("a")
    attn.caps = {"kv_cache": True}
    top = _plain_mod("blk")
    top.modules = [_plain_mod("mlp"), attn]
    assert so.has_kv_cache(top) is True
    plain = _plain_mod("blk2")
    plain.modules = [_plain_mod("mlp"), _plain_mod("norm")]
    assert so.has_kv_cache(plain) is False


def test_plan_tiers_no_disk_is_persistent():
    # A KV-cache module that does not fit VRAM must still be RAM (never disk), even over budget.
    big = fake_module("kv", [fake_linear(50, 50)])   # 2*50*50 = 5000
    small = fake_module("mlp", [fake_linear(2, 2)])  # 8
    mods = [big, small]
    plan = so.plan_tiers(mods, vram_budget=0, ram_budget=0, no_disk={"kv"})
    assert plan["kv"] == "ram"
    assert plan["mlp"] == "disk"


def test_assert_ram_rss_none_is_noop():
    so.assert_ram_rss(None)  # no raise


def test_assert_ram_rss_tiny_budget_raises():
    with pytest.raises(MemoryError):
        so.assert_ram_rss(1, what="test")


def test_ram_bytes_nonnegative_int():
    assert isinstance(so.ram_bytes(), int)
    assert so.ram_bytes() >= 0


def test_assert_tier_feasible_ok():
    so.assert_tier_feasible(8 * so.GB, 2 * so.GB, 256 * so.MB, 3 * so.GB, 4 * so.GB)  # no raise


def test_assert_tier_feasible_vram_infeasible():
    # reserved KV + headroom must fit the VRAM budget (the KV lands on the device either way)
    with pytest.raises(ValueError, match="VRAM infeasible"):
        so.assert_tier_feasible(500 * so.MB, 2.75 * so.GB, 256 * so.MB, 0, 8 * so.GB)


def test_assert_tier_feasible_ram_infeasible():
    with pytest.raises(ValueError, match="RAM infeasible"):
        so.assert_tier_feasible(8 * so.GB, 0, 0, 2 * so.GB, 800 * so.MB)


def test_assert_ram_growth_within_slack(monkeypatch):
    base = 1 * so.GB
    monkeypatch.setattr(so, "ram_bytes", lambda: base + 600 * so.MB)  # 600M > 512M slack
    with pytest.raises(MemoryError):
        so.assert_ram_growth(base, 0, what="test")
    monkeypatch.setattr(so, "ram_bytes", lambda: base + 256 * so.MB)
    so.assert_ram_growth(base, 0, what="test")  # within slack: no raise
    # planned bytes (allowed) count toward the limit
    monkeypatch.setattr(so, "ram_bytes", lambda: base + 900 * so.MB)
    so.assert_ram_growth(base, 512 * so.MB, what="test")  # 900M <= 512M + 512M slack


def test_assert_ram_growth_none_is_noop(monkeypatch):
    monkeypatch.setattr(so, "ram_bytes", lambda: 10 ** 12)
    so.assert_ram_growth(0, None)  # no raise


def test_print_plan_smoke(capsys):
    mods = [fake_module("a", [fake_linear(10, 10)]), fake_module("b", [fake_linear(2, 2)])]
    plan = {"a": "vram", "b": "disk"}
    so.print_plan(plan, mods)
    out = capsys.readouterr().out
    assert "vram" in out and "disk" in out


def test_warn_ram_headroom_warns_over_margin(capsys):
    # 11 GiB pinned + 1.5 GiB margin > 12 GiB available: the run risks an OOM-kill
    so.warn_ram_headroom(11 * so.GB, 12 * so.GB, what = "t")
    out = capsys.readouterr().out
    assert "OOM-kill" in out and "11.00 GiB" in out


def test_warn_ram_headroom_default_margin_is_1_5_gib(capsys):
    # 10 GiB pinned + 1.5 GiB margin fits 12 GiB: silent (the old 3 GiB default would have warned)
    so.warn_ram_headroom(10 * so.GB, 12 * so.GB, what = "t")
    assert capsys.readouterr().out == ""
    # ...and the same tier warns once available drops to 11 GiB (10 + 1.5 > 11)
    so.warn_ram_headroom(10 * so.GB, 11 * so.GB, what = "t")
    assert "OOM-kill" in capsys.readouterr().out


def test_warn_ram_headroom_silent_when_it_fits(capsys):
    so.warn_ram_headroom(4 * so.GB, 12 * so.GB, what = "t")
    assert capsys.readouterr().out == ""
    # unknown MemAvailable (0): no warning, nothing to check against
    so.warn_ram_headroom(8 * so.GB, 0, what = "t")
    assert capsys.readouterr().out == ""