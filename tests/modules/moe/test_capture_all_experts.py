"""
Regression and parity tests for BlockSparseMLP._capture_all_experts (both the C++ libtorch
inner loop ext.moe_capture_experts and the Python 3-cleanup fallback) as well as the
ext.count_inf_nan_rows and ext.syrk_packed_add helpers.
"""

import threading
import pytest
import torch
import torch.nn.functional as F

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.mlp import capture_out_sensitivity, finalize_out_sensitivity
from exllamav3.modules.quant.exl3_lib.hessian_packed import accumulate_, packed_numel, unpack
from testlib.checkpoint import module_config

KEY = "model.layers.0.mlp"


def _make_moe(tmp_path, E, H, I, device, act = "silu", interm_dtype = torch.half, bias = False):
    g = torch.Generator().manual_seed(0)
    t = {f"{KEY}.gate.weight": (torch.randn(E, H, generator = g) * 0.05).half()}
    for e in range(E):
        t[f"{KEY}.experts.{e}.gate_proj.weight"] = (torch.randn(I, H, generator = g) * 0.05).half()
        t[f"{KEY}.experts.{e}.up_proj.weight"] = (torch.randn(I, H, generator = g) * 0.05).half()
        t[f"{KEY}.experts.{e}.down_proj.weight"] = (torch.randn(H, I, generator = g) * 0.05).half()
        if bias:
            t[f"{KEY}.experts.{e}.gate_proj.bias"] = (torch.randn(I, generator = g) * 0.02).half()
            t[f"{KEY}.experts.{e}.up_proj.bias"] = (torch.randn(I, generator = g) * 0.02).half()
    kw = {}
    if act == "swiglu_softcap":
        kw.update(act_limit = 5.0, act_limit2 = 7.0)
    elif act == "swiglu_oai":
        kw.update(act_limit = 7.0)
    m = BlockSparseMLP(
        config = module_config(t, tmp_path), key = KEY, hidden_size = H, intermediate_size = I, num_experts = E,
        num_experts_per_tok = 2, key_up = "experts.{expert_idx}.up_proj", key_gate = "experts.{expert_idx}.gate_proj",
        key_down = "experts.{expert_idx}.down_proj", key_routing_gate = "gate", qmap = "block.mlp",
        activation_fn = act, interm_dtype = interm_dtype, out_dtype = torch.float, **kw,
    )
    m.load(device)
    return m


def _ref_capture_all_experts(m, y, selected_experts, sens_weights, aff_w, params):
    """Exact pre-optimization per-expert reference loop."""
    x = y if y.dtype == torch.half else y.half()
    cap = params["capture"]
    pass_qmaps = params.get("capture_qmaps")
    for e in selected_experts[0].tolist():
        # Run Linear.forward without capture, then manually reproduce original capture_H
        no_cap = {k: v for k, v in params.items() if k != "capture"}
        for lin in (m.ups[e], m.gates[e]):
            if lin.out_features and lin.qmap and (pass_qmaps is None or lin.qmap in pass_qmaps):
                if lin.qmap not in cap:
                    cap[lin.qmap] = lin.init_H_data(True)
                cap[lin.qmap]["num_total"] += x.numel()
                ext.count_inf_nan(x, cap[lin.qmap]["inf_nan"])
                if cap[lin.qmap]["first_key"] == lin.key:
                    finite = torch.isfinite(x).all(dim = 1)
                    xc = x[finite] if not finite.all() else x
                    accumulate_(cap[lin.qmap]["H"], xc)
                    cap[lin.qmap]["count"] += xc.shape[0]
        u = m.ups[e].forward(x, no_cap)
        g = m.gates[e].forward(x, no_cap)
        if sens_weights is not None:
            sw = sens_weights[:, e]
            routed = sw.nonzero().flatten()
            if routed.numel():
                capture_out_sensitivity(
                    params["capture_sens"], m.gates[e], m.ups[e], m.downs[e],
                    g[routed], u[routed], m.activation_fn, m.act_limit, sw[routed], m.act_limit2,
                )
        a = u if m.interm_dtype == torch.half else torch.empty_like(u, dtype = torch.half)
        m.activation_fn_call(g, u, a, m.act_limit)
        if a.shape[-1] < m.downs[e].in_features:
            a = F.pad(a, (0, m.downs[e].in_features - a.shape[-1]))
        down = m.downs[e]
        if down.qmap and (pass_qmaps is None or down.qmap in pass_qmaps):
            if down.qmap not in cap:
                cap[down.qmap] = down.init_H_data(True)
            cap[down.qmap]["num_total"] += a.numel()
            ext.count_inf_nan(a, cap[down.qmap]["inf_nan"])
            if cap[down.qmap]["first_key"] == down.key:
                finite = torch.isfinite(a).all(dim = 1)
                rw = aff_w[:, e] if aff_w is not None else None
                aa = a
                if not finite.all():
                    aa = a[finite]
                    if rw is not None:
                        rw = rw[finite]
                accumulate_(cap[down.qmap]["H"], aa)
                cap[down.qmap]["count"] += aa.shape[0]
                if rw is not None:
                    hd = cap[down.qmap]
                    if "H_aff" not in hd:
                        hd["H_aff"] = torch.zeros_like(hd["H"])
                        hd["aff_sum"] = torch.zeros((), dtype = torch.float, device = hd["H"].device)
                    rw = rw.to(torch.float).clamp_min(0)
                    routed = rw.nonzero().flatten()
                    if routed.numel():
                        xw = aa[routed] * rw[routed].sqrt().unsqueeze(1).to(aa.dtype)
                        accumulate_(hd["H_aff"], xw)
                        hd["aff_sum"] += rw.sum()


def _assert_capture_matches(ref, got):
    assert sorted(ref["capture"]) == sorted(got["capture"])
    for q, a in ref["capture"].items():
        b = got["capture"][q]
        assert sorted(a.keys()) == sorted(k for k in b if not k.startswith("_")), q
        for f in a:
            if f in ("H", "H_aff"):
                torch.testing.assert_close(b[f], a[f], rtol = 5e-4, atol = 5e-4 * max(1.0, float(a[f].abs().max())))
            elif f == "aff_sum":
                torch.testing.assert_close(b[f], a[f], rtol = 1e-5, atol = 1e-6)
            elif f == "inf_nan":
                assert torch.equal(a[f], b[f]), (q, a[f], b[f])
            else:
                assert int(a[f]) == int(b[f]) if f in ("count", "num_total") else a[f] == b[f], (q, f, a[f], b[f])

    rs, gs = ref["capture_sens"], got["capture_sens"]
    assert sorted(rs) == sorted(gs)
    for k in rs:
        assert int(rs[k]["count"]) == int(gs[k]["count"]), k
    fr, fg = finalize_out_sensitivity(rs), finalize_out_sensitivity(gs)
    for k in fr:
        torch.testing.assert_close(fg[k], fr[k], rtol = 1e-4, atol = 1e-5)


@pytest.mark.parametrize("dtype", [torch.half, torch.float])
@pytest.mark.parametrize("zero_inplace", [False, True])
@torch.inference_mode()
def test_count_inf_nan_rows_kernel(device, dtype, zero_inplace):
    torch.manual_seed(7)
    x = torch.randn((17, 130), dtype = dtype, device = device)
    x[2, 5] = float("inf")
    x[2, 99] = float("-inf")
    x[9, 129] = float("nan")
    x[14, 0] = float("inf")
    x[14, 1] = float("nan")
    x_orig = x.clone()

    inf_nan = torch.zeros((2,), dtype = torch.long, device = device)
    rf = torch.empty((17,), dtype = torch.uint8, device = device)
    bad = torch.zeros((1,), dtype = torch.long, device = device)
    ext.count_inf_nan_rows(x, inf_nan, rf, bad, zero_inplace)

    assert inf_nan.tolist() == [3, 2]
    assert bad.item() == 3
    expected_rf = [0 if r in (2, 9, 14) else 1 for r in range(17)]
    assert rf.tolist() == expected_rf
    if zero_inplace:
        for r in (2, 9, 14):
            assert (x[r] == 0).all()
        for r in range(17):
            if r not in (2, 9, 14):
                assert torch.equal(x[r], x_orig[r])
    else:
        torch.testing.assert_close(x, x_orig, equal_nan = True, rtol = 0, atol = 0)


@pytest.mark.parametrize("n", [64, 96, 256, 300])
@pytest.mark.parametrize("dtype", [torch.half, torch.float])
@torch.inference_mode()
def test_syrk_packed_add_matches_triton(device, n, dtype):
    torch.manual_seed(19 + n)
    x = torch.randn((320, n), dtype = dtype, device = device) * 0.5
    h_triton = torch.zeros((packed_numel(n),), dtype = torch.float, device = device)
    h_cublas = torch.zeros((packed_numel(n),), dtype = torch.float, device = device)
    gram = torch.empty((n, n), dtype = torch.float, device = device)
    accumulate_(h_triton, x)
    ext.syrk_packed_add(h_cublas, x, gram)
    torch.testing.assert_close(unpack(h_cublas, n), unpack(h_triton, n), rtol = 5e-4, atol = 5e-4)


@pytest.mark.parametrize("act,interm_dtype,bias,I", [
    ("silu", torch.half, False, 128),
    ("silu", torch.half, True, 96),         # biased + non-multiple-of-64 intermediate
    ("silu", torch.float, False, 128),      # fp32 intermediate
    ("gelu", torch.half, False, 128),
    ("relu2", torch.half, False, 128),
    ("swiglu_oai", torch.half, True, 128),
    ("swiglu_softcap", torch.half, False, 128),
])
@pytest.mark.parametrize("use_cpp", [True, False])
@torch.inference_mode()
def test_capture_all_experts_parity(tmp_path, device, monkeypatch, act, interm_dtype, bias, I, use_cpp):
    E, H, T = 12, 256, 96
    m = _make_moe(tmp_path, E, H, I, device, act = act, interm_dtype = interm_dtype, bias = bias)
    try:
        g = torch.Generator(device = device).manual_seed(42)
        rows = []
        for r in range(3):
            x = (torch.randn((T, H), device = device, generator = g) * (1 + r)).half()
            if r == 1:
                x[7, 3] = float("inf")
                x[19, 11] = float("nan")
            sw = torch.zeros((T, E), device = device)
            sel = torch.rand((T, E), device = device, generator = g).topk(2, dim = 1).indices
            sw.scatter_(1, sel, torch.rand((T, 2), device = device, generator = g))
            sw[:, [0, 7]] = 0  # never routed
            rows.append((x, sw))

        allsel = torch.arange(E, device = device).view(1, -1).expand(T, -1)
        ref = {"capture": {}, "capture_sens": {}}
        for x, sw in rows:
            _ref_capture_all_experts(m, x, allsel, sw, None, ref)

        assert m._can_capture_cpp(rows[0][0], list(range(E)), None) is True
        if not use_cpp:
            monkeypatch.setattr(m, "_can_capture_cpp", lambda *a, **kw: False)

        got = {"capture": {}, "capture_sens": {}}
        for x, sw in rows:
            m._capture_all_experts(x, allsel, sw, None, got)

        _assert_capture_matches(ref, got)
        assert not any(".experts.0." in k or ".experts.7." in k for k in got["capture_sens"])
    finally:
        m.unload()


@torch.inference_mode()
def test_capture_all_experts_with_affinity_weights(tmp_path, device):
    E, H, I, T = 8, 256, 128, 64
    m = _make_moe(tmp_path, E, H, I, device)
    try:
        g = torch.Generator(device = device).manual_seed(99)
        x = (torch.randn((T, H), device = device, generator = g) * 0.5).half()
        x[5, 2] = float("inf")
        sw = torch.zeros((T, E), device = device)
        sel = torch.rand((T, E), device = device, generator = g).topk(2, dim = 1).indices
        sw.scatter_(1, sel, torch.rand((T, 2), device = device, generator = g))
        allsel = torch.arange(E, device = device).view(1, -1).expand(T, -1)

        ref = {"capture": {}, "capture_sens": {}}
        got = {"capture": {}, "capture_sens": {}}
        _ref_capture_all_experts(m, x, allsel, sw, sw, ref)
        m._capture_all_experts(x, allsel, sw, sw, got)
        _assert_capture_matches(ref, got)
    finally:
        m.unload()


@torch.inference_mode()
def test_capture_all_experts_thread_safe(tmp_path, device):
    """Verify stateless C++ capture runs cleanly from concurrent threads (capture_module_parallel)."""
    E, H, I, T = 8, 256, 128, 64
    m1 = _make_moe(tmp_path / "m1", E, H, I, device)
    m2 = _make_moe(tmp_path / "m2", E, H, I, device)
    try:
        g = torch.Generator(device = device).manual_seed(7)
        x = (torch.randn((T, H), device = device, generator = g) * 0.5).half()
        sw = torch.zeros((T, E), device = device)
        sel = torch.rand((T, E), device = device, generator = g).topk(2, dim = 1).indices
        sw.scatter_(1, sel, torch.rand((T, 2), device = device, generator = g))
        allsel = torch.arange(E, device = device).view(1, -1).expand(T, -1)

        p1 = {"capture": {}, "capture_sens": {}}
        p2 = {"capture": {}, "capture_sens": {}}
        errs = []

        def run(mod, p):
            try:
                with torch.inference_mode():
                    for _ in range(5):
                        mod._capture_all_experts(x, allsel, sw, None, p)
            except Exception as ex:
                errs.append(ex)

        t1 = threading.Thread(target = run, args = (m1, p1))
        t2 = threading.Thread(target = run, args = (m2, p2))
        t1.start(); t2.start()
        t1.join(); t2.join()
        assert not errs, errs
        _assert_capture_matches(p1, p2)
    finally:
        m1.unload()
        m2.unload()
