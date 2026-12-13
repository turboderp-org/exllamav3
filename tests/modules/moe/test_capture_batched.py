"""
Batched all-experts calibration capture (BlockSparseMLP._capture_batched) against the per-expert loop of
_capture_all_experts on a synthetic fp16 block-sparse MLP: every counter of the input/down Hessians and of the
output-sensitivity accumulators must match exactly (including a non-finite row and experts no row is routed to),
the sets of entries must match, and the sums must agree to fp16 GEMM rounding.
"""

import pytest
import torch

from exllamav3.modules import block_sparse_mlp as BS
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.mlp import finalize_out_sensitivity
from testlib.checkpoint import module_config

KEY = "model.layers.0.mlp"


def _module(tmp_path, E, H, I, device):
    g = torch.Generator().manual_seed(0)
    t = {f"{KEY}.gate.weight": torch.randn(E, H, generator = g).half() * 0.05}
    for e in range(E):
        t[f"{KEY}.experts.{e}.gate_proj.weight"] = (torch.randn(I, H, generator = g) * 0.05).half()
        t[f"{KEY}.experts.{e}.up_proj.weight"] = (torch.randn(I, H, generator = g) * 0.05).half()
        t[f"{KEY}.experts.{e}.down_proj.weight"] = (torch.randn(H, I, generator = g) * 0.05).half()
    m = BlockSparseMLP(
        config = module_config(t, tmp_path), key = KEY, hidden_size = H, intermediate_size = I, num_experts = E,
        num_experts_per_tok = 2, key_up = "experts.{expert_idx}.up_proj", key_gate = "experts.{expert_idx}.gate_proj",
        key_down = "experts.{expert_idx}.down_proj", key_routing_gate = "gate", qmap = "block.mlp",
        interm_dtype = torch.half, out_dtype = torch.float,
    )
    m.load(device)
    return m


def _capture(m, rows, batched, chunk):
    BS.CAPTURE_BATCHED, BS.CAPTURE_CHUNK = batched, chunk
    BS.clear_capture_stacks()
    params = {"capture": {}, "capture_sens": {}}
    E = m.num_experts
    for x, sw in rows:
        allsel = torch.arange(E, device = x.device).view(1, -1).expand(x.shape[0], -1)
        m._capture_all_experts(x, allsel, sw, None, params)
    BS.clear_capture_stacks()
    return params


@pytest.mark.parametrize("chunk", [32, 5])
def test_capture_batched_matches_loop(tmp_path, chunk):
    device = torch.device("cuda:0")
    E, H, I, T = 16, 256, 128, 96
    m = _module(tmp_path, E, H, I, device)
    g = torch.Generator(device = device).manual_seed(1)
    rows = []
    for r in range(3):
        x = (torch.randn(T, H, device = device, generator = g) * (1 + r)).half()
        if r == 1:
            x[7, 3] = float("inf")                          # dropped (loop) / zeroed (batched) row
        sw = torch.zeros(T, E, device = device)
        sel = torch.rand(T, E, device = device, generator = g).topk(2, dim = 1).indices
        sw.scatter_(1, sel, torch.rand(T, 2, device = device, generator = g))
        sw[:, [0, 9]] = 0                                   # never routed
        rows.append((x, sw))

    saved = BS.CAPTURE_BATCHED, BS.CAPTURE_CHUNK
    taken = []
    orig = m._capture_batched
    m._capture_batched = lambda *a, **k: taken.append(orig(*a, **k)) or taken[-1]
    try:
        ref = _capture(m, rows, False, chunk)
        assert not taken
        out = _capture(m, rows, True, chunk)
        assert taken == [True] * len(rows)                  # the batched path ran (no silent fallback)
    finally:
        BS.CAPTURE_BATCHED, BS.CAPTURE_CHUNK = saved
        m.unload()

    assert sorted(ref["capture"]) == sorted(out["capture"])
    for q, a in ref["capture"].items():
        b = out["capture"][q]
        for f in a:
            if f == "H":
                torch.testing.assert_close(b["H"], a["H"], rtol = 2e-3, atol = 2e-3 * float(a["H"].abs().max()))
            elif f == "inf_nan":
                assert torch.equal(a[f], b[f]), q
            else:
                assert int(a[f]) == int(b[f]) if f in ("count", "num_total") else a[f] == b[f], (q, f)

    rs, os_ = ref["capture_sens"], out["capture_sens"]
    assert sorted(rs) == sorted(os_)
    assert not any(".experts.0." in k or ".experts.9." in k for k in rs)
    for k in rs:
        assert int(rs[k]["count"]) == int(os_[k]["count"]), k
    fr, fo = finalize_out_sensitivity(rs), finalize_out_sensitivity(os_)
    for k in fr:
        torch.testing.assert_close(fo[k], fr[k], rtol = 5e-3, atol = 5e-3 * float(fr[k].abs().max()))


def test_capture_batched_falls_back(tmp_path):
    # aff_w (affinity row weights) is not covered: the loop must run, the batched path must not be entered
    device = torch.device("cuda:0")
    m = _module(tmp_path, 4, 128, 64, device)
    called = []
    orig = m._capture_batched
    m._capture_batched = lambda *a, **k: called.append(1) or orig(*a, **k)
    try:
        x = torch.randn(8, 128, device = device).half()
        allsel = torch.arange(4, device = device).view(1, -1).expand(8, -1)
        params = {"capture": {}, "capture_sens": {}}
        m._capture_all_experts(x, allsel, None, torch.ones(8, 4, device = device), params)
        assert not called and params["capture"]
    finally:
        m.unload()
