"""
Tests for batched MoE affinity Hessians and VRAM-headroom-aware batch sizing (PR #872):
  - accumulate_grouped_ vs accumulate_ parity across dtypes, ragged/empty experts, and repeated calls
  - quantize_gate_up vectorized/sharded Hessian build vs naive reference (gated, non-gated, unrouted)
  - _batch_work_bytes / _dynamic_max_stack headroom bounds across simulated VRAM sizes
  - group_quant_linears stacking of small gate/up pairs under scaled_hessian=True
"""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.conversion import convert_model as cm
from exllamav3.conversion import moe_affinity as ma
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.quant.exl3_lib import quantize as qlib
from exllamav3.modules.quant.exl3_lib.hessian_packed import accumulate_, accumulate_grouped_, packed_numel, unpack


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n", [128, 200])
@torch.inference_mode()
def test_accumulate_grouped_matches_single(device, dtype, n):
    g = torch.Generator(device = device).manual_seed(101 + n)
    counts = [0, 17, 64, 0, 135, 3, 256, 41]
    E = len(counts)
    T = sum(counts)
    x1 = torch.randn((T, n), dtype = torch.float32, device = device, generator = g).to(dtype)
    x2 = torch.randn((T, n), dtype = torch.float32, device = device, generator = g).to(dtype)
    counts_t = torch.tensor(counts, dtype = torch.int64, device = device)
    ends = torch.cumsum(counts_t, dim = 0)
    starts = ends - counts_t

    p_numel = packed_numel(n)
    got = torch.zeros((E, p_numel), dtype = torch.float32, device = device)
    ref = torch.zeros((E, p_numel), dtype = torch.float32, device = device)

    for x in (x1, x2):
        accumulate_grouped_(got, x, starts, ends)
        s = 0
        for e, c in enumerate(counts):
            if c > 0:
                accumulate_(ref[e], x[s : s + c])
            s += c

    tol = 1e-4 if dtype == torch.float32 else 2e-3
    for e in range(E):
        torch.testing.assert_close(unpack(got[e], n), unpack(ref[e], n), rtol = tol, atol = tol)


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("stream_host", [False, True])
@torch.inference_mode()
def test_quantize_gate_up_matches_reference(device, gated, stream_host, monkeypatch):
    torch.manual_seed(7)
    E, n_rows, dim, topk = 6, 128, 64, 2
    eps = 0.05

    if stream_host:
        # Simulate tight VRAM so X streams in chunks from host RAM instead of staging on GPU
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (2 << 30, 24 << 30))

    class FakeMLP(BlockSparseMLP):
        def __init__(self):
            self.key = "layers.0.mlp"
            self.gated = gated
            self.gates = [SimpleNamespace(key = f"g{e}", qmap = "mlp.in") for e in range(E)] if gated else []
            self.ups = [SimpleNamespace(key = f"u{e}", qmap = "mlp.in") for e in range(E)]

        def __iter__(self):
            yield self

    mlp = FakeMLP()
    linears = (mlp.gates + mlp.ups) if gated else list(mlp.ups)

    X = torch.randn((n_rows, dim), dtype = torch.float16)
    # Leave expert 4 completely unrouted (0 hits, psum = 0) to verify shared-H fallback
    S = torch.randint(0, E - 1, (n_rows, topk), dtype = torch.int16)
    S[S == 4] = 0
    W = torch.rand((n_rows, topk), dtype = torch.float32) * 0.5 + 0.1
    psum = torch.zeros(E, dtype = torch.float32)
    psum.scatter_add_(0, S.reshape(-1).long(), W.reshape(-1))
    H_shared_raw = (X.float().T @ X.float()).to(device)
    capture_H = {"mlp.in": {"H": H_shared_raw.clone(), "count": float(n_rows), "packed": False}}
    store = ma.make_store(eps)
    store["layers"][mlp.key] = {
        "x": [X[:64], X[64:]], "sel": [S[:64], S[64:]], "w": [W[:64], W[64:]], "psum": psum, "rows": n_rows,
    }

    captured_H = {}

    def fake_quantize(sub, local):
        for lin in sub:
            captured_H[lin.key] = local[lin.qmap]["H"].float().cpu().clone()

    rem = ma.quantize_gate_up(mlp, linears, capture_H, store, fake_quantize, device, devices = [device])
    assert rem == []
    # Original qmaps must be restored
    assert all(l.qmap == "mlp.in" for l in linears)

    H_sh = (H_shared_raw / n_rows).cpu()
    p_mean = psum / n_rows
    for e in range(E):
        hit = (S == e)
        rows = hit.any(dim = 1).nonzero().flatten()
        if p_mean[e].item() <= 0 or rows.numel() == 0:
            H_ref = H_sh
        else:
            xc = X[rows].float()
            wc = (W[rows] * hit[rows]).sum(dim = 1, keepdim = True).clamp_min(0)
            H_ref = ((xc * wc).T @ xc) / n_rows + (eps * p_mean[e].item()) * H_sh
        torch.testing.assert_close(captured_H[f"u{e}"], H_ref, rtol = 1e-4, atol = 1e-4)
        if gated:
            torch.testing.assert_close(captured_H[f"g{e}"], H_ref, rtol = 1e-4, atol = 1e-4)


def test_dynamic_vram_headroom_caps(monkeypatch):
    def fake_mem(free_gib):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (free_gib << 30, 96 << 30))

    # <= 10 GiB free: stays at conservative floors
    fake_mem(10)
    assert qlib._batch_work_bytes("cuda:0", floor = 128 << 20, cap = 1024 << 20) == (128 << 20)
    assert qlib._batch_work_bytes("cuda:0", floor = 64 << 20, cap = 1024 << 20) == (64 << 20)
    assert cm._dynamic_max_stack(["cuda:0"]) == 16

    # 24 GiB card (~16 GiB free): modest 256 MiB chunk, max_stack stays 16
    fake_mem(16)
    assert qlib._batch_work_bytes("cuda:0", floor = 128 << 20, cap = 1024 << 20) == (256 << 20)
    assert cm._dynamic_max_stack(["cuda:0"]) == 16

    # 32 GiB card (~24 GiB free): 512 MiB chunk, max_stack 32
    fake_mem(24)
    assert qlib._batch_work_bytes("cuda:0", floor = 128 << 20, cap = 1024 << 20) == (512 << 20)
    assert cm._dynamic_max_stack(["cuda:0"]) == 32

    # 96 GiB card (~72 GiB free): full 1 GiB cap, max_stack 64
    fake_mem(72)
    assert qlib._batch_work_bytes("cuda:0", floor = 128 << 20, cap = 1024 << 20) == (1024 << 20)
    assert cm._dynamic_max_stack(["cuda:0"]) == 64


def test_group_quant_linears_scaled_hessian_stacks_pairs():
    linears = []
    strategy = {}
    for e in range(10):
        for p in ("gate", "up"):
            k = f"e{e}.{p}"
            linears.append(SimpleNamespace(key = k, qmap = f"aff{e}", in_features = 512, out_features = 256))
            strategy[k] = 4
    capture_H = {f"aff{e}": {} for e in range(10)}
    groups = cm.group_quant_linears(linears, strategy, capture_H, max_stack = 6, scaled_hessian = True)
    assert [len(g) for g in groups] == [6, 6, 6, 2]
    # Pairs stay together in the same group
    for g in groups:
        for i in range(0, len(g), 2):
            assert g[i].qmap == g[i + 1].qmap


def test_moe_affinity_eps_cli_defaults_and_resume(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    in_dir.mkdir()

    # Default is 0.05
    args = cm.parser.parse_args(["-i", str(in_dir), "-o", str(out_dir), "-w", str(work_dir), "-b", "4"])
    in_args, _, ok, err = cm.prepare(args)
    assert ok, err
    assert in_args["moe_affinity_eps"] == pytest.approx(0.05)

    # Resuming without -mae preserves saved 0.05
    args_r = cm.parser.parse_args(["-w", str(work_dir), "-r"])
    in_args_r, _, ok, err = cm.prepare(args_r)
    assert ok, err
    assert in_args_r["moe_affinity_eps"] == pytest.approx(0.05)

    # Resuming with explicit -mae 0 is rejected (cannot override)
    args_r0 = cm.parser.parse_args(["-w", str(work_dir), "-r", "-mae", "0"])
    with pytest.raises(ValueError, match = "moe_affinity_eps"):
        cm.prepare(args_r0)

    # Explicit -mae 0 disables on a new job
    work_dir2 = tmp_path / "work2"
    args_0 = cm.parser.parse_args(["-i", str(in_dir), "-o", str(out_dir), "-w", str(work_dir2), "-b", "4", "-mae", "0"])
    in_args_0, _, ok, err = cm.prepare(args_0)
    assert ok, err
    assert in_args_0["moe_affinity_eps"] == 0.0

    # Negative value rejected
    work_dir3 = tmp_path / "work3"
    args_neg = cm.parser.parse_args(["-i", str(in_dir), "-o", str(out_dir), "-w", str(work_dir3), "-b", "4", "-mae", "-0.01"])
    _, _, ok, err = cm.prepare(args_neg)
    assert not ok
    assert "moe_affinity_eps" in err
