"""
Unified EXL3 GEMM/GEMV contract validation and all-backend verification (eager + Graph replay).

Uses ext.exl3_gemm_list_backends, ext.exl3_gemm_run_backend, and ext.exl3_gemm_test_graph_replay
to exercise EVERY eligible backend (including RTC exl3_gemv and exl3_gemv_int8 sq/coop variants)
independently of autotuner selection, both eagerly and inside captured/replayed CUDA Graphs with
parameter patching.
"""

import numpy as np
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from testlib import trellis as tref
from testlib.env import is_rocm
from testlib.exl3 import generator, rand_scale


def _make_problem(m, k, n, K, cb, fp32, seed, device):
    g = generator(seed)
    p = tref.random_packed((k // 16) * (n // 16), K, np.random.default_rng(seed)).reshape(k // 16, n // 16, -1)
    suh = rand_scale(k, g)
    svh = rand_scale(n, g)
    A = (torch.randn(m, k, generator = g) * 0.5).half()
    ref = tref.linear(A, p, suh, svh, K, cb)
    tr = torch.from_numpy(p.copy()).to(device)
    Ad = A.to(device)
    suhd = suh.to(device)
    svhd = svh.to(device)
    A_had = torch.empty_like(Ad)
    C = torch.empty((m, n), dtype = torch.float if fp32 else torch.half, device = device)
    return Ad, tr, C, suhd, A_had, svhd, ref


def _check_acc(C, ref, backend):
    e = C.cpu().double() - ref
    rel_rms = (e.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    rel_max = (e.abs().max() / ref.abs().max()).item()
    # Plain int8 quantization adds ~0.8-1.2% RMS activation noise; residual & fp16/fp32 are ~1e-3
    if backend in ("gemv_int8_sq", "gemv_int8_coop"):
        assert rel_rms < 2.0e-2, f"{backend}: rel_rms={rel_rms:.4e}, rel_max={rel_max:.4e}"
    else:
        assert rel_rms < 2.5e-3 and rel_max < 5.0e-3, f"{backend}: rel_rms={rel_rms:.4e}, rel_max={rel_max:.4e}"


@torch.inference_mode()
def test_gemm_contract_rejects_invalid_inputs(device):
    m, k, n, K = 2, 256, 256, 4
    A = torch.randn((m, k), dtype = torch.half, device = device)
    B = torch.zeros((k // 16, n // 16, 16 * K), dtype = torch.int16, device = device)
    C = torch.empty((m, n), dtype = torch.half, device = device)
    suh = torch.ones(k, dtype = torch.half, device = device)
    svh = torch.ones(n, dtype = torch.half, device = device)
    A_had = torch.empty_like(A)

    # Non-contiguous A, B, C
    A_nc = torch.randn((k, m), dtype = torch.half, device = device).t()
    assert not A_nc.is_contiguous()
    with pytest.raises(RuntimeError, match = "A must be contiguous"):
        ext.exl3_gemm(A_nc, B, C, suh, A_had, svh, 0, False, True, 0)

    B_nc = torch.zeros((k // 16, n // 16, 16 * K + 2), dtype = torch.int16, device = device)[:, :, :-2]
    assert not B_nc.is_contiguous()
    with pytest.raises(RuntimeError, match = "B must be contiguous"):
        ext.exl3_gemm(A, B_nc, C, suh, A_had, svh, 0, False, True, 0)

    C_nc = torch.empty((n, m), dtype = torch.half, device = device).t()
    assert not C_nc.is_contiguous()
    with pytest.raises(RuntimeError, match = "C must be contiguous"):
        ext.exl3_gemm(A, B, C_nc, suh, A_had, svh, 0, False, True, 0)

    # suh without A_had, undersized A_had, mismatched suh/svh length
    with pytest.raises(RuntimeError, match = "A_had must be supplied"):
        ext.exl3_gemm(A, B, C, suh, None, svh, 0, False, True, 0)

    with pytest.raises(RuntimeError, match = "A_had numel"):
        ext.exl3_gemm(A, B, C, suh, torch.empty((1, k), dtype = torch.half, device = device), svh, 0, False, True, 0)

    with pytest.raises(RuntimeError, match = "suh numel"):
        ext.exl3_gemm(A, B, C, torch.ones(k - 16, dtype = torch.half, device = device), A_had, svh, 0, False, True, 0)

    with pytest.raises(RuntimeError, match = "svh numel"):
        ext.exl3_gemm(A, B, C, suh, A_had, torch.ones(n + 16, dtype = torch.half, device = device), 0, False, True, 0)

    # Unknown backend
    with pytest.raises(RuntimeError, match = "unknown backend"):
        ext.exl3_gemm_run_backend("nonexistent_backend", A, B, C, suh, A_had, svh, False, True)


@pytest.mark.parametrize("K, cb, m, k, n, fp32", [
    (4,   "mul1",  1, 512, 512, False),
    (3,   "mul1",  1, 512, 512, True),
    (2.5, "mul1",  1, 512, 512, False),
    (1.5, "mul1",  1, 512, 512, True),
    (7,   "mul1",  1, 512, 512, False),
    (4,   "3inst", 2, 512, 512, False),
    (2,   "mcg",   3, 512, 512, True),
])
@torch.inference_mode()
def test_all_eligible_backends_eager_and_graph(device, K, cb, m, k, n, fp32):
    A0, B0, C0, suh0, A_had0, svh0, ref0 = _make_problem(m, k, n, K, cb, fp32, seed = 100 + int(K * 10) + m, device = device)
    A1, B1, C1, suh1, A_had1, svh1, ref1 = _make_problem(m, k, n, K, cb, fp32, seed = 900 + int(K * 10) + m, device = device)
    mcg, mul1 = (cb == "mcg"), (cb == "mul1")

    backends = ext.exl3_gemm_list_backends(A0, B0, C0, suh0, A_had0, svh0, mcg, mul1)
    assert "gemm_regular" in backends
    if not is_rocm() and mul1 and m == 1:
        assert "gemv_int8_coop" in backends
        assert "gemv_int8_coop_res" in backends
        if K <= 6:
            assert "gemv_int8_sq" in backends
            assert "gemv_int8_sq_res" in backends

    for backend in backends + ["auto"]:
        # 1. Eager run
        C0.fill_(7.0)
        ext.exl3_gemm_run_backend(backend, A0, B0, C0, suh0, A_had0, svh0, mcg, mul1)
        torch.cuda.synchronize(device)
        _check_acc(C0, ref0, backend)

        # 2. Graph capture on (A0, B0, C0, ...) + param-patched replay on (A1, B1, C1, ...)
        C0_snap = C0.clone()
        C1.fill_(-5.0)
        ext.exl3_gemm_test_graph_replay(
            backend,
            A0, B0, C0, suh0, A_had0, svh0,
            A1, B1, C1, suh1, A_had1, svh1,
            mcg, mul1,
        )
        torch.cuda.synchronize(device)
        _check_acc(C1, ref1, backend)
        assert torch.equal(C0, C0_snap), f"{backend}: graph replay wrote to original C0 instead of patched C1"


@torch.inference_mode()
def test_int8_sq_and_coop_interleaved_workspace_safety(device):
    """
    Alternating gemv_int8_sq and gemv_int8_coop must never corrupt the coop grid barrier
    inside the shared workspace, across both odd/even sync counts and multiple shapes.
    """
    if is_rocm():
        pytest.skip("gemv_int8_sq / gemv_int8_coop are CUDA-only backends")
    p1 = _make_problem(1, 512, 512, 4, "mul1", False, seed = 11, device = device)
    p2 = _make_problem(1, 1024, 512, 7, "mul1", True, seed = 22, device = device)
    p3 = _make_problem(2, 512, 512, 3, "mul1", False, seed = 33, device = device)

    for _ in range(4):
        for p, backend in (
            (p1, "gemv_int8_sq"),
            (p2, "gemv_int8_coop"),
            (p1, "gemv_int8_sq_res"),
            (p3, "gemv_int8_coop_res"),
            (p3, "gemv_int8_sq"),
            (p1, "gemv_int8_coop"),
        ):
            A, B, C, suh, A_had, svh, ref = p
            C.zero_()
            ext.exl3_gemm_run_backend(backend, A, B, C, suh, A_had, svh, False, True)
            torch.cuda.synchronize(device)
            _check_acc(C, ref, backend)
