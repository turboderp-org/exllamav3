"""
ext.hgemm_f16acc (dense fp16 GEMM with fp16 partial accumulation): matches ext.hgemm (fp32 accumulation) to
relative RMS 1e-3 on strided/padded/batched views without touching the padding, is bit-reproducible, selects rows
exactly, rejects unsafe views, and (on GeForce Blackwell, where hgemm_recon/hgemm_batched dispatch to it) is
bit-identical through the dispatching entry points, also under CUDA graph replay.
"""

import os
import subprocess
import sys

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext

pytestmark = [
    pytest.mark.cc(7, 5),
    pytest.mark.skipif(not getattr(ext, "HAS_HGEMM_F16ACC", False), reason = "extension built without hgemm_f16acc"),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("batch,M,N,K", [
    (1, 1, 128, 64), (2, 129, 256, 128), (1, 513, 1024, 1024),
    (1, 1024, 1024, 512), (8, 128, 2048, 2048), (1, 512, 4096, 512),
])
@torch.inference_mode()
def test_f16acc_padded_output(device, dtype, batch, M, N, K):
    torch.manual_seed(12345)
    sa, sb, ldc = M * K + 8, K * N + 8, N + 16
    sc = M * ldc + 2
    a = torch.empty(batch * sa, device = device, dtype = torch.half).as_strided((batch, M, K), (sa, K, 1))
    b = torch.empty(batch * sb, device = device, dtype = torch.half).as_strided((batch, K, N), (sb, N, 1))
    a.normal_(std = 0.25)
    b.normal_(std = 0.25)
    storage = torch.full((batch * sc + 8,), 123, device = device, dtype = dtype)
    c = storage.as_strided((batch, M, N), (sc, ldc, 1))
    mask = torch.zeros_like(storage, dtype = torch.bool)
    mask.as_strided((batch, M, N), (sc, ldc, 1)).fill_(True)
    ext.hgemm_f16acc(a, b, c)
    assert bool((storage[~mask] == 123).all())

    ref = torch.empty((batch, M, N), device = device, dtype = torch.float32)
    for i in range(batch):
        ext.hgemm(a[i], b[i], ref[i])
    relative_rms = ((c.float() - ref).square().mean() / ref.square().mean()).sqrt()
    assert float(relative_rms) < 0.001

    # Identical inputs must produce identical bits, including with reused scratch/output storage.
    before = c.clone()
    ext.hgemm_f16acc(a, b, c)
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    assert torch.equal(c.view(bits), before.view(bits))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@torch.inference_mode()
def test_f16acc_exact_row_selection(device, dtype):
    M, N, K = 129, 256, 128
    a = torch.zeros(M, K, device = device, dtype = torch.half)
    indices = torch.arange(M, device = device) % K
    a[torch.arange(M, device = device), indices] = 1
    b = torch.randn(K, N, device = device, dtype = torch.half)
    c = torch.empty(M, N, device = device, dtype = dtype)
    ext.hgemm_f16acc(a, b, c)
    assert torch.equal(c, b[indices].to(dtype))


@pytest.mark.parametrize("case", ["float_alignment", "half_alignment", "batch_input", "batch_output", "row_overlap", "batch_overlap", "cpu"])
@torch.inference_mode()
def test_f16acc_rejects_unsafe_views(device, case):
    batch, M, N, K = 2, 32, 128, 64
    a = torch.randn(batch, M, K, device = device, dtype = torch.half)
    b = torch.randn(batch, K, N, device = device, dtype = torch.half)
    c = torch.empty(batch, M, N, device = device, dtype = torch.float32)
    if case.endswith("alignment"):
        dtype = torch.float32 if case == "float_alignment" else torch.float16
        c = torch.empty(batch * M * N + 1, device = device, dtype = dtype)[1:].view(batch, M, N)
    elif case == "batch_input":
        a = torch.empty(batch * M * K + 8, device = device, dtype = torch.half).as_strided(a.shape, (M * K + 1, K, 1))
    elif case == "batch_output":
        c = torch.empty(batch * M * N + 8, device = device).as_strided(c.shape, (M * N + 1, N, 1))
    elif case == "row_overlap":
        c = c.as_strided(c.shape, (M * N, N - 2, 1))
    elif case == "batch_overlap":
        c = c.as_strided(c.shape, (0, N, 1))
    else:
        b = b.cpu()
    with pytest.raises(RuntimeError, match = "unsupported"):
        ext.hgemm_f16acc(a, b, c)


@pytest.mark.parametrize("batch,M,N,K", [(1, 512, 4096, 4096), (8, 128, 2048, 2048)])
@pytest.mark.cc(12, 0)
@pytest.mark.cc_max(12, 9)
@torch.inference_mode()
def test_f16acc_dispatch_and_graph(device, batch, M, N, K):
    # The expanded dispatch was tuned for GeForce Blackwell (sm_12x) only
    if not ext.hgemm_f16acc_status(torch.cuda.current_device()):
        pytest.skip("FP16 MMA dispatch is disabled")
    torch.manual_seed(98765)
    shape_a = (M, K) if batch == 1 else (batch, M, K)
    shape_b = (K, N) if batch == 1 else (batch, K, N)
    shape_c = (M, N) if batch == 1 else (batch, M, N)
    a = torch.randn(shape_a, device = device, dtype = torch.half)
    b = torch.randn(shape_b, device = device, dtype = torch.half)
    expected = torch.empty(shape_c, device = device)
    actual = torch.empty_like(expected)
    ext.hgemm_f16acc(a, b, expected)
    run = ext.hgemm_recon if batch == 1 else ext.hgemm_batched
    run(a, b, actual)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(a, b, actual)
    graph.replay()
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def _device_still_works(device):
    # A launch error left pending by the call would surface in the next unrelated launch
    y = torch.ones(4, device = device) * 2
    torch.cuda.synchronize(device)
    assert y.sum().item() == 8


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("batch, M, N, K", [(1, 0, 128, 64), (1, 16, 0, 64), (1, 16, 128, 0), (0, 16, 128, 64),
                                            (2, 16, 128, 0)])
@torch.inference_mode()
def test_empty_f16acc(device, dtype, batch, M, N, K):
    """No batches, rows or columns: a no-op. An empty reduction (K = 0): the product is zero. The dtype and tile
    multiple checks still apply"""
    a = torch.randn((batch, M, K), device = device).half()
    b = torch.randn((batch, K, N), device = device).half()
    c = torch.full((batch, M, N), 3.0, dtype = dtype, device = device)
    ext.hgemm_f16acc(a, b, c)
    torch.cuda.synchronize(device)
    assert (c == (0.0 if K == 0 else 3.0)).all()
    if batch == 1:
        ext.hgemm_f16acc(a[0], b[0], c[0])
    with pytest.raises(RuntimeError, match = "hgemm_f16acc: unsupported"):
        ext.hgemm_f16acc(a.float(), b, c)
    with pytest.raises(RuntimeError, match = "hgemm_f16acc: unsupported"):
        ext.hgemm_f16acc(a[..., :0], torch.empty((batch, 0, 100), dtype = torch.half, device = device),
                         torch.empty((batch, M, 100), dtype = dtype, device = device))
    _device_still_works(device)


@pytest.mark.cc(7, 5)
@pytest.mark.cc_max(7, 5)
@pytest.mark.parametrize("env_mode,expected_status", [(None, 0), ("0", 0), ("1", 1)])
def test_f16acc_sm75_env_and_dispatch_boundary(env_mode, expected_status):
    """
    On Turing (sm_75), hgemm_f16acc defaults to opt-in (auto=0) on both datacenter (T4) and GeForce (2080 Ti).
    With EXL3_HGEMM_F16ACC=1, hgemm_recon dispatches only for batch == 1, M in [96, 128], and single-wave
    Config<64, true> grid (0.5 * SMs <= blocks <= SMs); everything else falls back to cuBLAS (ext.hgemm).
    Each mode runs in a fresh interpreter because g_enabled[device] is cached per process.
    """
    script = r"""
import os, torch
from exllamav3.ext import exllamav3_ext as ext

dev = torch.cuda.current_device()
props = torch.cuda.get_device_properties(dev)
assert (props.major, props.minor) == (7, 5)
status = ext.hgemm_f16acc_status(dev)
expected = int(os.environ["_EXPECTED_STATUS"])
assert status == expected, f"got status={status}, expected={expected}"

sms = props.multi_processor_count
# Single-wave Config<64, true> N % 128 == 0: 4096 (64 blocks) on 68-SM 2080 Ti, 2560 (40 blocks) on 40-SM T4
win_n = 4096 if 64 <= sms <= 128 else ((sms * 64) // 128) * 128
if win_n // 64 * 2 < sms:
    win_n = None
K = 4096
torch.manual_seed(20261220)

def check_case(M, N, expect_f16acc, batched=False):
    if batched:
        a = torch.randn((2, M, K), device="cuda", dtype=torch.half) * 0.25
        b = torch.randn((2, K, N), device="cuda", dtype=torch.half) * 0.25
        c_rec = torch.empty((2, M, N), device="cuda", dtype=torch.half)
        c_f16 = torch.empty_like(c_rec)
        c_ref = torch.empty_like(c_rec)
        ext.hgemm_batched(a, b, c_rec)
        ext.hgemm_f16acc(a, b, c_f16)
        for i in range(2):
            ext.hgemm(a[i], b[i], c_ref[i])
    else:
        a = torch.randn((M, K), device="cuda", dtype=torch.half) * 0.25
        b = torch.randn((K, N), device="cuda", dtype=torch.half) * 0.25
        c_rec = torch.empty((M, N), device="cuda", dtype=torch.half)
        c_f16 = torch.empty_like(c_rec)
        c_ref = torch.empty_like(c_rec)
        ext.hgemm_recon(a, b, c_rec)
        ext.hgemm_f16acc(a, b, c_f16)
        ext.hgemm(a, b, c_ref)
    assert not torch.equal(c_f16.view(torch.int16), c_ref.view(torch.int16)), "non-discriminating fixture"
    if expect_f16acc:
        assert torch.equal(c_rec.view(torch.int16), c_f16.view(torch.int16)), f"expected f16acc for M={M} N={N}"
    else:
        assert torch.equal(c_rec.view(torch.int16), c_ref.view(torch.int16)), f"expected cuBLAS for M={M} N={N}"

if win_n is not None:
    check_case(64, win_n, False)
    check_case(96, win_n, expected == 1)
    check_case(128, win_n, expected == 1)
    check_case(160, win_n, False)
    check_case(512, win_n, False)
    check_case(128, win_n, False, batched=True)

if sms < 64:
    # 64 blocks > 40 SMs on Tesla T4: must fall back even with EXL3_HGEMM_F16ACC=1
    check_case(128, 4096, False)
# Multi-wave N (172 blocks > SMs on both 40-SM T4 and 68-SM 2080 Ti) must fall back
check_case(128, 11008, False)
"""
    import pathlib
    repo_root = str(pathlib.Path(__file__).resolve().parents[3])
    env = os.environ.copy()
    env.pop("EXL3_HGEMM_F16ACC", None)
    env["PYTHONPATH"] = os.pathsep.join([p for p in [repo_root, env.get("PYTHONPATH", "")] if p])
    if env_mode is not None:
        env["EXL3_HGEMM_F16ACC"] = env_mode
    env["_EXPECTED_STATUS"] = str(expected_status)
    res = subprocess.run([sys.executable, "-c", script], env = env, capture_output = True, text = True)
    assert res.returncode == 0, f"env_mode={env_mode} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("counts", [[300], [5, 0, 129, 128, 1, 700], [64] * 9])
@torch.inference_mode()
def test_ragged_matches_per_entry(device, dtype, counts):
    """ext.hgemm_ragged: entries of different row counts, their rows back to back, each against its own matrix,
    in one launch. Every entry must come out as its own product does (the same kernel on its rows alone where
    the device runs the fp16-accumulator kernel, else the cuBLAS product the fallback makes), and rows next to
    an entry's must not leak into it"""
    K, N = 128, 256
    g = torch.Generator().manual_seed(len(counts) * 13 + sum(counts))
    R, B = sum(counts), len(counts)
    a = torch.randn((R, K), generator = g).half().to(device)
    b = (torch.randn((B, K, N), generator = g) * 0.1).half().to(device)
    c = torch.full((R, N), float("nan"), dtype = dtype, device = device)
    ext.hgemm_ragged(a, b, c, counts)
    forced = ext.hgemm_f16acc_status(torch.device(device).index or 0) == 1
    row = 0
    for e, n in enumerate(counts):
        if n:
            ref = torch.empty((n, N), dtype = dtype, device = device)
            (ext.hgemm_f16acc if forced else ext.hgemm)(a[row : row + n].contiguous(), b[e].contiguous(), ref)
            assert torch.equal(c[row : row + n], ref), f"entry {e}"
        row += n


@torch.inference_mode()
def test_ragged_rejects_bad_counts(device):
    a = torch.zeros((10, 64), dtype = torch.half, device = device)
    b = torch.zeros((2, 64, 128), dtype = torch.half, device = device)
    c = torch.zeros((10, 128), dtype = torch.half, device = device)
    for counts in ([4, 5], [10], [11, -1]):
        with pytest.raises(RuntimeError):
            ext.hgemm_ragged(a, b, c, counts)
