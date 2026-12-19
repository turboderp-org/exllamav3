"""
Bit-identity and correctness of the RDNA tiles-core decoders at K = 5..8.

The tiles core (rocm/quant/exl3_gemv_tiles_rdna.cuh) decodes a lane's eight 16-bit
windows from three consecutive dwords using 32-bit v_alignbit_b32 / v_lshrrev_b32
(and HI=true op_sel for K = 8); the direct core (EXL3_ROCM_GEMV_TILES=0) decodes the
same windows through dq_dispatch (quant/exl3_dq.cuh). Both cores share the exact same
lane mapping, fdot2 accumulation order, and codebook hash, so EXL3_ROCM_GEMV_TILES=1
must match EXL3_ROCM_GEMV_TILES=0 bit-for-bit (torch.equal) across exl3_gemm (single-
warp, split-K, and multi-row) and exl3_mgemm.

The same shared bit-window extractor (exl3_dq_tile_decode_impl) also drives the RDNA
pipelined MoE mainloops (exl3_moe_inner_rdna.cuh for K = 5..8 fp16 and
exl3_moe_inner_i8_rdna.cuh for K = 5 mul1 INT8 WMMA), which are verified below against
the independent reconstruct+matmul reference.
"""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.util.backend import gfx_arch
from testlib.env import is_rocm
from testlib.exl3 import codebook_flags, generator, linear_ref, rand_experts, rand_linear
from testlib.moe import contiguous_layout, expert_mlp_ref, expert_ptr_tables, experts_to, moe_buffers

pytestmark = pytest.mark.skipif(not is_rocm(), reason="RDNA tiles core: ROCm only")

HIGH_K = (5, 6, 7, 8)


def _weights(K, cb, k, n, seed):
    gen = generator(seed)
    w = rand_linear(k, n, K, gen)
    A = (torch.randn((8, k), generator=gen) * 0.5).half()
    return w, A


@pytest.mark.parametrize("K", HIGH_K)
@pytest.mark.parametrize("cb", ["3inst", "mcg", "mul1"])
@pytest.mark.parametrize(
    "m, k, n",
    [
        (1, 256, 512),
        (2, 512, 512),
        (5, 512, 1024),
        (7, 2048, 512),
        (1, 2048, 16384),  # single-warp head path
    ],
)
@torch.inference_mode()
def test_gemm_tiles_bit_identical_to_direct(device, monkeypatch, K, cb, m, k, n):
    w, A = _weights(K, cb, k, n, K * 100 + m)
    mcg, mul1 = codebook_flags(cb)
    Ad = A[:m].contiguous().to(device)
    trellis = w["trellis"].to(device)
    suh = w["suh"].to(device)
    svh = w["svh"].to(device)
    A_had = torch.empty_like(Ad)

    def run(tiles_val):
        monkeypatch.setenv("EXL3_ROCM_GEMV_TILES", tiles_val)
        C = torch.empty((m, n), dtype=torch.float16, device=device)
        ext.exl3_gemm(Ad, trellis, C, suh, A_had, svh, 0, mcg, mul1, 0)
        torch.cuda.synchronize()
        return C

    on = run("1")
    off = run("0")
    assert torch.equal(on, off), (
        f"K={K} {cb} m={m} k={k} n={n}: tiles core differs from direct core in "
        f"{int((on != off).sum())} of {on.numel()} outputs, "
        f"max diff {(on.float() - off.float()).abs().max().item():.3e}"
    )


@pytest.mark.parametrize("K", HIGH_K)
@pytest.mark.parametrize("cb", ["mcg", "mul1"])
@pytest.mark.parametrize("m, k, n, slices", [(1, 256, 512, 1), (5, 512, 1024, 4), (7, 512, 2048, 2)])
@torch.inference_mode()
def test_mgemm_tiles_bit_identical_to_direct(device, monkeypatch, K, cb, m, k, n, slices):
    w, A = _weights(K, cb, k, n, K * 100 + m)
    mcg, mul1 = codebook_flags(cb)
    Ad = A[:m].contiguous().to(device)
    trellis = w["trellis"].to(device)
    suh = w["suh"].to(device)
    svh = w["svh"].to(device)
    W = n // slices
    Bs = [trellis[:, i * W // 16 : (i + 1) * W // 16, :].contiguous() for i in range(slices)]
    svs = [svh[i * W : (i + 1) * W].contiguous() for i in range(slices)]
    ptrs = lambda ts: torch.tensor([t.data_ptr() for t in ts], dtype=torch.long, device=device)
    b_ptrs = ptrs(Bs)
    suh_ptrs = ptrs([suh] * slices)
    svh_ptrs = ptrs(svs)
    a_had = torch.empty((slices, m, k), dtype=torch.half, device=device)

    def run(tiles_val):
        monkeypatch.setenv("EXL3_ROCM_GEMV_TILES", tiles_val)
        out = torch.empty((slices, m, W), dtype=torch.half, device=device)
        ext.exl3_mgemm(
            Ad.view(1, m, -1), b_ptrs, out, suh_ptrs, a_had, svh_ptrs,
            None, None, K, -1, mcg, mul1, -1, -1, 0, 1, None, None,
        )
        torch.cuda.synchronize()
        return out

    on = run("1")
    off = run("0")
    assert torch.equal(on, off), (
        f"K={K} {cb} mgemm m={m} k={k} n={n} slices={slices}: "
        f"{int((on != off).sum())} of {on.numel()} outputs differ"
    )


@pytest.mark.parametrize("K", HIGH_K)
@pytest.mark.parametrize("cb", ["3inst", "mcg", "mul1"])
@pytest.mark.parametrize("m", [1, 8])
@torch.inference_mode()
def test_gemm_matches_reconstruct_reference(device, monkeypatch, K, cb, m):
    """Tiles core against independent reconstruct+matmul reference (fp16 accumulation noise only)."""
    monkeypatch.setenv("EXL3_ROCM_GEMV_TILES", "1")
    k, n = 512, 512
    w, A = _weights(K, cb, k, n, K * 7 + m)
    mcg, mul1 = codebook_flags(cb)
    Ad = A[:m].contiguous().to(device)
    trellis = w["trellis"].to(device)
    suh = w["suh"].to(device)
    svh = w["svh"].to(device)
    C = torch.empty((m, n), dtype=torch.float16, device=device)
    ext.exl3_gemm(Ad, trellis, C, suh, torch.empty_like(Ad), svh, 0, mcg, mul1, 0)
    ref = linear_ref(Ad, trellis, suh, svh, K, cb)
    rel = ((C.float() - ref.float()).pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt()).item()
    assert rel < 0.02, f"K={K} {cb} m={m}: relative RMS {rel:.4e}"


@pytest.mark.parametrize("K", HIGH_K)
@pytest.mark.parametrize("cb", ["mcg", "mul1"])
@torch.inference_mode()
def test_moe_pipe_fp16_high_k(device, monkeypatch, K, cb):
    """RDNA pipelined FP16 MoE mainloop (exl3_moe_inner_rdna.cuh) at K = 5..8."""
    monkeypatch.setenv("EXL3_ROCM_MOE_INT8", "0")
    mcg, mul1 = codebook_flags(cb)
    Hd, Id, cap = 256, 256, 128
    counts = [16, 32, 48]
    E2 = len(counts)
    gen = torch.Generator().manual_seed(300 + K)
    ex = experts_to(rand_experts(E2, Hd, Id, K, gen), device)
    tabs = expert_ptr_tables(ex, device)
    A = sum(counts)
    y = (torch.randn((A, Hd), generator=gen) * 0.05).half().to(device)
    ws = (torch.rand((A,), generator=gen) * 0.5 + 0.5).half().to(device)
    tok, ec, starts = contiguous_layout(counts, device)
    bufs = moe_buffers(Hd, Id, cap, device)

    def run():
        out = torch.zeros((A, Hd), dtype=torch.float, device=device)
        scratch = torch.full((A, Hd), float("nan"), dtype=torch.float, device=device)
        base = starts.clone()
        ext.exl3_moe(
            y, out, ec, tok, ws, *bufs, 0, K, K, K,
            *tabs["g"], *tabs["u"], *tabs["d"],
            mcg, mul1, mcg, mul1, mcg, mul1,
            0.0, 0.0, -1, scratch, base, 1, cap, 64, None,
        )
        torch.cuda.synchronize()
        return scratch

    d1, d2 = run(), run()
    assert torch.equal(d1, d2), f"K={K} {cb} FP16 MoE pipe is not bit-reproducible"
    ref = torch.empty((A, Hd), dtype=torch.float, device=device)
    for e in range(E2):
        s = int(starts[e])
        rows = slice(s, s + counts[e])
        ref[rows] = expert_mlp_ref(ex, e, y[rows], K, K, codebook=cb) * ws[rows].float().unsqueeze(1)
    rel_rms = (d1 - ref).pow(2).mean().sqrt().item() / ref.pow(2).mean().sqrt().item()
    assert rel_rms < 0.005, f"K={K} {cb} FP16 MoE pipe rel_rms={rel_rms:.5f}"


@torch.inference_mode()
def test_moe_pipe_int8_k5(device, monkeypatch):
    """RDNA pipelined INT8 WMMA MoE mainloop (exl3_moe_inner_i8_rdna.cuh) at K = 5, mul1."""
    if not gfx_arch(device).startswith(("gfx11", "gfx12")):
        pytest.skip("INT8 WMMA MoE requires gfx11/gfx12")
    monkeypatch.setenv("EXL3_ROCM_MOE_INT8", "1")
    monkeypatch.setenv("EXL3_ROCM_MOE_INT8_MIN_ROWS", "1")
    K = 5
    Hd, Id, cap = 256, 256, 128
    counts = [16, 32, 48]
    E2 = len(counts)
    gen = torch.Generator().manual_seed(705)
    ex = experts_to(rand_experts(E2, Hd, Id, K, gen), device)
    tabs = expert_ptr_tables(ex, device)
    A = sum(counts)
    y = (torch.randn((A, Hd), generator=gen) * 0.05).half().to(device)
    ws = (torch.rand((A,), generator=gen) * 0.5 + 0.5).half().to(device)
    tok, ec, starts = contiguous_layout(counts, device)
    bufs = moe_buffers(Hd, Id, cap, device)

    def run():
        out = torch.zeros((A, Hd), dtype=torch.float, device=device)
        scratch = torch.full((A, Hd), float("nan"), dtype=torch.float, device=device)
        base = starts.clone()
        ext.exl3_moe(
            y, out, ec, tok, ws, *bufs, 0, K, K, K,
            *tabs["g"], *tabs["u"], *tabs["d"],
            False, True, False, True, False, True,
            0.0, 0.0, -1, scratch, base, 1, cap, 64, None,
        )
        torch.cuda.synchronize()
        return scratch

    d1, d2 = run(), run()
    assert torch.equal(d1, d2), "K=5 INT8 MoE pipe is not bit-reproducible"
    ref = torch.empty((A, Hd), dtype=torch.float, device=device)
    for e in range(E2):
        s = int(starts[e])
        rows = slice(s, s + counts[e])
        ref[rows] = expert_mlp_ref(ex, e, y[rows], K, K) * ws[rows].float().unsqueeze(1)
    rel_rms = (d1 - ref).pow(2).mean().sqrt().item() / ref.pow(2).mean().sqrt().item()
    assert rel_rms <= 0.025, f"K=5 INT8 MoE pipe rel_rms={rel_rms:.5f}"
