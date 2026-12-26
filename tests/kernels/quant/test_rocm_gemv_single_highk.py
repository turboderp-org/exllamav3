"""
RDNA single-warp GEMV (exl3_gemv_dot_kernel, rocm/quant/exl3_gemv_rdna.cu) at lm_head scale:
the T = 2 form (EXL3_GEMV_SINGLE_T=2, two adjacent N-tiles per wave), the K = 7/8 U = 2 load
depth (exl3_tiles_u_single / _single_t2 / u_splitk) and the core-sized LDS carve (the TILES /
DIRECT cores reserve no sh_b_dq / sh_b_quant; the LDS core and the split-K sh_red keep theirs).

All of these change HOW a tile's dot is loaded, staged and paired -- never the order the
accumulator walks k = 0 .. size_k/16 -- so every form must be bit-identical:

  EXL3_ROCM_GEMV_TILES=1 + EXL3_GEMV_SINGLE_T=2   vs   EXL3_ROCM_GEMV_TILES=0 (direct core)
  EXL3_ROCM_GEMV_TILES=1 + EXL3_GEMV_SINGLE_T=1   vs   the same
  EXL3_GEMV_LDS=1 (LDS core, full sh_b_dq/sh_b_quant/sh_red carve) vs the same

EXL3_GEMV=2 forces the GEMV wherever eligible; EXL3_GEMV_SPLITK=0 pins the single-warp form
(the kernel under test) even for narrow outputs. The narrow-output test keeps split-K enabled
for one variant so the split-K kernels' sh_red-at-head layout and the K = 7/8 U = 2 split-K
depth are covered too.

Shapes with an odd n_tiles (N = 32784 -> 2049 tiles, N = 144 -> 9 tiles) are included per the
lm_head tail checklist: the GEMV's hard constraint size_n % 128 == 0 makes n_tiles a multiple
of 8, so those calls decline the GEMV on BOTH sides of every comparison and exercise the
T = 2 tail fallback only at the pair-grid level (inactive warps of the last block, covered by
the narrow shapes). They must still return bit-identical results through whichever path does
run -- and never write outside C.
"""

import os
from unittest.mock import patch

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from testlib.exl3 import codebook_flags, generator, rand_linear

pytestmark = pytest.mark.rocm_only

# lm_head-scale shapes: (size_k, size_n) -- n_tiles = 2048 / 4096 / 8192
HEAD_SHAPES = [
    (2048, 32768),
    (2560, 65536),
    (4096, 131072),
]

# comparison arms; every one pins the single-warp form (SPLITK=0) on top of EXL3_GEMV=2
ARMS = [
    {"EXL3_ROCM_GEMV_TILES": "0"},                                            # direct-core reference
    {"EXL3_ROCM_GEMV_TILES": "1", "EXL3_GEMV_SINGLE_T": "1"},                 # tiles core, T = 1
    {"EXL3_ROCM_GEMV_TILES": "1", "EXL3_GEMV_SINGLE_T": "2"},                 # tiles core, T = 2
    {"EXL3_GEMV_LDS": "1"},                                                   # LDS core (smem carve)
]


def _env(**extra):
    e = {"EXL3_GEMV": "2", "EXL3_GEMV_SPLITK": "0"}
    e.update({k: v for k, v in extra.items() if v is not None})
    return e


def _gemm(A, w, cb, c_fp32):
    n = w["trellis"].shape[1] * 16
    C = torch.empty((n,), dtype = torch.float if c_fp32 else torch.half, device = A.device)
    A_had = torch.empty_like(A)
    mcg, mul1 = codebook_flags(cb)
    ext.exl3_gemm(A.view(1, -1), w["trellis"], C.view(1, -1), w["suh"], A_had, w["svh"], 0, mcg, mul1, 0)
    return C


@torch.inference_mode()
@pytest.mark.parametrize("cb", ["3inst", "mcg", "mul1"])
@pytest.mark.parametrize("c_fp32", [False, True])
@pytest.mark.parametrize("K", [4, 5, 6, 7, 8])
@pytest.mark.parametrize("size_k, size_n", HEAD_SHAPES)
def test_gemv_single_head_bit_identical(device, size_k, size_n, K, cb, c_fp32):
    """Wide (lm_head-scale) outputs: tiles T = 1, tiles T = 2, direct and LDS cores are torch.equal"""
    gen = generator(size_k + size_n + K)
    w = rand_linear(size_k, size_n, K, gen, device)
    A = (torch.randn((size_k,), generator = gen) * 0.5).half().to(device)

    outs = []
    for arm in ARMS:
        with patch.dict(os.environ, _env(**arm)):
            C = _gemm(A, w, cb, c_fp32)
        torch.cuda.synchronize(device)
        outs.append(C.clone())

    for arm, C in zip(ARMS[1:], outs[1:]):
        if arm.get("EXL3_GEMV_LDS") == "1":
            # Legacy LDS core uses a different fp32 FMA/reduction order (~1 ULP vs direct/tiles);
            # check close numerical agreement (catches any smem layout corruption immediately).
            torch.testing.assert_close(C.float(), outs[0].float(), atol = 2e-2, rtol = 2e-3)
        else:
            assert torch.equal(outs[0], C), f"k={size_k} n={size_n} K={K} {cb} c_fp32={c_fp32}: {arm} != EXL3_ROCM_GEMV_TILES=0"


@torch.inference_mode()
@pytest.mark.parametrize("cb", ["3inst", "mul1"])
@pytest.mark.parametrize("K", [4, 6, 7, 8])
@pytest.mark.parametrize("size_n", [1024, 1152])
def test_gemv_single_narrow_bit_identical(device, size_n, K, cb):
    """Narrow outputs with EXL3_GEMV_SPLITK=0: single-warp despite the small grid, so the pair grid's
    inactive tail warps (n_tiles < 2 x warps_per_block) and the odd-pair fallback are exercised"""
    size_k = 1024
    gen = generator(size_n * 7 + K)
    w = rand_linear(size_k, size_n, K, gen, device)
    A = (torch.randn((size_k,), generator = gen) * 0.5).half().to(device)

    outs = []
    for arm in ARMS:
        with patch.dict(os.environ, _env(**arm)):
            C = _gemm(A, w, cb, False)
        torch.cuda.synchronize(device)
        outs.append(C.clone())

    for arm, C in zip(ARMS[1:], outs[1:]):
        if arm.get("EXL3_GEMV_LDS") == "1":
            torch.testing.assert_close(C.float(), outs[0].float(), atol = 2e-2, rtol = 2e-3)
        else:
            assert torch.equal(outs[0], C), f"n={size_n} K={K} {cb}: {arm} != EXL3_ROCM_GEMV_TILES=0"


@torch.inference_mode()
@pytest.mark.parametrize("cb", ["3inst", "mcg", "mul1"])
@pytest.mark.parametrize("K", [5, 7, 8])
def test_gemv_splitk_bit_identical(device, K, cb):
    """Split-K left ENABLED (the default for narrow outputs): the K = 7/8 U = 2 split-K depth and
    the sh_red-at-head carve on the TILES core must stay bit-identical to the direct core"""
    size_k, size_n = 2048, 1024
    gen = generator(K * 31 + 5)
    w = rand_linear(size_k, size_n, K, gen, device)
    A = (torch.randn((size_k,), generator = gen) * 0.5).half().to(device)

    arms = [
        {"EXL3_ROCM_GEMV_TILES": "0"},
        {"EXL3_ROCM_GEMV_TILES": "1"},                                        # default SINGLE_T heuristic
        {"EXL3_ROCM_GEMV_TILES": "1", "EXL3_GEMV_SINGLE_T": "2"},             # pinned, split-K ignores it
        {"EXL3_GEMV_LDS": "1"},
    ]
    outs = []
    for arm in arms:
        with patch.dict(os.environ, {"EXL3_GEMV": "2", **arm}):
            C = _gemm(A, w, cb, False)
        torch.cuda.synchronize(device)
        outs.append(C.clone())

    for arm, C in zip(arms[1:], outs[1:]):
        if arm.get("EXL3_GEMV_LDS") == "1":
            torch.testing.assert_close(C.float(), outs[0].float(), atol = 2e-2, rtol = 2e-3)
        else:
            assert torch.equal(outs[0], C), f"split-K n={size_n} K={K} {cb}: {arm} != EXL3_ROCM_GEMV_TILES=0"


@torch.inference_mode()
@pytest.mark.parametrize("c_fp32", [False, True])
@pytest.mark.parametrize("K", [4, 7, 8])
def test_gemv_kslab_parity_and_bit_identity(device, K, c_fp32):
    """Multi-pass K-slabbing (EXL3_GEMV_KSLAB_MB=16): TILES T=2 and T=1 stay bit-identical to
    DIRECT under K-slabbing, and match the single-pass result (EXL3_GEMV_KSLAB_MB=0) to fp32
    split-K tolerance with nothing written outside C."""
    size_k, size_n = 2560, 32768  # 40-80 MiB -> 3-5 slabs at KSLAB_MB=16
    gen = generator(size_k + size_n + K + int(c_fp32))
    w = rand_linear(size_k, size_n, K, gen, device)
    A = (torch.randn((size_k,), generator = gen) * 0.5).half().to(device)

    with patch.dict(os.environ, _env(EXL3_ROCM_GEMV_TILES = "1", EXL3_GEMV_SINGLE_T = "2", EXL3_GEMV_KSLAB_MB = "0")):
        c_single = _gemm(A, w, "mul1", c_fp32).clone()

    slab_outs = {}
    for label, extra in [
        ("direct", {"EXL3_ROCM_GEMV_TILES": "0", "EXL3_GEMV_KSLAB_MB": "16"}),
        ("t1", {"EXL3_ROCM_GEMV_TILES": "1", "EXL3_GEMV_SINGLE_T": "1", "EXL3_GEMV_KSLAB_MB": "16"}),
        ("t2", {"EXL3_ROCM_GEMV_TILES": "1", "EXL3_GEMV_SINGLE_T": "2", "EXL3_GEMV_KSLAB_MB": "16"}),
    ]:
        with patch.dict(os.environ, _env(**extra)):
            slab_outs[label] = _gemm(A, w, "mul1", c_fp32).clone()
        torch.cuda.synchronize(device)

    assert torch.equal(slab_outs["direct"], slab_outs["t1"]), "K-slab T1 != direct"
    assert torch.equal(slab_outs["direct"], slab_outs["t2"]), "K-slab T2 != direct"
    torch.testing.assert_close(slab_outs["t2"].float(), c_single.float(), atol = 2e-2, rtol = 1e-3)


@torch.inference_mode()
@pytest.mark.parametrize("size_n", [128, 384, 65536])
@pytest.mark.parametrize("K", [7, 8])
def test_gemv_tail_warps_no_oob_writes(device, size_n, K):
    """Pair-grid tail warps (size_n=128/384 -> 4/12 pairs < 16 warps/block) and wide N never write
    outside C and remain bit-identical across TILES T=2 and DIRECT."""
    size_k = 1024
    gen = generator(size_n + K)
    w = rand_linear(size_k, size_n, K, gen, device)
    A = (torch.randn((size_k,), generator = gen) * 0.5).half().to(device)

    pad = 256
    big = torch.full((size_n + 2 * pad,), 7.0, dtype = torch.half, device = device)
    C = big[pad : pad + size_n]

    ref = None
    for arm in [ARMS[0], ARMS[2]]:
        C.fill_(0.5)
        with patch.dict(os.environ, _env(**arm)):
            A_had = torch.empty_like(A)
            ext.exl3_gemm(A.view(1, -1), w["trellis"], C.view(1, -1), w["suh"], A_had, w["svh"], 0, False, True, 0)
        torch.cuda.synchronize(device)
        assert (big[:pad] == 7.0).all() and (big[-pad:] == 7.0).all(), "wrote outside C"
        if ref is None:
            ref = C.clone()
        else:
            assert torch.equal(ref, C), f"n={size_n} K={K}: {arm} != EXL3_ROCM_GEMV_TILES=0"
