"""
Parity and dispatch regression checks for block-packed Hessian accumulation (hessian_packed.py).

Covers:
- Datacenter Blackwell (sm_100 / sm_103) single-stage pipelining selection (_num_stages == 1) while
  keeping _NUM_STAGES (3) on other CUDA architectures and ROCm.
- GPU parity of accumulate_ across both even and odd ceil(T / 32) token counts (catching the Triton
  sm_100/sm_103 tcgen05/TMEM miscompilation where conditional re-zeroing inside scf.if double-counted
  the final <=64 rows on even ceil(T / 32)) and masked non-finite rows.
"""

import pytest
import torch

from exllamav3.modules.quant.exl3_lib import hessian_packed as hp
from exllamav3.util import backend


@pytest.mark.nogpu
@pytest.mark.parametrize("cap, rocm, expected", [
    ((10, 0), False, 1),
    ((10, 3), False, 1),
    ((12, 0), False, hp._NUM_STAGES),
    ((9, 0), False, hp._NUM_STAGES),
    ((8, 0), False, hp._NUM_STAGES),
    ((10, 3), True, hp._NUM_STAGES),  # ROCm gfx1030 reports (10, 3) via HIP; compute_capability returns (0, 0)
])
def test_num_stages_selection(monkeypatch, cap, rocm, expected):
    monkeypatch.setattr(backend, "ROCM", rocm)
    monkeypatch.setattr(backend, "_cc_cache", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: cap)
    assert hp._num_stages(torch.device("cuda:0")) == expected


@pytest.mark.parametrize("T", [1, 32, 47, 64, 95, 255, 1024])
@pytest.mark.parametrize("n", [64, 200])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
@torch.inference_mode()
def test_accumulate_even_and_odd_k_blocks(device, T, n, dtype):
    gen = torch.Generator(device = "cpu").manual_seed(1234 + T * 31 + n)
    x = (torch.randn((T, n), generator = gen, dtype = torch.float32) + 0.25).to(dtype = dtype, device = device)

    packed = torch.zeros(hp.packed_numel(n), dtype = torch.float32, device = device)
    hp.accumulate_(packed, x)

    xf = x.double()
    ref = (xf.T @ xf).float()
    got = hp.unpack(packed, n)
    rel_l2 = (got - ref).norm() / ref.norm().clamp_min(1e-12)
    assert float(rel_l2) < 1e-4, f"T={T} n={n} dtype={dtype} rel_l2={float(rel_l2):.3e}"
    atol = 5e-4 * max(1.0, float(ref.abs().max()))
    torch.testing.assert_close(got, ref, rtol = 5e-4, atol = atol)
    torch.testing.assert_close(packed, hp.pack(ref), rtol = 5e-4, atol = atol)


@pytest.mark.parametrize("n", [64, 200])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
@torch.inference_mode()
def test_accumulate_multi_call_and_empty(device, n, dtype):
    gen = torch.Generator(device = "cpu").manual_seed(4321 + n)
    x1 = torch.randn((48, n), generator = gen, dtype = dtype).to(device)
    x2 = torch.randn((19, n), generator = gen, dtype = dtype).to(device)

    packed = torch.zeros(hp.packed_numel(n), dtype = torch.float32, device = device)
    hp.accumulate_(packed, x1)
    hp.accumulate_(packed, x2)
    hp.accumulate_(packed, x1[:0])

    ref = (x1.double().T @ x1.double() + x2.double().T @ x2.double()).float()
    torch.testing.assert_close(hp.unpack(packed, n), ref, rtol = 5e-4, atol = 5e-4)
    torch.testing.assert_close(packed, hp.pack(ref), rtol = 5e-4, atol = 5e-4)


@pytest.mark.parametrize("T", [64, 95])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.uint8])
@torch.inference_mode()
def test_accumulate_row_mask_skips_non_finite(device, T, dtype, mask_dtype):
    n = 96
    gen = torch.Generator(device = "cpu").manual_seed(5678 + T)
    x = torch.randn((T, n), generator = gen, dtype = dtype).to(device)
    x[2, 5] = float("inf")
    x[7, 0] = float("-inf")
    x[15, n - 1] = float("nan")
    x[T - 1, 3] = float("nan")
    x_orig = x.clone()

    keep = torch.ones((T,), dtype = torch.bool, device = device)
    keep[[2, 7, 15, 20, T - 1]] = False
    row_mask = keep if mask_dtype == torch.bool else keep.to(torch.uint8)

    packed = torch.zeros(hp.packed_numel(n), dtype = torch.float32, device = device)
    hp.accumulate_(packed, x, row_mask = row_mask)

    ref = (x[keep].double().T @ x[keep].double()).float()
    assert torch.isfinite(packed).all()
    torch.testing.assert_close(hp.unpack(packed, n), ref, rtol = 5e-4, atol = 5e-4)
    torch.testing.assert_close(packed, hp.pack(ref), rtol = 5e-4, atol = 5e-4)
    torch.testing.assert_close(x, x_orig, equal_nan = True, rtol = 0, atol = 0)

    # All-masked batch with inf/nan rows must leave packed unchanged and finite
    before = packed.clone()
    hp.accumulate_(packed, x, row_mask = torch.zeros((T,), dtype = mask_dtype, device = device))
    torch.testing.assert_close(packed, before, rtol = 0, atol = 0)
