"""Regression test for the c_fp32 == false branch of the final MoE reduction
(exl3_gemm_kernel.cuh, L361-L372): accumulating half expert outputs with __hadd
overflows to inf on a finite final sum when a running partial sum crosses 65504.
"""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext


def _ptrs(ts, device):
    return torch.tensor([t.data_ptr() for t in ts], dtype=torch.long, device=device)


@torch.inference_mode()
def test_mgemm_weighted_reduction_no_intermediate_fp16_overflow(device):
    """Four weighted slots share one expert; weights [+k, +k, -(k-1000), -(k-1000)]
    make the partial sum at j=1 exceed the FP16 range while every slot output and
    the FP32 final sum stay finite. The old half accumulator overflows to inf;
    accumulating in float does not.
    """
    k, n, bits, m, slots = 256, 256, 4, 1, 4
    g = torch.Generator().manual_seed(100)
    B = torch.randint(-32768, 32767, (k // 16, n // 16, 16 * bits),
                      dtype=torch.int16, generator=g).to(device)
    suh = torch.randn(k, generator=g).sign().half().to(device)
    svh = torch.randn(n, generator=g).sign().half().to(device)
    x = (torch.randn(1, m, k, device=device) * 0.5).half()
    a_had = torch.empty((slots, m, k), dtype=torch.half, device=device)
    indices = torch.zeros((1, slots), dtype=torch.long, device=device)
    w = 2500.0
    weights = torch.tensor([[w, w, -(w - 1000.0), -(w - 1000.0)]],
                           dtype=torch.half, device=device)

    # Reference: FP32 weighted sum of the per-slot half outputs, rounded once to half
    c_slot = torch.empty((slots, m, n), dtype=torch.half, device=device)
    ext.exl3_mgemm(x, _ptrs([B] * slots, device), c_slot, _ptrs([suh] * slots, device),
                   a_had, _ptrs([svh] * slots, device), indices, None, float(bits),
                   -1, False, True, -1, -1, 0, 1)
    torch.cuda.synchronize(device)
    w_half = weights[0].float()
    ref = (c_slot[0].float() * w_half[0] + c_slot[1].float() * w_half[1]
           + c_slot[2].float() * w_half[2] + c_slot[3].float() * w_half[3]).half()
    assert torch.isfinite(ref).all(), "test setup: reference must be finite"

    # Weighted reduction exercises the patched final-reduction branch
    C = torch.empty((slots, m, n), dtype=torch.half, device=device)
    ext.exl3_mgemm(x, _ptrs([B] * slots, device), C, _ptrs([suh] * slots, device),
                   a_had, _ptrs([svh] * slots, device), indices, weights, float(bits),
                   -1, False, True, -1, -1, 0, 1)
    torch.cuda.synchronize(device)
    out = C[0]

    assert torch.isfinite(out).all(), (
        f"intermediate FP16 overflow: {(~torch.isfinite(out)).sum().item()}/{out.numel()} non-finite"
    )
    # Weight is applied inside the kernel's output scale before the final hadamard/round,
    # so allow fp16 rounding noise against the post-hoc weighted reference
    rel = ((out.float() - ref.float()).square().mean().sqrt()
           / ref.float().square().mean().sqrt()).item()
    assert rel < 2e-3, f"relative RMS error {rel:.4e}"
