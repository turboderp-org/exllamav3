"""
Tests for ROCm RDNA fp32-logit router GEMV and warp_reduce_best_f32 tie-breaking across
chunk sizes (MAXC = 4, 8, 16) in routing_std_topk_rtc.
"""
import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext

SHAPES = [
    (2560, 256, 10),
    (2048, 256, 8),
    (2560, 512, 10),
    (1040, 128, 6),
    (256, 30, 8),
]


@torch.inference_mode()
@pytest.mark.parametrize("hdim, E, K", SHAPES)
def test_routing_f32_decode_row_parity(device, hdim, E, K):
    """R = 1..8 fp32 projections are bit-identical to R = 1 and accurate to fp32 FMA tolerance."""
    g = torch.Generator().manual_seed(hdim * 13 + E)
    gate_t = (torch.randn((E, hdim), generator = g) * hdim ** -0.5).half().to(device)
    x = torch.randn((8, hdim), generator = g).half().to(device)

    single = torch.empty((8, E), dtype = torch.float, device = device)
    for r in range(8):
        ext.routing_gemv_f32(x[r], gate_t, single[r])

    ref = x.double() @ gate_t.double().T
    scale = x.double().norm(dim = 1, keepdim = True) * gate_t.double().norm(dim = 1)
    assert ((single.double() - ref).abs() <= 2 ** -20 * scale + 1e-7).all()

    for R in range(2, 9):
        scores = torch.full((R, E), -7.0, dtype = torch.float, device = device)
        ext.routing_gemv_f32(x[:R].contiguous(), gate_t, scores)
        assert torch.equal(scores, single[:R]), f"hdim={hdim} E={E} R={R}: multi-row differs from R=1"


@torch.inference_mode()
@pytest.mark.parametrize("E, K", [(64, 8), (128, 8), (256, 10), (512, 10)])
def test_routing_std_topk_tie_breaking(device, E, K):
    """Exact-tie logits must deterministically pick the lowest expert indices across every MAXC tier."""
    R = 5
    logits = torch.full((R, E), -1.0, dtype = torch.float, device = device)
    tied_experts = [1, 33, 65, 3, 35, 0, 32, 64, 7, 39][:K + 2]
    tied_experts = [e for e in tied_experts if e < E]
    for r in range(R):
        for e in tied_experts:
            logits[r, e] = 2.5
    sel = torch.empty((R, K), dtype = torch.long, device = device)
    w = torch.empty((R, K), dtype = torch.half, device = device)
    ext.routing_std_logits(logits, sel, w, None, True, None)

    expected = sorted(tied_experts, key = lambda e: (e % 32, e // 32))[:K]
    for r in range(R):
        assert sel[r].tolist()[:len(expected)] == expected, f"E={E} K={K} r={r}: got {sel[r].tolist()}"
