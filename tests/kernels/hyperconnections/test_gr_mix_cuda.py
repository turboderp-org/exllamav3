"""Parity, non-aliasing, and multi-geometry tests for sm_80+ CUDA gr_mix."""
import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules import gated_residual_triton as grt

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.cc(8, 0),
]


def _require_gr_mix_cuda():
    if not getattr(ext, "HAS_GR_MIX_CUDA", False):
        pytest.skip("exllamav3_ext built without HAS_GR_MIX_CUDA")


@pytest.mark.parametrize("H, D, RANK", [(4, 2048, 256), (4, 1024, 128), (2, 2048, 256)])
@pytest.mark.parametrize("R", [9, 16, 32, 64, 256])
@pytest.mark.parametrize("has_apply", [False, True])
@pytest.mark.parametrize("use_combine", [True, False])
def test_gr_mix_cuda_parity_and_nonaliasing(device, H, D, RANK, R, has_apply, use_combine, monkeypatch):
    _require_gr_mix_cuda()
    eps = 1e-6
    M_cur = RANK + (H if use_combine else 0)
    Mpad = ((RANK + H + 63) // 64) * 64
    torch.manual_seed(R + H * 100 + int(has_apply))
    s0 = torch.randn((R, H, D), device = device, dtype = torch.float32) * 3.0
    w_h = torch.randn((H, D), device = device, dtype = torch.half) * 0.5 + 1.0
    proj_h = torch.randn((Mpad, H * D), device = device, dtype = torch.half) * 0.02
    upx_h = torch.randn((H, D // 4, RANK, 4), device = device, dtype = torch.half) * 0.05
    y_prev = torch.randn((R, D), device = device, dtype = torch.half) * 0.5 if has_apply else None
    post_prev = torch.rand((R, H), device = device, dtype = torch.float32) * 2.0 if has_apply else None

    monkeypatch.setattr(grt, "_GR_CUDA_ENABLE", False)
    s_ref = s0.clone()
    if H == 4:
        p_ref, m_ref = grt.gr_mix_triton(
            s_ref, w_h, proj_h, upx_h, eps, RANK, M_cur, use_combine, y_prev, post_prev
        )
    else:
        if has_apply:
            s_ref = s_ref + post_prev.unsqueeze(-1) * y_prev.float().unsqueeze(1)
        rmr = torch.rsqrt(s_ref.pow(2).mean(-1, keepdim = True) + eps)
        xw = s_ref * rmr * w_h.float().unsqueeze(0)
        dm = (xw.reshape(R, H * D) @ proj_h[:M_cur].float().T) / H
        t = torch.nn.functional.silu(dm[:, :RANK])
        p_ref = 2.0 * torch.sigmoid(dm[:, RANK:RANK + H]) if use_combine else None
        up_t = upx_h.permute(0, 2, 1, 3).reshape(H, RANK, D).float()
        g = torch.einsum("rk,hkd->rhd", t, up_t)
        m_ref = (torch.sigmoid(g) * xw).mean(dim = 1).half()

    monkeypatch.setattr(grt, "_GR_CUDA_ENABLE", True)
    s_cu = s0.clone()
    p_cu, m_cu = grt.gr_mix_triton(
        s_cu, w_h, proj_h, upx_h, eps, RANK, M_cur, use_combine, y_prev, post_prev
    )
    s_cu2 = s0.clone()
    p_cu2, m_cu2 = grt.gr_mix_triton(
        s_cu2, w_h, proj_h, upx_h, eps, RANK, M_cur, use_combine, y_prev, post_prev
    )
    assert m_cu.data_ptr() != m_cu2.data_ptr(), "mixed aliased across calls"
    if use_combine:
        assert p_cu.data_ptr() != p_cu2.data_ptr(), "post aliased across calls"

    assert (s_ref - s_cu).abs().max().item() < 1e-5
    assert (m_ref.float() - m_cu.float()).abs().max().item() < 5e-3
    if use_combine:
        assert (p_ref - p_cu).abs().max().item() < 5e-3


def test_gr_mix_cuda_two_geometries_same_device(device, monkeypatch):
    """Interleave two modules of different (H, D, RANK, R) on one device and verify non-interference."""
    _require_gr_mix_cuda()
    monkeypatch.setattr(grt, "_GR_CUDA_ENABLE", True)
    eps = 1e-6

    def make_inputs(R, H, D, RANK, seed):
        torch.manual_seed(seed)
        M = RANK + H
        Mpad = ((M + 63) // 64) * 64
        return (
            torch.randn((R, H, D), device = device, dtype = torch.float32) * 2.0,
            torch.randn((H, D), device = device, dtype = torch.half) * 0.5 + 1.0,
            torch.randn((Mpad, H * D), device = device, dtype = torch.half) * 0.02,
            torch.randn((H, D // 4, RANK, 4), device = device, dtype = torch.half) * 0.05,
            RANK, M,
        )

    a = make_inputs(32, 4, 2048, 256, 1)
    b = make_inputs(64, 4, 1024, 128, 2)

    pa1, ma1 = grt.gr_mix_triton(a[0].clone(), a[1], a[2], a[3], eps, a[4], a[5], True)
    pb1, mb1 = grt.gr_mix_triton(b[0].clone(), b[1], b[2], b[3], eps, b[4], b[5], True)
    pa2, ma2 = grt.gr_mix_triton(a[0].clone(), a[1], a[2], a[3], eps, a[4], a[5], True)
    pb2, mb2 = grt.gr_mix_triton(b[0].clone(), b[1], b[2], b[3], eps, b[4], b[5], True)

    assert torch.equal(pa1, pa2) and torch.equal(ma1, ma2)
    assert torch.equal(pb1, pb2) and torch.equal(mb1, mb2)
    assert ma1.data_ptr() != mb1.data_ptr() and ma1.data_ptr() != ma2.data_ptr()
