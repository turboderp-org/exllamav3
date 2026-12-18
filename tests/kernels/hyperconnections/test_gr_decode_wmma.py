"""
Parity, determinism, and env-toggle tests for decode GatedResidual (gr_mix, R = 1..8),
covering both the ROCm R=1 tiled path and the RDNA WMMA / CUDA MMA decode path (EXL3_GR_DECODE_MMA).
"""
import os
import subprocess
import sys
import tempfile
import pytest
import torch
import exllamav3
from exllamav3.ext import exllamav3_ext as ext


def _gr_mix_ref(streams, wstreams, fn, upt, w, eps, has_post, y_prev, post_prev):
    R, H, D = streams.shape
    LR = upt.shape[2]
    s = streams.double().clone()
    if y_prev is not None:
        s = s + post_prev.double().unsqueeze(-1) * y_prev.double().unsqueeze(1)
    rmr = torch.rsqrt(s.pow(2).mean(dim = -1, keepdim = True) + eps)
    if wstreams is not None and y_prev is None:
        xw = wstreams.double() * rmr
    else:
        xw = s * rmr * w.double().view(1, H, D)
    M = fn.shape[0]
    dm = (xw.reshape(R, H * D) @ fn.double().T) / H
    t = torch.nn.functional.silu(dm[:, :LR])
    post = 2.0 * torch.sigmoid(dm[:, LR:LR + H]) if has_post else None
    up_t = upt.permute(0, 2, 1, 3).reshape(H, LR, D).double()
    g = torch.einsum("rk,hkd->rhd", t, up_t)
    mixed = (torch.sigmoid(g) * xw).mean(dim = 1)
    return s, post, mixed


@torch.inference_mode()
@pytest.mark.parametrize("D, LR", [(2048, 128), (2560, 320), (1024, 64)])
@pytest.mark.parametrize("R", [1, 2, 3, 5, 7, 8])
@pytest.mark.parametrize("fold_apply", [False, True])
@pytest.mark.parametrize("half_out", [True, False])
def test_gr_decode_parity_and_determinism(device, D, LR, R, fold_apply, half_out):
    """gr_mix decode (R = 1..8) matches fp64 reference and is bit-deterministic across repeated calls."""
    H = 4
    M = LR + H
    eps = 1e-6
    g = torch.Generator().manual_seed(D + LR * 7 + R * 31 + int(fold_apply) * 3 + int(half_out))
    s0 = (torch.randn((R, H, D), generator = g) * 0.5).float().to(device)
    fn = (torch.randn((M, H * D), generator = g) * 0.02).half().to(device)
    upt = (torch.randn((H, D // 4, LR, 4), generator = g) * 0.05).half().to(device)
    w = (1.0 + 0.1 * torch.randn((H * D,), generator = g)).half().to(device)
    y_prev = (torch.randn((R, D), generator = g) * 0.2).half().to(device) if fold_apply else None
    post_prev = (torch.randn((R, H), generator = g) * 0.5).float().to(device) if fold_apply else None

    s_ref, p_ref, m_ref = _gr_mix_ref(s0, None, fn, upt, w, eps, True, y_prev, post_prev)

    def run_once():
        s = s0.clone()
        dots = torch.empty((R, M + 1, H), dtype = torch.float, device = device)
        post = torch.empty((R, H), dtype = torch.float, device = device)
        mixed = torch.empty((R, D), dtype = torch.half if half_out else torch.float, device = device)
        ext.gr_mix(s, None, fn, upt, w, eps, dots, post, mixed, y_prev, post_prev)
        return s, post, mixed

    s1, p1, m1 = run_once()
    s2, p2, m2 = run_once()

    assert torch.equal(s1, s2), "streams not deterministic"
    assert torch.equal(p1, p2), "post not deterministic"
    assert torch.equal(m1, m2), "mixed not deterministic"

    assert (s1.double() - s_ref).abs().max().item() < 1e-5
    assert (p1.double() - p_ref).abs().max().item() < 2e-3
    assert (m1.double() - m_ref).abs().max().item() < 3e-3


@torch.inference_mode()
@pytest.mark.parametrize("R", [1, 2, 7])
@pytest.mark.parametrize("y_float", [False, True])
@pytest.mark.parametrize("has_post", [True, False])
def test_gr_decode_modes(device, R, y_float, has_post):
    """Verify float y_prev, post=None, and pre-weighted wstreams paths on decode gr_mix."""
    H, D, LR = 4, 2048, 128
    M = LR + (H if has_post else 0)
    eps = 1e-6
    g = torch.Generator().manual_seed(R * 17 + int(y_float) * 5 + int(has_post))
    s0 = (torch.randn((R, H, D), generator = g) * 0.5).float().to(device)
    fn = (torch.randn((M, H * D), generator = g) * 0.02).half().to(device)
    upt = (torch.randn((H, D // 4, LR, 4), generator = g) * 0.05).half().to(device)
    w = (1.0 + 0.1 * torch.randn((H * D,), generator = g)).half().to(device)

    # 1. Folded apply with float or half y_prev
    y_prev = (torch.randn((R, D), generator = g) * 0.2).to(torch.float if y_float else torch.half).to(device)
    post_prev = (torch.randn((R, H), generator = g) * 0.5).float().to(device)
    s_ref, p_ref, m_ref = _gr_mix_ref(s0, None, fn, upt, w, eps, has_post, y_prev, post_prev)

    s = s0.clone()
    dots = torch.empty((R, M + 1, H), dtype = torch.float, device = device)
    post = torch.empty((R, H), dtype = torch.float, device = device) if has_post else None
    mixed = torch.empty((R, D), dtype = torch.half, device = device)
    ext.gr_mix(s, None, fn, upt, w, eps, dots, post, mixed, y_prev, post_prev)
    assert (s.double() - s_ref).abs().max().item() < 1e-5
    if has_post:
        assert (post.double() - p_ref).abs().max().item() < 2e-3
    assert (mixed.double() - m_ref).abs().max().item() < 3e-3

    # 2. Pre-weighted wstreams (no fold)
    ws = (s0 * w.float().view(1, H, D)).contiguous()
    _, p_ref2, m_ref2 = _gr_mix_ref(s0, ws, fn, upt, w, eps, has_post, None, None)
    s2 = s0.clone()
    post2 = torch.empty((R, H), dtype = torch.float, device = device) if has_post else None
    mixed2 = torch.empty((R, D), dtype = torch.half, device = device)
    ext.gr_mix(s2, ws, fn, upt, w, eps, dots, post2, mixed2, None, None)
    assert torch.equal(s2, s0)
    if has_post:
        assert (post2.double() - p_ref2).abs().max().item() < 2e-3
    assert (mixed2.double() - m_ref2).abs().max().item() < 3e-3


@pytest.mark.rocm_only
@torch.inference_mode()
def test_rocm_gr_decode_wmma_vs_scalar(device):
    """Compare EXL3_GR_DECODE_MMA=2 vs EXL3_GR_DECODE_MMA=0: R=1 is bit-identical, R>=2 matches within fp16 MMA tol."""
    props = torch.cuda.get_device_properties(device)
    if props.major < 11 or props.warp_size != 32:
        pytest.skip("RDNA3+ wave32 GPU required for WMMA decode path")

    script = """
import sys, torch
sys.path.insert(0, sys.argv[2])
from exllamav3.ext import exllamav3_ext as ext
dev = "cuda:0"
out = {}
for D, LR in [(2048, 128), (2560, 320)]:
    H = 4
    M = LR + H
    g = torch.Generator().manual_seed(D + LR)
    fn = (torch.randn((M, H * D), generator = g) * 0.02).half().to(dev)
    upt = (torch.randn((H, D // 4, LR, 4), generator = g) * 0.05).half().to(dev)
    w = (1.0 + 0.1 * torch.randn((H * D,), generator = g)).half().to(dev)
    for R in (1, 2, 3, 5, 7, 8):
        s = (torch.randn((R, H, D), generator = g) * 0.5).float().to(dev)
        y_prev = (torch.randn((R, D), generator = g) * 0.2).half().to(dev)
        post_prev = (torch.randn((R, H), generator = g) * 0.5).float().to(dev)
        dots = torch.empty((R, M + 1, H), dtype = torch.float, device = dev)
        post = torch.empty((R, H), dtype = torch.float, device = dev)
        mixed = torch.empty((R, D), dtype = torch.half, device = dev)
        ext.gr_mix(s, None, fn, upt, w, 1e-6, dots, post, mixed, y_prev, post_prev)
        out[(D, LR, R)] = (s.cpu(), post.cpu(), mixed.cpu())
torch.save(out, sys.argv[1])
"""
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(exllamav3.__file__)))
    with tempfile.TemporaryDirectory() as td:
        p0 = os.path.join(td, "m0.pt")
        p2 = os.path.join(td, "m2.pt")
        for val, path in (("0", p0), ("2", p2)):
            env = os.environ.copy()
            env["EXL3_GR_DECODE_MMA"] = val
            subprocess.run([sys.executable, "-c", script, path, pkg_root], env = env, check = True)
        r0 = torch.load(p0, weights_only = True)
        r2 = torch.load(p2, weights_only = True)
        for key in r0:
            D, LR, R = key
            s0, post0, mix0 = r0[key]
            s2, post2, mix2 = r2[key]
            assert torch.equal(s0, s2), f"{key}: streams differ"
            if R == 1:
                assert torch.equal(post0, post2), f"{key}: R=1 post differs"
                assert torch.equal(mix0, mix2), f"{key}: R=1 mixed differs"
            else:
                assert (post0 - post2).abs().max().item() < 1e-3, f"{key}: post diff"
                assert (mix0.float() - mix2.float()).abs().max().item() < 2e-3, f"{key}: mixed diff"
