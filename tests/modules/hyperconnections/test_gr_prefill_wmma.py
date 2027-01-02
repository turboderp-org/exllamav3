"""
ROCm RDNA WMMA prefill GatedResidual path (EXL3_GR_PREFILL_MMA, hc_mix.cu): gr_mix_norm_apply +
fp16 GEMM + gr_mix_silu_post + gr_mix_gate_upx (native 16x16x16 WMMA, reads upx_h (H, D/4, RANK, 4)
directly without the Triton path's per-call permute copy). Must match an fp32 reference and the
Triton prefill path (EXL3_GR_PREFILL_MMA=0) to fp16-WMMA tolerance over the whole prefill row range,
including multi-slab chunks (R > 1024), odd tails, both combine modes, fp16/fp32 y_prev, in-place s3
updates with huge activations (fp16 overflow guard: xw carries rms-scale / H), and the env toggle.
"""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
import exllamav3.modules.gated_residual_triton as grt

pytestmark = [
    pytest.mark.rocm_only,
    pytest.mark.skipif(not getattr(ext, "HAS_GR_MIX_ROCM", False),
                       reason = "build without the ROCm gr_mix kernels"),
]

H = 4
EPS = 1e-6


def _rdna_wave32(device):
    props = torch.cuda.get_device_properties(device)
    return int(props.major) >= 11 and int(getattr(props, "warp_size", 64)) == 32


def _make(device, R, D, rank, seed, s_scale = 0.5, use_combine = True, y_float = False, y_prev_on = True):
    g = torch.Generator().manual_seed(seed)
    M = rank + (H if use_combine else 0)
    s3 = (torch.randn((R, H, D), generator = g) * s_scale).float().to(device)
    w_h = (1.0 + 0.1 * torch.randn((H, D), generator = g)).half().to(device)
    proj_h = (torch.randn((M, H * D), generator = g) * (1.0 / (H * D) ** 0.5)).half().to(device)
    upx_h = (torch.randn((H, D // 4, rank, 4), generator = g) * (4.0 / rank ** 0.5)).half().to(device)
    if y_prev_on:
        y_prev = (torch.randn((R, D), generator = g) * 0.2).to(torch.float if y_float else torch.half).to(device)
        post_prev = (torch.randn((R, H), generator = g) * 0.5).float().to(device)
    else:
        y_prev, post_prev = None, None
    return s3, w_h, proj_h, upx_h, M, y_prev, post_prev


def _run(s3, w_h, proj_h, upx_h, rank, M, use_combine, y_prev, post_prev):
    s = s3.clone()
    with torch.no_grad():
        post, mixed = grt.gr_mix_triton(s, w_h, proj_h, upx_h, EPS, rank, M, use_combine, y_prev, post_prev)
    return s, (post.clone() if post is not None else None), mixed.clone()


def _ref(s3, w_h, proj_h, upx_h, rank, M, use_combine, y_prev, post_prev):
    R, _, D = s3.shape
    s = s3.double().clone()
    if y_prev is not None:
        s = s + post_prev.double().unsqueeze(-1) * y_prev.double().view(R, 1, D)
    rmr = torch.rsqrt(s.pow(2).mean(dim = -1, keepdim = True) + EPS)
    xw = s * rmr * w_h.double().view(1, H, D)
    dm = (xw.reshape(R, H * D) @ proj_h[:M].double().t()) / H
    t = torch.nn.functional.silu(dm[:, :rank]).half().double()  # t is held in fp16 by both paths
    post = 2.0 * torch.sigmoid(dm[:, rank:rank + H]) if use_combine else None
    up_t = upx_h.permute(0, 2, 1, 3).reshape(H, rank, D).double()
    g = torch.einsum("rk,hkd->rhd", t, up_t)
    mixed = (torch.sigmoid(g) * xw).mean(dim = 1)
    return s, post, mixed.float()


def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()


@pytest.mark.parametrize("D, rank", [(2048, 128), (2560, 256)])
@pytest.mark.parametrize("R", [9, 15, 16, 17, 32, 63, 64, 128, 256, 513, 1024, 2561])
@torch.inference_mode()
def test_gr_prefill_wmma_matches_reference_and_triton(device, D, rank, R, monkeypatch):
    """EXL3_GR_PREFILL_MMA=1 matches the fp32 reference and the Triton path, incl. multi-slab R > 1024."""
    if not _rdna_wave32(device):
        pytest.skip("RDNA3+ wave32 GPU required for the WMMA prefill path")
    monkeypatch.setenv("EXL3_GR_PREFILL_MMA", "1")
    s3, w_h, proj_h, upx_h, M, y_prev, post_prev = _make(device, R, D, rank, seed = R * 13 + D)
    use_combine = True

    s_mma, post_mma, mixed_mma = _run(s3, w_h, proj_h, upx_h, rank, M, use_combine, y_prev, post_prev)
    monkeypatch.setenv("EXL3_GR_PREFILL_MMA", "0")
    s_tri, post_tri, mixed_tri = _run(s3, w_h, proj_h, upx_h, rank, M, use_combine, y_prev, post_prev)

    s_ref, post_ref, mixed_ref = _ref(s3, w_h, proj_h, upx_h, rank, M, use_combine, y_prev, post_prev)

    assert rel(s_mma, s_ref) < 1e-5, "in-place s3 update (folded y_prev) off"
    assert rel(s_tri, s_ref) < 1e-5
    assert rel(mixed_mma, mixed_ref) < 5e-3, "WMMA mixed vs fp32 reference"
    assert rel(mixed_tri, mixed_ref) < 5e-3, "Triton mixed vs fp32 reference"
    assert rel(mixed_mma, mixed_tri) < 2e-3, "WMMA vs Triton"
    assert rel(post_mma, post_ref) < 2e-3, "post vs fp32 reference"
    assert rel(post_mma, post_tri) < 1e-3, "WMMA vs Triton post"


@pytest.mark.parametrize("R", [9, 17, 256, 2561])
@pytest.mark.parametrize("y_float", [False, True])
@pytest.mark.parametrize("use_combine", [True, False])
@torch.inference_mode()
def test_gr_prefill_wmma_modes(device, R, y_float, use_combine, monkeypatch):
    """fp16 and fp32 y_prev (in-place folded apply) and with/without combine outputs."""
    if not _rdna_wave32(device):
        pytest.skip("RDNA3+ wave32 GPU required for the WMMA prefill path")
    monkeypatch.setenv("EXL3_GR_PREFILL_MMA", "1")
    D, rank = 2560, 256
    s3, w_h, proj_h, upx_h, M, y_prev, post_prev = _make(
        device, R, D, rank, seed = R + int(y_float) * 7 + int(use_combine) * 3,
        use_combine = use_combine, y_float = y_float)

    s_m, post_m, mixed_m = _run(s3, w_h, proj_h, upx_h, rank, M, use_combine, y_prev, post_prev)
    s_ref, post_ref, mixed_ref = _ref(s3, w_h, proj_h, upx_h, rank, M, use_combine, y_prev, post_prev)

    assert rel(s_m, s_ref) < 1e-5
    assert rel(mixed_m, mixed_ref) < 5e-3
    if use_combine:
        assert post_m is not None and rel(post_m, post_ref) < 2e-3
    else:
        assert post_m is None

    # No y_prev at all (s3 left untouched)
    s_m2, _, mixed_m2 = _run(s3, w_h, proj_h, upx_h, rank, M, use_combine, None, None)
    s_ref2, _, mixed_ref2 = _ref(s3, w_h, proj_h, upx_h, rank, M, use_combine, None, None)
    assert torch.equal(s_m2, s3), "s3 must stay untouched without y_prev"
    assert rel(mixed_m2, mixed_ref2) < 5e-3


@torch.inference_mode()
def test_gr_prefill_wmma_big_activations(device, monkeypatch):
    """s3 in the +-1e4 range must not overflow the fp16 xw / dm (xw carries rms-scale / H)."""
    if not _rdna_wave32(device):
        pytest.skip("RDNA3+ wave32 GPU required for the WMMA prefill path")
    monkeypatch.setenv("EXL3_GR_PREFILL_MMA", "1")
    D, rank, R = 2048, 128, 128
    s3, w_h, proj_h, upx_h, M, y_prev, post_prev = _make(device, R, D, rank, seed = 99, s_scale = 1e4)
    s3.copy_((torch.rand_like(s3) * 2.0 - 1.0) * 1e4)  # uniform +-1e4, sign mix
    y_prev.copy_((torch.rand_like(y_prev.float()) * 2.0 - 1.0).half())

    s_m, post_m, mixed_m = _run(s3, w_h, proj_h, upx_h, rank, M, True, y_prev, post_prev)
    s_ref, post_ref, mixed_ref = _ref(s3, w_h, proj_h, upx_h, rank, M, True, y_prev, post_prev)

    assert not torch.isnan(mixed_m).any() and torch.isfinite(mixed_m).all()
    assert rel(s_m, s_ref) < 1e-5
    assert rel(mixed_m, mixed_ref) < 5e-3
    assert rel(post_m, post_ref) < 2e-3


@torch.inference_mode()
def test_gr_prefill_wmma_env_toggle_and_determinism(device, monkeypatch):
    """env=0 -> Triton (dispatch helper declines), env=1 -> WMMA kernels; results bit-stable per path."""
    if not _rdna_wave32(device):
        pytest.skip("RDNA3+ wave32 GPU required for the WMMA prefill path")
    D, rank, R = 2560, 256, 128
    s3, w_h, proj_h, upx_h, M, y_prev, post_prev = _make(device, R, D, rank, seed = 5)

    monkeypatch.setenv("EXL3_GR_PREFILL_MMA", "0")
    assert grt._try_gr_mix_rocm(s3.clone(), w_h, proj_h, upx_h, EPS, rank, M, True, y_prev, post_prev) is None, \
        "EXL3_GR_PREFILL_MMA=0 must fall back to Triton"

    monkeypatch.setenv("EXL3_GR_PREFILL_MMA", "1")
    s_probe = s3.clone()
    res = grt._try_gr_mix_rocm(s_probe, w_h, proj_h, upx_h, EPS, rank, M, True, y_prev, post_prev)
    assert res is not None and res[0].shape == (R, H) and res[1].shape == (R, D)

    # Auto mode (unset env var): enabled on gfx12+, declined on gfx11
    monkeypatch.delenv("EXL3_GR_PREFILL_MMA", raising = False)
    major = int(torch.cuda.get_device_properties(device).major)
    res_auto = grt._try_gr_mix_rocm(s3.clone(), w_h, proj_h, upx_h, EPS, rank, M, True, y_prev, post_prev)
    if major >= 12:
        assert res_auto is not None, "unset EXL3_GR_PREFILL_MMA must auto-enable on gfx12+"
    else:
        assert res_auto is None, "unset EXL3_GR_PREFILL_MMA must stay opt-in on gfx11"

    # Bit-determinism of the WMMA path across repeated calls (fixed order, no atomics)
    monkeypatch.setenv("EXL3_GR_PREFILL_MMA", "1")
    a_s, a_p, a_m = _run(s3, w_h, proj_h, upx_h, rank, M, True, y_prev, post_prev)
    b_s, b_p, b_m = _run(s3, w_h, proj_h, upx_h, rank, M, True, y_prev, post_prev)
    assert torch.equal(a_s, b_s) and torch.equal(a_p, b_p) and torch.equal(a_m, b_m)


@pytest.mark.parametrize("D, rank, R", [
    (2080, 128, 65),   # D % 64 == 32 (partial warp strip) + R % 64 == 1
    (2048, 48, 73),    # rank % 32 == 16 (odd k0 tail)
    (2048, 16, 33),    # single k0 iteration (tests persistent t_sh double-buffer across h)
    (2080, 16, 17),    # all three tails combined
])
@torch.inference_mode()
def test_gr_prefill_wmma_tail_shapes(device, D, rank, R, monkeypatch):
    """Partial BN=64 warp strips (D%64==32), odd BK=32 tails (rank%32==16), and single-chunk rank=16."""
    if not _rdna_wave32(device):
        pytest.skip("RDNA3+ wave32 GPU required for the WMMA prefill path")
    monkeypatch.setenv("EXL3_GR_PREFILL_MMA", "1")
    s3, w_h, proj_h, upx_h, M, y_prev, post_prev = _make(device, R, D, rank, seed = R * 31 + D + rank)
    s_m, post_m, mixed_m = _run(s3, w_h, proj_h, upx_h, rank, M, True, y_prev, post_prev)
    s_ref, post_ref, mixed_ref = _ref(s3, w_h, proj_h, upx_h, rank, M, True, y_prev, post_prev)
    assert rel(s_m, s_ref) < 1e-5
    assert rel(mixed_m, mixed_ref) < 5e-3
    assert rel(post_m, post_ref) < 2e-3
