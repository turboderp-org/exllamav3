import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant import exl3 as exl3_mod
from exllamav3.modules.quant.exl3 import LinearEXL3


pytestmark = pytest.mark.skipif(
    not getattr(ext, "HAS_INT8_PREFILL", False),
    reason="INT8 prefill kernels not built in this extension",
)


def _make_trellis(k: int, n: int, K: float, device: str = "cuda") -> torch.Tensor:
    is_half = abs(K - round(K)) > 0.25
    bits = int(K)
    packed_size = 16 * bits + (8 if is_half else 0)
    return torch.randint(-32768, 32768, (k // 16, n // 16, packed_size), dtype=torch.int16, device=device)


@pytest.mark.parametrize("K", [1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8])
def test_reconstruct_int8_mul1_all_rates(K):
    torch.manual_seed(42)
    k, n = 512, 640
    trellis = _make_trellis(k, n, K)
    w_fp16 = torch.empty((k, n), dtype=torch.half, device="cuda")
    ext.reconstruct_slice(w_fp16, trellis, float(K), False, True, 0)

    wq = torch.empty((n, k), dtype=torch.int8, device="cuda")
    w_scale = ext.reconstruct_int8_slice(wq, trellis, float(K), False, True, 0)

    ref = w_fp16.T.float()
    approx = wq.float() * w_scale
    rel_rms = (approx - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()
    assert rel_rms.item() < 0.011, f"K={K}: rel_rms={rel_rms.item():.5f}"


def test_reconstruct_int8_mul1_slice():
    torch.manual_seed(7)
    k, n_total, n_off, n_slice = 512, 1024, 256, 512
    trellis = _make_trellis(k, n_total, 4.0)

    w_fp16 = torch.empty((k, n_slice), dtype=torch.half, device="cuda")
    ext.reconstruct_slice(w_fp16, trellis, 4.0, False, True, n_off)

    wq = torch.empty((n_slice, k), dtype=torch.int8, device="cuda")
    w_scale = ext.reconstruct_int8_slice(wq, trellis, 4.0, False, True, n_off)

    ref = w_fp16.T.float()
    approx = wq.float() * w_scale
    rel_rms = (approx - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()
    assert rel_rms.item() < 0.011, f"rel_rms={rel_rms.item():.5f}"


@pytest.mark.parametrize("rows,cols,use_pre", [
    (17, 512, True),
    (133, 4096, True),
    (64, 4096, False),
    (8, 24704, True),  # fallback > 24576 path
])
def test_had_r_128_quant_int8(rows, cols, use_pre):
    torch.manual_seed(123)
    x = torch.randn((rows, cols), dtype=torch.half, device="cuda")
    x[0].zero_()  # verify zero-row handling
    suh = (torch.randint(0, 2, (cols,), device="cuda", dtype=torch.int8) * 2 - 1).half() if use_pre else None

    xh = torch.empty_like(x)
    ext.had_r_128(x, xh, suh, None, 1.0)

    xq = torch.empty((rows, cols), dtype=torch.int8, device="cuda")
    row_scales = torch.empty((rows,), dtype=torch.float32, device="cuda")
    ext.had_r_128_quant_int8(x, xq, row_scales, suh, 1.0)

    assert (xq[0] == 0).all()
    assert row_scales[0].item() == 0.0

    approx = xq[1:].float() * row_scales[1:, None]
    ref = xh[1:].float()
    rel_rms = (approx - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()
    assert rel_rms.item() < 0.015, f"rel_rms={rel_rms.item():.5f}"
    max_step_err = ((approx - ref).abs() / row_scales[1:, None].clamp(min=1e-12)).max().item()
    assert max_step_err < 0.55, f"max_step_err={max_step_err:.4f}"


@pytest.mark.parametrize("act_type,dtype,cols,act_limit,scale", [
    (0, torch.half, 4096, 0.0, 1.0),
    (1, torch.half, 4096, 0.0, 1.0),
    (2, torch.half, 4096, 0.0, 1.0),
    (0, torch.half, 17408, 7.0, 0.5),
    (0, torch.float32, 4096, 0.0, 1.0),
    (0, torch.half, 28672, 0.0, 1.0),  # extended opt-in SMEM (> 48 KB)
    (0, torch.half, 50176, 0.0, 1.0),  # global fallback (> 96 KB)
])
def test_act_mul_had_r_128_quant_int8(act_type, dtype, cols, act_limit, scale):
    torch.manual_seed(321)
    rows = 19
    g = torch.randn((rows, cols), dtype=dtype, device="cuda") * 1.5
    u = torch.randn((rows, cols), dtype=dtype, device="cuda") * 1.5
    g[0].zero_()
    suh = (torch.randint(0, 2, (cols,), device="cuda", dtype=torch.int8) * 2 - 1).half()

    # Reference via existing act_mul + had_r_128_quant_int8
    act_fns = {0: ext.silu_mul, 1: ext.gelu_mul, 2: ext.relu2_mul}
    a_ref = torch.empty((rows, cols), dtype=torch.half, device="cuda")
    act_fns[act_type](g, u * scale if scale != 1.0 else u, a_ref, act_limit)
    xq_ref = torch.empty((rows, cols), dtype=torch.int8, device="cuda")
    rs_ref = torch.empty((rows,), dtype=torch.float32, device="cuda")
    ext.had_r_128_quant_int8(a_ref, xq_ref, rs_ref, suh, 1.0)

    xq = torch.empty((rows, cols), dtype=torch.int8, device="cuda")
    rs = torch.empty((rows,), dtype=torch.float32, device="cuda")
    ext.act_mul_had_r_128_quant_int8(g, u, xq, rs, suh, act_type, act_limit, scale)

    assert (xq[0] == 0).all()
    assert rs[0].item() == 0.0
    approx = xq[1:].float() * rs[1:, None]
    ref = xq_ref[1:].float() * rs_ref[1:, None]
    rel_rms = (approx - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()
    assert rel_rms.item() < 0.005, f"act={act_type}, cols={cols}: rel_rms={rel_rms.item():.5f}"


@pytest.mark.parametrize("m,k,n", [(1, 256, 256), (17, 512, 384), (133, 1024, 512), (256, 512, 1024)])
def test_igemm_recon_exact(m, k, n):
    torch.manual_seed(99)
    a = torch.randint(-127, 128, (m, k), dtype=torch.int8, device="cuda")
    b = torch.randint(-128, 128, (n, k), dtype=torch.int8, device="cuda")
    c_full = torch.empty((m, n + 128), dtype=torch.int32, device="cuda")
    c_slice = c_full[:, 128:]
    ext.igemm_recon(a, b, c_slice)

    ref = (a.cpu().to(torch.int32) @ b.cpu().to(torch.int32).T).cuda()
    assert torch.equal(c_slice, ref)


@pytest.mark.parametrize("out_dtype,use_post", [
    (torch.half, True),
    (torch.half, False),
    (torch.float32, True),
    (torch.float32, False),
])
def test_had_r_128_dequant_int32(out_dtype, use_post):
    torch.manual_seed(55)
    m, n_total, n_off, n_slice = 37, 1024, 256, 512
    c_i32 = torch.randint(-50000, 50000, (m, n_slice), dtype=torch.int32, device="cuda")
    row_scales = torch.rand((m,), dtype=torch.float32, device="cuda") * 0.05 + 0.01
    svh = (torch.randint(0, 2, (n_slice,), device="cuda", dtype=torch.int8) * 2 - 1).half() if use_post else None
    w_scale = 0.027069091796875

    y_full = torch.zeros((m, n_total), dtype=out_dtype, device="cuda")
    y_slice = y_full[:, n_off:n_off + n_slice]
    ext.had_r_128_dequant_int32(c_i32, y_slice, row_scales, svh, w_scale)

    c_f32 = c_i32.float() * (row_scales[:, None] * w_scale)
    ref_f32 = torch.empty_like(c_f32)
    ext.had_r_128(c_f32, ref_f32, None, svh, 1.0)
    ref = ref_f32.to(out_dtype)

    rel_rms = (y_slice.float() - ref.float()).pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt()
    tol = 2e-3 if out_dtype == torch.half else 1e-5
    assert rel_rms.item() < tol, f"out_dtype={out_dtype}, rel_rms={rel_rms.item():.6f}"
    assert (y_full[:, :n_off] == 0).all()
    assert (y_full[:, n_off + n_slice:] == 0).all()


@pytest.mark.parametrize("m,k,n,out_dtype,use_svh", [
    (1, 128, 128, torch.half, True),
    (17, 256, 384, torch.half, True),
    (133, 512, 512, torch.half, False),
    (256, 1024, 512, torch.float32, True),
    (256, 512, 4096, torch.half, True),
    (300, 384, 256, torch.float32, False),
])
def test_igemm_had_dequant_matches_reference(m, k, n, out_dtype, use_svh):
    torch.manual_seed(777)
    a = torch.randint(-127, 128, (m, k), dtype=torch.int8, device="cuda")
    b = torch.randint(-128, 128, (n, k), dtype=torch.int8, device="cuda")
    row_scales = torch.rand((m,), dtype=torch.float32, device="cuda") * 0.05 + 0.01
    svh = (torch.randint(0, 2, (n,), device="cuda", dtype=torch.int8) * 2 - 1).half() if use_svh else None
    w_scale = 0.027069091796875

    # Column-sliced output to verify strided stores + bounds
    y_full = torch.zeros((m, n + 256), dtype=out_dtype, device="cuda")
    y_fused = y_full[:, 128:128 + n]
    ext.igemm_had_dequant(a, b, y_fused, row_scales, svh, w_scale)

    # Reference via cublasLt igemm_recon + had_r_128_dequant_int32
    c_i32 = torch.empty((m, n), dtype=torch.int32, device="cuda")
    ext.igemm_recon(a, b, c_i32)
    y_ref = torch.empty((m, n), dtype=out_dtype, device="cuda")
    ext.had_r_128_dequant_int32(c_i32, y_ref, row_scales, svh, w_scale)

    assert torch.equal(y_fused, y_ref), (
        f"max diff={(y_fused.float() - y_ref.float()).abs().max().item()}"
    )
    assert (y_full[:, :128] == 0).all()
    assert (y_full[:, 128 + n:] == 0).all()


@pytest.mark.parametrize("K,out_dtype,mode,force_slice", [
    (2.0, torch.half, 1, False),
    (2.5, torch.half, 1, False),
    (3.0, torch.half, 1, False),
    (4.0, torch.half, 1, False),
    (4.0, torch.float32, 1, False),
    (4.0, torch.half, 1, True),
    (4.0, torch.half, 2, True),
    (5.0, torch.half, 1, False),
])
def test_linear_exl3_int8_prefill_e2e(monkeypatch, K, out_dtype, mode, force_slice):
    torch.manual_seed(2026)
    m, k, n = 192, 1024, 1536
    trellis = _make_trellis(k, n, K)
    suh = (torch.randint(0, 2, (k,), device="cuda", dtype=torch.int8) * 2 - 1).half()
    svh = (torch.randint(0, 2, (n,), device="cuda", dtype=torch.int8) * 2 - 1).half()
    bias = torch.randn((n,), dtype=torch.half, device="cuda") * 0.1
    layer = LinearEXL3(
        config=None,
        in_features=k,
        out_features=n,
        suh=suh,
        svh=svh,
        trellis=trellis,
        mul1=torch.tensor(1, dtype=torch.int32),
        bias=bias,
    )
    x = torch.randn((m, k), dtype=torch.half, device="cuda") * 0.5

    if force_slice:
        monkeypatch.setattr(exl3_mod, "INT8_RECONSTRUCT_SLICE_N", 512)

    monkeypatch.setattr(exl3_mod, "int8_prefill_mode", 0)
    y_fp16 = layer.reconstruct_hgemm(x, out_dtype)

    monkeypatch.setattr(exl3_mod, "int8_prefill_mode", mode)
    y_int8 = layer.reconstruct_hgemm(x, out_dtype)

    assert y_int8.dtype == out_dtype
    assert y_int8.shape == y_fp16.shape
    rel_rms = (y_int8.float() - y_fp16.float()).pow(2).mean().sqrt() / y_fp16.float().pow(2).mean().sqrt()
    assert rel_rms.item() < 0.015, f"K={K}, mode={mode}: rel_rms={rel_rms.item():.5f}"
