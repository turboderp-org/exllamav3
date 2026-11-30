"""Tests for the FP32-exact streaming mul1 GEMV (K=1..8), multi-GEMM (K=1..8), and single-slot MoE (K=5..8) paths."""

import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext
from testlib.isolated import run_isolated

pytestmark = pytest.mark.cuda_only


def _make_quant_mat(k: int, n: int, K: int, device: torch.device, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    trellis = torch.randint(-32768, 32767, (k // 16, n // 16, 16 * K), dtype=torch.int16, generator=g).to(device)
    suh = (torch.randn(k, generator=g) * 0.5).to(dtype=torch.half, device=device)
    svh = (torch.randn(n, generator=g) * 0.5).to(dtype=torch.half, device=device)
    return trellis, suh, svh


@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("c_fp32", [False, True])
@pytest.mark.parametrize("k,n", [(2560, 640), (128, 128), (6144, 2560), (512, 1024)])
def test_exl3_gemv_fp32_single(K, c_fp32, k, n):
    # Under default EXL3_INT8_GEMV=2, 256-aligned widths at K <= max_k may take int8 (the order
    # depends on architecture, K and shape); 128-mod-256 widths (640, 128) and K >= 7 always take
    # exl3_gemv_fp32 directly.
    if (n % 256 == 0) and K <= 6:
        pytest.skip("256-aligned K<=6 covered in test_exl3_gemv_fp32_priority_all_k")
    device = torch.device("cuda:0")
    tr, suh, svh = _make_quant_mat(k, n, K, device, seed=K * 100 + k + n)
    A = torch.randn(1, k, dtype=torch.half, device=device)
    A_had = torch.empty_like(A)
    dt = torch.float32 if c_fp32 else torch.half
    C_ref = torch.empty(1, n, dtype=dt, device=device)
    C_tst = torch.empty(1, n, dtype=dt, device=device)

    # force_shape_idx=2 bypasses exl3_gemv_fp32 and runs regular exl3_gemm_kernel
    ext.exl3_gemm(A, tr, C_ref, suh, A_had, svh, 2, False, True, 0)
    ext.exl3_gemm(A, tr, C_tst, suh, A_had, svh, 0, False, True, 0)

    rel = (C_ref.float() - C_tst.float()).norm() / C_ref.float().norm().clamp_min(1e-6)
    assert rel.item() < 2e-3, f"K={K} c_fp32={c_fp32} {k}x{n}: rel_L2={rel.item():.6f}"


def _fp32_priority_worker(k, n, K, c_fp32):
    import torch
    from exllamav3.ext import exllamav3_ext as ext
    device = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(K * 131 + k + n)
    tr = torch.randint(-32768, 32767, (k // 16, n // 16, 16 * K), dtype=torch.int16, generator=g).to(device)
    suh = (torch.randn(k, generator=g) * 0.5).to(dtype=torch.half, device=device)
    svh = (torch.randn(n, generator=g) * 0.5).to(dtype=torch.half, device=device)
    A = torch.randn(1, k, dtype=torch.half, device=device)
    A_had = torch.empty_like(A)
    dt = torch.float32 if c_fp32 else torch.half
    C_ref = torch.empty(1, n, dtype=dt, device=device)
    C_tst = torch.empty(1, n, dtype=dt, device=device)
    ext.exl3_gemm(A, tr, C_ref, suh, A_had, svh, 2, False, True, 0)
    ext.exl3_gemm(A, tr, C_tst, suh, A_had, svh, 0, False, True, 0)
    torch.cuda.synchronize()
    rel = (C_ref.float() - C_tst.float()).norm() / C_ref.float().norm().clamp_min(1e-6)
    return float(rel.item())


@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("c_fp32", [False, True])
def test_exl3_gemv_fp32_priority_all_k(K, c_fp32):
    """EXL3_FP32_GEMV=2 routes 256-aligned m=1 mul1 GEMVs through FP32-exact across K=1..8."""
    rel = run_isolated(_fp32_priority_worker, 4096, 1024, K, c_fp32, env={"EXL3_FP32_GEMV": "2"})
    assert rel < 2e-3, f"EXL3_FP32_GEMV=2 K={K} c_fp32={c_fp32}: rel_L2={rel:.6f}"


@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("c_fp32", [False, True])
def test_exl3_mgemm_fp32_sliced(K, c_fp32):
    """Sliced multi-matrix bundle with unequal widths (including narrower trailing slice)."""
    device = torch.device("cuda:0")
    k = 1024
    # Main widths 1024, 512 + extra width 384 (trailing slice 128 < slice_width 256)
    widths = [1024, 512, 384]
    slice_w = 256
    mats = [_make_quant_mat(k, w, K, device, seed=1000 + i * 17 + K) for i, w in enumerate(widths)]
    A = torch.randn(1, 1, k, dtype=torch.half, device=device)
    A_had = torch.empty(len(widths), 1, k, dtype=torch.half, device=device)
    dt = torch.float32 if c_fp32 else torch.half

    def build_sliced_args(outs):
        b_ptrs, svh_ptrs, c_ptrs, n_list, stride_list, had_src = [], [], [], [], [], []
        for idx, ((tr, _, svh), w, out) in enumerate(zip(mats, widths, outs)):
            for n0 in range(0, w, slice_w):
                sw = min(slice_w, w - n0)
                b_ptrs.append(tr.data_ptr() + (n0 // 16) * tr.shape[-1] * tr.element_size())
                svh_ptrs.append(svh.data_ptr() + n0 * svh.element_size())
                c_ptrs.append(out.data_ptr() + n0 * out.element_size())
                n_list.append(sw)
                stride_list.append(w)
                had_src.append(idx)
        return (
            torch.tensor(b_ptrs, dtype=torch.long, device=device),
            torch.tensor([m[1].data_ptr() for m in mats], dtype=torch.long, device=device),
            torch.tensor(svh_ptrs, dtype=torch.long, device=device),
            torch.tensor(n_list, dtype=torch.int32, device=device),
            torch.tensor(c_ptrs, dtype=torch.long, device=device),
            torch.tensor(stride_list, dtype=torch.int32, device=device),
            torch.tensor(had_src, dtype=torch.int32, device=device),
        )

    outs_ref = [torch.empty(1, w, dtype=dt, device=device) for w in widths]
    outs_tst = [torch.empty(1, w, dtype=dt, device=device) for w in widths]
    C_dummy = torch.empty(1, 1, slice_w, dtype=dt, device=device)

    args_ref = build_sliced_args(outs_ref)
    args_tst = build_sliced_args(outs_tst)

    ext.exl3_mgemm(
        A, args_ref[0], C_dummy, args_ref[1], A_had, args_ref[2],
        None, None, float(K), 2, 0, 1, -1, -1, 0, 1,
        args_ref[3], args_ref[4], args_ref[5], args_ref[6], len(widths), 128,
    )
    ext.exl3_mgemm(
        A, args_tst[0], C_dummy, args_tst[1], A_had, args_tst[2],
        None, None, float(K), 0, 0, 1, -1, -1, 0, 1,
        args_tst[3], args_tst[4], args_tst[5], args_tst[6], len(widths), 128,
    )

    for i, (r, t) in enumerate(zip(outs_ref, outs_tst)):
        rel = (r.float() - t.float()).norm() / r.float().norm().clamp_min(1e-6)
        assert rel.item() < 2e-3, f"K={K} c_fp32={c_fp32} mat {i}: rel_L2={rel.item():.6f}"


@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("c_fp32", [False, True])
def test_exl3_mgemm_fp32_unsliced(K, c_fp32):
    """Un-sliced uniform-width multi-matrix bundle (e.g. GatedMLP gate+up)."""
    device = torch.device("cuda:0")
    k, n = 1024, 640
    m0 = _make_quant_mat(k, n, K, device, seed=200 + K)
    m1 = _make_quant_mat(k, n, K, device, seed=300 + K)
    A = torch.randn(1, 1, k, dtype=torch.half, device=device)
    A_had = torch.empty(2, 1, k, dtype=torch.half, device=device)
    dt = torch.float32 if c_fp32 else torch.half
    C_ref = torch.empty(2, 1, n, dtype=dt, device=device)
    C_tst = torch.empty(2, 1, n, dtype=dt, device=device)

    B_p = torch.tensor([m0[0].data_ptr(), m1[0].data_ptr()], dtype=torch.long, device=device)
    suh_p = torch.tensor([m0[1].data_ptr(), m1[1].data_ptr()], dtype=torch.long, device=device)
    svh_p = torch.tensor([m0[2].data_ptr(), m1[2].data_ptr()], dtype=torch.long, device=device)

    ext.exl3_mgemm(A, B_p, C_ref, suh_p, A_had, svh_p, None, None, float(K), 2, 0, 1, -1, -1, 0, 1, None, None, None, None, 0, 0)
    ext.exl3_mgemm(A, B_p, C_tst, suh_p, A_had, svh_p, None, None, float(K), 0, 0, 1, -1, -1, 0, 1, None, None, None, None, 0, 0)

    rel = (C_ref.float() - C_tst.float()).norm() / C_ref.float().norm().clamp_min(1e-6)
    assert rel.item() < 2e-3, f"K={K} c_fp32={c_fp32}: rel_L2={rel.item():.6f}"


@pytest.mark.parametrize("K", [5, 6, 7, 8])
@pytest.mark.parametrize("gated,act,use_bias,padded,active", [
    (True, 0, False, False, True),   # SILU
    (True, 1, True, False, True),    # GELU
    (False, 2, False, False, True),  # RELU2 (ungated)
    (True, 3, True, True, True),     # SILU_OAI
    (True, 4, False, False, True),   # SOFTCAP
    (True, 0, False, True, False),   # inactive slot
])
def test_exl3_moe_coop_fp32_single_slot(K, gated, act, use_bias, padded, active):
    """Single-slot exl3_moe_coop FP32-exact path vs explicit reference GEMMs."""
    device = torch.device("cuda:0")
    Hi, I, Ho = 1024, 640, 1024
    H = 960 if padded else Hi
    H_out = 960 if padded else Ho
    g_tr, g_suh, g_svh = _make_quant_mat(Hi, I, K, device, seed=500 + K + act)
    u_tr, u_suh, u_svh = _make_quant_mat(Hi, I, K, device, seed=600 + K + act)
    d_tr, d_suh, d_svh = _make_quant_mat(I, Ho, K, device, seed=700 + K + act)
    x = torch.randn(1, H, dtype=torch.half, device=device) * 0.5

    g_b = (torch.randn(I, dtype=torch.half, device=device) * 0.1) if use_bias else None
    u_b = (torch.randn(I, dtype=torch.half, device=device) * 0.1) if use_bias else None
    d_b = (torch.randn(Ho, dtype=torch.half, device=device) * 0.1) if use_bias else None
    gb_p = torch.tensor([g_b.data_ptr()], dtype=torch.long, device=device) if use_bias else None
    ub_p = torch.tensor([u_b.data_ptr()], dtype=torch.long, device=device) if use_bias else None
    db_p = torch.tensor([d_b.data_ptr()], dtype=torch.long, device=device) if use_bias else None

    sel = torch.tensor([[0 if active else 3]], dtype=torch.long, device=device)
    rw = torch.tensor([[0.75]], dtype=torch.half, device=device)
    min_e, max_e = (0, 1) if not active else (-1, -1)
    lim1 = 4.0 if act in (3, 4) else 0.0
    lim2 = 4.0 if act == 4 else 0.0

    SMAX = 4
    had_g = torch.empty((SMAX, Hi), dtype=torch.half, device=device)
    had_u = torch.empty((SMAX, Hi), dtype=torch.half, device=device)
    gu_g = torch.empty((SMAX, I), dtype=torch.half, device=device)
    gu_u = torch.empty((SMAX, I), dtype=torch.half, device=device)
    act_out = torch.empty((SMAX, I), dtype=torch.half, device=device)
    d_out = torch.empty((SMAX, Ho), dtype=torch.float32, device=device)
    ctr = torch.zeros(4096, dtype=torch.int32, device=device)
    out = torch.full((1, H_out), 123.0, dtype=torch.float32, device=device)

    ptrs = [torch.tensor([t.data_ptr()], dtype=torch.long, device=device)
            for t in (g_tr, g_suh, g_svh, u_tr, u_suh, u_svh, d_tr, d_suh, d_svh)]
    ext.exl3_moe_coop(
        x, sel, rw, min_e, max_e, Hi,
        *ptrs, gb_p, ub_p, db_p,
        float(K), float(K), float(K), False, True,
        act, lim1, lim2, gated,
        had_g, had_u, gu_g, gu_u, act_out, d_out, ctr, out,
        None, None,
    )

    if not active:
        assert torch.all(out == 0.0), "Inactive slot must zero output"
        return

    # Reference via force_shape_idx=2 exl3_gemm
    x_pad = torch.zeros(1, Hi, dtype=torch.half, device=device)
    x_pad[:, :H] = x
    xh = torch.empty_like(x_pad)
    u_ref = torch.empty(1, I, dtype=torch.float32, device=device)
    ext.exl3_gemm(x_pad, u_tr, u_ref, u_suh, xh, u_svh, 2, False, True, 0)
    if use_bias:
        u_ref = u_ref + u_b.float()
    if gated:
        g_ref = torch.empty(1, I, dtype=torch.float32, device=device)
        ext.exl3_gemm(x_pad, g_tr, g_ref, g_suh, xh, g_svh, 2, False, True, 0)
        if use_bias:
            g_ref = g_ref + g_b.float()
    else:
        g_ref = u_ref

    if act == 0:
        a_ref = (torch.nn.functional.silu(g_ref) if gated else torch.relu(u_ref)) * u_ref
    elif act == 1:
        a_ref = torch.nn.functional.gelu(g_ref, approximate="tanh") * u_ref
    elif act == 2:
        a_ref = torch.relu(u_ref) ** 2 if not gated else (torch.relu(g_ref) ** 2) * u_ref
    elif act == 3:
        gc = g_ref.clamp(max=lim1)
        uc = u_ref.clamp(-lim1, lim1)
        a_ref = (uc + 1.0) * gc * torch.sigmoid(1.702 * gc)
    else:
        gc = lim1 * torch.tanh(g_ref / lim1)
        uc = lim2 * torch.tanh(u_ref / lim2)
        a_ref = gc * torch.sigmoid(g_ref) * uc

    a_h = a_ref.half()
    ah = torch.empty_like(a_h)
    y_ref = torch.empty(1, Ho, dtype=torch.float32, device=device)
    ext.exl3_gemm(a_h, d_tr, y_ref, d_suh, ah, d_svh, 2, False, True, 0)
    if use_bias:
        y_ref = y_ref + d_b.float()
    y_ref = (y_ref * float(rw.item()))[:, :H_out]

    rel = (y_ref - out).norm() / y_ref.norm().clamp_min(1e-6)
    assert rel.item() < 3e-3, f"K={K} gated={gated} act={act} bias={use_bias} pad={padded}: rel_L2={rel.item():.6f}"
