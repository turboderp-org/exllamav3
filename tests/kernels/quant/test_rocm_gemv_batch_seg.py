import os
import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext


def _rand_trellis(dev, k_in, n_out, K):
    is_half = (K != int(K))
    kb = int(K)
    trellis = torch.randint(
        0, 65536, (k_in // 16, n_out // 16, 16 * kb + (8 if is_half else 0)),
        dtype=torch.int32, device=dev,
    ).to(torch.uint16).view(torch.int16)
    suh = torch.where(torch.rand(k_in, device=dev) > 0.5, 1.0, -1.0).half()
    svh = torch.where(torch.rand(n_out, device=dev) > 0.5, 1.0, -1.0).half()
    return trellis, suh, svh


@pytest.mark.skipif(torch.version.hip is None, reason="ROCm-only EXL3_ROCM_GEMV_BATCH_SEG")
@pytest.mark.parametrize("M", [1, 2, 5, 7])
@pytest.mark.parametrize("out_dtype", [torch.half, torch.float])
def test_gemv_batch_seg_single_bit_identical(monkeypatch, M, out_dtype):
    torch.manual_seed(123 + M)
    dev = "cuda:0"
    k_in, n_out, K = 2560, 2560, 4
    trellis, suh, svh = _rand_trellis(dev, k_in, n_out, K)
    a = torch.randn((M, k_in), dtype=torch.half, device=dev) * 0.25
    a_had = torch.empty_like(a)

    monkeypatch.setenv("EXL3_GEMV_TILES_T", "2")

    monkeypatch.setenv("EXL3_ROCM_GEMV_BATCH_SEG", "0")
    c0 = torch.empty((M, n_out), dtype=out_dtype, device=dev)
    ext.exl3_gemm(a, trellis, c0, suh, a_had, svh, -1, False, True, 0)

    monkeypatch.setenv("EXL3_ROCM_GEMV_BATCH_SEG", "1")
    c1 = torch.empty((M, n_out), dtype=out_dtype, device=dev)
    ext.exl3_gemm(a, trellis, c1, suh, a_had, svh, -1, False, True, 0)

    assert torch.equal(c0, c1)


@pytest.mark.skipif(
    torch.version.hip is None or not hasattr(ext, "exl3_rocm_moe_decode_fold"),
    reason="ROCm-only exl3_rocm_moe_decode_fold",
)
@pytest.mark.parametrize("bsz", [1, 2, 5, 7])
def test_moe_fold_batch_seg_bit_identical(monkeypatch, bsz):
    torch.manual_seed(77 + bsz)
    dev = "cuda:0"
    Hi, I, Ho, I_sh = 2560, 512, 2560, 512
    E, top_k, K = 16, 8, 4
    S = bsz * top_k

    # Allocate E experts for gate, up, down + shared expert
    g_t, g_su, g_sv = [], [], []
    u_t, u_su, u_sv = [], [], []
    d_t, d_su, d_sv = [], [], []
    for _ in range(E):
        t, su, sv = _rand_trellis(dev, Hi, I, K); g_t.append(t); g_su.append(su); g_sv.append(sv)
        t, su, sv = _rand_trellis(dev, Hi, I, K); u_t.append(t); u_su.append(su); u_sv.append(sv)
        t, su, sv = _rand_trellis(dev, I, Ho, K); d_t.append(t); d_su.append(su); d_sv.append(sv)
    sh_g = _rand_trellis(dev, Hi, I_sh, K)
    sh_u = _rand_trellis(dev, Hi, I_sh, K)
    sh_d = _rand_trellis(dev, I_sh, Ho, K)

    def ptrs(lst):
        return torch.tensor([x.data_ptr() for x in lst], dtype=torch.int64, device=dev)

    gu_t_p = ptrs(g_t + u_t)
    gu_su_p = ptrs(g_su + u_su)
    gu_sv_p = ptrs(g_sv + u_sv)
    d_t_p = ptrs(d_t)
    d_su_p = ptrs(d_su)
    d_sv_p = ptrs(d_sv)
    sh_gu_t_p = ptrs([sh_g[0], sh_u[0]])
    sh_gu_su_p = ptrs([sh_g[1], sh_u[1]])
    sh_gu_sv_p = ptrs([sh_g[2], sh_u[2]])
    sh_d_t_p = ptrs([sh_d[0]])
    sh_d_su_p = ptrs([sh_d[1]])
    sh_d_sv_p = ptrs([sh_d[2]])

    y = torch.randn((bsz, Hi), dtype=torch.half, device=dev) * 0.25
    # Guarantee collisions for bsz > 1 to exercise MR=2 group path as well as MR=1
    sel = torch.randint(0, E, (bsz, top_k), dtype=torch.int64, device=dev)
    if bsz > 1:
        sel[:, 0] = 0
    weights = torch.softmax(torch.randn((bsz, top_k), device=dev), dim=-1).half()
    gate_w = torch.randn((Hi,), dtype=torch.half, device=dev) * 0.1

    gu = torch.empty((2 * S, I), dtype=torch.half, device=dev)
    out = torch.empty((S + bsz, Ho), dtype=torch.float, device=dev)
    sh_gu = torch.empty((2 * bsz, I_sh), dtype=torch.half, device=dev)

    def run_once(bseg):
        monkeypatch.setenv("EXL3_ROCM_GEMV_BATCH_SEG", str(bseg))
        out_dst = torch.empty((bsz, Ho), dtype=torch.float, device=dev)
        ext.exl3_rocm_moe_decode_fold(
            y, sel, weights,
            gu_t_p, gu_su_p, gu_sv_p,
            d_t_p, d_su_p, d_sv_p,
            gu, out, out_dst,
            K, 2, K, 0.0, -1, -1,
            sh_gu_t_p, sh_gu_su_p, sh_gu_sv_p,
            sh_d_t_p, sh_d_su_p, sh_d_sv_p,
            sh_gu, K, K, 0.0, gate_w,
        )
        return out_dst.clone()

    o0 = run_once(0)
    o1 = run_once(1)
    assert torch.equal(o0, o1)


@pytest.mark.skipif(torch.version.hip is None, reason="ROCm-only EXL3_GEMV_MR_FUSE_IN")
def test_gemv_mr_fused_single_straddled_segments_bit_identical():
    """EXL3_GEMV_MR_FUSE_IN=1 must stay bit-identical to =0 even when split-K chunks
    straddle 128-element Hadamard segments (chunk % 8 != 0, e.g. k_in=1408/1920/2304/2560)."""
    import subprocess
    import sys

    script = r"""
import os, torch
from exllamav3.ext import exllamav3_ext as ext
dev = "cuda:0"
out = {}
for k_in in (1408, 1920, 2304, 2560):
    n_out, K = 2048, 4
    torch.manual_seed(400 + k_in)
    trellis = torch.randint(0, 65536, (k_in // 16, n_out // 16, 16 * K), dtype=torch.int32, device=dev).to(torch.uint16).view(torch.int16)
    suh = torch.where(torch.rand(k_in, device=dev) > 0.5, 1.0, -1.0).half()
    svh = torch.where(torch.rand(n_out, device=dev) > 0.5, 1.0, -1.0).half()
    a = torch.randn((1, k_in), dtype=torch.half, device=dev) * 0.25
    a_had = torch.empty_like(a)
    c = torch.empty((1, n_out), dtype=torch.half, device=dev)
    # Run multiple iterations to expose any cross-warp LDS race
    ref = None
    for _ in range(16):
        ext.exl3_gemm(a, trellis, c, suh, a_had, svh, -1, False, True, 0)
        if ref is None:
            ref = c.clone()
        else:
            assert torch.equal(ref, c), f"non-deterministic fused output at k_in={k_in}"
    out[k_in] = ref.cpu()
torch.save(out, os.environ["OUT_PATH"])
"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p0, p1 = os.path.join(td, "c0.pt"), os.path.join(td, "c1.pt")
        for flag, path in (("0", p0), ("1", p1)):
            env = dict(os.environ)
            env["EXL3_GEMV_MR_FUSE_IN"] = flag
            env["OUT_PATH"] = path
            subprocess.run([sys.executable, "-c", script], env=env, check=True)
        r0 = torch.load(p0, weights_only=True)
        r1 = torch.load(p1, weights_only=True)
        for k_in in r0:
            assert torch.equal(r0[k_in], r1[k_in]), f"EXL3_GEMV_MR_FUSE_IN=1 diverged from =0 at k_in={k_in}"
