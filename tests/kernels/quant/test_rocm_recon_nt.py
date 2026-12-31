import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext


@pytest.mark.skipif(not hasattr(ext, "reconstruct_had_slice_t"), reason="ROCm-only reconstruct_had_slice_t")
@pytest.mark.parametrize("K,mcg,mul1", [
    (2.5, False, True),
    (3.0, False, True),
    (4.0, False, True),
    (5.0, False, True),
    (6.0, False, True),
    (4.0, True, False),
    (4.0, False, False),
])
def test_reconstruct_had_slice_t_bit_identical(K, mcg, mul1):
    torch.manual_seed(42)
    dev = "cuda:0"
    in_f, out_f = 512, 768
    is_half = (K != int(K))
    kb = int(K)
    trellis = torch.randint(-32768, 32768, (in_f // 16, out_f // 16, 16 * kb + (8 if is_half else 0)),
                            dtype=torch.int16, device=dev)
    suh = torch.where(torch.rand(in_f, device=dev) > 0.5, 1.0, -1.0).half()
    svh = torch.where(torch.rand(out_f, device=dev) > 0.5, 1.0, -1.0).half()

    w = torch.empty((in_f, out_f), dtype=torch.half, device=dev)
    wt = torch.empty((out_f, in_f), dtype=torch.half, device=dev)
    ext.reconstruct_had_slice(w, trellis, suh, svh, K, mcg, mul1, 0)
    ext.reconstruct_had_slice_t(wt, trellis, suh, svh, K, mcg, mul1, 0)
    assert torch.equal(wt.view(torch.int16), w.t().contiguous().view(torch.int16))

    # Non-zero n_offset slice
    off, sl = 256, 384
    w_s = torch.empty((in_f, sl), dtype=torch.half, device=dev)
    wt_s = torch.empty((sl, in_f), dtype=torch.half, device=dev)
    ext.reconstruct_had_slice(w_s, trellis, suh, svh[off:], K, mcg, mul1, off)
    ext.reconstruct_had_slice_t(wt_s, trellis, suh, svh[off:], K, mcg, mul1, off)
    assert torch.equal(wt_s.view(torch.int16), w_s.t().contiguous().view(torch.int16))


@pytest.mark.skipif(not hasattr(ext, "reconstruct_had_slice_t"), reason="ROCm-only reconstruct_had_slice_t")
@pytest.mark.parametrize("M,K,N", [(1024, 3072, 512), (4096, 3072, 512)])
def test_reconstruct_had_slice_t_torch_mm_parity(M, K, N):
    torch.manual_seed(11)
    dev = "cuda:0"
    trellis = torch.randint(-32768, 32768, (K // 16, N // 16, 16 * 4), dtype=torch.int16, device=dev)
    suh = torch.where(torch.rand(K, device=dev) > 0.5, 1.0, -1.0).half()
    svh = torch.where(torch.rand(N, device=dev) > 0.5, 1.0, -1.0).half()
    x = torch.randn((M, K), dtype=torch.half, device=dev) * 0.1

    w_nn = torch.empty((K, N), dtype=torch.half, device=dev)
    w_nt = torch.empty((N, K), dtype=torch.half, device=dev)
    ext.reconstruct_had_slice(w_nn, trellis, suh, svh, 4.0, False, True, 0)
    ext.reconstruct_had_slice_t(w_nt, trellis, suh, svh, 4.0, False, True, 0)

    c_nn = torch.empty((M, N), dtype=torch.half, device=dev)
    c_mm = torch.empty((M, N), dtype=torch.half, device=dev)
    ext.hgemm_recon(x, w_nn, c_nn)
    torch.mm(x, w_nt.t(), out=c_mm)
    assert torch.isfinite(c_mm).all()
    rel = (c_nn.float() - c_mm.float()).norm() / c_nn.float().norm().clamp_min(1e-6)
    assert rel < 2e-3

    # Sliced non-contiguous output write (MAX_RECONSTRUCT_SLICE_N path)
    c_sl = torch.zeros((M, N + 256), dtype=torch.half, device=dev)
    torch.mm(x, w_nt.t(), out=c_sl[:, 128 : 128 + N])
    assert torch.equal(c_sl[:, 128 : 128 + N], c_mm)
    assert (c_sl[:, :128] == 0).all() and (c_sl[:, 128 + N :] == 0).all()
