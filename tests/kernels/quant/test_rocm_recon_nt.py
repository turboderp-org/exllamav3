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
    trellis = torch.randint(0, 65536, (in_f // 16, out_f // 16, 16 * kb + (8 if is_half else 0)),
                            dtype=torch.int32, device=dev).to(torch.uint16)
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


@pytest.mark.parametrize("out_dtype", [torch.half, torch.float])
@pytest.mark.parametrize("M,K,N", [(256, 512, 384), (1024, 2560, 1024)])
def test_hgemm_recon_nt_parity(M, K, N, out_dtype):
    torch.manual_seed(7)
    dev = "cuda:0"
    a = torch.randn((M, K), dtype=torch.half, device=dev) * 0.1
    b = torch.randn((K, N), dtype=torch.half, device=dev) * 0.1
    bt = b.t().contiguous()
    c_nn = torch.empty((M, N), dtype=out_dtype, device=dev)
    c_nt = torch.empty((M, N), dtype=out_dtype, device=dev)
    ext.hgemm_recon(a, b, c_nn)
    ext.hgemm_recon_nt(a, bt, c_nt)
    rel = (c_nn.float() - c_nt.float()).norm() / c_nn.float().norm().clamp_min(1e-6)
    assert rel < (2e-3 if out_dtype == torch.half else 1e-4)
