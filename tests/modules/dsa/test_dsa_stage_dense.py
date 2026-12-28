"""
Bit-identity test for the dense page-copy fast path of dsa_attn(..., stage_host=True)
on pinned host pools (FP16 and quantized QC4/QC8).
"""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.attention_fn import dsa_triton


@pytest.mark.parametrize("bits", [0, 4, 8])
def test_stage_host_dense_fast_path_bit_identical(device, monkeypatch, bits):
    torch.manual_seed(42 + bits)
    R, K, H, D_c, D_r, page_size = 128, 256, 16, 512, 64, 256
    n_pages = 8
    pool_len = n_pages * page_size
    if bits == 0:
        host_c = (torch.randn((n_pages, page_size, D_c), dtype = torch.float16) * 0.5).pin_memory()
        pool_c = ext.pinned_cuda_view(host_c, device.index)
        qc = None
    else:
        G = D_c // 32
        host_c = torch.randint(-2**31, 2**31 - 1, (n_pages, page_size, G * bits), dtype = torch.int32).pin_memory()
        host_s = (torch.rand((n_pages, page_size, G), dtype = torch.float16) * 0.5 + 0.1).pin_memory()
        pool_c = ext.pinned_cuda_view(host_c, device.index)
        qc = (ext.pinned_cuda_view(host_s, device.index), bits)
    host_r = (torch.randn((n_pages, page_size, D_r), dtype = torch.float16) * 0.5).pin_memory()
    pool_r = ext.pinned_cuda_view(host_r, device.index)

    # Non-identity shuffled page order to exercise block_table remapping
    bt = torch.randperm(n_pages, dtype = torch.int32, device = device).unsqueeze(0)
    q_lat = torch.randn((H, R, D_c), dtype = torch.float16, device = device) * 0.5
    q_pe = torch.randn((R, H, D_r), dtype = torch.float16, device = device) * 0.5
    sinks = torch.randn((H,), dtype = torch.float32, device = device)
    indices = torch.randint(0, pool_len, (R, K), dtype = torch.int32, device = device)
    indices[:, -11:] = -1

    monkeypatch.setattr(dsa_triton, "_DSA_STAGE_DENSE_MAX", 0)
    out_sparse = dsa_triton.dsa_attn(
        q_lat, pool_c, pool_r, bt, sinks = sinks, indices = indices,
        k_len = K, pool_len = pool_len, scale = (D_c + D_r) ** -0.5,
        q_pe = q_pe, out_latent = True, qc = qc, stage_host = True,
    )

    monkeypatch.setattr(dsa_triton, "_DSA_STAGE_DENSE_MAX", 65536)
    out_dense = dsa_triton.dsa_attn(
        q_lat, pool_c, pool_r, bt, sinks = sinks, indices = indices,
        k_len = K, pool_len = pool_len, scale = (D_c + D_r) ** -0.5,
        q_pe = q_pe, out_latent = True, qc = qc, stage_host = True,
    )

    assert torch.isfinite(out_dense).all()
    if bits == 0:
        assert torch.equal(out_sparse, out_dense), (
            f"FP16 mismatch: max_diff={(out_sparse.float() - out_dense.float()).abs().max().item()}"
        )
    else:
        # QC path compares sparse dequantized vs _stage_packed_pool (same H32 unrotation, <= 1 ULP)
        max_diff = (out_sparse.float() - out_dense.float()).abs().max().item()
        assert max_diff <= 2e-3, f"QC{bits} mismatch: max_diff={max_diff}"
