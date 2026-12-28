"""
MQA-specialized DSA attention kernels for absorbed MLA (Q_SPLIT=1, OUT_LATENT=1) on ROCm,
including non-power-of-two head counts produced by head-split tensor parallelism (e.g. H=22/20
and H=12/8 on 3-way TP).

Covers:
  - CPU-only tiling/eligibility checks for decode_eligible() and prefill_eligible() across
    power-of-two and non-power-of-two MLA head counts, toggle behavior (EXL3_DSA_MQA_MLA),
    and rejection of unsupported combinations (window/derotate/HPG, non-MLA tail heads).
  - GPU parity against the generic _dsa_attn_kernel / _dsa_attn_split_kernel on FP16 and
    packed-quantized (QC4, QC8) latent pools for both prefill and decode (R=1, R=8).
"""

import pytest
import torch

from exllamav3.modules.attention_fn import dsa_mqa, dsa_triton


def _base_consts(H, D_c = 512, D_r = 64, q_split = 1, out_latent = 1, **extra):
    c = dict(
        H = H, D_c = D_c, D_r = D_r, BLOCK_H = dsa_mqa.DECODE_BLOCK_H,
        HAS_WINDOW = False, DEROTATE = False, HPG = 0,
        Q_SPLIT = q_split, OUT_LATENT = out_latent, QC = 0,
    )
    c.update(extra)
    return c


@pytest.mark.nogpu
@pytest.mark.parametrize("H, exp_dec, exp_pf", [
    (8,  (16, 512), (16, 512)),
    (12, (16, 512), (16, 512)),
    (16, (16, 512), (16, 512)),
    (20, (32, 256), (32, 512)),
    (22, (32, 256), (32, 512)),
    (32, (32, 256), (32, 512)),
    (40, (16, 512), (64, 256)),
    (48, (16, 512), (64, 256)),
    (64, (32, 256), (64, 256)),
])
def test_mla_tiling_and_grid_invariants(monkeypatch, H, exp_dec, exp_pf):
    monkeypatch.setattr(dsa_mqa, "DSA_MQA_MLA", True)
    c = _base_consts(H)
    dec = dsa_mqa.decode_eligible(c)
    pf = dsa_mqa.prefill_eligible(c)
    assert dec == exp_dec
    assert pf == exp_pf

    # Verify decode grid & workspace-bounds contract
    hp_d, bd_d = dec
    hb_c = (H + c["BLOCK_H"] - 1) // c["BLOCK_H"]
    nhg_d = (H + hp_d - 1) // hp_d
    ndb_d = c["D_c"] // bd_d
    assert nhg_d * ndb_d == hb_c
    assert nhg_d * hp_d <= hb_c * c["BLOCK_H"]

    # Verify prefill accumulator cap (zero-spill RDNA budget) and warp selection
    hp_p, bd_p = pf
    assert hp_p * bd_p <= 16384
    assert dsa_mqa.prefill_warps(True, pf) == (4 if hp_p <= 16 else 8)
    assert dsa_mqa.prefill_warps(False, pf) == 16


@pytest.mark.nogpu
def test_mla_eligibility_guards(monkeypatch):
    monkeypatch.setattr(dsa_mqa, "DSA_MQA_MLA", False)
    assert dsa_mqa.decode_eligible(_base_consts(32)) is None
    assert dsa_mqa.prefill_eligible(_base_consts(32)) is None

    monkeypatch.setattr(dsa_mqa, "DSA_MQA_MLA", True)
    # Only Q_SPLIT + OUT_LATENT together are accepted
    assert dsa_mqa.decode_eligible(_base_consts(32, q_split = 1, out_latent = 0)) is None
    assert dsa_mqa.prefill_eligible(_base_consts(32, q_split = 0, out_latent = 1)) is None
    # Unsupported MLA modifiers fall back cleanly
    assert dsa_mqa.decode_eligible(_base_consts(32, HAS_WINDOW = True)) is None
    assert dsa_mqa.prefill_eligible(_base_consts(32, HAS_WINDOW = True)) is None
    assert dsa_mqa.prefill_eligible(_base_consts(32, DEROTATE = True)) is None
    assert dsa_mqa.prefill_eligible(_base_consts(32, HPG = 2)) is None
    # Non-MLA keeps strict divisibility (no tail masking)
    assert dsa_mqa.decode_eligible(_base_consts(22, D_c = 448, D_r = 64, q_split = 0, out_latent = 0)) is None
    assert dsa_mqa.prefill_eligible(_base_consts(22, D_c = 448, D_r = 64, q_split = 0, out_latent = 0)) is None
    assert dsa_mqa.prefill_eligible(_base_consts(64, D_c = 448, D_r = 64, q_split = 0, out_latent = 0)) == (64, 512)


@pytest.mark.parametrize("H", [8, 12, 20, 22, 32, 64])
@pytest.mark.parametrize("R, K", [(1, 512), (8, 512), (64, 256)])
@pytest.mark.parametrize("with_sinks", [False, True])
def test_mla_fp16_parity(device, monkeypatch, H, R, K, with_sinks):
    if not dsa_triton.DSA_MQA:
        pytest.skip("dsa_mqa is ROCm-only")
    torch.manual_seed(100 + H + R + int(with_sinks))
    D_c, D_r, page_size = 512, 64, 256
    n_pages = 8
    pool_len = n_pages * page_size
    pool_c = torch.randn((n_pages, page_size, D_c), dtype = torch.float16, device = device) * 0.5
    pool_r = torch.randn((n_pages, page_size, D_r), dtype = torch.float16, device = device) * 0.5
    bt = torch.arange(n_pages, dtype = torch.int32, device = device).unsqueeze(0)
    q_lat = torch.randn((H, R, D_c), dtype = torch.float16, device = device) * 0.5
    q_pe = torch.randn((R, H, D_r), dtype = torch.float16, device = device) * 0.5
    sinks = torch.randn((H,), dtype = torch.float32, device = device) if with_sinks else None
    indices = torch.randint(0, pool_len, (R, K), dtype = torch.int32, device = device)
    indices[:, -13:] = -1

    monkeypatch.setattr(dsa_mqa, "DSA_MQA_MLA", False)
    out_ref = dsa_triton.dsa_attn(
        q_lat, pool_c, pool_r, bt, sinks = sinks, indices = indices,
        k_len = K, pool_len = pool_len, q_pos0 = pool_len - R,
        compress_rate = 1, scale = (D_c + D_r) ** -0.5,
        q_pe = q_pe, out_latent = True,
    )
    monkeypatch.setattr(dsa_mqa, "DSA_MQA_MLA", True)
    out_mqa = dsa_triton.dsa_attn(
        q_lat, pool_c, pool_r, bt, sinks = sinks, indices = indices,
        k_len = K, pool_len = pool_len, q_pos0 = pool_len - R,
        compress_rate = 1, scale = (D_c + D_r) ** -0.5,
        q_pe = q_pe, out_latent = True,
    )
    assert torch.isfinite(out_mqa).all()
    max_diff = (out_ref.float() - out_mqa.float()).abs().max().item()
    if R <= 8:
        assert max_diff <= 1e-3, f"decode H={H} R={R} sinks={with_sinks}: max_diff={max_diff}"
    else:
        assert max_diff <= 2e-3, f"prefill H={H} R={R} sinks={with_sinks}: max_diff={max_diff}"


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("H", [12, 22, 32])
@pytest.mark.parametrize("R, K", [(1, 256), (8, 256), (64, 256)])
def test_mla_quant_cache_parity(device, monkeypatch, bits, H, R, K):
    if not dsa_triton.DSA_MQA:
        pytest.skip("dsa_mqa is ROCm-only")
    torch.manual_seed(200 + bits * 10 + H + R)
    D_c, D_r, page_size = 512, 64, 256
    n_pages = 4
    pool_len = n_pages * page_size
    G = D_c // 32
    pool_c = torch.randint(-2**31, 2**31 - 1, (n_pages, page_size, G * bits), dtype = torch.int32, device = device)
    pool_s = torch.rand((n_pages, page_size, G), dtype = torch.float16, device = device) * 0.5 + 0.1
    pool_r = torch.randn((n_pages, page_size, D_r), dtype = torch.float16, device = device) * 0.5
    bt = torch.arange(n_pages, dtype = torch.int32, device = device).unsqueeze(0)
    q_lat = torch.randn((H, R, D_c), dtype = torch.float16, device = device) * 0.5
    q_pe = torch.randn((R, H, D_r), dtype = torch.float16, device = device) * 0.5
    sinks = torch.randn((H,), dtype = torch.float32, device = device)
    indices = torch.randint(0, pool_len, (R, K), dtype = torch.int32, device = device)
    indices[:, -9:] = -1

    monkeypatch.setattr(dsa_mqa, "DSA_MQA_MLA", False)
    out_ref = dsa_triton.dsa_attn(
        q_lat, pool_c, pool_r, bt, sinks = sinks, indices = indices,
        k_len = K, pool_len = pool_len, q_pos0 = pool_len - R,
        compress_rate = 1, scale = (D_c + D_r) ** -0.5,
        q_pe = q_pe, out_latent = True, qc = (pool_s, bits),
    )
    monkeypatch.setattr(dsa_mqa, "DSA_MQA_MLA", True)
    out_mqa = dsa_triton.dsa_attn(
        q_lat, pool_c, pool_r, bt, sinks = sinks, indices = indices,
        k_len = K, pool_len = pool_len, q_pos0 = pool_len - R,
        compress_rate = 1, scale = (D_c + D_r) ** -0.5,
        q_pe = q_pe, out_latent = True, qc = (pool_s, bits),
    )
    assert torch.isfinite(out_mqa).all()
    max_diff = (out_ref.float() - out_mqa.float()).abs().max().item()
    assert max_diff <= 3e-3, f"qc{bits} H={H} R={R}: max_diff={max_diff}"
