"""
qsa_sparse_attend_rows over packed-quantized K/V pages (the QSA sparse gather with CacheLayer_qsa_quant) against
the fp16 kernel fed the SAME values dequantized by the CUDA kernel (testlib.attention.quant_roundtrip): tests the
online-dequant / rotation path, not the quantizer.
"""
import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.attention_fn.qsa_triton import qsa_sparse_attend_rows, qsa_sparse_attend_union
from testlib.attention import quant_roundtrip
from testlib.compare import assert_rel_close


@pytest.mark.parametrize("k_bits,v_bits", [(8, 8), (4, 4), (6, 3), (2, 8)])
@pytest.mark.parametrize("R,H,kvh,hd,topk", [(1, 24, 2, 256, 2051), (5, 8, 2, 128, 300), (3, 16, 4, 64, 96)])
def test_qsa_sparse_qc(device, R, H, kvh, hd, topk, k_bits, v_bits):
    torch.manual_seed(R * 7 + k_bits)
    pages = 12
    rows = pages * PAGE_SIZE
    k = torch.randn((rows, kvh, hd), dtype = torch.half, device = device)
    v = torch.randn((rows, kvh, hd), dtype = torch.half, device = device)
    q = torch.randn((R, H, hd), dtype = torch.half, device = device)
    K_pad = -(-topk // 32) * 32
    indices = torch.full((R, K_pad), -1, dtype = torch.int32, device = device)
    n_pos = pages * PAGE_SIZE
    for r in range(R):
        n = min(topk, n_pos - 1)
        indices[r, :n] = torch.randperm(n_pos - 1, device = device)[:n].int()
    bt = torch.stack([torch.randperm(pages, device = device, dtype = torch.int32) for _ in range(R)])
    scale = hd ** -0.5

    qk, sk, k_deq = quant_roundtrip(k.view(rows, kvh * hd), k_bits)
    qv, sv, v_deq = quant_roundtrip(v.view(rows, kvh * hd), v_bits)
    ref = qsa_sparse_attend_rows(
        q, k_deq.view(rows, kvh, hd), v_deq.view(rows, kvh, hd), indices, scale,
        block_table = bt, page_size = PAGE_SIZE,
    ).clone()
    got = qsa_sparse_attend_rows(
        q, qk.view(pages, PAGE_SIZE, -1), qv.view(pages, PAGE_SIZE, -1), indices, scale,
        block_table = bt, page_size = PAGE_SIZE,
        qc = (sk, sv, k_bits, v_bits), n_kv_heads = kvh,
    )
    assert_rel_close(got, ref, 8e-3)


@pytest.mark.parametrize("paged", [True, False])
@pytest.mark.parametrize("R,pos0,H,kvh,hd,cr,k_sel", [
    (257, 0,    24, 2, 256, 4, 64),   # Qwen3.8 GQA/hd, unaligned R, pos0=0
    (300, 1025, 24, 2, 256, 4, 128),  # non-multiple-of-CR pos0 with history
    (260, 0,    16, 2, 128, 8, 32),   # hd=128 (non-split-D), CR=8, G=8
])
@torch.inference_mode()
def test_qsa_sparse_union_matches_rows(device, paged, R, pos0, H, kvh, hd, cr, k_sel):
    torch.manual_seed(R + pos0 + cr + int(paged))
    total_len = pos0 + R
    pages = -(-total_len // PAGE_SIZE) + 1
    kv_rows = pages * PAGE_SIZE if paged else total_len
    q = torch.randn((R, H, hd), dtype = torch.half, device = device) * 0.5
    k = torch.randn((kv_rows, kvh, hd), dtype = torch.half, device = device) * 0.5
    v = torch.randn((kv_rows, kvh, hd), dtype = torch.half, device = device) * 0.5
    kp = -(-k_sel // 32) * 32
    pool_idx = torch.full((R, kp), -1, dtype = torch.int32, device = device)
    # Build valid causal pool selections (complete pools < (pos + 1) // cr), intentionally leaving
    # out the latest complete pool on some complete-pool rows to verify no spurious tail forcing
    for r in range(R):
        nb_complete = (pos0 + r + 1) // cr
        if nb_complete > 0:
            n_pick = min(k_sel, max(1, nb_complete - (1 if (pos0 + r + 1) % cr == 0 and nb_complete > 1 else 0)))
            pool_idx[r, :n_pick] = torch.randperm(nb_complete, device = device)[:n_pick].int()

    # Expand to raw token indices matching _dsa_pool_expand_kernel
    k_pad = -(-(k_sel * cr + cr - 1) // 32) * 32
    indices = torch.full((R, k_pad), -1, dtype = torch.int32, device = device)
    p_exp = pool_idx[:, :k_sel].unsqueeze(-1) * cr + torch.arange(cr, device = device, dtype = torch.int32)
    p_exp = torch.where(pool_idx[:, :k_sel].unsqueeze(-1) >= 0, p_exp, -1).reshape(R, k_sel * cr)
    indices[:, :k_sel * cr] = p_exp
    for r in range(R):
        vis = pos0 + r + 1
        tcount = vis % cr
        if tcount > 0:
            tstart = vis - tcount
            indices[r, k_sel * cr : k_sel * cr + tcount] = torch.arange(tstart, vis, device = device, dtype = torch.int32)

    scale = hd ** -0.5
    if paged:
        bt0 = torch.randperm(pages, device = device, dtype = torch.int32)
        bt = bt0.unsqueeze(0).expand(R, -1).contiguous()
        ref = qsa_sparse_attend_rows(q, k, v, indices, scale, block_table = bt, page_size = PAGE_SIZE)
        got = qsa_sparse_attend_union(q, k, v, pool_idx, pos0, k_sel, cr, scale, block_table = bt0, page_size = PAGE_SIZE)
    else:
        ref = qsa_sparse_attend_rows(q, k, v, indices, scale)
        got = qsa_sparse_attend_union(q, k, v, pool_idx, pos0, k_sel, cr, scale)
    assert_rel_close(got, ref, 3e-3)


@pytest.mark.parametrize("k_bits,v_bits", [
    (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 8),
    (8, 4), (6, 3), (2, 8),
])
@pytest.mark.parametrize("R,pos0,H,kvh,hd,cr,k_sel", [
    (257, 1025, 24, 2, 256, 4, 128),  # Qwen3.8/4 geometry, hd=256, unaligned R/pos0
    (260, 0,    16, 2, 128, 8, 32),   # hd=128, CR=8, G=8, pos0=0
])
@torch.inference_mode()
def test_qsa_sparse_union_qc_matches_rows(device, R, pos0, H, kvh, hd, cr, k_sel, k_bits, v_bits):
    torch.manual_seed(R + pos0 + cr + k_bits * 13 + v_bits)
    total_len = pos0 + R
    pages = -(-total_len // PAGE_SIZE) + 1
    kv_rows = pages * PAGE_SIZE
    q = torch.randn((R, H, hd), dtype = torch.half, device = device) * 0.5
    k = torch.randn((kv_rows, kvh, hd), dtype = torch.half, device = device) * 0.5
    v = torch.randn((kv_rows, kvh, hd), dtype = torch.half, device = device) * 0.5
    kp = -(-k_sel // 32) * 32
    pool_idx = torch.full((R, kp), -1, dtype = torch.int32, device = device)
    for r in range(R):
        nb_complete = (pos0 + r + 1) // cr
        if nb_complete > 0:
            n_pick = min(k_sel, max(1, nb_complete - (1 if (pos0 + r + 1) % cr == 0 and nb_complete > 1 else 0)))
            pool_idx[r, :n_pick] = torch.randperm(nb_complete, device = device)[:n_pick].int()

    k_pad = -(-(k_sel * cr + cr - 1) // 32) * 32
    indices = torch.full((R, k_pad), -1, dtype = torch.int32, device = device)
    p_exp = pool_idx[:, :k_sel].unsqueeze(-1) * cr + torch.arange(cr, device = device, dtype = torch.int32)
    p_exp = torch.where(pool_idx[:, :k_sel].unsqueeze(-1) >= 0, p_exp, -1).reshape(R, k_sel * cr)
    indices[:, :k_sel * cr] = p_exp
    for r in range(R):
        vis = pos0 + r + 1
        tcount = vis % cr
        if tcount > 0:
            tstart = vis - tcount
            indices[r, k_sel * cr : k_sel * cr + tcount] = torch.arange(tstart, vis, device = device, dtype = torch.int32)

    qk, sk, _ = quant_roundtrip(k.view(kv_rows, kvh * hd), k_bits)
    qv, sv, _ = quant_roundtrip(v.view(kv_rows, kvh * hd), v_bits)
    qk_p = qk.view(pages, PAGE_SIZE, -1)
    qv_p = qv.view(pages, PAGE_SIZE, -1)
    sk_p = sk.view(pages, PAGE_SIZE, -1)
    sv_p = sv.view(pages, PAGE_SIZE, -1)
    qc = (sk_p, sv_p, k_bits, v_bits)

    scale = hd ** -0.5
    bt0 = torch.randperm(pages, device = device, dtype = torch.int32)
    bt = bt0.unsqueeze(0).expand(R, -1).contiguous()
    ref = qsa_sparse_attend_rows(
        q, qk_p, qv_p, indices, scale,
        block_table = bt, page_size = PAGE_SIZE, qc = qc, n_kv_heads = kvh,
    )
    got = qsa_sparse_attend_union(
        q, qk_p, qv_p, pool_idx, pos0, k_sel, cr, scale,
        block_table = bt0, page_size = PAGE_SIZE, qc = qc, n_kv_heads = kvh,
    )
    assert_rel_close(got, ref, 3e-3)
