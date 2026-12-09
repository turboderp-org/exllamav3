import math
import pytest
import torch
from exllamav3.constants import PAGE_SIZE
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.attention_fn.qsa_triton import (
    qsa_sparse_attend_rows,
    qsa_sparse_attend_union,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA required")
@pytest.mark.parametrize("bits", [4, 6, 8])
def test_qsa_quant_union_matches_rows(bits: int):
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    H, KVH, HD, CR, K_SEL = 16, 2, 256, 4, 256
    R, pos0 = 512, 2048
    total_tok = pos0 + R
    n_pages = (total_tok + PAGE_SIZE - 1) // PAGE_SIZE
    num_pages_alloc = n_pages + 4
    sm_scale = 1.0 / math.sqrt(HD)

    k_fp16 = torch.randn((1, total_tok, KVH, HD), dtype = torch.half, device = dev) * 0.5
    v_fp16 = torch.randn((1, total_tok, KVH, HD), dtype = torch.half, device = dev) * 0.5
    qk = torch.zeros((num_pages_alloc, PAGE_SIZE, KVH * HD * bits // 32), dtype = torch.int32, device = dev)
    qv = torch.zeros((num_pages_alloc, PAGE_SIZE, KVH * HD * bits // 32), dtype = torch.int32, device = dev)
    sk = torch.zeros((num_pages_alloc, PAGE_SIZE, KVH * HD // 32), dtype = torch.half, device = dev)
    sv = torch.zeros((num_pages_alloc, PAGE_SIZE, KVH * HD // 32), dtype = torch.half, device = dev)

    bt = torch.randperm(num_pages_alloc, dtype = torch.int32, device = dev)[:n_pages].contiguous()
    cs = torch.tensor([0], dtype = torch.int32, device = dev)
    ext.quant_cache_paged(k_fp16, qk, sk, v_fp16, qv, sv, cs, bt.unsqueeze(0), PAGE_SIZE, total_tok, 0.0, True)

    q = torch.randn((R, H, HD), dtype = torch.half, device = dev) * 0.5
    kp_pool = -(-K_SEL // 32) * 32
    pool_idx = torch.full((R, kp_pool), -1, dtype = torch.int32, device = dev)
    base_sel = torch.randperm(pos0 // CR, device = dev, dtype = torch.int32)[:K_SEL]
    for r in range(R):
        nb_r = (pos0 + r + 1) // CR
        sel = base_sel.clone()
        n_mut = K_SEL // 8
        sel[:n_mut] = torch.randint(0, nb_r, (n_mut,), device = dev, dtype = torch.int32)
        sel = torch.unique(sel)[:K_SEL]
        pool_idx[r, :sel.numel()] = sel

    k_pad = -(-(K_SEL * CR + CR - 1) // 32) * 32
    indices = torch.full((R, k_pad), -1, dtype = torch.int32, device = dev)
    for r in range(R):
        qpos = pos0 + r
        valid_b = pool_idx[r][pool_idx[r] >= 0]
        toks = (valid_b.unsqueeze(1) * CR + torch.arange(CR, device = dev, dtype = torch.int32).unsqueeze(0)).flatten()
        tail_start = (qpos // CR) * CR
        tail = torch.arange(tail_start, qpos + 1, device = dev, dtype = torch.int32)
        all_t = torch.cat([toks[toks < tail_start], tail])
        indices[r, :all_t.numel()] = all_t

    qc = (sk, sv, bits, bits)
    bt_rows = bt.unsqueeze(0).expand(R, -1).contiguous()
    o_ref = qsa_sparse_attend_rows(
        q, qk, qv, indices, sm_scale,
        block_table = bt_rows, page_size = PAGE_SIZE, qc = qc, n_kv_heads = KVH,
    )
    o_uni = qsa_sparse_attend_union(
        q, qk, qv, pool_idx, pos0, K_SEL, CR, sm_scale,
        block_table = bt, page_size = PAGE_SIZE, qc = qc, n_kv_heads = KVH,
    )
    max_diff = (o_ref.float() - o_uni.float()).abs().max().item()
    assert max_diff < 1e-2, f"Q{bits} union vs rows max_diff={max_diff}"
