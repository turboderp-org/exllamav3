"""Parity test for DSAIndexer tiled top-k selection (256x131072 vs legacy 1024x8192)."""
import pytest
import torch
from exllamav3.modules.qsa_indexer import DSAIndexer


@pytest.mark.parametrize("past_len, seq", [
    (8192, 64),
    (20000, 300),
    (135000, 16),   # Spans multiple 131072-token tiles
])
def test_dsa_sel_tile_matches_legacy_8192(device, past_len, seq):
    """DSAIndexer 256x131072 produces the exact same top-k token sets as 1024x8192."""
    H_i, D_i, K_sel, PAGE_SIZE = 4, 128, 2048, 256
    k_pad = K_sel
    T_total = past_len + seq
    n_pages = (T_total + PAGE_SIZE - 1) // PAGE_SIZE
    g = torch.Generator().manual_seed(42 + past_len)
    k_pool = torch.randn((n_pages * PAGE_SIZE, D_i), generator=g).half().to(device)
    bt_b = torch.arange(n_pages, dtype=torch.int32, device=device)
    q_c = torch.randn((seq, H_i, D_i), generator=g).half().to(device)
    w_c = torch.randn((seq, H_i), generator=g).half().to(device)

    idx = DSAIndexer(config=None, key="test", hidden_size=256, n_heads=H_i, head_dim=D_i, token_budget=K_sel)
    out_new = idx._select_row_indices(q_c, w_c, k_pool, past_len, T_total, bt_b, k_pad)

    idx.SEL_SLAB = 1024
    idx.SEL_TILE = 8192
    out_old = idx._select_row_indices(q_c, w_c, k_pool, past_len, T_total, bt_b, k_pad)

    for r in (0, seq // 2, seq - 1):
        assert set(out_new[r].tolist()) == set(out_old[r].tolist()), f"Top-K mismatch at row {r}"
