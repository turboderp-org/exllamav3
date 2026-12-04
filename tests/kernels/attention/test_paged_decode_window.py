"""
Sliding-window decode in the Triton paged flash-decoding kernel at long context: the kv splits cover only the
window, so for a window far shorter than the sequence the result must match the fp32 reference
testlib.attention.ref_attn over the window, for any split count (including more splits than window tiles), causal
and bidirectional (DFlash drafters), q_len 1..8.
"""
import pytest
import torch

from exllamav3.modules.attention_fn.triton_paged import (
    paged_attn_triton_decode,
    paged_attn_triton_prefill,
    varlen_attn_triton,
)
from testlib.attention import gather_pages, rand_paged_cache, ref_attn
from testlib.compare import assert_rel_close


@pytest.mark.parametrize("past,window", [(40000, 2048), (5000, 2048), (1500, 2048), (9000, 256)])
@pytest.mark.parametrize("q_len", [1, 8])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("num_splits", [None, 1, 3, 64])
def test_decode_window_long(device, past, window, q_len, causal, num_splits):
    torch.manual_seed(past + window + q_len)
    B, KVH, H, D = 1, 8, 32, 128
    T = past + q_len
    kc, vc, bt, sl = rand_paged_cache(B, T + 8, KVH, D, past, device)
    k = torch.randn((B, q_len, KVH, D), dtype = torch.half, device = device)
    v = torch.randn_like(k)
    q = torch.randn((B, q_len, H, D), dtype = torch.half, device = device)
    out = paged_attn_triton_decode(q, k, v, kc, vc, bt, sl, causal = causal,
                                   window_size = (window, 0 if causal else -1), num_splits = num_splits)
    ref = ref_attn(q, gather_pages(kc, bt, T), gather_pages(vc, bt, T), causal = causal, window = window)
    assert_rel_close(out, ref, 8e-3)


@pytest.mark.parametrize("seq_len,win", [(300, (64, 64)), (700, (128, 32)), (512, (256, 0))])
@pytest.mark.parametrize("num_splits", [1, 4])
def test_noncausal_window_right_prefill_and_varlen(device, seq_len, win, num_splits):
    torch.manual_seed(seq_len + win[0] + win[1] + num_splits)
    B, KVH, H, D = 1, 8, 32, 128
    q = torch.randn((B, seq_len, H, D), dtype = torch.half, device = device)
    k = torch.randn((B, seq_len, KVH, D), dtype = torch.half, device = device)
    v = torch.randn((B, seq_len, KVH, D), dtype = torch.half, device = device)
    scale = D ** -0.5

    g = H // KVH
    qf = q.float().permute(0, 2, 1, 3)
    kf = k.float().repeat_interleave(g, dim = 2).permute(0, 2, 3, 1)
    vf = v.float().repeat_interleave(g, dim = 2).permute(0, 2, 1, 3)
    scores = torch.matmul(qf, kf) * scale
    pos = torch.arange(seq_len, device = device)
    mask = (pos[None, :] >= pos[:, None] - win[0]) & (pos[None, :] <= pos[:, None] + win[1])
    scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
    ref = torch.matmul(torch.softmax(scores, dim = -1), vf).permute(0, 2, 1, 3).half()

    page_size = 256
    n_pages = (seq_len + page_size - 1) // page_size
    kc = torch.zeros((n_pages, page_size, KVH, D), dtype = torch.half, device = device)
    vc = torch.zeros_like(kc)
    bt = torch.arange(n_pages, dtype = torch.int32, device = device).unsqueeze(0)
    cs = torch.zeros((B,), dtype = torch.int32, device = device)
    out_p = paged_attn_triton_prefill(
        q, None, None, kc, vc, bt, cs, k_new = k, v_new = v,
        causal = False, softmax_scale = scale, window_size = win, max_kv_len = seq_len, num_splits = num_splits,
    )
    assert_rel_close(out_p, ref, 8e-3)

    if num_splits == 1:
        cu = torch.tensor([0, seq_len], dtype = torch.int32, device = device)
        out_v = varlen_attn_triton(
            q[0], k[0], v[0], cu, seq_len, causal = False, softmax_scale = scale, window_size = win,
        ).unsqueeze(0)
        assert_rel_close(out_v, ref, 8e-3)
