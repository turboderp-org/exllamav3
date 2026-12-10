"""
CacheLayer_nvfp4: tokens written directly or through the dequantized fp16 pool come back from get_kv as the reference
NVFP4 round trip, attention through dispatch matches an fp16 cache holding the same values, the sliding window is
ignored (every valid token is dequantized), copy_page moves all four tensors, and bad head dims are rejected.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from exllamav3.cache import CacheLayer_fp16, CacheLayer_nvfp4
from exllamav3.constants import PAGE_SIZE
from testlib.nvfp4 import nvfp4_quant_ref, nvfp4_dequant_ref

KV_HEADS, HEAD_DIM = 2, 256
MAX_TOKENS = 4 * PAGE_SIZE


def _attn(head_dim = HEAD_DIM):
    return SimpleNamespace(num_kv_heads = KV_HEADS, head_dim = head_dim)


def _ref(x):
    return nvfp4_dequant_ref(*nvfp4_quant_ref(x))


def _layer(device):
    layer = CacheLayer_nvfp4(None, _attn(), 0, MAX_TOKENS)
    layer.alloc(device)
    bt = torch.arange(MAX_TOKENS // PAGE_SIZE, dtype = torch.int32, device = device).unsqueeze(0)
    return layer, bt


def _kv(n, device, seed = 0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(1, n, KV_HEADS, HEAD_DIM, generator = g).half().to(device) for _ in range(2))


def _sl(n, device):
    return torch.tensor([n], dtype = torch.int32, device = device)


def _rows(pool, n):
    return pool.view(-1, KV_HEADS, HEAD_DIM)[:n]


@torch.inference_mode()
def test_nvfp4_layer_direct_then_get_kv(device):
    layer, bt = _layer(device)
    k, v = _kv(300, device)
    layer.update_kv_direct(_sl(0, device), bt, k, v, 300)
    kp, vp = layer.get_kv(_sl(300, device), bt)
    assert torch.equal(_rows(kp, 300), _ref(k[0]))
    assert torch.equal(_rows(vp, 300), _ref(v[0]))


@torch.inference_mode()
def test_nvfp4_layer_update_kv_from_pool(device):
    layer, bt = _layer(device)
    k, v = _kv(300, device)
    kn, vn = _kv(10, device, seed = 1)
    layer.update_kv_direct(_sl(0, device), bt, k, v, 300)
    kp, vp = layer.get_kv(_sl(300, device), bt)
    kp.view(-1, KV_HEADS, HEAD_DIM)[300:310] = kn[0]
    vp.view(-1, KV_HEADS, HEAD_DIM)[300:310] = vn[0]
    layer.update_kv(_sl(300, device), bt, kp, vp, 10)
    kp, vp = layer.get_kv(_sl(310, device), bt)
    assert torch.equal(_rows(kp, 310), _ref(torch.cat((k[0], kn[0]))))
    assert torch.equal(_rows(vp, 310), _ref(torch.cat((v[0], vn[0]))))


@torch.inference_mode()
def test_nvfp4_dispatch_matches_fp16(device):
    from exllamav3.modules.attention_fn import attn_dispatch
    layer, bt = _layer(device)
    ref_layer = CacheLayer_fp16(None, _attn(), 0, MAX_TOKENS)
    ref_layer.alloc(device)
    k, v = _kv(300, device)
    layer.update_kv_direct(_sl(0, device), bt, k, v, 300)
    _rows(ref_layer.k, 300).copy_(_ref(k[0]))
    _rows(ref_layer.v, 300).copy_(_ref(v[0]))

    g = torch.Generator().manual_seed(2)
    q = torch.randn(1, 10, 2 * KV_HEADS, HEAD_DIM, generator = g).half().to(device)
    kn, vn = _kv(10, device, seed = 3)
    # block amax 0.0185: here quantizing the NVFP4 values again would change the bytes
    kn = (kn.float().view(-1, 16) / kn.float().view(-1, 16).abs().amax(-1, keepdim = True) * 0.0185).half().view_as(kn)
    outs = [
        attn_dispatch(q, a, b, cache = c, block_table = bt, cache_seqlens = _sl(300, device), causal = True)
        for c, a, b in ((layer, kn, vn), (ref_layer, _ref(kn), _ref(vn)))
    ]
    assert torch.equal(outs[0], outs[1])                # the new chunk is attended as NVFP4 too
    kp, _ = layer.get_kv(_sl(310, device), bt)
    assert torch.equal(_rows(kp, 310), _ref(torch.cat((k[0], kn[0]))))


@torch.inference_mode()
def test_nvfp4_get_kv_ignores_window(device):
    layer, bt = _layer(device)
    k, v = _kv(300, device)
    layer.update_kv_direct(_sl(0, device), bt, k, v, 300)
    full = layer.get_kv(_sl(300, device), bt, -1)
    win = layer.get_kv(_sl(300, device), bt, sliding_window = 64)
    for a, b in zip(full, win):
        assert torch.equal(_rows(a, 300), _rows(b, 300))


def test_nvfp4_copy_page_and_sizes():
    src = CacheLayer_nvfp4(None, _attn(), 0, MAX_TOKENS)
    dst = CacheLayer_nvfp4(None, _attn(), 0, MAX_TOKENS)
    src.alloc(torch.device("cpu"))
    dst.alloc(torch.device("cpu"))
    for t in src.get_tensors():
        t.copy_(torch.randint(0, 256, t.shape, dtype = torch.uint8))
    dst.copy_page(src, 1, 2, 100)
    for s, d in zip(src.get_tensors(), dst.get_tensors()):
        assert torch.equal(d[2, :100], s[1, :100])
        assert not d[2, 100:].any() and not d[:2].any() and not d[3:].any()

    token_dim = KV_HEADS * HEAD_DIM
    # K and V: token_dim / 2 packed bytes + token_dim / 16 scale bytes per token each
    assert src.storage_size() == 2 * MAX_TOKENS * token_dim * (1 / 2 + 1 / 16)
    assert src.overhead_size() == 2 * token_dim * 2              # per token, as the TP planner reads it


def test_nvfp4_rejects_bad_head_dim():
    with pytest.raises(AssertionError, match = "multiple of 16"):
        CacheLayer_nvfp4(None, _attn(head_dim = 8), 0, MAX_TOKENS)


def test_mla_rejects_nvfp4():
    from exllamav3.modules.mla_attn import MLAttention
    with pytest.raises(NotImplementedError, match = "not supported for MLA"):
        MLAttention.cache_layer_type(None, CacheLayer_nvfp4, {})
