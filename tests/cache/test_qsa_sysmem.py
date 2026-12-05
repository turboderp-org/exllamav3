"""
Unit tests for tiered pinned-RAM QSA KV cache (exllamav3/cache/qsa.py) and its interaction with
CPUPageCache and PageTable defrag rotation. No GPU or model weights required: stubs exllamav3_ext
and exercises CPU/meta-state transitions on tiny synthetic pages.
"""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.cache.qsa import CacheLayer_qsa, CacheLayer_qsa_quant, _qsa_hot_pages
from exllamav3.generator.cpu_cache import CPUPageCache
from testlib.cache import page

pytestmark = pytest.mark.nogpu


def _make_attention(head_dim: int = 8, num_kv_heads: int = 2, compress_ratio: int = 4, index_head_dim: int = 16):
    idx = SimpleNamespace(head_dim = index_head_dim, compress_ratio = compress_ratio)
    return SimpleNamespace(
        num_kv_heads = num_kv_heads,
        head_dim = head_dim,
        v_head_dim = head_dim,
        qsa_indexer = idx,
    )


def _alloc_tiny_sysmem_layer(monkeypatch, quant: bool = False, total_pages: int = 12, hot_pages: int = 8):
    monkeypatch.setenv("EXL3_QSA_KV_SYSMEM", "1")
    monkeypatch.setenv("EXL3_QSA_HOT_PAGES", str(hot_pages))
    monkeypatch.setenv("EXL3_QSA_SINK_PAGES", "2")
    monkeypatch.setenv("EXL3_QSA_WARM_BUDGET", "2")
    monkeypatch.setattr("exllamav3.cache.qsa.ROCM", False)

    # Avoid requiring a live CUDA allocator for pin_memory/device tensors during CPU-only tests
    orig_zeros = torch.zeros

    def fake_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        kwargs["device"] = "cpu"
        return orig_zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", fake_zeros)

    attn = _make_attention()
    max_tokens = total_pages * PAGE_SIZE
    if quant:
        layer = CacheLayer_qsa_quant(None, attn, cache_id = 0, max_num_tokens = max_tokens, k_bits = 8, v_bits = 8)
    else:
        layer = CacheLayer_qsa(None, attn, cache_id = 0, max_num_tokens = max_tokens)
    layer.alloc(torch.device("cpu"))
    return layer


def test_sysmem_get_tensors_excludes_hot_only_raw_k(monkeypatch):
    layer = _alloc_tiny_sysmem_layer(monkeypatch, quant = False, total_pages = 12, hot_pages = 8)
    tensors = layer.get_tensors()
    assert layer.raw_k.shape[0] == 8
    assert all(t is not layer.raw_k for t in tensors)
    assert all(t.shape[0] == 12 for t in tensors if t is not None)
    assert layer.storage_size() > 0


def test_sysmem_quant_get_tensors_excludes_hot_only_raw_k(monkeypatch):
    layer = _alloc_tiny_sysmem_layer(monkeypatch, quant = True, total_pages = 12, hot_pages = 8)
    tensors = layer.get_tensors()
    assert layer.raw_k.shape[0] == 8
    assert all(t is not layer.raw_k for t in tensors)
    assert all(t.shape[0] == 12 for t in tensors if t is not None)
    assert layer.storage_size() > 0


def test_sysmem_cpu_page_cache_store_and_fetch_past_hot_pages(monkeypatch):
    layer = _alloc_tiny_sysmem_layer(monkeypatch, quant = False, total_pages = 12, hot_pages = 8)
    # Use a plain non-pinned arena view on CPU-only test environments
    import exllamav3.generator.cpu_cache as cc_mod

    class FakeArena:
        def __init__(self, size, name = ""):
            self.tensor = torch.zeros(size, dtype = torch.uint8)
            self.map = True
            self.pinned = False

        def close(self):
            self.map = None

    monkeypatch.setattr(cc_mod, "PinnedArena", FakeArena)
    cache_obj = SimpleNamespace(layers = {0: layer})
    tier = CPUPageCache([cache_obj], max_size = 4 * 1024 * 1024)

    # Populate a page index >= hot_pages (e.g. page 10 >= 8) in the hot pool and flush via store()
    slot = layer.ensure_gpu_pages([10], load_from_cpu = False)[0]
    layer.gpu_k[slot].fill_(3.5)
    layer.gpu_v[slot].fill_(-2.0)
    layer.pooled[10].fill_(1.25)
    layer.slot_dirty[slot] = True

    p10 = page(tag = 10, page_index = 10)
    tier.store(p10, serial = 1)

    # Corrupt CPU backing of page 10, then fetch it back and verify exact restoration & full-page mark
    layer.k[10].zero_()
    layer.v[10].zero_()
    layer.pooled[10].zero_()
    tier.fetch(p10.phash, page_index = 10, serial = 2)

    assert torch.allclose(layer.k[10], torch.full_like(layer.k[10], 3.5))
    assert torch.allclose(layer.v[10], torch.full_like(layer.v[10], -2.0))
    assert torch.allclose(layer.pooled[10], torch.full_like(layer.pooled[10], 1.25))
    assert layer._page_written_end[10] == PAGE_SIZE
    assert layer._raw_k_tail_block[10] == -1
    tier.close()


def test_sysmem_defrag_preserves_and_rotates_raw_k_tail(monkeypatch):
    layer = _alloc_tiny_sysmem_layer(monkeypatch, quant = False, total_pages = 12, hot_pages = 8)
    # Write partial 4-token tail (e.g. 6 tokens -> last 2 tokens at [4:6]) on page 9
    slot = layer.ensure_gpu_pages([9], load_from_cpu = False)[0]
    layer.raw_k[slot, 4:6].fill_(7.25)
    layer._page_written_end[9] = 6
    layer.slot_dirty[slot] = True

    # Simulate PageTable.defrag() sequence: flush dirty -> clear_hot_slots_keep_tail -> rotate_sysmem_meta
    assert layer.flush_all_dirty_to_cpu(non_blocking = False)
    assert layer._raw_k_tail_block[9] == 4
    layer.clear_hot_slots_keep_tail()

    # Rotate page 9 -> page 2 (swap via temp -1: dst -1 <- 9, 9 <- 2, 2 <- -1)
    rotations = [-1, 9, 9, 2, 2, -1]
    layer.rotate_sysmem_meta(rotations)

    assert layer._page_written_end[2] == 6
    assert layer._raw_k_tail_block[2] == 4
    assert torch.allclose(layer._raw_k_tail_cpu[2, :2], torch.full((2, layer.index_head_dim), 7.25, dtype = torch.half))

    # Restoring page 2 into a hot slot restores the residual raw_k tokens
    new_slot = layer.ensure_gpu_pages([2], load_from_cpu = True)[0]
    assert torch.allclose(layer.raw_k[new_slot, 4:6], torch.full((2, layer.index_head_dim), 7.25, dtype = torch.half))


def test_sysmem_prepare_bc_attn_negative_cold_pages_and_dense_guard(monkeypatch):
    layer = _alloc_tiny_sysmem_layer(monkeypatch, quant = False, total_pages = 12, hot_pages = 8)
    bt_cpu = torch.arange(12, dtype = torch.int32).unsqueeze(0)
    cs_cpu = torch.tensor([10 * PAGE_SIZE + 5], dtype = torch.int32)

    # Dense regime beyond hot_pages must decline bc_attn rather than passing negative cold-page indices
    assert layer.prepare_bc_attn_sysmem(bt_cpu, cs_cpu, seqlen = 1, is_sparse = False) is None

    # Sparse regime succeeds, keeps write page 10 hot, and encodes uncached pages as (-1 - phys_page)
    kv_bt = layer.prepare_bc_attn_sysmem(bt_cpu, cs_cpu, seqlen = 1, is_sparse = True)
    assert kv_bt is not None
    assert int(kv_bt[0, 10].item()) >= 0
    # At least one middle page outside sink (0..1) and recent should be cold-encoded < 0
    assert any(int(kv_bt[0, p].item()) == (-1 - p) for p in range(10))
