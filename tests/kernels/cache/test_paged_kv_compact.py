"""
ext.paged_kv_compact: move KV rows from src_indices[k] to position k
(relative to base_pos) through the block table. The generator only calls
it with strictly increasing src_indices (accepted tree nodes in walk
order), which is the contract the kernel's in-place loop relies on.
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext


def _logical(cache, bt, length, device):
    """Logical (length, ...) view of the first `length` positions."""
    pages = bt.shape[1]
    flat = cache[bt.long().view(-1)].view(pages * cache.shape[1], *cache.shape[2:])
    return flat[:length]


@pytest.mark.parametrize("base_pos,src", [
    (0, [0, 2, 3, 5]),
    (0, [1, 2, 3]),
    (6, [0, 1, 3, 4]),   # base crosses a page boundary (page_size 8)
    (8, [0, 2, 4]),
])
def test_compact_increasing_src(device, base_pos, src):
    torch.manual_seed(base_pos * 10 + len(src))
    page_size, n_kv, d = 8, 2, 16
    num_pages = 4
    k = torch.randn((num_pages, page_size, n_kv, d), dtype=torch.half, device=device)
    v = torch.randn_like(k)
    bt = torch.randperm(num_pages, device=device, dtype=torch.int32).unsqueeze(0)
    before_k = _logical(k, bt, base_pos + max(src) + 1, device).clone()
    before_v = _logical(v, bt, base_pos + max(src) + 1, device).clone()

    ext.paged_kv_compact(k, v, bt, base_pos, torch.tensor(src, dtype=torch.int32, device=device))

    after_k = _logical(k, bt, base_pos + len(src), device)
    after_v = _logical(v, bt, base_pos + len(src), device)
    for i, s in enumerate(src):
        torch.testing.assert_close(after_k[base_pos + i], before_k[base_pos + s], atol=0, rtol=0)
        torch.testing.assert_close(after_v[base_pos + i], before_v[base_pos + s], atol=0, rtol=0)
    # Positions before base_pos are untouched.
    if base_pos:
        torch.testing.assert_close(_logical(k, bt, base_pos, device), before_k[:base_pos], atol=0, rtol=0)


def test_compact_identity_is_noop(device):
    k = torch.randn((4, 8, 2, 16), dtype=torch.half, device=device)
    v = torch.randn_like(k)
    bt = torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0)
    k0, v0 = k.clone(), v.clone()
    ext.paged_kv_compact(k, v, bt, 0, torch.tensor([0, 1, 2], dtype=torch.int32, device=device))
    torch.testing.assert_close(k, k0, atol=0, rtol=0)
    torch.testing.assert_close(v, v0, atol=0, rtol=0)


def test_compact_rejects_non_contiguous(device):
    k = torch.randn((4, 16, 2, 16), dtype=torch.half, device=device)[:, ::2]
    v = torch.randn((4, 8, 2, 16), dtype=torch.half, device=device)
    bt = torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0)
    with pytest.raises(RuntimeError):
        ext.paged_kv_compact(k, v, bt, 0, torch.tensor([0, 1], dtype=torch.int32, device=device))
