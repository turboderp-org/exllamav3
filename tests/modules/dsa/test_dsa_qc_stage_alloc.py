"""
_stage_packed_pool (DSA prefill over a quantized MLA/DSA cache) dequantizes the referenced
window into an fp16 transient rounded up to a power of two in entries. The rounding must never
allocate past the pool itself: a window spanning a pool just above 2^k entries would otherwise
nearly double the transient, and MLAttention.autosplit_extra_measure (a window spanning the
whole pool) would reserve that doubled size on each device holding a DSA layer. The staged rows
are the window's pages read through the block table: the latent as the cache dequantizes it,
the rope part as stored.
"""

import pytest
import torch

from exllamav3.modules.attention_fn.dsa_triton import _stage_packed_pool
from testlib.attention import quant_roundtrip

P, D_c, D_r, bits = 256, 64, 16, 4        # narrow latent: the sizing is per entry, D_c only scales it


@pytest.mark.parametrize("pool_entries, pool_len, alloc_rows", [
    (524288 + P, 524288 + P, 524288 + P),      # window spans a pool just past 2^19: capped
    (600064, 600064, 600064),                  # window spans the pool: capped
    (600064, 524288 + 1, 600064),              # window rounds past the pool: capped at the pool
    (600064, 300000, 1 << 19),                 # window rounds inside the pool: pow2 as before
    (524288, 524288, 524288),                  # pool is 2^19: pow2 as before
    (1 << 20, 100, P),                         # short window: one page as before
])
def test_stage_transient_never_past_pool(device, pool_entries, pool_len, alloc_rows):
    torch.manual_seed(pool_entries + pool_len)
    pages = pool_entries // P
    latent = (torch.randn((pages, P, D_c), device = device) * 0.1).half()
    pool_c, pool_s, deq = quant_roundtrip(latent, bits)
    del latent
    pool_r = torch.randn((pages, P, D_r), device = device).half()
    order = torch.randperm(pages, device = device)
    bt = order.to(torch.int32).unsqueeze(0)

    pc, pr, bt_staged = _stage_packed_pool(pool_c, (pool_s, bits), pool_r, bt, P, pool_len, D_c, D_r)

    npw = -(-pool_len // P)
    assert pc.shape == (npw, P, D_c) and pc.dtype == torch.half
    assert pr.shape == (npw, P, D_r)
    assert torch.equal(bt_staged, torch.arange(npw, dtype = torch.int32, device = device).unsqueeze(0))
    alloc = pc.untyped_storage().nbytes()   # (an int: a failing assert must not repr the storage)
    assert alloc == alloc_rows * D_c * 2

    # (the unrotation is a small fp16 dot; the rope part is a copy)
    err = (pc.float() - deq[order[:npw]].float()).abs().max().item()
    assert err <= 1e-3, f"staged latent err {err:.3e}"
    assert torch.equal(pr, pool_r[order[:npw]])
