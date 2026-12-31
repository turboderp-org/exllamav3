import pytest
import torch
from exllamav3.ext import exllamav3_ext as ext


@pytest.mark.parametrize("hidden_dim", [2560, 258])  # vectorized (mod 4) and scalar fallback
def test_exl3_moe_gather_fp16_matches_fp32(hidden_dim):
    torch.manual_seed(123)
    dev = "cuda:0"
    tokens, topk, num_ex = 512, 8, 32
    expert_ids = torch.randint(0, num_ex, (tokens, topk), dtype=torch.long, device=dev)
    flat_expert = expert_ids.reshape(-1)
    order = torch.argsort(flat_expert, stable=True)
    inv_order = torch.empty_like(order)
    inv_order[order] = torch.arange(order.numel(), device=dev)
    counts = torch.bincount(flat_expert, minlength=num_ex)
    starts = torch.cumsum(counts, 0) - counts
    slot_base = starts.clone()
    slot_kind = torch.full((num_ex,), 2, dtype=torch.long, device=dev)
    weights = torch.rand(tokens * topk, dtype=torch.half, device=dev)
    scratch_f32 = torch.randn((tokens * topk, hidden_dim), dtype=torch.float, device=dev) * 0.25
    scratch_f16 = scratch_f32.half()

    out_f32 = torch.zeros((tokens, hidden_dim), dtype=torch.float, device=dev)
    out_f16 = torch.zeros((tokens, hidden_dim), dtype=torch.float, device=dev)
    ext.exl3_moe_gather(out_f32, scratch_f32, flat_expert, inv_order, starts, slot_base, slot_kind, weights)
    ext.exl3_moe_gather(out_f16, scratch_f16, flat_expert, inv_order, starts, slot_base, slot_kind, weights)

    # Comparing against float-promoted fp16 scratch must be bit-identical (exact same fp32 sums)
    out_ref = torch.zeros((tokens, hidden_dim), dtype=torch.float, device=dev)
    ext.exl3_moe_gather(out_ref, scratch_f16.float(), flat_expert, inv_order, starts, slot_base, slot_kind, weights)
    assert torch.equal(out_f16, out_ref)

    rel = (out_f32 - out_f16).norm() / out_f32.norm().clamp_min(1e-6)
    assert rel < 1e-3
