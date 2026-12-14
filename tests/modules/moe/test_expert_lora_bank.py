"""
Unit tests for _ExpertLoRABank (batched routed-expert runtime LoRA):
- build() stacks per-expert A/B tensors and aliases each Linear's dicts onto views of the stack
- add() matches per-expert Linear.apply_lora() in both gather mode (mask=None) and dense masked mode
- build() declines mismatched ranks, dtypes, widths, or multi-adapter attachments cleanly
"""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.modules.block_sparse_mlp import LORA_BANK_GATHER_ASN, _ExpertLoRABank
from exllamav3.modules.linear import Linear


def _make_expert_linears(n_experts: int, k: int, n: int, r: int, device, owner, trim_out: int | None = None):
    gen = torch.Generator(device = device).manual_seed(1234 + k + n)
    out_unpadded = trim_out if trim_out is not None else n
    linears = []
    for e in range(n_experts):
        lin = Linear(
            config = None,
            key = f"experts.{e}.proj",
            in_features = k,
            out_features = out_unpadded,
            pad_to = 128,
            trim_padded_out = trim_out is not None,
        )
        lin.inner = SimpleNamespace()
        lin.lora_a_tensors[owner] = (torch.randn(r, lin.in_features, generator = gen, device = device) * 0.1).half()
        lin.lora_b_tensors[owner] = (torch.randn(r, lin.out_features, generator = gen, device = device) * 0.1).half()
        linears.append(lin)
    return linears


@pytest.mark.parametrize("n_experts, n_asn, use_mask", [
    (16, 8, False),                         # gather mode (decode bsz=1)
    (32, LORA_BANK_GATHER_ASN + 16, True),  # dense masked mode (batched decode, E <= 128)
    (256, LORA_BANK_GATHER_ASN + 16, False),  # high-E MoE keeps gather mode (no E*r blowup)
])
def test_expert_lora_bank_matches_per_expert_apply_lora(device, n_experts, n_asn, use_mask):
    owner = object()
    k, n, r = 256, 128, 8
    gates = _make_expert_linears(n_experts, k, n, r, device, owner)
    ups = _make_expert_linears(n_experts, k, n, r, device, owner)
    downs = _make_expert_linears(n_experts, n, k, r, device, owner, trim_out = 200)

    bank = _ExpertLoRABank.build(gates, ups, downs)
    assert bank is not None

    # Per-expert Linear dicts must now alias the bank's stacks (no second copy)
    sa_up, sb_up = bank.stacks["up"]
    assert ups[0].lora_a_tensors[owner].data_ptr() == sa_up[0].data_ptr()
    assert ups[-1].lora_b_tensors[owner].data_ptr() == sb_up[-1].data_ptr()

    gen = torch.Generator(device = device).manual_seed(99)
    es = torch.randint(0, n_experts, (n_asn,), generator = gen, device = device, dtype = torch.long)
    mask = None
    if use_mask:
        mask = torch.zeros((n_asn, n_experts, 1), dtype = torch.half, device = device)
        mask.view(n_asn, n_experts).scatter_(1, es.unsqueeze(1), 1.0)

    # Test up projection (full padded width)
    x = torch.randn(n_asn, k, generator = gen, device = device).half()
    base_u = torch.randn(n_asn, n, generator = gen, device = device).half()
    got_u = base_u.clone()
    ref_u = base_u.clone()
    bank.add("up", x, es, mask, got_u)
    for i in range(n_asn):
        ups[es[i].item()].apply_lora(x[i:i + 1], ref_u[i:i + 1])
    torch.testing.assert_close(got_u, ref_u, atol = 5e-3, rtol = 5e-3)

    # Test down projection (trimmed output width 200 < padded 256)
    a = torch.randn(n_asn, n, generator = gen, device = device).half()
    base_d = torch.randn(n_asn, 200, generator = gen, device = device).half()
    got_d = base_d.clone()
    ref_d = base_d.clone()
    bank.add("down", a, es, mask, got_d)
    for i in range(n_asn):
        downs[es[i].item()].apply_lora(a[i:i + 1], ref_d[i:i + 1])
    torch.testing.assert_close(got_d, ref_d, atol = 5e-3, rtol = 5e-3)


def test_expert_lora_bank_declines_incompatible_adapters(device):
    owner = object()
    k, n, r = 256, 128, 8

    # Rank mismatch across experts
    ups = _make_expert_linears(4, k, n, r, device, owner)
    downs = _make_expert_linears(4, n, k, r, device, owner)
    ups[2].lora_a_tensors[owner] = torch.zeros(r * 2, k, dtype = torch.half, device = device)
    ups[2].lora_b_tensors[owner] = torch.zeros(r * 2, n, dtype = torch.half, device = device)
    assert _ExpertLoRABank.build([], ups, downs) is None

    # Multiple adapters attached
    ups = _make_expert_linears(4, k, n, r, device, owner)
    downs = _make_expert_linears(4, n, k, r, device, owner)
    other = object()
    ups[0].lora_a_tensors[other] = ups[0].lora_a_tensors[owner].clone()
    ups[0].lora_b_tensors[other] = ups[0].lora_b_tensors[owner].clone()
    assert _ExpertLoRABank.build([], ups, downs) is None

    # Non-fp16 dtype
    ups = _make_expert_linears(4, k, n, r, device, owner)
    downs = _make_expert_linears(4, n, k, r, device, owner)
    ups[0].lora_a_tensors[owner] = ups[0].lora_a_tensors[owner].float()
    assert _ExpertLoRABank.build([], ups, downs) is None

    # Width mismatch vs Linear.in_features
    ups = _make_expert_linears(4, k, n, r, device, owner)
    downs = _make_expert_linears(4, n, k, r, device, owner)
    ups[0].lora_a_tensors[owner] = torch.zeros(r, k - 16, dtype = torch.half, device = device)
    assert _ExpertLoRABank.build([], ups, downs) is None


@pytest.mark.nogpu
def test_expert_lora_bank_releases_prestack_and_unload_allocations():
    """Stacking must drop original per-expert allocations even after Linear.lora_sync()
    bound them into _lora_graph_src / BC_LoRA, and bumping lora_epoch on unload must
    release the stacked bank immediately without waiting for another forward pass."""
    import gc
    import weakref
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    from exllamav3.modules.linear import bump_runtime_lora_epoch

    class FakeBC:
        def __init__(self):
            self.a = self.b = None
        def set_lora(self, a, b):
            self.a, self.b = a, b
        def has_lora(self):
            return self.a is not None

    owner = object()
    k, n, r = 128, 128, 4
    cpu = torch.device("cpu")
    ups = _make_expert_linears(4, k, n, r, cpu, owner)
    downs = _make_expert_linears(4, n, k, r, cpu, owner)
    orig_refs = []
    for lin in (*ups, *downs):
        lin.device = cpu
        lin.quant_type = "exl3"
        lin.inner = SimpleNamespace(bc = FakeBC())
        orig_refs.append(weakref.ref(lin.lora_a_tensors[owner]))
        orig_refs.append(weakref.ref(lin.lora_b_tensors[owner]))
        # Simulate LoRA.from_directory() -> _sync_graphs() binding the pre-stack tensors
        assert lin.lora_sync()
        assert lin.inner.bc.has_lora()

    layer = BlockSparseMLP.__new__(BlockSparseMLP)
    layer.device = cpu
    layer.gated = False
    layer.gates = []
    layer.ups = ups
    layer.downs = downs
    layer.num_experts = 4
    layer.num_local_experts = 4
    layer.routing_gate = None
    layer.routing_cfg = None
    layer.shared_gate = None
    layer.shared_experts = None
    layer.bc_sh_exp = False
    layer._lora_epoch = -1
    layer._experts_lora = False
    layer._sh_fused_lora = False
    layer._shared_gate_lora = False
    layer._router_lora_cfg = None
    layer._lora_bank = None
    layer._lora_hook_registered = False

    layer._lora_refresh()
    assert layer._lora_bank is not None
    gc.collect()
    # Every original per-expert allocation must be gone (no VRAM doubling)
    assert all(ref() is None for ref in orig_refs)
    # BC_LoRA now holds contiguous views into the stacks
    sa_up, sb_up = layer._lora_bank.stacks["up"]
    assert ups[0].inner.bc.a.data_ptr() == sa_up[0].data_ptr()
    assert ups[0].inner.bc.b.data_ptr() == sb_up[0].data_ptr()

    stack_refs = [weakref.ref(t) for pair in layer._lora_bank.stacks.values() for t in pair]
    del sa_up, sb_up

    # Simulate LoRA.unload(): pop dicts, bump epoch (clears _lora_bank via hook), sync graphs
    for lin in (*ups, *downs):
        lin.lora_a_tensors.pop(owner)
        lin.lora_b_tensors.pop(owner)
    bump_runtime_lora_epoch()
    for lin in (*ups, *downs):
        lin.lora_sync()
    gc.collect()

    assert layer._lora_bank is None
    assert all(ref() is None for ref in stack_refs)


def test_expert_lora_bank_declines_without_mutating_earlier_groups():
    """If a later projection group fails validation, earlier groups must remain unmutated."""
    owner = object()
    cpu = torch.device("cpu")
    ups = _make_expert_linears(4, 128, 128, 4, cpu, owner)
    downs = _make_expert_linears(4, 128, 128, 4, cpu, owner)
    # Break rank uniformity on down[1] while up is valid
    downs[1].lora_a_tensors[owner] = torch.randn(8, 128, dtype = torch.half)
    downs[1].lora_b_tensors[owner] = torch.randn(8, 128, dtype = torch.half)
    orig_up_ptrs = [(l.lora_a_tensors[owner].data_ptr(), l.lora_b_tensors[owner].data_ptr()) for l in ups]

    assert _ExpertLoRABank.build([], ups, downs) is None
    assert [(l.lora_a_tensors[owner].data_ptr(), l.lora_b_tensors[owner].data_ptr()) for l in ups] == orig_up_ptrs
