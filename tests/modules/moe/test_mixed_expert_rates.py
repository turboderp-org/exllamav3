"""
BlockSparseMLP.load_local() builds per-projection MultiLinear bundles (gate / up / down) that assume a uniform
bitrate K and codebook (mcg / mul1) across all local experts in a projection. When experts within a projection mix
bitrates or codebooks, only the affected layer must fall back to the per-expert path while uniform layers (and
layers whose projections differ only *between* gate/up/down) stay on the fused paths.
"""

import pytest
import torch
import torch.nn.functional as F

from exllamav3.model.config import NullConfig
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.linear import Linear
from exllamav3.modules.quant.exl3 import LinearEXL3
from exllamav3.modules.quant.fp16 import LinearFP16
from testlib.exl3 import rand_scale, rand_trellis


def _make_exl3_linear(config, key, in_f, out_f, K, codebook, gen, device, out_dtype = torch.half):
    lin = Linear(config, key, in_f, out_f, qmap = None, out_dtype = out_dtype)
    trellis = rand_trellis(in_f, out_f, K, gen).to(device)
    suh = rand_scale(in_f, gen).to(device)
    svh = rand_scale(out_f, gen).to(device)
    mcg = torch.zeros(1, dtype = torch.uint32, device = device) if codebook == "mcg" else None
    mul1 = torch.zeros(1, dtype = torch.uint32, device = device) if codebook == "mul1" else None
    lin.inner = LinearEXL3(
        config = config,
        in_features = in_f,
        out_features = out_f,
        suh = suh,
        svh = svh,
        trellis = trellis,
        mcg = mcg,
        mul1 = mul1,
        out_dtype = out_dtype,
        key = key,
    )
    lin.quant_type = "exl3"
    lin.device = device
    return lin


def _build_mlp(device, num_experts, top_k, H, I, proj_specs, gated = True):
    """proj_specs: dict(g=[(K, cb), ...], u=[...], d=[...]) of length num_experts."""
    config = NullConfig()
    gen = torch.Generator().manual_seed(42)
    mlp = BlockSparseMLP(
        config = config,
        key = "model.layers.0.mlp",
        hidden_size = H,
        intermediate_size = I,
        num_experts = num_experts,
        num_experts_per_tok = top_k,
        key_up = "experts.{expert_idx}.up_proj",
        key_gate = "experts.{expert_idx}.gate_proj" if gated else None,
        key_down = "experts.{expert_idx}.down_proj",
        key_routing_gate = "gate",
        interm_dtype = torch.half,
        out_dtype = torch.float,
        activation_fn = "silu" if gated else "relu2",
    )
    mlp.device = device
    # Install fp16 router weights (LinearFP16 stores weight as [in_features, out_features])
    w_gate = (torch.randn((H, num_experts), generator = gen) * 0.1).half().to(device)
    mlp.routing_gate.inner = LinearFP16(H, num_experts, w_gate, None, H, num_experts, key = "gate")
    mlp.routing_gate.quant_type = "fp16"
    mlp.routing_gate.device = device

    mlp.gates = (
        [_make_exl3_linear(config, f"g.{e}", H, I, *proj_specs["g"][e], gen, device) for e in range(num_experts)]
        if gated else []
    )
    mlp.ups = [_make_exl3_linear(config, f"u.{e}", H, I, *proj_specs["u"][e], gen, device) for e in range(num_experts)]
    mlp.downs = [
        _make_exl3_linear(config, f"d.{e}", I, H, *proj_specs["d"][e], gen, device, out_dtype = torch.float)
        for e in range(num_experts)
    ]
    mlp.load_routing()
    mlp.load_local()
    return mlp


def _reference_forward(mlp, x):
    bsz, H = x.shape
    logits = torch.matmul(x.float(), mlp.routing_gate.inner.weight.float())
    probs = torch.softmax(logits, dim = -1)
    weights, sel = torch.topk(probs, mlp.num_experts_per_tok, dim = -1)
    weights = weights / weights.sum(dim = -1, keepdim = True)
    out = torch.zeros((bsz, H), dtype = torch.float, device = x.device)
    for t in range(bsz):
        xt = x[t : t + 1]
        for j in range(mlp.num_experts_per_tok):
            e = int(sel[t, j].item())
            u = mlp.ups[e].forward(xt, {})
            if mlp.gated:
                g = mlp.gates[e].forward(xt, {})
                a = F.silu(g.float()) * u.float()
            else:
                a = F.relu(u.float()).square()
            d = mlp.downs[e].forward(a.half(), {}).float()
            out[t] += d[0] * weights[t, j]
    return out


@torch.inference_mode()
def test_different_rates_between_projections_stay_fused(device):
    """Different K between gate/up and down is still uniform per projection and keeps the fused paths."""
    E = 4
    specs = {
        "g": [(2, "mul1")] * E,
        "u": [(2, "mul1")] * E,
        "d": [(1.5, "mul1")] * E,
    }
    mlp = _build_mlp(device, E, 2, 256, 128, specs)
    try:
        assert mlp.is_quantized
        assert mlp.support_quant_paths
        assert mlp.support_bc_bszn
        assert mlp.bc is not None
        assert mlp.multi_up is not None and mlp.multi_down is not None
        assert mlp.multi_up.K == 2 and mlp.multi_down.K == 1.5
    finally:
        mlp.unload()


@torch.inference_mode()
@pytest.mark.parametrize("case, gated", [
    ("mixed_k", True),
    ("mixed_codebook", True),
    ("mixed_k_gateless", False),
])
def test_mixed_expert_rates_or_codebooks_fall_back(device, case, gated):
    """Mixed K or mixed codebooks within a projection fall back cleanly and match per-expert reference."""
    E = 4
    specs = {
        "g": [(2, "mul1")] * E,
        "u": [(2, "mul1")] * E,
        "d": [(2, "mul1")] * E,
    }
    if case in ("mixed_k", "mixed_k_gateless"):
        specs["d"][0] = (1.5, "mul1")
    else:
        specs["d"][0] = (2, "mcg")

    mlp = _build_mlp(device, E, 2, 256, 128, specs, gated = gated)
    try:
        assert mlp.is_quantized
        assert not mlp.support_quant_paths
        assert not mlp.support_bc_bszn
        assert not mlp.support_fused
        assert mlp.bc is None
        assert mlp.multi_gate is None and mlp.multi_up is None and mlp.multi_down is None

        gen = torch.Generator().manual_seed(7)
        for bsz in (1, 8, 32):
            x = (torch.randn((bsz, 256), generator = gen) * 0.1).half().to(device)
            got = mlp.forward(x.unsqueeze(0), {}).squeeze(0)
            ref = _reference_forward(mlp, x)
            scale = max(ref.abs().max().item(), 1e-4)
            assert (got - ref).abs().max().item() <= 2e-2 * scale, f"{case} bsz={bsz}"
    finally:
        mlp.unload()
