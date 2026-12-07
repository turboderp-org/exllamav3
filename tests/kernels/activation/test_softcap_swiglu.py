"""
Softcapped SwiGLU of the Inkling2 experts, softcap(g, c_g) * sigmoid(g) * softcap(u, c_u) with softcap(x, c) =
c * tanh(x / c): the elementwise kernel (ext.softcap_swiglu_mul, fp16 and fp32 inputs, in place) and the fused MoE
kernel's activation stage (ext.exl3_moe, MOE_ACT_SOFTCAP) against the formula. The inputs run well past both
caps, so a clamp in place of the tanh, a cap applied to the wrong lane or the caps swapped all fail.
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from testlib.exl3 import act_ref, rand_experts
from testlib.moe import exl3_linear_ref, expert_ptr_tables, experts_to, moe_buffers, routing_layout

C_G, C_U = 4.0, 25.0


@pytest.mark.parametrize("dtype", [torch.half, torch.float])
def test_elementwise(device, dtype):
    gen = torch.Generator().manual_seed(0)
    g = (torch.randn((64, 256), generator = gen) * 6.0).to(device, dtype)
    u = (torch.randn((64, 256), generator = gen) * 40.0).to(device, dtype)
    ref = act_ref("swiglu_softcap", True, g, u, C_G, C_U)
    out = torch.empty((64, 256), dtype = torch.half, device = device)
    ext.softcap_swiglu_mul(g, u, out, C_G, C_U)
    assert (out.float() - ref).abs().max().item() <= 2e-3 * ref.abs().max().item()
    if dtype == torch.half:
        u2 = u.clone()
        ext.softcap_swiglu_mul(g, u2, u2, C_G, C_U)     # in place into the up lane
        assert torch.equal(u2, out)


def test_fused_kernel(device):
    H, I, K, E, TOPK, T, CAP = 256, 256, 4, 8, 2, 48, 128
    gen = torch.Generator().manual_seed(1)
    ex = experts_to(rand_experts(E, H, I, K, gen), device)
    y = (torch.randn((T, H), generator = gen) * 0.05).half().to(device)
    sel = torch.stack([torch.randperm(E, generator = gen)[:TOPK] for _ in range(T)]).to(device)
    w = torch.rand((T, TOPK), generator = gen).half().to(device)
    # caps inside the range the random experts produce
    c_g, c_u = 0.2, 0.5

    ref = torch.zeros((T, H), dtype = torch.float, device = device)
    for e in range(E):
        m = sel == e
        toks = m.any(1).nonzero(as_tuple = True)[0]
        if toks.numel() == 0:
            continue
        x = y.index_select(0, toks)
        g = exl3_linear_ref(x, *ex["g"][e], K, "mul1")
        u = exl3_linear_ref(x, *ex["u"][e], K, "mul1")
        a = act_ref("swiglu_softcap", True, g, u, c_g, c_u).half()
        assert g.float().abs().max().item() > 2 * c_g and u.float().abs().max().item() > 2 * c_u
        d = exl3_linear_ref(a, *ex["d"][e], K, "mul1").float()
        ref.index_add_(0, toks, d * w[m].float().unsqueeze(1))

    lay = routing_layout(sel, w, E)
    bufs = moe_buffers(H, I, CAP, device)
    tabs = expert_ptr_tables(ex, device)
    out = torch.zeros((T, H), dtype = torch.float, device = device)
    ext.exl3_moe(y, out, lay.expert_count, lay.token_sorted, lay.weight_sorted, *bufs, 5, K, K, K,
                 *tabs["g"], *tabs["u"], *tabs["d"], False, True, False, True, False, True, c_g, c_u, -1,
                 None, None, 1, CAP, 16, None)
    torch.cuda.synchronize()
    assert (out - ref).abs().max().item() <= 3e-3 * ref.abs().max().item()
