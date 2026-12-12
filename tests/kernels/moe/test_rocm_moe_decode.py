"""
RDNA fused MoE decode path (BC_BlockSparseMLP.run_bszN -> exl3_rocm_moe_decode):
covers all activations (silu, gelu, relu2, swiglu_oai, swiglu_softcap), gated and
non-gated experts, per-expert gate/up/down biases, TP/EP expert-range masking
(including empty rows and all-empty batches), zero routing weights, non-128-aligned
hidden dimensions, half-integer bitrates, and bit-exact grouped vs ungrouped parity
for bsz = 1..8.
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from testlib.exl3 import CODEBOOKS, act_ref, rand_scale, rand_trellis
from testlib.moe import exl3_linear_ref, ptr_table


class _Proj:
    def __init__(self, k, n, K, cb, bias, gen, E, device):
        self.K, self.cb, self.codebook = K, cb, CODEBOOKS[cb]
        self.trellis = [rand_trellis(k, n, K, gen, device) for _ in range(E)]
        self.suh = [rand_scale(k, gen, device) for _ in range(E)]
        self.svh = [rand_scale(n, gen, device) for _ in range(E)]
        self.bias = [(torch.randn((n,), generator = gen) * 0.1).half().to(device) for _ in range(E)] if bias else None
        self.tabs = (ptr_table(self.trellis, device), ptr_table(self.suh, device), ptr_table(self.svh, device))
        self.bias_tab = ptr_table(self.bias, device) if bias else None
        xh = torch.empty((1, k), dtype = torch.half, device = device)
        self.bcs = [
            ext.BC_LinearEXL3(
                self.trellis[i], self.suh[i], self.svh[i], K,
                self.bias[i] if bias else None, cb == 1, cb == 2, xh
            )
            for i in range(E)
        ]

    def ref(self, x, e):
        y = exl3_linear_ref(x, self.trellis[e], self.suh[e], self.svh[e], self.K, self.codebook).float()
        if self.bias is not None:
            y = y + self.bias[e].float()
        return y


def _run_bc_case(
    device, monkeypatch, seed, K_gu, K_d, cb,
    act = "silu", gated = True, bias = False, limit = 0.0, limit2 = 0.0,
    H = 256, Hi = 256, I = 256, Ho = 256, E = 6, topk = 3, bsz = 4,
    min_e = -1, max_e = -1, empty_rows = False, all_empty = False, tol = 4e-3,
):
    gen = torch.Generator().manual_seed(seed)
    gate = _Proj(Hi, I, K_gu, cb, bias, gen, E, device) if gated else None
    up = _Proj(Hi, I, K_gu, cb, bias, gen, E, device)
    down = _Proj(I, Ho, K_d, cb, bias, gen, E, device)

    max_bszn = max(8, bsz)
    smax = max_bszn * topk
    yh2 = torch.empty((2 * smax, Hi), dtype = torch.half, device = device)
    yh = torch.empty((smax, Hi), dtype = torch.half, device = device)
    interm_gu = torch.empty((2 * smax, 1, I), dtype = torch.half, device = device)
    interm_g = torch.empty((smax, 1, I), dtype = torch.half, device = device)
    interm_u = torch.empty((smax, 1, I), dtype = torch.half, device = device)
    interm_a = torch.empty((smax, 1, I), dtype = torch.half, device = device)
    interm_a2 = torch.empty((smax, 1, I), dtype = torch.half, device = device)
    out_d = torch.empty((smax, 1, Ho), dtype = torch.float, device = device)
    out_d2 = torch.empty((smax, 1, Ho), dtype = torch.float, device = device)
    ctr = torch.zeros(
        (4 * smax * (I // 128) + max_bszn * (Ho // 128) + 8 * smax + 16,),
        dtype = torch.int, device = device
    )
    had_u = torch.empty((smax, Hi), dtype = torch.half, device = device)
    dq_up = torch.empty((1,), dtype = torch.half, device = device)
    dq_dn = torch.empty((1,), dtype = torch.half, device = device)
    gu_t = torch.empty((1,), dtype = torch.long, device = device)
    out_bszn = torch.full((max_bszn, H), float("nan"), dtype = torch.float, device = device)

    gtabs = gate.tabs if gated else up.tabs
    gbias = gate.bias_tab if (gated and bias) else None
    ubias = up.bias_tab if bias else None
    dbias = down.bias_tab if bias else None

    monkeypatch.setenv("EXL3_ROCM_MOE_DECODE", "1")
    bc = ext.BC_BlockSparseMLP(
        yh2, yh, interm_gu, interm_g, interm_u, interm_a, interm_a2, out_d, out_d2,
        None, ctr, had_u, dq_up, dq_dn, min_e, max_e,
        *gtabs, K_gu, cb == 1, cb == 2,
        *up.tabs, K_gu, cb == 1, cb == 2,
        *down.tabs, K_d, cb == 1, cb == 2,
        act == "silu", act == "gelu", act == "swiglu_oai",
        None, None, limit,
        gate.bcs if gated else [], up.bcs, down.bcs,
        gu_t, gu_t, gu_t, out_bszn,
        gbias, ubias, dbias,
        act_relu2 = (act == "relu2"), sh_coop = False,
        act_softcap = (act == "swiglu_softcap"), act_limit2 = limit2,
    )

    x = (torch.randn((bsz, H), generator = gen) * 0.05).half().to(device)
    n_global = E if min_e < 0 else E + 4
    sel = torch.stack([torch.randperm(n_global, generator = gen)[:topk] for _ in range(bsz)])
    if all_empty:
        foreign = [e for e in range(n_global) if not (min_e <= e < max_e)]
        sel[:] = torch.tensor([foreign[k % len(foreign)] for k in range(topk)])
    elif empty_rows:
        foreign = [e for e in range(n_global) if not (min_e <= e < max_e)]
        for r in (0, bsz - 1):
            sel[r] = torch.tensor([foreign[k % len(foreign)] for k in range(topk)])
    sel = sel.to(device)
    rw = (torch.rand((bsz, topk), generator = gen) * 0.9 + 0.1).half().to(device)
    if bsz * topk > 1 and not all_empty:
        rw[0, 0] = 0.0

    xp = torch.zeros((bsz, Hi), dtype = torch.half, device = device)
    xp[:, :H] = x
    ref = torch.zeros((bsz, H), dtype = torch.float, device = device)
    first = 0 if min_e < 0 else min_e
    for b in range(bsz):
        for k in range(topk):
            e = int(sel[b, k])
            w = float(rw[b, k])
            if w == 0.0:
                continue
            if min_e >= 0 and not (min_e <= e < max_e):
                continue
            el = e - first
            u = up.ref(xp[b:b + 1], el)
            g = gate.ref(xp[b:b + 1], el) if gated else u
            a = act_ref(act, gated, g, u, limit, limit2).half()
            d = down.ref(a, el)
            ref[b] += w * d[0, :H]

    monkeypatch.setenv("EXL3_ROCM_MOE_GROUP", "1")
    bc.run_bszN(x, sel, rw)
    torch.cuda.synchronize()
    o1 = out_bszn[:bsz].clone()

    bc.run_bszN(x, sel, rw)
    torch.cuda.synchronize()
    o2 = out_bszn[:bsz].clone()
    assert torch.equal(o1, o2), "not bit-reproducible"
    assert torch.isfinite(o1).all(), "non-finite output"

    scale = ref.abs().max().item()
    err = (o1 - ref).abs().max().item()
    if all_empty:
        assert err == 0.0, f"all-empty batch expected exact 0.0, got {err}"
    else:
        assert err <= tol * scale, f"max err {err:.3e} vs scale {scale:.3e}"

    # When eligible for both grouped and ungrouped (no min_expert / down bias), verify bit-exact parity
    if torch.version.hip is not None and min_e < 0 and not bias and bsz > 1:
        monkeypatch.setenv("EXL3_ROCM_MOE_GROUP", "0")
        bc.run_bszN(x, sel, rw)
        torch.cuda.synchronize()
        o_ungrouped = out_bszn[:bsz].clone()
        assert torch.equal(o1, o_ungrouped), (
            f"grouped vs ungrouped mismatch: max diff {(o1 - o_ungrouped).abs().max().item():.3e}"
        )


@pytest.mark.parametrize(
    "name,kw",
    [
        ("silu_b1", dict(seed = 101, K_gu = 3, K_d = 3, cb = 2, act = "silu", bsz = 1)),
        ("silu_b4_limit", dict(seed = 102, K_gu = 3, K_d = 4, cb = 2, act = "silu", limit = 2.5, bsz = 4)),
        ("silu_b8_half", dict(seed = 103, K_gu = 2.5, K_d = 3.5, cb = 2, act = "silu", E = 8, topk = 4, bsz = 8)),
        ("gelu_b1", dict(seed = 104, K_gu = 3, K_d = 3, cb = 2, act = "gelu", bsz = 1)),
        ("gelu_b4_mcg", dict(seed = 105, K_gu = 4, K_d = 3, cb = 1, act = "gelu", limit = 3.0, bsz = 4)),
        ("relu2_gated_b4", dict(seed = 106, K_gu = 3, K_d = 3, cb = 2, act = "relu2", bsz = 4)),
        ("relu2_gateless_b1", dict(seed = 107, K_gu = 3, K_d = 3, cb = 2, act = "relu2", gated = False, bsz = 1)),
        ("relu2_gateless_b4", dict(seed = 108, K_gu = 3, K_d = 4, cb = 2, act = "relu2", gated = False, bsz = 4)),
        ("swiglu_oai_bias_b1", dict(seed = 109, K_gu = 3, K_d = 3, cb = 2, act = "swiglu_oai", bias = True, limit = 7.0, bsz = 1)),
        ("swiglu_oai_bias_b4", dict(seed = 110, K_gu = 3, K_d = 3, cb = 2, act = "swiglu_oai", bias = True, limit = 7.0, bsz = 4)),
        ("swiglu_oai_bias_b8", dict(seed = 111, K_gu = 4, K_d = 4, cb = 2, act = "swiglu_oai", bias = True, limit = 7.0, topk = 4, bsz = 8)),
        ("softcap_b1", dict(seed = 112, K_gu = 3, K_d = 3, cb = 2, act = "swiglu_softcap", limit = 5.0, limit2 = 4.0, bsz = 1)),
        ("softcap_b4", dict(seed = 113, K_gu = 3, K_d = 3, cb = 2, act = "swiglu_softcap", limit = 5.0, limit2 = 4.0, bsz = 4)),
        ("bias_silu_3inst_b4", dict(seed = 114, K_gu = 3, K_d = 3, cb = 0, act = "silu", bias = True, bsz = 4)),
        ("padded_H_b4", dict(seed = 115, K_gu = 3, K_d = 3, cb = 2, act = "silu", H = 200, bsz = 4)),
        ("padded_H_bias_b4", dict(seed = 116, K_gu = 3, K_d = 3, cb = 2, act = "swiglu_oai", bias = True, limit = 7.0, H = 200, bsz = 4)),
        ("range_b1", dict(seed = 117, K_gu = 3, K_d = 3, cb = 2, act = "silu", bsz = 1, min_e = 2, max_e = 8)),
        ("range_b4_empty", dict(seed = 118, K_gu = 3, K_d = 3, cb = 2, act = "silu", bsz = 4, min_e = 2, max_e = 8, empty_rows = True)),
        ("range_b4_allempty", dict(seed = 119, K_gu = 3, K_d = 3, cb = 2, act = "silu", bsz = 4, min_e = 2, max_e = 8, all_empty = True)),
        ("range_b1_allempty", dict(seed = 120, K_gu = 3, K_d = 3, cb = 2, act = "silu", bsz = 1, min_e = 2, max_e = 8, all_empty = True)),
        ("range_gateless_b4", dict(seed = 121, K_gu = 3, K_d = 3, cb = 2, act = "relu2", gated = False, bsz = 4, min_e = 2, max_e = 8, empty_rows = True)),
        ("range_oai_bias_b4", dict(seed = 122, K_gu = 3, K_d = 3, cb = 2, act = "swiglu_oai", bias = True, limit = 7.0, bsz = 4, min_e = 2, max_e = 8, empty_rows = True)),
    ],
    ids = lambda x: x if isinstance(x, str) else "",
)
def test_bc_blocksparse_mlp_decode_modes(device, monkeypatch, name, kw):
    _run_bc_case(device, monkeypatch, **kw)
