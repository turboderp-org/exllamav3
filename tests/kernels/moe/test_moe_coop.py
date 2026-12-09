"""
Fused decode MoE kernels (ext.exl3_moe_coop, the bsz <= MAX_BSZN path of BlockSparseMLP): every K 1..8 x codebook,
mixed K across projections, per-expert biases, all activations (gated and gateless), padded input/output dims,
expert-range masking, shared-expert merge (gated and plain), fp32 gate/up scratch, and bit-reproducibility, against
a torch reference through the dense reconstruct path (testlib.moe.exl3_linear_ref, testlib.exl3.act_ref).
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from testlib.exl3 import CODEBOOKS, act_ref, rand_scale, rand_trellis
from testlib.moe import exl3_linear_ref, ptr_table

ACTS = {"silu": 0, "gelu": 1, "relu2": 2, "swiglu_oai": 3, "swiglu_softcap": 4}


class Proj:
    """One projection of E random experts (cb: index into testlib.exl3.CODEBOOKS) and its pointer tables"""

    def __init__(self, k, n, K, cb, bias, gen, E, device):
        self.K, self.codebook = K, CODEBOOKS[cb]
        self.trellis = [rand_trellis(k, n, K, gen, device) for _ in range(E)]
        self.suh = [rand_scale(k, gen, device) for _ in range(E)]
        self.svh = [rand_scale(n, gen, device) for _ in range(E)]
        self.bias = [(torch.randn((n,), generator = gen) * 0.1).half().to(device) for _ in range(E)] if bias else None
        self.tabs = (ptr_table(self.trellis, device), ptr_table(self.suh, device), ptr_table(self.svh, device))
        self.bias_tab = ptr_table(self.bias, device) if bias else None

    def ref(self, x, e):
        """x (m, k) fp16: the quantized linear as the dense path evaluates it (fp32 bias add)"""
        y = exl3_linear_ref(x, self.trellis[e], self.suh[e], self.svh[e], self.K, self.codebook).float()
        if self.bias is not None:
            y = y + self.bias[e].float()
        return y


def run_case(device, seed, Kg, Ku, Kd, cb, act = "silu", gated = True, bias = False, limit = 0.0, limit2 = 0.0,
             H = 256, Hi = 256, I = 256, Ho = 256, H_out = 256, E = 6, topk = 3, bsz = 5,
             min_e = -1, max_e = -1, shared = None, gu_f32 = False, tol = 3e-3, empty_rows = False):
    gen = torch.Generator().manual_seed(seed)
    gate = Proj(Hi, I, Kg, cb, bias, gen, E, device) if gated else None
    up = Proj(Hi, I, Ku, cb, bias, gen, E, device)
    down = Proj(I, Ho, Kd, cb, bias, gen, E, device)
    x = (torch.randn((bsz, H), generator = gen) * 0.05).half().to(device)
    n_global = E if min_e < 0 else E + 4    # global expert space with 4 foreign experts
    sel = torch.stack([torch.randperm(n_global, generator = gen)[:topk] for _ in range(bsz)])
    if empty_rows:
        # tokens whose every pick lives on another rank: rows 0 and bsz-1 get foreign experts only
        foreign = [e for e in range(n_global) if not (min_e <= e < max_e)]
        for r in (0, bsz - 1):
            sel[r] = torch.tensor([foreign[k % len(foreign)] for k in range(topk)])
    sel = sel.to(device)
    rw = (torch.rand((bsz, topk), generator = gen) * 0.9 + 0.1).half().to(device)
    if bsz * topk > 1:
        rw[0, 0] = 0.0     # a zero-weight slot must contribute nothing and not break anything
    first = 0 if min_e < 0 else min_e

    # Reference
    xp = torch.zeros((bsz, Hi), dtype = torch.half, device = device)
    xp[:, :H] = x
    ref = torch.zeros((bsz, H_out), dtype = torch.float, device = device)
    for b in range(bsz):
        for k in range(topk):
            e = int(sel[b, k]); w = float(rw[b, k])
            if min_e >= 0 and not (min_e <= e < max_e):
                continue
            el = e - first
            u = up.ref(xp[b:b + 1], el)
            g = gate.ref(xp[b:b + 1], el) if gated else u
            a = act_ref(act, gated, g, u, limit, limit2).half()
            d = down.ref(a, el)
            ref[b] += w * d[0, :H_out]
    sh_out = sh_w = None
    if shared is not None:
        sh_out = (torch.randn((bsz, H), generator = gen)).float().to(device)
        if shared == "gated":
            sh_w = (torch.randn((H,), generator = gen) * 0.05).half().to(device)
            gv = torch.sigmoid((x.float() * sh_w.float()).sum(1, keepdim = True))
            ref += gv * sh_out
        else:
            ref += sh_out

    # Kernel. Scratch sized for 4x the slots (as the module does for MAX_BSZN rows) so the
    # launcher can use split-k partial rows
    slots = bsz * topk
    smax = min(4 * slots, 256)
    gu_dt = torch.float if gu_f32 else torch.half
    gu_g = torch.empty((smax, 1, I), dtype = gu_dt, device = device)
    gu_u = torch.empty((smax, 1, I), dtype = gu_dt, device = device)
    act_out = torch.empty((smax, 1, I), dtype = torch.half, device = device)
    d_out = torch.empty((smax, 1, Ho), dtype = torch.float, device = device)
    out = torch.full((max(8, bsz), H_out), float("nan"), dtype = torch.float, device = device)
    ctr = torch.zeros((smax * (I // 128) + max(8, bsz) * (Ho // 128) + 2 * smax + 3,), dtype = torch.int, device = device)
    had_g = torch.empty((slots, Hi), dtype = torch.half, device = device); had_u = torch.empty_like(had_g)
    gtabs = gate.tabs if gated else up.tabs
    gK = gate.K if gated else up.K
    gbias = gate.bias_tab if gated else None

    def run():
        ext.exl3_moe_coop(
            x, sel, rw, min_e, max_e, Hi,
            *gtabs, *up.tabs, *down.tabs,
            gbias, up.bias_tab, down.bias_tab,
            gK, up.K, down.K, cb == 1, cb == 2,
            ACTS[act], limit, limit2, gated,
            had_g, had_u, gu_g, gu_u, act_out, d_out, ctr, out[:bsz],
            sh_out, sh_w,
        )
        torch.cuda.synchronize()
        return out[:bsz].clone()

    o1 = run()
    o2 = run()
    assert torch.equal(o1, o2), "not bit-reproducible"
    assert torch.isfinite(o1).all()
    scale = ref.abs().max().item()
    err = (o1 - ref).abs().max().item()
    # An all-empty batch (no local expert) is exactly zero, scale 0
    assert err <= tol * scale, f"max err {err:.3e} vs scale {scale:.3e} (K {Kg}/{Ku}/{Kd} cb {cb} act {act})"


@pytest.mark.parametrize("cb", [0, 1, 2])
@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 6, 7, 8])
def test_bits_and_codebooks(device, K, cb):
    run_case(device, K * 10 + cb, K, K, K, cb)


def test_mixed_k(device):
    # gate and up share a width (the converter allocates them as one group); down may differ
    run_case(device, 1, 3, 3, 5, 1)
    run_case(device, 2, 8, 8, 4, 2)
    run_case(device, 18, 2, 2, 7, 0)


def test_softcap_activation(device):
    # caps well inside the activations' range, so a clamp in place of the softcap, or the limits swapped, fails
    run_case(device, 8, 4, 4, 4, 1, act = "swiglu_softcap", limit = 0.25, limit2 = 0.6)
    run_case(device, 9, 3, 3, 5, 2, act = "swiglu_softcap", limit = 4.0, limit2 = 25.0, bsz = 1, topk = 8, E = 16)


@pytest.mark.parametrize("act", ["silu", "gelu", "relu2", "swiglu_oai"])
def test_activations(device, act):
    run_case(device, 3, 4, 4, 4, 1, act = act, limit = 0.0)
    run_case(device, 4, 4, 4, 4, 1, act = act, limit = 1.0)


def test_gateless_relu2(device):
    run_case(device, 5, 4, 4, 4, 2, act = "relu2", gated = False)
    run_case(device, 6, 3, 3, 6, 1, act = "relu2", gated = False, bias = True)   # gate K unused
    # Nemotron-Nano-like: gateless K6/K8 mul1 at hidden 2688 / padded intermediate 1920, expert
    # range masking with empty rows, bsz 1 and 4
    run_case(device, 26, 6, 6, 8, 2, act = "relu2", gated = False, H = 2688, Hi = 2688, I = 1920, Ho = 2688, H_out = 2688,
             E = 6, topk = 6, bsz = 1, min_e = 4, max_e = 10, empty_rows = True)
    run_case(device, 27, 6, 6, 6, 2, act = "relu2", gated = False, H = 2688, Hi = 2688, I = 1920, Ho = 2688, H_out = 2688,
             E = 6, topk = 6, bsz = 4, min_e = 4, max_e = 10, empty_rows = True)


def test_biases_padding_oai(device):
    # gpt-oss-like: biases on every projection, clamped swiglu, hidden 200 padded to 256 on both
    # the input and output side (Hi = Ho = 256, H = H_out = 200)
    run_case(device, 7, 4, 4, 4, 2, act = "swiglu_oai", limit = 1.0, bias = True, H = 200, H_out = 200)
    run_case(device, 8, 2, 2, 3, 1, bias = True, H = 200, H_out = 200, gated = True)


def test_expert_range_masking(device):
    # Local tables cover global experts [4, 10); picks outside contribute zero
    run_case(device, 9, 4, 4, 4, 1, min_e = 4, max_e = 10)
    run_case(device, 10, 3, 3, 3, 2, min_e = 4, max_e = 10, bias = True)


def test_empty_rows(device):
    # Expert-parallel sharding: tokens with no active slot on this rank must still get their row
    # written (zeros, or the shared-expert term), at bsz 1 and bsz > 1, with and without shared experts
    run_case(device, 22, 4, 4, 4, 1, min_e = 4, max_e = 10, bsz = 1, topk = 3, empty_rows = True)
    run_case(device, 23, 4, 4, 4, 1, min_e = 4, max_e = 10, bsz = 5, topk = 3, empty_rows = True)
    run_case(device, 24, 3, 3, 3, 2, min_e = 4, max_e = 10, bsz = 4, topk = 2, empty_rows = True, shared = "gated", H = 200, H_out = 200)
    run_case(device, 25, 2, 2, 5, 1, min_e = 4, max_e = 10, bsz = 1, topk = 2, empty_rows = True, shared = "plain")


@pytest.mark.parametrize("shared", ["plain", "gated"])
def test_shared_expert_merge(device, shared):
    run_case(device, 11, 4, 4, 4, 1, shared = shared)


def test_fp32_gate_up_scratch(device):
    run_case(device, 12, 4, 4, 4, 1, gu_f32 = True)


def test_duplicate_experts(device):
    # few experts, many slots: runs of up to ROWS slots share one expert's weights
    run_case(device, 19, 4, 4, 4, 1, E = 3, topk = 3, bsz = 8)
    run_case(device, 20, 3, 3, 3, 2, E = 2, topk = 2, bsz = 8, bias = True)
    run_case(device, 21, 6, 6, 6, 2, E = 4, topk = 4, bsz = 8, min_e = 1, max_e = 5)


def test_batch_extremes(device):
    run_case(device, 13, 4, 4, 4, 1, bsz = 1, topk = 1)
    run_case(device, 14, 4, 4, 4, 1, bsz = 8, topk = 8, E = 12)
    run_case(device, 15, 2, 2, 2, 2, bsz = 8, topk = 32, E = 40, H = 512, Hi = 512, I = 384, Ho = 512, H_out = 512)


def test_odd_shapes(device):
    # k-slices not divisible by the 16-warp split, several column groups
    run_case(device, 16, 4, 4, 4, 1, H = 640, Hi = 640, I = 896, Ho = 640, H_out = 640)
    run_case(device, 17, 6, 6, 6, 2, H = 384, Hi = 384, I = 1152, Ho = 384, H_out = 384)


def _device_still_works(device):
    # A launch error left pending by the call would surface in the next unrelated launch
    y = torch.ones(4, device = device) * 2
    torch.cuda.synchronize(device)
    assert y.sum().item() == 8


def _empty_case(device, bsz, topk, shared = None, Hi = 256, H = 256):
    gen = torch.Generator().manual_seed(bsz * 10 + topk)
    E, I, Ho, K, cb = 2, 256, 256, 4, 2
    Hp = max(Hi, 128)
    gate, up, down = (Proj(k, n, K, cb, False, gen, E, device) for k, n in ((Hp, I), (Hp, I), (I, Ho)))
    x = (torch.randn((bsz, H), generator = gen) * 0.05).half().to(device)
    sel = torch.zeros((bsz, topk), dtype = torch.long, device = device)
    rw = torch.ones((bsz, topk), dtype = torch.half, device = device)
    smax = 4
    gu_g, gu_u, act_out = (torch.empty((smax, 1, I), dtype = torch.half, device = device) for _ in range(3))
    d_out = torch.empty((smax, 1, Ho), dtype = torch.float, device = device)
    had_g, had_u = (torch.empty((smax, max(Hi, 1)), dtype = torch.half, device = device) for _ in range(2))
    ctr = torch.zeros((smax * (I // 128) + 8 * (Ho // 128) + 2 * smax + 3,), dtype = torch.int, device = device)
    out = torch.full((8, Ho), float("nan"), dtype = torch.float, device = device)
    sh_out = sh_w = None
    ref = torch.zeros((bsz, Ho), dtype = torch.float, device = device)
    if shared is not None:
        sh_out = torch.randn((bsz, H), generator = gen).float().to(device)
        if shared == "gated":
            sh_w = (torch.randn((H,), generator = gen) * 0.05).half().to(device)
            ref += torch.sigmoid((x.float() * sh_w.float()).sum(1, keepdim = True)) * sh_out
        else:
            ref += sh_out
    ext.exl3_moe_coop(
        x, sel, rw, -1, -1, Hi, *gate.tabs, *up.tabs, *down.tabs, None, None, None, K, K, K, False, True,
        0, 0.0, 0.0, True, had_g, had_u, gu_g, gu_u, act_out, d_out, ctr, out[:bsz], sh_out, sh_w,
    )
    torch.cuda.synchronize()
    return out, ref


@pytest.mark.parametrize("bsz, topk, shared", [(0, 3, None), (0, 0, None), (3, 0, None), (3, 0, "plain"),
                                               (3, 0, "gated")])
def test_empty(device, bsz, topk, shared):
    """No tokens: a no-op. No routed slots (top-k 0): each row is the empty sum, zero, plus the shared expert term
    when there is one. Rows past the batch are never written"""
    out, ref = _empty_case(device, bsz, topk, shared)
    assert torch.allclose(out[:bsz], ref, rtol = 1e-3, atol = 1e-5)
    assert out[bsz:].isnan().all()
    _device_still_works(device)


def test_empty_rejections(device):
    """An expert with an empty input dimension (Hi = 0) is rejected (it would divide the scratch capacity by zero)"""
    with pytest.raises(RuntimeError, match = "exl3_moe_coop: empty Hi/I/Ho dimension"):
        _empty_case(device, 2, 1, Hi = 0, H = 0)
    _device_still_works(device)


@pytest.mark.parametrize("bias", [False, True])
def test_empty_input_width(device, bias):
    """x of width 0 (H = 0 < Hi): the zero-padded input makes gate/up empty sums, so only the biases remain"""
    run_case(device, 31, 4, 4, 4, 2, H = 0, bias = bias)


def test_wide_batches(device):
    # 32 rows: a full 256 slots, experts with more than ROWS rows (several runs each), biases, range masking
    run_case(device, 41, 3, 3, 3, 2, E = 128, topk = 8, bsz = 32)
    run_case(device, 42, 3, 3, 3, 2, E = 16, topk = 8, bsz = 32)
    run_case(device, 43, 4, 4, 4, 1, E = 8, topk = 8, bsz = 32, bias = True)
    run_case(device, 44, 2, 2, 5, 2, E = 12, topk = 4, bsz = 17, min_e = 3, max_e = 9)
    run_case(device, 45, 3, 3, 3, 2, E = 40, topk = 8, bsz = 24, act = "swiglu_softcap", limit = 4.0, limit2 = 25.0)
    run_case(device, 46, 3, 3, 3, 2, E = 16, topk = 8, bsz = 32, shared = "gated", H = 200, H_out = 200)


@pytest.mark.parametrize("bsz", [1, 2, 4])
def test_empty_rows_async_shared_stream(device, bsz):
    """Regression for EXL3_MOE_SHARED_STREAM=1 + expert-range empty rows: aux-stream shared_experts must be synchronized before write_empty_row_chunk reads sh_out."""
    from exllamav3.modules.mlp import MAX_BSZN
    gen = torch.Generator().manual_seed(100 + bsz)
    H, I, K, cb, E, topk, min_e, max_e = 256, 256, 3, 2, 4, 4, 0, 4
    gate = Proj(H, I, K, cb, False, gen, E, device)
    up = Proj(H, I, K, cb, False, gen, E, device)
    down = Proj(I, H, K, cb, False, gen, E, device)
    sh = (Proj(H, I, K, cb, False, gen, 1, device),
          Proj(H, I, K, cb, False, gen, 1, device),
          Proj(I, H, K, cb, False, gen, 1, device))

    xh = torch.empty((1, H), dtype = torch.half, device = device)
    mk_bc = lambda p, e: ext.BC_LinearEXL3(p.trellis[e], p.suh[e], p.svh[e], K, None, False, True, xh)
    g_bcs = [mk_bc(gate, e) for e in range(E)]
    u_bcs = [mk_bc(up, e) for e in range(E)]
    d_bcs = [mk_bc(down, e) for e in range(E)]

    max_bszn = MAX_BSZN
    sh_bc = ext.BC_GatedMLP(
        torch.empty((2, max_bszn, H), dtype = torch.half, device = device),
        torch.empty((2, max_bszn, I), dtype = torch.half, device = device),
        torch.empty((1, max_bszn, I), dtype = torch.half, device = device),
        torch.empty((1, max_bszn, I), dtype = torch.half, device = device),
        None, None, None, 0, False, False, True, False, False,
        mk_bc(sh[0], 0), mk_bc(sh[1], 0), mk_bc(sh[2], 0), 0.0,
    )

    smax = max_bszn * topk
    gu_t = torch.empty((1,), dtype = torch.long, device = device)
    out_bszn = torch.empty((max_bszn, H), dtype = torch.float, device = device)
    out_d_sh = torch.empty((1, max_bszn, H), dtype = torch.float, device = device)
    bc = ext.BC_BlockSparseMLP(
        torch.empty((2 * smax, H), dtype = torch.half, device = device),
        torch.empty((smax, H), dtype = torch.half, device = device),
        torch.empty((2 * smax, 1, I), dtype = torch.half, device = device),
        torch.empty((smax, 1, I), dtype = torch.half, device = device),
        torch.empty((smax, 1, I), dtype = torch.half, device = device),
        torch.empty((smax, 1, I), dtype = torch.half, device = device),
        torch.empty((smax, 1, I), dtype = torch.half, device = device),
        torch.empty((smax, 1, H), dtype = torch.float, device = device),
        torch.empty((smax, 1, H), dtype = torch.float, device = device),
        out_d_sh,
        torch.zeros((4 * smax * (I // 128) + max_bszn * (H // 128) + 8 * smax + 16,), dtype = torch.int, device = device),
        torch.empty((smax, H), dtype = torch.half, device = device),
        torch.empty((1,), dtype = torch.half, device = device),
        torch.empty((1,), dtype = torch.half, device = device),
        min_e, max_e,
        *gate.tabs, K, False, True, *up.tabs, K, False, True, *down.tabs, K, False, True,
        True, False, False, sh_bc, None, 0.0,
        g_bcs, u_bcs, d_bcs, gu_t, gu_t, gu_t, out_bszn,
        None, None, None, act_relu2 = False, sh_coop = False,
    )

    x_prev = (torch.randn((bsz, H), generator = gen) * 0.05).half().to(device)
    x_cur = (torch.randn((bsz, H), generator = gen) * 0.05).half().to(device)
    sel_active = torch.arange(topk, dtype = torch.long, device = device).unsqueeze(0).expand(bsz, topk).contiguous()
    sel_empty = torch.full((bsz, topk), E + 1, dtype = torch.long, device = device)
    rw = torch.full((bsz, topk), 0.25, dtype = torch.half, device = device)

    # First call primes out_d_sh / out_bszn with x_prev; second call has empty local slots on GPU
    bc.run_bszN(x_prev, sel_active, rw)
    prev_out = out_bszn[:bsz].clone()
    bc.run_bszN(x_cur, sel_empty, rw)
    got1 = out_bszn[:bsz].clone()
    bc.run_bszN(x_cur, sel_empty, rw)
    got2 = out_bszn[:bsz].clone()

    sh_sync = torch.empty((1, bsz, H), dtype = torch.float, device = device)
    sh_bc.run_bszN(x_cur.unsqueeze(0), sh_sync)
    torch.cuda.synchronize(device)
    assert (prev_out - sh_sync.squeeze(0)).abs().max().item() > 1.0, "Test setup error: x_prev and x_cur produced indistinguishable outputs"
    assert torch.allclose(got1, got2, rtol = 0, atol = 0), f"Non-deterministic empty-row output: max diff={(got1 - got2).abs().max().item()}"
    assert torch.allclose(got1, sh_sync.squeeze(0), rtol = 0, atol = 0), f"Stale sh_out read on empty row vs sync BC_GatedMLP: max diff={(got1 - sh_sync.squeeze(0)).abs().max().item()}"
