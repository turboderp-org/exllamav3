"""
Kernels of the block attention residual sites (modules/attn_residual.py) and the pieces around the attention
(modules/rel_bias.py, the narrow projections of the attention graph): ext.attn_res_mix, ext.attn_res_gate,
ext.attn_res_apply, ext.head_clip and ext.row_proj against plain fp32 torch forms of what each one fuses, and
ext.BC_AttnResidual, a site's two halves as one call each, against the kernels it is made of.
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext

MIX_EPS = 1e-6
NORM_EPS = 1e-5


def rms(x, eps):
    return x * torch.rsqrt(x.square().mean(dim = -1, keepdim = True) + eps)


def mix_ref(x, slots, q):
    """x (rows, slots, dim), q (n_q, dim) -> (n_q, rows, dim)"""
    s = rms(x[:, slots], MIX_EPS)
    w = torch.softmax(torch.matmul(s, q.T) * x.shape[-1] ** -0.5, dim = 1)
    return torch.matmul(w.transpose(1, 2), s).transpose(0, 1)


def close(a, b, tol):
    assert a.shape == b.shape
    assert (a.float() - b).abs().max().item() <= tol * b.abs().max().item()


@pytest.mark.parametrize("slots, n_q", [([0], 1), ([1, 0], 1), ([1, 2, 3, 0], 3), ([5, 6], 4)])
@pytest.mark.parametrize("dim", [96, 2304])
@pytest.mark.parametrize("n_w", [0, 1, None])
def test_mix(device, slots, n_q, dim, n_w):
    n_w = n_q if n_w is None else n_w
    g = torch.Generator().manual_seed(len(slots) * 7 + n_q + dim)
    bsz, seq = 2, 5
    # states of very different scale: the mix works on their normed forms
    x = (torch.randn((bsz, seq, 7, dim), generator = g) * torch.logspace(-1, 2, 7).view(7, 1)).to(device)
    q = (torch.randn((n_q, dim), generator = g) * 4).to(device)
    w = (torch.rand((n_w, dim), generator = g) + 0.5).to(device) if n_w else None
    ref = mix_ref(x.view(-1, 7, dim), slots, q)
    if n_w:
        ref = rms(ref, NORM_EPS) * w.view(n_w, 1, dim)
    out = torch.empty((n_q, bsz * seq, dim), dtype = torch.half if n_w else torch.float, device = device)
    ext.attn_res_mix(x, slots, q, w, out, MIX_EPS, NORM_EPS)
    close(out, ref, 2e-3 if n_w else 2e-5)


@pytest.mark.parametrize("gates, n_a", [(1, 1), (3, 1), (3, 3)])
@pytest.mark.parametrize("dim, rank", [(2304, 64), (200, 16)])
@pytest.mark.parametrize("n_w", [0, 1, None])
@pytest.mark.parametrize("rows, given_rms", [(3, False), (300, False), (300, True)])
def test_gate(device, gates, n_a, dim, rank, n_w, rows, given_rms):
    """3 rows: the low-rank products per row in the kernels. 300 rows: as matrix products, then one kernel per
    gate. given_rms: the rms factors of a and m handed in, as the mix leaves them"""
    n_w = gates if n_w is None else n_w
    g = torch.Generator().manual_seed(gates * 5 + n_a + dim)
    a = (torch.randn((n_a, rows, dim), generator = g) * 3).to(device)
    m = torch.randn((gates, rows, dim), generator = g).to(device)
    down = (torch.randn((gates, rank, 2 * dim), generator = g) * dim ** -0.5).to(device)
    forget = (torch.randn((gates, dim, rank), generator = g) * 0.2).to(device)
    gain = (torch.randn((gates, dim, rank), generator = g) * 0.2).to(device)
    w = (torch.rand((n_w, dim), generator = g) + 0.5).to(device) if n_w else None
    ref = []
    for i in range(gates):
        a_i = a[min(i, n_a - 1)]
        d = torch.cat((rms(a_i, NORM_EPS), rms(m[i], NORM_EPS)), dim = -1) @ down[i].T
        y = (1.0 - torch.tanh(d @ forget[i].T)) * a_i + torch.tanh(d @ gain[i].T) * m[i]
        ref.append(rms(y, NORM_EPS) * w[min(i, n_w - 1)] if n_w else y)
    ref = torch.stack(ref)
    out = torch.empty((gates, rows, dim), dtype = torch.half if n_w else torch.float, device = device)
    factors = {}
    if given_rms:
        factors = {"rms_a": torch.rsqrt(a.square().mean(dim = -1) + NORM_EPS), "rms_m": torch.rsqrt(m.square().mean(dim = -1) + NORM_EPS)}
    ext.attn_res_gate(a, m, down, forget.transpose(1, 2).contiguous(), gain.transpose(1, 2).contiguous(), w, out, NORM_EPS, NORM_EPS,
                      **factors)
    close(out, ref, 2e-3 if n_w else 5e-5)


@pytest.mark.parametrize("gates, n_a", [(1, 1), (3, 1), (3, 3)])
@pytest.mark.parametrize("dim, rank", [(2304, 64), (256, 16)])
@pytest.mark.parametrize("shared_norm", [False, True])
def test_gate_many(device, gates, n_a, dim, rank, shared_norm):
    """The tiled kernels for prefill-sized inputs (attn_residual_triton.gate_many), weights exact in half
    precision: against the fp64 form, with no more error than rounding that form to the fp16 output leaves (an
    operand of the products rounded to fp16 would nearly double it). 300 rows leave part tiles"""
    from exllamav3.modules.attn_residual_triton import gate_many, gate_many_ok, gate_weights_exact
    rows = 300
    n_w = 1 if shared_norm else gates
    g = torch.Generator().manual_seed(gates * 7 + n_a + dim)
    a = (torch.randn((n_a, rows, dim), generator = g) * 3).to(device)
    m = torch.randn((gates, rows, dim), generator = g).to(device)
    down = (torch.randn((gates, rank, 2 * dim), generator = g) * dim ** -0.5).half().float().to(device)
    forget = (torch.randn((gates, rank, dim), generator = g) * 0.2).half().float().to(device)
    gain = (torch.randn((gates, rank, dim), generator = g) * 0.2).half().float().to(device)
    w = (torch.rand((n_w, dim), generator = g) + 0.5).to(device)
    assert gate_many_ok(gates, rows, dim, rank) and gate_weights_exact(down, forget, gain)
    rms_a = torch.rsqrt(a.square().mean(dim = -1) + NORM_EPS)
    rms_m = torch.rsqrt(m.square().mean(dim = -1) + NORM_EPS)
    ref = []
    for i in range(gates):
        ia = min(i, n_a - 1)
        a_i, m_i = a[ia].double(), m[i].double()
        d = torch.cat((a_i * rms_a[ia].double()[:, None], m_i * rms_m[i].double()[:, None]), dim = -1) @ down[i].double().T
        y = (1.0 - torch.tanh(d @ forget[i].double())) * a_i + torch.tanh(d @ gain[i].double()) * m_i
        ref.append(rms(y, NORM_EPS) * w[min(i, n_w - 1)].double())
    ref = torch.stack(ref)
    out = torch.empty((gates, rows, dim), dtype = torch.half, device = device)
    gate_many(a, m.clone(), down, forget, gain, w, out, rms_a, rms_m, NORM_EPS)
    err = lambda y: (y.double() - ref).square().mean().sqrt().item()
    assert err(out) <= 1.1 * err(ref.half())


def test_gate_many_rows_wide_dim(device):
    """A row wider than the many-row kernel covers stays on the per-row kernels"""
    gates, rows, dim, rank = 1, 260, 4104, 8
    g = torch.Generator().manual_seed(11)
    a = torch.randn((1, rows, dim), generator = g).to(device)
    m = torch.randn((gates, rows, dim), generator = g).to(device)
    down = (torch.randn((gates, rank, 2 * dim), generator = g) * dim ** -0.5).to(device)
    forget = (torch.randn((gates, dim, rank), generator = g) * 0.2).to(device)
    gain = (torch.randn((gates, dim, rank), generator = g) * 0.2).to(device)
    d = torch.cat((rms(a[0], NORM_EPS), rms(m[0], NORM_EPS)), dim = -1) @ down[0].T
    ref = ((1.0 - torch.tanh(d @ forget[0].T)) * a[0] + torch.tanh(d @ gain[0].T) * m[0]).unsqueeze(0)
    out = torch.empty((gates, rows, dim), dtype = torch.float, device = device)
    ext.attn_res_gate(a, m, down, forget.transpose(1, 2).contiguous(), gain.transpose(1, 2).contiguous(), None, out, NORM_EPS, NORM_EPS)
    close(out, ref, 5e-5)


def clip_ref(x, scale, threshold, pos, alpha, floor):
    x = x.float()
    if scale is not None:
        x = x * scale
    x = x * (threshold / (torch.linalg.vector_norm(x, dim = -1, keepdim = True) + 1e-6)).clamp(max = 1.0)
    if pos is not None:
        x = x * (1.0 + alpha * torch.log(((pos + 1).float() / floor).clamp(min = 1.0))).view(*pos.shape, 1, 1)
    return x


@pytest.mark.parametrize("dtype", [torch.half, torch.float])
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("dim, extent", [(128, 0), (16, 1024), (16, 100)])
def test_head_clip(device, dtype, scaled, log, dim, extent):
    g = torch.Generator().manual_seed(dim + extent + scaled + 2 * log)
    bsz, seq, heads, threshold = 2, 7, 6, 8.0
    # rows on both sides of the threshold
    x = (torch.randn((bsz, seq, heads, dim), generator = g) * torch.logspace(-1, 1, seq).view(seq, 1, 1)).to(device, dtype)
    scale = (torch.rand((heads, dim), generator = g) + 0.5).to(device) if scaled else None
    # positions on both sides of the floor
    pos = (torch.arange(seq).view(1, seq) * 3000 + torch.tensor([0, 50000]).view(2, 1)).to(device) if log else None
    bank = torch.randn((dim, extent), generator = g).to(device) if extent else None
    ref = clip_ref(x, scale, threshold, pos, 0.1, 8192)
    assert bool((torch.linalg.vector_norm(x.float(), dim = -1) > threshold).any())
    assert bool((torch.linalg.vector_norm(x.float(), dim = -1) < threshold).any())
    if extent:
        ref = ref @ bank
    out = torch.empty((bsz, seq, heads, extent or dim), dtype = torch.half, device = device)
    ext.head_clip(x, scale, pos.contiguous() if log else None, bank, out, threshold, log_alpha = 0.1, log_floor = 8192.0)
    close(out, ref, 2e-3)


def test_head_clip_in_place(device):
    """The attention graph clips its query and key statics in place"""
    g = torch.Generator().manual_seed(11)
    x = (torch.randn((9, 6, 128), generator = g) * 2).to(device, torch.half)
    out = torch.empty_like(x)
    ext.head_clip(x, None, None, None, out, 8.0)
    ext.head_clip(x, None, None, None, x, 8.0)
    assert torch.equal(x, out)


@pytest.mark.parametrize("dtype", [torch.half, torch.float])
@pytest.mark.parametrize("n, bias", [(24, False), (96, True), (5, True)])
def test_row_proj(device, dtype, n, bias):
    g = torch.Generator().manual_seed(n)
    dim = 2304
    x = torch.randn((2, 3, dim), generator = g).to(device, dtype)
    w = (torch.randn((n, dim), generator = g) * dim ** -0.5).to(device)
    b = torch.randn((n,), generator = g).to(device) if bias else None
    out = torch.empty((2, 3, n), dtype = torch.float, device = device)
    ext.row_proj(x, w, b, out)
    ref = x.float() @ w.T + (b if bias else 0.0)
    close(out, ref, 2e-5)


@pytest.mark.parametrize("push", [-1, 3])
def test_apply(device, push):
    g = torch.Generator().manual_seed(push + 2)
    dim = 300
    stack = torch.randn((2, 4, 7, dim), generator = g).to(device)
    y = torch.randn((2, 4, dim), generator = g).to(device)
    ref = stack.clone()
    if push >= 0:
        ref[:, :, push] = ref[:, :, 0]
        ref[:, :, 0] = y
    else:
        ref[:, :, 0] += y
    ext.attn_res_apply(y, stack, push)
    assert torch.equal(stack, ref)


def make_site(device, dim, roles, gates, normed, conv, push, seed):
    """An ext.BC_AttnResidual over a 7-slot stack and the tensors it was built from"""
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *shape, scale = 1.0: (torch.randn(shape, generator = g) * scale).to(device)
    rank, kernel = 16, 4
    t = dict(
        src = [1, 2, 0], prev = [5, 6],
        q = rnd(roles, dim, scale = 4.0),
        # one norm for all roles, or one per role
        w = (torch.rand((roles, dim), generator = g) + 0.5).to(device) if normed else None,
        mq = rnd(gates, dim, scale = 4.0) if gates else None,
        down = rnd(gates, rank, 2 * dim, scale = dim ** -0.5) if gates else None,
        forget = rnd(gates, rank, dim, scale = 0.2) if gates else None,
        gain = rnd(gates, rank, dim, scale = 0.2) if gates else None,
        cw = rnd(dim, kernel, scale = 0.5) if conv else None,
    )
    site = ext.BC_AttnResidual(
        dim = dim, src_slots = t["src"], prev_slots = t["prev"] if gates else [], queries = t["q"], norm_w = t["w"],
        msg_queries = t["mq"], gate_down = t["down"], gate_forget = t["forget"], gate_gain = t["gain"],
        mix_eps = MIX_EPS, norm_eps = NORM_EPS, gate_eps = NORM_EPS,
        conv_weight = t["cw"], conv_offset = 24, push_slot = push,
    )
    return site, t


@pytest.mark.parametrize("roles, gates", [(1, 0), (3, 0), (1, 3), (3, 3)])
@pytest.mark.parametrize("normed", [True, False])
def test_site_mix(device, roles, gates, normed):
    """BC_AttnResidual.mix is the kernels above in one call: the first-pass mix, and on a later pass both
    mixes and the gates over the caller's scratch"""
    dim, bsz, seq = 2304, 2, 3
    site, t = make_site(device, dim, roles, gates, normed, False, -1, roles * 3 + gates)
    g = torch.Generator().manual_seed(5)
    x = (torch.randn((bsz, seq, 7, dim), generator = g) * torch.logspace(-1, 1, 7).view(7, 1)).to(device)
    dt = torch.half if normed else torch.float

    out = torch.empty((roles, bsz, seq, dim), dtype = dt, device = device)
    site.mix(x, out, False)
    ref = torch.empty((roles, bsz * seq, dim), dtype = dt, device = device)
    ext.attn_res_mix(x, t["src"], t["q"], t["w"], ref, MIX_EPS, NORM_EPS)
    assert torch.equal(out.view_as(ref), ref)

    if gates:
        scratch = torch.empty((site.scratch_size(bsz * seq),), dtype = torch.float, device = device)
        out = torch.empty((gates, bsz, seq, dim), dtype = dt, device = device)
        site.mix(x, out, True, scratch)
        a = torch.empty((roles, bsz * seq, dim), device = device)
        m = torch.empty((gates, bsz * seq, dim), device = device)
        ra = torch.empty((roles, bsz * seq), device = device)
        rm = torch.empty((gates, bsz * seq), device = device)
        ext.attn_res_mix2(x, t["src"], t["q"], a, t["prev"], t["mq"], m, MIX_EPS, rms0 = ra, rms1 = rm, rms_eps = NORM_EPS)
        ref = torch.empty((gates, bsz * seq, dim), dtype = dt, device = device)
        ext.attn_res_gate(a, m, t["down"], t["forget"], t["gain"], t["w"], ref, NORM_EPS, NORM_EPS, rms_a = ra, rms_m = rm)
        assert torch.equal(out.view_as(ref), ref)

        # The paired mix is the two mixes, with their rms factors
        a1, m1 = torch.empty_like(a), torch.empty_like(m)
        ext.attn_res_mix(x, t["src"], t["q"], None, a1, MIX_EPS, 0.0)
        ext.attn_res_mix(x, t["prev"], t["mq"], None, m1, MIX_EPS, 0.0)
        assert torch.equal(a, a1) and torch.equal(m, m1)
        for v, r in ((a, ra), (m, rm)):
            assert torch.allclose(r, torch.rsqrt(v.square().mean(dim = -1) + NORM_EPS), rtol = 1e-5)


@pytest.mark.parametrize("push", [-1, 4])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_site_apply(device, push, mode):
    """BC_AttnResidual.apply: the output convolution over the layer's tail bank (the site's channel range, the
    batch's slots, in the step's conv mode), then the stack update"""
    dim, bsz, seq, kernel, hist = 304, 2, 3, 4, 8
    site, t = make_site(device, dim, 1, 0, True, True, push, 9 + mode)
    g = torch.Generator().manual_seed(push + 20)
    stack = torch.randn((bsz, seq, 7, dim), generator = g).to(device)
    y = torch.randn((bsz, seq, dim), generator = g).to(device)
    state = torch.randn((3, 24 + dim, kernel + hist), generator = g).to(device, torch.half)
    slots = torch.tensor([2, 0], dtype = torch.int32, device = device)
    scratch = torch.empty((site.scratch_size(bsz * seq),), dtype = torch.float, device = device)

    ref_state, ref_stack = state.clone(), stack.clone()
    conv = torch.empty_like(y)
    ext.cuda_causal_conv1d_update(y, ref_state, slots, t["cw"], None, conv, False, mode >= 1, mode == 2,
                                  token_major = True, state_offset = 24)
    ext.attn_res_apply(conv, ref_stack, push)

    site.apply(y, stack, state, slots, mode, scratch)
    assert torch.equal(stack, ref_stack) and torch.equal(state, ref_state)
