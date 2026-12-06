from __future__ import annotations
import torch
import triton
import triton.language as tl
from ..util.backend import ROCM
from .attention_fn.smem import pick_config, shared_bytes

# The message gates of a block-attention-residual site for prefill-sized inputs (see attn_residual.py):
#
#   d = down [rms(a) || rms(m)],   out = norm((1 - tanh(F d)) * a + tanh(G d) * m)
#
# as two kernels over tiles of rows, with the low-rank products on the tensor cores and nothing of (rows, hidden)
# size written but the blended rows. The products take fp16 operands and accumulate in fp32. Their fp32 inputs
# (the scaled rows, d) go in as an fp16 value plus the fp16 remainder of its rounding, so the result carries the
# rounding of the remainder only; the weights are cast, which is exact for weights stored in half precision
# (gate_many_ok).

# Rows, columns of a tile, warps, stages
if ROCM:
    GATE_DOWN_CFG = (16, 64, 4, 1)
    GATE_FINISH_CFG = (16, 64, 4, 1)
else:
    GATE_DOWN_CFG = (64, 64, 4, 3)
    GATE_FINISH_CFG = (32, 64, 4, 2)


@triton.jit
def _tanh(x):
    t = tl.exp2((-2.0 * 1.4426950408889634) * tl.abs(x))
    r = (1.0 - t) / (1.0 + t)
    return tl.where(x >= 0, r, -r)


@triton.jit(do_not_specialize = ["rows", "n_a"])
def _gate_down_kernel(
    a, m,                # (n_a, rows, dim), (gates, rows, dim) fp32
    ra, rm,              # (n_a, rows), (gates, rows) fp32: 1 / rms of the rows
    down,                # (gates, R, 2 * dim) fp16 or fp32
    d,                   # (gates, rows, R) fp32, out
    rows, n_a,
    dim: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    pm = tl.program_id(0)
    g = tl.program_id(1)
    om = pm * BM + tl.arange(0, BM)
    vm = om < rows
    ga = tl.minimum(g, n_a - 1)
    rk = tl.arange(0, R)
    acc = tl.zeros((BM, R), tl.float32)
    # (a and m in loops of their own: four products in one loop body run out of registers)
    for src in tl.static_range(2):
        if src == 0:
            x = a + (ga * rows + om[:, None]) * dim
            sc = tl.load(ra + ga * rows + om, mask = vm, other = 0.0)
        else:
            x = m + (g * rows + om[:, None]) * dim
            sc = tl.load(rm + g * rows + om, mask = vm, other = 0.0)
        w = down + (g * R + rk[:, None]) * (2 * dim) + src * dim
        for d0 in range(0, dim, BD):
            od = d0 + tl.arange(0, BD)
            xv = tl.load(x + od[None, :], mask = vm[:, None], other = 0.0) * sc[:, None]
            wt = tl.trans(tl.load(w + od[None, :]).to(tl.float16))
            xh = xv.to(tl.float16)
            acc = tl.dot(xh, wt, acc)
            acc = tl.dot((xv - xh.to(tl.float32)).to(tl.float16), wt, acc)
    tl.store(d + (g * rows + om[:, None]) * R + rk[None, :], acc, mask = vm[:, None])


@triton.jit(do_not_specialize = ["rows", "n_a", "n_w"])
def _gate_finish_kernel(
    d,                   # (gates, rows, R) fp32
    forget, gain,        # (gates, R, dim) fp16 or fp32
    a, m,                # (n_a, rows, dim), (gates, rows, dim) fp32; m is overwritten with the blended rows
    nw,                  # (n_w, dim) fp32 norm weights
    out,                 # (gates, rows, dim) fp16
    rows, n_a, n_w,
    dim: tl.constexpr,
    R: tl.constexpr,
    eps: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
):
    pm = tl.program_id(0)
    g = tl.program_id(1)
    om = pm * BM + tl.arange(0, BM)
    vm = om < rows
    ga = tl.minimum(g, n_a - 1)
    gw = tl.minimum(g, n_w - 1)
    rk = tl.arange(0, R)
    df = tl.load(d + (g * rows + om[:, None]) * R + rk[None, :], mask = vm[:, None], other = 0.0)
    dh = df.to(tl.float16)
    dl = (df - dh.to(tl.float32)).to(tl.float16)
    row_a = a + (ga * rows + om[:, None]) * dim
    row_m = m + (g * rows + om[:, None]) * dim
    ss = tl.zeros((BM,), tl.float32)
    for d0 in range(0, dim, BD):
        od = d0 + tl.arange(0, BD)
        wf = tl.load(forget + (g * R + rk[:, None]) * dim + od[None, :]).to(tl.float16)
        wg = tl.load(gain + (g * R + rk[:, None]) * dim + od[None, :]).to(tl.float16)
        fv = tl.dot(dl, wf, tl.dot(dh, wf))
        gv = tl.dot(dl, wg, tl.dot(dh, wg))
        av = tl.load(row_a + od[None, :], mask = vm[:, None], other = 0.0)
        mv = tl.load(row_m + od[None, :], mask = vm[:, None], other = 0.0)
        bl = (1.0 - _tanh(fv)) * av + _tanh(gv) * mv
        ss += tl.sum(bl * bl, axis = 1)
        tl.store(row_m + od[None, :], bl, mask = vm[:, None])
    # The norm needs the whole row: the blended rows went back into m, and come out of it again here. A thread may
    # read what another one wrote, so all of them finish writing first
    tl.debug_barrier()
    inv = tl.rsqrt(ss / dim + eps)
    row_o = out + (g * rows + om[:, None]) * dim
    for d0 in range(0, dim, BD):
        od = d0 + tl.arange(0, BD)
        bl = tl.load(row_m + od[None, :], mask = vm[:, None], other = 0.0)
        wv = tl.load(nw + gw * dim + od)
        tl.store(row_o + od[None, :], (bl * inv[:, None] * wv[None, :]).to(tl.float16),
                 mask = vm[:, None])


def gate_weights_exact(*weights: torch.Tensor) -> bool:
    """True if every weight survives a round trip through half precision"""
    return all(bool((w.half().float() == w).all()) for w in weights)


def gate_many_ok(gates: int, rows: int, dim: int, rank: int) -> bool:
    """Shapes gate_many covers: tile-sized rank and width, element offsets within int32"""
    return (
        rank in (16, 32, 64, 128) and dim % max(GATE_DOWN_CFG[1], GATE_FINISH_CFG[1]) == 0 and
        gates * rows * max(dim, rank) < 2 ** 31
    )


def _ladder(stock):
    """stock (BM, BD, warps, stages), then fewer pipeline stages, then halved row tiles. BD is kept,
    since gate_many_ok has checked dim against it."""
    bm, bd, warps, stages = stock
    cands = []
    while bm >= 16:
        for st in range(stages, 0, -1):
            cands.append((bm, bd, warps, st))
        bm //= 2
    return cands


def gate_many(
    a: torch.Tensor,
    m: torch.Tensor,
    down: torch.Tensor,
    forget: torch.Tensor,
    gain: torch.Tensor,
    norm_w: torch.Tensor,
    out: torch.Tensor,
    rms_a: torch.Tensor,
    rms_m: torch.Tensor,
    norm_eps: float,
):
    """
    out[g] = norm_g((1 - tanh(F_g d)) * a[g] + tanh(G_g d) * m[g]), d = down_g [a[g] * rms_a[g] || m[g] * rms_m[g]]

    :param a:
        (1 or gates, rows, dim) fp32
    :param m:
        (gates, rows, dim) fp32 messages, overwritten
    :param down:
        (gates, rank, 2 * dim) fp16 or fp32
    :param forget:
        (gates, rank, dim) fp16 or fp32
    :param gain:
        (gates, rank, dim) fp16 or fp32
    :param norm_w:
        (1 or gates, dim) fp32 weights of the output norms
    :param out:
        (gates, rows, dim) fp16
    :param rms_a:
        (1 or gates, rows) fp32, 1 / rms of the rows of a
    :param rms_m:
        (gates, rows) fp32, 1 / rms of the rows of m
    :param norm_eps:
        Epsilon of the output norms
    """
    gates, rows, dim = m.shape
    rank = down.shape[1]
    n_a = a.shape[0]
    assert gate_many_ok(gates, rows, dim, rank)
    assert a.shape[1:] == m.shape[1:] and n_a in (1, gates) and out.numel() == m.numel()
    assert all(t.is_contiguous() for t in (a, m, down, forget, gain, norm_w, out, rms_a, rms_m))
    d = torch.empty((gates, rows, rank), dtype = torch.float, device = a.device)
    # Triton compiles for, and launches on, the current device
    with torch.cuda.device(a.device):
        # Stock tiles first, then fewer stages, then smaller row tiles: at rank 64 the stock tiles need
        # more shared memory than parts like GB10 (sm_121) grant
        stock = GATE_DOWN_CFG
        if not ROCM and rank > 64:
            stock = stock[:3] + (min(stock[3], 2),)
        bm, bd, warps, stages = pick_config(
            a.device, "attn_res_gate_down", (dim, rank, down.dtype),
            _ladder(stock),
            lambda c: shared_bytes(
                _gate_down_kernel, (a, m, rms_a, rms_m, down, d, rows, n_a, dim, rank, c[0], c[1]),
                num_warps = c[2], num_stages = c[3],
            ),
        )
        _gate_down_kernel[(triton.cdiv(rows, bm), gates)](
            a, m, rms_a, rms_m, down, d, rows, n_a, dim, rank, bm, bd,
            num_warps = warps, num_stages = stages,
        )
        stock = GATE_FINISH_CFG
        if not ROCM and rank <= 64 and dim % 128 == 0:
            stock = (stock[0], 128) + stock[2:]
        bm, bd, warps, stages = pick_config(
            a.device, "attn_res_gate_finish", (dim, rank, forget.dtype, norm_w.shape[0]),
            _ladder(stock),
            lambda c: shared_bytes(
                _gate_finish_kernel,
                (d, forget, gain, a, m, norm_w, out, rows, n_a, norm_w.shape[0], dim, rank, float(norm_eps), c[0], c[1]),
                num_warps = c[2], num_stages = c[3],
            ),
        )
        _gate_finish_kernel[(triton.cdiv(rows, bm), gates)](
            d, forget, gain, a, m, norm_w, out, rows, n_a, norm_w.shape[0], dim, rank, float(norm_eps), bm, bd,
            num_warps = warps, num_stages = stages,
        )
