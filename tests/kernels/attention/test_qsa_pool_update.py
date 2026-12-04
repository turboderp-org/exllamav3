"""
_qsa_pool_update_kernel (the pooled block keys of a QSA indexer plane) against a torch reference: fp32 mean of each
block's raw keys rounded to fp16, RMS norm with the (1 + weight) scale, partial NEOX rope at the block start. Covers
the indexer widths in use: a rotary span filling the key, a pass-through part whose width is a power of two
(Qwen3.8-Flash-Next: 128 with 64 rotated) and one whose width is not (the Qwen4 config defaults: 256 with 64 rotated).
Appends run from an empty row and on top of a partly filled block, over a permuted block table; pools the append does
not touch must keep their contents.
"""
import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.attention_fn.qsa_triton import _qsa_pool_update_kernel
from testlib.parity import rfn

EPS = 1e-6


def _reference(raw, w, inv_freq, P, R):
    """raw (tokens, D) fp16 -> pooled keys (tokens // P, D) fp16 of the complete blocks"""
    D = raw.shape[1]
    nb = raw.shape[0] // P
    m = raw[: nb * P].view(nb, P, D).float().mean(dim = 1).half().float()
    y = (m * torch.rsqrt(m.pow(2).mean(dim = -1, keepdim = True) + EPS) * (w.float() + 1.0)).half()
    half = R // 2
    fr = inv_freq.float()[None, :] * (torch.arange(nb, device = raw.device) * P).float()[:, None]
    cos, sin = fr.cos().half(), fr.sin().half()
    lo, hi = y[:, :half], y[:, half:R]
    out = y.clone()
    out[:, :half] = lo * cos - hi * sin
    out[:, half:R] = hi * cos + lo * sin
    return out


@pytest.mark.parametrize("D,R", [(64, 64), (128, 64), (256, 64), (96, 32)])
@pytest.mark.parametrize("P", [4, 8])
def test_qsa_pool_update(device, D, R, P):
    torch.manual_seed(D + R + P)
    pages, bsz = 6, 2
    prior = [0, PAGE_SIZE + 2 * P + 1]          # empty row; a row ending inside a block of its second page
    append = PAGE_SIZE + 5 * P + 2
    w = (torch.randn((D,), device = device) * 0.1).half()
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, R, 2, device = device).float() / R))
    bt = torch.stack([torch.randperm(pages, device = device) for _ in range(bsz)]).int()
    bt[1] += pages
    raw_plane = torch.zeros((2 * pages * PAGE_SIZE, D), dtype = torch.half, device = device)
    pool_plane = torch.full((2 * pages * PAGE_SIZE // P, D), 7.0, dtype = torch.half, device = device)

    history = []
    for b in range(bsz):
        total = prior[b] + append
        h = torch.randn((total, D), device = device).half()
        history.append(h)
        t = torch.arange(total, device = device)
        raw_plane[bt[b].long()[t // PAGE_SIZE] * PAGE_SIZE + t % PAGE_SIZE] = h
    seqlens = torch.tensor(prior, dtype = torch.int32, device = device)

    with torch.cuda.device(device):
        _qsa_pool_update_kernel[(bsz, append // P + 1)](
            raw_plane, pool_plane, w, inv_freq, bt, seqlens, pages, append,
            page_size = PAGE_SIZE, P = P, D = D, ROPE_R = R, attn_factor = 1.0, eps = EPS, MAXPOOLS = 1,
        )

    ppp = PAGE_SIZE // P
    for b in range(bsz):
        ref = _reference(history[b], w, inv_freq, P, R)
        first, nb = prior[b] // P, ref.shape[0]
        pools = torch.arange(first, nb, device = device)
        got = pool_plane[bt[b].long()[pools // ppp] * ppp + pools % ppp]
        assert rfn(got, ref[first:]) < 5e-3, f"row {b}: pooled keys rfn {rfn(got, ref[first:]):.3e}"
        if R < D:
            assert rfn(got[:, R:], ref[first:, R:]) < 1e-3, "pass-through part"
        # Blocks before the append and whole pages past its end are not this launch's to write
        before = torch.arange(0, first, device = device)
        assert bool((pool_plane[bt[b].long()[before // ppp] * ppp + before % ppp] == 7.0).all())
        last_page = (prior[b] + append - 1) // PAGE_SIZE
        for page in range(last_page + 1, pages):
            assert bool((pool_plane[int(bt[b, page]) * ppp:(int(bt[b, page]) + 1) * ppp] == 7.0).all())
