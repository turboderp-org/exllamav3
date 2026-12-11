"""
NVFP4 paged KV kernels (nvfp4_quant_cache_paged / nvfp4_dequant_cache_paged) against the torch reference in
testlib.nvfp4, bit-exact: every fp16 block amax (all scale bytes and E4M3 ties), appends of several lengths through a shuffled block
table, a non-finite block that leaves its neighbours alone, pool-shaped input, and empty / bad-argument cases.
"""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from testlib.nvfp4 import nvfp4_quant_ref, nvfp4_dequant_ref

PAGE = 256
H, D = 2, 256
DIM = H * D


def _pool(pages, device):
    q = torch.zeros(pages, PAGE, DIM // 2, dtype = torch.uint8, device = device)
    s = torch.zeros(pages, PAGE, DIM // 16, dtype = torch.uint8, device = device)
    return q, s


def _i32(x, device):
    return torch.tensor(x, dtype = torch.int32, device = device)


def _rows(t, bt, b, n):
    # logical rows [0, n) of sequence b from a (pages, 256, ...) pool
    flat = t.view(-1, PAGE, *t.shape[2:])
    return torch.cat([flat[bt[b, p]][: min(PAGE, n - p * PAGE)] for p in range((n + PAGE - 1) // PAGE)])


@torch.inference_mode()
def test_nvfp4_every_fp16_amax(device):
    # one block per positive fp16 amax (0x0000..0x7bff), so every scale byte, clamp and reachable E4M3 tie is hit
    g = torch.Generator().manual_seed(0)
    amax = torch.arange(0x7c00, dtype = torch.int16).view(torch.half).float()
    n = -(-amax.numel() // (DIM // 16))
    amax = torch.cat((amax, torch.ones(n * (DIM // 16) - amax.numel())))
    x = (torch.rand(amax.numel(), 16, generator = g) * 2 - 1) * amax.unsqueeze(-1)
    x[:, 0] = amax
    x = x.half().view(1, n, H, D).to(device)
    pages = -(-n // PAGE)
    kq, ks = _pool(pages, device); vq, vs = _pool(pages, device)
    bt = torch.arange(pages, dtype = torch.int32, device = device).unsqueeze(0)
    ext.nvfp4_quant_cache_paged(x, kq, ks, x, vq, vs, _i32([0], device), bt, PAGE, n, True)
    rq, rs = nvfp4_quant_ref(x[0].reshape(n, DIM))
    assert torch.equal(kq.view(-1, DIM // 2)[:n], rq) and torch.equal(ks.view(-1, DIM // 16)[:n], rs)
    assert torch.equal(vq, kq) and torch.equal(vs, ks)
    # amax / 6 lands exactly on a tie: 6.375 -> 1.0625 rounds down to 1.0 (0x38), 7.125 -> 1.1875 up to 1.25 (0x3a)
    sc = ks.view(-1)
    idx = lambda a: int(torch.tensor(a, dtype = torch.half).view(torch.int16))
    assert sc[idx(6.375)].item() == 0x38 and sc[idx(7.125)].item() == 0x3A


@torch.inference_mode()
def test_nvfp4_paged_appends_roundtrip(device):
    g = torch.Generator().manual_seed(1)
    pages_per_seq, bsz = 6, 2
    perm = torch.randperm(bsz * pages_per_seq, generator = g).view(bsz, pages_per_seq)
    bt = perm.to(torch.int32).to(device)
    kq, ks = _pool(bsz * pages_per_seq, device); vq, vs = _pool(bsz * pages_per_seq, device)
    hist_k, hist_v, n = [[], []], [[], []], 0
    for step in (1, 15, 255, 257, 600):
        k = torch.randn(bsz, step, H, D, generator = g).half().to(device)
        v = torch.randn(bsz, step, H, D, generator = g).half().to(device)
        ext.nvfp4_quant_cache_paged(k, kq, ks, v, vq, vs, _i32([n] * bsz, device), bt, PAGE, step, True)
        n += step
        for b in range(bsz):
            hist_k[b].append(k[b]); hist_v[b].append(v[b])

    ko = torch.empty(bsz * pages_per_seq, PAGE, H, D, dtype = torch.half, device = device)
    vo = torch.empty_like(ko)
    ext.nvfp4_dequant_cache_paged(kq, ks, ko, vq, vs, vo, _i32([n] * bsz, device), bt, PAGE)
    for b in range(bsz):
        rk, rv = torch.cat(hist_k[b]).view(n, DIM), torch.cat(hist_v[b]).view(n, DIM)
        assert torch.equal(_rows(kq, bt, b, n), nvfp4_quant_ref(rk)[0])
        assert torch.equal(_rows(ks, bt, b, n), nvfp4_quant_ref(rk)[1])
        assert torch.equal(_rows(ko, bt, b, n).view(n, DIM), nvfp4_dequant_ref(*nvfp4_quant_ref(rk)))
        assert torch.equal(_rows(vo, bt, b, n).view(n, DIM), nvfp4_dequant_ref(*nvfp4_quant_ref(rv)))


@torch.inference_mode()
def test_nvfp4_pool_shaped_input(device):
    # in_contiguous = False: new rows are read from their own paged positions in an fp16 pool
    g = torch.Generator().manual_seed(2)
    bt = _i32([[1, 0]], device)
    pool = torch.randn(2, PAGE, H, D, generator = g).half().to(device)
    kq, ks = _pool(2, device); vq, vs = _pool(2, device)
    ext.nvfp4_quant_cache_paged(pool, kq, ks, pool, vq, vs, _i32([250], device), bt, PAGE, 20, False)
    rq, rs = nvfp4_quant_ref(_rows(pool, bt, 0, 270)[250:].reshape(20, DIM))
    for q, ref in ((kq, rq), (ks, rs), (vq, rq), (vs, rs)):
        assert torch.equal(torch.cat((q[1, 250:], q[0, :14])), ref)
        assert q[1, :250].count_nonzero() == 0 and q[0, 14:].count_nonzero() == 0


@torch.inference_mode()
@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_nvfp4_nonfinite_block_isolated(device, bad):
    x = torch.randn(1, 1, H, D).half()
    x.view(-1)[37] = bad                      # block 2
    x = x.to(device)
    kq, ks = _pool(1, device); vq, vs = _pool(1, device)
    ext.nvfp4_quant_cache_paged(x, kq, ks, x, vq, vs, _i32([0], device), _i32([[0]], device), PAGE, 1, True)
    rq, rs = nvfp4_quant_ref(x.view(1, DIM))
    assert torch.equal(kq[0, :1], rq) and torch.equal(ks[0, :1], rs)
    assert ks[0, 0, 2].item() == 0x7F
    assert ks[0, 0, torch.arange(DIM // 16, device = device) != 2].ne(0x7F).all()


@torch.inference_mode()
def test_nvfp4_empty_and_bad_args(device):
    kq, ks = _pool(1, device); vq, vs = _pool(1, device)
    x = torch.randn(1, 0, H, D, dtype = torch.half, device = device)
    ext.nvfp4_quant_cache_paged(x, kq, ks, x, vq, vs, _i32([0], device), _i32([[0]], device), PAGE, 0, True)
    torch.cuda.synchronize(device)
    assert kq.count_nonzero() == 0 and ks.count_nonzero() == 0
    x = torch.randn(1, 1, H, D, dtype = torch.half, device = device)
    with pytest.raises(RuntimeError, match = "Page size"):
        ext.nvfp4_quant_cache_paged(x, kq, ks, x, vq, vs, _i32([0], device), _i32([[0]], device), 128, 1, True)
    with pytest.raises(RuntimeError, match = "datatype"):
        ext.nvfp4_quant_cache_paged(x.float(), kq, ks, x.float(), vq, vs, _i32([0], device), _i32([[0]], device), PAGE, 1, True)
    with pytest.raises(RuntimeError, match = "dim // 2"):
        ext.nvfp4_quant_cache_paged(x, kq[..., :-1], ks, x, vq[..., :-1], vs, _i32([0], device), _i32([[0]], device), PAGE, 1, True)
