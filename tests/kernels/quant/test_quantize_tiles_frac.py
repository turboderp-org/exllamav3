"""
quantize_tiles_frac, the half-integer rate Viterbi quantizer (K = KA + 0.5: KA- and (KA + 1)-bit steps alternating,
MASK 0xAAAA, mul1 codebook only), mirroring tests/kernels/quant/test_quantize_tiles.py for integer K:

- the encoding is a valid tail-biting trellis path at the alternating step widths (window i's top 16 - D(i) bits are
  window i - 1's low bits, wrapping), and the returned tile is exactly the mul1 decode of the returned encoding
- the MSE for unit Gaussian tiles stays within per-rate bounds and below the integer rate KA's MSE on the same tiles
  (the extra half bit has to buy distortion)
- a tile that is itself a decoded valid codeword is recovered exactly
- results do not depend on batch composition or on the 128-tile batching of the scratch (batches crossing it)
- rejections: rates without an instance, tile length != 256, wrong dtypes; an empty batch is a no-op

References: testlib.trellis (NumPy codebook decode, ring step widths, bitstream unpack); quantize_tiles (integer K)
for the relative distortion bound only.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.exl3_lib.quantize import get_temp_buffers_frac, quantize_tiles
from testlib import trellis as tref

HALF_K = [1.5, 2.5, 3.5]
# Unit Gaussian tiles. The Gaussian rate-distortion function halves the MSE per half bit; the integer-K quantizer
# sits at ~0.28 / 0.068 / 0.018 for K = 1 / 2 / 3, so the half rates are bounded at roughly the geometric mean of
# their neighbours with headroom
max_mse = {1.5: 0.2, 2.5: 0.05, 3.5: 0.013}


def _q(x, K):
    return quantize_tiles(x, {"K": K, "mul1": True})


def _check_encoding(y, idx, K):
    idx_np = idx.cpu().numpy().view(np.uint16)
    assert tref.is_tail_biting(idx_np, K), "not a tail-biting path at the alternating step widths"
    dec = tref.decode(idx_np, "mul1").astype(np.float32)
    assert np.array_equal(y.cpu().numpy(), dec), "returned tile is not the decode of the returned encoding"


@pytest.mark.parametrize("batch", [1, 17, 128, 131])
@pytest.mark.parametrize("K", HALF_K)
@torch.inference_mode()
def test_encode(device, K, batch):
    torch.manual_seed(batch)
    x = torch.randn((batch, 256), device = device)
    y, idx = _q(x, K)
    _check_encoding(y, idx, K)
    mse = F.mse_loss(y, x).item()
    assert mse < max_mse[K], f"mse {mse:.4f}"


@pytest.mark.parametrize("K", HALF_K)
@torch.inference_mode()
def test_half_bit_buys_distortion(device, K):
    torch.manual_seed(0)
    x = torch.randn((256, 256), device = device)
    mse_half = F.mse_loss(_q(x, K)[0], x).item()
    mse_int = F.mse_loss(_q(x, int(K))[0], x).item()
    assert mse_half < 0.75 * mse_int, f"K = {K}: {mse_half:.4f} vs K = {int(K)}: {mse_int:.4f}"


@pytest.mark.parametrize("batch", [1, 64])
@pytest.mark.parametrize("K", HALF_K)
@torch.inference_mode()
def test_encode_ideal(device, K, batch):
    """A random valid codeword (every packed bit pattern is one) decodes to a tile the quantizer reproduces exactly"""
    words = tref.unpack(tref.random_packed(batch, K, np.random.default_rng(batch)), K)
    ideal = torch.from_numpy(tref.decode(words, "mul1").astype(np.float32)).to(device)
    y, idx = _q(ideal, K)
    assert torch.equal(y, ideal)
    _check_encoding(y, idx, K)


@pytest.mark.parametrize("K", HALF_K)
@torch.inference_mode()
def test_batch_independence(device, K):
    """Tiles quantize the same alone, in a batch and across the 128-tile scratch batching"""
    torch.manual_seed(1)
    x = torch.randn((260, 256), device = device) * 1.2
    x[0] = 0
    x[1] = 2
    x[2] = torch.linspace(-4, 4, 256, device = device)
    y, idx = _q(x, K)
    _check_encoding(y, idx, K)
    for lo, hi in ((0, 3), (127, 130), (255, 260)):
        ys, idxs = _q(x[lo:hi], K)
        assert torch.equal(idxs, idx[lo:hi]) and torch.equal(ys, y[lo:hi]), (lo, hi)


@pytest.mark.parametrize("K", HALF_K)
@torch.inference_mode()
def test_packed_history(device, K):
    """Reuse a two-tile scratch across waves. Only the packed prefix of legacy scratch is needed."""
    ka = int(K)
    edges = 65536 >> ka
    wave = ext.quantize_tiles_frac_scratch(device.index, ka)
    assert wave >= 128
    assert get_temp_buffers_frac(device, ka)[1].shape == (wave, 256, 2048)
    torch.manual_seed(7)
    x = torch.randn((5, 256), device = device)
    x[0] = 0
    x[1] = 1
    expected, ids = _q(x, K)
    _check_encoding(expected, ids, K)
    costs = torch.empty((2, 2, edges), dtype = torch.half, device = device)
    y = torch.empty_like(x)
    i = torch.empty_like(x, dtype = torch.short)
    used = 2 * 256 * 2048
    for width in (2048, edges):
        history = torch.full((2, 256, width), -1, dtype = torch.short, device = device)
        i.fill_(-1)
        y.fill_(float("nan"))
        ext.quantize_tiles_frac(x, y, i, costs, history, ka, 0xAAAA)
        assert torch.equal(i, ids) and torch.equal(y, expected)
        assert (history.view(-1)[used:] == -1).all()
    small = history[:, :, :2047].contiguous()
    with pytest.raises(RuntimeError, match = "history width"):
        ext.quantize_tiles_frac(x, y, i, costs, small, ka, 0xAAAA)
    with pytest.raises(RuntimeError, match = "scratch must hold at least one tile"):
        ext.quantize_tiles_frac(x, y, i, costs, history[:0], ka, 0xAAAA)
    with pytest.raises(RuntimeError, match = "scratch must hold at least one tile"):
        ext.quantize_tiles_frac(x, y, i, costs[:0], history, ka, 0xAAAA)


@torch.inference_mode()
def test_rejections(device):
    x = torch.randn((2, 256), device = device)
    y = torch.empty_like(x)
    i = torch.empty_like(x, dtype = torch.short)
    costs, edges = get_temp_buffers_frac(device, 2)
    with pytest.raises(RuntimeError, match = "no instance"):
        ext.quantize_tiles_frac(x, y, i, costs, edges, 2, 0x5555)
    for ka in (-1, 0, 4, 32):
        with pytest.raises(RuntimeError, match = "no instance"):
            ext.quantize_tiles_frac(x, y, i, costs, edges, ka, 0xAAAA)
    x160 = torch.randn((2, 160), device = device)
    with pytest.raises(RuntimeError, match = "tile length"):
        ext.quantize_tiles_frac(x160, torch.empty_like(x160), torch.empty_like(x160, dtype = torch.short),
                                costs, edges, 2, 0xAAAA)
    with pytest.raises(RuntimeError):
        ext.quantize_tiles_frac(x.half(), y, i, costs, edges, 2, 0xAAAA)
    with pytest.raises(RuntimeError):
        ext.quantize_tiles_frac(x, y, i.int(), costs, edges, 2, 0xAAAA)


@pytest.mark.parametrize("K", HALF_K)
@torch.inference_mode()
def test_specialized_matches_generic(device, K, monkeypatch):
    if torch.version.hip:
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1201":
            pytest.skip("gfx1201 specialization")
    else:
        props = torch.cuda.get_device_properties(device)
        if props.major < 8:
            pytest.skip("CUDA sm_80+ specialization")
    torch.manual_seed(157)
    x = torch.randn((257, 256), device = device)
    x[0] = 0
    x[1] = 1
    x[2:6].round_()
    x[126:130, 128:] = x[126:130, :128]
    x[251] = 65504
    x[252, 0] = float("nan")
    x[253, 127] = float("inf")
    x[254, 128] = -float("inf")
    x[255] *= 1e-5
    monkeypatch.setenv("EXL3_QT_OPTIMIZED", "0")
    expected, ids = _q(x, K)
    monkeypatch.delenv("EXL3_QT_OPTIMIZED")
    costs, history = get_temp_buffers_frac(device, int(K))
    costs.fill_(-1)
    y, idx = _q(x, K)
    assert torch.equal(y, expected) and torch.equal(idx, ids)
    assert (costs == -1).all()  # the specialization keeps costs in shared memory

    # A contiguous short view can start halfway through a history word.
    unaligned = history.view(-1)[1:history[0].numel() + 1].view_as(history[:1])
    ext.quantize_tiles_frac(x[:3], y[:3], idx[:3], costs, unaligned, int(K), 0xAAAA)
    assert torch.equal(y[:3], expected[:3]) and torch.equal(idx[:3], ids[:3])
    assert (costs[0] != -1).any()


@torch.inference_mode()
def test_empty_batch(device):
    x = torch.empty((0, 256), device = device)
    costs, edges = get_temp_buffers_frac(device, 1)
    ext.quantize_tiles_frac(x, torch.empty_like(x), torch.empty_like(x, dtype = torch.short), costs, edges, 1, 0xAAAA)
    torch.cuda.synchronize(device)
