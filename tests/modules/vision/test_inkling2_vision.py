"""
Inkling 2 vision tower, host side: the position table resampling against F.interpolate, the rotary angle grid
against the reference's layout, patch extraction (padding, normalization, patch and feature order) and the
checkerboard under transparent pixels.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from exllamav3.architecture.mm_processing.inkling2 import (
    PAD_VALUE,
    inkling2_bilinear_pos_emb,
    inkling2_patchify,
    inkling2_rope_grid_2d,
    inkling2_to_rgb,
)

pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize("grid", [(6, 10), (32, 32), (24, 40), (70, 33), (1, 1)])
def test_position_table_resampling_matches_interpolate(grid):
    side, dim = 32, 8
    table = torch.randn(side * side, dim, generator = torch.Generator().manual_seed(1))
    indices, weights = inkling2_bilinear_pos_emb(*grid, side)
    ours = (table[indices] * weights[:, :, None]).sum(0)
    ref = F.interpolate(
        table.view(1, side, side, dim).permute(0, 3, 1, 2), size = grid, mode = "bilinear", align_corners = False
    ).permute(0, 2, 3, 1).reshape(-1, dim)
    torch.testing.assert_close(ours, ref, atol = 1e-5, rtol = 1e-5)


def test_rope_grid_layout():
    # Reference: positions (row, col) counted from 1, class token at (0, 0); per token the angles are
    # [col * inv_freq, row * inv_freq], each repeated over an interleaved channel pair
    gh, gw, head_dim, theta = 3, 5, 64, 10000.0
    grid = inkling2_rope_grid_2d(gh, gw, head_dim, theta)
    assert grid.shape == (1 + gh * gw, head_dim // 2)
    assert torch.count_nonzero(grid[0]) == 0
    spatial = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, spatial, 2, dtype = torch.float) / spatial))
    for y in range(gh):
        for x in range(gw):
            row = grid[1 + y * gw + x]
            torch.testing.assert_close(row[: spatial // 2], (x + 1) * inv_freq)
            torch.testing.assert_close(row[spatial // 2 :], (y + 1) * inv_freq)


@pytest.mark.parametrize("size", [(40, 40), (333, 517), (81, 39)])
def test_patchify_matches_reference_layout(size):
    width, height = size
    rng = np.random.default_rng(2)
    pixels = rng.integers(0, 256, size = (height, width, 3), dtype = np.uint8)
    patches, (rows, cols) = inkling2_patchify(pixels, 20, 2, 0.5, 0.5)
    assert (rows, cols) == (-(-height // 40), -(-width // 40))
    assert patches.shape == (rows * 2 * cols * 2, 1200)

    # The reference pads to the cell grid with -1 on the 0..255 scale, normalizes, and hands the tower one
    # (40, 40, 3) cell per token; the tower cuts each cell into 2x2 patches with features (py, px, channel)
    padded = torch.full((rows * 40, cols * 40, 3), PAD_VALUE)
    padded[:height, :width] = torch.from_numpy(pixels)
    padded = (padded / 255.0 - 0.5) / 0.5
    cells = padded.view(rows, 40, cols, 40, 3).permute(0, 2, 1, 3, 4).reshape(rows * cols, 40, 40, 3)
    ref = cells.reshape(-1, 2, 20, 2, 20, 3).transpose(2, 3).reshape(rows, cols, 2, 2, 1200)
    ours = patches.view(rows, 2, cols, 2, 1200).permute(0, 2, 1, 3, 4)
    torch.testing.assert_close(ours, ref)
    if height % 40:
        assert torch.all(patches.view(rows * 2, cols * 2, 20, 20, 3)[-1, :, -1] < -1.0)


def test_transparency_is_composited_on_the_checkerboard():
    rgba = np.zeros((20, 20, 4), dtype = np.uint8)
    rgba[:, :, 0] = 200
    rgba[:10, :, 3] = 255         # opaque top half
    rgba[10:, :, 3] = 0           # fully transparent bottom half
    rgba[5, 5] = (10, 20, 30, 128)
    out = inkling2_to_rgb(Image.fromarray(rgba, "RGBA"))
    assert out.shape == (20, 20, 3)
    assert tuple(out[0, 0]) == (200, 0, 0)
    assert tuple(out[12, 3]) == (153, 153, 153) and tuple(out[12, 9]) == (204, 204, 204)
    assert tuple(out[17, 3]) == (204, 204, 204)
    bg = 204
    assert tuple(out[5, 5]) == tuple((c * 128 + bg * 127 + 127) // 255 for c in (10, 20, 30))
    opaque = Image.fromarray(rgba[:, :, :3], "RGB")
    assert np.array_equal(inkling2_to_rgb(opaque), rgba[:, :, :3])
