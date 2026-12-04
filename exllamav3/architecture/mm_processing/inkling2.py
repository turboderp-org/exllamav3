import math
import numpy as np
import torch
from PIL import Image

# Raw value (on the 0..255 scale) of the pixels that pad an image to the cell grid
PAD_VALUE = -1.0


def inkling2_to_rgb(image: Image.Image) -> np.ndarray:
    """
    (H, W, 3) uint8. Transparent regions are composited on the reference's checkerboard (8 px squares of
    204 / 153) rather than a flat colour
    """
    if not image.has_transparency_data:
        return np.array(image.convert("RGB"), dtype = np.uint8)
    rgba = np.array(image.convert("RGBA")).astype(np.uint16)
    height, width, _ = rgba.shape
    y, x = np.ogrid[:height, :width]
    background = np.where((x // 8 + y // 8) % 2 == 0, 204, 153).astype(np.uint16)
    alpha = rgba[:, :, 3:4]
    blended = rgba[:, :, :3] * alpha + background[:, :, None] * (255 - alpha) + 127
    return (blended // 255).astype(np.uint8)


def inkling2_patchify(
    pixels: np.ndarray,
    patch_size: int,
    merge_size: int,
    image_mean: float,
    image_std: float,
):
    """
    The image is not resized: it is padded at the bottom and right to whole cells of patch_size * merge_size
    pixels (one cell per language-model token), normalized, and cut into the tower's native patches.
    Returns (rows * cols, patch_size ** 2 * 3) fp32 patches in raster order over the native grid, each laid
    out (py, px, channel), and the cell grid (rows, cols)
    """
    height, width, _ = pixels.shape
    cell = patch_size * merge_size
    rows, cols = math.ceil(height / cell), math.ceil(width / cell)
    x = torch.full((rows * cell, cols * cell, 3), PAD_VALUE, dtype = torch.float)
    x[:height, :width] = torch.from_numpy(pixels)
    x = (x / 255.0 - image_mean) / image_std
    gh, gw = rows * merge_size, cols * merge_size
    x = x.view(gh, patch_size, gw, patch_size, 3).permute(0, 2, 1, 3, 4)
    return x.reshape(gh * gw, patch_size * patch_size * 3).contiguous(), (rows, cols)


def inkling2_bilinear_pos_emb(grid_h: int, grid_w: int, side: int):
    """
    Bilinear resampling of a (side x side) position table to a (grid_h x grid_w) patch grid, as
    F.interpolate(align_corners = False): source coordinates clamp to the table. Returns (indices, weights),
    (4, grid_h * grid_w) long / fp32, so that pos_emb = (table[indices] * weights[..., None]).sum(0), rows in
    raster order
    """
    def axis(n: int):
        c = ((torch.arange(n, dtype = torch.float) + 0.5) * (side / n) - 0.5).clamp(0, side - 1)
        i0 = c.floor().long()
        i1 = (i0 + 1).clamp(max = side - 1)
        w1 = c - i0.float()
        return i0, i1, 1.0 - w1, w1

    y0, y1, wy0, wy1 = axis(grid_h)
    x0, x1, wx0, wx1 = axis(grid_w)
    indices = torch.stack([
        (y0[:, None] * side + x0[None, :]).flatten(),
        (y0[:, None] * side + x1[None, :]).flatten(),
        (y1[:, None] * side + x0[None, :]).flatten(),
        (y1[:, None] * side + x1[None, :]).flatten(),
    ])
    weights = torch.stack([
        (wy0[:, None] * wx0[None, :]).flatten(),
        (wy0[:, None] * wx1[None, :]).flatten(),
        (wy1[:, None] * wx0[None, :]).flatten(),
        (wy1[:, None] * wx1[None, :]).flatten(),
    ])
    return indices, weights


def inkling2_rope_grid_2d(grid_h: int, grid_w: int, head_dim: int, theta: float):
    """
    Per-token rotary angles of the tower's sequence [class token, patches in raster order]:
    (1 + grid_h * grid_w, head_dim // 2), one angle per interleaved channel pair, the first half of the
    pairs turning with the column and the second half with the row. Patches count from 1 on both axes, the
    class token sits at (0, 0)
    """
    ypos = torch.arange(1, grid_h + 1).unsqueeze(1).expand(grid_h, grid_w).flatten()
    xpos = torch.arange(1, grid_w + 1).unsqueeze(0).expand(grid_h, grid_w).flatten()
    ids = torch.stack([xpos, ypos], dim = -1)
    ids = torch.cat([torch.zeros((1, 2), dtype = ids.dtype), ids], dim = 0)
    dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype = torch.float) / dim))
    freqs = torch.outer(torch.arange(max(grid_h, grid_w) + 1, dtype = torch.float), inv_freq)
    return freqs[ids].flatten(1)
