"""Exercise scale sampling on tied, distinct and very small groups of 16 by 16 tiles."""
import pytest
import torch

from exllamav3.modules.quant.exl3_lib.quantize import sample_scale_tiles, tensor_core_perm


@pytest.mark.parametrize("rows, cols, width", [(1, 1, 3), (3, 5, 2), (16, 32, 1), (128, 32, 3)])
@pytest.mark.parametrize("levels", [1, 7, None])
@pytest.mark.parametrize("cpu", [pytest.param(True, marks = pytest.mark.nogpu), False], ids = ["cpu", "gpu"])
def test_scale_tile_order(device, rows, cols, width, levels, cpu):
    # Encode the flat index in the signs. Equal mean squares can still identify different tiles.
    n = rows * cols
    index = torch.arange(n)[:, None]
    signs = 1 - 2 * ((index >> (torch.arange(256) % 16)) & 1)
    energy = 1 + ((index * 71 + 3) % (levels or n))
    tiles = (signs * energy).float().to("cpu" if cpu else device)
    weight = tiles.view(rows, cols, 16, 16).transpose(1, 2).reshape(16 * rows, 16 * cols)

    length = max(rows, cols)
    diagonal = [(i % rows) * cols + (i + j) % cols for i in range(length) for j in range(width)]
    count = min(max(8, length * width // 16), (n + 1) // 2)
    scores = energy.flatten().tolist()
    order = sorted(range(n), key = lambda i: (scores[i], i))
    ids = diagonal + order[::-1][:count] + order[:count]
    expected = tiles[ids][:, tensor_core_perm(tiles.device)]

    for _ in range(3):
        actual = sample_scale_tiles(weight, width)
        assert actual.is_contiguous()
        assert torch.equal(actual, expected)
