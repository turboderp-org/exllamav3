"""
Muse Glimmer vision tower, patch embedder: the interpolated position embedding against F.grid_sample, and the
scratch it takes. The interpolation reads four rows of the table per patch; gathering them all at once needs four
times the memory of the result, for a large image a few hundred MB next to a text model that is already loaded.
"""

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from exllamav3.architecture.mm_processing.muse_glimmer import muse_bilinear_pos_emb
from exllamav3.modules.arch_specific.muse_glimmer import MuseGlimmerVisionPatchEmbedder
from testlib.checkpoint import module_config

pytestmark = pytest.mark.nogpu

KEY = "embedder"
SIDE, DIM, PATCH_DIM = 16, 32, 12


class LargestOutput(TorchDispatchMode):
    """Records the size in bytes of the largest tensor any operation returns"""

    def __init__(self):
        super().__init__()
        self.nbytes = 0

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            self.nbytes = max(self.nbytes, out.nbytes)
        return out


@pytest.fixture
def tensors():
    gen = torch.Generator().manual_seed(1)
    return {
        f"{KEY}.patch_embedding.weight": torch.randn(DIM, PATCH_DIM, generator = gen).half(),
        f"{KEY}.position_embedding_table.weight": torch.randn(SIDE * SIDE, DIM, generator = gen).half(),
    }


@pytest.fixture
def embedder(tensors, tmp_path):
    module = MuseGlimmerVisionPatchEmbedder(module_config(tensors, tmp_path), KEY, DIM, PATCH_DIM)
    module.load(torch.device("cpu"))
    yield module
    module.unload()


def make_inputs(grid):
    patches = torch.randn(1, grid[0] * grid[1], PATCH_DIM, generator = torch.Generator().manual_seed(2)).half()
    indices, weights = muse_bilinear_pos_emb(*grid, SIDE)
    return patches, {"bilinear_indices": indices, "bilinear_weights": weights}


@pytest.mark.parametrize("grid", [(16, 16), (6, 10), (40, 23), (1, 1)])
def test_position_embedding_matches_grid_sample(embedder, tensors, grid):
    patches, params = make_inputs(grid)
    ours = embedder.forward(patches, params)

    table = tensors[f"{KEY}.position_embedding_table.weight"].float()
    ys, xs = ((torch.arange(n) * 2 + 1) / n - 1 for n in grid)
    points = torch.stack(torch.meshgrid(ys, xs, indexing = "ij")[::-1], dim = -1)
    pos_emb = F.grid_sample(
        table.view(1, SIDE, SIDE, DIM).permute(0, 3, 1, 2), points[None],
        mode = "bilinear", padding_mode = "zeros", align_corners = False,
    ).permute(0, 2, 3, 1).reshape(1, -1, DIM)
    ref = embedder.patch_embedding.forward(patches, params).float() + pos_emb
    torch.testing.assert_close(ours, ref, atol = 1e-5, rtol = 1e-5)


def test_position_embedding_gathers_one_corner_at_a_time(embedder):
    patches, params = make_inputs((40, 23))
    with LargestOutput() as largest:
        out = embedder.forward(patches, params)
    assert out.dtype == torch.float
    assert largest.nbytes == out.nbytes
