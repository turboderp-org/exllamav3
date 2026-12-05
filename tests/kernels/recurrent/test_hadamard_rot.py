"""Pin the packed state rotation to the Sylvester H32 pattern.

A one-step probe decodes to the sign pattern of H32 applied to a basis vector.
"""
import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.util.hadamard import get_hadamard, paley_torch
from testlib.gdn import dequantize_pool

K_HEAD_DIM = V_HEAD_DIM = 128
SUBK = K_HEAD_DIM // 32


def _get_h32(dev):
    return (get_hadamard(32).float() * 32 ** -0.5).to(device = dev)


@pytest.mark.parametrize("bits", [8, 9, 10, 12], ids = ["w8", "w9", "w10", "w12"])
@pytest.mark.parametrize("j", [0, 1, 5, 17, 31])
@torch.inference_mode()
def test_int_state_rotates_the_update_by_sylvester_h32(device, bits, j):
    nk = nv = 1
    seqlen = 1
    mixed_qkv = torch.zeros((1, seqlen, 2 * nk * K_HEAD_DIM + nv * V_HEAD_DIM), device = device).bfloat16()
    mixed_qkv[0, 0, nk * K_HEAD_DIM + j] = 1.0
    mixed_qkv[0, 0, 2 * nk * K_HEAD_DIM] = 1.0
    g = torch.zeros((1, seqlen, nv), device = device)
    beta = torch.ones((1, seqlen, nv), device = device).bfloat16()
    pool = torch.zeros((2, 1, nv, V_HEAD_DIM, K_HEAD_DIM * bits // 8), dtype = torch.int8, device = device)
    scales = torch.zeros((2, 1, nv, V_HEAD_DIM, SUBK), dtype = torch.float16, device = device)
    out = torch.empty((1, seqlen, nv, V_HEAD_DIM), dtype = torch.bfloat16, device = device)

    ext.cuda_recurrent_gated_delta_rule(mixed_qkv, g, beta, pool, out, nk, nv, K_HEAD_DIM, V_HEAD_DIM,
                                        None, False, None, scales, bits)
    torch.cuda.synchronize(device)

    slice_scale = scales[0, 0, 0, 0, 0].float()
    recovered_slice = dequantize_pool(pool, scales, bits)[0, 0, 0, :32, 0] / slice_scale
    h32 = _get_h32(device)
    eye = torch.eye(32, device = device)
    # H @ sgn(H @ e_j) = sqrt(32) * e_j, so the decoded probe pins the Sylvester pattern.
    torch.testing.assert_close(h32 @ recovered_slice, 32 ** 0.5 * eye[:, j], rtol = 2e-2, atol = 2e-2)
    paley_h32 = (paley_torch(32).float() * 32 ** -0.5).to(device = device)
    assert (h32 @ recovered_slice - paley_h32[:, j]).abs().max().item() > 2e-2
