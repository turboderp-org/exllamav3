"""
LongRoPE attention scaling with override_max_position_embeddings and RoPE.apply_torch handling of RopeStyle.NONE
(CPU, no CUDA kernels).
"""

import math

import pytest
import torch

from exllamav3.util.rope import RoPE, RopeSettings, RopeStyle

pytestmark = pytest.mark.nogpu


def _longrope_settings(rope_type = "longrope", max_pos = 4096, orig_pos = 4096, override_pos = None):
    return RopeSettings(
        head_dim = 64,
        rope_theta = 10000.0,
        max_position_embeddings = max_pos,
        original_max_position_embeddings = orig_pos,
        override_max_position_embeddings = override_pos,
        rope_scaling = {
            "rope_type": rope_type,
            "short_factor": [1.0] * 32,
            "long_factor": [2.0] * 32,
            "original_max_position_embeddings": orig_pos,
        },
    )


@pytest.mark.parametrize("rope_type", ["longrope", "su"])
def test_longrope_override_above_original_computes_attn_factor(rope_type):
    # When max_position_embeddings <= original_max_position_embeddings but override_max_position_embeddings > b,
    # long_factor is selected and attn_factor must reflect the overridden length rather than falling back to 1.0
    rs = _longrope_settings(rope_type = rope_type, max_pos = 4096, orig_pos = 4096, override_pos = 16384)
    rope = RoPE("cpu", rs)
    expected = math.sqrt(1.0 + math.log(16384 / 4096) / math.log(4096))
    assert rope.attn_factor == pytest.approx(expected)
    expected_inv_freq = 1.0 / (2.0 * (10000.0 ** (torch.arange(0, 64, 2).float() / 64)))
    torch.testing.assert_close(rope.inv_freq, expected_inv_freq)


def test_longrope_override_scales_from_override_not_base_max_pos():
    rs = _longrope_settings(max_pos = 8192, orig_pos = 4096, override_pos = 32768)
    rope = RoPE("cpu", rs)
    expected = math.sqrt(1.0 + math.log(32768 / 4096) / math.log(4096))
    assert rope.attn_factor == pytest.approx(expected)


def test_longrope_override_at_or_below_original_resets_attn_factor():
    rs = _longrope_settings(max_pos = 16384, orig_pos = 4096, override_pos = 4096)
    rope = RoPE("cpu", rs)
    assert rope.attn_factor == pytest.approx(1.0)
    expected_inv0 = 1.0 / (1.0 * (10000.0 ** 0.0))
    assert rope.inv_freq[0].item() == pytest.approx(expected_inv0)


def test_longrope_without_override_matches_base_max_pos():
    rope_ext = RoPE("cpu", _longrope_settings(max_pos = 16384, orig_pos = 4096, override_pos = None))
    assert rope_ext.attn_factor == pytest.approx(math.sqrt(1.0 + math.log(16384 / 4096) / math.log(4096)))

    rope_short = RoPE("cpu", _longrope_settings(max_pos = 4096, orig_pos = 4096, override_pos = None))
    assert rope_short.attn_factor == pytest.approx(1.0)


@pytest.mark.parametrize("rank", [3, 4])
@pytest.mark.parametrize("with_k", [True, False])
@pytest.mark.parametrize("in_place", [False, True])
def test_apply_torch_rope_style_none_preserves_tensors(rank, with_k, in_place):
    rope = RoPE("cpu", RopeSettings(head_dim = 64, rope_theta = 10000.0, rope_style = RopeStyle.NONE))
    shape = (5, 4, 64) if rank == 3 else (2, 5, 4, 64)
    torch.manual_seed(0)
    q = torch.randn(shape, dtype = torch.half)
    k = torch.randn(shape, dtype = torch.half) if with_k else None
    q_orig = q.clone()
    k_orig = k.clone() if k is not None else None

    out_q, out_k = rope.apply_torch(q, k, pos = 7, in_place = in_place)

    assert out_q.dtype == torch.half
    assert torch.equal(out_q, q_orig)
    if with_k:
        assert out_k.dtype == torch.half
        assert torch.equal(out_k, k_orig)
    else:
        assert out_k is None

    if in_place:
        assert out_q is q
        assert out_k is k
    else:
        assert out_q.data_ptr() != q.data_ptr()
        if with_k:
            assert out_k.data_ptr() != k.data_ptr()


def test_apply_torch_rope_style_none_with_positions_and_position_ids():
    rope = RoPE("cpu", RopeSettings(head_dim = 64, rope_theta = 10000.0, rope_style = RopeStyle.NONE))
    q = torch.randn((2, 4, 2, 64), dtype = torch.half)
    k = torch.randn((2, 4, 2, 64), dtype = torch.half)
    q_orig = q.clone()
    k_orig = k.clone()

    out_q1, out_k1 = rope.apply_torch(q, k, positions = torch.tensor([3, 9]))
    assert torch.equal(out_q1, q_orig)
    assert torch.equal(out_k1, k_orig)

    out_q2, out_k2 = rope.apply_torch(q, k, position_ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]]))
    assert torch.equal(out_q2, q_orig)
    assert torch.equal(out_k2, k_orig)
    assert rope.cached_sin is None
    assert rope.cached_cos is None


@pytest.mark.parametrize("style", [RopeStyle.NEOX, RopeStyle.GPTJ])
@pytest.mark.parametrize("with_k", [True, False])
def test_apply_torch_neox_and_gptj_still_rotate(style, with_k):
    rope = RoPE("cpu", RopeSettings(head_dim = 64, rope_theta = 10000.0, rope_style = style))
    torch.manual_seed(1)
    q = torch.randn((1, 4, 2, 64), dtype = torch.half)
    k = torch.randn((1, 4, 2, 64), dtype = torch.half) if with_k else None
    out_q, out_k = rope.apply_torch(q, k, pos = 5)
    assert out_q.shape == q.shape
    assert not torch.equal(out_q[:, 1:], q[:, 1:])
    if with_k:
        assert out_k.shape == k.shape
        assert not torch.equal(out_k[:, 1:], k[:, 1:])
    else:
        assert out_k is None

