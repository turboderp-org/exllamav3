"""Unit tests for GatedDeltaNet TP allocation with asymmetric K/V head dims and NemoChonk TP enablement."""
from types import SimpleNamespace
import pytest
from exllamav3.modules.gated_delta_net import GatedDeltaNet
from exllamav3.architecture.nemochonk import NemoChonkModel


class _DummyProj:
    def storage_size(self):
        return 1024

    def recons_size(self):
        return 256


@pytest.mark.parametrize("k_dim, v_dim, n_k, n_v, expect_cw, expect_ch", [
    (128, 64, 24, 24, 2, 12),   # NemoChonk GDP: v_head_dim < 128 -> channel_width=2, 12 TP units
    (64, 128, 24, 24, 2, 12),   # k_head_dim < 128 -> channel_width=2
    (128, 128, 16, 32, 1, 16),  # Standard Qwen3.5 / KDA: already 128-aligned
    (64, 64, 16, 16, 2, 8),     # Both < 128
])
def test_gdn_make_tp_allocation_asymmetric_kv_dims(k_dim, v_dim, n_k, n_v, expect_cw, expect_ch):
    """make_tp_allocation widens channel_width until both k_head_dim and v_head_dim align to 128."""
    stub = SimpleNamespace(
        key="model.layers.0.mixer",
        kda=False,
        kda_direct=False,
        f_a_proj=None,
        g_a_proj=None,
        qkv_proj=None,
        q_proj=_DummyProj(),
        k_proj=_DummyProj(),
        v_proj=_DummyProj(),
        z_proj=_DummyProj(),
        b_proj=_DummyProj(),
        a_proj=_DummyProj(),
        o_proj=_DummyProj(),
        f_b_proj=None,
        g_b_proj=None,
        recurrent_layers=[],
        hidden_size=3072,
        out_dtype=None,
        num_k_heads=n_k,
        num_v_heads=n_v,
        k_head_dim=k_dim,
        v_head_dim=v_dim,
    )
    tpas = GatedDeltaNet.make_tp_allocation(stub, {})
    assert len(tpas) == 1
    assert tpas[0].channel_width == expect_cw
    assert tpas[0].channels_to_split == expect_ch
    assert (tpas[0].channel_width * k_dim) % 128 == 0
    assert (tpas[0].channel_width * v_dim) % 128 == 0


def test_gdn_make_tp_allocation_odd_heads_raises():
    """Unaligned v_head_dim with an odd number of K heads still fails cleanly."""
    stub = SimpleNamespace(
        key="model.layers.0.mixer",
        kda=False,
        kda_direct=False,
        f_a_proj=None,
        g_a_proj=None,
        qkv_proj=None,
        q_proj=_DummyProj(),
        k_proj=_DummyProj(),
        v_proj=_DummyProj(),
        z_proj=_DummyProj(),
        b_proj=_DummyProj(),
        a_proj=_DummyProj(),
        o_proj=_DummyProj(),
        f_b_proj=None,
        g_b_proj=None,
        recurrent_layers=[],
        hidden_size=3072,
        out_dtype=None,
        num_k_heads=15,
        num_v_heads=15,
        k_head_dim=128,
        v_head_dim=64,
    )
    with pytest.raises(AssertionError, match="128-channel"):
        GatedDeltaNet.make_tp_allocation(stub, {})
