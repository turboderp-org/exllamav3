import pytest

from exllamav3.cache.qsa import CacheLayer_qsa_quant
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.constants import PAGE_SIZE

pytestmark = pytest.mark.nogpu


class _DummyIdx:
    head_dim = 128
    compress_ratio = 4


class _DummyAttn:
    qsa_indexer = _DummyIdx()
    num_kv_heads = 4
    head_dim = 128
    layer_idx = 0


def _reconstruct(layer, attn):
    exported = layer.tp_export(None)
    assert exported["cls"] is type(layer)
    return exported["cls"](None, attn, **exported["args"])


@pytest.mark.parametrize("compand_a", [0.0, 0.75])
def test_cache_layer_quant_tp_export_preserves_compand_a(compand_a):
    attn = _DummyAttn()
    max_num_tokens = PAGE_SIZE * 4
    layer = CacheLayer_quant(
        config = None,
        attention = attn,
        cache_id = 3,
        max_num_tokens = max_num_tokens,
        k_bits = 8,
        v_bits = 4,
        compand_a = compand_a,
    )

    rebuilt = _reconstruct(layer, attn)
    assert rebuilt.cache_id == 3
    assert rebuilt.max_num_tokens == max_num_tokens
    assert rebuilt.k_bits == 8
    assert rebuilt.v_bits == 4
    assert rebuilt.compand_a == compand_a


@pytest.mark.parametrize("compand_a", [0.0, 0.5])
def test_cache_layer_qsa_quant_tp_export_preserves_compand_a(compand_a):
    attn = _DummyAttn()
    max_num_tokens = PAGE_SIZE * 4
    layer = CacheLayer_qsa_quant(
        config = None,
        attention = attn,
        cache_id = 5,
        max_num_tokens = max_num_tokens,
        k_bits = 6,
        v_bits = 8,
        compand_a = compand_a,
        sysmem = True,
        hot_tokens = 512,
    )

    rebuilt = _reconstruct(layer, attn)
    assert rebuilt.cache_id == 5
    assert rebuilt.max_num_tokens == max_num_tokens
    assert rebuilt.k_bits == 6
    assert rebuilt.v_bits == 8
    assert rebuilt.compand_a == compand_a
    assert rebuilt.sysmem is True
    assert rebuilt.hot_tokens == 512
