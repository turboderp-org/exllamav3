import torch
from exllamav3.constants import PAGE_SIZE
from exllamav3.cache.qsa import CacheLayer_qsa, CacheLayer_qsa_quant, CacheLayer_qsa_nvfp4


class _DummyIdx:
    head_dim = 128
    compress_ratio = 4


class _DummyAttn:
    qsa_indexer = _DummyIdx()
    num_kv_heads = 2
    head_dim = 256
    layer_idx = 0


class _DummyCfg:
    pass


def test_qsa_archive_tensors_excludes_raw_k():
    for layer in (
        CacheLayer_qsa(_DummyCfg(), _DummyAttn(), 0, PAGE_SIZE * 4),
        CacheLayer_qsa_quant(_DummyCfg(), _DummyAttn(), 0, PAGE_SIZE * 4, k_bits = 8, v_bits = 8),
        CacheLayer_qsa_nvfp4(_DummyCfg(), _DummyAttn(), 0, PAGE_SIZE * 4),
    ):
        layer.alloc(torch.device("cpu"))
        all_t = layer.get_tensors()
        arch_t = layer.get_archive_tensors()
        assert any(t is layer.raw_k for t in all_t)
        assert any(t is layer.pooled for t in all_t)
        assert all(t is not layer.raw_k for t in arch_t)
        assert any(t is layer.pooled for t in arch_t)
        assert len(arch_t) == len(all_t) - 1
