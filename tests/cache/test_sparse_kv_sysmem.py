"""
Tests for pinned_cuda_view sparse KV sysmem offload on QSA (CacheLayer_qsa, CacheLayer_qsa_quant),
DSA (CacheLayer_dsa), and sparse indexed MLA (CacheLayer_MLA_fp16, CacheLayer_MLA_quant):
- Host-backing vs VRAM placement and VRAM-only storage_size() accounting (CSA / raw planes offloaded;
  compact pooled planes — or k_idx when kpool=0 — kept in VRAM)
- Bit-exact parity vs VRAM for sparse & dense prefill staging, direct decode reads, and BCMLA
  graphed decode (including BLOCK_H=32 on H>=32 sysmem layers)
- copy_page, ext.cache_rotate (defrag), CPUPageCache store/fetch, tp_export, and free()

Dense layers of a quantized cache (CacheLayer_quant, opt-in through sysmem_dense) are covered at the end: which
layers are eligible, the same page operations, and bit-exact parity vs VRAM for prefill and for eager and graphed
decode.
"""

from types import SimpleNamespace
import pytest
import torch

from exllamav3.cache.qsa import CacheLayer_qsa, CacheLayer_qsa_quant
from exllamav3.cache.dsa import CacheLayer_dsa
from exllamav3.cache.mla import CacheLayer_MLA_fp16, CacheLayer_MLA_quant
from exllamav3.cache.quant import CacheLayer_quant
from exllamav3.constants import PAGE_SIZE
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.generator.cpu_cache import CPUPageCache
from exllamav3.modules.attention_fn.dsa_triton import dsa_attn
from exllamav3.modules.attention_fn.qsa_triton import qsa_sparse_attend_rows, qsa_sparse_attend_union

from testlib.compare import assert_rel_close


def _fake_qsa_attn(nkv = 2, hd = 256, idx_hd = 128, cr = 4):
    return SimpleNamespace(
        num_kv_heads = nkv,
        head_dim = hd,
        qsa_indexer = SimpleNamespace(head_dim = idx_hd, compress_ratio = cr),
    )


def _fake_dsa_attn(hd = 512, dr = 64, di = 128, cr = 4, indexer_mode = "full"):
    return SimpleNamespace(
        head_dim = hd,
        rope_head_dim = dr,
        index_head_dim = di,
        compress_rate = cr,
        indexer_mode = indexer_mode,
    )


def _fake_mla_attn(kv_lora = 512, qk_rope = 64, idx_dim = 128, kpool = 4, kpool_mode = "proj", indexer_mode = "full"):
    plane_dim = (idx_dim * 2 if kpool and kpool_mode == "gate" else idx_dim) if indexer_mode == "full" else None
    return SimpleNamespace(
        kv_lora_rank = kv_lora,
        qk_rope_head_dim = qk_rope,
        index_head_dim = idx_dim,
        idx_plane_dim = plane_dim,
        index_kpool = kpool,
        index_kpool_mode = kpool_mode,
        indexer_mode = indexer_mode,
    )


def _fake_dense_attn(nkv = 2, hd = 128, sliding_window = -1):
    return SimpleNamespace(num_kv_heads = nkv, head_dim = hd, sliding_window = sliding_window, layer_idx = 0)


@pytest.mark.parametrize("quant", [False, True])
def test_qsa_sysmem_layout_storage_copy_rotate_and_cpucache(device, quant):
    attn = _fake_qsa_attn()
    num_tokens = 8 * PAGE_SIZE
    if quant:
        layer = CacheLayer_qsa_quant(None, attn, 1, num_tokens, k_bits = 8, v_bits = 8, sysmem = True, hot_tokens = 0)
        vram_ref = CacheLayer_qsa_quant(None, attn, 2, num_tokens, k_bits = 8, v_bits = 8, sysmem = False)
    else:
        layer = CacheLayer_qsa(None, attn, 1, num_tokens, sysmem = True, hot_tokens = 0)
        vram_ref = CacheLayer_qsa(None, attn, 2, num_tokens, sysmem = False)

    # VRAM storage_size reports only the pooled plane
    expected_pooled_bytes = (num_tokens // PAGE_SIZE) * (PAGE_SIZE // 4) * 128 * 2
    assert layer.sysmem is True
    assert layer.storage_size() == expected_pooled_bytes
    assert layer.storage_size() < vram_ref.storage_size()
    assert layer.tp_export(None)["args"]["sysmem"] is True

    layer.alloc(device)
    assert layer.pooled.device == device
    assert layer._arena is not None and layer._arena.pinned
    assert len(layer._host_slices) == (5 if quant else 3)
    assert all(h.device.type == "cpu" and h.is_pinned() for h in layer._host_slices)
    for t in layer.get_tensors():
        assert t.device == device
        assert t.data_ptr() % 16 == 0

    # Write via update_kv_direct and verify host backing reflects the write
    k = torch.randn((1, 16, 2, 256), dtype = torch.half, device = device)
    v = torch.randn((1, 16, 2, 256), dtype = torch.half, device = device)
    bt = torch.arange(8, dtype = torch.int32, device = device).unsqueeze(0)
    cs = torch.tensor([PAGE_SIZE + 8], dtype = torch.int32, device = device)
    layer.update_kv_direct(cs, bt, k, v, 16)
    layer.pooled[1, 2:6].fill_(1.5)
    layer.raw_k[1, 8:24].fill_(2.25)
    torch.cuda.synchronize(device)

    # copy_page between pages on sysmem layer
    layer.copy_page(layer, 1, 3, 24)
    torch.cuda.synchronize(device)
    if quant:
        assert torch.equal(layer.qk[1, :24].cpu(), layer.qk[3, :24].cpu())
        assert torch.equal(layer.sv[1, :24].cpu(), layer.sv[3, :24].cpu())
    else:
        assert torch.equal(layer.k[1, :24].cpu(), layer.k[3, :24].cpu())
        assert torch.equal(layer.v[1, :24].cpu(), layer.v[3, :24].cpu())
    assert torch.equal(layer.pooled[1, :6].cpu(), layer.pooled[3, :6].cpu())
    assert torch.equal(layer.raw_k[1, :24].cpu(), layer.raw_k[3, :24].cpu())

    # ext.cache_rotate (defrag) across all tensors
    rot = torch.tensor([-1, 1, 1, 4, 4, -1], dtype = torch.int32, device = device)
    snap1 = [t[1].cpu().clone() for t in layer.get_tensors()]
    snap4 = [t[4].cpu().clone() for t in layer.get_tensors()]
    for t in layer.get_tensors():
        buf = torch.empty(t[0].shape, dtype = t.dtype, device = device)
        ext.cache_rotate(t, rot, buf)
    torch.cuda.synchronize(device)
    for t, s1, s4 in zip(layer.get_tensors(), snap1, snap4):
        assert torch.equal(t[4].cpu(), s1)
        assert torch.equal(t[1].cpu(), s4)

    # CPUPageCache store + fetch round-trip (uses get_archive_tensors)
    fake_cache = SimpleNamespace(layers = {0: layer}, model = SimpleNamespace(loaded_tp = False))
    tier = CPUPageCache([fake_cache], max_size = 32 * 1024 * 1024)
    page = SimpleNamespace(
        page_index = 4,
        phash = b"p" * 32,
        prev_hash = None,
        sequence = torch.arange(PAGE_SIZE, dtype = torch.long).unsqueeze(0),
        persistable = False,
    )
    tier.store(page, serial = 1)
    torch.cuda.synchronize(device)
    for t in layer.get_archive_tensors():
        t[4].zero_()
    tier.fetch(page.phash, page_index = 4, serial = 2)
    torch.cuda.synchronize(device)
    for t, s1 in zip(layer.get_archive_tensors(), [snap1[i] for i, x in enumerate(layer.get_tensors()) if x is not layer.raw_k]):
        assert torch.equal(t[4].cpu(), s1)
    tier.close()

    arena_map = layer._arena.map
    layer.free()
    assert layer._arena is None
    assert layer._host_slices == []
    assert layer.pooled is None and layer.raw_k is None
    assert arena_map.closed


@pytest.mark.parametrize("quant", [False, True])
def test_qsa_sysmem_prefill_and_decode_bit_exact_vs_vram(device, quant):
    torch.manual_seed(123)
    attn = _fake_qsa_attn(nkv = 2, hd = 256, idx_hd = 128, cr = 4)
    n_pages = 32
    num_tokens = n_pages * PAGE_SIZE
    nq, nkv, hd, cr = 16, 2, 256, 4
    k_sel = 64
    sm_scale = hd ** -0.5

    if quant:
        gpu_l = CacheLayer_qsa_quant(None, attn, 1, num_tokens, k_bits = 8, v_bits = 8, sysmem = False)
        sys_l = CacheLayer_qsa_quant(None, attn, 2, num_tokens, k_bits = 8, v_bits = 8, sysmem = True)
    else:
        gpu_l = CacheLayer_qsa(None, attn, 1, num_tokens, sysmem = False)
        sys_l = CacheLayer_qsa(None, attn, 2, num_tokens, sysmem = True)
    gpu_l.alloc(device)
    sys_l.alloc(device)

    # Fill scattered pages with identical KV data
    perm = torch.randperm(n_pages, dtype = torch.int32, device = device)
    bt = perm.unsqueeze(0)
    fill_len = 20 * PAGE_SIZE
    k_src = torch.randn((1, fill_len, nkv, hd), dtype = torch.half, device = device)
    v_src = torch.randn((1, fill_len, nkv, hd), dtype = torch.half, device = device)
    cs0 = torch.tensor([0], dtype = torch.int32, device = device)
    gpu_l.update_kv_direct(cs0, bt, k_src, v_src, fill_len)
    sys_l.update_kv_direct(cs0, bt, k_src, v_src, fill_len)

    # 1) Sparse prefill union with stage_unique=True vs VRAM
    pos0 = 16 * PAGE_SIZE
    seq = 128
    q_pf = torch.randn((seq, nq, hd), dtype = torch.half, device = device)
    pool_idx = torch.randint(0, pos0 // cr, (seq, k_sel), dtype = torch.int32, device = device)
    if quant:
        qk_g, sk_g, qv_g, sv_g, kb, vb = gpu_l.get_qkv()
        qk_s, sk_s, qv_s, sv_s, _, _ = sys_l.get_qkv()
        og = qsa_sparse_attend_union(q_pf, qk_g, qv_g, pool_idx, pos0, k_sel, cr, sm_scale,
                                     block_table = perm, page_size = PAGE_SIZE,
                                     qc = (sk_g, sv_g, kb, vb), n_kv_heads = nkv, stage_unique = False)
        os_ = qsa_sparse_attend_union(q_pf, qk_s, qv_s, pool_idx, pos0, k_sel, cr, sm_scale,
                                      block_table = perm, page_size = PAGE_SIZE,
                                      qc = (sk_s, sv_s, kb, vb), n_kv_heads = nkv, stage_unique = True)
    else:
        og = qsa_sparse_attend_union(q_pf, gpu_l.k.view(-1, nkv, hd), gpu_l.v.view(-1, nkv, hd),
                                     pool_idx, pos0, k_sel, cr, sm_scale,
                                     block_table = perm, page_size = PAGE_SIZE, stage_unique = False)
        os_ = qsa_sparse_attend_union(q_pf, sys_l.k.view(-1, nkv, hd), sys_l.v.view(-1, nkv, hd),
                                      pool_idx, pos0, k_sel, cr, sm_scale,
                                      block_table = perm, page_size = PAGE_SIZE, stage_unique = True)
    torch.testing.assert_close(os_, og, rtol = 0, atol = 0)

    # 2) Sparse decode rows direct on pinned_cuda_view vs VRAM
    q_dec = torch.randn((1, nq, hd), dtype = torch.half, device = device)
    tok_idx = torch.randint(0, fill_len, (1, k_sel * cr), dtype = torch.int32, device = device)
    if quant:
        dg = qsa_sparse_attend_rows(q_dec, qk_g, qv_g, tok_idx, sm_scale,
                                    block_table = bt, page_size = PAGE_SIZE,
                                    qc = (sk_g, sv_g, kb, vb), n_kv_heads = nkv)
        ds = qsa_sparse_attend_rows(q_dec, qk_s, qv_s, tok_idx, sm_scale,
                                    block_table = bt, page_size = PAGE_SIZE,
                                    qc = (sk_s, sv_s, kb, vb), n_kv_heads = nkv)
    else:
        dg = qsa_sparse_attend_rows(q_dec, gpu_l.k.view(-1, nkv, hd), gpu_l.v.view(-1, nkv, hd),
                                    tok_idx, sm_scale, block_table = bt, page_size = PAGE_SIZE)
        ds = qsa_sparse_attend_rows(q_dec, sys_l.k.view(-1, nkv, hd), sys_l.v.view(-1, nkv, hd),
                                    tok_idx, sm_scale, block_table = bt, page_size = PAGE_SIZE)
    torch.testing.assert_close(ds, dg, rtol = 0, atol = 0)

    gpu_l.free()
    sys_l.free()


@pytest.mark.parametrize("k_bits", [0, 8])
def test_dsa_sysmem_csa_vs_hca_and_prefill_decode_bit_exact(device, k_bits):
    torch.manual_seed(456)
    num_tokens = 16 * PAGE_SIZE

    # HCA (compress_rate=128) stays in VRAM even when sysmem=True
    hca = CacheLayer_dsa(None, _fake_dsa_attn(cr = 128, di = 0, indexer_mode = None), 1, num_tokens, k_bits = k_bits, sysmem = True)
    assert hca.sysmem is False

    # CSA (compress_rate=4) offloads pool_c/pool_q/pool_s/pool_r to pinned RAM, keeps pool_idx in VRAM
    csa_attn = _fake_dsa_attn(cr = 4, di = 128, indexer_mode = "full")
    gpu_l = CacheLayer_dsa(None, csa_attn, 1, num_tokens, k_bits = k_bits, sysmem = False)
    sys_l = CacheLayer_dsa(None, csa_attn, 2, num_tokens, k_bits = k_bits, sysmem = True)
    assert sys_l.sysmem is True
    assert sys_l.storage_size() == sys_l.capacity * sys_l.D_i * 2
    assert sys_l.storage_size() < gpu_l.storage_size()
    assert sys_l.tp_export(None)["args"]["sysmem"] is True

    gpu_l.alloc(device)
    sys_l.alloc(device)
    assert sys_l.pool_idx.device == device
    assert sys_l._arena is not None and sys_l._arena.pinned
    assert len(sys_l._host_slices) == (3 if k_bits else 2)
    assert all(h.device.type == "cpu" and h.is_pinned() for h in sys_l._host_slices)

    # Populate both layers with identical data
    if k_bits:
        gpu_l.pool_q.random_(-2**31, 2**31 - 1)
        gpu_l.pool_s.uniform_(0.005, 0.02)
        sys_l.pool_q.copy_(gpu_l.pool_q)
        sys_l.pool_s.copy_(gpu_l.pool_s)
    else:
        gpu_l.pool_c.normal_(0, 0.25)
        sys_l.pool_c.copy_(gpu_l.pool_c)
    gpu_l.pool_r.normal_(0, 0.25)
    sys_l.pool_r.copy_(gpu_l.pool_r)
    torch.cuda.synchronize(device)

    perm = torch.randperm(gpu_l.num_pages, dtype = torch.int32, device = device).unsqueeze(0)
    H, D = 16, 512
    pool_len = 12 * gpu_l.epp

    # 1) Sparse prefill (R=64, topk=128) with stage_host=True vs VRAM
    R = 64
    q = torch.randn((R, H, D), dtype = torch.half, device = device)
    indices = torch.randint(0, pool_len, (R, 128), dtype = torch.int32, device = device)
    indices[:, -4:] = -1
    og = dsa_attn(q, gpu_l.pool_c_view(), gpu_l.pool_r, perm, indices = indices, k_len = 128,
                  pool_len = pool_len, page_size = gpu_l.epp, qc = gpu_l.qc(), stage_host = False)
    os_ = dsa_attn(q, sys_l.pool_c_view(), sys_l.pool_r, perm, indices = indices, k_len = 128,
                   pool_len = pool_len, page_size = sys_l.epp, qc = sys_l.qc(), stage_host = True)
    torch.testing.assert_close(os_, og, rtol = 0, atol = 0)

    # 2) Dense prefill (indices=None, pool_len=200) with stage_host=True vs VRAM
    og_d = dsa_attn(q, gpu_l.pool_c_view(), gpu_l.pool_r, perm, indices = None, pool_len = 200,
                    q_pos0 = 200 * 4, compress_rate = 4, page_size = gpu_l.epp, qc = gpu_l.qc(), stage_host = False)
    os_d = dsa_attn(q, sys_l.pool_c_view(), sys_l.pool_r, perm, indices = None, pool_len = 200,
                    q_pos0 = 200 * 4, compress_rate = 4, page_size = sys_l.epp, qc = sys_l.qc(), stage_host = True)
    torch.testing.assert_close(os_d, og_d, rtol = 0, atol = 0)

    # 3) Sparse decode (R=1, direct pinned_cuda_view) vs VRAM
    q1 = torch.randn((1, H, D), dtype = torch.half, device = device)
    idx1 = indices[:1]
    dg = dsa_attn(q1, gpu_l.pool_c_view(), gpu_l.pool_r, perm, indices = idx1, k_len = 128,
                  pool_len = pool_len, page_size = gpu_l.epp, qc = gpu_l.qc(), stage_host = False)
    ds = dsa_attn(q1, sys_l.pool_c_view(), sys_l.pool_r, perm, indices = idx1, k_len = 128,
                  pool_len = pool_len, page_size = sys_l.epp, qc = sys_l.qc(), stage_host = True)
    torch.testing.assert_close(ds, dg, rtol = 0, atol = 0)

    # 4) Defrag rotate + copy_page on sys_l
    sys_l.copy_page(sys_l, 0, 1, PAGE_SIZE)
    rot = torch.tensor([-1, 0, 0, 2, 2, -1], dtype = torch.int32, device = device)
    snap0 = [t[0].cpu().clone() for t in sys_l.get_tensors()]
    for t in sys_l.get_tensors():
        buf = torch.empty(t[0].shape, dtype = t.dtype, device = device)
        ext.cache_rotate(t, rot, buf)
    torch.cuda.synchronize(device)
    for t, s0 in zip(sys_l.get_tensors(), snap0):
        assert torch.equal(t[2].cpu(), s0)

    arena_map = sys_l._arena.map
    gpu_l.free()
    sys_l.free()
    assert sys_l._arena is None
    assert sys_l._host_slices == []
    assert arena_map.closed


@pytest.mark.parametrize("kind", ["qsa_fp16", "qsa_q8", "dsa_fp16", "dsa_q8", "mla_fp16", "mla_q8", "dense_q4"])
def test_sysmem_refuses_alloc_when_host_memory_insufficient(monkeypatch, device, kind):
    import exllamav3.util.memory as mem_mod

    if kind == "qsa_fp16":
        layer = CacheLayer_qsa(None, _fake_qsa_attn(), 1, 8 * PAGE_SIZE, sysmem = True)
    elif kind == "qsa_q8":
        layer = CacheLayer_qsa_quant(None, _fake_qsa_attn(), 1, 8 * PAGE_SIZE, k_bits = 8, v_bits = 8, sysmem = True)
    elif kind == "dsa_fp16":
        layer = CacheLayer_dsa(None, _fake_dsa_attn(), 1, 8 * PAGE_SIZE, k_bits = 0, sysmem = True)
    elif kind == "dsa_q8":
        layer = CacheLayer_dsa(None, _fake_dsa_attn(), 1, 8 * PAGE_SIZE, k_bits = 8, sysmem = True)
    elif kind == "mla_fp16":
        layer = CacheLayer_MLA_fp16(None, _fake_mla_attn(), 1, 8 * PAGE_SIZE, sysmem = True)
    elif kind == "dense_q4":
        layer = CacheLayer_quant(None, _fake_dense_attn(), 1, 8 * PAGE_SIZE, k_bits = 4, v_bits = 4, sysmem = True)
    else:
        layer = CacheLayer_MLA_quant(None, _fake_mla_attn(), 1, 8 * PAGE_SIZE, k_bits = 8, sysmem = True)

    # Simulate low MemAvailable below EXL3_HOST_MEM_RESERVE_MB: must refuse before mapping/pinning
    monkeypatch.setenv("EXL3_HOST_MEM_RESERVE_MB", "2048")
    monkeypatch.setattr(mem_mod, "host_memory_available", lambda: 1024 << 20)
    with pytest.raises(RuntimeError, match = "host memory"):
        layer.alloc(device)
    assert layer._arena is None
    assert layer._host_slices == []
    assert getattr(layer, "pooled", None) is None
    assert getattr(layer, "pool_idx", None) is None
    assert getattr(layer, "k_pool", None) is None


def test_sysmem_alloc_rolls_back_arena_on_vram_oom(monkeypatch, device):
    layer = CacheLayer_qsa(None, _fake_qsa_attn(), 1, 4 * PAGE_SIZE, sysmem = True)
    real_zeros = torch.zeros
    created_maps = []

    from exllamav3.util.pinned_arena import PinnedArena
    real_init = PinnedArena.__init__

    def spy_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        created_maps.append(self.map)

    monkeypatch.setattr(PinnedArena, "__init__", spy_init)

    def fail_on_vram(shape, *args, **kwargs):
        if kwargs.get("device") == device:
            raise torch.cuda.OutOfMemoryError("simulated VRAM OOM on pooled plane")
        return real_zeros(shape, *args, **kwargs)

    monkeypatch.setattr(torch, "zeros", fail_on_vram)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        layer.alloc(device)
    assert len(created_maps) == 1
    assert created_maps[0].closed
    assert layer._arena is None
    assert layer._host_slices == []
    assert layer.k is None and layer.v is None and layer.raw_k is None and layer.pooled is None


def test_cache_sysmem_kwarg_and_env_routing(monkeypatch, device):
    from exllamav3.cache import Cache, CacheLayer_fp16, CacheLayer_quant

    class FakeDenseAttn:
        num_kv_heads = 2
        head_dim = 128
        def __init__(self, idx):
            self.layer_idx = idx
            self.cache_layers = []

    class FakeQSAAttn:
        num_kv_heads = 2
        head_dim = 256
        qsa_indexer = SimpleNamespace(head_dim = 128, compress_ratio = 4)
        def __init__(self, idx):
            self.layer_idx = idx
            self.cache_layers = []

        def cache_layer_type(self, default, kwargs):
            if issubclass(default, CacheLayer_quant):
                return CacheLayer_qsa_quant, kwargs
            return CacheLayer_qsa, kwargs

    class FakeDSAAttn:
        head_dim = 512
        rope_head_dim = 64
        def __init__(self, idx, cr = 4):
            self.layer_idx = idx
            self.compress_rate = cr
            self.index_head_dim = 128 if cr <= 16 else 0
            self.indexer_mode = "full" if cr <= 16 else None
            self.cache_layers = []

        def cache_layer_type(self, default, kwargs):
            if issubclass(default, CacheLayer_quant):
                return CacheLayer_dsa, {"k_bits": kwargs["k_bits"], "v_bits": kwargs.get("v_bits")}
            return CacheLayer_dsa, {}

    class FakeModel:
        config = None
        recurrent_state_cls = None

        def __init__(self):
            self.cache_weakrefs = {}
            # 0: dense, 1: QSA, 2: HCA (cr=128, ineligible), 3: CSA (cr=4), 4: QSA, 5: CSA (cr=4)
            self._layers = [
                FakeDenseAttn(0),
                FakeQSAAttn(1),
                FakeDSAAttn(2, cr = 128),
                FakeDSAAttn(3, cr = 4),
                FakeQSAAttn(4),
                FakeDSAAttn(5, cr = 4),
            ]

        def get_cache_layers(self):
            return self._layers

        def get_recurrent_layers(self):
            return []

        def get_layer_instances(self, idx):
            return [(idx, 0)]

    monkeypatch.delenv("EXL3_SPARSE_KV_SYSMEM", raising = False)
    monkeypatch.delenv("EXL3_SPARSE_KV_SYSMEM_LAYERS", raising = False)

    # Explicit sysmem=True: all 4 eligible sparse layers (1, 3, 4, 5) offloaded; dense (0) & HCA (2) stay in VRAM
    m = FakeModel()
    c = Cache(m, max_num_tokens = 4 * PAGE_SIZE, layer_type = CacheLayer_quant, k_bits = 8, v_bits = 8, sysmem = True)
    assert c.sysmem is True and c.sysmem_num_layers == 4
    assert [c.layers[i, 0].sysmem for i in range(6)] == [False, True, False, True, True, True]

    # String device argument ("cuda:0") works in alloc()
    dev_str = f"cuda:{device.index if device.index is not None else 0}"
    c.layers[1, 0].alloc(dev_str)
    c.layers[3, 0].alloc(dev_str)
    assert c.layers[1, 0].pooled.device == device
    assert c.layers[3, 0].pool_idx.device == device
    c.layers[1, 0].free()
    c.layers[3, 0].free()

    # Partial offload via sysmem_num_layers=2: skips dense (0) and HCA (2), offloads first 2 eligible (1, 3)
    c_part = Cache(m, max_num_tokens = 4 * PAGE_SIZE, layer_type = CacheLayer_fp16, sysmem_num_layers = 2)
    assert c_part.sysmem is True and c_part.sysmem_num_layers == 2
    assert [c_part.layers[i, 0].sysmem for i in (1, 2, 3, 4, 5)] == [True, False, True, False, False]

    # sysmem_num_layers=0 disables; -1 or > eligible offloads all 4
    c_zero = Cache(m, max_num_tokens = 4 * PAGE_SIZE, layer_type = CacheLayer_fp16, sysmem_num_layers = 0)
    assert c_zero.sysmem is False and c_zero.sysmem_num_layers == 0
    c_all = Cache(m, max_num_tokens = 4 * PAGE_SIZE, layer_type = CacheLayer_fp16, sysmem_num_layers = -1)
    assert c_all.sysmem is True and c_all.sysmem_num_layers == 4
    c_over = Cache(m, max_num_tokens = 4 * PAGE_SIZE, layer_type = CacheLayer_fp16, sysmem_num_layers = 99)
    assert c_over.sysmem is True and c_over.sysmem_num_layers == 4

    # Env vars: EXL3_SPARSE_KV_SYSMEM=1 -> all; EXL3_SPARSE_KV_SYSMEM_LAYERS=3 -> first 3 eligible
    monkeypatch.setenv("EXL3_SPARSE_KV_SYSMEM", "1")
    c_env = Cache(m, max_num_tokens = 4 * PAGE_SIZE, layer_type = CacheLayer_fp16)
    assert c_env.sysmem is True and c_env.sysmem_num_layers == 4

    monkeypatch.setenv("EXL3_SPARSE_KV_SYSMEM_LAYERS", "3")
    c_env_n = Cache(m, max_num_tokens = 4 * PAGE_SIZE, layer_type = CacheLayer_fp16)
    assert c_env_n.sysmem is True and c_env_n.sysmem_num_layers == 3
    assert [c_env_n.layers[i, 0].sysmem for i in (1, 2, 3, 4, 5)] == [True, False, True, True, False]

    # Explicit sysmem=False overrides both env vars
    c_off = Cache(m, max_num_tokens = 4 * PAGE_SIZE, layer_type = CacheLayer_fp16, sysmem = False)
    assert c_off.sysmem is False and c_off.sysmem_num_layers == 0
    assert [c_off.layers[i, 0].sysmem for i in (1, 2, 3, 4, 5)] == [False, False, False, False, False]


@pytest.mark.multi_gpu(2)
def test_sysmem_pinned_cuda_view_second_device(devices):
    d0, d1 = devices[0], devices[1]
    torch.cuda.set_device(d0)

    # 1) A portable mapped arena pinned while cuda:0 is current can be viewed on cuda:1
    from exllamav3.util.pinned_arena import PinnedArena
    arena = PinnedArena(4096, "test multi-gpu view", mapped = True, required = True)
    try:
        h = arena.tensor[:256].view(torch.float32)
        h.copy_(torch.arange(64, dtype = torch.float32))
        v1 = ext.pinned_cuda_view(h, d1.index)
        assert v1.device == d1
        with torch.cuda.device(d1):
            out = (v1 * 2.0).cpu()
        torch.testing.assert_close(out, torch.arange(64, dtype = torch.float32) * 2.0)
        v1 = None
    finally:
        arena.close()

    # 2) Allocating offloaded QSA and DSA layers directly on cuda:1 while cuda:0 is current
    qsa = CacheLayer_qsa(None, _fake_qsa_attn(), 1, 8 * PAGE_SIZE, sysmem = True, hot_tokens = 1024)
    dsa = CacheLayer_dsa(None, _fake_dsa_attn(), 2, 8 * PAGE_SIZE, k_bits = 8, sysmem = True)
    try:
        qsa.alloc(d1)
        dsa.alloc(d1)
        assert qsa.k.device == d1 and qsa.v.device == d1 and qsa.raw_k.device == d1 and qsa.pooled.device == d1
        assert qsa.hot is not None and qsa.hot.hot[0].device == d1
        assert dsa.pool_q.device == d1 and dsa.pool_s.device == d1 and dsa.pool_r.device == d1 and dsa.pool_idx.device == d1
        with torch.cuda.device(d1):
            k = torch.randn((1, 8, 2, 256), dtype = torch.half, device = d1)
            v = torch.randn((1, 8, 2, 256), dtype = torch.half, device = d1)
            bt = torch.arange(8, dtype = torch.int32, device = d1).unsqueeze(0)
            cs = torch.tensor([0], dtype = torch.int32, device = d1)
            qsa.update_kv_direct(cs, bt, k, v, 8)
            torch.cuda.synchronize(d1)
            torch.testing.assert_close(qsa.k[0, :8].cpu(), k[0].cpu())
            torch.testing.assert_close(qsa.v[0, :8].cpu(), v[0].cpu())
    finally:
        qsa.free()
        dsa.free()


@pytest.mark.parametrize("quant", [False, True])
def test_qsa_hot_cache_claim_fill_map_and_invalidation(device, quant):
    from exllamav3.cache.qsa import QSAHotCache
    from exllamav3.modules.attention_fn.qsa_hot import hot_step

    torch.manual_seed(77)
    attn = _fake_qsa_attn(nkv = 2, hd = 256, idx_hd = 128, cr = 4)
    n_pages = 8
    num_tokens = n_pages * PAGE_SIZE
    hot_tokens = 256  # 64 slots
    if quant:
        layer = CacheLayer_qsa_quant(None, attn, 1, num_tokens, k_bits = 8, v_bits = 8, sysmem = True, hot_tokens = hot_tokens)
    else:
        layer = CacheLayer_qsa(None, attn, 1, num_tokens, sysmem = True, hot_tokens = hot_tokens)

    expected_vram = (
        (num_tokens // PAGE_SIZE) * (PAGE_SIZE // 4) * 128 * 2 +
        QSAHotCache.vram_bytes(layer._kv_sysmem_specs(), n_pages, hot_tokens // 4, 4)
    )
    assert layer.storage_size() == expected_vram

    layer.alloc(device)
    try:
        hot = layer.hot
        assert hot is not None and hot.num_slots == 64

        # Fill host pages 0..3 with distinct values
        bt = torch.tensor([[2, 0, 3, 1], [5, 4, 6, 7]], dtype = torch.int32, device = device)
        for p in range(n_pages):
            if quant:
                layer.qk[p].random_(-2**31, 2**31 - 1)
                layer.qv[p].random_(-2**31, 2**31 - 1)
                layer.sk[p].uniform_(0.01, 0.1)
                layer.sv[p].uniform_(0.01, 0.1)
            else:
                layer.k[p].normal_()
                layer.v[p].normal_()

        vbt = torch.full((2, hot.slot_of.numel()), -1, dtype = torch.int32, device = device)
        cs = torch.tensor([300, 310], dtype = torch.int32, device = device)
        # Sparse step with q_len=2, overlapping selections across rows, plus -1 padding
        pool_idx = torch.tensor([
            [0, 5, 10, 64, 70, -1, -1, -1],
            [0, 5, 11, 64, 70, -1, -1, -1],
            [1, 6, 12, 65, 71, -1, -1, -1],
            [1, 6, 12, 65, 72, -1, -1, -1],
        ], dtype = torch.int32, device = device)

        hot_step(hot, bt, cs, q_len = 2, vbt = vbt, pool_idx = pool_idx)
        torch.cuda.synchronize(device)
        assert int(hot.state[5].item()) == 0  # zero fill failures

        # Every selected logical block and write-range block in vbt must match its host rows bit-for-bit
        bpp = hot.blocks_per_page
        for b in range(2):
            js = set(int(x) for x in pool_idx[b * 2:(b + 1) * 2].reshape(-1).tolist() if x >= 0)
            s0 = int(cs[b].item())
            js.update(range(s0 // 4, (s0 + 1) // 4 + 1))
            for j in js:
                slot = int(vbt[b, j].item())
                assert 0 <= slot < hot.num_slots
                phys_page = int(bt[b, j // bpp].item())
                off = (j % bpp) * 4
                for hp, vp in zip(hot.host, hot.hot):
                    assert torch.equal(vp[slot], hp[phys_page, off:off + 4])

        # Second identical step at next token must hit all unchanged blocks (misses only for fresh write range)
        misses_before = int(hot.state[3].item())
        cs2 = cs + 2
        hot_step(hot, bt, cs2, q_len = 1, vbt = vbt, pool_idx = pool_idx[::2].contiguous())
        torch.cuda.synchronize(device)
        misses_step2 = int(hot.state[3].item()) - misses_before
        assert misses_step2 == 2  # only the 2 fresh tail blocks (one per job)

        # Mutate host block via update_kv_direct -> must invalidate and refetch fresh contents on next step
        k_new = torch.full((1, 4, 2, 256), 3.25, dtype = torch.half, device = device)
        v_new = torch.full((1, 4, 2, 256), -1.75, dtype = torch.half, device = device)
        layer.update_kv_direct(torch.tensor([20], dtype = torch.int32, device = device), bt[:1], k_new, v_new, 4)
        # Logical block 5 on job 0 is now invalidated
        phys_p0 = int(bt[0, 0].item())
        assert int(hot.slot_of[phys_p0, 5].item()) == -1
        hot_step(hot, bt, cs2, q_len = 1, vbt = vbt, pool_idx = pool_idx[::2].contiguous())
        torch.cuda.synchronize(device)
        slot5 = int(vbt[0, 5].item())
        for hp, vp in zip(hot.host, hot.hot):
            assert torch.equal(vp[slot5], hp[phys_p0, 20:24])

        # pages_rewritten drops residency
        layer.pages_rewritten(phys_p0)
        assert bool((hot.slot_of[phys_p0] == -1).all())
        layer.pages_rewritten()
        assert bool((hot.slot_of == -1).all())
    finally:
        layer.free()
        assert layer.hot is None


@pytest.mark.parametrize("quant", [False, True])
@pytest.mark.parametrize("kpool", [4, 0])
def test_mla_sysmem_layout_storage_copy_rotate_and_cpucache(device, quant, kpool):
    num_tokens = 8 * PAGE_SIZE
    attn = _fake_mla_attn(kpool = kpool)
    if quant:
        layer = CacheLayer_MLA_quant(None, attn, 1, num_tokens, k_bits = 8, sysmem = True)
        vram_ref = CacheLayer_MLA_quant(None, attn, 2, num_tokens, k_bits = 8, sysmem = False)
    else:
        layer = CacheLayer_MLA_fp16(None, attn, 1, num_tokens, sysmem = True)
        vram_ref = CacheLayer_MLA_fp16(None, attn, 2, num_tokens, sysmem = False)

    # VRAM storage_size reports k_pool only when kpool>0, or k_idx when kpool==0
    if kpool > 0:
        expected_vram_bytes = (num_tokens // PAGE_SIZE) * (PAGE_SIZE // kpool) * 128 * 2
    else:
        expected_vram_bytes = num_tokens * 128 * 2
    assert layer.sysmem is True
    assert layer.storage_size() == expected_vram_bytes
    assert layer.storage_size() < vram_ref.storage_size()
    assert layer.tp_export(None)["args"]["sysmem"] is True
    assert layer.copy_align() == (kpool or 1)

    layer.alloc(device)
    assert layer._arena is not None and layer._arena.pinned
    expected_host = (4 if quant else 3) if kpool > 0 else (3 if quant else 2)
    assert len(layer._host_slices) == expected_host
    assert all(h.device.type == "cpu" and h.is_pinned() for h in layer._host_slices)
    if kpool > 0:
        assert layer.k_pool.device == device
    else:
        assert layer.k_pool is None and layer.k_idx.device == device
    for t in layer.get_tensors():
        assert t.device == device
        assert t.data_ptr() % 16 == 0

    arch = layer.get_archive_tensors()
    if kpool > 0:
        assert all(t is not layer.k_idx for t in arch)
        assert any(t is layer.k_pool for t in arch)
    else:
        assert any(t is layer.k_idx for t in arch)

    # Write via update_kv_direct / update_idx_direct / update_pool_direct and verify host backing
    ckv = torch.randn((1, 16, 512), dtype = torch.half, device = device)
    kpe = torch.randn((1, 16, 1, 64), dtype = torch.half, device = device)
    kidx = torch.randn((1, 16, 128), dtype = torch.half, device = device)
    bt = torch.arange(8, dtype = torch.int32, device = device).unsqueeze(0)
    cs = torch.tensor([PAGE_SIZE + 8], dtype = torch.int32, device = device)
    layer.update_kv_direct(cs, bt, ckv, kpe, 16)
    layer.update_idx_direct(cs, bt, kidx, 16)
    if kpool > 0:
        kpool_t = torch.randn((1, 4, 128), dtype = torch.half, device = device)
        ps = torch.tensor([(PAGE_SIZE + 8) // kpool], dtype = torch.int32, device = device)
        layer.update_pool_direct(ps, bt, kpool_t)
    torch.cuda.synchronize(device)

    # copy_page between pages on sysmem layer
    layer.copy_page(layer, 1, 3, 24)
    torch.cuda.synchronize(device)
    if quant:
        assert torch.equal(layer.qk[1, :24].cpu(), layer.qk[3, :24].cpu())
        assert torch.equal(layer.sk[1, :24].cpu(), layer.sk[3, :24].cpu())
    else:
        assert torch.equal(layer.k[1, :24].cpu(), layer.k[3, :24].cpu())
    assert torch.equal(layer.v[1, :24].cpu(), layer.v[3, :24].cpu())
    assert torch.equal(layer.k_idx[1, :24].cpu(), layer.k_idx[3, :24].cpu())
    if kpool > 0:
        assert torch.equal(layer.k_pool[1, :6].cpu(), layer.k_pool[3, :6].cpu())

    # ext.cache_rotate (defrag) across all tensors
    rot = torch.tensor([-1, 1, 1, 4, 4, -1], dtype = torch.int32, device = device)
    snap1 = [t[1].cpu().clone() for t in layer.get_tensors()]
    snap4 = [t[4].cpu().clone() for t in layer.get_tensors()]
    for t in layer.get_tensors():
        buf = torch.empty(t[0].shape, dtype = t.dtype, device = device)
        ext.cache_rotate(t, rot, buf)
    torch.cuda.synchronize(device)
    for t, s1, s4 in zip(layer.get_tensors(), snap1, snap4):
        assert torch.equal(t[4].cpu(), s1)
        assert torch.equal(t[1].cpu(), s4)

    # CPUPageCache store + fetch round-trip (uses get_archive_tensors)
    fake_cache = SimpleNamespace(layers = {0: layer}, model = SimpleNamespace(loaded_tp = False))
    tier = CPUPageCache([fake_cache], max_size = 32 * 1024 * 1024)
    page = SimpleNamespace(
        page_index = 4,
        phash = b"m" * 32,
        prev_hash = None,
        sequence = torch.arange(PAGE_SIZE, dtype = torch.long).unsqueeze(0),
        persistable = False,
    )
    tier.store(page, serial = 1)
    torch.cuda.synchronize(device)
    arch = layer.get_archive_tensors()
    want_arch = [s1 for t, s1 in zip(layer.get_tensors(), snap1) if kpool == 0 or t is not layer.k_idx]
    for t in arch:
        t[4].zero_()
    tier.fetch(page.phash, page_index = 4, serial = 2)
    torch.cuda.synchronize(device)
    for t, s1 in zip(arch, want_arch):
        assert torch.equal(t[4].cpu(), s1)
    tier.close()

    arena_map = layer._arena.map
    layer.free()
    assert layer._arena is None
    assert layer._host_slices == []
    assert all(getattr(layer, a, None) is None for a in ("k", "v", "qk", "sk", "k_idx", "k_pool"))
    assert arena_map.closed


def test_mla_sysmem_nope_layout(device):
    attn = _fake_mla_attn(qk_rope = 0, kpool = 0, kpool_mode = "gate")
    layer = CacheLayer_MLA_fp16(None, attn, 1, 4 * PAGE_SIZE, sysmem = True)
    layer.alloc(device)
    assert layer.v.shape == (4, PAGE_SIZE, 1, 0)
    assert layer.v.device == device
    assert len(layer._host_slices) == 1
    assert layer.k.data_ptr() % 16 == 0
    arena_map = layer._arena.map
    layer.free()
    assert layer._arena is None and layer._host_slices == []
    assert arena_map.closed


def test_mla_sysmem_alloc_rolls_back_arena_on_vram_oom(monkeypatch, device):
    layer = CacheLayer_MLA_fp16(None, _fake_mla_attn(kpool = 4), 1, 4 * PAGE_SIZE, sysmem = True)
    real_zeros = torch.zeros
    created_maps = []

    from exllamav3.util.pinned_arena import PinnedArena
    real_init = PinnedArena.__init__

    def spy_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        created_maps.append(self.map)

    monkeypatch.setattr(PinnedArena, "__init__", spy_init)

    def fail_on_vram(shape, *args, **kwargs):
        if kwargs.get("device") == device:
            raise torch.cuda.OutOfMemoryError("simulated VRAM OOM on k_pool")
        return real_zeros(shape, *args, **kwargs)

    monkeypatch.setattr(torch, "zeros", fail_on_vram)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        layer.alloc(device)
    assert len(created_maps) == 1
    assert created_maps[0].closed
    assert layer._arena is None
    assert layer._host_slices == []
    assert layer.k is None and layer.v is None and layer.k_idx is None and layer.k_pool is None


def test_cache_mla_sysmem_routing(monkeypatch, device):
    from exllamav3.cache import Cache, CacheLayer_fp16, CacheLayer_quant, MLARingState, MLARingLayerState

    class FakeMLAAttn:
        num_kv_heads = 1
        head_dim = 512
        kv_lora_rank = 512
        qk_rope_head_dim = 64
        index_head_dim = 128
        index_kpool = 4
        index_kpool_mode = "proj"
        def __init__(self, idx, indexer_mode = None, window_ring = False):
            self.layer_idx = idx
            self.indexer_mode = indexer_mode
            self.idx_plane_dim = self.index_head_dim if indexer_mode == "full" else None
            self.window = 512 if window_ring else 0
            self.window_ring = window_ring
            self.cache_layers = []
            self.recurrent_layers = []

        def cache_layer_type(self, default, kwargs):
            if issubclass(default, CacheLayer_quant):
                return CacheLayer_MLA_quant, kwargs
            return CacheLayer_MLA_fp16, {}

        def make_layer_state(self, layer_type, kwargs, max_batch_size, max_history, cache_id):
            lt, kw = self.cache_layer_type(layer_type, kwargs)
            return MLARingLayerState(self, max_batch_size, max_history, cache_id, lt, kw)

    class FakeMLAModel:
        config = None
        recurrent_state_cls = MLARingState

        def __init__(self):
            self.cache_weakrefs = {}
            self._dense = FakeMLAAttn(0, indexer_mode = None)
            self._sparse_full = FakeMLAAttn(1, indexer_mode = "full")
            self._ring = FakeMLAAttn(2, indexer_mode = None, window_ring = True)
            self._sparse_ext = FakeMLAAttn(3, indexer_mode = "external")

        def get_cache_layers(self):
            return [self._dense, self._sparse_full, self._sparse_ext]

        def get_recurrent_layers(self):
            return [self._ring]

        def get_layer_instances(self, idx):
            return [(idx, 0)]

    monkeypatch.delenv("EXL3_SPARSE_KV_SYSMEM", raising = False)
    monkeypatch.delenv("EXL3_SPARSE_KV_SYSMEM_LAYERS", raising = False)

    m = FakeMLAModel()
    c = Cache(m, max_num_tokens = 4 * PAGE_SIZE, layer_type = CacheLayer_fp16, sysmem = True)
    assert c.sysmem is True and c.sysmem_num_layers == 2
    assert c.layers[0, 0].sysmem is False
    assert c.layers[1, 0].sysmem is True
    assert c.layers[3, 0].sysmem is True
    assert all(not rl.layer.sysmem for rl in m._ring.recurrent_layers)

    c_part = Cache(m, max_num_tokens = 4 * PAGE_SIZE, layer_type = CacheLayer_quant, k_bits = 8, sysmem_num_layers = 1)
    assert c_part.layers[0, 0].sysmem is False
    assert c_part.layers[1, 0].sysmem is True
    assert c_part.layers[3, 0].sysmem is False


@pytest.mark.parametrize("quant", [False, True])
def test_mla_sysmem_prefill_and_decode_bit_exact_vs_vram(tmp_path, device, quant, monkeypatch):
    import exllamav3.modules.mla_attn as mla_mod
    from exllamav3.util.rope import RopeStyle
    from testlib.mla import KEY, load_mla, cached_params

    torch.manual_seed(77)
    H, hidden, kv_lora, nope, rope_dim, v_head, q_lora = 8, 512, 512, 128, 64, 128, 256
    idx_heads, idx_dim, topk, kpool = 4, 128, 64, 4
    g = torch.Generator(device = "cpu").manual_seed(77)

    def rnd(*shape, scale = 0.085):
        return (torch.randn(*shape, generator = g) * scale).half()

    t = {
        f"{KEY}.q_a_proj.weight": rnd(q_lora, hidden),
        f"{KEY}.q_a_layernorm.weight": (torch.randn(q_lora, generator = g) * 0.1 + 1).half(),
        f"{KEY}.q_b_proj.weight": rnd(H * (nope + rope_dim), q_lora),
        f"{KEY}.kv_a_proj_with_mqa.weight": rnd(kv_lora + rope_dim, hidden),
        f"{KEY}.kv_a_layernorm.weight": (torch.randn(kv_lora, generator = g) * 0.1 + 1).half(),
        f"{KEY}.kv_b_proj.weight": rnd(H * (nope + v_head), kv_lora),
        f"{KEY}.o_proj.weight": rnd(hidden, H * v_head),
        f"{KEY}.indexer.wq_b.weight": rnd(idx_heads * idx_dim, q_lora, scale = 0.25),
        f"{KEY}.indexer.wk.weight": rnd(idx_dim, hidden, scale = 0.25),
        f"{KEY}.indexer.k_norm.weight": (torch.randn(idx_dim, generator = g) * 0.1 + 1).half(),
        f"{KEY}.indexer.k_norm.bias": (torch.randn(idx_dim, generator = g) * 0.05).half(),
        f"{KEY}.indexer.weights_proj.weight": rnd(idx_heads, hidden, scale = 0.25),
        f"{KEY}.indexer.index_kpool_compress_ape": (torch.randn(kpool, idx_dim, generator = g) * 0.1).half(),
        f"{KEY}.indexer.index_kpool_compress_gate": rnd(idx_dim, hidden),
    }
    module = load_mla(
        t, tmp_path, device, H = H, hidden = hidden, kv_lora = kv_lora, nope = nope,
        rope_dim = rope_dim, v_head = v_head, q_lora = q_lora, rope_style = RopeStyle.GPTJ,
        indexer_mode = "full", index_n_heads = idx_heads, index_head_dim = idx_dim,
        index_topk = topk, index_kpool = kpool, index_kpool_mode = "gate",
    )

    n_pages = 4
    num_tokens = n_pages * PAGE_SIZE
    cls = CacheLayer_MLA_quant if quant else CacheLayer_MLA_fp16
    kw = dict(k_bits = 8) if quant else {}
    gpu_l = cls(None, module, 1, num_tokens, sysmem = False, **kw)
    sys_l = cls(None, module, 2, num_tokens, sysmem = True, **kw)
    gpu_l.alloc(device)
    sys_l.alloc(device)

    perm = torch.randperm(n_pages, dtype = torch.int32, device = device).unsqueeze(0)
    monkeypatch.setattr(mla_mod, "_prefill_mode", "absorbed")

    # 1) Dense absorbed prefill (seq=48 <= index_topk=64): hits stage_host active-page staging
    # 2) Sparse prefill (seq=206, crossing total 254 -> page boundary)
    # 3) Sparse decode steps (seq=1 across page 0 -> page 1)
    chunks = [48, PAGE_SIZE - 48 - 2, 1, 1, 1, 1]
    total = sum(chunks)
    x = (torch.randn((1, total, hidden), device = device) * 0.5).half()
    seqlens = torch.zeros((1,), dtype = torch.int32, device = device)
    pos = 0
    for c_len in chunks:
        xc = x[:, pos : pos + c_len].contiguous()
        og = module.forward(xc, cached_params(gpu_l, perm, seqlens))
        os_ = module.forward(xc, cached_params(sys_l, perm, seqlens))
        torch.testing.assert_close(os_, og, rtol = 0, atol = 0)
        seqlens = seqlens + c_len
        pos += c_len

    gpu_l.free()
    sys_l.free()


def _build_exl3_mla(directory, device, H = 32, hidden = 512, kv_lora = 512, nope = 128,
                    rope_dim = 64, v_head = 128, q_lora = 256, seed = 91, out_gate = False, **load_kw):
    from exllamav3.util.rope import RopeStyle
    from testlib.exl3 import checkpoint_tensors, generator
    from testlib.mla import KEY, load_mla

    g = generator(seed)
    t = {}
    specs = [
        ("q_a_proj", hidden, q_lora),
        ("q_b_proj", q_lora, H * (nope + rope_dim)),
        ("kv_a_proj_with_mqa", hidden, kv_lora + rope_dim),
        ("o_proj", H * v_head, hidden),
    ]
    if out_gate:
        specs.append(("out_gate", hidden, H * v_head))
    for name, k, n in specs:
        n_pad = (n + 127) // 128 * 128
        t.update(checkpoint_tensors(f"{KEY}.{name}", k, n_pad, 4, g, codebook = "mul1"))
    t[f"{KEY}.q_a_layernorm.weight"] = (torch.randn(q_lora, generator = g) * 0.1 + 1).half()
    t[f"{KEY}.kv_a_layernorm.weight"] = (torch.randn(kv_lora, generator = g) * 0.1 + 1).half()
    t[f"{KEY}.kv_b_proj.weight"] = (torch.randn(H * (nope + v_head), kv_lora, generator = g) * 0.085).half()
    if "key_sinks" in load_kw:
        t[f"{KEY}.{load_kw['key_sinks']}"] = torch.randn(H, generator = g)
    return load_mla(
        t, directory, device, H = H, hidden = hidden, kv_lora = kv_lora, nope = nope,
        rope_dim = rope_dim, v_head = v_head, q_lora = q_lora, rope_style = RopeStyle.GPTJ,
        key_out_gate = "out_gate" if out_gate else None, **load_kw,
    )


@pytest.mark.parametrize("quant", [False, True])
def test_mla_sysmem_bcmla_block_h32_bit_exact_vs_vram(tmp_path, device, quant):
    import exllamav3.modules.attention_fn.bc_mla as bcm
    from exllamav3.modules.attention_fn.smem import smem_limit
    from testlib.mla import cached_params

    H, hidden, topk = 32, 512, 64
    module = _build_exl3_mla(
        tmp_path, device, H = H, hidden = hidden, seed = 91,
        indexer_mode = "shared", index_head_dim = 128, index_topk = topk, key_sinks = "sinks",
    )

    n_pages = 4
    num_tokens = n_pages * PAGE_SIZE
    cls = CacheLayer_MLA_quant if quant else CacheLayer_MLA_fp16
    kw = dict(k_bits = 8) if quant else {}
    gpu_l = cls(None, module, 1, num_tokens, sysmem = False, **kw)
    sys_l = cls(None, module, 2, num_tokens, sysmem = True, **kw)
    gpu_l.alloc(device)
    sys_l.alloc(device)

    perm = torch.randperm(n_pages, dtype = torch.int32, device = device).unsqueeze(0)
    prefill = PAGE_SIZE - 2
    dec_steps = 4
    total = prefill + dec_steps
    torch.manual_seed(92)
    x = (torch.randn((1, total, hidden), device = device) * 0.03).half()

    def step_run(layer):
        seqlens = torch.zeros((1,), dtype = torch.int32, device = device)
        outs = []
        # Prefill chunk via sparse path
        idx_pf = torch.randint(0, prefill, (prefill, topk), dtype = torch.int32, device = device)
        p = cached_params(layer, perm, seqlens)
        p["dsa_topk_indices"] = idx_pf
        outs.append(module.forward(x[:, :prefill].contiguous(), p))
        seqlens = seqlens + prefill
        # Decode steps: BCMLA warmup -> capture -> replay -> page boundary crossing
        for d in range(dec_steps):
            cur = prefill + d + 1
            idx_d = torch.randint(0, cur, (1, topk), dtype = torch.int32, device = device)
            pd = cached_params(layer, perm, seqlens)
            pd["dsa_topk_indices"] = idx_d
            outs.append(module.forward(x[:, cur - 1 : cur].contiguous(), pd))
            seqlens = seqlens + 1
        return outs

    # Reset generator cleanly for shared topk selections across gpu/sys runs
    torch.manual_seed(93)
    outs_gpu = step_run(gpu_l)
    torch.manual_seed(93)
    outs_sys = step_run(sys_l)

    # On ROCm with MQA enabled, the VRAM path runs the MQA decode kernel (KC=64 chunked dot) while
    # sysmem keeps the BLOCK_H=32 split kernel to avoid 2x PCIe key reads, so outputs match to FP16
    # tolerance rather than bit-exactness.
    from exllamav3.modules.attention_fn import dsa_mqa
    from exllamav3.util.backend import DSA_MQA
    mqa_split = DSA_MQA and dsa_mqa.DSA_MQA_MLA
    rtol, atol = (1e-2, 2e-3) if mqa_split else (0, 0)
    for og, os_ in zip(outs_gpu, outs_sys):
        torch.testing.assert_close(os_, og, rtol = rtol, atol = atol)

    if bcm.bc_attn_enable:
        bcm_gpu = module.dispatch_cache.get(("bcm", id(gpu_l)))
        bcm_sys = module.dispatch_cache.get(("bcm", id(sys_l)))
        assert bcm_gpu and bcm_gpu.dsa_block_h == 16
        assert bcm_sys
        if smem_limit(device) >= 65536:
            assert bcm_sys.dsa_block_h == 32

    gpu_l.free()
    sys_l.free()


@pytest.mark.parametrize("quant", [False, True])
def test_mla_sysmem_bcmla_external_staged_parity(tmp_path, device, quant):
    import exllamav3.modules.attention_fn.bc_mla as bcm
    from testlib.mla import cached_params

    H, hidden, kv_lora, rope_dim = 32, 512, 512, 64
    hw, q_len = 288, 6
    topk = hw + q_len
    k_pad = -(-topk // 32) * 32   # 320 (> PAGE_SIZE, exercises multi-page stage_bt)
    module = _build_exl3_mla(
        tmp_path, device, H = H, hidden = hidden, kv_lora = kv_lora, rope_dim = rope_dim,
        seed = 105, out_gate = True, indexer_mode = "external", index_head_dim = 128,
        index_topk = topk, key_sinks = "sinks",
    )

    n_pages = 4
    num_tokens = n_pages * PAGE_SIZE
    cls = CacheLayer_MLA_quant if quant else CacheLayer_MLA_fp16
    kw = dict(k_bits = 8) if quant else {}
    gpu_l = cls(None, module, 1, num_tokens, sysmem = False, **kw)
    sys_l = cls(None, module, 2, num_tokens, sysmem = True, **kw)
    gpu_l.alloc(device)
    sys_l.alloc(device)

    perm = torch.tensor([[3, 1, 0, 2]], dtype = torch.int32, device = device)
    torch.manual_seed(106)
    seed_ckv = (torch.randn((1, num_tokens - q_len, kv_lora), device = device) * 0.1).half()
    seed_kpe = (torch.randn((1, num_tokens - q_len, 1, rope_dim), device = device) * 0.1).half()
    cs0 = torch.zeros((1,), dtype = torch.int32, device = device)
    gpu_l.update_kv_direct(cs0, perm, seed_ckv, seed_kpe, num_tokens - q_len)
    sys_l.update_kv_direct(cs0, perm, seed_ckv, seed_kpe, num_tokens - q_len)

    r = torch.arange(q_len, dtype = torch.int32, device = device)
    # (context_pos, bt_width, shared_hw_arg, ext_k_len_arg)
    # Exercises: warmup (<hw, -1 padded), capture (page boundary), replay (>=hw, grown bt),
    # replay (ext_k_len=0, grown bt), and unstaged fallback (shared_hw=0)
    steps = [
        (100, 2, hw, topk),
        (PAGE_SIZE - 4, 2, hw, topk),
        (350, 3, hw, topk),
        (700, 4, hw, 0),
        (720, 4, 0, topk),
    ]
    step_inputs = []
    for pos_val, bt_w, shw, kl in steps:
        xb = (torch.randn((1, q_len, hidden), device = device) * 0.03).half()
        hist = torch.full((hw,), -1, dtype = torch.int32, device = device)
        if pos_val <= hw:
            hist[:pos_val] = torch.arange(pos_val, dtype = torch.int32, device = device)
        else:
            hist[:] = torch.randperm(pos_val, dtype = torch.int32, device = device)[:hw]
        sel = torch.full((q_len, k_pad), -1, dtype = torch.int32, device = device)
        sel[:, :hw] = hist
        sel[:, hw : hw + q_len] = torch.where(r.view(1, q_len) <= r.view(q_len, 1), pos_val + r.view(1, q_len), -1)
        bt_step = perm[:, :bt_w].contiguous()
        step_inputs.append((xb, pos_val, bt_step, sel, shw, kl))

    def run_steps(layer):
        outs = []
        for xb, pos_val, bt_step, sel, shw, kl in step_inputs:
            sl = torch.tensor([pos_val], dtype = torch.int32, device = device)
            p = cached_params(layer, bt_step, sl)
            p["mla_selection"] = (sel, kl)
            if shw:
                p["mla_shared_history"] = shw
            outs.append(module.forward(xb, p))
            assert "mla_selection" not in p and "mla_shared_history" not in p
        return outs

    outs_gpu = run_steps(gpu_l)
    outs_sys = run_steps(sys_l)

    from exllamav3.modules.attention_fn import dsa_mqa
    from exllamav3.util.backend import DSA_MQA
    mqa_split = DSA_MQA and dsa_mqa.DSA_MQA_MLA
    for (_, _, shw, _), og, os_ in zip(steps, outs_gpu, outs_sys):
        if shw == 0 and mqa_split:
            # Unstaged fallback (regime 1): VRAM uses MQA decode (KC=64), sysmem uses BLOCK_H=32 split
            diff = (os_.float() - og.float()).abs()
            assert (diff.norm() / og.float().norm()).item() < 1e-3
        else:
            torch.testing.assert_close(os_, og, rtol = 0, atol = 0)

    if bcm.bc_attn_enable:
        bcm_gpu = module.dispatch_cache.get(("bcm", id(gpu_l)))
        bcm_sys = module.dispatch_cache.get(("bcm", id(sys_l)))
        assert bcm_gpu and (1, q_len, 1) in bcm_gpu.configured and (1, q_len, 2) not in bcm_gpu.configured
        assert bcm_sys and (1, q_len, 2) in bcm_sys.configured and (1, q_len, 1) in bcm_sys.configured

    gpu_l.free()
    sys_l.free()


@pytest.mark.nogpu
def test_cache_dense_sysmem_routing(monkeypatch):
    from exllamav3.cache import Cache, CacheLayer_fp16
    from exllamav3.modules.attention_fn import dispatch

    class FakeAttn:
        num_kv_heads = 2
        def __init__(self, idx, head_dim = 128, sliding_window = -1, qsa = False):
            self.layer_idx = idx
            self.head_dim = head_dim
            self.sliding_window = sliding_window
            self.qsa_indexer = SimpleNamespace(head_dim = 128, compress_ratio = 4) if qsa else None
            self.cache_layers = []

        def cache_layer_type(self, default, kwargs):
            if self.qsa_indexer is None:
                return default, kwargs
            return CacheLayer_qsa_quant if issubclass(default, CacheLayer_quant) else CacheLayer_qsa, kwargs

    class FakeModel:
        config = None
        recurrent_state_cls = None

        def __init__(self):
            self.cache_weakrefs = {}
            self._layers = [
                FakeAttn(0),
                FakeAttn(1, sliding_window = 4095),
                FakeAttn(2, qsa = True),
                FakeAttn(3, head_dim = 48),     # not a whole number of 32-value groups
                FakeAttn(4, head_dim = 1024),   # above the attention kernels' limit
                FakeAttn(5, head_dim = 512),
            ]

        def get_cache_layers(self):
            return self._layers

        def get_recurrent_layers(self):
            return []

        def get_layer_instances(self, idx):
            return [(idx, 0)]

    q4 = {"layer_type": CacheLayer_quant, "k_bits": 4, "v_bits": 4}

    def offloaded(cache_kwargs = q4, **kwargs):
        c = Cache(FakeModel(), max_num_tokens = 4 * PAGE_SIZE, **cache_kwargs, **kwargs)
        idx = [i for i in range(6) if getattr(c.layers[i, 0], "sysmem", False)]
        assert c.sysmem is bool(idx) and c.sysmem_num_layers == len(idx)
        return idx

    for name in ("EXL3_SPARSE_KV_SYSMEM", "EXL3_SPARSE_KV_SYSMEM_LAYERS", "EXL3_DENSE_KV_SYSMEM"):
        monkeypatch.delenv(name, raising = False)

    # Dense layers only go along with sysmem_dense=True, which offloads nothing by itself
    assert offloaded() == []
    assert offloaded(sysmem = True) == [2]
    assert offloaded(sysmem_dense = True) == []
    assert offloaded(sysmem = True, sysmem_dense = True) == [0, 2, 5]
    assert offloaded(sysmem = False, sysmem_dense = True) == []

    # One layer budget for dense and sparse layers, in model order
    assert offloaded(sysmem_num_layers = 0, sysmem_dense = True) == []
    assert offloaded(sysmem_num_layers = 2, sysmem_dense = True) == [0, 2]
    assert offloaded(sysmem_num_layers = -1, sysmem_dense = True) == [0, 2, 5]

    # Env var, overridden by the argument
    monkeypatch.setenv("EXL3_DENSE_KV_SYSMEM", "1")
    assert offloaded() == []
    assert offloaded(sysmem = True) == [0, 2, 5]
    assert offloaded(sysmem = True, sysmem_dense = False) == [2]
    monkeypatch.setenv("EXL3_SPARSE_KV_SYSMEM_LAYERS", "1")
    assert offloaded() == [0]

    # Caches whose dense layers attend over fp16 temporaries stay in VRAM
    assert offloaded({"layer_type": CacheLayer_fp16}, sysmem = True) == [2]
    assert offloaded({**q4, "compand_a": 0.5}, sysmem = True) == [2]
    monkeypatch.setattr(dispatch, "_qc_attn", False)
    assert offloaded(sysmem = True) == [2]


@pytest.mark.nogpu
def test_dense_sysmem_layer_accounting():
    args = (None, _fake_dense_attn(), 1, 4 * PAGE_SIZE)
    vram = CacheLayer_quant(*args, k_bits = 4, v_bits = 6)
    layer = CacheLayer_quant(*args, k_bits = 4, v_bits = 6, sysmem = True)

    assert vram.sysmem is False and layer.sysmem is True
    assert vram.storage_size() == 4 * PAGE_SIZE * 256 // 32 * (4 * 4 + 6 * 4 + 2 * 2)
    assert layer.storage_size() == 0
    assert layer.overhead_size() == vram.overhead_size()

    # The TP import rebuilds the layer from these arguments
    for l in (vram, layer):
        ex = l.tp_export(None)
        assert ex["cls"](None, _fake_dense_attn(), **ex["args"]).sysmem is l.sysmem

    vram.alloc(torch.device("cpu"))
    layer.alloc(torch.device("cpu"))
    assert [(t.shape, t.dtype) for t in layer.get_tensors()] == [(t.shape, t.dtype) for t in vram.get_tensors()]
    layer.free()
    assert layer.get_tensors() == [None] * 4 and layer._host_slices == []


@pytest.mark.parametrize("k_bits,v_bits", [(4, 4), (8, 6)])
def test_dense_sysmem_page_ops_match_vram(device, k_bits, v_bits):
    n_pages = 8
    gpu_l, sys_l = layers = [
        CacheLayer_quant(None, _fake_dense_attn(), i, n_pages * PAGE_SIZE, k_bits = k_bits, v_bits = v_bits,
                         sysmem = bool(i)) for i in range(2)
    ]
    gpu_l.alloc(device)
    allocated = torch.cuda.memory_allocated(device)
    sys_l.alloc(device)
    assert torch.cuda.memory_allocated(device) == allocated
    assert sys_l._arena is not None and sys_l._arena.pinned
    assert all(h.device.type == "cpu" and h.is_pinned() for h in sys_l._host_slices)
    assert all(t.device == device and t.data_ptr() % 16 == 0 for t in sys_l.get_tensors())

    def assert_same():
        torch.cuda.synchronize(device)
        for a, b, h in zip(gpu_l.get_tensors(), sys_l.get_tensors(), sys_l._host_slices, strict = True):
            assert torch.equal(a, b) and torch.equal(a.cpu(), h)

    # Append across a page boundary, on scattered pages
    torch.manual_seed(5)
    bt = torch.randperm(n_pages, dtype = torch.int32, device = device).unsqueeze(0)
    k, v = torch.randn((2, 1, 600, 2, 128), dtype = torch.half, device = device)
    for pos, length in ((0, 500), (500, 100)):
        cs = torch.tensor([pos], dtype = torch.int32, device = device)
        for l in layers:
            l.update_kv_direct(cs, bt, k[:, pos : pos + length], v[:, pos : pos + length], length)
    assert_same()

    src, dst = int(bt[0, 1]), int(bt[0, 5])
    for l in layers:
        l.copy_page(l, src, dst, 24)
    assert_same()
    assert torch.equal(sys_l.qk[dst, :24], sys_l.qk[src, :24])

    # ext.cache_rotate (defrag)
    rot = torch.tensor([-1, src, src, dst, dst, -1], dtype = torch.int32, device = device)
    for l in layers:
        for t in l.get_tensors():
            ext.cache_rotate(t, rot, torch.empty(t[0].shape, dtype = t.dtype, device = device))
    assert_same()

    # CPUPageCache store + fetch
    page = SimpleNamespace(
        page_index = dst,
        phash = b"d" * 32,
        prev_hash = None,
        sequence = torch.arange(PAGE_SIZE, dtype = torch.long).unsqueeze(0),
        persistable = False,
    )
    tier = CPUPageCache(
        [SimpleNamespace(layers = {0: sys_l}, model = SimpleNamespace(loaded_tp = False))], max_size = 32 * 1024 * 1024
    )
    tier.store(page, serial = 1)
    torch.cuda.synchronize(device)
    for t in sys_l.get_archive_tensors():
        t[dst].zero_()
    tier.fetch(page.phash, page_index = dst, serial = 2)
    assert_same()
    tier.close()

    arena_map = sys_l._arena.map
    for l in layers:
        l.free()
    assert sys_l._arena is None and sys_l._host_slices == []
    assert arena_map.closed


def test_dense_sysmem_alloc_rolls_back_arena(monkeypatch, device):
    from exllamav3.util.pinned_arena import PinnedArena

    layer = CacheLayer_quant(None, _fake_dense_attn(), 1, 4 * PAGE_SIZE, k_bits = 4, v_bits = 4, sysmem = True)
    created_maps, views = [], []
    real_init, real_view = PinnedArena.__init__, ext.pinned_cuda_view

    def spy_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        created_maps.append(self.map)

    def fail_on_third_view(*args):
        if len(views) == 2:
            raise RuntimeError("simulated failure")
        views.append(None)
        return real_view(*args)

    monkeypatch.setattr(PinnedArena, "__init__", spy_init)
    monkeypatch.setattr(ext, "pinned_cuda_view", fail_on_third_view)
    with pytest.raises(RuntimeError, match = "simulated failure"):
        layer.alloc(device)
    assert len(created_maps) == 1 and created_maps[0].closed
    assert layer._arena is None and layer._host_slices == []
    assert layer.get_tensors() == [None] * 4


def _build_exl3_attn(directory, device, H = 8, kvh = 2, head_dim = 128, hidden = 512, seed = 17):
    from exllamav3.modules import Attention
    from exllamav3.util.rope import RopeSettings
    from testlib.checkpoint import module_config
    from testlib.exl3 import checkpoint_tensors, generator

    key = "model.layers.0.self_attn"
    g = generator(seed)
    t = {}
    for name, k, n in (
        ("q_proj", hidden, H * head_dim),
        ("k_proj", hidden, kvh * head_dim),
        ("v_proj", hidden, kvh * head_dim),
        ("o_proj", H * head_dim, hidden),
    ):
        t.update(checkpoint_tensors(f"{key}.{name}", k, n, 4, g))
    module = Attention(
        config = module_config(t, directory), key = key, layer_idx = 0, hidden_size = hidden, head_dim = head_dim,
        num_q_heads = H, num_kv_heads = kvh, rope_settings = RopeSettings(head_dim = head_dim),
        key_q = "q_proj", key_k = "k_proj", key_v = "v_proj", key_o = "o_proj",
    )
    module.load(torch.device(device))
    return module


@pytest.mark.parametrize("graphed", [False, True])
@pytest.mark.parametrize("bsz", [1, 2])
@torch.inference_mode()
def test_dense_sysmem_prefill_and_decode_bit_exact_vs_vram(tmp_path, device, monkeypatch, bsz, graphed):
    import exllamav3.modules.attn as attn_mod
    monkeypatch.setattr(attn_mod, "_bc_attn_enable", graphed)
    # A host-resident layer stages every prefill chunk, make the VRAM one do the same
    monkeypatch.setenv("EXL3_QC_PF_TWO_PASS_MIN_Q", "17")

    module = _build_exl3_attn(tmp_path, device)
    n_pages = 12
    gpu_l, sys_l = layers = [
        CacheLayer_quant(None, module, i, bsz * n_pages * PAGE_SIZE, k_bits = 4, v_bits = 4, sysmem = bool(i))
        for i in range(2)
    ]
    for l in layers:
        l.alloc(device)

    # Prefill, then decode and draft verification: each shape often enough for its graph to be captured and replayed,
    # across a page boundary
    chunks = [2048, 300, 64, 17] + [16] * 4 + [1] * 4 + [200] + [4] * 4 + [1] * 2
    torch.manual_seed(6)
    bt = torch.randperm(bsz * n_pages, dtype = torch.int32, device = device).view(bsz, n_pages)
    x = (torch.randn((bsz, sum(chunks), 512), device = device) * 0.05).half()    # attention scores of std ~1
    pos = 0
    for n in chunks:
        out = [
            module.forward(x[:, pos : pos + n].contiguous(), {
                "cache": l, "block_table": bt, "cache_seqlens": torch.tensor([pos] * bsz, dtype = torch.int32),
                "attn_mode": "flash_attn", "position": pos,
            }) for l in layers
        ]
        assert torch.isfinite(out[0]).all()
        torch.testing.assert_close(out[1], out[0], rtol = 0, atol = 0, msg = lambda m: f"{n} rows at {pos}: {m}")
        pos += n

    for l in layers:
        bca = module.bc_attn.get(id(l))
        assert (bool(bca) and (bsz, 1, 0) in bca.slot_widths) == graphed
        l.free()


@torch.inference_mode()
def test_dense_sysmem_short_prefill_chunks_are_staged(device, monkeypatch):
    """Below the staging threshold too, a layer in host RAM reads its window over PCIe once per chunk"""
    from exllamav3.modules.attention_fn import triton_paged
    from exllamav3.modules.attention_fn.dispatch import attn_dispatch
    monkeypatch.delenv("EXL3_QC_PF_TWO_PASS_MIN_Q", raising = False)
    monkeypatch.setenv("EXL3_SDPA_PREFILL", "0")    # this path has a threshold of 9 rows

    total, n_pages = 1500, 8
    torch.manual_seed(7)
    bt = torch.randperm(n_pages, dtype = torch.int32, device = device).unsqueeze(0)
    q = torch.randn((1, total, 8, 128), dtype = torch.half, device = device)
    k, v = torch.randn((2, 1, total, 2, 128), dtype = torch.half, device = device)
    vram, host = layers = [
        CacheLayer_quant(None, _fake_dense_attn(), i, n_pages * PAGE_SIZE, k_bits = 4, v_bits = 4, sysmem = bool(i))
        for i in range(2)
    ]
    for l in layers:
        l.alloc(device)
        l.update_kv_direct(torch.zeros((1,), dtype = torch.int32, device = device), bt, k, v, total)

    staged = []
    real_dequant = ext.dequant_cache_paged_window

    def spy_dequant(qk, *args):
        staged.append(qk)
        return real_dequant(qk, *args)

    monkeypatch.setattr(ext, "dequant_cache_paged_window", spy_dequant)

    def run(l, n):
        """Attention output of the last n rows, and how many times it staged the window"""
        staged.clear()
        o = attn_dispatch(
            q = q[:, -n:], k = k[:, -n:], v = v[:, -n:], cache = l, block_table = bt,
            cache_seqlens = torch.tensor([total - n], dtype = torch.int32, device = device),
        )
        assert all(t is l.qk for t in staged)
        return o, len(staged)

    # rows, staging passes in VRAM and in host RAM
    for n, want in ((16, (0, 0)), (17, (0, 1)), (64, (0, 1)), (255, (0, 1)), (256, (1, 1))):
        (o_vram, n_vram), (o_host, n_host) = run(vram, n), run(host, n)
        assert (n_vram, n_host) == want, f"{n} rows"
        if n_vram == n_host:
            assert torch.equal(o_host, o_vram), f"{n} rows"
        else:
            assert_rel_close(o_host, o_vram, 5e-3, f"{n} rows, staged vs direct")

    # EXL3_QC_STAGING=0 stands for no staging scratch at all
    monkeypatch.setattr(triton_paged, "_qc_staging", 0)
    (o_vram, n_vram), (o_host, n_host) = run(vram, 64), run(host, 64)
    assert (n_vram, n_host) == (0, 0) and torch.equal(o_host, o_vram)
    for l in layers:
        l.free()
