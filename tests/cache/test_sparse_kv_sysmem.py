"""
Tests for pinned_cuda_view sparse KV sysmem offload on QSA (CacheLayer_qsa, CacheLayer_qsa_quant)
and DSA (CacheLayer_dsa):
- Host-backing vs VRAM placement and VRAM-only storage_size() accounting (CSA offloaded, HCA in VRAM)
- Bit-exact parity vs VRAM for sparse & dense prefill staging (qsa_sparse_attend_union, dsa_attn)
  and direct decode reads (qsa_sparse_attend_rows, dsa_attn)
- copy_page, ext.cache_rotate (defrag), CPUPageCache store/fetch, tp_export, and free()
"""

from types import SimpleNamespace
import pytest
import torch

from exllamav3.cache.qsa import CacheLayer_qsa, CacheLayer_qsa_quant
from exllamav3.cache.dsa import CacheLayer_dsa
from exllamav3.constants import PAGE_SIZE
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.generator.cpu_cache import CPUPageCache
from exllamav3.modules.attention_fn.dsa_triton import dsa_attn
from exllamav3.modules.attention_fn.qsa_triton import qsa_sparse_attend_rows, qsa_sparse_attend_union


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


@pytest.mark.parametrize("kind", ["qsa_fp16", "qsa_q8", "dsa_fp16", "dsa_q8"])
def test_sysmem_refuses_alloc_when_host_memory_insufficient(monkeypatch, device, kind):
    import exllamav3.util.memory as mem_mod

    if kind == "qsa_fp16":
        layer = CacheLayer_qsa(None, _fake_qsa_attn(), 1, 8 * PAGE_SIZE, sysmem = True)
    elif kind == "qsa_q8":
        layer = CacheLayer_qsa_quant(None, _fake_qsa_attn(), 1, 8 * PAGE_SIZE, k_bits = 8, v_bits = 8, sysmem = True)
    elif kind == "dsa_fp16":
        layer = CacheLayer_dsa(None, _fake_dsa_attn(), 1, 8 * PAGE_SIZE, k_bits = 0, sysmem = True)
    else:
        layer = CacheLayer_dsa(None, _fake_dsa_attn(), 1, 8 * PAGE_SIZE, k_bits = 8, sysmem = True)

    # Simulate low MemAvailable below EXL3_HOST_MEM_RESERVE_MB: must refuse before mapping/pinning
    monkeypatch.setenv("EXL3_HOST_MEM_RESERVE_MB", "2048")
    monkeypatch.setattr(mem_mod, "host_memory_available", lambda: 1024 << 20)
    with pytest.raises(RuntimeError, match = "host memory"):
        layer.alloc(device)
    assert layer._arena is None
    assert layer._host_slices == []
    assert getattr(layer, "pooled", None) is None
    assert getattr(layer, "pool_idx", None) is None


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
    assert not hasattr(c.layers[0, 0], "sysmem")
    assert [c.layers[i, 0].sysmem for i in (1, 2, 3, 4, 5)] == [True, False, True, True, True]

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
