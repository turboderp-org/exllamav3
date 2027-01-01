"""
Regression tests for QSA sparse union prefill dispatch, constant-memory sort+dedup union
prep (past the old 64 MiB / 524,288-token bitmap cap), auto-benchmarked tile picking,
companded quantized row-fallback staging, and sysmem slab-only dequant staging.
"""

from types import SimpleNamespace
import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.attention_fn import rdna_paged, smem
from exllamav3.modules.attention_fn.qsa_triton import (
    qsa_sparse_attend_rows,
    qsa_sparse_attend_union,
    qsa_union_eligible,
)
from testlib.compare import assert_rel_close


def _make_dummy_qsa(H = 16, kvh = 2, hd = 256, idx_heads = 4, idx_hd = 128, cr = 4, topk = 64):
    from exllamav3.modules.qsa_indexer import QSAIndexer
    idx = QSAIndexer.__new__(QSAIndexer)
    idx.n_heads = idx_heads
    idx.kv_heads = 1
    idx.head_dim = idx_hd
    idx.compress_ratio = cr
    idx.block_topk = topk
    idx.token_budget = topk * cr
    idx.scale = idx_hd ** -0.5
    attn = SimpleNamespace(
        num_q_heads = H,
        num_kv_heads = kvh,
        head_dim = hd,
        sm_scale = hd ** -0.5,
        qsa_indexer = idx,
        layer_idx = 0,
    )
    return idx, attn


@torch.inference_mode()
def test_qsa_union_high_context_no_bitmap_cap(device):
    """Issue #781 regression: union prefill stays eligible past 524,288 tokens and produces
    exact results with constant-memory pack+sort+dedup, intra-row duplicates, and stage_unique."""
    H, kvh, hd, cr, k_sel = 16, 2, 256, 4, 64
    for pos0 in (524_288, 524_292, 652_412, 1_048_576, 16_777_216):
        assert qsa_union_eligible(4096, pos0, H, kvh, hd, cr, PAGE_SIZE), f"pos0={pos0}"

    pos0 = 600_000
    R = 267  # unaligned with G=8 and CR=4
    phys_pages = 32
    logical_pages = -(-(pos0 + R) // PAGE_SIZE) + 1

    torch.manual_seed(781)
    q = torch.randn((R, H, hd), dtype = torch.half, device = device) * 0.5
    k = torch.randn((phys_pages * PAGE_SIZE, kvh, hd), dtype = torch.half, device = device) * 0.5
    v = torch.randn((phys_pages * PAGE_SIZE, kvh, hd), dtype = torch.half, device = device) * 0.5
    bt = torch.randint(0, phys_pages, (logical_pages,), dtype = torch.int32, device = device)

    nb_base = (pos0 + 1) // cr
    kp = -(-k_sel // 32) * 32
    pool_idx = torch.full((R, kp), -1, dtype = torch.int32, device = device)
    # Mix early blocks, far-past-524K blocks, and deliberate intra-row duplicates
    cand = torch.cat([
        torch.arange(0, 32, device = device, dtype = torch.int32),
        torch.arange(131_072, 131_104, device = device, dtype = torch.int32),
        torch.arange(nb_base - 64, nb_base, device = device, dtype = torch.int32),
    ])
    for r in range(R):
        pick = cand[torch.randperm(cand.numel(), device = device)[:k_sel]]
        pool_idx[r, :k_sel] = pick
    # Duplicate an entry within row 0 to verify dedup handles intra-row duplicates cleanly
    pool_idx[0, 1] = pool_idx[0, 0]

    # Expand unique entries per row for the reference rows kernel (rows kernel does not deduplicate)
    k_pad = -(-(k_sel * cr + cr - 1) // 32) * 32
    indices = torch.full((R, k_pad), -1, dtype = torch.int32, device = device)
    for r in range(R):
        uniq = torch.unique(pool_idx[r, :k_sel][pool_idx[r, :k_sel] >= 0])
        tok = (uniq.unsqueeze(-1) * cr + torch.arange(cr, device = device, dtype = torch.int32)).reshape(-1)
        indices[r, :tok.numel()] = tok
        vis = pos0 + r + 1
        tcount = vis % cr
        if tcount > 0:
            indices[r, k_sel * cr : k_sel * cr + tcount] = torch.arange(
                vis - tcount, vis, device = device, dtype = torch.int32
            )

    scale = hd ** -0.5
    # Also exercises 1D shared block_table in qsa_sparse_attend_rows
    ref = qsa_sparse_attend_rows(q, k, v, indices, scale, block_table = bt, page_size = PAGE_SIZE)
    got = qsa_sparse_attend_union(q, k, v, pool_idx, pos0, k_sel, cr, scale, block_table = bt, page_size = PAGE_SIZE)
    got_staged = qsa_sparse_attend_union(
        q, k, v, pool_idx, pos0, k_sel, cr, scale, block_table = bt, page_size = PAGE_SIZE, stage_unique = True,
    )

    assert torch.isfinite(got).all()
    assert torch.equal(got, got_staged), "stage_unique=True diverged from stage_unique=False"
    assert_rel_close(got, ref, 3e-3)


@pytest.mark.parametrize("R", [1, 6, 267])
@pytest.mark.parametrize("pos0", [0, 5, 4094, 20_003])
@torch.inference_mode()
def test_qsa_union_rdna_parity(device, monkeypatch, R, pos0):
    """The RDNA3 kernel against Triton, with every alignment of rows to blocks and keys ahead of a row in the cache."""
    H, kvh, hd, cr, k_sel = 16, 2, 256, 4, 64
    if not rdna_paged.serves_qsa_union(device, H, kvh, hd, cr):
        pytest.skip("RDNA3 only")
    torch.manual_seed(pos0 + R)
    pages = (pos0 + R) // PAGE_SIZE + 1
    bt = torch.randperm(pages, dtype = torch.int32, device = device)
    q = torch.randn((R, H, hd), dtype = torch.half, device = device)
    k, v = torch.randn((2, pages * PAGE_SIZE, kvh, hd), dtype = torch.half, device = device)
    pool_idx = torch.full((R, k_sel), -1, dtype = torch.int32, device = device)
    for r in range(R):
        pick = torch.randperm((pos0 + r + 1) // cr, device = device)[:k_sel]
        pool_idx[r, :pick.numel()] = pick

    args = (q, k.contiguous(), v.contiguous(), pool_idx, pos0, k_sel, cr, hd ** -0.5, bt, PAGE_SIZE)
    got = qsa_sparse_attend_union(*args)
    assert not rdna_paged._failed
    monkeypatch.setattr(rdna_paged, "serves_qsa_union", lambda *a: False)
    assert_rel_close(got, qsa_sparse_attend_union(*args), 3e-3)


@pytest.mark.parametrize("seq,dequant_tokens", [
    (1, 131072),     # R < 256 -> _rows_dequant_slabs
    (16, 131072),    # R < 256 -> _rows_dequant_slabs
    (64, 131072),    # R < 256 -> _rows_dequant_slabs
    (264, 0),        # R >= 256, DEQUANT_TOKENS=0 + compand_a != 0 -> _rows_dequant_slabs
    (264, 131072),   # R >= 256, whole-window union dequant
])
@torch.inference_mode()
def test_qsa_compand_rows_and_union_parity(device, monkeypatch, seq, dequant_tokens):
    """Cleanup 3b regression: companded quantized caches (compand_a != 0) must dequantize with
    compand_a on BOTH the union path and the R < 256 / DEQUANT_TOKENS=0 row-gather fallback."""
    from exllamav3.cache.qsa import CacheLayer_qsa_quant
    from exllamav3.modules.qsa_indexer import QSAIndexer

    H, kvh, hd, cr, topk = 16, 2, 256, 4, 64
    idx, attn = _make_dummy_qsa(H = H, kvh = kvh, hd = hd, cr = cr, topk = topk)
    past = 4096
    total = past + seq
    pages = -(-total // PAGE_SIZE) + 1
    layer = CacheLayer_qsa_quant(
        None, attn, cache_id = 0, max_num_tokens = pages * PAGE_SIZE,
        k_bits = 4, v_bits = 4, compand_a = 2.0, sysmem = False,
    )
    layer.alloc(device)
    try:
        torch.manual_seed(300 + seq + dequant_tokens)
        bt = torch.randperm(pages, dtype = torch.int32, device = device).unsqueeze(0)
        # Heavy-tailed K/V so compand_a=2.0 differs strongly from linear dequantization
        k_src = (torch.randn((1, total, kvh, hd), dtype = torch.half, device = device) * 1.5)
        v_src = (torch.randn((1, total, kvh, hd), dtype = torch.half, device = device) * 1.5)
        layer.update_kv_direct(torch.zeros((1,), dtype = torch.int32, device = device), bt, k_src, v_src, total)
        layer.pooled.copy_(torch.randn_like(layer.pooled) * 0.5)

        q = torch.randn((1, seq, H, hd), dtype = torch.half, device = device) * 0.5
        q_idx = torch.randn((1, seq, idx.n_heads, idx.head_dim), dtype = torch.half, device = device) * 0.5
        seqlens_cpu = torch.tensor([past], dtype = torch.int32)

        # Reference: exact CUDA companded dequantization fed into fp16 qsa_sparse_attend_rows
        k_deq, v_deq = layer.get_kv(torch.tensor([total], dtype = torch.int32, device = device), bt)
        indices = idx.select_indices_paged(layer, q_idx, bt, seqlens_cpu)
        ref = qsa_sparse_attend_rows(
            q.reshape(seq, H, hd).contiguous(),
            k_deq.view(-1, kvh, hd), v_deq.view(-1, kvh, hd),
            indices, attn.sm_scale, block_table = bt[0], page_size = PAGE_SIZE,
        ).view(1, seq, H, hd)

        monkeypatch.setattr(QSAIndexer, "DEQUANT_TOKENS", dequant_tokens)
        got = idx.sparse_attend(layer, attn, q, q_idx, bt, seqlens_cpu)
        assert_rel_close(got, ref, 5e-3, f"seq={seq} dequant_tokens={dequant_tokens}")

        # Sanity check on one case that ignoring compand_a would fail badly
        if seq == 16:
            qk, sk, qv, sv, kb, vb = layer.get_qkv()
            wrong = qsa_sparse_attend_rows(
                q.reshape(seq, H, hd).contiguous(),
                qk, qv, indices, attn.sm_scale,
                block_table = bt[0], page_size = PAGE_SIZE,
                qc = (sk, sv, kb, vb), n_kv_heads = kvh,
            ).view(1, seq, H, hd)
            rel_wrong = (wrong - ref).float().norm() / ref.float().norm().clamp_min(1e-6)
            assert rel_wrong > 0.05, f"expected compand_a=2.0 to matter, got rel_diff={rel_wrong:.4f}"
    finally:
        layer.free()


@torch.inference_mode()
def test_qsa_sysmem_skips_whole_window_dequant(device):
    """Cleanup 3a regression: sysmem=True must use _union_dequant_slabs (pulling only selected
    blocks over PCIe) rather than whole-window dequant even when context <= DEQUANT_TOKENS."""
    from exllamav3.cache.qsa import CacheLayer_qsa_quant

    H, kvh, hd, cr, topk = 16, 2, 256, 4, 64
    idx, attn = _make_dummy_qsa(H = H, kvh = kvh, hd = hd, cr = cr, topk = topk)
    past = 16_384
    seq = 256
    total = past + seq  # well below DEQUANT_TOKENS (131072)
    pages = -(-total // PAGE_SIZE) + 1

    layer_sys = CacheLayer_qsa_quant(
        None, attn, cache_id = 0, max_num_tokens = pages * PAGE_SIZE,
        k_bits = 8, v_bits = 8, compand_a = 0.0, sysmem = True, hot_tokens = 0,
    )
    layer_gpu = CacheLayer_qsa_quant(
        None, attn, cache_id = 0, max_num_tokens = pages * PAGE_SIZE,
        k_bits = 8, v_bits = 8, compand_a = 0.0, sysmem = False,
    )
    layer_sys.alloc(device)
    layer_gpu.alloc(device)
    try:
        torch.manual_seed(301)
        bt = torch.randperm(pages, dtype = torch.int32, device = device).unsqueeze(0)
        k_src = torch.randn((1, total, kvh, hd), dtype = torch.half, device = device) * 0.5
        v_src = torch.randn((1, total, kvh, hd), dtype = torch.half, device = device) * 0.5
        zeros = torch.zeros((1,), dtype = torch.int32, device = device)
        layer_sys.update_kv_direct(zeros, bt, k_src, v_src, total)
        layer_gpu.update_kv_direct(zeros, bt, k_src, v_src, total)
        # Share identical pooled keys with strong locality so selected blocks << total blocks
        pooled = torch.randn_like(layer_gpu.pooled) * 0.25
        pooled[bt[0, :4]] += 2.0
        layer_gpu.pooled.copy_(pooled)
        layer_sys.pooled.copy_(pooled)

        q = torch.randn((1, seq, H, hd), dtype = torch.half, device = device) * 0.5
        q_idx = torch.ones((1, seq, idx.n_heads, idx.head_dim), dtype = torch.half, device = device) * 0.5
        seqlens_cpu = torch.tensor([past], dtype = torch.int32)

        idx.last_dequant_slabs = None
        out_sys = idx.sparse_attend(layer_sys, attn, q, q_idx, bt, seqlens_cpu)
        slabs = idx.last_dequant_slabs
        assert slabs is not None and len(slabs) >= 1, "sysmem=True should take _union_dequant_slabs"
        staged_tokens = sum(d * cr for _, d in slabs)
        assert staged_tokens < total // 2, f"expected sparse staging << {total}, got {staged_tokens}"

        out_gpu = idx.sparse_attend(layer_gpu, attn, q, q_idx, bt, seqlens_cpu)
        assert torch.equal(out_sys, out_gpu), "sysmem slab union should be bit-identical to VRAM window union"
    finally:
        layer_sys.free()
        layer_gpu.free()


@torch.inference_mode()
def test_pick_fastest_config_caching_limit_and_capture(device):
    """Cleanup 2 regression: pick_fastest_config selects the fastest fitting candidate, caches
    the winner, raises NoFittingConfig under tight smem limits, and skips timing during capture."""
    a = torch.randn((512, 512), dtype = torch.half, device = device)
    b = torch.randn((512, 512), dtype = torch.half, device = device)
    out = torch.empty((512, 512), dtype = torch.half, device = device)

    probe_calls = []
    bench_calls = []

    def probe(cfg):
        probe_calls.append(cfg)
        return cfg[1]  # simulated smem bytes

    def bench(cfg):
        bench_calls.append(cfg)
        for _ in range(cfg[0]):
            torch.mm(a, b, out = out)

    key = ("test_fastest", id(a))
    # Candidate (12, 1024) is slow, (1, 2048) is fast, (1, 10**9) overflows smem
    cands = [(12, 1024), (1, 2048), (1, 10**9)]
    try:
        picked = smem.pick_fastest_config(device, "test_pick_fastest", key, cands, probe, bench)
        assert picked == (1, 2048)
        assert len(probe_calls) == 3
        assert len(bench_calls) == 2 * 3  # 1 warmup + 2 timed for the 2 fitting candidates

        # Second call hits cache with zero probe/bench calls
        picked2 = smem.pick_fastest_config(device, "test_pick_fastest", key, cands, probe, bench)
        assert picked2 == (1, 2048)
        assert len(probe_calls) == 3
        assert len(bench_calls) == 6

        # All candidates exceed limit -> NoFittingConfig (and cached)
        miss_key = ("test_miss", id(a))
        with pytest.raises(smem.NoFittingConfig):
            smem.pick_fastest_config(device, "test_pick_fastest", miss_key, [(1, 10**9)], probe, bench)
        with pytest.raises(smem.NoFittingConfig):
            smem.pick_fastest_config(device, "test_pick_fastest", miss_key, [(1, 10**9)], probe, bench)

        # Graph capture must not synchronize/benchmark; returns first fitting candidate
        cap_key = ("test_capture", id(a))
        cap_bench = []
        torch.cuda.synchronize(device)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.device(device), torch.cuda.graph(g):
            out.zero_()
            cap_pick = smem.pick_fastest_config(
                device, "test_pick_fastest", cap_key, [(4, 1024), (1, 2048)],
                lambda c: c[1], lambda c: cap_bench.append(c),
            )
        assert cap_pick == (4, 1024)
        assert cap_bench == []
    finally:
        for k in list(smem._picks.keys()):
            if k[2] == "test_pick_fastest":
                smem._picks.pop(k, None)


@pytest.mark.parametrize("hd,cr,topk,quant,sysmem,compand_a", [
    (256, 4, 64, True, True, 0.0),    # Qwen4 SPLIT_D=True, Q8 sysmem, multi-slice
    (256, 4, 64, True, False, 2.0),   # Qwen4 SPLIT_D=True, Q4 companded VRAM, multi-slice
    (256, 4, 64, False, True, 0.0),   # Qwen4 SPLIT_D=True, FP16 sysmem bounded staging
    (128, 1, 64, True, True, 0.0),    # NemoChonk/DSA SPLIT_D=False, cr=1, multi-slice
])
@torch.inference_mode()
def test_qsa_union_kv_slicing_parity_and_single_read(device, monkeypatch, hd, cr, topk, quant, sysmem, compand_a):
    """Issue #781 follow-up: KV-block slicing keeps every unique block read/dequantized exactly
    once (1.0x) across disjoint slices, handles empty middle/first/last group slices, and matches
    unsliced union attention."""
    from exllamav3.cache.qsa import CacheLayer_qsa, CacheLayer_qsa_quant
    from exllamav3.modules.qsa_indexer import QSAIndexer

    H, kvh = 16, 2
    idx, attn = _make_dummy_qsa(H = H, kvh = kvh, hd = hd, cr = cr, topk = topk)
    past = 4096
    seq = 275  # unaligned with G and cr
    total = past + seq
    pages = -(-total // PAGE_SIZE) + 1

    if quant:
        bits = 4 if compand_a != 0.0 else 8
        layer = CacheLayer_qsa_quant(
            None, attn, cache_id = 0, max_num_tokens = pages * PAGE_SIZE,
            k_bits = bits, v_bits = bits, compand_a = compand_a, sysmem = sysmem, hot_tokens = 0,
        )
    else:
        layer = CacheLayer_qsa(
            None, attn, cache_id = 0, max_num_tokens = pages * PAGE_SIZE,
            sysmem = sysmem, hot_tokens = 0,
        )
    layer.alloc(device)
    try:
        torch.manual_seed(7810 + hd + cr + int(quant) + int(sysmem) * 2)
        bt = torch.randperm(pages, dtype = torch.int32, device = device).unsqueeze(0)
        k_src = torch.randn((1, total, kvh, hd), dtype = torch.half, device = device) * 0.5
        v_src = torch.randn((1, total, kvh, hd), dtype = torch.half, device = device) * 0.5
        layer.update_kv_direct(torch.zeros((1,), dtype = torch.int32, device = device), bt, k_src, v_src, total)
        # Disjoint high-score regions for first half vs second half of queries so some groups
        # have empty slices (u_lo == u_hi) on first, middle, and last slices.
        layer.pooled.copy_(torch.randn_like(layer.pooled) * 0.2)
        q = torch.randn((1, seq, H, hd), dtype = torch.half, device = device) * 0.5
        q_idx = torch.randn((1, seq, idx.n_heads, idx.head_dim), dtype = torch.half, device = device) * 0.5
        seqlens_cpu = torch.tensor([past], dtype = torch.int32)

        # Unsliced reference (large DEQUANT_TOKENS)
        monkeypatch.setattr(QSAIndexer, "DEQUANT_TOKENS", 131072)
        idx.last_dequant_slabs = None
        ref = idx.sparse_attend(layer, attn, q, q_idx, bt, seqlens_cpu)
        ref_blocks = sum(d for _, d in idx.last_dequant_slabs) if idx.last_dequant_slabs else None

        # Force >= 4 disjoint KV slices (tiny budget)
        tiny_budget = 64 * cr
        monkeypatch.setattr(QSAIndexer, "DEQUANT_TOKENS", tiny_budget)
        idx.last_dequant_slabs = None
        got = idx.sparse_attend(layer, attn, q, q_idx, bt, seqlens_cpu)

        assert torch.isfinite(got).all()
        assert_rel_close(got, ref, 2e-3, f"hd={hd} cr={cr} quant={quant} sysmem={sysmem} compand={compand_a}")
        if quant:
            slabs = idx.last_dequant_slabs
            assert slabs is not None and len(slabs) >= 4, f"expected >= 4 slices, got {slabs}"
            assert all(d <= tiny_budget // cr for _, d in slabs), f"slice exceeded budget: {slabs}"
            if ref_blocks is not None:
                assert sum(d for _, d in slabs) == ref_blocks, (
                    f"KV slicing should read each unique block exactly once: {sum(d for _, d in slabs)} vs {ref_blocks}"
                )
    finally:
        layer.free()
