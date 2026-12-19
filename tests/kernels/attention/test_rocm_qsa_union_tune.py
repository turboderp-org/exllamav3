"""
ROCm-only tests for the union-grouped QSA sparse prefill's BM selection
(_qsa_union_bm / EXL3_ROCM_QSA_UNION_BM, 32 vs 64): BM = 32 must reproduce the exact
row-kernel result on the QFN (H=16, kvh=2, hd=256) and A3B-wide (H=32, kvh=2, hd=256)
geometries and on a non-split-D geometry, paged and flat, with fp16 K/V, with an online
dequantized quantized cache (qc, exercises _rot_h32 on the BM = 32 split-D half tiles),
and with stage_unique sysmem staging. Also pins the auto/override matrix of
_qsa_union_bm and BM = 32 run-to-run determinism.
"""
import os

import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.attention_fn.qsa_triton import (
    _qsa_union_bm,
    qsa_sparse_attend_rows,
    qsa_sparse_attend_union,
)
from testlib.attention import quant_roundtrip
from testlib.compare import assert_rel_close


pytestmark = pytest.mark.rocm_only


def _make_case(device, R, H, kvh, hd, cr, k_sel, pos0, paged, seed):
    """q / fp16 K/V / causal pool_idx plus the expanded per-row token indices for the
    exact qsa_sparse_attend_rows reference (same convention as test_qsa_sparse_qc)."""
    torch.manual_seed(seed)
    total = pos0 + R
    pages = -(-total // PAGE_SIZE) + 1
    kv_rows = pages * PAGE_SIZE if paged else total
    q = torch.randn((R, H, hd), dtype = torch.half, device = device) * 0.5
    k = torch.randn((kv_rows, kvh, hd), dtype = torch.half, device = device) * 0.5
    v = torch.randn((kv_rows, kvh, hd), dtype = torch.half, device = device) * 0.5

    kp = -(-k_sel // 32) * 32
    pool_idx = torch.full((R, kp), -1, dtype = torch.int32, device = device)
    for r in range(R):
        nb_complete = (pos0 + r + 1) // cr
        if nb_complete > 0:
            n_pick = min(k_sel, nb_complete)
            pool_idx[r, :n_pick] = torch.randperm(nb_complete, device = device)[:n_pick].int()

    k_pad = -(-(k_sel * cr + cr - 1) // 32) * 32
    indices = torch.full((R, k_pad), -1, dtype = torch.int32, device = device)
    p_exp = pool_idx[:, :k_sel].unsqueeze(-1) * cr + torch.arange(cr, device = device, dtype = torch.int32)
    p_exp = torch.where(pool_idx[:, :k_sel].unsqueeze(-1) >= 0, p_exp, -1).reshape(R, k_sel * cr)
    indices[:, :k_sel * cr] = p_exp
    for r in range(R):
        vis = pos0 + r + 1
        tcount = vis % cr
        if tcount > 0:
            indices[r, k_sel * cr : k_sel * cr + tcount] = torch.arange(
                vis - tcount, vis, device = device, dtype = torch.int32
            )

    bt0 = torch.randperm(pages, device = device, dtype = torch.int32) if paged else None
    return q, k, v, pool_idx, indices, bt0


def _union_at(q, k, v, pool_idx, pos0, k_sel, cr, scale, bm, *, bt0 = None, qc = None, kvh = None, **kw):
    old = os.environ.get("EXL3_ROCM_QSA_UNION_BM")
    if bm is None:
        os.environ.pop("EXL3_ROCM_QSA_UNION_BM", None)
    else:
        os.environ["EXL3_ROCM_QSA_UNION_BM"] = str(bm)
    try:
        return qsa_sparse_attend_union(
            q, k, v, pool_idx, pos0, k_sel, cr, scale,
            block_table = bt0, page_size = PAGE_SIZE if bt0 is not None else 0,
            qc = qc, n_kv_heads = kvh, **kw,
        )
    finally:
        if old is None:
            os.environ.pop("EXL3_ROCM_QSA_UNION_BM", None)
        else:
            os.environ["EXL3_ROCM_QSA_UNION_BM"] = old


# (H, kvh, hd, cr, k_sel):
#   (24, 2, 256, 4, 64): Qwen3.8-Flash-Next (group 12 -> auto BM=64 FP16 / BM=32 Q4)
#   (16, 2, 256, 16, 16): group 8 -> auto BM=32 (G=4 vs 8)
#   (32, 2, 256, 16, 16): group 16 -> auto BM=64 FP16 / BM=32 Q4 (G=2 vs 4)
#   (16, 4, 128, 16, 16): group 4, non-split-D -> auto BM=32 (G=8 unchanged, halves dead rows)
SHAPES = [
    (24, 2, 256, 4, 64),
    (16, 2, 256, 16, 16),
    (32, 2, 256, 16, 16),
    (16, 4, 128, 16, 16),
]


@torch.inference_mode()
@pytest.mark.parametrize("H,kvh,hd,cr,k_sel", SHAPES)
@pytest.mark.parametrize("R", [64, 129, 512, 2048])
def test_rocm_qsa_union_bm32_matches_rows(device, H, kvh, hd, cr, k_sel, R):
    """BM = 32 (forced) and BM = 64 both match the exact row kernel; the auto default
    picks 32 iff split_d and G >= 2, else 64, and equals the forced run bit-for-bit."""
    pos0 = 0
    q, k, v, pool_idx, indices, bt0 = _make_case(device, R, H, kvh, hd, cr, k_sel, pos0, False, seed = R * 31 + H)
    scale = hd ** -0.5
    ref = qsa_sparse_attend_rows(q, k, v, indices, scale)

    got32 = _union_at(q, k, v, pool_idx, pos0, k_sel, cr, scale, 32)
    got64 = _union_at(q, k, v, pool_idx, pos0, k_sel, cr, scale, 64)
    got_auto = _union_at(q, k, v, pool_idx, pos0, k_sel, cr, scale, None)
    assert_rel_close(got32, ref, 3e-3, f"BM=32 R={R} H={H} hd={hd}")
    assert_rel_close(got64, ref, 3e-3, f"BM=64 R={R} H={H} hd={hd}")
    assert_rel_close(got32, got64, 3e-3, f"BM=32 vs BM=64 R={R} H={H} hd={hd}")

    split_d = hd >= 256
    gs = H // kvh
    auto_bm = _qsa_union_bm(gs, split_d)
    assert torch.equal(got_auto, got32 if auto_bm == 32 else got64), \
        f"auto BM={auto_bm} diverged from the forced run (R={R} H={H} hd={hd})"
    if gs <= 8:
        assert auto_bm == 32, "auto must pick BM=32 for group_size <= 8"
    else:
        assert auto_bm == 64, "auto must keep BM=64 for FP16 with group_size > 8"

    # Determinism: two BM=32 launches on identical inputs are bit-identical
    got32_again = _union_at(q, k, v, pool_idx, pos0, k_sel, cr, scale, 32)
    assert torch.equal(got32, got32_again), f"BM=32 not deterministic (R={R} H={H} hd={hd})"


@torch.inference_mode()
@pytest.mark.parametrize("H,kvh,hd,cr,k_sel", SHAPES)
@pytest.mark.parametrize("R", [64, 512])
def test_rocm_qsa_union_bm32_paged_history(device, H, kvh, hd, cr, k_sel, R):
    """Paged block_table with pos0 > 0 (pos0 % cr != 0): BM = 32 / 64 both exact."""
    pos0 = 129  # not a multiple of cr
    q, k, v, pool_idx, indices, bt0 = _make_case(device, R, H, kvh, hd, cr, k_sel, pos0, True, seed = R * 7 + pos0 + H)
    scale = hd ** -0.5
    bt = bt0.unsqueeze(0).expand(R, -1).contiguous()
    ref = qsa_sparse_attend_rows(q, k, v, indices, scale, block_table = bt, page_size = PAGE_SIZE)

    got32 = _union_at(q, k, v, pool_idx, pos0, k_sel, cr, scale, 32, bt0 = bt0)
    got64 = _union_at(q, k, v, pool_idx, pos0, k_sel, cr, scale, 64, bt0 = bt0)
    assert_rel_close(got32, ref, 3e-3, f"paged BM=32 R={R} H={H} hd={hd}")
    assert_rel_close(got64, ref, 3e-3, f"paged BM=64 R={R} H={H} hd={hd}")


@torch.inference_mode()
@pytest.mark.parametrize("H,kvh,hd,cr,k_sel", SHAPES[:3])
def test_rocm_qsa_union_bm32_qc(device, H, kvh, hd, cr, k_sel):
    """Q4 packed K/V with BM = 32: exercises _rot_h32 on the (BM, head_dim / 2) split-D
    half tiles (QCK/QCV > 0) against the row kernel on the same packed pages."""
    R, pos0 = 512, 129
    q, k, v, pool_idx, indices, bt0 = _make_case(device, R, H, kvh, hd, cr, k_sel, pos0, True, seed = 40 + H)
    pages = -(-(pos0 + R) // PAGE_SIZE) + 1
    kv_rows = pages * PAGE_SIZE
    qk, sk, _ = quant_roundtrip(k.view(kv_rows, kvh * hd), 4)
    qv, sv, _ = quant_roundtrip(v.view(kv_rows, kvh * hd), 4)
    qk_p = qk.view(pages, PAGE_SIZE, -1)
    qv_p = qv.view(pages, PAGE_SIZE, -1)
    qc = (sk.view(pages, PAGE_SIZE, -1), sv.view(pages, PAGE_SIZE, -1), 4, 4)

    scale = hd ** -0.5
    bt = bt0.unsqueeze(0).expand(R, -1).contiguous()
    ref = qsa_sparse_attend_rows(
        q, qk_p, qv_p, indices, scale, block_table = bt, page_size = PAGE_SIZE, qc = qc, n_kv_heads = kvh,
    )
    got32 = _union_at(q, qk_p, qv_p, pool_idx, pos0, k_sel, cr, scale, 32, bt0 = bt0, qc = qc, kvh = kvh)
    got64 = _union_at(q, qk_p, qv_p, pool_idx, pos0, k_sel, cr, scale, 64, bt0 = bt0, qc = qc, kvh = kvh)
    got_auto = _union_at(q, qk_p, qv_p, pool_idx, pos0, k_sel, cr, scale, None, bt0 = bt0, qc = qc, kvh = kvh)
    assert _qsa_union_bm(H // kvh, True, is_quant = True) == 32
    assert torch.equal(got_auto, got32), f"qc auto BM=32 diverged from forced 32 (H={H})"
    assert_rel_close(got32, ref, 8e-3, f"qc BM=32 H={H}")
    assert_rel_close(got64, ref, 8e-3, f"qc BM=64 H={H}")


@torch.inference_mode()
def test_rocm_qsa_union_bm32_stage_unique(device):
    """Sysmem-style unique-block staging (stage_unique=True) with BM = 32 stays bit-identical
    to the direct paged read."""
    H, kvh, hd, cr, k_sel = 16, 2, 256, 16, 16
    R, pos0 = 512, 64
    q, k, v, pool_idx, indices, bt0 = _make_case(device, R, H, kvh, hd, cr, k_sel, pos0, True, seed = 4096)
    scale = hd ** -0.5
    got_direct = _union_at(q, k, v, pool_idx, pos0, k_sel, cr, scale, 32, bt0 = bt0)
    got_staged = _union_at(q, k, v, pool_idx, pos0, k_sel, cr, scale, 32, bt0 = bt0, stage_unique = True)
    assert torch.equal(got_direct, got_staged), "stage_unique=True diverged at BM=32"


@pytest.mark.nogpu
def test_rocm_qsa_union_bm_matrix(monkeypatch):
    """_qsa_union_bm's auto/override matrix (ROCm; on CUDA the helper returns 64 always)."""
    from exllamav3.util.backend import ROCM
    if not ROCM:
        pytest.skip("ROCm-only matrix")
    monkeypatch.delenv("EXL3_ROCM_QSA_UNION_BM", raising = False)
    assert _qsa_union_bm(4, False) == 32                     # group <= 8 -> BM=32 (G=8 unchanged)
    assert _qsa_union_bm(8, False) == 32                     # group 8, non-split-D -> BM=32 (G=4)
    assert _qsa_union_bm(8, True) == 32                      # group 8, split-D -> BM=32 (G=4)
    assert _qsa_union_bm(12, True) == 64                     # QFN FP16 group 12 -> keep BM=64 (G=5)
    assert _qsa_union_bm(16, True) == 64                     # FP16 group 16 -> keep BM=64 (G=4)
    assert _qsa_union_bm(12, True, is_quant = True) == 32    # online quant split-D -> BM=32
    assert _qsa_union_bm(16, True, is_quant = True) == 32    # online quant split-D -> BM=32
    assert _qsa_union_bm(12, False, is_quant = True) == 64   # online quant non-split-D -> stay 64
    assert _qsa_union_bm(32, True, is_quant = True) == 64    # 32 // 32 < 2 -> stay 64
    monkeypatch.setenv("EXL3_ROCM_QSA_UNION_BM", "32")
    assert _qsa_union_bm(12, True) == 32                     # forced 32 overrides FP16 group 12
    assert _qsa_union_bm(16, False) == 32                    # forced 32 even without split-D
    assert _qsa_union_bm(32, True) == 64                     # forced 32 falls back where G would be < 2
    monkeypatch.setenv("EXL3_ROCM_QSA_UNION_BM", "64")
    assert _qsa_union_bm(8, True) == 64
    assert _qsa_union_bm(4, False) == 64
    assert _qsa_union_bm(12, True, is_quant = True) == 64
    monkeypatch.setenv("EXL3_ROCM_QSA_UNION_BM", "  ")
    assert _qsa_union_bm(8, True) == 32                      # blank = auto
    assert _qsa_union_bm(12, True) == 64                     # blank = auto
