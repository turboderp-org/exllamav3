"""CPU admission/budget controls; these do not execute the Triton kernels."""
import pytest
import triton

from exllamav3.modules.attention_fn import qsa_triton as qsa

pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize("rows,end", [
    (4096, 524288),
    (4096, 524292),
    (4096, 652412),
    (4096, 1048576),
    (2048, 1048576),
    (2048, 1048580),
])
def test_union_remains_eligible_when_query_rows_can_be_sliced(rows, end):
    assert qsa.qsa_union_eligible(rows, end - rows, 16, 2, 256, 4, 256)


@pytest.mark.parametrize("rows", [256, 257, 511, 512, 1025, 2048, 4096, 8192])
@pytest.mark.parametrize("end", [524288, 524292, 652412, 1048576, 1048580])
@pytest.mark.parametrize("cr", [2, 4, 8, 32])
@pytest.mark.parametrize("qh,kvh", [(16, 2), (24, 2), (64, 2)])
def test_chunk_bitmap_bound_and_exact_row_coverage(rows, end, cr, qh, kvh):
    G = min(8, 64 // (qh // kvh))
    pos0 = end - rows
    chunk = qsa._qsa_union_rows_per_chunk(rows, pos0, cr, G)
    assert 0 < chunk <= rows
    if chunk < rows:
        assert chunk % G == 0
    covered = 0
    for r0 in range(0, rows, chunk):
        count = min(chunk, rows - r0)
        nb = triton.cdiv(pos0 + r0 + count, cr)
        allocated = triton.cdiv(count, G) * triton.cdiv(nb, 4) * 4
        assert allocated <= qsa._QSA_UNION_MAX_BM_BYTES
        assert r0 == covered
        covered += count
    assert covered == rows


@pytest.mark.parametrize("args", [
    (255, 0, 16, 2, 256, 4, 256),
    (4096, 524288, 16, 2, 256, 3, 256),
    (4096, 524288, 16, 2, 256, 64, 256),
    (4096, 524288, 16, 2, 192, 4, 256),
    (4096, 524288, 16, 2, 256, 4, 258),
    (4096, 524288, 128, 2, 256, 4, 256),
])
def test_existing_geometry_exclusions_stay_excluded(args):
    assert not qsa.qsa_union_eligible(*args)


def test_union_disable_is_preserved(monkeypatch):
    monkeypatch.setattr(qsa, "_qsa_union_enable", False)
    assert not qsa.qsa_union_eligible(4096, 524288, 16, 2, 256, 4, 256)


def test_budget_too_small_for_one_group(monkeypatch):
    monkeypatch.setattr(qsa, "_QSA_UNION_MAX_BM_BYTES", 1)
    assert qsa._qsa_union_rows_per_chunk(4096, 524288, 4, 8) == 0
    assert not qsa.qsa_union_eligible(4096, 524288, 16, 2, 256, 4, 256)
