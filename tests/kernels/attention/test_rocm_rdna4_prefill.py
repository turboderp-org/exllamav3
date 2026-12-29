"""
The RDNA4 HIP kernels for prefill attention over a quantized K/V cache (rocm/attn_prefill_rdna4.cuh), through
paged_attn_triton_prefill, against the same attention computed in fp64 from the unpacked cache.
"""
import pytest
import torch

from exllamav3.modules.attention_fn import rdna4_prefill, triton_paged
from testlib.graph import _rfn
from testlib.parity import mutated
from testlib.quant_attention import exact_attention, random_chunk

pytestmark = pytest.mark.rocm_only
LIMIT = 2.5e-3  # relative error of the output: q, K, V, the weights and the output are all rounded to fp16


@pytest.fixture(autouse = True)
def kernels(device, monkeypatch):
    monkeypatch.setattr(rdna4_prefill, "_kernels", {})
    if not rdna4_prefill.serves(device, 256, 8, 8):
        pytest.skip("needs an RDNA4 device")


def error(chunk):
    out = triton_paged.paged_attn_triton_prefill(**chunk).float()
    return _rfn(out, exact_attention(**chunk).float()) if out.isfinite().all() else float("inf")


@pytest.mark.parametrize("head_dim, n_kv, group, bits", [
    (256, 4, 6, (6, 5)), (256, 4, 6, (8, 8)), (256, 2, 8, (4, 4)), (256, 2, 8, (7, 3)),
    (128, 8, 4, (6, 5)), (128, 8, 4, (5, 2)), (128, 2, 16, (8, 8)), (128, 2, 16, (4, 4)),
])
@torch.inference_mode()
def test_prefill(device, monkeypatch, head_dim, n_kv, group, bits):
    errs = []
    for window in (16, triton_paged._qc_staging_pages):     # a small one: most of the partials carry over from window to window
        monkeypatch.setattr(triton_paged, "_qc_staging_pages", window)
        for case in [
            (1, 17, 600, 1.0), (1, 40, 5000, 1.0), (1, 100, 8192, 4.0), (1, 300, 4095, 0.01), (1, 700, 9001, 1.0), (1, 700, 9001, 40.0),
            (2, 33, 9000, 1.0), (2, 300, 8300, 4.0),
        ]:
            errs.append(error(random_chunk(device, head_dim, n_kv, group, bits, *case)))
            assert errs[-1] < LIMIT, f"window {window}, (bsz, q_len, past, spread) {case}: {errs[-1]:.1e}"
    assert len(rdna4_prefill._kernels) == 1 and None not in rdna4_prefill._kernels.values()
    print(f"largest error {max(errs):.1e}")


@torch.inference_mode()
def test_prefill_repeats(device):
    """The same chunk gives the same bits every time: a race would show here long before it exceeds LIMIT"""
    for q_len, past, repeat in ((17, 9000, 200), (60, 30000, 80), (300, 9000, 80), (1500, 9000, 20)):
        chunk = random_chunk(device, 256, 4, 6, (6, 5), 1, q_len, past, 1.0)
        first = triton_paged.paged_attn_triton_prefill(**chunk).clone()
        differ = sum(((triton_paged.paged_attn_triton_prefill(**chunk) != first).any() for _ in range(repeat)), torch.zeros((), device = device))
        assert not differ, f"{q_len} new tokens after {past}: {int(differ)} of {repeat} runs differ"


@torch.inference_mode()
def test_prefill_falls_back(device, monkeypatch):
    """Chunks the kernels do not cover, and all of them if they cannot be built, are left to Triton"""
    chunk = random_chunk(device, 128, 2, 4, (6, 5), 1, 300, 3000, 0.5)
    triton_paged.paged_attn_triton_prefill(**chunk, window_size = 1024)
    with mutated([triton_paged], "_qc_staging", 0):
        triton_paged.paged_attn_triton_prefill(**chunk)
    assert error(random_chunk(device, 128, 2, 4, (6, 5), 1, 300, 200, 0.5)) < LIMIT
    assert not rdna4_prefill._kernels
    monkeypatch.setattr(rdna4_prefill, "compile_image", lambda *_: (_ for _ in ()).throw(RuntimeError("no compiler")))
    assert error(chunk) < LIMIT
    assert list(rdna4_prefill._kernels.values()) == [None]
