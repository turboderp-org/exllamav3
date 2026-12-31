"""
Tests for the ROCm RDNA3 (gfx11*) and RDNA4 (gfx12*) hipRTC paged attention kernels
(exllamav3/modules/attention_fn/rdna_paged.py):
  - Decode (BC_Attention graphed + eager paged_attn_triton_decode) over 2..8 bit mixed K/V caches
  - Prefill (quantized 2..8 bit AND FP16 caches)
  - Feature switches: sliding window, logit softcap, static per-head sinks, causal=False
  - Unequal-length batches with -1 sentinel trailing block_table entries
  - Determinism repeat checks and strict gating / fallback verification
"""

import pytest
import torch

import exllamav3.modules.attn as attn_mod
from exllamav3.constants import PAGE_SIZE
from exllamav3.modules.attention_fn import rdna_paged, triton_paged
from exllamav3.util import rtc
from testlib import exl3
from testlib.checkpoint import module_config
from testlib.graph import _rfn
from testlib.parity import mutated
from testlib.quant_attention import exact_attention, random_chunk

pytestmark = pytest.mark.rocm_only
MAX_TOKENS = 32768
LIMIT = 2.5e-3
SHAPES = pytest.mark.parametrize("head_dim, n_kv, group, bits", [
    (256, 4, 6, (6, 5)), (256, 4, 6, (8, 8)), (256, 2, 8, (4, 4)), (256, 2, 8, (7, 3)),
    (128, 8, 4, (6, 5)), (128, 8, 4, (5, 2)), (128, 2, 16, (8, 8)), (128, 2, 16, (4, 4)),
])


@pytest.fixture(autouse = True)
def kernels(device, monkeypatch):
    monkeypatch.setattr(rdna_paged, "RDNA_DECODE", True)
    monkeypatch.setattr(rdna_paged, "RDNA_PREFILL", 2)
    monkeypatch.setattr(rdna_paged, "RDNA_FP16_PREFILL", 2)
    monkeypatch.setattr(rdna_paged, "_kernels", {})
    monkeypatch.setattr(rdna_paged, "_failed", False)
    if not rdna_paged.serves_decode(device, 256, 8, 8):
        pytest.skip("needs an RDNA3 (gfx11*) or RDNA4 (gfx12*) device")


def make_attn(tmp_path, device, head_dim, n_kv, group, bits, *, sliding_window = -1, softcap = 0.0, with_sinks = False):
    from exllamav3.cache import CacheLayer_quant
    from exllamav3.modules import Attention, Linear
    hidden, gen, tensors = 1024, exl3.generator(1), {}
    sizes = dict(q_proj = (hidden, n_kv * group * head_dim), k_proj = (hidden, n_kv * head_dim),
                 v_proj = (hidden, n_kv * head_dim), o_proj = (n_kv * group * head_dim, hidden))
    for name, (k, n) in sizes.items():
        tensors |= exl3.checkpoint_tensors(f"attn.{name}", k, n, 4, gen)
    if with_sinks:
        tensors["attn.sinks"] = torch.randn(n_kv * group, generator = gen, dtype = torch.float32) * 2.0
    config = module_config(tensors, tmp_path)
    attn = Attention(
        config, "attn", 0, hidden, head_dim, n_kv * group, n_kv, None,
        sliding_window = sliding_window, logit_softcapping = softcap,
        key_sinks = "sinks" if with_sinks else None,
        **{name: Linear(config, f"attn.{name}", k, n) for name, (k, n) in sizes.items()},
    )
    config.stc.begin_deferred_load()
    attn.load(device)
    config.stc.end_deferred_load()
    config.stc.close()
    layer = CacheLayer_quant(config, attn, cache_id = 0, max_num_tokens = MAX_TOKENS, k_bits = bits[0], v_bits = bits[1])
    layer.alloc(device)
    return attn, layer


def fill(layer, spread, seed):
    torch.cuda.manual_seed_all(seed)
    for t in vars(layer).values():
        if isinstance(t, torch.Tensor):
            t.copy_(torch.rand_like(t) * torch.rand_like(t[:, :1, :1]) * spread) if t.is_floating_point() else t.random_(-2 ** 31, 2 ** 31 - 1)


def step(attn, layer, pages, bsz, q_len, past, spread, repeat = 1, causal = True):
    x = (torch.randn(bsz, q_len, attn.hidden_size, generator = exl3.generator(past + q_len)) * 0.02).half().to(attn.device)
    used = -(-(past + q_len) // PAGE_SIZE)
    lens = torch.tensor([past // (b + 1) for b in range(bsz)], dtype = torch.int32)
    fill(layer, spread, past)
    for _ in range(repeat):
        y = attn.forward(x, dict(
            attn_mode = "flash_attn", cache = layer,
            block_table = pages[: bsz * used].view(bsz, used),
            cache_seqlens = lens, positions = lens.clone(),
            causal = causal, batch_shape = (bsz, MAX_TOKENS // bsz),
        ))
    return y.float().cpu()


def check(out, ref, what):
    err = _rfn(out, ref)
    assert out.isfinite().all() and err < LIMIT, f"{what}: {err:.1e}"
    return err


@SHAPES
@torch.inference_mode()
def test_decode_bc(device, tmp_path, head_dim, n_kv, group, bits):
    attn, layer = make_attn(tmp_path, device, head_dim, n_kv, group, bits)
    pages = torch.randperm(MAX_TOKENS // PAGE_SIZE, device = device, dtype = torch.int32)
    for case in [
        *((1, r, p, s) for r in (1, 2, 4, 5, 8) for p, s in ((1, 0.5), (255, 0.5), (256, 4.0), (9000, 0.01), (9000, 40.0))),
        *((2, r, p, 0.3) for r in (1, 3, 5) for p in (3, 9001)),
    ]:
        with mutated([attn_mod], "_bc_attn_enable", False), mutated([triton_paged], "paged_attn_triton_decode", exact_attention):
            ref = step(attn, layer, pages, *case)
        with mutated([attn_mod], "_bc_attn_enable", True):
            out = step(attn, layer, pages, *case, repeat = 2)
        check(out, ref, case)
    assert len(rdna_paged._kernels) == 6 and None not in rdna_paged._kernels.values()
    attn.unload()


@pytest.mark.parametrize("head_dim, n_kv, group, bits", [(256, 4, 6, (6, 5)), (128, 2, 16, (4, 4))])
@pytest.mark.parametrize("causal, window_size, softcap, sinks", [
    (True, 1024, 0.0, False),
    (True, None, 30.0, False),
    (True, None, 0.0, True),
    (True, 512, 20.0, True),
    (False, None, 0.0, False),
])
@torch.inference_mode()
def test_decode_eager_features(device, head_dim, n_kv, group, bits, causal, window_size, softcap, sinks):
    for bsz, q_len, past in [(1, 1, 4096), (1, 5, 9000), (2, 3, 5000)]:
        chunk = random_chunk(
            device, head_dim, n_kv, group, bits, bsz, q_len, past, 1.0,
            causal = causal, window_size = window_size, softcap = softcap, sinks = sinks,
        )
        out = triton_paged.paged_attn_triton_decode(**chunk).float()
        ref = exact_attention(**chunk).float()
        check(out, ref, (head_dim, causal, window_size, softcap, sinks, bsz, q_len, past))
    assert len(rdna_paged._kernels) > 0 and None not in rdna_paged._kernels.values()


@SHAPES
@torch.inference_mode()
def test_prefill_quant(device, monkeypatch, head_dim, n_kv, group, bits):
    for window in (16, triton_paged._qc_staging_pages):
        monkeypatch.setattr(triton_paged, "_qc_staging_pages", window)
        for case in [
            (1, 17, 600, 1.0), (1, 40, 5000, 1.0), (1, 100, 8192, 4.0),
            (1, 300, 4095, 0.01), (1, 700, 9001, 1.0), (1, 700, 9001, 40.0),
            (2, 33, 9000, 1.0), (2, 300, 8300, 4.0),
        ]:
            chunk = random_chunk(device, head_dim, n_kv, group, bits, *case, sentinel_unused_pages = (case[0] > 1))
            check(triton_paged.paged_attn_triton_prefill(**chunk).float(), exact_attention(**chunk).float(), (window, *case))
    assert len(rdna_paged._kernels) == 1 and None not in rdna_paged._kernels.values()


@pytest.mark.parametrize("head_dim, n_kv, group", [(256, 4, 6), (128, 8, 4)])
@pytest.mark.parametrize("append_kv", [False, True])
@torch.inference_mode()
def test_prefill_fp16(device, monkeypatch, head_dim, n_kv, group, append_kv):
    monkeypatch.setattr(triton_paged, "_qc_staging_pages", 16)
    for case in [(1, 40, 2000, 1.0), (1, 300, 6000, 1.0), (2, 100, 5000, 1.0)]:
        chunk = random_chunk(
            device, head_dim, n_kv, group, None, *case,
            sentinel_unused_pages = (case[0] > 1), append_fp16_kv = append_kv,
        )
        ref = exact_attention(**chunk).float()
        out = triton_paged.paged_attn_triton_prefill(**chunk).float()
        check(out, ref, ("fp16", head_dim, append_kv, case))
    assert len(rdna_paged._kernels) > 0 and None not in rdna_paged._kernels.values()


@pytest.mark.parametrize("bits", [(6, 5), None])
@pytest.mark.parametrize("causal, window_size, softcap, sinks", [
    (True, 1024, 0.0, False),
    (True, None, 30.0, False),
    (True, None, 0.0, True),
    (True, 768, 20.0, True),
    (False, None, 0.0, False),
])
@torch.inference_mode()
def test_prefill_features(device, monkeypatch, bits, causal, window_size, softcap, sinks):
    monkeypatch.setattr(triton_paged, "_qc_staging_pages", 16)
    for bsz, q_len, past in [(1, 100, 5000), (2, 300, 6000)]:
        chunk = random_chunk(
            device, 256, 4, 6, bits, bsz, q_len, past, 1.0,
            causal = causal, window_size = window_size, softcap = softcap, sinks = sinks,
            sentinel_unused_pages = (bsz > 1),
        )
        ref = exact_attention(**chunk).float()
        out = triton_paged.paged_attn_triton_prefill(**chunk).float()
        check(out, ref, (bits, causal, window_size, softcap, sinks, bsz, q_len, past))
    assert len(rdna_paged._kernels) > 0 and None not in rdna_paged._kernels.values()


@torch.inference_mode()
def test_prefill_repeats(device):
    for q_len, past, repeat in ((17, 9000, 150), (60, 20000, 60), (300, 9000, 60)):
        chunk = random_chunk(device, 256, 4, 6, (6, 5), 1, q_len, past, 1.0)
        first = triton_paged.paged_attn_triton_prefill(**chunk).clone()
        differ = sum(((triton_paged.paged_attn_triton_prefill(**chunk) != first).any() for _ in range(repeat)), torch.zeros((), device = device))
        assert not differ, f"{q_len} new tokens after {past}: {int(differ)} of {repeat} runs differ"


@torch.inference_mode()
def test_gating_and_fallbacks(device, monkeypatch):
    chunk = random_chunk(device, 128, 2, 4, (6, 5), 1, 300, 3000, 0.5)
    triton_paged.paged_attn_triton_prefill(**{**chunk, "window_size": (1024, 64), "causal": False})
    with mutated([triton_paged], "_qc_staging", 0):
        triton_paged.paged_attn_triton_prefill(**chunk)
    check(triton_paged.paged_attn_triton_prefill(**random_chunk(device, 128, 2, 4, (6, 5), 1, 300, 200, 0.5)).float(),
          exact_attention(**random_chunk(device, 128, 2, 4, (6, 5), 1, 300, 200, 0.5)).float(), "short")
    assert not rdna_paged._kernels

    monkeypatch.setattr(rdna_paged, "RDNA_PREFILL", 1)
    monkeypatch.setattr(rdna_paged, "RDNA_FP16_PREFILL", 1)
    if rdna_paged._rdna_gen(device) < 12:
        assert rdna_paged.serves_prefill(device, 256, 6, 5, q_len = 128)
        assert not rdna_paged.serves_prefill(device, 256, 6, 5, q_len = 512)
        assert not rdna_paged.serves_prefill(device, 128, 6, 5, q_len = 128)
        assert not rdna_paged.serves_prefill(device, 256, 0, 0, q_len = 512)
    else:
        assert rdna_paged.serves_prefill(device, 256, 6, 5, q_len = 512)
        assert rdna_paged.serves_prefill(device, 128, 6, 5, q_len = 512)
        assert rdna_paged.serves_prefill(device, 256, 0, 0, q_len = 512)
        assert not rdna_paged.serves_prefill(device, 128, 0, 0, q_len = 512)
    monkeypatch.setattr(rdna_paged, "RDNA_PREFILL", 2)
    monkeypatch.setattr(rdna_paged, "RDNA_FP16_PREFILL", 2)

    orig_compile = rtc.compile_files
    def fail_rdna(paths, *a, **kw):
        if any("attn_" in str(p) for p in paths):
            raise RuntimeError("no compiler")
        return orig_compile(paths, *a, **kw)
    monkeypatch.setattr(rtc, "compile_files", fail_rdna)
    check(triton_paged.paged_attn_triton_prefill(**chunk).float(), exact_attention(**chunk).float(), "fallback")
    assert rdna_paged._failed
