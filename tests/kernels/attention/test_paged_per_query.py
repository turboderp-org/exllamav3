"""
Per-query logit terms of the paged attention kernels (AttnArgs.per_query): a relative position bias on the nearest
keys, rel[batch, query, head, d] for the key d positions back, and one sink logit per (batch, query, head). The
decode and prefill kernels, over an fp16 paged cache and cache-less, with and without a sliding window and in the
split and unsplit forms, must match the plain fp32 reference (torch.attn_reference) that defines both terms. The
terms are large against the dot products here, so a wrong distance, row or head shows up at once.
"""
import pytest
import torch

from exllamav3.modules.attention_fn.torch import attn_reference
from exllamav3.modules.attention_fn.triton_paged import paged_attn_triton_decode, paged_attn_triton_prefill

PAGE = 256


def make_case(device, bsz, q_len, past, n_kv, group, head_dim, extent, seed):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    def rnd(*shape, scale = 1.0):
        return (torch.randn(shape, generator = g) * scale).to(device)
    n_q = n_kv * group
    total = past + q_len
    k_all = rnd(bsz, total, n_kv, head_dim, scale = 0.5).half()
    v_all = rnd(bsz, total, n_kv, head_dim).half()
    q = rnd(bsz, q_len, n_q, head_dim, scale = 0.5).half()
    rel = rnd(bsz, q_len, n_q, extent, scale = 3.0).half() if extent else None
    sinks = rnd(bsz, q_len, n_q, scale = 2.0).float()
    return q, k_all, v_all, rel, sinks


def paged(k_all, v_all, past, q_len):
    """The past rows in a paged cache with room for the new ones, pages of the batch rows interleaved"""
    bsz, total, n_kv, head_dim = k_all.shape
    pps = -(-total // PAGE)
    kc = torch.zeros((bsz * pps, PAGE, n_kv, head_dim), dtype = torch.half, device = k_all.device)
    vc = torch.zeros_like(kc)
    bt = torch.empty((bsz, pps), dtype = torch.int32, device = k_all.device)
    for b in range(bsz):
        for p in range(pps):
            phys = p * bsz + b
            bt[b, p] = phys
            a, e = p * PAGE, min((p + 1) * PAGE, past)
            if e > a:
                kc[phys, : e - a] = k_all[b, a : e]
                vc[phys, : e - a] = v_all[b, a : e]
    seqlens = torch.full((bsz,), past, dtype = torch.int32, device = k_all.device)
    return kc, vc, bt, seqlens


def close(o, ref):
    err = (o.float() - ref.float()).norm() / ref.float().norm()
    assert err < 2e-3, f"relative error {err:.4f}"


@pytest.mark.parametrize("window", [-1, 300])
@pytest.mark.parametrize("extent", [0, 64, 400])
@pytest.mark.parametrize("q_len", [1, 5])
@pytest.mark.parametrize("num_splits", [1, 8])
@torch.inference_mode()
def test_decode(device, window, extent, q_len, num_splits):
    bsz, past, n_kv, group, hd = 2, 700, 2, 3, 128
    q, k_all, v_all, rel, sinks = make_case(device, bsz, q_len, past, n_kv, group, hd, extent, 1 + q_len + extent)
    ref = attn_reference(q, k_all, v_all, hd ** -0.5, True, window, sinks, rel)
    kc, vc, bt, seqlens = paged(k_all, v_all, past, q_len)
    o = paged_attn_triton_decode(
        q, k_all[:, past:].contiguous(), v_all[:, past:].contiguous(), kc, vc, bt, seqlens,
        causal = True, window_size = (window, 0) if window >= 0 else None,
        sinks = sinks, rel_bias = rel, num_splits = num_splits,
    )
    close(o, ref)


@pytest.mark.parametrize("window", [-1, 300])
@pytest.mark.parametrize("extent", [0, 64, 400])
@pytest.mark.parametrize("past", [0, 700])
@pytest.mark.parametrize("append", [True, False])
@torch.inference_mode()
def test_prefill(device, window, extent, past, append):
    bsz, q_len, n_kv, group, hd = 2, 333, 2, 3, 128
    q, k_all, v_all, rel, sinks = make_case(device, bsz, q_len, past, n_kv, group, hd, extent, 7 + extent + past)
    ref = attn_reference(q, k_all, v_all, hd ** -0.5, True, window, sinks, rel)
    kc, vc, bt, seqlens = paged(k_all, v_all, past, q_len)
    k_new, v_new = k_all[:, past:].contiguous(), v_all[:, past:].contiguous()
    kw = dict(causal = True, window_size = (window, 0) if window >= 0 else None, sinks = sinks, rel_bias = rel)
    if append:
        # new rows appended to the cache, then attended from it
        o = paged_attn_triton_prefill(q, k_new, v_new, kc, vc, bt, seqlens, **kw)
    else:
        # new rows read straight from the projection output (the sliding-window module's form)
        o = paged_attn_triton_prefill(q, None, None, kc, vc, bt, seqlens, k_new = k_new, v_new = v_new, **kw)
    close(o, ref)


@pytest.mark.parametrize("window", [-1, 300])
@pytest.mark.parametrize("q_len", [40, 700])
@torch.inference_mode()
def test_no_cache(device, window, q_len):
    bsz, n_kv, group, hd, extent = 2, 2, 3, 128, 400
    q, k_all, v_all, rel, sinks = make_case(device, bsz, q_len, 0, n_kv, group, hd, extent, 11 + q_len)
    ref = attn_reference(q, k_all, v_all, hd ** -0.5, True, window, sinks, rel)
    o = paged_attn_triton_prefill(
        q, None, None, None, None, None, None, causal = True,
        window_size = (window, window) if window >= 0 else None,
        sinks = sinks, rel_bias = rel, k_new = k_all, v_new = v_all,
    )
    close(o, ref)


@torch.inference_mode()
def test_head_sinks_unchanged(device):
    """Per-head sinks through the same wrappers still take the original kernels"""
    bsz, q_len, past, n_kv, group, hd = 1, 3, 500, 2, 2, 128
    q, k_all, v_all, _, _ = make_case(device, bsz, q_len, past, n_kv, group, hd, 0, 3)
    sinks = torch.linspace(-1.0, 1.0, n_kv * group, device = device)
    ref = attn_reference(q, k_all, v_all, hd ** -0.5, True, -1, sinks, None)
    kc, vc, bt, seqlens = paged(k_all, v_all, past, q_len)
    o = paged_attn_triton_decode(
        q, k_all[:, past:].contiguous(), v_all[:, past:].contiguous(), kc, vc, bt, seqlens,
        causal = True, sinks = sinks,
    )
    close(o, ref)


def make_factored_case(device, bsz, q_len, past, n_kv, group, head_dim, d_rel, extent, seed):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    def rnd(*shape, scale = 1.0):
        return (torch.randn(shape, generator = g) * scale).to(device)
    n_q = n_kv * group
    total = past + q_len
    k_all = rnd(bsz, total, n_kv, head_dim, scale = 0.5).half()
    v_all = rnd(bsz, total, n_kv, head_dim).half()
    q = rnd(bsz, q_len, n_q, head_dim, scale = 0.5).half()
    r_states = rnd(bsz, q_len, n_q, d_rel, scale = 0.8).half()
    bank_half = rnd(d_rel, extent, scale = 0.8).half()
    bank_rev = bank_half.flip(-1).contiguous()
    sinks = rnd(bsz, q_len, n_q, scale = 2.0).float()
    return q, k_all, v_all, (r_states, bank_half, bank_rev), sinks


@pytest.mark.parametrize("window", [-1, 300])
@pytest.mark.parametrize("d_rel", [16, 24])
@pytest.mark.parametrize("extent", [64, 400])
@pytest.mark.parametrize("q_len", [1, 5, 8])
@pytest.mark.parametrize("num_splits", [1, 8])
@torch.inference_mode()
def test_decode_factored(device, window, d_rel, extent, q_len, num_splits):
    bsz, past, n_kv, group, hd = 2, 700, 2, 3, 128
    q, k_all, v_all, rel_f, sinks = make_factored_case(
        device, bsz, q_len, past, n_kv, group, hd, d_rel, extent, 101 + q_len + extent + d_rel,
    )
    ref = attn_reference(q, k_all, v_all, hd ** -0.5, True, window, sinks, rel_f)
    kc, vc, bt, seqlens = paged(k_all, v_all, past, q_len)
    o = paged_attn_triton_decode(
        q, k_all[:, past:].contiguous(), v_all[:, past:].contiguous(), kc, vc, bt, seqlens,
        causal = True, window_size = (window, 0) if window >= 0 else None,
        sinks = sinks, rel_bias = rel_f, num_splits = num_splits,
    )
    close(o, ref)


@pytest.mark.parametrize("window", [-1, 300])
@pytest.mark.parametrize("d_rel", [16, 24])
@pytest.mark.parametrize("extent", [64, 400])
@pytest.mark.parametrize("past", [0, 700])
@pytest.mark.parametrize("append", [True, False])
@torch.inference_mode()
def test_prefill_factored(device, window, d_rel, extent, past, append):
    bsz, q_len, n_kv, group, hd = 2, 333, 2, 3, 128
    q, k_all, v_all, rel_f, sinks = make_factored_case(
        device, bsz, q_len, past, n_kv, group, hd, d_rel, extent, 207 + extent + past + d_rel,
    )
    ref = attn_reference(q, k_all, v_all, hd ** -0.5, True, window, sinks, rel_f)
    kc, vc, bt, seqlens = paged(k_all, v_all, past, q_len)
    k_new, v_new = k_all[:, past:].contiguous(), v_all[:, past:].contiguous()
    kw = dict(causal = True, window_size = (window, 0) if window >= 0 else None, sinks = sinks, rel_bias = rel_f)
    if append:
        o = paged_attn_triton_prefill(q, k_new, v_new, kc, vc, bt, seqlens, **kw)
    else:
        o = paged_attn_triton_prefill(q, None, None, kc, vc, bt, seqlens, k_new = k_new, v_new = v_new, **kw)
    close(o, ref)


@pytest.mark.parametrize("window", [-1, 300])
@pytest.mark.parametrize("q_len", [40, 700])
@torch.inference_mode()
def test_no_cache_factored(device, window, q_len):
    bsz, n_kv, group, hd, d_rel, extent = 2, 2, 3, 128, 16, 400
    q, k_all, v_all, rel_f, sinks = make_factored_case(
        device, bsz, q_len, 0, n_kv, group, hd, d_rel, extent, 311 + q_len,
    )
    ref = attn_reference(q, k_all, v_all, hd ** -0.5, True, window, sinks, rel_f)
    o = paged_attn_triton_prefill(
        q, None, None, None, None, None, None, causal = True,
        window_size = (window, 0) if window >= 0 else None,
        sinks = sinks, rel_bias = rel_f, k_new = k_all, v_new = v_all,
    )
    close(o, ref)
