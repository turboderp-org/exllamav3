"""
Tests for direct NVLink / CUDA IPC P2P all-reduce (pg_all_reduce_p2p) and multi-block fused
all-reduce + residual add + RMSNorm (pg_all_reduce_p2p_resid_rmsnorm), across both
TPBackendNative and TPBackendNCCL.

Verifies:
1. Auto-enable on P2P-capable GPU pairs (e.g. NVLink) and clean fallback when EXL3_TP_P2P_AR=0
   or when the device mesh lacks full peer access.
2. Bit-identical outputs across ranks and exact reference match for single-block decode (M=1),
   multi-block DFlash-2 verify (M=16, dim=6656 = 213 KB), tree verify (M=32 = 426 KB), and
   multi-MB chunked prefill (M=512, dim=6656 = 6.8 MB wrapping the 8-slot ring).
3. Back-to-back mixed contributor masks ([False, True] -> [True, True] -> [True, False]) to
   confirm per-slot signal isolation prevents stale contributor bits.
4. TPBackendNCCL integration: exposes P2P direct/fused AR + _defer_collect for <= 512 KB while
   preserving NCCL for multi-MB prefill tensors.
"""

import os
import pickle
import subprocess
import sys
import tempfile
import types
import uuid as uuid_mod
import zlib

import pytest
import torch

from testlib.tp_native import run_ranks


def _seed(tag: str, rank: int) -> int:
    return zlib.crc32(f"{tag}/{rank}".encode())


def _wire_ref_sum(partials_cpu: list[torch.Tensor], contrib: list[bool], dtype: torch.dtype) -> torch.Tensor:
    """Reference matching the kernel's bf16-wire (for fp32/bf16) or fp16-wire (for fp16) sum."""
    acc = None
    for r, (t, c) in enumerate(zip(partials_cpu, contrib)):
        if not c:
            continue
        if dtype == torch.half:
            v = t.half().float()
        else:
            # Round-to-nearest-up bf16 matching ((u + 0x8000) & 0xffff0000)
            u = t.float().view(torch.int32).to(torch.int64) & 0xffffffff
            u = ((u + 0x8000) & 0xffff0000).to(torch.int32)
            v = u.view(torch.float32)
        acc = v if acc is None else (acc + v)
    if acc is None:
        return torch.zeros_like(partials_cpu[0])
    if dtype == torch.half:
        return acc.half()
    u = acc.view(torch.int32).to(torch.int64) & 0xffffffff
    u = ((u + 0x8000) & 0xffff0000).to(torch.int32)
    out_f = u.view(torch.float32)
    return out_f if dtype == torch.float else out_f.bfloat16()


def _check_p2p_status(ctx):
    return {
        "p2p_enabled": bool(ctx.backend.p2p_enabled),
        "direct_max_wire": int(ctx.backend.direct_max_wire),
        "rank": ctx.rank,
        "device": ctx.device,
    }


def _run_ar_suite(ctx, cases):
    out = []
    for c in cases:
        rows, dim, dt = c["rows"], c["dim"], c["dtype"]
        g = torch.Generator().manual_seed(_seed(c["id"], ctx.rank))
        if c["contrib"][ctx.rank]:
            x = (torch.randn(rows, dim, generator = g) * 0.5).to(dt).to(ctx.device)
        else:
            x = torch.full((rows, dim), float("nan"), dtype = dt, device = ctx.device)
        orig = x.cpu().clone()
        ctx.backend.all_reduce(x, c["contrib"][ctx.rank])
        torch.cuda.synchronize(ctx.device)
        out.append((orig, x.cpu()))
    return {
        "p2p_enabled": bool(ctx.backend.p2p_enabled),
        "stage": int(ctx.backend.p2p_stage),
        "results": out,
    }


def _run_fused_suite(ctx, cases):
    from exllamav3.ext import exllamav3_ext as ext

    out = []
    for c in cases:
        rows, dim = c["rows"], c["dim"]
        g_p = torch.Generator().manual_seed(_seed(c["id"] + ":p", ctx.rank))
        if c["contrib"][ctx.rank]:
            partial = (torch.randn(rows, dim, generator = g_p) * 0.5).to(c["py_dtype"]).to(ctx.device)
        else:
            partial = torch.full((rows, dim), float("nan"), dtype = c["py_dtype"], device = ctx.device)

        g_x = torch.Generator().manual_seed(_seed(c["id"] + ":x", 0))
        residual = (torch.randn(rows, dim, generator = g_x) * 0.5).to(c["res_dtype"]).to(ctx.device)

        w = None
        if c["w_dtype"] is not None:
            g_w = torch.Generator().manual_seed(_seed(c["id"] + ":w", 0))
            w = (torch.randn(dim, generator = g_w) * 0.25 + 1.0).to(c["w_dtype"]).to(ctx.device)

        partial_ref = partial.clone()
        residual_ref = residual.clone()
        norm = types.SimpleNamespace(
            weight = w,
            rms_norm_eps = c["eps"],
            constant_bias = c["bias"],
            constant_scale = c["scale"],
        )

        y_fused = ctx.backend.all_reduce_resid_rmsnorm(
            partial, residual, norm, c["contrib"][ctx.rank], out_dtype = c["out_dtype"]
        )

        ctx.backend.all_reduce(partial_ref, c["contrib"][ctx.rank])
        if c["out_dtype"] == torch.float:
            residual_ref.add_(partial_ref.to(residual_ref.dtype))
            rf = residual_ref.float()
            rmf = torch.rsqrt(rf.pow(2).mean(dim = -1, keepdim = True) + c["eps"]) * c["scale"]
            y_ref = rf * rmf
            if w is not None:
                y_ref = y_ref * (w.float() + c["bias"])
        else:
            if partial_ref.dtype == torch.bfloat16:
                partial_ref = partial_ref.float()
            y_ref = torch.empty_like(partial_ref, dtype = c["out_dtype"])
            ext.rms_norm_res_in(
                partial_ref, w, y_ref, residual_ref, c["eps"], c["bias"], c["scale"]
            )

        torch.cuda.synchronize(ctx.device)
        out.append((residual.cpu(), y_fused.cpu(), residual_ref.cpu(), y_ref.cpu()))

    return {
        "p2p_enabled": bool(ctx.backend.p2p_enabled),
        "results": out,
    }


def _has_p2p_pair(d0: int, d1: int) -> bool:
    from exllamav3.ext import exllamav3_ext as ext
    return (
        bool(getattr(ext, "HAS_TP_P2P_AR", False))
        and torch.cuda.device_count() >= 2
        and torch.cuda.can_device_access_peer(d0, d1)
        and torch.cuda.can_device_access_peer(d1, d0)
    )


@pytest.mark.multi_gpu(2)
def test_p2p_status_and_disable_env(devices):
    pair = [d.index for d in devices[:2]]
    res_on = run_ranks(_check_p2p_status, pair)
    if _has_p2p_pair(pair[0], pair[1]):
        for r in res_on:
            assert r["p2p_enabled"] is True
            assert r["direct_max_wire"] == 512 * 1024
    else:
        for r in res_on:
            assert r["p2p_enabled"] is False

    res_off = run_ranks(_check_p2p_status, pair, env = {"EXL3_TP_P2P_AR": "0"})
    for r in res_off:
        assert r["p2p_enabled"] is False
        assert r["direct_max_wire"] == 128 * 1024

    res_no_direct = run_ranks(_check_p2p_status, pair, env = {"EXL3_TP_DIRECT_AR": "0"})
    for r in res_no_direct:
        assert r["p2p_enabled"] is False
        assert r["direct_max_wire"] == 0

    res_no_p2p_copy = run_ranks(_check_p2p_status, pair, env = {"EXLLAMA_NO_P2P_COPY": "1"})
    for r in res_no_p2p_copy:
        assert r["p2p_enabled"] is False
        assert r["direct_max_wire"] == 128 * 1024


def _run_fp16_no_wire_fallback(ctx):
    # With EXL3_TP_NO_FP16_WIRE=1, fp16 payloads must bypass P2P (and SHM direct) and route through
    # pg_all_reduce_cpu on the bf16 wire, while fp32 payloads still use P2P.
    g = torch.Generator().manual_seed(_seed("no_fp16_wire", ctx.rank))
    h = (torch.randn(4, 256, generator = g) * 0.5).half().to(ctx.device)
    st0 = ctx.backend.p2p_stage
    assert not ctx.backend._can_p2p_all_reduce(h)
    ctx.backend.all_reduce(h, True)
    st1 = ctx.backend.p2p_stage
    assert st1 == st0, "fp16 with EXL3_TP_NO_FP16_WIRE=1 should not advance p2p_stage"
    # Misaligned and non-contiguous views must also be declined by P2P/direct guards
    base = torch.zeros(32, dtype = torch.float32, device = ctx.device)
    misaligned = base[1:9]
    non_contig = base.view(4, 8).transpose(0, 1)
    assert not ctx.backend._can_p2p_all_reduce(misaligned)
    assert not ctx.backend.can_direct_all_reduce(misaligned)
    assert not ctx.backend._can_p2p_all_reduce(non_contig)
    assert not ctx.backend.supports_fused_ar_post_rmsnorm(misaligned.view(1, 8))
    torch.cuda.synchronize(ctx.device)
    return h.cpu()


@pytest.mark.multi_gpu(2)
def test_p2p_guards_and_fallback_paths(device, devices):
    from exllamav3.modules.rmsnorm import RMSNorm
    from exllamav3.modules.transformer import _can_fuse_ar_norm

    pair = [d.index for d in devices[:2]]
    out = run_ranks(_run_fp16_no_wire_fallback, pair, env = {"EXL3_TP_NO_FP16_WIRE": "1"})
    assert torch.equal(out[0].view(torch.uint8), out[1].view(torch.uint8))

    # Verify _can_fuse_ar_norm cleanly declines non-standard norm configurations (falls back to unfused)
    def make_norm(w, **kw):
        n = RMSNorm(None, "test.norm", 1e-6, **kw)
        n.weight = w
        return n

    w_ok = torch.ones(64, dtype = torch.half, device = device)
    assert _can_fuse_ar_norm(make_norm(w_ok), {})
    assert _can_fuse_ar_norm(make_norm(None, unweighted = True), {})
    assert not _can_fuse_ar_norm(make_norm(w_ok.float()), {})                    # fp32 weight
    assert not _can_fuse_ar_norm(make_norm(w_ok[1:33]), {})                      # misaligned weight
    assert not _can_fuse_ar_norm(make_norm(w_ok, span_heads = True), {})
    assert not _can_fuse_ar_norm(make_norm(w_ok, groups = 2), {})
    assert not _can_fuse_ar_norm(make_norm(w_ok, skip_mm_embeddings = True), {})
    assert not _can_fuse_ar_norm(make_norm(w_ok), {"export_state_norm_keys": {"test.norm"}})
    assert not _can_fuse_ar_norm(None, {})


@pytest.mark.multi_gpu(3)
def test_p2p_partial_mesh_falls_back_3gpu(devices):
    from exllamav3.ext import exllamav3_ext as ext
    # If any pair lacks peer access (e.g. 2 NVLink GPUs + 1 PCIe GPU), P2P must cleanly
    # fall back on all ranks without allocating peer arenas or crashing.
    trio = [d.index for d in devices[:3]]
    res = run_ranks(_check_p2p_status, trio)
    full_mesh = bool(getattr(ext, "HAS_TP_P2P_AR", False)) and all(
        torch.cuda.can_device_access_peer(a, b)
        for a in trio for b in trio if a != b
    )
    for r in res:
        assert r["p2p_enabled"] is full_mesh


@pytest.mark.cuda_only
def test_p2p_host_checks_and_sticky_timeout(device):
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.model.model_tp_backend import TPBackendNative

    if not getattr(ext, "HAS_TP_P2P_AR", False):
        pytest.skip("HAS_TP_P2P_AR is False on this build")

    d = device.index
    b = TPBackendNative(d, [d], d, "", master = True, uuid = "exl3t_" + uuid_mod.uuid4().hex[:16])
    try:
        t16 = torch.zeros(2, 16, dtype = torch.float32, device = device)
        rx = torch.zeros_like(t16)
        yn = torch.zeros(2, 16, dtype = torch.half, device = device)
        w = torch.ones(16, dtype = torch.half, device = device)
        p_fake = t16.data_ptr()

        # Rejected inputs raise before launch
        with pytest.raises(RuntimeError, match = "multiple of 8"):
            ext.pg_all_reduce_p2p(b.ptr_g, b.dev_g, 2, 0, d, torch.zeros(12, dtype = torch.half, device = device), True, p_fake, p_fake, 0, 0, 0, b.abort_flag)
        with pytest.raises(RuntimeError, match = "16-byte aligned"):
            ext.pg_all_reduce_p2p(b.ptr_g, b.dev_g, 2, 0, d, torch.zeros(16, dtype = torch.float32, device = device)[1:9], True, p_fake, p_fake, 0, 0, 0, b.abort_flag)
        with pytest.raises(RuntimeError, match = "unsupported world_size"):
            ext.pg_all_reduce_p2p(b.ptr_g, b.dev_g, 1, 0, d, t16, True, p_fake, 0, 0, 0, 0, b.abort_flag)
        with pytest.raises(RuntimeError, match = "null peer pointer"):
            ext.pg_all_reduce_p2p(b.ptr_g, b.dev_g, 2, 0, d, t16, True, p_fake, 0, 0, 0, 0, b.abort_flag)
        with pytest.raises(RuntimeError, match = "Unknown dtype"):
            ext.pg_all_reduce_p2p(b.ptr_g, b.dev_g, 2, 0, d, torch.zeros(16, dtype = torch.int32, device = device), True, p_fake, p_fake, 0, 0, 0, b.abort_flag)
        with pytest.raises(RuntimeError, match = "exceeds slot size"):
            big = torch.zeros(64, 6656, dtype = torch.half, device = device)
            ext.pg_all_reduce_p2p_resid_rmsnorm(b.ptr_g, b.dev_g, 2, 0, d, big, big, None, big, 1e-6, 0.0, 1.0, True, p_fake, p_fake, 0, 0, 0, b.abort_flag)
        with pytest.raises(RuntimeError, match = "norm_w length mismatch"):
            ext.pg_all_reduce_p2p_post_rmsnorm(b.ptr_g, b.dev_g, 2, 0, d, t16, rx, torch.ones(8, dtype = torch.half, device = device), 1e-6, 0.0, 1.0, None, None, 1e-6, 0.0, 1.0, True, p_fake, p_fake, 0, 0, 0, b.abort_flag)

        # Sticky timeout raises before launch across all three P2P entry points
        sync_timeout = b.tensor_g[:4].view(torch.int32)
        sync_timeout[0] = 1
        try:
            with pytest.raises(RuntimeError, match = "Synchronization timeout"):
                ext.pg_all_reduce_p2p(b.ptr_g, b.dev_g, 2, 0, d, t16, True, p_fake, p_fake, 0, 0, 0, b.abort_flag)
            with pytest.raises(RuntimeError, match = "Synchronization timeout"):
                ext.pg_all_reduce_p2p_resid_rmsnorm(b.ptr_g, b.dev_g, 2, 0, d, t16, rx, w, yn, 1e-6, 0.0, 1.0, True, p_fake, p_fake, 0, 0, 0, b.abort_flag)
            with pytest.raises(RuntimeError, match = "Synchronization timeout"):
                ext.pg_all_reduce_p2p_post_rmsnorm(b.ptr_g, b.dev_g, 2, 0, d, t16, rx, w, 1e-6, 0.0, 1.0, w, yn, 1e-6, 0.0, 1.0, True, p_fake, p_fake, 0, 0, 0, b.abort_flag)
        finally:
            sync_timeout[0] = 0
        assert b.abort_flag.item() == 0
    finally:
        torch.cuda.synchronize(device)
        b.close()


@pytest.mark.cuda_only
@pytest.mark.multi_gpu(2)
def test_p2p_all_reduce_decode_dflash_and_chunked_prefill(devices):
    pair = [d.index for d in devices[:2]]
    if not _has_p2p_pair(pair[0], pair[1]):
        pytest.skip(f"GPUs {pair[0]} and {pair[1]} do not support peer access")

    cases = [
        # Single-block decode (13 KB wire) across all 3 dtypes
        dict(id="m1_f32", rows=1, dim=6656, dtype=torch.float, contrib=[True, True]),
        dict(id="m1_f16", rows=1, dim=6656, dtype=torch.half, contrib=[True, True]),
        dict(id="m1_bf16", rows=1, dim=6656, dtype=torch.bfloat16, contrib=[True, True]),
        # 4-block (53 KB), 8-block (106 KB), 16-block DFlash-2 (213 KB), 16-block multi-pass (426 KB)
        dict(id="m4_f32", rows=4, dim=6656, dtype=torch.float, contrib=[True, True]),
        dict(id="m8_f16", rows=8, dim=6656, dtype=torch.half, contrib=[True, True]),
        dict(id="m16_f32", rows=16, dim=6656, dtype=torch.float, contrib=[True, True]),
        dict(id="m16_f16", rows=16, dim=6656, dtype=torch.half, contrib=[True, True]),
        dict(id="m32_f32", rows=32, dim=6656, dtype=torch.float, contrib=[True, True]),
        # Back-to-back mixed contributor masks (tests per-slot signal isolation)
        dict(id="skip0_a", rows=16, dim=6656, dtype=torch.float, contrib=[False, True]),
        dict(id="both_b", rows=16, dim=6656, dtype=torch.float, contrib=[True, True]),
        dict(id="skip1_c", rows=16, dim=6656, dtype=torch.half, contrib=[True, False]),
        dict(id="skip_all_d", rows=16, dim=6656, dtype=torch.float, contrib=[False, False]),
        dict(id="both_e", rows=16, dim=6656, dtype=torch.bfloat16, contrib=[True, True]),
        # Multi-MB chunked prefill (6.8 MB wire -> 14 chunks wrapping the 8-slot ring)
        dict(id="prefill_512_f32", rows=512, dim=6656, dtype=torch.float, contrib=[True, True]),
        dict(id="prefill_512_f16", rows=512, dim=6656, dtype=torch.half, contrib=[True, True]),
        dict(id="prefill_256_skip0", rows=256, dim=6656, dtype=torch.float, contrib=[False, True]),
    ]

    out = run_ranks(_run_ar_suite, pair, cases)
    assert out[0]["p2p_enabled"] and out[1]["p2p_enabled"]
    assert out[0]["stage"] == out[1]["stage"]

    for idx, c in enumerate(cases):
        orig0, res0 = out[0]["results"][idx]
        orig1, res1 = out[1]["results"][idx]
        assert torch.equal(res0.view(torch.uint8), res1.view(torch.uint8)), f"{c['id']}: rank mismatch"
        ref = _wire_ref_sum([orig0, orig1], c["contrib"], c["dtype"])
        assert torch.equal(res0.view(torch.uint8), ref.view(torch.uint8)), f"{c['id']}: ref mismatch"


@pytest.mark.cuda_only
@pytest.mark.multi_gpu(2)
def test_p2p_fused_resid_rmsnorm_2gpu(devices):
    pair = [d.index for d in devices[:2]]
    if not _has_p2p_pair(pair[0], pair[1]):
        pytest.skip(f"GPUs {pair[0]} and {pair[1]} do not support peer access")

    cases = [
        dict(id="m1_6656_f32", rows=1, dim=6656, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=1.0, scale=1.0, contrib=[True, True]),
        dict(id="m2_6656_f32", rows=2, dim=6656, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, True]),
        dict(id="m4_6656_bfw", rows=4, dim=6656, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.bfloat16, out_dtype=torch.half, eps=1e-5, bias=1.0, scale=0.7, contrib=[True, True]),
        dict(id="m16_6656_f32", rows=16, dim=6656, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, True]),
        dict(id="m16_6656_f16", rows=16, dim=6656, py_dtype=torch.half, res_dtype=torch.half, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, True]),
        dict(id="m17_6656_nw", rows=17, dim=6656, py_dtype=torch.half, res_dtype=torch.float, w_dtype=None, out_dtype=torch.float, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, True]),
        dict(id="m32_6656_f32", rows=32, dim=6656, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=1.0, scale=1.0, contrib=[True, True]),
        dict(id="m16_bf16_skip0", rows=16, dim=6656, py_dtype=torch.bfloat16, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[False, True]),
        dict(id="m16_f32_skip1", rows=16, dim=6656, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, False]),
        dict(id="m16_f32_skip_all", rows=16, dim=6656, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[False, False]),
        # Extra iterations to wrap the 8-slot ring multiple times
        dict(id="wrap1", rows=16, dim=6656, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, True]),
        dict(id="wrap2", rows=1, dim=6656, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, True]),
    ]

    out = run_ranks(_run_fused_suite, pair, cases)
    assert out[0]["p2p_enabled"] and out[1]["p2p_enabled"]

    for idx, c in enumerate(cases):
        r0_res, r0_y, r0_res_ref, r0_y_ref = out[0]["results"][idx]
        r1_res, r1_y, _, _ = out[1]["results"][idx]
        assert torch.equal(r0_res.view(torch.uint8), r1_res.view(torch.uint8)), f"{c['id']}: residual rank mismatch"
        assert torch.equal(r0_y.view(torch.uint8), r1_y.view(torch.uint8)), f"{c['id']}: y_norm rank mismatch"
        assert torch.equal(r0_res.view(torch.uint8), r0_res_ref.view(torch.uint8)), f"{c['id']}: residual != unfused"
        err = (r0_y.float() - r0_y_ref.float()).abs()
        if c["out_dtype"] == torch.half:
            tol = torch.clamp(r0_y_ref.float().abs() * 2.0 ** -10, min = 2e-3)
        else:
            tol = torch.full_like(err, 1e-5)
        worst = (err - tol).argmax()
        assert (err <= tol).all(), (
            f"{c['id']}: max_err={err.flatten()[worst].item()} > {tol.flatten()[worst].item()}"
        )


def _run_post_norm_suite(ctx, cases):
    from exllamav3.ext import exllamav3_ext as ext

    out = []
    for c in cases:
        rows, dim = c["rows"], c["dim"]
        g_p = torch.Generator().manual_seed(_seed(c["id"] + ":p", ctx.rank))
        if c["contrib"][ctx.rank]:
            partial = (torch.randn(rows, dim, generator = g_p) * 0.5).to(c["py_dtype"]).to(ctx.device)
        else:
            partial = torch.full((rows, dim), float("nan"), dtype = c["py_dtype"], device = ctx.device)

        g_x = torch.Generator().manual_seed(_seed(c["id"] + ":x", 0))
        residual = (torch.randn(rows, dim, generator = g_x) * 0.5).to(c["res_dtype"]).to(ctx.device)

        pw = None
        if c["post_w_dtype"] is not None:
            g_pw = torch.Generator().manual_seed(_seed(c["id"] + ":pw", 0))
            pw = (torch.randn(dim, generator = g_pw) * 0.25 + 1.0).to(c["post_w_dtype"]).to(ctx.device)
        post_norm = types.SimpleNamespace(
            weight = pw, rms_norm_eps = c["post_eps"], constant_bias = c["post_bias"], constant_scale = c["post_scale"]
        )

        next_norm = None
        if c["has_next"]:
            nw = None
            if c["pre_w_dtype"] is not None:
                g_nw = torch.Generator().manual_seed(_seed(c["id"] + ":nw", 0))
                nw = (torch.randn(dim, generator = g_nw) * 0.25 + 1.0).to(c["pre_w_dtype"]).to(ctx.device)
            next_norm = types.SimpleNamespace(
                weight = nw, rms_norm_eps = c["pre_eps"], constant_bias = c["pre_bias"], constant_scale = c["pre_scale"]
            )

        partial_ref = partial.clone()
        residual_ref = residual.clone()

        # Fused sandwich-norm P2P path
        y_next_fused = ctx.backend.all_reduce_post_rmsnorm(
            partial, residual, post_norm, next_norm, c["contrib"][ctx.rank], out_dtype = c["out_dtype"]
        )

        # Unfused reference path: all_reduce -> post_norm(y, residual=x) -> pre_norm(x)
        ctx.backend.all_reduce(partial_ref, c["contrib"][ctx.rank])
        if partial_ref.dtype == torch.bfloat16:
            partial_ref = partial_ref.float()
        ext.rms_norm(
            partial_ref, pw, residual_ref, c["post_eps"], c["post_bias"], c["post_scale"], False, True
        )
        y_next_ref = None
        if c["has_next"]:
            y_next_ref = torch.empty_like(partial_ref, dtype = c["out_dtype"])
            ext.rms_norm(
                residual_ref, next_norm.weight, y_next_ref, c["pre_eps"], c["pre_bias"], c["pre_scale"], False, False
            )

        torch.cuda.synchronize(ctx.device)
        out.append((
            residual.cpu(),
            y_next_fused.cpu() if y_next_fused is not None else None,
            residual_ref.cpu(),
            y_next_ref.cpu() if y_next_ref is not None else None,
        ))
    return {"p2p_enabled": bool(ctx.backend.p2p_enabled), "results": out}


@pytest.mark.cuda_only
@pytest.mark.multi_gpu(2)
def test_p2p_fused_post_rmsnorm_sandwich_2gpu(devices):
    pair = [d.index for d in devices[:2]]
    if not _has_p2p_pair(pair[0], pair[1]):
        pytest.skip(f"GPUs {pair[0]} and {pair[1]} do not support peer access")

    cases = [
        # Muse-Glimmer exact shapes & bias=1.0 sandwich norms (single-pass 0-stack fast path, dim <= 8192)
        dict(id="mg_m1_both", rows=1, dim=6656, py_dtype=torch.float, res_dtype=torch.float, post_w_dtype=torch.half, post_eps=1e-6, post_bias=1.0, post_scale=1.0, has_next=True, pre_w_dtype=torch.half, pre_eps=1e-6, pre_bias=1.0, pre_scale=1.0, out_dtype=torch.half, contrib=[True, True]),
        dict(id="mg_m16_both", rows=16, dim=6656, py_dtype=torch.float, res_dtype=torch.float, post_w_dtype=torch.half, post_eps=1e-6, post_bias=1.0, post_scale=1.0, has_next=True, pre_w_dtype=torch.half, pre_eps=1e-6, pre_bias=1.0, pre_scale=1.0, out_dtype=torch.half, contrib=[True, True]),
        dict(id="mg_m32_both", rows=32, dim=6656, py_dtype=torch.float, res_dtype=torch.float, post_w_dtype=torch.half, post_eps=1e-6, post_bias=1.0, post_scale=1.0, has_next=True, pre_w_dtype=torch.half, pre_eps=1e-6, pre_bias=1.0, pre_scale=1.0, out_dtype=torch.half, contrib=[True, True]),
        dict(id="mg_m16_post_only", rows=16, dim=6656, py_dtype=torch.float, res_dtype=torch.float, post_w_dtype=torch.half, post_eps=1e-6, post_bias=1.0, post_scale=1.0, has_next=False, pre_w_dtype=None, pre_eps=1e-6, pre_bias=0.0, pre_scale=1.0, out_dtype=torch.half, contrib=[True, True]),
        dict(id="mg_m4_bf16w_fp16res", rows=4, dim=6656, py_dtype=torch.half, res_dtype=torch.half, post_w_dtype=torch.bfloat16, post_eps=1e-5, post_bias=0.0, post_scale=0.8, has_next=True, pre_w_dtype=torch.bfloat16, pre_eps=1e-5, pre_bias=1.0, pre_scale=1.2, out_dtype=torch.float, contrib=[True, True]),
        dict(id="mg_m4_unweighted", rows=4, dim=2048, py_dtype=torch.bfloat16, res_dtype=torch.float, post_w_dtype=None, post_eps=1e-6, post_bias=0.0, post_scale=1.0, has_next=True, pre_w_dtype=None, pre_eps=1e-6, pre_bias=0.0, pre_scale=1.0, out_dtype=torch.half, contrib=[True, True]),
        dict(id="mg_m8_skip0", rows=8, dim=6656, py_dtype=torch.float, res_dtype=torch.float, post_w_dtype=torch.half, post_eps=1e-6, post_bias=1.0, post_scale=1.0, has_next=True, pre_w_dtype=torch.half, pre_eps=1e-6, pre_bias=1.0, pre_scale=1.0, out_dtype=torch.half, contrib=[False, True]),
        dict(id="mg_m8_skip_all", rows=8, dim=6656, py_dtype=torch.float, res_dtype=torch.float, post_w_dtype=torch.half, post_eps=1e-6, post_bias=1.0, post_scale=1.0, has_next=True, pre_w_dtype=torch.half, pre_eps=1e-6, pre_bias=1.0, pre_scale=1.0, out_dtype=torch.half, contrib=[False, False]),
        # dim > 8192 exercises general multi-pass fallback path
        dict(id="wide_m4_both", rows=4, dim=10240, py_dtype=torch.float, res_dtype=torch.float, post_w_dtype=torch.half, post_eps=1e-6, post_bias=1.0, post_scale=1.0, has_next=True, pre_w_dtype=torch.half, pre_eps=1e-6, pre_bias=1.0, pre_scale=1.0, out_dtype=torch.half, contrib=[True, True]),
    ]

    out = run_ranks(_run_post_norm_suite, pair, cases)
    assert out[0]["p2p_enabled"] and out[1]["p2p_enabled"]

    for idx, c in enumerate(cases):
        r0_res, r0_yn, r0_res_ref, r0_yn_ref = out[0]["results"][idx]
        r1_res, r1_yn, _, _ = out[1]["results"][idx]
        assert torch.equal(r0_res.view(torch.uint8), r1_res.view(torch.uint8)), f"{c['id']}: residual rank mismatch"
        res_err = (r0_res.float() - r0_res_ref.float()).abs()
        res_tol = torch.clamp(r0_res_ref.float().abs() * 2.0 ** -10, min = 2e-3) if c["res_dtype"] == torch.half else torch.full_like(res_err, 1e-4)
        assert (res_err <= res_tol).all(), f"{c['id']}: residual max_err={res_err.max().item()}"
        if c["has_next"]:
            assert torch.equal(r0_yn.view(torch.uint8), r1_yn.view(torch.uint8)), f"{c['id']}: y_next rank mismatch"
            yn_err = (r0_yn.float() - r0_yn_ref.float()).abs()
            if c["out_dtype"] == torch.half or c["res_dtype"] == torch.half:
                yn_tol = torch.clamp(r0_yn_ref.float().abs() * 2.0 ** -10, min = 2e-3)
            else:
                yn_tol = torch.full_like(yn_err, 1e-4)
            assert (yn_err <= yn_tol).all(), f"{c['id']}: y_next max_err={yn_err.max().item()}"
        else:
            assert r0_yn is None and r1_yn is None


def _nccl_child_main():
    spec_file, rank_s, out_file = sys.argv[1:4]
    rank = int(rank_s)
    with open(spec_file, "rb") as f:
        spec = pickle.load(f)
    ranks = spec["ranks"]
    device = ranks[rank]
    output_device = ranks[-1]
    master = (device == output_device)
    torch.cuda.set_device(device)

    from multiprocessing import resource_tracker
    resource_tracker.register = resource_tracker.unregister = lambda *a, **k: None

    from exllamav3.model.model_tp_backend import TPBackendNCCL
    from exllamav3.ext import exllamav3_ext as ext

    backend = TPBackendNCCL(
        device = device,
        active_devices = ranks,
        output_device = output_device,
        init_method = spec["init_method"],
        master = master,
        uuid = spec["uuid"],
    )
    try:
        with torch.inference_mode():
            # Verify defer interface wiring (used by Module.tp_collect and TransformerBlock)
            backend.arm_defer_all_reduce(True)
            armed_flag = getattr(backend, "_defer_collect", False)
            backend.arm_defer_all_reduce(False)

            results = {}
            results["use_p2p"] = bool(backend._use_p2p)
            results["direct_max_wire"] = int(backend.direct_max_wire)
            results["armed_flag"] = bool(armed_flag)

            # 1. Small/decode/DFlash AR (routed to P2P) + large prefill AR (routed to NCCL)
            ar_out = []
            for rows in (1, 16, 32, 256):
                g = torch.Generator().manual_seed(_seed(f"nccl_ar_{rows}", rank))
                t = (torch.randn(rows, 6656, generator = g) * 0.5).float().to(device)
                orig = t.cpu().clone()
                backend.all_reduce(t, True)
                torch.cuda.synchronize(device)
                ar_out.append((rows, orig, t.cpu()))
            results["ar"] = ar_out

            # 2. Fused AR + Residual + RMSNorm (routed to P2P)
            fused_out = []
            for rows in (1, 16, 32):
                g_p = torch.Generator().manual_seed(_seed(f"nccl_fp_{rows}", rank))
                g_x = torch.Generator().manual_seed(_seed(f"nccl_fx_{rows}", 0))
                g_w = torch.Generator().manual_seed(_seed(f"nccl_fw_{rows}", 0))
                partial = (torch.randn(rows, 6656, generator = g_p) * 0.5).float().to(device)
                residual = (torch.randn(rows, 6656, generator = g_x) * 0.5).float().to(device)
                w = (torch.randn(6656, generator = g_w) * 0.25 + 1.0).half().to(device)
                partial_ref = partial.clone()
                residual_ref = residual.clone()
                norm = types.SimpleNamespace(weight = w, rms_norm_eps = 1e-6, constant_bias = 0.0, constant_scale = 1.0)
                y_fused = backend.all_reduce_resid_rmsnorm(partial, residual, norm, True, out_dtype = torch.half)
                backend.all_reduce(partial_ref, True)
                y_ref = torch.empty_like(partial_ref, dtype = torch.half)
                ext.rms_norm_res_in(partial_ref, w, y_ref, residual_ref, 1e-6, 0.0, 1.0)
                torch.cuda.synchronize(device)
                fused_out.append((rows, residual.cpu(), y_fused.cpu(), residual_ref.cpu(), y_ref.cpu()))
            results["fused"] = fused_out
            torch.save(results, out_file)
    finally:
        backend.close()


@pytest.mark.cuda_only
@pytest.mark.platform("linux")
@pytest.mark.multi_gpu(2)
def test_p2p_nccl_backend_2gpu(devices):
    pair = [d.index for d in devices[:2]]
    if not _has_p2p_pair(pair[0], pair[1]):
        pytest.skip(f"GPUs {pair[0]} and {pair[1]} do not support peer access")

    from exllamav3.util import find_free_port
    uid = "exl3n_" + uuid_mod.uuid4().hex[:16]
    port = find_free_port()
    ranks = pair
    with tempfile.TemporaryDirectory(prefix = "exl3_nccl_p2p_") as tmp:
        spec_file = os.path.join(tmp, "spec.pkl")
        with open(spec_file, "wb") as f:
            pickle.dump(dict(ranks = ranks, uuid = uid, init_method = f"tcp://127.0.0.1:{port}"), f)
        procs = []
        for i in range(2):
            log = open(os.path.join(tmp, f"log_{i}.txt"), "w")
            env = dict(os.environ)
            env["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__)) + ":" + env.get("PYTHONPATH", "")
            p = subprocess.Popen(
                [sys.executable, "-c", "import test_tp_p2p_ar; test_tp_p2p_ar._nccl_child_main()",
                 spec_file, str(i), os.path.join(tmp, f"out_{i}.pt")],
                env = env, stdout = log, stderr = subprocess.STDOUT
            )
            procs.append((i, p, log))
        try:
            for i, p, log in procs:
                code = p.wait(timeout = 120)
                if code != 0:
                    tails = []
                    for j, _, lg in procs:
                        lg.flush()
                        with open(os.path.join(tmp, f"log_{j}.txt")) as lf:
                            tails.append(f"--- rank {j} ---\n" + lf.read()[-4000:])
                    raise AssertionError(f"NCCL rank {i} exited {code}\n" + "\n".join(tails))
            r0 = torch.load(os.path.join(tmp, "out_0.pt"), weights_only = False)
            r1 = torch.load(os.path.join(tmp, "out_1.pt"), weights_only = False)
        finally:
            for _, p, log in procs:
                if p.poll() is None:
                    p.kill()
                    p.wait()
                log.close()

    assert r0["use_p2p"] and r1["use_p2p"]
    assert r0["direct_max_wire"] == 512 * 1024
    assert r0["armed_flag"] and r1["armed_flag"]

    for (rows, orig0, res0), (_, orig1, res1) in zip(r0["ar"], r1["ar"]):
        assert torch.equal(res0.view(torch.uint8), res1.view(torch.uint8)), f"NCCL AR rows={rows}: rank mismatch"
        if rows <= 32:
            ref = _wire_ref_sum([orig0, orig1], [True, True], torch.float)
            assert torch.equal(res0.view(torch.uint8), ref.view(torch.uint8)), f"NCCL P2P AR rows={rows}: ref mismatch"
        else:
            ref = (orig0.bfloat16() + orig1.bfloat16()).float()
            assert torch.allclose(res0, ref, atol = 2e-2, rtol = 2e-2), f"NCCL large AR rows={rows}: ref mismatch"

    for (rows, res0, y0, res_ref0, y_ref0), (_, res1, y1, _, _) in zip(r0["fused"], r1["fused"]):
        assert torch.equal(res0.view(torch.uint8), res1.view(torch.uint8)), f"NCCL fused rows={rows}: res mismatch"
        assert torch.equal(y0.view(torch.uint8), y1.view(torch.uint8)), f"NCCL fused rows={rows}: y mismatch"
        assert torch.equal(res0.view(torch.uint8), res_ref0.view(torch.uint8)), f"NCCL fused rows={rows}: res != ref"
        err = (y0.float() - y_ref0.float()).abs()
        tol = torch.clamp(y_ref0.float().abs() * 2.0 ** -10, min = 2e-3)
        assert (err <= tol).all(), f"NCCL fused rows={rows}: max_err={err.max().item()}"
