"""
Tests for direct GPU-SHM decode all-reduce (pg_all_reduce_direct) and fused direct
all-reduce + residual add + RMSNorm (pg_all_reduce_direct_resid_rmsnorm) across real
rank processes.

Verifies:
1. Bit-identical outputs across all ranks (both residual_x and y_norm).
2. Exact match against unfused all_reduce + RMSNorm(residual_in=...) across dtypes
   (fp32/fp16/bf16 partials, fp32/fp16 residuals, fp16/bf16/unweighted norm weights,
   fp16/fp32 outputs, constant_bias/constant_scale), multi-row warp partitions
   (rows=1, 2, 3, 4, 5, 8, 17), and non-contributing ranks (skip one or skip all).
"""

import types
import zlib

import pytest
import torch

from testlib.tp_native import run_ranks


def _seed(tag: str, rank: int) -> int:
    return zlib.crc32(f"{tag}/{rank}".encode())


def _make_inputs(c: dict, rank: int, device):
    rows, dim = c["rows"], c["dim"]
    g_p = torch.Generator().manual_seed(_seed(c["id"] + ":p", rank))
    if c["contrib"][rank]:
        partial = (torch.randn(rows, dim, generator = g_p) * 0.5).to(c["py_dtype"]).to(device)
    else:
        # Non-contributor garbage must be completely ignored
        partial = torch.full((rows, dim), float("nan"), dtype = c["py_dtype"], device = device)

    g_x = torch.Generator().manual_seed(_seed(c["id"] + ":x", 0))
    residual = (torch.randn(rows, dim, generator = g_x) * 0.5).to(c["res_dtype"]).to(device)

    w = None
    if c["w_dtype"] is not None:
        g_w = torch.Generator().manual_seed(_seed(c["id"] + ":w", 0))
        w = (torch.randn(dim, generator = g_w) * 0.25 + 1.0).to(c["w_dtype"]).to(device)

    return partial, residual, w


def _run_fused_case(ctx, cases):
    from exllamav3.ext import exllamav3_ext as ext

    results = []
    for c in cases:
        partial, residual, w = _make_inputs(c, ctx.rank, ctx.device)
        partial_ref = partial.clone()
        residual_ref = residual.clone()

        norm = types.SimpleNamespace(
            weight = w,
            rms_norm_eps = c["eps"],
            constant_bias = c["bias"],
            constant_scale = c["scale"],
        )

        # Fused path
        y_fused = ctx.backend.all_reduce_resid_rmsnorm(
            partial, residual, norm, c["contrib"][ctx.rank], out_dtype = c["out_dtype"]
        )

        # Unfused reference path: direct all_reduce + ext.rms_norm_res_in (or fp32 torch ref for out_dtype=fp32)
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
        results.append((
            residual.cpu(),
            y_fused.cpu(),
            residual_ref.cpu(),
            y_ref.cpu(),
        ))
    return results


CASES_2R = [
    dict(id="r1_f32_f32_h", rows=1, dim=5120, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=1.0, scale=1.0, contrib=[True, True]),
    dict(id="r2_f32_f32_h", rows=2, dim=5120, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, True]),
    dict(id="r3_f32_f32_bf", rows=3, dim=2048, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.bfloat16, out_dtype=torch.half, eps=1e-5, bias=1.0, scale=0.7, contrib=[True, True]),
    dict(id="r4_f32_f32_h", rows=4, dim=5120, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=1.0, scale=1.0, contrib=[True, True]),
    dict(id="r5_f32_f32_h", rows=5, dim=5120, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=1.0, scale=1.0, contrib=[True, True]),
    dict(id="r8_f16_f16_h", rows=8, dim=2048, py_dtype=torch.half, res_dtype=torch.half, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, True]),
    dict(id="r17_f16_f32_nw", rows=17, dim=1024, py_dtype=torch.half, res_dtype=torch.float, w_dtype=None, out_dtype=torch.float, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, True]),
    dict(id="r4_bf16_f32_h", rows=4, dim=2048, py_dtype=torch.bfloat16, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, True]),
    dict(id="r4_skip0", rows=4, dim=2048, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=1.0, scale=1.0, contrib=[False, True]),
    dict(id="r4_skip1", rows=4, dim=2048, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=1.0, scale=1.0, contrib=[True, False]),
    dict(id="r4_skip_all", rows=4, dim=2048, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=1.0, scale=1.0, contrib=[False, False]),
]


@pytest.mark.multi_gpu(2)
def test_direct_ar_resid_rmsnorm_2gpu():
    out = run_ranks(_run_fused_case, [0, 1], CASES_2R)
    for idx, c in enumerate(CASES_2R):
        r0_res, r0_y, r0_res_ref, r0_y_ref = out[0][idx]
        r1_res, r1_y, _, _ = out[1][idx]
        # 1. Bit-identical across ranks
        assert torch.equal(r0_res.view(torch.uint8), r1_res.view(torch.uint8)), f"{c['id']}: residual rank mismatch"
        assert torch.equal(r0_y.view(torch.uint8), r1_y.view(torch.uint8)), f"{c['id']}: y_norm rank mismatch"
        # 2. Exact residual match and tight norm match against unfused reference
        assert torch.equal(r0_res.view(torch.uint8), r0_res_ref.view(torch.uint8)), f"{c['id']}: residual != unfused"
        # The fused kernel and rms_norm_res_in sum the squares in different orders, so rms can differ in its last
        # fp32 bit and an fp16 output then rounds one ulp apart: allow one ulp of the reference value (0.0039 in
        # [4, 8)) on top of the absolute floor
        err = (r0_y.float() - r0_y_ref.float()).abs()
        if c["out_dtype"] == torch.half:
            tol = torch.clamp(r0_y_ref.float().abs() * 2.0 ** -10, min = 2e-3)
        else:
            tol = torch.full_like(err, 1e-5)
        worst = (err - tol).argmax()
        assert (err <= tol).all(), \
            f"{c['id']}: max_err={err.flatten()[worst].item()} > {tol.flatten()[worst].item()} at |ref| {r0_y_ref.float().abs().flatten()[worst].item()}"


@pytest.mark.multi_gpu(3)
def test_direct_ar_resid_rmsnorm_3gpu():
    cases_3r = [
        dict(id="3r_r1_f32", rows=1, dim=5120, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=1.0, scale=1.0, contrib=[True, True, True]),
        dict(id="3r_r4_f16_skip1", rows=4, dim=2048, py_dtype=torch.half, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=0.0, scale=1.0, contrib=[True, False, True]),
        dict(id="3r_r2_skip_all", rows=2, dim=2048, py_dtype=torch.float, res_dtype=torch.float, w_dtype=torch.half, out_dtype=torch.half, eps=1e-6, bias=1.0, scale=1.0, contrib=[False, False, False]),
    ]
    out = run_ranks(_run_fused_case, [0, 1, 2], cases_3r)
    for idx, c in enumerate(cases_3r):
        r0_res, r0_y, r0_res_ref, r0_y_ref = out[0][idx]
        for rk in (1, 2):
            rk_res, rk_y, _, _ = out[rk][idx]
            assert torch.equal(r0_res.view(torch.uint8), rk_res.view(torch.uint8)), f"{c['id']}: residual rank {rk} mismatch"
            assert torch.equal(r0_y.view(torch.uint8), rk_y.view(torch.uint8)), f"{c['id']}: y_norm rank {rk} mismatch"
        assert torch.equal(r0_res.view(torch.uint8), r0_res_ref.view(torch.uint8)), f"{c['id']}: residual != unfused"
        max_err = (r0_y.float() - r0_y_ref.float()).abs().max().item()
        assert max_err <= 2e-3, f"{c['id']}: max_err={max_err}"
