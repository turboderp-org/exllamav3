import math
import os
from collections import namedtuple

import torch

import triton
import triton.language as tl

from . import cuda_paged, rdna_paged
from .common import AttnArgs, get_non_causal_span_arglist
from .smem import pick_config, shared_bytes, tile_ladder, halving_ladder, device_capability
from ...util.backend import ROCM, gfx_arch, attn_decode_config
from ...util.tensor import g_tensor_cache

_HAS_GATHER = hasattr(tl, "gather")
_QC_HAS_GATHER = tl.constexpr(_HAS_GATHER)
_ROCM = tl.constexpr(ROCM)


def _is_power_of_2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0




@triton.jit
def _paged_kv_update_kernel(
    k,
    v,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    num_pages_per_seq,   # runtime: block-table width can grow without recompiling
    kv_append_len,       # runtime: append length varies per prefill chunk (bc_attn still bakes
                         # it as a constexpr through its explicit ASTSource signature)
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bt = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_d = tl.program_id(2)

    batch = pid_bt // kv_append_len
    t = pid_bt - batch * kv_append_len
    logical_t = tl.load(cache_seqlens + batch) + t
    page = logical_t // page_size
    page_off = logical_t - page * page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    src = (((batch * kv_append_len + t) * n_kv_heads + pid_h) * head_dim + offs_d)
    dst = (((phys.to(tl.int64) * page_size + page_off) * n_kv_heads + pid_h) * head_dim + offs_d)
    mask = offs_d < head_dim
    tl.store(k_cache + dst, tl.load(k + src, mask=mask, other=0.0), mask=mask)
    tl.store(v_cache + dst, tl.load(v + src, mask=mask, other=0.0), mask=mask)


# Row-tiled variant of the append above for the eager paths. For one token, all kv heads form one contiguous
# n_kv_heads * head_dim row in both the source [bsz, len, n_kv, hd] and the cache [pages, page_size, n_kv, hd],
# so a program copies BLOCK_T tokens x the whole row with one page lookup per token, instead of one small program
# per (token, kv head). A pure copy: the cache contents are identical. _paged_kv_update_kernel stays for bc_attn,
# which AOT-compiles it for the graph path
@triton.jit
def _paged_kv_update_rows_kernel(
    k,
    v,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    num_pages_per_seq,
    kv_append_len,
    t_blocks,
    ROW: tl.constexpr,
    page_size: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = pid // t_blocks
    t = (pid - batch * t_blocks) * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = t < kv_append_len
    logical_t = tl.load(cache_seqlens + batch) + t
    page = logical_t // page_size
    phys = tl.load(block_table + batch * num_pages_per_seq + page, mask=tmask, other=0)
    dst_row = (phys.to(tl.int64) * page_size + (logical_t - page * page_size)) * ROW
    src_row = (batch * kv_append_len + t).to(tl.int64) * ROW
    for w0 in tl.static_range(0, ROW, BLOCK_W):
        w = w0 + tl.arange(0, BLOCK_W)
        m = tmask[:, None] & (w < ROW)[None, :]
        src = src_row[:, None] + w[None, :]
        dst = dst_row[:, None] + w[None, :]
        tl.store(k_cache + dst, tl.load(k + src, mask=m), mask=m)
        tl.store(v_cache + dst, tl.load(v + src, mask=m), mask=m)


def _paged_kv_update(k, v, k_cache, v_cache, block_table, cache_seqlens, num_pages_per_seq, bsz, kv_append_len,
                     n_kv_heads, page_size, head_dim):
    """Append kv_append_len new tokens per sequence to the paged cache (eager paths)"""
    if all(t.is_contiguous() for t in (k, v, k_cache, v_cache, block_table)):
        row = n_kv_heads * head_dim
        # Tokens per program and warps: gfx1100 prefers smaller token tiles over more warps
        block_t, warps = (4, 8) if gfx_arch(k.device) == "gfx1100" else (_KV_UPDATE_BLOCK_T, _KV_UPDATE_WARPS)
        if kv_append_len < block_t:
            block_t = triton.next_power_of_2(kv_append_len)
        t_blocks = triton.cdiv(kv_append_len, block_t)
        _paged_kv_update_rows_kernel[(bsz * t_blocks,)](
            k, v, k_cache, v_cache, block_table, cache_seqlens, num_pages_per_seq, kv_append_len, t_blocks,
            row, page_size, block_t, min(1024, triton.next_power_of_2(row)),
            num_warps=warps,
        )
    else:
        update_block_d = triton.next_power_of_2(head_dim)
        _paged_kv_update_kernel[(bsz * kv_append_len, n_kv_heads, triton.cdiv(head_dim, update_block_d))](
            k, v, k_cache, v_cache, block_table, cache_seqlens,
            num_pages_per_seq, kv_append_len, n_kv_heads, page_size, head_dim, update_block_d,
            num_warps=2, num_stages=3,
        )

_KV_UPDATE_BLOCK_T = 8
_KV_UPDATE_WARPS = 4


@triton.jit
def _paged_attn_splitdv_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    out,
    sinks,
    q_len,               # runtime: only used in masks and address math
    kv_append_len,       # runtime
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    num_pages_per_seq,   # runtime: block-table width can grow without recompiling
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT,         # runtime: span-dependent for non-causal (VLM) spans
    WINDOW_RIGHT,        # runtime
    HAS_WINDOW_LEFT: tl.constexpr,
    HAS_WINDOW_RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    pid_bhm = tl.program_id(0)
    pid_dv = tl.program_id(1)

    q_block = pid_bhm % tl.cdiv(q_len, BLOCK_M)
    bh = pid_bhm // tl.cdiv(q_len, BLOCK_M)
    batch = bh // n_q_heads
    q_head = bh - batch * n_q_heads
    group_size = n_q_heads // n_kv_heads
    kv_head = q_head // group_size

    offs_m = q_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, head_dim)
    offs_dv = pid_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)

    q_ptrs = q + (((batch * q_len + offs_m[:, None]) * n_q_heads + q_head) * head_dim + offs_d[None, :])
    q_tile = tl.load(q_ptrs, mask=offs_m[:, None] < q_len, other=0.0)

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    q_abs = total_k_len - q_len + offs_m

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_DV), tl.float32)

    for n0 in range(0, total_k_len, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        page = offs_n // page_size
        page_off = offs_n - page * page_size
        phys = tl.load(
            block_table + batch * num_pages_per_seq + page,
            mask=offs_n < total_k_len,
            other=0,
        )

        k_ptrs = k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
        k_tile = tl.load(k_ptrs, mask=offs_n[None, :] < total_k_len, other=0.0)
        scores = tl.dot(q_tile, k_tile) * scale
        if SOFTCAP > 0.0:
            scores_scaled = scores / SOFTCAP
            scores = (2.0 / (1.0 + tl.exp(-2.0 * scores_scaled)) - 1.0) * SOFTCAP

        valid = (offs_m[:, None] < q_len) & (offs_n[None, :] < total_k_len)
        if CAUSAL:
            valid = valid & (offs_n[None, :] <= q_abs[:, None])
        if HAS_WINDOW_LEFT:
            valid = valid & (offs_n[None, :] >= q_abs[:, None] - WINDOW_LEFT)
        if HAS_WINDOW_RIGHT:
            valid = valid & (offs_n[None, :] <= q_abs[:, None] + WINDOW_RIGHT)
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp(scores - m_exp[:, None])
        p = tl.where(valid, p, 0.0)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_exp))
        l_new = l * alpha + tl.sum(p, axis=1)

        v_ptrs = v_cache + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + kv_head) * head_dim + offs_dv[None, :])
        v_tile = tl.load(
            v_ptrs,
            mask=(offs_n[:, None] < total_k_len) & (offs_dv[None, :] < head_dim),
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new
        l = l_new

    if HAS_SINKS:
        # Learned per-head sink: one extra exp(sink - m) term in the softmax denominator,
        # contributing no value (gpt-oss style)
        sink = tl.load(sinks + q_head).to(tl.float32)
        m_top = tl.maximum(m, sink)
        alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_top))
        acc = acc * alpha_s[:, None]
        l = l * alpha_s + tl.exp(sink - m_top)
    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    out_ptrs = out + (((batch * q_len + offs_m[:, None]) * n_q_heads + q_head) * head_dim + offs_dv[None, :])
    tl.store(out_ptrs, out_tile, mask=(offs_m[:, None] < q_len) & (offs_dv[None, :] < head_dim))


@triton.jit
def _paged_attn_longq_grouped_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    out,
    sinks,
    q_len,               # runtime: only used in masks and address math
    kv_append_len,       # runtime
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    num_pages_per_seq,   # runtime: block-table width can grow without recompiling
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT,         # runtime: span-dependent for non-causal (VLM) spans
    WINDOW_RIGHT,        # runtime
    HAS_WINDOW_LEFT: tl.constexpr,
    HAS_WINDOW_RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_dv = tl.program_id(1)

    group_size = n_q_heads // n_kv_heads
    h_blocks = tl.cdiv(group_size, BLOCK_H)
    q_blocks = tl.cdiv(q_len, BLOCK_M)

    h_block = pid % h_blocks
    q_block = (pid // h_blocks) % q_blocks
    bh = pid // (h_blocks * q_blocks)
    batch = bh // n_kv_heads
    kv_head = bh - batch * n_kv_heads

    rows = tl.arange(0, BLOCK_ROWS)
    row_q = q_block * BLOCK_M + (rows % BLOCK_M)
    row_h_local = h_block * BLOCK_H + (rows // BLOCK_M)
    q_head = kv_head * group_size + row_h_local

    offs_d = tl.arange(0, head_dim)
    offs_dv = pid_dv * BLOCK_DV + tl.arange(0, BLOCK_DV)
    valid_row = (row_q < q_len) & (row_h_local < group_size)

    q_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_row[:, None], other=0.0)

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    q_abs = total_k_len - q_len + row_q

    m = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_ROWS,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_ROWS, BLOCK_DV), tl.float32)

    for n0 in range(0, total_k_len, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        page = offs_n // page_size
        page_off = offs_n - page * page_size
        phys = tl.load(
            block_table + batch * num_pages_per_seq + page,
            mask=offs_n < total_k_len,
            other=0,
        )

        k_ptrs = k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
        k_tile = tl.load(k_ptrs, mask=offs_n[None, :] < total_k_len, other=0.0)
        scores = tl.dot(q_tile, k_tile) * scale
        if SOFTCAP > 0.0:
            scores_scaled = scores / SOFTCAP
            scores = (2.0 / (1.0 + tl.exp(-2.0 * scores_scaled)) - 1.0) * SOFTCAP

        valid = valid_row[:, None] & (offs_n[None, :] < total_k_len)
        if CAUSAL:
            valid = valid & (offs_n[None, :] <= q_abs[:, None])
        if HAS_WINDOW_LEFT:
            valid = valid & (offs_n[None, :] >= q_abs[:, None] - WINDOW_LEFT)
        if HAS_WINDOW_RIGHT:
            valid = valid & (offs_n[None, :] <= q_abs[:, None] + WINDOW_RIGHT)
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp(scores - m_exp[:, None])
        p = tl.where(valid, p, 0.0)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_exp))
        l_new = l * alpha + tl.sum(p, axis=1)

        v_ptrs = v_cache + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + kv_head) * head_dim + offs_dv[None, :])
        v_tile = tl.load(
            v_ptrs,
            mask=(offs_n[:, None] < total_k_len) & (offs_dv[None, :] < head_dim),
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new
        l = l_new

    if HAS_SINKS:
        sink = tl.load(sinks + q_head, mask=valid_row, other=0.0).to(tl.float32)
        m_top = tl.maximum(m, sink)
        alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_top))
        acc = acc * alpha_s[:, None]
        l = l * alpha_s + tl.exp(sink - m_top)
    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    out_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
    tl.store(
        out + out_base[:, None] + offs_dv[None, :],
        out_tile,
        mask=valid_row[:, None] & (offs_dv[None, :] < head_dim),
    )


def _normalize_window(window_size):
    if window_size is None:
        return -1, -1
    if isinstance(window_size, int):
        return (-1, -1) if window_size < 0 else (window_size, 0)
    if len(window_size) != 2:
        raise ValueError("window_size must be None, an int, or a (left, right) tuple")
    return int(window_size[0]), int(window_size[1])


def _check_tensor(name: str, tensor: torch.Tensor, dtype: torch.dtype | None = torch.float16):
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if dtype is not None and tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _prep_sinks(sinks: torch.Tensor | None, n_q_heads: int, dummy: torch.Tensor):
    """Validate a learned attention-sinks tensor (one logit per q head, gpt-oss style) and
    return (pointer arg, HAS_SINKS). The caller's dummy stands in when sinks are absent."""
    if sinks is None:
        return dummy, False
    if sinks.shape != (n_q_heads,):
        raise ValueError("sinks must have shape (n_q_heads,)")
    if sinks.dtype != torch.float32 or not sinks.is_contiguous():
        sinks = sinks.float().contiguous()
    return sinks, True


def _prep_per_query(
    sinks: torch.Tensor | None,
    rel_bias: torch.Tensor | tuple | None,
    q: torch.Tensor,
    allow_factored: bool = False,
    want_rev: bool = False,
):
    """Per-query logit terms (AttnArgs.per_query): sinks as (bsz, q_len, n_q_heads) alongside or instead of
    the per-head form, and the relative bias either as a materialized table (bsz, q_len, n_q_heads, extent)
    or factored (r_states, bank_half[, bank_rev]). Returns (sinks, HAS_SINKS, SINK_ROWS, rel, rel_bank,
    REL_EXTENT, D_REL); q stands in for absent tensors."""
    bsz, q_len, n_q_heads, _ = q.shape
    sink_rows = sinks is not None and sinks.dim() == 3
    if sink_rows:
        if sinks.shape != (bsz, q_len, n_q_heads):
            raise ValueError("per-query sinks must have shape (bsz, q_len, n_q_heads)")
        if sinks.dtype != torch.float32 or not sinks.is_contiguous():
            sinks = sinks.float().contiguous()
        has_sinks = True
    else:
        sinks, has_sinks = _prep_sinks(sinks, n_q_heads, q)
    extent = 0
    d_rel = 0
    rel_bank = q
    if isinstance(rel_bias, tuple):
        r_states = rel_bias[0]
        bank_half = rel_bias[1]
        bank_rev = rel_bias[2] if len(rel_bias) > 2 else None
        if r_states.shape[:3] != (bsz, q_len, n_q_heads) or bank_half.dim() != 2 or bank_half.shape[0] != r_states.shape[3]:
            raise ValueError("factored rel_bias must be ((bsz, q_len, n_q_heads, d_rel), (d_rel, extent)[, rev])")
        d_rel = r_states.shape[3]
        extent = bank_half.shape[1]
        if r_states.dtype != torch.float16 or not r_states.is_contiguous():
            r_states = r_states.half().contiguous()
        if allow_factored and d_rel <= 128:
            rel = r_states
            if want_rev:
                if bank_rev is None:
                    bank_rev = bank_half.half().flip(-1).contiguous()
                elif bank_rev.dtype != torch.float16 or not bank_rev.is_contiguous():
                    bank_rev = bank_rev.half().contiguous()
                rel_bank = bank_rev
            else:
                if bank_half.dtype != torch.float16 or not bank_half.is_contiguous():
                    bank_half = bank_half.half().contiguous()
                rel_bank = bank_half
        else:
            if bank_half.dtype != torch.float16 or not bank_half.is_contiguous():
                bank_half = bank_half.half().contiguous()
            rel = torch.matmul(r_states.view(-1, d_rel), bank_half).view(bsz, q_len, n_q_heads, extent)
            d_rel = 0
    elif rel_bias is not None:
        if rel_bias.shape[:3] != (bsz, q_len, n_q_heads):
            raise ValueError("rel_bias must have shape (bsz, q_len, n_q_heads, extent)")
        extent = rel_bias.shape[3]
        if rel_bias.dtype != torch.float16 or not rel_bias.is_contiguous():
            rel = rel_bias.half().contiguous()
        else:
            rel = rel_bias
    else:
        rel = q
    return sinks, has_sinks, sink_rows, rel, rel_bank, extent, d_rel


def _same_device(*tensors: torch.Tensor | None) -> bool:
    device = None
    for tensor in tensors:
        if tensor is None:
            continue
        if device is None:
            device = tensor.device
        elif tensor.device != device:
            return False
    return True


def paged_attn_triton(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: int | tuple[int, int] | None = None,
    softcap: float = 0.0,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_m: int | None = None,
    block_n: int = 64,
    block_dv: int | None = None,
    num_warps: int = 8,
    num_stages: int = 3,
) -> torch.Tensor:
    """Paged KV-cache attention with GQA and optional in-place cache append.

    Tensor layouts match flash_attn_with_kvcache for the supported path:
    q/k/v are [batch, seq, heads, dim], caches are [pages, page_size, kv_heads, dim],
    block_table is [batch, pages_per_seq], and cache_seqlens is the pre-append length.
    """
    _check_tensor("q", q)
    _check_tensor("k_cache", k_cache)
    _check_tensor("v_cache", v_cache)
    _check_tensor("block_table", block_table, None)
    _check_tensor("cache_seqlens", cache_seqlens, None)

    if q.ndim != 4 or k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError("q, k_cache and v_cache must be rank-4 tensors")
    if block_table.ndim != 2 or cache_seqlens.ndim != 1:
        raise ValueError("block_table must be rank-2 and cache_seqlens rank-1")
    if block_table.dtype not in (torch.int32, torch.int64):
        raise ValueError("block_table must be int32 or int64")
    if cache_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("cache_seqlens must be int32 or int64")
    if not _same_device(q, k_cache, v_cache, block_table, cache_seqlens):
        raise ValueError("q, caches, block_table and cache_seqlens must be on the same CUDA device")

    bsz, q_len, n_q_heads, head_dim = q.shape
    _, page_size, n_kv_heads, cache_dim = k_cache.shape
    if v_cache.shape != k_cache.shape:
        raise ValueError("v_cache must have the same shape as k_cache")
    if cache_dim != head_dim:
        raise ValueError("q and cache head dimensions must match")
    if n_q_heads % n_kv_heads != 0:
        raise ValueError("n_q_heads must be divisible by n_kv_heads")
    if block_table.shape[0] != bsz or cache_seqlens.shape[0] != bsz:
        raise ValueError("batch dimensions do not match")
    if head_dim > 512 or not _is_power_of_2(head_dim):
        raise ValueError("paged_attn_triton currently supports power-of-two head_dim <= 512")

    kv_append_len = 0
    if k is not None or v is not None:
        if k is None or v is None:
            raise ValueError("k and v must be provided together")
        _check_tensor("k", k)
        _check_tensor("v", v)
        if not _same_device(q, k, v):
            raise ValueError("q, k and v must be on the same CUDA device")
        if k.shape != v.shape:
            raise ValueError("k and v must have the same shape")
        if k.shape[:1] != (bsz,) or k.shape[2:] != (n_kv_heads, head_dim):
            raise ValueError("k/v shape must be [batch, seqlen_new, kv_heads, head_dim]")
        kv_append_len = k.shape[1]

    if out is None:
        out = torch.empty_like(q)
    else:
        _check_tensor("out", out)
        if out.shape != q.shape:
            raise ValueError("out must have the same shape as q")

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    window_left, window_right = _normalize_window(window_size)
    sinks, has_sinks = _prep_sinks(sinks, n_q_heads, q)

    if block_m is None:
        block_m = 16
    if block_dv is None:
        block_dv = 64 if q_len <= 16 else min(128, head_dim)
    for name, value in (("block_m", block_m), ("block_n", block_n), ("block_dv", block_dv)):
        if not _is_power_of_2(value):
            raise ValueError(f"{name} must be a power of two")
    if block_dv > head_dim:
        block_dv = head_dim
    num_pages_per_seq = block_table.shape[1]

    with torch.cuda.device(q.device):
        if k is not None and kv_append_len:
            _paged_kv_update(k, v, k_cache, v_cache, block_table, cache_seqlens, num_pages_per_seq, bsz, kv_append_len,
                             n_kv_heads, page_size, head_dim)

        q_blocks = triton.cdiv(q_len, block_m)
        attn_grid = (bsz * n_q_heads * q_blocks, triton.cdiv(head_dim, block_dv))
        _paged_attn_splitdv_kernel[attn_grid](
            q,
            k_cache,
            v_cache,
            block_table,
            cache_seqlens,
            out,
            sinks,
            q_len,
            kv_append_len,
            n_q_heads,
            n_kv_heads,
            num_pages_per_seq,
            page_size,
            head_dim,
            float(softmax_scale),
            bool(causal),
            int(window_left),
            int(window_right),
            window_left >= 0,
            window_right >= 0,
            float(softcap or 0.0),
            has_sinks,
            block_m,
            block_n,
            block_dv,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def paged_attn_triton_longq(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: int | tuple[int, int] | None = None,
    softcap: float = 0.0,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_m: int = 8,
    block_h: int = 4,
    block_n: int = 32,
    block_dv: int | None = None,
    num_warps: int = 4,
    num_stages: int = 1,
) -> torch.Tensor:
    """Long-query paged attention path that groups GQA sibling Q heads per program."""
    _check_tensor("q", q)
    _check_tensor("k_cache", k_cache)
    _check_tensor("v_cache", v_cache)
    _check_tensor("block_table", block_table, None)
    _check_tensor("cache_seqlens", cache_seqlens, None)

    if q.ndim != 4 or k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError("q, k_cache and v_cache must be rank-4 tensors")
    if block_table.ndim != 2 or cache_seqlens.ndim != 1:
        raise ValueError("block_table must be rank-2 and cache_seqlens rank-1")
    if block_table.dtype not in (torch.int32, torch.int64):
        raise ValueError("block_table must be int32 or int64")
    if cache_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError("cache_seqlens must be int32 or int64")
    if not _same_device(q, k_cache, v_cache, block_table, cache_seqlens):
        raise ValueError("q, caches, block_table and cache_seqlens must be on the same CUDA device")

    bsz, q_len, n_q_heads, head_dim = q.shape
    _, page_size, n_kv_heads, cache_dim = k_cache.shape
    if v_cache.shape != k_cache.shape:
        raise ValueError("v_cache must have the same shape as k_cache")
    if cache_dim != head_dim:
        raise ValueError("q and cache head dimensions must match")
    if n_q_heads % n_kv_heads != 0:
        raise ValueError("n_q_heads must be divisible by n_kv_heads")
    if block_table.shape[0] != bsz or cache_seqlens.shape[0] != bsz:
        raise ValueError("batch dimensions do not match")
    if head_dim > 512 or not _is_power_of_2(head_dim):
        raise ValueError("paged_attn_triton_longq currently supports power-of-two head_dim <= 512")

    kv_append_len = 0
    if k is not None or v is not None:
        if k is None or v is None:
            raise ValueError("k and v must be provided together")
        _check_tensor("k", k)
        _check_tensor("v", v)
        if not _same_device(q, k, v):
            raise ValueError("q, k and v must be on the same CUDA device")
        if k.shape != v.shape:
            raise ValueError("k and v must have the same shape")
        if k.shape[:1] != (bsz,) or k.shape[2:] != (n_kv_heads, head_dim):
            raise ValueError("k/v shape must be [batch, seqlen_new, kv_heads, head_dim]")
        kv_append_len = k.shape[1]

    if out is None:
        out = torch.empty_like(q)
    else:
        _check_tensor("out", out)
        if out.shape != q.shape:
            raise ValueError("out must have the same shape as q")

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    window_left, window_right = _normalize_window(window_size)
    sinks, has_sinks = _prep_sinks(sinks, n_q_heads, q)

    if block_dv is None:
        block_dv = min(512, head_dim)
    block_rows = block_m * block_h
    for name, value in (
        ("block_m", block_m),
        ("block_h", block_h),
        ("block_rows", block_rows),
        ("block_n", block_n),
        ("block_dv", block_dv),
    ):
        if not _is_power_of_2(value):
            raise ValueError(f"{name} must be a power of two")
    if block_dv > head_dim:
        block_dv = head_dim

    num_pages_per_seq = block_table.shape[1]
    with torch.cuda.device(q.device):
        if k is not None and kv_append_len:
            _paged_kv_update(k, v, k_cache, v_cache, block_table, cache_seqlens, num_pages_per_seq, bsz, kv_append_len,
                             n_kv_heads, page_size, head_dim)

        group_size = n_q_heads // n_kv_heads
        grid0 = bsz * n_kv_heads * triton.cdiv(q_len, block_m) * triton.cdiv(group_size, block_h)
        _paged_attn_longq_grouped_kernel[(grid0, triton.cdiv(head_dim, block_dv))](
            q,
            k_cache,
            v_cache,
            block_table,
            cache_seqlens,
            out,
            sinks,
            q_len,
            kv_append_len,
            n_q_heads,
            n_kv_heads,
            num_pages_per_seq,
            page_size,
            head_dim,
            float(softmax_scale),
            bool(causal),
            int(window_left),
            int(window_right),
            window_left >= 0,
            window_right >= 0,
            float(softcap or 0.0),
            has_sinks,
            block_m,
            block_rows,
            block_n,
            block_dv,
            block_h,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def fn_triton_paged_attn(args: AttnArgs) -> torch.Tensor | None:
    if (
        args.is_varlen() or
        not args.has_kv_cache() or
        args.q_len > 256 or
        args.dim > 512 or
        not _is_power_of_2(args.dim)
    ):
        return None

    if args.non_causal_spans:
        arglist = get_non_causal_span_arglist(args)
        return torch.cat([paged_attn_triton(**a) for a in arglist], dim=1)

    return paged_attn_triton(
        q=args.q,
        k=args.k,
        v=args.v,
        k_cache=args.k_cache,
        v_cache=args.v_cache,
        block_table=args.block_table,
        cache_seqlens=args.cache_seqlens,
        causal=args.causal,
        softmax_scale=args.sm_scale,
        window_size=args.get_window_size(),
        softcap=args.softcap,
        sinks=args.sinks,
    )


def fn_triton_paged_attn_longq(args: AttnArgs) -> torch.Tensor | None:
    if (
        args.is_varlen() or
        not args.has_kv_cache() or
        args.q_len <= 256 or
        args.dim > 512 or
        not _is_power_of_2(args.dim)
    ):
        return None

    if args.non_causal_spans:
        arglist = get_non_causal_span_arglist(args)
        return torch.cat([paged_attn_triton_longq(**a) for a in arglist], dim=1)

    return paged_attn_triton_longq(
        q=args.q,
        k=args.k,
        v=args.v,
        k_cache=args.k_cache,
        v_cache=args.v_cache,
        block_table=args.block_table,
        cache_seqlens=args.cache_seqlens,
        causal=args.causal,
        softmax_scale=args.sm_scale,
        window_size=args.get_window_size(),
        softcap=args.softcap,
        sinks=args.sinks,
    )


# Quantized-cache support: the cache stores t = quant(H32 x / sqrt(32) / s) per 32-value group
# (see exllamav3_ext/cache/q_cache_kernels.cuh). Because the rotation is orthonormal and block-
# diagonal (never crossing heads), it folds out of the attention inner loop entirely:
# q . k_hat = (H q / sqrt(32)) . (t s), and the output only needs one inverse rotation at the
# end: o = H o_lin / sqrt(32). So the in-loop dequant is a plain unpack-and-scale, and q/output
# are rotated once per program with a 32x32 tl.dot against Hs = H32 / sqrt(32) (involutory).

_h32_cache = {}

# EXL3_QC_STAGING selects how quantized caches feed the attention kernels:
#   0 = no staging: online dequant inside the prefill and decode kernels. Lowest memory (no
#       staging scratch is ever allocated or reserved during autosplit) but prefill pays the
#       in-kernel expansion cost (~6-26% on the kernel depending on bitrate)
#   1 = prefill staging (default): prefill dequantizes the referenced cache window once into a
#       shared fp16 scratch sized for the full cache at bsz 1 and runs the fp16 kernel over it;
#       decode stays online. The scratch is allocated on first use -- the autosplit measuring
#       pass triggers it, so the space is reserved at load time
#   2 = full staging: dispatch-path debug mode; whole layers are dequantized into full-size
#       fp16 temporaries before attention (get_kv). Only affects decode if EXL3_BC_ATTN=0
_qc_staging = int(os.environ.get("EXL3_QC_STAGING", "1"))

# The staged prefill window, in pages of the quantized cache. The fp16 scratch is a fixed
# allocation of this many pages per sequence; a longer window is staged one slice at a time into
# the same buffer. 256 pages = 64k tokens; the scratch holds _qc_staging_pages * page_size
# tokens * n_kv_heads * head_dim fp16, for k and v each
_qc_staging_pages = int(os.environ.get("EXL3_QC_STAGING_PAGES", "256"))

# Launch overrides of one bounded-staging slice of the paged prefill window (paged_attn_triton_prefill):
# the slice's dequantized cache, its block table, the window offset, the resume flag, the pinned split
# count and the shared fp32 partials
_StagingSlice = namedtuple("_StagingSlice", "kc vc bt kv_offset resume force_splits part_o part_ml")

# Query-length threshold for the prefill staging pass at EXL3_QC_STAGING=1: below it the direct
# path reads less gmem (short trailing chunks over long contexts, low bitrates). Per device:
# where the staged window feeds SDPA (sm_75) every prefill chunk stages (util/backend.py)
from ...util.backend import qc_prefill_two_pass_min_q, sdpa_prefill as _sdpa_prefill, fa75_prefill as _fa75_prefill

def _get_h32(device):
    if device not in _h32_cache:
        h = torch.ones(1, 1, dtype = torch.float32)
        while h.shape[0] < 32:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _h32_cache[device] = (h / 32 ** 0.5).to(device, torch.float16).contiguous()
    return _h32_cache[device]


_id_bt_cache = {}
_zeros_i32_cache = {}
_dummy_f32_cache = {}


def _get_identity_bt(device, n: int) -> torch.Tensor:
    t = _id_bt_cache.get(device)
    if t is None or t.numel() < n:
        cap = max(n, 256)
        t = _id_bt_cache[device] = torch.arange(cap, dtype = torch.int32, device = device)
    return t[:n]


def _get_zeros_i32(device, n: int) -> torch.Tensor:
    t = _zeros_i32_cache.get(device)
    if t is None or t.numel() < n:
        cap = max(n, 64)
        t = _zeros_i32_cache[device] = torch.zeros(cap, dtype = torch.int32, device = device)
    return t[:n]


def _get_dummy_f32(device) -> torch.Tensor:
    t = _dummy_f32_cache.get(device)
    if t is None:
        t = _dummy_f32_cache[device] = torch.empty(1, dtype = torch.float32, device = device)
    return t


@triton.jit
def _rot_h32(x, h32, ROWS: tl.constexpr, head_dim: tl.constexpr):
    h = tl.load(h32 + tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :])
    x2 = tl.reshape(x.to(tl.float16), (ROWS * head_dim // 32, 32))
    y = tl.dot(x2, h)
    return tl.reshape(y.to(tl.float16), (ROWS, head_dim))


@triton.jit
def _qc_plane_kt(qwords_head, row_words, mask_n, pbase,
                 W: tl.constexpr, BITS: tl.constexpr, head_dim: tl.constexpr, HD_PAD: tl.constexpr,
                 MASKED: tl.constexpr = True):
    """One power-of-two bit plane, (HD_PAD, BLOCK_N) int32: compact coalesced word tile
    expanded with broadcast shifts. Groups of 32 values own BITS words each; this plane's
    words sit at [pbase, pbase + W) within each group. HD_PAD >= head_dim (a power of two)
    pads a non-power-of-two head width with zero columns: words past the real width are
    masked, so tl.arange stays a power of two."""
    WPH: tl.constexpr = head_dim * W // 32   # words per head slice in this plane
    WPH_PAD: tl.constexpr = HD_PAD * W // 32
    VPW: tl.constexpr = 32 // W              # values per word
    garr = tl.arange(0, WPH_PAD)
    cols = (garr // W) * BITS + pbase + (garr % W)
    if WPH_PAD > WPH:
        if MASKED:
            w = tl.load(qwords_head + row_words[None, :] + cols[:, None],
                        mask = mask_n[None, :] & (garr < WPH)[:, None], other = 0)
        else:
            w = tl.load(qwords_head + row_words[None, :] + cols[:, None],
                        mask = (garr < WPH)[:, None], other = 0)
    else:
        if MASKED:
            w = tl.load(qwords_head + row_words[None, :] + cols[:, None], mask = mask_n[None, :], other = 0)
        else:
            w = tl.load(qwords_head + row_words[None, :] + cols[:, None])
    nib = (w[:, None, :] >> (tl.arange(0, VPW) * W)[None, :, None]) & ((1 << W) - 1)
    return tl.reshape(nib, (HD_PAD, w.shape[1]))


@triton.jit
def _qc_plane_v(qwords_head, row_words, mask_n, pbase,
                W: tl.constexpr, BITS: tl.constexpr, head_dim: tl.constexpr, HD_PAD: tl.constexpr,
                MASKED: tl.constexpr = True):
    """Transposed orientation of _qc_plane_kt: (BLOCK_N, HD_PAD)."""
    WPH: tl.constexpr = head_dim * W // 32
    WPH_PAD: tl.constexpr = HD_PAD * W // 32
    VPW: tl.constexpr = 32 // W
    garr = tl.arange(0, WPH_PAD)
    cols = (garr // W) * BITS + pbase + (garr % W)
    if WPH_PAD > WPH:
        if MASKED:
            w = tl.load(qwords_head + row_words[:, None] + cols[None, :],
                        mask = mask_n[:, None] & (garr < WPH)[None, :], other = 0)
        else:
            w = tl.load(qwords_head + row_words[:, None] + cols[None, :],
                        mask = (garr < WPH)[None, :], other = 0)
    else:
        if MASKED:
            w = tl.load(qwords_head + row_words[:, None] + cols[None, :], mask = mask_n[:, None], other = 0)
        else:
            w = tl.load(qwords_head + row_words[:, None] + cols[None, :])
    nib = (w[:, :, None] >> (tl.arange(0, VPW) * W)[None, None, :]) & ((1 << W) - 1)
    return tl.reshape(nib, (w.shape[0], HD_PAD))


@triton.jit
def _qc_extract_kt(all_w, pbase, W: tl.constexpr, BITS: tl.constexpr,
                   head_dim: tl.constexpr, HD_PAD: tl.constexpr, TOT_PAD: tl.constexpr):
    """Slice one power-of-two plane from a coalesced (TOT_PAD, BLOCK_N) word tile via tl.gather."""
    WPH: tl.constexpr = head_dim * W // 32
    WPH_PAD: tl.constexpr = HD_PAD * W // 32
    VPW: tl.constexpr = 32 // W
    garr = tl.arange(0, WPH_PAD)
    cols = (garr // W) * BITS + pbase + (garr % W)
    if WPH_PAD > WPH:
        cols = tl.minimum(cols, TOT_PAD - 1)
    idx = tl.broadcast_to(cols[:, None], (WPH_PAD, all_w.shape[1]))
    w = tl.gather(all_w, idx, axis = 0)
    if WPH_PAD > WPH:
        w = tl.where((garr < WPH)[:, None], w, 0)
    nib = (w[:, None, :] >> (tl.arange(0, VPW) * W)[None, :, None]) & ((1 << W) - 1)
    return tl.reshape(nib, (HD_PAD, all_w.shape[1]))


@triton.jit
def _qc_extract_v(all_w, pbase, W: tl.constexpr, BITS: tl.constexpr,
                  head_dim: tl.constexpr, HD_PAD: tl.constexpr, TOT_PAD: tl.constexpr):
    """Slice one power-of-two plane from a coalesced (BLOCK_N, TOT_PAD) word tile via tl.gather."""
    WPH: tl.constexpr = head_dim * W // 32
    WPH_PAD: tl.constexpr = HD_PAD * W // 32
    VPW: tl.constexpr = 32 // W
    garr = tl.arange(0, WPH_PAD)
    cols = (garr // W) * BITS + pbase + (garr % W)
    if WPH_PAD > WPH:
        cols = tl.minimum(cols, TOT_PAD - 1)
    idx = tl.broadcast_to(cols[None, :], (all_w.shape[0], WPH_PAD))
    w = tl.gather(all_w, idx, axis = 1)
    if WPH_PAD > WPH:
        w = tl.where((garr < WPH)[None, :], w, 0)
    nib = (w[:, :, None] >> (tl.arange(0, VPW) * W)[None, None, :]) & ((1 << W) - 1)
    return tl.reshape(nib, (all_w.shape[0], HD_PAD))


@triton.jit
def _qc_load_kt(qwords, scales, tok_rows, kv_head, offs_d, mask_n,
                BITS: tl.constexpr, n_kv_heads: tl.constexpr, head_dim: tl.constexpr, HD_PAD: tl.constexpr,
                MASKED: tl.constexpr = True):
    """(HD_PAD, BLOCK_N) fp16 tile from the packed cache, linear midpoint grid, values stay
    in the rotated domain. The cache packs each group into power-of-two bit planes (BITS = sum
    of its set bits), so every width expands with vectorized shifts; no gathers, no straddling.
    head_dim must be a multiple of 32; HD_PAD (power of two >= head_dim) zero-pads the rest."""
    GPT: tl.constexpr = n_kv_heads * head_dim // 32
    G: tl.constexpr = head_dim // 32
    G_PAD: tl.constexpr = HD_PAD // 32
    base = kv_head * (G * BITS)
    row_words = tok_rows * (GPT * BITS)
    qh = qwords + base
    raw = tl.zeros((1, 1), tl.int32)  # replaced by first plane
    pbase = 0
    first = True
    if _QC_HAS_GATHER and (BITS == 3 or BITS == 5 or BITS == 6 or BITS == 7):
        TOT_W: tl.constexpr = G * BITS
        TOT_PAD: tl.constexpr = 1 << (TOT_W - 1).bit_length()
        c = tl.arange(0, TOT_PAD)
        if MASKED:
            all_w = tl.load(qh + row_words[None, :] + c[:, None],
                            mask = mask_n[None, :] & (c < TOT_W)[:, None], other = 0)
        else:
            all_w = tl.load(qh + row_words[None, :] + c[:, None],
                            mask = (c < TOT_W)[:, None], other = 0)
        if BITS & 4:
            p = _qc_extract_kt(all_w, pbase, 4, BITS, head_dim, HD_PAD, TOT_PAD)
            raw = p if first else (raw << 4) | p
            pbase += 4
            first = False
        if BITS & 2:
            p = _qc_extract_kt(all_w, pbase, 2, BITS, head_dim, HD_PAD, TOT_PAD)
            raw = p if first else (raw << 2) | p
            pbase += 2
            first = False
        if BITS & 1:
            p = _qc_extract_kt(all_w, pbase, 1, BITS, head_dim, HD_PAD, TOT_PAD)
            raw = p if first else (raw << 1) | p
    else:
        if BITS & 8:
            raw = _qc_plane_kt(qh, row_words, mask_n, pbase, 8, BITS, head_dim, HD_PAD, MASKED)
            pbase += 8
            first = False
        if BITS & 4:
            p = _qc_plane_kt(qh, row_words, mask_n, pbase, 4, BITS, head_dim, HD_PAD, MASKED)
            raw = p if first else (raw << 4) | p
            pbase += 4
            first = False
        if BITS & 2:
            p = _qc_plane_kt(qh, row_words, mask_n, pbase, 2, BITS, head_dim, HD_PAD, MASKED)
            raw = p if first else (raw << 2) | p
            pbase += 2
            first = False
        if BITS & 1:
            p = _qc_plane_kt(qh, row_words, mask_n, pbase, 1, BITS, head_dim, HD_PAD, MASKED)
            raw = p if first else (raw << 1) | p
    sgb = kv_head * G
    garr = tl.arange(0, G_PAD)
    if G_PAD > G:
        if MASKED:
            sc = tl.load(scales + tok_rows[None, :] * GPT + (sgb + garr)[:, None],
                         mask = mask_n[None, :] & (garr < G)[:, None], other = 0.0)
        else:
            sc = tl.load(scales + tok_rows[None, :] * GPT + (sgb + garr)[:, None],
                         mask = (garr < G)[:, None], other = 0.0)
    else:
        if MASKED:
            sc = tl.load(scales + tok_rows[None, :] * GPT + (sgb + garr)[:, None], mask = mask_n[None, :], other = 0.0)
        else:
            sc = tl.load(scales + tok_rows[None, :] * GPT + (sgb + garr)[:, None])
    mh = (1 << (BITS - 1)) - 0.5
    inv_m = 1.0 / (1 << (BITS - 1))
    sc_f = sc.to(tl.float32) * inv_m
    scx = tl.reshape(tl.broadcast_to(sc_f[:, None, :], (G_PAD, 32, sc_f.shape[1])), (HD_PAD, sc_f.shape[1]))
    return ((raw.to(tl.float32) - mh) * scx).to(tl.float16)


@triton.jit
def _qc_load_v(qwords, scales, tok_rows, kv_head, offs_d, mask_n,
               BITS: tl.constexpr, n_kv_heads: tl.constexpr, head_dim: tl.constexpr, HD_PAD: tl.constexpr,
               MASKED: tl.constexpr = True):
    """(BLOCK_N, HD_PAD) fp16 tile, transposed orientation of _qc_load_kt."""
    GPT: tl.constexpr = n_kv_heads * head_dim // 32
    G: tl.constexpr = head_dim // 32
    G_PAD: tl.constexpr = HD_PAD // 32
    base = kv_head * (G * BITS)
    row_words = tok_rows * (GPT * BITS)
    qh = qwords + base
    raw = tl.zeros((1, 1), tl.int32)
    pbase = 0
    first = True
    if _QC_HAS_GATHER and (BITS == 3 or BITS == 5 or BITS == 6 or BITS == 7):
        TOT_W: tl.constexpr = G * BITS
        TOT_PAD: tl.constexpr = 1 << (TOT_W - 1).bit_length()
        c = tl.arange(0, TOT_PAD)
        if MASKED:
            all_w = tl.load(qh + row_words[:, None] + c[None, :],
                            mask = mask_n[:, None] & (c < TOT_W)[None, :], other = 0)
        else:
            all_w = tl.load(qh + row_words[:, None] + c[None, :],
                            mask = (c < TOT_W)[None, :], other = 0)
        if BITS & 4:
            p = _qc_extract_v(all_w, pbase, 4, BITS, head_dim, HD_PAD, TOT_PAD)
            raw = p if first else (raw << 4) | p
            pbase += 4
            first = False
        if BITS & 2:
            p = _qc_extract_v(all_w, pbase, 2, BITS, head_dim, HD_PAD, TOT_PAD)
            raw = p if first else (raw << 2) | p
            pbase += 2
            first = False
        if BITS & 1:
            p = _qc_extract_v(all_w, pbase, 1, BITS, head_dim, HD_PAD, TOT_PAD)
            raw = p if first else (raw << 1) | p
    else:
        if BITS & 8:
            raw = _qc_plane_v(qh, row_words, mask_n, pbase, 8, BITS, head_dim, HD_PAD, MASKED)
            pbase += 8
            first = False
        if BITS & 4:
            p = _qc_plane_v(qh, row_words, mask_n, pbase, 4, BITS, head_dim, HD_PAD, MASKED)
            raw = p if first else (raw << 4) | p
            pbase += 4
            first = False
        if BITS & 2:
            p = _qc_plane_v(qh, row_words, mask_n, pbase, 2, BITS, head_dim, HD_PAD, MASKED)
            raw = p if first else (raw << 2) | p
            pbase += 2
            first = False
        if BITS & 1:
            p = _qc_plane_v(qh, row_words, mask_n, pbase, 1, BITS, head_dim, HD_PAD, MASKED)
            raw = p if first else (raw << 1) | p
    sgb = kv_head * G
    garr = tl.arange(0, G_PAD)
    if G_PAD > G:
        if MASKED:
            sc = tl.load(scales + tok_rows[:, None] * GPT + (sgb + garr)[None, :],
                         mask = mask_n[:, None] & (garr < G)[None, :], other = 0.0)
        else:
            sc = tl.load(scales + tok_rows[:, None] * GPT + (sgb + garr)[None, :],
                         mask = (garr < G)[None, :], other = 0.0)
    else:
        if MASKED:
            sc = tl.load(scales + tok_rows[:, None] * GPT + (sgb + garr)[None, :], mask = mask_n[:, None], other = 0.0)
        else:
            sc = tl.load(scales + tok_rows[:, None] * GPT + (sgb + garr)[None, :])
    mh = (1 << (BITS - 1)) - 0.5
    inv_m = 1.0 / (1 << (BITS - 1))
    sc_f = sc.to(tl.float32) * inv_m
    scx = tl.reshape(tl.broadcast_to(sc_f[:, :, None], (sc_f.shape[0], G_PAD, 32)), (sc_f.shape[0], HD_PAD))
    return ((raw.to(tl.float32) - mh) * scx).to(tl.float16)


@triton.jit
def _decode_split_body(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    out,
    partial_o,
    partial_ml,
    k_scales,
    v_scales,
    h32,
    split_len,           # runtime: derived from the block-table bound, changes as it grows
    num_pages_per_seq,   # runtime: block-table width can grow without recompiling
    num_splits,          # runtime: the grid may be launched wider (graph path); extra splits idle
    sinks,
    rel,                 # (bsz, q_len, n_q_heads, REL_EXTENT) table if D_REL == 0, else clipped states (..., D_REL)
    rel_bank,            # (D_REL, REL_EXTENT) flipped fp16 bank if D_REL > 0, unused otherwise
    tree_mask,           # (bsz, q_len) int32 bitmask: bit j == 1 iff node j is an ancestor of (or equal to) node i
    pos_offsets,         # (bsz, q_len) int32 relative depth of each tree node from cache_seqlens
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    q_len: tl.constexpr,
    kv_append_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,      # power of two >= head_dim: tile width, zero-padded columns
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    FINAL: tl.constexpr,       # num_splits == 1: skip the combine pass, store directly to out
    HAS_SINKS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINK_ROWS: tl.constexpr,   # sinks hold one logit per (batch, query, q head) instead of one per q head
    REL_EXTENT: tl.constexpr,  # > 0: add rel[batch, query, q head, d] to the logit of the key d positions back
    D_REL: tl.constexpr,       # > 0: factored rel_bias (rel = clipped states, rel_bank = reversed fp16 bank)
    D_REL_PAD: tl.constexpr,   # max(16, next_pow2(D_REL))
    T_W: tl.constexpr,         # next_pow2(BLOCK_N + q_len - 1) for q_len > 1 gather
    FP16_QK: tl.constexpr = False,  # per-tile fp16 QK^T accum, immediately upcast to fp32 before softmax
    FP16_PV: tl.constexpr = False,  # per-tile fp16 P@V accum (quantized V only), accumulated into fp32 acc
    HAS_TREE_MASK: tl.constexpr = False,
):
    """Flash-decoding phase 1: one program per (batch, kv_head, row block, kv split). The rows of a
    kv head are its (query position, sibling q head) pairs packed densely (decode_row_layout), so a
    program reads and dequantizes each K/V tile once for up to BLOCK_ROWS of them.

    Body shared by _paged_attn_decode_split_kernel, whose argument list the graph paths launch by position,
    and its per-query variant (_pq), which adds the relative bias table and per-query sinks."""
    pid = tl.program_id(0)
    split = tl.program_id(1)

    group_size = n_q_heads // n_kv_heads
    h_blocks = tl.cdiv(q_len * group_size, BLOCK_ROWS)
    h_block = pid % h_blocks
    bh = pid // h_blocks
    batch = bh // n_kv_heads
    kv_head = bh - batch * n_kv_heads

    rows = tl.arange(0, BLOCK_ROWS)
    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len

    if WINDOW_LEFT >= 0:
        # Sliding-window layers only need keys >= (first query position - window): split that range, not the whole
        # sequence, across the programs. Splitting the sequence and skipping the tiles below the window leaves the
        # window to the one or two splits that cover it (10x slower at 64K than at 16K for a 2048 window). The
        # skipped keys carry exactly zero weight, so the result is unchanged
        w_lo = tl.maximum(total_k_len - q_len - WINDOW_LEFT, 0)
        w_lo = (w_lo // BLOCK_N) * BLOCK_N
        w_span = tl.cdiv(tl.cdiv(total_k_len - w_lo, num_splits), BLOCK_N) * BLOCK_N
        n_start = w_lo + split * w_span
        n_end = tl.minimum(n_start + w_span, total_k_len)
    else:
        n_start = split * split_len
        n_end = tl.minimum(n_start + split_len, total_k_len)

    # Empty split: skip Q load, H32 rotation, rel_states load and partial_o write; combine skips
    # splits whose partial_ml max is -inf.
    if not FINAL and n_start >= n_end:
        if split < num_splits:
            ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
            tl.store(partial_ml + ml_base + rows * 2, tl.full((BLOCK_ROWS,), -float("inf"), tl.float32))
            tl.store(partial_ml + ml_base + rows * 2 + 1, tl.zeros((BLOCK_ROWS,), tl.float32))
        return

    row_idx = h_block * BLOCK_ROWS + rows
    row_q = row_idx % q_len
    row_h_local = row_idx // q_len
    q_head = kv_head * group_size + row_h_local
    valid_row = row_idx < q_len * group_size

    offs_d = tl.arange(0, HD_PAD)
    d_mask = offs_d < head_dim
    q_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_row[:, None] & d_mask[None, :], other=0.0)
    if QCK > 0:
        q_tile = _rot_h32(q_tile, h32, BLOCK_ROWS, HD_PAD)

    q_abs_0 = total_k_len - q_len
    if HAS_TREE_MASK:
        pos_off_q = tl.load(pos_offsets + batch * q_len + row_q, mask=valid_row, other=0)
        tm_q = tl.load(tree_mask + batch * q_len + row_q, mask=valid_row, other=0).to(tl.uint32)
        q_abs = q_abs_0 + pos_off_q
    else:
        q_abs = q_abs_0 + row_q
    qk_scale_log2e = scale * 1.4426950408889634
    if FP16_QK:
        q_tile = (q_tile.to(tl.float32) * qk_scale_log2e).to(tl.float16)

    if D_REL > 0:
        offs_rel = tl.arange(0, D_REL_PAD)
        rel_mask = offs_rel < D_REL
        r_base = ((batch * q_len + row_q) * n_q_heads + q_head) * D_REL
        r_tile = tl.load(rel + r_base[:, None] + offs_rel[None, :],
                         mask=valid_row[:, None] & rel_mask[None, :], other=0.0)
        # Pre-scale by log2(e) once so r_tile @ bank lands directly in log2 softmax units
        r_tile = (r_tile.to(tl.float32) * 1.4426950408889634).to(tl.float16)

    m = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_ROWS,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_ROWS, HD_PAD), tl.float32)

    offs_n_base = tl.arange(0, BLOCK_N)
    block_table_b = block_table + batch * num_pages_per_seq
    gpt = n_kv_heads * head_dim // 32
    # Single-page scalar block_table lookup + 64-bit base pointer: on ROCm at HD_PAD >= 256 with
    # BLOCK_ROWS >= 32, hoisting the loop-invariant 2D offset tensors and keeping 64-bit base_row
    # live across QK/softmax/V adds VGPR spills (9-15% slower on gfx1100 FP16, 3-5% on Q8), while
    # BLOCK_ROWS == 16 (q_len=1..2), HD_PAD <= 128, and CUDA benefit from it
    SCALAR_PAGE: tl.constexpr = (page_size % BLOCK_N == 0) and not (_ROCM and HD_PAD >= 256 and BLOCK_ROWS >= 32)

    # Unmasked prefix fast-loop for global attention: tiles strictly before q_abs_0 need no
    # causal mask, boundary checks, or -inf masking (only the trailing tile(s) enter the general loop).
    FAST_PREFIX: tl.constexpr = (
        WINDOW_LEFT < 0 and WINDOW_RIGHT < 0 and REL_EXTENT == 0 and
        SCALAR_PAGE and HD_PAD == head_dim
    )
    if FAST_PREFIX:
        unmasked_limit = tl.minimum(n_end, q_abs_0)
        tail_start = n_start + ((tl.maximum(unmasked_limit - n_start, 0)) // BLOCK_N) * BLOCK_N
        for n0 in range(n_start, tail_start, BLOCK_N):
            phys = tl.load(block_table_b + n0 // page_size)
            base_row = phys.to(tl.int64) * page_size + (n0 % page_size)
            if QCK > 0:
                k_tile = _qc_load_kt(
                    k_cache + base_row * (gpt * QCK),
                    k_scales + base_row * gpt,
                    offs_n_base, kv_head, offs_d, offs_n_base >= 0, QCK, n_kv_heads, head_dim, HD_PAD, False,
                )
            else:
                k_base = k_cache + (base_row * n_kv_heads + kv_head) * head_dim
                k_ptrs = k_base + offs_n_base[None, :] * (n_kv_heads * head_dim) + offs_d[:, None]
                k_tile = tl.load(k_ptrs)
            if FP16_QK:
                scores = tl.dot(q_tile, k_tile, out_dtype=tl.float16).to(tl.float32)
            else:
                scores = tl.dot(q_tile, k_tile)
                if SOFTCAP > 0.0:
                    scores = (2.0 / (1.0 + tl.exp2(scores * (-2.0 * qk_scale_log2e / SOFTCAP))) - 1.0) * (SOFTCAP * 1.4426950408889634)
                else:
                    scores = scores * qk_scale_log2e
            m_new = tl.maximum(m, tl.max(scores, axis=1))
            p = tl.exp2(scores - m_new[:, None])
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_new))
            l = l * alpha + tl.sum(p, axis=1)
            if QCV > 0:
                v_tile = _qc_load_v(
                    v_cache + base_row * (gpt * QCV),
                    v_scales + base_row * gpt,
                    offs_n_base, kv_head, offs_d, offs_n_base >= 0, QCV, n_kv_heads, head_dim, HD_PAD, False,
                )
            else:
                v_base = v_cache + (base_row * n_kv_heads + kv_head) * head_dim
                v_ptrs = v_base + offs_n_base[:, None] * (n_kv_heads * head_dim) + offs_d[None, :]
                v_tile = tl.load(v_ptrs)
            acc *= alpha[:, None]
            if FP16_PV:
                acc += tl.dot(p.to(tl.float16), v_tile, out_dtype=tl.float16).to(tl.float32)
            else:
                acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
            m = m_new
    else:
        tail_start = n_start

    for n0 in range(tail_start, n_end, BLOCK_N):
        offs_n = n0 + offs_n_base
        if SCALAR_PAGE:
            phys = tl.load(block_table_b + n0 // page_size)
            base_row = phys.to(tl.int64) * page_size + (n0 % page_size)
            if QCK > 0:
                k_tile = _qc_load_kt(
                    k_cache + base_row * (gpt * QCK),
                    k_scales + base_row * gpt,
                    offs_n_base, kv_head, offs_d, offs_n < n_end, QCK, n_kv_heads, head_dim, HD_PAD,
                )
            else:
                k_base = k_cache + (base_row * n_kv_heads + kv_head) * head_dim
                k_ptrs = k_base + offs_n_base[None, :] * (n_kv_heads * head_dim) + offs_d[:, None]
                if HD_PAD > head_dim:
                    k_tile = tl.load(k_ptrs, mask=(offs_n[None, :] < n_end) & d_mask[:, None], other=0.0)
                else:
                    k_tile = tl.load(k_ptrs, mask=offs_n[None, :] < n_end, other=0.0)
        else:
            page = offs_n // page_size
            page_off = offs_n - page * page_size
            phys = tl.load(
                block_table_b + page,
                mask=offs_n < n_end,
                other=0,
            )
            tok_rows = phys * page_size + page_off
            if QCK > 0:
                k_tile = _qc_load_kt(k_cache, k_scales, tok_rows, kv_head, offs_d, offs_n < n_end, QCK, n_kv_heads, head_dim, HD_PAD)
            else:
                k_ptrs = k_cache + ((tok_rows[None, :] * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
                if HD_PAD > head_dim:
                    k_tile = tl.load(k_ptrs, mask=(offs_n[None, :] < n_end) & d_mask[:, None], other=0.0)
                else:
                    k_tile = tl.load(k_ptrs, mask=offs_n[None, :] < n_end, other=0.0)
        if FP16_QK:
            scores = tl.dot(q_tile, k_tile, out_dtype=tl.float16).to(tl.float32)
        else:
            scores = tl.dot(q_tile, k_tile)
            if SOFTCAP > 0.0:
                scores = (2.0 / (1.0 + tl.exp2(scores * (-2.0 * qk_scale_log2e / SOFTCAP))) - 1.0) * (SOFTCAP * 1.4426950408889634)
            else:
                scores = scores * qk_scale_log2e
        if REL_EXTENT > 0:
            if D_REL > 0:
                if n0 + BLOCK_N > q_abs_0 - REL_EXTENT:
                    if q_len == 1:
                        rev_cols = (REL_EXTENT - 1 - q_abs_0) + offs_n
                        b_tile = tl.load(
                            rel_bank + offs_rel[:, None] * REL_EXTENT + rev_cols[None, :],
                            mask=rel_mask[:, None] & (rev_cols[None, :] >= 0) & (rev_cols[None, :] < REL_EXTENT),
                            other=0.0,
                        )
                        scores = tl.dot(r_tile, b_tile, acc=scores)
                    else:
                        rev_base = (REL_EXTENT - 1 - q_abs_0) + n0 - (q_len - 1)
                        rev_cols = rev_base + tl.arange(0, T_W)
                        b_tile = tl.load(
                            rel_bank + offs_rel[:, None] * REL_EXTENT + rev_cols[None, :],
                            mask=rel_mask[:, None] & (rev_cols[None, :] >= 0) & (rev_cols[None, :] < REL_EXTENT),
                            other=0.0,
                        )
                        T = tl.dot(r_tile, b_tile).to(tl.float16)
                        g_idx = tl.arange(0, BLOCK_N)[None, :] - row_q[:, None] + (q_len - 1)
                        scores += tl.gather(T, g_idx, axis=1).to(tl.float32)
            else:
                dist = q_abs[:, None] - offs_n[None, :]
                rel_row = ((batch * q_len + row_q) * n_q_heads + q_head) * REL_EXTENT
                bias = tl.load(rel + rel_row[:, None] + dist,
                               mask=valid_row[:, None] & (dist >= 0) & (dist < REL_EXTENT), other=0.0)
                scores += bias.to(tl.float32) * 1.4426950408889634

        valid = valid_row[:, None] & (offs_n[None, :] < n_end)
        if HAS_TREE_MASK:
            is_prefix = offs_n[None, :] < q_abs_0
            k_idx = tl.maximum(offs_n[None, :] - q_abs_0, 0).to(tl.uint32)
            in_tree = ((tm_q[:, None] >> k_idx) & 1) != 0
            valid = valid & tl.where(is_prefix, True, in_tree)
            if WINDOW_LEFT >= 0:
                if WINDOW_LEFT >= q_len:
                    valid = valid & tl.where(is_prefix, offs_n[None, :] >= q_abs[:, None] - WINDOW_LEFT, True)
                else:
                    k_pos_off = tl.load(
                        pos_offsets + batch * q_len + k_idx.to(tl.int32),
                        mask=(~is_prefix) & (offs_n[None, :] < n_end),
                        other=0,
                    )
                    valid = valid & tl.where(
                        is_prefix,
                        offs_n[None, :] >= q_abs[:, None] - WINDOW_LEFT,
                        (pos_off_q[:, None] - k_pos_off) <= WINDOW_LEFT,
                    )
        else:
            if CAUSAL and q_len > 1:
                valid = valid & (offs_n[None, :] <= q_abs[:, None])
            if WINDOW_LEFT >= 0:
                valid = valid & (offs_n[None, :] >= q_abs[:, None] - WINDOW_LEFT)
            if WINDOW_RIGHT >= 0 and not CAUSAL:
                valid = valid & (offs_n[None, :] <= q_abs[:, None] + WINDOW_RIGHT)
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis=1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l_new = l * alpha + tl.sum(p, axis=1)

        if SCALAR_PAGE:
            if QCV > 0:
                v_tile = _qc_load_v(
                    v_cache + base_row * (gpt * QCV),
                    v_scales + base_row * gpt,
                    offs_n_base, kv_head, offs_d, offs_n < n_end, QCV, n_kv_heads, head_dim, HD_PAD,
                )
            else:
                v_base = v_cache + (base_row * n_kv_heads + kv_head) * head_dim
                v_ptrs = v_base + offs_n_base[:, None] * (n_kv_heads * head_dim) + offs_d[None, :]
                if HD_PAD > head_dim:
                    v_tile = tl.load(v_ptrs, mask=(offs_n[:, None] < n_end) & d_mask[None, :], other=0.0)
                else:
                    v_tile = tl.load(v_ptrs, mask=offs_n[:, None] < n_end, other=0.0)
        else:
            if QCV > 0:
                v_tile = _qc_load_v(v_cache, v_scales, tok_rows, kv_head, offs_d, offs_n < n_end, QCV, n_kv_heads, head_dim, HD_PAD)
            else:
                v_ptrs = v_cache + ((tok_rows[:, None] * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
                if HD_PAD > head_dim:
                    v_tile = tl.load(v_ptrs, mask=(offs_n[:, None] < n_end) & d_mask[None, :], other=0.0)
                else:
                    v_tile = tl.load(v_ptrs, mask=offs_n[:, None] < n_end, other=0.0)
        acc *= alpha[:, None]
        if FP16_PV:
            acc += tl.dot(p.to(tl.float16), v_tile, out_dtype=tl.float16).to(tl.float32)
        else:
            acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        m = m_new
        l = l_new

    if FINAL:
        if HAS_SINKS:
            if SINK_ROWS:
                sink = tl.load(sinks + (batch * q_len + row_q) * n_q_heads + q_head, mask=valid_row, other=0.0).to(tl.float32) * 1.4426950408889634
            else:
                sink = tl.load(sinks + q_head, mask=valid_row, other=0.0).to(tl.float32) * 1.4426950408889634
            m_top = tl.maximum(m, sink)
            alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_top))
            acc = acc * alpha_s[:, None]
            l = l * alpha_s + tl.exp2(sink - m_top)
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        if QCV > 0:
            out_tile = _rot_h32(out_tile, h32, BLOCK_ROWS, HD_PAD)
        out_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
        tl.store(out + out_base[:, None] + offs_d[None, :], out_tile, mask=valid_row[:, None] & d_mask[None, :])
    else:
        if split < num_splits:
            po_base = (pid * num_splits + split) * BLOCK_ROWS * HD_PAD
            tl.store(partial_o + po_base + rows[:, None] * HD_PAD + offs_d[None, :], acc)
            ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
            tl.store(partial_ml + ml_base + rows * 2, m)
            tl.store(partial_ml + ml_base + rows * 2 + 1, l)


# The decode kernels as the graph paths launch them (bc_attn, bc_shared_kv: compiled from an explicit signature,
# arguments by position, sinks last), and the per-query variants taking a relative bias table and per-query sinks
@triton.jit
def _paged_attn_decode_split_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    out,
    partial_o,
    partial_ml,
    k_scales,
    v_scales,
    h32,
    split_len,
    num_pages_per_seq,
    num_splits,
    sinks,
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    q_len: tl.constexpr,
    kv_append_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    FINAL: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP16_QK: tl.constexpr = False,
    FP16_PV: tl.constexpr = False,
):
    _decode_split_body(
        q, k_cache, v_cache, block_table, cache_seqlens, out, partial_o, partial_ml, k_scales, v_scales, h32, split_len, num_pages_per_seq, num_splits, sinks, q, q, q, q, QCK, QCV, q_len, kv_append_len, n_q_heads, n_kv_heads, page_size, head_dim, HD_PAD, scale, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, SOFTCAP, FINAL, HAS_SINKS, BLOCK_ROWS, BLOCK_N, False, 0, 0, 16, 16, FP16_QK, FP16_PV, False,
    )


@triton.jit
def _paged_attn_decode_split_kernel_tree(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    out,
    partial_o,
    partial_ml,
    k_scales,
    v_scales,
    h32,
    split_len,
    num_pages_per_seq,
    num_splits,
    sinks,
    tree_mask,
    pos_offsets,
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    q_len: tl.constexpr,
    kv_append_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    FINAL: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP16_QK: tl.constexpr = False,
    FP16_PV: tl.constexpr = False,
):
    _decode_split_body(
        q, k_cache, v_cache, block_table, cache_seqlens, out, partial_o, partial_ml, k_scales, v_scales, h32, split_len, num_pages_per_seq, num_splits, sinks, q, q, tree_mask, pos_offsets, QCK, QCV, q_len, kv_append_len, n_q_heads, n_kv_heads, page_size, head_dim, HD_PAD, scale, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, SOFTCAP, FINAL, HAS_SINKS, BLOCK_ROWS, BLOCK_N, False, 0, 0, 16, 16, FP16_QK, FP16_PV, True,
    )


@triton.jit
def _paged_attn_decode_split_kernel_pq(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    out,
    partial_o,
    partial_ml,
    k_scales,
    v_scales,
    h32,
    split_len,
    num_pages_per_seq,
    num_splits,
    sinks,
    rel,
    rel_bank,
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    q_len: tl.constexpr,
    kv_append_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    FINAL: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINK_ROWS: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    D_REL: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    T_W: tl.constexpr,
):
    _decode_split_body(
        q, k_cache, v_cache, block_table, cache_seqlens, out, partial_o, partial_ml, k_scales, v_scales, h32, split_len, num_pages_per_seq, num_splits, sinks, rel, rel_bank, q, q, QCK, QCV, q_len, kv_append_len, n_q_heads, n_kv_heads, page_size, head_dim, HD_PAD, scale, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, SOFTCAP, FINAL, HAS_SINKS, BLOCK_ROWS, BLOCK_N, SINK_ROWS, REL_EXTENT, D_REL, D_REL_PAD, T_W, False, False, False,
    )


@triton.jit
def _decode_combine_body(
    partial_o,
    partial_ml,
    out,
    h32,
    num_splits,          # runtime
    sinks,
    QCV: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    q_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    V_DIM: tl.constexpr,       # output lanes per head (< head_dim when V rides zero-padded in the cache)
    BLOCK_ROWS: tl.constexpr,
    ROWS_SUB: tl.constexpr,
    D_SUB: tl.constexpr,
    SINK_ROWS: tl.constexpr,   # sinks hold one logit per (batch, query, q head)
    gate,                      # output gate logits, laid out as out
    HAS_GATE: tl.constexpr,    # out *= sigmoid(gate), in place of an elementwise launch of its own
):
    """Flash-decoding phase 2: reduce the per-split partial accumulators. The output row is
    written V_DIM wide per head: with an asymmetric V head dim the padded lanes are dropped
    here, so the result feeds o_proj directly. Grid axis 1 splits
    the program's (BLOCK_ROWS, HD_PAD) tile into (ROWS_SUB, D_SUB) sub-tiles so the serial
    walk over the splits runs on many CTAs (decode launches only a few programs)."""
    pid = tl.program_id(0)
    sub = tl.program_id(1)
    D_CHUNKS: tl.constexpr = HD_PAD // D_SUB
    r_c = sub // D_CHUNKS
    d_c = sub - r_c * D_CHUNKS

    group_size = n_q_heads // n_kv_heads
    h_blocks = tl.cdiv(q_len * group_size, BLOCK_ROWS)
    h_block = pid % h_blocks
    bh = pid // h_blocks
    batch = bh // n_kv_heads
    kv_head = bh - batch * n_kv_heads

    # Same dense (query, head) rows as the split kernel
    if h_block * BLOCK_ROWS + r_c * ROWS_SUB >= q_len * group_size:
        return
    rows = r_c * ROWS_SUB + tl.arange(0, ROWS_SUB)
    row_idx = h_block * BLOCK_ROWS + rows
    row_q = row_idx % q_len
    row_h_local = row_idx // q_len
    q_head = kv_head * group_size + row_h_local
    valid_row = row_idx < q_len * group_size

    offs_d = d_c * D_SUB + tl.arange(0, D_SUB)

    # Splits are walked S_BLK at a time as one masked tile load per pass: a scalar loop with a
    # runtime trip count and no pipelining serializes a full load latency per split (65 splits
    # at a 2K sparse context cost 20 us), a tile load amortizes it
    S_BLK: tl.constexpr = 16
    offs_s = tl.arange(0, S_BLK)
    m_max = tl.full((ROWS_SUB,), -float("inf"), tl.float32)
    for s0 in range(0, num_splits, S_BLK):
        sidx = s0 + offs_s
        s_mask = sidx < num_splits
        ml_idx = ((pid * num_splits + sidx)[:, None] * BLOCK_ROWS + rows[None, :]) * 2
        m_s = tl.load(partial_ml + ml_idx, mask=s_mask[:, None], other=-float("inf"))
        m_max = tl.maximum(m_max, tl.max(m_s, axis=0))

    if HAS_SINKS:
        # Partials are in the log2 domain; scale the sink logit by log2(e)
        if SINK_ROWS:
            sink = tl.load(sinks + (batch * q_len + row_q) * n_q_heads + q_head, mask=valid_row, other=0.0).to(tl.float32) * 1.4426950408889634
        else:
            sink = tl.load(sinks + q_head, mask=valid_row, other=0.0).to(tl.float32) * 1.4426950408889634
        m_max = tl.maximum(m_max, sink)

    l_sum = tl.zeros((ROWS_SUB,), tl.float32)
    acc = tl.zeros((ROWS_SUB, D_SUB), tl.float32)
    m_safe = tl.where(m_max == -float("inf"), 0.0, m_max)
    for s0 in range(0, num_splits, S_BLK):
        sidx = s0 + offs_s
        s_mask = sidx < num_splits
        ml_idx = ((pid * num_splits + sidx)[:, None] * BLOCK_ROWS + rows[None, :]) * 2
        m_s = tl.load(partial_ml + ml_idx, mask=s_mask[:, None], other=-float("inf"))
        l_s = tl.load(partial_ml + ml_idx + 1, mask=s_mask[:, None], other=0.0)
        active = s_mask[:, None] & (m_s != -float("inf"))
        w = tl.where(active, tl.exp2(m_s - m_safe[None, :]), 0.0)
        po_idx = (pid * num_splits + sidx)[:, None, None] * (BLOCK_ROWS * HD_PAD) \
            + rows[None, :, None] * HD_PAD + offs_d[None, None, :]
        o_s = tl.load(partial_o + po_idx, mask=active[:, :, None], other=0.0)
        acc += tl.sum(o_s * w[:, :, None], axis=0)
        l_sum += tl.sum(l_s * w, axis=0)

    if HAS_SINKS:
        l_sum += tl.exp2(sink - m_safe)
    out_tile = acc / tl.where(l_sum[:, None] == 0.0, 1.0, l_sum[:, None])
    if QCV > 0:
        out_tile = _rot_h32(out_tile, h32, ROWS_SUB, D_SUB)   # 32-wide groups: D_SUB % 32 == 0
    out_base = ((batch * q_len + row_q) * n_q_heads + q_head) * V_DIM
    out_mask = valid_row[:, None] & (offs_d < V_DIM)[None, :]
    if HAS_GATE:
        g = tl.load(gate + out_base[:, None] + offs_d[None, :], mask=out_mask, other=0.0).to(tl.float32)
        out_tile = out_tile / (1.0 + tl.exp2(-g * 1.4426950408889634))
    tl.store(out + out_base[:, None] + offs_d[None, :], out_tile, mask=out_mask)


@triton.jit
def _paged_attn_decode_combine_kernel(
    partial_o,
    partial_ml,
    out,
    h32,
    num_splits,
    sinks,
    QCV: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    q_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    V_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    ROWS_SUB: tl.constexpr,
    D_SUB: tl.constexpr,
):
    _decode_combine_body(
        partial_o, partial_ml, out, h32, num_splits, sinks, QCV, HAS_SINKS, q_len, n_q_heads, n_kv_heads, head_dim, HD_PAD, V_DIM, BLOCK_ROWS, ROWS_SUB, D_SUB, False,
        out, False,
    )


@triton.jit
def _paged_attn_decode_combine_kernel_pq(
    partial_o,
    partial_ml,
    out,
    h32,
    num_splits,
    sinks,
    QCV: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    q_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    V_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    ROWS_SUB: tl.constexpr,
    D_SUB: tl.constexpr,
    SINK_ROWS: tl.constexpr,
    gate,
    HAS_GATE: tl.constexpr,
):
    _decode_combine_body(
        partial_o, partial_ml, out, h32, num_splits, sinks, QCV, HAS_SINKS, q_len, n_q_heads, n_kv_heads, head_dim, HD_PAD, V_DIM, BLOCK_ROWS, ROWS_SUB, D_SUB, SINK_ROWS,
        gate, HAS_GATE,
    )


def decode_row_layout(q_len: int, group_size: int, hd_pad: int) -> tuple[int, int]:
    """(BLOCK_ROWS, row blocks per kv head) for the decode split / combine kernels.

    A kv head's rows are its q_len * group_size (query position, sibling q head) pairs, packed densely
    and cut into programs of up to 32 rows, each of which reads and dequantizes the head's K/V tiles
    once. (Padding query positions up to a power of two and giving a program 16 / that many heads used
    to split a 6-head group across three programs for a 5-token verify step, tripling the tile work.)
    32 rows pays off at every head_dim up to 256 on Ampere, Blackwell and RDNA3 alike, the fp32
    accumulator notwithstanding, since the tile loads dominate; at least 16 rows, the dots' minimum."""
    rows = q_len * group_size
    block_rows = max(16, min(32, triton.next_power_of_2(rows)))
    return block_rows, triton.cdiv(rows, block_rows)


def decode_wide_config(
    device,
    q_len: int,
    group_size: int,
    hd_pad: int,
    qck: int,
    qcv: int,
    softcap: float = 0.0,
    per_query: bool = False,
    hot: bool = False,
) -> tuple[int, int, int, int, int, int, bool, bool] | None:
    """Wide multi-row decode geometry for CUDA cc >= 8.0 (Ampere/Ada/Hopper/Blackwell),
    where >= 99 KB opt-in SMEM and 255-reg threads let BLOCK_ROWS scale to 64 or 128 without
    spilling heavily or breaking 64 KB limits on Turing (sm_75) and ROCm (gfx1100/gfx1201).

    Returns (block_rows, h_blocks, block_n, num_warps, num_stages, target_mult, fp16_qk, fp16_pv),
    or None to fall back to the default BLOCK_ROWS <= 32 layout.

    FP16_QK does per-tile FP16 QK^T accumulation immediately upcast to FP32 before online softmax;
    FP16_PV does per-tile FP16 P@V accumulation into FP32 acc and is reserved for quantized V
    caches (where H32 Hadamard rotation spreads single-channel V outliers across 32 dims).
    """
    if ROCM or per_query or hot or hd_pad > 128:
        return None
    rows = q_len * group_size
    if rows < 64:
        return None
    if device_capability(device) < (8, 0):
        return None

    quant_kv = (qck > 0 and qcv > 0)
    allow_fp16 = (float(softcap or 0.0) == 0.0 and os.environ.get("EXL3_DECODE_FP16_ACC", "1") != "0")
    fp16_qk = allow_fp16
    fp16_pv = allow_fp16 and quant_kv

    if rows >= 128:
        block_rows = 128
        h_blocks = triton.cdiv(rows, block_rows)
        if quant_kv:
            return block_rows, h_blocks, 128, 8, 3, 1, fp16_qk, fp16_pv
        return block_rows, h_blocks, 64, 8, 2, 1, fp16_qk, False

    if quant_kv:
        block_rows = 64
        h_blocks = triton.cdiv(rows, block_rows)
        return block_rows, h_blocks, 64, 4, 2, 2, fp16_qk, fp16_pv

    return None


def combine_subtiles(block_rows: int, hd_pad: int) -> tuple[int, int]:
    """(ROWS_SUB, D_SUB) for the combine kernel: the smallest sub-tile whose h32 rotation still
    forms a >= 16-row tl.dot (ROWS_SUB * D_SUB >= 512), D_SUB a multiple of 32."""
    d_sub = min(128, hd_pad)
    rows_sub = min(block_rows, max(1, 512 // d_sub))
    while rows_sub * d_sub < 512 and d_sub < hd_pad:
        d_sub *= 2
    if rows_sub * d_sub < 512:
        rows_sub, d_sub = block_rows, hd_pad
    return rows_sub, d_sub


_decode_sm_count = {}

def paged_attn_triton_decode(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: int | tuple[int, int] | None = None,
    softcap: float = 0.0,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_n: int | None = None,
    num_splits: int | None = None,
    max_kv_len: int | None = None,
    qc: tuple | None = None,            # (k_scales, v_scales, k_bits, v_bits): caches are packed int32
    pre_appended_len: int = 0,          # new tokens already written to the cache; count but don't append
    n_kv_heads_override: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    rel_bias: torch.Tensor | None = None,   # (bsz, q_len, q_heads, extent), see AttnArgs.rel_bias; sinks may
                                            # then also be per query, (bsz, q_len, q_heads)
    tree_mask: torch.Tensor | None = None,  # (bsz, q_len) int32 bitmask for draft tree verification
    pos_offsets: torch.Tensor | None = None,# (bsz, q_len) int32 relative depth of each tree node
) -> torch.Tensor:
    """Flash-decoding paged attention for short queries: the kv sequence is split across
    programs (sized from the block table, so no host sync on cache_seqlens) and reduced in a
    second pass. GQA sibling q heads share K/V tiles within a program."""
    _check_tensor("q", q)
    _check_tensor("block_table", block_table, None)
    _check_tensor("cache_seqlens", cache_seqlens, None)

    bsz, q_len, n_q_heads, head_dim = q.shape
    if qc is None:
        _check_tensor("k_cache", k_cache)
        _check_tensor("v_cache", v_cache)
        if q.ndim != 4 or k_cache.ndim != 4 or v_cache.ndim != 4:
            raise ValueError("q, k_cache and v_cache must be rank-4 tensors")
        _, page_size, n_kv_heads, cache_dim = k_cache.shape
        if v_cache.shape != k_cache.shape:
            raise ValueError("v_cache must have the same shape as k_cache")
        if cache_dim != head_dim:
            raise ValueError("q and cache head dimensions must match")
    else:
        page_size = k_cache.shape[1]
        n_kv_heads = n_kv_heads_override
    if not _same_device(q, k_cache, v_cache, block_table, cache_seqlens):
        raise ValueError("q, caches, block_table and cache_seqlens must be on the same CUDA device")
    if n_q_heads % n_kv_heads != 0:
        raise ValueError("n_q_heads must be divisible by n_kv_heads")
    if head_dim > 512:
        raise ValueError("paged_attn_triton_decode supports head_dim <= 512")
    if qc is not None and head_dim % 32 != 0:
        raise ValueError("quantized caches need head_dim to be a multiple of 32")
    hd_pad = triton.next_power_of_2(head_dim)   # tile width; non-power-of-two dims are zero-padded
    if q_len > 32:
        raise ValueError("paged_attn_triton_decode supports q_len <= 32")

    kv_append_len = pre_appended_len
    if k is not None or v is not None:
        if k is None or v is None:
            raise ValueError("k and v must be provided together")
        _check_tensor("k", k)
        _check_tensor("v", v)
        if k.shape[:1] != (bsz,) or k.shape[2:] != (n_kv_heads, head_dim):
            raise ValueError("k/v shape must be [batch, seqlen_new, kv_heads, head_dim]")
        kv_append_len = k.shape[1]

    if out is None:
        out = torch.empty_like(q)

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    window_left, window_right = _normalize_window(window_size)
    allow_factored = (q_len == 1) or _HAS_GATHER
    sinks, has_sinks, sink_rows, rel, rel_bank, rel_extent, d_rel = _prep_per_query(
        sinks, rel_bias, q, allow_factored = allow_factored, want_rev = True,
    )
    per_query = sink_rows or rel_extent > 0
    has_tree_mask = tree_mask is not None
    if has_tree_mask:
        if per_query:
            raise ValueError("paged_attn_triton_decode does not support tree_mask with per-query rel_bias/sinks")
        if pos_offsets is None:
            pos_offsets = torch.arange(q_len, dtype=torch.int32, device=q.device).unsqueeze(0).expand(bsz, q_len).contiguous()
        else:
            pos_offsets = pos_offsets.to(dtype=torch.int32, device=q.device).contiguous()
        tree_mask = tree_mask.to(dtype=torch.int32, device=q.device).contiguous()
    d_rel_pad = max(16, triton.next_power_of_2(d_rel)) if d_rel > 0 else 16
    if has_tree_mask:
        split_kernel = _paged_attn_decode_split_kernel_tree
    elif per_query:
        split_kernel = _paged_attn_decode_split_kernel_pq
    else:
        split_kernel = _paged_attn_decode_split_kernel

    if qc is not None:
        k_scales, v_scales, qck, qcv = qc
        h32 = _get_h32(q.device)
        if (
            k is None and kv_append_len == q_len and not per_query
            and block_n is None and num_splits is None and num_warps is None and num_stages is None
            and q.dtype == torch.float16 and out.dtype == torch.float16
            and k_scales.dtype == torch.float16 and v_scales.dtype == torch.float16
            and q.is_contiguous() and out.is_contiguous()
            and k_cache.is_contiguous() and v_cache.is_contiguous()
            and k_scales.is_contiguous() and v_scales.is_contiguous()
        ):
            sinks_arg = sinks if has_sinks else None
            if not ROCM and cuda_paged.serves_decode(
                q.device, head_dim, qck, qcv,
                q_len = q_len, n_q_heads = n_q_heads, n_kv_heads = n_kv_heads,
                page_size = page_size, causal = bool(causal),
                window_left = window_left, window_right = window_right, softcap = float(softcap or 0.0),
            ):
                with torch.cuda.device(q.device):
                    done = cuda_paged.decode_eager(
                        q, k_cache, v_cache, k_scales, v_scales, block_table, cache_seqlens,
                        qck, qcv, n_kv_heads, float(softmax_scale), bool(causal),
                        window_left, float(softcap or 0.0), sinks_arg, max_kv_len, out,
                    )
                if done is not None:
                    return done
            elif ROCM and rdna_paged.serves_decode(
                q.device, head_dim, qck, qcv, decode_row_layout(q_len, n_q_heads // n_kv_heads, hd_pad)[0],
                q_len = q_len, n_q_heads = n_q_heads, n_kv_heads = n_kv_heads,
                page_size = page_size, causal = bool(causal),
                window_left = window_left, window_right = window_right,
            ):
                with torch.cuda.device(q.device):
                    done = rdna_paged.decode_eager(
                        q, k_cache, v_cache, k_scales, v_scales, block_table, cache_seqlens,
                        qck, qcv, n_kv_heads, float(softmax_scale), bool(causal),
                        window_left, float(softcap or 0.0), sinks_arg, max_kv_len, out,
                    )
                if done is not None:
                    return done
    else:
        k_scales, v_scales, qck, qcv = q, q, 0, 0
        h32 = q

    group_size = n_q_heads // n_kv_heads
    wide = decode_wide_config(q.device, q_len, group_size, hd_pad, qck, qcv, softcap or 0.0, per_query)
    if wide is not None:
        block_rows, h_blocks, w_bn, w_warps, w_stages, target_mult, fp16_qk, fp16_pv = wide
        if num_warps is None:
            num_warps = w_warps
        if num_stages is None:
            num_stages = w_stages
        candidates = halving_ladder(w_bn) if block_n is None else [block_n]
    else:
        fp16_qk, fp16_pv = False, False
        target_mult = 2
        # K + V tiles in smem across num_stages; on small-smem devices the ladder halves the kv tile. Tile and
        # launch shape per backend / architecture (util/backend.py) unless the caller sets them
        cfg_block_n, cfg_warps, cfg_stages = attn_decode_config(q.device, hd_pad)
        if d_rel > 0 and q_len > 1 and not ROCM:
            # Multi-query factored bias gathers a (BLOCK_ROWS, T_W) fp16 slab: 8 warps / 1 stage avoids spills
            cfg_warps, cfg_stages = 8, 1
        if num_warps is None:
            num_warps = cfg_warps
        if num_stages is None:
            num_stages = cfg_stages
        candidates = halving_ladder(cfg_block_n) if block_n is None else [block_n]
        block_rows, h_blocks = decode_row_layout(q_len, group_size, hd_pad)
    num_pages_per_seq = block_table.shape[1]

    # Upper bound on kv length: caller-provided hint, else from the block table shape
    # (cache_seqlens stays on the device; no sync). A loose bound wastes split parallelism when
    # the table is allocated much larger than the live sequence
    max_k_len = num_pages_per_seq * page_size + kv_append_len
    if max_kv_len is not None:
        max_k_len = min(max_k_len, max_kv_len + kv_append_len)

    programs = bsz * n_kv_heads * h_blocks
    dev = q.device.index
    if dev not in _decode_sm_count:
        _decode_sm_count[dev] = torch.cuda.get_device_properties(q.device).multi_processor_count
    target = target_mult * _decode_sm_count[dev]

    def prepare(block_n):
        """Split count, partial buffers and the split kernel's argument list for one kv tile."""
        splits = num_splits
        if splits is None:
            splits = max(1, min(target // programs, triton.cdiv(max_k_len, 1 * block_n), 128))
        split_len = triton.cdiv(triton.cdiv(max_k_len, splits), block_n) * block_n
        if splits > 1:
            partial_o = torch.empty(programs * splits * block_rows * hd_pad, dtype = torch.float32, device = q.device)
            partial_ml = torch.empty(programs * splits * block_rows * 2, dtype = torch.float32, device = q.device)
        else:
            partial_o = q   # unused
            partial_ml = q  # unused
        t_w = triton.next_power_of_2(block_n + max(q_len - 1, 0)) if (d_rel > 0 and q_len > 1) else 16
        args = (
            q, k_cache, v_cache, block_table, cache_seqlens, out, partial_o, partial_ml,
            k_scales, v_scales, h32,
            split_len, num_pages_per_seq, splits, sinks,
        ) + ((rel, rel_bank) if per_query else ()) + ((tree_mask, pos_offsets) if has_tree_mask else ()) + (
            qck, qcv, q_len, kv_append_len, n_q_heads, n_kv_heads,
            page_size, head_dim, hd_pad, float(softmax_scale),
            bool(causal), int(window_left), int(window_right), float(softcap or 0.0),
            splits == 1, has_sinks, block_rows, block_n,
        ) + ((sink_rows, rel_extent, d_rel, d_rel_pad, t_w) if per_query else (fp16_qk, fp16_pv))
        return args, splits, partial_o, partial_ml

    with torch.cuda.device(q.device):
        pick_key = (head_dim, hd_pad, qck, qcv, q_len, block_rows, h_blocks, bool(causal), window_left >= 0,
                    window_right >= 0, has_sinks, fp16_qk, fp16_pv, has_tree_mask, num_warps, num_stages, candidates[0]) + \
                   ((sink_rows, rel_extent, d_rel, d_rel_pad) if per_query else ())
        block_n = pick_config(
            q.device, "paged_attn_decode", pick_key, candidates,
            lambda bn: shared_bytes(split_kernel, prepare(bn)[0],
                                    num_warps = num_warps, num_stages = num_stages))
        args, num_splits, partial_o, partial_ml = prepare(block_n)

        if k is not None and kv_append_len:
            _paged_kv_update(k, v, k_cache, v_cache, block_table, cache_seqlens, num_pages_per_seq, bsz, kv_append_len,
                             n_kv_heads, page_size, head_dim)

        split_kernel[(programs, num_splits)](
            *args, num_warps = num_warps, num_stages = num_stages,
        )

        if num_splits > 1:
            rows_sub, d_sub = combine_subtiles(block_rows, hd_pad)
            combine_kernel = _paged_attn_decode_combine_kernel_pq if sink_rows else _paged_attn_decode_combine_kernel
            r_subs = triton.cdiv(min(block_rows, q_len * group_size), rows_sub) if h_blocks == 1 else (block_rows // rows_sub)
            combine_kernel[(programs, r_subs * (hd_pad // d_sub))](
                partial_o, partial_ml, out, h32,
                num_splits, sinks, qcv, has_sinks, q_len, n_q_heads, n_kv_heads, head_dim, hd_pad, head_dim,
                block_rows, rows_sub, d_sub, *((True, out, False) if sink_rows else ()),
                num_warps=4, num_stages=1,
            )
    return out


def fn_triton_paged_attn_decode(args: AttnArgs) -> torch.Tensor | None:
    if (
        args.is_varlen() or
        not args.has_kv_cache() or
        args.q_len > 32 or
        args.dim > 512 or
        args.q.dtype != torch.float16 or
        args.k_cache.dtype != torch.float16
    ):
        return None

    if args.non_causal_spans:
        if args.per_query() or args.tree_mask is not None:
            return None
        arglist = get_non_causal_span_arglist(args)
        return torch.cat([paged_attn_triton_decode(**a) for a in arglist], dim=1)

    return paged_attn_triton_decode(
        q=args.q,
        k=args.k,
        v=args.v,
        k_cache=args.k_cache,
        v_cache=args.v_cache,
        block_table=args.block_table,
        cache_seqlens=args.cache_seqlens,
        causal=args.causal,
        softmax_scale=args.sm_scale,
        window_size=args.get_window_size(),
        softcap=args.softcap,
        sinks=args.sinks,
        max_kv_len=args.max_kv_len,
        rel_bias=args.rel_bias,
        tree_mask=args.tree_mask,
        pos_offsets=args.pos_offsets,
    )


@triton.jit
def _paged_attn_prefill_inner(
    q_tile, acc, m, l,
    k_cache, v_cache, block_table_b,
    k_scales, v_scales,
    kv_head, offs_n_base, n_start, n_end,
    q_abs, valid_row,
    qk_scale_log2e, total_k_len,
    rel, rel_row,        # relative bias table and each row's element offset into it (REL_EXTENT > 0)
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT,         # runtime: span-dependent for non-causal (VLM) spans
    WINDOW_RIGHT,        # runtime
    HAS_WINDOW_LEFT: tl.constexpr,
    HAS_WINDOW_RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    MASKED: tl.constexpr,
    SRC_NEW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REL_EXTENT: tl.constexpr,  # > 0: add rel[row, d] to the logit of the key d positions back, d < REL_EXTENT
    WIDE_INDEX: tl.constexpr = False,
):
    """One pass over kv tiles [n_start, n_end). With MASKED = False the tiles are known to be
    fully inside the causal/window region for every row and all bounds/mask logic is skipped.
    With SRC_NEW the k_cache/v_cache arguments are contiguous (rows, kv_heads, head_dim) base
    pointers pre-offset so the absolute kv index addresses them directly (block table unused).
    HD_PAD > head_dim zero-pads the head width (masked loads, fp16 sources only need it)."""
    offs_d = tl.arange(0, HD_PAD)
    d_mask = offs_d < head_dim
    gpt = n_kv_heads * head_dim // 32
    # On CUDA fp16 cache at HD_PAD >= 256 (4-warp 64x32 tile, register-saturated at 255 regs),
    # hoisting the loop-invariant 2D offset tensors + keeping 64-bit base_row live across
    # QK/softmax/V increases stack spills (+3-11% slower on sm_86/89/120); keep scalar lookup for
    # HD_PAD < 256, quantized direct loads (which pass 1D offs_n_base without 2D hoisted offsets),
    # ROCm (8-warp tiles), and giant caches (>= 2^31 elements) that need 64-bit cache indexing
    SCALAR_PAGE: tl.constexpr = (page_size % BLOCK_N == 0) and (_ROCM or HD_PAD < 256 or QCK > 0 or QCV > 0 or WIDE_INDEX)
    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + offs_n_base
        if SRC_NEW:
            k_ptrs = k_cache + ((offs_n[None, :] * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            if HD_PAD > head_dim:
                if MASKED:
                    k_tile = tl.load(k_ptrs, mask = (offs_n[None, :] < n_end) & d_mask[:, None], other = 0.0)
                else:
                    k_tile = tl.load(k_ptrs, mask = d_mask[:, None], other = 0.0)
            elif MASKED:
                k_tile = tl.load(k_ptrs, mask = offs_n[None, :] < n_end, other = 0.0)
            else:
                k_tile = tl.load(k_ptrs)
        elif SCALAR_PAGE:
            phys = tl.load(block_table_b + n0 // page_size)
            base_row = phys.to(tl.int64) * page_size + (n0 % page_size)
            if QCK > 0:
                k_tile = _qc_load_kt(
                    k_cache + base_row * (gpt * QCK), k_scales + base_row * gpt,
                    offs_n_base, kv_head, offs_d, offs_n < n_end, QCK, n_kv_heads, head_dim, HD_PAD, MASKED,
                )
            else:
                k_base = k_cache + (base_row * n_kv_heads + kv_head) * head_dim
                k_ptrs = k_base + offs_n_base[None, :] * (n_kv_heads * head_dim) + offs_d[:, None]
                if HD_PAD > head_dim:
                    if MASKED:
                        k_tile = tl.load(k_ptrs, mask = (offs_n[None, :] < n_end) & d_mask[:, None], other = 0.0)
                    else:
                        k_tile = tl.load(k_ptrs, mask = d_mask[:, None], other = 0.0)
                elif MASKED:
                    k_tile = tl.load(k_ptrs, mask = offs_n[None, :] < n_end, other = 0.0)
                else:
                    k_tile = tl.load(k_ptrs)
        else:
            page = offs_n // page_size
            page_off = offs_n - page * page_size
            if MASKED:
                phys = tl.load(block_table_b + page, mask = offs_n < n_end, other = 0)
            else:
                phys = tl.load(block_table_b + page)
            tok_rows = phys * page_size + page_off
            if QCK > 0:
                k_tile = _qc_load_kt(k_cache, k_scales, tok_rows, kv_head, offs_d, offs_n < n_end, QCK, n_kv_heads, head_dim, HD_PAD, MASKED)
            else:
                k_ptrs = k_cache + ((tok_rows[None, :] * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
                if HD_PAD > head_dim:
                    if MASKED:
                        k_tile = tl.load(k_ptrs, mask = (offs_n[None, :] < n_end) & d_mask[:, None], other = 0.0)
                    else:
                        k_tile = tl.load(k_ptrs, mask = d_mask[:, None], other = 0.0)
                elif MASKED:
                    k_tile = tl.load(k_ptrs, mask = offs_n[None, :] < n_end, other = 0.0)
                else:
                    k_tile = tl.load(k_ptrs)

        scores = tl.dot(q_tile, k_tile)
        if SOFTCAP > 0.0:
            scores = (2.0 / (1.0 + tl.exp2(scores * (-2.0 * qk_scale_log2e / SOFTCAP))) - 1.0) * (SOFTCAP * 1.4426950408889634)
        else:
            scores = scores * qk_scale_log2e
        if REL_EXTENT > 0:
            # (log2 domain, as the scores)
            dist = q_abs[:, None] - offs_n[None, :]
            bias = tl.load(rel + rel_row[:, None] + dist,
                           mask = valid_row[:, None] & (dist >= 0) & (dist < REL_EXTENT), other = 0.0)
            scores += bias.to(tl.float32) * 1.4426950408889634

        if MASKED:
            valid = valid_row[:, None] & (offs_n[None, :] < n_end)
            if CAUSAL:
                valid = valid & (offs_n[None, :] <= q_abs[:, None])
            if HAS_WINDOW_LEFT:
                valid = valid & (offs_n[None, :] >= q_abs[:, None] - WINDOW_LEFT)
            if HAS_WINDOW_RIGHT:
                valid = valid & (offs_n[None, :] <= q_abs[:, None] + WINDOW_RIGHT)
            scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis = 1))
        if MASKED:
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        else:
            m_exp = m_new
        p = tl.exp2(scores - m_exp[:, None])
        if MASKED:
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        else:
            alpha = tl.exp2(m - m_exp)
        l = l * alpha + tl.sum(p, axis = 1)

        if SRC_NEW:
            v_ptrs = v_cache + ((offs_n[:, None] * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
            if HD_PAD > head_dim:
                if MASKED:
                    v_tile = tl.load(v_ptrs, mask = (offs_n[:, None] < n_end) & d_mask[None, :], other = 0.0)
                else:
                    v_tile = tl.load(v_ptrs, mask = d_mask[None, :], other = 0.0)
            elif MASKED:
                v_tile = tl.load(v_ptrs, mask = offs_n[:, None] < n_end, other = 0.0)
            else:
                v_tile = tl.load(v_ptrs)
        elif SCALAR_PAGE:
            if QCV > 0:
                v_tile = _qc_load_v(
                    v_cache + base_row * (gpt * QCV), v_scales + base_row * gpt,
                    offs_n_base, kv_head, offs_d, offs_n < n_end, QCV, n_kv_heads, head_dim, HD_PAD, MASKED,
                )
            else:
                v_base = v_cache + (base_row * n_kv_heads + kv_head) * head_dim
                v_ptrs = v_base + offs_n_base[:, None] * (n_kv_heads * head_dim) + offs_d[None, :]
                if HD_PAD > head_dim:
                    if MASKED:
                        v_tile = tl.load(v_ptrs, mask = (offs_n[:, None] < n_end) & d_mask[None, :], other = 0.0)
                    else:
                        v_tile = tl.load(v_ptrs, mask = d_mask[None, :], other = 0.0)
                elif MASKED:
                    v_tile = tl.load(v_ptrs, mask = offs_n[:, None] < n_end, other = 0.0)
                else:
                    v_tile = tl.load(v_ptrs)
        else:
            if QCV > 0:
                v_tile = _qc_load_v(v_cache, v_scales, tok_rows, kv_head, offs_d, offs_n < n_end, QCV, n_kv_heads, head_dim, HD_PAD, MASKED)
            else:
                v_ptrs = v_cache + ((tok_rows[:, None] * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
                if HD_PAD > head_dim:
                    if MASKED:
                        v_tile = tl.load(v_ptrs, mask = (offs_n[:, None] < n_end) & d_mask[None, :], other = 0.0)
                    else:
                        v_tile = tl.load(v_ptrs, mask = d_mask[None, :], other = 0.0)
                elif MASKED:
                    v_tile = tl.load(v_ptrs, mask = offs_n[:, None] < n_end, other = 0.0)
                else:
                    v_tile = tl.load(v_ptrs)
        acc *= alpha[:, None]
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        m = m_new
    return acc, m, l


@triton.jit
def _paged_attn_prefill_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    out,
    partial_o,
    partial_ml,
    k_scales,
    v_scales,
    h32,
    k_new,
    v_new,
    sinks,
    rel,                 # (bsz, q_len, n_q_heads, REL_EXTENT) fp16 relative bias table, unused without
    num_splits,          # runtime: only enters the split-span arithmetic; IS_SPLIT gates the code
    resume: tl.constexpr,              # constexpr: reload the running state of the earlier kv slices (staging)
    IS_SPLIT: tl.constexpr,   # num_splits > 1: store partials for the combine pass
    NEW_KV: tl.constexpr,     # 0: all kv in cache; 1: kv >= cache_seqlens[b] read from k_new/v_new;
                              # 2: like 1 but the cache is known empty (keeps the maskless split)
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    q_len,               # runtime: chunk length varies per job; only masks and address math
    kv_append_len,       # runtime
    kv_offset,           # runtime: first kv position of this call's window; != 0 only with NEW_KV == 0
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    num_pages_per_seq,   # runtime: block-table width can grow without recompiling
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,      # power of two >= head_dim: tile width, zero-padded columns
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT,         # runtime: span-dependent for non-causal (VLM) spans
    WINDOW_RIGHT,        # runtime
    HAS_WINDOW_LEFT: tl.constexpr,
    HAS_WINDOW_RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    WIDE_INDEX: tl.constexpr,  # int64 q/out/partial index math (element offsets past 2^31)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINK_ROWS: tl.constexpr,   # sinks hold one logit per (batch, query, q head) instead of one per q head
    REL_EXTENT: tl.constexpr,  # > 0: relative bias on the logits of the REL_EXTENT nearest keys (rel)
):
    """FA2-style prefill over the paged cache: BLOCK_M query rows of one head per program;
    unmasked interior kv tiles take a maskless fast path, only the causal boundary and the
    sequence tail run with masking."""
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0) if CAUSAL else tl.program_id(0)
    bh = tl.program_id(1)
    split = tl.program_id(2)
    batch = bh // n_q_heads
    q_head = bh - batch * n_q_heads
    group_size = n_q_heads // n_kv_heads
    kv_head = q_head // group_size

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len - kv_offset

    # Bounds: rows of this block attend to kv [n_lo, n_hi); tiles strictly below the smallest
    # causal boundary in the block (and inside the window for every row) need no masking. With
    # num_splits > 1 the range is further divided across programs and reduced in a second pass
    # (grid-quantization fix: SM counts rarely divide the program count, and at 1 block/SM a
    # partial trailing wave of full-length programs costs up to a third of the runtime)
    q_abs_min = total_k_len - q_len + pid_m * BLOCK_M
    if CAUSAL:
        n_hi = tl.minimum(q_abs_min + BLOCK_M, total_k_len)
    elif HAS_WINDOW_RIGHT:
        n_hi = tl.minimum(q_abs_min + BLOCK_M + WINDOW_RIGHT, total_k_len)
    else:
        n_hi = total_k_len
    if NEW_KV == 0:
        # Sliced staging: a call covers one block-table slice, and the caller's table width
        # already covers ceil((cache_seqlens[b] + kv_append_len) / page_size) so a single
        # unsliced call is unaffected
        n_hi = tl.minimum(n_hi, num_pages_per_seq * page_size)
    n_lo = 0
    if HAS_WINDOW_LEFT:
        n_lo = tl.maximum(0, q_abs_min - WINDOW_LEFT)
        n_lo = (n_lo // BLOCK_N) * BLOCK_N
    if IS_SPLIT:
        span = tl.cdiv(tl.cdiv(tl.maximum(n_hi - n_lo, 0), num_splits), BLOCK_N) * BLOCK_N
        s_lo = n_lo + split * span
        s_hi = tl.minimum(s_lo + span, n_hi)
        if s_lo >= s_hi:
            # Empty split (or staging slice with no keys for this block): if resuming, existing
            # partial_o/partial_ml stay intact; otherwise write -inf/0 to partial_ml and exit
            # without loading q_tile or writing partial_o.
            if not resume:
                if WIDE_INDEX:
                    pid_lin = ((pid_m * tl.num_programs(1) + bh) * num_splits + split).to(tl.int64)
                else:
                    pid_lin = (pid_m * tl.num_programs(1) + bh) * num_splits + split
                rows = tl.arange(0, BLOCK_M)
                ml_base = pid_lin * BLOCK_M * 2
                tl.store(partial_ml + ml_base + rows * 2, tl.full((BLOCK_M,), -float("inf"), tl.float32))
                tl.store(partial_ml + ml_base + rows * 2 + 1, tl.zeros((BLOCK_M,), tl.float32))
            return
    else:
        s_lo = n_lo
        s_hi = n_hi

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HD_PAD)
    d_mask = offs_d < head_dim
    valid_row = offs_m < q_len

    # q/out element offsets reach q_len * n_q_heads * head_dim, past int32 at ~64k rows for
    # 32-head/256-dim geometry: widen the row term. Conditional on the wrapper detecting a
    # tensor past the boundary, so common geometries keep pure int32 index math
    if WIDE_INDEX:
        row64 = (batch * q_len + offs_m[:, None]).to(tl.int64)
    else:
        row64 = batch * q_len + offs_m[:, None]
    q_ptrs = q + ((row64 * n_q_heads + q_head) * head_dim + offs_d[None, :])
    q_tile = tl.load(q_ptrs, mask = valid_row[:, None] & d_mask[None, :], other = 0.0)
    if QCK > 0:
        q_tile = _rot_h32(q_tile, h32, BLOCK_M, HD_PAD)

    q_abs = total_k_len - q_len + offs_m
    qk_scale_log2e = scale * 1.4426950408889634
    if WIDE_INDEX:
        rel_row = ((batch * q_len + offs_m).to(tl.int64) * n_q_heads + q_head) * REL_EXTENT
    else:
        rel_row = ((batch * q_len + offs_m) * n_q_heads + q_head) * REL_EXTENT

    if resume:
        # Sliced staging: continue the running softmax state of the earlier slices, in the same
        # slot the combine pass reads back
        if WIDE_INDEX:
            pid_lin = ((pid_m * tl.num_programs(1) + bh) * num_splits + split).to(tl.int64)
        else:
            pid_lin = (pid_m * tl.num_programs(1) + bh) * num_splits + split
        rows = tl.arange(0, BLOCK_M)
        acc = tl.load(partial_o + pid_lin * BLOCK_M * HD_PAD + rows[:, None] * HD_PAD + offs_d[None, :]).to(tl.float32)
        ml_base = pid_lin * BLOCK_M * 2
        m = tl.load(partial_ml + ml_base + rows * 2).to(tl.float32)
        l = tl.load(partial_ml + ml_base + rows * 2 + 1).to(tl.float32)
    else:
        m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        l = tl.full((BLOCK_M,), 0.0, tl.float32)
        acc = tl.zeros((BLOCK_M, HD_PAD), tl.float32)
    offs_n_base = tl.arange(0, BLOCK_N)
    block_table_b = block_table + batch * num_pages_per_seq

    if NEW_KV > 0:
        # Base pointers for the direct-kv source: absolute kv index n >= past addresses row
        # (n - past) of the (bsz, kv_append_len, kvh, hd) tensors
        past = total_k_len - kv_append_len
        k_new_b = k_new + ((batch * kv_append_len - past).to(tl.int64) * n_kv_heads) * head_dim
        v_new_b = v_new + ((batch * kv_append_len - past).to(tl.int64) * n_kv_heads) * head_dim
    else:
        past = total_k_len
        k_new_b = k_new
        v_new_b = v_new

    if NEW_KV == 1:
        # Dual source: the cached keys run masked (the boundary at `past` breaks their tile alignment)
        acc, m, l = _paged_attn_prefill_inner(
            q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head,
            offs_n_base, s_lo, tl.minimum(s_hi, past), q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
            n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
            True, False, BLOCK_N, REL_EXTENT, WIDE_INDEX,
        )
        n_new = tl.maximum(s_lo, past)
        if CAUSAL and HAS_WINDOW_LEFT:
            # New keys under a causal window (sliding-window attention), in tiles from n_new on: the tiles
            # between the window's left edge for the last row of the block and the causal edge for the first
            # are whole for every row and need no masking (a right window never cuts a causal key)
            n_in = tl.minimum(
                n_new + tl.cdiv(tl.maximum(q_abs_min + BLOCK_M - 1 - WINDOW_LEFT - n_new, 0), BLOCK_N) * BLOCK_N, s_hi)
            n_out = n_new + (tl.maximum(tl.minimum(q_abs_min + 1, s_hi) - n_new, 0) // BLOCK_N) * BLOCK_N
            n_out = tl.minimum(tl.maximum(n_out, n_in), s_hi)
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, n_new, n_in, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                True, True, BLOCK_N, REL_EXTENT,
            )
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, n_in, n_out, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                False, True, BLOCK_N, REL_EXTENT,
            )
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, n_out, s_hi, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                True, True, BLOCK_N, REL_EXTENT,
            )
        else:
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, n_new, s_hi, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                True, True, BLOCK_N, REL_EXTENT,
            )
    elif NEW_KV == 2:
        # Cache known empty: same structure as the cache path, reading the contiguous source
        if CAUSAL and not HAS_WINDOW_LEFT and not HAS_WINDOW_RIGHT:
            n_full = tl.maximum(((q_abs_min + 1) // BLOCK_N) * BLOCK_N, 0)
            n_near = s_lo
            if REL_EXTENT > 0:
                # Tiles that every row of the block sees from REL_EXTENT positions back or more: no bias
                n_near = tl.minimum(tl.maximum(((q_abs_min - REL_EXTENT + 1) // BLOCK_N) * BLOCK_N, s_lo),
                                    tl.minimum(n_full, s_hi))
                acc, m, l = _paged_attn_prefill_inner(
                    q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                    offs_n_base, s_lo, n_near, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                    n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                    False, True, BLOCK_N, 0,
                )
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, n_near, tl.minimum(n_full, s_hi), q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                False, True, BLOCK_N, REL_EXTENT,
            )
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, tl.maximum(n_full, s_lo), s_hi, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                True, True, BLOCK_N, REL_EXTENT,
            )
        elif CAUSAL and HAS_WINDOW_LEFT:
            n_in = tl.minimum(
                s_lo + tl.cdiv(tl.maximum(q_abs_min + BLOCK_M - 1 - WINDOW_LEFT - s_lo, 0), BLOCK_N) * BLOCK_N, s_hi)
            n_out = s_lo + (tl.maximum(tl.minimum(q_abs_min + 1, s_hi) - s_lo, 0) // BLOCK_N) * BLOCK_N
            n_out = tl.minimum(tl.maximum(n_out, n_in), s_hi)
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, s_lo, n_in, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                True, True, BLOCK_N, REL_EXTENT,
            )
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, n_in, n_out, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                False, True, BLOCK_N, REL_EXTENT,
            )
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, n_out, s_hi, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                True, True, BLOCK_N, REL_EXTENT,
            )
        elif not CAUSAL and not HAS_WINDOW_LEFT and not HAS_WINDOW_RIGHT:
            n_full = s_lo + (tl.maximum(s_hi - s_lo, 0) // BLOCK_N) * BLOCK_N
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, s_lo, n_full, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                False, True, BLOCK_N, REL_EXTENT,
            )
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, n_full, s_hi, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                True, True, BLOCK_N, REL_EXTENT,
            )
        else:
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_new_b, v_new_b, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, s_lo, s_hi, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, 0, 0, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                True, True, BLOCK_N, REL_EXTENT,
            )
    elif CAUSAL and not HAS_WINDOW_LEFT and not HAS_WINDOW_RIGHT:
        n_full = tl.maximum(((q_abs_min + 1) // BLOCK_N) * BLOCK_N, 0)
        n_near = s_lo
        if REL_EXTENT > 0:
            # (as above: no bias on the tiles beyond its extent for every row)
            n_near = tl.minimum(tl.maximum(((q_abs_min - REL_EXTENT + 1) // BLOCK_N) * BLOCK_N, s_lo),
                                tl.minimum(n_full, s_hi))
            acc, m, l = _paged_attn_prefill_inner(
                q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head,
                offs_n_base, s_lo, n_near, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
                n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
                False, False, BLOCK_N, 0, WIDE_INDEX,
            )
        acc, m, l = _paged_attn_prefill_inner(
            q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head,
            offs_n_base, n_near, tl.minimum(n_full, s_hi), q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
            n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
            False, False, BLOCK_N, REL_EXTENT, WIDE_INDEX,
        )
        acc, m, l = _paged_attn_prefill_inner(
            q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head,
            offs_n_base, tl.maximum(n_full, s_lo), s_hi, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
            n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
            True, False, BLOCK_N, REL_EXTENT, WIDE_INDEX,
        )
    elif CAUSAL and HAS_WINDOW_LEFT:
        n_in = tl.minimum(
            s_lo + tl.cdiv(tl.maximum(q_abs_min + BLOCK_M - 1 - WINDOW_LEFT - s_lo, 0), BLOCK_N) * BLOCK_N, s_hi)
        n_out = s_lo + (tl.maximum(tl.minimum(q_abs_min + 1, s_hi) - s_lo, 0) // BLOCK_N) * BLOCK_N
        n_out = tl.minimum(tl.maximum(n_out, n_in), s_hi)
        acc, m, l = _paged_attn_prefill_inner(
            q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head,
            offs_n_base, s_lo, n_in, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
            n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
            True, False, BLOCK_N, REL_EXTENT, WIDE_INDEX,
        )
        acc, m, l = _paged_attn_prefill_inner(
            q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head,
            offs_n_base, n_in, n_out, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
            n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
            False, False, BLOCK_N, REL_EXTENT, WIDE_INDEX,
        )
        acc, m, l = _paged_attn_prefill_inner(
            q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head,
            offs_n_base, n_out, s_hi, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
            n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
            True, False, BLOCK_N, REL_EXTENT, WIDE_INDEX,
        )
    elif not CAUSAL and not HAS_WINDOW_LEFT and not HAS_WINDOW_RIGHT:
        n_full = s_lo + (tl.maximum(s_hi - s_lo, 0) // BLOCK_N) * BLOCK_N
        acc, m, l = _paged_attn_prefill_inner(
            q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head,
            offs_n_base, s_lo, n_full, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
            n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
            False, False, BLOCK_N, REL_EXTENT, WIDE_INDEX,
        )
        acc, m, l = _paged_attn_prefill_inner(
            q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head,
            offs_n_base, n_full, s_hi, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
            n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
            True, False, BLOCK_N, REL_EXTENT, WIDE_INDEX,
        )
    else:
        acc, m, l = _paged_attn_prefill_inner(
            q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head,
            offs_n_base, s_lo, s_hi, q_abs, valid_row, qk_scale_log2e, total_k_len, rel, rel_row,
            n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, CAUSAL, WINDOW_LEFT, WINDOW_RIGHT, HAS_WINDOW_LEFT, HAS_WINDOW_RIGHT, SOFTCAP,
            True, False, BLOCK_N, REL_EXTENT, WIDE_INDEX,
        )

    if IS_SPLIT:
        # partial_o offsets reach programs * num_splits * BLOCK_M * head_dim: widen
        if WIDE_INDEX:
            pid_lin = ((pid_m * tl.num_programs(1) + bh) * num_splits + split).to(tl.int64)
        else:
            pid_lin = (pid_m * tl.num_programs(1) + bh) * num_splits + split
        po_base = pid_lin * BLOCK_M * HD_PAD
        tl.store(partial_o + po_base + tl.arange(0, BLOCK_M)[:, None] * HD_PAD + offs_d[None, :], acc)
        ml_base = pid_lin * BLOCK_M * 2
        tl.store(partial_ml + ml_base + tl.arange(0, BLOCK_M) * 2, m)
        tl.store(partial_ml + ml_base + tl.arange(0, BLOCK_M) * 2 + 1, l)
    else:
        if HAS_SINKS:
            # m/l live in the log2 domain here, so the sink logit is scaled by log2(e)
            if SINK_ROWS:
                sink = tl.load(sinks + (batch * q_len + offs_m) * n_q_heads + q_head,
                               mask = valid_row, other = 0.0).to(tl.float32) * 1.4426950408889634
            else:
                sink = tl.load(sinks + q_head).to(tl.float32) * 1.4426950408889634
            m_top = tl.maximum(m, sink)
            alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_top))
            acc = acc * alpha_s[:, None]
            l = l * alpha_s + tl.exp2(sink - m_top)
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        if QCV > 0:
            out_tile = _rot_h32(out_tile, h32, BLOCK_M, HD_PAD)
        out_ptrs = out + ((row64 * n_q_heads + q_head) * head_dim + offs_d[None, :])
        tl.store(out_ptrs, out_tile, mask = valid_row[:, None] & d_mask[None, :])


@triton.jit
def _paged_attn_prefill_combine_kernel(
    partial_o,
    partial_ml,
    out,
    h32,
    sinks,
    num_splits,          # runtime: loop bound
    QCV: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    q_len,               # runtime: only masks and address math
    n_q_heads: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SINK_ROWS: tl.constexpr,   # sinks hold one logit per (batch, query, q head)
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // n_q_heads
    q_head = bh - batch * n_q_heads

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HD_PAD)
    d_mask = offs_d < head_dim
    rows = tl.arange(0, BLOCK_M)
    # same int32 overflow considerations as the prefill kernel: partial and out offsets widen
    if WIDE_INDEX:
        pid_lin = ((pid_m * tl.num_programs(1) + bh) * num_splits).to(tl.int64)
    else:
        pid_lin = (pid_m * tl.num_programs(1) + bh) * num_splits

    m_max = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    for sp in range(num_splits):
        m_s = tl.load(partial_ml + (pid_lin + sp) * BLOCK_M * 2 + rows * 2)
        m_max = tl.maximum(m_max, m_s)
    if HAS_SINKS:
        # partials are in the log2 domain; scale the sink logit by log2(e)
        if SINK_ROWS:
            sink = tl.load(sinks + (batch * q_len + offs_m) * n_q_heads + q_head,
                           mask = offs_m < q_len, other = 0.0).to(tl.float32) * 1.4426950408889634
        else:
            sink = tl.load(sinks + q_head).to(tl.float32) * 1.4426950408889634
        m_max = tl.maximum(m_max, sink)
    m_safe = tl.where(m_max == -float("inf"), 0.0, m_max)

    l_sum = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HD_PAD), tl.float32)
    for sp in range(num_splits):
        ml_base = (pid_lin + sp) * BLOCK_M * 2
        m_s = tl.load(partial_ml + ml_base + rows * 2)
        if tl.max(m_s, axis = 0) > -float("inf"):
            l_s = tl.load(partial_ml + ml_base + rows * 2 + 1)
            active = m_s != -float("inf")
            w = tl.where(active, tl.exp2(m_s - m_safe), 0.0)
            o_s = tl.load(partial_o + (pid_lin + sp) * BLOCK_M * HD_PAD + rows[:, None] * HD_PAD + offs_d[None, :],
                          mask = active[:, None], other = 0.0)
            acc += o_s * w[:, None]
            l_sum += l_s * w

    if HAS_SINKS:
        l_sum += tl.exp2(sink - m_safe)
    out_tile = acc / tl.where(l_sum[:, None] == 0.0, 1.0, l_sum[:, None])
    if QCV > 0:
        out_tile = _rot_h32(out_tile, h32, BLOCK_M, HD_PAD)
    if WIDE_INDEX:
        row64 = (batch * q_len + offs_m[:, None]).to(tl.int64)
    else:
        row64 = batch * q_len + offs_m[:, None]
    out_ptrs = out + ((row64 * n_q_heads + q_head) * head_dim + offs_d[None, :])
    tl.store(out_ptrs, out_tile, mask = (offs_m[:, None] < q_len) & d_mask[None, :])


# ---- Factored relative-bias prefill kernels (Inkling2) ----------------------------------------------------
# Avoids materializing the (bsz, q_len, n_q_heads, extent) bias table in global memory by computing
# r_tile @ bank_slice on Tensor Cores in square (BLOCK_M == BLOCK_N) rolling slabs via tl.gather.
# Full-attention layers split keys beyond REL_EXTENT into a separate far pass so far tiles keep wide
# BLOCK_M=128 tiles with zero bias overhead; windowed and short-context calls run a single fused pass.

@triton.jit
def _paged_attn_prefill_rel_far_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    k_new,
    v_new,
    out_acc,
    out_m,
    out_l,
    q_len,
    kv_append_len,
    num_pages_per_seq,
    NEW_KV: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    scale: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NEAR_ALIGN: tl.constexpr,
):
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // n_q_heads
    q_head = bh - batch * n_q_heads
    kv_head = q_head // (n_q_heads // n_kv_heads)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HD_PAD)
    d_mask = offs_d < head_dim
    valid_row = offs_m < q_len

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    q_abs_0 = total_k_len - q_len + pid_m * BLOCK_M
    n_near = tl.maximum(((q_abs_0 - REL_EXTENT + 1) // NEAR_ALIGN) * NEAR_ALIGN, 0)

    if WIDE_INDEX:
        row_lin = (batch * q_len + offs_m).to(tl.int64) * n_q_heads + q_head
    else:
        row_lin = (batch * q_len + offs_m) * n_q_heads + q_head

    if n_near <= 0:
        tl.store(out_m + row_lin, tl.full((BLOCK_M,), -float("inf"), tl.float32), mask = valid_row)
        tl.store(out_l + row_lin, tl.zeros((BLOCK_M,), tl.float32), mask = valid_row)
        return

    q_ptrs = q + (row_lin[:, None] * head_dim + offs_d[None, :])
    q_tile = tl.load(q_ptrs, mask = valid_row[:, None] & d_mask[None, :], other = 0.0)
    block_table_b = block_table + batch * num_pages_per_seq
    qk_scale_log2e = scale * 1.4426950408889634
    offs_n_base = tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, HD_PAD), dtype = tl.float32)
    m = tl.full((BLOCK_M,), -float("inf"), dtype = tl.float32)
    l = tl.zeros((BLOCK_M,), dtype = tl.float32)

    if NEW_KV > 0:
        past = total_k_len - kv_append_len
        k_new_b = k_new + ((batch * kv_append_len - past).to(tl.int64) * n_kv_heads) * head_dim
        v_new_b = v_new + ((batch * kv_append_len - past).to(tl.int64) * n_kv_heads) * head_dim
    else:
        past = total_k_len
        k_new_b = k_new
        v_new_b = v_new

    if NEW_KV != 2:
        c_hi = tl.minimum(n_near, past)
        for n0 in range(0, c_hi, BLOCK_N):
            offs_n = n0 + offs_n_base
            if page_size % BLOCK_N == 0:
                phys = tl.load(block_table_b + n0 // page_size)
                base_row = phys.to(tl.int64) * page_size + (n0 % page_size)
                k_ptrs = k_cache + (base_row * n_kv_heads + kv_head) * head_dim + offs_n_base[None, :] * (n_kv_heads * head_dim) + offs_d[:, None]
                v_ptrs = v_cache + (base_row * n_kv_heads + kv_head) * head_dim + offs_n_base[:, None] * (n_kv_heads * head_dim) + offs_d[None, :]
            else:
                page = offs_n // page_size
                page_off = offs_n - page * page_size
                phys = tl.load(block_table_b + page, mask = offs_n < c_hi, other = 0)
                k_ptrs = k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
                v_ptrs = v_cache + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
            if NEW_KV == 1:
                if HD_PAD > head_dim:
                    k_tile = tl.load(k_ptrs, mask = (offs_n[None, :] < c_hi) & d_mask[:, None], other = 0.0)
                else:
                    k_tile = tl.load(k_ptrs, mask = offs_n[None, :] < c_hi, other = 0.0)
            elif HD_PAD > head_dim:
                k_tile = tl.load(k_ptrs, mask = d_mask[:, None], other = 0.0)
            else:
                k_tile = tl.load(k_ptrs)
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e
            if NEW_KV == 1:
                scores = tl.where(offs_n[None, :] < c_hi, scores, -float("inf"))
            m_new = tl.maximum(m, tl.max(scores, axis = 1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
            l = l * alpha + tl.sum(p, axis = 1)
            if NEW_KV == 1:
                if HD_PAD > head_dim:
                    v_tile = tl.load(v_ptrs, mask = (offs_n[:, None] < c_hi) & d_mask[None, :], other = 0.0)
                else:
                    v_tile = tl.load(v_ptrs, mask = offs_n[:, None] < c_hi, other = 0.0)
            elif HD_PAD > head_dim:
                v_tile = tl.load(v_ptrs, mask = d_mask[None, :], other = 0.0)
            else:
                v_tile = tl.load(v_ptrs)
            acc *= alpha[:, None]
            acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
            m = m_new

    if NEW_KV > 0:
        for n0 in range(past, n_near, BLOCK_N):
            offs_n = n0 + offs_n_base
            k_ptrs = k_new_b + ((offs_n[None, :] * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            v_ptrs = v_new_b + ((offs_n[:, None] * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
            if HD_PAD > head_dim:
                k_tile = tl.load(k_ptrs, mask = (offs_n[None, :] < n_near) & d_mask[:, None], other = 0.0)
            else:
                k_tile = tl.load(k_ptrs, mask = offs_n[None, :] < n_near, other = 0.0)
            scores = tl.dot(q_tile, k_tile) * qk_scale_log2e
            if NEW_KV == 1:
                scores = tl.where(offs_n[None, :] < n_near, scores, -float("inf"))
            m_new = tl.maximum(m, tl.max(scores, axis = 1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
            l = l * alpha + tl.sum(p, axis = 1)
            if HD_PAD > head_dim:
                v_tile = tl.load(v_ptrs, mask = (offs_n[:, None] < n_near) & d_mask[None, :], other = 0.0)
            else:
                v_tile = tl.load(v_ptrs, mask = offs_n[:, None] < n_near, other = 0.0)
            acc *= alpha[:, None]
            acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
            m = m_new

    tl.store(out_m + row_lin, m, mask = valid_row)
    tl.store(out_l + row_lin, l, mask = valid_row)
    tl.store(out_acc + row_lin[:, None] * HD_PAD + offs_d[None, :], acc, mask = valid_row[:, None])


@triton.jit
def _prefill_rel_rolling_loop(
    q_tile, r_tile, acc, m, l,
    k_src, v_src, block_table_b, rel_bank,
    kv_head, offs_n_base, n_start, n_end_loop,
    q_abs, q_abs_0, valid_row, qk_scale_log2e, n_end_mask,
    n_in, n_out,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    D_REL: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    WINDOW_LEFT,
    HAS_WINDOW_LEFT: tl.constexpr,
    SRC_NEW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REL_EXTENT: tl.constexpr,
):
    offs_d = tl.arange(0, HD_PAD)
    d_mask = offs_d < head_dim
    offs_r = tl.arange(0, D_REL_PAD)
    rel_mask = offs_r < D_REL

    d_hi = (q_abs_0 - n_start) + offs_n_base
    b_hi = tl.load(
        rel_bank + offs_r[:, None] * REL_EXTENT + d_hi[None, :],
        mask = rel_mask[:, None] & (d_hi[None, :] >= 0) & (d_hi[None, :] < REL_EXTENT),
        other = 0.0,
    )
    T_hi = tl.dot(r_tile, b_hi).to(tl.float16)

    for n0 in range(n_start, n_end_loop, BLOCK_N):
        offs_n = n0 + offs_n_base
        if SRC_NEW:
            k_ptrs = k_src + ((offs_n[None, :] * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            v_ptrs = v_src + ((offs_n[:, None] * n_kv_heads + kv_head) * head_dim + offs_d[None, :])
        elif page_size % BLOCK_N == 0:
            phys = tl.load(block_table_b + n0 // page_size)
            base_row = phys.to(tl.int64) * page_size + (n0 % page_size)
            k_ptrs = k_src + (base_row * n_kv_heads + kv_head) * head_dim + offs_n_base[None, :] * (n_kv_heads * head_dim) + offs_d[:, None]
            v_ptrs = v_src + (base_row * n_kv_heads + kv_head) * head_dim + offs_n_base[:, None] * (n_kv_heads * head_dim) + offs_d[None, :]
        else:
            page = offs_n // page_size
            page_off = offs_n - page * page_size
            phys = tl.load(block_table_b + page, mask = offs_n < n_end_mask, other = 0)
            k_ptrs = k_src + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None])
            v_ptrs = v_src + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :])

        if HD_PAD > head_dim:
            k_tile = tl.load(k_ptrs, mask = (offs_n[None, :] < n_end_mask) & d_mask[:, None], other = 0.0)
        else:
            k_tile = tl.load(k_ptrs, mask = offs_n[None, :] < n_end_mask, other = 0.0)
        scores = tl.dot(q_tile, k_tile) * qk_scale_log2e

        d_lo = (q_abs_0 - n0 - BLOCK_N) + offs_n_base
        b_lo = tl.load(
            rel_bank + offs_r[:, None] * REL_EXTENT + d_lo[None, :],
            mask = rel_mask[:, None] & (d_lo[None, :] >= 0) & (d_lo[None, :] < REL_EXTENT),
            other = 0.0,
        )
        T_lo = tl.dot(r_tile, b_lo).to(tl.float16)
        om = tl.arange(0, BLOCK_M)
        on = tl.arange(0, BLOCK_N)
        g_idx = (om[:, None] - on[None, :]) & (BLOCK_N - 1)
        scores += tl.where(
            om[:, None] >= on[None, :],
            tl.gather(T_hi, g_idx, axis = 1),
            tl.gather(T_lo, g_idx, axis = 1),
        ).to(tl.float32)
        T_hi = T_lo

        if (n0 < n_in) | (n0 >= n_out):
            valid = valid_row[:, None] & (offs_n[None, :] < n_end_mask) & (offs_n[None, :] <= q_abs[:, None])
            if HAS_WINDOW_LEFT:
                valid = valid & (offs_n[None, :] >= q_abs[:, None] - WINDOW_LEFT)
            scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis = 1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l = l * alpha + tl.sum(p, axis = 1)

        if HD_PAD > head_dim:
            v_tile = tl.load(v_ptrs, mask = (offs_n[:, None] < n_end_mask) & d_mask[None, :], other = 0.0)
        else:
            v_tile = tl.load(v_ptrs, mask = offs_n[:, None] < n_end_mask, other = 0.0)
        acc *= alpha[:, None]
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        m = m_new

    return acc, m, l


@triton.jit
def _paged_attn_prefill_rel_fused_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    out,
    k_new,
    v_new,
    sinks,
    r_states,
    rel_bank,
    in_acc,
    in_m,
    in_l,
    q_len,
    kv_append_len,
    num_pages_per_seq,
    WINDOW_LEFT,
    NEW_KV: tl.constexpr,
    RESUME_FAR: tl.constexpr,
    FAR_BLOCK_M: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    D_REL: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    scale: tl.constexpr,
    HAS_WINDOW_LEFT: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    SINK_ROWS: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    REL_EXTENT: tl.constexpr,
):
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // n_q_heads
    q_head = bh - batch * n_q_heads
    kv_head = q_head // (n_q_heads // n_kv_heads)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HD_PAD)
    d_mask = offs_d < head_dim
    valid_row = offs_m < q_len

    total_k_len = tl.load(cache_seqlens + batch) + kv_append_len
    q_abs_0 = total_k_len - q_len + pid_m * BLOCK_M
    q_abs = total_k_len - q_len + offs_m

    if WIDE_INDEX:
        row_lin = (batch * q_len + offs_m).to(tl.int64) * n_q_heads + q_head
    else:
        row_lin = (batch * q_len + offs_m) * n_q_heads + q_head

    q_ptrs = q + (row_lin[:, None] * head_dim + offs_d[None, :])
    q_tile = tl.load(q_ptrs, mask = valid_row[:, None] & d_mask[None, :], other = 0.0)

    offs_r = tl.arange(0, D_REL_PAD)
    rel_mask = offs_r < D_REL
    r_ptrs = r_states + (row_lin[:, None] * D_REL + offs_r[None, :])
    r_tile = tl.load(r_ptrs, mask = valid_row[:, None] & rel_mask[None, :], other = 0.0)
    # Pre-scale r_tile by log2(e) once so rolling T_hi/T_lo dots land directly in log2 domain
    r_tile = (r_tile.to(tl.float32) * 1.4426950408889634).to(tl.float16)

    block_table_b = block_table + batch * num_pages_per_seq
    qk_scale_log2e = scale * 1.4426950408889634
    offs_n_base = tl.arange(0, BLOCK_N)

    n_hi = tl.minimum(q_abs_0 + BLOCK_M, total_k_len)
    if RESUME_FAR:
        far_q_abs_0 = total_k_len - q_len + ((pid_m * BLOCK_M) // FAR_BLOCK_M) * FAR_BLOCK_M
        n_lo = tl.maximum(((far_q_abs_0 - REL_EXTENT + 1) // BLOCK_N) * BLOCK_N, 0)
        if n_lo > 0:
            m = tl.load(in_m + row_lin, mask = valid_row, other = -float("inf"))
            l = tl.load(in_l + row_lin, mask = valid_row, other = 0.0)
            acc = tl.load(in_acc + row_lin[:, None] * HD_PAD + offs_d[None, :], mask = valid_row[:, None], other = 0.0)
        else:
            m = tl.full((BLOCK_M,), -float("inf"), dtype = tl.float32)
            l = tl.zeros((BLOCK_M,), dtype = tl.float32)
            acc = tl.zeros((BLOCK_M, HD_PAD), dtype = tl.float32)
    else:
        n_lo = 0
        if HAS_WINDOW_LEFT:
            n_lo = tl.maximum(((q_abs_0 - WINDOW_LEFT) // BLOCK_N) * BLOCK_N, 0)
        m = tl.full((BLOCK_M,), -float("inf"), dtype = tl.float32)
        l = tl.zeros((BLOCK_M,), dtype = tl.float32)
        acc = tl.zeros((BLOCK_M, HD_PAD), dtype = tl.float32)

    if NEW_KV > 0:
        past = total_k_len - kv_append_len
        k_new_b = k_new + ((batch * kv_append_len - past).to(tl.int64) * n_kv_heads) * head_dim
        v_new_b = v_new + ((batch * kv_append_len - past).to(tl.int64) * n_kv_heads) * head_dim
    else:
        past = total_k_len
        k_new_b = k_new
        v_new_b = v_new

    if NEW_KV == 1:
        c_hi = tl.minimum(n_hi, past)
        if n_lo < c_hi:
            # Past cached tiles run masked (past may not align to BLOCK_N)
            acc, m, l = _prefill_rel_rolling_loop(
                q_tile, r_tile, acc, m, l, k_cache, v_cache, block_table_b, rel_bank,
                kv_head, offs_n_base, n_lo, c_hi, q_abs, q_abs_0, valid_row, qk_scale_log2e, c_hi,
                c_hi, c_hi, n_kv_heads, page_size, head_dim, HD_PAD, D_REL, D_REL_PAD,
                WINDOW_LEFT, HAS_WINDOW_LEFT, False, BLOCK_M, BLOCK_N, REL_EXTENT,
            )
        n_new = tl.maximum(n_lo, past)
        if n_new < n_hi:
            if HAS_WINDOW_LEFT:
                n_in = tl.minimum(
                    n_new + tl.cdiv(tl.maximum(q_abs_0 + BLOCK_M - 1 - WINDOW_LEFT - n_new, 0), BLOCK_N) * BLOCK_N, n_hi)
            else:
                n_in = n_new
            n_out = n_new + (tl.maximum(tl.minimum(q_abs_0 + 1, n_hi) - n_new, 0) // BLOCK_N) * BLOCK_N
            n_out = tl.minimum(tl.maximum(n_out, n_in), n_hi)
            acc, m, l = _prefill_rel_rolling_loop(
                q_tile, r_tile, acc, m, l, k_new_b, v_new_b, block_table_b, rel_bank,
                kv_head, offs_n_base, n_new, n_hi, q_abs, q_abs_0, valid_row, qk_scale_log2e, total_k_len,
                n_in, n_out, n_kv_heads, page_size, head_dim, HD_PAD, D_REL, D_REL_PAD,
                WINDOW_LEFT, HAS_WINDOW_LEFT, True, BLOCK_M, BLOCK_N, REL_EXTENT,
            )
    else:
        if n_lo < n_hi:
            if HAS_WINDOW_LEFT:
                n_in = tl.minimum(
                    n_lo + tl.cdiv(tl.maximum(q_abs_0 + BLOCK_M - 1 - WINDOW_LEFT - n_lo, 0), BLOCK_N) * BLOCK_N, n_hi)
            else:
                n_in = n_lo
            n_out = n_lo + (tl.maximum(tl.minimum(q_abs_0 + 1, n_hi) - n_lo, 0) // BLOCK_N) * BLOCK_N
            n_out = tl.minimum(tl.maximum(n_out, n_in), n_hi)
            acc, m, l = _prefill_rel_rolling_loop(
                q_tile, r_tile, acc, m, l,
                k_new_b if NEW_KV == 2 else k_cache,
                v_new_b if NEW_KV == 2 else v_cache,
                block_table_b, rel_bank,
                kv_head, offs_n_base, n_lo, n_hi, q_abs, q_abs_0, valid_row, qk_scale_log2e, total_k_len,
                n_in, n_out, n_kv_heads, page_size, head_dim, HD_PAD, D_REL, D_REL_PAD,
                WINDOW_LEFT, HAS_WINDOW_LEFT, NEW_KV == 2, BLOCK_M, BLOCK_N, REL_EXTENT,
            )

    if HAS_SINKS:
        if SINK_ROWS:
            sink = tl.load(sinks + row_lin, mask = valid_row, other = -float("inf")).to(tl.float32) * 1.4426950408889634
        else:
            sink = tl.load(sinks + q_head).to(tl.float32) * 1.4426950408889634
        m_all = tl.maximum(m, sink)
        m_exp = tl.where(m_all == -float("inf"), 0.0, m_all)
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l = l * alpha + tl.exp2(sink - m_exp)
        acc = acc * alpha[:, None]

    inv_l = tl.where(l > 0.0, 1.0 / l, 0.0)
    out_tile = (acc * inv_l[:, None]).to(tl.float16)
    tl.store(out + (row_lin[:, None] * head_dim + offs_d[None, :]), out_tile,
             mask = valid_row[:, None] & d_mask[None, :])


# Pipeline-stage pick for the quantized-cache prefill kernel: the in-loop dequant leaves the
# kernel near the register cliff, and which side of it a given (bits, head_dim, arch) point
# lands on flips between one and two stages (measured spans -75%..+85% with no usable static
# rule, and 4090/5090 disagree per point). Measure both once per kernel family -- the key is
# all launch constants, so this settles after one prefill per family -- and cache the winner.
# EXL3_QC_PREFILL_NS=1/2 forces a stage count for A/B testing (read once at import)
_qc_prefill_ns_cache = {}
_qc_prefill_ns_env = int(os.environ.get("EXL3_QC_PREFILL_NS", "0") or "0")

def _pick_qc_prefill_num_stages(key, launch):
    num_stages = _qc_prefill_ns_cache.get(key)
    if num_stages is not None:
        return num_stages
    best = None
    for cand in (2, 1):
        launch(cand)  # compile + warm up
        start = torch.cuda.Event(enable_timing = True)
        end = torch.cuda.Event(enable_timing = True)
        start.record()
        for _ in range(3):
            launch(cand)
        end.record()
        end.synchronize()
        t = start.elapsed_time(end)
        if best is None or t < best[0]:
            best = (t, cand)
    _qc_prefill_ns_cache[key] = best[1]
    return best[1]


def _window_prefill_ok(q, q_len, window_left, window_right, softcap, has_sinks):
    """Conditions the whole-window SDPA shortcut and the fa75 staged sub-path share: a causal fp16 chunk
    past the minimum q length, over a dense fp16 window, with no window / softcap / sinks (SDPA and fa75
    mask only causally), and the sm_75 window path enabled"""
    return (
        q_len > 8 and window_left < 0 and window_right < 0 and not softcap and not has_sinks and
        q.dtype == torch.float16 and _sdpa_prefill(q.device)
    )


def paged_attn_triton_prefill(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    k_cache: torch.Tensor | None,
    v_cache: torch.Tensor | None,
    block_table: torch.Tensor | None,
    cache_seqlens: torch.Tensor | None,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: int | tuple[int, int] | None = None,
    softcap: float = 0.0,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    num_splits: int | None = None,
    max_kv_len: int | None = None,
    staging_pages: int | None = None,
    qc: tuple | None = None,
    pre_appended_len: int = 0,
    n_kv_heads_override: int | None = None,
    k_new: torch.Tensor | None = None,
    v_new: torch.Tensor | None = None,
    rel_bias: torch.Tensor | None = None,   # (bsz, q_len, q_heads, extent), see AttnArgs.rel_bias; sinks may
                                            # then also be per query, (bsz, q_len, q_heads)
) -> torch.Tensor:
    """Prefill (large q_len) attention over the paged cache.

    Two ways to supply new K/V: `k`/`v` are appended to the cache before attention (the cache
    must have room); `k_new`/`v_new` are attended directly from the contiguous tensors without
    touching the cache -- kv positions at or above cache_seqlens[b] read from them. The direct
    form also works without a cache at all (k_cache = None), covering plain non-cached
    attention."""
    _check_tensor("q", q)

    bsz, q_len, n_q_heads, head_dim = q.shape
    new_kv_mode = 0
    if k_new is not None or v_new is not None:
        if k_new is None or v_new is None:
            raise ValueError("k_new and v_new must be provided together")
        if k is not None or qc is not None or pre_appended_len:
            raise ValueError("k_new/v_new cannot be combined with k/v, qc or pre_appended_len")
        _check_tensor("k_new", k_new)
        _check_tensor("v_new", v_new)
        new_kv_mode = 1 if k_cache is not None else 2

    if k_cache is None:
        if new_kv_mode != 2:
            raise ValueError("k_cache required unless attending directly over k_new/v_new")
        n_kv_heads = k_new.shape[2]
        page_size = 256
        zeros = _get_zeros_i32(q.device, bsz)
        block_table = zeros.view(bsz, 1)
        cache_seqlens = zeros
        k_cache = q  # never dereferenced: the page ranges are empty
        v_cache = q
    elif qc is None:
        _check_tensor("k_cache", k_cache)
        _check_tensor("v_cache", v_cache)
        _, page_size, n_kv_heads, cache_dim = k_cache.shape
        if v_cache.shape != k_cache.shape:
            raise ValueError("v_cache must have the same shape as k_cache")
        if cache_dim != head_dim:
            raise ValueError("q and cache head dimensions must match")
    else:
        page_size = k_cache.shape[1]
        n_kv_heads = n_kv_heads_override
    _check_tensor("block_table", block_table, None)
    _check_tensor("cache_seqlens", cache_seqlens, None)
    if n_q_heads % n_kv_heads != 0:
        raise ValueError("n_q_heads must be divisible by n_kv_heads")
    if head_dim > 512:
        raise ValueError("paged_attn_triton_prefill supports head_dim <= 512")
    if qc is not None and head_dim % 32 != 0:
        raise ValueError("quantized caches need head_dim to be a multiple of 32")
    hd_pad = triton.next_power_of_2(head_dim)   # tile width; non-power-of-two dims are zero-padded

    kv_append_len = pre_appended_len
    if k is not None or v is not None:
        if k is None or v is None:
            raise ValueError("k and v must be provided together")
        _check_tensor("k", k)
        _check_tensor("v", v)
        if k.shape[:1] != (bsz,) or k.shape[2:] != (n_kv_heads, head_dim):
            raise ValueError("k/v shape must be [batch, seqlen_new, kv_heads, head_dim]")
        kv_append_len = k.shape[1]
    if new_kv_mode:
        if k_new.shape[:1] != (bsz,) or k_new.shape[2:] != (n_kv_heads, head_dim):
            raise ValueError("k_new/v_new shape must be [batch, seqlen_new, kv_heads, head_dim]")
        if v_new.shape != k_new.shape:
            raise ValueError("v_new must have the same shape as k_new")
        kv_append_len = k_new.shape[1]

    if out is None:
        out = torch.empty_like(q)

    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    window_left, window_right = _normalize_window(window_size)

    # Runtime-compiled windowed prefill (CUDA sm_80+ and ROCm RDNA3/4) for quantized and FP16 caches
    _rtc_pf_common = (
        new_kv_mode == 0 and kv_append_len == q_len and rel_bias is None
        and (sinks is None or (isinstance(sinks, torch.Tensor) and sinks.ndim == 1))
        and block_m is None and block_n is None and num_warps is None and num_stages is None and num_splits is None
        and q.dtype == torch.float16 and out.dtype == torch.float16
        and q.is_contiguous() and out.is_contiguous()
        and k_cache.is_contiguous() and v_cache.is_contiguous()
    )
    if _rtc_pf_common and qc is not None:
        k_scales_r, v_scales_r, qck_r, qcv_r = qc
        if (
            _qc_staging == 1 and k is None
            and k_scales_r.dtype == torch.float16 and v_scales_r.dtype == torch.float16
            and k_scales_r.is_contiguous() and v_scales_r.is_contiguous()
        ):
            sinks_r, has_sinks_r = _prep_sinks(sinks, n_q_heads, q) if sinks is not None else (None, False)
            sinks_arg = sinks_r if has_sinks_r else None
            if not ROCM and cuda_paged.serves_prefill(
                q.device, head_dim, qck_r, qcv_r,
                q_len = q_len, page_size = page_size, causal = bool(causal),
                window_left = window_left, window_right = window_right,
            ):
                with torch.cuda.device(q.device):
                    done = cuda_paged.prefill(
                        q, k_cache, v_cache, k_scales_r, v_scales_r, block_table, cache_seqlens,
                        qck_r, qcv_r, n_kv_heads, float(softmax_scale), max_kv_len, out,
                        causal = bool(causal), window_left = window_left,
                        softcap = float(softcap or 0.0), sinks = sinks_arg,
                        staging_pages = staging_pages,
                    )
                if done is not None:
                    return done
            elif ROCM and rdna_paged.serves_prefill(
                q.device, head_dim, qck_r, qcv_r,
                q_len = q_len, page_size = page_size, causal = bool(causal),
                window_left = window_left, window_right = window_right,
            ):
                with torch.cuda.device(q.device):
                    done = rdna_paged.prefill(
                        q, k_cache, v_cache, k_scales_r, v_scales_r, block_table, cache_seqlens,
                        qck_r, qcv_r, n_kv_heads, float(softmax_scale), max_kv_len, out,
                        causal = bool(causal), window_left = window_left,
                        softcap = float(softcap or 0.0), sinks = sinks_arg,
                        staging_pages = staging_pages,
                    )
                if done is not None:
                    return done
    elif _rtc_pf_common and qc is None and k_cache.dtype == torch.float16 and v_cache.dtype == torch.float16:
        rtc_mod = None
        if not ROCM and cuda_paged.serves_prefill(
            q.device, head_dim, 0, 0,
            q_len = q_len, page_size = page_size, causal = bool(causal),
            window_left = window_left, window_right = window_right,
        ):
            rtc_mod = cuda_paged
        elif ROCM and rdna_paged.serves_prefill(
            q.device, head_dim, 0, 0,
            q_len = q_len, page_size = page_size, causal = bool(causal),
            window_left = window_left, window_right = window_right,
        ):
            rtc_mod = rdna_paged
        if rtc_mod is not None:
            sinks_r, has_sinks_r = _prep_sinks(sinks, n_q_heads, q) if sinks is not None else (None, False)
            sinks_arg = sinks_r if has_sinks_r else None
            with torch.cuda.device(q.device):
                if k is not None and kv_append_len:
                    _paged_kv_update(
                        k, v, k_cache, v_cache, block_table, cache_seqlens, block_table.shape[1],
                        bsz, kv_append_len, n_kv_heads, page_size, head_dim,
                    )
                done = rtc_mod.prefill(
                    q, k_cache, v_cache, q, q, block_table, cache_seqlens,
                    0, 0, n_kv_heads, float(softmax_scale), max_kv_len, out,
                    causal = bool(causal), window_left = window_left,
                    softcap = float(softcap or 0.0), sinks = sinks_arg,
                    staging_pages = staging_pages,
                )
            if done is not None:
                return done
            # If prefill declined (e.g. short context <= 512 tokens) after appending k/v, avoid double-append below
            if k is not None and kv_append_len:
                k = None
                v = None

    staging_slices = None
    if qc is not None:
        k_scales, v_scales, qck, qcv = qc
        h32 = _get_h32(q.device)

        # Two-pass quantized-cache prefill: dequantize the referenced window once into a compact
        # fp16 scratch and run the fp16 kernel over it. In-kernel dequant re-expands every kv
        # tile once per (q block x sibling q head) -- measured 6-26% slower than fp16 depending
        # on bitrate, unrecoverable by tile/stage tuning -- while the one-shot dequant pass costs
        # ~2% of the kernel and the fp16 kernel runs at full speed. Compute-bound chunks only;
        # short query batches stay on the direct path, which reads less gmem
        # (causal only: VLM span chunks fan out into several wrapper calls over the same window,
        # which would repeat the dequant pass per span -- those keep the direct path.) The
        # scratch is a per-call transient of a fixed size per layer: _qc_staging_pages pages per
        # sequence, or the caller's staging_pages (the bounded window QSA's dense regime can
        # reach), whichever is larger. A window wider than that is staged one slice at a time
        # into the same buffer; the fixed pre-reserved allocation is the loader's budget
        # contract (Attention.autosplit_extra_measure). The window dequantized is the block-table
        # span (a job's pages, not the pool), narrowed further when the caller bounds the past
        # length. Workspaces are not kept as statics: the old pool-sized static held a full fp16
        # copy of the cache for the life of the process
        if (_qc_staging == 1 and q_len >= qc_prefill_two_pass_min_q(q.device)
                and new_kv_mode == 0 and k is None and causal):
            from ...ext import exllamav3_ext as ext
            npps_w = block_table.shape[1]
            if max_kv_len is not None:
                npps_w = min(npps_w, -(-(max_kv_len + kv_append_len) // page_size))
                if npps_w < block_table.shape[1] or not block_table.is_contiguous():
                    block_table = block_table[:, :npps_w].contiguous()
            n_kvh = n_kv_heads_override
            w = min(npps_w, max(1, max(_qc_staging_pages, staging_pages or 0)))
            kd = torch.empty((bsz * w, page_size, n_kvh, head_dim), dtype = torch.half, device = q.device)
            vd = torch.empty((bsz * w, page_size, n_kvh, head_dim), dtype = torch.half, device = q.device)
            if w == npps_w:
                ext.dequant_cache_paged_window(
                    k_cache, k_scales, kd, v_cache, v_scales, vd,
                    cache_seqlens, block_table, page_size, kv_append_len, 0.0,
                )
                block_table = _get_identity_bt(q.device, bsz * npps_w).view(bsz, npps_w)
            else:
                # The dequant compacts the block-table slice it is given into scratch page 0.. and
                # stops at its own cache_seqlens[b] + bonus_len: a slice wider than the row still
                # writes the whole slice, but the attention loop's own bound is the slice-local
                # length, so the extra pages are never read
                staging_slices = (k_cache, k_scales, v_cache, v_scales, kd, vd, block_table, w, npps_w)
            k_cache, v_cache = kd, vd
            qc = None
            k_scales, v_scales, qck, qcv = q, q, 0, 0
            h32 = q
    else:
        k_scales, v_scales, qck, qcv = q, q, 0, 0
        h32 = q

    factored_ok = (
        isinstance(rel_bias, tuple) and _HAS_GATHER and causal and
        (softcap or 0.0) == 0.0 and hd_pad <= 128 and
        qc is None and staging_slices is None and
        block_m is None and block_n is None and num_warps is None and num_stages is None and num_splits is None
    )
    sinks, has_sinks, sink_rows, rel, rel_bank, rel_extent, d_rel = _prep_per_query(
        sinks, rel_bias, q, allow_factored = factored_ok, want_rev = False,
    )

    # Fused factored relative-bias prefill (Inkling2): computes r_tile @ bank on Tensor Cores in square
    # 64x64 rolling slabs via tl.gather, eliminating the (bsz, q_len, n_q_heads, extent) global bias table.
    # Full-attention layers run far keys (> rel_extent) in a wider 128-row pass first so far tiles keep
    # full throughput with zero bias overhead; windowed and short-context calls run one fused pass.
    if d_rel > 0:
        d_rel_pad = max(16, triton.next_power_of_2(d_rel))
        num_pages_per_seq = block_table.shape[1]
        wide_index = bsz * q_len * n_q_heads * max(hd_pad, d_rel) >= 1 << 31
        bound_kv = q_len if new_kv_mode == 2 else (
            min(num_pages_per_seq * page_size + kv_append_len, max_kv_len + kv_append_len)
            if max_kv_len is not None else num_pages_per_seq * page_size + kv_append_len
        )
        need_far = (window_left < 0) and (bound_kv > rel_extent)
        kn_arg = k_new if new_kv_mode else q
        vn_arg = v_new if new_kv_mode else q

        with torch.cuda.device(q.device):
            if k is not None and kv_append_len:
                _paged_kv_update(k, v, k_cache, v_cache, block_table, cache_seqlens, num_pages_per_seq, bsz,
                                 kv_append_len, n_kv_heads, page_size, head_dim)

            far_bm = 128
            if need_far:
                far_acc = torch.empty((bsz * q_len * n_q_heads * hd_pad,), dtype = torch.float32, device = q.device)
                far_m = torch.empty((bsz * q_len * n_q_heads,), dtype = torch.float32, device = q.device)
                far_l = torch.empty((bsz * q_len * n_q_heads,), dtype = torch.float32, device = q.device)
                blackwell_far = not ROCM and device_capability(q.device)[0] >= 10
                far_cands = (
                    [(128, 32, 4, 3), (128, 64, 8, 2), (128, 32, 8, 2), (128, 32, 4, 2), (128, 32, 8, 1), (64, 32, 4, 1)]
                    if blackwell_far else
                    [(128, 64, 8, 2), (128, 32, 8, 2), (128, 32, 4, 2), (128, 32, 8, 1), (64, 32, 4, 1)]
                )
                far_key = (head_dim, hd_pad, new_kv_mode, page_size, rel_extent, wide_index)
                def _far_args(cfg):
                    bm_, bn_, nw_, ns_ = cfg
                    return (
                        q, k_cache, v_cache, block_table, cache_seqlens, kn_arg, vn_arg,
                        far_acc, far_m, far_l,
                        q_len, kv_append_len, num_pages_per_seq, new_kv_mode,
                        n_q_heads, n_kv_heads, page_size, head_dim, hd_pad, float(softmax_scale),
                        rel_extent, wide_index, bm_, bn_, 64,
                    ), nw_, ns_
                far_cfg = pick_config(
                    q.device, "paged_attn_prefill_rel_far", far_key, far_cands,
                    lambda c: shared_bytes(_paged_attn_prefill_rel_far_kernel, _far_args(c)[0],
                                           num_warps = c[2], num_stages = c[3]),
                )
                far_bm = far_cfg[0]
                f_args, f_nw, f_ns = _far_args(far_cfg)
                _paged_attn_prefill_rel_far_kernel[(triton.cdiv(q_len, far_bm), bsz * n_q_heads)](
                    *f_args, num_warps = f_nw, num_stages = f_ns,
                )
            else:
                far_acc = far_m = far_l = q

            near_cands = [(64, 64, 8, 2), (64, 64, 8, 1), (64, 64, 4, 1)]
            near_key = (head_dim, hd_pad, d_rel, d_rel_pad, new_kv_mode, need_far, far_bm,
                        window_left >= 0, has_sinks, sink_rows, wide_index, page_size, rel_extent)
            def _near_args(cfg):
                bm_, bn_, nw_, ns_ = cfg
                return (
                    q, k_cache, v_cache, block_table, cache_seqlens, out, kn_arg, vn_arg,
                    sinks, rel, rel_bank, far_acc, far_m, far_l,
                    q_len, kv_append_len, num_pages_per_seq, int(window_left),
                    new_kv_mode, need_far, far_bm, n_q_heads, n_kv_heads, page_size,
                    head_dim, hd_pad, d_rel, d_rel_pad, float(softmax_scale),
                    window_left >= 0, has_sinks, sink_rows, wide_index, bm_, bn_, rel_extent,
                ), nw_, ns_
            near_cfg = pick_config(
                q.device, "paged_attn_prefill_rel_fused", near_key, near_cands,
                lambda c: shared_bytes(_paged_attn_prefill_rel_fused_kernel, _near_args(c)[0],
                                       num_warps = c[2], num_stages = c[3]),
            )
            n_args, n_nw, n_ns = _near_args(near_cfg)
            _paged_attn_prefill_rel_fused_kernel[(triton.cdiv(q_len, near_cfg[0]), bsz * n_q_heads)](
                *n_args, num_warps = n_nw, num_stages = n_ns,
            )
        return out

    # sm_75: a prefill chunk over a dense fp16 cache (the staged window above, or the fp16 cache itself)
    # attends through SDPA / fa75 instead of the Triton kernel (util/backend.py). The direct quantized
    # kernel is kept for what the staging pass left out (short chunks below its threshold, non-causal).
    # Sliced staging only reaches SDPA through the fa75 sub-path below: SDPA exposes no lse, so a sliced
    # window cannot merge through it, while fa75 writes the unnormalized (o, m, l) the combine needs
    if (
        staging_slices is None and
        qc is None and k_cache is not None and new_kv_mode == 0 and causal and
        _window_prefill_ok(q, q_len, window_left, window_right, softcap, has_sinks)
    ):
        from .torch import sdpa_prefill_paged
        with torch.cuda.device(q.device):
            if k is not None and kv_append_len:
                _paged_kv_update(k, v, k_cache, v_cache, block_table, cache_seqlens, block_table.shape[1], bsz,
                                 kv_append_len, n_kv_heads, page_size, head_dim)
            return sdpa_prefill_paged(q, k_cache, v_cache, block_table, cache_seqlens, kv_append_len, causal,
                                      softmax_scale, out)

    # Tile configs by head_dim, sized for ~100 KB of smem. Four warps over a 64-row tile keep
    # each warp on whole 16-row MMA tiles; eight warps split the rows below that granularity
    # and stall the dots (issue #384). Blackwell prefers narrower kv tiles and a third stage
    # (HIP reports the gfx generation as the major version, so the threshold only applies to CUDA)
    blackwell = not ROCM and device_capability(q.device)[0] >= 10
    if hd_pad <= 128:
        cfg = (128, 32, 4, 3) if blackwell else (128, 32, 4, 2)
    elif hd_pad <= 256:
        cfg = (64, 32, 4, 2)
    else:
        cfg = (32, 16, 4, 2)
    # Relative bias: every thread also carries its share of a (q tile, kv tile) bias tile, which puts the stock
    # tiles past the register cliff on Ampere, Ada and Blackwell alike. Eight warps over a wide kv tile stay
    # below it. A windowed call takes the bias on every tile and wants half the q rows; without a window most
    # tiles lie beyond the bias (they skip it) and the full q tile serves those better
    if rel_extent and hd_pad <= 128:
        cfg = (64, 128, 8, 1) if window_left >= 0 else (128, 128, 8, 1)
    # RDNA (wave32): eight warps over a 128-row q tile, so each wave still owns whole 16-row WMMA tiles;
    # at head_dim 256 (fp16 cache) a single stage keeps the tile inside the 64 KB LDS. Sliced staging
    # reloads the BLOCK_M x 256 fp32 accumulator on resume (128 KB at BLOCK_M=128 > 64 KB LDS), so skip
    # straight to (64, 32, 8, 1) instead of letting tile_ladder step down to the spilling 4-warp (64, 32, 4, 2).
    if ROCM:
        if hd_pad <= 128:
            cfg = (128, 32, 8, 2)
        elif hd_pad <= 256 and qc is None:
            if q.shape[1] >= 128 and staging_slices is None:
                cfg = (128, 32, 8, 2 if gfx_arch(q.device) == "gfx1100" else 1)
            else:
                cfg = (64, 32, 8, 1)
    # Pre-Ampere (Turing/Volta, 64 KB per-block smem; the C++ EXL3_SM75 gate is
    # __CUDA_ARCH__ < 800, the same class): the stock tiles overcommit the device's budget,
    # and the ladder's first fit starves the mma pipeline -- at hd_pad 256 it is
    # (32, 32, 2, 2), which fits exactly but runs at 2 warps per block. Measured on a 2080 Ti
    # (hd 256, GQA 16/4, q_len 1792): (16, 32, 8, 2) is ~6x faster (17.6 vs 118.3 ms): the
    # narrower q tile doubles the program count and the 8 warps keep the dots fed, the kv tile
    # stays intact. The other hd_pad ranges halve the q tile only (unmeasured: no pre-Ampere
    # model at those dims).
    if not ROCM and device_capability(q.device)[0] < 8:
        cfg = (16, 32, 8, 2) if hd_pad == 256 else (max(16, cfg[0] // 2), cfg[1], cfg[2], cfg[3])
    forced = (block_m, block_n, num_warps, num_stages)
    if qc is not None and block_n is None:
        # compact plane tiles stage fewer smem bytes than fp16: wider kv tiles pay off. Wide
        # bit widths at large head_dim overstep the ~99 KB smem budget with the non-causal loop
        # structure (measured boundary: head_dim >= 256 with k_bits + v_bits >= 13), so halve
        # the kv tile there. num_stages is picked per family below
        bn = max(16, min(128, 16384 // hd_pad))
        if hd_pad >= 256 and qck + qcv >= 13 and bn > 16:
            bn //= 2
        # A kv tile of 64 or wider leaves four warps holding a 128-row fp32 accumulator plus the
        # k and v tiles: that spills on every architecture, and on sm_120 ptxas's register
        # allocation collapses outright for the q_len % 16 != 0 specialization (tens of KB of
        # local memory per thread). CUDA then sizes the context's local-memory pool for full
        # device occupancy on the first launch and never returns it, so the process keeps
        # gigabytes of VRAM after the model is unloaded. Eight warps halve the per-thread
        # accumulator and remove the spill; the smem ladder below still steps down where the
        # 8-warp, 3-stage tile does not fit (head_dim 128 at k8/v8 on Blackwell)
        warps = 8 if bn >= 64 and not ROCM else cfg[2]
        cfg = (cfg[0], bn, warps, cfg[3])
    if block_m is None and q_len <= 32 and cfg[0] > 32 and not rel_extent:
        cfg = (32, cfg[1], cfg[2], cfg[3])
    stock = tuple(f if f is not None else c for f, c in zip(forced, cfg))
    # Caller-forced values pin the config; otherwise the ladder is walked against the device's
    # shared memory budget (smem.py), which only steps below the stock tiles on small devices
    candidates = [stock] if any(f is not None for f in forced) else tile_ladder(*stock)
    num_stages_forced = forced[3] is not None

    num_pages_per_seq = block_table.shape[1]
    dev = q.device.index
    if dev not in _decode_sm_count:
        _decode_sm_count[dev] = torch.cuda.get_device_properties(q.device).multi_processor_count
    sms = _decode_sm_count[dev]

    def kv_splits(block_m, num_pages_):
        """Split the kv range when the grid would quantize badly against the SM count (uniform
        full-length programs at 1 block/SM leave a mostly idle trailing wave). Pick the split
        count minimizing ceil-waves per unit of work, with a small penalty per extra split"""
        programs = triton.cdiv(q_len, block_m) * bsz * n_q_heads
        splits = num_splits
        if splits is None:
            bound_kv = num_pages_ * page_size + kv_append_len
            if max_kv_len is not None:
                bound_kv = min(bound_kv, max_kv_len + kv_append_len)
            splits = 1
            if bound_kv >= 8192 and programs:
                best = None
                for cand in (1, 2, 3, 4, 5, 6, 8):
                    cost = math.ceil(programs * cand / sms) / cand + 0.03 * (cand - 1)
                    if best is None or cost < best[0]:
                        best = (cost, cand)
                splits = best[1]
                # Splitting fixes grid quantization when programs are few; at large program counts
                # the ceil-noise in the cost model can still pick a high split count whose fp32
                # partial buffer is enormous (64k q_len x 32 heads: ~2 GB per split). The gain there
                # is negligible by construction, so bound the buffer rather than trust the penalty
                max_partial_bytes = 128 * 1024 * 1024
                max_splits = max(1, max_partial_bytes // (programs * block_m * hd_pad * 4))
                splits = min(splits, max_splits)
        return splits

    def prepare(cfg, slice = None, alloc_partials = True):
        """Launch geometry for one tile config: grid, kv split count, partial buffers and the
        kernel argument list (the probe compiles with exactly the launch's arguments). A staging
        slice overrides the cache tensors, block table, kv offset, resume flag and split count,
        and reuses the shared fp32 accumulator."""
        block_m, block_n, num_warps, num_stages = cfg
        s = slice or _StagingSlice(k_cache, v_cache, block_table, 0, 0, None, None, None)
        kc_, vc_, bt_, kv_offset, resume, force_splits, part_o, part_ml = s
        num_pages_ = bt_.shape[1]
        q_blocks = triton.cdiv(q_len, block_m)
        programs = q_blocks * bsz * n_q_heads
        splits = kv_splits(block_m, num_pages_) if force_splits is None else force_splits

        is_split = splits > 1 or part_o is not None
        if is_split:
            if part_o is None:
                if alloc_partials:
                    part_o = torch.empty(programs * splits * block_m * hd_pad, dtype = torch.float32, device = q.device)
                    part_ml = torch.empty(programs * splits * block_m * 2, dtype = torch.float32, device = q.device)
                else:
                    part_o = part_ml = _get_dummy_f32(q.device)
            partial_o = part_o
            partial_ml = part_ml
        else:
            partial_o = q   # unused
            partial_ml = q  # unused

        grid = (q_blocks, bsz * n_q_heads, splits)
        # int64 index math only when an element offset can actually cross 2^31 (q/out, the fp32
        # partial buffer, or a paged cache past 2^31 elements); common geometries keep pure int32 codegen
        wide_index = max(
            bsz * q_len * n_q_heads * head_dim,
            q_blocks * bsz * n_q_heads * splits * block_m * hd_pad,
            0 if new_kv_mode == 2 else max(kc_.numel(), vc_.numel()),
        ) >= 1 << 31
        args = (
            q, kc_, vc_, bt_, cache_seqlens, out,
            partial_o, partial_ml, k_scales, v_scales, h32,
            k_new if new_kv_mode else q, v_new if new_kv_mode else q, sinks, rel,
            splits, resume, is_split, new_kv_mode, qck, qcv,
            q_len, kv_append_len, kv_offset, n_q_heads, n_kv_heads,
            num_pages_, page_size, head_dim, hd_pad, float(softmax_scale),
            bool(causal), int(window_left), int(window_right),
            window_left >= 0, window_right >= 0, float(softcap or 0.0),
            has_sinks, wide_index, block_m, block_n, sink_rows, rel_extent,
        )
        return grid, args, num_warps, num_stages, q_blocks, splits, partial_o, partial_ml, block_m, wide_index

    with torch.cuda.device(q.device):
        # IS_SPLIT compiles a different kernel with a larger footprint, and it follows from the tile, q_len and
        # the kv range rather than from anything above: a pick made without it fails to launch on a chunk
        # whose candidates split differently
        split_tiles = tuple(kv_splits(m, num_pages_per_seq) > 1 for m in sorted({c[0] for c in candidates}))
        pick_key = (head_dim, hd_pad, qck, qcv, new_kv_mode, bool(causal), window_left >= 0,
                    window_right >= 0, has_sinks, stock, split_tiles, staging_slices is not None) + \
                   ((sink_rows, rel_extent) if sink_rows or rel_extent else ())
        def probe(cfg):
            if staging_slices is None:
                launches = (None,)
            else:
                # Sliced staging launches the split form whatever the split count, and from the second slice
                # on its resume form, which reloads the running accumulator: its own footprint (the reload of
                # a BLOCK_M x HD_PAD fp32 tile goes through shared memory on some backends)
                kd_, vd_, w_ = staging_slices[4], staging_slices[5], staging_slices[7]
                id_bt = _get_identity_bt(q.device, bsz * w_).view(bsz, w_)
                dummy = _get_dummy_f32(q.device)
                splits = kv_splits(cfg[0], w_)
                launches = tuple(
                    _StagingSlice(kd_, vd_, id_bt, resume * w_ * page_size, resume, splits, dummy, dummy)
                    for resume in (0, 1)
                )
            need = 0
            for s in launches:
                _, args, nw, ns, *_ = prepare(cfg, slice = s, alloc_partials = False)
                need = max(need, shared_bytes(_paged_attn_prefill_kernel, args, num_warps = nw, num_stages = ns))
            return need
        cfg = pick_config(q.device, "paged_attn_prefill", pick_key, candidates, probe)

        if staging_slices is not None:
            # Bounded staging: dequantize and attend one block-table slice at a time into the
            # fixed scratch, accumulating the softmax state across slices in the shared fp32
            # partials, then normalise once. The kv splits stay: each split's partial carries the
            # running state of that split across slices, and the combine merges the splits
            sk_cache, sk_scales, sv_cache, sv_scales, kd_, vd_, sbt, w, npps = staging_slices

            # sm_75 fa75 sub-path: fa75 writes the unnormalized (o, m, l) of a slice, so the same
            # combine merges the bounded window through it (SDPA exposes no lse and cannot). fa75
            # has no batch axis: one call per slice and sequence, over that sequence's staged pages
            if (
                head_dim == 256 and
                _window_prefill_ok(q, q_len, window_left, window_right, softcap, has_sinks) and
                _fa75_prefill(q.device)
            ):
                BM = 64
                q_blocks = triton.cdiv(q_len, BM)
                n_bh = bsz * n_q_heads
                part_o = torch.empty(q_blocks * n_bh * BM * hd_pad, dtype = torch.float32, device = q.device)
                part_ml = torch.empty(q_blocks * n_bh * BM * 2, dtype = torch.float32, device = q.device)
                wide_index = max(bsz * q_len * n_q_heads * head_dim,
                                 q_blocks * n_bh * BM * hd_pad) >= 1 << 31
                seqlens = cache_seqlens.tolist()
                kd_flat = kd_.view(bsz * w, page_size * n_kv_heads * head_dim)
                vd_flat = vd_.view(bsz * w, page_size * n_kv_heads * head_dim)
                for p0 in range(0, npps, w):
                    pw = min(w, npps - p0)
                    ext.dequant_cache_paged_window(
                        sk_cache, sk_scales, kd_, sv_cache, sv_scales, vd_,
                        cache_seqlens, sbt[:, p0:p0 + pw].contiguous(), page_size, kv_append_len, 0.0,
                    )
                    for b in range(bsz):
                        # frame-local offset of this q chunk: key j of the slice is visible to row i
                        # iff j <= i + offs; sequences entirely left of the slice have nothing to add
                        offs = seqlens[b] + kv_append_len - p0 * page_size - q_len
                        if offs + q_len <= 0:
                            continue
                        k_slice = kd_flat[b * pw:(b + 1) * pw].view(pw * page_size, n_kv_heads, head_dim)
                        v_slice = vd_flat[b * pw:(b + 1) * pw].view(pw * page_size, n_kv_heads, head_dim)
                        ext.fa75_fwd_slice(q[b], k_slice, v_slice, part_o, part_ml, n_bh, b * n_q_heads,
                                           softmax_scale, offs, bool(p0 > 0))
                _paged_attn_prefill_combine_kernel[(q_blocks, n_bh)](
                    part_o, part_ml, out, h32, sinks,
                    1, qcv, has_sinks, q_len, n_q_heads, head_dim, hd_pad, wide_index, BM, sink_rows,
                    num_warps = 8, num_stages = 1,
                )
                return out

            block_m = cfg[0]
            q_blocks = triton.cdiv(q_len, block_m)
            programs = q_blocks * bsz * n_q_heads
            # The kv split count of a full-width slice, kept for every slice: split s of slice i
            # resumes from split s of slice i-1 (the partial slot carries the split index), and the
            # combine merges the splits once at the end, so slicing costs no grid parallelism
            slice_splits = kv_splits(block_m, w)
            part_o = torch.empty(programs * slice_splits * block_m * hd_pad, dtype = torch.float32, device = q.device)
            part_ml = torch.empty(programs * slice_splits * block_m * 2, dtype = torch.float32, device = q.device)
            wide_index = False
            for p0 in range(0, npps, w):
                pw = min(w, npps - p0)
                ext.dequant_cache_paged_window(
                    sk_cache, sk_scales, kd_, sv_cache, sv_scales, vd_,
                    cache_seqlens, sbt[:, p0:p0 + pw].contiguous(), page_size, kv_append_len, 0.0,
                )
                id_bt = _get_identity_bt(q.device, bsz * pw).view(bsz, pw)
                grid, args, num_warps, num_stages, _, _, _, _, _, wide_index = prepare(
                    cfg, slice = _StagingSlice(kd_, vd_, id_bt, p0 * page_size, int(p0 > 0), slice_splits, part_o, part_ml),
                )
                _paged_attn_prefill_kernel[grid](*args, num_warps = num_warps, num_stages = num_stages)
            _paged_attn_prefill_combine_kernel[(q_blocks, bsz * n_q_heads)](
                part_o, part_ml, out, h32, sinks,
                slice_splits, qcv, has_sinks, q_len, n_q_heads, head_dim, hd_pad, wide_index, block_m, sink_rows,
                num_warps = 8, num_stages = 1,
            )
            return out

        grid, args, num_warps, num_stages, q_blocks, num_splits, partial_o, partial_ml, block_m, wide_index = prepare(cfg)
        block_n = cfg[1]

        if k is not None and kv_append_len:
            _paged_kv_update(k, v, k_cache, v_cache, block_table, cache_seqlens, num_pages_per_seq, bsz, kv_append_len,
                             n_kv_heads, page_size, head_dim)

        def launch(ns):
            _paged_attn_prefill_kernel[grid](*args, num_warps = num_warps, num_stages = ns)

        if qc is not None and not num_stages_forced:
            if _qc_prefill_ns_env:
                num_stages = _qc_prefill_ns_env
            else:
                key = (q.device.index, head_dim, qck, qcv, block_m, block_n, num_warps,
                       bool(causal), window_left >= 0, window_right >= 0, has_sinks)
                num_stages = _qc_prefill_ns_cache.get(key)
                if num_stages is None:
                    if q_len >= 256:
                        # both candidates write the same output, so the timing launches are
                        # real work; the final launch below is one redundant pass, once ever
                        num_stages = _pick_qc_prefill_num_stages(key, launch)
                    else:
                        num_stages = cfg[3]  # too small to rank reliably; don't cache
        launch(num_stages)
        if num_splits > 1:
            _paged_attn_prefill_combine_kernel[(q_blocks, bsz * n_q_heads)](
                partial_o, partial_ml, out, h32, sinks,
                num_splits, qcv, has_sinks, q_len, n_q_heads, head_dim, hd_pad, wide_index, block_m, sink_rows,
                num_warps=8, num_stages=1,
            )
    return out


def fn_triton_attn_nocache(args: AttnArgs) -> torch.Tensor | None:
    """Non-cached attention through the prefill kernel's direct-kv source (NEW_KV=2)."""
    if (
        args.is_varlen() or
        args.has_kv_cache() or
        args.dim > 512 or
        args.q.dtype != torch.float16 or
        args.non_causal_spans or
        not args.q.is_contiguous() or
        not args.k.is_contiguous() or
        not args.v.is_contiguous()
    ):
        return None

    return paged_attn_triton_prefill(
        args.q, None, None, None, None, None, None,
        causal = args.causal,
        softmax_scale = args.sm_scale,
        window_size = args.get_window_size(),
        softcap = args.softcap,
        sinks = args.sinks,
        rel_bias = args.rel_bias,
        k_new = args.k,
        v_new = args.v,
    )


def fn_triton_paged_attn_prefill(args: AttnArgs) -> torch.Tensor | None:
    if (
        args.is_varlen() or
        not args.has_kv_cache() or
        args.q_len <= 32 or
        args.tree_mask is not None or
        args.dim > 512 or
        args.q.dtype != torch.float16 or
        args.k_cache.dtype != torch.float16
    ):
        return None

    if args.non_causal_spans:
        if args.per_query():
            return None
        arglist = get_non_causal_span_arglist(args)
        return torch.cat([paged_attn_triton_prefill(**a) for a in arglist], dim=1)

    return paged_attn_triton_prefill(
        q=args.q,
        k=args.k,
        v=args.v,
        k_cache=args.k_cache,
        v_cache=args.v_cache,
        block_table=args.block_table,
        cache_seqlens=args.cache_seqlens,
        causal=args.causal,
        softmax_scale=args.sm_scale,
        window_size=args.get_window_size(),
        softcap=args.softcap,
        sinks=args.sinks,
        rel_bias=args.rel_bias,
        max_kv_len=args.max_kv_len,
    )


@triton.jit
def _varlen_attn_kernel(
    q,
    k,
    v,
    cu_seqlens,
    out,
    sinks,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    HEAD_DIM_P2: tl.constexpr,
    scale: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
    SOFTCAP: tl.constexpr,
    HAS_SINKS: tl.constexpr,
    SINK_KEY0: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Packed varlen self-attention (no cache): each segment of the packed sequence attends
    within itself. Grid: (q blocks of the longest segment, segments, q heads); programs beyond
    a segment's length exit early. head_dim need not be a power of two (padded loads).

    Sinks come in two forms: HAS_SINKS is the gpt-oss extra logit that joins the softmax
    denominator without a value; SINK_KEY0 adds the per-head sink to the logit of each
    segment's first key instead (MiMo-ViT), so the mass lands on that key's value and the
    window still decides whether the key is visible at all."""
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0) if CAUSAL else tl.program_id(0)
    seg = tl.program_id(1)
    q_head = tl.program_id(2)
    group_size = n_q_heads // n_kv_heads
    kv_head = q_head // group_size

    q0 = tl.load(cu_seqlens + seg)
    q1 = tl.load(cu_seqlens + seg + 1)
    seg_len = q1 - q0
    if pid_m * BLOCK_M >= seg_len:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM_P2)
    valid_row = offs_m < seg_len
    d_mask = offs_d < head_dim

    q0_64 = q0.to(tl.int64)
    q_base = q + (q0_64 * n_q_heads + q_head) * head_dim
    k_base = k + (q0_64 * n_kv_heads + kv_head) * head_dim
    v_base = v + (q0_64 * n_kv_heads + kv_head) * head_dim
    q_ptrs = q_base + offs_m[:, None] * (n_q_heads * head_dim) + offs_d[None, :]
    if HEAD_DIM_P2 > head_dim:
        q_tile = tl.load(q_ptrs, mask = valid_row[:, None] & d_mask[None, :], other = 0.0)
    else:
        q_tile = tl.load(q_ptrs, mask = valid_row[:, None], other = 0.0)
    qk_scale_log2e = scale * 1.4426950408889634
    if SINK_KEY0:
        sink_l2 = tl.load(sinks + q_head).to(tl.float32) * 1.4426950408889634

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM_P2), tl.float32)

    if CAUSAL:
        n_hi = tl.minimum(pid_m * BLOCK_M + BLOCK_M, seg_len)
    elif WINDOW_RIGHT >= 0:
        n_hi = tl.minimum(pid_m * BLOCK_M + BLOCK_M + WINDOW_RIGHT, seg_len)
    else:
        n_hi = seg_len
    n_lo = 0
    if WINDOW_LEFT >= 0:
        n_lo = tl.maximum(0, pid_m * BLOCK_M - WINDOW_LEFT)
        n_lo = (n_lo // BLOCK_N) * BLOCK_N

    # Interior tiles [n_in, n_out) need no masking (invalid q rows produce harmless finite
    # garbage that the store mask drops); left-window boundary [n_lo, n_in) and causal /
    # right-window / segment-tail tiles [n_out, n_hi) run the masked path.
    if CAUSAL and WINDOW_LEFT >= 0:
        n_in = tl.minimum(
            n_lo + tl.cdiv(tl.maximum(pid_m * BLOCK_M + BLOCK_M - 1 - WINDOW_LEFT - n_lo, 0), BLOCK_N) * BLOCK_N, n_hi)
        n_out = n_lo + (tl.maximum(tl.minimum(pid_m * BLOCK_M + 1, n_hi) - n_lo, 0) // BLOCK_N) * BLOCK_N
        n_out = tl.minimum(tl.maximum(n_out, n_in), n_hi)
    elif WINDOW_LEFT >= 0 or WINDOW_RIGHT >= 0:
        n_in = n_lo
        n_out = n_lo
    elif CAUSAL:
        n_in = n_lo
        n_out = (tl.minimum(pid_m * BLOCK_M, n_hi) // BLOCK_N) * BLOCK_N
    else:
        n_in = n_lo
        n_out = (n_hi // BLOCK_N) * BLOCK_N

    for n0 in range(n_in, n_out, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + offs_n[None, :] * (n_kv_heads * head_dim) + offs_d[:, None]
        if HEAD_DIM_P2 > head_dim:
            k_tile = tl.load(k_ptrs, mask = d_mask[:, None], other = 0.0)
        else:
            k_tile = tl.load(k_ptrs)
        scores = tl.dot(q_tile, k_tile)
        if SOFTCAP > 0.0:
            scores = (2.0 / (1.0 + tl.exp2(scores * (-2.0 * qk_scale_log2e / SOFTCAP))) - 1.0) * (SOFTCAP * 1.4426950408889634)
        else:
            scores = scores * qk_scale_log2e
        if SINK_KEY0:
            if n0 == 0:
                scores = tl.where(offs_n[None, :] == 0, scores + sink_l2, scores)

        m_new = tl.maximum(m, tl.max(scores, axis = 1))
        p = tl.exp2(scores - m_new[:, None])
        alpha = tl.exp2(m - m_new)
        l = l * alpha + tl.sum(p, axis = 1)

        v_ptrs = v_base + offs_n[:, None] * (n_kv_heads * head_dim) + offs_d[None, :]
        if HEAD_DIM_P2 > head_dim:
            v_tile = tl.load(v_ptrs, mask = d_mask[None, :], other = 0.0)
        else:
            v_tile = tl.load(v_ptrs)
        acc *= alpha[:, None]
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        m = m_new

    if CAUSAL and WINDOW_LEFT >= 0:
        for n0 in range(n_lo, n_in, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            k_ptrs = k_base + offs_n[None, :] * (n_kv_heads * head_dim) + offs_d[:, None]
            if HEAD_DIM_P2 > head_dim:
                k_tile = tl.load(k_ptrs, mask = (offs_n[None, :] < n_hi) & d_mask[:, None], other = 0.0)
            else:
                k_tile = tl.load(k_ptrs, mask = offs_n[None, :] < n_hi, other = 0.0)
            scores = tl.dot(q_tile, k_tile)
            if SOFTCAP > 0.0:
                scores = (2.0 / (1.0 + tl.exp2(scores * (-2.0 * qk_scale_log2e / SOFTCAP))) - 1.0) * (SOFTCAP * 1.4426950408889634)
            else:
                scores = scores * qk_scale_log2e
            if SINK_KEY0:
                if n0 == 0:
                    scores = tl.where(offs_n[None, :] == 0, scores + sink_l2, scores)

            valid = valid_row[:, None] & (offs_n[None, :] < n_hi) & (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= offs_m[:, None] - WINDOW_LEFT)
            scores = tl.where(valid, scores, -float("inf"))

            m_new = tl.maximum(m, tl.max(scores, axis = 1))
            m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
            p = tl.exp2(scores - m_exp[:, None])
            alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
            l = l * alpha + tl.sum(p, axis = 1)

            v_ptrs = v_base + offs_n[:, None] * (n_kv_heads * head_dim) + offs_d[None, :]
            if HEAD_DIM_P2 > head_dim:
                v_tile = tl.load(v_ptrs, mask = (offs_n[:, None] < n_hi) & d_mask[None, :], other = 0.0)
            else:
                v_tile = tl.load(v_ptrs, mask = offs_n[:, None] < n_hi, other = 0.0)
            acc *= alpha[:, None]
            acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
            m = m_new

    for n0 in range(tl.maximum(n_out, n_lo), n_hi, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + offs_n[None, :] * (n_kv_heads * head_dim) + offs_d[:, None]
        if HEAD_DIM_P2 > head_dim:
            k_tile = tl.load(k_ptrs, mask = (offs_n[None, :] < n_hi) & d_mask[:, None], other = 0.0)
        else:
            k_tile = tl.load(k_ptrs, mask = offs_n[None, :] < n_hi, other = 0.0)
        scores = tl.dot(q_tile, k_tile)
        if SOFTCAP > 0.0:
            scores = (2.0 / (1.0 + tl.exp2(scores * (-2.0 * qk_scale_log2e / SOFTCAP))) - 1.0) * (SOFTCAP * 1.4426950408889634)
        else:
            scores = scores * qk_scale_log2e
        if SINK_KEY0:
            if n0 == 0:
                scores = tl.where(offs_n[None, :] == 0, scores + sink_l2, scores)

        valid = valid_row[:, None] & (offs_n[None, :] < n_hi)
        if CAUSAL:
            valid = valid & (offs_n[None, :] <= offs_m[:, None])
        if WINDOW_LEFT >= 0:
            valid = valid & (offs_n[None, :] >= offs_m[:, None] - WINDOW_LEFT)
        if WINDOW_RIGHT >= 0:
            valid = valid & (offs_n[None, :] <= offs_m[:, None] + WINDOW_RIGHT)
        scores = tl.where(valid, scores, -float("inf"))

        m_new = tl.maximum(m, tl.max(scores, axis = 1))
        m_exp = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(scores - m_exp[:, None])
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_exp))
        l = l * alpha + tl.sum(p, axis = 1)

        v_ptrs = v_base + offs_n[:, None] * (n_kv_heads * head_dim) + offs_d[None, :]
        if HEAD_DIM_P2 > head_dim:
            v_tile = tl.load(v_ptrs, mask = (offs_n[:, None] < n_hi) & d_mask[None, :], other = 0.0)
        else:
            v_tile = tl.load(v_ptrs, mask = offs_n[:, None] < n_hi, other = 0.0)
        acc *= alpha[:, None]
        acc = tl.dot(p.to(v_tile.dtype), v_tile, acc)
        m = m_new

    if HAS_SINKS:
        # m/l live in the log2 domain here, so the sink logit is scaled by log2(e)
        sink = tl.load(sinks + q_head).to(tl.float32) * 1.4426950408889634
        m_top = tl.maximum(m, sink)
        alpha_s = tl.where(m == -float("inf"), 0.0, tl.exp2(m - m_top))
        acc = acc * alpha_s[:, None]
        l = l * alpha_s + tl.exp2(sink - m_top)
    out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
    out_base = out + (q0_64 * n_q_heads + q_head) * head_dim
    out_ptrs = out_base + offs_m[:, None] * (n_q_heads * head_dim) + offs_d[None, :]
    if HEAD_DIM_P2 > head_dim:
        tl.store(out_ptrs, out_tile, mask = valid_row[:, None] & d_mask[None, :])
    else:
        tl.store(out_ptrs, out_tile, mask = valid_row[:, None])


def varlen_attn_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    causal: bool = False,
    softmax_scale: float | None = None,
    window_size: int | tuple[int, int] | None = None,
    softcap: float = 0.0,
    sinks: torch.Tensor | None = None,
    sink_key0: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Packed varlen self-attention over (total, heads, head_dim) tensors, segments given by
    cu_seqlens (as flash_attn_varlen_func with cu_seqlens_q == cu_seqlens_k)."""
    squeeze = q.ndim == 4
    if squeeze:
        q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0)
    total_q, n_q_heads, head_dim = q.shape
    n_kv_heads = k.shape[1]

    if out is None:
        out = torch.empty_like(q)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    window_left, window_right = _normalize_window(window_size)
    sinks, has_sinks = _prep_sinks(sinks, n_q_heads, q)

    num_segs = cu_seqlens.shape[0] - 1
    hd_p2 = triton.next_power_of_2(head_dim)
    if hd_p2 <= 128:
        block_m, block_n, num_warps, num_stages = 128, 64, 8, 2
    elif hd_p2 <= 256:
        block_m, block_n, num_warps, num_stages = 64, 32, 8, 2
    else:
        block_m, block_n, num_warps, num_stages = 32, 16, 4, 2
    # Don't tile wider than the longest segment (vision windows are often 64 tokens)
    while block_m >= 32 and block_m >= 2 * max_seqlen:
        block_m //= 2
        if num_warps > 4:
            num_warps //= 2

    def args_for(cfg):
        block_m, block_n, num_warps, num_stages = cfg
        return (
            q, k, v, cu_seqlens, out, sinks,
            n_q_heads, n_kv_heads, head_dim, hd_p2, float(softmax_scale),
            bool(causal), int(window_left), int(window_right), float(softcap or 0.0),
            has_sinks and not sink_key0, has_sinks and sink_key0, block_m, block_n,
        )

    with torch.cuda.device(q.device):
        stock = (block_m, block_n, num_warps, num_stages)
        pick_key = (head_dim, hd_p2, bool(causal), window_left >= 0, window_right >= 0,
                    has_sinks, sink_key0, stock)
        block_m, block_n, num_warps, num_stages = pick_config(
            q.device, "varlen_attn", pick_key, tile_ladder(*stock),
            lambda cfg: shared_bytes(_varlen_attn_kernel, args_for(cfg), num_warps = cfg[2], num_stages = cfg[3]))
        grid = (triton.cdiv(max_seqlen, block_m), num_segs, n_q_heads)
        _varlen_attn_kernel[grid](
            *args_for((block_m, block_n, num_warps, num_stages)),
            num_warps=num_warps, num_stages=num_stages,
        )
    return out.unsqueeze(0) if squeeze else out


def fn_triton_varlen_attn(args: AttnArgs) -> torch.Tensor | None:
    if (
        not args.is_varlen() or
        args.bsz > 1 or
        args.has_kv_cache() or
        args.non_causal_spans or
        args.dim > 512 or
        args.q.dtype != torch.float16
    ):
        return None

    return varlen_attn_triton(
        q=args.q,
        k=args.k,
        v=args.v,
        cu_seqlens=args.cu_seqlens,
        max_seqlen=args.max_seqlen,
        causal=args.causal,
        softmax_scale=args.sm_scale,
        window_size=args.get_window_size(),
        softcap=args.softcap,
        sinks=args.sinks,
        sink_key0=args.sink_key0,
    )


def fn_triton_paged_attn_decode_qc(args: AttnArgs) -> torch.Tensor | None:
    if (
        args.q_cache is None or
        args.q_len > 32 or
        args.dim > 512 or
        args.dim % 32 != 0 or
        args.q.dtype != torch.float16 or
        args.non_causal_spans
    ):
        return None
    qk, sk, qv, sv, k_bits, v_bits = args.q_cache
    return paged_attn_triton_decode(
        q=args.q, k=None, v=None,
        k_cache=qk, v_cache=qv,
        block_table=args.block_table,
        cache_seqlens=args.cache_seqlens,
        causal=args.causal,
        softmax_scale=args.sm_scale,
        window_size=args.get_window_size(),
        softcap=args.softcap,
        sinks=args.sinks,
        rel_bias=args.rel_bias,
        tree_mask=args.tree_mask,
        pos_offsets=args.pos_offsets,
        qc=(sk, sv, k_bits, v_bits),
        pre_appended_len=args.q_len,
        n_kv_heads_override=args.num_kv_heads,
        max_kv_len=args.max_kv_len,
    )


def fn_triton_paged_attn_prefill_qc(args: AttnArgs) -> torch.Tensor | None:
    if (
        args.q_cache is None or
        (args.q_len <= 32 and not args.non_causal_spans) or
        args.tree_mask is not None or
        args.dim > 512 or
        args.dim % 32 != 0 or
        args.q.dtype != torch.float16
    ):
        return None

    # Span chunks of any length expand into per-span reads over the packed cache (the decode
    # qc fn declines spans, so short span chunks land here too)
    if args.non_causal_spans:
        if args.per_query():
            return None
        arglist = get_non_causal_span_arglist(args)
        return torch.cat([paged_attn_triton_prefill(**a) for a in arglist], dim=1)

    qk, sk, qv, sv, k_bits, v_bits = args.q_cache
    return paged_attn_triton_prefill(
        q=args.q, k=None, v=None,
        k_cache=qk, v_cache=qv,
        block_table=args.block_table,
        cache_seqlens=args.cache_seqlens,
        causal=args.causal,
        softmax_scale=args.sm_scale,
        window_size=args.get_window_size(),
        softcap=args.softcap,
        sinks=args.sinks,
        rel_bias=args.rel_bias,
        qc=(sk, sv, k_bits, v_bits),
        pre_appended_len=args.q_len,
        n_kv_heads_override=args.num_kv_heads,
        max_kv_len=args.max_kv_len,
        staging_pages=args.staging_pages,
    )
