"""
Prefill over a quantized or FP16 paged K/V cache by runtime-compiled kernels (shared by
cuda_paged.py and rdna_paged.py): one kernel unpacks/packs a window of the cache into
MMA/WMMA operand order for all rows of the chunk, the next attends to it, carrying fp32
partials across windows, and the Triton combine kernel merges splits (applying static
per-head sinks and the output H32 inverse rotation when quantized).
"""

import torch

from ...constants import PAGE_SIZE

MAX_PARTIALS = 128 << 20    # bytes of partial outputs, as in the Triton path


def visible_tokens(block_table, q_len: int, max_kv_len: int | None) -> int:
    """Upper bound on tokens any row of the chunk can see."""
    tokens = block_table.shape[1] * PAGE_SIZE
    return tokens if max_kv_len is None else min(tokens, max_kv_len + q_len)


def attend_windows(
    unpack,
    attend,
    rows: int,
    tile: int,
    programs_wanted: int,
    q: torch.Tensor,
    q_operands: torch.Tensor,
    cache: tuple,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    v_bits: int,
    n_kv_heads: int,
    tokens: int,
    out: torch.Tensor,
    *,
    sinks: torch.Tensor | None = None,
    staging_pages: int | None = None,
):
    """Run windowed pack/unpack -> attend -> Triton combine over `tokens` visible tokens.

    `cache` is `(k_cache, v_cache, k_scales, v_scales)` (for FP16 caches, `k_scales` and
    `v_scales` may be dummy tensors and `v_bits == 0`).
    """
    from .triton_paged import _get_h32, _paged_attn_prefill_combine_kernel, _qc_staging_pages

    bsz, q_len, n_q_heads, head_dim = q.shape
    w_pages = max(1, max(_qc_staging_pages, staging_pages or 0))
    window = w_pages * PAGE_SIZE
    new = lambda n, dtype = torch.float32: torch.empty(n, dtype = dtype, device = q.device)
    grid = (-(-q_len // rows), bsz * n_q_heads)
    slots = grid[0] * grid[1] * rows
    window_tiles = -(-min(tokens, window) // tile)
    # At least 512 tokens per split
    splits = max(
        1,
        min(
            -(-programs_wanted // (grid[0] * grid[1])),
            -(-window_tiles * tile // 512),
            MAX_PARTIALS // (slots * head_dim * 4),
        ),
    )
    partial_o, partial_ml = new(slots * splits * head_dim), new(slots * splits * 2)
    tiles = new(bsz * n_kv_heads * window_tiles * tile * head_dim * 2, torch.float16)
    k_cache, v_cache, k_scales, v_scales = cache
    block_table = block_table.contiguous()
    cache_seqlens = cache_seqlens.contiguous()
    for start in range(0, tokens, window):
        n = -(-min(tokens - start, window) // tile)
        unpack.launch(
            (n, n_kv_heads, bsz),
            [tiles, k_cache, v_cache, block_table, k_scales, v_scales, cache_seqlens, block_table.shape[1], start, q_len],
        )
        attend.launch(
            (*grid, splits),
            [q_operands, tiles, cache_seqlens, partial_o, partial_ml, splits, q_len, start, n],
        )
    has_sinks = sinks is not None
    sinks_arg = sinks if has_sinks else q
    h32 = _get_h32(q.device) if v_bits > 0 else q
    _paged_attn_prefill_combine_kernel[grid](
        partial_o, partial_ml, out, h32, sinks_arg,
        splits, v_bits, has_sinks, q_len, n_q_heads, head_dim, head_dim,
        max(out.numel(), partial_o.numel()) >= 1 << 31, rows, 0,
        num_warps = 8, num_stages = 1,
    )
    return out
