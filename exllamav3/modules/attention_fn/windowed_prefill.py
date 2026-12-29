"""
Prefill over a quantized K/V cache by run-time compiled kernels, the part that CUDA (cuda_paged.py) and RDNA4 (rdna4_prefill.py) share:
one kernel unpacks a window of the cache for all the rows of the chunk, the next attends to it. Its fp32 partials carry over from
window to window, and the Triton combine kernel merges its splits. The window is that of the Triton path's staging
(EXL3_QC_STAGING_PAGES), so it fits what the loader reserves for it.
"""

import torch

from ...constants import PAGE_SIZE

MAX_PARTIALS = 128 << 20    # bytes of partial outputs, as in the Triton path


def visible_tokens(block_table, q_len: int, max_kv_len: int | None) -> int:
    """Most tokens a row of the chunk can see"""
    tokens = block_table.shape[1] * PAGE_SIZE
    return tokens if max_kv_len is None else min(tokens, max_kv_len + q_len)


def attend_windows(unpack, attend, rows: int, tile: int, programs_wanted: int, q, q_operands, cache: tuple, block_table, cache_seqlens, v_bits: int, n_kv_heads: int, tokens: int, out):
    """rows: of an attention program. tile: tokens per tile. programs_wanted: enough for the device to finish them together. cache: K, V and their scales"""
    from .triton_paged import _get_h32, _paged_attn_prefill_combine_kernel, _qc_staging_pages

    bsz, q_len, n_q_heads, head_dim = q.shape
    window = max(1, _qc_staging_pages) * PAGE_SIZE
    new = lambda n, dtype = torch.float32: torch.empty(n, dtype = dtype, device = q.device)
    grid = (-(-q_len // rows), bsz * n_q_heads)
    slots = grid[0] * grid[1] * rows
    window_tiles = -(-min(tokens, window) // tile)
    # At least 512 tokens per split
    splits = max(1, min(-(-programs_wanted // (grid[0] * grid[1])), -(-window_tiles * tile // 512), MAX_PARTIALS // (slots * head_dim * 4)))
    partial_o, partial_ml = new(slots * splits * head_dim), new(slots * splits * 2)
    tiles = new(bsz * n_kv_heads * window_tiles * tile * head_dim * 2, torch.float16)
    k_cache, v_cache, k_scales, v_scales = cache
    block_table = block_table.contiguous()
    for start in range(0, tokens, window):
        n = -(-min(tokens - start, window) // tile)
        unpack.launch((n, n_kv_heads, bsz), [tiles, k_cache, v_cache, block_table, k_scales, v_scales, block_table.shape[1], start])
        attend.launch((*grid, splits), [q_operands, tiles, cache_seqlens, partial_o, partial_ml, splits, q_len, start, n])
    _paged_attn_prefill_combine_kernel[grid](
        partial_o, partial_ml, out, _get_h32(q.device), q,
        splits, v_bits, False, q_len, n_q_heads, head_dim, head_dim, max(out.numel(), partial_o.numel()) >= 1 << 31, rows, 0,
        num_warps = 8, num_stages = 1,
    )
    return out
