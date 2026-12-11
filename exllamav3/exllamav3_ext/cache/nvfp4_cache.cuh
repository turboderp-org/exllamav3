#pragma once

#include <ATen/Tensor.h>

/*
NVFP4 paged KV cache, bit-identical to vLLM's Qwen4 store (_store_qat_row): per 16 values along head_dim,
one e4m3 scale byte (amax / 6, clamped to [2^-9, 448]) and 8 bytes of e2m1 codes, low nibble = even index

k_in, v_in: half, pool-shaped (num_pages, page_size, kv_heads, head_dim), or (bsz, seq_len, kv_heads, head_dim)
    when in_contiguous
k_out, v_out: uint8, (num_pages, page_size, token_dim / 2)
k_out_scales, v_out_scales: uint8, (num_pages, page_size, token_dim / 16)
*/

// Quantize tokens cache_seqlens[b] .. +seq_len of every batch row b into the paged cache
void nvfp4_quant_cache_paged
(
    const at::Tensor& k_in,
    const at::Tensor& k_out,
    const at::Tensor& k_out_scales,
    const at::Tensor& v_in,
    const at::Tensor& v_out,
    const at::Tensor& v_out_scales,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    int page_size,
    int seq_len,
    bool in_contiguous
);

// Dequantize tokens [0, cache_seqlens[b]) of every batch row b into pool-shaped half k_out / v_out
void nvfp4_dequant_cache_paged
(
    const at::Tensor& k_in,
    const at::Tensor& k_in_scales,
    const at::Tensor& k_out,
    const at::Tensor& v_in,
    const at::Tensor& v_in_scales,
    const at::Tensor& v_out,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    int page_size
);
