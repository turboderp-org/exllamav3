// Pure-C++ host launcher for KV cache quantization & dequantization (contiguous and paged).
// All device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/q_cache.cuh.

#include "q_cache.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "../util.h"
#include "../rtc_kernel.h"

namespace {

constexpr int CQ_MAX_WARPS = 8;
constexpr int CQ_ITER_PER_TB = 32;
constexpr int CQ_PAGE_SIZE = 256;

std::shared_ptr<RTCKernel> get_qcache_cont_rtc(int dev, bool is_dequant, int bits, bool compand)
{
    char key[64];
    snprintf(key, sizeof(key), "qcache_%s_b%d_c%d", is_dequant ? "dq" : "q", bits, compand ? 1 : 0);
    return rtc_get_or_compile(
        dev,
        key,
        {"rtc_kernels/q_cache.cuh"},
        is_dequant ? "dequant_cache_cont_rtc" : "quant_cache_cont_rtc",
        {
            {"KERNEL_KIND", is_dequant ? "1" : "0"},
            {"K_BITS",      std::to_string(bits)},
            {"K_COMPAND",   compand ? "1" : "0"},
        },
        {},
        CQ_MAX_WARPS * 32, 1, 1,
        0
    );
}

std::shared_ptr<RTCKernel> get_qcache_paged_rtc(int dev, bool is_dequant, int k_bits, int v_bits, bool compand, int warps)
{
    char key[80];
    snprintf(key, sizeof(key), "qcache_pg_%s_k%d_v%d_c%d_w%d",
             is_dequant ? "dq" : "q", k_bits, v_bits, compand ? 1 : 0, warps);
    return rtc_get_or_compile(
        dev,
        key,
        {"rtc_kernels/q_cache.cuh"},
        is_dequant ? "dequant_cache_paged_rtc" : "quant_cache_paged_rtc",
        {
            {"KERNEL_KIND", is_dequant ? "3" : "2"},
            {"K_BITS",      std::to_string(k_bits)},
            {"V_BITS",      std::to_string(v_bits)},
            {"K_COMPAND",   compand ? "1" : "0"},
            {"K_WARPS",     std::to_string(warps)},
        },
        {},
        warps * 32, 1, 1,
        0
    );
}

bool quant_cache_cont_args
(
    const at::Tensor& in,
    const at::Tensor& out,
    const at::Tensor& out_scales,
    int& bsz,
    int& bits
)
{
    TORCH_CHECK_DTYPE(in, kHalf);
    TORCH_CHECK_DTYPE(out, kInt);
    TORCH_CHECK_DTYPE(out_scales, kHalf);

    bsz = (int) (in.numel() / 32);
    int head_dim = (int) in.size(-1);
    int head_blocks = head_dim / 32;
    TORCH_CHECK(head_dim == 32 * head_blocks, "head_dim must be a multiple of 32");
    if (!head_blocks)
    {
        TORCH_CHECK(out.numel() == 0 && out_scales.numel() == 0, "out is wrong size");
        return false;
    }
    bits = (int) (out.size(-1) / head_blocks);
    TORCH_CHECK(out.numel() == (int64_t) bsz * bits, "out is wrong size");
    TORCH_CHECK(out_scales.numel() == bsz, "out_scales is wrong size");

    TORCH_CHECK(2 <= bits && bits <= 8, "no kernel for K/V bitrate");
    return bsz > 0;
}

}  // namespace

void quant_cache_cont_gr
(
    const at::Tensor& in,
    const at::Tensor& out,
    const at::Tensor& out_scales,
    float compand_a,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(in.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    int bsz, bits;
    if (!quant_cache_cont_args(in, out, out_scales, bsz, bits)) return;

    int num_blocks = CEIL_DIVIDE(bsz, CQ_MAX_WARPS * 4);
    auto k = get_qcache_cont_rtc(in.get_device(), false, bits, compand_a > 0.0f);
    const void* in_p = in.data_ptr();
    void* out_p = out.data_ptr();
    void* sc_p = out_scales.data_ptr();
    void* args[] = { &in_p, &out_p, &sc_p, &bsz, &compand_a };
    k->launch(num_blocks, 1, 1, args, stream);
}

void quant_cache_cont
(
    const at::Tensor& in,
    const at::Tensor& out,
    const at::Tensor& out_scales,
    float compand_a
)
{
    quant_cache_cont_gr(in, out, out_scales, compand_a, nullptr);
}

void dequant_cache_cont
(
    const at::Tensor& in,
    const at::Tensor& in_scales,
    const at::Tensor& out,
    float compand_a
)
{
    const at::cuda::OptionalCUDAGuard device_guard(in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(in, kInt);
    TORCH_CHECK_DTYPE(in_scales, kHalf);
    TORCH_CHECK_DTYPE(out, kHalf);

    int bsz = (int) (out.numel() / 32);
    int head_dim = (int) out.size(-1);
    int head_blocks = head_dim / 32;
    TORCH_CHECK(head_dim == 32 * head_blocks, "head_dim must be a multiple of 32");
    if (!head_blocks)
    {
        TORCH_CHECK(in.numel() == 0 && in_scales.numel() == 0, "in is wrong size");
        return;
    }
    int bits = (int) (in.size(-1) / head_blocks);
    TORCH_CHECK(in.numel() == (int64_t) bsz * bits, "in is wrong size");
    TORCH_CHECK(in_scales.numel() == bsz, "in_scales is wrong size");

    TORCH_CHECK(2 <= bits && bits <= 8, "no kernel for K/V bitrate");
    if (!bsz) return;

    int num_blocks = CEIL_DIVIDE(bsz, CQ_MAX_WARPS * 4);
    auto k = get_qcache_cont_rtc(in.get_device(), true, bits, compand_a > 0.0f);
    const void* in_p = in.data_ptr();
    const void* sc_p = in_scales.data_ptr();
    void* out_p = out.data_ptr();
    void* args[] = { &in_p, &sc_p, &out_p, &bsz, &compand_a };
    k->launch(num_blocks, 1, 1, args, stream);
}

void quant_cache_paged_gr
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
    float compand_a,
    bool in_contiguous,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(k_in.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(k_in, kHalf);
    TORCH_CHECK_DTYPE(k_out, kInt);
    TORCH_CHECK_DTYPE(k_out_scales, kHalf);
    TORCH_CHECK_DTYPE(v_in, kHalf);
    TORCH_CHECK_DTYPE(v_out, kInt);
    TORCH_CHECK_DTYPE(v_out_scales, kHalf);
    TORCH_CHECK_SHAPES_FULL(k_in, v_in);
    TORCH_CHECK_SHAPES_FULL(k_out_scales, v_out_scales);
    TORCH_CHECK(page_size == CQ_PAGE_SIZE, "Page size mismatch");

    int dim;
    if (k_in.dim() == 4)
        dim = (int) (k_in.size(2) * k_in.size(3));
    else if (k_in.dim() == 3)
        dim = (int) k_in.size(2);
    else
        TORCH_CHECK(false, "paged cache must be 3D or 4D");

    int groups_per_token = dim / 32;
    TORCH_CHECK(dim == 32 * groups_per_token, "dim must be a multiple of 32");
    TORCH_CHECK(seq_len >= 0, "quant_cache_paged: negative seq_len");

    TORCH_CHECK(k_out.dim() == 3 && v_out.dim() == 3,
                "paged q.cache must have shape (num_pages, page_size, dim // 32 * bitrate)");
    if (!groups_per_token)
    {
        TORCH_CHECK(k_out.size(2) == 0 && v_out.size(2) == 0, "quant_cache_paged: q.cache width mismatch");
        return;
    }
    int chunks_per_token = CEIL_DIVIDE(groups_per_token, 4);
    int tb_per_token = CEIL_DIVIDE(chunks_per_token, CQ_MAX_WARPS);
    int tb_usage = CEIL_DIVIDE(chunks_per_token, tb_per_token);

    int k_bits = (int) (k_out.size(2) / groups_per_token);
    int v_bits = (int) (v_out.size(2) / groups_per_token);

    int bsz = (int) block_table.size(0);
    int blocks_per_seq = (int) block_table.size(1);

    TORCH_CHECK(2 <= k_bits && k_bits <= 8 && 2 <= v_bits && v_bits <= 8, "no kernel for K/V bitrate");
    if (!seq_len || !bsz) return;
    TORCH_CHECK(blocks_per_seq > 0, "quant_cache_paged: tokens to write but no pages in block table");

    auto k = get_qcache_paged_rtc(k_in.get_device(), false, k_bits, v_bits, compand_a > 0.0f, tb_usage);
    const void* k_in_ptr = k_in.data_ptr();
    void* k_out_ptr = k_out.data_ptr();
    void* k_out_scales_ptr = k_out_scales.data_ptr();
    const void* v_in_ptr = v_in.data_ptr();
    void* v_out_ptr = v_out.data_ptr();
    void* v_out_scales_ptr = v_out_scales.data_ptr();
    const void* cache_seqlens_ptr = cache_seqlens.data_ptr();
    const void* block_table_ptr = block_table.data_ptr();
    int in_cont = in_contiguous ? 1 : 0;

    void* kernel_args[] =
    {
        &k_in_ptr,
        &k_out_ptr,
        &k_out_scales_ptr,
        &v_in_ptr,
        &v_out_ptr,
        &v_out_scales_ptr,
        &cache_seqlens_ptr,
        &block_table_ptr,
        &blocks_per_seq,
        &groups_per_token,
        &compand_a,
        &in_cont
    };
    k->launch(tb_per_token, seq_len, bsz, kernel_args, stream);

    if (graph)
    {
        void* kernel_ptr = k->handle();
        graph->record_param(kernel_ptr, GP_qcache_seqlens, 6);
        graph->record_param(kernel_ptr, GP_qcache_block_table, 7);
        graph->record_param(kernel_ptr, GP_qcache_blocks_per_seq, 8, 4);
        graph->record_param(kernel_ptr, GP_end, 0);
    }
}

void quant_cache_paged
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
    float compand_a,
    bool in_contiguous
)
{
    quant_cache_paged_gr(k_in, k_out, k_out_scales, v_in, v_out, v_out_scales, cache_seqlens,
                         block_table, page_size, seq_len, compand_a, in_contiguous, nullptr);
}

static void dequant_cache_paged_common
(
    const at::Tensor& k_in,
    const at::Tensor& k_in_scales,
    const at::Tensor& k_out,
    const at::Tensor& v_in,
    const at::Tensor& v_in_scales,
    const at::Tensor& v_out,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    int page_size,
    int sliding_window,
    float compand_a,
    int compact_out,
    int bonus_len
)
{
    const at::cuda::OptionalCUDAGuard device_guard(k_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(k_in, kInt);
    TORCH_CHECK_DTYPE(k_in_scales, kHalf);
    TORCH_CHECK_DTYPE(k_out, kHalf);
    TORCH_CHECK_DTYPE(v_in, kInt);
    TORCH_CHECK_DTYPE(v_in_scales, kHalf);
    TORCH_CHECK_DTYPE(v_out, kHalf);
    TORCH_CHECK_SHAPES_FULL(k_in_scales, v_in_scales);
    TORCH_CHECK_SHAPES_FULL(k_out, v_out);
    TORCH_CHECK(page_size == CQ_PAGE_SIZE, "Page size mismatch");

    int dim;
    if (k_out.dim() == 4)
        dim = (int) (k_out.size(2) * k_out.size(3));
    else if (k_out.dim() == 3)
        dim = (int) k_out.size(2);
    else
        TORCH_CHECK(false, "paged cache must be 3D or 4D");

    int groups_per_token = dim / 32;
    TORCH_CHECK(dim == 32 * groups_per_token, "dim must be a multiple of 32");
    TORCH_CHECK(k_in.dim() == 3 && v_in.dim() == 3,
                "paged q.cache must have shape (num_pages, page_size, dim // 32 * bitrate)");
    if (!groups_per_token)
    {
        TORCH_CHECK(k_in.size(2) == 0 && v_in.size(2) == 0, "dequant_cache_paged: q.cache width mismatch");
        return;
    }
    int chunks_per_token = CEIL_DIVIDE(groups_per_token, 4);

    int bsz = (int) block_table.size(0);
    int pages_per_seq = (int) block_table.size(1);
    if (compact_out)
        TORCH_CHECK(k_out.size(0) >= (int64_t) bsz * pages_per_seq, "scratch too small for block table span");
    int chunks_per_seq = pages_per_seq * page_size * chunks_per_token;

    int num_blocks = CEIL_DIVIDE(chunks_per_seq, CQ_MAX_WARPS);
    int num_tb = CEIL_DIVIDE(num_blocks, CQ_ITER_PER_TB);
    int warps = MIN(chunks_per_seq, CQ_MAX_WARPS);

    int k_bits = (int) (k_in.size(2) / groups_per_token);
    int v_bits = (int) (v_in.size(2) / groups_per_token);

    TORCH_CHECK(2 <= k_bits && k_bits <= 8 && 2 <= v_bits && v_bits <= 8, "no kernel for K/V bitrate");
    if (!bsz || !pages_per_seq) return;

    auto k = get_qcache_paged_rtc(k_in.get_device(), true, k_bits, v_bits, compand_a > 0.0f, warps);
    const void* k_in_p = k_in.data_ptr();
    const void* k_sc_p = k_in_scales.data_ptr();
    void* k_out_p = k_out.data_ptr();
    const void* v_in_p = v_in.data_ptr();
    const void* v_sc_p = v_in_scales.data_ptr();
    void* v_out_p = v_out.data_ptr();
    const void* seq_p = cache_seqlens.data_ptr();
    const void* bt_p = block_table.data_ptr();
    void* args[] =
    {
        &k_in_p, &k_sc_p, &k_out_p,
        &v_in_p, &v_sc_p, &v_out_p,
        &seq_p, &bt_p,
        &pages_per_seq, &groups_per_token, &chunks_per_token,
        &sliding_window, &compand_a, &compact_out, &bonus_len
    };
    k->launch(num_tb, bsz, 1, args, stream);
}

void dequant_cache_paged
(
    const at::Tensor& k_in,
    const at::Tensor& k_in_scales,
    const at::Tensor& k_out,
    const at::Tensor& v_in,
    const at::Tensor& v_in_scales,
    const at::Tensor& v_out,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    int page_size,
    int sliding_window,
    float compand_a
)
{
    dequant_cache_paged_common(k_in, k_in_scales, k_out, v_in, v_in_scales, v_out,
                               cache_seqlens, block_table, page_size, sliding_window, compand_a, 0, 0);
}

void dequant_cache_paged_window
(
    const at::Tensor& k_in,
    const at::Tensor& k_in_scales,
    const at::Tensor& k_out,
    const at::Tensor& v_in,
    const at::Tensor& v_in_scales,
    const at::Tensor& v_out,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    int page_size,
    int bonus_len,
    float compand_a
)
{
    dequant_cache_paged_common(k_in, k_in_scales, k_out, v_in, v_in_scales, v_out,
                               cache_seqlens, block_table, page_size, -1, compand_a, 1, bonus_len);
}
