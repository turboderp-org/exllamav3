// Pure-C++ host launcher for bighead paged & unpaged chunked attention.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/attention.cuh.

#include "attention.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#include "util.h"
#include "quant/exl3_devctx.cuh"
#include "rtc_kernel.h"

namespace {

constexpr int G_MAX = 16;
constexpr int PAGE_SIZE = 256;

bool bighead_attn_supported(int64_t dim, int64_t G)
{
    if (dim == 512) return G == 1 || G == 2 || G == 4 || G == 8 || G == 16;
    if (dim == 64 || dim == 128 || dim == 256) return G == 1 || G == 2 || G == 4 || G == 8;
    return false;
}

}  // namespace

void bighead_attn_paged
(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    const at::Tensor& o,
    int kv_chunk_size,
    bool causal,
    float sm_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(k, kHalf);
    TORCH_CHECK_DTYPE(v, kHalf);
    TORCH_CHECK_DTYPE(k_cache, kHalf);
    TORCH_CHECK_DTYPE(v_cache, kHalf);
    TORCH_CHECK_DTYPE(o, kHalf);
    TORCH_CHECK_DTYPE(block_table, kInt);
    TORCH_CHECK_DTYPE(cache_seqlens, kInt);

    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(k.is_contiguous(), "k must be contiguous");
    TORCH_CHECK(v.is_contiguous(), "v must be contiguous");
    TORCH_CHECK(k_cache.is_contiguous(), "k_cache must be contiguous");
    TORCH_CHECK(v_cache.is_contiguous(), "v_cache must be contiguous");
    TORCH_CHECK(o.is_contiguous(), "o must be contiguous");
    TORCH_CHECK(block_table.is_contiguous(), "block_table must be contiguous");
    TORCH_CHECK(cache_seqlens.is_contiguous(), "cache_seqlens must be contiguous");

    TORCH_CHECK(q.dim() == 4, "q must be rank-4");
    TORCH_CHECK(k.dim() == 4, "k must be rank-4");
    TORCH_CHECK(v.dim() == 4, "v must be rank-4");
    TORCH_CHECK(k_cache.dim() == 4, "k_cache must be rank-4");
    TORCH_CHECK(v_cache.dim() == 4, "v_cache must be rank-4");
    TORCH_CHECK(o.dim() == 4, "o must be rank-4");
    TORCH_CHECK(block_table.dim() == 2, "block_table must be rank-2");
    TORCH_CHECK(cache_seqlens.dim() == 1, "cache_seqlens must be rank-1");

    int64_t bsz               = q.size(0);
    int64_t q_len             = q.size(1);
    int64_t n_q_heads         = q.size(2);
    int64_t dim               = q.size(3);
    int64_t kv_append_len     = k.size(1);
    int64_t n_kv_heads        = k.size(2);
    int64_t num_cache_pages   = k_cache.size(0);
    int64_t num_pages_per_seq = block_table.size(1);

    TORCH_CHECK(k.size(0) == bsz, "k batch mismatch");
    TORCH_CHECK(v.size(0) == bsz, "v batch mismatch");
    TORCH_CHECK(v.size(1) == kv_append_len, "v kv_len mismatch");
    TORCH_CHECK(v.size(2) == n_kv_heads, "v n_kv_heads mismatch");
    TORCH_CHECK(k.size(3) == dim, "k head_dim mismatch");
    TORCH_CHECK(v.size(3) == dim, "v head_dim mismatch");

    TORCH_CHECK(k_cache.size(1) == PAGE_SIZE, "k_cache page size must be 256");
    TORCH_CHECK(v_cache.size(1) == PAGE_SIZE, "v_cache page size must be 256");
    TORCH_CHECK(k_cache.size(0) == num_cache_pages, "internal k_cache shape error");
    TORCH_CHECK(v_cache.size(0) == num_cache_pages, "v_cache num_pages mismatch");
    TORCH_CHECK(k_cache.size(2) == n_kv_heads, "k_cache n_kv_heads mismatch");
    TORCH_CHECK(v_cache.size(2) == n_kv_heads, "v_cache n_kv_heads mismatch");
    TORCH_CHECK(k_cache.size(3) == dim, "k_cache head_dim mismatch");
    TORCH_CHECK(v_cache.size(3) == dim, "v_cache head_dim mismatch");

    TORCH_CHECK(o.size(0) == bsz, "o batch mismatch");
    TORCH_CHECK(o.size(1) == q_len, "o q_len mismatch");
    TORCH_CHECK(o.size(2) == n_q_heads, "o n_q_heads mismatch");
    TORCH_CHECK(o.size(3) == dim, "o head_dim mismatch");

    TORCH_CHECK(block_table.size(0) == bsz, "block_table batch mismatch");
    TORCH_CHECK(cache_seqlens.size(0) == bsz, "cache_seqlens batch mismatch");

    TORCH_CHECK(n_kv_heads > 0, "bighead_attn_paged: n_kv_heads must be positive");
    TORCH_CHECK(n_q_heads % n_kv_heads == 0, "n_q_heads must be divisible by n_kv_heads");
    const int64_t G = n_q_heads / n_kv_heads;
    TORCH_CHECK(G <= G_MAX, "GQA ratio ", G, " exceeds G_MAX=", G_MAX);
    TORCH_CHECK(kv_chunk_size > 0, "kv_chunk_size must be positive");
    TORCH_CHECK(bighead_attn_supported(dim, G), "head_dim must be 64, 128, 256, or 512, num_kv_groups must be 1, 2, 4 or 8 (or 16 for head_dim 512)");
    TORCH_CHECK(num_pages_per_seq > 0, "bighead_attn_paged: attention over zero keys (empty block table)");

    const uint64_t ws_numel = WORKSPACE_SIZE / sizeof(float);
    TORCH_CHECK((uint64_t) bsz * (uint64_t) q_len * (uint64_t) n_q_heads * (uint64_t) (dim + 2) <= ws_numel,
                "bighead_attn_paged: bsz * q_len * n_q_heads too large for the attention workspace");
    if (!bsz) return;

    const int64_t max_total_k_len = num_pages_per_seq * PAGE_SIZE;
    int64_t n_chunks;
    while (true)
    {
        n_chunks = (max_total_k_len + kv_chunk_size - 1) / kv_chunk_size;
        const uint64_t ws_needed = (uint64_t) bsz * (uint64_t) q_len * (uint64_t) n_q_heads * (uint64_t) n_chunks * (uint64_t) (dim + 2);
        if (ws_needed > ws_numel)
            kv_chunk_size *= 2;
        else
            break;
    }

    int dev = q.get_device();
    void* ws_ptr = DevCtx::instance().get_ws(dev);
    const void* q_ptr = q.data_ptr();
    const void* k_ptr = k.data_ptr();
    const void* v_ptr = v.data_ptr();
    void* k_cache_ptr = k_cache.data_ptr();
    void* v_cache_ptr = v_cache.data_ptr();
    void* o_ptr = o.data_ptr();
    const void* block_ptr = block_table.data_ptr();
    const void* seqlens_ptr = cache_seqlens.data_ptr();
    int64_t kv_cs_64 = (int64_t) kv_chunk_size;
    int causal_i = causal ? 1 : 0;
    float scale = sm_scale == 0.0f ? (1.0f / std::sqrt((float) dim)) : sm_scale;

    if (kv_append_len > 0)
    {
        char key[64];
        snprintf(key, sizeof(key), "attn_kv_upd_d%d", (int) dim);
        auto kern_up = rtc_get_or_compile(
            dev, key, {"rtc_kernels/attention.cuh"},
            "kv_cache_update_paged_rtc",
            {{"KERNEL_KIND", "0"}, {"K_D", std::to_string((int) dim)}},
            {},
            (int) (dim / 2), 1, 1, 0
        );
        void* args_up[] =
        {
            &k_ptr, &v_ptr, &k_cache_ptr, &v_cache_ptr, &block_ptr, &seqlens_ptr,
            &bsz, &kv_append_len, &n_kv_heads, &num_pages_per_seq
        };
        kern_up->launch((int) std::max<int64_t>(1, bsz * kv_append_len), (int) n_kv_heads, 1, args_up, stream);
    }

    if (q_len > 0)
    {
        void* args1[] =
        {
            &q_ptr, &k_cache_ptr, &v_cache_ptr, &block_ptr, &seqlens_ptr, &ws_ptr,
            &bsz, &q_len, &kv_append_len, &n_q_heads, &n_kv_heads, &n_chunks,
            &kv_cs_64, &num_pages_per_seq, &causal_i, &scale
        };
        void* args2[] = { &ws_ptr, &o_ptr, &bsz, &q_len, &n_q_heads, &n_chunks };

        if (dim == 512)
        {
            char key1[64];
            snprintf(key1, sizeof(key1), "attn_chk_p512_g%d", (int) G);
            auto kern1 = rtc_get_or_compile(
                dev, key1, {"rtc_kernels/attention.cuh"},
                "attn_chunked_paged_512x256_rtc",
                {{"KERNEL_KIND", "1"}, {"K_G", std::to_string((int) G)}},
                {},
                256, 1, 1, 0
            );
            kern1->launch((int) (bsz * q_len), (int) n_kv_heads, (int) n_chunks, args1, stream);

            auto kern2 = rtc_get_or_compile(
                dev, "attn_red_512", {"rtc_kernels/attention.cuh"},
                "attn_reduce_512x256_rtc",
                {{"KERNEL_KIND", "3"}},
                {},
                256, 1, 1, 0
            );
            kern2->launch((int) (bsz * q_len), (int) n_q_heads, 1, args2, stream);
        }
        else
        {
            size_t smem_bytes = (size_t) dim * 2 + (size_t) (dim / 32) * (size_t) G * sizeof(float);
            char key1[64], key2[64];
            snprintf(key1, sizeof(key1), "attn_chk_p_d%d_g%d", (int) dim, (int) G);
            snprintf(key2, sizeof(key2), "attn_red_d%d", (int) dim);
            auto kern1 = rtc_get_or_compile(
                dev, key1, {"rtc_kernels/attention.cuh"},
                "attn_chunked_paged_rtc",
                {{"KERNEL_KIND", "4"}, {"K_D", std::to_string((int) dim)}, {"K_G", std::to_string((int) G)}},
                {},
                (int) dim, 1, 1, (int) smem_bytes
            );
            kern1->launch((int) (bsz * q_len), (int) n_kv_heads, (int) n_chunks, args1, stream);

            auto kern2 = rtc_get_or_compile(
                dev, key2, {"rtc_kernels/attention.cuh"},
                "attn_reduce_rtc",
                {{"KERNEL_KIND", "6"}, {"K_D", std::to_string((int) dim)}},
                {},
                (int) dim, 1, 1, 0
            );
            kern2->launch((int) (bsz * q_len), (int) n_q_heads, 1, args2, stream);
        }
    }
}

void bighead_attn
(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& o,
    int kv_chunk_size,
    bool causal,
    float sm_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(k, kHalf);
    TORCH_CHECK_DTYPE(v, kHalf);
    TORCH_CHECK_DTYPE(o, kHalf);

    TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
    TORCH_CHECK(k.is_contiguous(), "k must be contiguous");
    TORCH_CHECK(v.is_contiguous(), "v must be contiguous");
    TORCH_CHECK(o.is_contiguous(), "o must be contiguous");

    TORCH_CHECK(q.dim() == 4, "q must be rank-4");
    TORCH_CHECK(k.dim() == 4, "k must be rank-4");
    TORCH_CHECK(v.dim() == 4, "v must be rank-4");
    TORCH_CHECK(o.dim() == 4, "o must be rank-4");

    int64_t bsz        = q.size(0);
    int64_t q_len      = q.size(1);
    int64_t n_q_heads  = q.size(2);
    int64_t dim        = q.size(3);
    int64_t kv_len     = k.size(1);
    int64_t n_kv_heads = k.size(2);

    TORCH_CHECK(k.size(0) == bsz, "k batch mismatch");
    TORCH_CHECK(v.size(0) == bsz, "v batch mismatch");
    TORCH_CHECK(v.size(1) == kv_len, "v kv_len mismatch");
    TORCH_CHECK(v.size(2) == n_kv_heads, "v n_kv_heads mismatch");
    TORCH_CHECK(k.size(3) == dim, "k head_dim mismatch");
    TORCH_CHECK(v.size(3) == dim, "v head_dim mismatch");
    TORCH_CHECK(o.size(0) == bsz, "o batch mismatch");
    TORCH_CHECK(o.size(1) == q_len, "o q_len mismatch");
    TORCH_CHECK(o.size(2) == n_q_heads, "o n_q_heads mismatch");
    TORCH_CHECK(o.size(3) == dim, "o head_dim mismatch");

    TORCH_CHECK(n_kv_heads > 0, "bighead_attn: n_kv_heads must be positive");
    TORCH_CHECK(n_q_heads % n_kv_heads == 0, "n_q_heads must be divisible by n_kv_heads");
    const int64_t G = n_q_heads / n_kv_heads;
    TORCH_CHECK(G <= G_MAX, "GQA ratio ", G, " exceeds G_MAX=", G_MAX);
    TORCH_CHECK(kv_chunk_size > 0, "kv_chunk_size must be positive");
    TORCH_CHECK(bighead_attn_supported(dim, G), "head_dim must be 64, 128, 256, or 512, num_kv_groups must be 1, 2, 4 or 8 (or 16 for head_dim 512)");
    TORCH_CHECK(kv_len > 0, "bighead_attn: attention over zero keys (empty kv_len)");

    const uint64_t ws_numel = WORKSPACE_SIZE / sizeof(float);
    TORCH_CHECK((uint64_t) bsz * (uint64_t) q_len * (uint64_t) n_q_heads * (uint64_t) (dim + 2) <= ws_numel,
                "bighead_attn: bsz * q_len * n_q_heads too large for the attention workspace");
    if (!bsz || !q_len) return;

    int64_t n_chunks;
    while (true)
    {
        n_chunks = (kv_len + kv_chunk_size - 1) / kv_chunk_size;
        const uint64_t ws_needed = (uint64_t) bsz * (uint64_t) q_len * (uint64_t) n_q_heads * (uint64_t) n_chunks * (uint64_t) (dim + 2);
        if (ws_needed > ws_numel)
            kv_chunk_size *= 2;
        else
            break;
    }

    int dev = q.get_device();
    void* ws_ptr = DevCtx::instance().get_ws(dev);
    const void* q_ptr = q.data_ptr();
    const void* k_ptr = k.data_ptr();
    const void* v_ptr = v.data_ptr();
    void* o_ptr = o.data_ptr();
    int64_t kv_cs_64 = (int64_t) kv_chunk_size;
    int causal_i = causal ? 1 : 0;
    float scale = sm_scale == 0.0f ? (1.0f / std::sqrt((float) dim)) : sm_scale;

    void* args1[] =
    {
        &q_ptr, &k_ptr, &v_ptr, &ws_ptr,
        &bsz, &q_len, &kv_len, &n_q_heads, &n_kv_heads, &n_chunks,
        &kv_cs_64, &causal_i, &scale
    };
    void* args2[] = { &ws_ptr, &o_ptr, &bsz, &q_len, &n_q_heads, &n_chunks };

    if (dim == 512)
    {
        char key1[64];
        snprintf(key1, sizeof(key1), "attn_chk_512_g%d", (int) G);
        auto kern1 = rtc_get_or_compile(
            dev, key1, {"rtc_kernels/attention.cuh"},
            "attn_chunked_512x256_rtc",
            {{"KERNEL_KIND", "2"}, {"K_G", std::to_string((int) G)}},
            {},
            256, 1, 1, 0
        );
        kern1->launch((int) (bsz * q_len), (int) n_kv_heads, (int) n_chunks, args1, stream);

        auto kern2 = rtc_get_or_compile(
            dev, "attn_red_512", {"rtc_kernels/attention.cuh"},
            "attn_reduce_512x256_rtc",
            {{"KERNEL_KIND", "3"}},
            {},
            256, 1, 1, 0
        );
        kern2->launch((int) (bsz * q_len), (int) n_q_heads, 1, args2, stream);
    }
    else
    {
        size_t smem_bytes = (size_t) dim * 2 + (size_t) (dim / 32) * (size_t) G * sizeof(float);
        char key1[64], key2[64];
        snprintf(key1, sizeof(key1), "attn_chk_d%d_g%d", (int) dim, (int) G);
        snprintf(key2, sizeof(key2), "attn_red_d%d", (int) dim);
        auto kern1 = rtc_get_or_compile(
            dev, key1, {"rtc_kernels/attention.cuh"},
            "attn_chunked_rtc",
            {{"KERNEL_KIND", "5"}, {"K_D", std::to_string((int) dim)}, {"K_G", std::to_string((int) G)}},
            {},
            (int) dim, 1, 1, (int) smem_bytes
        );
        kern1->launch((int) (bsz * q_len), (int) n_kv_heads, (int) n_chunks, args1, stream);

        auto kern2 = rtc_get_or_compile(
            dev, key2, {"rtc_kernels/attention.cuh"},
            "attn_reduce_rtc",
            {{"KERNEL_KIND", "6"}, {"K_D", std::to_string((int) dim)}},
            {},
            (int) dim, 1, 1, 0
        );
        kern2->launch((int) (bsz * q_len), (int) n_q_heads, 1, args2, stream);
    }
}

size_t bighead_attn_workspace_size
(
    int bsz,
    int q_len,
    int n_q_heads,
    int max_kv_len,
    int kv_chunk_size,
    int dim
)
{
    TORCH_CHECK(kv_chunk_size > 0, "bighead_attn_workspace_size: kv_chunk_size must be positive");
    const int64_t n_chunks = (max_kv_len + kv_chunk_size - 1) / kv_chunk_size;
    return
        (size_t) bsz *
        (size_t) q_len *
        (size_t) n_q_heads *
        (size_t) n_chunks *
        (size_t) (dim + 2);
}
