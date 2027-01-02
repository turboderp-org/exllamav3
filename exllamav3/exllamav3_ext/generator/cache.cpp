// Pure-C++ host launcher for generator cache utilities (cache_rotate, dspark_write_rows, paged_kv_cache_update).
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/gen_misc.cuh.

#include "cache.cuh"
#include "../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include "../util.h"
#include "../rtc_kernel.h"

namespace {

constexpr int CR_THREADS = 512;
constexpr int CR_BLOCKS  = 128;
constexpr int KV_THREADS = 256;

}  // namespace

void cache_rotate
(
    const at::Tensor& cache,
    const at::Tensor& order,
    const at::Tensor& temp
)
{
    const Exl3DeviceGuard device_guard(cache.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(cache.dim() >= 2, "cache argument must have dim >= 2");
    TORCH_CHECK(cache.is_contiguous(), "cache argument must be contiguous");
    TORCH_CHECK(order.dim() == 1, "order argument must have dim == 1");
    TORCH_CHECK_DTYPE(order, kInt);

    size_t num_pages = cache.size(0);
    size_t page_size = cache.element_size();
    for (int i = 1; i < cache.dim(); ++i) page_size *= cache.size(i);
    size_t rotate_len = order.size(0) / 2;

    TORCH_CHECK(temp.nbytes() == page_size, "temp tensor incorrect size");
    if (!num_pages || !page_size || !rotate_len) return;

    uint8_t* c = (uint8_t*) cache.data_ptr();
    const int32_t* o = (const int32_t*) order.data_ptr();
    uint8_t* t = (uint8_t*) temp.data_ptr();
    uintptr_t align = (uintptr_t) c | (uintptr_t) t | page_size;
    int elem_bytes = (align % 16 == 0) ? 16 : (align % 8 == 0) ? 8 : (align % 4 == 0) ? 4 : (align % 2 == 0) ? 2 : 1;

    char key[48];
    snprintf(key, sizeof(key), "gen_cache_rotate_w%d", elem_bytes);
    auto k = rtc_get_or_compile(
        cache.get_device(),
        key,
        {"rtc_kernels/gen_misc.cuh"},
        "cache_rotate_rtc",
        {
            {"KERNEL_KIND",  "0"},
            {"K_ELEM_BYTES", std::to_string(elem_bytes)},
        },
        {},
        CR_THREADS, 1, 1,
        0
    );

    uint64_t ps = (uint64_t) page_size;
    uint64_t rl = (uint64_t) rotate_len;
    void* args[] = { &c, &o, &t, &ps, &rl };
    k->launch(CR_BLOCKS, 1, 1, args, stream);
}

void dspark_write_rows
(
    const at::Tensor& rows,
    at::Tensor kv,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens
)
{
    const Exl3DeviceGuard device_guard(rows.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(rows, kHalf);
    TORCH_CHECK_DTYPE(kv, kHalf);
    TORCH_CHECK_DTYPE(block_table, kInt);
    TORCH_CHECK_DTYPE(cache_seqlens, kInt);
    TORCH_CHECK(rows.dim() == 3 && kv.dim() == 3 && block_table.dim() == 2 && cache_seqlens.dim() == 1,
                "dspark_write_rows: expected (bsz, s, w) rows, (pages, page_size, w) kv, (bsz, npr) block table, (bsz,) seqlens");
    int bsz = (int) rows.size(0);
    int s = (int) rows.size(1);
    int w = (int) rows.size(2);
    int64_t total = (int64_t) s * w;
    TORCH_CHECK(kv.size(2) == w, "dspark_write_rows: kv width does not match rows");
    TORCH_CHECK(block_table.size(0) >= bsz && cache_seqlens.size(0) >= bsz,
                "dspark_write_rows: block table and seqlens must cover the batch");
    TORCH_CHECK(rows.is_contiguous() && kv.is_contiguous() && block_table.is_contiguous() && cache_seqlens.is_contiguous(),
                "dspark_write_rows: all tensors must be contiguous");
    if (!bsz || !total) return;
    TORCH_CHECK(block_table.size(1) > 0, "dspark_write_rows: rows to write but no pages in block table");

    auto k = rtc_get_or_compile(
        rows.get_device(),
        "gen_dspark_write_rows",
        {"rtc_kernels/gen_misc.cuh"},
        "dspark_write_rows_rtc",
        {{"KERNEL_KIND", "1"}},
        {},
        KV_THREADS, 1, 1,
        0
    );

    const void* rows_p = rows.data_ptr();
    void* kv_p = kv.data_ptr();
    const int32_t* bt_p = (const int32_t*) block_table.data_ptr();
    const int32_t* sl_p = (const int32_t*) cache_seqlens.data_ptr();
    int npr = (int) block_table.size(1);
    void* args[] = { &rows_p, &kv_p, &bt_p, &sl_p, &s, &w, &npr };
    k->launch((int) CEIL_DIVIDE(total, (int64_t) KV_THREADS), bsz, 1, args, stream);
}

void paged_kv_cache_update
(
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& k_cache,
    at::Tensor& v_cache,
    at::Tensor& block_table,
    at::Tensor& cache_seqlens
)
{
    const Exl3DeviceGuard device_guard(k.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(k, kHalf);
    TORCH_CHECK_DTYPE(v, kHalf);
    TORCH_CHECK_DTYPE(k_cache, kHalf);
    TORCH_CHECK_DTYPE(v_cache, kHalf);
    TORCH_CHECK_DTYPE(block_table, kInt);
    TORCH_CHECK_DTYPE(cache_seqlens, kInt);

    TORCH_CHECK(k.dim() == 4, "k must have shape [B, S_new, H_k, D]");
    TORCH_CHECK(v.dim() == 4, "v must have shape [B, S_new, H_k, D]");
    TORCH_CHECK(k_cache.dim() == 4, "k_cache must have shape [num_blocks, 256, H_k, D]");
    TORCH_CHECK(v_cache.dim() == 4, "v_cache must have shape [num_blocks, 256, H_k, D]");
    TORCH_CHECK(block_table.dim() == 2, "block_table must have shape [B, max_blocks_per_seq]");
    TORCH_CHECK(cache_seqlens.dim() == 1, "cache_seqlens must have shape [B]");

    int B = (int) k.size(0);
    int S = (int) k.size(1);
    int H = (int) k.size(2);
    int D = (int) k.size(3);
    int max_blocks_per_seq = (int) block_table.size(1);

    TORCH_CHECK_SHAPES_FULL(v, k);
    TORCH_CHECK(k_cache.size(1) == 256, "this kernel needs page_size == 256");
    TORCH_CHECK(v_cache.size(1) == 256, "this kernel needs page_size == 256");

    TORCH_CHECK((D & 7) == 0, "dim must be divisible by 8");
    TORCH_CHECK(k_cache.size(2) == H && k_cache.size(3) == D, "paged_kv_cache_update: k_cache heads/dim do not match k");
    TORCH_CHECK_SHAPES_FULL(v_cache, k_cache);
    TORCH_CHECK(block_table.size(0) >= B && cache_seqlens.size(0) >= B,
                "paged_kv_cache_update: block table and seqlens must cover the batch");
    TORCH_CHECK(k.is_contiguous() && v.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous() &&
                block_table.is_contiguous() && cache_seqlens.is_contiguous(),
                "paged_kv_cache_update: all tensors must be contiguous");

    if (B == 0 || S == 0 || H == 0 || D == 0) return;
    TORCH_CHECK(max_blocks_per_seq > 0, "paged_kv_cache_update: tokens to write but no pages in block table");

    auto kern = rtc_get_or_compile(
        k.get_device(),
        "gen_paged_kv_update_vec8",
        {"rtc_kernels/gen_misc.cuh"},
        "paged_kv_update_vec8_rtc",
        {{"KERNEL_KIND", "2"}},
        {},
        KV_THREADS, 1, 1,
        0
    );

    const int max_grid = 65535;
    int64_t total_vecs = (int64_t) B * (int64_t) S * (int64_t) H * (int64_t) (D >> 3);
    int grid = std::min((int) CEIL_DIVIDE(total_vecs, (int64_t) KV_THREADS), max_grid);

    const void* k_p = k.data_ptr();
    const void* v_p = v.data_ptr();
    void* kc_p = k_cache.data_ptr();
    void* vc_p = v_cache.data_ptr();
    const int32_t* bt_p = (const int32_t*) block_table.data_ptr();
    const int32_t* sl_p = (const int32_t*) cache_seqlens.data_ptr();
    void* args[] = { &k_p, &v_p, &kc_p, &vc_p, &bt_p, &sl_p, &B, &S, &H, &D, &max_blocks_per_seq, &total_vecs };
    kern->launch(grid, 1, 1, args, stream);
}

void paged_kv_compact
(
    at::Tensor& k_cache,
    at::Tensor& v_cache,
    const at::Tensor& block_table,
    int64_t base_pos,
    const at::Tensor& src_indices
)
{
    const Exl3DeviceGuard device_guard(k_cache.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(k_cache.is_contiguous() && block_table.is_contiguous() && src_indices.is_contiguous(),
                "paged_kv_compact: tensors must be contiguous");
    TORCH_CHECK(k_cache.dim() >= 2, "paged_kv_compact: k_cache must have at least 2 dims (pages, page_size, ...)");
    TORCH_CHECK_DTYPE(block_table, kInt);
    TORCH_CHECK_DTYPE(src_indices, kInt);

    int L = (int) src_indices.numel();
    if (L == 0) return;

    int page_size = (int) k_cache.size(1);
    int64_t row_elems = 1;
    for (int d = 2; d < k_cache.dim(); ++d) row_elems *= k_cache.size(d);
    int64_t row_bytes = row_elems * k_cache.element_size();
    TORCH_CHECK(row_bytes % 4 == 0, "paged_kv_compact: row byte size must be a multiple of 4");
    int64_t row_u32 = row_bytes / 4;

    uint32_t* v_ptr = nullptr;
    if (v_cache.defined() && v_cache.numel() > 0)
    {
        TORCH_CHECK(v_cache.is_contiguous() && v_cache.sizes() == k_cache.sizes() && v_cache.dtype() == k_cache.dtype(),
                    "paged_kv_compact: v_cache must match k_cache");
        v_ptr = (uint32_t*) v_cache.data_ptr();
    }

    auto kern = rtc_get_or_compile(
        k_cache.get_device(),
        "gen_paged_kv_compact",
        {"rtc_kernels/gen_misc.cuh"},
        "paged_kv_compact_rtc",
        {{"KERNEL_KIND", "13"}},
        {},
        KV_THREADS, 1, 1,
        0
    );

    uint32_t* k_ptr = (uint32_t*) k_cache.data_ptr();
    const int32_t* bt_ptr = (const int32_t*) block_table.data_ptr();
    const int32_t* src_ptr = (const int32_t*) src_indices.data_ptr();
    int bt_len = (int) block_table.numel();
    void* args[] = { &k_ptr, &v_ptr, &bt_ptr, &src_ptr, &base_pos, &L, &page_size, &row_u32, &bt_len };
    kern->launch((int) CEIL_DIVIDE(row_u32, (int64_t) KV_THREADS), 1, 1, args, stream);
}
