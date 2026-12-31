// Runtime-compiled ROCm RDNA multi-matrix (expert-batched) GEMV kernels (m == 1).
//
// Compile-time defines:
//   KERNEL_KIND == 0: exl3_mgemv_dot_rtc         (K_BITS, K_C_FP32, K_CB, K_WARPS)
//   KERNEL_KIND == 1: exl3_mgemv_dot_splitk_rtc  (K_BITS, K_C_FP32, K_CB, K_WARPS)
//   KERNEL_KIND == 2: exl3_mgemv_had_out_rtc     (K_C_FP32)
//   KERNEL_KIND == 3: exl3_mgemv_reduce_rtc      (K_C_FP32)

#include "rtc_gemv_rdna_core.cuh"

#ifndef KERNEL_KIND
    #define KERNEL_KIND 0
#endif

#if RTC_ROCM

#if KERNEL_KIND == 0 || KERNEL_KIND == 1

template <bool c_fp32>
RTC_INLINE void rtc_exl3_mgemv_store_or_fuse
(
    const float accum,
    const int fuse_out,
    void* __restrict__ C,
    void* const* __restrict__ c_list,
    const u64* __restrict__ svh_list,
    const rtc_half* __restrict__ weights,
    const i64* __restrict__ indices,
    RtcExl3MgemvParams* __restrict__ pb,
    const int size_n,
    const int bszm,
    const int min_index,
    const int max_index,
    const int num_tokens,
    const int j,
    const int mat_index,
    const int orig_pos,
    const int tile_n,
    const int lane
)
{
    void* Cb = c_list ? c_list[mat_index] : C;
    const i64 row_off = c_list ? 0 : (i64) j * size_n;

    if (!fuse_out)
    {
        if (lane < 16)
        {
            const i64 out_idx = row_off + tile_n * 16 + lane;
            if constexpr (c_fp32)
                ((float*) Cb)[out_idx] = accum;
            else
                ((rtc_half*) Cb)[out_idx] = rtc_f_to_h(accum);
        }
        return;
    }

    float scale = 0.088388347648f;  // 1/sqrt(128)
    if (weights) scale *= rtc_h_to_f(weights[orig_pos]);
    const int n_segs = size_n / 128;
    int* seg_counter = pb->seg_counters + j * n_segs + tile_n / 8;
    int* red_counter = weights ? pb->red_counters + tile_n / 8 : nullptr;
    const int red_target = weights ? rtc_exl3_mgemv_packed_count(indices, bszm, min_index, max_index) : 0;

    rtc_exl3_gemv_fused_epilogue<c_fp32>(
        accum, Cb, row_off, size_n, tile_n, lane,
        (const rtc_half*) svh_list[mat_index], scale,
        seg_counter, red_counter, red_target, num_tokens);
}

#endif

#if KERNEL_KIND == 0

#ifndef K_BITS
    #define K_BITS 4
#endif
#ifndef K_C_FP32
    #define K_C_FP32 0
#endif
#ifndef K_CB
    #define K_CB 2
#endif
#ifndef K_WARPS
    #define K_WARPS 8
#endif

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_mgemv_dot_rtc
(
    const rtc_half* __restrict__ A,           // 0: GP_mgemm_A
    void* __restrict__ C,                     // 1: GP_mgemm_C
    const i64* __restrict__ indices,          // 2: GP_mgemm_indices
    const rtc_half* __restrict__ weights,     // 3: GP_mgemm_weights (patch host only)
    RtcExl3MgemvParams* __restrict__ pb,
    const u64* __restrict__ B_list,
    const u64* __restrict__ suh_list,
    const int size_k,
    const int size_n,
    const int bszm_in,
    const int bszm,
    const int min_index,
    const int max_index,
    const int* __restrict__ size_n_list,
    void* const* __restrict__ c_list,
    const u64* __restrict__ svh_list,
    const int num_tokens,
    const int core,
    const int fuse_out
)
{
    constexpr int bits = K_BITS;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int cb = K_CB;
    constexpr int WARPS_PER_BLOCK = K_WARPS;

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
    {
        pb->C = C;
        pb->indices = indices;
        pb->weights = weights;
    }

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int n_tiles = size_n / 16;

    int orig_pos;
    int mat_index = rtc_exl3_mgemv_mat_index(indices, j, bszm, min_index, max_index, &orig_pos);
    if (mat_index < 0) return;

    extern __shared__ char shared_mem[];
    constexpr int SH_STRIDE = RTC_EXL3_GEMV_SH_STRIDE;
    rtc_half* sh_b_dq = (rtc_half*) shared_mem;
    u16* sh_b_quant = (u16*) (sh_b_dq + WARPS_PER_BLOCK * 16 * SH_STRIDE);
    rtc_half* sh_a = (rtc_half*) (shared_mem + rtc_exl3_gemv_smem_bytes_lds_b(core, WARPS_PER_BLOCK));
    rtc_half* my_sh_b = sh_b_dq + warp_id * 16 * SH_STRIDE;
    u16* my_sh_b_quant = sh_b_quant + warp_id * RTC_EXL3_GEMV_SH_QUANT_U16;

    {
        const rtc_half* suh = (const rtc_half*) suh_list[mat_index];
        const rtc_half* A_src = bszm_in == 1 ? A : A + (i64) j * size_k;
        rtc_exl3_gemv_rotate_in<WARPS_PER_BLOCK>(A_src, suh, sh_a, size_k, warp_id, lane);
    }
    __syncthreads();

    const int tile_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (tile_n >= n_tiles) return;

    const int n_tiles_j = size_n_list ? size_n_list[mat_index] / 16 : n_tiles;
    if (tile_n >= n_tiles_j) return;

    const u16* B = (const u16*) B_list[mat_index];
    float accum = rtc_exl3_gemv_dot_tile_sel<bits, cb, true, true>(
        core, sh_a, B, size_k, n_tiles_j, tile_n, lane, my_sh_b, my_sh_b_quant, 0, size_k / 16);

    rtc_exl3_mgemv_store_or_fuse<c_fp32>(
        accum, fuse_out, C, c_list, svh_list, weights, indices, pb,
        size_n, bszm, min_index, max_index, num_tokens,
        j, mat_index, orig_pos, tile_n, lane);
}

#elif KERNEL_KIND == 1

#ifndef K_BITS
    #define K_BITS 4
#endif
#ifndef K_C_FP32
    #define K_C_FP32 0
#endif
#ifndef K_CB
    #define K_CB 2
#endif
#ifndef K_WARPS
    #define K_WARPS 8
#endif

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_mgemv_dot_splitk_rtc
(
    const rtc_half* __restrict__ A,           // 0: GP_mgemm_A
    void* __restrict__ C,                     // 1: GP_mgemm_C
    const i64* __restrict__ indices,          // 2: GP_mgemm_indices
    const rtc_half* __restrict__ weights,     // 3: GP_mgemm_weights (patch host only)
    RtcExl3MgemvParams* __restrict__ pb,
    const u64* __restrict__ B_list,
    const u64* __restrict__ suh_list,
    const int size_k,
    const int size_n,
    const int bszm_in,
    const int bszm,
    const int min_index,
    const int max_index,
    const int* __restrict__ size_n_list,
    void* const* __restrict__ c_list,
    const u64* __restrict__ svh_list,
    const int num_tokens,
    const int core,
    const int fuse_out,
    const int tpb
)
{
    constexpr int bits = K_BITS;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int cb = K_CB;
    constexpr int WARPS_PER_BLOCK = K_WARPS;

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0)
    {
        pb->C = C;
        pb->indices = indices;
        pb->weights = weights;
    }

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;

    int orig_pos;
    int mat_index = rtc_exl3_mgemv_mat_index(indices, j, bszm, min_index, max_index, &orig_pos);
    if (mat_index < 0) return;

    const int n_tiles_j = size_n_list ? size_n_list[mat_index] / 16 : n_tiles;
    if (tile_n >= n_tiles_j) return;

    const u16* B = (const u16*) B_list[mat_index];

    extern __shared__ char shared_mem[];
    constexpr int SH_STRIDE = RTC_EXL3_GEMV_SH_STRIDE;
    rtc_half* sh_b_dq = (rtc_half*) shared_mem;
    u16* sh_b_quant = (u16*) (sh_b_dq + WARPS_PER_BLOCK * 16 * SH_STRIDE);
    float* sh_red = (float*) (shared_mem + rtc_exl3_gemv_smem_bytes_lds_b(core, WARPS_PER_BLOCK));
    rtc_half* sh_a = (rtc_half*) (sh_red + WARPS_PER_BLOCK * 16 * RTC_EXL3_GEMV_TILES_TMAX);
    rtc_half* my_sh_b = sh_b_dq + warp_id * 16 * SH_STRIDE;
    u16* my_sh_b_quant = sh_b_quant + warp_id * RTC_EXL3_GEMV_SH_QUANT_U16;

    {
        const rtc_half* suh = (const rtc_half*) suh_list[mat_index];
        const rtc_half* A_src = bszm_in == 1 ? A : A + (i64) j * size_k;
        rtc_exl3_gemv_rotate_in<WARPS_PER_BLOCK>(A_src, suh, sh_a, size_k, warp_id, lane);
    }
    __syncthreads();

    float accum[RTC_EXL3_GEMV_TILES_TMAX];
    rtc_exl3_gemv_dot_tile_splitk_t<bits, cb, WARPS_PER_BLOCK, 1, true, RTC_EXL3_GEMV_TILES_TMAX>(
        core, tpb, sh_a, 0, B, size_k, n_tiles_j, tile_n, warp_id, lane, sh_red, accum,
        [&](int tn, int k0, int k1, float* o)
        {
            o[0] = (core == RTC_EXL3_GEMV_CORE_LDS)
                ? rtc_exl3_gemv_dot_tile<bits, cb>(sh_a, B, size_k, n_tiles_j, tn, lane, my_sh_b, my_sh_b_quant, k0, k1)
                : rtc_exl3_gemv_dot_tile_direct<bits, cb>(sh_a, B, n_tiles_j, tn, lane, k0, k1);
        }
    );

    if (warp_id == 0)
        for (int t = 0; t < tpb; ++t)
            rtc_exl3_mgemv_store_or_fuse<c_fp32>(
                accum[t], fuse_out, C, c_list, svh_list, weights, indices, pb,
                size_n, bszm, min_index, max_index, num_tokens,
                j, mat_index, orig_pos, tile_n + t, lane);
}

#elif KERNEL_KIND == 2

#ifndef K_C_FP32
    #define K_C_FP32 0
#endif

extern "C" __global__ __launch_bounds__(256)
void exl3_mgemv_had_out_rtc
(
    const RtcExl3MgemvParams* __restrict__ pb,
    const u64* __restrict__ svh_list,
    const int size_n,
    const int bszm,
    const int min_index,
    const int max_index,
    const int* __restrict__ size_n_list,
    void* const* __restrict__ c_list
)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int n_warps = size_n / 128;
    if (warp_id >= bszm * n_warps) return;

    int j   = warp_id / n_warps;
    int seg = warp_id % n_warps;

    const i64* indices = pb->indices;
    int orig_pos;
    int mat_index = rtc_exl3_mgemv_mat_index(indices, j, bszm, min_index, max_index, &orig_pos);
    if (mat_index < 0) return;

    const int n_j = size_n_list ? size_n_list[mat_index] : size_n;
    if (seg * 128 >= n_j) return;

    const rtc_half* svh = (const rtc_half*) svh_list[mat_index];
    float scale = 0.088388347648f;
    if (pb->weights) scale *= rtc_h_to_f(pb->weights[orig_pos]);

    void* Cb = c_list ? c_list[mat_index] : pb->C;
    i64 offset = (c_list ? 0 : (i64) j * size_n) + seg * 128;

#if K_C_FP32
    rtc_had_ff_r_128_inner<false, true>(((const float*) Cb) + offset, ((float*) Cb) + offset, svh + seg * 128, scale);
#else
    rtc_had_hf_r_128_inner<false, true>(((const rtc_half*) Cb) + offset, ((rtc_half*) Cb) + offset, svh + seg * 128, scale);
#endif
}

#elif KERNEL_KIND == 3

#ifndef K_C_FP32
    #define K_C_FP32 0
#endif

extern "C" __global__ __launch_bounds__(256)
void exl3_mgemv_reduce_rtc
(
    const RtcExl3MgemvParams* __restrict__ pb,
    const int size_n,
    const int num_tokens,
    const int bszm,
    const int min_index,
    const int max_index
)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= size_n) return;

    int packed = rtc_exl3_mgemv_packed_count(pb->indices, bszm, min_index, max_index);
    int stride = packed / num_tokens;

    for (int t = 0; t < num_tokens; ++t)
    {
#if K_C_FP32
        float* C_ = ((float*) pb->C) + (i64) t * stride * size_n + col;
        float sum = 0.0f;
        for (int jj = 0; jj < stride; ++jj) { sum += *C_; C_ += size_n; }
        ((float*) pb->C)[(i64) t * size_n + col] = sum;
#else
        rtc_half* C_ = ((rtc_half*) pb->C) + (i64) t * stride * size_n + col;
        float sum = 0.0f;
        for (int jj = 0; jj < stride; ++jj) { sum += rtc_h_to_f(*C_); C_ += size_n; }
        ((rtc_half*) pb->C)[(i64) t * size_n + col] = rtc_f_to_h(sum);
#endif
    }
}

#endif  // KERNEL_KIND

#endif  // RTC_ROCM
