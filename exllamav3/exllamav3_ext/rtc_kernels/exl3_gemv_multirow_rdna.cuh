// Runtime-compiled ROCm RDNA multi-row GEMV, fused GDN conv1d, and 4-launch MoE decode kernels.
//
// Compile-time defines:
//   KERNEL_KIND == 0: exl3_gemv_mr_had_in_single_rtc   ()
//   KERNEL_KIND == 1: exl3_gemv_mr_had_in_multi_rtc    ()
//   KERNEL_KIND == 2: exl3_gemv_mr_had_in_conv1d_rtc   ()
//   KERNEL_KIND == 3: exl3_gemv_mr_dot_single_rtc      (K_BITS, K_C_FP32, K_CB, K_WARPS, K_M)
//   KERNEL_KIND == 4: exl3_gemv_mr_dot_multi_rtc       (K_BITS, K_C_FP32, K_CB, K_WARPS, K_M)
//   KERNEL_KIND == 5: exl3_gemv_mr_dot_conv1d_rtc      (K_BITS, K_WARPS, K_M)
//   KERNEL_KIND == 6: exl3_moe_dec_had_gu_rtc          ()
//   KERNEL_KIND == 7: exl3_moe_dec_had_act_rtc         ()
//   KERNEL_KIND == 8: exl3_moe_dec_dot_rtc             (K_BITS, K_C_FP32, K_CB, K_WARPS)
//   KERNEL_KIND == 9: exl3_moe_dec_dot_grouped_rtc     (K_BITS, K_C_FP32, K_CB, K_WARPS)

#include "rtc_gemv_rdna_core.cuh"

#ifndef KERNEL_KIND
    #define KERNEL_KIND 0
#endif

#if RTC_ROCM

namespace exl3_gemv_mr_rtc_ns
{

// Multi-row direct dot core (supports integer bits 1..8 and half-integer RTC_EXL3_HALF_BITS(1..3))
template <int bits, int cb, int M>
RTC_INLINE void dot_tile_direct_mr
(
    const rtc_half* __restrict__ A,
    const int lda,
    const u16* __restrict__ B,
    const int n_tiles,
    const int tile_n,
    const int lane,
    const int kb_begin,
    const int kb_end,
    float* out,
    const int rows_valid = M
)
{
    constexpr int tile_elements = RtcExl3Width<bits>::tile_u16;
    const RtcDqLaneMeta<RtcExl3Width<bits>::ka, RtcExl3Width<bits>::half> dq_meta(lane);
    const int r0 = (lane & 3) * 2;
    const int row_last = rows_valid - 1;
    int a_row[M];
    RTC_UNROLL
    for (int r = 0; r < M; ++r) a_row[r] = (r < row_last ? r : row_last) * lda;

    float accA[M], accB[M];
    RTC_UNROLL
    for (int r = 0; r < M; ++r) { accA[r] = 0.0f; accB[r] = 0.0f; }

    for (int k_tile = kb_begin; k_tile < kb_end; ++k_tile)
    {
        const u32* b_ptr = (const u32*) (B + ((u64) k_tile * n_tiles + tile_n) * tile_elements);
        RtcFragB frag0, frag1;
        rtc_dq_dispatch_pre<RtcExl3Width<bits>::ka, cb, RtcExl3Width<bits>::half>(b_ptr, dq_meta, frag0, frag1);

        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            const rtc_half2* a2 = (const rtc_half2*) (A + a_row[r] + k_tile * 16);
            rtc_half2 a01 = a2[r0 >> 1];
            rtc_half2 a89 = a2[(r0 >> 1) + 4];
            accA[r] = rtc_exl3_fdot2(a01, frag0[0], accA[r]);
            accA[r] = rtc_exl3_fdot2(a89, frag0[1], accA[r]);
            accB[r] = rtc_exl3_fdot2(a01, frag1[0], accB[r]);
            accB[r] = rtc_exl3_fdot2(a89, frag1[1], accB[r]);
        }
    }

    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        accA[r] += rtc_shfl_xor(accA[r], 1);
        accA[r] += rtc_shfl_xor(accA[r], 2);
        accB[r] += rtc_shfl_xor(accB[r], 1);
        accB[r] += rtc_shfl_xor(accB[r], 2);
        float vA = rtc_shfl(accA[r], (lane & 7) * 4);
        float vB = rtc_shfl(accB[r], (lane & 7) * 4);
        out[r] = (lane & 8) ? vB : vA;
    }
}

template <bool c_fp32, int M>
RTC_INLINE void fused_epilogue_mr_batch
(
    const float* acc,
    const int tpb,
    void* Cb,
    const i64 row_off,
    const int ldc,
    const int rows_valid,
    const int tile_n,
    const int lane,
    const rtc_half* __restrict__ svh,
    int* seg_counter
)
{
    if (lane < 16)
    {
        for (int t = 0; t < tpb; ++t)
        {
            RTC_UNROLL
            for (int r = 0; r < M; ++r)
            {
                if (r >= rows_valid) break;
                const i64 out_idx = row_off + (i64) r * ldc + (tile_n + t) * 16 + lane;
                if constexpr (c_fp32)
                    ((float*) Cb)[out_idx] = acc[t * M + r];
                else
                    ((rtc_half*) Cb)[out_idx] = rtc_f_to_h(acc[t * M + r]);
            }
        }
    }

    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, tpb);
    old = rtc_shfl(old, 0);
    if (old != 8 - tpb) return;

    __threadfence();
    if (lane == 0) *seg_counter = 0;
    const int seg = tile_n / 8;
    const float r_scale = 0.088388347648f;
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        if (r >= rows_valid) break;
        const i64 seg_off = row_off + (i64) r * ldc + (i64) seg * 128;
        if constexpr (c_fp32)
            rtc_exl3_gemv_had_out_128_f(((float*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
        else
            rtc_exl3_gemv_had_out_128_h(((rtc_half*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
    }
}

template <bool c_fp32>
RTC_INLINE void zero_epilogue
(
    void* Cb,
    const i64 row_off,
    const int size_n,
    const int tile_n,
    const int lane,
    int* seg_counter,
    int* red_counter,
    const int red_target,
    const int num_tokens
)
{
    if (lane < 16)
    {
        const i64 out_idx = row_off + tile_n * 16 + lane;
        if constexpr (c_fp32) ((float*) Cb)[out_idx] = 0.0f;
        else                  ((rtc_half*) Cb)[out_idx] = rtc_h_from_u16(0u);
    }
    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, 1);
    old = rtc_shfl(old, 0);
    if (old != 7) return;
    __threadfence();
    if (lane == 0) *seg_counter = 0;

    __threadfence();
    if (lane == 0) old = atomicAdd(red_counter, 1);
    old = rtc_shfl(old, 0);
    if (old != red_target - 1) return;
    __threadfence();
    if (lane == 0) *red_counter = 0;
    const int seg = tile_n / 8;
    const int stride = red_target / num_tokens;
    const int col0 = seg * 128 + lane;
    for (int t = 0; t < num_tokens; ++t)
    {
        if constexpr (c_fp32)
        {
            const float* C_ = ((const float*) Cb) + (i64) t * stride * size_n + col0;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int jj = 0; jj < stride; ++jj)
            {
                RTC_UNROLL
                for (int c = 0; c < 4; ++c) sum[c] += C_[c * 32];
                C_ += size_n;
            }
            RTC_UNROLL
            for (int c = 0; c < 4; ++c)
                ((float*) Cb)[(i64) t * size_n + col0 + c * 32] = sum[c];
        }
        else
        {
            const rtc_half* C_ = ((const rtc_half*) Cb) + (i64) t * stride * size_n + col0;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int jj = 0; jj < stride; ++jj)
            {
                RTC_UNROLL
                for (int c = 0; c < 4; ++c) sum[c] += rtc_h_to_f(C_[c * 32]);
                C_ += size_n;
            }
            RTC_UNROLL
            for (int c = 0; c < 4; ++c)
                ((rtc_half*) Cb)[(i64) t * size_n + col0 + c * 32] = rtc_f_to_h(sum[c]);
        }
    }
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M, bool A_LDS = false>
RTC_INLINE void mr_body
(
    const rtc_half* __restrict__ A,
    const int lda,
    const u16* __restrict__ B,
    const int size_k,
    const int n_tiles_j,
    const int tile_n,
    void* Cb,
    const i64 row_off,
    const int ldc,
    const int rows_valid,
    const rtc_half* __restrict__ svh,
    int* seg_counters,
    const int warp_id,
    const int lane,
    const int core,
    const int tpb,
    const float w_scale = 0.0f,
    int* red_counters = nullptr,
    const int red_target = 0,
    const int size_n = 0,
    const int num_tokens = 1,
    float* out_dst = nullptr,
    const int out_ld = 0
)
{
    extern __shared__ char shared_mem[];
    float* sh_red = (float*) shared_mem;

    constexpr int T = RTC_EXL3_GEMV_TILES_TMAX;
    float acc[T * M];
    rtc_exl3_gemv_dot_tile_splitk_t<bits, cb, WARPS_PER_BLOCK, M, A_LDS, T>(
        core, tpb, A, lda, B, size_k, n_tiles_j, tile_n, warp_id, lane, sh_red, acc,
        [&](int tn, int k0, int k1, float* o)
        {
            dot_tile_direct_mr<bits, cb, M>(A, lda, B, n_tiles_j, tn, lane, k0, k1, o, rows_valid);
        },
        rows_valid
    );
    if (warp_id != 0) return;
    if constexpr (M == 1)
    {
        if (red_counters)
        {
            rtc_exl3_gemv_fused_epilogue_batch<c_fp32>(
                acc, tpb, Cb, row_off, size_n, tile_n, lane, svh, w_scale,
                seg_counters + tile_n / 8, red_counters + tile_n / 8,
                red_target, num_tokens, out_dst, out_ld);
            return;
        }
    }
    fused_epilogue_mr_batch<c_fp32, M>(
        acc, tpb, Cb, row_off, ldc, rows_valid, tile_n, lane, svh,
        seg_counters + tile_n / 8);
}

RTC_INLINE void moe_had_in_128_v
(
    rtc_half4 v,
    rtc_half* output_ptr,
    const rtc_half* __restrict__ scale,
    const int lane
)
{
    rtc_half4 scales = ((const rtc_half4*) scale)[lane];
    v.x = rtc_exl3_pin_h2(rtc_h2_mul(v.x, scales.x));
    v.y = rtc_exl3_pin_h2(rtc_h2_mul(v.y, scales.y));

    float v0 = rtc_h2_lo_f(v.x);
    float v1 = rtc_h2_hi_f(v.x);
    float v2 = rtc_h2_lo_f(v.y);
    float v3 = rtc_h2_hi_f(v.y);
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane);
    const float r_scale = 0.088388347648f;
    v.x = rtc_f2_to_h2(h0 * r_scale, h1 * r_scale);
    v.y = rtc_f2_to_h2(h2 * r_scale, h3 * r_scale);
    ((rtc_half4*) output_ptr)[lane] = v;
}

RTC_INLINE void moe_had_in_128_f4
(
    float v0, float v1, float v2, float v3,
    rtc_half* output_ptr,
    const rtc_half* __restrict__ scale,
    const int lane
)
{
    rtc_half4 scales = ((const rtc_half4*) scale)[lane];
    v0 *= rtc_h2_lo_f(scales.x);
    v1 *= rtc_h2_hi_f(scales.x);
    v2 *= rtc_h2_lo_f(scales.y);
    v3 *= rtc_h2_hi_f(scales.y);

    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane);
    const float r_scale = 0.088388347648f;
    rtc_half4 out;
    out.x = rtc_f2_to_h2(h0 * r_scale, h1 * r_scale);
    out.y = rtc_f2_to_h2(h2 * r_scale, h3 * r_scale);
    ((rtc_half4*) output_ptr)[lane] = out;
}

}  // namespace exl3_gemv_mr_rtc_ns

// =============================================================================
// KERNEL_KIND 0: exl3_gemv_mr_had_in_single_rtc
// =============================================================================
#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(256)
void exl3_gemv_mr_had_in_single_rtc
(
    const rtc_half* __restrict__ A,        // 0: GP_gemm_A
    const u16* __restrict__ B,             // 1: GP_gemm_B_trellis (patch host only)
    void* __restrict__ C,                  // 2: GP_gemm_C (patch host only)
    const rtc_half* __restrict__ suh,      // 3: GP_gemm_B_suh
    rtc_half* __restrict__ A_had,          // 4: GP_gemm_A_had
    const rtc_half* __restrict__ svh,      // 5: GP_gemm_B_svh (patch host only)
    RtcExl3GemvMrParams* __restrict__ pb,
    const int size_k,
    const int size_m
)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        pb->B = B;
        pb->C = C;
        pb->A_had = A_had;
        pb->svh = svh;
    }
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= size_m * k_segs) return;
    const int row = warp_id / k_segs;
    const int seg = warp_id % k_segs;
    const i64 off = (i64) row * size_k + seg * 128;
    rtc_exl3_gemv_had_in_128(A + off, A_had + off, suh + seg * 128, lane);
}

// =============================================================================
// KERNEL_KIND 1: exl3_gemv_mr_had_in_multi_rtc
// =============================================================================
#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(256)
void exl3_gemv_mr_had_in_multi_rtc
(
    const rtc_half* __restrict__ A,          // 0: GP_mgemm_A
    void* __restrict__ C,                    // 1: GP_mgemm_C (patch host only)
    const i64* __restrict__ indices,         // 2: GP_mgemm_indices
    const rtc_half* __restrict__ weights,    // 3: GP_mgemm_weights (patch host only)
    RtcExl3GemvMrParams* __restrict__ pb,
    const u64* __restrict__ suh_list,
    rtc_half* __restrict__ A_had,
    const int size_k,
    const int size_m,
    const int bszm_in,
    const int bszm,
    const int min_index,
    const int max_index,
    const int* __restrict__ had_src_list,
    const int num_had_src
)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        pb->Cm = C;
        pb->indices = indices;
        pb->weights = weights;
    }
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    const int n_slabs = had_src_list ? num_had_src : bszm;
    if (warp_id >= n_slabs * size_m * k_segs) return;
    const int j   = warp_id / (size_m * k_segs);
    const int row = (warp_id / k_segs) % size_m;
    const int seg = warp_id % k_segs;

    if (had_src_list)
    {
        const rtc_half* suh = (const rtc_half*) suh_list[j];
        const int a_idx = (bszm_in == 1) ? 0 : had_src_list[bszm + j];
        const rtc_half* A_src = A + ((i64) a_idx * size_m + row) * size_k + seg * 128;
        rtc_half* dst = A_had + ((i64) j * size_m + row) * size_k + seg * 128;
        rtc_exl3_gemv_had_in_128(A_src, dst, suh + seg * 128, lane);
        return;
    }

    int orig_pos;
    int mat_index = rtc_exl3_mgemv_mat_index(indices, j, bszm, min_index, max_index, &orig_pos);
    if (mat_index < 0) return;

    const rtc_half* suh = (const rtc_half*) suh_list[mat_index];
    const rtc_half* A_src = (bszm_in == 1 ? A : A + (i64) j * size_m * size_k)
                            + (i64) row * size_k + seg * 128;
    rtc_half* dst = A_had + ((i64) j * size_m + row) * size_k + seg * 128;
    rtc_exl3_gemv_had_in_128(A_src, dst, suh + seg * 128, lane);
}

// =============================================================================
// KERNEL_KIND 2: exl3_gemv_mr_had_in_conv1d_rtc
// =============================================================================
#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(256)
void exl3_gemv_mr_had_in_conv1d_rtc
(
    const rtc_half* __restrict__ A,          // 0: GP_mgemm_A
    void* __restrict__ conv_state,           // 1: GP_conv1d_state (patch host)
    const int* __restrict__ conv_slots,      // 2: GP_conv1d_slots (patch host)
    RtcExl3GemvMrParams* __restrict__ pb,
    const u64* __restrict__ suh_list,
    rtc_half* __restrict__ A_had,
    const int size_k,
    const int size_m,
    const int bszm_in,
    const int bszm,
    const int* __restrict__ had_src_list,
    const int num_had_src
)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        pb->conv_state = conv_state;
        pb->conv_slots = conv_slots;
    }
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= num_had_src * size_m * k_segs) return;
    const int src = warp_id / (size_m * k_segs);
    const int row = (warp_id / k_segs) % size_m;
    const int seg = warp_id % k_segs;

    const rtc_half* suh = (const rtc_half*) suh_list[src];
    const int a_idx = (bszm_in == 1) ? 0 : had_src_list[bszm + src];
    const rtc_half* A_src = A + ((i64) a_idx * size_m + row) * size_k + seg * 128;
    rtc_half* dst = A_had + ((i64) src * size_m + row) * size_k + seg * 128;
    rtc_exl3_gemv_had_in_128(A_src, dst, suh + seg * 128, lane);
}

// =============================================================================
// KERNEL_KIND 3: exl3_gemv_mr_dot_single_rtc
// =============================================================================
#elif KERNEL_KIND == 3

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
#ifndef K_M
    #define K_M 1
#endif

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_gemv_mr_dot_single_rtc
(
    RtcExl3GemvMrParams* __restrict__ pb,
    const int size_k,
    const int size_n,
    const int size_m,
    const int core,
    const int tpb
)
{
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;
    exl3_gemv_mr_rtc_ns::mr_body<K_BITS, (K_C_FP32 != 0), K_CB, K_WARPS, K_M>(
        pb->A_had, size_k, pb->B, size_k, n_tiles, tile_n,
        pb->C, 0, size_n, size_m, pb->svh,
        pb->seg_counters, warp_id, lane, core, tpb);
}

// =============================================================================
// KERNEL_KIND 4: exl3_gemv_mr_dot_multi_rtc
// =============================================================================
#elif KERNEL_KIND == 4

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
#ifndef K_M
    #define K_M 1
#endif

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_gemv_mr_dot_multi_rtc
(
    RtcExl3GemvMrParams* __restrict__ pb,
    const u64* __restrict__ B_list,
    const u64* __restrict__ svh_list,
    const rtc_half* __restrict__ A_had,
    const int size_k,
    const int size_n,
    const int size_m,
    const int bszm,
    const int min_index,
    const int max_index,
    const int* __restrict__ size_n_list,
    void* const* __restrict__ c_list,
    const int* __restrict__ n_stride_list,
    const int* __restrict__ had_src_list,
    const int core,
    const int tpb,
    const int num_tokens,
    const int weighted
)
{
    constexpr int bits = K_BITS;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int cb = K_CB;
    constexpr int WARPS_PER_BLOCK = K_WARPS;
    constexpr int M = K_M;

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;

    int orig_pos;
    int mat_index = rtc_exl3_mgemv_mat_index(pb->indices, j, bszm, min_index, max_index, &orig_pos);
    if (mat_index < 0)
    {
        if (M == 1 && weighted && min_index < 0 && warp_id == 0)
        {
            const int n_segs0 = size_n / 128;
            const int red_target = rtc_exl3_mgemv_packed_count(pb->indices, bszm, min_index, max_index);
            for (int t = 0; t < tpb; ++t)
                exl3_gemv_mr_rtc_ns::zero_epilogue<c_fp32>(
                    pb->Cm, (i64) j * size_n, size_n, tile_n + t, lane,
                    pb->seg_counters + j * n_segs0 + (tile_n + t) / 8,
                    pb->red_counters + (tile_n + t) / 8, red_target, num_tokens);
        }
        return;
    }

    const int n_j = size_n_list ? size_n_list[mat_index] : size_n;
    const int n_tiles_j = n_j / 16;
    if (tile_n >= n_tiles_j) return;

    const int b_n_tiles = n_stride_list ? (n_stride_list[mat_index] / 16) : n_tiles_j;
    void* Cb = c_list ? c_list[mat_index] : pb->Cm;
    const i64 row_off = c_list ? 0 : (i64) j * size_m * size_n;
    const int ldc = n_stride_list ? n_stride_list[mat_index] : (c_list ? n_j : size_n);
    const int had_slot = had_src_list ? had_src_list[j] : j;
    const int n_segs = size_n / 128;

    if (M == 1 && weighted)
    {
        const rtc_half* weights = pb->weights;
        const float w_scale = 0.088388347648f * rtc_h_to_f(weights[orig_pos]);
        const int red_target = rtc_exl3_mgemv_packed_count(pb->indices, bszm, min_index, max_index);
        exl3_gemv_mr_rtc_ns::mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M>(
            A_had + (i64) had_slot * size_m * size_k, size_k,
            (const u16*) B_list[mat_index], size_k, b_n_tiles, tile_n,
            Cb, row_off, ldc, size_m, (const rtc_half*) svh_list[mat_index],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb,
            w_scale, pb->red_counters, red_target, size_n, num_tokens);
        return;
    }

    exl3_gemv_mr_rtc_ns::mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M>(
        A_had + (i64) had_slot * size_m * size_k, size_k,
        (const u16*) B_list[mat_index], size_k, b_n_tiles, tile_n,
        Cb, row_off, ldc, size_m, (const rtc_half*) svh_list[mat_index],
        pb->seg_counters + j * n_segs, warp_id, lane, core, tpb);
}

// =============================================================================
// KERNEL_KIND 5: exl3_gemv_mr_dot_conv1d_rtc (c_fp32=true, cb=2, M in {1,2,4})
// =============================================================================
#elif KERNEL_KIND == 5

#ifndef K_BITS
    #define K_BITS 4
#endif
#ifndef K_WARPS
    #define K_WARPS 8
#endif
#ifndef K_M
    #define K_M 1
#endif

template <int M>
RTC_INLINE void fused_epilogue_mr_conv1d
(
    const float* acc,
    void* Cb,
    const i64 row_off,
    const int ldc,
    const int rows_valid,
    const int tile_n,
    const int lane,
    const rtc_half* __restrict__ svh,
    int* seg_counter,
    const int conv_off,
    void* __restrict__ conv_state,
    const int* __restrict__ conv_slots,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    void* __restrict__ conv_out,
    const int conv_dim,
    const int conv_state_size,
    const int conv_K,
    const int conv_bsz,
    const int conv_history
)
{
    if (lane < 16)
    {
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            if (r >= rows_valid) break;
            const i64 out_idx = row_off + (i64) r * ldc + tile_n * 16 + lane;
            ((float*) Cb)[out_idx] = acc[r];
        }
    }

    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, 1);
    old = rtc_shfl(old, 0);
    if (old != 7) return;

    __threadfence();
    if (lane == 0) *seg_counter = 0;
    const int seg = tile_n / 8;
    const float r_scale = 0.088388347648f;

    if (conv_off < 0)
    {
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            if (r >= rows_valid) break;
            const i64 seg_off = row_off + (i64) r * ldc + (i64) seg * 128;
            rtc_exl3_gemv_had_out_128_f(((float*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
        }
        return;
    }

    float4 vals[M];
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        if (r < rows_valid)
        {
            const i64 seg_off = row_off + (i64) r * ldc + (i64) seg * 128;
            vals[r] = rtc_exl3_gemv_had_out_128_f_reg(((const float*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
        }
    }

    u16* out_bf = (u16*) conv_out;
    const int d0 = conv_off + seg * 128 + lane * 4;

    RTC_UNROLL
    for (int ci = 0; ci < 4; ++ci)
    {
        const int d = d0 + ci;
        float x_in[M];
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
            x_in[r] = (&vals[r].x)[ci];

        const u16* w_d = ((const u16*) conv_weight) + (u64) d * conv_K;
        const float bias_d = conv_bias ? rtc_bf16_to_f(((const u16*) conv_bias)[d]) : 0.0f;

        if (conv_K == 4)
        {
            uint2 wv = *(const uint2*) w_d;
            const u16* wp = reinterpret_cast<const u16*>(&wv);
            const float w0 = rtc_bf16_to_f(wp[0]);
            const float w1 = rtc_bf16_to_f(wp[1]);
            const float w2 = rtc_bf16_to_f(wp[2]);
            const float w3 = rtc_bf16_to_f(wp[3]);

            if (conv_bsz == 1)
            {
                const int slot = conv_slots ? conv_slots[0] : 0;
                u16* state_d = ((u16*) conv_state) + ((u64) slot * conv_dim + d) * conv_state_size;
                const float os0 = rtc_bf16_to_f(state_d[0]);
                const float os1 = rtc_bf16_to_f(state_d[1]);
                const float os2 = rtc_bf16_to_f(state_d[2]);
                const float os3 = rtc_bf16_to_f(state_d[3]);
                float x0 = os1, x1 = os2, x2 = os3;
                RTC_UNROLL
                for (int m = 0; m < M; ++m)
                {
                    if (m >= rows_valid) break;
                    const float x3 = x_in[m];
                    float a = fmaf(w3, x3, fmaf(w2, x2, fmaf(w1, x1, fmaf(w0, x0, bias_d))));
                    a *= 1.0f / (1.0f + __expf(-a));
                    out_bf[(u64) m * conv_dim + d] = rtc_f_to_bf16(a);
                    x0 = x1; x1 = x2; x2 = x3;
                }
                const float os[4] = { os0, os1, os2, os3 };
                if (!conv_history)
                {
                    RTC_UNROLL
                    for (int k = 0; k < 4; ++k)
                    {
                        int src_t = rows_valid + k;
                        float v = (src_t < 4) ? os[src_t] : x_in[src_t - 4];
                        state_d[k] = rtc_f_to_bf16(v);
                    }
                }
                else
                {
                    const int total = 4 + rows_valid;
                    const int write_size = conv_state_size < total ? conv_state_size : total;
                    const int dst_start = conv_state_size - write_size;
                    const int src_start = total - write_size;
                    for (int j = 0; j < write_size; ++j)
                    {
                        int src_t = src_start + j;
                        float v = (src_t < 4) ? os[src_t] : x_in[src_t - 4];
                        state_d[dst_start + j] = rtc_f_to_bf16(v);
                    }
                }
            }
            else
            {
                RTC_UNROLL
                for (int b = 0; b < M; ++b)
                {
                    if (b >= rows_valid) break;
                    const int slot = conv_slots ? conv_slots[b] : b;
                    u16* state_d = ((u16*) conv_state) + ((u64) slot * conv_dim + d) * conv_state_size;
                    const float os0 = rtc_bf16_to_f(state_d[0]);
                    const float os1 = rtc_bf16_to_f(state_d[1]);
                    const float os2 = rtc_bf16_to_f(state_d[2]);
                    const float os3 = rtc_bf16_to_f(state_d[3]);
                    const float x3 = x_in[b];
                    float a = fmaf(w3, x3, fmaf(w2, os3, fmaf(w1, os2, fmaf(w0, os1, bias_d))));
                    a *= 1.0f / (1.0f + __expf(-a));
                    out_bf[(u64) b * conv_dim + d] = rtc_f_to_bf16(a);
                    if (!conv_history)
                    {
                        state_d[0] = rtc_f_to_bf16(os1);
                        state_d[1] = rtc_f_to_bf16(os2);
                        state_d[2] = rtc_f_to_bf16(os3);
                        state_d[3] = rtc_f_to_bf16(x3);
                    }
                    else
                    {
                        const float sv[5] = { os0, os1, os2, os3, x3 };
                        const int write_size = conv_state_size < 5 ? conv_state_size : 5;
                        const int dst_start = conv_state_size - write_size;
                        const int src_start = 5 - write_size;
                        for (int j = 0; j < write_size; ++j)
                            state_d[dst_start + j] = rtc_f_to_bf16(sv[src_start + j]);
                    }
                }
            }
        }
        else
        {
            constexpr int MAX_K = 16;
            float w[MAX_K];
            RTC_UNROLL
            for (int k = 0; k < MAX_K; ++k)
                if (k < conv_K) w[k] = rtc_bf16_to_f(w_d[k]);
            const int seqlen = (conv_bsz == 1) ? rows_valid : 1;
            for (int b = 0; b < conv_bsz; ++b)
            {
                const int slot = conv_slots ? conv_slots[b] : b;
                u16* state_d = ((u16*) conv_state) + ((u64) slot * conv_dim + d) * conv_state_size;
                float os[MAX_K], win[MAX_K];
                RTC_UNROLL
                for (int k = 0; k < MAX_K; ++k)
                    if (k < conv_K) os[k] = rtc_bf16_to_f(state_d[k]);
                RTC_UNROLL
                for (int k = 0; k < MAX_K - 1; ++k)
                    if (k < conv_K - 1) win[k] = os[k + 1];
                const int last = conv_K > 0 ? conv_K - 1 : 0;
                for (int s = 0; s < seqlen; ++s)
                {
                    const int row = b * seqlen + s;
                    win[last] = x_in[row];
                    float a = bias_d;
                    RTC_UNROLL
                    for (int k = 0; k < MAX_K; ++k)
                        if (k < conv_K) a = fmaf(w[k], win[k], a);
                    a *= 1.0f / (1.0f + __expf(-a));
                    out_bf[(u64) row * conv_dim + d] = rtc_f_to_bf16(a);
                    RTC_UNROLL
                    for (int k = 0; k < MAX_K - 1; ++k)
                        if (k < conv_K - 1) win[k] = win[k + 1];
                }
                if (!conv_history)
                {
                    for (int k = 0; k < conv_K; ++k)
                    {
                        int src_t = seqlen + k;
                        float v = (src_t < conv_K) ? os[src_t] : x_in[b * seqlen + src_t - conv_K];
                        state_d[k] = rtc_f_to_bf16(v);
                    }
                }
                else
                {
                    const int total = conv_K + seqlen;
                    const int write_size = conv_state_size < total ? conv_state_size : total;
                    const int dst_start = conv_state_size - write_size;
                    const int src_start = total - write_size;
                    for (int j = 0; j < write_size; ++j)
                    {
                        int src_t = src_start + j;
                        float v = (src_t < conv_K) ? os[src_t] : x_in[b * seqlen + src_t - conv_K];
                        state_d[dst_start + j] = rtc_f_to_bf16(v);
                    }
                }
            }
        }
    }
}

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_gemv_mr_dot_conv1d_rtc
(
    RtcExl3GemvMrParams* __restrict__ pb,
    const u64* __restrict__ B_list,
    const u64* __restrict__ svh_list,
    const rtc_half* __restrict__ A_had,
    const int size_k,
    const int size_n,
    const int size_m,
    const int* __restrict__ size_n_list,
    void* const* __restrict__ c_list,
    const int* __restrict__ n_stride_list,
    const int* __restrict__ had_src_list,
    const int* __restrict__ conv_col_off_list,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    void* __restrict__ conv_out,
    const int conv_dim,
    const int conv_state_size,
    const int conv_K,
    const int conv_bsz,
    const int conv_history,
    const int core,
    const int tpb
)
{
    constexpr int bits = K_BITS;
    constexpr int WARPS_PER_BLOCK = K_WARPS;
    constexpr int M = K_M;

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;

    const int n_j = size_n_list[j];
    const int n_tiles_j = n_j / 16;
    if (tile_n >= n_tiles_j) return;

    const int n_stride = n_stride_list[j];
    const int b_n_tiles = n_stride / 16;
    const int had_slot = had_src_list[j];
    const int n_segs = size_n / 128;
    const rtc_half* A_slab = A_had + (i64) had_slot * size_m * size_k;
    const u16* B_mat = (const u16*) B_list[j];

    extern __shared__ char shared_mem[];
    float* sh_red = (float*) shared_mem;

    constexpr int T = RTC_EXL3_GEMV_TILES_TMAX;
    float acc[T * M];
    rtc_exl3_gemv_dot_tile_splitk_t<bits, 2, WARPS_PER_BLOCK, M, false, T>(
        core, tpb, A_slab, size_k, B_mat, size_k, b_n_tiles, tile_n, warp_id, lane, sh_red, acc,
        [&](int tn, int k0, int k1, float* o)
        {
            exl3_gemv_mr_rtc_ns::dot_tile_direct_mr<bits, 2, M>(A_slab, size_k, B_mat, b_n_tiles, tn, lane, k0, k1, o, size_m);
        },
        size_m
    );
    if (warp_id != 0) return;

    void* Cb = c_list[j];
    const rtc_half* svh = (const rtc_half*) svh_list[j];
    int* seg_counters = pb->seg_counters + j * n_segs;
    const int conv_off = conv_col_off_list[j];
    void* conv_state = pb->conv_state;
    const int* conv_slots = pb->conv_slots;

    for (int t = 0; t < tpb; ++t)
        fused_epilogue_mr_conv1d<M>(
            acc + t * M, Cb, 0, n_stride, size_m, tile_n + t, lane, svh,
            seg_counters + (tile_n + t) / 8, conv_off,
            conv_state, conv_slots, conv_weight, conv_bias, conv_out,
            conv_dim, conv_state_size, conv_K, conv_bsz, conv_history);
}

// =============================================================================
// KERNEL_KIND 6: exl3_moe_dec_had_gu_rtc (+ fused 1-block group planner)
// =============================================================================
#elif KERNEL_KIND == 6

RTC_INLINE void moe_dec_build_groups
(
    RtcExl3GemvMrParams* __restrict__ pb,
    const i64* __restrict__ sel,
    const rtc_half* __restrict__ weights,
    const int S,
    const int min_expert,
    const int max_expert,
    const int max_run
)
{
    __shared__ i16 sh_local[64];
    __shared__ i16 sh_order[64];
    __shared__ i16 sh_pos_in_exp[64];
    __shared__ int sh_run_start[65];
    __shared__ u32 sh_mask[2];
    __shared__ u32 sh_w_starts[2];
    __shared__ u32 sh_bm[9][2];
    __shared__ int sh_n_active;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    bool ok = false;
    int local_e = -1;
    if (t < S)
    {
        i64 e = sel[t];
        ok = true;
        if (min_expert >= 0)
        {
            ok = (e >= min_expert && e < max_expert);
            e -= min_expert;
        }
        if (weights && rtc_h_to_f(weights[t]) == 0.0f) ok = false;
        if (ok) local_e = (int) e;
    }
    if (warp < 2)
    {
        u32 bm = rtc_ballot(ok);
        if (lane == 0) sh_mask[warp] = bm;
        sh_local[t] = (i16) local_e;
    }
    __syncthreads();

    if (warp < 2 && local_e >= 0)
    {
        int rank = 0;
        int first = 0;
        for (int u = 0; u < S; ++u)
        {
            const int eu = (int) sh_local[u];
            if (eu >= 0)
            {
                if (eu < local_e) { first++; rank++; }
                else if (eu == local_e && u < t) { rank++; }
            }
        }
        sh_order[rank] = (i16) t;
        sh_pos_in_exp[rank] = (i16) (rank - first);
    }
    if (t == 0)
    {
        u64 mask = (u64) sh_mask[0] | ((u64) sh_mask[1] << 32);
        pb->moe_active_mask = mask;
        sh_n_active = __popc(sh_mask[0]) + __popc(sh_mask[1]);
    }
    __syncthreads();

    const int n_active = sh_n_active;
    const bool is_start = (t < n_active) && (((int) sh_pos_in_exp[t] & (max_run - 1)) == 0);
    u32 sb = 0u;
    if (warp < 2)
    {
        sb = rtc_ballot(is_start);
        if (lane == 0) sh_w_starts[warp] = (u32) __popc(sb);
    }
    __syncthreads();

    const int ng = (int) (sh_w_starts[0] + sh_w_starts[1]);
    if (warp < 2 && is_start)
    {
        const int run_id = (warp ? (int) sh_w_starts[0] : 0) + __popc(sb & ((1u << lane) - 1u));
        sh_run_start[run_id] = t;
    }
    if (t == 0)
    {
        sh_run_start[ng] = n_active;
        pb->moe_num_groups = ng;
        pb->moe_active_slots = n_active;
    }
    __syncthreads();

    int start = 0;
    int my_cnt = 0;
    if (t < ng)
    {
        start = sh_run_start[t];
        my_cnt = sh_run_start[t + 1] - start;
    }
    if (warp < 2)
    {
        for (int c = 1; c <= max_run; ++c)
        {
            u32 bm = rtc_ballot(my_cnt == c);
            if (lane == 0) sh_bm[c][warp] = bm;
        }
    }
    __syncthreads();

    if (t < ng)
    {
        int dst_g = 0;
        for (int c = max_run; c > my_cnt; --c)
            dst_g += __popc(sh_bm[c][0]) + __popc(sh_bm[c][1]);
        if (warp == 1) dst_g += __popc(sh_bm[my_cnt][0]);
        dst_g += __popc(sh_bm[my_cnt][warp] & ((1u << lane) - 1u));

        pb->moe_group_expert[dst_g] = (int) sh_local[sh_order[start]];
        pb->moe_group_count[dst_g] = my_cnt;
        for (int r = 0; r < my_cnt; ++r)
            pb->moe_group_slots[dst_g][r] = (int) sh_order[start + r];
    }
}

extern "C" __global__ __launch_bounds__(256)
void exl3_moe_dec_had_gu_rtc
(
    RtcExl3GemvMrParams* __restrict__ pb,
    const rtc_half* __restrict__ y,
    const i64* __restrict__ sel,
    const rtc_half* __restrict__ weights,
    const u64* __restrict__ suh_gu,
    rtc_half* __restrict__ yh,
    const int H_in,
    const int size_k,
    const int S,
    const int top_k,
    const int E,
    const int n_proj,
    const int rot_blocks,
    const int build_groups,
    const int min_expert,
    const int max_expert,
    const int max_run
)
{
    if (build_groups && (int) blockIdx.x == rot_blocks)
    {
        moe_dec_build_groups(pb, sel, weights, S, min_expert, max_expert, max_run);
        return;
    }
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= n_proj * S * k_segs) return;
    const int j = warp_id / k_segs;
    const int seg = warp_id % k_segs;
    const int js = j < S ? j : j - S;
    i64 e = sel[js];
    if (min_expert >= 0)
    {
        if (e < min_expert || e >= max_expert) return;
        e -= min_expert;
    }
    const int mat = (int) e + (j < S ? 0 : E);
    const int token = js / top_k;
    const rtc_half* suh = (const rtc_half*) suh_gu[mat];
    if (H_in == size_k)
    {
        rtc_exl3_gemv_had_in_128(y + (i64) token * H_in + seg * 128,
                                 yh + (i64) j * size_k + seg * 128, suh + seg * 128, lane);
    }
    else
    {
        const int col = seg * 128 + lane * 4;
        const rtc_half* xr = y + (i64) token * H_in;
        rtc_half4 v;
        if (col + 3 < H_in)
        {
            v = ((const rtc_half4*) (xr + col))[0];
        }
        else
        {
            rtc_half h0 = (col + 0 < H_in) ? xr[col + 0] : rtc_h_from_u16(0u);
            rtc_half h1 = (col + 1 < H_in) ? xr[col + 1] : rtc_h_from_u16(0u);
            rtc_half h2 = (col + 2 < H_in) ? xr[col + 2] : rtc_h_from_u16(0u);
            rtc_half h3 = (col + 3 < H_in) ? xr[col + 3] : rtc_h_from_u16(0u);
            v.x = rtc_h2_pack(h0, h1);
            v.y = rtc_h2_pack(h2, h3);
        }
        exl3_gemv_mr_rtc_ns::moe_had_in_128_v(v, yh + (i64) j * size_k + seg * 128, suh + seg * 128, lane);
    }
}

// =============================================================================
// KERNEL_KIND 7: exl3_moe_dec_had_act_rtc
// =============================================================================
#elif KERNEL_KIND == 7

RTC_INLINE float moe_act_silu(float x)
{
    return x * (1.0f / (1.0f + __expf(-x)));
}

RTC_INLINE float moe_act_gelu(float x)
{
    constexpr float c = 0.797884560803f;
    float t = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + rtc_tanh_approx(t));
}

RTC_INLINE float moe_act_relu2(float x)
{
    x = rtc_fmaxf(0.0f, x);
    return x * x;
}

RTC_INLINE float moe_act_gate(int act, bool gated, float g, float u, float limit, float limit2)
{
    if (act == MOE_COOP_ACT_SILU_OAI)
    {
        if (limit != 0.0f)
        {
            g = rtc_fminf(g, limit);
            u = rtc_fminf(rtc_fmaxf(u, -limit), limit);
        }
        float glu = g * (1.0f / (1.0f + __expf(-1.702f * g)));
        return (u + 1.0f) * glu;
    }
    if (act == MOE_COOP_ACT_SOFTCAP)
    {
        float gc = limit * tanhf(g / limit);
        float uc = limit2 * tanhf(u / limit2);
        return gc * (1.0f / (1.0f + __expf(-g))) * uc;
    }
    if (act == MOE_COOP_ACT_CLAMPED_RELU2)
    {
        if (u <= 0.0f) return 0.0f;
        float r = limit * tanhf(u / limit);
        return r * r;
    }
    float x;
    if (!gated) x = rtc_fmaxf(0.0f, u);
    else if (act == MOE_COOP_ACT_SILU) x = moe_act_silu(g);
    else if (act == MOE_COOP_ACT_GELU) x = moe_act_gelu(g);
    else x = moe_act_relu2(g);
    if (limit != 0.0f)
    {
        u = rtc_fminf(rtc_fmaxf(u, -limit), limit);
        x = rtc_fminf(x, limit);
    }
    return x * u;
}

RTC_INLINE rtc_half2 moe_silu_h2(rtc_half2 x)
{
    float2 xf = rtc_h2_to_f2(x);
    return rtc_f2_to_h2(moe_act_silu(xf.x), moe_act_silu(xf.y));
}

extern "C" __global__ __launch_bounds__(256)
void exl3_moe_dec_had_act_rtc
(
    const rtc_half* __restrict__ gu,
    const i64* __restrict__ sel,
    const u64* __restrict__ suh_d,
    const u64* __restrict__ g_bias,
    const u64* __restrict__ u_bias,
    rtc_half* __restrict__ a_had,
    const int size_k,
    const int S,
    const int act,
    const int gated,
    const float act_limit,
    const float act_limit2,
    const int min_expert,
    const int max_expert
)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= S * k_segs) return;
    const int j = warp_id / k_segs;
    const int seg = warp_id % k_segs;
    i64 e = sel[j];
    if (min_expert >= 0)
    {
        if (e < min_expert || e >= max_expert) return;
        e -= min_expert;
    }
    const int local = (int) e;
    const i64 off = (i64) j * size_k + seg * 128;
    const rtc_half* suh = (const rtc_half*) suh_d[local];

    if (gated && act == MOE_COOP_ACT_SILU && !g_bias && !u_bias)
    {
        rtc_half4 g = ((const rtc_half4*) (gu + off))[lane];
        rtc_half4 u = ((const rtc_half4*) (gu + (i64) S * size_k + off))[lane];
        rtc_half2 xg[2] = { g.x, g.y };
        rtc_half2 yu[2] = { u.x, u.y };
        RTC_UNROLL
        for (int i = 0; i < 2; ++i)
        {
            rtc_half2 x2 = moe_silu_h2(xg[i]);
            rtc_half2 y2 = yu[i];
            if (act_limit != 0.0f)
            {
                float2 yf = rtc_h2_to_f2(y2);
                float2 xf = rtc_h2_to_f2(x2);
                yf.x = rtc_fminf(rtc_fmaxf(yf.x, -act_limit), act_limit);
                yf.y = rtc_fminf(rtc_fmaxf(yf.y, -act_limit), act_limit);
                xf.x = rtc_fminf(xf.x, act_limit);
                xf.y = rtc_fminf(xf.y, act_limit);
                y2 = rtc_f2_to_h2(yf.x, yf.y);
                x2 = rtc_f2_to_h2(xf.x, xf.y);
            }
            xg[i] = rtc_h2_mul(x2, y2);
        }
        rtc_half4 a;
        a.x = xg[0];
        a.y = xg[1];
        exl3_gemv_mr_rtc_ns::moe_had_in_128_v(a, a_had + off, suh + seg * 128, lane);
        return;
    }

    rtc_half4 uh = ((const rtc_half4*) (gu + (gated ? (i64) S * size_k : 0) + off))[lane];
    float u0 = rtc_h2_lo_f(uh.x);
    float u1 = rtc_h2_hi_f(uh.x);
    float u2 = rtc_h2_lo_f(uh.y);
    float u3 = rtc_h2_hi_f(uh.y);
    if (u_bias)
    {
        rtc_half4 ub = ((const rtc_half4*) (((const rtc_half*) u_bias[local]) + seg * 128))[lane];
        u0 += rtc_h2_lo_f(ub.x);
        u1 += rtc_h2_hi_f(ub.x);
        u2 += rtc_h2_lo_f(ub.y);
        u3 += rtc_h2_hi_f(ub.y);
    }

    float g0 = u0, g1 = u1, g2 = u2, g3 = u3;
    if (gated)
    {
        rtc_half4 gh = ((const rtc_half4*) (gu + off))[lane];
        g0 = rtc_h2_lo_f(gh.x);
        g1 = rtc_h2_hi_f(gh.x);
        g2 = rtc_h2_lo_f(gh.y);
        g3 = rtc_h2_hi_f(gh.y);
        if (g_bias)
        {
            rtc_half4 gb = ((const rtc_half4*) (((const rtc_half*) g_bias[local]) + seg * 128))[lane];
            g0 += rtc_h2_lo_f(gb.x);
            g1 += rtc_h2_hi_f(gb.x);
            g2 += rtc_h2_lo_f(gb.y);
            g3 += rtc_h2_hi_f(gb.y);
        }
    }

    const bool bgated = gated != 0;
    float a0 = moe_act_gate(act, bgated, g0, u0, act_limit, act_limit2);
    float a1 = moe_act_gate(act, bgated, g1, u1, act_limit, act_limit2);
    float a2 = moe_act_gate(act, bgated, g2, u2, act_limit, act_limit2);
    float a3 = moe_act_gate(act, bgated, g3, u3, act_limit, act_limit2);
    exl3_gemv_mr_rtc_ns::moe_had_in_128_f4(a0, a1, a2, a3, a_had + off, suh + seg * 128, lane);
}

// =============================================================================
// KERNEL_KIND 8: exl3_moe_dec_dot_rtc
// =============================================================================
#elif KERNEL_KIND == 8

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
void exl3_moe_dec_dot_rtc
(
    RtcExl3GemvMrParams* __restrict__ pb,
    const u64* __restrict__ B_list,
    const u64* __restrict__ svh_list,
    const i64* __restrict__ sel,
    const rtc_half* __restrict__ weights,
    const rtc_half* __restrict__ A_had,
    void* __restrict__ C,
    float* __restrict__ out_dst,
    const int out_ld,
    const int size_k,
    const int size_n,
    const int S,
    const int E,
    const int num_tokens,
    const int core,
    const int tpb
)
{
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;
    const int n_segs = size_n / 128;
    const int js = j < S ? j : j - S;
    const int mat = (int) sel[js] + (j < S ? 0 : E);
    const i64 row_off = (i64) j * size_n;

    if (weights)
    {
        const float w_scale = 0.088388347648f * rtc_h_to_f(weights[j]);
        exl3_gemv_mr_rtc_ns::mr_body<K_BITS, (K_C_FP32 != 0), K_CB, K_WARPS, 1>(
            A_had + (i64) j * size_k, size_k, (const u16*) B_list[mat], size_k, n_tiles, tile_n,
            C, row_off, size_n, 1, (const rtc_half*) svh_list[mat],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb,
            w_scale, pb->red_counters, S, size_n, num_tokens, out_dst, out_ld);
    }
    else
    {
        exl3_gemv_mr_rtc_ns::mr_body<K_BITS, (K_C_FP32 != 0), K_CB, K_WARPS, 1>(
            A_had + (i64) j * size_k, size_k, (const u16*) B_list[mat], size_k, n_tiles, tile_n,
            C, row_off, size_n, 1, (const rtc_half*) svh_list[mat],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb);
    }
}

// =============================================================================
// KERNEL_KIND 9: exl3_moe_dec_dot_grouped_rtc
// =============================================================================
#elif KERNEL_KIND == 9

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

template <int bits, int cb, int M, int U, int T>
RTC_INLINE void moe_dot_tile_tiles_idx
(
    const rtc_half* __restrict__ A,
    const int lda,
    const int* slots,
    const u16* __restrict__ B,
    const int n_tiles,
    const int tile_n,
    const int lane,
    const int kb_begin,
    const int kb_end,
    float* out,
    const int rows_valid
)
{
    (void) rows_valid;
    A = rtc_exl3_uni_ptr(A);
    B = rtc_exl3_uni_ptr(B);
    const int n_tiles_u = rtc_exl3_uni(n_tiles);
    const int tile_n_u = rtc_exl3_uni(tile_n);
    const int kb_begin_u = rtc_exl3_uni(kb_begin);
    const int kb_end_u = rtc_exl3_uni(kb_end);
    const int lda_u = rtc_exl3_uni(lda);

    constexpr int tile_bytes = RtcExl3Width<bits>::tile_bytes;
    const RtcExl3LanePlan<bits> lp = rtc_exl3_lane_plan<bits>(lane);
    constexpr int R = RtcExl3LanePlan<bits>::R;
    u32 off[R];
    RTC_UNROLL
    for (int i = 0; i < R; ++i) off[i] = lp.off[i];
    u32 a_off = (u32) (lane & 3) * 4u;

    float accA[T * M], accB[T * M];
    RTC_UNROLL
    for (int r = 0; r < T * M; ++r) { accA[r] = 0.0f; accB[r] = 0.0f; }

    const u32 b_stride = (u32) n_tiles_u * tile_bytes;
    rtc_exl3_g_char* b_c = (rtc_exl3_g_char*) (const char*) B + ((u64) kb_begin_u * n_tiles_u + tile_n_u) * tile_bytes;
    const char* a_c = (const char*) (A + kb_begin_u * 16);
    const int lda_b = lda_u * 2;
    u32 a_row[M];
    RTC_UNROLL
    for (int r = 0; r < M; ++r) a_row[r] = (u32) (rtc_exl3_uni(slots[r]) * lda_b);

    int k = kb_begin_u;
    if constexpr (U > 1)
    {
        for (; k + U <= kb_end_u; k += U)
        {
            rtc_exl3_tiles_step<bits, cb, M, false, U, T>(a_c, a_row, b_c, b_stride, off, a_off, lp, accA, accB);
            b_c += (u64) U * b_stride;
            a_c += U * 32;
        }
    }
    for (; k < kb_end_u; ++k)
    {
        rtc_exl3_tiles_step<bits, cb, M, false, 1, T>(a_c, a_row, b_c, b_stride, off, a_off, lp, accA, accB);
        b_c += b_stride;
        a_c += 32;
    }

    RTC_UNROLL
    for (int r = 0; r < T * M; ++r)
    {
        accA[r] += rtc_shfl_xor(accA[r], 1);
        accA[r] += rtc_shfl_xor(accA[r], 2);
        accB[r] += rtc_shfl_xor(accB[r], 1);
        accB[r] += rtc_shfl_xor(accB[r], 2);
        float vA = rtc_shfl(accA[r], (lane & 7) * 4);
        float vB = rtc_shfl(accB[r], (lane & 7) * 4);
        out[r] = (lane & 8) ? vB : vA;
    }
}

template <int bits, int cb, int WARPS_PER_BLOCK, int M, int T>
RTC_INLINE void moe_dot_tile_splitk_t_idx
(
    const int tpb,
    const rtc_half* __restrict__ A,
    const int lda,
    const int* slots,
    const u16* __restrict__ B,
    const int size_k,
    const int n_tiles,
    const int tile_n0,
    const int warp_id,
    const int lane,
    float* sh_red,
    float* out,
    const int rows_valid
)
{
    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int kb0 = rtc_exl3_uni(warp_id) * chunk;
    const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;

    float acc[T * M];
    RTC_UNROLL
    for (int i = 0; i < T * M; ++i) acc[i] = 0.0f;
    if (kb0 < kb1)
    {
        if constexpr (M == 1)
        {
            const rtc_half* A_row = A + (i64) rtc_exl3_uni(slots[0]) * lda;
            if (T > 1 && tpb == T)
                rtc_exl3_gemv_dot_tile_tiles<bits, cb, 1, false, rtc_exl3_tiles_u_splitk<bits, 1, T>(), T>
                    (A_row, lda, B, n_tiles, tile_n0, lane, kb0, kb1, acc, 1);
            else
                rtc_exl3_gemv_dot_tile_tiles<bits, cb, 1, false, rtc_exl3_tiles_u_splitk<bits, 1, 1>(), 1>
                    (A_row, lda, B, n_tiles, tile_n0, lane, kb0, kb1, acc, 1);
        }
        else
        {
            if (T > 1 && tpb == T)
                moe_dot_tile_tiles_idx<bits, cb, M, rtc_exl3_tiles_u_splitk<bits, M, T>(), T>
                    (A, lda, slots, B, n_tiles, tile_n0, lane, kb0, kb1, acc, rows_valid);
            else
                moe_dot_tile_tiles_idx<bits, cb, M, rtc_exl3_tiles_u_splitk<bits, M, 1>(), 1>
                    (A, lda, slots, B, n_tiles, tile_n0, lane, kb0, kb1, acc, rows_valid);
        }
    }

    if (lane < 16)
    {
        RTC_UNROLL
        for (int i = 0; i < T * M; ++i)
            if (i < tpb * M) sh_red[(warp_id * T * M + i) * 16 + lane] = acc[i];
    }
    __syncthreads();

    if (warp_id == 0 && lane < 16)
    {
        RTC_UNROLL
        for (int i = 0; i < T * M; ++i)
        {
            if (i >= tpb * M) break;
            float total = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < WARPS_PER_BLOCK; ++w)
                total += sh_red[(w * T * M + i) * 16 + lane];
            out[i] = total;
        }
    }
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M>
RTC_INLINE void moe_dec_dot_grouped_body
(
    const rtc_half* __restrict__ A_base,
    const u16* __restrict__ B,
    const rtc_half* __restrict__ svh,
    const rtc_half* __restrict__ d_bias,
    const rtc_half* __restrict__ weights,
    void* __restrict__ C_base,
    float* __restrict__ out_dst,
    const int out_ld,
    const int* slots,
    const int cnt,
    const int size_k,
    const int size_n,
    const int n_tiles,
    const int tile_n,
    int* seg_counters,
    int* red_counters,
    const int active_slots,
    const u64 active_mask,
    const int top_k,
    const int num_tokens,
    const int warp_id,
    const int lane,
    const int tpb
)
{
    extern __shared__ char shared_mem[];
    float* sh_red = (float*) shared_mem;
    constexpr int T = RTC_EXL3_GEMV_TILES_TMAX;
    float acc[T * M];

    moe_dot_tile_splitk_t_idx<bits, cb, WARPS_PER_BLOCK, M, T>(
        tpb, A_base, size_k, slots, B, size_k, n_tiles, tile_n,
        warp_id, lane, sh_red, acc, cnt);
    if (warp_id != 0) return;

    if (lane < 16)
    {
        for (int ti = 0; ti < tpb; ++ti)
        {
            const int tn = tile_n + ti;
            RTC_UNROLL
            for (int r = 0; r < M; ++r)
            {
                if (r >= cnt) break;
                const i64 out_idx = (i64) slots[r] * size_n + tn * 16 + lane;
                if constexpr (c_fp32)
                    ((float*) C_base)[out_idx] = acc[ti * M + r];
                else
                    ((rtc_half*) C_base)[out_idx] = rtc_f_to_h(acc[ti * M + r]);
            }
        }
    }

    __threadfence();
    int old = 0;
    const int seg = tile_n / 8;
    if (lane == 0) old = atomicAdd(seg_counters + seg, tpb);
    old = rtc_shfl(old, 0);
    if (old != 8 - tpb) return;

    __threadfence();
    if (lane == 0) seg_counters[seg] = 0;

    if constexpr (c_fp32)
    {
        if (d_bias)
        {
            rtc_half4 bh = ((const rtc_half4*) (d_bias + seg * 128))[lane];
            const float b0 = rtc_h2_lo_f(bh.x);
            const float b1 = rtc_h2_hi_f(bh.x);
            const float b2 = rtc_h2_lo_f(bh.y);
            const float b3 = rtc_h2_hi_f(bh.y);
            RTC_UNROLL
            for (int r = 0; r < M; ++r)
            {
                if (r >= cnt) break;
                const float rw = rtc_h_to_f(weights[slots[r]]);
                const i64 seg_off = (i64) slots[r] * size_n + (i64) seg * 128;
                float4 v = rtc_exl3_gemv_had_out_128_f_reg(((const float*) C_base) + seg_off, svh + seg * 128, 0.088388347648f, lane);
                v.x = (v.x + b0) * rw;
                v.y = (v.y + b1) * rw;
                v.z = (v.z + b2) * rw;
                v.w = (v.w + b3) * rw;
                ((float4*) (((float*) C_base) + seg_off))[lane] = v;
            }
        }
        else
        {
            RTC_UNROLL
            for (int r = 0; r < M; ++r)
            {
                if (r >= cnt) break;
                const float w_scale = 0.088388347648f * rtc_h_to_f(weights[slots[r]]);
                const i64 seg_off = (i64) slots[r] * size_n + (i64) seg * 128;
                rtc_exl3_gemv_had_out_128_f(((float*) C_base) + seg_off, svh + seg * 128, w_scale, lane);
            }
        }

        __threadfence();
        if (lane == 0) old = atomicAdd(red_counters + seg, cnt);
        old = rtc_shfl(old, 0);
        if (old + cnt != active_slots) return;

        __threadfence();
        if (lane == 0) red_counters[seg] = 0;
        const int col0 = seg * 128 + lane;
        for (int t = 0; t < num_tokens; ++t)
        {
            const float* C_ = ((const float*) C_base) + (i64) t * top_k * size_n + col0;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int jj = 0; jj < top_k; ++jj)
            {
                if ((active_mask >> (t * top_k + jj)) & 1ULL)
                {
                    RTC_UNROLL
                    for (int c = 0; c < 4; ++c) sum[c] += C_[c * 32];
                }
                C_ += size_n;
            }
            RTC_UNROLL
            for (int c = 0; c < 4; ++c)
            {
                const int col = col0 + c * 32;
                if (col < out_ld)
                    out_dst[(i64) t * out_ld + col] = sum[c];
            }
        }
    }
    else
    {
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            if (r >= cnt) break;
            const i64 seg_off = (i64) slots[r] * size_n + (i64) seg * 128;
            rtc_exl3_gemv_had_out_128_h(((rtc_half*) C_base) + seg_off, svh + seg * 128, 0.088388347648f, lane);
        }
    }
}

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_moe_dec_dot_grouped_rtc
(
    RtcExl3GemvMrParams* __restrict__ pb,
    const u64* __restrict__ B_list,
    const u64* __restrict__ svh_list,
    const u64* __restrict__ d_bias_list,
    const rtc_half* __restrict__ weights,
    const rtc_half* __restrict__ A_had,
    void* __restrict__ C,
    float* __restrict__ out_dst,
    const int out_ld,
    const int size_k,
    const int size_n,
    const int S,
    const int E,
    const int n_proj,
    const int top_k,
    const int num_tokens,
    const int tpb
)
{
    constexpr int bits = K_BITS;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int cb = K_CB;
    constexpr int WARPS_PER_BLOCK = K_WARPS;

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int by = blockIdx.y;
    const int g = (n_proj == 2) ? (by >> 1) : by;
    const int proj = (n_proj == 2) ? (by & 1) : 0;
    const int tile_n = blockIdx.x * tpb;
    const int ng = pb->moe_num_groups;

    if (ng == 0)
    {
        if constexpr (c_fp32)
        {
            if (by == 0 && warp_id == 0 && lane < 16)
            {
                for (int t = 0; t < num_tokens; ++t)
                    for (int ti = 0; ti < tpb; ++ti)
                    {
                        const int col = (tile_n + ti) * 16 + lane;
                        if (col < out_ld) out_dst[(i64) t * out_ld + col] = 0.0f;
                    }
            }
        }
        return;
    }
    if (g >= ng) return;

    const int expert = pb->moe_group_expert[g];
    const int cnt = pb->moe_group_count[g];
    const int last_slot = pb->moe_group_slots[g][cnt - 1];
    int slots[8];
    RTC_UNROLL
    for (int r = 0; r < 8; ++r)
        slots[r] = (r < cnt) ? pb->moe_group_slots[g][r] : last_slot;

    const int mat = expert + (proj ? E : 0);
    const int n_tiles = size_n / 16;
    const int n_segs = size_n / 128;
    const rtc_half* A_base = A_had + (proj ? (i64) S * size_k : 0);
    void* C_base = proj ? (void*) (((rtc_half*) C) + (i64) S * size_n) : C;
    int* seg_ctr = pb->seg_counters + (g * n_proj + proj) * n_segs;
    const u16* B = (const u16*) B_list[mat];
    const rtc_half* svh = (const rtc_half*) svh_list[mat];
    const rtc_half* d_bias = (c_fp32 && d_bias_list) ? (const rtc_half*) d_bias_list[expert] : nullptr;
    const int active_slots = pb->moe_active_slots;
    const u64 active_mask = pb->moe_active_mask;

    if (cnt == 1)
    {
        moe_dec_dot_grouped_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 1>(
            A_base, B, svh, d_bias, weights, C_base, out_dst, out_ld, slots, 1,
            size_k, size_n, n_tiles, tile_n, seg_ctr, pb->red_counters,
            active_slots, active_mask, top_k, num_tokens, warp_id, lane, tpb);
    }
    else if (cnt == 2)
    {
        moe_dec_dot_grouped_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 2>(
            A_base, B, svh, d_bias, weights, C_base, out_dst, out_ld, slots, 2,
            size_k, size_n, n_tiles, tile_n, seg_ctr, pb->red_counters,
            active_slots, active_mask, top_k, num_tokens, warp_id, lane, tpb);
    }
    else if (cnt <= 4)
    {
        moe_dec_dot_grouped_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 4>(
            A_base, B, svh, d_bias, weights, C_base, out_dst, out_ld, slots, cnt,
            size_k, size_n, n_tiles, tile_n, seg_ctr, pb->red_counters,
            active_slots, active_mask, top_k, num_tokens, warp_id, lane, tpb);
    }
    else
    {
        moe_dec_dot_grouped_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 8>(
            A_base, B, svh, d_bias, weights, C_base, out_dst, out_ld, slots, cnt,
            size_k, size_n, n_tiles, tile_n, seg_ctr, pb->red_counters,
            active_slots, active_mask, top_k, num_tokens, warp_id, lane, tpb);
    }
}

// =============================================================================
// KERNEL_KIND 10: exl3_gemv_mr_fused_single_rtc (EXL3_GEMV_MR_FUSE_IN)
// =============================================================================
#elif KERNEL_KIND == 10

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
#ifndef K_M
    #define K_M 1
#endif

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_gemv_mr_fused_single_rtc
(
    const rtc_half* __restrict__ A,        // 0: GP_gemm_A
    const u16* __restrict__ B,             // 1: GP_gemm_B_trellis
    void* __restrict__ C,                  // 2: GP_gemm_C
    const rtc_half* __restrict__ suh,      // 3: GP_gemm_B_suh
    rtc_half* __restrict__ A_had,          // 4: GP_gemm_A_had (patch host only)
    const rtc_half* __restrict__ svh,      // 5: GP_gemm_B_svh
    RtcExl3GemvMrParams* __restrict__ pb,
    const int size_k,
    const int size_n,
    const int size_m,
    const int core,
    const int tpb
)
{
    (void) A_had;
    using namespace exl3_gemv_mr_rtc_ns;
    constexpr int bits = K_BITS;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int cb = K_CB;
    constexpr int WARPS_PER_BLOCK = K_WARPS;
    constexpr int M = K_M;

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;

    extern __shared__ char shared_mem[];
    rtc_half* sh_a = (rtc_half*) (shared_mem + WARPS_PER_BLOCK * M * RTC_EXL3_GEMV_TILES_TMAX * 16 * sizeof(float));

    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    if ((chunk & 7) == 0)
    {
        const int kb0 = rtc_exl3_uni(warp_id) * chunk;
        const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;
        if (kb0 < kb1)
        {
            const int s0 = kb0 / 8;
            const int s1 = (kb1 + 7) / 8;
            for (int row = 0; row < size_m; ++row)
                for (int seg = s0; seg < s1; ++seg)
                {
                    const i64 off = (i64) row * size_k + seg * 128;
                    rtc_exl3_gemv_had_in_128(A + off, sh_a + off, suh + seg * 128, lane);
                }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }
    else
    {
        const int num_segs = size_k / 128;
        for (int row = 0; row < size_m; ++row)
            for (int seg = warp_id; seg < num_segs; seg += WARPS_PER_BLOCK)
            {
                const i64 off = (i64) row * size_k + seg * 128;
                rtc_exl3_gemv_had_in_128(A + off, sh_a + off, suh + seg * 128, lane);
            }
        __syncthreads();
    }

    mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M, true>(
        sh_a, size_k, B, size_k, n_tiles, tile_n,
        C, 0, size_n, size_m, svh,
        pb->seg_counters, warp_id, lane, core, tpb
    );
}

#endif  // KERNEL_KIND

#endif  // RTC_ROCM
