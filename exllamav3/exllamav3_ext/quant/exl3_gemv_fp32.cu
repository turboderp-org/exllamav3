#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include "exl3_gemv_fp32.cuh"
#include "exl3_devctx.cuh"
#include "bits_k.cuh"
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "../compat.cuh"
#include <cstdlib>
#include <set>
#include <algorithm>

static int _exl3_gemv_fp32_mode = -1;

bool exl3_gemv_fp32_enabled()
{
    if (_exl3_gemv_fp32_mode < 0)
    {
        const char* e = std::getenv("EXL3_FP32_GEMV");
        _exl3_gemv_fp32_mode = e ? atoi(e) : 1;
    }
    return _exl3_gemv_fp32_mode != 0;
}

namespace exl3_gemv_fp32_ns {

constexpr int THREADS = 128;                    // 4 warps x 32 cols = 128 cols per block
constexpr int D_PIPE = 4;                       // cp.async pipeline depth (k-rows)
constexpr int MAX_KC_PER_SLICE = 64;            // <= 32 KB sh_ah -> total smem <= 40 KB (fits in 48 KB default)
constexpr int COUNTERS_CAP = 8192;              // up to 1M total output columns
constexpr size_t WS_WORDS = WORKSPACE_SIZE / sizeof(int);
constexpr size_t PARTIALS_CAP = WS_WORDS - COUNTERS_CAP;
constexpr float R_SCALE = 0.088388347648f;      // 1/sqrt(128)

__device__ __forceinline__ void shuffle_had_f4x32(float& v0, float& v1, float& v2, float& v3, int lane)
{
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1)
    {
        float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        bool neg = (lane & mask) != 0;
        v0 = neg ? (o0 - v0) : (v0 + o0);
        v1 = neg ? (o1 - v1) : (v1 + o1);
        v2 = neg ? (o2 - v2) : (v2 + o2);
        v3 = neg ? (o3 - v3) : (v3 + o3);
    }
}

__device__ __forceinline__ void had128_reg(float& v0, float& v1, float& v2, float& v3, int lane)
{
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, lane);
    v0 = h0 * R_SCALE;
    v1 = h1 * R_SCALE;
    v2 = h2 * R_SCALE;
    v3 = h3 * R_SCALE;
}

template <int bits>
struct LaneExtConst
{
    int idx0, idx1, idx2, sh;
};

template <int bits>
__device__ __forceinline__ LaneExtConst<bits> make_lane_const(int lane)
{
    LaneExtConst<bits> c;
    if constexpr (bits == 7)
    {
        const int i0 = (56 * lane + 1783) >> 5;
        c.idx0 = i0 >= 56 ? i0 - 56 : i0;
        c.idx1 = c.idx0 == 55 ? 0 : c.idx0 + 1;
        c.idx2 = c.idx1 == 55 ? 0 : c.idx1 + 1;
        c.sh   = ((lane + 1) & 3) << 3;
    }
    else  // bits == 8
    {
        c.idx0 = (2 * lane + 63) & 63;
        c.idx1 = (2 * lane) & 63;
        c.idx2 = (2 * lane + 1) & 63;
        c.sh   = 0;
    }
    return c;
}

template <int bits>
__device__ __forceinline__ void ext8_fast
(
    const uint32_t* __restrict__ ptr,
    const LaneExtConst<bits>& lc,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
)
{
    const uint32_t u0 = ptr[lc.idx0];
    const uint32_t u1 = ptr[lc.idx1];
    const uint32_t u2 = ptr[lc.idx2];
    if constexpr (bits == 7)
    {
        const uint32_t lo  = __funnelshift_r(u2, u1, lc.sh);
        const uint32_t mid = __funnelshift_r(u1, u0, lc.sh);
        const uint32_t hi  = u0 >> lc.sh;
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 21);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 7);
        BFE16_IMM(w5, lo, 14);
        w4 = m0 & 0xffffu;
        BFE16_IMM(w3, m0, 7);
        BFE16_IMM(w2, m0, 14);
        BFE16_IMM(w1, mid, 10);
        FSHF_IMM(w0, mid, hi, 17);
        w0 &= 0xffffu;
    }
    else  // bits == 8
    {
        w7 = u2 & 0xffffu;
        BFE16_IMM(w6, u2, 8);
        BFE16_IMM(w5, u2, 16);
        FSHF_IMM(w4, u2, u1, 24);
        w4 &= 0xffffu;
        w3 = u1 & 0xffffu;
        BFE16_IMM(w2, u1, 8);
        BFE16_IMM(w1, u1, 16);
        FSHF_IMM(w0, u1, u0, 24);
        w0 &= 0xffffu;
    }
}

template <int bits>
__device__ __forceinline__ void mul1_tile_step
(
    const uint32_t* __restrict__ blk,
    const LaneExtConst<bits>& lc,
    float2 a01, float2 a89,
    float& acc0, float& acc1
)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    ext8_fast<bits>(blk, lc, w0, w1, w2, w3, w4, w5, w6, w7);
    w0 *= 0x83DCD12Du; w1 *= 0x83DCD12Du; w2 *= 0x83DCD12Du; w3 *= 0x83DCD12Du;
    w4 *= 0x83DCD12Du; w5 *= 0x83DCD12Du; w6 *= 0x83DCD12Du; w7 *= 0x83DCD12Du;
    acc0 = fmaf(a01.x, (float) __dp4a(w0, 0x01010101u, 0u), acc0);
    acc0 = fmaf(a01.y, (float) __dp4a(w1, 0x01010101u, 0u), acc0);
    acc0 = fmaf(a89.x, (float) __dp4a(w2, 0x01010101u, 0u), acc0);
    acc0 = fmaf(a89.y, (float) __dp4a(w3, 0x01010101u, 0u), acc0);
    acc1 = fmaf(a01.x, (float) __dp4a(w4, 0x01010101u, 0u), acc1);
    acc1 = fmaf(a01.y, (float) __dp4a(w5, 0x01010101u, 0u), acc1);
    acc1 = fmaf(a89.x, (float) __dp4a(w6, 0x01010101u, 0u), acc1);
    acc1 = fmaf(a89.y, (float) __dp4a(w7, 0x01010101u, 0u), acc1);
}

// Pipelined pair-of-tiles accumulation for one warp (32 output columns) over nrows k-rows.
// bp points to the start of this warp's 2-tile pair at row kb0.
template <int bits>
__device__ __forceinline__ void gemv_pair_accum
(
    const uint32_t* __restrict__ bp,
    size_t row_stride,
    const float* __restrict__ sh_ah,
    uint32_t* __restrict__ sb,
    int nrows,
    int lane,
    float& ia0, float& ia1, float& ib0, float& ib1
)
{
    constexpr int TWORDS = 8 * bits;
    constexpr int PAIRWORDS = 2 * TWORDS;
    constexpr int CHUNKS = PAIRWORDS / 4;   // 28 for K=7, 32 for K=8

    const LaneExtConst<bits> lc = make_lane_const<bits>(lane);
    const int c2 = 2 * (lane & 3);

    auto stage = [&] (int kb)
    {
        if (kb < nrows && lane < CHUNKS)
            cp_async(sb + (kb % D_PIPE) * PAIRWORDS + lane * 4, bp + (size_t) kb * row_stride + lane * 4);
        cp_async_fence();
    };
    #pragma unroll
    for (int r = 0; r < D_PIPE - 1; ++r) stage(r);

    ia0 = 0.0f; ia1 = 0.0f; ib0 = 0.0f; ib1 = 0.0f;
    for (int kb = 0; kb < nrows; ++kb)
    {
        cp_async_wait<D_PIPE - 2>();
        __syncwarp();
        stage(kb + D_PIPE - 1);

        const float* arow = sh_ah + (kb << 4);
        const float2 a01 = *(const float2*) (arow + c2);
        const float2 a89 = *(const float2*) (arow + c2 + 8);
        const uint32_t* blkA = sb + (kb % D_PIPE) * PAIRWORDS;
        mul1_tile_step<bits>(blkA, lc, a01, a89, ia0, ia1);
        mul1_tile_step<bits>(blkA + TWORDS, lc, a01, a89, ib0, ib1);
    }

    ia0 += __shfl_xor_sync(0xffffffffu, ia0, 1); ia0 += __shfl_xor_sync(0xffffffffu, ia0, 2);
    ia1 += __shfl_xor_sync(0xffffffffu, ia1, 1); ia1 += __shfl_xor_sync(0xffffffffu, ia1, 2);
    ib0 += __shfl_xor_sync(0xffffffffu, ib0, 1); ib0 += __shfl_xor_sync(0xffffffffu, ib0, 2);
    ib1 += __shfl_xor_sync(0xffffffffu, ib1, 1); ib1 += __shfl_xor_sync(0xffffffffu, ib1, 2);
}

// Block-local input rotation of nchunks 128-element chunks starting at chunk kc0 into sh_ah,
// returning the block-wide sum of rotated activations via sh_wsum[0..3].
// When H_valid > 0, elements >= H_valid are zero-padded.
__device__ __forceinline__ float stage_input_had
(
    const half* __restrict__ A,
    const half* __restrict__ suh,
    float* __restrict__ sh_ah,
    float* __restrict__ sh_wsum,
    int kc0,
    int nchunks,
    int H_valid,
    int warp,
    int lane
)
{
    float local_sum = 0.0f;
    for (int ch = warp; ch < nchunks; ch += 4)
    {
        const int base = (kc0 + ch) * 128 + (lane << 2);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (H_valid == 0 || base + 3 < H_valid)
        {
            const uint2 av = *(const uint2*) (A + base);
            const half2 a0 = *reinterpret_cast<const half2*>(&av.x);
            const half2 a1 = *reinterpret_cast<const half2*>(&av.y);
            v0 = __low2float(a0); v1 = __high2float(a0);
            v2 = __low2float(a1); v3 = __high2float(a1);
        }
        else
        {
            if (base + 0 < H_valid) v0 = __half2float(A[base + 0]);
            if (base + 1 < H_valid) v1 = __half2float(A[base + 1]);
            if (base + 2 < H_valid) v2 = __half2float(A[base + 2]);
        }
        const uint2 sv = *(const uint2*) (suh + base);
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        v0 *= __low2float(s0); v1 *= __high2float(s0);
        v2 *= __low2float(s1); v3 *= __high2float(s1);
        had128_reg(v0, v1, v2, v3, lane);
        local_sum += v0 + v1 + v2 + v3;
        *(float4*) (sh_ah + (ch << 7) + (lane << 2)) = make_float4(v0, v1, v2, v3);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, o);
    if (lane == 0) sh_wsum[warp] = local_sum;
    __syncthreads();
    return sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3];
}

template <bool c_fp32>
__device__ __forceinline__ void store_had128_out
(
    const float* __restrict__ sh_vals,
    const half* __restrict__ svh,
    void* __restrict__ C,
    int base,
    int lane
)
{
    float4 v = *(const float4*) (sh_vals + lane * 4);
    had128_reg(v.x, v.y, v.z, v.w, lane);
    const uint2 sv = *(const uint2*) (svh + base);
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
    const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
    v.x *= __low2float(s0); v.y *= __high2float(s0);
    v.z *= __low2float(s1); v.w *= __high2float(s1);
    if constexpr (c_fp32)
    {
        *(float4*) (((float*) C) + base) = v;
    }
    else
    {
        half2 h0 = __floats2half2_rn(v.x, v.y);
        half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&h0);
        u.y = *reinterpret_cast<uint32_t*>(&h1);
        *(uint2*) (((half*) C) + base) = u;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Single-matrix GEMV kernel (m == 1, mul1, K in {7, 8}).
// First 6 params match GP_gemm_* patching slots (0..5); A_had is an unused patch host.

template <int bits, bool c_fp32>
__global__ __launch_bounds__(THREADS)
void exl3_gemv_fp32_kernel
(
    const half* __restrict__ A,         // 0: GP_gemm_A
    const uint16_t* __restrict__ B,     // 1: GP_gemm_B_trellis
    void* __restrict__ C,               // 2: GP_gemm_C
    const half* __restrict__ suh,       // 3: GP_gemm_B_suh
    half* __restrict__ A_had,           // 4: GP_gemm_A_had (unused patch host)
    const half* __restrict__ svh,       // 5: GP_gemm_B_svh
    int* __restrict__ ws,
    int size_k,
    int size_n,
    int ksplit
)
{
    (void) A_had;
    constexpr int TWORDS = 8 * bits;
    constexpr int PAIRWORDS = 2 * TWORDS;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb128_total = size_n >> 7;
    const int kchunks_total = size_k >> 7;

    const int slice = blockIdx.x / nb128_total;
    const int nb128 = blockIdx.x % nb128_total;
    const int kc0 = (kchunks_total * slice) / ksplit;
    const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
    const int nchunks = kc1 - kc0;
    if (nchunks <= 0) return;

    const int kb0 = kc0 << 3;
    const int nrows = nchunks << 3;
    const int max_kc = (kchunks_total + ksplit - 1) / ksplit;

    extern __shared__ uint32_t smem[];
    float* sh_ah = (float*) smem;
    uint32_t* sh_b = smem + max_kc * 128;
    __shared__ float sh_wsum[4];
    __shared__ int sh_last;

    const float sum_a = stage_input_had(A, suh, sh_ah, sh_wsum, kc0, nchunks, 0, warp, lane);

    const int nbp = nb128 * 4 + warp;
    const size_t row_stride = (size_t) (size_n >> 4) * TWORDS;
    const uint32_t* bp = ((const uint32_t*) B) + (size_t) kb0 * row_stride + (size_t) nbp * PAIRWORDS;
    uint32_t* sb = sh_b + warp * (D_PIPE * PAIRWORDS);

    float ia0, ia1, ib0, ib1;
    gemv_pair_accum<bits>(bp, row_stride, sh_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

    const float k_inv  = __half2float(__ushort_as_half(0x1eee));
    const float k_bias = __half2float(__ushort_as_half(0xc931));
    const float aff    = (1024.0f * k_inv + k_bias) * sum_a;

    if (ksplit == 1)
    {
        __syncthreads();
        if ((lane & 3) == 0)
        {
            const int cA = warp * 32 + (lane >> 2);
            sh_ah[cA]      = k_inv * ia0 + aff;
            sh_ah[cA + 8]  = k_inv * ia1 + aff;
            sh_ah[cA + 16] = k_inv * ib0 + aff;
            sh_ah[cA + 24] = k_inv * ib1 + aff;
        }
        __syncthreads();
        if (warp == 0)
            store_had128_out<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
        return;
    }

    int* counters = ws;
    float* partials = (float*) (ws + COUNTERS_CAP);
    if ((lane & 3) == 0)
    {
        const int nA = (nbp * 2) * 16 + (lane >> 2);
        float* p = partials + (size_t) slice * size_n;
        p[nA]      = k_inv * ia0 + aff;
        p[nA + 8]  = k_inv * ia1 + aff;
        p[nA + 16] = k_inv * ib0 + aff;
        p[nA + 24] = k_inv * ib1 + aff;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) sh_last = (atomicAdd(&counters[nb128], 1) == ksplit - 1) ? 1 : 0;
    __syncthreads();
    if (sh_last)
    {
        float s = 0.0f;
        const int col = nb128 * 128 + tid;
        for (int sl = 0; sl < ksplit; ++sl)
            s += __ldcg(partials + (size_t) sl * size_n + col);
        sh_ah[tid] = s;
        __syncthreads();
        if (warp == 0)
        {
            store_had128_out<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
            if (lane == 0) counters[nb128] = 0;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Multi-matrix / sliced GEMV kernel (m == 1, bszm_in == 1, mul1, K in {7, 8}).
// First 4 params match GP_mgemm_* patching slots (0..3); C/indices/weights are patch hosts when unused.

template <int bits, bool c_fp32>
__global__ __launch_bounds__(THREADS)
void exl3_mgemm_fp32_kernel
(
    const half* __restrict__ A,               // 0: GP_mgemm_A
    void* __restrict__ C,                     // 1: GP_mgemm_C
    const int64_t* __restrict__ indices,      // 2: GP_mgemm_indices (unused patch host)
    const half* __restrict__ weights,         // 3: GP_mgemm_weights (unused patch host)
    const uintptr_t* __restrict__ B_list,
    const uintptr_t* __restrict__ suh_list,
    const uintptr_t* __restrict__ svh_list,
    const int* __restrict__ size_n_list,
    void** __restrict__ C_list,
    const int* __restrict__ n_stride_list,
    const int* __restrict__ had_src_list,
    int* __restrict__ ws,
    int size_k,
    int size_n,
    int bszm_out,
    int ksplit
)
{
    (void) indices;
    (void) weights;
    constexpr int TWORDS = 8 * bits;
    constexpr int PAIRWORDS = 2 * TWORDS;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunks_per_slice = size_n >> 7;
    const int total_nb128 = bszm_out * chunks_per_slice;
    const int kchunks_total = size_k >> 7;

    const int k_slice = blockIdx.x / total_nb128;
    const int g_nb128 = blockIdx.x % total_nb128;
    const int mat_idx = g_nb128 / chunks_per_slice;
    const int local_nb128 = g_nb128 - mat_idx * chunks_per_slice;

    const int slice_n = size_n_list ? size_n_list[mat_idx] : size_n;
    if (local_nb128 >= (slice_n >> 7)) return;

    const int kc0 = (kchunks_total * k_slice) / ksplit;
    const int kc1 = (kchunks_total * (k_slice + 1)) / ksplit;
    const int nchunks = kc1 - kc0;
    if (nchunks <= 0) return;

    const int kb0 = kc0 << 3;
    const int nrows = nchunks << 3;
    const int max_kc = (kchunks_total + ksplit - 1) / ksplit;

    const int src_idx = had_src_list ? had_src_list[mat_idx] : mat_idx;
    const int n_stride = n_stride_list ? n_stride_list[mat_idx] : slice_n;
    const uint16_t* B = (const uint16_t*) B_list[mat_idx];
    const half* suh = (const half*) suh_list[src_idx];
    const half* svh = (const half*) svh_list[mat_idx];
    void* C_out;
    if (C_list) C_out = C_list[mat_idx];
    else if constexpr (c_fp32) C_out = (void*) (((float*) C) + (size_t) mat_idx * size_n);
    else                       C_out = (void*) (((half*) C) + (size_t) mat_idx * size_n);

    extern __shared__ uint32_t smem[];
    float* sh_ah = (float*) smem;
    uint32_t* sh_b = smem + max_kc * 128;
    __shared__ float sh_wsum[4];
    __shared__ int sh_last;

    const float sum_a = stage_input_had(A, suh, sh_ah, sh_wsum, kc0, nchunks, 0, warp, lane);

    const int local_nbp = local_nb128 * 4 + warp;
    const size_t row_stride = (size_t) (n_stride >> 4) * TWORDS;
    const uint32_t* bp = ((const uint32_t*) B) + (size_t) kb0 * row_stride + (size_t) local_nbp * PAIRWORDS;
    uint32_t* sb = sh_b + warp * (D_PIPE * PAIRWORDS);

    float ia0, ia1, ib0, ib1;
    gemv_pair_accum<bits>(bp, row_stride, sh_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

    const float k_inv  = __half2float(__ushort_as_half(0x1eee));
    const float k_bias = __half2float(__ushort_as_half(0xc931));
    const float aff    = (1024.0f * k_inv + k_bias) * sum_a;

    if (ksplit == 1)
    {
        __syncthreads();
        if ((lane & 3) == 0)
        {
            const int cA = warp * 32 + (lane >> 2);
            sh_ah[cA]      = k_inv * ia0 + aff;
            sh_ah[cA + 8]  = k_inv * ia1 + aff;
            sh_ah[cA + 16] = k_inv * ib0 + aff;
            sh_ah[cA + 24] = k_inv * ib1 + aff;
        }
        __syncthreads();
        if (warp == 0)
            store_had128_out<c_fp32>(sh_ah, svh, C_out, local_nb128 * 128 + lane * 4, lane);
        return;
    }

    int* counters = ws;
    float* partials = (float*) (ws + COUNTERS_CAP);
    const size_t total_n = (size_t) total_nb128 * 128;
    if ((lane & 3) == 0)
    {
        const int g_col = g_nb128 * 128 + warp * 32 + (lane >> 2);
        float* p = partials + (size_t) k_slice * total_n;
        p[g_col]      = k_inv * ia0 + aff;
        p[g_col + 8]  = k_inv * ia1 + aff;
        p[g_col + 16] = k_inv * ib0 + aff;
        p[g_col + 24] = k_inv * ib1 + aff;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) sh_last = (atomicAdd(&counters[g_nb128], 1) == ksplit - 1) ? 1 : 0;
    __syncthreads();
    if (sh_last)
    {
        float s = 0.0f;
        const int g_col = g_nb128 * 128 + tid;
        for (int sl = 0; sl < ksplit; ++sl)
            s += __ldcg(partials + (size_t) sl * total_n + g_col);
        sh_ah[tid] = s;
        __syncthreads();
        if (warp == 0)
        {
            store_had128_out<c_fp32>(sh_ah, svh, C_out, local_nb128 * 128 + lane * 4, lane);
            if (lane == 0) counters[g_nb128] = 0;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Single-slot (slots == 1) fused MoE / shared-expert kernels (mul1, K_gu / K_d in {7, 8}).
// Matches exl3_moe_coop_kernel.cuh semantics (gated/ungated, all activations, optional biases,
// padded H/H_out, expert range & routing weight).

__device__ __forceinline__ float act_gate_fp32(int act, bool gated, float g, float u, float limit, float limit2)
{
    if (act == MOE_COOP_ACT_SILU_OAI)
    {
        if (limit != 0.0f)
        {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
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
    float x;
    if (!gated) x = fmaxf(0.0f, u);
    else if (act == MOE_COOP_ACT_SILU) x = g * __fdividef(1.0f, 1.0f + __expf(-g));
    else if (act == MOE_COOP_ACT_GELU)
    {
        const float c = 0.797884560803f;
        float t = c * (g + 0.044715f * g * g * g);
        x = 0.5f * g * (1.0f + tanh_opt(t));
    }
    else
    {
        float r = fmaxf(0.0f, g);
        x = r * r;
    }
    if (limit != 0.0f)
    {
        u = fminf(fmaxf(u, -limit), limit);
        x = fminf(x, limit);
    }
    return x * u;
}

__device__ __forceinline__ bool slot0_resolve(const MoeCoopParams& p, int& local, float& w)
{
    int64_t e = p.sel[0];
    w = __half2float(p.rw[0]);
    bool ok = w != 0.0f;
    if (p.min_expert >= 0)
    {
        ok = ok && e >= p.min_expert && e < p.max_expert;
        e -= p.min_expert;
    }
    local = ok ? (int) e : 0;
    return ok;
}

template <int bits>
__global__ __launch_bounds__(THREADS)
void exl3_moe_coop_fp32_a_kernel(const MoeCoopParams p, int* __restrict__ ws, int ksplit)
{
    int local;
    float rw;
    if (!slot0_resolve(p, local, rw)) return;

    constexpr int TWORDS = 8 * bits;
    constexpr int PAIRWORDS = 2 * TWORDS;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nproj = p.gated ? 2 : 1;
    const int nb128_total = p.I >> 7;
    const int kchunks_total = p.Hi >> 7;

    const int item = blockIdx.x;
    const int is_up = p.gated ? (item & 1) : 1;
    const int rem = p.gated ? (item >> 1) : item;
    const int slice = rem / nb128_total;
    const int nb128 = rem % nb128_total;

    const int kc0 = (kchunks_total * slice) / ksplit;
    const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
    const int nchunks = kc1 - kc0;
    if (nchunks <= 0) return;

    const int kb0 = kc0 << 3;
    const int nrows = nchunks << 3;
    const int max_kc = (kchunks_total + ksplit - 1) / ksplit;

    const uint16_t* B = (const uint16_t*) (is_up ? p.u_trellis : p.g_trellis)[local];
    const half* suh = (const half*) (is_up ? p.u_suh : p.g_suh)[local];

    extern __shared__ uint32_t smem[];
    float* sh_ah = (float*) smem;
    uint32_t* sh_b = smem + max_kc * 128;
    __shared__ float sh_wsum[4];
    __shared__ int sh_last;

    const float sum_a = stage_input_had(p.x, suh, sh_ah, sh_wsum, kc0, nchunks, p.H, warp, lane);

    const int nbp = nb128 * 4 + warp;
    const size_t row_stride = (size_t) (p.I >> 4) * TWORDS;
    const uint32_t* bp = ((const uint32_t*) B) + (size_t) kb0 * row_stride + (size_t) nbp * PAIRWORDS;
    uint32_t* sb = sh_b + warp * (D_PIPE * PAIRWORDS);

    float ia0, ia1, ib0, ib1;
    gemv_pair_accum<bits>(bp, row_stride, sh_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

    const float k_inv  = __half2float(__ushort_as_half(0x1eee));
    const float k_bias = __half2float(__ushort_as_half(0xc931));
    const float aff    = (1024.0f * k_inv + k_bias) * sum_a;

    int* counters = ws;
    float* partials = (float*) (ws + COUNTERS_CAP);
    if ((lane & 3) == 0)
    {
        const int nA = (nbp * 2) * 16 + (lane >> 2);
        const int slot_off = (p.gated ? (is_up * ksplit) : 0) + slice;
        float* dst = partials + (size_t) slot_off * p.I;
        dst[nA]      = k_inv * ia0 + aff;
        dst[nA + 8]  = k_inv * ia1 + aff;
        dst[nA + 16] = k_inv * ib0 + aff;
        dst[nA + 24] = k_inv * ib1 + aff;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) sh_last = (atomicAdd(&counters[nb128], 1) == nproj * ksplit - 1) ? 1 : 0;
    __syncthreads();
    if (sh_last)
    {
        const int col = nb128 * 128 + tid;
        float sg = 0.0f, su = 0.0f;
        if (p.gated)
        {
            for (int sl = 0; sl < ksplit; ++sl)
            {
                sg += __ldcg(partials + (size_t) sl * p.I + col);
                su += __ldcg(partials + (size_t) (ksplit + sl) * p.I + col);
            }
        }
        else
        {
            for (int sl = 0; sl < ksplit; ++sl)
                su += __ldcg(partials + (size_t) sl * p.I + col);
        }
        float* sh_g = sh_ah;
        float* sh_u = (float*) sh_b;    // sh_b is always >= 128 floats
        sh_g[tid] = sg;
        sh_u[tid] = su;
        __syncthreads();
        if (warp == 0)
        {
            const int base = nb128 * 128 + lane * 4;
            float4 u = *(const float4*) (sh_u + lane * 4);
            had128_reg(u.x, u.y, u.z, u.w, lane);
            {
                const uint2 svu = *(const uint2*) (((const half*) p.u_svh[local]) + base);
                const half2 su0 = *reinterpret_cast<const half2*>(&svu.x);
                const half2 su1 = *reinterpret_cast<const half2*>(&svu.y);
                u.x *= __low2float(su0); u.y *= __high2float(su0);
                u.z *= __low2float(su1); u.w *= __high2float(su1);
                if (p.u_bias)
                {
                    const uint2 bu = *(const uint2*) (((const half*) p.u_bias[local]) + base);
                    const half2 bu0 = *reinterpret_cast<const half2*>(&bu.x);
                    const half2 bu1 = *reinterpret_cast<const half2*>(&bu.y);
                    u.x += __low2float(bu0); u.y += __high2float(bu0);
                    u.z += __low2float(bu1); u.w += __high2float(bu1);
                }
            }
            float4 g = u;
            if (p.gated)
            {
                g = *(const float4*) (sh_g + lane * 4);
                had128_reg(g.x, g.y, g.z, g.w, lane);
                const uint2 svg = *(const uint2*) (((const half*) p.g_svh[local]) + base);
                const half2 sg0 = *reinterpret_cast<const half2*>(&svg.x);
                const half2 sg1 = *reinterpret_cast<const half2*>(&svg.y);
                g.x *= __low2float(sg0); g.y *= __high2float(sg0);
                g.z *= __low2float(sg1); g.w *= __high2float(sg1);
                if (p.g_bias)
                {
                    const uint2 bg = *(const uint2*) (((const half*) p.g_bias[local]) + base);
                    const half2 bg0 = *reinterpret_cast<const half2*>(&bg.x);
                    const half2 bg1 = *reinterpret_cast<const half2*>(&bg.y);
                    g.x += __low2float(bg0); g.y += __high2float(bg0);
                    g.z += __low2float(bg1); g.w += __high2float(bg1);
                }
            }
            float a0 = act_gate_fp32(p.act, p.gated, g.x, u.x, p.act_limit, p.act_limit2);
            float a1 = act_gate_fp32(p.act, p.gated, g.y, u.y, p.act_limit, p.act_limit2);
            float a2 = act_gate_fp32(p.act, p.gated, g.z, u.z, p.act_limit, p.act_limit2);
            float a3 = act_gate_fp32(p.act, p.gated, g.w, u.w, p.act_limit, p.act_limit2);
            const uint2 dsv = *(const uint2*) (((const half*) p.d_suh[local]) + base);
            const half2 ds0 = *reinterpret_cast<const half2*>(&dsv.x);
            const half2 ds1 = *reinterpret_cast<const half2*>(&dsv.y);
            a0 *= __low2float(ds0); a1 *= __high2float(ds0);
            a2 *= __low2float(ds1); a3 *= __high2float(ds1);
            had128_reg(a0, a1, a2, a3, lane);
            half2 h0 = __floats2half2_rn(a0, a1);
            half2 h1 = __floats2half2_rn(a2, a3);
            uint2 outu;
            outu.x = *reinterpret_cast<uint32_t*>(&h0);
            outu.y = *reinterpret_cast<uint32_t*>(&h1);
            *(uint2*) (p.act_out + base) = outu;
            if (lane == 0) counters[nb128] = 0;
        }
    }
}

template <int bits>
__global__ __launch_bounds__(THREADS)
void exl3_moe_coop_fp32_b_kernel(const MoeCoopParams p, int* __restrict__ ws, int ksplit)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb128_total = p.Ho >> 7;

    const int slice = blockIdx.x / nb128_total;
    const int nb128 = blockIdx.x % nb128_total;

    int local;
    float rw;
    if (!slot0_resolve(p, local, rw))
    {
        if (slice == 0)
        {
            const int col = nb128 * 128 + tid;
            if (col < p.H_out) p.out[col] = 0.0f;
        }
        return;
    }

    constexpr int TWORDS = 8 * bits;
    constexpr int PAIRWORDS = 2 * TWORDS;
    const int rows_total = p.I >> 4;
    const int kb0 = (rows_total * slice) / ksplit;
    const int kb1 = (rows_total * (slice + 1)) / ksplit;
    const int nrows = kb1 - kb0;
    if (nrows <= 0) return;

    const int sh_ah_words = max(128, ((rows_total + ksplit - 1) / ksplit) * 16);
    extern __shared__ uint32_t smem[];
    float* sh_ah = (float*) smem;
    uint32_t* sh_b = smem + sh_ah_words;
    __shared__ float sh_wsum[4];
    __shared__ int sh_last;

    // act_out is already Hadamard-rotated by Stage A; load into sh_ah and sum
    const int nel = nrows << 4;
    float local_sum = 0.0f;
    for (int i = tid; i < nel; i += THREADS)
    {
        float v = __half2float(p.act_out[(kb0 << 4) + i]);
        sh_ah[i] = v;
        local_sum += v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, o);
    if (lane == 0) sh_wsum[warp] = local_sum;
    __syncthreads();
    const float sum_a = sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3];

    const uint16_t* B_d = (const uint16_t*) p.d_trellis[local];
    const int nbp = nb128 * 4 + warp;
    const size_t row_stride = (size_t) (p.Ho >> 4) * TWORDS;
    const uint32_t* bp = ((const uint32_t*) B_d) + (size_t) kb0 * row_stride + (size_t) nbp * PAIRWORDS;
    uint32_t* sb = sh_b + warp * (D_PIPE * PAIRWORDS);

    float ia0, ia1, ib0, ib1;
    gemv_pair_accum<bits>(bp, row_stride, sh_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

    const float k_inv  = __half2float(__ushort_as_half(0x1eee));
    const float k_bias = __half2float(__ushort_as_half(0xc931));
    const float aff    = (1024.0f * k_inv + k_bias) * sum_a;

    auto finish_chunk = [&] ()
    {
        if (warp == 0)
        {
            const int base = nb128 * 128 + lane * 4;
            float4 v = *(const float4*) (sh_ah + lane * 4);
            had128_reg(v.x, v.y, v.z, v.w, lane);
            const uint2 sv = *(const uint2*) (((const half*) p.d_svh[local]) + base);
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
            v.x *= __low2float(s0); v.y *= __high2float(s0);
            v.z *= __low2float(s1); v.w *= __high2float(s1);
            if (p.d_bias)
            {
                const uint2 bd = *(const uint2*) (((const half*) p.d_bias[local]) + base);
                const half2 b0 = *reinterpret_cast<const half2*>(&bd.x);
                const half2 b1 = *reinterpret_cast<const half2*>(&bd.y);
                v.x += __low2float(b0); v.y += __high2float(b0);
                v.z += __low2float(b1); v.w += __high2float(b1);
            }
            v.x *= rw; v.y *= rw; v.z *= rw; v.w *= rw;
            if (base + 3 < p.H_out)
                *(float4*) (p.out + base) = v;
            else
            {
                if (base + 0 < p.H_out) p.out[base + 0] = v.x;
                if (base + 1 < p.H_out) p.out[base + 1] = v.y;
                if (base + 2 < p.H_out) p.out[base + 2] = v.z;
            }
        }
    };

    if (ksplit == 1)
    {
        __syncthreads();
        if ((lane & 3) == 0)
        {
            const int cA = warp * 32 + (lane >> 2);
            sh_ah[cA]      = k_inv * ia0 + aff;
            sh_ah[cA + 8]  = k_inv * ia1 + aff;
            sh_ah[cA + 16] = k_inv * ib0 + aff;
            sh_ah[cA + 24] = k_inv * ib1 + aff;
        }
        __syncthreads();
        finish_chunk();
        return;
    }

    int* counters = ws;
    float* partials = (float*) (ws + COUNTERS_CAP);
    if ((lane & 3) == 0)
    {
        const int nA = (nbp * 2) * 16 + (lane >> 2);
        float* dst = partials + (size_t) slice * p.Ho;
        dst[nA]      = k_inv * ia0 + aff;
        dst[nA + 8]  = k_inv * ia1 + aff;
        dst[nA + 16] = k_inv * ib0 + aff;
        dst[nA + 24] = k_inv * ib1 + aff;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) sh_last = (atomicAdd(&counters[nb128], 1) == ksplit - 1) ? 1 : 0;
    __syncthreads();
    if (sh_last)
    {
        float s = 0.0f;
        const int col = nb128 * 128 + tid;
        for (int sl = 0; sl < ksplit; ++sl)
            s += __ldcg(partials + (size_t) sl * p.Ho + col);
        sh_ah[tid] = s;
        __syncthreads();
        finish_chunk();
        if (tid == 0) counters[nb128] = 0;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Per-device fixed-size workspace and carveout cache

static int* fp32_ws[MAX_DEVICES] = {};
static std::set<void*> fp32_attr_set[MAX_DEVICES];

static int* get_ws(int device)
{
    if (!fp32_ws[device])
    {
        cuda_check(cudaMalloc(&fp32_ws[device], WS_WORDS * sizeof(int)));
        cuda_check(cudaMemset(fp32_ws[device], 0, WS_WORDS * sizeof(int)));
    }
    return fp32_ws[device];
}

static void set_carveout(int device, void* fn)
{
    if (fp32_attr_set[device].find(fn) == fp32_attr_set[device].end())
    {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        fp32_attr_set[device].insert(fn);
        cuda_check(cudaPeekAtLastError());
    }
}

// Pick balanced ksplit: aim for target_blocks across nb128 chunks while keeping per-slice
// chunk counts balanced (avoiding 1-vs-2 chunk imbalance) and respecting smem & workspace bounds.
static int pick_ksplit_chunks(int kchunks, int nb128, int target_blocks, size_t max_ks_ws)
{
    const int min_ks = CEIL_DIVIDE(kchunks, MAX_KC_PER_SLICE);
    int max_ks = std::min(kchunks, (int) std::min(max_ks_ws, (size_t) 32));
    if (max_ks < min_ks) return 0;

    if (nb128 >= target_blocks && min_ks == 1) return 1;

    int ks_want = CEIL_DIVIDE(target_blocks, std::max(nb128, 1));
    ks_want = std::max(min_ks, std::min(ks_want, max_ks));
    // Collapse ks_want to the smallest split achieving the same max chunks per slice
    int max_kc = CEIL_DIVIDE(kchunks, ks_want);
    int ks = CEIL_DIVIDE(kchunks, max_kc);
    return std::max(min_ks, std::min(ks, max_ks));
}

}  // namespace exl3_gemv_fp32_ns

bool exl3_gemv_fp32_try_launch
(
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    using namespace exl3_gemv_fp32_ns;
    if (size_m != 1 || cb != 2 || half_k || (K != 7 && K != 8)) return false;
    if (!suh_ptr || !svh_ptr) return false;
    if ((size_k % 128) != 0 || (size_n % 128) != 0) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const int nb128 = size_n >> 7;
    const int kchunks = size_k >> 7;
    if (nb128 <= 0 || kchunks <= 0 || nb128 > COUNTERS_CAP) return false;

    const int num_sms = DevCtx::instance().get_num_sms(device);
    const size_t max_ks_ws = PARTIALS_CAP / (size_t) size_n;
    const int ksplit = pick_ksplit_chunks(kchunks, nb128, 3 * num_sms, max_ks_ws);
    if (ksplit <= 0) return false;

    const int max_kc = CEIL_DIVIDE(kchunks, ksplit);
    const size_t sh_b_bytes = (size_t) 4 * D_PIPE * (2 * 8 * K) * sizeof(uint32_t);
    const size_t smem = (size_t) max_kc * 128 * sizeof(float) + sh_b_bytes;

    void* fn = nullptr;
    if (K == 7) fn = c_fp32 ? (void*) exl3_gemv_fp32_kernel<7, true> : (void*) exl3_gemv_fp32_kernel<7, false>;
    else        fn = c_fp32 ? (void*) exl3_gemv_fp32_kernel<8, true> : (void*) exl3_gemv_fp32_kernel<8, false>;
    set_carveout(device, fn);

    int* ws = get_ws(device);
    int grid = nb128 * ksplit;
    void* args[] =
    {
        (void*) &A_ptr,
        (void*) &B_ptr,
        (void*) &C_ptr,
        (void*) &suh_ptr,
        (void*) &A_had_ptr,
        (void*) &svh_ptr,
        (void*) &ws,
        (void*) &size_k,
        (void*) &size_n,
        (void*) &ksplit
    };
    cuda_check(cudaLaunchKernel(fn, dim3(grid), dim3(THREADS), args, smem, stream));

    if (graph)
    {
        graph->record_param(fn, GP_gemm_A, 0);
        graph->record_param(fn, GP_gemm_B_trellis, 1);
        graph->record_param(fn, GP_gemm_C, 2);
        graph->record_param(fn, GP_gemm_B_suh, 3);
        graph->record_param(fn, GP_gemm_A_had, 4);
        graph->record_param(fn, GP_gemm_B_svh, 5);
        graph->record_param(fn, GP_end, 0);
    }
    return true;
}

bool exl3_mgemm_fp32_try_launch
(
    const half* A_ptr,
    const uintptr_t* B_ptr_ptr,
    void* C_ptr,
    const uintptr_t* suh_ptr_ptr,
    const uintptr_t* svh_ptr_ptr,
    const int64_t* indices_ptr,
    const half* weights_ptr,
    const int* size_n_list_ptr,
    void** c_list_ptr,
    const int* n_stride_list_ptr,
    const int* had_src_list_ptr,
    int size_m,
    int size_k,
    int size_n,
    int bszm_in,
    int bszm_out,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    using namespace exl3_gemv_fp32_ns;
    if (size_m != 1 || bszm_in != 1 || bszm_out <= 0) return false;
    if (indices_ptr || weights_ptr) return false;
    if (cb != 2 || half_k || (K != 7 && K != 8)) return false;
    if ((size_k % 128) != 0 || (size_n % 128) != 0) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const int chunks_per_slice = size_n >> 7;
    const int total_nb128 = bszm_out * chunks_per_slice;
    const int kchunks = size_k >> 7;
    if (total_nb128 <= 0 || kchunks <= 0 || total_nb128 > COUNTERS_CAP) return false;

    const int num_sms = DevCtx::instance().get_num_sms(device);
    const size_t total_n = (size_t) total_nb128 * 128;
    const size_t max_ks_ws = PARTIALS_CAP / total_n;
    const int ksplit = pick_ksplit_chunks(kchunks, total_nb128, 3 * num_sms, max_ks_ws);
    if (ksplit <= 0) return false;

    const int max_kc = CEIL_DIVIDE(kchunks, ksplit);
    const size_t sh_b_bytes = (size_t) 4 * D_PIPE * (2 * 8 * K) * sizeof(uint32_t);
    const size_t smem = (size_t) max_kc * 128 * sizeof(float) + sh_b_bytes;

    void* fn = nullptr;
    if (K == 7) fn = c_fp32 ? (void*) exl3_mgemm_fp32_kernel<7, true> : (void*) exl3_mgemm_fp32_kernel<7, false>;
    else        fn = c_fp32 ? (void*) exl3_mgemm_fp32_kernel<8, true> : (void*) exl3_mgemm_fp32_kernel<8, false>;
    set_carveout(device, fn);

    int* ws = get_ws(device);
    int grid = total_nb128 * ksplit;
    void* args[] =
    {
        (void*) &A_ptr,
        (void*) &C_ptr,
        (void*) &indices_ptr,
        (void*) &weights_ptr,
        (void*) &B_ptr_ptr,
        (void*) &suh_ptr_ptr,
        (void*) &svh_ptr_ptr,
        (void*) &size_n_list_ptr,
        (void*) &c_list_ptr,
        (void*) &n_stride_list_ptr,
        (void*) &had_src_list_ptr,
        (void*) &ws,
        (void*) &size_k,
        (void*) &size_n,
        (void*) &bszm_out,
        (void*) &ksplit
    };
    cuda_check(cudaLaunchKernel(fn, dim3(grid), dim3(THREADS), args, smem, stream));

    if (graph)
    {
        graph->record_param(fn, GP_mgemm_A, 0);
        graph->record_param(fn, GP_mgemm_C, 1);
        graph->record_param(fn, GP_mgemm_indices, 2);
        graph->record_param(fn, GP_mgemm_weights, 3);
        graph->record_param(fn, GP_end, 0);
    }
    return true;
}

bool exl3_moe_coop_fp32_try_launch
(
    const MoeCoopParams& p,
    float K_gu,
    float K_d,
    int cb,
    int device,
    cudaStream_t stream
)
{
    using namespace exl3_gemv_fp32_ns;
    if (p.bsz != 1 || p.topk != 1 || cb != 2 || p.sh_out || p.dbg) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const BitsK bk_gu = bits_from_K(K_gu);
    const BitsK bk_d  = bits_from_K(K_d);
    if (bk_gu.half || bk_d.half) return false;
    if ((bk_gu.bits != 7 && bk_gu.bits != 8) || (bk_d.bits != 7 && bk_d.bits != 8)) return false;

    const int nproj = p.gated ? 2 : 1;
    const int nb128_i = p.I >> 7;
    const int nb128_ho = p.Ho >> 7;
    const int kchunks_hi = p.Hi >> 7;
    const int rows_i = p.I >> 4;
    if (nb128_i <= 0 || nb128_ho <= 0 || kchunks_hi <= 0 || rows_i <= 0) return false;
    if (nb128_i > COUNTERS_CAP || nb128_ho > COUNTERS_CAP) return false;

    const int num_sms = DevCtx::instance().get_num_sms(device);

    // Stage A ksplit: target ~1.2..2x num_sms blocks (e.g. 200 blocks for I=640, Hi=2560 on 188 SMs)
    const size_t max_ksa_ws = PARTIALS_CAP / (size_t) (nproj * p.I);
    const int ks_a = pick_ksplit_chunks(kchunks_hi, nb128_i * nproj, 2 * num_sms, max_ksa_ws);
    if (ks_a <= 0) return false;

    // Stage B ksplit: act_out is pre-rotated so split at k-row granularity (16 elements/row)
    const int min_ksb = CEIL_DIVIDE(rows_i, MAX_KC_PER_SLICE * 8);
    const size_t max_ksb_ws = PARTIALS_CAP / (size_t) p.Ho;
    const int max_ksb = std::min(rows_i, (int) std::min(max_ksb_ws, (size_t) 16));
    if (max_ksb < min_ksb) return false;
    int ks_b;
    if (nb128_ho >= num_sms && min_ksb == 1)
    {
        ks_b = 1;
    }
    else
    {
        int want = CEIL_DIVIDE(num_sms, nb128_ho);
        want = std::max(min_ksb, std::min(want, max_ksb));
        int max_rows = CEIL_DIVIDE(rows_i, want);
        ks_b = CEIL_DIVIDE(rows_i, max_rows);
        ks_b = std::max(min_ksb, std::min(ks_b, max_ksb));
    }

    const int max_kc_a = CEIL_DIVIDE(kchunks_hi, ks_a);
    const size_t smem_a = (size_t) max_kc_a * 128 * sizeof(float)
                        + (size_t) 4 * D_PIPE * (2 * 8 * bk_gu.bits) * sizeof(uint32_t);
    const int sh_ah_b = std::max(128, CEIL_DIVIDE(rows_i, ks_b) * 16);
    const size_t smem_b = (size_t) sh_ah_b * sizeof(float)
                        + (size_t) 4 * D_PIPE * (2 * 8 * bk_d.bits) * sizeof(uint32_t);

    void* fn_a = (bk_gu.bits == 7) ? (void*) exl3_moe_coop_fp32_a_kernel<7> : (void*) exl3_moe_coop_fp32_a_kernel<8>;
    void* fn_b = (bk_d.bits  == 7) ? (void*) exl3_moe_coop_fp32_b_kernel<7> : (void*) exl3_moe_coop_fp32_b_kernel<8>;
    set_carveout(device, fn_a);
    set_carveout(device, fn_b);

    int* ws = get_ws(device);
    MoeCoopParams p_arg = p;
    int ks_a_arg = ks_a;
    int ks_b_arg = ks_b;
    void* args_a[] = { (void*) &p_arg, (void*) &ws, (void*) &ks_a_arg };
    void* args_b[] = { (void*) &p_arg, (void*) &ws, (void*) &ks_b_arg };

    cuda_check(cudaLaunchKernel(fn_a, dim3(nb128_i * nproj * ks_a), dim3(THREADS), args_a, smem_a, stream));
    cuda_check(cudaLaunchKernel(fn_b, dim3(nb128_ho * ks_b), dim3(THREADS), args_b, smem_b, stream));
    cuda_check(cudaPeekAtLastError());
    return true;
}

#endif  // !USE_ROCM
