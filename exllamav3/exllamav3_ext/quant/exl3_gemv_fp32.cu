#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "exl3_gemv_fp32.cuh"
#include "coop_autotune.cuh"
#include "exl3_devctx.cuh"
#include "bits_k.cuh"
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "../compat.cuh"
#include <cstdlib>
#include <set>
#include <map>
#include <algorithm>

static int _exl3_gemv_fp32_mode = -1;

static int exl3_gemv_fp32_mode()
{
    if (_exl3_gemv_fp32_mode < 0)
    {
        const char* e = std::getenv("EXL3_FP32_GEMV");
        _exl3_gemv_fp32_mode = e ? atoi(e) : 1;
    }
    return _exl3_gemv_fp32_mode;
}

bool exl3_gemv_fp32_enabled()
{
    return exl3_gemv_fp32_mode() != 0;
}

bool exl3_gemv_fp32_is_forced()
{
    return exl3_gemv_fp32_mode() >= 2;
}

// Whether an m == 1 call tries the FP32-exact GEMV ahead of exl3_gemv_int8. Mode 2 always does.
// The default mode orders the two per architecture, K and shape: the int8 kernels do less work
// per weight and stay ahead where the launch is compute-bound (low K on large matrices), while
// FP32-exact leads on small matrices and from the K at which the weight stream is memory-bound.
// Architectures this was not measured on keep the int8 path first.
bool exl3_gemv_fp32_first(int device, int K, int size_k, int size_n)
{
    const int mode = exl3_gemv_fp32_mode();
    if (mode != 1) return mode >= 2;
    const int cc = DevCtx::instance().get_cc(device);
    const int64_t elems = (int64_t) size_k * size_n;
    const int64_t small = (int64_t) 13 << 20;
    const int64_t medium = (int64_t) 38 << 20;
    if (cc == CC_AMPERE) return K >= 4 || elems <= small;
    if (cc == CC_ADA) return K >= 2 || elems <= medium;
    if (cc == CC_BLACKWELL) return K >= 3 || (K == 2 ? size_n <= 8192 : elems <= medium);
    return false;
}

namespace exl3_gemv_fp32_ns {

constexpr int THREADS = 128;                    // 4 warps = 128 cols per block
constexpr int D_PIPE = 4;                       // cp.async pipeline depth (k-rows, K >= 5)
constexpr int MAX_KC_PER_SLICE = 64;            // hard cap: <= 32 KB sh_ah -> total smem <= 40 KB
constexpr int PREF_KC_PER_SLICE = 16;           // preferred cap: <= 8 KB sh_ah -> total smem <= 16 KB (>= 6 blk/SM)
constexpr int COUNTERS_CAP = 8192;              // up to 1M total output columns
constexpr size_t WS_WORDS = WORKSPACE_SIZE / sizeof(int);
constexpr size_t PARTIALS_CAP = WS_WORDS - COUNTERS_CAP;
constexpr float R_SCALE = 0.088388347648f;      // 1/sqrt(128)

// Exact mul1 (cb == 2) constants matching codebook.cuh:
//   w = k_inv * (1024 + byte_sum) + k_bias
//     = K_INV * (byte_sum - 510) + K_RESID
// IEEE-754 FP32 bit-hack: 0x4B000000u = 2^23 = 8388608.0f (ULP = 1.0f).
// dp4a.u32.u32(w * MUL1_M, 0x01010101u, 0x4B000000u) produces exact float(8388608 + byte_sum)
// with ZERO I2F; subtracting 8389118.0f on the 32-wide FP32 pipe gives exact float(byte_sum - 510).
constexpr uint32_t MUL1_M  = 0x83DCD12Du;
constexpr uint32_t MAGIC_U = 0x4B000000u;
constexpr float    MAGIC_F = 8389118.0f;
constexpr float    K_INV   = 0.00676727294921875f;  // __ushort_as_half(0x1eee)
constexpr float    K_RESID = -0.0018157958984375f;  // __ushort_as_half(0xc931) + 1534.0f * K_INV

__device__ __forceinline__ uint32_t dp4a_uu(uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float mul1_w_fp32(uint32_t w)
{
    uint32_t fb = dp4a_uu(w * MUL1_M, 0x01010101u, MAGIC_U);
    return __uint_as_float(fb) - MAGIC_F;
}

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

// ---------------------------------------------------------------------------------------------------------
// K in {5, 6, 7, 8}: 3-word modulo-free extraction from cp.async SMEM-staged tile pairs

template <int bits>
struct LaneExtConst
{
    int idx0, idx1, idx2, sh;
};

template <int bits>
__device__ __forceinline__ LaneExtConst<bits> make_lane_const(int lane)
{
    LaneExtConst<bits> c;
    if constexpr (bits == 5)
    {
        // b_end = 40*lane + 1320; raw_i2 = (b_end - 1) >> 5 in [41..79] -> wraps once by -40 into [1..39]
        const int i2 = ((40 * lane + 1319) >> 5) - 40;
        c.idx2 = i2;
        c.idx1 = i2 - 1;
        c.idx0 = c.idx1 ? c.idx1 - 1 : 39;
        c.sh   = (24 - (lane << 3)) & 31;
    }
    else if constexpr (bits == 6)
    {
        // b_end = 48*lane + 1584; raw_i2 = (b_end - 1) >> 5 in [49..95] -> wraps once by -48 into [1..47]
        const int i2 = ((48 * lane + 1583) >> 5) - 48;
        c.idx2 = i2;
        c.idx1 = i2 - 1;
        c.idx0 = c.idx1 ? c.idx1 - 1 : 47;
        c.sh   = (lane & 1) ? 0 : 16;
    }
    else if constexpr (bits == 7)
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
    if constexpr (bits == 5)
    {
        const uint32_t lo  = __funnelshift_r(u2, u1, lc.sh);
        const uint32_t mid = __funnelshift_r(u1, u0, lc.sh);
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 20);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 5);
        BFE16_IMM(w5, lo, 10);
        BFE16_IMM(w4, lo, 15);
        w3 = m0 & 0xffffu;
        BFE16_IMM(w2, m0, 5);
        BFE16_IMM(w1, m0, 10);
        BFE16_IMM(w0, m0, 15);
    }
    else if constexpr (bits == 6)
    {
        const uint32_t lo  = __funnelshift_r(u2, u1, lc.sh);
        const uint32_t mid = __funnelshift_r(u1, u0, lc.sh);
        uint32_t m0;
        FSHF_IMM(m0, lo, mid, 18);
        w7 = lo & 0xffffu;
        BFE16_IMM(w6, lo, 6);
        BFE16_IMM(w5, lo, 12);
        w4 = m0 & 0xffffu;
        BFE16_IMM(w3, m0, 6);
        BFE16_IMM(w2, m0, 12);
        BFE16_IMM(w1, mid, 4);
        BFE16_IMM(w0, mid, 10);
    }
    else if constexpr (bits == 7)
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
    acc0 = fmaf(a01.x, mul1_w_fp32(w0), acc0);
    acc0 = fmaf(a01.y, mul1_w_fp32(w1), acc0);
    acc0 = fmaf(a89.x, mul1_w_fp32(w2), acc0);
    acc0 = fmaf(a89.y, mul1_w_fp32(w3), acc0);
    acc1 = fmaf(a01.x, mul1_w_fp32(w4), acc1);
    acc1 = fmaf(a01.y, mul1_w_fp32(w5), acc1);
    acc1 = fmaf(a89.x, mul1_w_fp32(w6), acc1);
    acc1 = fmaf(a89.y, mul1_w_fp32(w7), acc1);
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
    constexpr int CHUNKS = PAIRWORDS / 4;   // 20/24/28/32 for K=5/6/7/8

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

// Multi-row (M in {2, 3, 4}) variant of mul1_tile_step / gemv_pair_accum for K in {5, 6, 7, 8}:
// decodes each 8-weight tile ONCE and accumulates M rows in fp32 registers.
template <int bits, int M>
__device__ __forceinline__ void mul1_tile_step_m
(
    const uint32_t* __restrict__ blk,
    const LaneExtConst<bits>& lc,
    const float2 (&a01)[M],
    const float2 (&a89)[M],
    float (&acc0)[M],
    float (&acc1)[M]
)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    ext8_fast<bits>(blk, lc, w0, w1, w2, w3, w4, w5, w6, w7);
    const float f0 = mul1_w_fp32(w0);
    const float f1 = mul1_w_fp32(w1);
    const float f2 = mul1_w_fp32(w2);
    const float f3 = mul1_w_fp32(w3);
    const float f4 = mul1_w_fp32(w4);
    const float f5 = mul1_w_fp32(w5);
    const float f6 = mul1_w_fp32(w6);
    const float f7 = mul1_w_fp32(w7);
    #pragma unroll
    for (int m = 0; m < M; ++m)
    {
        acc0[m] = fmaf(a01[m].x, f0, acc0[m]);
        acc0[m] = fmaf(a01[m].y, f1, acc0[m]);
        acc0[m] = fmaf(a89[m].x, f2, acc0[m]);
        acc0[m] = fmaf(a89[m].y, f3, acc0[m]);
        acc1[m] = fmaf(a01[m].x, f4, acc1[m]);
        acc1[m] = fmaf(a01[m].y, f5, acc1[m]);
        acc1[m] = fmaf(a89[m].x, f6, acc1[m]);
        acc1[m] = fmaf(a89[m].y, f7, acc1[m]);
    }
}

template <int bits, int M>
__device__ __forceinline__ void gemv_pair_accum_m
(
    const uint32_t* __restrict__ bp,
    size_t row_stride,
    const float* __restrict__ sh_ah,
    int row_stride_ah,
    uint32_t* __restrict__ sb,
    int nrows,
    int lane,
    float (&ia0)[M], float (&ia1)[M], float (&ib0)[M], float (&ib1)[M]
)
{
    constexpr int TWORDS = 8 * bits;
    constexpr int PAIRWORDS = 2 * TWORDS;
    constexpr int CHUNKS = PAIRWORDS / 4;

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

    #pragma unroll
    for (int m = 0; m < M; ++m)
    {
        ia0[m] = 0.0f; ia1[m] = 0.0f; ib0[m] = 0.0f; ib1[m] = 0.0f;
    }

    for (int kb = 0; kb < nrows; ++kb)
    {
        cp_async_wait<D_PIPE - 2>();
        __syncwarp();
        stage(kb + D_PIPE - 1);

        float2 a01[M], a89[M];
        const int kb_off = (kb << 4) + c2;
        #pragma unroll
        for (int m = 0; m < M; ++m)
        {
            const float* arow = sh_ah + m * row_stride_ah + kb_off;
            a01[m] = *(const float2*) arow;
            a89[m] = *(const float2*) (arow + 8);
        }
        const uint32_t* blkA = sb + (kb % D_PIPE) * PAIRWORDS;
        mul1_tile_step_m<bits, M>(blkA, lc, a01, a89, ia0, ia1);
        mul1_tile_step_m<bits, M>(blkA + TWORDS, lc, a01, a89, ib0, ib1);
    }

    #pragma unroll
    for (int m = 0; m < M; ++m)
    {
        ia0[m] += __shfl_xor_sync(0xffffffffu, ia0[m], 1); ia0[m] += __shfl_xor_sync(0xffffffffu, ia0[m], 2);
        ia1[m] += __shfl_xor_sync(0xffffffffu, ia1[m], 1); ia1[m] += __shfl_xor_sync(0xffffffffu, ia1[m], 2);
        ib0[m] += __shfl_xor_sync(0xffffffffu, ib0[m], 1); ib0[m] += __shfl_xor_sync(0xffffffffu, ib0[m], 2);
        ib1[m] += __shfl_xor_sync(0xffffffffu, ib1[m], 1); ib1[m] += __shfl_xor_sync(0xffffffffu, ib1[m], 2);
    }
}

// ---------------------------------------------------------------------------------------------------------
// K in {1, 2, 3, 4}: 4-tile-per-warp register-streaming accumulation (zero SMEM weight staging,
// 100% compile-time immediate shifts, 1 __shfl_sync per 32 weights, zero shuffle reductions).
// 4 warps = 2 warps along N (64 cols each -> 128 cols) x 2 warps along K (splitting nrows in half).

template <int SHIFT>
__device__ __forceinline__ void ext8_k1_imm
(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
)
{
    uint32_t v;
    if constexpr (SHIFT == 0) v = b;
    else v = __funnelshift_r(b, a, SHIFT);
    w7 = v & 0xffffu;
    BFE16_IMM(w6, v, 1);
    BFE16_IMM(w5, v, 2);
    BFE16_IMM(w4, v, 3);
    BFE16_IMM(w3, v, 4);
    BFE16_IMM(w2, v, 5);
    BFE16_IMM(w1, v, 6);
    BFE16_IMM(w0, v, 7);
}

template <int SHIFT16>
__device__ __forceinline__ void ext8_k2_imm
(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
)
{
    uint32_t v;
    if constexpr (SHIFT16) FSHF_IMM(v, b, a, 16);
    else v = b;
    w7 = v & 0xffffu;
    BFE16_IMM(w6, v, 2);
    BFE16_IMM(w5, v, 4);
    BFE16_IMM(w4, v, 6);
    BFE16_IMM(w3, v, 8);
    BFE16_IMM(w2, v, 10);
    BFE16_IMM(w1, v, 12);
    BFE16_IMM(w0, v, 14);
}

template <int S2>
__device__ __forceinline__ void ext8_k3_imm
(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
)
{
    uint32_t t_hi, t_lo;
    if constexpr (S2 == 0) t_hi = b;
    else t_hi = __funnelshift_r(b, a, S2);
    if constexpr (S2 + 12 >= 32) t_lo = a >> (S2 + 12 - 32);
    else t_lo = __funnelshift_r(b, a, S2 + 12);
    w7 = t_hi & 0xffffu;
    BFE16_IMM(w6, t_hi, 3);
    BFE16_IMM(w5, t_hi, 6);
    BFE16_IMM(w4, t_hi, 9);
    w3 = t_lo & 0xffffu;
    BFE16_IMM(w2, t_lo, 3);
    BFE16_IMM(w1, t_lo, 6);
    BFE16_IMM(w0, t_lo, 9);
}

__device__ __forceinline__ void ext8_k4_imm
(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7
)
{
    uint32_t s;
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    BFE16_IMM(w6, b, 4);
    BFE16_IMM(w5, b, 8);
    BFE16_IMM(w4, b, 12);
    BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    BFE16_IMM(w1, s, 4);
    BFE16_IMM(w0, s, 8);
}

__device__ __forceinline__ void accum8_fp32
(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
    float a0, float a1, float a2, float a3,
    float& fa0, float& fa1
)
{
    fa0 = fmaf(a0, mul1_w_fp32(w0), fa0);
    fa0 = fmaf(a1, mul1_w_fp32(w1), fa0);
    fa0 = fmaf(a2, mul1_w_fp32(w2), fa0);
    fa0 = fmaf(a3, mul1_w_fp32(w3), fa0);
    fa1 = fmaf(a0, mul1_w_fp32(w4), fa1);
    fa1 = fmaf(a1, mul1_w_fp32(w5), fa1);
    fa1 = fmaf(a2, mul1_w_fp32(w6), fa1);
    fa1 = fmaf(a3, mul1_w_fp32(w7), fa1);
}

template <int bits>
__device__ __forceinline__ void gemv_4tile_accum
(
    const uint32_t* __restrict__ B32,
    size_t row_stride,
    const float* __restrict__ sh_ah,
    float* __restrict__ sh_red,
    int kb0,
    int nrows,
    int nb128,
    int warp,
    int lane
)
{
    constexpr int TWORDS = 8 * bits;
    const int wn = warp & 1;
    const int wk = warp >> 1;
    const int mid = nrows >> 1;
    const int r_begin = wk ? mid : 0;
    const int r_end   = wk ? nrows : mid;

    const int tile_base = nb128 * 8 + wn * 4;
    const uint32_t* bp = B32 + (size_t) (kb0 + r_begin) * row_stride + (size_t) tile_base * TWORDS;
    const int prev_lane = (lane & 24) | ((lane + 7) & 7);

    float fa0 = 0.0f, fa1 = 0.0f;

    if constexpr (bits == 1)
    {
        const uint32_t* bp1 = bp + lane;
        uint32_t r0 = r_begin < r_end ? __ldcs(bp1) : 0u;
        uint32_t r1 = (r_begin + 1) < r_end ? __ldcs(bp1 + row_stride) : 0u;
        for (int r = r_begin; r < r_end; ++r)
        {
            uint32_t r2 = (r + 2) < r_end ? __ldcs(bp1 + (size_t) (r - r_begin + 2) * row_stride) : 0u;
            uint32_t prev = __shfl_sync(0xffffffffu, r0, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            {
                float4 p0 = af4[0], p2 = af4[2];
                ext8_k1_imm<24>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
                ext8_k1_imm<16>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
            }
            {
                float4 p1 = af4[1], p3 = af4[3];
                ext8_k1_imm<8>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
                ext8_k1_imm<0>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
            }
            r0 = r1; r1 = r2;
        }
    }
    else if constexpr (bits == 2)
    {
        const uint2* bp2 = (const uint2*) bp + lane;
        const size_t stride2 = row_stride >> 1;
        uint2 r0 = r_begin < r_end ? __ldcs(bp2) : make_uint2(0u, 0u);
        uint2 r1 = (r_begin + 1) < r_end ? __ldcs(bp2 + stride2) : make_uint2(0u, 0u);
        for (int r = r_begin; r < r_end; ++r)
        {
            uint2 r2 = (r + 2) < r_end ? __ldcs(bp2 + (size_t) (r - r_begin + 2) * stride2) : make_uint2(0u, 0u);
            uint32_t prev = __shfl_sync(0xffffffffu, r0.y, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            {
                float4 p0 = af4[0], p2 = af4[2];
                ext8_k2_imm<1>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
                ext8_k2_imm<0>(r0.x, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
            }
            {
                float4 p1 = af4[1], p3 = af4[3];
                ext8_k2_imm<1>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
                ext8_k2_imm<0>(r0.y, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
            }
            r0 = r1; r1 = r2;
        }
    }
    else if constexpr (bits == 3)
    {
        auto ld3 = [&] (int i, uint32_t& a, uint32_t& b, uint32_t& c)
        {
            const uint32_t* p = bp + (size_t) i * row_stride + 3 * lane;
            a = __ldcs(p);
            b = __ldcs(p + 1);
            c = __ldcs(p + 2);
        };
        uint32_t a0 = 0, b0 = 0, c0 = 0, a1 = 0, b1 = 0, c1 = 0;
        if (r_begin < r_end) ld3(0, a0, b0, c0);
        if (r_begin + 1 < r_end) ld3(1, a1, b1, c1);
        for (int r = r_begin; r < r_end; ++r)
        {
            uint32_t a2 = 0, b2 = 0, c2 = 0;
            if (r + 2 < r_end) ld3(r - r_begin + 2, a2, b2, c2);
            uint32_t prev = __shfl_sync(0xffffffffu, c0, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            {
                float4 p0 = af4[0], p2 = af4[2];
                ext8_k3_imm<8>(prev, a0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
                ext8_k3_imm<16>(a0, b0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
            }
            {
                float4 p1 = af4[1], p3 = af4[3];
                ext8_k3_imm<24>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
                ext8_k3_imm<0>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
            }
            a0 = a1; b0 = b1; c0 = c1; a1 = a2; b1 = b2; c1 = c2;
        }
    }
    else  // bits == 4
    {
        const uint4* bp4 = (const uint4*) bp + lane;
        const size_t stride4 = row_stride >> 2;
        uint4 r0 = r_begin < r_end ? __ldcs(bp4) : make_uint4(0u, 0u, 0u, 0u);
        uint4 r1 = (r_begin + 1) < r_end ? __ldcs(bp4 + stride4) : make_uint4(0u, 0u, 0u, 0u);
        for (int r = r_begin; r < r_end; ++r)
        {
            uint4 r2 = (r + 2) < r_end ? __ldcs(bp4 + (size_t) (r - r_begin + 2) * stride4) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t prev = __shfl_sync(0xffffffffu, r0.w, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            {
                float4 p0 = af4[0], p2 = af4[2];
                ext8_k4_imm(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
                ext8_k4_imm(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
            }
            {
                float4 p1 = af4[1], p3 = af4[3];
                ext8_k4_imm(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
                ext8_k4_imm(r0.z, r0.w, w0, w1, w2, w3, w4, w5, w6, w7);
                accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
            }
            r0 = r1; r1 = r2;
        }
    }

    const int col0 = wn * 64 + (lane >> 3) * 16 + (lane & 7);
    sh_red[wk * 128 + col0]     = fa0;
    sh_red[wk * 128 + col0 + 8] = fa1;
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
    float total_sum = sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3];
    __syncthreads();
    return total_sum;
}

template <int M>
__device__ __forceinline__ void stage_input_had_m
(
    const half* __restrict__ A,
    const half* __restrict__ suh,
    float* __restrict__ sh_ah,
    float* __restrict__ sh_wsum,
    int size_k,
    int kc0,
    int nchunks,
    int row_stride_ah,
    int warp,
    int lane,
    float (&sum_a)[M]
)
{
    float local_sum[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) local_sum[m] = 0.0f;

    for (int ch = warp; ch < nchunks; ch += 4)
    {
        const int base = (kc0 + ch) * 128 + (lane << 2);
        const uint2 sv = *(const uint2*) (suh + base);
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        const float sf0 = __low2float(s0), sf1 = __high2float(s0);
        const float sf2 = __low2float(s1), sf3 = __high2float(s1);
        #pragma unroll
        for (int m = 0; m < M; ++m)
        {
            const uint2 av = *(const uint2*) (A + (size_t) m * size_k + base);
            const half2 a0 = *reinterpret_cast<const half2*>(&av.x);
            const half2 a1 = *reinterpret_cast<const half2*>(&av.y);
            float v0 = __low2float(a0) * sf0;
            float v1 = __high2float(a0) * sf1;
            float v2 = __low2float(a1) * sf2;
            float v3 = __high2float(a1) * sf3;
            had128_reg(v0, v1, v2, v3, lane);
            local_sum[m] += v0 + v1 + v2 + v3;
            *(float4*) (sh_ah + m * row_stride_ah + (ch << 7) + (lane << 2)) = make_float4(v0, v1, v2, v3);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m)
    {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            local_sum[m] += __shfl_xor_sync(0xffffffffu, local_sum[m], o);
        if (lane == 0) sh_wsum[m * 4 + warp] = local_sum[m];
    }
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < M; ++m)
        sum_a[m] = sh_wsum[m * 4 + 0] + sh_wsum[m * 4 + 1] + sh_wsum[m * 4 + 2] + sh_wsum[m * 4 + 3];
    __syncthreads();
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

// Fused output Hadamard + GDN causal conv1d + SiLU + conv_state update for qkv slices.
// Replaces writing fp32 qkv to HBM and launching a separate conv1d_update_kernel.
template <int M>
__device__ __forceinline__ void epilogue_had128_conv1d
(
    float* __restrict__ sh_ah,
    const half* __restrict__ svh,
    int local_nb128,
    int conv_off,
    void* __restrict__ conv_state,
    const int* __restrict__ conv_slots,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    void* __restrict__ conv_out,
    int conv_dim,
    int conv_state_size,
    int conv_K,
    int conv_bsz,
    int conv_history,
    int tid,
    int warp,
    int lane
)
{
    if (warp < M)
    {
        const int base = local_nb128 * 128 + lane * 4;
        float4 v = *(const float4*) (sh_ah + warp * 128 + lane * 4);
        had128_reg(v.x, v.y, v.z, v.w, lane);
        const uint2 sv = *(const uint2*) (svh + base);
        const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
        v.x *= __low2float(s0); v.y *= __high2float(s0);
        v.z *= __low2float(s1); v.w *= __high2float(s1);
        *(float4*) (sh_ah + warp * 128 + lane * 4) = v;
    }
    __syncthreads();

    const int d = conv_off + local_nb128 * 128 + tid;
    const __nv_bfloat16* w_d = ((const __nv_bfloat16*) conv_weight) + (size_t) d * conv_K;
    const float bias_d = conv_bias ? __bfloat162float(((const __nv_bfloat16*) conv_bias)[d]) : 0.0f;
    __nv_bfloat16* out_bf = (__nv_bfloat16*) conv_out;

    if (conv_K == 4)
    {
        uint2 wv = *(const uint2*) w_d;
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&wv);
        const float w0 = __bfloat162float(wp[0]);
        const float w1 = __bfloat162float(wp[1]);
        const float w2 = __bfloat162float(wp[2]);
        const float w3 = __bfloat162float(wp[3]);

        if (conv_bsz == 1)
        {
            const int slot = conv_slots ? conv_slots[0] : 0;
            __nv_bfloat16* state_d = ((__nv_bfloat16*) conv_state) + ((size_t) slot * conv_dim + d) * conv_state_size;
            const float os0 = __bfloat162float(state_d[0]);
            const float os1 = __bfloat162float(state_d[1]);
            const float os2 = __bfloat162float(state_d[2]);
            const float os3 = __bfloat162float(state_d[3]);
            float x0 = os1, x1 = os2, x2 = os3;
            #pragma unroll
            for (int m = 0; m < M; ++m)
            {
                const float x3 = sh_ah[m * 128 + tid];
                float acc = fmaf(w3, x3, fmaf(w2, x2, fmaf(w1, x1, fmaf(w0, x0, bias_d))));
                acc *= 1.0f / (1.0f + __expf(-acc));
                out_bf[(size_t) m * conv_dim + d] = __float2bfloat16_rn(acc);
                x0 = x1; x1 = x2; x2 = x3;
            }
            const float os[4] = { os0, os1, os2, os3 };
            if (!conv_history)
            {
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    int src_t = M + k;
                    float v = (src_t < 4) ? os[src_t] : sh_ah[(src_t - 4) * 128 + tid];
                    state_d[k] = __float2bfloat16_rn(v);
                }
            }
            else
            {
                const int total = 4 + M;
                const int write_size = conv_state_size < total ? conv_state_size : total;
                const int dst_start = conv_state_size - write_size;
                const int src_start = total - write_size;
                for (int j = 0; j < write_size; ++j)
                {
                    int src_t = src_start + j;
                    float v = (src_t < 4) ? os[src_t] : sh_ah[(src_t - 4) * 128 + tid];
                    state_d[dst_start + j] = __float2bfloat16_rn(v);
                }
            }
        }
        else
        {
            #pragma unroll
            for (int b = 0; b < M; ++b)
            {
                const int slot = conv_slots ? conv_slots[b] : b;
                __nv_bfloat16* state_d = ((__nv_bfloat16*) conv_state) + ((size_t) slot * conv_dim + d) * conv_state_size;
                const float os0 = __bfloat162float(state_d[0]);
                const float os1 = __bfloat162float(state_d[1]);
                const float os2 = __bfloat162float(state_d[2]);
                const float os3 = __bfloat162float(state_d[3]);
                const float x3 = sh_ah[b * 128 + tid];
                float acc = fmaf(w3, x3, fmaf(w2, os3, fmaf(w1, os2, fmaf(w0, os1, bias_d))));
                acc *= 1.0f / (1.0f + __expf(-acc));
                out_bf[(size_t) b * conv_dim + d] = __float2bfloat16_rn(acc);
                if (!conv_history)
                {
                    state_d[0] = __float2bfloat16_rn(os1);
                    state_d[1] = __float2bfloat16_rn(os2);
                    state_d[2] = __float2bfloat16_rn(os3);
                    state_d[3] = __float2bfloat16_rn(x3);
                }
                else
                {
                    const float vals[5] = { os0, os1, os2, os3, x3 };
                    const int write_size = conv_state_size < 5 ? conv_state_size : 5;
                    const int dst_start = conv_state_size - write_size;
                    const int src_start = 5 - write_size;
                    for (int j = 0; j < write_size; ++j)
                        state_d[dst_start + j] = __float2bfloat16_rn(vals[src_start + j]);
                }
            }
        }
    }
    else
    {
        constexpr int MAX_K = 16;
        float w[MAX_K];
        #pragma unroll
        for (int k = 0; k < MAX_K; ++k)
            if (k < conv_K) w[k] = __bfloat162float(w_d[k]);
        const int seqlen = (conv_bsz == 1) ? M : 1;
        for (int b = 0; b < conv_bsz; ++b)
        {
            const int slot = conv_slots ? conv_slots[b] : b;
            __nv_bfloat16* state_d = ((__nv_bfloat16*) conv_state) + ((size_t) slot * conv_dim + d) * conv_state_size;
            float os[MAX_K], win[MAX_K];
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k)
                if (k < conv_K) os[k] = __bfloat162float(state_d[k]);
            #pragma unroll
            for (int k = 0; k < MAX_K - 1; ++k)
                if (k < conv_K - 1) win[k] = os[k + 1];
            const int last = conv_K > 0 ? conv_K - 1 : 0;
            for (int s = 0; s < seqlen; ++s)
            {
                const int row = b * seqlen + s;
                win[last] = sh_ah[row * 128 + tid];
                float acc = bias_d;
                #pragma unroll
                for (int k = 0; k < MAX_K; ++k)
                    if (k < conv_K) acc = fmaf(w[k], win[k], acc);
                acc *= 1.0f / (1.0f + __expf(-acc));
                out_bf[(size_t) row * conv_dim + d] = __float2bfloat16_rn(acc);
                #pragma unroll
                for (int k = 0; k < MAX_K - 1; ++k)
                    if (k < conv_K - 1) win[k] = win[k + 1];
            }
            if (!conv_history)
            {
                for (int k = 0; k < conv_K; ++k)
                {
                    int src_t = seqlen + k;
                    float v = (src_t < conv_K) ? os[src_t] : sh_ah[(b * seqlen + src_t - conv_K) * 128 + tid];
                    state_d[k] = __float2bfloat16_rn(v);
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
                    float v = (src_t < conv_K) ? os[src_t] : sh_ah[(b * seqlen + src_t - conv_K) * 128 + tid];
                    state_d[dst_start + j] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Single-matrix GEMV kernel (m == 1, mul1, K in {1..8}).
// First 6 params match GP_gemm_* patching slots (0..5); A_had is an unused patch host.
// Zero static SMEM (sh_wsum aliases sh_extra; sh_last aliases sh_ah[0] after accumulation).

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
    uint32_t* sh_extra = smem + max_kc * 128;

    const float sum_a = stage_input_had(A, suh, sh_ah, (float*) sh_extra, kc0, nchunks, 0, warp, lane);
    const float aff = K_RESID * sum_a;
    const size_t row_stride = (size_t) (size_n >> 4) * TWORDS;

    if constexpr (bits <= 4)
    {
        float* sh_red = (float*) sh_extra;
        gemv_4tile_accum<bits>((const uint32_t*) B, row_stride, sh_ah, sh_red, kb0, nrows, nb128, warp, lane);
        __syncthreads();
        const float val = fmaf(K_INV, sh_red[tid] + sh_red[128 + tid], aff);
        if (ksplit == 1)
        {
            sh_ah[tid] = val;
            __syncthreads();
            if (warp == 0)
                store_had128_out<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
            return;
        }
        int* counters = ws;
        float* partials = (float*) (ws + COUNTERS_CAP);
        partials[(size_t) slice * size_n + nb128 * 128 + tid] = val;
        __threadfence();
        __syncthreads();
        if (tid == 0) ((int*) sh_ah)[0] = (atomicAdd(&counters[nb128], 1) == ksplit - 1) ? 1 : 0;
        __syncthreads();
        const int is_last = ((int*) sh_ah)[0];
        __syncthreads();
        if (is_last)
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
        return;
    }
    else
    {
        const int nbp = nb128 * 4 + warp;
        const uint32_t* bp = ((const uint32_t*) B) + (size_t) kb0 * row_stride + (size_t) nbp * PAIRWORDS;
        uint32_t* sb = sh_extra + warp * (D_PIPE * PAIRWORDS);

        float ia0, ia1, ib0, ib1;
        gemv_pair_accum<bits>(bp, row_stride, sh_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

        if (ksplit == 1)
        {
            __syncthreads();
            if ((lane & 3) == 0)
            {
                const int cA = warp * 32 + (lane >> 2);
                sh_ah[cA]      = fmaf(K_INV, ia0, aff);
                sh_ah[cA + 8]  = fmaf(K_INV, ia1, aff);
                sh_ah[cA + 16] = fmaf(K_INV, ib0, aff);
                sh_ah[cA + 24] = fmaf(K_INV, ib1, aff);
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
            p[nA]      = fmaf(K_INV, ia0, aff);
            p[nA + 8]  = fmaf(K_INV, ia1, aff);
            p[nA + 16] = fmaf(K_INV, ib0, aff);
            p[nA + 24] = fmaf(K_INV, ib1, aff);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) ((int*) sh_ah)[0] = (atomicAdd(&counters[nb128], 1) == ksplit - 1) ? 1 : 0;
        __syncthreads();
        const int is_last = ((int*) sh_ah)[0];
        __syncthreads();
        if (is_last)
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
}

// Multi-row (M in {2, 3, 4}) single-matrix GEMV kernel (mul1, K in {5..8}).
// First 6 params match GP_gemm_* patching slots (0..5); A_had is an unused patch host.
template <int bits, int M, bool c_fp32>
__global__ __launch_bounds__(THREADS)
void exl3_gemv_fp32_kernel_m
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
    const int row_stride_ah = max_kc * 128;

    extern __shared__ uint32_t smem[];
    float* sh_ah = (float*) smem;
    uint32_t* sh_extra = smem + M * row_stride_ah;

    float sum_a[M];
    stage_input_had_m<M>(A, suh, sh_ah, (float*) sh_extra, size_k, kc0, nchunks, row_stride_ah, warp, lane, sum_a);
    float aff[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) aff[m] = K_RESID * sum_a[m];

    const size_t row_stride = (size_t) (size_n >> 4) * TWORDS;
    const int nbp = nb128 * 4 + warp;
    const uint32_t* bp = ((const uint32_t*) B) + (size_t) kb0 * row_stride + (size_t) nbp * PAIRWORDS;
    uint32_t* sb = sh_extra + warp * (D_PIPE * PAIRWORDS);

    float ia0[M], ia1[M], ib0[M], ib1[M];
    gemv_pair_accum_m<bits, M>(bp, row_stride, sh_ah, row_stride_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

    if (ksplit == 1)
    {
        __syncthreads();
        if ((lane & 3) == 0)
        {
            const int cA = warp * 32 + (lane >> 2);
            #pragma unroll
            for (int m = 0; m < M; ++m)
            {
                float* dst = sh_ah + m * 128;
                dst[cA]      = fmaf(K_INV, ia0[m], aff[m]);
                dst[cA + 8]  = fmaf(K_INV, ia1[m], aff[m]);
                dst[cA + 16] = fmaf(K_INV, ib0[m], aff[m]);
                dst[cA + 24] = fmaf(K_INV, ib1[m], aff[m]);
            }
        }
        __syncthreads();
        if (warp < M)
        {
            void* C_row = c_fp32
                ? (void*) (((float*) C) + (size_t) warp * size_n)
                : (void*) (((half*) C) + (size_t) warp * size_n);
            store_had128_out<c_fp32>(sh_ah + warp * 128, svh, C_row, nb128 * 128 + lane * 4, lane);
        }
        return;
    }

    int* counters = ws;
    float* partials = (float*) (ws + COUNTERS_CAP);
    if ((lane & 3) == 0)
    {
        const int nA = (nbp * 2) * 16 + (lane >> 2);
        #pragma unroll
        for (int m = 0; m < M; ++m)
        {
            float* p = partials + ((size_t) slice * M + m) * size_n;
            p[nA]      = fmaf(K_INV, ia0[m], aff[m]);
            p[nA + 8]  = fmaf(K_INV, ia1[m], aff[m]);
            p[nA + 16] = fmaf(K_INV, ib0[m], aff[m]);
            p[nA + 24] = fmaf(K_INV, ib1[m], aff[m]);
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) ((int*) sh_ah)[0] = (atomicAdd(&counters[nb128], 1) == ksplit - 1) ? 1 : 0;
    __syncthreads();
    const int is_last = ((int*) sh_ah)[0];
    __syncthreads();
    if (is_last)
    {
        const int col = nb128 * 128 + tid;
        #pragma unroll
        for (int m = 0; m < M; ++m)
        {
            float s = 0.0f;
            for (int sl = 0; sl < ksplit; ++sl)
                s += __ldcg(partials + ((size_t) sl * M + m) * size_n + col);
            sh_ah[m * 128 + tid] = s;
        }
        __syncthreads();
        if (warp < M)
        {
            void* C_row = c_fp32
                ? (void*) (((float*) C) + (size_t) warp * size_n)
                : (void*) (((half*) C) + (size_t) warp * size_n);
            store_had128_out<c_fp32>(sh_ah + warp * 128, svh, C_row, nb128 * 128 + lane * 4, lane);
        }
        if (tid == 0) counters[nb128] = 0;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Multi-matrix / sliced GEMV kernel (m == 1, mul1, K in {1..8}).
// First 4 params match GP_mgemm_* patching slots (0..3); C/indices/weights are patch hosts when unused.

template <int bits, bool c_fp32, bool FUSE_CONV = false>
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
    int ksplit,
    int bszm_in,
    const int* __restrict__ conv_col_off_list = nullptr,
    void* __restrict__ conv_state = nullptr,        // 18: GP_conv1d_state (when FUSE_CONV)
    const int* __restrict__ conv_slots = nullptr,   // 19: GP_conv1d_slots (when FUSE_CONV)
    const void* __restrict__ conv_weight = nullptr,
    const void* __restrict__ conv_bias = nullptr,
    void* __restrict__ conv_out = nullptr,
    int conv_dim = 0,
    int conv_state_size = 0,
    int conv_K = 0,
    int conv_bsz = 1,
    int conv_history = 0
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
    const half* A_mat = A;
    if (bszm_in > 1)
    {
        const int in_idx = had_src_list ? had_src_list[bszm_out + src_idx] : mat_idx;
        A_mat = A + (size_t) in_idx * size_k;
    }
    const uint16_t* B = (const uint16_t*) B_list[mat_idx];
    const half* suh = (const half*) suh_list[src_idx];
    const half* svh = (const half*) svh_list[mat_idx];
    void* C_out;
    if (C_list) C_out = C_list[mat_idx];
    else if constexpr (c_fp32) C_out = (void*) (((float*) C) + (size_t) mat_idx * size_n);
    else                       C_out = (void*) (((half*) C) + (size_t) mat_idx * size_n);

    extern __shared__ uint32_t smem[];
    float* sh_ah = (float*) smem;
    uint32_t* sh_extra = smem + max_kc * 128;

    const float sum_a = stage_input_had(A_mat, suh, sh_ah, (float*) sh_extra, kc0, nchunks, 0, warp, lane);
    const float aff = K_RESID * sum_a;
    const size_t row_stride = (size_t) (n_stride >> 4) * TWORDS;

    auto finish_m1 = [&] ()
    {
        if constexpr (FUSE_CONV)
        {
            const int conv_off = conv_col_off_list[mat_idx];
            if (conv_off >= 0)
            {
                epilogue_had128_conv1d<1>(sh_ah, svh, local_nb128, conv_off, conv_state, conv_slots,
                                          conv_weight, conv_bias, conv_out, conv_dim, conv_state_size,
                                          conv_K, 1, conv_history, tid, warp, lane);
                return;
            }
        }
        if (warp == 0)
            store_had128_out<c_fp32>(sh_ah, svh, C_out, local_nb128 * 128 + lane * 4, lane);
    };

    if constexpr (bits <= 4)
    {
        float* sh_red = (float*) sh_extra;
        gemv_4tile_accum<bits>((const uint32_t*) B, row_stride, sh_ah, sh_red, kb0, nrows, local_nb128, warp, lane);
        __syncthreads();
        const float val = fmaf(K_INV, sh_red[tid] + sh_red[128 + tid], aff);
        if (ksplit == 1)
        {
            sh_ah[tid] = val;
            __syncthreads();
            finish_m1();
            return;
        }
        int* counters = ws;
        float* partials = (float*) (ws + COUNTERS_CAP);
        const size_t total_n = (size_t) total_nb128 * 128;
        partials[(size_t) k_slice * total_n + g_nb128 * 128 + tid] = val;
        __threadfence();
        __syncthreads();
        if (tid == 0) ((int*) sh_ah)[0] = (atomicAdd(&counters[g_nb128], 1) == ksplit - 1) ? 1 : 0;
        __syncthreads();
        const int is_last = ((int*) sh_ah)[0];
        __syncthreads();
        if (is_last)
        {
            float s = 0.0f;
            const int g_col = g_nb128 * 128 + tid;
            for (int sl = 0; sl < ksplit; ++sl)
                s += __ldcg(partials + (size_t) sl * total_n + g_col);
            sh_ah[tid] = s;
            __syncthreads();
            finish_m1();
            if (tid == 0) counters[g_nb128] = 0;
        }
        return;
    }
    else
    {
        const int local_nbp = local_nb128 * 4 + warp;
        const uint32_t* bp = ((const uint32_t*) B) + (size_t) kb0 * row_stride + (size_t) local_nbp * PAIRWORDS;
        uint32_t* sb = sh_extra + warp * (D_PIPE * PAIRWORDS);

        float ia0, ia1, ib0, ib1;
        gemv_pair_accum<bits>(bp, row_stride, sh_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

        if (ksplit == 1)
        {
            __syncthreads();
            if ((lane & 3) == 0)
            {
                const int cA = warp * 32 + (lane >> 2);
                sh_ah[cA]      = fmaf(K_INV, ia0, aff);
                sh_ah[cA + 8]  = fmaf(K_INV, ia1, aff);
                sh_ah[cA + 16] = fmaf(K_INV, ib0, aff);
                sh_ah[cA + 24] = fmaf(K_INV, ib1, aff);
            }
            __syncthreads();
            finish_m1();
            return;
        }

        int* counters = ws;
        float* partials = (float*) (ws + COUNTERS_CAP);
        const size_t total_n = (size_t) total_nb128 * 128;
        if ((lane & 3) == 0)
        {
            const int g_col = g_nb128 * 128 + warp * 32 + (lane >> 2);
            float* p = partials + (size_t) k_slice * total_n;
            p[g_col]      = fmaf(K_INV, ia0, aff);
            p[g_col + 8]  = fmaf(K_INV, ia1, aff);
            p[g_col + 16] = fmaf(K_INV, ib0, aff);
            p[g_col + 24] = fmaf(K_INV, ib1, aff);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) ((int*) sh_ah)[0] = (atomicAdd(&counters[g_nb128], 1) == ksplit - 1) ? 1 : 0;
        __syncthreads();
        const int is_last = ((int*) sh_ah)[0];
        __syncthreads();
        if (is_last)
        {
            float s = 0.0f;
            const int g_col = g_nb128 * 128 + tid;
            for (int sl = 0; sl < ksplit; ++sl)
                s += __ldcg(partials + (size_t) sl * total_n + g_col);
            sh_ah[tid] = s;
            __syncthreads();
            finish_m1();
            if (tid == 0) counters[g_nb128] = 0;
        }
    }
}

// Multi-row (M in {2, 3, 4}) multi-matrix / sliced GEMV kernel (mul1, K in {5..8}).
// First 4 params match GP_mgemm_* patching slots (0..3); C/indices/weights are patch hosts when unused.
template <int bits, int M, bool c_fp32, bool FUSE_CONV = false>
__global__ __launch_bounds__(THREADS)
void exl3_mgemm_fp32_kernel_m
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
    int ksplit,
    int bszm_in,
    const int* __restrict__ conv_col_off_list = nullptr,
    void* __restrict__ conv_state = nullptr,        // 18: GP_conv1d_state (when FUSE_CONV)
    const int* __restrict__ conv_slots = nullptr,   // 19: GP_conv1d_slots (when FUSE_CONV)
    const void* __restrict__ conv_weight = nullptr,
    const void* __restrict__ conv_bias = nullptr,
    void* __restrict__ conv_out = nullptr,
    int conv_dim = 0,
    int conv_state_size = 0,
    int conv_K = 0,
    int conv_bsz = 1,
    int conv_history = 0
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
    const int row_stride_ah = max_kc * 128;

    const int src_idx = had_src_list ? had_src_list[mat_idx] : mat_idx;
    const int n_stride = n_stride_list ? n_stride_list[mat_idx] : slice_n;
    const half* A_mat = A;
    if (bszm_in > 1)
    {
        const int in_idx = had_src_list ? had_src_list[bszm_out + src_idx] : mat_idx;
        A_mat = A + (size_t) in_idx * M * size_k;
    }
    const uint16_t* B = (const uint16_t*) B_list[mat_idx];
    const half* suh = (const half*) suh_list[src_idx];
    const half* svh = (const half*) svh_list[mat_idx];
    void* C_out;
    if (C_list) C_out = C_list[mat_idx];
    else if constexpr (c_fp32) C_out = (void*) (((float*) C) + (size_t) mat_idx * M * size_n);
    else                       C_out = (void*) (((half*) C) + (size_t) mat_idx * M * size_n);

    extern __shared__ uint32_t smem[];
    float* sh_ah = (float*) smem;
    uint32_t* sh_extra = smem + M * row_stride_ah;

    float sum_a[M];
    stage_input_had_m<M>(A_mat, suh, sh_ah, (float*) sh_extra, size_k, kc0, nchunks, row_stride_ah, warp, lane, sum_a);
    float aff[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) aff[m] = K_RESID * sum_a[m];

    const size_t row_stride = (size_t) (n_stride >> 4) * TWORDS;
    const int local_nbp = local_nb128 * 4 + warp;
    const uint32_t* bp = ((const uint32_t*) B) + (size_t) kb0 * row_stride + (size_t) local_nbp * PAIRWORDS;
    uint32_t* sb = sh_extra + warp * (D_PIPE * PAIRWORDS);

    float ia0[M], ia1[M], ib0[M], ib1[M];
    gemv_pair_accum_m<bits, M>(bp, row_stride, sh_ah, row_stride_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

    auto finish_m = [&] ()
    {
        if constexpr (FUSE_CONV)
        {
            const int conv_off = conv_col_off_list[mat_idx];
            if (conv_off >= 0)
            {
                epilogue_had128_conv1d<M>(sh_ah, svh, local_nb128, conv_off, conv_state, conv_slots,
                                          conv_weight, conv_bias, conv_out, conv_dim, conv_state_size,
                                          conv_K, conv_bsz, conv_history, tid, warp, lane);
                return;
            }
        }
        if (warp < M)
        {
            void* C_row = c_fp32
                ? (void*) (((float*) C_out) + (size_t) warp * n_stride)
                : (void*) (((half*) C_out) + (size_t) warp * n_stride);
            store_had128_out<c_fp32>(sh_ah + warp * 128, svh, C_row, local_nb128 * 128 + lane * 4, lane);
        }
    };

    if (ksplit == 1)
    {
        __syncthreads();
        if ((lane & 3) == 0)
        {
            const int cA = warp * 32 + (lane >> 2);
            #pragma unroll
            for (int m = 0; m < M; ++m)
            {
                float* dst = sh_ah + m * 128;
                dst[cA]      = fmaf(K_INV, ia0[m], aff[m]);
                dst[cA + 8]  = fmaf(K_INV, ia1[m], aff[m]);
                dst[cA + 16] = fmaf(K_INV, ib0[m], aff[m]);
                dst[cA + 24] = fmaf(K_INV, ib1[m], aff[m]);
            }
        }
        __syncthreads();
        finish_m();
        return;
    }

    int* counters = ws;
    float* partials = (float*) (ws + COUNTERS_CAP);
    const size_t total_n = (size_t) total_nb128 * 128;
    if ((lane & 3) == 0)
    {
        const int g_col = g_nb128 * 128 + warp * 32 + (lane >> 2);
        #pragma unroll
        for (int m = 0; m < M; ++m)
        {
            float* p = partials + ((size_t) k_slice * M + m) * total_n;
            p[g_col]      = fmaf(K_INV, ia0[m], aff[m]);
            p[g_col + 8]  = fmaf(K_INV, ia1[m], aff[m]);
            p[g_col + 16] = fmaf(K_INV, ib0[m], aff[m]);
            p[g_col + 24] = fmaf(K_INV, ib1[m], aff[m]);
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) ((int*) sh_ah)[0] = (atomicAdd(&counters[g_nb128], 1) == ksplit - 1) ? 1 : 0;
    __syncthreads();
    const int is_last = ((int*) sh_ah)[0];
    __syncthreads();
    if (is_last)
    {
        const int g_col = g_nb128 * 128 + tid;
        #pragma unroll
        for (int m = 0; m < M; ++m)
        {
            float s = 0.0f;
            for (int sl = 0; sl < ksplit; ++sl)
                s += __ldcg(partials + ((size_t) sl * M + m) * total_n + g_col);
            sh_ah[m * 128 + tid] = s;
        }
        __syncthreads();
        finish_m();
        if (tid == 0) counters[g_nb128] = 0;
    }
}

// ---------------------------------------------------------------------------------------------------------
// Single-slot (slots == 1) fused MoE / shared-expert kernels (mul1, K_gu / K_d in {5, 6, 7, 8}).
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
    if (act == MOE_COOP_ACT_CLAMPED_RELU2)
    {
        if (u <= 0.0f) return 0.0f;
        float r = limit * tanhf(u / limit);
        return r * r;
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

    const float sum_a = stage_input_had(p.x, suh, sh_ah, (float*) sh_b, kc0, nchunks, p.H, warp, lane);
    const float aff = K_RESID * sum_a;

    const int nbp = nb128 * 4 + warp;
    const size_t row_stride = (size_t) (p.I >> 4) * TWORDS;
    const uint32_t* bp = ((const uint32_t*) B) + (size_t) kb0 * row_stride + (size_t) nbp * PAIRWORDS;
    uint32_t* sb = sh_b + warp * (D_PIPE * PAIRWORDS);

    float ia0, ia1, ib0, ib1;
    gemv_pair_accum<bits>(bp, row_stride, sh_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

    int* counters = ws;
    float* partials = (float*) (ws + COUNTERS_CAP);
    if ((lane & 3) == 0)
    {
        const int nA = (nbp * 2) * 16 + (lane >> 2);
        const int slot_off = (p.gated ? (is_up * ksplit) : 0) + slice;
        float* dst = partials + (size_t) slot_off * p.I;
        dst[nA]      = fmaf(K_INV, ia0, aff);
        dst[nA + 8]  = fmaf(K_INV, ia1, aff);
        dst[nA + 16] = fmaf(K_INV, ib0, aff);
        dst[nA + 24] = fmaf(K_INV, ib1, aff);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) ((int*) sh_ah)[0] = (atomicAdd(&counters[nb128], 1) == nproj * ksplit - 1) ? 1 : 0;
    __syncthreads();
    const int is_last = ((int*) sh_ah)[0];
    __syncthreads();
    if (is_last)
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
        float* sh_u = (float*) sh_b;    // sh_b is always >= 128 floats for K >= 5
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
    float* sh_wsum = (float*) sh_b;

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
    __syncthreads();
    const float aff = K_RESID * sum_a;

    const uint16_t* B_d = (const uint16_t*) p.d_trellis[local];
    const int nbp = nb128 * 4 + warp;
    const size_t row_stride = (size_t) (p.Ho >> 4) * TWORDS;
    const uint32_t* bp = ((const uint32_t*) B_d) + (size_t) kb0 * row_stride + (size_t) nbp * PAIRWORDS;
    uint32_t* sb = sh_b + warp * (D_PIPE * PAIRWORDS);

    float ia0, ia1, ib0, ib1;
    gemv_pair_accum<bits>(bp, row_stride, sh_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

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
            sh_ah[cA]      = fmaf(K_INV, ia0, aff);
            sh_ah[cA + 8]  = fmaf(K_INV, ia1, aff);
            sh_ah[cA + 16] = fmaf(K_INV, ib0, aff);
            sh_ah[cA + 24] = fmaf(K_INV, ib1, aff);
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
        dst[nA]      = fmaf(K_INV, ia0, aff);
        dst[nA + 8]  = fmaf(K_INV, ia1, aff);
        dst[nA + 16] = fmaf(K_INV, ib0, aff);
        dst[nA + 24] = fmaf(K_INV, ib1, aff);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) ((int*) sh_ah)[0] = (atomicAdd(&counters[nb128], 1) == ksplit - 1) ? 1 : 0;
    __syncthreads();
    const int is_last = ((int*) sh_ah)[0];
    __syncthreads();
    if (is_last)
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
// Kernel dispatch tables, per-device workspace and carveout cache

static void* select_gemv_fp32_kernel(int K, int M, bool c_fp32)
{
    if (M == 1)
    {
        switch (K)
        {
            case 1: return c_fp32 ? (void*) exl3_gemv_fp32_kernel<1, true> : (void*) exl3_gemv_fp32_kernel<1, false>;
            case 2: return c_fp32 ? (void*) exl3_gemv_fp32_kernel<2, true> : (void*) exl3_gemv_fp32_kernel<2, false>;
            case 3: return c_fp32 ? (void*) exl3_gemv_fp32_kernel<3, true> : (void*) exl3_gemv_fp32_kernel<3, false>;
            case 4: return c_fp32 ? (void*) exl3_gemv_fp32_kernel<4, true> : (void*) exl3_gemv_fp32_kernel<4, false>;
            case 5: return c_fp32 ? (void*) exl3_gemv_fp32_kernel<5, true> : (void*) exl3_gemv_fp32_kernel<5, false>;
            case 6: return c_fp32 ? (void*) exl3_gemv_fp32_kernel<6, true> : (void*) exl3_gemv_fp32_kernel<6, false>;
            case 7: return c_fp32 ? (void*) exl3_gemv_fp32_kernel<7, true> : (void*) exl3_gemv_fp32_kernel<7, false>;
            case 8: return c_fp32 ? (void*) exl3_gemv_fp32_kernel<8, true> : (void*) exl3_gemv_fp32_kernel<8, false>;
            default: return nullptr;
        }
    }
    if (M == 2)
    {
        switch (K)
        {
            case 5: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<5, 2, true> : (void*) exl3_gemv_fp32_kernel_m<5, 2, false>;
            case 6: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<6, 2, true> : (void*) exl3_gemv_fp32_kernel_m<6, 2, false>;
            case 7: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<7, 2, true> : (void*) exl3_gemv_fp32_kernel_m<7, 2, false>;
            case 8: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<8, 2, true> : (void*) exl3_gemv_fp32_kernel_m<8, 2, false>;
            default: return nullptr;
        }
    }
    if (M == 3)
    {
        switch (K)
        {
            case 5: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<5, 3, true> : (void*) exl3_gemv_fp32_kernel_m<5, 3, false>;
            case 6: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<6, 3, true> : (void*) exl3_gemv_fp32_kernel_m<6, 3, false>;
            case 7: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<7, 3, true> : (void*) exl3_gemv_fp32_kernel_m<7, 3, false>;
            case 8: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<8, 3, true> : (void*) exl3_gemv_fp32_kernel_m<8, 3, false>;
            default: return nullptr;
        }
    }
    if (M == 4)
    {
        switch (K)
        {
            case 5: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<5, 4, true> : (void*) exl3_gemv_fp32_kernel_m<5, 4, false>;
            case 6: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<6, 4, true> : (void*) exl3_gemv_fp32_kernel_m<6, 4, false>;
            case 7: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<7, 4, true> : (void*) exl3_gemv_fp32_kernel_m<7, 4, false>;
            case 8: return c_fp32 ? (void*) exl3_gemv_fp32_kernel_m<8, 4, true> : (void*) exl3_gemv_fp32_kernel_m<8, 4, false>;
            default: return nullptr;
        }
    }
    return nullptr;
}

static void* select_mgemm_fp32_kernel(int K, int M, bool c_fp32)
{
    if (M == 1)
    {
        switch (K)
        {
            case 1: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel<1, true> : (void*) exl3_mgemm_fp32_kernel<1, false>;
            case 2: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel<2, true> : (void*) exl3_mgemm_fp32_kernel<2, false>;
            case 3: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel<3, true> : (void*) exl3_mgemm_fp32_kernel<3, false>;
            case 4: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel<4, true> : (void*) exl3_mgemm_fp32_kernel<4, false>;
            case 5: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel<5, true> : (void*) exl3_mgemm_fp32_kernel<5, false>;
            case 6: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel<6, true> : (void*) exl3_mgemm_fp32_kernel<6, false>;
            case 7: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel<7, true> : (void*) exl3_mgemm_fp32_kernel<7, false>;
            case 8: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel<8, true> : (void*) exl3_mgemm_fp32_kernel<8, false>;
            default: return nullptr;
        }
    }
    if (M == 2)
    {
        switch (K)
        {
            case 5: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<5, 2, true> : (void*) exl3_mgemm_fp32_kernel_m<5, 2, false>;
            case 6: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<6, 2, true> : (void*) exl3_mgemm_fp32_kernel_m<6, 2, false>;
            case 7: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<7, 2, true> : (void*) exl3_mgemm_fp32_kernel_m<7, 2, false>;
            case 8: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<8, 2, true> : (void*) exl3_mgemm_fp32_kernel_m<8, 2, false>;
            default: return nullptr;
        }
    }
    if (M == 3)
    {
        switch (K)
        {
            case 5: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<5, 3, true> : (void*) exl3_mgemm_fp32_kernel_m<5, 3, false>;
            case 6: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<6, 3, true> : (void*) exl3_mgemm_fp32_kernel_m<6, 3, false>;
            case 7: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<7, 3, true> : (void*) exl3_mgemm_fp32_kernel_m<7, 3, false>;
            case 8: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<8, 3, true> : (void*) exl3_mgemm_fp32_kernel_m<8, 3, false>;
            default: return nullptr;
        }
    }
    if (M == 4)
    {
        switch (K)
        {
            case 5: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<5, 4, true> : (void*) exl3_mgemm_fp32_kernel_m<5, 4, false>;
            case 6: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<6, 4, true> : (void*) exl3_mgemm_fp32_kernel_m<6, 4, false>;
            case 7: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<7, 4, true> : (void*) exl3_mgemm_fp32_kernel_m<7, 4, false>;
            case 8: return c_fp32 ? (void*) exl3_mgemm_fp32_kernel_m<8, 4, true> : (void*) exl3_mgemm_fp32_kernel_m<8, 4, false>;
            default: return nullptr;
        }
    }
    return nullptr;
}

static void* select_mgemm_fp32_conv1d_kernel(int K, int M)
{
    if (M == 1)
    {
        switch (K)
        {
            case 1: return (void*) exl3_mgemm_fp32_kernel<1, true, true>;
            case 2: return (void*) exl3_mgemm_fp32_kernel<2, true, true>;
            case 3: return (void*) exl3_mgemm_fp32_kernel<3, true, true>;
            case 4: return (void*) exl3_mgemm_fp32_kernel<4, true, true>;
            case 5: return (void*) exl3_mgemm_fp32_kernel<5, true, true>;
            case 6: return (void*) exl3_mgemm_fp32_kernel<6, true, true>;
            case 7: return (void*) exl3_mgemm_fp32_kernel<7, true, true>;
            case 8: return (void*) exl3_mgemm_fp32_kernel<8, true, true>;
            default: return nullptr;
        }
    }
    if (M == 2)
    {
        switch (K)
        {
            case 5: return (void*) exl3_mgemm_fp32_kernel_m<5, 2, true, true>;
            case 6: return (void*) exl3_mgemm_fp32_kernel_m<6, 2, true, true>;
            case 7: return (void*) exl3_mgemm_fp32_kernel_m<7, 2, true, true>;
            case 8: return (void*) exl3_mgemm_fp32_kernel_m<8, 2, true, true>;
            default: return nullptr;
        }
    }
    if (M == 3)
    {
        switch (K)
        {
            case 5: return (void*) exl3_mgemm_fp32_kernel_m<5, 3, true, true>;
            case 6: return (void*) exl3_mgemm_fp32_kernel_m<6, 3, true, true>;
            case 7: return (void*) exl3_mgemm_fp32_kernel_m<7, 3, true, true>;
            case 8: return (void*) exl3_mgemm_fp32_kernel_m<8, 3, true, true>;
            default: return nullptr;
        }
    }
    if (M == 4)
    {
        switch (K)
        {
            case 5: return (void*) exl3_mgemm_fp32_kernel_m<5, 4, true, true>;
            case 6: return (void*) exl3_mgemm_fp32_kernel_m<6, 4, true, true>;
            case 7: return (void*) exl3_mgemm_fp32_kernel_m<7, 4, true, true>;
            case 8: return (void*) exl3_mgemm_fp32_kernel_m<8, 4, true, true>;
            default: return nullptr;
        }
    }
    return nullptr;
}

static void* select_moe_a_fp32_kernel(int K)
{
    switch (K)
    {
        case 5: return (void*) exl3_moe_coop_fp32_a_kernel<5>;
        case 6: return (void*) exl3_moe_coop_fp32_a_kernel<6>;
        case 7: return (void*) exl3_moe_coop_fp32_a_kernel<7>;
        case 8: return (void*) exl3_moe_coop_fp32_a_kernel<8>;
        default: return nullptr;
    }
}

static void* select_moe_b_fp32_kernel(int K)
{
    switch (K)
    {
        case 5: return (void*) exl3_moe_coop_fp32_b_kernel<5>;
        case 6: return (void*) exl3_moe_coop_fp32_b_kernel<6>;
        case 7: return (void*) exl3_moe_coop_fp32_b_kernel<7>;
        case 8: return (void*) exl3_moe_coop_fp32_b_kernel<8>;
        default: return nullptr;
    }
}

static int* fp32_ws[MAX_DEVICES] = {};
static std::set<void*> fp32_attr_set[MAX_DEVICES];
static std::map<std::pair<void*, size_t>, int> fp32_occ_cache[MAX_DEVICES];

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

static int get_occ_blocks(int device, void* fn, size_t smem)
{
    auto key = std::make_pair(fn, smem);
    auto it = fp32_occ_cache[device].find(key);
    if (it != fp32_occ_cache[device].end()) return it->second;
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, THREADS, smem);
    occ = std::max(occ, 1);
    fp32_occ_cache[device][key] = occ;
    return occ;
}

static size_t gemv_fp32_smem(int max_kc, int K, int M = 1)
{
    const size_t sh_extra_bytes = (K <= 4)
        ? (size_t) 256 * sizeof(float)
        : (size_t) 4 * D_PIPE * (2 * 8 * K) * sizeof(uint32_t);
    return (size_t) M * max_kc * 128 * sizeof(float) + sh_extra_bytes;
}

// Pick balanced ksplit: aim for target_blocks across nb128 chunks while keeping per-slice
// chunk counts balanced (avoiding 1-vs-2 chunk imbalance) and respecting smem & workspace bounds.
static int pick_ksplit_chunks(int kchunks, int nb128, int target_blocks, size_t max_ks_ws, int M = 1)
{
    const int max_kc_lim = MAX_KC_PER_SLICE / M;
    const int min_ks = CEIL_DIVIDE(kchunks, max_kc_lim);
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

// Wave-aware ksplit refinement for single-matrix and multi-matrix GEMV: uses exact
// cudaOccupancyMaxActiveBlocksPerMultiprocessor to avoid partial SMEM tail waves
// (e.g. 448 blocks on 328-slot Ampere or 896 blocks on 850-slot RTX 5090).
static int pick_ksplit_wave(int device, void* fn, int kchunks, int nb128, int K, int num_sms, size_t max_ks_ws, int M = 1)
{
    const int max_kc_lim = MAX_KC_PER_SLICE / M;
    const int pref_kc_lim = std::max(1, PREF_KC_PER_SLICE / M);
    const int min_ks = CEIL_DIVIDE(kchunks, max_kc_lim);
    const int max_ks = std::min(kchunks, (int) std::min(max_ks_ws, (size_t) 32));
    if (max_ks < min_ks) return 0;

    const int ks0 = pick_ksplit_chunks(kchunks, nb128, 3 * num_sms, max_ks_ws, M);
    if (ks0 <= 0) return 0;

    const int max_kc0 = CEIL_DIVIDE(kchunks, ks0);
    const int cap0 = get_occ_blocks(device, fn, gemv_fp32_smem(max_kc0, K, M)) * num_sms;
    const int grid0 = nb128 * ks0;

    // If ks0 already fits in 1 full wave, optionally increase to pref_kc_lim ONLY if it STILL
    // fits in 1 single wave (boosts occupancy/MLP for K <= 5 on Ada/Blackwell without creating a tail wave).
    if (grid0 <= cap0)
    {
        if (max_kc0 > pref_kc_lim)
        {
            const int pref_want = std::min(CEIL_DIVIDE(kchunks, pref_kc_lim), max_ks);
            const int pref_kc = CEIL_DIVIDE(kchunks, pref_want);
            const int pref_ks = std::max(min_ks, std::min(CEIL_DIVIDE(kchunks, pref_kc), max_ks));
            const int cap_p = get_occ_blocks(device, fn, gemv_fp32_smem(pref_kc, K, M)) * num_sms;
            if (pref_ks > ks0 && nb128 * pref_ks <= cap_p)
                return pref_ks;
        }
        return ks0;
    }

    // ks0 spills across multiple waves (e.g. Ampere 8192x28672: 448 blocks on 328/410 slots).
    // Search higher balanced splits up to max_ks to find a 1-wave fit or a much fuller multi-wave fill.
    int best_ks = ks0;
    int best_waves = CEIL_DIVIDE(grid0, cap0);
    float best_score = ((float) grid0 / (float) (best_waves * cap0))
                     * ((float) kchunks / (float) (ks0 * max_kc0));

    const int hi_ks = std::min(max_ks, std::max(ks0 * 3, CEIL_DIVIDE(kchunks, pref_kc_lim)));
    int last_ks = ks0;
    for (int cand = ks0 + 1; cand <= hi_ks; ++cand)
    {
        const int mc = CEIL_DIVIDE(kchunks, cand);
        const int ks = CEIL_DIVIDE(kchunks, mc);
        if (ks <= last_ks || ks > max_ks) continue;
        last_ks = ks;

        const int cap = get_occ_blocks(device, fn, gemv_fp32_smem(mc, K, M)) * num_sms;
        const int grid = nb128 * ks;
        const int waves = CEIL_DIVIDE(grid, cap);
        const float eff = (float) grid / (float) (waves * cap);
        const float k_eff = (float) kchunks / (float) (ks * mc);
        const float score = eff * k_eff;

        if ((waves == 1 && best_waves > 1) ||
            ((waves == 1) == (best_waves == 1) && score > best_score + 0.05f))
        {
            best_ks = ks;
            best_waves = waves;
            best_score = score;
        }
    }
    return best_ks;
}

}  // namespace exl3_gemv_fp32_ns

bool exl3_gemv_fp32_get_candidate
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    bool has_suh,
    bool has_svh,
    int device,
    GemvFp32Candidate* out
)
{
    using namespace exl3_gemv_fp32_ns;
    if (size_m != 1 || cb != 2 || half_k || K < 1 || K > 8) return false;
    if (!has_suh || !has_svh) return false;
    if ((size_k % 128) != 0 || (size_n % 128) != 0) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const int nb128 = size_n >> 7;
    const int kchunks = size_k >> 7;
    if (nb128 <= 0 || kchunks <= 0 || nb128 > COUNTERS_CAP) return false;

    void* fn = select_gemv_fp32_kernel(K, 1, c_fp32);
    if (!fn) return false;

    const int num_sms = DevCtx::instance().get_num_sms(device);
    const size_t max_ks_ws = PARTIALS_CAP / (size_t) size_n;
    const int ksplit = pick_ksplit_wave(device, fn, kchunks, nb128, K, num_sms, max_ks_ws, 1);
    if (ksplit <= 0) return false;

    const int max_kc = CEIL_DIVIDE(kchunks, ksplit);
    const size_t smem = gemv_fp32_smem(max_kc, K, 1);
    CoopKernelAutotuner::raise_smem_limit(fn, smem);

    if (out)
    {
        out->kernel = fn;
        out->grid = nb128 * ksplit;
        out->block_dim = THREADS;
        out->smem = smem;
        out->ws = get_ws(device);
        out->ksplit = ksplit;
    }
    return true;
}

void exl3_gemv_fp32_launch_tuned
(
    void* kernel,
    int grid,
    int block_dim,
    size_t smem,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int size_k,
    int size_n,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    using namespace exl3_gemv_fp32_ns;
    int* ws = get_ws(device);
    int nb128 = size_n >> 7;
    int ksplit = MAX(1, grid / nb128);
    CoopKernelAutotuner::raise_smem_limit(kernel, smem);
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
    cuda_check(cudaLaunchKernel(kernel, dim3(grid), dim3(block_dim), args, smem, stream));

    if (graph)
    {
        graph->record_param(kernel, GP_gemm_A, 0);
        graph->record_param(kernel, GP_gemm_B_trellis, 1);
        graph->record_param(kernel, GP_gemm_C, 2);
        graph->record_param(kernel, GP_gemm_B_suh, 3);
        graph->record_param(kernel, GP_gemm_A_had, 4);
        graph->record_param(kernel, GP_gemm_B_svh, 5);
        graph->record_param(kernel, GP_end, 0);
    }
}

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
    if (size_m < 1 || size_m > 4 || cb != 2 || half_k || K < 1 || K > 8) return false;
    if (size_m > 1 && K < 5) return false;
    if (!suh_ptr || !svh_ptr) return false;
    if ((size_k % 128) != 0 || (size_n % 128) != 0) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const int nb128 = size_n >> 7;
    const int kchunks = size_k >> 7;
    if (nb128 <= 0 || kchunks <= 0 || nb128 > COUNTERS_CAP) return false;

    void* fn = select_gemv_fp32_kernel(K, size_m, c_fp32);
    if (!fn) return false;

    const int num_sms = DevCtx::instance().get_num_sms(device);
    const size_t max_ks_ws = PARTIALS_CAP / ((size_t) size_m * size_n);
    const int ksplit = pick_ksplit_wave(device, fn, kchunks, nb128, K, num_sms, max_ks_ws, size_m);
    if (ksplit <= 0) return false;

    const int max_kc = CEIL_DIVIDE(kchunks, ksplit);
    const size_t smem = gemv_fp32_smem(max_kc, K, size_m);
    CoopKernelAutotuner::raise_smem_limit(fn, smem);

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
    if (size_m < 1 || size_m > 4 || bszm_in <= 0 || bszm_out <= 0) return false;
    if (indices_ptr || weights_ptr) return false;
    if (cb != 2 || half_k || K < 1 || K > 8) return false;
    if (size_m > 1 && K < 5) return false;
    if ((size_k % 128) != 0 || (size_n % 128) != 0) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const int chunks_per_slice = size_n >> 7;
    const int total_nb128 = bszm_out * chunks_per_slice;
    const int kchunks = size_k >> 7;
    if (total_nb128 <= 0 || kchunks <= 0 || total_nb128 > COUNTERS_CAP) return false;

    void* fn = select_mgemm_fp32_kernel(K, size_m, c_fp32);
    if (!fn) return false;
    set_carveout(device, fn);

    const int num_sms = DevCtx::instance().get_num_sms(device);
    const size_t total_n = (size_t) total_nb128 * 128;
    const size_t max_ks_ws = PARTIALS_CAP / ((size_t) size_m * total_n);
    const int ksplit = pick_ksplit_wave(device, fn, kchunks, total_nb128, K, num_sms, max_ks_ws, size_m);
    if (ksplit <= 0) return false;

    const int max_kc = CEIL_DIVIDE(kchunks, ksplit);
    const size_t smem = gemv_fp32_smem(max_kc, K, size_m);

    int* ws = get_ws(device);
    int grid = total_nb128 * ksplit;
    const int* null_i = nullptr;
    void* null_v = nullptr;
    const void* null_cv = nullptr;
    int zero_i = 0;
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
        (void*) &ksplit,
        (void*) &bszm_in,
        (void*) &null_i,
        (void*) &null_v,
        (void*) &null_i,
        (void*) &null_cv,
        (void*) &null_cv,
        (void*) &null_v,
        (void*) &zero_i,
        (void*) &zero_i,
        (void*) &zero_i,
        (void*) &zero_i,
        (void*) &zero_i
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

bool exl3_mgemm_fp32_conv1d_try_launch
(
    const half* A_ptr,
    const uintptr_t* B_ptr_ptr,
    void* C_ptr,
    const uintptr_t* suh_ptr_ptr,
    const uintptr_t* svh_ptr_ptr,
    const int* size_n_list_ptr,
    void** c_list_ptr,
    const int* n_stride_list_ptr,
    const int* had_src_list_ptr,
    const int* conv_col_off_list_ptr,
    void* conv_state_ptr,
    const int* conv_slots_ptr,
    const void* conv_weight_ptr,
    const void* conv_bias_ptr,
    void* conv_out_ptr,
    int conv_dim,
    int conv_state_size,
    int conv_K,
    int conv_bsz,
    bool conv_history,
    int size_m,
    int size_k,
    int size_n,
    int bszm_in,
    int bszm_out,
    int K,
    bool half_k,
    int cb,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    using namespace exl3_gemv_fp32_ns;
    if (size_m < 1 || size_m > 4 || bszm_in <= 0 || bszm_out <= 0) return false;
    if (cb != 2 || half_k || K < 1 || K > 8) return false;
    if (size_m > 1 && K < 5) return false;
    if ((size_k % 128) != 0 || (size_n % 128) != 0) return false;
    if (conv_K <= 0 || conv_K > 16 || conv_state_size < conv_K) return false;
    if (conv_bsz != 1 && conv_bsz != size_m) return false;
    if (!conv_col_off_list_ptr || !conv_state_ptr || !conv_weight_ptr || !conv_out_ptr) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const int chunks_per_slice = size_n >> 7;
    const int total_nb128 = bszm_out * chunks_per_slice;
    const int kchunks = size_k >> 7;
    if (total_nb128 <= 0 || kchunks <= 0 || total_nb128 > COUNTERS_CAP) return false;

    void* fn = select_mgemm_fp32_conv1d_kernel(K, size_m);
    if (!fn) return false;
    set_carveout(device, fn);

    const int num_sms = DevCtx::instance().get_num_sms(device);
    const size_t total_n = (size_t) total_nb128 * 128;
    const size_t max_ks_ws = PARTIALS_CAP / ((size_t) size_m * total_n);
    const int ksplit = pick_ksplit_wave(device, fn, kchunks, total_nb128, K, num_sms, max_ks_ws, size_m);
    if (ksplit <= 0) return false;

    const int max_kc = CEIL_DIVIDE(kchunks, ksplit);
    const size_t smem = gemv_fp32_smem(max_kc, K, size_m);

    int* ws = get_ws(device);
    int grid = total_nb128 * ksplit;
    const int64_t* indices_ptr = nullptr;
    const half* weights_ptr = nullptr;
    int conv_hist_i = conv_history ? 1 : 0;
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
        (void*) &ksplit,
        (void*) &bszm_in,
        (void*) &conv_col_off_list_ptr,
        (void*) &conv_state_ptr,
        (void*) &conv_slots_ptr,
        (void*) &conv_weight_ptr,
        (void*) &conv_bias_ptr,
        (void*) &conv_out_ptr,
        (void*) &conv_dim,
        (void*) &conv_state_size,
        (void*) &conv_K,
        (void*) &conv_bsz,
        (void*) &conv_hist_i
    };
    cuda_check(cudaLaunchKernel(fn, dim3(grid), dim3(THREADS), args, smem, stream));

    if (graph)
    {
        graph->record_param(fn, GP_mgemm_A, 0);
        graph->record_param(fn, GP_conv1d_state, 18);
        graph->record_param(fn, GP_conv1d_slots, 19);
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
    if (bk_gu.bits < 5 || bk_gu.bits > 8 || bk_d.bits < 5 || bk_d.bits > 8) return false;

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

    void* fn_a = select_moe_a_fp32_kernel(bk_gu.bits);
    void* fn_b = select_moe_b_fp32_kernel(bk_d.bits);
    if (!fn_a || !fn_b) return false;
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
