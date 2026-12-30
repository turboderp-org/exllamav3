// Runtime-compiled (NVRTC) FP32-exact streaming decode GEMV / MGEMM / GDN-conv1d / single-slot MoE
// kernels for integer K = 1..8 mul1 tensors. Zero system headers.
//
// Required compile-time defines (-D):
//   BITS        : 1..8
//   M_ROWS      : 1..4 (used by KERNEL_KIND 0, 1, 2)
//   C_FP32      : 0 or 1 (used by KERNEL_KIND 0, 1, 2)
//   FUSE_CONV   : 0 or 1 (used by KERNEL_KIND 1, 2)
//   KERNEL_KIND :
//     0 -> exl3_gemv_fp32_rtc       (single-matrix GEMV, M_ROWS == 1 -> m1, M_ROWS > 1 -> multi-row)
//     1 -> exl3_mgemm_fp32_rtc      (multi-matrix / sliced GEMV + optional fused GDN conv1d)
//     2 -> exl3_moe_coop_fp32_a_rtc (single-slot MoE stage A, K = 5..8)
//     3 -> exl3_moe_coop_fp32_b_rtc (single-slot MoE stage B, K = 5..8)

#include "rtc_compat.cuh"
#include "rtc_moe_fp32_args.cuh"

#define MOE_COOP_ACT_SILU          0
#define MOE_COOP_ACT_GELU          1
#define MOE_COOP_ACT_RELU2         2
#define MOE_COOP_ACT_SILU_OAI      3
#define MOE_COOP_ACT_SOFTCAP       4
#define MOE_COOP_ACT_CLAMPED_RELU2 5

namespace exl3_gemv_fp32_rtc_ns {

constexpr int THREADS = 128;
constexpr int D_PIPE = 4;
constexpr int COUNTERS_CAP = 8192;
constexpr float R_SCALE = 0.088388347648f;

constexpr u32   MUL1_M  = 0x83DCD12Du;
constexpr u32   MAGIC_U = 0x4B000000u;
constexpr float MAGIC_F = 8389118.0f;
constexpr float K_INV   = 0.00676727294921875f;
constexpr float K_RESID = -0.0018157958984375f;

RTC_INLINE float mul1_w_fp32(u32 w)
{
    u32 fb = rtc_dp4a_uu(w * MUL1_M, 0x01010101u, MAGIC_U);
    return __uint_as_float(fb) - MAGIC_F;
}

RTC_INLINE void shuffle_had_f4x32(float& v0, float& v1, float& v2, float& v3, int lane)
{
    RTC_UNROLL
    for (int mask = 1; mask < 32; mask <<= 1)
    {
        float o0 = rtc_shfl_xor(v0, mask);
        float o1 = rtc_shfl_xor(v1, mask);
        float o2 = rtc_shfl_xor(v2, mask);
        float o3 = rtc_shfl_xor(v3, mask);
        bool neg = (lane & mask) != 0;
        v0 = neg ? (o0 - v0) : (v0 + o0);
        v1 = neg ? (o1 - v1) : (v1 + o1);
        v2 = neg ? (o2 - v2) : (v2 + o2);
        v3 = neg ? (o3 - v3) : (v3 + o3);
    }
}

RTC_INLINE void had128_reg(float& v0, float& v1, float& v2, float& v3, int lane)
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
RTC_INLINE LaneExtConst<bits> make_lane_const(int lane)
{
    LaneExtConst<bits> c;
    if constexpr (bits == 5)
    {
        const int i2 = ((40 * lane + 1319) >> 5) - 40;
        c.idx2 = i2;
        c.idx1 = i2 - 1;
        c.idx0 = c.idx1 ? c.idx1 - 1 : 39;
        c.sh   = (24 - (lane << 3)) & 31;
    }
    else if constexpr (bits == 6)
    {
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
RTC_INLINE void ext8_fast
(
    const u32* __restrict__ ptr,
    const LaneExtConst<bits>& lc,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7
)
{
    const u32 u0 = ptr[lc.idx0];
    const u32 u1 = ptr[lc.idx1];
    const u32 u2 = ptr[lc.idx2];
    if constexpr (bits == 5)
    {
        const u32 lo  = rtc_funnelshift_r(u2, u1, lc.sh);
        const u32 mid = rtc_funnelshift_r(u1, u0, lc.sh);
        u32 m0;
        RTC_FSHF_IMM(m0, lo, mid, 20);
        w7 = lo & 0xffffu;
        RTC_BFE16_IMM(w6, lo, 5);
        RTC_BFE16_IMM(w5, lo, 10);
        RTC_BFE16_IMM(w4, lo, 15);
        w3 = m0 & 0xffffu;
        RTC_BFE16_IMM(w2, m0, 5);
        RTC_BFE16_IMM(w1, m0, 10);
        RTC_BFE16_IMM(w0, m0, 15);
    }
    else if constexpr (bits == 6)
    {
        const u32 lo  = rtc_funnelshift_r(u2, u1, lc.sh);
        const u32 mid = rtc_funnelshift_r(u1, u0, lc.sh);
        u32 m0;
        RTC_FSHF_IMM(m0, lo, mid, 18);
        w7 = lo & 0xffffu;
        RTC_BFE16_IMM(w6, lo, 6);
        RTC_BFE16_IMM(w5, lo, 12);
        w4 = m0 & 0xffffu;
        RTC_BFE16_IMM(w3, m0, 6);
        RTC_BFE16_IMM(w2, m0, 12);
        RTC_BFE16_IMM(w1, mid, 4);
        RTC_BFE16_IMM(w0, mid, 10);
    }
    else if constexpr (bits == 7)
    {
        const u32 lo  = rtc_funnelshift_r(u2, u1, lc.sh);
        const u32 mid = rtc_funnelshift_r(u1, u0, lc.sh);
        const u32 hi  = u0 >> lc.sh;
        u32 m0;
        RTC_FSHF_IMM(m0, lo, mid, 21);
        w7 = lo & 0xffffu;
        RTC_BFE16_IMM(w6, lo, 7);
        RTC_BFE16_IMM(w5, lo, 14);
        w4 = m0 & 0xffffu;
        RTC_BFE16_IMM(w3, m0, 7);
        RTC_BFE16_IMM(w2, m0, 14);
        RTC_BFE16_IMM(w1, mid, 10);
        RTC_FSHF_IMM(w0, mid, hi, 17);
        w0 &= 0xffffu;
    }
    else  // bits == 8
    {
        w7 = u2 & 0xffffu;
        RTC_BFE16_IMM(w6, u2, 8);
        RTC_BFE16_IMM(w5, u2, 16);
        RTC_FSHF_IMM(w4, u2, u1, 24);
        w4 &= 0xffffu;
        w3 = u1 & 0xffffu;
        RTC_BFE16_IMM(w2, u1, 8);
        RTC_BFE16_IMM(w1, u1, 16);
        RTC_FSHF_IMM(w0, u1, u0, 24);
        w0 &= 0xffffu;
    }
}

template <int bits>
RTC_INLINE void mul1_tile_step
(
    const u32* __restrict__ blk,
    const LaneExtConst<bits>& lc,
    float2 a01, float2 a89,
    float& acc0, float& acc1
)
{
    u32 w0, w1, w2, w3, w4, w5, w6, w7;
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

template <int bits>
RTC_INLINE void gemv_pair_accum
(
    const u32* __restrict__ bp,
    size_t row_stride,
    const float* __restrict__ sh_ah,
    u32* __restrict__ sb,
    int nrows,
    int lane,
    float& ia0, float& ia1, float& ib0, float& ib1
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
            rtc_cp_async_16(sb + (kb % D_PIPE) * PAIRWORDS + lane * 4, bp + (size_t) kb * row_stride + lane * 4);
        rtc_cp_async_commit();
    };
    RTC_UNROLL
    for (int r = 0; r < D_PIPE - 1; ++r) stage(r);

    ia0 = 0.0f; ia1 = 0.0f; ib0 = 0.0f; ib1 = 0.0f;
    for (int kb = 0; kb < nrows; ++kb)
    {
        rtc_cp_async_wait<D_PIPE - 2>();
        rtc_syncwarp();
        stage(kb + D_PIPE - 1);

        const float* arow = sh_ah + (kb << 4);
        const float2 a01 = *(const float2*) (arow + c2);
        const float2 a89 = *(const float2*) (arow + c2 + 8);
        const u32* blkA = sb + (kb % D_PIPE) * PAIRWORDS;
        mul1_tile_step<bits>(blkA, lc, a01, a89, ia0, ia1);
        mul1_tile_step<bits>(blkA + TWORDS, lc, a01, a89, ib0, ib1);
    }

    ia0 += rtc_shfl_xor(ia0, 1); ia0 += rtc_shfl_xor(ia0, 2);
    ia1 += rtc_shfl_xor(ia1, 1); ia1 += rtc_shfl_xor(ia1, 2);
    ib0 += rtc_shfl_xor(ib0, 1); ib0 += rtc_shfl_xor(ib0, 2);
    ib1 += rtc_shfl_xor(ib1, 1); ib1 += rtc_shfl_xor(ib1, 2);
}

template <int bits, int M>
RTC_INLINE void mul1_tile_step_m
(
    const u32* __restrict__ blk,
    const LaneExtConst<bits>& lc,
    const float2 (&a01)[M],
    const float2 (&a89)[M],
    float (&acc0)[M],
    float (&acc1)[M]
)
{
    u32 w0, w1, w2, w3, w4, w5, w6, w7;
    ext8_fast<bits>(blk, lc, w0, w1, w2, w3, w4, w5, w6, w7);
    const float f0 = mul1_w_fp32(w0);
    const float f1 = mul1_w_fp32(w1);
    const float f2 = mul1_w_fp32(w2);
    const float f3 = mul1_w_fp32(w3);
    const float f4 = mul1_w_fp32(w4);
    const float f5 = mul1_w_fp32(w5);
    const float f6 = mul1_w_fp32(w6);
    const float f7 = mul1_w_fp32(w7);
    RTC_UNROLL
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
RTC_INLINE void gemv_pair_accum_m
(
    const u32* __restrict__ bp,
    size_t row_stride,
    const float* __restrict__ sh_ah,
    int row_stride_ah,
    u32* __restrict__ sb,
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
            rtc_cp_async_16(sb + (kb % D_PIPE) * PAIRWORDS + lane * 4, bp + (size_t) kb * row_stride + lane * 4);
        rtc_cp_async_commit();
    };
    RTC_UNROLL
    for (int r = 0; r < D_PIPE - 1; ++r) stage(r);

    RTC_UNROLL
    for (int m = 0; m < M; ++m)
    {
        ia0[m] = 0.0f; ia1[m] = 0.0f; ib0[m] = 0.0f; ib1[m] = 0.0f;
    }

    for (int kb = 0; kb < nrows; ++kb)
    {
        rtc_cp_async_wait<D_PIPE - 2>();
        rtc_syncwarp();
        stage(kb + D_PIPE - 1);

        float2 a01[M], a89[M];
        const int kb_off = (kb << 4) + c2;
        RTC_UNROLL
        for (int m = 0; m < M; ++m)
        {
            const float* arow = sh_ah + m * row_stride_ah + kb_off;
            a01[m] = *(const float2*) arow;
            a89[m] = *(const float2*) (arow + 8);
        }
        const u32* blkA = sb + (kb % D_PIPE) * PAIRWORDS;
        mul1_tile_step_m<bits, M>(blkA, lc, a01, a89, ia0, ia1);
        mul1_tile_step_m<bits, M>(blkA + TWORDS, lc, a01, a89, ib0, ib1);
    }

    RTC_UNROLL
    for (int m = 0; m < M; ++m)
    {
        ia0[m] += rtc_shfl_xor(ia0[m], 1); ia0[m] += rtc_shfl_xor(ia0[m], 2);
        ia1[m] += rtc_shfl_xor(ia1[m], 1); ia1[m] += rtc_shfl_xor(ia1[m], 2);
        ib0[m] += rtc_shfl_xor(ib0[m], 1); ib0[m] += rtc_shfl_xor(ib0[m], 2);
        ib1[m] += rtc_shfl_xor(ib1[m], 1); ib1[m] += rtc_shfl_xor(ib1[m], 2);
    }
}

template <int SHIFT>
RTC_INLINE void ext8_k1_imm
(
    u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7
)
{
    u32 v;
    if constexpr (SHIFT == 0) v = b;
    else v = rtc_funnelshift_r(b, a, SHIFT);
    w7 = v & 0xffffu;
    RTC_BFE16_IMM(w6, v, 1);
    RTC_BFE16_IMM(w5, v, 2);
    RTC_BFE16_IMM(w4, v, 3);
    RTC_BFE16_IMM(w3, v, 4);
    RTC_BFE16_IMM(w2, v, 5);
    RTC_BFE16_IMM(w1, v, 6);
    RTC_BFE16_IMM(w0, v, 7);
}

template <int SHIFT16>
RTC_INLINE void ext8_k2_imm
(
    u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7
)
{
    u32 v;
    if constexpr (SHIFT16) RTC_FSHF_IMM(v, b, a, 16);
    else v = b;
    w7 = v & 0xffffu;
    RTC_BFE16_IMM(w6, v, 2);
    RTC_BFE16_IMM(w5, v, 4);
    RTC_BFE16_IMM(w4, v, 6);
    RTC_BFE16_IMM(w3, v, 8);
    RTC_BFE16_IMM(w2, v, 10);
    RTC_BFE16_IMM(w1, v, 12);
    RTC_BFE16_IMM(w0, v, 14);
}

template <int S2>
RTC_INLINE void ext8_k3_imm
(
    u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7
)
{
    u32 t_hi, t_lo;
    if constexpr (S2 == 0) t_hi = b;
    else t_hi = rtc_funnelshift_r(b, a, S2);
    if constexpr (S2 + 12 >= 32) t_lo = a >> (S2 + 12 - 32);
    else t_lo = rtc_funnelshift_r(b, a, S2 + 12);
    w7 = t_hi & 0xffffu;
    RTC_BFE16_IMM(w6, t_hi, 3);
    RTC_BFE16_IMM(w5, t_hi, 6);
    RTC_BFE16_IMM(w4, t_hi, 9);
    w3 = t_lo & 0xffffu;
    RTC_BFE16_IMM(w2, t_lo, 3);
    RTC_BFE16_IMM(w1, t_lo, 6);
    RTC_BFE16_IMM(w0, t_lo, 9);
}

RTC_INLINE void ext8_k4_imm
(
    u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7
)
{
    u32 s;
    RTC_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    RTC_BFE16_IMM(w6, b, 4);
    RTC_BFE16_IMM(w5, b, 8);
    RTC_BFE16_IMM(w4, b, 12);
    RTC_BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    RTC_BFE16_IMM(w1, s, 4);
    RTC_BFE16_IMM(w0, s, 8);
}

RTC_INLINE void accum8_fp32
(
    u32 w0, u32 w1, u32 w2, u32 w3,
    u32 w4, u32 w5, u32 w6, u32 w7,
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
RTC_INLINE void gemv_4tile_accum
(
    const u32* __restrict__ B32,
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
    const u32* bp = B32 + (size_t) (kb0 + r_begin) * row_stride + (size_t) tile_base * TWORDS;
    const int prev_lane = (lane & 24) | ((lane + 7) & 7);

    float fa0 = 0.0f, fa1 = 0.0f;

    if constexpr (bits == 1)
    {
        const u32* bp1 = bp + lane;
        u32 r0 = r_begin < r_end ? rtc_ldcs_u32(bp1) : 0u;
        u32 r1 = (r_begin + 1) < r_end ? rtc_ldcs_u32(bp1 + row_stride) : 0u;
        for (int r = r_begin; r < r_end; ++r)
        {
            u32 r2 = (r + 2) < r_end ? rtc_ldcs_u32(bp1 + (size_t) (r - r_begin + 2) * row_stride) : 0u;
            u32 prev = rtc_shfl(r0, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            u32 w0, w1, w2, w3, w4, w5, w6, w7;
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
        uint2 r0 = r_begin < r_end ? rtc_ldcs_u2(bp2) : uint2{0u, 0u};
        uint2 r1 = (r_begin + 1) < r_end ? rtc_ldcs_u2(bp2 + stride2) : uint2{0u, 0u};
        for (int r = r_begin; r < r_end; ++r)
        {
            uint2 r2 = (r + 2) < r_end ? rtc_ldcs_u2(bp2 + (size_t) (r - r_begin + 2) * stride2) : uint2{0u, 0u};
            u32 prev = rtc_shfl(r0.y, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            u32 w0, w1, w2, w3, w4, w5, w6, w7;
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
        auto ld3 = [&] (int i, u32& a, u32& b, u32& c)
        {
            const u32* p = bp + (size_t) i * row_stride + 3 * lane;
            a = rtc_ldcs_u32(p);
            b = rtc_ldcs_u32(p + 1);
            c = rtc_ldcs_u32(p + 2);
        };
        u32 a0 = 0, b0 = 0, c0 = 0, a1 = 0, b1 = 0, c1 = 0;
        if (r_begin < r_end) ld3(0, a0, b0, c0);
        if (r_begin + 1 < r_end) ld3(1, a1, b1, c1);
        for (int r = r_begin; r < r_end; ++r)
        {
            u32 a2 = 0, b2 = 0, c2 = 0;
            if (r + 2 < r_end) ld3(r - r_begin + 2, a2, b2, c2);
            u32 prev = rtc_shfl(c0, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            u32 w0, w1, w2, w3, w4, w5, w6, w7;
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
        uint4 r0 = r_begin < r_end ? rtc_ldcs_u4(bp4) : uint4{0u, 0u, 0u, 0u};
        uint4 r1 = (r_begin + 1) < r_end ? rtc_ldcs_u4(bp4 + stride4) : uint4{0u, 0u, 0u, 0u};
        for (int r = r_begin; r < r_end; ++r)
        {
            uint4 r2 = (r + 2) < r_end ? rtc_ldcs_u4(bp4 + (size_t) (r - r_begin + 2) * stride4) : uint4{0u, 0u, 0u, 0u};
            u32 prev = rtc_shfl(r0.w, prev_lane);
            const float4* af4 = (const float4*) (sh_ah + (r << 4));
            u32 w0, w1, w2, w3, w4, w5, w6, w7;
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

RTC_INLINE float stage_input_had
(
    const rtc_half* __restrict__ A,
    const rtc_half* __restrict__ suh,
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
            const rtc_half4 av = *(const rtc_half4*) (A + base);
            v0 = rtc_h2_lo_f(av.x); v1 = rtc_h2_hi_f(av.x);
            v2 = rtc_h2_lo_f(av.y); v3 = rtc_h2_hi_f(av.y);
        }
        else
        {
            if (base + 0 < H_valid) v0 = rtc_h_to_f(A[base + 0]);
            if (base + 1 < H_valid) v1 = rtc_h_to_f(A[base + 1]);
            if (base + 2 < H_valid) v2 = rtc_h_to_f(A[base + 2]);
        }
        const rtc_half4 sv = *(const rtc_half4*) (suh + base);
        v0 *= rtc_h2_lo_f(sv.x); v1 *= rtc_h2_hi_f(sv.x);
        v2 *= rtc_h2_lo_f(sv.y); v3 *= rtc_h2_hi_f(sv.y);
        had128_reg(v0, v1, v2, v3, lane);
        local_sum += v0 + v1 + v2 + v3;
        *(float4*) (sh_ah + (ch << 7) + (lane << 2)) = float4{v0, v1, v2, v3};
    }
    RTC_UNROLL
    for (int o = 16; o > 0; o >>= 1)
        local_sum += rtc_shfl_xor(local_sum, o);
    if (lane == 0) sh_wsum[warp] = local_sum;
    __syncthreads();
    float total_sum = sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3];
    __syncthreads();
    return total_sum;
}

template <int M>
RTC_INLINE void stage_input_had_m
(
    const rtc_half* __restrict__ A,
    const rtc_half* __restrict__ suh,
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
    RTC_UNROLL
    for (int m = 0; m < M; ++m) local_sum[m] = 0.0f;

    for (int ch = warp; ch < nchunks; ch += 4)
    {
        const int base = (kc0 + ch) * 128 + (lane << 2);
        const rtc_half4 sv = *(const rtc_half4*) (suh + base);
        const float sf0 = rtc_h2_lo_f(sv.x), sf1 = rtc_h2_hi_f(sv.x);
        const float sf2 = rtc_h2_lo_f(sv.y), sf3 = rtc_h2_hi_f(sv.y);
        RTC_UNROLL
        for (int m = 0; m < M; ++m)
        {
            const rtc_half4 av = *(const rtc_half4*) (A + (size_t) m * size_k + base);
            float v0 = rtc_h2_lo_f(av.x) * sf0;
            float v1 = rtc_h2_hi_f(av.x) * sf1;
            float v2 = rtc_h2_lo_f(av.y) * sf2;
            float v3 = rtc_h2_hi_f(av.y) * sf3;
            had128_reg(v0, v1, v2, v3, lane);
            local_sum[m] += v0 + v1 + v2 + v3;
            *(float4*) (sh_ah + m * row_stride_ah + (ch << 7) + (lane << 2)) = float4{v0, v1, v2, v3};
        }
    }
    RTC_UNROLL
    for (int m = 0; m < M; ++m)
    {
        RTC_UNROLL
        for (int o = 16; o > 0; o >>= 1)
            local_sum[m] += rtc_shfl_xor(local_sum[m], o);
        if (lane == 0) sh_wsum[m * 4 + warp] = local_sum[m];
    }
    __syncthreads();
    RTC_UNROLL
    for (int m = 0; m < M; ++m)
        sum_a[m] = sh_wsum[m * 4 + 0] + sh_wsum[m * 4 + 1] + sh_wsum[m * 4 + 2] + sh_wsum[m * 4 + 3];
    __syncthreads();
}

template <bool c_fp32>
RTC_INLINE void store_had128_out
(
    const float* __restrict__ sh_vals,
    const rtc_half* __restrict__ svh,
    void* __restrict__ C,
    int base,
    int lane
)
{
    float4 v = *(const float4*) (sh_vals + lane * 4);
    had128_reg(v.x, v.y, v.z, v.w, lane);
    const rtc_half4 sv = *(const rtc_half4*) (svh + base);
    v.x *= rtc_h2_lo_f(sv.x); v.y *= rtc_h2_hi_f(sv.x);
    v.z *= rtc_h2_lo_f(sv.y); v.w *= rtc_h2_hi_f(sv.y);
    if constexpr (c_fp32)
    {
        *(float4*) (((float*) C) + base) = v;
    }
    else
    {
        rtc_half4 out;
        out.x = rtc_f2_to_h2(v.x, v.y);
        out.y = rtc_f2_to_h2(v.z, v.w);
        *(rtc_half4*) (((rtc_half*) C) + base) = out;
    }
}

template <int M>
RTC_INLINE void epilogue_had128_conv1d
(
    float* __restrict__ sh_ah,
    const rtc_half* __restrict__ svh,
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
        const rtc_half4 sv = *(const rtc_half4*) (svh + base);
        v.x *= rtc_h2_lo_f(sv.x); v.y *= rtc_h2_hi_f(sv.x);
        v.z *= rtc_h2_lo_f(sv.y); v.w *= rtc_h2_hi_f(sv.y);
        *(float4*) (sh_ah + warp * 128 + lane * 4) = v;
    }
    __syncthreads();

    const int d = conv_off + local_nb128 * 128 + tid;
    const u16* w_d = ((const u16*) conv_weight) + (size_t) d * conv_K;
    const float bias_d = conv_bias ? rtc_bf16_to_f(((const u16*) conv_bias)[d]) : 0.0f;
    u16* out_bf = (u16*) conv_out;

    if (conv_K == 4)
    {
        uint2 wv = *(const uint2*) w_d;
        const float w0 = rtc_bf16_to_f((u16) (wv.x & 0xffffu));
        const float w1 = rtc_bf16_to_f((u16) (wv.x >> 16));
        const float w2 = rtc_bf16_to_f((u16) (wv.y & 0xffffu));
        const float w3 = rtc_bf16_to_f((u16) (wv.y >> 16));

        if (conv_bsz == 1)
        {
            const int slot = conv_slots ? conv_slots[0] : 0;
            u16* state_d = ((u16*) conv_state) + ((size_t) slot * conv_dim + d) * conv_state_size;
            const float os0 = rtc_bf16_to_f(state_d[0]);
            const float os1 = rtc_bf16_to_f(state_d[1]);
            const float os2 = rtc_bf16_to_f(state_d[2]);
            const float os3 = rtc_bf16_to_f(state_d[3]);
            float x0 = os1, x1 = os2, x2 = os3;
            RTC_UNROLL
            for (int m = 0; m < M; ++m)
            {
                const float x3 = sh_ah[m * 128 + tid];
                float acc = fmaf(w3, x3, fmaf(w2, x2, fmaf(w1, x1, fmaf(w0, x0, bias_d))));
                acc *= 1.0f / (1.0f + __expf(-acc));
                out_bf[(size_t) m * conv_dim + d] = rtc_f_to_bf16(acc);
                x0 = x1; x1 = x2; x2 = x3;
            }
            const float os[4] = { os0, os1, os2, os3 };
            if (!conv_history)
            {
                RTC_UNROLL
                for (int k = 0; k < 4; ++k)
                {
                    int src_t = M + k;
                    float v = (src_t < 4) ? os[src_t] : sh_ah[(src_t - 4) * 128 + tid];
                    state_d[k] = rtc_f_to_bf16(v);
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
                    state_d[dst_start + j] = rtc_f_to_bf16(v);
                }
            }
        }
        else
        {
            RTC_UNROLL
            for (int b = 0; b < M; ++b)
            {
                const int slot = conv_slots ? conv_slots[b] : b;
                u16* state_d = ((u16*) conv_state) + ((size_t) slot * conv_dim + d) * conv_state_size;
                const float os0 = rtc_bf16_to_f(state_d[0]);
                const float os1 = rtc_bf16_to_f(state_d[1]);
                const float os2 = rtc_bf16_to_f(state_d[2]);
                const float os3 = rtc_bf16_to_f(state_d[3]);
                const float x3 = sh_ah[b * 128 + tid];
                float acc = fmaf(w3, x3, fmaf(w2, os3, fmaf(w1, os2, fmaf(w0, os1, bias_d))));
                acc *= 1.0f / (1.0f + __expf(-acc));
                out_bf[(size_t) b * conv_dim + d] = rtc_f_to_bf16(acc);
                if (!conv_history)
                {
                    state_d[0] = rtc_f_to_bf16(os1);
                    state_d[1] = rtc_f_to_bf16(os2);
                    state_d[2] = rtc_f_to_bf16(os3);
                    state_d[3] = rtc_f_to_bf16(x3);
                }
                else
                {
                    const float vals[5] = { os0, os1, os2, os3, x3 };
                    const int write_size = conv_state_size < 5 ? conv_state_size : 5;
                    const int dst_start = conv_state_size - write_size;
                    const int src_start = 5 - write_size;
                    for (int j = 0; j < write_size; ++j)
                        state_d[dst_start + j] = rtc_f_to_bf16(vals[src_start + j]);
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
        const int seqlen = (conv_bsz == 1) ? M : 1;
        for (int b = 0; b < conv_bsz; ++b)
        {
            const int slot = conv_slots ? conv_slots[b] : b;
            u16* state_d = ((u16*) conv_state) + ((size_t) slot * conv_dim + d) * conv_state_size;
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
                win[last] = sh_ah[row * 128 + tid];
                float acc = bias_d;
                RTC_UNROLL
                for (int k = 0; k < MAX_K; ++k)
                    if (k < conv_K) acc = fmaf(w[k], win[k], acc);
                acc *= 1.0f / (1.0f + __expf(-acc));
                out_bf[(size_t) row * conv_dim + d] = rtc_f_to_bf16(acc);
                RTC_UNROLL
                for (int k = 0; k < MAX_K - 1; ++k)
                    if (k < conv_K - 1) win[k] = win[k + 1];
            }
            if (!conv_history)
            {
                for (int k = 0; k < conv_K; ++k)
                {
                    int src_t = seqlen + k;
                    float v = (src_t < conv_K) ? os[src_t] : sh_ah[(b * seqlen + src_t - conv_K) * 128 + tid];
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
                    float v = (src_t < conv_K) ? os[src_t] : sh_ah[(b * seqlen + src_t - conv_K) * 128 + tid];
                    state_d[dst_start + j] = rtc_f_to_bf16(v);
                }
            }
        }
    }
}

RTC_INLINE float act_gate_fp32(int act, bool gated, float g, float u, float limit, float limit2)
{
    if (act == MOE_COOP_ACT_SILU_OAI)
    {
        if (limit != 0.0f)
        {
            g = fminf(g, limit);
            u = fminf(rtc_fmaxf(u, -limit), limit);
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
    else if (act == MOE_COOP_ACT_SILU) x = g * __fdividef(1.0f, 1.0f + __expf(-g));
    else if (act == MOE_COOP_ACT_GELU)
    {
        const float c = 0.797884560803f;
        float t = c * (g + 0.044715f * g * g * g);
        x = 0.5f * g * (1.0f + rtc_tanh_approx(t));
    }
    else
    {
        float r = rtc_fmaxf(0.0f, g);
        x = r * r;
    }
    if (limit != 0.0f)
    {
        u = fminf(rtc_fmaxf(u, -limit), limit);
        x = fminf(x, limit);
    }
    return x * u;
}

RTC_INLINE bool slot0_resolve(const MoeCoopFp32Args& p, int& local, float& w)
{
    i64 e = p.sel[0];
    w = rtc_h_to_f(((const rtc_half*) p.rw)[0]);
    bool ok = w != 0.0f;
    if (p.min_expert >= 0)
    {
        ok = ok && e >= p.min_expert && e < p.max_expert;
        e -= p.min_expert;
    }
    local = ok ? (int) e : 0;
    return ok;
}

}  // namespace exl3_gemv_fp32_rtc_ns

using namespace exl3_gemv_fp32_rtc_ns;

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(THREADS)
void exl3_gemv_fp32_rtc
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    void* __restrict__ C,
    const rtc_half* __restrict__ suh,
    rtc_half* __restrict__ A_had,
    const rtc_half* __restrict__ svh,
    int* __restrict__ ws,
    int size_k,
    int size_n,
    int ksplit
)
{
    (void) A_had;
    constexpr int bits = BITS;
    constexpr int M = M_ROWS;
    constexpr bool c_fp32 = (C_FP32 != 0);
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

    extern __shared__ u32 smem[];
    float* sh_ah = (float*) smem;

    if constexpr (M == 1)
    {
        u32* sh_extra = smem + max_kc * 128;
        const float sum_a = stage_input_had(A, suh, sh_ah, (float*) sh_extra, kc0, nchunks, 0, warp, lane);
        const float aff = K_RESID * sum_a;
        const size_t row_stride = (size_t) (size_n >> 4) * TWORDS;

        if constexpr (bits <= 4)
        {
            float* sh_red = (float*) sh_extra;
            gemv_4tile_accum<bits>((const u32*) B, row_stride, sh_ah, sh_red, kb0, nrows, nb128, warp, lane);
            __syncthreads();
            const float val = fmaf(K_INV, sh_red[tid] + sh_red[128 + tid], aff);
            if (ksplit == 1)
            {
                sh_ah[tid] = val;
                __syncthreads();
                if (warp == 0) store_had128_out<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
                return;
            }
            int* counters = ws;
            float* partials = (float*) (ws + COUNTERS_CAP);
            partials[(size_t) slice * size_n + nb128 * 128 + tid] = val;
            rtc_threadfence();
            __syncthreads();
            if (tid == 0) ((int*) sh_ah)[0] = (rtc_atomic_add_i32(&counters[nb128], 1) == ksplit - 1) ? 1 : 0;
            __syncthreads();
            const int is_last = ((int*) sh_ah)[0];
            __syncthreads();
            if (is_last)
            {
                float s = 0.0f;
                const int col = nb128 * 128 + tid;
                for (int sl = 0; sl < ksplit; ++sl)
                    s += rtc_ldcg_f32(partials + (size_t) sl * size_n + col);
                sh_ah[tid] = s;
                __syncthreads();
                if (warp == 0)
                {
                    store_had128_out<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
                    if (lane == 0) counters[nb128] = 0;
                }
            }
        }
        else
        {
            const int nbp = nb128 * 4 + warp;
            const u32* bp = ((const u32*) B) + (size_t) kb0 * row_stride + (size_t) nbp * PAIRWORDS;
            u32* sb = sh_extra + warp * (D_PIPE * PAIRWORDS);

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
                if (warp == 0) store_had128_out<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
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
            rtc_threadfence();
            __syncthreads();
            if (tid == 0) ((int*) sh_ah)[0] = (rtc_atomic_add_i32(&counters[nb128], 1) == ksplit - 1) ? 1 : 0;
            __syncthreads();
            const int is_last = ((int*) sh_ah)[0];
            __syncthreads();
            if (is_last)
            {
                float s = 0.0f;
                const int col = nb128 * 128 + tid;
                for (int sl = 0; sl < ksplit; ++sl)
                    s += rtc_ldcg_f32(partials + (size_t) sl * size_n + col);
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
    else
    {
        const int row_stride_ah = max_kc * 128;
        u32* sh_extra = smem + M * row_stride_ah;

        float sum_a[M];
        stage_input_had_m<M>(A, suh, sh_ah, (float*) sh_extra, size_k, kc0, nchunks, row_stride_ah, warp, lane, sum_a);
        float aff[M];
        RTC_UNROLL
        for (int m = 0; m < M; ++m) aff[m] = K_RESID * sum_a[m];

        const size_t row_stride = (size_t) (size_n >> 4) * TWORDS;
        const int nbp = nb128 * 4 + warp;
        const u32* bp = ((const u32*) B) + (size_t) kb0 * row_stride + (size_t) nbp * PAIRWORDS;
        u32* sb = sh_extra + warp * (D_PIPE * PAIRWORDS);

        float ia0[M], ia1[M], ib0[M], ib1[M];
        gemv_pair_accum_m<bits, M>(bp, row_stride, sh_ah, row_stride_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

        if (ksplit == 1)
        {
            __syncthreads();
            if ((lane & 3) == 0)
            {
                const int cA = warp * 32 + (lane >> 2);
                RTC_UNROLL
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
                    : (void*) (((rtc_half*) C) + (size_t) warp * size_n);
                store_had128_out<c_fp32>(sh_ah + warp * 128, svh, C_row, nb128 * 128 + lane * 4, lane);
            }
            return;
        }

        int* counters = ws;
        float* partials = (float*) (ws + COUNTERS_CAP);
        if ((lane & 3) == 0)
        {
            const int nA = (nbp * 2) * 16 + (lane >> 2);
            RTC_UNROLL
            for (int m = 0; m < M; ++m)
            {
                float* p = partials + ((size_t) slice * M + m) * size_n;
                p[nA]      = fmaf(K_INV, ia0[m], aff[m]);
                p[nA + 8]  = fmaf(K_INV, ia1[m], aff[m]);
                p[nA + 16] = fmaf(K_INV, ib0[m], aff[m]);
                p[nA + 24] = fmaf(K_INV, ib1[m], aff[m]);
            }
        }
        rtc_threadfence();
        __syncthreads();
        if (tid == 0) ((int*) sh_ah)[0] = (rtc_atomic_add_i32(&counters[nb128], 1) == ksplit - 1) ? 1 : 0;
        __syncthreads();
        const int is_last = ((int*) sh_ah)[0];
        __syncthreads();
        if (is_last)
        {
            const int col = nb128 * 128 + tid;
            RTC_UNROLL
            for (int m = 0; m < M; ++m)
            {
                float s = 0.0f;
                for (int sl = 0; sl < ksplit; ++sl)
                    s += rtc_ldcg_f32(partials + ((size_t) sl * M + m) * size_n + col);
                sh_ah[m * 128 + tid] = s;
            }
            __syncthreads();
            if (warp < M)
            {
                void* C_row = c_fp32
                    ? (void*) (((float*) C) + (size_t) warp * size_n)
                    : (void*) (((rtc_half*) C) + (size_t) warp * size_n);
                store_had128_out<c_fp32>(sh_ah + warp * 128, svh, C_row, nb128 * 128 + lane * 4, lane);
            }
            if (tid == 0) counters[nb128] = 0;
        }
    }
}

#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(THREADS)
void exl3_mgemm_fp32_rtc
(
    const rtc_half* __restrict__ A,
    void* __restrict__ C,
    const i64* __restrict__ indices,
    const rtc_half* __restrict__ weights,
    const u64* __restrict__ B_list,
    const u64* __restrict__ suh_list,
    const u64* __restrict__ svh_list,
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
    const int* __restrict__ conv_col_off_list,
    void* __restrict__ conv_state,
    const int* __restrict__ conv_slots,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    void* __restrict__ conv_out,
    int conv_dim,
    int conv_state_size,
    int conv_K,
    int conv_bsz,
    int conv_history
)
{
    (void) indices;
    (void) weights;
    constexpr int bits = BITS;
    constexpr int M = M_ROWS;
    constexpr bool c_fp32 = (C_FP32 != 0);
    constexpr bool fuse_conv = (FUSE_CONV != 0);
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
    const rtc_half* A_mat = A;
    if (bszm_in > 1)
    {
        const int in_idx = had_src_list ? had_src_list[bszm_out + src_idx] : mat_idx;
        A_mat = A + (size_t) in_idx * M * size_k;
    }
    const u16* B = (const u16*) B_list[mat_idx];
    const rtc_half* suh = (const rtc_half*) suh_list[src_idx];
    const rtc_half* svh = (const rtc_half*) svh_list[mat_idx];
    void* C_out;
    if (C_list) C_out = C_list[mat_idx];
    else if constexpr (c_fp32) C_out = (void*) (((float*) C) + (size_t) mat_idx * M * size_n);
    else                       C_out = (void*) (((rtc_half*) C) + (size_t) mat_idx * M * size_n);

    extern __shared__ u32 smem[];
    float* sh_ah = (float*) smem;

    if constexpr (M == 1)
    {
        u32* sh_extra = smem + max_kc * 128;
        const float sum_a = stage_input_had(A_mat, suh, sh_ah, (float*) sh_extra, kc0, nchunks, 0, warp, lane);
        const float aff = K_RESID * sum_a;
        const size_t row_stride = (size_t) (n_stride >> 4) * TWORDS;

        auto finish_m1 = [&] ()
        {
            if constexpr (fuse_conv)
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
            gemv_4tile_accum<bits>((const u32*) B, row_stride, sh_ah, sh_red, kb0, nrows, local_nb128, warp, lane);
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
            rtc_threadfence();
            __syncthreads();
            if (tid == 0) ((int*) sh_ah)[0] = (rtc_atomic_add_i32(&counters[g_nb128], 1) == ksplit - 1) ? 1 : 0;
            __syncthreads();
            const int is_last = ((int*) sh_ah)[0];
            __syncthreads();
            if (is_last)
            {
                float s = 0.0f;
                const int g_col = g_nb128 * 128 + tid;
                for (int sl = 0; sl < ksplit; ++sl)
                    s += rtc_ldcg_f32(partials + (size_t) sl * total_n + g_col);
                sh_ah[tid] = s;
                __syncthreads();
                finish_m1();
                if (tid == 0) counters[g_nb128] = 0;
            }
        }
        else
        {
            const int local_nbp = local_nb128 * 4 + warp;
            const u32* bp = ((const u32*) B) + (size_t) kb0 * row_stride + (size_t) local_nbp * PAIRWORDS;
            u32* sb = sh_extra + warp * (D_PIPE * PAIRWORDS);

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
            rtc_threadfence();
            __syncthreads();
            if (tid == 0) ((int*) sh_ah)[0] = (rtc_atomic_add_i32(&counters[g_nb128], 1) == ksplit - 1) ? 1 : 0;
            __syncthreads();
            const int is_last = ((int*) sh_ah)[0];
            __syncthreads();
            if (is_last)
            {
                float s = 0.0f;
                const int g_col = g_nb128 * 128 + tid;
                for (int sl = 0; sl < ksplit; ++sl)
                    s += rtc_ldcg_f32(partials + (size_t) sl * total_n + g_col);
                sh_ah[tid] = s;
                __syncthreads();
                finish_m1();
                if (tid == 0) counters[g_nb128] = 0;
            }
        }
    }
    else
    {
        const int row_stride_ah = max_kc * 128;
        u32* sh_extra = smem + M * row_stride_ah;

        float sum_a[M];
        stage_input_had_m<M>(A_mat, suh, sh_ah, (float*) sh_extra, size_k, kc0, nchunks, row_stride_ah, warp, lane, sum_a);
        float aff[M];
        RTC_UNROLL
        for (int m = 0; m < M; ++m) aff[m] = K_RESID * sum_a[m];

        const size_t row_stride = (size_t) (n_stride >> 4) * TWORDS;
        const int local_nbp = local_nb128 * 4 + warp;
        const u32* bp = ((const u32*) B) + (size_t) kb0 * row_stride + (size_t) local_nbp * PAIRWORDS;
        u32* sb = sh_extra + warp * (D_PIPE * PAIRWORDS);

        float ia0[M], ia1[M], ib0[M], ib1[M];
        gemv_pair_accum_m<bits, M>(bp, row_stride, sh_ah, row_stride_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

        auto finish_m = [&] ()
        {
            if constexpr (fuse_conv)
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
                    : (void*) (((rtc_half*) C_out) + (size_t) warp * n_stride);
                store_had128_out<c_fp32>(sh_ah + warp * 128, svh, C_row, local_nb128 * 128 + lane * 4, lane);
            }
        };

        if (ksplit == 1)
        {
            __syncthreads();
            if ((lane & 3) == 0)
            {
                const int cA = warp * 32 + (lane >> 2);
                RTC_UNROLL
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
            RTC_UNROLL
            for (int m = 0; m < M; ++m)
            {
                float* p = partials + ((size_t) k_slice * M + m) * total_n;
                p[g_col]      = fmaf(K_INV, ia0[m], aff[m]);
                p[g_col + 8]  = fmaf(K_INV, ia1[m], aff[m]);
                p[g_col + 16] = fmaf(K_INV, ib0[m], aff[m]);
                p[g_col + 24] = fmaf(K_INV, ib1[m], aff[m]);
            }
        }
        rtc_threadfence();
        __syncthreads();
        if (tid == 0) ((int*) sh_ah)[0] = (rtc_atomic_add_i32(&counters[g_nb128], 1) == ksplit - 1) ? 1 : 0;
        __syncthreads();
        const int is_last = ((int*) sh_ah)[0];
        __syncthreads();
        if (is_last)
        {
            const int g_col = g_nb128 * 128 + tid;
            RTC_UNROLL
            for (int m = 0; m < M; ++m)
            {
                float s = 0.0f;
                for (int sl = 0; sl < ksplit; ++sl)
                    s += rtc_ldcg_f32(partials + ((size_t) sl * M + m) * total_n + g_col);
                sh_ah[m * 128 + tid] = s;
            }
            __syncthreads();
            finish_m();
            if (tid == 0) counters[g_nb128] = 0;
        }
    }
}

#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(THREADS)
void exl3_moe_coop_fp32_a_rtc(const MoeCoopFp32Args p, int* __restrict__ ws, int ksplit)
{
    int local;
    float rw;
    if (!slot0_resolve(p, local, rw)) return;

    constexpr int bits = BITS;
    constexpr int TWORDS = 8 * bits;
    constexpr int PAIRWORDS = 2 * TWORDS;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool gated = p.gated != 0;
    const int nproj = gated ? 2 : 1;
    const int nb128_total = p.I >> 7;
    const int kchunks_total = p.Hi >> 7;

    const int item = blockIdx.x;
    const int is_up = gated ? (item & 1) : 1;
    const int rem = gated ? (item >> 1) : item;
    const int slice = rem / nb128_total;
    const int nb128 = rem % nb128_total;

    const int kc0 = (kchunks_total * slice) / ksplit;
    const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
    const int nchunks = kc1 - kc0;
    if (nchunks <= 0) return;

    const int kb0 = kc0 << 3;
    const int nrows = nchunks << 3;
    const int max_kc = (kchunks_total + ksplit - 1) / ksplit;

    const u16* B = (const u16*) (is_up ? p.u_trellis : p.g_trellis)[local];
    const rtc_half* suh = (const rtc_half*) (is_up ? p.u_suh : p.g_suh)[local];

    extern __shared__ u32 smem[];
    float* sh_ah = (float*) smem;
    u32* sh_b = smem + max_kc * 128;

    const float sum_a = stage_input_had((const rtc_half*) p.x, suh, sh_ah, (float*) sh_b, kc0, nchunks, p.H, warp, lane);
    const float aff = K_RESID * sum_a;

    const int nbp = nb128 * 4 + warp;
    const size_t row_stride = (size_t) (p.I >> 4) * TWORDS;
    const u32* bp = ((const u32*) B) + (size_t) kb0 * row_stride + (size_t) nbp * PAIRWORDS;
    u32* sb = sh_b + warp * (D_PIPE * PAIRWORDS);

    float ia0, ia1, ib0, ib1;
    gemv_pair_accum<bits>(bp, row_stride, sh_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

    int* counters = ws;
    float* partials = (float*) (ws + COUNTERS_CAP);
    if ((lane & 3) == 0)
    {
        const int nA = (nbp * 2) * 16 + (lane >> 2);
        const int slot_off = (gated ? (is_up * ksplit) : 0) + slice;
        float* dst = partials + (size_t) slot_off * p.I;
        dst[nA]      = fmaf(K_INV, ia0, aff);
        dst[nA + 8]  = fmaf(K_INV, ia1, aff);
        dst[nA + 16] = fmaf(K_INV, ib0, aff);
        dst[nA + 24] = fmaf(K_INV, ib1, aff);
    }
    rtc_threadfence();
    __syncthreads();
    if (tid == 0) ((int*) sh_ah)[0] = (rtc_atomic_add_i32(&counters[nb128], 1) == nproj * ksplit - 1) ? 1 : 0;
    __syncthreads();
    const int is_last = ((int*) sh_ah)[0];
    __syncthreads();
    if (is_last)
    {
        const int col = nb128 * 128 + tid;
        float sg = 0.0f, su = 0.0f;
        if (gated)
        {
            for (int sl = 0; sl < ksplit; ++sl)
            {
                sg += rtc_ldcg_f32(partials + (size_t) sl * p.I + col);
                su += rtc_ldcg_f32(partials + (size_t) (ksplit + sl) * p.I + col);
            }
        }
        else
        {
            for (int sl = 0; sl < ksplit; ++sl)
                su += rtc_ldcg_f32(partials + (size_t) sl * p.I + col);
        }
        float* sh_g = sh_ah;
        float* sh_u = (float*) sh_b;
        sh_g[tid] = sg;
        sh_u[tid] = su;
        __syncthreads();
        if (warp == 0)
        {
            const int base = nb128 * 128 + lane * 4;
            float4 u = *(const float4*) (sh_u + lane * 4);
            had128_reg(u.x, u.y, u.z, u.w, lane);
            {
                const rtc_half4 svu = *(const rtc_half4*) (((const rtc_half*) p.u_svh[local]) + base);
                u.x *= rtc_h2_lo_f(svu.x); u.y *= rtc_h2_hi_f(svu.x);
                u.z *= rtc_h2_lo_f(svu.y); u.w *= rtc_h2_hi_f(svu.y);
                if (p.u_bias)
                {
                    const rtc_half4 bu = *(const rtc_half4*) (((const rtc_half*) p.u_bias[local]) + base);
                    u.x += rtc_h2_lo_f(bu.x); u.y += rtc_h2_hi_f(bu.x);
                    u.z += rtc_h2_lo_f(bu.y); u.w += rtc_h2_hi_f(bu.y);
                }
            }
            float4 g = u;
            if (gated)
            {
                g = *(const float4*) (sh_g + lane * 4);
                had128_reg(g.x, g.y, g.z, g.w, lane);
                const rtc_half4 svg = *(const rtc_half4*) (((const rtc_half*) p.g_svh[local]) + base);
                g.x *= rtc_h2_lo_f(svg.x); g.y *= rtc_h2_hi_f(svg.x);
                g.z *= rtc_h2_lo_f(svg.y); g.w *= rtc_h2_hi_f(svg.y);
                if (p.g_bias)
                {
                    const rtc_half4 bg = *(const rtc_half4*) (((const rtc_half*) p.g_bias[local]) + base);
                    g.x += rtc_h2_lo_f(bg.x); g.y += rtc_h2_hi_f(bg.x);
                    g.z += rtc_h2_lo_f(bg.y); g.w += rtc_h2_hi_f(bg.y);
                }
            }
            float a0 = act_gate_fp32(p.act, gated, g.x, u.x, p.act_limit, p.act_limit2);
            float a1 = act_gate_fp32(p.act, gated, g.y, u.y, p.act_limit, p.act_limit2);
            float a2 = act_gate_fp32(p.act, gated, g.z, u.z, p.act_limit, p.act_limit2);
            float a3 = act_gate_fp32(p.act, gated, g.w, u.w, p.act_limit, p.act_limit2);
            const rtc_half4 dsv = *(const rtc_half4*) (((const rtc_half*) p.d_suh[local]) + base);
            a0 *= rtc_h2_lo_f(dsv.x); a1 *= rtc_h2_hi_f(dsv.x);
            a2 *= rtc_h2_lo_f(dsv.y); a3 *= rtc_h2_hi_f(dsv.y);
            had128_reg(a0, a1, a2, a3, lane);
            rtc_half4 outh;
            outh.x = rtc_f2_to_h2(a0, a1);
            outh.y = rtc_f2_to_h2(a2, a3);
            *(rtc_half4*) (((rtc_half*) p.act_out) + base) = outh;
            if (lane == 0) counters[nb128] = 0;
        }
    }
}

#elif KERNEL_KIND == 3

extern "C" __global__ __launch_bounds__(THREADS)
void exl3_moe_coop_fp32_b_rtc(const MoeCoopFp32Args p, int* __restrict__ ws, int ksplit)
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

    constexpr int bits = BITS;
    constexpr int TWORDS = 8 * bits;
    constexpr int PAIRWORDS = 2 * TWORDS;
    const int rows_total = p.I >> 4;
    const int kb0 = (rows_total * slice) / ksplit;
    const int kb1 = (rows_total * (slice + 1)) / ksplit;
    const int nrows = kb1 - kb0;
    if (nrows <= 0) return;

    const int sh_ah_words = RTC_MAX(128, ((rows_total + ksplit - 1) / ksplit) * 16);
    extern __shared__ u32 smem[];
    float* sh_ah = (float*) smem;
    u32* sh_b = smem + sh_ah_words;
    float* sh_wsum = (float*) sh_b;

    const int nel = nrows << 4;
    const rtc_half* act_out_h = (const rtc_half*) p.act_out;
    float local_sum = 0.0f;
    for (int i = tid; i < nel; i += THREADS)
    {
        float v = rtc_h_to_f(act_out_h[(kb0 << 4) + i]);
        sh_ah[i] = v;
        local_sum += v;
    }
    RTC_UNROLL
    for (int o = 16; o > 0; o >>= 1)
        local_sum += rtc_shfl_xor(local_sum, o);
    if (lane == 0) sh_wsum[warp] = local_sum;
    __syncthreads();
    const float sum_a = sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3];
    __syncthreads();
    const float aff = K_RESID * sum_a;

    const u16* B_d = (const u16*) p.d_trellis[local];
    const int nbp = nb128 * 4 + warp;
    const size_t row_stride = (size_t) (p.Ho >> 4) * TWORDS;
    const u32* bp = ((const u32*) B_d) + (size_t) kb0 * row_stride + (size_t) nbp * PAIRWORDS;
    u32* sb = sh_b + warp * (D_PIPE * PAIRWORDS);

    float ia0, ia1, ib0, ib1;
    gemv_pair_accum<bits>(bp, row_stride, sh_ah, sb, nrows, lane, ia0, ia1, ib0, ib1);

    auto finish_chunk = [&] ()
    {
        if (warp == 0)
        {
            const int base = nb128 * 128 + lane * 4;
            float4 v = *(const float4*) (sh_ah + lane * 4);
            had128_reg(v.x, v.y, v.z, v.w, lane);
            const rtc_half4 sv = *(const rtc_half4*) (((const rtc_half*) p.d_svh[local]) + base);
            v.x *= rtc_h2_lo_f(sv.x); v.y *= rtc_h2_hi_f(sv.x);
            v.z *= rtc_h2_lo_f(sv.y); v.w *= rtc_h2_hi_f(sv.y);
            if (p.d_bias)
            {
                const rtc_half4 bd = *(const rtc_half4*) (((const rtc_half*) p.d_bias[local]) + base);
                v.x += rtc_h2_lo_f(bd.x); v.y += rtc_h2_hi_f(bd.x);
                v.z += rtc_h2_lo_f(bd.y); v.w += rtc_h2_hi_f(bd.y);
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
    rtc_threadfence();
    __syncthreads();
    if (tid == 0) ((int*) sh_ah)[0] = (rtc_atomic_add_i32(&counters[nb128], 1) == ksplit - 1) ? 1 : 0;
    __syncthreads();
    const int is_last = ((int*) sh_ah)[0];
    __syncthreads();
    if (is_last)
    {
        float s = 0.0f;
        const int col = nb128 * 128 + tid;
        for (int sl = 0; sl < ksplit; ++sl)
            s += rtc_ldcg_f32(partials + (size_t) sl * p.Ho + col);
        sh_ah[tid] = s;
        __syncthreads();
        finish_chunk();
        if (tid == 0) counters[nb128] = 0;
    }
}

#endif
