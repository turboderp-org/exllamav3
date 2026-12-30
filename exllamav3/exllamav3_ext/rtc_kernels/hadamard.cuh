// NVRTC / hipRTC 128-element Hadamard transform & fused int8 quant/dequant kernels
// (ported from quant/hadamard.cu). Zero system headers.
//
// Compile-time macros:
//   KERNEL_KIND:
//     0  = had_r_128_mma_rtc                  (K_PRE, K_POST, K_EVEN, K_WARPS)
//     1  = had_r_128_dual_mma_rtc             (K_PRE, K_POST, K_EVEN, K_WARPS)
//     2  = had_r_128_batch_mma_rtc            (K_PRE, K_POST, K_WARPS)
//     3  = had_r_128_simt_rtc                 (K_FP32, K_PRE, K_POST, K_WARPS)
//     4  = had_r_128_dual_simt_rtc            (K_FP32, K_PRE, K_POST, K_WARPS)
//     5  = had_r_128_batch_simt_rtc           (K_FP32, K_PRE, K_POST, K_WARPS)
//     6  = had_r_128_quant_int8_smem_mma_rtc  (K_PRE)
//     7  = had_r_128_quant_int8_smem_simt_rtc (K_PRE)
//     8  = quant_rows_int8_rtc                ()
//     9  = act_mul_had_r_128_quant_int8_smem_rtc (K_ACT, K_FP32, K_PRE)
//     10 = act_mul_had_r_128_tmp_rtc          (K_ACT, K_FP32, K_PRE)
//     11 = had_r_128_dequant_int32_rtc        (K_OUT_FP32, K_POST, K_WARPS)

#include "rtc_hadamard.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 3
#endif
#ifndef K_PRE
#define K_PRE 0
#endif
#ifndef K_POST
#define K_POST 0
#endif
#ifndef K_EVEN
#define K_EVEN 1
#endif
#ifndef K_WARPS
#define K_WARPS 8
#endif
#ifndef K_FP32
#define K_FP32 0
#endif
#ifndef K_ACT
#define K_ACT 0
#endif
#ifndef K_OUT_FP32
#define K_OUT_FP32 0
#endif

// ============================================================================================
// RDNA3 / RDNA4 wave32 WMMA helpers (shared by KERNEL_KIND 0, 1, 2, 6 on ROCm)
// ============================================================================================

#if RTC_ROCM && (defined(__GFX11__) || defined(__GFX12__))
using had_rdna_half8_t  = _Float16 __attribute__((ext_vector_type(8)));
using had_rdna_half16_t = _Float16 __attribute__((ext_vector_type(16)));
using had_rdna_float8_t = float    __attribute__((ext_vector_type(8)));

#if defined(__GFX12__)
using had_rdna_frag_t = had_rdna_half8_t;
#else
using had_rdna_frag_t = had_rdna_half16_t;
#endif

RTC_INLINE had_rdna_frag_t had_rdna_make_h16_b(int lane)
{
    const u32 col = (u32) lane & 15u;
    had_rdna_frag_t b;
#if defined(__GFX12__)
    const u32 k0 = ((u32) lane & 16u) >> 1;
    RTC_UNROLL
    for (u32 k = 0; k < 8u; ++k)
        b[k] = (__popc(col & (k0 + k)) & 1u) ? (_Float16)(-0.25f) : (_Float16)(0.25f);
#else
    RTC_UNROLL
    for (u32 k = 0; k < 16u; ++k)
        b[k] = (__popc(col & k) & 1u) ? (_Float16)(-0.25f) : (_Float16)(0.25f);
#endif
    return b;
}

template <bool TrackAmax>
RTC_INLINE uint4 had_rdna_wmma_128_finish(
    had_rdna_float8_t c, float mma_scale, int lane, float& amax, bool valid)
{
    RTC_UNROLL
    for (int d = 1; d < 8; d <<= 1)
    {
        const float sign = (lane & d) ? -1.0f : 1.0f;
        RTC_UNROLL
        for (int i = 0; i < 8; ++i)
            c[i] = fmaf(c[i], sign, rtc_shfl_xor(c[i], d));
    }
    RTC_UNROLL
    for (int i = 0; i < 8; ++i) c[i] *= mma_scale;

    if constexpr (TrackAmax)
    {
        if (valid)
        {
            const float m0 = rtc_fmaxf(rtc_fmaxf(rtc_fabsf(c[0]), rtc_fabsf(c[1])),
                                       rtc_fmaxf(rtc_fabsf(c[2]), rtc_fabsf(c[3])));
            const float m1 = rtc_fmaxf(rtc_fmaxf(rtc_fabsf(c[4]), rtc_fabsf(c[5])),
                                       rtc_fmaxf(rtc_fabsf(c[6]), rtc_fabsf(c[7])));
            amax = rtc_fmaxf(amax, rtc_fmaxf(m0, m1));
        }
    }

    const u32 p0 = rtc_had_pack_h2(c[0], c[1]);
    const u32 p1 = rtc_had_pack_h2(c[2], c[3]);
    const u32 p2 = rtc_had_pack_h2(c[4], c[5]);
    const u32 p3 = rtc_had_pack_h2(c[6], c[7]);
#if defined(__GFX12__)
    return make_uint4(p0, p1, p2, p3);
#else
    const bool hi = (lane >= 16);
    const u32 keep0 = hi ? p2 : p0;
    const u32 keep1 = hi ? p3 : p1;
    const u32 send0 = hi ? p0 : p2;
    const u32 send1 = hi ? p1 : p3;
    const u32 peer0 = rtc_shfl_xor(send0, 16);
    const u32 peer1 = rtc_shfl_xor(send1, 16);
    const u32 ev0 = hi ? peer0 : keep0;
    const u32 ev1 = hi ? peer1 : keep1;
    const u32 od0 = hi ? keep0 : peer0;
    const u32 od1 = hi ? keep1 : peer1;
    return make_uint4(
        rtc_byte_perm(ev0, od0, 0x5410u),
        rtc_byte_perm(ev0, od0, 0x7632u),
        rtc_byte_perm(ev1, od1, 0x5410u),
        rtc_byte_perm(ev1, od1, 0x7632u));
#endif
}

template <bool TrackAmax>
RTC_INLINE uint4 had_rdna_wmma_128_step(
    uint4 raw0, uint4 raw1, had_rdna_frag_t h16_b, float mma_scale, int lane, float& amax, bool valid)
{
    had_rdna_float8_t c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(__GFX12__)
    had_rdna_half8_t a;
    *reinterpret_cast<uint4*>(&a) = raw0;
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(h16_b, a, c);
#else
    had_rdna_half16_t a;
    uint4* ap = reinterpret_cast<uint4*>(&a);
    ap[0] = raw0;
    ap[1] = raw1;
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h16_b, a, c);
#endif
    return had_rdna_wmma_128_finish<TrackAmax>(c, mma_scale, lane, amax, valid);
}
#endif

// ============================================================================================
// KERNEL_KIND 0: had_r_128_mma_rtc (CUDA sm_80+ MMA or ROCm gfx11/12 WMMA)
// ============================================================================================

#if KERNEL_KIND == 0

template <bool pre_scale, bool post_scale, bool even_blocks, int Warps>
RTC_INLINE void had_r_128_mma_body
(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    const uint4* __restrict__ scale_u4,
    const i64 num_vecs,
    const int blocks,
    const float mma_scale
)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const uint2 h0_ps = rtc_had_sylvester_mma_ps_128<true>(lane);
    const uint2 h1_ps = rtc_had_sylvester_mma_ps_128<false>(lane);

    constexpr int kILP = (Warps > 1) ? 2 : 1;
    const i64 base_tile = (i64) blockIdx.x * (Warps * kILP) + warp * kILP;
    const i64 total_tiles = (num_vecs + 1) >> 1;
    const i64 full_tiles = num_vecs >> 1;

    if constexpr (kILP == 2)
    {
        if (base_tile + 1 < full_tiles)
        {
            const i64 o0 = base_tile * 32 + lane;
            const i64 o1 = o0 + 32;
            uint4 r0 = x[o0];
            uint4 r1 = x[o1];
            uint4 s0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 s1 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (pre_scale || post_scale)
            {
                if constexpr (even_blocks)
                {
                    const int half_blocks = blocks >> 1;
                    const int c0 = (int) (base_tile % half_blocks);
                    const int c1 = (c0 + 1 < half_blocks) ? (c0 + 1) : 0;
                    s0 = scale_u4[(u64) c0 * 32 + lane];
                    s1 = scale_u4[(u64) c1 * 32 + lane];
                }
                else
                {
                    const int sub = lane >> 4;
                    const int sl = lane & 15;
                    const int b0 = (int) ((base_tile * 2 + sub) % blocks);
                    const int b1 = (int) (((base_tile + 1) * 2 + sub) % blocks);
                    s0 = scale_u4[(u64) b0 * 16 + sl];
                    s1 = scale_u4[(u64) b1 * 16 + sl];
                }
            }
            if constexpr (pre_scale)
            {
                r0 = rtc_had_mul_u4_h2(r0, s0);
                r1 = rtc_had_mul_u4_h2(r1, s1);
            }
            uint4 y0 = rtc_had_mma_128_tile(r0, h0_ps, h1_ps, mma_scale);
            uint4 y1 = rtc_had_mma_128_tile(r1, h0_ps, h1_ps, mma_scale);
            if constexpr (post_scale)
            {
                y0 = rtc_had_mul_u4_h2(y0, s0);
                y1 = rtc_had_mul_u4_h2(y1, s1);
            }
            out[o0] = y0;
            out[o1] = y1;
            return;
        }
    }

    RTC_UNROLL
    for (int t = 0; t < kILP; ++t)
    {
        const i64 tile = base_tile + t;
        if (tile >= total_tiles) break;
        const int sub = lane >> 4;
        const i64 vec_idx = tile * 2 + sub;
        const bool valid = vec_idx < num_vecs;
        const i64 off = tile * 32 + lane;
        uint4 raw = valid ? x[off] : make_uint4(0u, 0u, 0u, 0u);
        uint4 sc = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (pre_scale || post_scale)
        {
            if (valid)
            {
                if constexpr (even_blocks)
                {
                    const int c = (int) (tile % (blocks >> 1));
                    sc = scale_u4[(u64) c * 32 + lane];
                }
                else
                {
                    const int b = (int) (vec_idx % blocks);
                    sc = scale_u4[(u64) b * 16 + (lane & 15)];
                }
            }
        }
        if constexpr (pre_scale)
            raw = rtc_had_mul_u4_h2(raw, sc);
        uint4 res = rtc_had_mma_128_tile(raw, h0_ps, h1_ps, mma_scale);
        if constexpr (post_scale)
            res = rtc_had_mul_u4_h2(res, sc);
        if (valid)
            out[off] = res;
    }
#elif RTC_ROCM && (defined(__GFX11__) || defined(__GFX12__))
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const had_rdna_frag_t h16_b = had_rdna_make_h16_b(lane);

    constexpr int kILP = (Warps > 1) ? 2 : 1;
    const i64 base_tile = (i64) blockIdx.x * (Warps * kILP) + warp * kILP;
    const i64 total_tiles = (num_vecs + 1) >> 1;
    const int row16 = lane & 15;
    const int row8 = lane & 7;
    const int sub = (lane >> 3) & 1;
    const int col_half = lane >> 4;
    const int u4_lane = row16 * 2 + col_half;
    float dummy_amax = 0.0f;

    RTC_UNROLL
    for (int t = 0; t < kILP; ++t)
    {
        const i64 tile = base_tile + t;
        if (tile >= total_tiles) break;
        const i64 vec_idx = tile * 2 + sub;
        const bool valid = vec_idx < num_vecs;
        const i64 tile_base = tile * 32;

        uint4 raw0, raw1;
#if defined(__GFX12__)
        raw0 = valid ? x[tile_base + u4_lane] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = make_uint4(0u, 0u, 0u, 0u);
#else
        raw0 = valid ? x[tile_base + row16 * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = valid ? x[tile_base + row16 * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
#endif
        int b_col = 0;
        if constexpr (pre_scale || post_scale)
        {
            if (valid)
            {
                if constexpr (even_blocks)
                    b_col = (int) ((tile % (blocks >> 1)) * 2 + sub);
                else
                    b_col = (int) (vec_idx % blocks);
            }
        }
        if constexpr (pre_scale)
        {
            if (valid)
            {
#if defined(__GFX12__)
                raw0 = rtc_had_mul_u4_h2(raw0, scale_u4[(u64) b_col * 16 + row8 * 2 + col_half]);
#else
                raw0 = rtc_had_mul_u4_h2(raw0, scale_u4[(u64) b_col * 16 + row8 * 2 + 0]);
                raw1 = rtc_had_mul_u4_h2(raw1, scale_u4[(u64) b_col * 16 + row8 * 2 + 1]);
#endif
            }
        }
        uint4 res = had_rdna_wmma_128_step<false>(raw0, raw1, h16_b, mma_scale, lane, dummy_amax, valid);
        if constexpr (post_scale)
        {
            if (valid)
                res = rtc_had_mul_u4_h2(res, scale_u4[(u64) b_col * 16 + row8 * 2 + col_half]);
        }
        if (valid)
            out[tile_base + u4_lane] = res;
    }
#endif
}

extern "C" __global__ __launch_bounds__(K_WARPS * 32)
void had_r_128_mma_rtc
(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    const uint4* __restrict__ scale_u4,
    const i64 num_vecs,
    const int blocks,
    const float mma_scale
)
{
    had_r_128_mma_body<(K_PRE != 0), (K_POST != 0), (K_EVEN != 0), K_WARPS>(
        x, out, scale_u4, num_vecs, blocks, mma_scale);
}

// ============================================================================================
// KERNEL_KIND 1: had_r_128_dual_mma_rtc (CUDA sm_80+ MMA or ROCm gfx11/12 WMMA)
// ============================================================================================

#elif KERNEL_KIND == 1

template <bool pre_scale, bool post_scale, bool even_blocks, int Warps>
RTC_INLINE void had_r_128_dual_mma_body
(
    const uint4* __restrict__ x1,
    uint4* __restrict__ out1,
    const uint4* __restrict__ scale1_u4,
    const uint4* __restrict__ x2,
    uint4* __restrict__ out2,
    const uint4* __restrict__ scale2_u4,
    const i64 num_vecs,
    const int blocks,
    const float mma_scale
)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const i64 tile = (i64) blockIdx.x * Warps + warp;
    const i64 total_tiles = (num_vecs + 1) >> 1;
    if (tile >= total_tiles) return;

    const uint2 h0_ps = rtc_had_sylvester_mma_ps_128<true>(lane);
    const uint2 h1_ps = rtc_had_sylvester_mma_ps_128<false>(lane);
    const int sub = lane >> 4;
    const i64 vec_idx = tile * 2 + sub;
    const bool valid = vec_idx < num_vecs;
    const i64 off = tile * 32 + lane;

    uint4 r1 = valid ? x1[off] : make_uint4(0u, 0u, 0u, 0u);
    uint4 r2 = valid ? x2[off] : make_uint4(0u, 0u, 0u, 0u);
    uint4 s1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 s2 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (pre_scale || post_scale)
    {
        if (valid)
        {
            u64 soff;
            if constexpr (even_blocks)
                soff = (u64) (tile % (blocks >> 1)) * 32 + lane;
            else
                soff = (u64) (vec_idx % blocks) * 16 + (lane & 15);
            s1 = scale1_u4[soff];
            s2 = scale2_u4[soff];
        }
    }
    if constexpr (pre_scale)
    {
        r1 = rtc_had_mul_u4_h2(r1, s1);
        r2 = rtc_had_mul_u4_h2(r2, s2);
    }
    uint4 y1 = rtc_had_mma_128_tile(r1, h0_ps, h1_ps, mma_scale);
    uint4 y2 = rtc_had_mma_128_tile(r2, h0_ps, h1_ps, mma_scale);
    if constexpr (post_scale)
    {
        y1 = rtc_had_mul_u4_h2(y1, s1);
        y2 = rtc_had_mul_u4_h2(y2, s2);
    }
    if (valid)
    {
        out1[off] = y1;
        out2[off] = y2;
    }
#elif RTC_ROCM && (defined(__GFX11__) || defined(__GFX12__))
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const i64 tile = (i64) blockIdx.x * Warps + warp;
    const i64 total_tiles = (num_vecs + 1) >> 1;
    if (tile >= total_tiles) return;

    const had_rdna_frag_t h16_b = had_rdna_make_h16_b(lane);
    const int row16 = lane & 15;
    const int row8 = lane & 7;
    const int sub = (lane >> 3) & 1;
    const int col_half = lane >> 4;
    const int u4_lane = row16 * 2 + col_half;
    const i64 vec_idx = tile * 2 + sub;
    const bool valid = vec_idx < num_vecs;
    const i64 tile_base = tile * 32;
    float dummy_amax = 0.0f;

    uint4 r10, r11, r20, r21;
#if defined(__GFX12__)
    r10 = valid ? x1[tile_base + u4_lane] : make_uint4(0u, 0u, 0u, 0u);
    r20 = valid ? x2[tile_base + u4_lane] : make_uint4(0u, 0u, 0u, 0u);
    r11 = r21 = make_uint4(0u, 0u, 0u, 0u);
#else
    r10 = valid ? x1[tile_base + row16 * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
    r11 = valid ? x1[tile_base + row16 * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
    r20 = valid ? x2[tile_base + row16 * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
    r21 = valid ? x2[tile_base + row16 * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
#endif
    int b_col = 0;
    if constexpr (pre_scale || post_scale)
    {
        if (valid)
        {
            if constexpr (even_blocks)
                b_col = (int) ((tile % (blocks >> 1)) * 2 + sub);
            else
                b_col = (int) (vec_idx % blocks);
        }
    }
    if constexpr (pre_scale)
    {
        if (valid)
        {
#if defined(__GFX12__)
            r10 = rtc_had_mul_u4_h2(r10, scale1_u4[(u64) b_col * 16 + row8 * 2 + col_half]);
            r20 = rtc_had_mul_u4_h2(r20, scale2_u4[(u64) b_col * 16 + row8 * 2 + col_half]);
#else
            r10 = rtc_had_mul_u4_h2(r10, scale1_u4[(u64) b_col * 16 + row8 * 2 + 0]);
            r11 = rtc_had_mul_u4_h2(r11, scale1_u4[(u64) b_col * 16 + row8 * 2 + 1]);
            r20 = rtc_had_mul_u4_h2(r20, scale2_u4[(u64) b_col * 16 + row8 * 2 + 0]);
            r21 = rtc_had_mul_u4_h2(r21, scale2_u4[(u64) b_col * 16 + row8 * 2 + 1]);
#endif
        }
    }
    uint4 y1 = had_rdna_wmma_128_step<false>(r10, r11, h16_b, mma_scale, lane, dummy_amax, valid);
    uint4 y2 = had_rdna_wmma_128_step<false>(r20, r21, h16_b, mma_scale, lane, dummy_amax, valid);
    if constexpr (post_scale)
    {
        if (valid)
        {
            y1 = rtc_had_mul_u4_h2(y1, scale1_u4[(u64) b_col * 16 + row8 * 2 + col_half]);
            y2 = rtc_had_mul_u4_h2(y2, scale2_u4[(u64) b_col * 16 + row8 * 2 + col_half]);
        }
    }
    if (valid)
    {
        out1[tile_base + u4_lane] = y1;
        out2[tile_base + u4_lane] = y2;
    }
#endif
}

extern "C" __global__ __launch_bounds__(K_WARPS * 32)
void had_r_128_dual_mma_rtc
(
    const uint4* __restrict__ x1,
    uint4* __restrict__ out1,
    const uint4* __restrict__ scale1_u4,
    const uint4* __restrict__ x2,
    uint4* __restrict__ out2,
    const uint4* __restrict__ scale2_u4,
    const i64 num_vecs,
    const int blocks,
    const float mma_scale
)
{
    had_r_128_dual_mma_body<(K_PRE != 0), (K_POST != 0), (K_EVEN != 0), K_WARPS>(
        x1, out1, scale1_u4, x2, out2, scale2_u4, num_vecs, blocks, mma_scale);
}

// ============================================================================================
// KERNEL_KIND 2: had_r_128_batch_mma_rtc (CUDA sm_80+ MMA or ROCm gfx11/12 WMMA)
// ============================================================================================

#elif KERNEL_KIND == 2

template <bool pre_scale, bool post_scale, int Warps>
RTC_INLINE void had_r_128_batch_mma_body
(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    const uint4* __restrict__ table_u4,
    const i64* __restrict__ ids,
    const i64 num_vecs,
    const int blocks,
    const int rows_per_expert,
    const float mma_scale
)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const uint2 h0_ps = rtc_had_sylvester_mma_ps_128<true>(lane);
    const uint2 h1_ps = rtc_had_sylvester_mma_ps_128<false>(lane);

    constexpr int kILP = (Warps > 1) ? 2 : 1;
    const i64 base_tile = (i64) blockIdx.x * (Warps * kILP) + warp * kILP;
    const i64 total_tiles = (num_vecs + 1) >> 1;
    const int sub = lane >> 4;
    const int sl = lane & 15;

    RTC_UNROLL
    for (int t = 0; t < kILP; ++t)
    {
        const i64 tile = base_tile + t;
        if (tile >= total_tiles) break;
        const i64 vec_idx = tile * 2 + sub;
        const bool valid = vec_idx < num_vecs;
        const i64 off = tile * 32 + lane;
        uint4 raw = valid ? x[off] : make_uint4(0u, 0u, 0u, 0u);
        uint4 sc = make_uint4(0u, 0u, 0u, 0u);
        if (valid)
        {
            const i64 row = vec_idx / blocks;
            const int col_blk = (int) (vec_idx - row * blocks);
            const i64 eid = ids[row / rows_per_expert];
            sc = table_u4[(u64) (eid * blocks + col_blk) * 16 + sl];
        }
        if constexpr (pre_scale)
            raw = rtc_had_mul_u4_h2(raw, sc);
        uint4 res = rtc_had_mma_128_tile(raw, h0_ps, h1_ps, mma_scale);
        if constexpr (post_scale)
            res = rtc_had_mul_u4_h2(res, sc);
        if (valid)
            out[off] = res;
    }
#elif RTC_ROCM && (defined(__GFX11__) || defined(__GFX12__))
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const had_rdna_frag_t h16_b = had_rdna_make_h16_b(lane);

    constexpr int kILP = (Warps > 1) ? 2 : 1;
    const i64 base_tile = (i64) blockIdx.x * (Warps * kILP) + warp * kILP;
    const i64 total_tiles = (num_vecs + 1) >> 1;
    const int row16 = lane & 15;
    const int row8 = lane & 7;
    const int sub = (lane >> 3) & 1;
    const int col_half = lane >> 4;
    const int u4_lane = row16 * 2 + col_half;
    float dummy_amax = 0.0f;

    RTC_UNROLL
    for (int t = 0; t < kILP; ++t)
    {
        const i64 tile = base_tile + t;
        if (tile >= total_tiles) break;
        const i64 vec_idx = tile * 2 + sub;
        const bool valid = vec_idx < num_vecs;
        const i64 tile_base = tile * 32;

        uint4 raw0, raw1;
#if defined(__GFX12__)
        raw0 = valid ? x[tile_base + u4_lane] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = make_uint4(0u, 0u, 0u, 0u);
#else
        raw0 = valid ? x[tile_base + row16 * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = valid ? x[tile_base + row16 * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
#endif
        u64 sc_blk = 0;
        if (valid)
        {
            const i64 row = vec_idx / blocks;
            const int col_blk = (int) (vec_idx - row * blocks);
            const i64 eid = ids[row / rows_per_expert];
            sc_blk = (u64) (eid * blocks + col_blk) * 16;
        }
        if constexpr (pre_scale)
        {
            if (valid)
            {
#if defined(__GFX12__)
                raw0 = rtc_had_mul_u4_h2(raw0, table_u4[sc_blk + row8 * 2 + col_half]);
#else
                raw0 = rtc_had_mul_u4_h2(raw0, table_u4[sc_blk + row8 * 2 + 0]);
                raw1 = rtc_had_mul_u4_h2(raw1, table_u4[sc_blk + row8 * 2 + 1]);
#endif
            }
        }
        uint4 res = had_rdna_wmma_128_step<false>(raw0, raw1, h16_b, mma_scale, lane, dummy_amax, valid);
        if constexpr (post_scale)
        {
            if (valid)
                res = rtc_had_mul_u4_h2(res, table_u4[sc_blk + row8 * 2 + col_half]);
        }
        if (valid)
            out[tile_base + u4_lane] = res;
    }
#endif
}

extern "C" __global__ __launch_bounds__(K_WARPS * 32)
void had_r_128_batch_mma_rtc
(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    const uint4* __restrict__ table_u4,
    const i64* __restrict__ ids,
    const i64 num_vecs,
    const int blocks,
    const int rows_per_expert,
    const float mma_scale
)
{
    had_r_128_batch_mma_body<(K_PRE != 0), (K_POST != 0), K_WARPS>(
        x, out, table_u4, ids, num_vecs, blocks, rows_per_expert, mma_scale);
}

// ============================================================================================
// SIMT vector helpers + KERNEL_KIND 3, 4, 5
// ============================================================================================

#elif KERNEL_KIND == 3 || KERNEL_KIND == 4 || KERNEL_KIND == 5

template <bool pre_scale, bool post_scale>
RTC_INLINE void had_hf_r_128_vec
(
    const rtc_half* __restrict__ in_vec,
    rtc_half* __restrict__ out_vec,
    const rtc_half* __restrict__ scale_vec,
    const float r_scale,
    const int t
)
{
    rtc_half4 v = ((const rtc_half4*) in_vec)[t];
    if constexpr (pre_scale)
    {
        rtc_half4 scales = ((const rtc_half4*) scale_vec)[t];
        v.x = rtc_h2_mul(v.x, scales.x);
        v.y = rtc_h2_mul(v.y, scales.y);
    }
    float v0 = rtc_h2_lo_f(v.x);
    float v1 = rtc_h2_hi_f(v.x);
    float v2 = rtc_h2_lo_f(v.y);
    float v3 = rtc_h2_hi_f(v.y);
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    rtc_shuffle_had_f4x32(h0, h1, h2, h3, t);
    v.x = rtc_f2_to_h2(h0 * r_scale, h1 * r_scale);
    v.y = rtc_f2_to_h2(h2 * r_scale, h3 * r_scale);
    if constexpr (post_scale)
    {
        rtc_half4 scales = ((const rtc_half4*) scale_vec)[t];
        v.x = rtc_h2_mul(v.x, scales.x);
        v.y = rtc_h2_mul(v.y, scales.y);
    }
    ((rtc_half4*) out_vec)[t] = v;
}

template <bool pre_scale, bool post_scale>
RTC_INLINE void had_ff_r_128_vec
(
    const float* __restrict__ in_vec,
    float* __restrict__ out_vec,
    const rtc_half* __restrict__ scale_vec,
    const float r_scale,
    const int t
)
{
    float4 v = ((const float4*) in_vec)[t];
    if constexpr (pre_scale)
    {
        rtc_half4 scales = ((const rtc_half4*) scale_vec)[t];
        v.x *= rtc_h2_lo_f(scales.x);
        v.y *= rtc_h2_hi_f(scales.x);
        v.z *= rtc_h2_lo_f(scales.y);
        v.w *= rtc_h2_hi_f(scales.y);
    }
    float s0 = v.x + v.y, d0 = v.x - v.y;
    float s1 = v.z + v.w, d1 = v.z - v.w;
    v.x = s0 + s1; v.y = d0 + d1;
    v.z = s0 - s1; v.w = d0 - d1;
    rtc_shuffle_had_f4x32(v.x, v.y, v.z, v.w, t);
    v.x *= r_scale; v.y *= r_scale; v.z *= r_scale; v.w *= r_scale;
    if constexpr (post_scale)
    {
        rtc_half4 scales = ((const rtc_half4*) scale_vec)[t];
        v.x *= rtc_h2_lo_f(scales.x);
        v.y *= rtc_h2_hi_f(scales.x);
        v.z *= rtc_h2_lo_f(scales.y);
        v.w *= rtc_h2_hi_f(scales.y);
    }
    ((float4*) out_vec)[t] = v;
}

#if KERNEL_KIND == 3

template <bool fp32, bool pre_scale, bool post_scale, int Warps>
RTC_INLINE void had_r_128_simt_body
(
    const void* __restrict__ input_ptr,
    void* __restrict__ output_ptr,
    const rtc_half* __restrict__ scale,
    const i64 num_vecs,
    const int blocks,
    const float r_scale
)
{
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const i64 vec = (i64) blockIdx.x * Warps + warp;
    if (vec >= num_vecs) return;
    const u64 off = (u64) vec * 128;
    const rtc_half* sc = (pre_scale || post_scale) ? (scale + (u64) (vec % blocks) * 128) : nullptr;
    if constexpr (fp32)
        had_ff_r_128_vec<pre_scale, post_scale>((const float*) input_ptr + off, (float*) output_ptr + off, sc, r_scale, lane);
    else
        had_hf_r_128_vec<pre_scale, post_scale>((const rtc_half*) input_ptr + off, (rtc_half*) output_ptr + off, sc, r_scale, lane);
}

extern "C" __global__ __launch_bounds__(K_WARPS * 32)
void had_r_128_simt_rtc
(
    const void* __restrict__ input_ptr,
    void* __restrict__ output_ptr,
    const rtc_half* __restrict__ scale,
    const i64 num_vecs,
    const int blocks,
    const float r_scale
)
{
    had_r_128_simt_body<(K_FP32 != 0), (K_PRE != 0), (K_POST != 0), K_WARPS>(
        input_ptr, output_ptr, scale, num_vecs, blocks, r_scale);
}

#elif KERNEL_KIND == 4

template <bool fp32, bool pre_scale, bool post_scale, int Warps>
RTC_INLINE void had_r_128_dual_simt_body
(
    const void* __restrict__ input1_ptr,
    void* __restrict__ output1_ptr,
    const rtc_half* __restrict__ scale_1,
    const void* __restrict__ input2_ptr,
    void* __restrict__ output2_ptr,
    const rtc_half* __restrict__ scale_2,
    const i64 num_vecs,
    const int blocks,
    const float r_scale
)
{
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const i64 vec = (i64) blockIdx.x * Warps + warp;
    if (vec >= num_vecs) return;
    const u64 off = (u64) vec * 128;
    const u64 soff = (pre_scale || post_scale) ? ((u64) (vec % blocks) * 128) : 0;
    const rtc_half* sc1 = scale_1 ? scale_1 + soff : nullptr;
    const rtc_half* sc2 = scale_2 ? scale_2 + soff : nullptr;
    if constexpr (fp32)
    {
        had_ff_r_128_vec<pre_scale, post_scale>((const float*) input1_ptr + off, (float*) output1_ptr + off, sc1, r_scale, lane);
        had_ff_r_128_vec<pre_scale, post_scale>((const float*) input2_ptr + off, (float*) output2_ptr + off, sc2, r_scale, lane);
    }
    else
    {
        had_hf_r_128_vec<pre_scale, post_scale>((const rtc_half*) input1_ptr + off, (rtc_half*) output1_ptr + off, sc1, r_scale, lane);
        had_hf_r_128_vec<pre_scale, post_scale>((const rtc_half*) input2_ptr + off, (rtc_half*) output2_ptr + off, sc2, r_scale, lane);
    }
}

extern "C" __global__ __launch_bounds__(K_WARPS * 32)
void had_r_128_dual_simt_rtc
(
    const void* __restrict__ input1_ptr,
    void* __restrict__ output1_ptr,
    const rtc_half* __restrict__ scale_1,
    const void* __restrict__ input2_ptr,
    void* __restrict__ output2_ptr,
    const rtc_half* __restrict__ scale_2,
    const i64 num_vecs,
    const int blocks,
    const float r_scale
)
{
    had_r_128_dual_simt_body<(K_FP32 != 0), (K_PRE != 0), (K_POST != 0), K_WARPS>(
        input1_ptr, output1_ptr, scale_1, input2_ptr, output2_ptr, scale_2, num_vecs, blocks, r_scale);
}

#else  // KERNEL_KIND == 5

template <bool fp32, bool pre_scale, bool post_scale, int Warps>
RTC_INLINE void had_r_128_batch_simt_body
(
    const void* __restrict__ input_ptr,
    void* __restrict__ output_ptr,
    const rtc_half* __restrict__ table,
    const i64* __restrict__ ids,
    const i64 num_vecs,
    const int blocks,
    const int rows_per_expert,
    const float r_scale
)
{
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const i64 vec = (i64) blockIdx.x * Warps + warp;
    if (vec >= num_vecs) return;
    const i64 row = vec / blocks;
    const int col_blk = (int) (vec - row * blocks);
    const rtc_half* sc = table + (u64) (ids[row / rows_per_expert] * blocks + col_blk) * 128;
    const u64 off = (u64) vec * 128;
    if constexpr (fp32)
        had_ff_r_128_vec<pre_scale, post_scale>((const float*) input_ptr + off, (float*) output_ptr + off, sc, r_scale, lane);
    else
        had_hf_r_128_vec<pre_scale, post_scale>((const rtc_half*) input_ptr + off, (rtc_half*) output_ptr + off, sc, r_scale, lane);
}

extern "C" __global__ __launch_bounds__(K_WARPS * 32)
void had_r_128_batch_simt_rtc
(
    const void* __restrict__ input_ptr,
    void* __restrict__ output_ptr,
    const rtc_half* __restrict__ table,
    const i64* __restrict__ ids,
    const i64 num_vecs,
    const int blocks,
    const int rows_per_expert,
    const float r_scale
)
{
    had_r_128_batch_simt_body<(K_FP32 != 0), (K_PRE != 0), (K_POST != 0), K_WARPS>(
        input_ptr, output_ptr, table, ids, num_vecs, blocks, rows_per_expert, r_scale);
}

#endif

// ============================================================================================
// KERNEL_KIND 6: had_r_128_quant_int8_smem_mma_rtc (CUDA sm_80+ MMA or ROCm gfx11/12 WMMA)
// ============================================================================================

#elif KERNEL_KIND == 6

RTC_INLINE u32 rtc_pack4_h2_i8(const rtc_half2 h01, const rtc_half2 h23, const float inv_scale)
{
    i32 q0 = rtc_float2int_rn(rtc_h2_lo_f(h01) * inv_scale);
    i32 q1 = rtc_float2int_rn(rtc_h2_hi_f(h01) * inv_scale);
    i32 q2 = rtc_float2int_rn(rtc_h2_lo_f(h23) * inv_scale);
    i32 q3 = rtc_float2int_rn(rtc_h2_hi_f(h23) * inv_scale);
    q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
    q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
    q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
    q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
    u32 p01 = rtc_byte_perm((u32) q0, (u32) q1, 0x0040u);
    u32 p23 = rtc_byte_perm((u32) q2, (u32) q3, 0x0040u);
    return rtc_byte_perm(p01, p23, 0x5410u);
}

template <bool pre_scale>
RTC_INLINE void had_r_128_quant_int8_smem_mma_body
(
    const uint4* __restrict__ input_ptr,
    i8* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const uint4* __restrict__ scale_ptr,
    const int cols,
    const float mma_scale
)
{
#if (!RTC_ROCM && (RTC_SM >= 800)) || (RTC_ROCM && (defined(__GFX11__) || defined(__GFX12__)))
    extern __shared__ uint4 s_u4[];
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int blocks = cols >> 7;
    const int num_tiles = (blocks + 1) >> 1;

    const uint4* x_row = input_ptr + (u64) row * (cols >> 3);
    i8* xq_row = output_ptr + (u64) row * cols;

    float local_amax = 0.0f;
#if !RTC_ROCM
    const uint2 h0_ps = rtc_had_sylvester_mma_ps_128<true>(lane);
    const uint2 h1_ps = rtc_had_sylvester_mma_ps_128<false>(lane);
    for (int tile = warp; tile < num_tiles; tile += 8)
    {
        const int blk = tile * 2 + (lane >> 4);
        const bool valid = blk < blocks;
        const int u4_off = tile * 32 + lane;
        uint4 raw = valid ? x_row[u4_off] : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (pre_scale)
        {
            if (valid)
                raw = rtc_had_mul_u4_h2(raw, scale_ptr[u4_off]);
        }
        uint4 out = rtc_had_mma_128_tile_amax(raw, h0_ps, h1_ps, mma_scale, local_amax, valid);
        if (valid)
            s_u4[u4_off] = out;
    }
#else
    const had_rdna_frag_t h16_b = had_rdna_make_h16_b(lane);
    const int row16 = lane & 15;
    const int sub = (lane >> 3) & 1;
    const int col_half = lane >> 4;
    const int u4_lane = row16 * 2 + col_half;
    for (int tile = warp; tile < num_tiles; tile += 8)
    {
        const int blk = tile * 2 + sub;
        const bool valid = blk < blocks;
        const int tile_base = tile * 32;
        uint4 raw0, raw1;
#if defined(__GFX12__)
        raw0 = valid ? x_row[tile_base + u4_lane] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (pre_scale)
        {
            if (valid)
                raw0 = rtc_had_mul_u4_h2(raw0, scale_ptr[tile_base + u4_lane]);
        }
#else
        raw0 = valid ? x_row[tile_base + row16 * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = valid ? x_row[tile_base + row16 * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (pre_scale)
        {
            if (valid)
            {
                raw0 = rtc_had_mul_u4_h2(raw0, scale_ptr[tile_base + row16 * 2 + 0]);
                raw1 = rtc_had_mul_u4_h2(raw1, scale_ptr[tile_base + row16 * 2 + 1]);
            }
        }
#endif
        uint4 out = had_rdna_wmma_128_step<true>(raw0, raw1, h16_b, mma_scale, lane, local_amax, valid);
        if (valid)
            s_u4[tile_base + u4_lane] = out;
    }
#endif

    RTC_UNROLL
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = rtc_fmaxf(local_amax, rtc_shfl_xor(local_amax, d));
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (t == 0)
    {
        float am = s_amax[0];
        RTC_UNROLL
        for (int w = 1; w < 8; ++w) am = rtc_fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    const int vecs8 = cols >> 3;
    for (int i = t; i < vecs8; i += 256)
    {
        uint4 v = s_u4[i];
        uint2 packed;
        packed.x = rtc_pack4_h2_i8(rtc_h2_from_u32(v.x), rtc_h2_from_u32(v.y), inv_scale);
        packed.y = rtc_pack4_h2_i8(rtc_h2_from_u32(v.z), rtc_h2_from_u32(v.w), inv_scale);
        ((uint2*) xq_row)[i] = packed;
    }
#endif
}

extern "C" __global__ __launch_bounds__(256)
void had_r_128_quant_int8_smem_mma_rtc
(
    const uint4* __restrict__ input_ptr,
    i8* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const uint4* __restrict__ scale_ptr,
    const int cols,
    const float mma_scale
)
{
    had_r_128_quant_int8_smem_mma_body<(K_PRE != 0)>(
        input_ptr, output_ptr, row_scales, scale_ptr, cols, mma_scale);
}

// ============================================================================================
// KERNEL_KIND 7: had_r_128_quant_int8_smem_simt_rtc
// ============================================================================================

#elif KERNEL_KIND == 7

template <bool pre_scale>
RTC_INLINE void had_r_128_quant_int8_smem_simt_body
(
    const rtc_half* __restrict__ input_ptr,
    i8* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const rtc_half* __restrict__ scale_ptr,
    const int cols,
    const float r_scale
)
{
    extern __shared__ uint4 s_row_u4[];
    rtc_half* s_row = (rtc_half*) s_row_u4;
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int blocks = cols >> 7;

    const rtc_half* x_row = input_ptr + (u64) row * cols;
    i8* xq_row = output_ptr + (u64) row * cols;

    float local_amax = 0.0f;
    for (int ch = warp; ch < blocks; ch += 8)
    {
        rtc_half4 v = ((const rtc_half4*) (x_row + ch * 128))[lane];
        if constexpr (pre_scale)
        {
            rtc_half4 sc = ((const rtc_half4*) (scale_ptr + ch * 128))[lane];
            v.x = rtc_h2_mul(v.x, sc.x);
            v.y = rtc_h2_mul(v.y, sc.y);
        }
        float v0 = rtc_h2_lo_f(v.x);
        float v1 = rtc_h2_hi_f(v.x);
        float v2 = rtc_h2_lo_f(v.y);
        float v3 = rtc_h2_hi_f(v.y);
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1;
        float h2 = s0 - s1, h3 = d0 - d1;
        rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        h0 *= r_scale; h1 *= r_scale; h2 *= r_scale; h3 *= r_scale;
        local_amax = rtc_fmaxf(local_amax, rtc_fmaxf(rtc_fmaxf(rtc_fabsf(h0), rtc_fabsf(h1)),
                                                     rtc_fmaxf(rtc_fabsf(h2), rtc_fabsf(h3))));
        rtc_half4 out_h;
        out_h.x = rtc_f2_to_h2(h0, h1);
        out_h.y = rtc_f2_to_h2(h2, h3);
        ((rtc_half4*) (s_row + ch * 128))[lane] = out_h;
    }

    RTC_UNROLL
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = rtc_fmaxf(local_amax, rtc_shfl_xor(local_amax, d));
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (t == 0)
    {
        float am = s_amax[0];
        RTC_UNROLL
        for (int w = 1; w < 8; ++w) am = rtc_fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    float inv_scale = s_inv_scale;
    int vecs = cols >> 2;
    for (int i = t; i < vecs; i += 256)
    {
        rtc_half4 v = ((const rtc_half4*) s_row)[i];
        i32 q0 = rtc_float2int_rn(rtc_h2_lo_f(v.x) * inv_scale);
        i32 q1 = rtc_float2int_rn(rtc_h2_hi_f(v.x) * inv_scale);
        i32 q2 = rtc_float2int_rn(rtc_h2_lo_f(v.y) * inv_scale);
        i32 q3 = rtc_float2int_rn(rtc_h2_hi_f(v.y) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        u32 p01 = rtc_byte_perm((u32) q0, (u32) q1, 0x0040u);
        u32 p23 = rtc_byte_perm((u32) q2, (u32) q3, 0x0040u);
        ((u32*) xq_row)[i] = rtc_byte_perm(p01, p23, 0x5410u);
    }
}

extern "C" __global__ __launch_bounds__(256)
void had_r_128_quant_int8_smem_simt_rtc
(
    const rtc_half* __restrict__ input_ptr,
    i8* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const rtc_half* __restrict__ scale_ptr,
    const int cols,
    const float r_scale
)
{
    had_r_128_quant_int8_smem_simt_body<(K_PRE != 0)>(
        input_ptr, output_ptr, row_scales, scale_ptr, cols, r_scale);
}

// ============================================================================================
// KERNEL_KIND 8: quant_rows_int8_rtc
// ============================================================================================

#elif KERNEL_KIND == 8

extern "C" __global__ __launch_bounds__(256)
void quant_rows_int8_rtc
(
    const rtc_half* __restrict__ input_ptr,
    i8* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const int cols
)
{
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;
    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int vecs = cols >> 2;

    const rtc_half* x_row = input_ptr + (u64) row * cols;
    i8* xq_row = output_ptr + (u64) row * cols;

    float local_amax = 0.0f;
    for (int i = t; i < vecs; i += 256)
    {
        rtc_half4 v = ((const rtc_half4*) x_row)[i];
        float v0 = rtc_fabsf(rtc_h2_lo_f(v.x));
        float v1 = rtc_fabsf(rtc_h2_hi_f(v.x));
        float v2 = rtc_fabsf(rtc_h2_lo_f(v.y));
        float v3 = rtc_fabsf(rtc_h2_hi_f(v.y));
        local_amax = rtc_fmaxf(local_amax, rtc_fmaxf(rtc_fmaxf(v0, v1), rtc_fmaxf(v2, v3)));
    }
    RTC_UNROLL
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = rtc_fmaxf(local_amax, rtc_shfl_xor(local_amax, d));
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();
    if (t == 0)
    {
        float am = s_amax[0];
        RTC_UNROLL
        for (int w = 1; w < 8; ++w) am = rtc_fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();
    float inv_scale = s_inv_scale;
    for (int i = t; i < vecs; i += 256)
    {
        rtc_half4 v = ((const rtc_half4*) x_row)[i];
        i32 q0 = rtc_float2int_rn(rtc_h2_lo_f(v.x) * inv_scale);
        i32 q1 = rtc_float2int_rn(rtc_h2_hi_f(v.x) * inv_scale);
        i32 q2 = rtc_float2int_rn(rtc_h2_lo_f(v.y) * inv_scale);
        i32 q3 = rtc_float2int_rn(rtc_h2_hi_f(v.y) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        u32 p01 = rtc_byte_perm((u32) q0, (u32) q1, 0x0040u);
        u32 p23 = rtc_byte_perm((u32) q2, (u32) q3, 0x0040u);
        ((u32*) xq_row)[i] = rtc_byte_perm(p01, p23, 0x5410u);
    }
}

// ============================================================================================
// KERNEL_KIND 9 & 10: act_mul_had_r_128_quant_int8 (SMEM and tmp fallback)
// ============================================================================================

#elif KERNEL_KIND == 9 || KERNEL_KIND == 10

template <int act_type>
RTC_INLINE float rtc_eval_gated_act(float g, float u, float act_limit)
{
    float a;
    if constexpr (act_type == 0)       // silu
    {
        a = g / (1.0f + __expf(-g));
    }
    else if constexpr (act_type == 1)  // gelu (tanh approx)
    {
        constexpr float c = 0.797884560803f;
        float t = c * (g + 0.044715f * g * g * g);
        float e = __expf(-2.0f * rtc_fabsf(t));
        float y = (1.0f - e) / (1.0f + e);
        float th = t < 0.0f ? -y : y;
        a = 0.5f * g * (1.0f + th);
    }
    else                               // relu2
    {
        float r = rtc_fmaxf(0.0f, g);
        a = r * r;
    }
    if (act_limit != 0.0f)
    {
        u = rtc_fminf(rtc_fmaxf(u, -act_limit), act_limit);
        a = rtc_fminf(a, act_limit);
    }
    return a * u;
}

#if KERNEL_KIND == 9

template <int act_type, bool input_fp32, bool pre_scale>
RTC_INLINE void act_mul_had_r_128_quant_int8_smem_body
(
    const void* __restrict__ g_ptr,
    const void* __restrict__ u_ptr,
    i8* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const rtc_half* __restrict__ scale_ptr,
    const int cols,
    const float act_limit,
    const float r_scale
)
{
    extern __shared__ uint4 s_row_u4[];
    rtc_half* s_row = (rtc_half*) s_row_u4;
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int blocks = cols >> 7;

    i8* xq_row = output_ptr + (u64) row * cols;

    float local_amax = 0.0f;
    for (int ch = warp; ch < blocks; ch += 8)
    {
        float v0, v1, v2, v3;
        if constexpr (input_fp32)
        {
            const float* gr = ((const float*) g_ptr) + (u64) row * cols + ch * 128;
            const float* ur = ((const float*) u_ptr) + (u64) row * cols + ch * 128;
            float4 gv = ((const float4*) gr)[lane];
            float4 uv = ((const float4*) ur)[lane];
            v0 = rtc_eval_gated_act<act_type>(gv.x, uv.x, act_limit);
            v1 = rtc_eval_gated_act<act_type>(gv.y, uv.y, act_limit);
            v2 = rtc_eval_gated_act<act_type>(gv.z, uv.z, act_limit);
            v3 = rtc_eval_gated_act<act_type>(gv.w, uv.w, act_limit);
        }
        else
        {
            const rtc_half* gr = ((const rtc_half*) g_ptr) + (u64) row * cols + ch * 128;
            const rtc_half* ur = ((const rtc_half*) u_ptr) + (u64) row * cols + ch * 128;
            rtc_half4 gv = ((const rtc_half4*) gr)[lane];
            rtc_half4 uv = ((const rtc_half4*) ur)[lane];
            v0 = rtc_eval_gated_act<act_type>(rtc_h2_lo_f(gv.x), rtc_h2_lo_f(uv.x), act_limit);
            v1 = rtc_eval_gated_act<act_type>(rtc_h2_hi_f(gv.x), rtc_h2_hi_f(uv.x), act_limit);
            v2 = rtc_eval_gated_act<act_type>(rtc_h2_lo_f(gv.y), rtc_h2_lo_f(uv.y), act_limit);
            v3 = rtc_eval_gated_act<act_type>(rtc_h2_hi_f(gv.y), rtc_h2_hi_f(uv.y), act_limit);
        }
        if constexpr (pre_scale)
        {
            rtc_half4 sc = ((const rtc_half4*) (scale_ptr + ch * 128))[lane];
            v0 *= rtc_h2_lo_f(sc.x);
            v1 *= rtc_h2_hi_f(sc.x);
            v2 *= rtc_h2_lo_f(sc.y);
            v3 *= rtc_h2_hi_f(sc.y);
        }

        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1;
        float h2 = s0 - s1, h3 = d0 - d1;
        rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane);
        h0 *= r_scale; h1 *= r_scale; h2 *= r_scale; h3 *= r_scale;
        local_amax = rtc_fmaxf(local_amax, rtc_fmaxf(rtc_fmaxf(rtc_fabsf(h0), rtc_fabsf(h1)),
                                                     rtc_fmaxf(rtc_fabsf(h2), rtc_fabsf(h3))));
        rtc_half4 out_h;
        out_h.x = rtc_f2_to_h2(h0, h1);
        out_h.y = rtc_f2_to_h2(h2, h3);
        ((rtc_half4*) (s_row + ch * 128))[lane] = out_h;
    }

    RTC_UNROLL
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = rtc_fmaxf(local_amax, rtc_shfl_xor(local_amax, d));
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (t == 0)
    {
        float am = s_amax[0];
        RTC_UNROLL
        for (int w = 1; w < 8; ++w) am = rtc_fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    float inv_scale = s_inv_scale;
    int vecs = cols >> 2;
    for (int i = t; i < vecs; i += 256)
    {
        rtc_half4 v = ((const rtc_half4*) s_row)[i];
        i32 q0 = rtc_float2int_rn(rtc_h2_lo_f(v.x) * inv_scale);
        i32 q1 = rtc_float2int_rn(rtc_h2_hi_f(v.x) * inv_scale);
        i32 q2 = rtc_float2int_rn(rtc_h2_lo_f(v.y) * inv_scale);
        i32 q3 = rtc_float2int_rn(rtc_h2_hi_f(v.y) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        u32 p01 = rtc_byte_perm((u32) q0, (u32) q1, 0x0040u);
        u32 p23 = rtc_byte_perm((u32) q2, (u32) q3, 0x0040u);
        ((u32*) xq_row)[i] = rtc_byte_perm(p01, p23, 0x5410u);
    }
}

extern "C" __global__ __launch_bounds__(256)
void act_mul_had_r_128_quant_int8_smem_rtc
(
    const void* __restrict__ g_ptr,
    const void* __restrict__ u_ptr,
    i8* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const rtc_half* __restrict__ scale_ptr,
    const int cols,
    const float act_limit,
    const float r_scale
)
{
    act_mul_had_r_128_quant_int8_smem_body<K_ACT, (K_FP32 != 0), (K_PRE != 0)>(
        g_ptr, u_ptr, output_ptr, row_scales, scale_ptr, cols, act_limit, r_scale);
}

#else  // KERNEL_KIND == 10

template <int act_type, bool input_fp32, bool pre_scale>
RTC_INLINE void act_mul_had_r_128_tmp_body
(
    const void* __restrict__ g_ptr,
    const void* __restrict__ u_ptr,
    rtc_half* __restrict__ out_ptr,
    const rtc_half* __restrict__ scale_ptr,
    const float act_limit,
    const float r_scale
)
{
    int lane = threadIdx.x & 31;
    u64 off = (u64) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    float v0, v1, v2, v3;
    if constexpr (input_fp32)
    {
        float4 gv = ((const float4*) (((const float*) g_ptr) + off))[lane];
        float4 uv = ((const float4*) (((const float*) u_ptr) + off))[lane];
        v0 = rtc_eval_gated_act<act_type>(gv.x, uv.x, act_limit);
        v1 = rtc_eval_gated_act<act_type>(gv.y, uv.y, act_limit);
        v2 = rtc_eval_gated_act<act_type>(gv.z, uv.z, act_limit);
        v3 = rtc_eval_gated_act<act_type>(gv.w, uv.w, act_limit);
    }
    else
    {
        rtc_half4 gv = ((const rtc_half4*) (((const rtc_half*) g_ptr) + off))[lane];
        rtc_half4 uv = ((const rtc_half4*) (((const rtc_half*) u_ptr) + off))[lane];
        v0 = rtc_eval_gated_act<act_type>(rtc_h2_lo_f(gv.x), rtc_h2_lo_f(uv.x), act_limit);
        v1 = rtc_eval_gated_act<act_type>(rtc_h2_hi_f(gv.x), rtc_h2_hi_f(uv.x), act_limit);
        v2 = rtc_eval_gated_act<act_type>(rtc_h2_lo_f(gv.y), rtc_h2_lo_f(uv.y), act_limit);
        v3 = rtc_eval_gated_act<act_type>(rtc_h2_hi_f(gv.y), rtc_h2_hi_f(uv.y), act_limit);
    }
    if constexpr (pre_scale)
    {
        rtc_half4 sc = ((const rtc_half4*) (scale_ptr + blockIdx.y * 128))[lane];
        v0 *= rtc_h2_lo_f(sc.x);
        v1 *= rtc_h2_hi_f(sc.x);
        v2 *= rtc_h2_lo_f(sc.y);
        v3 *= rtc_h2_hi_f(sc.y);
    }
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane);
    rtc_half4 out_h;
    out_h.x = rtc_f2_to_h2(h0 * r_scale, h1 * r_scale);
    out_h.y = rtc_f2_to_h2(h2 * r_scale, h3 * r_scale);
    ((rtc_half4*) (out_ptr + off))[lane] = out_h;
}

extern "C" __global__ __launch_bounds__(32)
void act_mul_had_r_128_tmp_rtc
(
    const void* __restrict__ g_ptr,
    const void* __restrict__ u_ptr,
    rtc_half* __restrict__ out_ptr,
    const rtc_half* __restrict__ scale_ptr,
    const float act_limit,
    const float r_scale
)
{
    act_mul_had_r_128_tmp_body<K_ACT, (K_FP32 != 0), (K_PRE != 0)>(
        g_ptr, u_ptr, out_ptr, scale_ptr, act_limit, r_scale);
}

#endif

// ============================================================================================
// KERNEL_KIND 11: had_r_128_dequant_int32_rtc
// ============================================================================================

#elif KERNEL_KIND == 11

template <bool out_fp32, bool post_scale, int Warps>
RTC_INLINE void had_r_128_dequant_int32_body
(
    const i32* __restrict__ input_ptr,
    void* __restrict__ output_ptr,
    const float* __restrict__ row_scales,
    const rtc_half* __restrict__ scale_ptr,
    const i64 num_vecs,
    const int blocks,
    const i64 in_stride,
    const i64 out_stride,
    const float w_scale_r
)
{
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int t = threadIdx.x & 31;
    const i64 vec = (i64) blockIdx.x * Warps + warp;
    if (vec >= num_vecs) return;
    const int row = (int) (vec / blocks);
    const int col_blk = (int) (vec - (i64) row * blocks);

    int4 vi = ((const int4*) (input_ptr + (u64) row * in_stride + col_blk * 128))[t];
    float v0 = (float) vi.x;
    float v1 = (float) vi.y;
    float v2 = (float) vi.z;
    float v3 = (float) vi.w;
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    rtc_shuffle_had_f4x32(h0, h1, h2, h3, t);

    float sc = row_scales[row] * w_scale_r;
    h0 *= sc; h1 *= sc; h2 *= sc; h3 *= sc;

    if constexpr (out_fp32)
    {
        if constexpr (post_scale)
        {
            rtc_half4 ps = ((const rtc_half4*) (scale_ptr + col_blk * 128))[t];
            h0 *= rtc_h2_lo_f(ps.x);
            h1 *= rtc_h2_hi_f(ps.x);
            h2 *= rtc_h2_lo_f(ps.y);
            h3 *= rtc_h2_hi_f(ps.y);
        }
        float* out_row = ((float*) output_ptr) + (u64) row * out_stride + col_blk * 128;
        ((float4*) out_row)[t] = make_float4(h0, h1, h2, h3);
    }
    else
    {
        rtc_half4 out_h;
        out_h.x = rtc_f2_to_h2(h0, h1);
        out_h.y = rtc_f2_to_h2(h2, h3);
        if constexpr (post_scale)
        {
            rtc_half4 ps = ((const rtc_half4*) (scale_ptr + col_blk * 128))[t];
            out_h.x = rtc_h2_mul(out_h.x, ps.x);
            out_h.y = rtc_h2_mul(out_h.y, ps.y);
        }
        rtc_half* out_row = ((rtc_half*) output_ptr) + (u64) row * out_stride + col_blk * 128;
        ((rtc_half4*) out_row)[t] = out_h;
    }
}

extern "C" __global__ __launch_bounds__(K_WARPS * 32)
void had_r_128_dequant_int32_rtc
(
    const i32* __restrict__ input_ptr,
    void* __restrict__ output_ptr,
    const float* __restrict__ row_scales,
    const rtc_half* __restrict__ scale_ptr,
    const i64 num_vecs,
    const int blocks,
    const i64 in_stride,
    const i64 out_stride,
    const float w_scale_r
)
{
    had_r_128_dequant_int32_body<(K_OUT_FP32 != 0), (K_POST != 0), K_WARPS>(
        input_ptr, output_ptr, row_scales, scale_ptr, num_vecs, blocks, in_stride, out_stride, w_scale_r);
}

#endif
