#pragma once

// Self-contained warp-level 128-element Hadamard transform helpers for NVRTC and hipRTC.
// Bit-identical to quant/hadamard_inner.cuh with zero system headers.

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

RTC_INLINE void rtc_shuffle_had_f4x32(float& h0, float& h1, float& h2, float& h3, const int lane_id)
{
    RTC_UNROLL
    for (int i = 1; i < 32; i <<= 1)
    {
        const float sign = (lane_id & i) ? -1.0f : 1.0f;
        h0 = fmaf(h0, sign, rtc_shfl_xor(h0, i));
        h1 = fmaf(h1, sign, rtc_shfl_xor(h1, i));
        h2 = fmaf(h2, sign, rtc_shfl_xor(h2, i));
        h3 = fmaf(h3, sign, rtc_shfl_xor(h3, i));
    }
}

// Half vector -> Half vector, half scales
template <bool pre_scale, bool post_scale>
RTC_INLINE void rtc_had_hf_r_128_inner
(
    const rtc_half* __restrict__ input_ptr,
    rtc_half* __restrict__ output_ptr,
    const rtc_half* __restrict__ scale,
    const float r_scale
)
{
    const int t = threadIdx.x & 31;
    rtc_half4 v = ((const rtc_half4*) input_ptr)[t];

    if constexpr (pre_scale)
    {
        const int i = blockIdx.y * 32 + t;
        rtc_half4 scales = ((const rtc_half4*) scale)[i];
        v.x = rtc_h2_mul(v.x, scales.x);
        v.y = rtc_h2_mul(v.y, scales.y);
    }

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

    rtc_shuffle_had_f4x32(h0, h1, h2, h3, t);
    v.x = rtc_f2_to_h2(h0 * r_scale, h1 * r_scale);
    v.y = rtc_f2_to_h2(h2 * r_scale, h3 * r_scale);

    if constexpr (post_scale)
    {
        const int i = blockIdx.y * 32 + t;
        rtc_half4 scales = ((const rtc_half4*) scale)[i];
        v.x = rtc_h2_mul(v.x, scales.x);
        v.y = rtc_h2_mul(v.y, scales.y);
    }

    ((rtc_half4*) output_ptr)[t] = v;
}

// Float vector -> Float vector, half scales
template <bool pre_scale, bool post_scale>
RTC_INLINE void rtc_had_ff_r_128_inner
(
    const float* __restrict__ input_ptr,
    float* __restrict__ output_ptr,
    const rtc_half* __restrict__ scale,
    const float r_scale
)
{
    const int t = threadIdx.x & 31;
    float4 v = ((const float4*) input_ptr)[t];

    if constexpr (pre_scale)
    {
        const int i = blockIdx.y * 32 + t;
        rtc_half4 scales = ((const rtc_half4*) scale)[i];
        v.x *= rtc_h2_lo_f(scales.x);
        v.y *= rtc_h2_hi_f(scales.x);
        v.z *= rtc_h2_lo_f(scales.y);
        v.w *= rtc_h2_hi_f(scales.y);
    }

    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;

    rtc_shuffle_had_f4x32(v.x, v.y, v.z, v.w, t);
    v.x *= r_scale;
    v.y *= r_scale;
    v.z *= r_scale;
    v.w *= r_scale;

    if constexpr (post_scale)
    {
        const int i = blockIdx.y * 32 + t;
        rtc_half4 scales = ((const rtc_half4*) scale)[i];
        v.x *= rtc_h2_lo_f(scales.x);
        v.y *= rtc_h2_hi_f(scales.x);
        v.z *= rtc_h2_lo_f(scales.y);
        v.w *= rtc_h2_hi_f(scales.y);
    }

    ((float4*) output_ptr)[t] = v;
}

// Float vector -> Half vector, half scales
template <bool pre_scale, bool post_scale>
RTC_INLINE void rtc_had_fh_r_128_inner
(
    const float* __restrict__ input_ptr,
    rtc_half* __restrict__ output_ptr,
    const rtc_half* __restrict__ scale,
    const float r_scale
)
{
    const int t = threadIdx.x & 31;
    float4 v = ((const float4*) input_ptr)[t];

    if constexpr (pre_scale)
    {
        const int i = blockIdx.y * 32 + t;
        rtc_half4 scales = ((const rtc_half4*) scale)[i];
        v.x *= rtc_h2_lo_f(scales.x);
        v.y *= rtc_h2_hi_f(scales.x);
        v.z *= rtc_h2_lo_f(scales.y);
        v.w *= rtc_h2_hi_f(scales.y);
    }

    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;

    rtc_shuffle_had_f4x32(v.x, v.y, v.z, v.w, t);
    v.x *= r_scale;
    v.y *= r_scale;
    v.z *= r_scale;
    v.w *= r_scale;

    rtc_half4 o;
    o.x = rtc_f2_to_h2(v.x, v.y);
    o.y = rtc_f2_to_h2(v.z, v.w);

    if constexpr (post_scale)
    {
        const int i = blockIdx.y * 32 + t;
        rtc_half4 scales = ((const rtc_half4*) scale)[i];
        o.x = rtc_h2_mul(o.x, scales.x);
        o.y = rtc_h2_mul(o.y, scales.y);
    }

    ((rtc_half4*) output_ptr)[t] = o;
}

#if !RTC_ROCM && (RTC_SM >= 800)
// Zero-shuffle warp Tensor Core Sylvester H_128 (2 independent H_128 blocks per 256-elem warp tile).
// Stage 1 applies H_16/4 (mag = 0.25f, exact power-of-2); Stage 2 applies H_8 (mag = 1.0f) into fp32.
RTC_INLINE u32 rtc_had_pack_h2(float a, float b)
{
    return rtc_f2_to_h2(a, b).raw;
}

RTC_INLINE float4 rtc_had_mma_m16n8k16_zero(uint2 a_ps, u32 b0, u32 b1)
{
    float4 d;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
        : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
        : "r"(a_ps.x), "r"(a_ps.x), "r"(a_ps.x), "r"(a_ps.y),
          "r"(b0), "r"(b1),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
    return d;
}

template <bool First>
RTC_INLINE uint2 rtc_had_sylvester_mma_ps_128(int lane)
{
    constexpr float mag = First ? 0.25f : 1.0f;
    constexpr u32 keep = First ? 0u : 4u;
    const u32 m = (u32) lane >> 2;
    const u32 k = ((u32) lane & 3u) << 1;
    const u32 neg = (__popc(m & k & ~keep) & 1u) * 0x80008000u;
    u32 p = rtc_had_pack_h2(mag, mag) ^ neg ^ ((m & 1u) << 31);
    u32 s = p ^ 0x80008000u;
    if constexpr (keep != 0u)
    {
        if ((m ^ k) & keep) p = s = 0u;
    }
    return make_uint2(p, s);
}

RTC_INLINE uint4 rtc_had_mul_u4_h2(uint4 v, uint4 sc)
{
    return make_uint4(
        rtc_h2_mul(rtc_h2_from_u32(v.x), rtc_h2_from_u32(sc.x)).raw,
        rtc_h2_mul(rtc_h2_from_u32(v.y), rtc_h2_from_u32(sc.y)).raw,
        rtc_h2_mul(rtc_h2_from_u32(v.z), rtc_h2_from_u32(sc.z)).raw,
        rtc_h2_mul(rtc_h2_from_u32(v.w), rtc_h2_from_u32(sc.w)).raw);
}

RTC_INLINE uint4 rtc_had_mma_128_tile(uint4 raw, uint2 h0_ps, uint2 h1_ps, float mma_scale)
{
    const float4 u = rtc_had_mma_m16n8k16_zero(h0_ps, raw.x, raw.y);
    const float4 w = rtc_had_mma_m16n8k16_zero(h0_ps, raw.z, raw.w);
    const float4 a = rtc_had_mma_m16n8k16_zero(h1_ps, rtc_had_pack_h2(u.x, u.y), rtc_had_pack_h2(w.x, w.y));
    const float4 b = rtc_had_mma_m16n8k16_zero(h1_ps, rtc_had_pack_h2(u.z, u.w), rtc_had_pack_h2(w.z, w.w));
    return make_uint4(
        rtc_had_pack_h2(a.x * mma_scale, a.y * mma_scale),
        rtc_had_pack_h2(b.x * mma_scale, b.y * mma_scale),
        rtc_had_pack_h2(a.z * mma_scale, a.w * mma_scale),
        rtc_had_pack_h2(b.z * mma_scale, b.w * mma_scale));
}
#endif
