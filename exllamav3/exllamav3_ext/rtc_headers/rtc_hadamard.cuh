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
