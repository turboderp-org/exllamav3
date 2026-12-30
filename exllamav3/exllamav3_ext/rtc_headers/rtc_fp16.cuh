#pragma once

// Self-contained FP16 / FP16x2 / BF16 primitives for NVRTC and hipRTC without <cuda_fp16.h>
// or <cuda_bf16.h>. Uses raw 16-bit / 32-bit storage so pointers alias tensor memory directly
// on both CUDA and ROCm.

#include "rtc_types.cuh"

struct alignas(2) rtc_half
{
    u16 raw;
};

struct alignas(4) rtc_half2
{
    u32 raw;
};

struct alignas(8) rtc_half4
{
    rtc_half2 x;
    rtc_half2 y;
};

static_assert(sizeof(rtc_half) == 2 && alignof(rtc_half) == 2, "rtc_half layout");
static_assert(sizeof(rtc_half2) == 4 && alignof(rtc_half2) == 4, "rtc_half2 layout");
static_assert(sizeof(rtc_half4) == 8 && alignof(rtc_half4) == 8, "rtc_half4 layout");

RTC_INLINE rtc_half  rtc_h_from_u16(u16 bits)   { return rtc_half{bits}; }
RTC_INLINE u16       rtc_u16_from_h(rtc_half h) { return h.raw; }
RTC_INLINE rtc_half2 rtc_h2_from_u32(u32 bits)  { return rtc_half2{bits}; }
RTC_INLINE u32       rtc_u32_from_h2(rtc_half2 h) { return h.raw; }

RTC_INLINE rtc_half2 rtc_h2_splat(rtc_half h)
{
    return rtc_half2{(u32) h.raw | ((u32) h.raw << 16)};
}

RTC_INLINE rtc_half2 rtc_h2_splat_u16(u16 bits)
{
    return rtc_half2{(u32) bits | ((u32) bits << 16)};
}

RTC_INLINE rtc_half2 rtc_h2_pack(rtc_half lo, rtc_half hi)
{
    return rtc_half2{(u32) lo.raw | ((u32) hi.raw << 16)};
}

RTC_INLINE rtc_half rtc_h2_lo(rtc_half2 h) { return rtc_half{(u16) (h.raw & 0xffffu)}; }
RTC_INLINE rtc_half rtc_h2_hi(rtc_half2 h) { return rtc_half{(u16) (h.raw >> 16)}; }

RTC_INLINE rtc_half2 rtc_h2_lows(rtc_half2 a, rtc_half2 b)
{
    return rtc_half2{(a.raw & 0xffffu) | ((b.raw & 0xffffu) << 16)};
}

RTC_INLINE rtc_half2 rtc_h2_highs(rtc_half2 a, rtc_half2 b)
{
    return rtc_half2{(a.raw >> 16) | (b.raw & 0xffff0000u)};
}

#if !RTC_ROCM

// ---- CUDA PTX FP16 / FP16x2 ----------------------------------------------------------------

RTC_INLINE rtc_half rtc_f_to_h(float f)
{
    u16 r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return rtc_half{r};
}

RTC_INLINE float rtc_h_to_f(rtc_half h)
{
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h.raw));
    return r;
}

RTC_INLINE rtc_half2 rtc_f2_to_h2(float lo, float hi)
{
    u32 r;
    asm("{ .reg .b16 a, b; cvt.rn.f16.f32 a, %1; cvt.rn.f16.f32 b, %2; mov.b32 %0, {a, b}; }"
        : "=r"(r) : "f"(lo), "f"(hi));
    return rtc_half2{r};
}

RTC_INLINE float2 rtc_h2_to_f2(rtc_half2 h)
{
    float lo, hi;
    asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }"
        : "=f"(lo), "=f"(hi) : "r"(h.raw));
    return make_float2(lo, hi);
}

RTC_INLINE rtc_half rtc_h_add(rtc_half a, rtc_half b)
{
    u16 r;
    asm("add.rn.f16 %0, %1, %2;" : "=h"(r) : "h"(a.raw), "h"(b.raw));
    return rtc_half{r};
}

RTC_INLINE rtc_half rtc_h_sub(rtc_half a, rtc_half b)
{
    u16 r;
    asm("sub.rn.f16 %0, %1, %2;" : "=h"(r) : "h"(a.raw), "h"(b.raw));
    return rtc_half{r};
}

RTC_INLINE rtc_half rtc_h_max(rtc_half a, rtc_half b)
{
#if RTC_SM >= 800
    u16 r;
    asm("max.f16 %0, %1, %2;" : "=h"(r) : "h"(a.raw), "h"(b.raw));
    return rtc_half{r};
#else
    return rtc_f_to_h(rtc_fmaxf(rtc_h_to_f(a), rtc_h_to_f(b)));
#endif
}

RTC_INLINE rtc_half rtc_h_mul(rtc_half a, rtc_half b)
{
    u16 r;
    asm("mul.rn.f16 %0, %1, %2;" : "=h"(r) : "h"(a.raw), "h"(b.raw));
    return rtc_half{r};
}

RTC_INLINE rtc_half rtc_h_fma(rtc_half a, rtc_half b, rtc_half c)
{
    u16 r;
    asm("fma.rn.f16 %0, %1, %2, %3;" : "=h"(r) : "h"(a.raw), "h"(b.raw), "h"(c.raw));
    return rtc_half{r};
}

RTC_INLINE rtc_half2 rtc_h2_add(rtc_half2 a, rtc_half2 b)
{
    u32 r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a.raw), "r"(b.raw));
    return rtc_half2{r};
}

RTC_INLINE rtc_half2 rtc_h2_sub(rtc_half2 a, rtc_half2 b)
{
    u32 r;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a.raw), "r"(b.raw));
    return rtc_half2{r};
}

RTC_INLINE rtc_half2 rtc_h2_mul(rtc_half2 a, rtc_half2 b)
{
    u32 r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a.raw), "r"(b.raw));
    return rtc_half2{r};
}

RTC_INLINE rtc_half2 rtc_h2_fma(rtc_half2 a, rtc_half2 b, rtc_half2 c)
{
    u32 r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a.raw), "r"(b.raw), "r"(c.raw));
    return rtc_half2{r};
}

RTC_INLINE bool rtc_h_lt(rtc_half a, rtc_half b)
{
    u32 r;
    asm("{ .reg .pred p; setp.lt.f16 p, %1, %2; selp.u32 %0, 1, 0, p; }"
        : "=r"(r) : "h"(a.raw), "h"(b.raw));
    return r != 0u;
}

RTC_INLINE rtc_half2 rtc_h2_min(rtc_half2 a, rtc_half2 b)
{
#if RTC_SM >= 800
    u32 r;
    asm("min.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a.raw), "r"(b.raw));
    return rtc_half2{r};
#else
    u32 lo = (a.raw & 0xffffu) < (b.raw & 0xffffu) ? (a.raw & 0xffffu) : (b.raw & 0xffffu);
    u32 hi = (a.raw & 0xffff0000u) < (b.raw & 0xffff0000u) ? (a.raw & 0xffff0000u) : (b.raw & 0xffff0000u);
    return rtc_half2{lo | hi};
#endif
}

#else

// ---- ROCm / hipRTC _Float16 / ext_vector_type(2) -------------------------------------------

using rtc_f16x2_v = _Float16 __attribute__((ext_vector_type(2)));

RTC_INLINE _Float16    _rtc_to_f16(rtc_half h)   { return __builtin_bit_cast(_Float16, h.raw); }
RTC_INLINE rtc_half    _rtc_from_f16(_Float16 f) { return rtc_half{__builtin_bit_cast(u16, f)}; }
RTC_INLINE rtc_f16x2_v _rtc_to_v2(rtc_half2 h)   { return __builtin_bit_cast(rtc_f16x2_v, h.raw); }
RTC_INLINE rtc_half2   _rtc_from_v2(rtc_f16x2_v v) { return rtc_half2{__builtin_bit_cast(u32, v)}; }

RTC_INLINE rtc_half rtc_f_to_h(float f)    { return _rtc_from_f16((_Float16) f); }
RTC_INLINE float    rtc_h_to_f(rtc_half h) { return (float) _rtc_to_f16(h); }

RTC_INLINE rtc_half2 rtc_f2_to_h2(float lo, float hi)
{
    rtc_f16x2_v v = {(_Float16) lo, (_Float16) hi};
    return _rtc_from_v2(v);
}

RTC_INLINE float2 rtc_h2_to_f2(rtc_half2 h)
{
    rtc_f16x2_v v = _rtc_to_v2(h);
    return make_float2((float) v.x, (float) v.y);
}

RTC_INLINE rtc_half rtc_h_add(rtc_half a, rtc_half b) { return _rtc_from_f16(_rtc_to_f16(a) + _rtc_to_f16(b)); }
RTC_INLINE rtc_half rtc_h_sub(rtc_half a, rtc_half b) { return _rtc_from_f16(_rtc_to_f16(a) - _rtc_to_f16(b)); }
RTC_INLINE rtc_half rtc_h_max(rtc_half a, rtc_half b)
{
    _Float16 fa = _rtc_to_f16(a), fb = _rtc_to_f16(b);
    return _rtc_from_f16(fa > fb ? fa : fb);
}
RTC_INLINE rtc_half rtc_h_mul(rtc_half a, rtc_half b) { return _rtc_from_f16(_rtc_to_f16(a) * _rtc_to_f16(b)); }
RTC_INLINE rtc_half rtc_h_fma(rtc_half a, rtc_half b, rtc_half c)
{
    return _rtc_from_f16(__builtin_elementwise_fma(_rtc_to_f16(a), _rtc_to_f16(b), _rtc_to_f16(c)));
}

RTC_INLINE rtc_half2 rtc_h2_add(rtc_half2 a, rtc_half2 b) { return _rtc_from_v2(_rtc_to_v2(a) + _rtc_to_v2(b)); }
RTC_INLINE rtc_half2 rtc_h2_sub(rtc_half2 a, rtc_half2 b) { return _rtc_from_v2(_rtc_to_v2(a) - _rtc_to_v2(b)); }
RTC_INLINE rtc_half2 rtc_h2_mul(rtc_half2 a, rtc_half2 b) { return _rtc_from_v2(_rtc_to_v2(a) * _rtc_to_v2(b)); }
RTC_INLINE rtc_half2 rtc_h2_fma(rtc_half2 a, rtc_half2 b, rtc_half2 c)
{
    return _rtc_from_v2(__builtin_elementwise_fma(_rtc_to_v2(a), _rtc_to_v2(b), _rtc_to_v2(c)));
}

RTC_INLINE bool rtc_h_lt(rtc_half a, rtc_half b)
{
    return _rtc_to_f16(a) < _rtc_to_f16(b);
}

RTC_INLINE rtc_half2 rtc_h2_min(rtc_half2 a, rtc_half2 b)
{
    using u16x2 = u16 __attribute__((ext_vector_type(2)));
    u16x2 r = __builtin_elementwise_min(__builtin_bit_cast(u16x2, a.raw), __builtin_bit_cast(u16x2, b.raw));
    return rtc_half2{__builtin_bit_cast(u32, r)};
}

#endif

// ---- Portable BF16 <-> FP32 (works on sm_75+ and all ROCm targets) -------------------------

RTC_INLINE float rtc_h2_lo_f(rtc_half2 h) { return rtc_h_to_f(rtc_h2_lo(h)); }
RTC_INLINE float rtc_h2_hi_f(rtc_half2 h) { return rtc_h_to_f(rtc_h2_hi(h)); }

RTC_INLINE bool rtc_isinf_h(rtc_half h) { return (h.raw & 0x7fffu) == 0x7c00u; }
RTC_INLINE bool rtc_isnan_h(rtc_half h) { return (h.raw & 0x7fffu) > 0x7c00u; }
RTC_INLINE bool rtc_isinf_f(float f)    { return (__float_as_uint(f) & 0x7fffffffu) == 0x7f800000u; }
RTC_INLINE bool rtc_isnan_f(float f)    { return (__float_as_uint(f) & 0x7fffffffu) > 0x7f800000u; }

RTC_INLINE float rtc_bf16_to_f(u16 bits)
{
    return __uint_as_float((u32) bits << 16);
}

RTC_INLINE u16 rtc_f_to_bf16(float f)
{
    u32 u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16) ((u >> 16) | 0x0040u);  // preserve NaN
    u32 rounding_bias = 0x7fffu + ((u >> 16) & 1u);
    return (u16) ((u + rounding_bias) >> 16);
}
