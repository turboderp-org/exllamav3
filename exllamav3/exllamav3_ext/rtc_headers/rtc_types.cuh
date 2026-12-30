#pragma once

// Self-contained base types and architecture macros for NVRTC (CUDA) and hipRTC (ROCm).
// Zero system/CUDA/STL #includes so runtime compilation works on any PyTorch install.

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC_RTC__) || defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
    #define RTC_ROCM 1
#else
    #define RTC_ROCM 0
#endif

#if !RTC_ROCM && defined(__CUDA_ARCH__)
    #define RTC_SM __CUDA_ARCH__
#else
    #define RTC_SM 0
#endif

#define RTC_SM75 (!RTC_ROCM && RTC_SM == 750)
#define RTC_WARP_SIZE 32

#define RTC_INLINE __device__ __forceinline__
#define RTC_UNROLL _Pragma("unroll")

#define RTC_CEIL_DIV(a, b) (((a) + (b) - 1) / (b))
#define RTC_MAX(a, b) ((a) > (b) ? (a) : (b))
#define RTC_MIN(a, b) ((a) < (b) ? (a) : (b))

// Fixed-width integer aliases (always safe regardless of compiler built-in typedefs)
using i8  = signed char;
using u8  = unsigned char;
using i16 = short;
using u16 = unsigned short;
using i32 = int;
using u32 = unsigned int;
#if defined(__INT64_TYPE__)
    using i64 = __INT64_TYPE__;
    using u64 = __UINT64_TYPE__;
#else
    using i64 = long long;
    using u64 = unsigned long long;
#endif

// Standard fixed-width names for ported EXL3 kernels when <cstdint> is absent
#if !RTC_ROCM && !defined(__RTC_STDINT_DEFINED__)
    #define __RTC_STDINT_DEFINED__
    using int8_t   = i8;
    using uint8_t  = u8;
    using int16_t  = i16;
    using uint16_t = u16;
    using int32_t  = i32;
    using uint32_t = u32;
    using int64_t  = i64;
    using uint64_t = u64;
#endif

#if RTC_ROCM
    #define RTC_INF __builtin_inff()
    RTC_INLINE float rtc_fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
    RTC_INLINE float rtc_fminf(float a, float b) { return __builtin_fminf(a, b); }
    RTC_INLINE float rtc_fabsf(float x)          { return __builtin_fabsf(x); }
    RTC_INLINE float rtc_int_as_float(i32 x)     { return __builtin_bit_cast(float, x); }
    RTC_INLINE i32   rtc_float_as_int(float x)   { return __builtin_bit_cast(i32, x); }
#else
    #define RTC_INF __int_as_float(0x7f800000)
    RTC_INLINE float rtc_fmaxf(float a, float b) { return fmaxf(a, b); }
    RTC_INLINE float rtc_fminf(float a, float b) { return fminf(a, b); }
    RTC_INLINE float rtc_fabsf(float x)          { return fabsf(x); }
    RTC_INLINE float rtc_int_as_float(i32 x)     { return __int_as_float(x); }
    RTC_INLINE i32   rtc_float_as_int(float x)   { return __float_as_int(x); }
#endif
