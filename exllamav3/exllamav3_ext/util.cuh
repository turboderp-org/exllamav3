#pragma once

#include <cstdio>
#include <cuda_fp16.h>
#if !defined(USE_ROCM) || defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cublas_v2.h>
#include <c10/util/Exception.h>

typedef struct __align__(8) half4
{
    half2 x;
    half2 y;
    __device__ half4() = default;
    __device__ half4(half2 x_, half2 y_) : x(x_), y(y_) {}
    __device__ half4(half h0, half h1, half h2, half h3) :
         x(__halves2half2(h0, h1)),
         y(__halves2half2(h2, h3)) {}
}
half4;

#if !defined(USE_ROCM) || defined(__HIPCC__)
typedef struct __align__(8) bfloat164
{
    __nv_bfloat162 x;
    __nv_bfloat162 y;
    __device__ bfloat164() = default;
    __device__ bfloat164(__nv_bfloat162 x_, __nv_bfloat162 y_): x(x_), y(y_) {}
    __device__ bfloat164(__nv_bfloat16 b0, __nv_bfloat16 b1, __nv_bfloat16 b2, __nv_bfloat16 b3) :
        x(__halves2bfloat162(b0, b1)),
        y(__halves2bfloat162(b2, b3)) {}
}
bfloat164;
#endif

typedef struct __align__(16) half8
{
    half2 x;
    half2 y;
    half2 z;
    half2 w;
     __device__ half8() = default;
     __device__ half8(half2 x_, half2 y_, half2 z_, half2 w_) : x(x_), y(y_), z(z_), w(w_) {}
     __device__ half8(half h0, half h1, half h2, half h3, half h4, half h5, half h6, half h7) :
         x(__halves2half2(h0, h1)),
         y(__halves2half2(h2, h3)),
         z(__halves2half2(h4, h5)),
         w(__halves2half2(h6, h7)) {}
}
half8;

struct Dim3
{
    int m;
    int k;
    int n;
    inline __device__ int numel_a() { return m * k; }
    inline __device__ int numel_b() { return k * n; }
    inline __device__ int numel_c() { return m * n; }
};

#define READ128(__x, __y) ((uint4*)&__x)[0] = ((uint4*)(__y))[0];
#define WRITE128(__x, __y) ((uint4*)__x)[0] = ((uint4*)(&__y))[0];
#define READ64(__x, __y) ((uint2*)&__x)[0] = ((uint2*)(__y))[0];
#define WRITE64(__x, __y) ((uint2*)__x)[0] = ((uint2*)(&__y))[0];

#define LOW_TO_FLOAT(__x) __half2float(__low2half(__x))
#define HIGH_TO_FLOAT(__x) __half2float(__high2half(__x))

#define LOW_TO_FLOAT(__x) __half2float(__low2half(__x))
#define HIGH_TO_FLOAT(__x) __half2float(__high2half(__x))

#define CLAMP(__x, __min, __max) fmaxf(__min, fminf(__x, __max))
#define CLAMP_FP16(__x) CLAMP(__x, -65504.0f, 65504.0f)

#define SWAP16(__x) __byte_perm(__x, 0, 0x1032)

union half2_uint32
{
    uint32_t as_uint32;
    half2 as_half2;
    __device__ half2_uint32(uint32_t val) : as_uint32(val) {}
    __device__ half2_uint32(half2 val) : as_half2(val) {}
    __device__ half2_uint32() : as_uint32(0) {}
};

union half_uint16
{
    uint16_t as_uint16;
    half as_half;
    __device__ half_uint16(uint16_t val) : as_uint16(val) {}
    __device__ half_uint16(half val) : as_half(val) {}
    __device__ half_uint16() : as_uint16(0) {}
};

#ifndef cuda_check
// Raise (with a Python stack trace) rather than exit: every entry point is a Python binding. A
// non-sticky error is consumed first, so a caller that catches the exception doesn't see the same
// error again from the next unrelated CUDA call
#define cuda_check(ans) { gpu_assert((ans), __FILE__, __LINE__); }
inline void gpu_assert(cudaError_t code, const char *file, int line)
{
    if (code != cudaSuccess)
    {
#if defined(USE_ROCM)
        (void) cudaGetLastError();
        TORCH_CHECK(false, "CUDA error: ", cudaGetErrorString(code), " (", file, ":", line, ")");
#else
        TORCH_CHECK(false, "CUDA error ", (int) code, " (", file, ":", line, ")");
#endif
    }
}
#endif

inline const char* cublasGetErrorString(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:           return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:   return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED:      return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE:     return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH:     return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR:     return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED:  return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR:    return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED:     return "CUBLAS_STATUS_NOT_SUPPORTED";
#if !defined(USE_ROCM)
        // (hipify maps this onto HIPBLAS_STATUS_INTERNAL_ERROR, a duplicate case)
        case CUBLAS_STATUS_LICENSE_ERROR:     return "CUBLAS_STATUS_LICENSE_ERROR";
#endif
        default:                              return "Unknown cuBLAS status";
    }
}

#define cublas_check(ans) { cublas_assert((ans), __FILE__, __LINE__); }
inline void cublas_assert(cublasStatus_t code, const char *file, int line)
{
    TORCH_CHECK(code == CUBLAS_STATUS_SUCCESS, "cuBLAS error: ", cublasGetErrorString(code), " (", file, ":", line, ")");
}

__device__ inline float fxor(float v, uint32_t mask)
{
    uint32_t* vi = reinterpret_cast<uint32_t*>(&v);
    *vi ^= mask;
    return v;
}

__device__ inline half2 h2xor(half2 v, uint32_t mask)
{
    uint32_t* vi = reinterpret_cast<uint32_t*>(&v);
    *vi ^= mask;
    return v;
}

// sin/cos of an fp32 angle of any practical size (RoPE angles reach position * inv_freq). The build
// uses fast math, which turns sinf/cosf/sincosf into the hardware approximations; those reduce the
// argument with an fp32 multiply by 1/(2 pi), so their error grows with |x| (about one fp32 ulp of
// the angle). Reduce to [-pi, pi] exactly instead (two-part 2 pi constant, FMA steps) and apply the
// approximation only to the reduced argument, where its absolute error is ~2^-21.4
__device__ __forceinline__ void sincos_accurate(float x, float* s, float* c)
{
    const float k = rintf(x * 0.15915494309189535f);
    float r = fmaf(-k, 6.28318548202514648f, x);
    r = fmaf(-k, -1.74845553e-7f, r);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    __sincosf(r, s, c);
#else
    // Host pass of a .cpp that includes this header: the body is parsed, never run, and the
    // intrinsic is only declared under the device compilers (glibc declares a __sincosf of its
    // own, MSVC's CRT does not)
    *s = sinf(r);
    *c = cosf(r);
#endif
}

#define NEG_INF_F16 __ushort_as_half(0xFC00)
#define POS_INF_F16 __ushort_as_half(0x7C00)
