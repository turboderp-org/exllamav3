#pragma once

#include <cstdint>

// FP4 (e2m1) and FP8 (e4m3fn) element formats shared by checkpoint dequant and the NVFP4 KV cache

__device__ __forceinline__ float e2m1_to_float(uint32_t nib)
{
    const float lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float v = lut[nib & 7];
    return (nib & 8) ? -v : v;
}

__device__ __forceinline__ float e4m3_to_float(uint32_t b)
{
    // e4m3fn: bias 7, no infinities, 0x7f / 0xff are NaN
    uint32_t sign = b >> 7, exp = (b >> 3) & 0xf, man = b & 7;
    float v;
    if (exp == 0) v = ldexpf((float) man, -9);
    else if (exp == 15 && man == 7) v = __int_as_float(0x7fc00000);
    else v = ldexpf(1.0f + (float) man / 8.0f, (int) exp - 7);
    return sign ? -v : v;
}

// x finite, in [2^-9, 448]; round to nearest even
__device__ __forceinline__ uint8_t float_to_e4m3_rn(float x)
{
    if (x < 0.015625f) return (uint8_t) rintf(x * 512.0f);   // subnormal, m * 2^-9 (m == 8 is 2^-6, still correct)
    uint32_t u = __float_as_uint(x);
    uint32_t e = (u >> 23) - 120;                              // fp32 bias 127 -> e4m3 bias 7
    uint32_t m = (u >> 20) & 7;
    uint32_t rem = u & 0xfffff;
    if (rem > 0x80000 || (rem == 0x80000 && (m & 1))) m++;
    if (m == 8) { m = 0; e++; }
    return (uint8_t) ((e << 3) | m);
}
