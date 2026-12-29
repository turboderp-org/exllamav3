#pragma once

// Self-contained EXL3 codebook decoders (cb=0: 3inst, cb=1: mcg, cb=2: mul1, cb=102: raw mul1)
// for NVRTC and hipRTC. Bit-identical to quant/codebook.cuh with zero system headers.

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

// Decode two mul1 (cb == 2) entries from precomputed products x0 = idx0 * 0x83DCD12D, x1 = idx1 * 0x83DCD12D
RTC_INLINE rtc_half2 rtc_decode_mul1_product_2(u32 x0, u32 x1)
{
    const u32 acc = 0x6400u;  // 0x6400 -> 1024.0 .. 0x67FF -> 2047.0
    u32 sum0 = rtc_dp4a_uu(x0, 0x01010101u, acc);
    u32 sum1 = rtc_dp4a_uu(x1, 0x01010101u, acc);
    rtc_half2 h01 = rtc_h2_from_u32(rtc_byte_perm(sum0, sum1, 0x5410u));
    rtc_half2 k_inv = rtc_h2_from_u32(0x1eee1eeeu);   //  0.00677 = 1 / 147.7
    rtc_half2 k_bias = rtc_h2_from_u32(0xc931c931u);  // -10.39 = (-1024.0 - 510.0) * k_inv
    return rtc_h2_fma(h01, k_inv, k_bias);
}

// Decode two mcg (cb == 1) entries from precomputed products
RTC_INLINE rtc_half2 rtc_decode_mcg_product_2(u32 x0, u32 x1)
{
    x0 = rtc_lop3_6a(x0, 0x8fff8fffu, 0x3b603b60u);
    x1 = rtc_lop3_6a(x1, 0x8fff8fffu, 0x3b603b60u);
    rtc_half2 xu0 = rtc_h2_from_u32(x0);
    rtc_half2 xu1 = rtc_h2_from_u32(x1);
    return rtc_h2_add(rtc_h2_lows(xu0, xu1), rtc_h2_highs(xu0, xu1));
}

template <int cb>
RTC_INLINE rtc_half rtc_decode_3inst(u32 x)
{
    if constexpr (cb == 0)
    {
        x = x * 89226354u + 64248484u;
        x = rtc_lop3_6a(x, 0x8fff8fffu, 0x3b603b60u);
        rtc_half2 xu = rtc_h2_from_u32(x);
        return rtc_h_add(rtc_h2_lo(xu), rtc_h2_hi(xu));
    }
    else if constexpr (cb == 1)
    {
        x *= 0xCBAC1FEDu;
        x = rtc_lop3_6a(x, 0x8fff8fffu, 0x3b603b60u);
        rtc_half2 xu = rtc_h2_from_u32(x);
        return rtc_h_add(rtc_h2_lo(xu), rtc_h2_hi(xu));
    }
    else if constexpr (cb == 2)
    {
        x *= 0x83DCD12Du;
        u32 sum = rtc_dp4a_uu(x, 0x01010101u, 0x6400u);
        return rtc_h_fma(rtc_h_from_u16((u16) sum), rtc_h_from_u16(0x1eeeu), rtc_h_from_u16(0xc931u));
    }
}

template <int cb>
RTC_INLINE rtc_half2 rtc_decode_3inst_2(u32 x0, u32 x1)
{
    if constexpr (cb == 0)
    {
        x0 = x0 * 89226354u + 64248484u;
        x1 = x1 * 89226354u + 64248484u;
        x0 = rtc_lop3_6a(x0, 0x8fff8fffu, 0x3b603b60u);
        x1 = rtc_lop3_6a(x1, 0x8fff8fffu, 0x3b603b60u);
        rtc_half2 xu0 = rtc_h2_from_u32(x0);
        rtc_half2 xu1 = rtc_h2_from_u32(x1);
        return rtc_h2_add(rtc_h2_lows(xu0, xu1), rtc_h2_highs(xu0, xu1));
    }
    else if constexpr (cb == 1)
    {
        x0 *= 0xCBAC1FEDu;
        x1 *= 0xCBAC1FEDu;
        return rtc_decode_mcg_product_2(x0, x1);
    }
    else if constexpr (cb == 2)
    {
        x0 *= 0x83DCD12Du;
        x1 *= 0x83DCD12Du;
        return rtc_decode_mul1_product_2(x0, x1);
    }
    else if constexpr (cb == 102)
    {
        // Raw mul1 (1024 + byte_sum as exact fp16): caller applies k_inv / k_bias in fp32 epilogue
        x0 *= 0x83DCD12Du;
        x1 *= 0x83DCD12Du;
        u32 sum0 = rtc_dp4a_uu(x0, 0x01010101u, 0x6400u);
        u32 sum1 = rtc_dp4a_uu(x1, 0x01010101u, 0x6400u);
        return rtc_h2_from_u32(rtc_byte_perm(sum0, sum1, 0x5410u));
    }
}
