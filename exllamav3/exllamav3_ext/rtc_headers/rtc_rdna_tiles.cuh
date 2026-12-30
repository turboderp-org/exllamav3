#pragma once

// Self-contained RDNA tile-plan & exact-integer trellis pair decoder for hipRTC.
// Zero <hip/hip_runtime.h> or system headers; matches rocm/quant/exl3_gemv_tiles_rdna.cuh.

#include "rtc_types.cuh"

#if RTC_ROCM

#include "rtc_compat.cuh"

#ifndef RTC_EXL3_HALF_BITS
    #define RTC_EXL3_HALF_BITS(ka) (16 + (ka))
#endif

typedef __attribute__((address_space(1))) const u32  rtc_exl3_g_u32;
typedef __attribute__((address_space(1))) const char rtc_exl3_g_char;

RTC_INLINE int rtc_exl3_uni(int x)
{
    return __builtin_amdgcn_readfirstlane(x);
}

template <typename T>
RTC_INLINE T* rtc_exl3_uni_ptr(T* p)
{
    u64 v = (u64) p;
    u32 lo = __builtin_amdgcn_readfirstlane((u32) v);
    u32 hi = __builtin_amdgcn_readfirstlane((u32) (v >> 32));
    return (T*) (((u64) hi << 32) | (u64) lo);
}

RTC_INLINE void rtc_exl3_opaque(u32& v)
{
    asm volatile("" : "+v"(v));
}

RTC_INLINE u32 rtc_exl3_ld_g(rtc_exl3_g_char* base, u32 off)
{
    return *(rtc_exl3_g_u32*) (base + off);
}

template <u32 C, u32 D, bool HI>
RTC_INLINE u32 rtc_exl3_hmul16(u32 src)
{
    constexpr u32 k_hi = C & 0xffff0000u;
    constexpr u32 c_lo = C & 0xffffu;
    u32 r, p;
    if constexpr (D == 0u)
    {
        if constexpr (HI)
            asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(r) : "v"(src), "s"(k_hi));
        else
            asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(src), "s"(k_hi));
    }
    else
    {
        constexpr u32 d = D;
        if constexpr (HI)
            asm("v_pk_mad_u16 %0, %1, %2, %3" : "=v"(r) : "v"(src), "s"(k_hi), "s"(d));
        else
            asm("v_pk_mad_u16 %0, %1, %2, %3 op_sel_hi:[0,1,1]" : "=v"(r) : "v"(src), "s"(k_hi), "s"(d));
    }
    if constexpr (HI)
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(p) : "v"(src), "s"(c_lo), "v"(r));
    else
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(src), "s"(c_lo), "v"(r));
    return p;
}

template <int cb, bool HI>
RTC_INLINE u32 rtc_exl3_hash16(u32 src)
{
    if constexpr (cb == 0) return rtc_exl3_hmul16<89226354u, 64248484u, HI>(src);
    if constexpr (cb == 1) return rtc_exl3_hmul16<0xCBAC1FEDu, 0u, HI>(src);
    if constexpr (cb == 2) return rtc_exl3_hmul16<0x83DCD12Du, 0u, HI>(src);
    return 0u;
}

template <int cb>
RTC_INLINE rtc_half2 rtc_exl3_decode_pair(u32 p0, u32 p1)
{
    if constexpr (cb == 2)
    {
        u32 s = __builtin_amdgcn_sad_u8(p0, 0u, 0x64006400u);
        s = __builtin_amdgcn_sad_hi_u8(p1, 0u, s);
        const rtc_half2 u = rtc_h2_from_u32(s);
        const rtc_half2 k_inv_h2 = rtc_h2_splat_u16(0x1eeeu);
        const rtc_half2 k_bias_h2 = rtc_h2_splat_u16(0xc931u);
        return rtc_h2_fma(u, k_inv_h2, k_bias_h2);
    }
    else
    {
        p0 = rtc_lop3_6a(p0, 0x8fff8fffu, 0x3b603b60u);
        p1 = rtc_lop3_6a(p1, 0x8fff8fffu, 0x3b603b60u);
        const rtc_half2 x0 = rtc_h2_from_u32(p0);
        const rtc_half2 x1 = rtc_h2_from_u32(p1);
        return rtc_h2_add(rtc_h2_lows(x0, x1), rtc_h2_highs(x0, x1));
    }
}

template <int cb, bool HI0, bool HI1>
RTC_INLINE rtc_half2 rtc_exl3_dq_pair(u32 src0, u32 src1)
{
    return rtc_exl3_decode_pair<cb>(rtc_exl3_hash16<cb, HI0>(src0), rtc_exl3_hash16<cb, HI1>(src1));
}

template <int bits>
struct RtcExl3Width
{
    static constexpr bool half = bits > 16;
    static constexpr int ka = half ? bits - 16 : bits;
    static constexpr int tile_bytes = half ? 16 * (2 * ka + 1) : 32 * bits;
    static constexpr int tile_u16 = tile_bytes / 2;
};

template <int bits>
struct RtcExl3RawCount
{
    static constexpr int R = RtcExl3Width<bits>::half ? 4 : ((bits <= 4) ? 2 : 3);
};

template <int bits>
struct RtcExl3LanePlan
{
    static constexpr int R = RtcExl3RawCount<bits>::R;
    u32 off[R];
    int sh[R / 2];
};

template <int bits>
RTC_INLINE void rtc_exl3_dq8_idx(int t_offset, int& i0, int& i2, int& s2)
{
    int b1 = (t_offset + 257) * bits;
    int b0 = b1 - 16;
    int b2 = b1 + bits * 7;
    i0 = (b0 / 32) % (bits * 256 / 32);
    s2 = ((b2 - 1) / 32 + 1) * 32 - b2;
    i2 = ((b2 - 1) / 32) % (bits * 256 / 32);
}

template <int bits>
RTC_INLINE RtcExl3LanePlan<bits> rtc_exl3_lane_plan(int lane)
{
    RtcExl3LanePlan<bits> p;
    const int t_offset = lane << 3;
    if constexpr (RtcExl3Width<bits>::half)
    {
        constexpr int KA = RtcExl3Width<bits>::ka;
        constexpr int bits2 = 2 * KA + 1;
        constexpr int words = 4 * bits2;
        constexpr int gspan = 18 + 3 * KA;
        const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
        const int e3 = e7 - 2 * bits2;
        const int hi7 = (e7 - 1) / 32, lo7 = (e7 - gspan) / 32;
        const int hi3 = (e3 - 1) / 32, lo3 = (e3 - gspan) / 32;
        p.off[0] = (u32) ((lo7 % words) * 4); p.off[1] = (u32) ((hi7 % words) * 4); p.sh[0] = (hi7 + 1) * 32 - e7;
        p.off[2] = (u32) ((lo3 % words) * 4); p.off[3] = (u32) ((hi3 % words) * 4); p.sh[1] = (hi3 + 1) * 32 - e3;
    }
    else if constexpr (bits == 1)
    {
        int i1 = t_offset >> 5;
        p.off[1] = (u32) (i1 * 4);
        p.off[0] = (u32) (((i1 + 7) & 7) * 4);
        p.sh[0] = (~t_offset) & 24;
    }
    else if constexpr (bits == 2)
    {
        int i1 = t_offset >> 4;
        p.off[1] = (u32) (i1 * 4);
        p.off[0] = (u32) (((i1 + 15) & 15) * 4);
        p.sh[0] = ((~t_offset) & 8) << 1;
    }
    else if constexpr (bits == 4)
    {
        int i1 = t_offset >> 3;
        p.off[1] = (u32) (i1 * 4);
        p.off[0] = (u32) (((i1 + 31) & 31) * 4);
        p.sh[0] = 20;
    }
    else if constexpr (bits == 3)
    {
        int i0, i2, s2;
        rtc_exl3_dq8_idx<bits>(t_offset, i0, i2, s2);
        p.off[0] = (u32) (i0 * 4); p.off[1] = (u32) (i2 * 4); p.sh[0] = s2;
    }
    else
    {
        constexpr int words = 8 * bits;
        const int b_hi = (t_offset + 264) * bits;
        const int i2 = (b_hi - 1) >> 5;
        p.off[0] = (u32) (((i2 - 2) % words) * 4);
        p.off[1] = (u32) (((i2 - 1) % words) * 4);
        p.off[2] = (u32) ((i2 % words) * 4);
        p.sh[0] = ((i2 + 1) << 5) - b_hi;
    }
    return p;
}

template <typename PairDec, typename OutT>
RTC_INLINE void rtc_exl3_dq8_1bit_fast(u32 a, u32 b, int shift, OutT& o0, OutT& o1, OutT& o2, OutT& o3)
{
    b = rtc_funnelshift_r(b, a, (u32) shift);
    o0 = PairDec::template decode<false, false>(b >> 7, b >> 6);
    o1 = PairDec::template decode<false, false>(b >> 5, b >> 4);
    o2 = PairDec::template decode<false, false>(b >> 3, b >> 2);
    o3 = PairDec::template decode<false, false>(b >> 1, b);
}

template <typename PairDec, typename OutT>
RTC_INLINE void rtc_exl3_dq8_2bits_fast(u32 a, u32 b, int shift, OutT& o0, OutT& o1, OutT& o2, OutT& o3)
{
    b = rtc_funnelshift_r(b, a, (u32) shift);
    o0 = PairDec::template decode<false, false>(b >> 14, b >> 12);
    o1 = PairDec::template decode<false, false>(b >> 10, b >> 8);
    o2 = PairDec::template decode<false, false>(b >> 6,  b >> 4);
    o3 = PairDec::template decode<false, false>(b >> 2,  b);
}

template <typename PairDec, typename OutT>
RTC_INLINE void rtc_exl3_dq8_4bits_fast(u32 a, u32 b, OutT& o0, OutT& o1, OutT& o2, OutT& o3)
{
    u32 s = rtc_funnelshift_r(b, a, 20u);
    o0 = PairDec::template decode<false, false>(s >> 8, s >> 4);
    o1 = PairDec::template decode<false, true >(s,      b);
    o2 = PairDec::template decode<false, false>(b >> 12, b >> 8);
    o3 = PairDec::template decode<false, false>(b >> 4,  b);
}

template <int bits, typename PairDec, typename OutT>
RTC_INLINE void rtc_exl3_dq8_3bits_fast(u32 a, u32 b, int s2, OutT& o0, OutT& o1, OutT& o2, OutT& o3)
{
    u32 w7 = rtc_fshift(b, a, s2);
    u32 w6 = w7 >> bits;
    u32 w5 = w6 >> bits;
    u32 w4 = w5 >> bits;
    u32 w3 = rtc_fshift(b, a, s2 + bits * 4);
    u32 w2 = w3 >> bits;
    u32 w1 = w2 >> bits;
    u32 w0 = w1 >> bits;
    o0 = PairDec::template decode<false, false>(w0, w1);
    o1 = PairDec::template decode<false, false>(w2, w3);
    o2 = PairDec::template decode<false, false>(w4, w5);
    o3 = PairDec::template decode<false, false>(w6, w7);
}

template <int KA, typename PairDec, typename OutT>
RTC_INLINE void rtc_exl3_dq8_half_fast(const u32* raw, int s7, int s3, OutT& o0, OutT& o1, OutT& o2, OutT& o3)
{
    u32 w7 = rtc_funnelshift_r(raw[1], raw[0], (u32) s7);
    u32 w6 = w7 >> (KA + 1);
    u32 w5 = w6 >> KA;
    u32 w4 = w5 >> (KA + 1);
    u32 w3 = rtc_funnelshift_r(raw[3], raw[2], (u32) s3);
    u32 w2 = w3 >> (KA + 1);
    u32 w1 = w2 >> KA;
    u32 w0 = w1 >> (KA + 1);
    o0 = PairDec::template decode<false, false>(w0, w1);
    o1 = PairDec::template decode<false, false>(w2, w3);
    o2 = PairDec::template decode<false, false>(w4, w5);
    o3 = PairDec::template decode<false, false>(w6, w7);
}

template <int cb>
struct RtcExl3Fp16PairDec
{
    template <bool HI0, bool HI1>
    static RTC_INLINE rtc_half2 decode(u32 src0, u32 src1)
    {
        return rtc_exl3_dq_pair<cb, HI0, HI1>(src0, src1);
    }
};

template <int bits, typename PairDec, typename OutT>
RTC_INLINE void rtc_exl3_dq_tile_decode_impl
(
    const u32* raw,
    const RtcExl3LanePlan<bits>& lp,
    OutT& o0, OutT& o1, OutT& o2, OutT& o3
)
{
    if constexpr (RtcExl3Width<bits>::half)
        rtc_exl3_dq8_half_fast<RtcExl3Width<bits>::ka, PairDec, OutT>(raw, lp.sh[0], lp.sh[1], o0, o1, o2, o3);
    else if constexpr (bits == 1)
        rtc_exl3_dq8_1bit_fast<PairDec, OutT>(raw[0], raw[1], lp.sh[0], o0, o1, o2, o3);
    else if constexpr (bits == 2)
        rtc_exl3_dq8_2bits_fast<PairDec, OutT>(raw[0], raw[1], lp.sh[0], o0, o1, o2, o3);
    else if constexpr (bits == 4)
        rtc_exl3_dq8_4bits_fast<PairDec, OutT>(raw[0], raw[1], o0, o1, o2, o3);
    else if constexpr (bits == 3)
        rtc_exl3_dq8_3bits_fast<bits, PairDec, OutT>(raw[0], raw[1], lp.sh[0], o0, o1, o2, o3);
    else if constexpr (bits == 5)
    {
        u32 lo  = rtc_funnelshift_r(raw[2], raw[1], (u32) lp.sh[0]);
        u32 mid = rtc_funnelshift_r(raw[1], raw[0], (u32) lp.sh[0]);
        u32 m0  = rtc_funnelshift_r(lo, mid, 20u);
        o0 = PairDec::template decode<false, false>(m0 >> 15, m0 >> 10);
        o1 = PairDec::template decode<false, false>(m0 >> 5,  m0);
        o2 = PairDec::template decode<false, false>(lo >> 15, lo >> 10);
        o3 = PairDec::template decode<false, false>(lo >> 5,  lo);
    }
    else if constexpr (bits == 6)
    {
        u32 lo  = rtc_funnelshift_r(raw[2], raw[1], (u32) lp.sh[0]);
        u32 mid = rtc_funnelshift_r(raw[1], raw[0], (u32) lp.sh[0]);
        u32 m0  = rtc_funnelshift_r(lo, mid, 18u);
        o0 = PairDec::template decode<false, false>(mid >> 10, mid >> 4);
        o1 = PairDec::template decode<false, false>(m0 >> 12,  m0 >> 6);
        o2 = PairDec::template decode<false, false>(m0,        lo >> 12);
        o3 = PairDec::template decode<false, false>(lo >> 6,   lo);
    }
    else if constexpr (bits == 7)
    {
        u32 lo  = rtc_funnelshift_r(raw[2], raw[1], (u32) lp.sh[0]);
        u32 mid = rtc_funnelshift_r(raw[1], raw[0], (u32) lp.sh[0]);
        u32 hi  = raw[0] >> lp.sh[0];
        u32 m0  = rtc_funnelshift_r(lo, mid, 21u);
        u32 w0  = rtc_funnelshift_r(mid, hi, 17u);
        o0 = PairDec::template decode<false, false>(w0,       mid >> 10);
        o1 = PairDec::template decode<false, false>(m0 >> 14, m0 >> 7);
        o2 = PairDec::template decode<false, false>(m0,       lo >> 14);
        o3 = PairDec::template decode<false, false>(lo >> 7,  lo);
    }
    else
    {
        u32 w0 = rtc_funnelshift_r(raw[1], raw[0], 24u);
        u32 w4 = rtc_funnelshift_r(raw[2], raw[1], 24u);
        o0 = PairDec::template decode<false, true >(w0,        raw[1]);
        o1 = PairDec::template decode<false, false>(raw[1] >> 8, raw[1]);
        o2 = PairDec::template decode<false, true >(w4,        raw[2]);
        o3 = PairDec::template decode<false, false>(raw[2] >> 8, raw[2]);
    }
}

template <int bits, int cb>
RTC_INLINE void rtc_exl3_dq_tile_decode
(
    const u32* raw,
    const RtcExl3LanePlan<bits>& lp,
    RtcFragB& frag0,
    RtcFragB& frag1
)
{
    rtc_exl3_dq_tile_decode_impl<bits, RtcExl3Fp16PairDec<cb>, rtc_half2>(raw, lp, frag0[0], frag0[1], frag1[0], frag1[1]);
}

#endif  // RTC_ROCM
