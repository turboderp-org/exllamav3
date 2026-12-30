#pragma once

// Self-contained EXL3 trellis window extraction (RtcDqLaneMeta + rtc_dq_extract_w8_pre)
// for NVRTC and hipRTC. Bit-identical to quant/exl3_dq.cuh with zero system headers.

#include "rtc_types.cuh"
#include "rtc_ptx.cuh"

template <int words>
RTC_INLINE int rtc_dq_wrap_idx(int i)
{
    return i >= words ? i - words : i;
}

template <int bits, bool half_k = false>
struct RtcDqLaneMeta
{
    u32 p0;

    RTC_INLINE RtcDqLaneMeta(int lane_id)
    {
        const int t_offset = lane_id << 3;
        p0 = (u32) lane_id;
        if constexpr (half_k)
        {
            constexpr int bits2 = 2 * bits + 1;
            constexpr int words = 4 * bits2;
            constexpr int gspan = 18 + 3 * bits;
            const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
            const int e3 = e7 - 2 * bits2;
            u32 hi7 = (u32) rtc_dq_wrap_idx<words>((e7 - 1) >> 5);
            u32 s7  = (u32) ((-e7) & 31);
            if constexpr (bits <= 2)
            {
                u32 lo7 = hi7 ? hi7 - 1u : (u32) (words - 1);
                p0 = lo7 | (hi7 << 5) | (s7 << 10);
            }
            else
            {
                u32 lo7 = (u32) rtc_dq_wrap_idx<words>((e7 - gspan) >> 5);
                u32 lo3 = (u32) rtc_dq_wrap_idx<words>((e3 - gspan) >> 5);
                u32 hi3 = (u32) rtc_dq_wrap_idx<words>((e3 - 1) >> 5);
                u32 s3  = (u32) ((-e3) & 31);
                p0 = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
            }
        }
        else if constexpr (bits == 3)
        {
            const int b1 = (t_offset + 257) * 3;
            const int b0 = b1 - 16;
            const int b2 = b1 + 21;
            u32 i0 = (u32) rtc_dq_wrap_idx<24>(b0 >> 5);
            u32 i1 = (u32) rtc_dq_wrap_idx<24>((b2 - 1) >> 5);
            u32 s0 = (u32) ((-b2) & 31);
            p0 = i0 | (i1 << 5) | (s0 << 10);
        }
        else if constexpr (bits == 5)
        {
            const u32 idx2 = (u32) (((40 * lane_id + 1319) >> 5) - 40);
            const u32 idx1 = idx2 - 1u;
            const u32 idx0 = idx1 ? idx1 - 1u : 39u;
            const u32 sh   = (u32) ((24 - (lane_id << 3)) & 31);
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
        else if constexpr (bits == 6)
        {
            const u32 idx2 = (u32) (((48 * lane_id + 1583) >> 5) - 48);
            const u32 idx1 = idx2 - 1u;
            const u32 idx0 = idx1 ? idx1 - 1u : 47u;
            const u32 sh   = (lane_id & 1) ? 0u : 16u;
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
        else if constexpr (bits == 7)
        {
            const int i0 = (56 * lane_id + 1783) >> 5;
            u32 idx0 = (u32) (i0 >= 56 ? i0 - 56 : i0);
            u32 idx1 = idx0 == 55u ? 0u : idx0 + 1u;
            u32 idx2 = idx1 == 55u ? 0u : idx1 + 1u;
            u32 sh   = (u32) (((lane_id + 1) & 3) << 3);
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
    }
};

template <int bits, bool half_k = false>
RTC_INLINE void rtc_dq_extract_w8_pre
(
    const u32* ptr,
    const RtcDqLaneMeta<bits, half_k>& m,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7
)
{
    if constexpr (half_k && bits <= 2)
    {
        const u32 a = ptr[m.p0 & 31u];
        const u32 b = ptr[(m.p0 >> 5) & 31u];
        const int s0 = (int) ((m.p0 >> 10) & 31u);
        const u32 hi = a >> s0;
        u32 t7 = rtc_funnelshift_r(b, a, s0);
        u32 t3;
        if constexpr (bits == 1)
        {
            RTC_FSHF_IMM(t3, t7, hi, 6);
            w7 = t7 & 0xffffu;
            RTC_BFE16_IMM(w6, t7, 2); RTC_BFE16_IMM(w5, t7, 3); RTC_BFE16_IMM(w4, t7, 5);
            w3 = t3 & 0xffffu;
            RTC_BFE16_IMM(w2, t3, 2); RTC_BFE16_IMM(w1, t3, 3); RTC_BFE16_IMM(w0, t3, 5);
        }
        else
        {
            RTC_FSHF_IMM(t3, t7, hi, 10);
            w7 = t7 & 0xffffu;
            RTC_BFE16_IMM(w6, t7, 3); RTC_BFE16_IMM(w5, t7, 5); RTC_BFE16_IMM(w4, t7, 8);
            w3 = t3 & 0xffffu;
            RTC_BFE16_IMM(w2, t3, 3); RTC_BFE16_IMM(w1, t3, 5); RTC_BFE16_IMM(w0, t3, 8);
        }
    }
    else if constexpr (half_k)
    {
        const u32 lo7 = m.p0 & 31u;
        const u32 hi7 = (m.p0 >> 5) & 31u;
        const u32 s7  = (m.p0 >> 10) & 31u;
        const u32 lo3 = (m.p0 >> 15) & 31u;
        const u32 hi3 = (m.p0 >> 20) & 31u;
        const u32 s3  = (m.p0 >> 25) & 31u;
        u32 t7 = rtc_funnelshift_r(ptr[hi7], ptr[lo7], s7);
        w7 = t7 & 0xffffu;
        w6 = rtc_bfe16_const<bits + 1>(t7);
        w5 = rtc_bfe16_const<2 * bits + 1>(t7);
        w4 = rtc_bfe16_const<3 * bits + 2>(t7);
        u32 t3 = rtc_funnelshift_r(ptr[hi3], ptr[lo3], s3);
        w3 = t3 & 0xffffu;
        w2 = rtc_bfe16_const<bits + 1>(t3);
        w1 = rtc_bfe16_const<2 * bits + 1>(t3);
        w0 = rtc_bfe16_const<3 * bits + 2>(t3);
    }
    else if constexpr (bits == 1)
    {
        int t_offset = (int) m.p0 << 3;
        u32 i1 = t_offset >> 5;
        u32 i0 = (i1 + 7) & 7;
        u32 a = ptr[i0];
        u32 b = ptr[i1];
        b = rtc_funnelshift_r(b, a, (~t_offset) & 24);
        w7 = b & 0xffffu;
        RTC_BFE16_IMM(w6, b, 1); RTC_BFE16_IMM(w5, b, 2); RTC_BFE16_IMM(w4, b, 3);
        RTC_BFE16_IMM(w3, b, 4); RTC_BFE16_IMM(w2, b, 5); RTC_BFE16_IMM(w1, b, 6); RTC_BFE16_IMM(w0, b, 7);
    }
    else if constexpr (bits == 2)
    {
        int t_offset = (int) m.p0 << 3;
        u32 i1 = t_offset >> 4;
        u32 i0 = (i1 + 15) & 15;
        u32 a = ptr[i0];
        u32 b = ptr[i1];
        b = rtc_funnelshift_r(b, a, ((~t_offset) & 8) << 1);
        w7 = b & 0xffffu;
        RTC_BFE16_IMM(w6, b, 2); RTC_BFE16_IMM(w5, b, 4); RTC_BFE16_IMM(w4, b, 6);
        RTC_BFE16_IMM(w3, b, 8); RTC_BFE16_IMM(w2, b, 10); RTC_BFE16_IMM(w1, b, 12); RTC_BFE16_IMM(w0, b, 14);
    }
    else if constexpr (bits == 3)
    {
        const u32 a = ptr[m.p0 & 31u];
        const u32 b = ptr[(m.p0 >> 5) & 31u];
        const int s0 = (int) ((m.p0 >> 10) & 31u);
        const u32 hi = a >> s0;
        u32 t7 = rtc_funnelshift_r(b, a, s0);
        u32 t3;
        RTC_FSHF_IMM(t3, t7, hi, 12);
        w7 = t7 & 0xffffu;
        RTC_BFE16_IMM(w6, t7, 3); RTC_BFE16_IMM(w5, t7, 6); RTC_BFE16_IMM(w4, t7, 9);
        w3 = t3 & 0xffffu;
        RTC_BFE16_IMM(w2, t3, 3); RTC_BFE16_IMM(w1, t3, 6); RTC_BFE16_IMM(w0, t3, 9);
    }
    else if constexpr (bits == 4)
    {
        u32 i1 = m.p0;
        u32 i0 = (i1 + 31) & 31;
        u32 a = ptr[i0];
        u32 b = ptr[i1];
        u32 s;
        RTC_FSHF_IMM(s, b, a, 20);
        w7 = b & 0xffffu;
        RTC_BFE16_IMM(w6, b, 4); RTC_BFE16_IMM(w5, b, 8); RTC_BFE16_IMM(w4, b, 12); RTC_BFE16_IMM(w3, b, 16);
        w2 = s & 0xffffu;
        RTC_BFE16_IMM(w1, s, 4); RTC_BFE16_IMM(w0, s, 8);
    }
    else if constexpr (bits == 5)
    {
        const u32 u0 = ptr[m.p0 & 63u];
        const u32 u1 = ptr[(m.p0 >> 6) & 63u];
        const u32 u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const u32 lo  = rtc_funnelshift_r(u2, u1, sh);
        const u32 mid = rtc_funnelshift_r(u1, u0, sh);
        u32 m0;
        RTC_FSHF_IMM(m0, lo, mid, 20);
        w7 = lo & 0xffffu;
        RTC_BFE16_IMM(w6, lo, 5); RTC_BFE16_IMM(w5, lo, 10); RTC_BFE16_IMM(w4, lo, 15);
        w3 = m0 & 0xffffu;
        RTC_BFE16_IMM(w2, m0, 5); RTC_BFE16_IMM(w1, m0, 10); RTC_BFE16_IMM(w0, m0, 15);
    }
    else if constexpr (bits == 6)
    {
        const u32 u0 = ptr[m.p0 & 63u];
        const u32 u1 = ptr[(m.p0 >> 6) & 63u];
        const u32 u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const u32 lo  = rtc_funnelshift_r(u2, u1, sh);
        const u32 mid = rtc_funnelshift_r(u1, u0, sh);
        u32 m0;
        RTC_FSHF_IMM(m0, lo, mid, 18);
        w7 = lo & 0xffffu;
        RTC_BFE16_IMM(w6, lo, 6); RTC_BFE16_IMM(w5, lo, 12);
        w4 = m0 & 0xffffu;
        RTC_BFE16_IMM(w3, m0, 6); RTC_BFE16_IMM(w2, m0, 12);
        RTC_BFE16_IMM(w1, mid, 4); RTC_BFE16_IMM(w0, mid, 10);
    }
    else if constexpr (bits == 7)
    {
        const u32 u0 = ptr[m.p0 & 63u];
        const u32 u1 = ptr[(m.p0 >> 6) & 63u];
        const u32 u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = (int) ((m.p0 >> 18) & 31u);
        const u32 lo  = rtc_funnelshift_r(u2, u1, sh);
        const u32 mid = rtc_funnelshift_r(u1, u0, sh);
        const u32 hi  = u0 >> sh;
        u32 m0;
        RTC_FSHF_IMM(m0, lo, mid, 21);
        w7 = lo & 0xffffu;
        RTC_BFE16_IMM(w6, lo, 7); RTC_BFE16_IMM(w5, lo, 14);
        w4 = m0 & 0xffffu;
        RTC_BFE16_IMM(w3, m0, 7); RTC_BFE16_IMM(w2, m0, 14);
        RTC_BFE16_IMM(w1, mid, 10);
        RTC_FSHF_IMM(w0, mid, hi, 17);
        w0 &= 0xffffu;
    }
    else  // bits == 8
    {
        const u32 lane = m.p0;
        const u32 u0 = ptr[(2 * lane + 63) & 63];
        const u32 u1 = ptr[(2 * lane) & 63];
        const u32 u2 = ptr[(2 * lane + 1) & 63];
        w7 = u2 & 0xffffu;
        RTC_BFE16_IMM(w6, u2, 8); RTC_BFE16_IMM(w5, u2, 16);
        RTC_FSHF_IMM(w4, u2, u1, 24); w4 &= 0xffffu;
        w3 = u1 & 0xffffu;
        RTC_BFE16_IMM(w2, u1, 8); RTC_BFE16_IMM(w1, u1, 16);
        RTC_FSHF_IMM(w0, u1, u0, 24); w0 &= 0xffffu;
    }
}
