#pragma once

// Thin compatibility header for ported EXL3 RTC kernels (NVRTC & hipRTC, zero system headers).
// Maps familiar EXL3 device names onto rtc_* primitives.

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_codebook.cuh"
#include "rtc_hadamard.cuh"
#include "rtc_dq.cuh"

// DevCtx::locks layout constants (must match quant/exl3_devctx.cuh)
#define RTC_MAX_TILES_C             (1024 * 1024)
#define RTC_MAX_BARRIERS            1024
#define RTC_BARRIER_LOCKS_OFFSET    RTC_MAX_TILES_C
#define RTC_MOE_MAX_GROUPS          64
#define RTC_MOE_SCHED_OFFSET        (RTC_MAX_TILES_C + 2 * RTC_MAX_BARRIERS)
#define RTC_MOE_SCHED_INTS          (2 + RTC_MOE_MAX_GROUPS)
#define RTC_GRID_BARRIER_OFFSET     (RTC_MOE_SCHED_OFFSET + RTC_MOE_SCHED_INTS)
#define RTC_SLOT_ROWS               16
#define RTC_SLOT_OFFSET             (RTC_MOE_SCHED_OFFSET + RTC_MOE_SCHED_INTS + 2)
#define RTC_SLOT_FLOATS             (2 * 1024 * 1024)

// Fragment container matching ptx.cuh::Vec
template <typename T, int N>
struct RtcVec
{
    T elems[N];
    RTC_INLINE T& operator[](int i) { return elems[i]; }
    RTC_INLINE const T& operator[](int i) const { return elems[i]; }
};

using RtcFragA   = RtcVec<rtc_half2, 4>;
using RtcFragB   = RtcVec<rtc_half2, 2>;
using RtcFragC   = RtcVec<float, 4>;
using RtcFragC_h = RtcVec<rtc_half2, 2>;

RTC_INLINE rtc_half2 rtc_shfl_down_h2(rtc_half2 v, int delta)
{
    return rtc_h2_from_u32(rtc_shfl_down(v.raw, delta));
}

template <int bits, int cb, bool half_k = false>
RTC_INLINE void rtc_dq_dispatch_pre(
    const u32* ptr,
    const RtcDqLaneMeta<bits, half_k>& m,
    RtcFragB& frag0,
    RtcFragB& frag1)
{
    u32 w0, w1, w2, w3, w4, w5, w6, w7;
    rtc_dq_extract_w8_pre<bits, half_k>(ptr, m, w0, w1, w2, w3, w4, w5, w6, w7);
    frag0[0] = rtc_decode_3inst_2<cb>(w0, w1);
    frag0[1] = rtc_decode_3inst_2<cb>(w2, w3);
    frag1[0] = rtc_decode_3inst_2<cb>(w4, w5);
    frag1[1] = rtc_decode_3inst_2<cb>(w6, w7);
}

template <int cb>
RTC_INLINE void rtc_decode8(
    u32 w0, u32 w1, u32 w2, u32 w3,
    u32 w4, u32 w5, u32 w6, u32 w7,
    RtcFragB& f0, RtcFragB& f1)
{
    f0[0] = rtc_decode_3inst_2<cb>(w0, w1);
    f0[1] = rtc_decode_3inst_2<cb>(w2, w3);
    f1[0] = rtc_decode_3inst_2<cb>(w4, w5);
    f1[1] = rtc_decode_3inst_2<cb>(w6, w7);
}

template <int cb>
RTC_INLINE void rtc_dq8_regs_4bits(u32 a, u32 b, RtcFragB& f0, RtcFragB& f1)
{
    u32 s, w0, w1, w2, w3, w4, w5, w6, w7;
    RTC_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    RTC_BFE16_IMM(w6, b, 4);
    RTC_BFE16_IMM(w5, b, 8);
    RTC_BFE16_IMM(w4, b, 12);
    RTC_BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    RTC_BFE16_IMM(w1, s, 4);
    RTC_BFE16_IMM(w0, s, 8);
    rtc_decode8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

template <int cb>
RTC_INLINE void rtc_dq8_regs_2bits(u32 a, u32 b, int t_offset, RtcFragB& f0, RtcFragB& f1)
{
    u32 w0, w1, w2, w3, w4, w5, w6, w7;
    b = rtc_funnelshift_r(b, a, ((~t_offset) & 8) << 1);
    w7 = b & 0xffffu;
    RTC_BFE16_IMM(w6, b, 2);
    RTC_BFE16_IMM(w5, b, 4);
    RTC_BFE16_IMM(w4, b, 6);
    RTC_BFE16_IMM(w3, b, 8);
    RTC_BFE16_IMM(w2, b, 10);
    RTC_BFE16_IMM(w1, b, 12);
    RTC_BFE16_IMM(w0, b, 14);
    rtc_decode8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

template <int cb>
RTC_INLINE void rtc_dq8_regs_3bits(u32 a, u32 b, int s2, RtcFragB& f0, RtcFragB& f1)
{
    u32 w0, w1, w2, w3, w4, w5, w6, w7;
    w7 = rtc_funnelshift_r(b, a, s2);
    w6 = w7 >> 3;
    w5 = w6 >> 3;
    w4 = w5 >> 3;
    w3 = rtc_fshift(b, a, s2 + 12);
    w2 = w3 >> 3;
    w1 = w2 >> 3;
    w0 = w1 >> 3;
    rtc_decode8<cb>(w0 & 0xffffu, w1 & 0xffffu, w2 & 0xffffu, w3 & 0xffffu,
                    w4 & 0xffffu, w5 & 0xffffu, w6 & 0xffffu, w7 & 0xffffu, f0, f1);
}

#if !RTC_ROCM
RTC_INLINE void rtc_ldsm4(RtcFragA& frag_a, const void* smem_ptr)
{
    u32 a[4];
    rtc_ldsm4_raw(a, smem_ptr);
    frag_a[0].raw = a[0];
    frag_a[1].raw = a[1];
    frag_a[2].raw = a[2];
    frag_a[3].raw = a[3];
}

RTC_INLINE void rtc_mma(const RtcFragA& frag_a, const RtcFragB& frag_b, RtcFragC& frag_c)
{
    u32 a[4] = { frag_a[0].raw, frag_a[1].raw, frag_a[2].raw, frag_a[3].raw };
    u32 b[2] = { frag_b[0].raw, frag_b[1].raw };
    rtc_mma_m16n8k16_f32(frag_c.elems, a, b);
}

RTC_INLINE void rtc_mma(const RtcFragA& frag_a, const RtcFragB& frag_b, RtcFragC_h& frag_c)
{
    u32 a[4] = { frag_a[0].raw, frag_a[1].raw, frag_a[2].raw, frag_a[3].raw };
    u32 b[2] = { frag_b[0].raw, frag_b[1].raw };
    u32 c[2] = { frag_c[0].raw, frag_c[1].raw };
    rtc_mma_m16n8k16_f16(c, a, b);
    frag_c[0].raw = c[0];
    frag_c[1].raw = c[1];
}

RTC_INLINE void rtc_mma_ab_h(const RtcFragB& a01, const RtcFragB& a23, const RtcFragB& b, RtcFragC_h& c)
{
    u32 a[4] = { a01[0].raw, a01[1].raw, a23[0].raw, a23[1].raw };
    u32 bv[2] = { b[0].raw, b[1].raw };
    u32 cv[2] = { c[0].raw, c[1].raw };
    rtc_mma_m16n8k16_f16(cv, a, bv);
    c[0].raw = cv[0];
    c[1].raw = cv[1];
}

#if RTC_SM >= 800
// mma.m16n8k16 with fp32 accumulator for ROWS <= 8 (rows 8..15 zero-masked and discarded)
RTC_INLINE void rtc_mma_ab_f32_r8(u32 a0, u32 a2, const RtcFragB& b, float2& c01)
{
    float d2, d3;
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %10, %11};\n"
        : "+f"(c01.x), "+f"(c01.y), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(0u), "r"(a2), "r"(0u),
          "r"(b[0].raw), "r"(b[1].raw), "f"(0.0f), "f"(0.0f)
    );
}
#endif

#else
// ROCm portable emulation of mma.m16n8k16.f16 matching rocm/ptx_rocm.cuh
RTC_INLINE float _rtc_dot16_h2(const rtc_half2 (&a)[8], const rtc_half2 (&b)[8])
{
    float s = 0.0f;
    RTC_UNROLL
    for (int i = 0; i < 8; ++i)
    {
        float2 af = rtc_h2_to_f2(a[i]);
        float2 bf = rtc_h2_to_f2(b[i]);
        s = fmaf(af.x, bf.x, s);
        s = fmaf(af.y, bf.y, s);
    }
    return s;
}

RTC_INLINE void rtc_mma_ab_h(const RtcFragB& a01, const RtcFragB& a23, const RtcFragB& b, RtcFragC_h& c)
{
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    rtc_half2 a_rows[2][8], b_cols[2][8];
    RTC_UNROLL
    for (int i = 0; i < 4; ++i)
    {
        a_rows[0][i]     = rtc_h2_from_u32(rtc_shfl(a01[0].raw, 4 * g + i));
        a_rows[0][4 + i] = rtc_h2_from_u32(rtc_shfl(a23[0].raw, 4 * g + i));
        a_rows[1][i]     = rtc_h2_from_u32(rtc_shfl(a01[1].raw, 4 * g + i));
        a_rows[1][4 + i] = rtc_h2_from_u32(rtc_shfl(a23[1].raw, 4 * g + i));
        b_cols[0][i]     = rtc_h2_from_u32(rtc_shfl(b[0].raw, 8 * t + i));
        b_cols[0][4 + i] = rtc_h2_from_u32(rtc_shfl(b[1].raw, 8 * t + i));
        b_cols[1][i]     = rtc_h2_from_u32(rtc_shfl(b[0].raw, 8 * t + 4 + i));
        b_cols[1][4 + i] = rtc_h2_from_u32(rtc_shfl(b[1].raw, 8 * t + 4 + i));
    }
    float2 c0 = rtc_h2_to_f2(c[0]);
    float2 c1 = rtc_h2_to_f2(c[1]);
    c0.x += _rtc_dot16_h2(a_rows[0], b_cols[0]);
    c0.y += _rtc_dot16_h2(a_rows[0], b_cols[1]);
    c1.x += _rtc_dot16_h2(a_rows[1], b_cols[0]);
    c1.y += _rtc_dot16_h2(a_rows[1], b_cols[1]);
    c[0] = rtc_f2_to_h2(c0.x, c0.y);
    c[1] = rtc_f2_to_h2(c1.x, c1.y);
}
#endif
