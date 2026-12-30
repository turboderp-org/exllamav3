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
#endif
