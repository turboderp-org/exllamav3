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
#define RTC_MOE_MAX_GROUPS          64
#define RTC_MOE_SCHED_OFFSET        (RTC_MAX_TILES_C + 2 * RTC_MAX_BARRIERS)
#define RTC_MOE_SCHED_INTS          (2 + RTC_MOE_MAX_GROUPS)
#define RTC_GRID_BARRIER_OFFSET     (RTC_MOE_SCHED_OFFSET + RTC_MOE_SCHED_INTS)

// Fragment container matching ptx.cuh::Vec
template <typename T, int N>
struct RtcVec
{
    T elems[N];
    RTC_INLINE T& operator[](int i) { return elems[i]; }
    RTC_INLINE const T& operator[](int i) const { return elems[i]; }
};

using RtcFragB   = RtcVec<rtc_half2, 2>;
using RtcFragC_h = RtcVec<rtc_half2, 2>;

#if !RTC_ROCM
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
