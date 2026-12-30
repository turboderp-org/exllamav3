#pragma once

// Self-contained Philox4x32-10 PRNG + Gumbel transform matching cuRAND (CUDA) / hipRAND (ROCm).
// Zero <curand_kernel.h> / <hiprand_kernel.h> headers required.

#include "rtc_types.cuh"

static constexpr u32 RTC_PHILOX_M0 = 0xD2511F53u;
static constexpr u32 RTC_PHILOX_M1 = 0xCD9E8D57u;
static constexpr u32 RTC_PHILOX_W0 = 0x9E3779B9u;
static constexpr u32 RTC_PHILOX_W1 = 0xBB67AE85u;

RTC_INLINE u32 rtc_umulhi(u32 a, u32 b)
{
#if RTC_ROCM
    return (u32) (((u64) a * (u64) b) >> 32);
#else
    return __umulhi(a, b);
#endif
}

struct RtcPhiloxState
{
    u32 ctr[4];
    u32 key[2];
    u32 out[4];
    int box;
};

RTC_INLINE void rtc_philox_generate(RtcPhiloxState* s)
{
    u32 c0 = s->ctr[0];
    u32 c1 = s->ctr[1];
    u32 c2 = s->ctr[2];
    u32 c3 = s->ctr[3];
    u32 k0 = s->key[0];
    u32 k1 = s->key[1];

    RTC_UNROLL
    for (int r = 0; r < 10; ++r)
    {
        u32 hi0 = rtc_umulhi(RTC_PHILOX_M0, c0);
        u32 lo0 = RTC_PHILOX_M0 * c0;
        u32 hi1 = rtc_umulhi(RTC_PHILOX_M1, c2);
        u32 lo1 = RTC_PHILOX_M1 * c2;
        u32 nc0 = hi1 ^ c1 ^ k0;
        u32 nc1 = lo1;
        u32 nc2 = hi0 ^ c3 ^ k1;
        u32 nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        if (r < 9)
        {
            k0 += RTC_PHILOX_W0;
            k1 += RTC_PHILOX_W1;
        }
    }

    s->out[0] = c0;
    s->out[1] = c1;
    s->out[2] = c2;
    s->out[3] = c3;
    s->box = 0;

    if (++s->ctr[0] == 0u) ++s->ctr[1];
}

// Equivalent to curand_init(seed, subsequence, 0, &state)
RTC_INLINE void rtc_philox_init(u64 seed, u64 subsequence, RtcPhiloxState* s)
{
    s->key[0] = (u32) (seed & 0xffffffffu);
    s->key[1] = (u32) (seed >> 32);
    s->ctr[0] = 0u;
    s->ctr[1] = 0u;
    s->ctr[2] = (u32) (subsequence & 0xffffffffu);
    s->ctr[3] = (u32) (subsequence >> 32);
    s->box = 4;
}

RTC_INLINE u32 rtc_philox_u32(RtcPhiloxState* s)
{
    if (s->box >= 4) rtc_philox_generate(s);
    return s->out[s->box++];
}

RTC_INLINE float rtc_philox_u32_to_uniform(u32 x)
{
#if RTC_ROCM
    return (float) x * 2.3283064365386963e-10f + 2.3283064365386963e-10f;
#else
    return (float) x * 2.3283064365386963e-10f + 1.1641532182693481e-10f;
#endif
}

RTC_INLINE float rtc_philox_uniform(RtcPhiloxState* s)
{
    return rtc_philox_u32_to_uniform(rtc_philox_u32(s));
}

// Fast single-draw convenience for per-element streams (curand_init(seed, subseq, 0) + 1 draw)
RTC_INLINE float rtc_philox_uniform1(u64 seed, u64 subsequence)
{
    u32 c0 = 0u;
    u32 c1 = 0u;
    u32 c2 = (u32) (subsequence & 0xffffffffu);
    u32 c3 = (u32) (subsequence >> 32);
    u32 k0 = (u32) (seed & 0xffffffffu);
    u32 k1 = (u32) (seed >> 32);

    RTC_UNROLL
    for (int r = 0; r < 10; ++r)
    {
        u32 hi0 = rtc_umulhi(RTC_PHILOX_M0, c0);
        u32 lo0 = RTC_PHILOX_M0 * c0;
        u32 hi1 = rtc_umulhi(RTC_PHILOX_M1, c2);
        u32 lo1 = RTC_PHILOX_M1 * c2;
        u32 nc0 = hi1 ^ c1 ^ k0;
        u32 nc1 = lo1;
        u32 nc2 = hi0 ^ c3 ^ k1;
        u32 nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        if (r < 9)
        {
            k0 += RTC_PHILOX_W0;
            k1 += RTC_PHILOX_W1;
        }
    }
    return rtc_philox_u32_to_uniform(c0);
}

RTC_INLINE float rtc_gumbel(float x)
{
    x = rtc_fminf(x, 0.99999994f);  // Largest float32 < 1.0
    return -__logf(rtc_fmaxf(-__logf(rtc_fmaxf(x, 1e-20f)), 1e-20f));
}
