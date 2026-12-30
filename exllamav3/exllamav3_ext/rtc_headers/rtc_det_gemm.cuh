#pragma once

// Self-contained Ozaki int8 deterministic GEMM & deterministic transcendentals for NVRTC / hipRTC.
// Bit-identical across CUDA (sm_80+) and ROCm (RDNA gfx10/11/12) architectures.

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#define RTC_DET_QMAX 16319.0f
#define RTC_DET_I8_LDS 80

// ---- Correctly-rounded non-contracting fp32 ops --------------------------------------------

RTC_INLINE float rtc_det_fadd_rn(float a, float b)
{
#if RTC_ROCM
    #pragma clang fp contract(off)
    return a + b;
#else
    return __fadd_rn(a, b);
#endif
}

RTC_INLINE float rtc_det_fmul_rn(float a, float b)
{
#if RTC_ROCM
    #pragma clang fp contract(off)
    return a * b;
#else
    return __fmul_rn(a, b);
#endif
}

RTC_INLINE float rtc_det_fmaf_rn(float a, float b, float c)
{
#if RTC_ROCM
    return fmaf(a, b, c);
#else
    return __fmaf_rn(a, b, c);
#endif
}

RTC_INLINE float rtc_det_fdiv_rn(float a, float b)
{
#if RTC_ROCM
    #pragma clang fp contract(off)
    return a / b;
#else
    return __fdiv_rn(a, b);
#endif
}

RTC_INLINE float rtc_det_fsqrt_rn(float a)
{
#if RTC_ROCM
    return __builtin_sqrtf(a);
#else
    return __fsqrt_rn(a);
#endif
}

RTC_INLINE float rtc_det_int2float_rn(i32 x)
{
#if RTC_ROCM
    return (float) x;
#else
    return __int2float_rn(x);
#endif
}

RTC_INLINE float rtc_det_rintf(float x)
{
#if RTC_ROCM
    return __builtin_rintf(x);
#else
    return rintf(x);
#endif
}

// Prevent AMDGPU v_fma_mix single-rounding fusion so fp32->fp16 matches CUDA bit-for-bit
RTC_INLINE rtc_half rtc_det_f_to_h(float x)
{
#if RTC_ROCM
    asm volatile("" : "+v"(x));
#endif
    return rtc_f_to_h(x);
}

RTC_INLINE rtc_half2 rtc_det_f2_to_h2(float a, float b)
{
#if RTC_ROCM
    asm volatile("" : "+v"(a), "+v"(b));
#endif
    return rtc_f2_to_h2(a, b);
}

// ---- Quantization & flush ------------------------------------------------------------------

RTC_INLINE void rtc_det_quant_split(float v, float inv, i8& hi, i8& lo)
{
    int q = rtc_float2int_rn(rtc_det_fmul_rn(v, inv));
    q = RTC_MAX(-16319, RTC_MIN(16319, q));
    int h = (q + 64) >> 7;
    hi = (i8) h;
    lo = (i8) (q - h * 128);
}

RTC_INLINE void rtc_det_quant16(const float* v, float inv, int4& hi4, int4& lo4)
{
    u32 ph[4], pl[4];
    RTC_UNROLL
    for (int w = 0; w < 4; ++w)
    {
        u32 h = 0u, l = 0u;
        RTC_UNROLL
        for (int b = 0; b < 4; ++b)
        {
            i8 hi, lo;
            rtc_det_quant_split(v[w * 4 + b], inv, hi, lo);
            h |= ((u32) (u8) hi) << (8 * b);
            l |= ((u32) (u8) lo) << (8 * b);
        }
        ph[w] = h;
        pl[w] = l;
    }
    hi4 = make_int4((i32) ph[0], (i32) ph[1], (i32) ph[2], (i32) ph[3]);
    lo4 = make_int4((i32) pl[0], (i32) pl[1], (i32) pl[2], (i32) pl[3]);
}

RTC_INLINE float rtc_det_flush(int hh, int x, float scale, float acc)
{
    float sum = rtc_det_fmaf_rn(16384.0f, rtc_det_int2float_rn(hh), rtc_det_fmul_rn(128.0f, rtc_det_int2float_rn(x)));
    return rtc_det_fmaf_rn(sum, scale, acc);
}

RTC_INLINE int rtc_det_swz8(int r, int c) { return r * 128 + ((c ^ (r & 7)) << 4); }
RTC_INLINE int rtc_det_swz4(int r, int c) { return r * 64 + ((c ^ ((r >> 1) & 3)) << 4); }
template <int ROWB> RTC_INLINE int rtc_det_swz(int r, int c) { return ROWB == 128 ? rtc_det_swz8(r, c) : rtc_det_swz4(r, c); }

// ---- Deterministic transcendentals (FMAs only) ---------------------------------------------

RTC_INLINE float rtc_exp_det(float x)
{
    x = rtc_fminf(rtc_fmaxf(x, -87.0f), 88.0f);
    const float n = rtc_det_rintf(rtc_det_fmul_rn(x, 1.44269504088896341f));
    float r = rtc_det_fmaf_rn(n, -0.693145751953125f, x);
    r = rtc_det_fmaf_rn(n, -1.428606765330187e-06f, r);
    float p = 1.9875691500e-4f;
    p = rtc_det_fmaf_rn(p, r, 1.3981999507e-3f);
    p = rtc_det_fmaf_rn(p, r, 8.3334519073e-3f);
    p = rtc_det_fmaf_rn(p, r, 4.1665795894e-2f);
    p = rtc_det_fmaf_rn(p, r, 1.6666665459e-1f);
    p = rtc_det_fmaf_rn(p, r, 5.0000001201e-1f);
    p = rtc_det_fmaf_rn(p, rtc_det_fmul_rn(r, r), r);
    p = rtc_det_fadd_rn(p, 1.0f);
    return rtc_int_as_float(rtc_float_as_int(p) + ((int) n << 23));
}

RTC_INLINE float rtc_sigmoid_det(float x) { return rtc_det_fdiv_rn(1.0f, rtc_det_fadd_rn(1.0f, rtc_exp_det(-x))); }
RTC_INLINE float rtc_silu_det(float x) { return rtc_det_fmul_rn(x, rtc_sigmoid_det(x)); }

RTC_INLINE float rtc_det_log_series(float s)
{
    const float s2 = rtc_det_fmul_rn(s, s);
    float p = 0.15313800f;
    p = rtc_det_fmaf_rn(p, s2, 0.18182640f);
    p = rtc_det_fmaf_rn(p, s2, 0.22222198f);
    p = rtc_det_fmaf_rn(p, s2, 0.28571428f);
    p = rtc_det_fmaf_rn(p, s2, 0.40000000f);
    p = rtc_det_fmaf_rn(p, s2, 0.66666667f);
    p = rtc_det_fmaf_rn(p, s2, 2.0f);
    return rtc_det_fmul_rn(p, s);
}

RTC_INLINE float rtc_log_det(float x)
{
    i32 ix = rtc_float_as_int(x);
    int e = ((ix >> 23) & 0xff) - 127;
    float m = rtc_int_as_float((ix & 0x007fffff) | 0x3f800000);
    if (m > 1.41421356f) { m = rtc_det_fmul_rn(m, 0.5f); e += 1; }
    float r = rtc_det_log_series(rtc_det_fdiv_rn(rtc_det_fadd_rn(m, -1.0f), rtc_det_fadd_rn(m, 1.0f)));
    r = rtc_det_fmaf_rn((float) e, 0.693145751953125f, r);
    r = rtc_det_fmaf_rn((float) e, 1.428606765330187e-06f, r);
    return r;
}

RTC_INLINE float rtc_log1p_det(float y)
{
    if (y < 0.41421356f) return rtc_det_log_series(rtc_det_fdiv_rn(y, rtc_det_fadd_rn(2.0f, y)));
    return rtc_log_det(rtc_det_fadd_rn(1.0f, y));
}

RTC_INLINE float rtc_softplus_det(float x)
{
    if (x > 20.0f) return x;
    return rtc_log1p_det(rtc_exp_det(x));
}

// ---- Tensor-core / WMMA int8 tile primitives -----------------------------------------------

#if !RTC_ROCM

RTC_INLINE u32 rtc_det_smem_u32(const void* p)
{
    return (u32) __cvta_generic_to_shared(p);
}

RTC_INLINE void rtc_det_cp_async16(u32 dst, const void* src, int src_bytes)
{
#if RTC_SM >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes));
#else
    (void) dst; (void) src; (void) src_bytes;
#endif
}

RTC_INLINE void rtc_det_cp_async_commit()
{
#if RTC_SM >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
RTC_INLINE void rtc_det_cp_async_wait()
{
#if RTC_SM >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#else
    (void) N;
#endif
}

RTC_INLINE void rtc_det_ldmatrix_x4(u32* r, u32 addr)
{
#if RTC_SM >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void) r; (void) addr;
#endif
}

RTC_INLINE void rtc_det_mma_s8(i32* c, const u32* a, const u32* b)
{
#if RTC_SM >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
#endif
}

RTC_INLINE void rtc_det_mma3(i32* acc_hh, i32* acc_x, const u32* ah, const u32* al, const u32* bh, const u32* bl)
{
    rtc_det_mma_s8(acc_hh, ah, bh);
    u32 ax0[4] = { ah[0], ah[1], al[0], al[1] };
    u32 bx0[2] = { bl[0], bh[0] };
    rtc_det_mma_s8(acc_x, ax0, bx0);
    u32 ax1[4] = { ah[2], ah[3], al[2], al[3] };
    u32 bx1[2] = { bl[1], bh[1] };
    rtc_det_mma_s8(acc_x, ax1, bx1);
}

template <int ROWB = 128>
RTC_INLINE void rtc_det_load_a(u32* frag, u32 tile_base, int row0, int kpiece0, int lane)
{
    const int row = row0 + (lane & 7) + ((lane >> 3) & 1) * 8;
    rtc_det_ldmatrix_x4(frag, tile_base + rtc_det_swz<ROWB>(row, kpiece0 + (lane >> 4)));
}

template <int ROWB = 128>
RTC_INLINE void rtc_det_load_b2(u32* r4, u32 tile_base, int n0, int kpiece0, int lane)
{
    const int n = n0 + (lane & 7) + ((lane >> 4) & 1) * 8;
    rtc_det_ldmatrix_x4(r4, tile_base + rtc_det_swz<ROWB>(n, kpiece0 + ((lane >> 3) & 1)));
}

#else

// ---- ROCm / RDNA int8 WMMA (gfx12 native, gfx11 native, gfx10 wave32 emulated) -------------

using rtc_det_u32x4 = u32 __attribute__((ext_vector_type(4)));
using rtc_det_lds_u32x4 = __attribute__((address_space(3))) rtc_det_u32x4;
using rtc_det_v8i = i32 __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
using rtc_det_wmma_op = i32 __attribute__((ext_vector_type(2)));
#else
using rtc_det_wmma_op = i32 __attribute__((ext_vector_type(4)));
#endif
using rtc_det_lds_wmma_op = __attribute__((address_space(3))) const rtc_det_wmma_op;

RTC_INLINE u32 rtc_det_smem_u32(const void* p)
{
    return (u32) (u64) (const __attribute__((address_space(3))) void*) p;
}

RTC_INLINE void rtc_det_cp_async16(u32 dst, const void* src, int src_bytes)
{
    rtc_det_u32x4 v = { 0u, 0u, 0u, 0u };
    if (src_bytes == 16)
        v = *(const rtc_det_u32x4*) src;
    else
        for (int i = 0; i < src_bytes; ++i)
            ((u8*) &v)[i] = ((const u8*) src)[i];
    *(rtc_det_lds_u32x4*) (u64) dst = v;
}

RTC_INLINE void rtc_det_cp_async_commit() {}
template <int N> RTC_INLINE void rtc_det_cp_async_wait() {}

RTC_INLINE rtc_det_v8i rtc_det_wmma_iu8(rtc_det_wmma_op a, rtc_det_wmma_op b, rtc_det_v8i c)
{
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    // RDNA1/2 wave32 emulation (matches rocm/rdna_wmma_emu.cuh)
    const i8* bp = (const i8*) &b;
    const int half_wave = ((int) threadIdx.x >> 4) & 1;
    RTC_UNROLL
    for (int v = 0; v < 8; ++v)
    {
        int rlane = 2 * v + half_wave;
        i32 ar[4];
        const i32* asrc = (const i32*) &a;
        RTC_UNROLL
        for (int j = 0; j < 4; ++j) ar[j] = rtc_shfl(asrc[j], rlane);
        const i8* ap = (const i8*) ar;
        i32 s = 0;
        RTC_UNROLL
        for (int k = 0; k < 16; ++k) s += (i32) ap[k] * (i32) bp[k];
        c[v] += s;
    }
    return c;
#endif
}

template <int ROWB>
RTC_INLINE rtc_det_wmma_op rtc_det_wmma_load(u32 tile, int row0, int kpiece, int lane)
{
    u32 addr = tile + (u32) rtc_det_swz<ROWB>(row0 + (lane & 15), kpiece);
#if defined(__GFX12__)
    addr += (u32) (8 * ((lane >> 4) & 1));
#endif
    return *(rtc_det_lds_wmma_op*) (u64) addr;
}

RTC_INLINE int rtc_det_wmma_row(int v, int lane)
{
#if defined(__GFX12__)
    return v + 8 * ((lane >> 4) & 1);
#else
    return 2 * v + ((lane >> 4) & 1);
#endif
}

template <int MT, int NT>
struct RtcDetWmmaTile
{
    float acc[MT][NT][8];

    RTC_INLINE void clear()
    {
        RTC_UNROLL
        for (int i = 0; i < MT; ++i)
            RTC_UNROLL
            for (int j = 0; j < NT; ++j)
                RTC_UNROLL
                for (int v = 0; v < 8; ++v) acc[i][j][v] = 0.0f;
    }

    template <int ROWB, int KCH>
    RTC_INLINE void chunk(u32 a_hi, u32 a_lo, int a_row0, u32 b_hi, u32 b_lo, int b_row0,
                          const float* sa, int lane)
    {
        rtc_det_v8i hh[MT][NT], x[MT][NT];
        RTC_UNROLL
        for (int i = 0; i < MT; ++i)
            RTC_UNROLL
            for (int j = 0; j < NT; ++j)
            {
                hh[i][j] = (rtc_det_v8i) {0, 0, 0, 0, 0, 0, 0, 0};
                x[i][j] = (rtc_det_v8i) {0, 0, 0, 0, 0, 0, 0, 0};
            }

        RTC_UNROLL
        for (int kp = 0; kp < KCH / 16; ++kp)
        {
            rtc_det_wmma_op ah[MT], al[MT], bh[NT], bl[NT];
            RTC_UNROLL
            for (int i = 0; i < MT; ++i)
            {
                ah[i] = rtc_det_wmma_load<ROWB>(a_hi, a_row0 + 16 * i, kp, lane);
                al[i] = rtc_det_wmma_load<ROWB>(a_lo, a_row0 + 16 * i, kp, lane);
            }
            RTC_UNROLL
            for (int j = 0; j < NT; ++j)
            {
                bh[j] = rtc_det_wmma_load<ROWB>(b_hi, b_row0 + 16 * j, kp, lane);
                bl[j] = rtc_det_wmma_load<ROWB>(b_lo, b_row0 + 16 * j, kp, lane);
            }
            RTC_UNROLL
            for (int i = 0; i < MT; ++i)
                RTC_UNROLL
                for (int j = 0; j < NT; ++j)
                {
                    hh[i][j] = rtc_det_wmma_iu8(ah[i], bh[j], hh[i][j]);
                    x[i][j] = rtc_det_wmma_iu8(ah[i], bl[j], x[i][j]);
                    x[i][j] = rtc_det_wmma_iu8(al[i], bh[j], x[i][j]);
                }
        }

        RTC_UNROLL
        for (int i = 0; i < MT; ++i)
            RTC_UNROLL
            for (int v = 0; v < 8; ++v)
            {
                const float s = sa[a_row0 + 16 * i + rtc_det_wmma_row(v, lane)];
                RTC_UNROLL
                for (int j = 0; j < NT; ++j)
                    acc[i][j][v] = rtc_det_flush(hh[i][j][v], x[i][j][v], s, acc[i][j][v]);
            }
    }
};

#endif
