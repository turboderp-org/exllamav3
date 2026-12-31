// Self-contained NVRTC / hipRTC kernels for mHC HyperConnection & GatedResidual mix (hc_mix.cpp):
//   KERNEL_KIND == 0:  hc_mix_partials_rtc          (K_H, K_M, K_FN_HALF)
//   KERNEL_KIND == 1:  hc_mix_partials_tiled_rtc    (K_H, K_M, K_FN_HALF)
//   KERNEL_KIND == 2:  hc_apply_partials_rtc        (K_H, K_M, K_FN_HALF, K_Y_FP32)
//   KERNEL_KIND == 3:  hc_mix_finalize_rtc          (K_H, K_M, K_HEAD, K_HALF_OUT, K_NORM)
//   KERNEL_KIND == 4:  hc_apply_rtc                 (K_H, K_Y_FP32, K_HAS_COMB, K_XW)
//   KERNEL_KIND == 5:  gr_dots_rtc                  (K_H, K_WEIGHTED)
//   KERNEL_KIND == 6:  gr_dots_rows_rdna_rtc        (K_H, K_RB, K_NI, K_WEIGHTED) [ROCm only]
//   KERNEL_KIND == 7:  gr_finalize_rtc              (K_H, K_HALF_OUT)
//   KERNEL_KIND == 8:  gr_dots_decode_rtc           (K_H, K_BLOCK_T, K_UNROLL, K_RB, K_WEIGHTED, K_FOLD_APPLY, K_Y_FP32)
//   KERNEL_KIND == 9:  gr_dots_decode_tiled_rtc     (K_H, K_BLOCK_T, K_JB, K_RB, K_WEIGHTED, K_FOLD_APPLY, K_Y_FP32)
//   KERNEL_KIND == 10: gr_finalize_decode_rtc       (K_H, K_UNROLL, K_RB, K_HALF_OUT, K_FOLD_APPLY, K_Y_FP32, K_CPB)
//   KERNEL_KIND == 11: gr_norm_decode_rtc           (K_H, K_WEIGHTED, K_FOLD_APPLY, K_Y_FP32) [CUDA only]
//   KERNEL_KIND == 12: gr_dots_decode_mma_rtc       (K_H, K_NWARPS) [CUDA only, sm_80+]
//   KERNEL_KIND == 13: gr_finalize_decode_mma_rtc   (K_H, K_HALF_OUT) [CUDA only, sm_80+]
//   KERNEL_KIND == 14: gr_mix_norm_apply_rtc        (K_HAS_APPLY, K_Y_FP32) [CUDA only]
//   KERNEL_KIND == 15: gr_mix_silu_post_rtc         [CUDA only]
//   KERNEL_KIND == 16: gr_mix_gate_upx_rtc          [CUDA only, sm_80+]

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_det_gemm.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#define NUM_THREADS 256
#define NUM_THREADS_A 64
#define HC_TILED_BM 8
#define GR_THREADS_A 128

RTC_INLINE float hc_sigmoidf(float x)
{
    return 1.0f / (1.0f + __expf(-x));
}

RTC_INLINE float hc_clamp_fp16(float x)
{
    return rtc_fmaxf(-65504.0f, rtc_fminf(x, 65504.0f));
}

// Cross-lane moves: CUDA uses warp shuffles, RDNA uses DPP row operations for identical order.
#if RTC_ROCM

RTC_INLINE float hc_warp_sum_lane0(float v)
{
    v += rtc_permlanex16(v);
    v += rtc_dpp<RTC_DPP_ROW_SHL(8)>(v);
    v += rtc_dpp<RTC_DPP_ROW_SHL(4)>(v);
    v += rtc_dpp<RTC_DPP_ROW_SHL(2)>(v);
    v += rtc_dpp<RTC_DPP_ROW_SHL(1)>(v);
    return v;
}

template <int O>
RTC_INLINE float hc_xor(float v, u32 mask = 0xffffffffu)
{
    (void) mask;
    return rtc_shfl_xor(v, O);
}

#else

RTC_INLINE float hc_warp_sum_lane0(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

template <int O>
RTC_INLINE float hc_xor(float v, u32 mask = 0xffffffffu)
{
    return __shfl_xor_sync(mask, v, O);
}

#endif

template <int O, int END>
RTC_INLINE float hc_xor_sum(float v, u32 mask)
{
    if constexpr (O < END)
    {
        v += hc_xor<O>(v, mask);
        return hc_xor_sum<O * 2, END>(v, mask);
    }
    else return v;
}

template <int O, int END>
RTC_INLINE float hc_xor_max(float v, u32 mask)
{
    if constexpr (O < END)
    {
        v = rtc_fmaxf(v, hc_xor<O>(v, mask));
        return hc_xor_max<O * 2, END>(v, mask);
    }
    else return v;
}

RTC_INLINE int4 gr_ld_cs_i4(const int4* p)
{
#if RTC_ROCM
    return *p;
#else
    int4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#endif
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: hc_mix_partials_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

#ifndef K_H
#define K_H 4
#endif
#ifndef K_M
#define K_M 24
#endif
#ifndef K_FN_HALF
#define K_FN_HALF 0
#endif

extern "C" __global__ __launch_bounds__(NUM_THREADS_A)
void hc_mix_partials_rtc
(
    const float* __restrict__ streams,   // (R, H * D)
    const void* __restrict__ fn,         // (M, H * D) float or half
    float* __restrict__ partials,        // (R, chunksA, M + 1)
    const int row_len,
    const int chunk_cols
)
{
    constexpr int M = K_M;
    const int r = (int) blockIdx.y;
    const int c0 = (int) blockIdx.x * chunk_cols;
    const int c1 = RTC_MIN(c0 + chunk_cols, row_len);

    const float4* s4 = (const float4*) (streams + (u64) r * (u64) row_len);
    const int row_len4 = row_len / 4;

    float acc[M + 1];
    RTC_UNROLL
    for (int k = 0; k <= M; ++k) acc[k] = 0.0f;

    for (int c = c0 / 4 + (int) threadIdx.x; c < c1 / 4; c += NUM_THREADS_A)
    {
        float4 s = s4[c];
        acc[M] = fmaf(s.x, s.x, acc[M]);
        acc[M] = fmaf(s.y, s.y, acc[M]);
        acc[M] = fmaf(s.z, s.z, acc[M]);
        acc[M] = fmaf(s.w, s.w, acc[M]);
        RTC_UNROLL
        for (int j = 0; j < M; ++j)
        {
            float4 w;
            if constexpr (K_FN_HALF != 0)
            {
                int2 pk = ((const int2*) fn)[(u64) j * (u64) row_len4 + (u64) c];
                float2 lo = rtc_h2_to_f2(*(const rtc_half2*) &pk.x);
                float2 hi = rtc_h2_to_f2(*(const rtc_half2*) &pk.y);
                w = make_float4(lo.x, lo.y, hi.x, hi.y);
            }
            else
            {
                w = ((const float4*) fn)[(u64) j * (u64) row_len4 + (u64) c];
            }
            float d = fmaf(s.x, w.x, fmaf(s.y, w.y, fmaf(s.z, w.z, s.w * w.w)));
            acc[j] += d;
        }
    }

    __shared__ float red[NUM_THREADS_A / 32][M + 1];
    const int lane = (int) threadIdx.x % 32;
    const int warp = (int) threadIdx.x / 32;
    RTC_UNROLL
    for (int k = 0; k <= M; ++k)
    {
        float v = hc_warp_sum_lane0(acc[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();

    if (warp == 0)
    {
        float* out = partials + ((u64) r * (u64) gridDim.x + (u64) blockIdx.x) * (u64) (M + 1);
        for (int k = lane; k <= M; k += 32)
        {
            float v = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < NUM_THREADS_A / 32; ++w)
                v += red[w][k];
            out[k] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: hc_mix_partials_tiled_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

#ifndef K_H
#define K_H 4
#endif
#ifndef K_M
#define K_M 24
#endif
#ifndef K_FN_HALF
#define K_FN_HALF 0
#endif

extern "C" __global__ __launch_bounds__(K_M == 4 ? 128 : 256)
void hc_mix_partials_tiled_rtc
(
    const float* __restrict__ streams,   // (R, H * D)
    const void* __restrict__ fn,         // (M, H * D) float or half
    float* __restrict__ partials,        // (R, chunksA, M + 1)
    const int R,
    const int row_len,
    const int chunk_cols
)
{
    constexpr int M = K_M;
    constexpr int NW = (M == 4) ? 4 : 8;
    constexpr int JW = M / NW;
    constexpr int NT = NW * 32;
    constexpr int BM = HC_TILED_BM;

    __shared__ float4 sm_s[BM][32];

    const int r0 = (int) blockIdx.y * BM;
    const int c0 = (int) blockIdx.x * chunk_cols;
    const int c1 = RTC_MIN(c0 + chunk_cols, row_len);
    const int c0_4 = c0 / 4, c1_4 = c1 / 4;
    const int row_len4 = row_len / 4;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j0 = warp * JW;

    float acc[BM][JW];
    RTC_UNROLL
    for (int rb = 0; rb < BM; ++rb)
        RTC_UNROLL
        for (int jj = 0; jj < JW; ++jj)
            acc[rb][jj] = 0.0f;
    float ss[BM];
    RTC_UNROLL
    for (int rb = 0; rb < BM; ++rb) ss[rb] = 0.0f;

    for (int base = c0_4; base < c1_4; base += 32)
    {
        RTC_UNROLL
        for (int u = 0; u < (BM * 32) / NT; ++u)
        {
            const int idx = tid + u * NT;
            const int rb = idx >> 5;
            const int cl = idx & 31;
            const int gr = r0 + rb;
            const int c = base + cl;
            float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < R && c < c1_4)
                sv = ((const float4*) (streams + (u64) gr * (u64) row_len))[c];
            sm_s[rb][cl] = sv;
        }
        __syncthreads();

        const int c = base + lane;
        if (c < c1_4)
        {
            float4 wv[JW];
            RTC_UNROLL
            for (int jj = 0; jj < JW; ++jj)
            {
                const int j = j0 + jj;
                if constexpr (K_FN_HALF != 0)
                {
                    int2 pk = ((const int2*) fn)[(u64) j * (u64) row_len4 + (u64) c];
                    float2 lo = rtc_h2_to_f2(*(const rtc_half2*) &pk.x);
                    float2 hi = rtc_h2_to_f2(*(const rtc_half2*) &pk.y);
                    wv[jj] = make_float4(lo.x, lo.y, hi.x, hi.y);
                }
                else
                {
                    wv[jj] = ((const float4*) fn)[(u64) j * (u64) row_len4 + (u64) c];
                }
            }
            RTC_UNROLL
            for (int rb = 0; rb < BM; ++rb)
            {
                const float4 s = sm_s[rb][lane];
                if (warp == 0)
                {
                    ss[rb] = rtc_det_fmaf_rn(s.x, s.x, ss[rb]);
                    ss[rb] = rtc_det_fmaf_rn(s.y, s.y, ss[rb]);
                    ss[rb] = rtc_det_fmaf_rn(s.z, s.z, ss[rb]);
                    ss[rb] = rtc_det_fmaf_rn(s.w, s.w, ss[rb]);
                }
                RTC_UNROLL
                for (int jj = 0; jj < JW; ++jj)
                {
                    float d = rtc_det_fmaf_rn(s.x, wv[jj].x, rtc_det_fmaf_rn(s.y, wv[jj].y, rtc_det_fmaf_rn(s.z, wv[jj].z, rtc_det_fmul_rn(s.w, wv[jj].w))));
                    acc[rb][jj] = rtc_det_fadd_rn(acc[rb][jj], d);
                }
            }
        }
        __syncthreads();
    }

    RTC_UNROLL
    for (int rb = 0; rb < BM; ++rb)
    {
        const int gr = r0 + rb;
        if (gr >= R) break;
        float* out = partials + ((u64) gr * (u64) gridDim.x + (u64) blockIdx.x) * (u64) (M + 1);
        RTC_UNROLL
        for (int jj = 0; jj < JW; ++jj)
        {
            float v = acc[rb][jj];
            RTC_UNROLL
            for (int off = 16; off > 0; off >>= 1)
                v = rtc_det_fadd_rn(v, rtc_shfl_xor(v, off));
            if (lane == 0) out[j0 + jj] = v;
        }
        if (warp == 0)
        {
            float v = ss[rb];
            RTC_UNROLL
            for (int off = 16; off > 0; off >>= 1)
                v = rtc_det_fadd_rn(v, rtc_shfl_xor(v, off));
            if (lane == 0) out[M] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 2: hc_apply_partials_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 2

#ifndef K_H
#define K_H 4
#endif
#ifndef K_M
#define K_M 24
#endif
#ifndef K_FN_HALF
#define K_FN_HALF 0
#endif
#ifndef K_Y_FP32
#define K_Y_FP32 0
#endif

extern "C" __global__ __launch_bounds__(K_H * NUM_THREADS_A, 1)
void hc_apply_partials_rtc
(
    float* __restrict__ streams,         // (R, H * D), updated in place
    const void* __restrict__ y,          // (R, D) half or float
    const float* __restrict__ post,      // (R, H)
    const float* __restrict__ comb,      // (R, H, H)
    const void* __restrict__ fn,         // (M, H * D) float or half
    float* __restrict__ partials,        // (R, chunksA, M + 1)
    const int row_len,
    const int chunk_cols,
    const int n_chunks_a
)
{
    constexpr int H = K_H;
    constexpr int M = K_M;
    const int r = (int) blockIdx.y;
    const int g = (int) threadIdx.x / NUM_THREADS_A;
    const int t = (int) threadIdx.x % NUM_THREADS_A;
    const int D = row_len / H;
    const int D4 = D / 4;
    const int cps = n_chunks_a / H;
    const int chunk = g * cps + (int) blockIdx.x;
    const int c0 = chunk * chunk_cols;
    const int c1 = RTC_MIN(c0 + chunk_cols, row_len);

    float post_r[H];
    float comb_r[H][H];
    RTC_UNROLL
    for (int h = 0; h < H; ++h)
    {
        post_r[h] = rtc_ldg_f32(post + (u64) r * H + h);
        RTC_UNROLL
        for (int q = 0; q < H; ++q)
            comb_r[h][q] = rtc_ldg_f32(comb + ((u64) r * H + h) * H + q);
    }

    float4* s4 = (float4*) (streams + (u64) r * (u64) row_len);
    const int row_len4 = row_len / 4;

    __shared__ float4 xs[H][NUM_THREADS_A];

    float acc[M + 1];
    RTC_UNROLL
    for (int k = 0; k <= M; ++k) acc[k] = 0.0f;

    const int n_it = (chunk_cols / 4 + NUM_THREADS_A - 1) / NUM_THREADS_A;
    for (int i = 0; i < n_it; ++i)
    {
        const int c = c0 / 4 + t + i * NUM_THREADS_A;
        const bool valid = c < c1 / 4;
        const int cd = c - g * D4;
        float4 wv[M];
        if (valid)
        {
            RTC_UNROLL
            for (int j = 0; j < M; ++j)
            {
                if constexpr (K_FN_HALF != 0)
                {
                    int2 pk = ((const int2*) fn)[(u64) j * (u64) row_len4 + (u64) c];
                    float2 lo = rtc_h2_to_f2(*(const rtc_half2*) &pk.x);
                    float2 hi = rtc_h2_to_f2(*(const rtc_half2*) &pk.y);
                    wv[j] = make_float4(lo.x, lo.y, hi.x, hi.y);
                }
                else
                {
                    wv[j] = ((const float4*) fn)[(u64) j * (u64) row_len4 + (u64) c];
                }
            }
            xs[g][t] = s4[c];
        }
        __syncthreads();
        if (valid)
        {
            float4 xv[H];
            RTC_UNROLL
            for (int h = 0; h < H; ++h) xv[h] = xs[h][t];
            float4 yv;
            if constexpr (K_Y_FP32 == 0)
            {
                const rtc_half2* y2 = (const rtc_half2*) ((const rtc_half*) y + (u64) r * (u64) D);
                float2 lo = rtc_h2_to_f2(y2[cd * 2]);
                float2 hi = rtc_h2_to_f2(y2[cd * 2 + 1]);
                yv = make_float4(lo.x, lo.y, hi.x, hi.y);
            }
            else
            {
                yv = ((const float4*) ((const float*) y + (u64) r * (u64) D))[cd];
            }
            float4 o;
            o.x = post_r[g] * yv.x;
            o.y = post_r[g] * yv.y;
            o.z = post_r[g] * yv.z;
            o.w = post_r[g] * yv.w;
            RTC_UNROLL
            for (int q = 0; q < H; ++q)
            {
                o.x = fmaf(comb_r[q][g], xv[q].x, o.x);
                o.y = fmaf(comb_r[q][g], xv[q].y, o.y);
                o.z = fmaf(comb_r[q][g], xv[q].z, o.z);
                o.w = fmaf(comb_r[q][g], xv[q].w, o.w);
            }
            s4[c] = o;

            const float4 sv = o;
            acc[M] = fmaf(sv.x, sv.x, acc[M]);
            acc[M] = fmaf(sv.y, sv.y, acc[M]);
            acc[M] = fmaf(sv.z, sv.z, acc[M]);
            acc[M] = fmaf(sv.w, sv.w, acc[M]);
            RTC_UNROLL
            for (int j = 0; j < M; ++j)
            {
                const float4 w = wv[j];
                float d = fmaf(sv.x, w.x, fmaf(sv.y, w.y, fmaf(sv.z, w.z, sv.w * w.w)));
                acc[j] += d;
            }
        }
        __syncthreads();
    }

    __shared__ float red[H][NUM_THREADS_A / 32][M + 1];
    const int lane = t % 32;
    const int warp = t / 32;
    RTC_UNROLL
    for (int k = 0; k <= M; ++k)
    {
        float v = hc_warp_sum_lane0(acc[k]);
        if (lane == 0) red[g][warp][k] = v;
    }
    __syncthreads();

    if (warp == 0)
    {
        float* out = partials + ((u64) r * (u64) n_chunks_a + (u64) chunk) * (u64) (M + 1);
        for (int k = lane; k <= M; k += 32)
        {
            float v = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < NUM_THREADS_A / 32; ++w)
                v += red[g][w][k];
            out[k] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 3: hc_mix_finalize_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 3

#ifndef K_H
#define K_H 4
#endif
#ifndef K_M
#define K_M 24
#endif
#ifndef K_HEAD
#define K_HEAD 0
#endif
#ifndef K_HALF_OUT
#define K_HALF_OUT 1
#endif
#ifndef K_NORM
#define K_NORM 0
#endif

template <int H>
RTC_INLINE void hc_finalize_norm_row
(
    const float4* __restrict__ s4,
    const float (&pre_r)[H],
    const bool sink_warp,
    const int tid,
    const int nth,
    const int D,
    rtc_half* __restrict__ collapsed_row,
    const void* __restrict__ norm_w,
    const int norm_w_bf16,
    rtc_half* __restrict__ norm_y,
    const float norm_eps,
    const float norm_bias,
    const float norm_scale,
    const int r
)
{
    __shared__ __align__(8) rtc_half2 sh_norm_x[2048];
    __shared__ float sh_sums[32];
    const int D4 = D / 4;

    constexpr int NIT = 5;
    float4 sv[NIT][H];
    RTC_UNROLL
    for (int it = 0; it < NIT; ++it)
    {
        const int c = tid + it * nth;
        if (!sink_warp && c < D4)
        {
            RTC_UNROLL
            for (int h = 0; h < H; ++h) sv[it][h] = s4[(u64) h * (u64) D4 + (u64) c];
        }
    }
    rtc_half2* out2 = (rtc_half2*) collapsed_row;
    RTC_UNROLL
    for (int it = 0; it < NIT; ++it)
    {
        const int c = tid + it * nth;
        if (sink_warp || c >= D4) continue;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        RTC_UNROLL
        for (int h = 0; h < H; ++h)
        {
            o.x = fmaf(pre_r[h], sv[it][h].x, o.x);
            o.y = fmaf(pre_r[h], sv[it][h].y, o.y);
            o.z = fmaf(pre_r[h], sv[it][h].z, o.z);
            o.w = fmaf(pre_r[h], sv[it][h].w, o.w);
        }
        rtc_half2 o01 = rtc_f2_to_h2(o.x, o.y);
        rtc_half2 o23 = rtc_f2_to_h2(o.z, o.w);
        out2[c * 2] = o01;
        out2[c * 2 + 1] = o23;
        sh_norm_x[c * 2] = o01;
        sh_norm_x[c * 2 + 1] = o23;
    }
    __syncthreads();

    const int columns = D4;
    const int T = RTC_MIN(1024, ((columns + 31) / 32) * 32);
    const int n_vw = T / 32;
    const int lane = (int) threadIdx.x % 32;
    const int warp = (int) threadIdx.x / 32;
    const rtc_half4* xin = (const rtc_half4*) sh_norm_x;

    auto read_x = [&](int col) -> float4
    {
        rtc_half4 h4 = xin[col];
        float4 f4;
        f4.x = hc_clamp_fp16(rtc_h2_lo_f(h4.x));
        f4.y = hc_clamp_fp16(rtc_h2_hi_f(h4.x));
        f4.z = hc_clamp_fp16(rtc_h2_lo_f(h4.y));
        f4.w = hc_clamp_fp16(rtc_h2_hi_f(h4.y));
        return f4;
    };
    auto bfly = [&](float v) -> float
    {
        v += hc_xor<16>(v);
        v += hc_xor<8>(v);
        v += hc_xor<4>(v);
        v += hc_xor<2>(v);
        v += hc_xor<1>(v);
        return v;
    };

    for (int vw = warp; vw < n_vw; vw += (int) blockDim.x / 32)
    {
        const int col = vw * 32 + lane;
        float sum = 0.0f;
        if (col < columns)
        {
            float4 x4 = read_x(col);
            sum = fmaf(x4.x, x4.x, sum);
            sum = fmaf(x4.y, x4.y, sum);
            sum = fmaf(x4.z, x4.z, sum);
            sum = fmaf(x4.w, x4.w, sum);
        }
        sum = bfly(sum);
        if (lane == 0) sh_sums[vw] = sum;
    }
    __syncthreads();
    const float total = n_vw == 1 ? sh_sums[0] : bfly(lane < n_vw ? sh_sums[lane] : 0.0f);
    const float rmf = rsqrtf(total / (float) D + norm_eps) * norm_scale;

    uint2* yout = (uint2*) (norm_y + (u64) r * (u64) D);
    for (int col = (int) threadIdx.x; col < columns; col += (int) blockDim.x)
    {
        float4 x4 = read_x(col);
        if (norm_w)
        {
            float4 w4;
            if (norm_w_bf16)
            {
                uint2 b4 = ((const uint2*) norm_w)[col];
                w4.x = rtc_bf16_to_f((u16) (b4.x & 0xffffu));
                w4.y = rtc_bf16_to_f((u16) (b4.x >> 16));
                w4.z = rtc_bf16_to_f((u16) (b4.y & 0xffffu));
                w4.w = rtc_bf16_to_f((u16) (b4.y >> 16));
            }
            else
            {
                uint2 raw = ((const uint2*) norm_w)[col];
                rtc_half2 h0 = rtc_h2_from_u32(raw.x);
                rtc_half2 h1 = rtc_h2_from_u32(raw.y);
                w4.x = rtc_h2_lo_f(h0);
                w4.y = rtc_h2_hi_f(h0);
                w4.z = rtc_h2_lo_f(h1);
                w4.w = rtc_h2_hi_f(h1);
            }
            if (norm_bias != 0.0f)
            {
                w4.x += norm_bias;
                w4.y += norm_bias;
                w4.z += norm_bias;
                w4.w += norm_bias;
            }
            x4.x = rtc_fmul_rn(rtc_fmul_rn(x4.x, w4.x), rmf);
            x4.y = rtc_fmul_rn(rtc_fmul_rn(x4.y, w4.y), rmf);
            x4.z = rtc_fmul_rn(rtc_fmul_rn(x4.z, w4.z), rmf);
            x4.w = rtc_fmul_rn(rtc_fmul_rn(x4.w, w4.w), rmf);
        }
        else
        {
            x4.x = rtc_fmul_rn(x4.x, rmf);
            x4.y = rtc_fmul_rn(x4.y, rmf);
            x4.z = rtc_fmul_rn(x4.z, rmf);
            x4.w = rtc_fmul_rn(x4.w, rmf);
        }
        rtc_half2 h0 = rtc_f2_to_h2(x4.x, x4.y);
        rtc_half2 h1 = rtc_f2_to_h2(x4.z, x4.w);
        yout[col] = make_uint2(rtc_u32_from_h2(h0), rtc_u32_from_h2(h1));
    }
}

extern "C" __global__ __launch_bounds__(NUM_THREADS)
void hc_mix_finalize_rtc
(
    const float* __restrict__ streams,   // (R, H * D)
    const float* __restrict__ partials,  // (R, chunksA, M + 1)
    const float* __restrict__ base,      // (M)
    const float* __restrict__ scale,     // (3)
    float* __restrict__ post,            // (R, H)
    float* __restrict__ comb,            // (R, H, H)
    void* __restrict__ collapsed,        // (R, D) float or half
    const int D,
    const int chunksA,
    const int chunk_cols_c,
    const float rms_eps,
    const float hc_eps,
    const int sinkhorn_iters,
    const float* __restrict__ pre_in,
    float* __restrict__ pre_out,
    const int carry,
    const float post_eps,
    const int transpose_comb,
    const void* __restrict__ norm_w,
    const int norm_w_bf16,
    rtc_half* __restrict__ norm_y,
    const float norm_eps,
    const float norm_bias,
    const float norm_scale
)
{
    constexpr int H = K_H;
    constexpr int M = K_M;
    constexpr bool HEAD = (K_HEAD != 0);
    constexpr bool HALF_OUT = (K_HALF_OUT != 0);
    constexpr bool NORM = (K_NORM != 0);
    constexpr bool COMB = (M == 2 * H + H * H);
    const int r = (int) blockIdx.y;
    const int row_len = H * D;

    __shared__ float mix_s[M + 1];
    __shared__ float pre_s[H];
    __shared__ float red_s[NUM_THREADS / 32][M + 1];
    {
        const int lane = (int) threadIdx.x % 32;
        const int warp = (int) threadIdx.x / 32;
        if (lane <= M)
        {
            const float* p = partials + (u64) r * (u64) chunksA * (u64) (M + 1) + (u64) lane;
            float v = 0.0f;
            for (int i = warp; i < chunksA; i += NUM_THREADS / 32)
                v += p[(u64) i * (u64) (M + 1)];
            red_s[warp][lane] = v;
        }
    }
    __syncthreads();
    if ((int) threadIdx.x <= M)
    {
        float v = 0.0f;
        RTC_UNROLL
        for (int w = 0; w < NUM_THREADS / 32; ++w)
            v += red_s[w][threadIdx.x];
        mix_s[threadIdx.x] = v;
    }
    __syncthreads();
    float rmr = rsqrtf(mix_s[M] / (float) row_len + rms_eps);
    if ((int) threadIdx.x < H)
        pre_s[threadIdx.x] = hc_sigmoidf(fmaf(mix_s[threadIdx.x] * rmr, scale[0], base[threadIdx.x])) + hc_eps;
    __syncthreads();

    if (pre_out && blockIdx.x == 0 && (int) threadIdx.x < H)
        pre_out[(u64) r * H + threadIdx.x] = pre_s[threadIdx.x];

    const bool sink_warp = !HEAD && blockIdx.x == 0 && (int) threadIdx.x < 32;
    if (sink_warp)
    {
        if ((int) threadIdx.x < H)
            post[(u64) r * H + threadIdx.x] =
                2.0f * hc_sigmoidf(fmaf(mix_s[H + threadIdx.x] * rmr, scale[1], base[H + threadIdx.x])) + post_eps;

        if (COMB && (int) threadIdx.x < H * H)
        {
            const u32 mask = (H * H == 32) ? 0xffffffffu : ((1u << (H * H)) - 1u);
            float v = fmaf(mix_s[2 * H + threadIdx.x] * rmr, scale[2], base[2 * H + threadIdx.x]);

            if (hc_eps == 0.0f)
            {
                for (int it = 0; it < sinkhorn_iters; ++it)
                {
                    float mr = hc_xor_max<1, H>(v, mask);
                    float sr = hc_xor_sum<1, H>(__expf(v - mr), mask);
                    v -= mr + __logf(sr);
                    float mc = hc_xor_max<H, H * H>(v, mask);
                    float sc = hc_xor_sum<H, H * H>(__expf(v - mc), mask);
                    v -= mc + __logf(sc);
                }
                v = __expf(v);
            }
            else
            {
                float m = hc_xor_max<1, H>(v, mask);
                v = __expf(v - m);
                float s = hc_xor_sum<1, H>(v, mask);
                v = rtc_fdiv(v, s) + hc_eps;

                float cs = hc_xor_sum<H, H * H>(v, mask);
                v = rtc_fdiv(v, cs + hc_eps);
                for (int it = 0; it < sinkhorn_iters - 1; ++it)
                {
                    float rs = hc_xor_sum<1, H>(v, mask);
                    v = rtc_fdiv(v, rs + hc_eps);
                    cs = hc_xor_sum<H, H * H>(v, mask);
                    v = rtc_fdiv(v, cs + hc_eps);
                }
            }
            const int tx = (int) threadIdx.x;
            const int out_idx = transpose_comb ? tx : ((tx % H) * H + (tx / H));
            comb[(u64) r * (u64) (H * H) + (u64) out_idx] = v;
        }
        if constexpr (!NORM)
            return;
    }

    float pre_r[H];
    RTC_UNROLL
    for (int h = 0; h < H; ++h)
        pre_r[h] = carry == 0 ? pre_s[h] : carry == 1 ? pre_in[(u64) r * H + h] : (h == 0 ? 1.0f : 0.0f);

    const bool shrunk = !HEAD && blockIdx.x == 0;
    const int tid = shrunk ? (int) threadIdx.x - 32 : (int) threadIdx.x;
    const int nth = shrunk ? NUM_THREADS - 32 : NUM_THREADS;
    const int c0 = (int) blockIdx.x * chunk_cols_c;
    const int c1 = RTC_MIN(c0 + chunk_cols_c, D);
    const float4* s4 = (const float4*) (streams + (u64) r * (u64) row_len);
    const int D4 = D / 4;
#if K_NORM != 0
    static_assert(HALF_OUT && !HEAD, "hc_mix_finalize_rtc: folded norm requires HALF_OUT && !HEAD");
    hc_finalize_norm_row<H>(
        s4, pre_r, sink_warp, tid, nth, D,
        (rtc_half*) collapsed + (u64) r * (u64) D,
        norm_w, norm_w_bf16, norm_y, norm_eps, norm_bias, norm_scale, r);
    return;
#endif
    for (int c = c0 / 4 + tid; c < c1 / 4; c += nth)
    {
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        RTC_UNROLL
        for (int h = 0; h < H; ++h)
        {
            float4 s = s4[(u64) h * (u64) D4 + (u64) c];
            o.x = fmaf(pre_r[h], s.x, o.x);
            o.y = fmaf(pre_r[h], s.y, o.y);
            o.z = fmaf(pre_r[h], s.z, o.z);
            o.w = fmaf(pre_r[h], s.w, o.w);
        }
        if constexpr (HALF_OUT)
        {
            rtc_half2* out2 = (rtc_half2*) ((rtc_half*) collapsed + (u64) r * (u64) D);
            out2[c * 2] = rtc_f2_to_h2(o.x, o.y);
            out2[c * 2 + 1] = rtc_f2_to_h2(o.z, o.w);
        }
        else
        {
            ((float4*) ((float*) collapsed + (u64) r * (u64) D))[c] = o;
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 4: hc_apply_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 4

#ifndef K_H
#define K_H 4
#endif
#ifndef K_Y_FP32
#define K_Y_FP32 0
#endif
#ifndef K_HAS_COMB
#define K_HAS_COMB 0
#endif
#ifndef K_XW
#define K_XW 0
#endif

extern "C" __global__ __launch_bounds__(NUM_THREADS)
void hc_apply_rtc
(
    float* __restrict__ x,               // (R, H, D), updated in place
    const void* __restrict__ y,          // (R, D) float or half
    const float* __restrict__ post,      // (R, H)
    const float* __restrict__ comb,      // (R, H, H), or null
    const rtc_half* __restrict__ wn,     // (H, D) next site's norm weight, or null
    float* __restrict__ xw,              // (R, H, D) weighted copy out, or null
    const int D,
    const int chunk_cols
)
{
    constexpr int H = K_H;
    constexpr bool HAS_COMB = (K_HAS_COMB != 0);
    constexpr bool XW = (K_XW != 0);
    const int r = (int) blockIdx.y;
    const int c0 = (int) blockIdx.x * chunk_cols;
    const int c1 = RTC_MIN(c0 + chunk_cols, D);
    const int D4 = D / 4;

    float post_r[H];
    float comb_r[H][H];
    RTC_UNROLL
    for (int h = 0; h < H; ++h)
    {
        post_r[h] = rtc_ldg_f32(post + (u64) r * H + h);
        if constexpr (HAS_COMB)
        {
            RTC_UNROLL
            for (int g = 0; g < H; ++g)
                comb_r[h][g] = rtc_ldg_f32(comb + ((u64) r * H + h) * H + g);
        }
    }

    float4* x4 = (float4*) (x + (u64) r * (u64) (H * D));
    float4* xw4 = XW ? (float4*) (xw + (u64) r * (u64) (H * D)) : nullptr;
    for (int c = c0 / 4 + (int) threadIdx.x; c < c1 / 4; c += NUM_THREADS)
    {
        float4 xv[H];
        RTC_UNROLL
        for (int h = 0; h < H; ++h)
            xv[h] = x4[(u64) h * (u64) D4 + (u64) c];

        float4 yv;
        if constexpr (K_Y_FP32 == 0)
        {
            const rtc_half2* y2 = (const rtc_half2*) ((const rtc_half*) y + (u64) r * (u64) D);
            float2 lo = rtc_h2_to_f2(y2[c * 2]);
            float2 hi = rtc_h2_to_f2(y2[c * 2 + 1]);
            yv = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        else
        {
            yv = ((const float4*) ((const float*) y + (u64) r * (u64) D))[c];
        }

        RTC_UNROLL
        for (int h = 0; h < H; ++h)
        {
            float4 o;
            o.x = post_r[h] * yv.x;
            o.y = post_r[h] * yv.y;
            o.z = post_r[h] * yv.z;
            o.w = post_r[h] * yv.w;
            if constexpr (HAS_COMB)
            {
                RTC_UNROLL
                for (int g = 0; g < H; ++g)
                {
                    o.x = fmaf(comb_r[g][h], xv[g].x, o.x);
                    o.y = fmaf(comb_r[g][h], xv[g].y, o.y);
                    o.z = fmaf(comb_r[g][h], xv[g].z, o.z);
                    o.w = fmaf(comb_r[g][h], xv[g].w, o.w);
                }
            }
            else
            {
                o.x += xv[h].x;
                o.y += xv[h].y;
                o.z += xv[h].z;
                o.w += xv[h].w;
            }
            x4[(u64) h * (u64) D4 + (u64) c] = o;
            if constexpr (XW)
            {
                const rtc_half2* w2 = (const rtc_half2*) (wn + (u64) h * (u64) D + (u64) (c * 4));
                float2 w01 = rtc_h2_to_f2(w2[0]), w23 = rtc_h2_to_f2(w2[1]);
                xw4[(u64) h * (u64) D4 + (u64) c] = make_float4(
                    rtc_det_fmul_rn(o.x, w01.x), rtc_det_fmul_rn(o.y, w01.y),
                    rtc_det_fmul_rn(o.z, w23.x), rtc_det_fmul_rn(o.w, w23.y));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 5: gr_dots_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 5

#ifndef K_H
#define K_H 4
#endif
#ifndef K_WEIGHTED
#define K_WEIGHTED 0
#endif

extern "C" __global__ __launch_bounds__(GR_THREADS_A)
void gr_dots_rtc
(
    const float* __restrict__ streams,   // (R, H, D)
    const float* __restrict__ wstreams,  // (R, H, D) or null
    const rtc_half* __restrict__ fn,     // (M, H * D)
    const rtc_half* __restrict__ wn,     // (H * D)
    float* __restrict__ dots,            // (R, M + 1, H)
    const int M,
    const int D
)
{
    constexpr int H = K_H;
    constexpr bool WEIGHTED = (K_WEIGHTED != 0);
    const int r = (int) blockIdx.y;
    const int j = (int) blockIdx.x;
    const int D4 = D / 4;
    const float4* s4 = (const float4*) (streams + (u64) r * (u64) (H * D));
    const float4* d4 = (const float4*) ((WEIGHTED ? wstreams : streams) + (u64) r * (u64) (H * D));

    __shared__ float red[H][GR_THREADS_A / 32];
    const int lane = (int) threadIdx.x % 32;
    const int warp = (int) threadIdx.x / 32;

    RTC_UNROLL
    for (int h = 0; h < H; ++h)
    {
        float a = 0.0f;
        if (j < M)
        {
            const int4* f8 = (const int4*) (fn + ((u64) j * H + h) * (u64) D);
            const int4* w8 = (const int4*) (wn + (u64) h * (u64) D);
            for (int c = (int) threadIdx.x; c < D4 / 2; c += GR_THREADS_A)
            {
                float4 s0 = d4[(u64) h * (u64) D4 + (u64) (2 * c)];
                float4 s1 = d4[(u64) h * (u64) D4 + (u64) (2 * c + 1)];
                if constexpr (!WEIGHTED)
                {
                    int4 wk = w8[c];
                    const rtc_half2* vp = (const rtc_half2*) &wk;
                    s0.x = rtc_det_fmul_rn(s0.x, rtc_h2_lo_f(vp[0])); s0.y = rtc_det_fmul_rn(s0.y, rtc_h2_hi_f(vp[0]));
                    s0.z = rtc_det_fmul_rn(s0.z, rtc_h2_lo_f(vp[1])); s0.w = rtc_det_fmul_rn(s0.w, rtc_h2_hi_f(vp[1]));
                    s1.x = rtc_det_fmul_rn(s1.x, rtc_h2_lo_f(vp[2])); s1.y = rtc_det_fmul_rn(s1.y, rtc_h2_hi_f(vp[2]));
                    s1.z = rtc_det_fmul_rn(s1.z, rtc_h2_lo_f(vp[3])); s1.w = rtc_det_fmul_rn(s1.w, rtc_h2_hi_f(vp[3]));
                }
                int4 pk = f8[c];
                const rtc_half2* wp = (const rtc_half2*) &pk;
                a = fmaf(s0.x, rtc_h2_lo_f(wp[0]), a);
                a = fmaf(s0.y, rtc_h2_hi_f(wp[0]), a);
                a = fmaf(s0.z, rtc_h2_lo_f(wp[1]), a);
                a = fmaf(s0.w, rtc_h2_hi_f(wp[1]), a);
                a = fmaf(s1.x, rtc_h2_lo_f(wp[2]), a);
                a = fmaf(s1.y, rtc_h2_hi_f(wp[2]), a);
                a = fmaf(s1.z, rtc_h2_lo_f(wp[3]), a);
                a = fmaf(s1.w, rtc_h2_hi_f(wp[3]), a);
            }
        }
        else
        {
            for (int c = (int) threadIdx.x; c < D4; c += GR_THREADS_A)
            {
                float4 s = s4[(u64) h * (u64) D4 + (u64) c];
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
        }
        a = hc_warp_sum_lane0(a);
        if (lane == 0) red[h][warp] = a;
    }
    __syncthreads();
    if ((int) threadIdx.x < H)
    {
        float v = 0.0f;
        RTC_UNROLL
        for (int w = 0; w < GR_THREADS_A / 32; ++w)
            v += red[threadIdx.x][w];
        dots[((u64) r * (u64) (M + 1) + (u64) j) * H + threadIdx.x] = v;
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 6: gr_dots_rows_rdna_rtc (ROCm only)
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 6

#if RTC_ROCM

#ifndef K_H
#define K_H 4
#endif
#ifndef K_RB
#define K_RB 4
#endif
#ifndef K_NI
#define K_NI 1
#endif
#ifndef K_WEIGHTED
#define K_WEIGHTED 0
#endif

extern "C" __global__ __launch_bounds__(GR_THREADS_A)
void gr_dots_rows_rdna_rtc
(
    const float* __restrict__ streams,
    const float* __restrict__ wstreams,
    const rtc_half* __restrict__ fn,
    const rtc_half* __restrict__ wn,
    float* __restrict__ dots,
    const int M,
    const int D
)
{
    constexpr int H = K_H;
    constexpr int RB = K_RB;
    constexpr int NI = K_NI;
    constexpr bool WEIGHTED = (K_WEIGHTED != 0);

    const int r = (int) blockIdx.y;
    const int D4 = D / 4;
    const int D8 = D / 8;
    const float4* s4 = (const float4*) (streams + (u64) r * (u64) (H * D));
    const float4* d4 = (const float4*) ((WEIGHTED ? wstreams : streams) + (u64) r * (u64) (H * D));
    const int lane = (int) threadIdx.x % 32;
    const int warp = (int) threadIdx.x / 32;
    __shared__ float red[RB][H][GR_THREADS_A / 32];

    const int nrb = (M + RB - 1) / RB;
    if ((int) blockIdx.x == nrb)
    {
        RTC_UNROLL
        for (int h = 0; h < H; ++h)
        {
            float a = 0.0f;
            for (int c = (int) threadIdx.x; c < D4; c += GR_THREADS_A)
            {
                float4 s = s4[(u64) h * (u64) D4 + (u64) c];
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
            a = hc_warp_sum_lane0(a);
            if (lane == 0) red[0][h][warp] = a;
        }
        __syncthreads();
        if ((int) threadIdx.x < H)
        {
            float v = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < GR_THREADS_A / 32; ++w)
                v += red[0][threadIdx.x][w];
            dots[((u64) r * (u64) (M + 1) + (u64) M) * H + threadIdx.x] = v;
        }
        return;
    }

    const int j0 = (int) blockIdx.x * RB;

    float4 sa[H][NI], sb[H][NI];
    RTC_UNROLL
    for (int h = 0; h < H; ++h)
        RTC_UNROLL
        for (int k = 0; k < NI; ++k)
        {
            const int c = (int) threadIdx.x + k * GR_THREADS_A;
            if (c < D8)
            {
                float4 s0 = d4[(u64) h * (u64) D4 + (u64) (2 * c)];
                float4 s1 = d4[(u64) h * (u64) D4 + (u64) (2 * c + 1)];
                if constexpr (!WEIGHTED)
                {
                    int4 wk = ((const int4*) (wn + (u64) h * (u64) D))[c];
                    const rtc_half2* vp = (const rtc_half2*) &wk;
                    s0.x = rtc_det_fmul_rn(s0.x, rtc_h2_lo_f(vp[0])); s0.y = rtc_det_fmul_rn(s0.y, rtc_h2_hi_f(vp[0]));
                    s0.z = rtc_det_fmul_rn(s0.z, rtc_h2_lo_f(vp[1])); s0.w = rtc_det_fmul_rn(s0.w, rtc_h2_hi_f(vp[1]));
                    s1.x = rtc_det_fmul_rn(s1.x, rtc_h2_lo_f(vp[2])); s1.y = rtc_det_fmul_rn(s1.y, rtc_h2_hi_f(vp[2]));
                    s1.z = rtc_det_fmul_rn(s1.z, rtc_h2_lo_f(vp[3])); s1.w = rtc_det_fmul_rn(s1.w, rtc_h2_hi_f(vp[3]));
                }
                sa[h][k] = s0;
                sb[h][k] = s1;
            }
        }

    RTC_UNROLL
    for (int rr = 0; rr < RB; ++rr)
    {
        const int j = j0 + rr;
        if (j >= M) break;
        int4 f[H][NI];
        RTC_UNROLL
        for (int h = 0; h < H; ++h)
            RTC_UNROLL
            for (int k = 0; k < NI; ++k)
            {
                const int c = (int) threadIdx.x + k * GR_THREADS_A;
                if (c < D8) f[h][k] = ((const int4*) (fn + ((u64) j * H + h) * (u64) D))[c];
            }
        RTC_UNROLL
        for (int h = 0; h < H; ++h)
        {
            float a = 0.0f;
            RTC_UNROLL
            for (int k = 0; k < NI; ++k)
            {
                const int c = (int) threadIdx.x + k * GR_THREADS_A;
                if (c < D8)
                {
                    const float4 s0 = sa[h][k];
                    const float4 s1 = sb[h][k];
                    const rtc_half2* wp = (const rtc_half2*) &f[h][k];
                    a = fmaf(s0.x, rtc_h2_lo_f(wp[0]), a);
                    a = fmaf(s0.y, rtc_h2_hi_f(wp[0]), a);
                    a = fmaf(s0.z, rtc_h2_lo_f(wp[1]), a);
                    a = fmaf(s0.w, rtc_h2_hi_f(wp[1]), a);
                    a = fmaf(s1.x, rtc_h2_lo_f(wp[2]), a);
                    a = fmaf(s1.y, rtc_h2_hi_f(wp[2]), a);
                    a = fmaf(s1.z, rtc_h2_lo_f(wp[3]), a);
                    a = fmaf(s1.w, rtc_h2_hi_f(wp[3]), a);
                }
            }
            a = hc_warp_sum_lane0(a);
            if (lane == 0) red[rr][h][warp] = a;
        }
    }
    __syncthreads();
    if ((int) threadIdx.x < RB * H)
    {
        const int rr = (int) threadIdx.x / H;
        const int h = (int) threadIdx.x % H;
        const int j = j0 + rr;
        if (j < M)
        {
            float v = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < GR_THREADS_A / 32; ++w)
                v += red[rr][h][w];
            dots[((u64) r * (u64) (M + 1) + (u64) j) * H + h] = v;
        }
    }
}

#endif // RTC_ROCM

// ---------------------------------------------------------------------------
// KERNEL_KIND == 7: gr_finalize_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 7

#ifndef K_H
#define K_H 4
#endif
#ifndef K_HALF_OUT
#define K_HALF_OUT 1
#endif

extern "C" __global__ __launch_bounds__(NUM_THREADS)
void gr_finalize_rtc
(
    const float* __restrict__ streams,   // (R, H, D)
    const float* __restrict__ dots,      // (R, M + 1, H)
    const rtc_half* __restrict__ upt,    // (H, D / 4, LR, 4)
    const rtc_half* __restrict__ w,      // (H * D)
    float* __restrict__ post,            // (R, H) or nullptr
    void* __restrict__ mixed,            // (R, D) half or float
    const int D,
    const int LR,
    const int chunk_cols,
    const float rms_eps
)
{
    constexpr int H = K_H;
    constexpr bool HALF_OUT = (K_HALF_OUT != 0);
    const int r = (int) blockIdx.y;
    const int M = LR + (post ? H : 0);
    const float* dr = dots + (u64) r * (u64) (M + 1) * H;

    __shared__ float rmr_s[H];
    extern __shared__ float t_s[];
    if ((int) threadIdx.x < H)
        rmr_s[threadIdx.x] = rsqrtf(dr[(u64) M * H + threadIdx.x] / (float) D + rms_eps);
    __syncthreads();
    const float inv_h = 1.0f / (float) H;
    for (int i = (int) threadIdx.x; i < LR; i += NUM_THREADS)
    {
        float v = 0.0f;
        RTC_UNROLL
        for (int h = 0; h < H; ++h)
            v = fmaf(rmr_s[h], dr[(u64) i * H + h], v);
        v *= inv_h;
        t_s[i] = v * hc_sigmoidf(v);
    }
    if (post && blockIdx.x == 0 && (int) threadIdx.x < H)
    {
        float v = 0.0f;
        RTC_UNROLL
        for (int h = 0; h < H; ++h)
            v = fmaf(rmr_s[h], dr[(u64) (LR + (int) threadIdx.x) * H + h], v);
        post[(u64) r * H + threadIdx.x] = 2.0f * hc_sigmoidf(v * inv_h);
    }
    __syncthreads();

    const int c0 = (int) blockIdx.x * chunk_cols;
    const int c1 = RTC_MIN(c0 + chunk_cols, D);
    const int D4 = D / 4;
    const int lane = (int) threadIdx.x % 32;
    const int warp = (int) threadIdx.x / 32;
    const float4* s4 = (const float4*) (streams + (u64) r * (u64) (H * D));
    for (int c = c0 / 4 + warp; c < c1 / 4; c += NUM_THREADS / 32)
    {
        float4 g[H];
        RTC_UNROLL
        for (int h = 0; h < H; ++h) g[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = lane; i < LR; i += 32)
        {
            float ti = t_s[i];
            RTC_UNROLL
            for (int h = 0; h < H; ++h)
            {
                rtc_half4 u = *(const rtc_half4*) (upt + ((((u64) h * (u64) D4 + (u64) c) * (u64) LR + (u64) i) * 4));
                g[h].x = fmaf(ti, rtc_h2_lo_f(u.x), g[h].x);
                g[h].y = fmaf(ti, rtc_h2_hi_f(u.x), g[h].y);
                g[h].z = fmaf(ti, rtc_h2_lo_f(u.y), g[h].z);
                g[h].w = fmaf(ti, rtc_h2_hi_f(u.y), g[h].w);
            }
        }
        RTC_UNROLL
        for (int h = 0; h < H; ++h)
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                g[h].x += rtc_shfl_xor(g[h].x, offset);
                g[h].y += rtc_shfl_xor(g[h].y, offset);
                g[h].z += rtc_shfl_xor(g[h].z, offset);
                g[h].w += rtc_shfl_xor(g[h].w, offset);
            }
        if (lane != 0) continue;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        RTC_UNROLL
        for (int h = 0; h < H; ++h)
        {
            float4 s = s4[(u64) h * (u64) D4 + (u64) c];
            rtc_half4 wq = *(const rtc_half4*) (w + (u64) h * (u64) D + (u64) (4 * c));
            float coef = rmr_s[h] * inv_h;
            o.x = fmaf(hc_sigmoidf(g[h].x) * coef * rtc_h2_lo_f(wq.x), s.x, o.x);
            o.y = fmaf(hc_sigmoidf(g[h].y) * coef * rtc_h2_hi_f(wq.x), s.y, o.y);
            o.z = fmaf(hc_sigmoidf(g[h].z) * coef * rtc_h2_lo_f(wq.y), s.z, o.z);
            o.w = fmaf(hc_sigmoidf(g[h].w) * coef * rtc_h2_hi_f(wq.y), s.w, o.w);
        }
        if constexpr (HALF_OUT)
        {
            rtc_half2* out2 = (rtc_half2*) ((rtc_half*) mixed + (u64) r * (u64) D);
            out2[c * 2] = rtc_f2_to_h2(o.x, o.y);
            out2[c * 2 + 1] = rtc_f2_to_h2(o.z, o.w);
        }
        else
        {
            ((float4*) ((float*) mixed + (u64) r * (u64) D))[c] = o;
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 8: gr_dots_decode_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 8

#ifndef K_H
#define K_H 4
#endif
#ifndef K_BLOCK_T
#define K_BLOCK_T 64
#endif
#ifndef K_UNROLL
#define K_UNROLL 5
#endif
#ifndef K_RB
#define K_RB 1
#endif
#ifndef K_WEIGHTED
#define K_WEIGHTED 0
#endif
#ifndef K_FOLD_APPLY
#define K_FOLD_APPLY 0
#endif
#ifndef K_Y_FP32
#define K_Y_FP32 0
#endif

extern "C" __global__ __launch_bounds__(K_BLOCK_T)
void gr_dots_decode_rtc
(
    const float* __restrict__ streams,   // (R, H, D)
    const float* __restrict__ wstreams,  // (R, H, D) or null
    const rtc_half* __restrict__ fn,     // (M, H, D)
    const rtc_half* __restrict__ wn,     // (H, D)
    const void* __restrict__ y_prev,     // (R, D) or null
    const float* __restrict__ post_prev, // (R, H) or null
    float* __restrict__ dots,            // (R, M + 1, H)
    const int M,
    const int D,
    const int R_arg
)
{
    constexpr int H = K_H;
    constexpr int BLOCK_T = K_BLOCK_T;
    constexpr int UNROLL = K_UNROLL;
    constexpr int RB = K_RB;
    constexpr bool WEIGHTED = (K_WEIGHTED != 0);
    constexpr bool FOLD_APPLY = (K_FOLD_APPLY != 0);

    const int R = (RB == 1) ? 1 : R_arg;
    const int bid = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D8 = D / 8;
    constexpr int NWARPS = BLOCK_T / 32;
    __shared__ float red[NWARPS][RB];

    if (bid < M * H)
    {
        const int j = bid / H;
        const int h = bid - j * H;
        const int4* f8 = (const int4*) (fn + ((u64) j * H + h) * (u64) D);
        const int4* w8 = (const int4*) (wn + (u64) h * (u64) D);
        const float* dsrc = WEIGHTED ? wstreams : streams;
        const int stride = BLOCK_T * UNROLL;

        float acc[RB];
        RTC_UNROLL
        for (int q = 0; q < RB; ++q) acc[q] = 0.0f;

        float ph_r[RB];
        if constexpr (FOLD_APPLY)
        {
            RTC_UNROLL
            for (int q = 0; q < RB; ++q)
            {
                const int r = (RB == 1) ? 0 : RTC_MIN(q, R - 1);
                ph_r[q] = rtc_ldg_f32(post_prev + (u64) r * H + h);
            }
        }

        for (int c0 = 0; c0 < D8; c0 += stride)
        {
            int4 pk[UNROLL];
            RTC_UNROLL
            for (int u = 0; u < UNROLL; ++u)
            {
                const int c = c0 + u * BLOCK_T + tid;
                pk[u] = (c < D8) ? gr_ld_cs_i4(f8 + c) : make_int4(0, 0, 0, 0);
            }
            RTC_UNROLL
            for (int u = 0; u < UNROLL; ++u)
            {
                const int c = c0 + u * BLOCK_T + tid;
                if (c >= D8) break;
                int4 wk;
                if constexpr (!WEIGHTED) wk = w8[c];
                const rtc_half2* fw = (const rtc_half2*) &pk[u];
                float2 w0 = rtc_h2_to_f2(fw[0]), w1 = rtc_h2_to_f2(fw[1]);
                float2 w2 = rtc_h2_to_f2(fw[2]), w3 = rtc_h2_to_f2(fw[3]);
                float2 v0, v1, v2, v3;
                if constexpr (!WEIGHTED)
                {
                    const rtc_half2* nw = (const rtc_half2*) &wk;
                    v0 = rtc_h2_to_f2(nw[0]); v1 = rtc_h2_to_f2(nw[1]);
                    v2 = rtc_h2_to_f2(nw[2]); v3 = rtc_h2_to_f2(nw[3]);
                }
                RTC_UNROLL
                for (int q = 0; q < RB; ++q)
                {
                    if constexpr (RB > 1)
                    {
                        if (q >= R) continue;
                    }
                    const int r = (RB == 1) ? 0 : q;
                    const float4* s4 = (const float4*) (dsrc + ((u64) r * H + h) * (u64) D);
                    float4 s0 = s4[2 * c];
                    float4 s1 = s4[2 * c + 1];
                    if constexpr (FOLD_APPLY)
                    {
                        const float ph = ph_r[q];
                        float4 y0, y1;
                        if constexpr (K_Y_FP32 == 0)
                        {
                            int4 yk = ((const int4*) ((const rtc_half*) y_prev + (u64) r * (u64) D))[c];
                            const rtc_half2* y2 = (const rtc_half2*) &yk;
                            float2 ya = rtc_h2_to_f2(y2[0]), yb = rtc_h2_to_f2(y2[1]);
                            float2 yc = rtc_h2_to_f2(y2[2]), yd = rtc_h2_to_f2(y2[3]);
                            y0 = make_float4(ya.x, ya.y, yb.x, yb.y);
                            y1 = make_float4(yc.x, yc.y, yd.x, yd.y);
                        }
                        else
                        {
                            const float4* y4 = (const float4*) ((const float*) y_prev + (u64) r * (u64) D);
                            y0 = y4[2 * c];
                            y1 = y4[2 * c + 1];
                        }
                        s0.x = fmaf(ph, y0.x, s0.x); s0.y = fmaf(ph, y0.y, s0.y);
                        s0.z = fmaf(ph, y0.z, s0.z); s0.w = fmaf(ph, y0.w, s0.w);
                        s1.x = fmaf(ph, y1.x, s1.x); s1.y = fmaf(ph, y1.y, s1.y);
                        s1.z = fmaf(ph, y1.z, s1.z); s1.w = fmaf(ph, y1.w, s1.w);
                    }
                    if constexpr (!WEIGHTED)
                    {
                        s0.x = rtc_det_fmul_rn(s0.x, v0.x); s0.y = rtc_det_fmul_rn(s0.y, v0.y);
                        s0.z = rtc_det_fmul_rn(s0.z, v1.x); s0.w = rtc_det_fmul_rn(s0.w, v1.y);
                        s1.x = rtc_det_fmul_rn(s1.x, v2.x); s1.y = rtc_det_fmul_rn(s1.y, v2.y);
                        s1.z = rtc_det_fmul_rn(s1.z, v3.x); s1.w = rtc_det_fmul_rn(s1.w, v3.y);
                    }
                    float a = acc[q];
                    a = fmaf(s0.x, w0.x, a); a = fmaf(s0.y, w0.y, a);
                    a = fmaf(s0.z, w1.x, a); a = fmaf(s0.w, w1.y, a);
                    a = fmaf(s1.x, w2.x, a); a = fmaf(s1.y, w2.y, a);
                    a = fmaf(s1.z, w3.x, a); a = fmaf(s1.w, w3.y, a);
                    acc[q] = a;
                }
            }
        }

        RTC_UNROLL
        for (int q = 0; q < RB; ++q)
        {
            if constexpr (RB > 1)
            {
                if (q >= R) continue;
            }
            float a = acc[q];
            a = hc_warp_sum_lane0(a);
            if (lane == 0) red[warp][q] = a;
        }
        __syncthreads();
        if (tid < R)
        {
            float sum = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < NWARPS; ++w) sum += red[w][tid];
            dots[((u64) tid * (u64) (M + 1) + (u64) j) * H + h] = sum;
        }
    }
    else
    {
        const int h = bid - M * H;
        for (int r = 0; r < R; ++r)
        {
            const float4* s4 = (const float4*) (streams + ((u64) r * H + h) * (u64) D);
            const float ph = FOLD_APPLY ? rtc_ldg_f32(post_prev + (u64) r * H + h) : 0.0f;
            float a = 0.0f;
            for (int c = tid; c < D / 4; c += BLOCK_T)
            {
                float4 s = s4[c];
                if constexpr (FOLD_APPLY)
                {
                    float4 yv;
                    if constexpr (K_Y_FP32 == 0)
                    {
                        const rtc_half2* y2 = (const rtc_half2*) ((const rtc_half*) y_prev + (u64) r * (u64) D + (u64) (c * 4));
                        float2 ya = rtc_h2_to_f2(y2[0]), yb = rtc_h2_to_f2(y2[1]);
                        yv = make_float4(ya.x, ya.y, yb.x, yb.y);
                    }
                    else
                    {
                        yv = ((const float4*) ((const float*) y_prev + (u64) r * (u64) D))[c];
                    }
                    s.x = fmaf(ph, yv.x, s.x); s.y = fmaf(ph, yv.y, s.y);
                    s.z = fmaf(ph, yv.z, s.z); s.w = fmaf(ph, yv.w, s.w);
                }
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
            a = hc_warp_sum_lane0(a);
            if (lane == 0) red[warp][0] = a;
            __syncthreads();
            if (tid == 0)
            {
                float sum = 0.0f;
                RTC_UNROLL
                for (int w = 0; w < NWARPS; ++w) sum += red[w][0];
                dots[((u64) r * (u64) (M + 1) + (u64) M) * H + h] = sum;
            }
            if (r + 1 < R) __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 9: gr_dots_decode_tiled_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 9

#ifndef K_H
#define K_H 4
#endif
#ifndef K_BLOCK_T
#define K_BLOCK_T 128
#endif
#ifndef K_JB
#define K_JB 4
#endif
#ifndef K_RB
#define K_RB 2
#endif
#ifndef K_WEIGHTED
#define K_WEIGHTED 0
#endif
#ifndef K_FOLD_APPLY
#define K_FOLD_APPLY 0
#endif
#ifndef K_Y_FP32
#define K_Y_FP32 0
#endif

extern "C" __global__ __launch_bounds__(K_BLOCK_T)
void gr_dots_decode_tiled_rtc
(
    const float* __restrict__ streams,
    const float* __restrict__ wstreams,
    const rtc_half* __restrict__ fn,
    const rtc_half* __restrict__ wn,
    const void* __restrict__ y_prev,
    const float* __restrict__ post_prev,
    float* __restrict__ dots,
    const int M,
    const int D,
    const int R_arg
)
{
    constexpr int H = K_H;
    constexpr int BLOCK_T = K_BLOCK_T;
    constexpr int JB = K_JB;
    constexpr int RB = K_RB;
    constexpr bool WEIGHTED = (K_WEIGHTED != 0);
    constexpr bool FOLD_APPLY = (K_FOLD_APPLY != 0);

    static_assert(JB * RB <= BLOCK_T, "JB * RB must fit in BLOCK_T");
    const int R = (RB == 1) ? 1 : R_arg;
    const int bid = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D8 = D / 8;
    const int n_jb = (M + JB - 1) / JB;
    constexpr int NWARPS = BLOCK_T / 32;
    __shared__ float red[NWARPS][JB * RB];

    if (bid < n_jb * H)
    {
        const int jb_idx = bid / H;
        const int h = bid - jb_idx * H;
        const int j0 = jb_idx * JB;
        const int4* f8_0 = (const int4*) (fn + ((u64) j0 * H + h) * (u64) D);
        const int f8_stride = H * D8;
        const int4* w8 = (const int4*) (wn + (u64) h * (u64) D);
        const float4* s4_0 = (const float4*) ((WEIGHTED ? wstreams : streams) + (u64) h * (u64) D);
        const int s4_stride = H * (D / 4);
        const int y_stride = (K_Y_FP32 == 0) ? D8 : (D / 4);

        float acc[JB][RB];
        RTC_UNROLL
        for (int jb = 0; jb < JB; ++jb)
            RTC_UNROLL
            for (int q = 0; q < RB; ++q)
                acc[jb][q] = 0.0f;

        for (int c = tid; c < D8; c += BLOCK_T)
        {
            int4 pk[JB];
            RTC_UNROLL
            for (int jb = 0; jb < JB; ++jb)
            {
                pk[jb] = (j0 + jb < M) ? gr_ld_cs_i4(f8_0 + (u64) jb * (u64) f8_stride + (u64) c)
                                       : make_int4(0, 0, 0, 0);
            }
            float2 v0, v1, v2, v3;
            if constexpr (!WEIGHTED)
            {
                int4 wk = w8[c];
                const rtc_half2* nw = (const rtc_half2*) &wk;
                v0 = rtc_h2_to_f2(nw[0]); v1 = rtc_h2_to_f2(nw[1]);
                v2 = rtc_h2_to_f2(nw[2]); v3 = rtc_h2_to_f2(nw[3]);
            }

            RTC_UNROLL
            for (int q = 0; q < RB; ++q)
            {
                if constexpr (RB > 1)
                {
                    if (q >= R) break;
                }
                const int r = (RB == 1) ? 0 : q;
                const float4* s4 = s4_0 + (u64) r * (u64) s4_stride;
                float4 s0 = s4[2 * c];
                float4 s1 = s4[2 * c + 1];
                if constexpr (FOLD_APPLY)
                {
                    const float ph = rtc_ldg_f32(post_prev + (u64) r * H + h);
                    float4 y0, y1;
                    if constexpr (K_Y_FP32 == 0)
                    {
                        int4 yk = ((const int4*) y_prev)[(u64) r * (u64) y_stride + (u64) c];
                        const rtc_half2* y2 = (const rtc_half2*) &yk;
                        float2 ya = rtc_h2_to_f2(y2[0]), yb = rtc_h2_to_f2(y2[1]);
                        float2 yc = rtc_h2_to_f2(y2[2]), yd = rtc_h2_to_f2(y2[3]);
                        y0 = make_float4(ya.x, ya.y, yb.x, yb.y);
                        y1 = make_float4(yc.x, yc.y, yd.x, yd.y);
                    }
                    else
                    {
                        const float4* y4 = (const float4*) y_prev + (u64) r * (u64) y_stride;
                        y0 = y4[2 * c];
                        y1 = y4[2 * c + 1];
                    }
                    s0.x = fmaf(ph, y0.x, s0.x); s0.y = fmaf(ph, y0.y, s0.y);
                    s0.z = fmaf(ph, y0.z, s0.z); s0.w = fmaf(ph, y0.w, s0.w);
                    s1.x = fmaf(ph, y1.x, s1.x); s1.y = fmaf(ph, y1.y, s1.y);
                    s1.z = fmaf(ph, y1.z, s1.z); s1.w = fmaf(ph, y1.w, s1.w);
                }
                if constexpr (!WEIGHTED)
                {
                    s0.x = rtc_det_fmul_rn(s0.x, v0.x); s0.y = rtc_det_fmul_rn(s0.y, v0.y);
                    s0.z = rtc_det_fmul_rn(s0.z, v1.x); s0.w = rtc_det_fmul_rn(s0.w, v1.y);
                    s1.x = rtc_det_fmul_rn(s1.x, v2.x); s1.y = rtc_det_fmul_rn(s1.y, v2.y);
                    s1.z = rtc_det_fmul_rn(s1.z, v3.x); s1.w = rtc_det_fmul_rn(s1.w, v3.y);
                }
                RTC_UNROLL
                for (int jb = 0; jb < JB; ++jb)
                {
                    const rtc_half2* fw = (const rtc_half2*) &pk[jb];
                    float2 w0 = rtc_h2_to_f2(fw[0]), w1 = rtc_h2_to_f2(fw[1]);
                    float2 w2 = rtc_h2_to_f2(fw[2]), w3 = rtc_h2_to_f2(fw[3]);
                    float a = acc[jb][q];
                    a = fmaf(s0.x, w0.x, a); a = fmaf(s0.y, w0.y, a);
                    a = fmaf(s0.z, w1.x, a); a = fmaf(s0.w, w1.y, a);
                    a = fmaf(s1.x, w2.x, a); a = fmaf(s1.y, w2.y, a);
                    a = fmaf(s1.z, w3.x, a); a = fmaf(s1.w, w3.y, a);
                    acc[jb][q] = a;
                }
            }
        }

        RTC_UNROLL
        for (int jb = 0; jb < JB; ++jb)
        {
            RTC_UNROLL
            for (int q = 0; q < RB; ++q)
            {
                if constexpr (RB > 1)
                {
                    if (q >= R) break;
                }
                float a = acc[jb][q];
                a = hc_warp_sum_lane0(a);
                if (lane == 0) red[warp][jb * RB + q] = a;
            }
        }
        __syncthreads();
        if (tid < JB * RB)
        {
            const int jb = tid / RB;
            const int q = tid - jb * RB;
            const int j = j0 + jb;
            if (j < M && q < R)
            {
                float sum = 0.0f;
                RTC_UNROLL
                for (int w = 0; w < NWARPS; ++w) sum += red[w][tid];
                dots[((u64) q * (u64) (M + 1) + (u64) j) * H + h] = sum;
            }
        }
    }
    else
    {
        const int h = bid - n_jb * H;
        for (int r = 0; r < R; ++r)
        {
            const float4* s4 = (const float4*) (streams + ((u64) r * H + h) * (u64) D);
            const float ph = FOLD_APPLY ? rtc_ldg_f32(post_prev + (u64) r * H + h) : 0.0f;
            float a = 0.0f;
            for (int c = tid; c < D / 4; c += BLOCK_T)
            {
                float4 s = s4[c];
                if constexpr (FOLD_APPLY)
                {
                    float4 yv;
                    if constexpr (K_Y_FP32 == 0)
                    {
                        const rtc_half2* y2 = (const rtc_half2*) ((const rtc_half*) y_prev + (u64) r * (u64) D + (u64) (c * 4));
                        float2 ya = rtc_h2_to_f2(y2[0]), yb = rtc_h2_to_f2(y2[1]);
                        yv = make_float4(ya.x, ya.y, yb.x, yb.y);
                    }
                    else
                    {
                        yv = ((const float4*) ((const float*) y_prev + (u64) r * (u64) D))[c];
                    }
                    s.x = fmaf(ph, yv.x, s.x); s.y = fmaf(ph, yv.y, s.y);
                    s.z = fmaf(ph, yv.z, s.z); s.w = fmaf(ph, yv.w, s.w);
                }
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
            a = hc_warp_sum_lane0(a);
            if (lane == 0) red[warp][0] = a;
            __syncthreads();
            if (tid == 0)
            {
                float sum = 0.0f;
                RTC_UNROLL
                for (int w = 0; w < NWARPS; ++w) sum += red[w][0];
                dots[((u64) r * (u64) (M + 1) + (u64) M) * H + h] = sum;
            }
            if (r + 1 < R) __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 10: gr_finalize_decode_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 10

#ifndef K_H
#define K_H 4
#endif
#ifndef K_UNROLL
#define K_UNROLL 5
#endif
#ifndef K_RB
#define K_RB 1
#endif
#ifndef K_HALF_OUT
#define K_HALF_OUT 1
#endif
#ifndef K_FOLD_APPLY
#define K_FOLD_APPLY 0
#endif
#ifndef K_Y_FP32
#define K_Y_FP32 0
#endif
#ifndef K_CPB
#define K_CPB 1
#endif

extern "C" __global__ __launch_bounds__(K_H * 32 * K_CPB)
void gr_finalize_decode_rtc
(
    float* __restrict__ streams,         // (R, H, D), updated in place when FOLD_APPLY
    const void* __restrict__ y_prev,     // (R, D) or null
    const float* __restrict__ post_prev, // (R, H) or null
    const float* __restrict__ dots,      // (R, M + 1, H)
    const rtc_half* __restrict__ upt,    // (H, D / 4, LR, 4)
    const rtc_half* __restrict__ w,      // (H * D)
    float* __restrict__ post,            // (R, H) or null
    void* __restrict__ mixed,            // (R, D) half or float
    const int D,
    const int LR,
    const int R_arg,
    const float rms_eps
)
{
    constexpr int H = K_H;
    constexpr int UNROLL = K_UNROLL;
    constexpr int RB = K_RB;
    constexpr bool HALF_OUT = (K_HALF_OUT != 0);
    constexpr bool FOLD_APPLY = (K_FOLD_APPLY != 0);
    constexpr int CPB = K_CPB;

    const int R = (RB == 1) ? 1 : R_arg;
    const int tid = (int) threadIdx.x;
    const int cq = (CPB == 1) ? 0 : (tid >> 5) / H;
    const int c = (int) blockIdx.x * CPB + cq;
    const int h = (CPB == 1) ? (tid >> 5) : ((tid >> 5) - cq * H);
    const int lane = tid & 31;
    const int D4 = D / 4;
    const int lr2 = LR / 2;

    const int4* u_base = (const int4*) (upt + (((u64) h * (u64) D4 + (u64) c) * (u64) LR) * 4);
    int4 pk[UNROLL];
    RTC_UNROLL
    for (int u = 0; u < UNROLL; ++u)
    {
        const int k = u * 32 + lane;
        pk[u] = (k < lr2) ? gr_ld_cs_i4(u_base + k) : make_int4(0, 0, 0, 0);
    }

    const int M = LR + (post ? H : 0);
    extern __shared__ float t_s[];
    float* rmr_s = t_s + (u64) R * (u64) LR;

    if (tid < R * H)
    {
        const int r = tid / H, hh = tid - r * H;
        rmr_s[tid] = rsqrtf(dots[((u64) r * (u64) (M + 1) + (u64) M) * H + hh] / (float) D + rms_eps);
    }
    __syncthreads();

    const float inv_h = 1.0f / (float) H;
    const float4* dots4 = (const float4*) dots;
    for (int idx = tid; idx < R * LR; idx += H * 32 * CPB)
    {
        const int r = idx / LR, i = idx - r * LR;
        float4 d4 = dots4[(u64) r * (u64) (M + 1) + (u64) i];
        const float* rm = rmr_s + r * H;
        float v = fmaf(rm[0], d4.x, fmaf(rm[1], d4.y, fmaf(rm[2], d4.z, rm[3] * d4.w))) * inv_h;
        t_s[idx] = v * hc_sigmoidf(v);
    }
    if (post && c == 0 && tid < R * H)
    {
        const int r = tid / H, hh = tid - r * H;
        float4 d4 = dots4[(u64) r * (u64) (M + 1) + (u64) (LR + hh)];
        const float* rm = rmr_s + r * H;
        float v = fmaf(rm[0], d4.x, fmaf(rm[1], d4.y, fmaf(rm[2], d4.z, rm[3] * d4.w))) * inv_h;
        post[tid] = 2.0f * hc_sigmoidf(v);
    }
    __syncthreads();

    float4 g[RB];
    RTC_UNROLL
    for (int q = 0; q < RB; ++q) g[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int stride = 32 * UNROLL;
    for (int k0 = 0; k0 < lr2; k0 += stride)
    {
        if (k0 > 0)
        {
            RTC_UNROLL
            for (int u = 0; u < UNROLL; ++u)
            {
                const int k = k0 + u * 32 + lane;
                pk[u] = (k < lr2) ? gr_ld_cs_i4(u_base + k) : make_int4(0, 0, 0, 0);
            }
        }
        RTC_UNROLL
        for (int u = 0; u < UNROLL; ++u)
        {
            const int k = k0 + u * 32 + lane;
            if (k >= lr2) break;
            const rtc_half2* u2 = (const rtc_half2*) &pk[u];
            float2 a0 = rtc_h2_to_f2(u2[0]), a1 = rtc_h2_to_f2(u2[1]);
            float2 b0 = rtc_h2_to_f2(u2[2]), b1 = rtc_h2_to_f2(u2[3]);
            RTC_UNROLL
            for (int q = 0; q < RB; ++q)
            {
                if constexpr (RB > 1)
                {
                    if (q >= R) continue;
                }
                const int r = (RB == 1) ? 0 : q;
                float2 t01 = ((const float2*) (t_s + (u64) r * (u64) LR))[k];
                g[q].x = fmaf(t01.x, a0.x, fmaf(t01.y, b0.x, g[q].x));
                g[q].y = fmaf(t01.x, a0.y, fmaf(t01.y, b0.y, g[q].y));
                g[q].z = fmaf(t01.x, a1.x, fmaf(t01.y, b1.x, g[q].z));
                g[q].w = fmaf(t01.x, a1.y, fmaf(t01.y, b1.y, g[q].w));
            }
        }
    }

    __shared__ float4 sh_o[CPB][RB][H];
    const rtc_half2* wq = (const rtc_half2*) (w + (u64) h * (u64) D + (u64) (4 * c));
    float2 w0, w1;
    if (lane == 0) { w0 = rtc_h2_to_f2(wq[0]); w1 = rtc_h2_to_f2(wq[1]); }

    RTC_UNROLL
    for (int q = 0; q < RB; ++q)
    {
        if constexpr (RB > 1)
        {
            if (q >= R) continue;
        }
        const int r = (RB == 1) ? 0 : q;
        float gx = g[q].x, gy = g[q].y, gz = g[q].z, gw = g[q].w;
        gx = hc_warp_sum_lane0(gx);
        gy = hc_warp_sum_lane0(gy);
        gz = hc_warp_sum_lane0(gz);
        gw = hc_warp_sum_lane0(gw);
        if (lane == 0)
        {
            float4* s4 = (float4*) (streams + ((u64) r * H + h) * (u64) D);
            float4 sv = s4[c];
            if constexpr (FOLD_APPLY)
            {
                const float ph = rtc_ldg_f32(post_prev + (u64) r * H + h);
                float4 yv;
                if constexpr (K_Y_FP32 == 0)
                {
                    const rtc_half2* y2 = (const rtc_half2*) ((const rtc_half*) y_prev + (u64) r * (u64) D + (u64) (c * 4));
                    float2 ya = rtc_h2_to_f2(y2[0]), yb = rtc_h2_to_f2(y2[1]);
                    yv = make_float4(ya.x, ya.y, yb.x, yb.y);
                }
                else
                {
                    yv = ((const float4*) ((const float*) y_prev + (u64) r * (u64) D))[c];
                }
                sv.x = fmaf(ph, yv.x, sv.x);
                sv.y = fmaf(ph, yv.y, sv.y);
                sv.z = fmaf(ph, yv.z, sv.z);
                sv.w = fmaf(ph, yv.w, sv.w);
                s4[c] = sv;
            }
            const float coef = rmr_s[r * H + h] * inv_h;
            sh_o[cq][q][h] = make_float4(
                hc_sigmoidf(gx) * coef * w0.x * sv.x,
                hc_sigmoidf(gy) * coef * w0.y * sv.y,
                hc_sigmoidf(gz) * coef * w1.x * sv.z,
                hc_sigmoidf(gw) * coef * w1.y * sv.w
            );
        }
    }
    __syncthreads();
    if (tid < R * CPB)
    {
        const int oq = (CPB == 1) ? 0 : tid / R;
        const int r = tid - oq * R;
        const int oc = (int) blockIdx.x * CPB + oq;
        float4 o = sh_o[oq][r][0];
        RTC_UNROLL
        for (int hh = 1; hh < H; ++hh)
        {
            o.x += sh_o[oq][r][hh].x; o.y += sh_o[oq][r][hh].y;
            o.z += sh_o[oq][r][hh].z; o.w += sh_o[oq][r][hh].w;
        }
        if constexpr (HALF_OUT)
        {
            rtc_half2* out2 = (rtc_half2*) ((rtc_half*) mixed + (u64) r * (u64) D);
            out2[oc * 2] = rtc_f2_to_h2(o.x, o.y);
            out2[oc * 2 + 1] = rtc_f2_to_h2(o.z, o.w);
        }
        else
        {
            ((float4*) ((float*) mixed + (u64) r * (u64) D))[oc] = o;
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 11: gr_norm_decode_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 11

#ifndef K_H
#define K_H 4
#endif
#ifndef K_WEIGHTED
#define K_WEIGHTED 0
#endif
#ifndef K_FOLD_APPLY
#define K_FOLD_APPLY 0
#endif
#ifndef K_Y_FP32
#define K_Y_FP32 0
#endif

extern "C" __global__ __launch_bounds__(256)
void gr_norm_decode_rtc
(
    float* __restrict__ streams,
    const float* __restrict__ wstreams,
    const rtc_half* __restrict__ w,
    const void* __restrict__ y_prev,
    const float* __restrict__ post_prev,
    rtc_half* __restrict__ normed_h,
    const int D,
    const float rms_eps
)
{
    constexpr int H = K_H;
    constexpr bool WEIGHTED = (K_WEIGHTED != 0);
    constexpr bool FOLD_APPLY = (K_FOLD_APPLY != 0);

    const int h = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D4 = D >> 2;

    float4* s4 = (float4*) (streams + ((u64) r * H + h) * (u64) D);
    const float ph = FOLD_APPLY ? rtc_ldg_f32(post_prev + (u64) r * H + h) : 0.0f;

    float4 reg_s[4];
    float sq = 0.0f;
    int idx = 0;
    for (int c = tid; c < D4; c += 256, ++idx)
    {
        float4 sv = s4[c];
        if constexpr (FOLD_APPLY)
        {
            float4 yv;
            if constexpr (K_Y_FP32 == 0)
            {
                const rtc_half2* y2 = (const rtc_half2*) ((const rtc_half*) y_prev + (u64) r * (u64) D + (u64) (c * 4));
                float2 ya = rtc_h2_to_f2(y2[0]), yb = rtc_h2_to_f2(y2[1]);
                yv = make_float4(ya.x, ya.y, yb.x, yb.y);
            }
            else
            {
                yv = ((const float4*) ((const float*) y_prev + (u64) r * (u64) D))[c];
            }
            sv.x = fmaf(ph, yv.x, sv.x);
            sv.y = fmaf(ph, yv.y, sv.y);
            sv.z = fmaf(ph, yv.z, sv.z);
            sv.w = fmaf(ph, yv.w, sv.w);
            s4[c] = sv;
        }
        sq = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, sq))));
        if (idx < 4) reg_s[idx] = sv;
    }

    sq = hc_warp_sum_lane0(sq);
    __shared__ float sh_sq[8];
    if (lane == 0) sh_sq[warp] = sq;
    __syncthreads();
    if (tid == 0)
    {
        float sum = sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3]
                  + sh_sq[4] + sh_sq[5] + sh_sq[6] + sh_sq[7];
        sh_sq[0] = rsqrtf(sum / (float) D + rms_eps);
    }
    __syncthreads();
    const float rmr = sh_sq[0];

    const uint2* w4 = (const uint2*) (w + (u64) h * (u64) D);
    const float4* ws4 = WEIGHTED ? (const float4*) (wstreams + ((u64) r * H + h) * (u64) D) : nullptr;
    uint2* out4 = (uint2*) (normed_h + ((u64) r * H + h) * (u64) D);

    idx = 0;
    for (int c = tid; c < D4; c += 256, ++idx)
    {
        float4 v;
        if constexpr (WEIGHTED)
        {
            float4 ws = ws4[c];
            v = make_float4(ws.x * rmr, ws.y * rmr, ws.z * rmr, ws.w * rmr);
        }
        else
        {
            float4 sv = (idx < 4) ? reg_s[idx] : s4[c];
            uint2 wk = w4[c];
            float2 wa = rtc_h2_to_f2(rtc_h2_from_u32(wk.x));
            float2 wb = rtc_h2_to_f2(rtc_h2_from_u32(wk.y));
            v = make_float4(
                rtc_det_fmul_rn(sv.x, wa.x) * rmr,
                rtc_det_fmul_rn(sv.y, wa.y) * rmr,
                rtc_det_fmul_rn(sv.z, wb.x) * rmr,
                rtc_det_fmul_rn(sv.w, wb.y) * rmr
            );
        }
        rtc_half2 h0 = rtc_f2_to_h2(v.x, v.y);
        rtc_half2 h1 = rtc_f2_to_h2(v.z, v.w);
        out4[c] = make_uint2(rtc_u32_from_h2(h0), rtc_u32_from_h2(h1));
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 12: gr_dots_decode_mma_rtc (CUDA sm_80+ & ROCm RDNA3/4 WMMA)
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 12

#ifndef K_H
#define K_H 4
#endif
#ifndef K_NWARPS
#define K_NWARPS 8
#endif

#if !RTC_ROCM

extern "C" __global__ __launch_bounds__(K_NWARPS * 32)
void gr_dots_decode_mma_rtc
(
    const rtc_half* __restrict__ normed_h,
    const rtc_half* __restrict__ fn,
    float* __restrict__ dots,
    const int M,
    const int D,
    const int R
)
{
#if RTC_SM >= 800
    constexpr int H = K_H;
    constexpr int NWARPS = K_NWARPS;
    const int bid = (int) blockIdx.x;
    const int jb_idx = bid / H;
    const int h = bid - jb_idx * H;
    const int j0 = jb_idx * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int grp = lane >> 3;
    const int l8 = lane & 7;

    const int D8 = D >> 3;
    const u64 fn_row_stride8 = (u64) H * (u64) D8;
    const int4* fn_base8 = (const int4*) (fn + ((u64) j0 * H + h) * (u64) D);
    const rtc_half* nh_base = normed_h + (u64) h * (u64) D;
    const u64 nh_row_stride = (u64) H * (u64) D;

    __shared__ __align__(16) rtc_half sh_b[NWARPS][8][72];

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    const int k_stride = NWARPS * 64;
    const int r0 = grp;
    const int r1 = grp + 4;
    const bool valid0 = (j0 + r0) < M;
    const bool valid1 = (j0 + r1) < M;
    const int4* f0_ptr = fn_base8 + (u64) r0 * fn_row_stride8;
    const int4* f1_ptr = fn_base8 + (u64) r1 * fn_row_stride8;

    int d0 = warp * 64;
    int4 v0, v1;
    if (d0 < D)
    {
        const int col8 = (d0 >> 3) + l8;
        v0 = valid0 ? gr_ld_cs_i4(f0_ptr + col8) : make_int4(0, 0, 0, 0);
        v1 = valid1 ? gr_ld_cs_i4(f1_ptr + col8) : make_int4(0, 0, 0, 0);
    }

    for (; d0 < D; d0 += k_stride)
    {
        ((int4*) sh_b[warp][r0])[l8] = v0;
        ((int4*) sh_b[warp][r1])[l8] = v1;
        __syncwarp();

        const int d_next = d0 + k_stride;
        if (d_next < D)
        {
            const int col8 = (d_next >> 3) + l8;
            v0 = valid0 ? gr_ld_cs_i4(f0_ptr + col8) : make_int4(0, 0, 0, 0);
            v1 = valid1 ? gr_ld_cs_i4(f1_ptr + col8) : make_int4(0, 0, 0, 0);
        }

        const rtc_half* nh_row = (g < R) ? (nh_base + (u64) g * nh_row_stride + d0) : nullptr;
        const rtc_half* sb_row = sh_b[warp][g];
        RTC_UNROLL
        for (int ks = 0; ks < 4; ++ks)
        {
            const u32 a0 = nh_row ? ((const u32*) (nh_row + ks * 16))[t] : 0u;
            const u32 a2 = nh_row ? ((const u32*) (nh_row + ks * 16 + 8))[t] : 0u;
            const u32 b0 = ((const u32*) (sb_row + ks * 16))[t];
            const u32 b1 = ((const u32*) (sb_row + ks * 16 + 8))[t];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1)
            );
        }
        __syncwarp();
    }

    __syncthreads();
    float (*sh_red)[8][8] = reinterpret_cast<float (*)[8][8]>(sh_b);
    sh_red[warp][g][2 * t]     = c0;
    sh_red[warp][g][2 * t + 1] = c1;
    __syncthreads();

    if (tid < 64)
    {
        const int r = tid >> 3;
        const int jo = tid & 7;
        const int j = j0 + jo;
        if (r < R && j < M)
        {
            float sum = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < NWARPS; ++w) sum += sh_red[w][r][jo];
            dots[((u64) r * (u64) (M + 1) + (u64) j) * H + h] = sum;
        }
    }
#else
    (void) normed_h; (void) fn; (void) dots; (void) M; (void) D; (void) R;
#endif
}

#else // RTC_ROCM

RTC_INLINE int4 gr_ld_nt_i4(const int4* p)
{
    typedef int i32x4_t __attribute__((ext_vector_type(4)));
    i32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const i32x4_t*>(p));
    return make_int4(v[0], v[1], v[2], v[3]);
}

extern "C" __global__ __launch_bounds__(K_NWARPS * 32)
void gr_dots_decode_mma_rtc
(
    const rtc_half* __restrict__ normed_h,
    const rtc_half* __restrict__ fn,
    float* __restrict__ dots,
    const int M,
    const int D,
    const int R
)
{
#if defined(__GFX11__) || defined(__GFX12__)
    constexpr int H = K_H;
    constexpr int NWARPS = K_NWARPS;
    using half8_t  = _Float16 __attribute__((ext_vector_type(8)));
    using half16_t = _Float16 __attribute__((ext_vector_type(16)));
    using float8_t = float    __attribute__((ext_vector_type(8)));

    const int bid = (int) blockIdx.x;
    const int jb_idx = bid / H;
    const int h = bid - jb_idx * H;
    const int j0 = jb_idx * 16;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 3;
    const int l8 = lane & 7;
    const int row_a = lane & 15;
#if defined(__GFX12__)
    const int kh = (lane & 16) >> 1;
#endif

    const int D8 = D >> 3;
    const u64 fn_row_stride8 = (u64) H * (u64) D8;
    const int4* fn_base8 = (const int4*) (fn + ((u64) j0 * H + h) * (u64) D);
    const rtc_half* nh_base = normed_h + (u64) h * (u64) D;
    const u64 nh_row_stride = (u64) H * (u64) D;

    __shared__ __align__(16) rtc_half sh_b[NWARPS][16][72];

    float8_t fragC = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_stride = NWARPS * 64;
    const int r0 = grp, r1 = grp + 4, r2 = grp + 8, r3 = grp + 12;
    const bool valid0 = (j0 + r0) < M;
    const bool valid1 = (j0 + r1) < M;
    const bool valid2 = (j0 + r2) < M;
    const bool valid3 = (j0 + r3) < M;
    const int4* f0_ptr = fn_base8 + (u64) r0 * fn_row_stride8;
    const int4* f1_ptr = fn_base8 + (u64) r1 * fn_row_stride8;
    const int4* f2_ptr = fn_base8 + (u64) r2 * fn_row_stride8;
    const int4* f3_ptr = fn_base8 + (u64) r3 * fn_row_stride8;

    int d0 = warp * 64;
    int4 v0 = make_int4(0, 0, 0, 0);
    int4 v1 = make_int4(0, 0, 0, 0);
    int4 v2 = make_int4(0, 0, 0, 0);
    int4 v3 = make_int4(0, 0, 0, 0);
    if (d0 < D)
    {
        const int col8 = (d0 >> 3) + l8;
        v0 = valid0 ? gr_ld_nt_i4(f0_ptr + col8) : make_int4(0, 0, 0, 0);
        v1 = valid1 ? gr_ld_nt_i4(f1_ptr + col8) : make_int4(0, 0, 0, 0);
        v2 = valid2 ? gr_ld_nt_i4(f2_ptr + col8) : make_int4(0, 0, 0, 0);
        v3 = valid3 ? gr_ld_nt_i4(f3_ptr + col8) : make_int4(0, 0, 0, 0);
    }

    const rtc_half* nh_row = (row_a < R) ? (nh_base + (u64) row_a * nh_row_stride) : nullptr;
    const rtc_half* sb_row = sh_b[warp][row_a];

    for (; d0 < D; d0 += k_stride)
    {
        ((int4*) sh_b[warp][r0])[l8] = v0;
        ((int4*) sh_b[warp][r1])[l8] = v1;
        ((int4*) sh_b[warp][r2])[l8] = v2;
        ((int4*) sh_b[warp][r3])[l8] = v3;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

        const int d_next = d0 + k_stride;
        if (d_next < D)
        {
            const int col8 = (d_next >> 3) + l8;
            v0 = valid0 ? gr_ld_nt_i4(f0_ptr + col8) : make_int4(0, 0, 0, 0);
            v1 = valid1 ? gr_ld_nt_i4(f1_ptr + col8) : make_int4(0, 0, 0, 0);
            v2 = valid2 ? gr_ld_nt_i4(f2_ptr + col8) : make_int4(0, 0, 0, 0);
            v3 = valid3 ? gr_ld_nt_i4(f3_ptr + col8) : make_int4(0, 0, 0, 0);
        }

        RTC_UNROLL
        for (int ks = 0; ks < 4; ++ks)
        {
            const int ko = ks * 16;
#if defined(__GFX12__)
            half8_t fragA = nh_row
                ? *((const half8_t*) (nh_row + d0 + ko + kh))
                : (half8_t){(_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                            (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f};
            half8_t fragB = *((const half8_t*) (sb_row + ko + kh));
            fragC = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fragB, fragA, fragC);
#else
            half16_t fragA = nh_row
                ? *((const half16_t*) (nh_row + d0 + ko))
                : (half16_t){(_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                             (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                             (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                             (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f};
            half16_t fragB = *((const half16_t*) (sb_row + ko));
            fragC = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fragB, fragA, fragC);
#endif
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }

    __syncthreads();
    float (*sh_red)[8][16] = reinterpret_cast<float (*)[8][16]>(sh_b);
    if (row_a < R)
    {
        RTC_UNROLL
        for (int i = 0; i < 8; ++i)
        {
#if defined(__GFX12__)
            const int col = ((lane >> 4) << 3) + i;
#else
            const int col = (i << 1) + (lane >> 4);
#endif
            sh_red[warp][row_a][col] = fragC[i];
        }
    }
    __syncthreads();

    if (tid < R * 16)
    {
        const int r = tid >> 4;
        const int jo = tid & 15;
        const int j = j0 + jo;
        if (j < M)
        {
            float sum = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < NWARPS; ++w) sum += sh_red[w][r][jo];
            dots[((u64) r * (u64) (M + 1) + (u64) j) * H + h] = sum;
        }
    }
#else
    (void) normed_h; (void) fn; (void) dots; (void) M; (void) D; (void) R;
#endif
}

#endif // !RTC_ROCM

// ---------------------------------------------------------------------------
// KERNEL_KIND == 13: gr_finalize_decode_mma_rtc (CUDA sm_80+ & ROCm RDNA3/4 WMMA)
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 13

#ifndef K_H
#define K_H 4
#endif
#ifndef K_HALF_OUT
#define K_HALF_OUT 1
#endif

#if !RTC_ROCM

extern "C" __global__ __launch_bounds__(K_H * 64)
void gr_finalize_decode_mma_rtc
(
    const rtc_half* __restrict__ normed_h,
    const float* __restrict__ dots,
    const rtc_half* __restrict__ upt,
    float* __restrict__ post,
    void* __restrict__ mixed,
    const int D,
    const int LR,
    const int R
)
{
#if RTC_SM >= 800
    constexpr int H = K_H;
    constexpr bool HALF_OUT = (K_HALF_OUT != 0);
    const int block_c0 = (int) blockIdx.x * 4;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int h = warp >> 1;
    const int tile = warp & 1;
    const int c0 = block_c0 + tile * 2;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int q_sel = lane >> 4;
    const int kp = lane & 15;
    const int D4 = D >> 2;
    const int M = LR + (post ? H : 0);

    const int4* u_quad = (const int4*) (upt + (((u64) h * (u64) D4 + (u64) (c0 + q_sel)) * (u64) LR) * 4);
    const int lr2 = LR >> 1;
    int4 u_pk0 = (kp < lr2) ? gr_ld_cs_i4(u_quad + kp) : make_int4(0, 0, 0, 0);
    int4 u_pk1 = (16 + kp < lr2) ? gr_ld_cs_i4(u_quad + 16 + kp) : make_int4(0, 0, 0, 0);

    const int lr_stride = LR + 8;
    extern __shared__ rtc_half t_sh[];
    const float inv_h = 1.0f / (float) H;
    const float4* dots4 = (const float4*) dots;
    for (int idx = tid; idx < R * LR; idx += H * 64)
    {
        const int r = idx / LR, i = idx - r * LR;
        float4 d4 = dots4[(u64) r * (u64) (M + 1) + (u64) i];
        float v = (d4.x + d4.y + d4.z + d4.w) * inv_h;
        t_sh[(u64) r * (u64) lr_stride + (u64) i] = rtc_f_to_h(v * hc_sigmoidf(v));
    }
    if (post && block_c0 == 0 && tid < R * H)
    {
        const int r = tid / H, hh = tid - r * H;
        float4 d4 = dots4[(u64) r * (u64) (M + 1) + (u64) (LR + hh)];
        float v = (d4.x + d4.y + d4.z + d4.w) * inv_h;
        post[tid] = 2.0f * hc_sigmoidf(v);
    }
    __syncthreads();

    __shared__ u32 sh_u[2][H * 2][8][20];
    float c_0 = 0.0f, c_1 = 0.0f, c_2 = 0.0f, c_3 = 0.0f;

    int buf = 0;
    for (int k0 = 0; k0 < LR; k0 += 32, buf ^= 1)
    {
        const u32 p0 = __byte_perm((u32) u_pk0.x, (u32) u_pk0.z, 0x5410u);
        const u32 p1 = __byte_perm((u32) u_pk0.x, (u32) u_pk0.z, 0x7632u);
        const u32 p2 = __byte_perm((u32) u_pk0.y, (u32) u_pk0.w, 0x5410u);
        const u32 p3 = __byte_perm((u32) u_pk0.y, (u32) u_pk0.w, 0x7632u);
        const int col_base = q_sel * 4;
        sh_u[buf][warp][col_base + 0][kp] = p0;
        sh_u[buf][warp][col_base + 1][kp] = p1;
        sh_u[buf][warp][col_base + 2][kp] = p2;
        sh_u[buf][warp][col_base + 3][kp] = p3;
        __syncwarp();

        int4 u_pk2 = make_int4(0, 0, 0, 0);
        const int k_pf = k0 + 64;
        if (k_pf < LR)
        {
            const int kp_g = (k_pf >> 1) + kp;
            if (kp_g < lr2) u_pk2 = gr_ld_cs_i4(u_quad + kp_g);
        }

        const rtc_half* ts_row = (g < R) ? (t_sh + (u64) g * (u64) lr_stride + k0) : nullptr;
        {
            const u32 a0 = ts_row ? ((const u32*) ts_row)[t] : 0u;
            const u32 a2 = ts_row ? ((const u32*) (ts_row + 8))[t] : 0u;
            const u32 b0 = sh_u[buf][warp][g][t];
            const u32 b1 = sh_u[buf][warp][g][4 + t];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c_0), "+f"(c_1), "+f"(c_2), "+f"(c_3)
                : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1)
            );
        }
        if (k0 + 16 < LR)
        {
            const u32 a0 = ts_row ? ((const u32*) (ts_row + 16))[t] : 0u;
            const u32 a2 = ts_row ? ((const u32*) (ts_row + 24))[t] : 0u;
            const u32 b0 = sh_u[buf][warp][g][8 + t];
            const u32 b1 = sh_u[buf][warp][g][12 + t];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c_0), "+f"(c_1), "+f"(c_2), "+f"(c_3)
                : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1)
            );
        }
        u_pk0 = u_pk1;
        u_pk1 = u_pk2;
    }

    __shared__ float sh_o[H][8][16];
    if (g < R)
    {
        const rtc_half2 nh2 = ((const rtc_half2*) (normed_h + ((u64) g * H + h) * (u64) D + (u64) (c0 * 4)))[t];
        const float2 nh = rtc_h2_to_f2(nh2);
        sh_o[h][g][tile * 8 + 2 * t]     = hc_sigmoidf(c_0) * nh.x;
        sh_o[h][g][tile * 8 + 2 * t + 1] = hc_sigmoidf(c_1) * nh.y;
    }
    __syncthreads();

    if (tid < R * 16)
    {
        const int r = tid >> 4;
        const int col = tid & 15;
        const float out_v = (sh_o[0][r][col] + sh_o[1][r][col] + sh_o[2][r][col] + sh_o[3][r][col]) * inv_h;
        if constexpr (HALF_OUT)
            ((rtc_half*) mixed)[(u64) r * (u64) D + (u64) (block_c0 * 4 + col)] = rtc_f_to_h(out_v);
        else
            ((float*) mixed)[(u64) r * (u64) D + (u64) (block_c0 * 4 + col)] = out_v;
    }
#else
    (void) normed_h; (void) dots; (void) upt; (void) post; (void) mixed; (void) D; (void) LR; (void) R;
#endif
}

#else // RTC_ROCM

RTC_INLINE int4 gr_fin_ld_nt_i4(const int4* p)
{
    typedef int i32x4_t __attribute__((ext_vector_type(4)));
    i32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const i32x4_t*>(p));
    return make_int4(v[0], v[1], v[2], v[3]);
}

extern "C" __global__ __launch_bounds__(K_H * 64)
void gr_finalize_decode_mma_rtc
(
    const rtc_half* __restrict__ normed_h,
    const float* __restrict__ dots,
    const rtc_half* __restrict__ upt,
    float* __restrict__ post,
    void* __restrict__ mixed,
    const int D,
    const int LR,
    const int R
)
{
#if defined(__GFX11__) || defined(__GFX12__)
    constexpr int H = K_H;
    constexpr bool HALF_OUT = (K_HALF_OUT != 0);
    constexpr int SPLIT_K = 2;
    constexpr int TOTAL_WARPS = H * SPLIT_K;
    using half8_t  = _Float16 __attribute__((ext_vector_type(8)));
    using half16_t = _Float16 __attribute__((ext_vector_type(16)));
    using float8_t = float    __attribute__((ext_vector_type(8)));

    const int c0 = (int) blockIdx.x * 4;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int h = warp / SPLIT_K;
    const int sk = warp - h * SPLIT_K;
    const int lane = tid & 31;
    const int q_sel = lane >> 4;
    const int kp = lane & 15;
    const int row_a = lane & 15;
#if defined(__GFX12__)
    const int kh = (lane & 16) >> 1;
#endif
    const int D4 = D >> 2;
    const int lr2 = LR >> 1;
    const int M = LR + (post ? H : 0);
    const int k_stride = SPLIT_K * 32;

    const int4* u_qa = (const int4*) (upt + (((u64) h * (u64) D4 + (u64) (c0 + q_sel)) * (u64) LR) * 4);
    const int4* u_qb = (const int4*) (upt + (((u64) h * (u64) D4 + (u64) (c0 + 2 + q_sel)) * (u64) LR) * 4);
    const int k_init0 = sk * 32;
    const int k_init1 = k_init0 + k_stride;
    const int kp0 = (k_init0 >> 1) + kp;
    const int kp1 = (k_init1 >> 1) + kp;
    int4 pk_a0 = (k_init0 < LR && kp0 < lr2) ? gr_fin_ld_nt_i4(u_qa + kp0) : make_int4(0, 0, 0, 0);
    int4 pk_b0 = (k_init0 < LR && kp0 < lr2) ? gr_fin_ld_nt_i4(u_qb + kp0) : make_int4(0, 0, 0, 0);
    int4 pk_a1 = (k_init1 < LR && kp1 < lr2) ? gr_fin_ld_nt_i4(u_qa + kp1) : make_int4(0, 0, 0, 0);
    int4 pk_b1 = (k_init1 < LR && kp1 < lr2) ? gr_fin_ld_nt_i4(u_qb + kp1) : make_int4(0, 0, 0, 0);

    const int lr_stride = LR + 8;
    extern __shared__ __align__(16) rtc_half t_sh[];
    const float inv_h = 1.0f / (float) H;
    const float4* dots4 = (const float4*) dots;
    for (int idx = tid; idx < R * LR; idx += TOTAL_WARPS * 32)
    {
        const int r = idx / LR, i = idx - r * LR;
        float4 d4 = dots4[(u64) r * (u64) (M + 1) + (u64) i];
        float v = (d4.x + d4.y + d4.z + d4.w) * inv_h;
        t_sh[(u64) r * (u64) lr_stride + (u64) i] = rtc_f_to_h(v * hc_sigmoidf(v));
    }
    if (post && c0 == 0 && tid < R * H)
    {
        const int r = tid / H, hh = tid - r * H;
        float4 d4 = dots4[(u64) r * (u64) (M + 1) + (u64) (LR + hh)];
        float v = (d4.x + d4.y + d4.z + d4.w) * inv_h;
        post[tid] = 2.0f * hc_sigmoidf(v);
    }
    __syncthreads();

    __shared__ __align__(16) u32 sh_u[TOTAL_WARPS][16][20];
    float8_t fragC = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const rtc_half* ts_row = (row_a < R) ? (t_sh + (u64) row_a * (u64) lr_stride) : nullptr;
    const rtc_half* su_row = (const rtc_half*) sh_u[warp][row_a];

    for (int k0 = k_init0; k0 < LR; k0 += k_stride)
    {
        {
            const rtc_half2* h2 = (const rtc_half2*) &pk_a0;
            const int cb = q_sel * 4;
            ((rtc_half2*) sh_u[warp][cb + 0])[kp] = rtc_h2_lows(h2[0], h2[2]);
            ((rtc_half2*) sh_u[warp][cb + 1])[kp] = rtc_h2_highs(h2[0], h2[2]);
            ((rtc_half2*) sh_u[warp][cb + 2])[kp] = rtc_h2_lows(h2[1], h2[3]);
            ((rtc_half2*) sh_u[warp][cb + 3])[kp] = rtc_h2_highs(h2[1], h2[3]);
        }
        {
            const rtc_half2* h2 = (const rtc_half2*) &pk_b0;
            const int cb = 8 + q_sel * 4;
            ((rtc_half2*) sh_u[warp][cb + 0])[kp] = rtc_h2_lows(h2[0], h2[2]);
            ((rtc_half2*) sh_u[warp][cb + 1])[kp] = rtc_h2_highs(h2[0], h2[2]);
            ((rtc_half2*) sh_u[warp][cb + 2])[kp] = rtc_h2_lows(h2[1], h2[3]);
            ((rtc_half2*) sh_u[warp][cb + 3])[kp] = rtc_h2_highs(h2[1], h2[3]);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

        int4 pk_a2 = make_int4(0, 0, 0, 0);
        int4 pk_b2 = make_int4(0, 0, 0, 0);
        const int k_next2 = k0 + 2 * k_stride;
        if (k_next2 < LR)
        {
            const int kp_g = (k_next2 >> 1) + kp;
            pk_a2 = (kp_g < lr2) ? gr_fin_ld_nt_i4(u_qa + kp_g) : make_int4(0, 0, 0, 0);
            pk_b2 = (kp_g < lr2) ? gr_fin_ld_nt_i4(u_qb + kp_g) : make_int4(0, 0, 0, 0);
        }

        {
#if defined(__GFX12__)
            half8_t fragA = ts_row
                ? *((const half8_t*) (ts_row + k0 + kh))
                : (half8_t){(_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                            (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f};
            half8_t fragB = *((const half8_t*) (su_row + kh));
            fragC = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fragB, fragA, fragC);
#else
            half16_t fragA = ts_row
                ? *((const half16_t*) (ts_row + k0))
                : (half16_t){(_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                             (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                             (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                             (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f};
            half16_t fragB = *((const half16_t*) (su_row));
            fragC = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fragB, fragA, fragC);
#endif
        }
        if (k0 + 16 < LR)
        {
#if defined(__GFX12__)
            half8_t fragA = ts_row
                ? *((const half8_t*) (ts_row + k0 + 16 + kh))
                : (half8_t){(_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                            (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f};
            half8_t fragB = *((const half8_t*) (su_row + 16 + kh));
            fragC = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(fragB, fragA, fragC);
#else
            half16_t fragA = ts_row
                ? *((const half16_t*) (ts_row + k0 + 16))
                : (half16_t){(_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                             (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                             (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f,
                             (_Float16)0.f, (_Float16)0.f, (_Float16)0.f, (_Float16)0.f};
            half16_t fragB = *((const half16_t*) (su_row + 16));
            fragC = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fragB, fragA, fragC);
#endif
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

        pk_a0 = pk_a1;
        pk_b0 = pk_b1;
        pk_a1 = pk_a2;
        pk_b1 = pk_b2;
    }

    __syncthreads();
    float (*sh_red)[SPLIT_K][8][16] = reinterpret_cast<float (*)[SPLIT_K][8][16]>(sh_u);
    if (row_a < R)
    {
        RTC_UNROLL
        for (int i = 0; i < 8; ++i)
        {
#if defined(__GFX12__)
            const int col = ((lane >> 4) << 3) + i;
#else
            const int col = (i << 1) + (lane >> 4);
#endif
            sh_red[h][sk][row_a][col] = fragC[i];
        }
    }
    __syncthreads();

    if (tid < R * 16)
    {
        const int r = tid >> 4;
        const int col = tid & 15;
        float out_v = 0.0f;
        RTC_UNROLL
        for (int hh = 0; hh < H; ++hh)
        {
            float acc = 0.0f;
            RTC_UNROLL
            for (int s = 0; s < SPLIT_K; ++s) acc += sh_red[hh][s][r][col];
            const float nf = rtc_h_to_f(normed_h[((u64) r * H + hh) * (u64) D + (u64) (c0 * 4 + col)]);
            out_v = fmaf(hc_sigmoidf(acc), nf, out_v);
        }
        out_v *= inv_h;
        if constexpr (HALF_OUT)
            ((rtc_half*) mixed)[(u64) r * (u64) D + (u64) (c0 * 4 + col)] = rtc_f_to_h(out_v);
        else
            ((float*) mixed)[(u64) r * (u64) D + (u64) (c0 * 4 + col)] = out_v;
    }
#else
    (void) normed_h; (void) dots; (void) upt; (void) post; (void) mixed; (void) D; (void) LR; (void) R;
#endif
}

#endif // !RTC_ROCM

// ---------------------------------------------------------------------------
// KERNEL_KIND == 14: gr_mix_norm_apply_rtc (CUDA only)
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 14

#if !RTC_ROCM

#ifndef K_HAS_APPLY
#define K_HAS_APPLY 0
#endif
#ifndef K_Y_FP32
#define K_Y_FP32 0
#endif

extern "C" __global__ __launch_bounds__(256)
void gr_mix_norm_apply_rtc
(
    float* __restrict__ s3,
    const void* __restrict__ y_prev,
    const float* __restrict__ post_prev,
    const rtc_half* __restrict__ w_h,
    rtc_half* __restrict__ xw_out,
    const int R,
    const int H,
    const int D,
    const float eps
)
{
    constexpr bool HAS_APPLY = (K_HAS_APPLY != 0);
    constexpr bool Y_F32 = (K_Y_FP32 != 0);

    const int bid = (int) blockIdx.x;
    const int r = bid / H;
    const int h = bid - r * H;
    if (r >= R) return;

    const int tid = (int) threadIdx.x;
    const int n_vec = D >> 2;
    float* s_row = s3 + (i64) bid * D;
    const rtc_half* w_row = w_h + (i64) h * D;
    rtc_half* xw_row = xw_out + (i64) bid * D;
    const float p_prev = HAS_APPLY ? post_prev[bid] : 0.0f;

    float4 reg[4];
    float ss = 0.0f;
    const bool fits_reg = (n_vec <= 1024);

    if (fits_reg)
    {
        int iter = 0;
        for (int v = tid; v < n_vec; v += 256, ++iter)
        {
            float4 sv = *reinterpret_cast<const float4*>(s_row + (v << 2));
            if constexpr (HAS_APPLY)
            {
                float4 yv;
                if constexpr (Y_F32)
                {
                    yv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(y_prev) + (i64) r * D + (v << 2));
                }
                else
                {
                    const rtc_half* yp = reinterpret_cast<const rtc_half*>(y_prev) + (i64) r * D + (v << 2);
                    float2 f01 = rtc_h2_to_f2(*reinterpret_cast<const rtc_half2*>(yp));
                    float2 f23 = rtc_h2_to_f2(*reinterpret_cast<const rtc_half2*>(yp + 2));
                    yv = make_float4(f01.x, f01.y, f23.x, f23.y);
                }
                sv.x += p_prev * yv.x;
                sv.y += p_prev * yv.y;
                sv.z += p_prev * yv.z;
                sv.w += p_prev * yv.w;
                *reinterpret_cast<float4*>(s_row + (v << 2)) = sv;
            }
            reg[iter] = sv;
            ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
        }
    }
    else
    {
        for (int v = tid; v < n_vec; v += 256)
        {
            float4 sv = *reinterpret_cast<const float4*>(s_row + (v << 2));
            if constexpr (HAS_APPLY)
            {
                float4 yv;
                if constexpr (Y_F32)
                {
                    yv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(y_prev) + (i64) r * D + (v << 2));
                }
                else
                {
                    const rtc_half* yp = reinterpret_cast<const rtc_half*>(y_prev) + (i64) r * D + (v << 2);
                    float2 f01 = rtc_h2_to_f2(*reinterpret_cast<const rtc_half2*>(yp));
                    float2 f23 = rtc_h2_to_f2(*reinterpret_cast<const rtc_half2*>(yp + 2));
                    yv = make_float4(f01.x, f01.y, f23.x, f23.y);
                }
                sv.x += p_prev * yv.x;
                sv.y += p_prev * yv.y;
                sv.z += p_prev * yv.z;
                sv.w += p_prev * yv.w;
                *reinterpret_cast<float4*>(s_row + (v << 2)) = sv;
            }
            ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
        }
    }

    for (int off = 16; off > 0; off >>= 1)
        ss += rtc_shfl_xor(ss, off);
    __shared__ float smem_ss[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem_ss[warp] = ss;
    __syncthreads();
    if (tid == 0)
    {
        float tot = smem_ss[0] + smem_ss[1] + smem_ss[2] + smem_ss[3]
                  + smem_ss[4] + smem_ss[5] + smem_ss[6] + smem_ss[7];
        smem_ss[0] = rsqrtf(tot / (float) D + eps) / (float) H;
    }
    __syncthreads();
    const float scale = smem_ss[0];

    if (fits_reg)
    {
        int iter = 0;
        for (int v = tid; v < n_vec; v += 256, ++iter)
        {
            float4 sv = reg[iter];
            const rtc_half* wp = w_row + (v << 2);
            float2 w01 = rtc_h2_to_f2(*reinterpret_cast<const rtc_half2*>(wp));
            float2 w23 = rtc_h2_to_f2(*reinterpret_cast<const rtc_half2*>(wp + 2));
            rtc_half* dst = xw_row + (v << 2);
            *reinterpret_cast<rtc_half2*>(dst)     = rtc_f2_to_h2(sv.x * scale * w01.x, sv.y * scale * w01.y);
            *reinterpret_cast<rtc_half2*>(dst + 2) = rtc_f2_to_h2(sv.z * scale * w23.x, sv.w * scale * w23.y);
        }
    }
    else
    {
        for (int v = tid; v < n_vec; v += 256)
        {
            float4 sv = *reinterpret_cast<const float4*>(s_row + (v << 2));
            const rtc_half* wp = w_row + (v << 2);
            float2 w01 = rtc_h2_to_f2(*reinterpret_cast<const rtc_half2*>(wp));
            float2 w23 = rtc_h2_to_f2(*reinterpret_cast<const rtc_half2*>(wp + 2));
            rtc_half* dst = xw_row + (v << 2);
            *reinterpret_cast<rtc_half2*>(dst)     = rtc_f2_to_h2(sv.x * scale * w01.x, sv.y * scale * w01.y);
            *reinterpret_cast<rtc_half2*>(dst + 2) = rtc_f2_to_h2(sv.z * scale * w23.x, sv.w * scale * w23.y);
        }
    }
}

#endif // !RTC_ROCM

// ---------------------------------------------------------------------------
// KERNEL_KIND == 15: gr_mix_silu_post_rtc (CUDA only)
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 15

#if !RTC_ROCM

extern "C" __global__ __launch_bounds__(256)
void gr_mix_silu_post_rtc
(
    const rtc_half* __restrict__ dm,
    rtc_half* __restrict__ t_out,
    float* __restrict__ post_out,
    const int R,
    const int M,
    const int RANK,
    const int H
)
{
    const int r = (int) blockIdx.x;
    if (r >= R) return;
    const rtc_half* dm_row = dm + (i64) r * M;
    rtc_half* t_row = t_out + (i64) r * RANK;
    for (int k = (int) threadIdx.x; k < RANK; k += (int) blockDim.x)
    {
        float v = rtc_h_to_f(dm_row[k]);
        t_row[k] = rtc_f_to_h(v / (1.0f + __expf(-v)));
    }
    if (post_out != nullptr && (int) threadIdx.x < H)
    {
        float v = rtc_h_to_f(dm_row[RANK + (int) threadIdx.x]);
        post_out[r * H + (int) threadIdx.x] = 2.0f / (1.0f + __expf(-v));
    }
}

#endif // !RTC_ROCM

// ---------------------------------------------------------------------------
// KERNEL_KIND == 16: gr_mix_gate_upx_rtc (CUDA only, sm_80+)
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 16

#if !RTC_ROCM

RTC_INLINE void gr_mma_m16n8k16_f16(float d[4], const u32 a[4], const u32 b[2])
{
#if RTC_SM >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
#else
    (void) d; (void) a; (void) b;
#endif
}

extern "C" __global__ __launch_bounds__(128)
void gr_mix_gate_upx_rtc
(
    const rtc_half* __restrict__ t_in,
    const rtc_half* __restrict__ upx_h,
    const rtc_half* __restrict__ xw_in,
    rtc_half* __restrict__ mixed_out,
    const int R,
    const int H,
    const int D,
    const int RANK
)
{
    extern __shared__ rtc_half smem_raw[];
    rtc_half* smem_A = smem_raw;
    rtc_half* smem_B = smem_raw + 16 * RANK;

    const int tid = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    const int r_base = (int) blockIdx.y * 16;
    const int d_warp = (int) blockIdx.x * 32 + warp_id * 8;
    const int dg0 = d_warp >> 2;
    const int n_dg = D >> 2;

    const int total_v8 = (16 * RANK) >> 3;
    for (int idx = tid; idx < total_v8; idx += 128)
    {
        int elem = idx << 3;
        int lr = elem / RANK;
        int lk = elem - lr * RANK;
        int gr = r_base + lr;
        uint4 v = (gr < R) ? *reinterpret_cast<const uint4*>(t_in + (i64) gr * RANK + lk) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(smem_A + elem) = v;
    }
    __syncthreads();

    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;
    const int gr0 = r_base + group_id;
    const int gr1 = gr0 + 8;
    const int gd0 = d_warp + 2 * tid_in_g;

    const int sub_dg = lane_id >> 4;
    const int dk = lane_id & 15;
    rtc_half* my_B = smem_B + warp_id * 128;

    for (int h = 0; h < H; ++h)
    {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const rtc_half* upx_dg = upx_h + (((i64) h * n_dg + (dg0 + sub_dg)) * RANK) * 4;

        for (int k0 = 0; k0 < RANK; k0 += 16)
        {
            u64 raw = *reinterpret_cast<const u64*>(upx_dg + (i64) (k0 + dk) * 4);
            const rtc_half* hp = reinterpret_cast<const rtc_half*>(&raw);
            int n_base = sub_dg * 4;
            my_B[(n_base + 0) * 16 + dk] = hp[0];
            my_B[(n_base + 1) * 16 + dk] = hp[1];
            my_B[(n_base + 2) * 16 + dk] = hp[2];
            my_B[(n_base + 3) * 16 + dk] = hp[3];
            __syncwarp();

            u32 a[4];
            a[0] = *reinterpret_cast<const u32*>(smem_A + group_id * RANK + k0 + 2 * tid_in_g);
            a[1] = *reinterpret_cast<const u32*>(smem_A + (group_id + 8) * RANK + k0 + 2 * tid_in_g);
            a[2] = *reinterpret_cast<const u32*>(smem_A + group_id * RANK + k0 + 2 * tid_in_g + 8);
            a[3] = *reinterpret_cast<const u32*>(smem_A + (group_id + 8) * RANK + k0 + 2 * tid_in_g + 8);

            u32 b[2];
            b[0] = *reinterpret_cast<const u32*>(my_B + group_id * 16 + 2 * tid_in_g);
            b[1] = *reinterpret_cast<const u32*>(my_B + group_id * 16 + 2 * tid_in_g + 8);

            gr_mma_m16n8k16_f16(acc, a, b);
            __syncwarp();
        }

        if (gr0 < R)
        {
            float2 x01 = rtc_h2_to_f2(*reinterpret_cast<const rtc_half2*>(xw_in + ((i64) gr0 * H + h) * D + gd0));
            out0 += (1.0f / (1.0f + __expf(-acc[0]))) * x01.x;
            out1 += (1.0f / (1.0f + __expf(-acc[1]))) * x01.y;
        }
        if (gr1 < R)
        {
            float2 x23 = rtc_h2_to_f2(*reinterpret_cast<const rtc_half2*>(xw_in + ((i64) gr1 * H + h) * D + gd0));
            out2 += (1.0f / (1.0f + __expf(-acc[2]))) * x23.x;
            out3 += (1.0f / (1.0f + __expf(-acc[3]))) * x23.y;
        }
    }

    if (gr0 < R)
    {
        *reinterpret_cast<rtc_half2*>(mixed_out + (i64) gr0 * D + gd0) = rtc_f2_to_h2(out0, out1);
    }
    if (gr1 < R)
    {
        *reinterpret_cast<rtc_half2*>(mixed_out + (i64) gr1 * D + gd0) = rtc_f2_to_h2(out2, out3);
    }
}

#endif // !RTC_ROCM

#endif
