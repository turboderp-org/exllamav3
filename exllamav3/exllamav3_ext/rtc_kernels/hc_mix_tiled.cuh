// Self-contained NVRTC / hipRTC kernels for deterministic tiled GatedResidual mix (hc_mix_tiled.cpp):
//   KERNEL_KIND == 0: gr_dots_i8_rtc   (dynamic smem DOTS_SMEM; K_NB, K_FOLD_APPLY, K_Y_FP32)
//   KERNEL_KIND == 1: gr_latent_i8_rtc
//   KERNEL_KIND == 2: gr_gate_i8_rtc   (dynamic smem GATE_SMEM)

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_det_gemm.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#define HC 4
#if RTC_ROCM
    // ROCm uses 1-stage 48 KB LDS with 64-row blocks (RtcDetWmmaTile<2, 1>, 2x B reuse)
    #define DOTS_BM 64
    #define DOTS_STAGES 1
#else
    #define DOTS_BM 32
    #define DOTS_STAGES 2
#endif
#define DOTS_BN 128
#define DOTS_KCH 128
#define DOTS_THREADS 512
#define DOTS_MAXN 512
#define DOTS_A_BYTES (2 * DOTS_BM * DOTS_KCH)
#define DOTS_B_BYTES (2 * DOTS_BN * DOTS_KCH)
#define DOTS_STAGE_BYTES (DOTS_A_BYTES + DOTS_B_BYTES)
#define DOTS_SMEM (DOTS_STAGES * DOTS_STAGE_BYTES)

#define GATE_BM 64
#if RTC_ROCM
    // RDNA3/4 have large VGPR files and benefit from 2x2 WMMA register blocking (3 WMMAs per LDS load)
    #define GATE_TD 32
    #define GATE_THREADS 256
#else
    // CUDA targets <= 64 regs/thread (2 blocks/SM = 32 warps/SM) with 16x16 per-warp tiles
    #define GATE_TD 16
    #define GATE_THREADS 512
#endif
#define GATE_KCH 64
#define GATE_A_BYTES (2 * GATE_BM * GATE_KCH)
#define GATE_B_BYTES (2 * HC * GATE_TD * GATE_KCH)
#define GATE_STAGE_BYTES (GATE_A_BYTES + GATE_B_BYTES)
#define GATE_SMEM (2 * GATE_STAGE_BYTES)

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: gr_dots_i8_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

#ifndef K_NB
#define K_NB 1
#endif
#ifndef K_FOLD_APPLY
#define K_FOLD_APPLY 0
#endif
#ifndef K_Y_FP32
#define K_Y_FP32 0
#endif

extern "C" __global__ __launch_bounds__(DOTS_THREADS)
void gr_dots_i8_rtc
(
    float* __restrict__ s,              // (R, HC * D), updated in-place when K_FOLD_APPLY
    const rtc_half* __restrict__ w,     // (HC * D)
    const i8* __restrict__ phi,         // (Mpad, HC * D) proj hi
    const i8* __restrict__ plo,         // (Mpad, HC * D) proj lo
    const float* __restrict__ psb,      // (Mpad) proj row scales
    const void* __restrict__ y_prev,    // (R, D) half or float, or null (K_FOLD_APPLY)
    const float* __restrict__ post_prev,// (R, HC) or null (K_FOLD_APPLY)
    float* __restrict__ dm_part,        // (S, Rpad, Mpad)
    float* __restrict__ ss_part,        // (S, Rpad)
    const int R,
    const int D,
    const int Mpad,
    const int kslice,
    const int Rpad
)
{
    constexpr int NB = K_NB;
    constexpr bool FOLD_APPLY = (K_FOLD_APPLY != 0);

    extern __shared__ __align__(128) u8 dsm[];
    __shared__ float sa_s[DOTS_STAGES][DOTS_BM];
    const int HD = HC * D;
    const int t = (int) threadIdx.x, warp = t / 32, lane = t % 32;
    const int wm = warp / 8, wn = warp % 8;
    const int g = lane / 4, tg = lane % 4;
    const int r0 = (int) blockIdx.x * DOTS_BM;
    const int slice = (int) blockIdx.y;
    const int nt0 = (int) blockIdx.z * NB;
    const int k_beg = slice * kslice;
    const int h_slice = k_beg / D;
    const int n_stages = kslice / DOTS_KCH;

    constexpr int B_RING_OFF = DOTS_STAGES * DOTS_A_BYTES;
    auto st_ahi = [&](int st) { return dsm + st * DOTS_A_BYTES; };
    auto st_alo = [&](int st) { return dsm + st * DOTS_A_BYTES + DOTS_BM * DOTS_KCH; };
    auto st_bhi = [&](int st) { return dsm + B_RING_OFF + st * DOTS_B_BYTES; };
    auto st_blo = [&](int st) { return dsm + B_RING_OFF + st * DOTS_B_BYTES + DOTS_BN * DOTS_KCH; };

#if RTC_ROCM
    // A: 64 rows x 128 k -> 16 consecutive floats per thread (8 threads per row).
    // Accumulate ss_lo (first 8) and ss_hi (second 8) separately so the final tree reduction
    // matches CUDA's 16-thread-per-row XOR tree bit-for-bit.
    const int a_row = t / 8, a_t8 = t % 8;
    const int a_c16 = a_t8 * 16;
    const int a_gr = r0 + a_row;
    const int a_swz = rtc_det_swz8(a_row, a_t8);
    float ph_val = 0.0f;
    if constexpr (FOLD_APPLY)
    {
        if (a_gr < R) ph_val = rtc_ldg_f32(post_prev + (u64) a_gr * HC + h_slice);
    }
    float ss_lo = 0.0f, ss_hi = 0.0f;
    float av[16];
#if defined(__GFX11__) || defined(__GFX12__)
    constexpr bool FOLD_LATE = FOLD_APPLY;
#else
    constexpr bool FOLD_LATE = false;
#endif
    float yv_late[FOLD_LATE ? 16 : 1];
    auto fetch_a = [&](int k0)
    {
        const int k = k0 + a_c16;
        RTC_UNROLL
        for (int q = 0; q < 4; ++q)
        {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (a_gr < R)
            {
                float4* sp = (float4*) (s + (u64) a_gr * (u64) HD + k + q * 4);
                v = *sp;
                if constexpr (FOLD_APPLY)
                {
                    const int d_off = k + q * 4 - h_slice * D;
                    float4 yv;
                    if constexpr (K_Y_FP32 == 0)
                    {
                        const rtc_half2* yp = (const rtc_half2*) ((const rtc_half*) y_prev + (u64) a_gr * (u64) D + d_off);
                        float2 y01 = rtc_h2_to_f2(yp[0]), y23 = rtc_h2_to_f2(yp[1]);
                        yv = make_float4(y01.x, y01.y, y23.x, y23.y);
                    }
                    else
                    {
                        yv = *(const float4*) ((const float*) y_prev + (u64) a_gr * (u64) D + d_off);
                    }
                    if constexpr (FOLD_LATE)
                    {
                        yv_late[q * 4] = yv.x; yv_late[q * 4 + 1] = yv.y; yv_late[q * 4 + 2] = yv.z; yv_late[q * 4 + 3] = yv.w;
                    }
                    else
                    {
                        v.x = rtc_det_fmaf_rn(ph_val, yv.x, v.x); v.y = rtc_det_fmaf_rn(ph_val, yv.y, v.y);
                        v.z = rtc_det_fmaf_rn(ph_val, yv.z, v.z); v.w = rtc_det_fmaf_rn(ph_val, yv.w, v.w);
                        *sp = v;
                    }
                }
            }
            av[q * 4] = v.x; av[q * 4 + 1] = v.y; av[q * 4 + 2] = v.z; av[q * 4 + 3] = v.w;
        }
    };
    auto stage_a = [&](int k0, int st)
    {
        const int k = k0 + a_c16;
        if constexpr (FOLD_LATE)
        {
            if (a_gr < R)
            {
                RTC_UNROLL
                for (int q = 0; q < 16; ++q) av[q] = rtc_det_fmaf_rn(ph_val, yv_late[q], av[q]);
                RTC_UNROLL
                for (int q = 0; q < 4; ++q)
                    *(float4*) (s + (u64) a_gr * (u64) HD + k + q * 4) =
                        make_float4(av[q * 4], av[q * 4 + 1], av[q * 4 + 2], av[q * 4 + 3]);
            }
        }
        float v[16];
        RTC_UNROLL
        for (int q = 0; q < 8; ++q) ss_lo = rtc_det_fmaf_rn(av[q], av[q], ss_lo);
        RTC_UNROLL
        for (int q = 8; q < 16; ++q) ss_hi = rtc_det_fmaf_rn(av[q], av[q], ss_hi);
        RTC_UNROLL
        for (int q = 0; q < 4; ++q)
        {
            const rtc_half2* wq = (const rtc_half2*) (w + k + q * 4);
            float2 w0 = rtc_h2_to_f2(wq[0]), w1 = rtc_h2_to_f2(wq[1]);
            v[q * 4]     = rtc_det_fmul_rn(av[q * 4],     w0.x);
            v[q * 4 + 1] = rtc_det_fmul_rn(av[q * 4 + 1], w0.y);
            v[q * 4 + 2] = rtc_det_fmul_rn(av[q * 4 + 2], w1.x);
            v[q * 4 + 3] = rtc_det_fmul_rn(av[q * 4 + 3], w1.y);
        }
        float m = 0.0f;
        RTC_UNROLL
        for (int q = 0; q < 16; ++q) m = rtc_fmaxf(m, rtc_fabsf(v[q]));
        m = rtc_fmaxf(m, rtc_shfl_xor(m, 1));
        m = rtc_fmaxf(m, rtc_shfl_xor(m, 2));
        m = rtc_fmaxf(m, rtc_shfl_xor(m, 4));
        const float scale = m > 0.0f ? m : 1.0f;
        int4 hi4, lo4;
        rtc_det_quant16(v, rtc_det_fdiv_rn(RTC_DET_QMAX, scale), hi4, lo4);
        *(int4*) (st_ahi(st) + a_swz) = hi4;
        *(int4*) (st_alo(st) + a_swz) = lo4;
        if (a_t8 == 0) sa_s[st][a_row] = rtc_det_fdiv_rn(scale, RTC_DET_QMAX);
    };
#else
    // A: 32 rows x 128 k = 4096 floats -> 8 consecutive floats per thread (16 threads per row)
    const int a_row = t / 16, a_t16 = t % 16;
    const int a_c8 = a_t16 * 8, a_cc = a_t16 / 2, a_sub = a_t16 % 2;
    const int a_gr = r0 + a_row;
    const int a_swz = rtc_det_swz8(a_row, a_cc) + a_sub * 8;
    float ph_val = 0.0f;
    if constexpr (FOLD_APPLY)
    {
        if (a_gr < R) ph_val = rtc_ldg_f32(post_prev + (u64) a_gr * HC + h_slice);
    }
    float ss = 0.0f;
    float av[8];
    auto fetch_a = [&](int k0)
    {
        const int k = k0 + a_c8;
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (a_gr < R)
        {
            float4* sp = (float4*) (s + (u64) a_gr * (u64) HD + k);
            v0 = sp[0];
            v1 = sp[1];
            if constexpr (FOLD_APPLY)
            {
                const int d_off = k - h_slice * D;
                float4 y0, y1;
                if constexpr (K_Y_FP32 == 0)
                {
                    int4 yk = *(const int4*) ((const rtc_half*) y_prev + (u64) a_gr * (u64) D + d_off);
                    const rtc_half2* yp = (const rtc_half2*) &yk;
                    float2 ya = rtc_h2_to_f2(yp[0]), yb = rtc_h2_to_f2(yp[1]);
                    float2 yc = rtc_h2_to_f2(yp[2]), yd = rtc_h2_to_f2(yp[3]);
                    y0 = make_float4(ya.x, ya.y, yb.x, yb.y);
                    y1 = make_float4(yc.x, yc.y, yd.x, yd.y);
                }
                else
                {
                    const float4* yp = (const float4*) ((const float*) y_prev + (u64) a_gr * (u64) D + d_off);
                    y0 = yp[0];
                    y1 = yp[1];
                }
                v0.x = rtc_det_fmaf_rn(ph_val, y0.x, v0.x); v0.y = rtc_det_fmaf_rn(ph_val, y0.y, v0.y);
                v0.z = rtc_det_fmaf_rn(ph_val, y0.z, v0.z); v0.w = rtc_det_fmaf_rn(ph_val, y0.w, v0.w);
                v1.x = rtc_det_fmaf_rn(ph_val, y1.x, v1.x); v1.y = rtc_det_fmaf_rn(ph_val, y1.y, v1.y);
                v1.z = rtc_det_fmaf_rn(ph_val, y1.z, v1.z); v1.w = rtc_det_fmaf_rn(ph_val, y1.w, v1.w);
                sp[0] = v0;
                sp[1] = v1;
            }
        }
        av[0] = v0.x; av[1] = v0.y; av[2] = v0.z; av[3] = v0.w;
        av[4] = v1.x; av[5] = v1.y; av[6] = v1.z; av[7] = v1.w;
    };
    auto stage_a = [&](int k0, int st)
    {
        const int k = k0 + a_c8;
        int4 wk = *(const int4*) (w + k);
        const rtc_half2* wq = (const rtc_half2*) &wk;
        const float2 w0 = rtc_h2_to_f2(wq[0]), w1 = rtc_h2_to_f2(wq[1]);
        const float2 w2 = rtc_h2_to_f2(wq[2]), w3 = rtc_h2_to_f2(wq[3]);
        RTC_UNROLL
        for (int q = 0; q < 8; ++q) ss = rtc_det_fmaf_rn(av[q], av[q], ss);
        float v[8] = {
            rtc_det_fmul_rn(av[0], w0.x), rtc_det_fmul_rn(av[1], w0.y),
            rtc_det_fmul_rn(av[2], w1.x), rtc_det_fmul_rn(av[3], w1.y),
            rtc_det_fmul_rn(av[4], w2.x), rtc_det_fmul_rn(av[5], w2.y),
            rtc_det_fmul_rn(av[6], w3.x), rtc_det_fmul_rn(av[7], w3.y)
        };
        float m = 0.0f;
        RTC_UNROLL
        for (int q = 0; q < 8; ++q) m = rtc_fmaxf(m, rtc_fabsf(v[q]));
        m = rtc_fmaxf(m, rtc_shfl_xor(m, 1));
        m = rtc_fmaxf(m, rtc_shfl_xor(m, 2));
        m = rtc_fmaxf(m, rtc_shfl_xor(m, 4));
        m = rtc_fmaxf(m, rtc_shfl_xor(m, 8));
        const float scale = m > 0.0f ? m : 1.0f;
        const float inv = rtc_det_fdiv_rn(RTC_DET_QMAX, scale);
        u32 ph[2], pl[2];
        RTC_UNROLL
        for (int ww = 0; ww < 2; ++ww)
        {
            u32 h = 0u, l = 0u;
            RTC_UNROLL
            for (int b = 0; b < 4; ++b)
            {
                i8 hi, lo;
                rtc_det_quant_split(v[ww * 4 + b], inv, hi, lo);
                h |= ((u32) (u8) hi) << (8 * b);
                l |= ((u32) (u8) lo) << (8 * b);
            }
            ph[ww] = h; pl[ww] = l;
        }
        *(uint2*) (st_ahi(st) + a_swz) = make_uint2(ph[0], ph[1]);
        *(uint2*) (st_alo(st) + a_swz) = make_uint2(pl[0], pl[1]);
        if (a_t16 == 0) sa_s[st][a_row] = rtc_det_fdiv_rn(scale, RTC_DET_QMAX);
    };
#endif

    // B: 128 proj rows x 128 k int8 per N-tile = 1024 pieces -> two pairs per thread
    auto issue_b = [&](int k0, int ib, int st)
    {
        RTC_UNROLL
        for (int q = 0; q < 2; ++q)
        {
            const int i = t + q * DOTS_THREADS, row = i / 8, cc = i % 8;
            const int gn = (nt0 + ib) * DOTS_BN + row;
            const int bytes = (gn < Mpad) ? 16 : 0;
            const u64 off = bytes ? (u64) gn * (u64) HD + (u64) (k0 + cc * 16) : 0ull;
            rtc_det_cp_async16(rtc_det_smem_u32(st_bhi(st) + rtc_det_swz8(row, cc)), phi + off, bytes);
            rtc_det_cp_async16(rtc_det_smem_u32(st_blo(st) + rtc_det_swz8(row, cc)), plo + off, bytes);
        }
    };

#if RTC_ROCM
    RtcDetWmmaTile<2, 1> wt[NB];
    RTC_UNROLL
    for (int ib = 0; ib < NB; ++ib) wt[ib].clear();
#else
    float facc[NB][2][4];
    RTC_UNROLL
    for (int ib = 0; ib < NB; ++ib)
        RTC_UNROLL
        for (int j = 0; j < 2; ++j)
            RTC_UNROLL
            for (int q = 0; q < 4; ++q) facc[ib][j][q] = 0.0f;
#endif

    issue_b(k_beg, 0, 0); rtc_det_cp_async_commit();
    fetch_a(k_beg); stage_a(k_beg, 0);
    for (int stg = 0; stg < n_stages; ++stg)
    {
        const int k0 = k_beg + stg * DOTS_KCH;
        const bool more_k = stg + 1 < n_stages;
        const int a_st = DOTS_STAGES > 1 ? (stg & 1) : 0;
        const u32 a_hi = rtc_det_smem_u32(st_ahi(a_st)), a_lo = rtc_det_smem_u32(st_alo(a_st));

        RTC_UNROLL
        for (int ib = 0; ib < NB; ++ib)
        {
            const int b_step = stg * NB + ib;
            const int b_st = DOTS_STAGES > 1 ? (b_step & 1) : 0;
            rtc_det_cp_async_wait<0>();
            __syncthreads();
            if constexpr (DOTS_STAGES > 1)
            {
                if (ib + 1 < NB)
                {
                    issue_b(k0, ib + 1, b_st ^ 1);
                    rtc_det_cp_async_commit();
                }
                else if (more_k)
                {
                    issue_b(k0 + DOTS_KCH, 0, b_st ^ 1);
                    rtc_det_cp_async_commit();
                }
            }
            if (ib == 0 && more_k) fetch_a(k0 + DOTS_KCH);

            const u32 b_hi = rtc_det_smem_u32(st_bhi(b_st)), b_lo = rtc_det_smem_u32(st_blo(b_st));
#if RTC_ROCM
            wt[ib].template chunk<128, DOTS_KCH>(a_hi, a_lo, wm * 32, b_hi, b_lo, wn * 16, sa_s[a_st], lane);
#else
            i32 acc_hh[2][4], acc_x[2][4];
            RTC_UNROLL
            for (int j = 0; j < 2; ++j)
                RTC_UNROLL
                for (int q = 0; q < 4; ++q) { acc_hh[j][q] = 0; acc_x[j][q] = 0; }
            RTC_UNROLL
            for (int ks = 0; ks < DOTS_KCH; ks += 32)
            {
                u32 ah[4], al[4], bh[2][2], bl[2][2], r4[4];
                rtc_det_load_a<128>(ah, a_hi, wm * 16, ks / 16, lane);
                rtc_det_load_a<128>(al, a_lo, wm * 16, ks / 16, lane);
                rtc_det_load_b2<128>(r4, b_hi, wn * 16, ks / 16, lane);
                bh[0][0] = r4[0]; bh[0][1] = r4[1]; bh[1][0] = r4[2]; bh[1][1] = r4[3];
                rtc_det_load_b2<128>(r4, b_lo, wn * 16, ks / 16, lane);
                bl[0][0] = r4[0]; bl[0][1] = r4[1]; bl[1][0] = r4[2]; bl[1][1] = r4[3];
                rtc_det_mma3(acc_hh[0], acc_x[0], ah, al, bh[0], bl[0]);
                rtc_det_mma3(acc_hh[1], acc_x[1], ah, al, bh[1], bl[1]);
            }
            const float s0 = sa_s[a_st][wm * 16 + g], s1 = sa_s[a_st][wm * 16 + g + 8];
            RTC_UNROLL
            for (int j = 0; j < 2; ++j)
                RTC_UNROLL
                for (int q = 0; q < 4; ++q)
                    facc[ib][j][q] = rtc_det_flush(acc_hh[j][q], acc_x[j][q], q >= 2 ? s1 : s0, facc[ib][j][q]);
#endif
            if constexpr (DOTS_STAGES == 1)
            {
                if (ib + 1 < NB)
                {
                    __syncthreads();
                    issue_b(k0, ib + 1, 0);
                }
                else if (more_k)
                {
                    __syncthreads();
                    issue_b(k0 + DOTS_KCH, 0, 0);
                    stage_a(k0 + DOTS_KCH, 0);
                }
            }
            else if (ib == NB - 1 && more_k)
            {
                stage_a(k0 + DOTS_KCH, a_st ^ 1);
            }
        }
    }
    rtc_det_cp_async_wait<0>();
    __syncthreads();

    float (*cs_)[DOTS_BN + 4] = (float (*)[DOTS_BN + 4]) dsm;
    static_assert(DOTS_BM * (DOTS_BN + 4) * 4 <= DOTS_SMEM, "dots staging must fit the ring");
    float* out = dm_part + (u64) slice * (u64) Rpad * (u64) Mpad;
    RTC_UNROLL
    for (int ib = 0; ib < NB; ++ib)
    {
        const int n0 = (nt0 + ib) * DOTS_BN;
#if RTC_ROCM
        RTC_UNROLL
        for (int i = 0; i < 2; ++i)
            RTC_UNROLL
            for (int v = 0; v < 8; ++v)
                cs_[wm * 32 + i * 16 + rtc_det_wmma_row(v, lane)][wn * 16 + (lane & 15)] = wt[ib].acc[i][0][v];
#else
        RTC_UNROLL
        for (int j = 0; j < 2; ++j)
            RTC_UNROLL
            for (int q = 0; q < 4; ++q)
                cs_[wm * 16 + g + (q >= 2 ? 8 : 0)][wn * 16 + j * 8 + tg * 2 + (q & 1)] = facc[ib][j][q];
#endif
        __syncthreads();
        RTC_UNROLL
        for (int q = 0; q < (DOTS_BM * DOTS_BN) / DOTS_THREADS; ++q)
        {
            const int idx = t + q * DOTS_THREADS;
            const int i = idx / DOTS_BN, j = idx % DOTS_BN;
            if (n0 + j < Mpad) out[(u64) (r0 + i) * (u64) Mpad + (u64) (n0 + j)] = rtc_det_fmul_rn(cs_[i][j], psb[n0 + j]);
        }
        if (ib + 1 < NB) __syncthreads();
    }

#if RTC_ROCM
    float ss = rtc_det_fadd_rn(ss_lo, ss_hi);
    ss = rtc_det_fadd_rn(ss, rtc_shfl_xor(ss, 1));
    ss = rtc_det_fadd_rn(ss, rtc_shfl_xor(ss, 2));
    ss = rtc_det_fadd_rn(ss, rtc_shfl_xor(ss, 4));
    if (a_t8 == 0 && blockIdx.z == 0) ss_part[(u64) slice * (u64) Rpad + (u64) (r0 + a_row)] = ss;
#else
    ss = rtc_det_fadd_rn(ss, rtc_shfl_xor(ss, 1));
    ss = rtc_det_fadd_rn(ss, rtc_shfl_xor(ss, 2));
    ss = rtc_det_fadd_rn(ss, rtc_shfl_xor(ss, 4));
    ss = rtc_det_fadd_rn(ss, rtc_shfl_xor(ss, 8));
    if (a_t16 == 0 && blockIdx.z == 0) ss_part[(u64) slice * (u64) Rpad + (u64) (r0 + a_row)] = ss;
#endif
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: gr_latent_i8_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(DOTS_MAXN)
void gr_latent_i8_rtc
(
    const float* __restrict__ dm_part,  // (S, Rpad, Mpad)
    const float* __restrict__ ss_part,  // (S, Rpad)
    float* __restrict__ rmr,            // (R, HC)
    i8* __restrict__ thi,               // (R, LR)
    i8* __restrict__ tlo,               // (R, LR)
    float* __restrict__ ts,             // (R, LR / 64)
    float* __restrict__ post,           // (R, HC) or nullptr
    const int R,
    const int D,
    const int LR,
    const int M,
    const int Mpad,
    const int S,
    const int Rpad,
    const float eps
)
{
    (void) R;
    __shared__ float rmr_s[HC];
    __shared__ float wmax[DOTS_MAXN / 32];
    const int r = (int) blockIdx.x, j = (int) threadIdx.x;
    const int q = S / HC;
    if (j < HC)
    {
        float a = 0.0f;
        for (int sl = j * q; sl < (j + 1) * q; ++sl) a = rtc_det_fadd_rn(a, ss_part[(u64) sl * (u64) Rpad + (u64) r]);
        float v = rtc_det_fdiv_rn(1.0f, rtc_det_fsqrt_rn(rtc_det_fadd_rn(rtc_det_fdiv_rn(a, (float) D), eps)));
        rmr_s[j] = v;
        rmr[r * HC + j] = v;
    }
    __syncthreads();
    float v = 0.0f;
    if (j < M)
    {
        for (int sl = 0; sl < S; ++sl)
            v = rtc_det_fmaf_rn(rmr_s[sl / q], dm_part[((u64) sl * (u64) Rpad + (u64) r) * (u64) Mpad + (u64) j], v);
        v = rtc_det_fmul_rn(v, 1.0f / (float) HC);
    }
    if (j >= LR)
    {
        if (post && j < M) post[r * HC + (j - LR)] = rtc_det_fmul_rn(2.0f, rtc_sigmoid_det(v));
    }
    const float tv = j < LR ? rtc_silu_det(v) : 0.0f;
    float m = rtc_fabsf(tv);
    RTC_UNROLL
    for (int o = 16; o > 0; o >>= 1) m = rtc_fmaxf(m, rtc_shfl_xor(m, o));
    if ((j & 31) == 0) wmax[j / 32] = m;
    __syncthreads();
    if (j < LR)
    {
        const int chunk = j / 64;
        const float cm = rtc_fmaxf(wmax[chunk * 2], wmax[chunk * 2 + 1]);
        const float scale = cm > 0.0f ? cm : 1.0f;
        i8 hi, lo;
        rtc_det_quant_split(tv, rtc_det_fdiv_rn(RTC_DET_QMAX, scale), hi, lo);
        thi[(u64) r * (u64) LR + (u64) j] = hi;
        tlo[(u64) r * (u64) LR + (u64) j] = lo;
        if ((j & 63) == 0) ts[(u64) r * (u64) (LR / 64) + (u64) chunk] = rtc_det_fdiv_rn(scale, RTC_DET_QMAX);
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 2: gr_gate_i8_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 2

#if RTC_ROCM
extern "C" __global__ __launch_bounds__(GATE_THREADS)
#else
extern "C" __global__ __launch_bounds__(GATE_THREADS, 2)
#endif
void gr_gate_i8_rtc
(
    const float* __restrict__ s,        // (R, HC * D)
    const float* __restrict__ rmr,      // (R, HC)
    const rtc_half* __restrict__ w,     // (HC * D)
    const i8* __restrict__ thi,         // (R, LR)
    const i8* __restrict__ tlo,         // (R, LR)
    const float* __restrict__ ts,       // (R, LR / 64)
    const i8* __restrict__ uhi,         // (HC * D, LR) up hi
    const i8* __restrict__ ulo,         // (HC * D, LR) up lo
    const float* __restrict__ usb,      // (HC * D) up row scales
    rtc_half* __restrict__ mixed,       // (R, D)
    const int R,
    const int D,
    const int LR
)
{
    extern __shared__ __align__(128) u8 dsm[];
    __shared__ float ts_s[2][GATE_BM];
    const int HD = HC * D;
    const int t = (int) threadIdx.x, warp = t / 32, lane = t % 32;
    const int wm = warp / 4, h_w = warp % 4;
    const int g = lane / 4, tg = lane % 4;
    const int num_m = (R + GATE_BM - 1) / GATE_BM;
    const int num_d = D / GATE_TD;
#if defined(__GFX11__) || defined(__GFX12__)
    constexpr int GROUP_M = 1;
#else
    constexpr int GROUP_M = 16;
#endif
    const int pid = (int) blockIdx.x;
    const int num_pid_in_group = GROUP_M * num_d;
    const int group_id = pid / num_pid_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = RTC_MIN(num_m - first_m, GROUP_M);
    const int rem = pid % num_pid_in_group;
    const int pm = first_m + (rem % group_size_m);
    const int pd = rem / group_size_m;
    const int r0 = pm * GATE_BM, d0 = pd * GATE_TD;
    const int n_stages = LR / GATE_KCH;
    const float inv_h = 1.0f / (float) HC;

    auto st_ahi = [&](int st) { return dsm + st * GATE_STAGE_BYTES; };
    auto st_alo = [&](int st) { return dsm + st * GATE_STAGE_BYTES + GATE_BM * GATE_KCH; };
    auto st_bhi = [&](int st) { return dsm + st * GATE_STAGE_BYTES + GATE_A_BYTES; };
    auto st_blo = [&](int st) { return dsm + st * GATE_STAGE_BYTES + GATE_A_BYTES + HC * GATE_TD * GATE_KCH; };

    auto issue = [&](int k0, int st)
    {
#if RTC_ROCM
        {
            const int row = t / 4, cc = t % 4, gr = r0 + row;
            const int bytes = (gr < R) ? 16 : 0;
            const u64 off = bytes ? (u64) gr * (u64) LR + (u64) (k0 + cc * 16) : 0ull;
            rtc_det_cp_async16(rtc_det_smem_u32(st_ahi(st) + rtc_det_swz4(row, cc)), thi + off, bytes);
            rtc_det_cp_async16(rtc_det_smem_u32(st_alo(st) + rtc_det_swz4(row, cc)), tlo + off, bytes);
        }
        RTC_UNROLL
        for (int q = 0; q < 2; ++q)
        {
            const int i = t + q * GATE_THREADS, row = i / 4, cc = i % 4;
            const int h = row / GATE_TD, dd = row % GATE_TD;
            const u64 off = (u64) (h * D + d0 + dd) * (u64) LR + (u64) (k0 + cc * 16);
            rtc_det_cp_async16(rtc_det_smem_u32(st_bhi(st) + rtc_det_swz4(row, cc)), uhi + off, 16);
            rtc_det_cp_async16(rtc_det_smem_u32(st_blo(st) + rtc_det_swz4(row, cc)), ulo + off, 16);
        }
#else
        const int i_ld = t & 255, row_ld = i_ld / 4, cc_ld = i_ld % 4;
        const int swz_ld = rtc_det_swz4(row_ld, cc_ld);
        const int gr_ld = r0 + row_ld;
        const int a_bytes = (gr_ld < R) ? 16 : 0;
        const u64 a_base = a_bytes ? (u64) gr_ld * (u64) LR + (u64) (cc_ld * 16) : 0ull;
        const u64 b_base = (u64) ((row_ld / GATE_TD) * D + d0 + (row_ld % GATE_TD)) * (u64) LR + (u64) (cc_ld * 16);
        const i8* a_src = (t < 256 ? thi : tlo) + a_base;
        const i8* b_src = (t < 256 ? uhi : ulo) + b_base;
        const int a_off_st = (t < 256 ? 0 : GATE_BM * GATE_KCH) + swz_ld;
        const int b_off_st = GATE_A_BYTES + (t < 256 ? 0 : HC * GATE_TD * GATE_KCH) + swz_ld;
        const int base_st = st * GATE_STAGE_BYTES;
        rtc_det_cp_async16(rtc_det_smem_u32(dsm + base_st + a_off_st), a_src + (a_bytes ? k0 : 0), a_bytes);
        rtc_det_cp_async16(rtc_det_smem_u32(dsm + base_st + b_off_st), b_src + k0, 16);
#endif
        if (t < GATE_BM)
        {
            const int r = r0 + t;
            ts_s[st][t] = r < R ? ts[(u64) r * (u64) (LR / GATE_KCH) + (u64) (k0 / GATE_KCH)] : 0.0f;
        }
    };

#if RTC_ROCM
    RtcDetWmmaTile<2, 2> wt;
    wt.clear();
#else
    float facc[2][4];
    RTC_UNROLL
    for (int j = 0; j < 2; ++j)
        RTC_UNROLL
        for (int q = 0; q < 4; ++q) facc[j][q] = 0.0f;
#endif

    issue(0, 0); rtc_det_cp_async_commit();
    for (int stg = 0; stg < n_stages; ++stg)
    {
        rtc_det_cp_async_wait<0>();
        __syncthreads();
        if (stg + 1 < n_stages) issue((stg + 1) * GATE_KCH, (stg + 1) & 1);
        rtc_det_cp_async_commit();
        const int st = stg & 1;
        const u32 a_hi = rtc_det_smem_u32(st_ahi(st)), a_lo = rtc_det_smem_u32(st_alo(st));
        const u32 b_hi = rtc_det_smem_u32(st_bhi(st)), b_lo = rtc_det_smem_u32(st_blo(st));
#if RTC_ROCM
        wt.template chunk<64, GATE_KCH>(a_hi, a_lo, wm * 32, b_hi, b_lo, h_w * GATE_TD, ts_s[st], lane);
#else
        i32 acc_hh[2][4], acc_x[2][4];
        RTC_UNROLL
        for (int j = 0; j < 2; ++j)
            RTC_UNROLL
            for (int q = 0; q < 4; ++q) { acc_hh[j][q] = 0; acc_x[j][q] = 0; }
        RTC_UNROLL
        for (int ks = 0; ks < GATE_KCH; ks += 32)
        {
            u32 ah[4], al[4], bh[2][2], bl[2][2], r4[4];
            rtc_det_load_a<64>(ah, a_hi, wm * 16, ks / 16, lane);
            rtc_det_load_a<64>(al, a_lo, wm * 16, ks / 16, lane);
            rtc_det_load_b2<64>(r4, b_hi, h_w * GATE_TD, ks / 16, lane);
            bh[0][0] = r4[0]; bh[0][1] = r4[1]; bh[1][0] = r4[2]; bh[1][1] = r4[3];
            rtc_det_load_b2<64>(r4, b_lo, h_w * GATE_TD, ks / 16, lane);
            bl[0][0] = r4[0]; bl[0][1] = r4[1]; bl[1][0] = r4[2]; bl[1][1] = r4[3];
            rtc_det_mma3(acc_hh[0], acc_x[0], ah, al, bh[0], bl[0]);
            rtc_det_mma3(acc_hh[1], acc_x[1], ah, al, bh[1], bl[1]);
        }
        const float s0 = ts_s[st][wm * 16 + g], s1 = ts_s[st][wm * 16 + g + 8];
        RTC_UNROLL
        for (int j = 0; j < 2; ++j)
            RTC_UNROLL
            for (int q = 0; q < 4; ++q)
                facc[j][q] = rtc_det_flush(acc_hh[j][q], acc_x[j][q], q >= 2 ? s1 : s0, facc[j][q]);
#endif
    }
    rtc_det_cp_async_wait<0>();
    __syncthreads();

    float (*Gs)[GATE_BM][GATE_TD + 4] = (float (*)[GATE_BM][GATE_TD + 4]) dsm;
    static_assert(HC * GATE_BM * (GATE_TD + 4) * 4 <= GATE_SMEM, "gate staging must fit the ring");
#if RTC_ROCM
    RTC_UNROLL
    for (int i = 0; i < 2; ++i)
        RTC_UNROLL
        for (int j = 0; j < 2; ++j)
            RTC_UNROLL
            for (int v = 0; v < 8; ++v)
            {
                const int row = wm * 32 + i * 16 + rtc_det_wmma_row(v, lane);
                const int col = j * 16 + (lane & 15);
                Gs[h_w][row][col] = rtc_det_fmul_rn(wt.acc[i][j][v], usb[h_w * D + d0 + col]);
            }
#else
    RTC_UNROLL
    for (int j = 0; j < 2; ++j)
        RTC_UNROLL
        for (int q = 0; q < 4; ++q)
        {
            const int row = wm * 16 + g + (q >= 2 ? 8 : 0);
            const int col = j * 8 + tg * 2 + (q & 1);
            Gs[h_w][row][col] = rtc_det_fmul_rn(facc[j][q], usb[h_w * D + d0 + col]);
        }
#endif
    __syncthreads();

#if RTC_ROCM
    {
        const int row = t / 4, c = (t % 4) * 8;
        const int gr = r0 + row;
        if (gr < R)
        {
            float o[8];
            RTC_UNROLL
            for (int q = 0; q < 8; ++q) o[q] = 0.0f;
            RTC_UNROLL
            for (int h = 0; h < HC; ++h)
            {
                const float sc = rmr[gr * HC + h];
                const float4* sp = (const float4*) (s + (u64) gr * (u64) HD + h * D + d0 + c);
                const rtc_half2* wp = (const rtc_half2*) (w + h * D + d0 + c);
                float4 v0 = sp[0], v1 = sp[1];
                float2 w0 = rtc_h2_to_f2(wp[0]), w1 = rtc_h2_to_f2(wp[1]), w2 = rtc_h2_to_f2(wp[2]), w3 = rtc_h2_to_f2(wp[3]);
                const float sv[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
                const float wv[8] = { w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y };
                RTC_UNROLL
                for (int q = 0; q < 8; ++q)
                {
                    const float nv = rtc_h_to_f(rtc_det_f_to_h(rtc_det_fmul_rn(rtc_det_fmul_rn(sv[q], sc), wv[q])));
                    o[q] = rtc_det_fmaf_rn(rtc_det_fmul_rn(rtc_sigmoid_det(Gs[h][row][c + q]), inv_h), nv, o[q]);
                }
            }
            rtc_half2* outp = (rtc_half2*) (mixed + (u64) gr * (u64) D + d0 + c);
            outp[0] = rtc_det_f2_to_h2(o[0], o[1]); outp[1] = rtc_det_f2_to_h2(o[2], o[3]);
            outp[2] = rtc_det_f2_to_h2(o[4], o[5]); outp[3] = rtc_det_f2_to_h2(o[6], o[7]);
        }
    }
#else
    {
        const int row = t / 8, c = (t % 8) * 2;
        const int gr = r0 + row;
        if (gr < R)
        {
            float o0 = 0.0f, o1 = 0.0f;
            RTC_UNROLL
            for (int h = 0; h < HC; ++h)
            {
                const float sc = rmr[gr * HC + h];
                const float2 sv = *(const float2*) (s + (u64) gr * (u64) HD + h * D + d0 + c);
                const float2 wv = rtc_h2_to_f2(*(const rtc_half2*) (w + h * D + d0 + c));
                const float nv0 = rtc_h_to_f(rtc_det_f_to_h(rtc_det_fmul_rn(rtc_det_fmul_rn(sv.x, sc), wv.x)));
                const float nv1 = rtc_h_to_f(rtc_det_f_to_h(rtc_det_fmul_rn(rtc_det_fmul_rn(sv.y, sc), wv.y)));
                o0 = rtc_det_fmaf_rn(rtc_det_fmul_rn(rtc_sigmoid_det(Gs[h][row][c]),     inv_h), nv0, o0);
                o1 = rtc_det_fmaf_rn(rtc_det_fmul_rn(rtc_sigmoid_det(Gs[h][row][c + 1]), inv_h), nv1, o1);
            }
            *(rtc_half2*) (mixed + (u64) gr * (u64) D + d0 + c) = rtc_det_f2_to_h2(o0, o1);
        }
    }
#endif
}

#endif
