#include <cuda_fp16.h>
#include "hc_mix.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "det_gemm.cuh"

/*

Tiled, deterministic GatedResidual mix for prefill-sized row counts (hyperconnections.py
GatedResidual._mix, R > FUSED_MAX_R). Same math as gr_mix:

  rmr[r, h]     = 1 / sqrt(mean_d s[r, h, d]^2 + eps)
  normed[r, hd] = s[r, hd] * rmr[r, h] * w[hd]
  dm[r, j]      = sum_hd normed[r, hd] * proj[j, hd]      j < LR: low-rank latent, j >= LR: post
  t[r, i]       = silu(dm[r, i] / H)                       i < LR
  post[r, h']   = 2 sigmoid(dm[r, LR + h'] / H)
  g[r, hd]      = sum_i t[r, i] * up[hd, i]
  mixed[r, d]   = half( sum_h sigmoid(g[r, hd]) * normed[r, hd] / H )

The two GEMMs run the int8 Ozaki-style scheme of det_gemm.cuh, so the result is bit-identical
on every GPU architecture (fp16 tensor cores are not: their inner accumulation differs between
Blackwell and earlier parts, and cuBLAS additionally picks device-dependent kernels), which is
what lets tensor-parallel ranks replicate decisions such as MoE routing. Everything else is
fixed-order fp32 with explicit non-contracting intrinsics and FMA-only transcendentals.

Three launches:
  1. gr_dots_i8    dm_part[slice] = normed_q @ proj_q^T over one K slice of one stream, plus the
                   slice's sum of squares. A block owns 64 rows x 128 proj columns (16 warps of
                   32 x 16); the fp32 stream chunk is loaded straight into registers, scaled by
                   the norm weight, quantized per (row, 128-wide chunk) and staged as int8 hi/lo
                   while the proj slices arrive by cp.async (2-stage ring). Column blocks of the
                   same rows are adjacent in the grid so the stream read stays one HBM pass.
  2. gr_latent_i8  per row: rmr from the slice sums, dm = sum over slices of rmr[h] * dm_part
                   (fixed order), t = silu(dm / H) quantized per 64-wide chunk for stage 3, post
  3. gr_gate_i8    g = t_q @ up_q^T for a (64 rows x [H x 32 d]) tile, K = LR; the epilogue
                   reduces the H streams in fixed order against the normed operand -> mixed
Requirements: H == 4, D % 128 == 0, LR % 64 == 0, proj padded to Mpad = roundup(M, 64) <= 512
rows (M = LR (+ H)); proj and up arrive pre-quantized per row ((2, N, K) int8 + (N) fp32 scales,
det_quant_weight). Workspaces are sized by the caller from gr_mix_tiled_slices().

*/

#define HC 4
#if defined(USE_ROCM)
    // ROCm uses 1-stage 48 KB LDS with 64-row blocks (DetWmmaTile<2, 1>, 2x B reuse)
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
#if defined(USE_ROCM)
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

// ---------------------------------------------------------------------------------------------
// 1. dots: one block owns ALL NB N-tiles (Mpad <= 512) for (32 rows, one K slice), so the fp32
//    stream is read, optionally updated in-place by a folded hc_apply (FOLD_APPLY), weighted,
//    and quantized ONCE per element instead of NB times.

template <int NB, bool FOLD_APPLY, typename Y_T>
__global__ __launch_bounds__(DOTS_THREADS)
void gr_dots_i8
(
    float* __restrict__ s,              // (R, HC * D), updated in-place when FOLD_APPLY
    const half* __restrict__ w,         // (HC * D)
    const signed char* __restrict__ phi,// (Mpad, HC * D) proj hi
    const signed char* __restrict__ plo,// (Mpad, HC * D) proj lo
    const float* __restrict__ psb,      // (Mpad) proj row scales
    const Y_T* __restrict__ y_prev,     // (R, D) or null (FOLD_APPLY)
    const float* __restrict__ post_prev,// (R, HC) or null (FOLD_APPLY)
    float* __restrict__ dm_part,        // (S, Rpad, Mpad)
    float* __restrict__ ss_part,        // (S, Rpad)
    const int R, const int D, const int Mpad, const int kslice, const int Rpad
)
{
    extern __shared__ __align__(128) unsigned char dsm[];
    __shared__ float sa_s[DOTS_STAGES][DOTS_BM];
    const int HD = HC * D;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int wm = warp / 8, wn = warp % 8;
    const int g = lane / 4, tg = lane % 4;
    const int r0 = blockIdx.x * DOTS_BM;
    const int slice = blockIdx.y;
    // First of this block's NB N-tiles: grid z is 1 when one block owns all N-tiles (as the folded apply
    // requires), else one block per group of NB tiles
    const int nt0 = blockIdx.z * NB;
    const int k_beg = slice * kslice;
    const int h_slice = k_beg / D;
    const int n_stages = kslice / DOTS_KCH;

    // A ring occupies [0, DOTS_STAGES * DOTS_A_BYTES); B ring follows immediately
    constexpr int B_RING_OFF = DOTS_STAGES * DOTS_A_BYTES;
    auto st_ahi = [&](int st) { return dsm + st * DOTS_A_BYTES; };
    auto st_alo = [&](int st) { return dsm + st * DOTS_A_BYTES + DOTS_BM * DOTS_KCH; };
    auto st_bhi = [&](int st) { return dsm + B_RING_OFF + st * DOTS_B_BYTES; };
    auto st_blo = [&](int st) { return dsm + B_RING_OFF + st * DOTS_B_BYTES + DOTS_BN * DOTS_KCH; };

#if defined(USE_ROCM)
    // A: 64 rows x 128 k -> 16 consecutive floats per thread (8 threads per row).
    // Accumulate ss_lo (first 8) and ss_hi (second 8) separately so the final tree reduction
    // matches CUDA's 16-thread-per-row XOR tree bit-for-bit.
    const int a_row = t / 8, a_t8 = t % 8;
    const int a_c16 = a_t8 * 16;
    const int a_gr = r0 + a_row;
    const int a_swz = det_swz8(a_row, a_t8);
    float ph_val = 0.0f;
    if constexpr (FOLD_APPLY)
    {
        if (a_gr < R) ph_val = __ldg(post_prev + (size_t) a_gr * HC + h_slice);
    }
    float ss_lo = 0.0f, ss_hi = 0.0f;
    float av[16];
    // RDNA3/4 (gfx11/gfx12): with FOLD_APPLY, fetch_a only issues the loads (stream and y_prev chunk into registers),
    // and the update s += post_prev * y_prev and its store happen in stage_a, where av is consumed anyway.
    // Applied right after the loads, every wave waits out the full load latency at the prefetch point, which
    // nothing hides at the one block per WGP these register counts allow. Same operations in the same order
#if defined(__GFX11__) || defined(__GFX12__)
    constexpr bool FOLD_LATE = FOLD_APPLY;
#else
    constexpr bool FOLD_LATE = false;
#endif
    [[maybe_unused]] float yv_late[FOLD_LATE ? 16 : 1];
    auto fetch_a = [&](int k0)
    {
        const int k = k0 + a_c16;
        #pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (a_gr < R)
            {
                float4* sp = (float4*) (s + (size_t) a_gr * HD + k + q * 4);
                v = *sp;
                if constexpr (FOLD_APPLY)
                {
                    const int d_off = k + q * 4 - h_slice * D;
                    float4 yv;
                    if constexpr (std::is_same_v<Y_T, half>)
                    {
                        const half2* yp = (const half2*) (y_prev + (size_t) a_gr * D + d_off);
                        float2 y01 = __half22float2(yp[0]), y23 = __half22float2(yp[1]);
                        yv = make_float4(y01.x, y01.y, y23.x, y23.y);
                    }
                    else
                        yv = *(const float4*) (y_prev + (size_t) a_gr * D + d_off);
                    if constexpr (FOLD_LATE)
                    {
                        yv_late[q * 4] = yv.x; yv_late[q * 4 + 1] = yv.y; yv_late[q * 4 + 2] = yv.z; yv_late[q * 4 + 3] = yv.w;
                    }
                    else
                    {
                        v.x = __fmaf_rn(ph_val, yv.x, v.x); v.y = __fmaf_rn(ph_val, yv.y, v.y);
                        v.z = __fmaf_rn(ph_val, yv.z, v.z); v.w = __fmaf_rn(ph_val, yv.w, v.w);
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
                #pragma unroll
                for (int q = 0; q < 16; ++q) av[q] = __fmaf_rn(ph_val, yv_late[q], av[q]);
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    *(float4*) (s + (size_t) a_gr * HD + k + q * 4) =
                        make_float4(av[q * 4], av[q * 4 + 1], av[q * 4 + 2], av[q * 4 + 3]);
            }
        }
        float v[16];
        #pragma unroll
        for (int q = 0; q < 8; ++q) ss_lo = __fmaf_rn(av[q], av[q], ss_lo);
        #pragma unroll
        for (int q = 8; q < 16; ++q) ss_hi = __fmaf_rn(av[q], av[q], ss_hi);
        #pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            const half2* wq = (const half2*) (w + k + q * 4);
            float2 w0 = __half22float2(wq[0]), w1 = __half22float2(wq[1]);
            v[q * 4] = __fmul_rn(av[q * 4], w0.x); v[q * 4 + 1] = __fmul_rn(av[q * 4 + 1], w0.y);
            v[q * 4 + 2] = __fmul_rn(av[q * 4 + 2], w1.x); v[q * 4 + 3] = __fmul_rn(av[q * 4 + 3], w1.y);
        }
        float m = 0.0f;
        #pragma unroll
        for (int q = 0; q < 16; ++q) m = fmaxf(m, fabsf(v[q]));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        const float scale = m > 0.0f ? m : 1.0f;
        int4 hi4, lo4;
        det_quant16(v, __fdiv_rn(DET_QMAX, scale), hi4, lo4);
        *(int4*) (st_ahi(st) + a_swz) = hi4;
        *(int4*) (st_alo(st) + a_swz) = lo4;
        if (a_t8 == 0) sa_s[st][a_row] = __fdiv_rn(scale, DET_QMAX);
    };
#else
    // A: 32 rows x 128 k = 4096 floats -> 8 consecutive floats per thread (16 threads per row)
    const int a_row = t / 16, a_t16 = t % 16;
    const int a_c8 = a_t16 * 8, a_cc = a_t16 / 2, a_sub = a_t16 % 2;
    const int a_gr = r0 + a_row;
    const int a_swz = det_swz8(a_row, a_cc) + a_sub * 8;
    float ph_val = 0.0f;
    if constexpr (FOLD_APPLY)
    {
        if (a_gr < R) ph_val = __ldg(post_prev + (size_t) a_gr * HC + h_slice);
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
            float4* sp = (float4*) (s + (size_t) a_gr * HD + k);
            v0 = sp[0];
            v1 = sp[1];
            if constexpr (FOLD_APPLY)
            {
                const int d_off = k - h_slice * D;
                float4 y0, y1;
                if constexpr (std::is_same_v<Y_T, half>)
                {
                    int4 yk = *(const int4*) (y_prev + (size_t) a_gr * D + d_off);
                    const half2* yp = (const half2*) &yk;
                    float2 ya = __half22float2(yp[0]), yb = __half22float2(yp[1]);
                    float2 yc = __half22float2(yp[2]), yd = __half22float2(yp[3]);
                    y0 = make_float4(ya.x, ya.y, yb.x, yb.y);
                    y1 = make_float4(yc.x, yc.y, yd.x, yd.y);
                }
                else
                {
                    const float4* yp = (const float4*) (y_prev + (size_t) a_gr * D + d_off);
                    y0 = yp[0];
                    y1 = yp[1];
                }
                v0.x = __fmaf_rn(ph_val, y0.x, v0.x); v0.y = __fmaf_rn(ph_val, y0.y, v0.y);
                v0.z = __fmaf_rn(ph_val, y0.z, v0.z); v0.w = __fmaf_rn(ph_val, y0.w, v0.w);
                v1.x = __fmaf_rn(ph_val, y1.x, v1.x); v1.y = __fmaf_rn(ph_val, y1.y, v1.y);
                v1.z = __fmaf_rn(ph_val, y1.z, v1.z); v1.w = __fmaf_rn(ph_val, y1.w, v1.w);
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
        const half2* wq = (const half2*) &wk;
        const float2 w0 = __half22float2(wq[0]), w1 = __half22float2(wq[1]);
        const float2 w2 = __half22float2(wq[2]), w3 = __half22float2(wq[3]);
        #pragma unroll
        for (int q = 0; q < 8; ++q) ss = __fmaf_rn(av[q], av[q], ss);
        float v[8] = {
            __fmul_rn(av[0], w0.x), __fmul_rn(av[1], w0.y),
            __fmul_rn(av[2], w1.x), __fmul_rn(av[3], w1.y),
            __fmul_rn(av[4], w2.x), __fmul_rn(av[5], w2.y),
            __fmul_rn(av[6], w3.x), __fmul_rn(av[7], w3.y)
        };
        float m = 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) m = fmaxf(m, fabsf(v[q]));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
        const float scale = m > 0.0f ? m : 1.0f;
        const float inv = __fdiv_rn(DET_QMAX, scale);
        unsigned ph[2], pl[2];
        #pragma unroll
        for (int ww = 0; ww < 2; ++ww)
        {
            unsigned h = 0, l = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b)
            {
                signed char hi, lo;
                det_quant_split(v[ww * 4 + b], inv, hi, lo);
                h |= ((unsigned) (unsigned char) hi) << (8 * b);
                l |= ((unsigned) (unsigned char) lo) << (8 * b);
            }
            ph[ww] = h; pl[ww] = l;
        }
        *(uint2*) (st_ahi(st) + a_swz) = make_uint2(ph[0], ph[1]);
        *(uint2*) (st_alo(st) + a_swz) = make_uint2(pl[0], pl[1]);
        if (a_t16 == 0) sa_s[st][a_row] = __fdiv_rn(scale, DET_QMAX);
    };
#endif
    // B: 128 proj rows x 128 k int8 per N-tile = 1024 pieces -> two pairs per thread
    auto issue_b = [&](int k0, int ib, int st)
    {
        #pragma unroll
        for (int q = 0; q < 2; ++q)
        {
            const int i = t + q * DOTS_THREADS, row = i / 8, cc = i % 8;
            const int gn = (nt0 + ib) * DOTS_BN + row;
            const int bytes = (gn < Mpad) ? 16 : 0;
            const size_t off = bytes ? (size_t) gn * HD + k0 + cc * 16 : 0;
            det_cp_async16(det_smem_u32(st_bhi(st) + det_swz8(row, cc)), phi + off, bytes);
            det_cp_async16(det_smem_u32(st_blo(st) + det_swz8(row, cc)), plo + off, bytes);
        }
    };

#if defined(USE_ROCM)
    DetWmmaTile<2, 1> wt[NB];
    #pragma unroll
    for (int ib = 0; ib < NB; ++ib) wt[ib].clear();
#else
    float facc[NB][2][4];
    #pragma unroll
    for (int ib = 0; ib < NB; ++ib)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) facc[ib][j][q] = 0.0f;
#endif

    issue_b(k_beg, 0, 0); det_cp_async_commit();
    fetch_a(k_beg); stage_a(k_beg, 0);
    for (int stg = 0; stg < n_stages; ++stg)
    {
        const int k0 = k_beg + stg * DOTS_KCH;
        const bool more_k = stg + 1 < n_stages;
        const int a_st = DOTS_STAGES > 1 ? (stg & 1) : 0;
        const unsigned a_hi = det_smem_u32(st_ahi(a_st)), a_lo = det_smem_u32(st_alo(a_st));

        #pragma unroll
        for (int ib = 0; ib < NB; ++ib)
        {
            const int b_step = stg * NB + ib;
            const int b_st = DOTS_STAGES > 1 ? (b_step & 1) : 0;
            det_cp_async_wait<0>();
            __syncthreads();
            if constexpr (DOTS_STAGES > 1)
            {
                if (ib + 1 < NB)
                {
                    issue_b(k0, ib + 1, b_st ^ 1);
                    det_cp_async_commit();
                }
                else if (more_k)
                {
                    issue_b(k0 + DOTS_KCH, 0, b_st ^ 1);
                    det_cp_async_commit();
                }
            }
            if (ib == 0 && more_k) fetch_a(k0 + DOTS_KCH);

            const unsigned b_hi = det_smem_u32(st_bhi(b_st)), b_lo = det_smem_u32(st_blo(b_st));
#if defined(USE_ROCM)
            wt[ib].template chunk<128, DOTS_KCH>(a_hi, a_lo, wm * 32, b_hi, b_lo, wn * 16, sa_s[a_st], lane);
#else
            int acc_hh[2][4], acc_x[2][4];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q) { acc_hh[j][q] = 0; acc_x[j][q] = 0; }
            #pragma unroll
            for (int ks = 0; ks < DOTS_KCH; ks += 32)
            {
                unsigned ah[4], al[4], bh[2][2], bl[2][2], r4[4];
                det_load_a<128>(ah, a_hi, wm * 16, ks / 16, lane);
                det_load_a<128>(al, a_lo, wm * 16, ks / 16, lane);
                det_load_b2<128>(r4, b_hi, wn * 16, ks / 16, lane);
                bh[0][0] = r4[0]; bh[0][1] = r4[1]; bh[1][0] = r4[2]; bh[1][1] = r4[3];
                det_load_b2<128>(r4, b_lo, wn * 16, ks / 16, lane);
                bl[0][0] = r4[0]; bl[0][1] = r4[1]; bl[1][0] = r4[2]; bl[1][1] = r4[3];
                det_mma3(acc_hh[0], acc_x[0], ah, al, bh[0], bl[0]);
                det_mma3(acc_hh[1], acc_x[1], ah, al, bh[1], bl[1]);
            }
            const float s0 = sa_s[a_st][wm * 16 + g], s1 = sa_s[a_st][wm * 16 + g + 8];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    facc[ib][j][q] = det_flush(acc_hh[j][q], acc_x[j][q], q >= 2 ? s1 : s0, facc[ib][j][q]);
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
    det_cp_async_wait<0>();
    __syncthreads();
    // Epilogue: apply proj row scales; stage one N-tile at a time through smem (aliases the ring)
    float (*cs_)[DOTS_BN + 4] = (float (*)[DOTS_BN + 4]) dsm;
    static_assert(DOTS_BM * (DOTS_BN + 4) * 4 <= DOTS_SMEM, "dots staging must fit the ring");
    float* out = dm_part + (size_t) slice * Rpad * Mpad;
    #pragma unroll
    for (int ib = 0; ib < NB; ++ib)
    {
        const int n0 = (nt0 + ib) * DOTS_BN;
#if defined(USE_ROCM)
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int v = 0; v < 8; ++v)
                cs_[wm * 32 + i * 16 + det_wmma_row(v, lane)][wn * 16 + (lane & 15)] = wt[ib].acc[i][0][v];
#else
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                cs_[wm * 16 + g + (q >= 2 ? 8 : 0)][wn * 16 + j * 8 + tg * 2 + (q & 1)] = facc[ib][j][q];
#endif
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < (DOTS_BM * DOTS_BN) / DOTS_THREADS; ++q)
        {
            const int idx = t + q * DOTS_THREADS;
            const int i = idx / DOTS_BN, j = idx % DOTS_BN;
            if (n0 + j < Mpad) out[(size_t) (r0 + i) * Mpad + n0 + j] = __fmul_rn(cs_[i][j], psb[n0 + j]);
        }
        if (ib + 1 < NB) __syncthreads();
    }
    // Row sum of squares over this slice: fixed 16-leaf XOR tree (bit-identical across CUDA and ROCm)
#if defined(USE_ROCM)
    float ss = __fadd_rn(ss_lo, ss_hi);
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 4));
    if (a_t8 == 0 && blockIdx.z == 0) ss_part[(size_t) slice * Rpad + r0 + a_row] = ss;
#else
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 4));
    ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 8));
    if (a_t16 == 0 && blockIdx.z == 0) ss_part[(size_t) slice * Rpad + r0 + a_row] = ss;
#endif
}

template <int NB, bool FOLD_APPLY, typename Y_T>
static void launch_gr_dots_i8
(
    int dev, dim3 grid, cudaStream_t stream,
    float* s_p, const half* w_p, const signed char* phi, const signed char* plo, const float* psb_p,
    const Y_T* y_p, const float* post_prev_p, float* dm_p, float* ss_p,
    int R, int D, int Mpad, int kslice, int Rpad
)
{
#if !defined(USE_ROCM)
    static bool attr[32] = {};
    if (!attr[dev])
    {
        cudaFuncSetAttribute(gr_dots_i8<NB, FOLD_APPLY, Y_T>, cudaFuncAttributeMaxDynamicSharedMemorySize, DOTS_SMEM);
        cudaFuncSetAttribute(gr_dots_i8<NB, FOLD_APPLY, Y_T>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr[dev] = true;
    }
#else
    (void) dev;
#endif
    gr_dots_i8<NB, FOLD_APPLY, Y_T><<<grid, DOTS_THREADS, DOTS_SMEM, stream>>>(
        s_p, w_p, phi, plo, psb_p, y_p, post_prev_p, dm_p, ss_p, R, D, Mpad, kslice, Rpad);
}

// ---------------------------------------------------------------------------------------------
// 2. latent: one block per row, Mpad threads

__global__ __launch_bounds__(DOTS_MAXN)
void gr_latent_i8
(
    const float* __restrict__ dm_part,  // (S, Rpad, Mpad)
    const float* __restrict__ ss_part,  // (S, Rpad)
    float* __restrict__ rmr,            // (R, HC)
    signed char* __restrict__ thi,      // (R, LR)
    signed char* __restrict__ tlo,      // (R, LR)
    float* __restrict__ ts,             // (R, LR / 64)
    float* __restrict__ post,           // (R, HC) or nullptr
    const int R, const int D, const int LR, const int M, const int Mpad, const int S, const int Rpad, const float eps
)
{
    __shared__ float rmr_s[HC];
    __shared__ float wmax[DOTS_MAXN / 32];
    const int r = blockIdx.x, j = threadIdx.x;
    const int q = S / HC;               // slices per stream
    if (j < HC)
    {
        float a = 0.0f;
        for (int sl = j * q; sl < (j + 1) * q; ++sl) a = __fadd_rn(a, ss_part[(size_t) sl * Rpad + r]);
        float v = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(a, (float) D), eps)));
        rmr_s[j] = v;
        rmr[r * HC + j] = v;
    }
    __syncthreads();
    float v = 0.0f;
    if (j < M)
    {
        for (int sl = 0; sl < S; ++sl) v = __fmaf_rn(rmr_s[sl / q], dm_part[((size_t) sl * Rpad + r) * Mpad + j], v);
        v = __fmul_rn(v, 1.0f / (float) HC);
    }
    if (j >= LR)
    {
        if (post && j < M) post[r * HC + (j - LR)] = __fmul_rn(2.0f, sigmoid_det(v));
    }
    const float tv = j < LR ? silu_det(v) : 0.0f;
    // 64-wide chunk max: two warps per chunk
    float m = fabsf(tv);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((j & 31) == 0) wmax[j / 32] = m;
    __syncthreads();
    if (j < LR)
    {
        const int chunk = j / 64;
        const float cm = fmaxf(wmax[chunk * 2], wmax[chunk * 2 + 1]);
        const float scale = cm > 0.0f ? cm : 1.0f;
        signed char hi, lo;
        det_quant_split(tv, __fdiv_rn(DET_QMAX, scale), hi, lo);
        thi[(size_t) r * LR + j] = hi;
        tlo[(size_t) r * LR + j] = lo;
        if ((j & 63) == 0) ts[(size_t) r * (LR / 64) + chunk] = __fdiv_rn(scale, DET_QMAX);
    }
}

// ---------------------------------------------------------------------------------------------
// 3. gate: block = 64 rows x [HC x 16 d], 16 warps (wm, h) with 16 x 16 warp tiles, K = LR

#if defined(USE_ROCM)
__global__ __launch_bounds__(GATE_THREADS)
#else
__global__ __launch_bounds__(GATE_THREADS, 2)
#endif
void gr_gate_i8
(
    const float* __restrict__ s,        // (R, HC * D)
    const float* __restrict__ rmr,      // (R, HC)
    const half* __restrict__ w,         // (HC * D)
    const signed char* __restrict__ thi,// (R, LR)
    const signed char* __restrict__ tlo,// (R, LR)
    const float* __restrict__ ts,       // (R, LR / 64)
    const signed char* __restrict__ uhi,// (HC * D, LR) up hi
    const signed char* __restrict__ ulo,// (HC * D, LR) up lo
    const float* __restrict__ usb,      // (HC * D) up row scales
    half* __restrict__ mixed,           // (R, D)
    const int R, const int D, const int LR
)
{
    extern __shared__ __align__(128) unsigned char dsm[];
    __shared__ float ts_s[2][GATE_BM];
    const int HD = HC * D;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int wm = warp / 4, h_w = warp % 4;
    const int g = lane / 4, tg = lane % 4;
    // L2-swizzled tile order: group row blocks per column sweep so up_i8 stays resident in L2
    const int num_m = (R + GATE_BM - 1) / GATE_BM;
    const int num_d = D / GATE_TD;
#if defined(__GFX11__) || defined(__GFX12__)
    // RDNA3/4: the grouped order costs ~23 % in gr_gate_i8 on gfx1201 and 10-39 % on whole gr_mix_tiled on gfx1100;
    // plain row-block-major order is fastest (gfx1201 group 1 / 2 / 4 / 8 / 16: 2.28 / 2.27 / 2.29 / 2.32 / 2.52 ms at 4096 rows)
    constexpr int GROUP_M = 1;
#else
    constexpr int GROUP_M = 16;
#endif
    const int pid = blockIdx.x;
    const int num_pid_in_group = GROUP_M * num_d;
    const int group_id = pid / num_pid_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = min(num_m - first_m, GROUP_M);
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

    // Issue A and B tiles into stage st
    auto issue = [&](int k0, int st)
    {
#if defined(USE_ROCM)
        // A: 64 rows x 4 pieces = 256 -> one pair per thread; B: 128 rows x 4 = 512 -> two pairs per thread
        {
            const int row = t / 4, cc = t % 4, gr = r0 + row;
            const int bytes = (gr < R) ? 16 : 0;
            const size_t off = bytes ? (size_t) gr * LR + k0 + cc * 16 : 0;
            det_cp_async16(det_smem_u32(st_ahi(st) + det_swz4(row, cc)), thi + off, bytes);
            det_cp_async16(det_smem_u32(st_alo(st) + det_swz4(row, cc)), tlo + off, bytes);
        }
        #pragma unroll
        for (int q = 0; q < 2; ++q)
        {
            const int i = t + q * GATE_THREADS, row = i / 4, cc = i % 4;
            const int h = row / GATE_TD, dd = row % GATE_TD;
            const size_t off = (size_t) (h * D + d0 + dd) * LR + k0 + cc * 16;
            det_cp_async16(det_smem_u32(st_bhi(st) + det_swz4(row, cc)), uhi + off, 16);
            det_cp_async16(det_smem_u32(st_blo(st) + det_swz4(row, cc)), ulo + off, 16);
        }
#else
        // A: 256 hi + 256 lo = 512 pieces -> one per thread; B: 256 hi + 256 lo = 512 -> one per thread
        const int i_ld = t & 255, row_ld = i_ld / 4, cc_ld = i_ld % 4;
        const int swz_ld = det_swz4(row_ld, cc_ld);
        const int gr_ld = r0 + row_ld;
        const int a_bytes = (gr_ld < R) ? 16 : 0;
        const size_t a_base = a_bytes ? (size_t) gr_ld * LR + cc_ld * 16 : 0;
        const size_t b_base = (size_t) ((row_ld / GATE_TD) * D + d0 + (row_ld % GATE_TD)) * LR + cc_ld * 16;
        const signed char* a_src = (t < 256 ? thi : tlo) + a_base;
        const signed char* b_src = (t < 256 ? uhi : ulo) + b_base;
        const int a_off_st = (t < 256 ? 0 : GATE_BM * GATE_KCH) + swz_ld;
        const int b_off_st = GATE_A_BYTES + (t < 256 ? 0 : HC * GATE_TD * GATE_KCH) + swz_ld;
        const int base_st = st * GATE_STAGE_BYTES;
        det_cp_async16(det_smem_u32(dsm + base_st + a_off_st), a_src + (a_bytes ? k0 : 0), a_bytes);
        det_cp_async16(det_smem_u32(dsm + base_st + b_off_st), b_src + k0, 16);
#endif
        if (t < GATE_BM)
        {
            const int r = r0 + t;
            ts_s[st][t] = r < R ? ts[(size_t) r * (LR / GATE_KCH) + k0 / GATE_KCH] : 0.0f;
        }
    };

#if defined(USE_ROCM)
    DetWmmaTile<2, 2> wt;
    wt.clear();
#else
    float facc[2][4];
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int q = 0; q < 4; ++q) facc[j][q] = 0.0f;
#endif

    issue(0, 0); det_cp_async_commit();
    for (int stg = 0; stg < n_stages; ++stg)
    {
        det_cp_async_wait<0>();
        __syncthreads();
        if (stg + 1 < n_stages) issue((stg + 1) * GATE_KCH, (stg + 1) & 1);
        det_cp_async_commit();
        const int st = stg & 1;
        const unsigned a_hi = det_smem_u32(st_ahi(st)), a_lo = det_smem_u32(st_alo(st));
        const unsigned b_hi = det_smem_u32(st_bhi(st)), b_lo = det_smem_u32(st_blo(st));
#if defined(USE_ROCM)
        wt.chunk<64, GATE_KCH>(a_hi, a_lo, wm * 32, b_hi, b_lo, h_w * GATE_TD, ts_s[st], lane);
#else
        int acc_hh[2][4], acc_x[2][4];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) { acc_hh[j][q] = 0; acc_x[j][q] = 0; }
        #pragma unroll
        for (int ks = 0; ks < GATE_KCH; ks += 32)
        {
            unsigned ah[4], al[4], bh[2][2], bl[2][2], r4[4];
            det_load_a<64>(ah, a_hi, wm * 16, ks / 16, lane);
            det_load_a<64>(al, a_lo, wm * 16, ks / 16, lane);
            det_load_b2<64>(r4, b_hi, h_w * GATE_TD, ks / 16, lane);
            bh[0][0] = r4[0]; bh[0][1] = r4[1]; bh[1][0] = r4[2]; bh[1][1] = r4[3];
            det_load_b2<64>(r4, b_lo, h_w * GATE_TD, ks / 16, lane);
            bl[0][0] = r4[0]; bl[0][1] = r4[1]; bl[1][0] = r4[2]; bl[1][1] = r4[3];
            det_mma3(acc_hh[0], acc_x[0], ah, al, bh[0], bl[0]);
            det_mma3(acc_hh[1], acc_x[1], ah, al, bh[1], bl[1]);
        }
        const float s0 = ts_s[st][wm * 16 + g], s1 = ts_s[st][wm * 16 + g + 8];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                facc[j][q] = det_flush(acc_hh[j][q], acc_x[j][q], q >= 2 ? s1 : s0, facc[j][q]);
#endif
    }
    det_cp_async_wait<0>();
    __syncthreads();
    // Gate tile (fp32, with the up row scales) to smem: Gs[h][64][GATE_TD + 4], aliases the ring
    float (*Gs)[GATE_BM][GATE_TD + 4] = (float (*)[GATE_BM][GATE_TD + 4]) dsm;
    static_assert(HC * GATE_BM * (GATE_TD + 4) * 4 <= GATE_SMEM, "gate staging must fit the ring");
#if defined(USE_ROCM)
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int v = 0; v < 8; ++v)
            {
                const int row = wm * 32 + i * 16 + det_wmma_row(v, lane);
                const int col = j * 16 + (lane & 15);
                Gs[h_w][row][col] = __fmul_rn(wt.acc[i][j][v], usb[h_w * D + d0 + col]);
            }
#else
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            const int row = wm * 16 + g + (q >= 2 ? 8 : 0);
            const int col = j * 8 + tg * 2 + (q & 1);
            Gs[h_w][row][col] = __fmul_rn(facc[j][q], usb[h_w * D + d0 + col]);
        }
#endif
    __syncthreads();
    // mixed[r, d] = sum_h sigmoid(g) * normed(r, h, d) / H
#if defined(USE_ROCM)
    {
        const int row = t / 4, c = (t % 4) * 8;
        const int gr = r0 + row;
        if (gr < R)
        {
            float o[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) o[q] = 0.0f;
            #pragma unroll
            for (int h = 0; h < HC; ++h)
            {
                const float sc = rmr[gr * HC + h];
                const float4* sp = (const float4*) (s + (size_t) gr * HD + h * D + d0 + c);
                const half2* wp = (const half2*) (w + h * D + d0 + c);
                float4 v0 = sp[0], v1 = sp[1];
                float2 w0 = __half22float2(wp[0]), w1 = __half22float2(wp[1]), w2 = __half22float2(wp[2]), w3 = __half22float2(wp[3]);
                const float sv[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
                const float wv[8] = { w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y };
                #pragma unroll
                for (int q = 0; q < 8; ++q)
                {
                    const float nv = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(sv[q], sc), wv[q])));
                    o[q] = __fmaf_rn(__fmul_rn(sigmoid_det(Gs[h][row][c + q]), inv_h), nv, o[q]);
                }
            }
            half2* outp = (half2*) (mixed + (size_t) gr * D + d0 + c);
            outp[0] = __floats2half2_rn(o[0], o[1]); outp[1] = __floats2half2_rn(o[2], o[3]);
            outp[2] = __floats2half2_rn(o[4], o[5]); outp[3] = __floats2half2_rn(o[6], o[7]);
        }
    }
#else
    {
        const int row = t / 8, c = (t % 8) * 2;
        const int gr = r0 + row;
        if (gr < R)
        {
            float o0 = 0.0f, o1 = 0.0f;
            #pragma unroll
            for (int h = 0; h < HC; ++h)
            {
                const float sc = rmr[gr * HC + h];
                const float2 sv = *(const float2*) (s + (size_t) gr * HD + h * D + d0 + c);
                const float2 wv = __half22float2(*(const half2*) (w + h * D + d0 + c));
                // the normed operand rounded to half, as the decode-path kernels see it
                const float nv0 = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(sv.x, sc), wv.x)));
                const float nv1 = __half2float(__float2half_rn(__fmul_rn(__fmul_rn(sv.y, sc), wv.y)));
                o0 = __fmaf_rn(__fmul_rn(sigmoid_det(Gs[h][row][c]),     inv_h), nv0, o0);
                o1 = __fmaf_rn(__fmul_rn(sigmoid_det(Gs[h][row][c + 1]), inv_h), nv1, o1);
            }
            *(half2*) (mixed + (size_t) gr * D + d0 + c) = __floats2half2_rn(o0, o1);
        }
    }
#endif
}

// Slices per stream for the dots GEMM: a function of the row count only (device-independent),
// from a fixed ladder of divisors of D that keep slices a multiple of 128, sized so the grid
// has enough blocks at small R
static int gr_dots_slices_per_stream(int R, int D, int Mpad)
{
    static const int ladder[] = { 1, 2, 4, 5, 8, 10, 16, 20 };
    // Fixed 32-row grid formula so slice count S is identical across CUDA and ROCm
    const int rb = (R + 31) / 32;
    int q = 1;
    for (int cand : ladder)
    {
        if (D % cand != 0 || (D / cand) % 128 != 0) continue;
        q = cand;
        if (rb * HC * q >= 256) break;
    }
    (void) Mpad;
    return q;
}

int gr_mix_tiled_slices(int R, int D, int Mpad)
{
    return HC * gr_dots_slices_per_stream(R, D, Mpad);
}

void gr_mix_tiled
(
    at::Tensor streams,                  // (R, H, D) float, updated in-place when y_prev/post_prev given
    const at::Tensor& w,                 // (H * D) half norm weight (incl +1)
    const at::Tensor& proj_i8,           // (2, Mpad, H * D) int8 hi / lo, rows >= M zero
    const at::Tensor& proj_sb,           // (Mpad) fp32
    const at::Tensor& up_i8,             // (2, H * D, LR) int8
    const at::Tensor& up_sb,             // (H * D) fp32
    double rms_eps,
    int M,                               // proj rows in use: LR (+ H with post)
    at::Tensor dm_part,                  // (S, Rpad, Mpad) float workspace
    at::Tensor ss_part,                  // (S, Rpad) float workspace
    at::Tensor rmr,                      // (R, H) float workspace
    at::Tensor t_i8,                     // (2, R, LR) int8 workspace
    at::Tensor t_s,                      // (R, LR / 64) float workspace
    c10::optional<at::Tensor> post,      // (R, H) float out, or none (final-mixer form)
    at::Tensor mixed,                    // (R, D) half out
    const c10::optional<at::Tensor>& y_prev,    // (R, D) half or float, or none (folded hc_apply)
    const c10::optional<at::Tensor>& post_prev  // (R, H) float, or none
)
{
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK_DTYPE(w, kHalf);
    TORCH_CHECK_DTYPE(proj_i8, kChar);
    TORCH_CHECK_DTYPE(up_i8, kChar);
    TORCH_CHECK_DTYPE(proj_sb, kFloat);
    TORCH_CHECK_DTYPE(up_sb, kFloat);
    TORCH_CHECK_DTYPE(dm_part, kFloat);
    TORCH_CHECK_DTYPE(ss_part, kFloat);
    TORCH_CHECK_DTYPE(rmr, kFloat);
    TORCH_CHECK_DTYPE(t_i8, kChar);
    TORCH_CHECK_DTYPE(t_s, kFloat);
    TORCH_CHECK_DTYPE(mixed, kHalf);
    TORCH_CHECK(streams.is_contiguous() && w.is_contiguous() && proj_i8.is_contiguous() && up_i8.is_contiguous() &&
                proj_sb.is_contiguous() && up_sb.is_contiguous() && dm_part.is_contiguous() && ss_part.is_contiguous() &&
                rmr.is_contiguous() && t_i8.is_contiguous() && t_s.is_contiguous() && mixed.is_contiguous(),
                "gr_mix_tiled: contiguous tensors required");
    const int R = streams.size(0);
    const int H = streams.size(1);
    const int D = streams.size(2);
    const int HD = H * D;
    const int Mpad = proj_i8.size(1);
    const int LR = up_i8.size(2);
    const int Rpad = (R + GATE_BM - 1) / GATE_BM * GATE_BM;
    const int q = gr_dots_slices_per_stream(R, D, Mpad), S = HC * q;
    TORCH_CHECK(H == HC, "gr_mix_tiled: H = 4 only");
    TORCH_CHECK(D % 128 == 0 && LR % GATE_KCH == 0, "gr_mix_tiled: D must be a multiple of 128 and LR of 64");
    TORCH_CHECK(D > 0, "gr_mix_tiled: norm over an empty stream dimension");
    TORCH_CHECK(LR > 0, "gr_mix_tiled: LR must be a positive multiple of 64");
    TORCH_CHECK(proj_i8.size(0) == 2 && proj_i8.size(2) == HD && up_i8.size(0) == 2 && up_i8.size(1) == HD && w.numel() == HD, "gr_mix_tiled: dims");
    TORCH_CHECK(proj_sb.numel() == Mpad && up_sb.numel() == HD, "gr_mix_tiled: scales");
    TORCH_CHECK(M == LR + (post ? H : 0) && M <= Mpad, "gr_mix_tiled: proj rows must be LR (+ H with post)");
    TORCH_CHECK(Mpad % 64 == 0 && Mpad <= DOTS_MAXN, "gr_mix_tiled: proj rows must be padded to a multiple of 64, at most 512");
    TORCH_CHECK(dm_part.size(0) >= S && dm_part.size(1) >= Rpad && dm_part.size(2) == Mpad, "gr_mix_tiled: dm_part workspace");
    TORCH_CHECK(ss_part.size(0) >= S && ss_part.size(1) >= Rpad, "gr_mix_tiled: ss_part workspace");
    TORCH_CHECK(rmr.size(0) == R && rmr.size(1) == H, "gr_mix_tiled: rmr workspace");
    TORCH_CHECK(t_i8.size(0) == 2 && t_i8.size(1) == R && t_i8.size(2) == LR && t_s.size(0) == R && t_s.size(1) == LR / 64, "gr_mix_tiled: latent workspace");
    TORCH_CHECK(mixed.size(0) == R && mixed.size(1) == D, "gr_mix_tiled: mixed shape");
    if (post) { TORCH_CHECK_DTYPE(post.value(), kFloat); TORCH_CHECK(post.value().is_contiguous() && post.value().size(0) == R && post.value().size(1) == H, "gr_mix_tiled: post shape"); }
    const bool fold = y_prev.has_value();
    TORCH_CHECK(fold == post_prev.has_value(), "gr_mix_tiled: y_prev and post_prev must both be given or both omitted");
    bool y_half = true;
    if (fold)
    {
        y_half = y_prev->dtype() == at::kHalf;
        if (!y_half) TORCH_CHECK_DTYPE(y_prev.value(), kFloat);
        TORCH_CHECK_DTYPE(post_prev.value(), kFloat);
        TORCH_CHECK(y_prev->is_contiguous() && post_prev->is_contiguous(), "gr_mix_tiled: contiguous y_prev/post_prev required");
        TORCH_CHECK(y_prev->numel() == (int64_t) R * D && post_prev->numel() == (int64_t) R * H, "gr_mix_tiled: y_prev/post_prev shape");
    }
    if (!R) return;

    int dev = 0;
    cudaGetDevice(&dev);
    static bool attr[32] = {};
    if (!attr[dev])
    {
        cudaFuncSetAttribute(gr_gate_i8, cudaFuncAttributeMaxDynamicSharedMemorySize, GATE_SMEM);
#if !defined(USE_ROCM)
        cudaFuncSetAttribute(gr_gate_i8, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
#endif
        attr[dev] = true;
    }

    float* s_p = (float*) streams.data_ptr();
    const half* w_p = (const half*) w.data_ptr();
    const signed char* phi = (const signed char*) proj_i8.data_ptr();
    const signed char* plo = phi + (size_t) Mpad * HD;
    const float* psb_p = (const float*) proj_sb.data_ptr();
    const signed char* uhi = (const signed char*) up_i8.data_ptr();
    const signed char* ulo = uhi + (size_t) HD * LR;
    float* dm_p = (float*) dm_part.data_ptr();
    float* ss_p = (float*) ss_part.data_ptr();
    float* rmr_p = (float*) rmr.data_ptr();
    signed char* thi = (signed char*) t_i8.data_ptr();
    signed char* tlo = thi + (size_t) R * LR;
    float* ts_p = (float*) t_s.data_ptr();
    float* post_p = post ? (float*) post.value().data_ptr() : nullptr;
    half* mixed_p = (half*) mixed.data_ptr();

    const int nb = (Mpad + DOTS_BN - 1) / DOTS_BN;
    dim3 grid_a((R + DOTS_BM - 1) / DOTS_BM, S);
    const int kslice = D / q;
    auto dispatch_dots = [&](auto nb_tag)
    {
        constexpr int NB = decltype(nb_tag)::value;
        if (!fold)
            launch_gr_dots_i8<NB, false, half>(dev, grid_a, stream, s_p, w_p, phi, plo, psb_p, nullptr, nullptr, dm_p, ss_p, R, D, Mpad, kslice, Rpad);
        else if (y_half)
            launch_gr_dots_i8<NB, true, half>(dev, grid_a, stream, s_p, w_p, phi, plo, psb_p, (const half*) y_prev->data_ptr(), (const float*) post_prev->data_ptr(), dm_p, ss_p, R, D, Mpad, kslice, Rpad);
        else
            launch_gr_dots_i8<NB, true, float>(dev, grid_a, stream, s_p, w_p, phi, plo, psb_p, (const float*) y_prev->data_ptr(), (const float*) post_prev->data_ptr(), dm_p, ss_p, R, D, Mpad, kslice, Rpad);
    };
#if defined(USE_ROCM)
    // RDNA4 without the folded apply: one block per N-tile (grid z), as before ee02bf8. One block owning all NB
    // tiles needs 211-246 VGPRs (NB 2-4) against 168, which halves the occupancy on gfx12 and costs more than the
    // reread stream tiles save
    // (HIP reports the gfx generation as the major version)
    if (!fold && nb > 1 && at::cuda::getDeviceProperties(dev)->major == 12)
    {
        dim3 grid_n(grid_a.x, grid_a.y, nb);
        launch_gr_dots_i8<1, false, half>(dev, grid_n, stream, s_p, w_p, phi, plo, psb_p, nullptr, nullptr, dm_p, ss_p, R, D, Mpad, kslice, Rpad);
    }
    else
#endif
    switch (nb)
    {
        case 1: dispatch_dots(std::integral_constant<int, 1>{}); break;
        case 2: dispatch_dots(std::integral_constant<int, 2>{}); break;
        case 3: dispatch_dots(std::integral_constant<int, 3>{}); break;
        case 4: dispatch_dots(std::integral_constant<int, 4>{}); break;
        default: TORCH_CHECK(false, "gr_mix_tiled: unsupported Mpad");
    }
    cuda_check(cudaPeekAtLastError());

    gr_latent_i8<<<R, Mpad, 0, stream>>>(dm_p, ss_p, rmr_p, thi, tlo, ts_p, post_p, R, D, LR, M, Mpad, S, Rpad, (float) rms_eps);
    cuda_check(cudaPeekAtLastError());

    dim3 grid_c((D / GATE_TD) * (Rpad / GATE_BM));
    gr_gate_i8<<<grid_c, GATE_THREADS, GATE_SMEM, stream>>>(s_p, rmr_p, w_p, thi, tlo, ts_p, uhi, ulo, (const float*) up_sb.data_ptr(), mixed_p, R, D, LR);
    cuda_check(cudaPeekAtLastError());
}
