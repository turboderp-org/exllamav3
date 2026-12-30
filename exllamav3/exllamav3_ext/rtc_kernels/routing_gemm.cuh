// Self-contained NVRTC / hipRTC kernels for deterministic int8 router GEMM & weight quantization:
//   KERNEL_KIND == 0: quant_a_rtc
//   KERNEL_KIND == 1: routing_gemm_i8_rtc      (dynamic smem RG_SMEM)
//   KERNEL_KIND == 2: routing_gemm_reduce_rtc
//   KERNEL_KIND == 3: quant_gate_rtc
//   KERNEL_KIND == 4: quant_gate_vec_rtc
//   KERNEL_KIND == 5: quant_gate_warp_vec_rtc
//   KERNEL_KIND == 6: det_quant_upx_rtc
//   KERNEL_KIND == 7: det_math_rtc

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_det_gemm.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#define RG_BM 128
#define RG_BN 64
#define RG_THREADS 512
#if RTC_ROCM
    #define RG_STAGES 1
#else
    #define RG_STAGES 2
#endif
#define RG_KCH 128
#define RG_A_BYTES (2 * RG_BM * RG_KCH)
#define RG_B_BYTES (2 * RG_BN * RG_KCH)
#define RG_S_BYTES (RG_BM * 4)
#define RG_STAGE_BYTES (RG_A_BYTES + RG_B_BYTES + RG_S_BYTES)

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: quant_a_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(256)
void quant_a_rtc
(
    const rtc_half* __restrict__ a,
    i8* __restrict__ ahi,
    i8* __restrict__ alo,
    float* __restrict__ sa,
    const int R,
    const int K,
    const int KC
)
{
    const int idx = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int eighth = idx & 7, chunk = (idx >> 3) % KC, row = (idx >> 3) / KC;
    if (row >= R) return;
    const int k = chunk * RG_KCH + eighth * 16;
    float v[16];
    RTC_UNROLL
    for (int q = 0; q < 2; ++q)
    {
        int4 raw = make_int4(0, 0, 0, 0);
        if (k + q * 8 < K) raw = *(const int4*) (a + (u64) row * (u64) K + (u64) (k + q * 8));
        const rtc_half2* h2 = (const rtc_half2*) &raw;
        RTC_UNROLL
        for (int u = 0; u < 4; ++u)
        {
            float2 f = rtc_h2_to_f2(h2[u]);
            v[q * 8 + u * 2] = f.x;
            v[q * 8 + u * 2 + 1] = f.y;
        }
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
    if (k < K)
    {
        *(int4*) (ahi + (u64) row * (u64) K + (u64) k) = hi4;
        *(int4*) (alo + (u64) row * (u64) K + (u64) k) = lo4;
    }
    if (eighth == 0) sa[(u64) row * (u64) KC + (u64) chunk] = rtc_det_fdiv_rn(scale, RTC_DET_QMAX);
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: routing_gemm_i8_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(RG_THREADS)
void routing_gemm_i8_rtc
(
    const i8* __restrict__ ahi,
    const i8* __restrict__ alo,
    const float* __restrict__ sa,
    const i8* __restrict__ bhi,
    const i8* __restrict__ blo,
    const float* __restrict__ sb,
    rtc_half* __restrict__ c,
    float* __restrict__ part,
    const int R,
    const int E,
    const int K,
    const int KC,
    const int kslice
)
{
    extern __shared__ __align__(128) u8 dsm[];
    const int t = (int) threadIdx.x, warp = t / 32, lane = t % 32;
    const int wm = warp / 4, wn = warp % 4;
    const int g = lane / 4, tg = lane % 4;
    const int r0 = (int) blockIdx.y * RG_BM, e0 = (int) blockIdx.x * RG_BN;
    const int k_beg = (int) blockIdx.z * kslice, k_end = RTC_MIN(k_beg + kslice, K);
    const int n_chunks = (k_end - k_beg + RG_KCH - 1) / RG_KCH;

    auto st_ahi = [&](int st) { return dsm + st * RG_STAGE_BYTES; };
    auto st_alo = [&](int st) { return dsm + st * RG_STAGE_BYTES + RG_BM * RG_KCH; };
    auto st_bhi = [&](int st) { return dsm + st * RG_STAGE_BYTES + RG_A_BYTES; };
    auto st_blo = [&](int st) { return dsm + st * RG_STAGE_BYTES + RG_A_BYTES + RG_BN * RG_KCH; };
    auto st_sa  = [&](int st) { return (float*) (dsm + st * RG_STAGE_BYTES + RG_A_BYTES + RG_B_BYTES); };

    auto issue = [&](int chunk, int st)
    {
        const int k0 = k_beg + chunk * RG_KCH;
        RTC_UNROLL
        for (int q = 0; q < 2; ++q)
        {
            const int i = t + q * RG_THREADS, row = i / 8, cc = i % 8;
            const int gr = r0 + row, k = k0 + cc * 16;
            const int bytes = (gr < R) ? RTC_MAX(0, RTC_MIN(16, k_end - k)) : 0;
            const u64 off = bytes ? (u64) gr * (u64) K + (u64) k : 0ull;
            rtc_det_cp_async16(rtc_det_smem_u32(st_ahi(st) + rtc_det_swz8(row, cc)), ahi + off, bytes);
            rtc_det_cp_async16(rtc_det_smem_u32(st_alo(st) + rtc_det_swz8(row, cc)), alo + off, bytes);
        }
        {
            const int row = t / 8, cc = t % 8;
            const int ge = e0 + row, k = k0 + cc * 16;
            const int bytes = (ge < E) ? RTC_MAX(0, RTC_MIN(16, k_end - k)) : 0;
            const u64 off = bytes ? (u64) ge * (u64) K + (u64) k : 0ull;
            rtc_det_cp_async16(rtc_det_smem_u32(st_bhi(st) + rtc_det_swz8(row, cc)), bhi + off, bytes);
            rtc_det_cp_async16(rtc_det_smem_u32(st_blo(st) + rtc_det_swz8(row, cc)), blo + off, bytes);
        }
        if (t < RG_BM / 4)
        {
            float v4[4];
            RTC_UNROLL
            for (int u = 0; u < 4; ++u)
            {
                const int gr = r0 + t * 4 + u;
                v4[u] = (gr < R) ? sa[(u64) gr * (u64) KC + (u64) (k0 / RG_KCH)] : 0.0f;
            }
            *(float4*) (st_sa(st) + t * 4) = make_float4(v4[0], v4[1], v4[2], v4[3]);
        }
    };

#if RTC_ROCM
    RtcDetWmmaTile<2, 1> wt;
    wt.clear();
#else
    float facc[2][2][4];
    RTC_UNROLL
    for (int i = 0; i < 2; ++i)
        RTC_UNROLL
        for (int j = 0; j < 2; ++j)
            RTC_UNROLL
            for (int q = 0; q < 4; ++q) facc[i][j][q] = 0.0f;
#endif

    issue(0, 0);
    rtc_det_cp_async_commit();
    for (int chunk = 0; chunk < n_chunks; ++chunk)
    {
        rtc_det_cp_async_wait<0>();
        __syncthreads();
        if (RG_STAGES > 1 && chunk + 1 < n_chunks) issue(chunk + 1, (chunk + 1) % RG_STAGES);
        rtc_det_cp_async_commit();
        const int st = chunk % RG_STAGES;
        const u32 a_hi = rtc_det_smem_u32(st_ahi(st)), a_lo = rtc_det_smem_u32(st_alo(st));
        const u32 b_hi = rtc_det_smem_u32(st_bhi(st)), b_lo = rtc_det_smem_u32(st_blo(st));
        const float* sa_st = st_sa(st);

#if RTC_ROCM
        wt.chunk<128, RG_KCH>(a_hi, a_lo, wm * 32, b_hi, b_lo, wn * 16, sa_st, lane);
#else
        i32 acc_hh[2][2][4], acc_x[2][2][4];
        RTC_UNROLL
        for (int i = 0; i < 2; ++i)
            RTC_UNROLL
            for (int j = 0; j < 2; ++j)
                RTC_UNROLL
                for (int q = 0; q < 4; ++q) { acc_hh[i][j][q] = 0; acc_x[i][j][q] = 0; }

        RTC_UNROLL
        for (int ks = 0; ks < RG_KCH; ks += 32)
        {
            u32 ah[2][4], al[2][4], bh[2][2], bl[2][2], r4[4];
            RTC_UNROLL
            for (int i = 0; i < 2; ++i)
            {
                rtc_det_load_a(ah[i], a_hi, wm * 32 + i * 16, ks / 16, lane);
                rtc_det_load_a(al[i], a_lo, wm * 32 + i * 16, ks / 16, lane);
            }
            rtc_det_load_b2(r4, b_hi, wn * 16, ks / 16, lane);
            bh[0][0] = r4[0]; bh[0][1] = r4[1]; bh[1][0] = r4[2]; bh[1][1] = r4[3];
            rtc_det_load_b2(r4, b_lo, wn * 16, ks / 16, lane);
            bl[0][0] = r4[0]; bl[0][1] = r4[1]; bl[1][0] = r4[2]; bl[1][1] = r4[3];
            RTC_UNROLL
            for (int i = 0; i < 2; ++i)
                RTC_UNROLL
                for (int j = 0; j < 2; ++j)
                    rtc_det_mma3(acc_hh[i][j], acc_x[i][j], ah[i], al[i], bh[j], bl[j]);
        }
        RTC_UNROLL
        for (int i = 0; i < 2; ++i)
        {
            const float s0 = sa_st[wm * 32 + i * 16 + g], s1 = sa_st[wm * 32 + i * 16 + g + 8];
            RTC_UNROLL
            for (int j = 0; j < 2; ++j)
                RTC_UNROLL
                for (int q = 0; q < 4; ++q)
                    facc[i][j][q] = rtc_det_flush(acc_hh[i][j][q], acc_x[i][j][q], q >= 2 ? s1 : s0, facc[i][j][q]);
        }
#endif
        if (RG_STAGES == 1 && chunk + 1 < n_chunks)
        {
            __syncthreads();
            issue(chunk + 1, 0);
        }
    }
    rtc_det_cp_async_wait<0>();
    __syncthreads();
    float (*cs_)[RG_BN + 4] = (float (*)[RG_BN + 4]) dsm;
#if RTC_ROCM
    RTC_UNROLL
    for (int i = 0; i < 2; ++i)
        RTC_UNROLL
        for (int v = 0; v < 8; ++v)
            cs_[wm * 32 + i * 16 + rtc_det_wmma_row(v, lane)][wn * 16 + (lane & 15)] = wt.acc[i][0][v];
#else
    RTC_UNROLL
    for (int i = 0; i < 2; ++i)
        RTC_UNROLL
        for (int j = 0; j < 2; ++j)
            RTC_UNROLL
            for (int q = 0; q < 4; ++q)
                cs_[wm * 32 + i * 16 + g + (q >= 2 ? 8 : 0)][wn * 16 + j * 8 + tg * 2 + (q & 1)] = facc[i][j][q];
#endif
    __syncthreads();
    if (part) part += (u64) blockIdx.z * (u64) R * (u64) E;
    RTC_UNROLL
    for (int q = 0; q < (RG_BM * RG_BN) / RG_THREADS; ++q)
    {
        const int i = (t + q * RG_THREADS) / RG_BN, j = (t + q * RG_THREADS) % RG_BN;
        if (r0 + i < R && e0 + j < E)
        {
            float v = rtc_det_fmul_rn(cs_[i][j], sb[e0 + j]);
            if (part) part[(u64) (r0 + i) * (u64) E + (u64) (e0 + j)] = v;
            else c[(u64) (r0 + i) * (u64) E + (u64) (e0 + j)] = rtc_det_f_to_h(v);
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 2: routing_gemm_reduce_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(256)
void routing_gemm_reduce_rtc
(
    const float* __restrict__ part,
    rtc_half* __restrict__ c,
    const int n,
    const int S
)
{
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= n) return;
    float v = 0.0f;
    for (int s = 0; s < S; ++s) v = rtc_det_fadd_rn(v, part[(u64) s * (u64) n + (u64) i]);
    c[i] = rtc_det_f_to_h(v);
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 3: quant_gate_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 3

extern "C" __global__ __launch_bounds__(256)
void quant_gate_rtc
(
    const rtc_half* __restrict__ w,
    i8* __restrict__ hi,
    i8* __restrict__ lo,
    float* __restrict__ sb,
    const int E,
    const int K
)
{
    (void) E;
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    float m = 0.0f;
    for (int k = tid; k < K; k += 256)
        m = rtc_fmaxf(m, rtc_fabsf(rtc_h_to_f(w[(u64) row * (u64) K + (u64) k])));
    __shared__ float red[8];
    RTC_UNROLL
    for (int o = 16; o > 0; o >>= 1) m = rtc_fmaxf(m, rtc_shfl_xor(m, o));
    if ((tid & 31) == 0) red[tid / 32] = m;
    __syncthreads();
    m = red[0];
    RTC_UNROLL
    for (int i = 1; i < 8; ++i) m = rtc_fmaxf(m, red[i]);
    const float scale = m > 0.0f ? m : 1.0f;
    const float inv = rtc_det_fdiv_rn(RTC_DET_QMAX, scale);
    for (int k = tid; k < K; k += 256)
    {
        i8 h, l;
        rtc_det_quant_split(rtc_h_to_f(w[(u64) row * (u64) K + (u64) k]), inv, h, l);
        hi[(u64) row * (u64) K + (u64) k] = h;
        lo[(u64) row * (u64) K + (u64) k] = l;
    }
    if (tid == 0) sb[row] = rtc_det_fdiv_rn(scale, RTC_DET_QMAX);
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 4: quant_gate_vec_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 4

extern "C" __global__ __launch_bounds__(256)
void quant_gate_vec_rtc
(
    const rtc_half* __restrict__ w,
    i8* __restrict__ hi,
    i8* __restrict__ lo,
    float* __restrict__ sb,
    const int E,
    const int K
)
{
    (void) E;
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int K8 = K >> 3;
    const int4* w8 = (const int4*) (w + (u64) row * (u64) K);
    uint2* hi8 = (uint2*) (hi + (u64) row * (u64) K);
    uint2* lo8 = (uint2*) (lo + (u64) row * (u64) K);
    float m = 0.0f;
    for (int c = tid; c < K8; c += 256)
    {
        int4 pk = w8[c];
        const rtc_half2* h2 = (const rtc_half2*) &pk;
        RTC_UNROLL
        for (int q = 0; q < 4; ++q)
        {
            float2 v = rtc_h2_to_f2(h2[q]);
            m = rtc_fmaxf(m, rtc_fmaxf(rtc_fabsf(v.x), rtc_fabsf(v.y)));
        }
    }
    __shared__ float red[8];
    RTC_UNROLL
    for (int o = 16; o > 0; o >>= 1) m = rtc_fmaxf(m, rtc_shfl_xor(m, o));
    if ((tid & 31) == 0) red[tid / 32] = m;
    __syncthreads();
    m = red[0];
    RTC_UNROLL
    for (int i = 1; i < 8; ++i) m = rtc_fmaxf(m, red[i]);
    const float scale = m > 0.0f ? m : 1.0f;
    const float inv = rtc_det_fdiv_rn(RTC_DET_QMAX, scale);
    for (int c = tid; c < K8; c += 256)
    {
        int4 pk = w8[c];
        const rtc_half2* h2 = (const rtc_half2*) &pk;
        u32 ph[2], pl[2];
        RTC_UNROLL
        for (int ww = 0; ww < 2; ++ww)
        {
            float2 a = rtc_h2_to_f2(h2[ww * 2]);
            float2 b = rtc_h2_to_f2(h2[ww * 2 + 1]);
            const float vals[4] = { a.x, a.y, b.x, b.y };
            u32 h = 0u, l = 0u;
            RTC_UNROLL
            for (int i = 0; i < 4; ++i)
            {
                i8 hv, lv;
                rtc_det_quant_split(vals[i], inv, hv, lv);
                h |= ((u32) (u8) hv) << (8 * i);
                l |= ((u32) (u8) lv) << (8 * i);
            }
            ph[ww] = h; pl[ww] = l;
        }
        hi8[c] = make_uint2(ph[0], ph[1]);
        lo8[c] = make_uint2(pl[0], pl[1]);
    }
    if (tid == 0) sb[row] = rtc_det_fdiv_rn(scale, RTC_DET_QMAX);
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 5: quant_gate_warp_vec_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 5

extern "C" __global__ __launch_bounds__(256)
void quant_gate_warp_vec_rtc
(
    const rtc_half* __restrict__ w,
    i8* __restrict__ hi,
    i8* __restrict__ lo,
    float* __restrict__ sb,
    const int E,
    const int K
)
{
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int row = (int) blockIdx.x * 8 + warp;
    if (row >= E) return;
    const int K8 = K >> 3;
    const int4* w8 = (const int4*) (w + (u64) row * (u64) K);
    uint2* hi8 = (uint2*) (hi + (u64) row * (u64) K);
    uint2* lo8 = (uint2*) (lo + (u64) row * (u64) K);
    float m = 0.0f;
    for (int c = lane; c < K8; c += 32)
    {
        int4 pk = w8[c];
        const rtc_half2* h2 = (const rtc_half2*) &pk;
        RTC_UNROLL
        for (int q = 0; q < 4; ++q)
        {
            float2 v = rtc_h2_to_f2(h2[q]);
            m = rtc_fmaxf(m, rtc_fmaxf(rtc_fabsf(v.x), rtc_fabsf(v.y)));
        }
    }
    RTC_UNROLL
    for (int o = 16; o > 0; o >>= 1) m = rtc_fmaxf(m, rtc_shfl_xor(m, o));
    const float scale = m > 0.0f ? m : 1.0f;
    const float inv = rtc_det_fdiv_rn(RTC_DET_QMAX, scale);
    for (int c = lane; c < K8; c += 32)
    {
        int4 pk = w8[c];
        const rtc_half2* h2 = (const rtc_half2*) &pk;
        u32 ph[2], pl[2];
        RTC_UNROLL
        for (int ww = 0; ww < 2; ++ww)
        {
            float2 a = rtc_h2_to_f2(h2[ww * 2]);
            float2 b = rtc_h2_to_f2(h2[ww * 2 + 1]);
            const float vals[4] = { a.x, a.y, b.x, b.y };
            u32 h = 0u, l = 0u;
            RTC_UNROLL
            for (int i = 0; i < 4; ++i)
            {
                i8 hv, lv;
                rtc_det_quant_split(vals[i], inv, hv, lv);
                h |= ((u32) (u8) hv) << (8 * i);
                l |= ((u32) (u8) lv) << (8 * i);
            }
            ph[ww] = h; pl[ww] = l;
        }
        hi8[c] = make_uint2(ph[0], ph[1]);
        lo8[c] = make_uint2(pl[0], pl[1]);
    }
    if (lane == 0) sb[row] = rtc_det_fdiv_rn(scale, RTC_DET_QMAX);
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 6: det_quant_upx_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 6

extern "C" __global__ __launch_bounds__(256)
void det_quant_upx_rtc
(
    const rtc_half* __restrict__ upx,
    i8* __restrict__ hi,
    i8* __restrict__ lo,
    float* __restrict__ sb,
    const int N_quads,
    const int LR
)
{
    __shared__ i8 sh_hi[8][4][32];
    __shared__ i8 sh_lo[8][4][32];
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int quad = (int) blockIdx.x * 8 + warp;
    if (quad >= N_quads) return;

    const int2* src = (const int2*) (upx + (u64) quad * (u64) LR * 4ull);
    float m[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int k = lane; k < LR; k += 32)
    {
        int2 pk = src[k];
        float2 a = rtc_h2_to_f2(rtc_h2_from_u32((u32) pk.x));
        float2 b = rtc_h2_to_f2(rtc_h2_from_u32((u32) pk.y));
        m[0] = rtc_fmaxf(m[0], rtc_fabsf(a.x));
        m[1] = rtc_fmaxf(m[1], rtc_fabsf(a.y));
        m[2] = rtc_fmaxf(m[2], rtc_fabsf(b.x));
        m[3] = rtc_fmaxf(m[3], rtc_fabsf(b.y));
    }
    RTC_UNROLL
    for (int q = 0; q < 4; ++q)
    {
        RTC_UNROLL
        for (int o = 16; o > 0; o >>= 1) m[q] = rtc_fmaxf(m[q], rtc_shfl_xor(m[q], o));
    }
    float inv[4];
    RTC_UNROLL
    for (int q = 0; q < 4; ++q)
    {
        const float scale = m[q] > 0.0f ? m[q] : 1.0f;
        inv[q] = rtc_det_fdiv_rn(RTC_DET_QMAX, scale);
        if (lane == q) sb[(u64) quad * 4ull + (u64) q] = rtc_det_fdiv_rn(scale, RTC_DET_QMAX);
    }

    const int oq = lane >> 3, ob = lane & 7;
    i8* hi_q = hi + (u64) (quad * 4 + oq) * (u64) LR;
    i8* lo_q = lo + (u64) (quad * 4 + oq) * (u64) LR;
    for (int k0 = 0; k0 < LR; k0 += 32)
    {
        const int k = k0 + lane;
        if (k < LR)
        {
            int2 pk = src[k];
            float2 a = rtc_h2_to_f2(rtc_h2_from_u32((u32) pk.x));
            float2 b = rtc_h2_to_f2(rtc_h2_from_u32((u32) pk.y));
            const float vals[4] = { a.x, a.y, b.x, b.y };
            RTC_UNROLL
            for (int q = 0; q < 4; ++q)
            {
                i8 hv, lv;
                rtc_det_quant_split(vals[q], inv[q], hv, lv);
                sh_hi[warp][q][lane] = hv;
                sh_lo[warp][q][lane] = lv;
            }
        }
        rtc_syncwarp();
        if (k0 + 32 <= LR && (LR & 3) == 0)
        {
            *(u32*) (hi_q + k0 + ob * 4) = *(const u32*) &sh_hi[warp][oq][ob * 4];
            *(u32*) (lo_q + k0 + ob * 4) = *(const u32*) &sh_lo[warp][oq][ob * 4];
        }
        else
        {
            for (int i = 0; i < 4; ++i)
            {
                const int kk = k0 + ob * 4 + i;
                if (kk < LR)
                {
                    hi_q[kk] = sh_hi[warp][oq][ob * 4 + i];
                    lo_q[kk] = sh_lo[warp][oq][ob * 4 + i];
                }
            }
        }
        rtc_syncwarp();
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 7: det_math_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 7

extern "C" __global__ __launch_bounds__(256)
void det_math_rtc(const float* __restrict__ x, float* __restrict__ y, const int n)
{
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= n) return;
    y[i] = rtc_exp_det(x[i]);
    y[n + i] = rtc_log_det(rtc_fabsf(x[i]) + 1e-30f);
    y[2 * n + i] = rtc_softplus_det(x[i]);
}

#endif
