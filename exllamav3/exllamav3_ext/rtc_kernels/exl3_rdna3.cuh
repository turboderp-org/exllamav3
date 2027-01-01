// Self-contained hipRTC RDNA3 (gfx11) split-K small-m EXL3 matmul kernels.
// Adapted from PR #547 / phoenixhaxor's exllamav3-rocm (MIT).
//
// KERNEL_KIND:
//   0: exl3_rdna3_had_rtc  - suh * x -> 128-pt Hadamard -> pair layout + per-128-block sums
//   1: exl3_rdna3_gemm_rtc - split-K streaming matmul (K_BITS, K_HALF, K_CB, K_MR, K_C_FP32)

#include "rtc_types.cuh"

#if RTC_ROCM

#include "rtc_compat.cuh"

#ifndef KERNEL_KIND
    #define KERNEL_KIND 0
#endif

#define EXL3_RDNA3_NT 8
#define EXL3_RDNA3_THREADS (EXL3_RDNA3_NT * 32)

// Natural-order 128-point Walsh-Hadamard across one wave32, lane holds elements 4 * lane .. +3
RTC_INLINE void exl3_rdna3_had128(float& h0, float& h1, float& h2, float& h3, int lane)
{
    float s0 = h0 + h1, d0 = h0 - h1, s1 = h2 + h3, d1 = h2 - h3;
    h0 = s0 + s1; h1 = d0 + d1; h2 = s0 - s1; h3 = d0 - d1;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
    {
        float p0 = rtc_shfl_xor(h0, i);
        float p1 = rtc_shfl_xor(h1, i);
        float p2 = rtc_shfl_xor(h2, i);
        float p3 = rtc_shfl_xor(h3, i);
        bool hi = (lane & i) != 0;
        h0 = hi ? p0 - h0 : h0 + p0;
        h1 = hi ? p1 - h1 : h1 + p1;
        h2 = hi ? p2 - h2 : h2 + p2;
        h3 = hi ? p3 - h3 : h3 + p3;
    }
}

struct Exl3Rdna3Params
{
    const u32* B;
    void* C;
    const rtc_half* svh;
};

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(256)
void exl3_rdna3_had_rtc
(
    const rtc_half* __restrict__ A,
    const u32* __restrict__ B,
    void* __restrict__ C,
    const rtc_half* __restrict__ suh,
    void* __restrict__ A_had_unused,
    const rtc_half* __restrict__ svh,
    Exl3Rdna3Params* __restrict__ pb,
    uint2* __restrict__ xh,
    float* __restrict__ xcs,
    int size_m,
    int size_k
)
{
    (void) A_had_unused;
    if (blockIdx.x == 0 && threadIdx.x == 0 && pb)
    {
        pb->B = B;
        pb->C = C;
        pb->svh = svh;
    }
    const int lane = threadIdx.x & 31;
    const int kblocks = size_k / 128;
    const int task = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (task >= size_m * kblocks) return;
    const int m = task / kblocks;
    const int c = task % kblocks;

    const int kbase = c * 128;
    const rtc_half2* ap = (const rtc_half2*) (A + (size_t) m * size_k + kbase + lane * 4);
    const rtc_half2* sp = (const rtc_half2*) (suh + kbase + lane * 4);
    rtc_half2 a01 = rtc_h2_mul(ap[0], sp[0]);
    rtc_half2 a23 = rtc_h2_mul(ap[1], sp[1]);
    float2 f01 = rtc_h2_to_f2(a01);
    float2 f23 = rtc_h2_to_f2(a23);
    float h0 = f01.x, h1 = f01.y, h2 = f23.x, h3 = f23.y;
    exl3_rdna3_had128(h0, h1, h2, h3, lane);

    const float r = 0.088388347648f;
    const rtc_half2 p0 = rtc_f2_to_h2(h0 * r, h1 * r);
    const rtc_half2 p1 = rtc_f2_to_h2(h2 * r, h3 * r);

    float2 pf0 = rtc_h2_to_f2(p0);
    float2 pf1 = rtc_h2_to_f2(p1);
    float s = pf0.x + pf0.y + pf1.x + pf1.y;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) s += rtc_shfl_xor(s, i);
    if (lane == 0) xcs[(size_t) m * kblocks + c] = s;

    // Elements 4 * lane .. +3 of the block: k-slice c * 8 + lane / 4, offset j0 = 4 * (lane % 4)
    u32* xrow = (u32*) &xh[((size_t) m * (size_k / 16) + c * 8 + (lane >> 2)) * 4];
    const int j0 = (lane & 3) * 4;
    const int j1 = j0 + 2;
    xrow[((j0 & 7) >> 1) * 2 + (j0 >> 3)] = p0.raw;
    xrow[((j1 & 7) >> 1) * 2 + (j1 >> 3)] = p1.raw;
}

#elif KERNEL_KIND == 1

#ifndef K_BITS
    #define K_BITS 4
#endif
#ifndef K_HALF
    #define K_HALF 0
#endif
#ifndef K_CB
    #define K_CB 2
#endif
#ifndef K_MR
    #define K_MR 4
#endif
#ifndef K_C_FP32
    #define K_C_FP32 0
#endif
#ifndef K_LOAD_AUX
    #if defined(__GFX12__)
        #define K_LOAD_AUX 1  // TH_LOAD_NT (non-temporal streaming, gfx12 equivalent of slc|dlc)
    #else
        #define K_LOAD_AUX 6  // slc | dlc on gfx11
    #endif
#endif

// idx * 0x83DCD12D (mod 2^32) for a 16-bit trellis window using two full-rate 24-bit multiplies
RTC_INLINE u32 exl3_rdna3_mul1_mul(u32 x)
{
    u32 lo, hi;
    asm("v_mul_u32_u24 %0, 0xdcd12d, %1" : "=v"(lo) : "v"(x));
    asm("v_mul_u32_u24 %0, 0x83, %1" : "=v"(hi) : "v"(x));
    return lo + (hi << 24);
}

typedef _Float16 exl3_rdna3_hv2 __attribute__((ext_vector_type(2)));

// v_dot2_f32_f16: c + a.x * b.x + a.y * b.y, fp32 accumulate
RTC_INLINE float exl3_rdna3_dot2(u32 a, u32 b, float c)
{
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(exl3_rdna3_hv2, a),
                                  __builtin_bit_cast(exl3_rdna3_hv2, b), c, false);
}

RTC_INLINE void exl3_rdna3_wave_sync()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

RTC_INLINE u32 exl3_rdna3_fsh(u32 b, u32 a, int s)
{
    return (u32) ((((u64) a << 32) | (u64) b) >> s);
}

struct Exl3Rdna3Funnel
{
    u32 y, hi;
    RTC_INLINE Exl3Rdna3Funnel(u32 b, u32 a, int s)
        : y(__builtin_amdgcn_alignbit(a, b, s)), hi(a >> s) {}
    template <int T> RTC_INLINE u32 at() const
    {
        if constexpr (T == 0) return y;
        else if constexpr (T >= 32) return hi >> (T - 32);
        else return (y >> T) | (hi << (32 - T));
    }
};

// Raw mul1 pair: fp16 bit pattern of 1024 + bytesum(idx * 0x83DCD12D) packed as half2.
// Affine map (k_inv * h + k_bias) is folded into the epilogue.
RTC_INLINE u32 exl3_rdna3_mul1_raw_pair(u32 x0, u32 x1)
{
    const u32 s = __builtin_amdgcn_sad_u8(exl3_rdna3_mul1_mul(x0), 0u, 0x64006400u);
    return __builtin_amdgcn_sad_hi_u8(exl3_rdna3_mul1_mul(x1), 0u, s);
}

template <int bits, typename G>
RTC_INLINE void exl3_rdna3_windows8(G gather, int lane, u32* w)
{
    constexpr int W = bits * 256 / 32;
    const int t = lane << 3;
    if constexpr (bits == 2)
    {
        const int i1 = t >> 4;
        u32 a = gather((i1 + 15) & 15);
        u32 b = gather(i1);
        b = __builtin_amdgcn_alignbit(a, b, ((~t) & 8) << 1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) w[7 - j] = (b >> (2 * j)) & 0xffffu;
    }
    else if constexpr (bits == 3)
    {
        const int b1 = (t + 257) * 3;
        const int b2 = b1 + 21;
        const int i0 = (b1 - 16) / 32;
        const int i2 = (b2 - 1) / 32;
        const int s2 = (i2 + 1) * 32 - b2;
        u32 a = gather(i0 % W);
        u32 b = gather(i2 % W);
        const Exl3Rdna3Funnel f(b, a, s2);
        u32 w7 = f.at<0>();
        u32 w3 = f.at<12>();
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            w[7 - j] = (w7 >> (3 * j)) & 0xffffu;
            w[3 - j] = (w3 >> (3 * j)) & 0xffffu;
        }
    }
    else if constexpr (bits == 4)
    {
        const int i1 = t >> 3;
        u32 a = gather((i1 + 31) & 31);
        u32 b = gather(i1);
        u32 s = exl3_rdna3_fsh(b, a, 20);
        #pragma unroll
        for (int j = 0; j < 5; ++j) w[7 - j] = (b >> (4 * j)) & 0xffffu;
        #pragma unroll
        for (int j = 0; j < 3; ++j) w[2 - j] = (s >> (4 * j)) & 0xffffu;
    }
    else  // 5, 6
    {
        #pragma unroll
        for (int g = 0; g < 2; ++g)
        {
            const int b0 = (t + 4 * g + 257) * bits - 16;
            const int b2 = b0 + 3 * bits + 16;
            const int i0 = b0 / 32;
            const int i2 = (b2 - 1) / 32;
            const int s2 = (i2 + 1) * 32 - b2;
            u32 a = gather(i0 % W);
            u32 b = gather(i2 % W);
            const Exl3Rdna3Funnel f(b, a, s2);
            w[4 * g + 3] = f.at<0>() & 0xffffu;
            w[4 * g + 2] = f.at<bits>() & 0xffffu;
            w[4 * g + 1] = f.at<2 * bits>() & 0xffffu;
            w[4 * g + 0] = f.at<3 * bits>() & 0xffffu;
        }
    }
}

extern "C" __global__ __launch_bounds__(EXL3_RDNA3_THREADS)
void exl3_rdna3_gemm_rtc
(
    const uint2* __restrict__ xh,
    const u32* __restrict__ B_arg,
    void* __restrict__ C_arg,
    int size_m,
    int size_k,
    int size_n,
    int* __restrict__ counters,
    const float* __restrict__ xcs,
    float* __restrict__ ws,
    const rtc_half* __restrict__ svh_arg,
    const Exl3Rdna3Params* __restrict__ pb,
    int splits,
    int ks_per_split
)
{
    const u32* __restrict__ B = pb ? pb->B : B_arg;
    void* __restrict__ C = pb ? pb->C : C_arg;
    const rtc_half* __restrict__ svh = pb ? pb->svh : svh_arg;
    constexpr int bits = K_BITS;
    constexpr bool half_k = (K_HALF != 0);
    constexpr int cb = K_CB;
    constexpr int MR = K_MR;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int NT = EXL3_RDNA3_NT;
    constexpr int XS_BYTES = 16384;

    const int groups = size_n / 128;
    const int rc = blockIdx.y;
    const int group = blockIdx.x % groups;
    const int split = blockIdx.x / groups;

    constexpr int TWORDS = half_k ? 4 * (2 * bits + 1) : 8 * bits;
    constexpr bool DIRECT = cb == 2 && !half_k && bits >= 2 && bits <= 6 && (bits != 4 || MR >= 4);
    constexpr int LPT = DIRECT ? (bits >= 5 ? 4 : 2) : (TWORDS + 31) / 32;
    constexpr int KCS = XS_BYTES / (MR * 2) / 16 / 8 * 8;
    static_assert(KCS % 8 == 0, "x chunk must cover whole 128-element Hadamard blocks");
    constexpr bool RAW = cb == 2 && !half_k && bits >= 2 && bits <= 6;
    constexpr int PF = 4;

    __shared__ uint2 xs[MR * KCS * 4];
    __shared__ u32 stage[RAW ? 1 : NT][2][TWORDS];
    __shared__ float red[MR][128];
    __shared__ float xsum[MR];
    __shared__ int last_flag;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q = lane & 3;

    const int row0 = rc * MR;
    const int rows = (MR < (size_m - row0)) ? MR : (size_m - row0);
    const int kslices = size_k / 16;
    const int ks_begin = split * ks_per_split;
    const int ks_end = (kslices < (ks_begin + ks_per_split)) ? kslices : (ks_begin + ks_per_split);
    const int nt = group * NT + warp;
    const u32 sstride_b = (u32) (size_n / 16) * TWORDS * 4u;

    if constexpr (RAW)
    {
        if ((int) threadIdx.x < MR)
        {
            float s = 0.0f;
            if ((int) threadIdx.x < rows)
                for (int c = ks_begin / 8; c < ks_end / 8; ++c)
                    s += xcs[(size_t) (row0 + (int) threadIdx.x) * (kslices / 8) + c];
            xsum[threadIdx.x] = s;
        }
    }

    const __amdgpu_buffer_rsrc_t brsrc = __builtin_amdgcn_make_buffer_rsrc((void*) B, (short) 0, 0x7fffffff, 0x31004000);
    const RtcDqLaneMeta<bits, half_k> dq_meta(lane);

    float acc[MR][2];
    #pragma unroll
    for (int m = 0; m < MR; ++m) acc[m][0] = acc[m][1] = 0.0f;

    for (int kc0 = ks_begin; kc0 < ks_end; kc0 += KCS)
    {
        const int nk = ((ks_end - kc0) < KCS) ? (ks_end - kc0) : KCS;

        u32 pf[PF][LPT];
        int lofs[LPT];
        #pragma unroll
        for (int l = 0; l < LPT; ++l) lofs[l] = (l * 32 + lane < TWORDS - 1) ? (l * 32 + lane) : (TWORDS - 1);
        if constexpr (DIRECT)
        {
            int c = 0;
            u32 unused[8];
            auto record = [&] (int jw) -> u32 { lofs[c++] = jw; return 0u; };
            exl3_rdna3_windows8<bits>(record, lane, unused);
        }

        u32 voff[LPT];
        #pragma unroll
        for (int l = 0; l < LPT; ++l) voff[l] = (u32) (nt * TWORDS + lofs[l]) * 4u;
        auto ldw = [&] (int slice, int l) -> u32
        {
            return __builtin_amdgcn_raw_buffer_load_b32(brsrc, voff[l], (u32) slice * sstride_b, K_LOAD_AUX);
        };

        #pragma unroll
        for (int d = 0; d < PF; ++d)
            #pragma unroll
            for (int l = 0; l < LPT; ++l)
                pf[d][l] = ldw(kc0 + d, l);

        __syncthreads();
        {
            const int per_row = nk * 2;
            for (int idx = threadIdx.x; idx < MR * per_row; idx += EXL3_RDNA3_THREADS)
            {
                const int m = idx / per_row;
                const int j = idx % per_row;
                uint4 v = uint4{0u, 0u, 0u, 0u};
                if (m < rows)
                    v = ((const uint4*) (xh + ((size_t) (row0 + m) * kslices + kc0) * 4))[j];
                ((uint4*) (xs + (size_t) m * KCS * 4))[j] = v;
            }
        }
        __syncthreads();

        for (int ib = 0; ib < nk; ib += PF)
        {
            #pragma unroll
            for (int d = 0; d < PF; ++d)
            {
                const int i = ib + d;
                u32 w[LPT];
                #pragma unroll
                for (int l = 0; l < LPT; ++l) w[l] = pf[d][l];

                const int inext = (i + PF < nk - 1) ? (i + PF) : (nk - 1);
                auto refill = [&] ()
                {
                    #pragma unroll
                    for (int l = 0; l < LPT; ++l) pf[d][l] = ldw(kc0 + inext, l);
                    __builtin_amdgcn_sched_barrier(0);
                };

                u32 w00, w01, w10, w11;
                if constexpr (RAW)
                {
                    int wc = 0;
                    auto gather = [&] (int j) -> u32
                    {
                        if constexpr (DIRECT) return w[wc++];
                        else if constexpr (LPT == 1) return rtc_shfl(w[0], j);
                        else
                        {
                            u32 lo = rtc_shfl(w[0], j & 31);
                            u32 hi = rtc_shfl(w[1], j & 31);
                            return j < 32 ? lo : hi;
                        }
                    };
                    u32 win[8];
                    exl3_rdna3_windows8<bits>(gather, lane, win);
                    refill();
                    w00 = exl3_rdna3_mul1_raw_pair(win[0], win[1]);
                    w01 = exl3_rdna3_mul1_raw_pair(win[2], win[3]);
                    w10 = exl3_rdna3_mul1_raw_pair(win[4], win[5]);
                    w11 = exl3_rdna3_mul1_raw_pair(win[6], win[7]);
                }
                else
                {
                    u32* st = stage[warp][d & 1];
                    #pragma unroll
                    for (int l = 0; l < LPT; ++l)
                        if (l * 32 + lane < TWORDS)
                            st[l * 32 + lane] = w[l];
                    refill();
                    exl3_rdna3_wave_sync();
                    RtcFragB f0, f1;
                    rtc_dq_dispatch_pre<bits, cb, half_k>(st, dq_meta, f0, f1);
                    w00 = f0[0].raw; w01 = f0[1].raw;
                    w10 = f1[0].raw; w11 = f1[1].raw;
                }

                #pragma unroll
                for (int m = 0; m < MR; ++m)
                {
                    const uint2 xv = xs[(m * KCS + i) * 4 + q];
                    acc[m][0] = exl3_rdna3_dot2(w00, xv.x, acc[m][0]);
                    acc[m][0] = exl3_rdna3_dot2(w01, xv.y, acc[m][0]);
                    acc[m][1] = exl3_rdna3_dot2(w10, xv.x, acc[m][1]);
                    acc[m][1] = exl3_rdna3_dot2(w11, xv.y, acc[m][1]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MR; ++m)
    {
        #pragma unroll
        for (int f = 0; f < 2; ++f)
        {
            float v = acc[m][f];
            v += rtc_shfl_xor(v, 1);
            v += rtc_shfl_xor(v, 2);
            if constexpr (RAW)
            {
                const float k_inv = rtc_h_to_f(rtc_h_from_u16(0x1eeeu));
                const float k_bias = rtc_h_to_f(rtc_h_from_u16(0xc931u));
                v = __builtin_fmaf(v, k_inv, k_bias * xsum[m]);
            }
            acc[m][f] = v;
        }
        if (q == 0)
        {
            red[m][warp * 16 + (lane >> 2)] = acc[m][0];
            red[m][warp * 16 + 8 + (lane >> 2)] = acc[m][1];
        }
    }
    __syncthreads();

    if (splits > 1)
    {
        const int gidx = rc * groups + group;
        float* wp = ws + ((size_t) split * size_m + row0) * size_n + group * 128;
        for (int idx = threadIdx.x; idx < rows * 128; idx += EXL3_RDNA3_THREADS)
        {
            const int m = idx >> 7, c = idx & 127;
            wp[(size_t) m * size_n + c] = red[m][c];
        }
        rtc_threadfence();
        __syncthreads();
        if (threadIdx.x == 0)
        {
            int prev = rtc_atomic_add_i32(&counters[gidx], 1);
            last_flag = (prev == splits - 1) ? 1 : 0;
        }
        __syncthreads();
        if (!last_flag) return;
        rtc_threadfence();

        for (int idx = threadIdx.x; idx < rows * 128; idx += EXL3_RDNA3_THREADS)
        {
            const int m = idx >> 7, c = idx & 127;
            const float* rp = ws + (size_t) (row0 + m) * size_n + group * 128 + c;
            float s = 0.0f;
            for (int sp = 0; sp < splits; ++sp)
                s += __builtin_nontemporal_load(rp + (size_t) sp * size_m * size_n);
            red[m][c] = s;
        }
        if (threadIdx.x == 0) counters[gidx] = 0;
        __syncthreads();
    }

    for (int m = warp; m < rows; m += NT)
    {
        float h0 = red[m][lane * 4 + 0];
        float h1 = red[m][lane * 4 + 1];
        float h2 = red[m][lane * 4 + 2];
        float h3 = red[m][lane * 4 + 3];
        exl3_rdna3_had128(h0, h1, h2, h3, lane);
        const int col = group * 128 + lane * 4;
        const rtc_half2* sp = (const rtc_half2*) (svh + col);
        float2 s01 = rtc_h2_to_f2(sp[0]);
        float2 s23 = rtc_h2_to_f2(sp[1]);
        const float r = 0.088388347648f;
        h0 *= r * s01.x;
        h1 *= r * s01.y;
        h2 *= r * s23.x;
        h3 *= r * s23.y;
        const size_t o = (size_t) (row0 + m) * size_n + col;
        if constexpr (c_fp32)
        {
            *((float4*) (((float*) C) + o)) = float4{h0, h1, h2, h3};
        }
        else
        {
            rtc_half2* cp = (rtc_half2*) (((rtc_half*) C) + o);
            cp[0] = rtc_f2_to_h2(h0, h1);
            cp[1] = rtc_f2_to_h2(h2, h3);
        }
    }
}

#endif // KERNEL_KIND
#endif // RTC_ROCM
