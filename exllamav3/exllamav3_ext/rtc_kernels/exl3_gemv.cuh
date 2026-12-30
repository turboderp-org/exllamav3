// Runtime-compiled (NVRTC) QTIP-style small-m EXL3 GEMV kernel.
// Zero system headers: compiles directly via exllamav3.util.rtc.
//
// Required compile-time defines (-D):
//   BITS        : 2, 3, 4 (when HALF == 0) or 1, 2, 3 (when HALF == 1)
//   C_FP32      : 0 (fp16 C) or 1 (fp32 C)
//   CB          : 0 (3inst), 1 (mcg), 2 (mul1)
//   MMODE       : 0 (m == 1 fast path) or 1 (2 <= m <= 8)
//   CFG         : 0 (narrow, 512 threads, 2 n-tiles/warp, 16 k-splits) or
//                 1 (wide, 256 threads, 4 n-tiles/warp, 8 k-splits)
//   SMEM_STAGE  : 0 (warp-shuffle extraction) or 1 (warp-private smem staging)
//   HALF        : 0 (integer bitrate) or 1 (half-integer bitrate BITS + 0.5, mul1 only)
//   BOUND       : 0 (1 block/SM min for CFG 0) or 1 (2 blocks/SM min for CFG 0)

#include "rtc_compat.cuh"

#ifndef EXL3_GEMV_MAX_M
#define EXL3_GEMV_MAX_M 8
#endif

namespace exl3_gemv_rtc_ns {

template <int cb>
RTC_INLINE void decode8(u32 w0, u32 w1, u32 w2, u32 w3,
    u32 w4, u32 w5, u32 w6, u32 w7, RtcFragB& f0, RtcFragB& f1)
{
    f0[0] = rtc_decode_3inst_2<cb>(w0, w1);
    f0[1] = rtc_decode_3inst_2<cb>(w2, w3);
    f1[0] = rtc_decode_3inst_2<cb>(w4, w5);
    f1[1] = rtc_decode_3inst_2<cb>(w6, w7);
}

template <int cb>
RTC_INLINE void dq8_regs_4bits(u32 a, u32 b, RtcFragB& f0, RtcFragB& f1)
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
    decode8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

template <int cb>
RTC_INLINE void dq8_regs_2bits(u32 a, u32 b, int t_offset, RtcFragB& f0, RtcFragB& f1)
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
    decode8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

template <int cb>
RTC_INLINE void dq8_regs_3bits(u32 a, u32 b, int s2, RtcFragB& f0, RtcFragB& f1)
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
    decode8<cb>(w0 & 0xffffu, w1 & 0xffffu, w2 & 0xffffu, w3 & 0xffffu,
                w4 & 0xffffu, w5 & 0xffffu, w6 & 0xffffu, w7 & 0xffffu, f0, f1);
}

template <int KA, int cb>
RTC_INLINE void dq8_regs_half(u32 a7, u32 b7, int s7, u32 a3, u32 b3, int s3,
                              RtcFragB& f0, RtcFragB& f1)
{
    u32 t7 = rtc_funnelshift_r(b7, a7, s7);
    u32 w7 = t7 & 0xffffu;
    u32 w6 = rtc_bfe16_const<KA + 1>(t7);
    u32 w5 = rtc_bfe16_const<2 * KA + 1>(t7);
    u32 w4 = rtc_bfe16_const<3 * KA + 2>(t7);
    u32 t3 = rtc_funnelshift_r(b3, a3, s3);
    u32 w3 = t3 & 0xffffu;
    u32 w2 = rtc_bfe16_const<KA + 1>(t3);
    u32 w1 = rtc_bfe16_const<2 * KA + 1>(t3);
    u32 w0 = rtc_bfe16_const<3 * KA + 2>(t3);
    decode8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, f0, f1);
}

}  // namespace exl3_gemv_rtc_ns

extern "C" __global__
__launch_bounds__(CFG == 0 ? 512 : 256, CFG == 0 ? (BOUND ? 2 : 1) : (HALF ? 1 : 2))
void exl3_gemv_rtc
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    void* __restrict__ C,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks,
    const rtc_half* __restrict__ suh,
    rtc_half* __restrict__ A_had,
    const rtc_half* __restrict__ svh
)
{
    constexpr int bits = BITS;
    constexpr bool c_fp32 = (C_FP32 != 0);
    constexpr int cb = CB;
    constexpr int mmode = MMODE;
    constexpr int cfg = CFG;
    constexpr bool smem_stage = (SMEM_STAGE != 0);
    constexpr bool half_k = (HALF != 0);

    static_assert(half_k ? (bits >= 1 && bits <= 3 && cb == 2) : (bits == 2 || bits == 3 || bits == 4),
                  "exl3_gemv_rtc supports 2, 3 and 4 bpw, and 1.5, 2.5 and 3.5 bpw with mul1");

    constexpr int WK   = cfg == 0 ? 16 : 8;
    constexpr int WNT  = cfg == 0 ? 2 : 4;
    constexpr int PF   = cfg == 0 ? 4 : 2;
    constexpr int FOLD = cfg == 0 ? 4 : 2;
    constexpr int THREADS = WK * 32;
    constexpr int ROWS = mmode == 0 ? 1 : EXL3_GEMV_MAX_M;
    constexpr int COLS = WNT * 16;

    constexpr int TWORDS = half_k ? 4 * (2 * bits + 1) : 8 * bits;
    constexpr bool TWO_PER_LOAD = half_k ? (bits == 1) : (bits == 2);
    constexpr int LOADS = TWO_PER_LOAD ? WNT / 2 : WNT;
    constexpr int LSTRIDE = TWO_PER_LOAD ? 2 * TWORDS : (TWORDS < 32 ? TWORDS : 32);

    u32* grid_barrier = (u32*) (locks + RTC_GRID_BARRIER_OFFSET);

    // Input scales and Hadamard transform
    {
        int total_warps = size_m * size_k / 128;
        int warps_grid = gridDim.x * blockDim.x / 32;
        int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;

        for (; this_warp < total_warps; this_warp += warps_grid)
            rtc_had_hf_r_128_inner<true, false>
            (
                A + this_warp * 128,
                A_had + this_warp * 128,
                suh + (this_warp * 128) % size_k,
                0.088388347648f
            );

        rtc_grid_sync(grid_barrier);
        A = A_had;
    }

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    const int ntiles = size_n / 16;
    const int kslices = size_k / 16;
    const int num_groups = size_n / COLS;

    const int chunk = RTC_CEIL_DIV(kslices, WK);
    const int ks0 = warp * chunk;
    const int myn = RTC_MAX(0, RTC_MIN(chunk, kslices - ks0));

    const u32* B32 = (const u32*) B;
    const size_t slice_stride = (size_t) ntiles * TWORDS;
    const rtc_half2* A2 = (const rtc_half2*) A;
    const rtc_half2 hzero = rtc_h2_from_u32(0u);

    const int r0 = lane >> 2;
    const size_t a_row0 = (size_t) r0 * (size_k / 2);
    const bool r0_ok = mmode == 0 ? lane < 4 : r0 < size_m;

    int x_src_a = 0, x_src_b = 0, x_s2 = 0;
    u32 x_pack = 0;
    if constexpr (half_k)
    {
        constexpr int bits2 = 2 * bits + 1;
        constexpr int gspan = 18 + 3 * bits;
        const int t_offset = lane << 3;
        const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
        const int e3 = e7 - 2 * bits2;
        const u32 hi7 = ((e7 - 1) / 32) % TWORDS, lo7 = ((e7 - gspan) / 32) % TWORDS, s7 = ((e7 - 1) / 32 + 1) * 32 - e7;
        const u32 hi3 = ((e3 - 1) / 32) % TWORDS, lo3 = ((e3 - gspan) / 32) % TWORDS, s3 = ((e3 - 1) / 32 + 1) * 32 - e3;
        x_pack = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
    }
    else if constexpr (bits == 2)
    {
        int i1 = lane >> 1;
        x_src_b = i1;
        x_src_a = (i1 + 15) & 15;
    }
    else if constexpr (bits == 3)
    {
        int t_offset = lane << 3;
        int b1 = (t_offset + 257) * 3;
        int b2 = b1 + 21;
        int i0 = (b1 - 16) / 32;
        int i2 = (b2 - 1) / 32;
        x_s2 = (i2 + 1) * 32 - b2;
        x_src_a = i0 % 24;
        x_src_b = i2 % 24;
    }
    #define XP(i) ((x_pack >> (5 * (i))) & 31u)

    __shared__ float sh_red[WK][ROWS][COLS];
    __shared__ u32 sh_stage[smem_stage ? WK : 1][smem_stage ? LOADS * LSTRIDE : 1];

    for (int group = blockIdx.x; group < num_groups; group += gridDim.x)
    {
        const u32* bp = B32 + (size_t) ks0 * slice_stride + group * WNT * TWORDS + lane;

        auto ld_b = [&] (int i, int l) -> u32
        {
            if constexpr (LSTRIDE < 32)
                return lane < LSTRIDE ? rtc_ldcs_u32(bp + (size_t) i * slice_stride + l * LSTRIDE) : 0u;
            else
                return rtc_ldcs_u32(bp + (size_t) i * slice_stride + l * LSTRIDE);
        };

        u32 pf[PF][LOADS];
        RTC_UNROLL
        for (int d = 0; d < PF; ++d)
            if (d < myn)
                RTC_UNROLL
                for (int l = 0; l < LOADS; ++l)
                    pf[d][l] = ld_b(d, l);

        RtcFragC_h ch[WNT][2] = {};
        float2 acc0[WNT][2] = {};

        for (int ib = 0; ib < myn; ib += PF)
        {
        RTC_UNROLL
        for (int d = 0; d < PF; ++d)
        {
            const int i = ib + d;
            if (i >= myn) break;

            u32 bw[LOADS];
            RTC_UNROLL
            for (int l = 0; l < LOADS; ++l)
                bw[l] = pf[d][l];

            if (i + PF < myn)
            {
                RTC_UNROLL
                for (int l = 0; l < LOADS; ++l)
                    pf[d][l] = ld_b(i + PF, l);
            }

            if constexpr (smem_stage)
            {
                rtc_syncwarp();
                RTC_UNROLL
                for (int l = 0; l < LOADS; ++l)
                    if (LSTRIDE == 32 || lane < LSTRIDE)
                        sh_stage[warp][l * LSTRIDE + lane] = bw[l];
                rtc_syncwarp();
            }

            const size_t a_col = (size_t) (ks0 + i) * 8 + (lane & 3);
            RtcFragB a01, a23;
            a01[0] = r0_ok ? A2[a_row0 + a_col] : hzero;
            a23[0] = r0_ok ? A2[a_row0 + a_col + 4] : hzero;
            a01[1] = hzero;
            a23[1] = hzero;

            RTC_UNROLL
            for (int t = 0; t < WNT; ++t)
            {
                RtcFragB f0, f1;
                if constexpr (smem_stage)
                {
                    const u32* tp = &sh_stage[warp][t * TWORDS];
                    if constexpr (half_k)
                        exl3_gemv_rtc_ns::dq8_regs_half<bits, cb>(tp[XP(0)], tp[XP(1)], XP(2), tp[XP(3)], tp[XP(4)], XP(5), f0, f1);
                    else if constexpr (bits == 4)
                        exl3_gemv_rtc_ns::dq8_regs_4bits<cb>(tp[(lane + 31) & 31], tp[lane], f0, f1);
                    else if constexpr (bits == 2)
                        exl3_gemv_rtc_ns::dq8_regs_2bits<cb>(tp[x_src_a], tp[x_src_b], lane << 3, f0, f1);
                    else
                        exl3_gemv_rtc_ns::dq8_regs_3bits<cb>(tp[x_src_a], tp[x_src_b], x_s2, f0, f1);
                }
                else if constexpr (half_k)
                {
                    const u32 w = TWO_PER_LOAD ? bw[t >> 1] : bw[t];
                    const int base = TWO_PER_LOAD ? (t & 1) * TWORDS : 0;
                    u32 a7 = rtc_shfl(w, base + (int) XP(0));
                    u32 b7 = rtc_shfl(w, base + (int) XP(1));
                    u32 a3 = rtc_shfl(w, base + (int) XP(3));
                    u32 b3 = rtc_shfl(w, base + (int) XP(4));
                    exl3_gemv_rtc_ns::dq8_regs_half<bits, cb>(a7, b7, (int) XP(2), a3, b3, (int) XP(5), f0, f1);
                }
                else if constexpr (bits == 4)
                {
                    u32 aw = rtc_shfl(bw[t], (lane + 31) & 31);
                    exl3_gemv_rtc_ns::dq8_regs_4bits<cb>(aw, bw[t], f0, f1);
                }
                else if constexpr (bits == 2)
                {
                    const u32 w = bw[t >> 1];
                    const int base = (t & 1) << 4;
                    u32 bwv = rtc_shfl(w, base + x_src_b);
                    u32 awv = rtc_shfl(w, base + x_src_a);
                    exl3_gemv_rtc_ns::dq8_regs_2bits<cb>(awv, bwv, lane << 3, f0, f1);
                }
                else  // bits == 3
                {
                    u32 awv = rtc_shfl(bw[t], x_src_a);
                    u32 bwv = rtc_shfl(bw[t], x_src_b);
                    exl3_gemv_rtc_ns::dq8_regs_3bits<cb>(awv, bwv, x_s2, f0, f1);
                }

                rtc_mma_ab_h(a01, a23, f0, ch[t][0]);
                rtc_mma_ab_h(a01, a23, f1, ch[t][1]);
            }

            if ((d + 1) % FOLD == 0 || i + 1 == myn)
            {
                RTC_UNROLL
                for (int t = 0; t < WNT; ++t)
                    RTC_UNROLL
                    for (int f = 0; f < 2; ++f)
                    {
                        acc0[t][f].x += rtc_h2_lo_f(ch[t][f][0]);
                        acc0[t][f].y += rtc_h2_hi_f(ch[t][f][0]);
                        ch[t][f][0] = hzero;
                    }
            }
        }
        }

        {
            const int c0 = 2 * (lane & 3);
            const bool store0 = mmode == 0 ? lane < 4 : r0 < ROWS;
            const int sr0 = mmode == 0 ? 0 : r0;
            if (store0)
            {
                RTC_UNROLL
                for (int t = 0; t < WNT; ++t)
                    RTC_UNROLL
                    for (int f = 0; f < 2; ++f)
                    {
                        const int col = t * 16 + f * 8 + c0;
                        sh_red[warp][sr0][col + 0] = acc0[t][f].x;
                        sh_red[warp][sr0][col + 1] = acc0[t][f].y;
                    }
            }
        }
        __syncthreads();

        const int rows_out = mmode == 0 ? 1 : RTC_MIN(size_m, ROWS);
        for (int idx = threadIdx.x; idx < COLS * rows_out; idx += THREADS)
        {
            const int r = idx / COLS;
            const int c = idx % COLS;
            float sum = 0.0f;
            RTC_UNROLL
            for (int j = 0; j < WK; ++j)
                sum += sh_red[j][r][c];
            const int col = group * COLS + c;
            if constexpr (c_fp32) ((float*)    C)[(size_t) r * size_n + col] = sum;
            else                  ((rtc_half*) C)[(size_t) r * size_n + col] = rtc_f_to_h(sum);
        }
        __syncthreads();
    }

    #undef XP

    // Output scales and Hadamard transform
    {
        rtc_grid_sync(grid_barrier);

        int total_warps = size_m * size_n / 128;
        int warps_grid = gridDim.x * blockDim.x / 32;
        int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;

        for (; this_warp < total_warps; this_warp += warps_grid)
        {
            if constexpr (c_fp32)
                rtc_had_ff_r_128_inner<false, true>
                (
                    ((const float*) C) + this_warp * 128,
                    ((float*) C) + this_warp * 128,
                    svh + (this_warp * 128) % size_n,
                    0.088388347648f
                );
            else
                rtc_had_hf_r_128_inner<false, true>
                (
                    ((const rtc_half*) C) + this_warp * 128,
                    ((rtc_half*) C) + this_warp * 128,
                    svh + (this_warp * 128) % size_n,
                    0.088388347648f
                );
        }
    }
}
