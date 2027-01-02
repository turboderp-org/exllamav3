#pragma once

// Runtime-compiled (hipRTC) pipelined FP16 WMMA MoE GEMM mainloop for RDNA.
// Zero system/HIP headers; matches rocm/quant/exl3_moe_inner_rdna.cuh.

#include "rtc_types.cuh"

#if RTC_ROCM

#include "rtc_rdna_tiles.cuh"
#include "rtc_kernels/exl3_gemm_inner_rdna.cuh"

#ifndef RTC_EXL3_MOE_PIPE_DB
    #define RTC_EXL3_MOE_PIPE_DB 4
#endif
#ifndef RTC_EXL3_MOE_PIPE_WPE
    #define RTC_EXL3_MOE_PIPE_WPE 8
#endif
#ifndef RTC_EXL3_MOE_PIPE_AG
    #define RTC_EXL3_MOE_PIPE_AG 8
#endif
#ifndef RTC_EXL3_MOE_PIPE_AHEAD
    #define RTC_EXL3_MOE_PIPE_AHEAD 0
#endif

namespace rtc_moe_pipe {

typedef u32 u32x4_t __attribute__((ext_vector_type(4)));
typedef u32 u32x8_t __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(1))) const u32x4_t g_u4;

RTC_INLINE void wave_lds_sync()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

RTC_INLINE void block_lds_sync()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <int TILEBLOCKS_M> struct PipeAChunk
{
    static constexpr int AG = (RTC_EXL3_MOE_PIPE_AG / TILEBLOCKS_M) > 0
        ? (RTC_EXL3_MOE_PIPE_AG / TILEBLOCKS_M) : 1;
};

constexpr int BT_STRIDE = 16;
constexpr int BT_SETS   = RTC_EXL3_MOE_PIPE_AHEAD ? 2 : 1;

template <int bits, int TILEBLOCKS_M, int TILESIZE_K, int TILESIZE_N, bool OPT = false>
RTC_INLINE constexpr int smem_bytes()
{
    constexpr int TILEBLOCKS_K = TILESIZE_K / 16;
    constexpr int NUM_WARPS = RTC_EXL3_GEMM_BASE_THREADS / 32;
    constexpr int FN = TILESIZE_N / 16 / NUM_WARPS;
    constexpr int SH_A_STRIDE = TILESIZE_K;
    constexpr int AG = PipeAChunk<TILEBLOCKS_M>::AG;
    constexpr int warps = NUM_WARPS * TILEBLOCKS_K;
    constexpr int BT_SETS_L = (OPT && TILESIZE_N == 128) ? 2 : BT_SETS;
    return BT_SETS_L * warps * FN * 16 * BT_STRIDE * 2 + 2 * AG * TILEBLOCKS_M * 16 * SH_A_STRIDE * 2;
}

template <int bits, int cb, int TILEBLOCKS_M, int TILESIZE_K, int TILESIZE_N, bool OPT = false>
RTC_INLINE void moe_gemm_pipe
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    rtc_half* __restrict__ C,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks
)
{
    constexpr int DB = (TILEBLOCKS_M >= 4 && RTC_EXL3_MOE_PIPE_DB > 2) ? 2 : RTC_EXL3_MOE_PIPE_DB;
    constexpr int BT_SETS_L = (OPT && TILESIZE_N == 128) ? 2 : BT_SETS;
    constexpr int AG = PipeAChunk<TILEBLOCKS_M>::AG;

    constexpr int TILEBLOCKS_K = TILESIZE_K / 16;
    constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
    constexpr int NUM_WARPS = RTC_EXL3_GEMM_BASE_THREADS / 32;
    constexpr int FN = TILEBLOCKS_N / NUM_WARPS;
    constexpr int BLK_BYTES = RtcExl3Width<bits>::tile_bytes;
    constexpr int SH_A_STRIDE = TILESIZE_K;
    constexpr int A_ROWS = TILEBLOCKS_M * 16;
    constexpr int A_VEC = TILESIZE_K / 8;
    constexpr int A_BUF = AG * A_ROWS * SH_A_STRIDE;
    constexpr int THREADS = RTC_EXL3_GEMM_BASE_THREADS * TILEBLOCKS_K;
    constexpr int WARPS = NUM_WARPS * TILEBLOCKS_K;
    constexpr int BT_WARP = FN * 16 * BT_STRIDE;
    constexpr int BT_SET = WARPS * BT_WARP;

    static_assert(TILESIZE_K % 16 == 0 && TILESIZE_N % 128 == 0, "Invalid kernel params");
    static_assert(TILEBLOCKS_N % NUM_WARPS == 0 && FN >= 1, "Invalid kernel params");
    static_assert(AG * A_ROWS * A_VEC <= THREADS, "A chunk must be <= 1 uint4/thread");
    static_assert(TILEBLOCKS_K == 1 || 8 * RTC_EXL3_GEMM_BASE_THREADS * FN * 4 <= BT_SET * 2,
                  "sub_k reduction scratch must fit one B staging set");
    static_assert(smem_bytes<bits, TILEBLOCKS_M, TILESIZE_K, TILESIZE_N, OPT>() <= RTC_EXL3_SMEM_MAX_ROCM, "LDS");
    constexpr bool A_ALL = AG * A_ROWS * A_VEC == THREADS;

    extern __shared__ uint4 shared_raw[];
    rtc_half* sh_bt = (rtc_half*) shared_raw;
    rtc_half* sh_a  = sh_bt + BT_SETS_L * BT_SET;

    const int t       = threadIdx.x % RTC_EXL3_GEMM_BASE_THREADS;
    const int sub_k   = threadIdx.x / RTC_EXL3_GEMM_BASE_THREADS;
    const int warp_id = t / 32;
    const int lane_id = t % 32;
    const int gw      = threadIdx.x / 32;
    const int c_row   = lane_id & 15;

    const int tiles_k  = size_k / TILESIZE_K;
    const int tiles_n  = size_n / TILESIZE_N;
    const int blocks_n = tiles_n * TILEBLOCKS_N;

    const int num_slices = gridDim.x;
    const int slice_beg  = tiles_k * tiles_n * blockIdx.x / num_slices;
    const int slice_end  = tiles_k * tiles_n * (blockIdx.x + 1) / num_slices;
    const int slice_len  = slice_end - slice_beg;
    if (slice_len < 1) return;

    const int k0 = slice_beg % tiles_k;
    const int n0 = slice_beg / tiles_k;

    constexpr int R = RtcExl3LanePlan<bits>::R;
    u32 lp_lane = (u32) lane_id;
    rtc_exl3_opaque(lp_lane);
    const RtcExl3LanePlan<bits> lp = rtc_exl3_lane_plan<bits>((int) lp_lane);
    u32 b_off[R];
    RTC_UNROLL
    for (int r = 0; r < R; ++r) b_off[r] = lp.off[r];
    rtc_exl3_g_char* b_base = rtc_exl3_uni_ptr((rtc_exl3_g_char*) B) +
                              rtc_exl3_uni((sub_k * blocks_n + warp_id * FN) * BLK_BYTES);
    const int b_step_k = TILEBLOCKS_K * blocks_n * BLK_BYTES;
    const int b_step_n = TILEBLOCKS_N * BLK_BYTES;
    int bp_k = k0;
    int bp_n = n0;
    int bp_j = 0;
    int bp_off = k0 * b_step_k + n0 * b_step_n;

    u32 rb[DB][FN][R];

    auto fetch_b = [&] (u32 (&dst)[FN][R])
    {
        RTC_UNROLL
        for (int r = 0; r < R; ++r) rtc_exl3_opaque(b_off[r]);
        rtc_exl3_g_char* p = b_base + bp_off;
        RTC_UNROLL
        for (int n = 0; n < FN; ++n)
            RTC_UNROLL
            for (int r = 0; r < R; ++r)
                dst[n][r] = rtc_exl3_ld_g(p + n * BLK_BYTES, b_off[r]);
        if (bp_j < slice_len - 1)
        {
            if (++bp_k == tiles_k) { bp_k = 0; bp_n++; bp_off = bp_n * b_step_n; }
            else bp_off += b_step_k;
        }
        bp_j++;
    };

    const int a_jj  = threadIdx.x / (A_ROWS * A_VEC);
    const int a_row = (threadIdx.x / A_VEC) % A_ROWS;
    const int a_vec = threadIdx.x % A_VEC;
    rtc_exl3_g_char* a_base = rtc_exl3_uni_ptr((rtc_exl3_g_char*) A);
    u32 a_goff = (u32) ((RTC_MIN(a_row, size_m - 1) * size_k + a_vec * 8) * 2);
    auto a_swz = [] (int r) { return ((r >> 1) ^ (r >> 3)) & (A_VEC - 1); };
    const int a_soff = (a_jj * A_ROWS + a_row) * SH_A_STRIDE + (a_vec ^ a_swz(a_row)) * 8;
    int ac_k = k0;
    u32x4_t a_reg;

    auto fetch_a_chunk = [&] ()
    {
        rtc_exl3_opaque(a_goff);
        int kk = ac_k + a_jj;
        while (kk >= tiles_k) kk -= tiles_k;
        if (A_ALL || threadIdx.x < AG * A_ROWS * A_VEC)
            a_reg = *(g_u4*) (a_base + kk * (TILESIZE_K * 2) + a_goff);
        ac_k += AG;
        while (ac_k >= tiles_k) ac_k -= tiles_k;
    };
    auto store_a_chunk = [&] (int buf)
    {
        if (A_ALL || threadIdx.x < AG * A_ROWS * A_VEC)
            *((u32x4_t*) (sh_a + buf * A_BUF + a_soff)) = a_reg;
    };

    int c_k  = k0;
    int c_k0 = k0;
    int c_n  = n0;
    int c_j  = 0;
    int a_buf = 0;

    rtc_rdna_wmma::FragC frag_c[TILEBLOCKS_M][FN];
    auto clear_frag_c = [&] ()
    {
        RTC_UNROLL
        for (int m = 0; m < TILEBLOCKS_M; ++m)
            RTC_UNROLL
            for (int n = 0; n < FN; ++n)
                frag_c[m][n].clear();
    };

    rtc_half* my_bt = sh_bt + gw * BT_WARP;
    const int bt_row = (lane_id % 4) * 2;
    const int bt_col = (lane_id >> 3) * 2 + ((lane_id >> 2) & 1);
    auto bt_swz = [] (int col) { return ((col >> 2) & 1) * 8; };
    const int st_00 = (bt_col    ) * BT_STRIDE + ((bt_row    ) ^ bt_swz(bt_col));
    const int st_08 = (bt_col    ) * BT_STRIDE + ((bt_row + 8) ^ bt_swz(bt_col));
    const int st_80 = (bt_col + 8) * BT_STRIDE + ((bt_row    ) ^ bt_swz(bt_col + 8));
    const int st_88 = (bt_col + 8) * BT_STRIDE + ((bt_row + 8) ^ bt_swz(bt_col + 8));
    const int ld_lo = c_row * BT_STRIDE + (0 ^ bt_swz(c_row));
    const int ld_hi = c_row * BT_STRIDE + (8 ^ bt_swz(c_row));
#if RTC_RDNA_WMMA_GFX12
    const int ld_b_off = (lane_id >= 16) ? ld_hi : ld_lo;
#endif

    auto decode_b = [&] (const u32 (&qb)[FN][R], int par)
    {
        RTC_UNROLL
        for (int n = 0; n < FN; ++n)
        {
            RtcFragB f0, f1;
            rtc_exl3_dq_tile_decode<bits, cb>(qb[n], lp, f0, f1);
            rtc_half* bt = my_bt + par * BT_SET + n * 16 * BT_STRIDE;
            *((rtc_half2*) (bt + st_00)) = f0[0];
            *((rtc_half2*) (bt + st_08)) = f0[1];
            *((rtc_half2*) (bt + st_80)) = f1[0];
            *((rtc_half2*) (bt + st_88)) = f1[1];
        }
    };

    auto load_b_frags = [&] (rtc_rdna_wmma::FragB (&frag_b)[FN], int par)
    {
        RTC_UNROLL
        for (int n = 0; n < FN; ++n)
        {
            const rtc_half* bt = my_bt + par * BT_SET + n * 16 * BT_STRIDE;
#if RTC_RDNA_WMMA_GFX12
            u32x4_t v = *(const u32x4_t*) (bt + ld_b_off);
            frag_b[n].data = __builtin_bit_cast(rtc_rdna_wmma::half8_t, v);
#else
            u32x4_t lo = *(const u32x4_t*) (bt + ld_lo);
            u32x4_t hi = *(const u32x4_t*) (bt + ld_hi);
            u32x8_t v = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
            frag_b[n].data = __builtin_bit_cast(rtc_rdna_wmma::half16_t, v);
#endif
        }
    };

    auto mma = [&] (const rtc_rdna_wmma::FragB (&frag_b)[FN], int a_slot)
    {
        const rtc_half* a_tile = sh_a + a_buf * A_BUF + a_slot * A_ROWS * SH_A_STRIDE;
        RTC_UNROLL
        for (int m = 0; m < TILEBLOCKS_M; ++m)
        {
            rtc_rdna_wmma::FragA frag_a;
            const rtc_half* a_row_p = a_tile + (m * 16 + c_row) * SH_A_STRIDE;
#if RTC_RDNA_WMMA_GFX12
            u32x4_t v = *(const u32x4_t*) (a_row_p + (((2 * sub_k + (lane_id >> 4)) ^ a_swz(m * 16 + c_row)) * 8));
            frag_a.data = __builtin_bit_cast(rtc_rdna_wmma::half8_t, v);
#else
            u32x4_t lo = *(const u32x4_t*) (a_row_p + (((2 * sub_k    ) ^ a_swz(m * 16 + c_row)) * 8));
            u32x4_t hi = *(const u32x4_t*) (a_row_p + (((2 * sub_k + 1) ^ a_swz(m * 16 + c_row)) * 8));
            u32x8_t v = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
            frag_a.data = __builtin_bit_cast(rtc_rdna_wmma::half16_t, v);
#endif
            RTC_UNROLL
            for (int n = 0; n < FN; ++n)
                rtc_rdna_wmma::mma_sync(frag_c[m][n], frag_a, frag_b[n]);
        }
    };

    auto out_col = [&] (int n, int j)
    {
        return (warp_id * FN + n) * 16 + rtc_rdna_wmma::frag_c_col(lane_id, j);
    };

    auto reduce = [&] (int par)
    {
        rtc_half* gl_c = C + c_n * TILESIZE_N;

        if constexpr (TILEBLOCKS_K > 1)
        {
            float* sh_c = (float*) (sh_bt + par * BT_SET);
            block_lds_sync();
            RTC_UNROLL
            for (int m = 0; m < TILEBLOCKS_M; ++m)
            {
                for (int src = 1; src < TILEBLOCKS_K; ++src)
                {
                    float* sh_red = sh_c + 8 * FN * t;
                    if (sub_k == src)
                    {
                        RTC_UNROLL
                        for (int n = 0; n < FN; ++n)
                            RTC_UNROLL
                            for (int j = 0; j < 8; ++j) sh_red[n * 8 + j] = frag_c[m][n][j];
                    }
                    block_lds_sync();
                    if (sub_k == 0)
                    {
                        RTC_UNROLL
                        for (int n = 0; n < FN; ++n)
                            RTC_UNROLL
                            for (int j = 0; j < 8; ++j) frag_c[m][n][j] += sh_red[n * 8 + j];
                    }
                    block_lds_sync();
                }
            }
        }

        int lock_i = tiles_k - c_k - 1;
        int lock_d = c_k - c_k0 + 1;
        int* lock = &locks[c_n];

        rtc_barrier_acquire(lock, lock_i);

        bool first = lock_i == 0;
        bool last  = lock_i + lock_d == tiles_k;

        if (!sub_k)
        {
            RTC_UNROLL
            for (int m = 0; m < TILEBLOCKS_M; ++m)
            {
                const int row = m * 16 + c_row;
                if (row >= size_m) continue;
                rtc_half* rp = gl_c + row * size_n;
                if (!first)
                {
                    RTC_UNROLL
                    for (int n = 0; n < FN; ++n)
                    {
#if RTC_RDNA_WMMA_GFX12
                        const rtc_rdna_wmma::half8_t prev = __builtin_bit_cast(
                            rtc_rdna_wmma::half8_t, *(const u32x4_t*) (rp + out_col(n, 0)));
                        RTC_UNROLL
                        for (int j = 0; j < 8; ++j)
                            frag_c[m][n][j] += (float) prev[j];
#else
                        RTC_UNROLL
                        for (int j = 0; j < 8; ++j)
                            frag_c[m][n][j] += rtc_h_to_f(rp[out_col(n, j)]);
#endif
                    }
                }
                RTC_UNROLL
                for (int n = 0; n < FN; ++n)
                {
#if RTC_RDNA_WMMA_GFX12
                    rtc_half2 h0 = rtc_f2_to_h2(frag_c[m][n][0], frag_c[m][n][1]);
                    rtc_half2 h1 = rtc_f2_to_h2(frag_c[m][n][2], frag_c[m][n][3]);
                    rtc_half2 h2 = rtc_f2_to_h2(frag_c[m][n][4], frag_c[m][n][5]);
                    rtc_half2 h3 = rtc_f2_to_h2(frag_c[m][n][6], frag_c[m][n][7]);
                    u32x4_t v = { h0.raw, h1.raw, h2.raw, h3.raw };
                    *(u32x4_t*) (rp + out_col(n, 0)) = v;
#else
                    RTC_UNROLL
                    for (int j = 0; j < 8; ++j)
                        rp[out_col(n, j)] = rtc_f_to_h(frag_c[m][n][j]);
#endif
                }
            }
        }

        rtc_barrier_release(lock, lock_d, last);
        clear_frag_c();
    };

    RTC_UNROLL
    for (int s = 0; s < (BT_SETS_L == 2 ? DB : DB - 1); ++s) fetch_b(rb[s]);
    fetch_a_chunk();
    store_a_chunk(0);
    fetch_a_chunk();
    if constexpr (BT_SETS_L == 2) decode_b(rb[0], 0);
    clear_frag_c();

    constexpr int U0 = (DB > AG) ? DB : AG;
    constexpr int U = (U0 > 2) ? U0 : 2;
    static_assert(U % DB == 0 && U % AG == 0 && U % 2 == 0, "unroll");
    while (true)
    {
        RTC_UNROLL
        for (int s = 0; s < U; ++s)
        {
            if (s % AG == 0)
            {
                block_lds_sync();
                store_a_chunk(a_buf ^ 1);
                fetch_a_chunk();
            }
            rtc_rdna_wmma::FragB frag_b[FN];
            if constexpr (BT_SETS_L == 2)
            {
                wave_lds_sync();
                load_b_frags(frag_b, s % 2);
                fetch_b(rb[s % DB]);
                decode_b(rb[(s + 1) % DB], (s + 1) % 2);
            }
            else
            {
                fetch_b(rb[(s + DB - 1) % DB]);
                wave_lds_sync();
                decode_b(rb[s % DB], 0);
                wave_lds_sync();
                load_b_frags(frag_b, 0);
            }
            mma(frag_b, s % AG);
            if (s % AG == AG - 1) a_buf ^= 1;
            if ((c_k == tiles_k - 1) || (c_j == slice_len - 1)) [[unlikely]]
            {
                reduce(BT_SETS_L == 2 ? s % 2 : 0);
                if (c_j == slice_len - 1) goto done;
                c_j++;
                if (++c_k == tiles_k) { c_k = 0; c_n++; }
                c_k0 = c_k;
            }
            else
            {
                c_k++;
                c_j++;
            }
        }
    }
    done:;
}

}  // namespace rtc_moe_pipe

#endif  // RTC_ROCM
