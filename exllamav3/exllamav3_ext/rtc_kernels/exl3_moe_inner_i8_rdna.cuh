#pragma once

// Runtime-compiled (hipRTC) pipelined INT8 WMMA MoE GEMM mainloop for RDNA3/4.
// Zero system/HIP headers; matches rocm/quant/exl3_moe_inner_i8_rdna.cuh.

#include "rtc_types.cuh"

#if RTC_ROCM

#include "rtc_kernels/exl3_moe_inner_rdna.cuh"

namespace rtc_moe_pipe_i8 {

typedef int int32x2_t __attribute__((ext_vector_type(2)));
typedef int int32x4_t __attribute__((ext_vector_type(4)));
typedef int int32x8_t __attribute__((ext_vector_type(8)));

#if RTC_RDNA_WMMA_GFX12
struct FragA_i8 { int32x2_t data; };
struct FragB_i8 { int32x2_t data; };
#else
struct FragA_i8 { int32x4_t data; };
struct FragB_i8 { int32x4_t data; };
#endif

struct FragC_i32
{
    int32x8_t data;
    RTC_INLINE void clear()
    {
        RTC_UNROLL
        for (int i = 0; i < 8; ++i) ((int*) &data)[i] = 0;
    }
    RTC_INLINE int& operator[](int i) { return ((int*) &data)[i]; }
    RTC_INLINE const int& operator[](int i) const { return ((const int*) &data)[i]; }
};

#if RTC_RDNA_WMMA_EMU
RTC_INLINE int32x8_t emu_mma_i32_i8(int32x4_t x, int32x4_t y, int32x8_t c)
{
    const i8* yp = (const i8*) &y;
    const int* x_words = (const int*) &x;
    const int hi = (threadIdx.x >> 4) & 1;
    RTC_UNROLL
    for (int v = 0; v < 8; ++v)
    {
        const int src_lane = 2 * v + hi;
        int xr[4];
        RTC_UNROLL
        for (int j = 0; j < 4; ++j) xr[j] = rtc_shfl(x_words[j], src_lane);
        const i8* xp = (const i8*) xr;
        int s = 0;
        RTC_UNROLL
        for (int k = 0; k < 16; ++k) s += (int) xp[k] * (int) yp[k];
        c[v] += s;
    }
    return c;
}
#endif

RTC_INLINE void mma_sync_i8(FragC_i32& c, const FragA_i8& a, const FragB_i8& b)
{
#if RTC_RDNA_WMMA_GFX12
    c.data = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b.data, true, a.data, c.data, false);
#elif RTC_RDNA_WMMA_EMU
    c.data = emu_mma_i32_i8(b.data, a.data, c.data);
#else
    c.data = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b.data, true, a.data, c.data, false);
#endif
}

static constexpr float RECON_INT8_SCALE_MUL1 = 4.0f * (1774.0f / 262144.0f);

template <bool HI0, bool HI1>
RTC_INLINE u16 exl3_dq_pair_i8(u32 src0, u32 src1)
{
    u32 p0 = rtc_exl3_hmul16<0x83DCD12Du, 0u, HI0>(src0);
    u32 p1 = rtc_exl3_hmul16<0x83DCD12Du, 0u, HI1>(src1);
    int s0 = ((int) __builtin_amdgcn_sad_u8(p0, 0u, 0xFFFFFE03u)) >> 2;
    int s1 = ((int) __builtin_amdgcn_sad_u8(p1, 0u, 0xFFFFFE03u)) >> 2;
    return (u16) __builtin_amdgcn_perm((u32) s1, (u32) s0, 0x0c0c0400u);
}

struct Exl3I8PairDec
{
    template <bool HI0, bool HI1>
    static RTC_INLINE u16 decode(u32 src0, u32 src1)
    {
        return exl3_dq_pair_i8<HI0, HI1>(src0, src1);
    }
};

template <int bits>
RTC_INLINE void exl3_dq_tile_decode_i8
(
    const u32* raw,
    const RtcExl3LanePlan<bits>& lp,
    u16& p00, u16& p01, u16& p10, u16& p11
)
{
    rtc_exl3_dq_tile_decode_impl<bits, Exl3I8PairDec, u16>(raw, lp, p00, p01, p10, p11);
}

constexpr int BT_STRIDE = 16;
constexpr int BT_SETS   = 2;
constexpr int AG_I8     = 4;

template <int TILEBLOCKS_M, int TILESIZE_K, int TILESIZE_N>
RTC_INLINE constexpr int smem_bytes()
{
    constexpr int TILEBLOCKS_K = TILESIZE_K / 16;
    constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
    constexpr int NUM_WARPS = RTC_EXL3_GEMM_BASE_THREADS / 32;
    constexpr int FN = TILEBLOCKS_N / NUM_WARPS;
    constexpr int WARPS = NUM_WARPS * TILEBLOCKS_K;
    constexpr int bt_bytes = BT_SETS * WARPS * FN * 16 * BT_STRIDE;
    constexpr int a_bytes  = 2 * AG_I8 * (TILEBLOCKS_M * 16) * TILESIZE_K;
    return bt_bytes + a_bytes;
}

RTC_INLINE void quantize_row_inplace_wave(rtc_half* row_h, int cols, float local_amax, int lane)
{
    RTC_UNROLL
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = rtc_fmaxf(local_amax, rtc_shfl_xor(local_amax, d));

    const float row_scale = local_amax * (1.0f / 127.0f);
    const float inv_scale = (local_amax > 0.0f) ? (127.0f / local_amax) : 0.0f;

    i8* dst = (i8*) row_h;
    const int chunks = cols >> 7;
    for (int ch = 0; ch < chunks; ++ch)
    {
        rtc_half4 v = ((const rtc_half4*) (row_h + ch * 128))[lane];
        if (ch == 0) rtc_syncwarp();
        int q0 = rtc_float2int_rn(rtc_h2_lo_f(v.x) * inv_scale);
        int q1 = rtc_float2int_rn(rtc_h2_hi_f(v.x) * inv_scale);
        int q2 = rtc_float2int_rn(rtc_h2_lo_f(v.y) * inv_scale);
        int q3 = rtc_float2int_rn(rtc_h2_hi_f(v.y) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        u32 p01 = rtc_byte_perm((u32) q0, (u32) q1, 0x0040u);
        u32 p23 = rtc_byte_perm((u32) q2, (u32) q3, 0x0040u);
        ((u32*) (dst + ch * 128))[lane] = rtc_byte_perm(p01, p23, 0x5410u);
    }
    if (lane == 0)
        *(float*) (dst + cols) = row_scale;
}

template <int bits, int TILEBLOCKS_M, int TILESIZE_K, int TILESIZE_N>
RTC_INLINE void moe_gemm_pipe_i8
(
    const rtc_half* __restrict__ A_packed,
    const u16* __restrict__ B,
    rtc_half* __restrict__ C,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks
)
{
    constexpr int DB = (TILEBLOCKS_M >= 4 && RTC_EXL3_MOE_PIPE_DB > 2) ? 2 : RTC_EXL3_MOE_PIPE_DB;
    constexpr int AG = AG_I8;

    constexpr int TILEBLOCKS_K = TILESIZE_K / 16;
    constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
    constexpr int NUM_WARPS = RTC_EXL3_GEMM_BASE_THREADS / 32;
    constexpr int FN = TILEBLOCKS_N / NUM_WARPS;
    constexpr int BLK_BYTES = RtcExl3Width<bits>::tile_bytes;
    constexpr int SH_A_STRIDE = TILESIZE_K;
    constexpr int A_ROWS = TILEBLOCKS_M * 16;
    constexpr int A_VEC = TILESIZE_K / 16;
    constexpr int A_BUF = AG * A_ROWS * SH_A_STRIDE;
    constexpr int THREADS = RTC_EXL3_GEMM_BASE_THREADS * TILEBLOCKS_K;
    constexpr int WARPS = NUM_WARPS * TILEBLOCKS_K;
    constexpr int BT_WARP = FN * 16 * BT_STRIDE;
    constexpr int BT_SET = WARPS * BT_WARP;

    static_assert(TILESIZE_K == 32 && TILESIZE_N % 128 == 0, "Invalid kernel params");
    static_assert(TILEBLOCKS_N % NUM_WARPS == 0 && FN >= 1, "Invalid kernel params");
    static_assert(AG * A_ROWS * A_VEC <= THREADS, "A chunk must be <= 1 uint4/thread");
    static_assert(4 * RTC_EXL3_GEMM_BASE_THREADS * FN * 4 <= BT_SET, "half-frag sub_k reduction must fit BT_SET");
    static_assert(smem_bytes<TILEBLOCKS_M, TILESIZE_K, TILESIZE_N>() <= 32768, "LDS exceeds 32 KB");
    constexpr bool A_ALL = AG * A_ROWS * A_VEC == THREADS;

    extern __shared__ uint4 shared_raw[];
    i8* sh_bt = (i8*) shared_raw;
    i8* sh_a  = sh_bt + BT_SETS * BT_SET;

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
    const RtcExl3LanePlan<bits> lp = rtc_exl3_lane_plan<bits>(lane_id);
    u32 b_loff[R];
    RTC_UNROLL
    for (int i = 0; i < R; ++i) b_loff[i] = lp.off[i];

    const int u_sub_k   = rtc_exl3_uni(sub_k);
    const int u_warp_id = rtc_exl3_uni(warp_id);
    const u32 b_k_step = (u32) (blocks_n * TILEBLOCKS_K * BLK_BYTES);
    const u32 b_n_step = (u32) (TILEBLOCKS_N * BLK_BYTES);
    const rtc_exl3_g_char* b_origin = rtc_exl3_uni_ptr((rtc_exl3_g_char*) B)
        + (size_t) (u_sub_k * blocks_n + u_warp_id * FN) * BLK_BYTES;

    int bf_k = k0;
    int bf_n = n0;
    int bf_j = 0;
    u32 rb[DB][FN][R];

    auto fetch_b = [&] (u32 (&dst)[FN][R])
    {
        RTC_UNROLL
        for (int i = 0; i < R; ++i) rtc_exl3_opaque(b_loff[i]);
        const rtc_exl3_g_char* base = b_origin + (size_t) bf_k * b_k_step + (size_t) bf_n * b_n_step;
        RTC_UNROLL
        for (int n = 0; n < FN; ++n)
            RTC_UNROLL
            for (int i = 0; i < R; ++i)
                dst[n][i] = rtc_exl3_ld_g(base + n * BLK_BYTES, b_loff[i]);
        if (bf_j < slice_len - 1)
        {
            if (++bf_k == tiles_k) { bf_k = 0; bf_n++; }
        }
        bf_j++;
    };

    const int a_vec = threadIdx.x % A_VEC;
    const int a_row = (threadIdx.x / A_VEC) % A_ROWS;
    const int a_jj  = threadIdx.x / (A_VEC * A_ROWS);
    const int a_row_stride_bytes = 2 * size_k;
    const rtc_exl3_g_char* a_base = rtc_exl3_uni_ptr((rtc_exl3_g_char*) A_packed);
    u32 a_goff = (u32) ((a_row < size_m ? a_row : 0) * a_row_stride_bytes + a_vec * 16);
    auto a_swz = [] (int r) { return (r >> 2) & 1; };
    const int a_soff = (a_jj * A_ROWS + a_row) * SH_A_STRIDE + ((a_vec ^ a_swz(a_row)) << 4);
    int ac_k = k0;
    rtc_moe_pipe::u32x4_t a_reg;

    auto fetch_a_chunk = [&] ()
    {
        rtc_exl3_opaque(a_goff);
        int kk = ac_k + a_jj;
        while (kk >= tiles_k) kk -= tiles_k;
        if (A_ALL || threadIdx.x < AG * A_ROWS * A_VEC)
            a_reg = *(rtc_moe_pipe::g_u4*) (a_base + kk * TILESIZE_K + a_goff);
        ac_k += AG;
        while (ac_k >= tiles_k) ac_k -= tiles_k;
    };
    auto store_a_chunk = [&] (int buf)
    {
        if (A_ALL || threadIdx.x < AG * A_ROWS * A_VEC)
            *((rtc_moe_pipe::u32x4_t*) (sh_a + buf * A_BUF + a_soff)) = a_reg;
    };

    int c_k  = k0;
    int c_k0 = k0;
    int c_n  = n0;
    int c_j  = 0;
    int a_buf = 0;

    FragC_i32 frag_c[TILEBLOCKS_M][FN];
    auto clear_frag_c = [&] ()
    {
        RTC_UNROLL
        for (int m = 0; m < TILEBLOCKS_M; ++m)
            RTC_UNROLL
            for (int n = 0; n < FN; ++n)
                frag_c[m][n].clear();
    };

    i8* my_bt = sh_bt + gw * BT_WARP;
    const int bt_row = (lane_id % 4) * 2;
    const int bt_col = (lane_id >> 3) * 2 + ((lane_id >> 2) & 1);
    const int st_00 = (bt_col    ) * BT_STRIDE + bt_row;
    const int st_08 = (bt_col    ) * BT_STRIDE + bt_row + 8;
    const int st_80 = (bt_col + 8) * BT_STRIDE + bt_row;
    const int st_88 = (bt_col + 8) * BT_STRIDE + bt_row + 8;
#if RTC_RDNA_WMMA_GFX12
    const int ld_b_off = c_row * BT_STRIDE + ((lane_id & 16) >> 1);
#else
    const int ld_b_off = c_row * BT_STRIDE;
#endif

    auto decode_b = [&] (const u32 (&qb)[FN][R], int par)
    {
        RTC_UNROLL
        for (int n = 0; n < FN; ++n)
        {
            u16 p00, p01, p10, p11;
            exl3_dq_tile_decode_i8<bits>(qb[n], lp, p00, p01, p10, p11);
            i8* bt = my_bt + par * BT_SET + n * 16 * BT_STRIDE;
            *(u16*) (bt + st_00) = p00;
            *(u16*) (bt + st_08) = p01;
            *(u16*) (bt + st_80) = p10;
            *(u16*) (bt + st_88) = p11;
        }
    };

    auto load_b_frags = [&] (FragB_i8 (&frag_b)[FN], int par)
    {
        RTC_UNROLL
        for (int n = 0; n < FN; ++n)
        {
            const i8* bt = my_bt + par * BT_SET + n * 16 * BT_STRIDE;
#if RTC_RDNA_WMMA_GFX12
            frag_b[n].data = *(const int32x2_t*) (bt + ld_b_off);
#else
            frag_b[n].data = *(const int32x4_t*) (bt + ld_b_off);
#endif
        }
    };

    auto mma = [&] (const FragB_i8 (&frag_b)[FN], int a_slot)
    {
        const i8* a_tile = sh_a + a_buf * A_BUF + a_slot * A_ROWS * SH_A_STRIDE;
        RTC_UNROLL
        for (int m = 0; m < TILEBLOCKS_M; ++m)
        {
            FragA_i8 frag_a;
            const int r = m * 16 + c_row;
            const i8* a_row_p = a_tile + r * SH_A_STRIDE;
            const int a_off = (sub_k ^ a_swz(r)) << 4;
#if RTC_RDNA_WMMA_GFX12
            frag_a.data = *(const int32x2_t*) (a_row_p + a_off + ((lane_id & 16) >> 1));
#else
            frag_a.data = *(const int32x4_t*) (a_row_p + a_off);
#endif
            RTC_UNROLL
            for (int n = 0; n < FN; ++n)
                mma_sync_i8(frag_c[m][n], frag_a, frag_b[n]);
        }
    };

    auto out_col = [&] (int n, int j)
    {
        return (warp_id * FN + n) * 16 + rtc_rdna_wmma::frag_c_col(lane_id, j);
    };

    const i8* a_base_i8 = (const i8*) A_packed;

    auto reduce = [&] (int par)
    {
        rtc_half* gl_c = C + c_n * TILESIZE_N;

        if constexpr (TILEBLOCKS_K > 1)
        {
            i32* sh_c = (i32*) (sh_bt + par * BT_SET);
            rtc_moe_pipe::block_lds_sync();
            RTC_UNROLL
            for (int m = 0; m < TILEBLOCKS_M; ++m)
            {
                RTC_UNROLL
                for (int half_j = 0; half_j < 2; ++half_j)
                {
                    i32* sh_red = sh_c + 4 * FN * t;
                    if (sub_k == 1)
                    {
                        RTC_UNROLL
                        for (int n = 0; n < FN; ++n)
                            RTC_UNROLL
                            for (int j = 0; j < 4; ++j)
                                sh_red[n * 4 + j] = frag_c[m][n][half_j * 4 + j];
                    }
                    rtc_moe_pipe::block_lds_sync();
                    if (sub_k == 0)
                    {
                        RTC_UNROLL
                        for (int n = 0; n < FN; ++n)
                            RTC_UNROLL
                            for (int j = 0; j < 4; ++j)
                                frag_c[m][n][half_j * 4 + j] += sh_red[n * 4 + j];
                    }
                    rtc_moe_pipe::block_lds_sync();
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
                const float sc = (*(const float*) (a_base_i8 + (size_t) row * a_row_stride_bytes + size_k)) * RECON_INT8_SCALE_MUL1;
                rtc_half* rp = gl_c + row * size_n;
                if (first)
                {
                    RTC_UNROLL
                    for (int n = 0; n < FN; ++n)
                    {
#if RTC_RDNA_WMMA_GFX12
                        rtc_half* dst = rp + out_col(n, 0);
                        rtc_half2 h0 = rtc_f2_to_h2((float) frag_c[m][n][0] * sc, (float) frag_c[m][n][1] * sc);
                        rtc_half2 h1 = rtc_f2_to_h2((float) frag_c[m][n][2] * sc, (float) frag_c[m][n][3] * sc);
                        rtc_half2 h2 = rtc_f2_to_h2((float) frag_c[m][n][4] * sc, (float) frag_c[m][n][5] * sc);
                        rtc_half2 h3 = rtc_f2_to_h2((float) frag_c[m][n][6] * sc, (float) frag_c[m][n][7] * sc);
                        rtc_moe_pipe::u32x4_t v = { h0.raw, h1.raw, h2.raw, h3.raw };
                        *(rtc_moe_pipe::u32x4_t*) dst = v;
#else
                        RTC_UNROLL
                        for (int j = 0; j < 8; ++j)
                            rp[out_col(n, j)] = rtc_f_to_h((float) frag_c[m][n][j] * sc);
#endif
                    }
                }
                else
                {
                    RTC_UNROLL
                    for (int n = 0; n < FN; ++n)
                    {
#if RTC_RDNA_WMMA_GFX12
                        rtc_half* dst = rp + out_col(n, 0);
                        const rtc_rdna_wmma::half8_t prev = __builtin_bit_cast(
                            rtc_rdna_wmma::half8_t, *(const rtc_moe_pipe::u32x4_t*) dst);
                        rtc_half2 h0 = rtc_f2_to_h2((float) prev[0] + (float) frag_c[m][n][0] * sc,
                                                    (float) prev[1] + (float) frag_c[m][n][1] * sc);
                        rtc_half2 h1 = rtc_f2_to_h2((float) prev[2] + (float) frag_c[m][n][2] * sc,
                                                    (float) prev[3] + (float) frag_c[m][n][3] * sc);
                        rtc_half2 h2 = rtc_f2_to_h2((float) prev[4] + (float) frag_c[m][n][4] * sc,
                                                    (float) prev[5] + (float) frag_c[m][n][5] * sc);
                        rtc_half2 h3 = rtc_f2_to_h2((float) prev[6] + (float) frag_c[m][n][6] * sc,
                                                    (float) prev[7] + (float) frag_c[m][n][7] * sc);
                        rtc_moe_pipe::u32x4_t v = { h0.raw, h1.raw, h2.raw, h3.raw };
                        *(rtc_moe_pipe::u32x4_t*) dst = v;
#else
                        RTC_UNROLL
                        for (int j = 0; j < 8; ++j)
                        {
                            int col = out_col(n, j);
                            rp[col] = rtc_f_to_h(rtc_h_to_f(rp[col]) + (float) frag_c[m][n][j] * sc);
                        }
#endif
                    }
                }
            }
        }

        rtc_barrier_release(lock, lock_d, last);
        clear_frag_c();
    };

    RTC_UNROLL
    for (int s = 0; s < DB; ++s) fetch_b(rb[s]);
    fetch_a_chunk();
    store_a_chunk(0);
    fetch_a_chunk();
    decode_b(rb[0], 0);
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
                rtc_moe_pipe::block_lds_sync();
                store_a_chunk(a_buf ^ 1);
                fetch_a_chunk();
            }
            FragB_i8 frag_b[FN];
            rtc_moe_pipe::wave_lds_sync();
            load_b_frags(frag_b, s % 2);
            fetch_b(rb[s % DB]);
            decode_b(rb[(s + 1) % DB], (s + 1) % 2);
            mma(frag_b, s % AG);
            if (s % AG == AG - 1) a_buf ^= 1;
            if ((c_k == tiles_k - 1) || (c_j == slice_len - 1)) [[unlikely]]
            {
                reduce(s % 2);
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

}  // namespace rtc_moe_pipe_i8

#endif  // RTC_ROCM
