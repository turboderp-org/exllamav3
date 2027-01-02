#pragma once

// Self-contained RDNA GEMV / multi-row GEMV / multi-matrix GEMV device core for hipRTC.
// Zero system/HIP headers; mirrors rocm/quant/exl3_gemv_{kernel,tiles}_rdna.cuh.

#include "rtc_types.cuh"

#if RTC_ROCM

#include "rtc_rdna_tiles.cuh"
#include "rtc_moe_coop_params.cuh"

#define RTC_EXL3_GEMV_SH_STRIDE     18
#define RTC_EXL3_GEMV_SH_QUANT_U16  (16 * 8)

#define RTC_EXL3_GEMV_CORE_DIRECT   0
#define RTC_EXL3_GEMV_CORE_LDS      1
#define RTC_EXL3_GEMV_CORE_TILES    2
#define RTC_EXL3_GEMV_TILES_TMAX    2

#define RTC_EXL3_GEMV_SEG_COUNTERS  1024
#define RTC_EXL3_MGEMV_SEG_COUNTERS (128 * 256)
#define RTC_EXL3_MGEMV_RED_COUNTERS 1024
#define RTC_EXL3_MOE_FOLD_MAX_B     64

// Parameter blocks -- ABI-identical to host Exl3GemvGraphParams, Exl3MgemvParams, Exl3GemvMrParams.
struct RtcExl3GemvGraphParams
{
    const u16* B;
    void* C;
    rtc_half* A_had;
    const rtc_half* svh;
    int seg_counters[RTC_EXL3_GEMV_SEG_COUNTERS];
};

struct RtcExl3MgemvParams
{
    void* C;
    const i64* indices;
    const rtc_half* weights;
    int seg_counters[RTC_EXL3_MGEMV_SEG_COUNTERS];
    int red_counters[RTC_EXL3_MGEMV_RED_COUNTERS];
};

struct RtcExl3GemvMrParams
{
    const u16* B;
    void* C;
    rtc_half* A_had;
    const rtc_half* svh;
    void* Cm;
    const i64* indices;
    const rtc_half* weights;
    void* conv_state;
    const int* conv_slots;
    int seg_counters[RTC_EXL3_MGEMV_SEG_COUNTERS];
    int red_counters[RTC_EXL3_MGEMV_RED_COUNTERS];
    int moe_num_groups;
    int moe_active_slots;
    u64 moe_active_mask;
    int moe_group_expert[64];
    int moe_group_count[64];
    int moe_group_slots[64][8];
    float fold_gate[RTC_EXL3_MOE_FOLD_MAX_B];
    int fold_red_target;
};

// v_dot2_f32_f16 with automatic scalar FMA fallback on targets without fdot2 (gfx1010)
RTC_INLINE float rtc_exl3_fdot2(rtc_half2 a, rtc_half2 b, float c)
{
    rtc_f16x2_v av = _rtc_to_v2(a);
    rtc_f16x2_v bv = _rtc_to_v2(b);
#if !defined(EXL3_FORCE_SCALAR_DOT)
    if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_fdot2))
        return __builtin_amdgcn_fdot2(av, bv, c, false);
#endif
    return fmaf((float) av.x, (float) bv.x, fmaf((float) av.y, (float) bv.y, c));
}

typedef __attribute__((address_space(3))) const u32  rtc_exl3_l_u32;
typedef __attribute__((address_space(3))) const char rtc_exl3_l_char;

RTC_INLINE u32 rtc_exl3_ld_l(const char* base, u32 off)
{
    return *(rtc_exl3_l_u32*) ((rtc_exl3_l_char*) base + off);
}

// =============================================================================
// Per-architecture tile shape (U = k-tiles in flight, T = adjacent N-tiles/wave)
// =============================================================================

#ifndef EXL3_HALF_U_T2
    #define EXL3_HALF_U_T2 2
#endif
#ifndef EXL3_HALF_U_T1
    #define EXL3_HALF_U_T1 4
#endif

template <int KA, int M, int T>
RTC_INLINE constexpr int rtc_exl3_tiles_u_half_splitk()
{
    if constexpr (M >= 8) return 1;
    if constexpr (M >= 4) return 2 < EXL3_HALF_U_T2 ? 2 : EXL3_HALF_U_T2;
    if constexpr (T >= 2) return EXL3_HALF_U_T2;
    return EXL3_HALF_U_T1;
}

template <int bits, int M, int T>
RTC_INLINE constexpr int rtc_exl3_tiles_u_splitk()
{
    if constexpr (RtcExl3Width<bits>::half) return rtc_exl3_tiles_u_half_splitk<RtcExl3Width<bits>::ka, M, T>();
    if constexpr (M >= 8) return 1;
    if constexpr (T >= 2) return (bits <= 3) ? 2 : 1;
    return (bits <= 3) ? 4 : (bits <= 6 ? 2 : 1);
}

template <int bits>
RTC_INLINE constexpr int rtc_exl3_tiles_u_single()
{
    if constexpr (RtcExl3Width<bits>::half) return 4;
    return (bits <= 3) ? 4 : (bits == 4 ? 2 : (bits <= 6 ? 4 : 1));
}

// =============================================================================
// Fast "tiles" dot core (exact integer hash + sad_u8 + uniform SGPR addressing)
// =============================================================================

template <int bits, int cb, int M, bool A_LDS, int U, int T>
RTC_INLINE void rtc_exl3_tiles_step
(
    const char* A_c,
    const u32* a_row,
    rtc_exl3_g_char* b_c,
    const u32 b_stride,
    u32* off,
    u32& a_off,
    const RtcExl3LanePlan<bits>& lp,
    float* accA,
    float* accB
)
{
    constexpr int R = RtcExl3LanePlan<bits>::R;
    constexpr int tile_bytes = RtcExl3Width<bits>::tile_bytes;
    RTC_UNROLL
    for (int i = 0; i < R; ++i) rtc_exl3_opaque(off[i]);
    rtc_exl3_opaque(a_off);

    u32 raw[U][T][R];
    u32 w01[U][M], w89[U][M];
    RTC_UNROLL
    for (int u = 0; u < U; ++u)
        RTC_UNROLL
        for (int t = 0; t < T; ++t)
            RTC_UNROLL
            for (int i = 0; i < R; ++i)
                raw[u][t][i] = rtc_exl3_ld_g(b_c + (u64) u * b_stride + t * tile_bytes, off[i]);
    RTC_UNROLL
    for (int u = 0; u < U; ++u)
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            const char* a = A_c + a_row[r] + u * 32;
            if constexpr (A_LDS)
            {
                w01[u][r] = rtc_exl3_ld_l(a, a_off);
                w89[u][r] = rtc_exl3_ld_l(a + 16, a_off);
            }
            else
            {
                w01[u][r] = rtc_exl3_ld_g((rtc_exl3_g_char*) a, a_off);
                w89[u][r] = rtc_exl3_ld_g((rtc_exl3_g_char*) a + 16, a_off);
            }
        }
    RTC_UNROLL
    for (int u = 0; u < U; ++u)
        RTC_UNROLL
        for (int t = 0; t < T; ++t)
        {
            RtcFragB frag0, frag1;
            rtc_exl3_dq_tile_decode<bits, cb>(raw[u][t], lp, frag0, frag1);
            RTC_UNROLL
            for (int r = 0; r < M; ++r)
            {
                rtc_half2 a01 = rtc_h2_from_u32(w01[u][r]);
                rtc_half2 a89 = rtc_h2_from_u32(w89[u][r]);
                float& aA = accA[t * M + r];
                float& aB = accB[t * M + r];
                aA = rtc_exl3_fdot2(a01, frag0[0], aA);
                aA = rtc_exl3_fdot2(a89, frag0[1], aA);
                aB = rtc_exl3_fdot2(a01, frag1[0], aB);
                aB = rtc_exl3_fdot2(a89, frag1[1], aB);
            }
        }
}

template <int bits, int cb, int M, bool A_LDS, int U = 1, int T = 1>
RTC_INLINE void rtc_exl3_gemv_dot_tile_tiles
(
    const rtc_half* __restrict__ A,
    const int lda,
    const u16* __restrict__ B,
    const int n_tiles,
    const int tile_n,
    const int lane,
    const int kb_begin,
    const int kb_end,
    float* out,
    const int rows_valid = M
)
{
    A = rtc_exl3_uni_ptr(A);
    B = rtc_exl3_uni_ptr(B);
    const int n_tiles_u = rtc_exl3_uni(n_tiles);
    const int tile_n_u = rtc_exl3_uni(tile_n);
    const int kb_begin_u = rtc_exl3_uni(kb_begin);
    const int kb_end_u = rtc_exl3_uni(kb_end);
    const int lda_u = rtc_exl3_uni(lda);

    constexpr int tile_bytes = RtcExl3Width<bits>::tile_bytes;
    const RtcExl3LanePlan<bits> lp = rtc_exl3_lane_plan<bits>(lane);
    constexpr int R = RtcExl3LanePlan<bits>::R;
    u32 off[R];
    RTC_UNROLL
    for (int i = 0; i < R; ++i) off[i] = lp.off[i];
    u32 a_off = (u32) (lane & 3) * 4u;

    float accA[T * M], accB[T * M];
    RTC_UNROLL
    for (int r = 0; r < T * M; ++r) { accA[r] = 0.0f; accB[r] = 0.0f; }

    const u32 b_stride = (u32) n_tiles_u * tile_bytes;
    rtc_exl3_g_char* b_c = (rtc_exl3_g_char*) (const char*) B + ((u64) kb_begin_u * n_tiles_u + tile_n_u) * tile_bytes;
    const char* a_c = (const char*) (A + kb_begin_u * 16);
    const int lda_b = lda_u * 2;
    const int row_last = rtc_exl3_uni(rows_valid) - 1;
    u32 a_row[M];
    RTC_UNROLL
    for (int r = 0; r < M; ++r) a_row[r] = (u32) ((r < row_last ? r : row_last) * lda_b);

    int k = kb_begin_u;
    if constexpr (U > 1)
    {
        for (; k + U <= kb_end_u; k += U)
        {
            rtc_exl3_tiles_step<bits, cb, M, A_LDS, U, T>(a_c, a_row, b_c, b_stride, off, a_off, lp, accA, accB);
            b_c += (u64) U * b_stride;
            a_c += U * 32;
        }
    }
    for (; k < kb_end_u; ++k)
    {
        rtc_exl3_tiles_step<bits, cb, M, A_LDS, 1, T>(a_c, a_row, b_c, b_stride, off, a_off, lp, accA, accB);
        b_c += b_stride;
        a_c += 32;
    }

    RTC_UNROLL
    for (int r = 0; r < T * M; ++r)
    {
        accA[r] += rtc_shfl_xor(accA[r], 1);
        accA[r] += rtc_shfl_xor(accA[r], 2);
        accB[r] += rtc_shfl_xor(accB[r], 1);
        accB[r] += rtc_shfl_xor(accB[r], 2);
        float vA = rtc_shfl(accA[r], (lane & 7) * 4);
        float vB = rtc_shfl(accB[r], (lane & 7) * 4);
        out[r] = (lane & 8) ? vB : vA;
    }
}

// =============================================================================
// LDS unswizzle core (EXL3_GEMV_LDS=1 fallback)
// =============================================================================

template <int bits, int cb>
RTC_INLINE float rtc_exl3_gemv_dot_tile
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    const int size_k,
    const int n_tiles,
    const int tile_n,
    const int lane,
    rtc_half* my_sh_b,
    u16* my_sh_b_quant,
    const int kb_begin,
    const int kb_end
)
{
    (void) size_k;
    constexpr int SH_STRIDE = RTC_EXL3_GEMV_SH_STRIDE;
    constexpr int tile_elements = 16 * bits;
    const RtcDqLaneMeta<bits, false> dq_meta(lane);

    float accum = 0.0f;

    for (int k_tile = kb_begin; k_tile < kb_end; ++k_tile)
    {
        const int k_offset = k_tile * 16;
        const u16* gl_b = B + ((u64) k_tile * n_tiles + tile_n) * tile_elements;

        RTC_UNROLL
        for (int i = lane; i < tile_elements; i += 32)
            my_sh_b_quant[i] = gl_b[i];

        rtc_syncwarp();

        const u32* b_quant = (const u32*) my_sh_b_quant;
        RtcFragB frag0, frag1;
        rtc_dq_dispatch_pre<bits, cb, false>(b_quant, dq_meta, frag0, frag1);

        rtc_half2 n0 = rtc_h2_from_u32(rtc_shfl_down(frag0[0].raw, 4));
        rtc_half2 n1 = rtc_h2_from_u32(rtc_shfl_down(frag0[1].raw, 4));
        rtc_half2 n2 = rtc_h2_from_u32(rtc_shfl_down(frag1[0].raw, 4));
        rtc_half2 n3 = rtc_h2_from_u32(rtc_shfl_down(frag1[1].raw, 4));

        if (!(lane & 4))
        {
            const int r0 = (lane % 4) * 2;
            const int r1 = r0 + 1;
            const int r2 = r0 + 8;
            const int r3 = r0 + 9;
            const int c0 = (lane / 8) * 2;
            const int c1 = c0 + 8;

            #define RTC_B_IDX(row, col) ((row) * SH_STRIDE + (col))
            my_sh_b[RTC_B_IDX(r0, c0)]     = rtc_h2_lo(frag0[0]);
            my_sh_b[RTC_B_IDX(r0, c0 + 1)] = rtc_h2_lo(n0);
            my_sh_b[RTC_B_IDX(r1, c0)]     = rtc_h2_hi(frag0[0]);
            my_sh_b[RTC_B_IDX(r1, c0 + 1)] = rtc_h2_hi(n0);

            my_sh_b[RTC_B_IDX(r2, c0)]     = rtc_h2_lo(frag0[1]);
            my_sh_b[RTC_B_IDX(r2, c0 + 1)] = rtc_h2_lo(n1);
            my_sh_b[RTC_B_IDX(r3, c0)]     = rtc_h2_hi(frag0[1]);
            my_sh_b[RTC_B_IDX(r3, c0 + 1)] = rtc_h2_hi(n1);

            my_sh_b[RTC_B_IDX(r0, c1)]     = rtc_h2_lo(frag1[0]);
            my_sh_b[RTC_B_IDX(r0, c1 + 1)] = rtc_h2_lo(n2);
            my_sh_b[RTC_B_IDX(r1, c1)]     = rtc_h2_hi(frag1[0]);
            my_sh_b[RTC_B_IDX(r1, c1 + 1)] = rtc_h2_hi(n2);

            my_sh_b[RTC_B_IDX(r2, c1)]     = rtc_h2_lo(frag1[1]);
            my_sh_b[RTC_B_IDX(r2, c1 + 1)] = rtc_h2_lo(n3);
            my_sh_b[RTC_B_IDX(r3, c1)]     = rtc_h2_hi(frag1[1]);
            my_sh_b[RTC_B_IDX(r3, c1 + 1)] = rtc_h2_hi(n3);
            #undef RTC_B_IDX
        }

        rtc_syncwarp();

        if (lane < 16)
        {
            RTC_UNROLL
            for (int k = 0; k < 16; k += 2)
            {
                rtc_half2 a2 = *(const rtc_half2*) (A + k_offset + k);
                rtc_half2 b2 = rtc_h2_pack(my_sh_b[k * SH_STRIDE + lane],
                                           my_sh_b[(k + 1) * SH_STRIDE + lane]);
                accum = rtc_exl3_fdot2(a2, b2, accum);
            }
        }

        rtc_syncwarp();
    }

    return accum;
}

// =============================================================================
// Barrier-free direct dot core (EXL3_ROCM_GEMV_TILES=0 fallback)
// =============================================================================

template <int bits, int cb>
RTC_INLINE float rtc_exl3_gemv_dot_tile_direct
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    const int n_tiles,
    const int tile_n,
    const int lane,
    const int kb_begin,
    const int kb_end
)
{
    constexpr int tile_elements = 16 * bits;
    const RtcDqLaneMeta<bits, false> dq_meta(lane);
    const int r0 = (lane & 3) * 2;

    float accA = 0.0f;
    float accB = 0.0f;

    for (int k_tile = kb_begin; k_tile < kb_end; ++k_tile)
    {
        const u32* b_ptr = (const u32*) (B + ((u64) k_tile * n_tiles + tile_n) * tile_elements);

        RtcFragB frag0, frag1;
        rtc_dq_dispatch_pre<bits, cb, false>(b_ptr, dq_meta, frag0, frag1);

        const rtc_half2* a2 = (const rtc_half2*) (A + k_tile * 16);
        rtc_half2 a01 = a2[r0 >> 1];
        rtc_half2 a89 = a2[(r0 >> 1) + 4];

        accA = rtc_exl3_fdot2(a01, frag0[0], accA);
        accA = rtc_exl3_fdot2(a89, frag0[1], accA);
        accB = rtc_exl3_fdot2(a01, frag1[0], accB);
        accB = rtc_exl3_fdot2(a89, frag1[1], accB);
    }

    accA += rtc_shfl_xor(accA, 1);
    accA += rtc_shfl_xor(accA, 2);
    accB += rtc_shfl_xor(accB, 1);
    accB += rtc_shfl_xor(accB, 2);

    float vA = rtc_shfl(accA, (lane & 7) * 4);
    float vB = rtc_shfl(accB, (lane & 7) * 4);
    return (lane & 8) ? vB : vA;
}

template <int bits, int cb, bool A_LDS, bool SINGLE>
RTC_INLINE float rtc_exl3_gemv_dot_tile_sel
(
    const int core,
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    const int size_k,
    const int n_tiles,
    const int tile_n,
    const int lane,
    rtc_half* my_sh_b,
    u16* my_sh_b_quant,
    const int kb_begin,
    const int kb_end
)
{
    if (core == RTC_EXL3_GEMV_CORE_TILES)
    {
        constexpr int U = SINGLE ? rtc_exl3_tiles_u_single<bits>() : rtc_exl3_tiles_u_splitk<bits, 1, 1>();
        float o[1];
        rtc_exl3_gemv_dot_tile_tiles<bits, cb, 1, A_LDS, U, 1>(A, 0, B, n_tiles, tile_n, lane, kb_begin, kb_end, o);
        return o[0];
    }
    if (core == RTC_EXL3_GEMV_CORE_LDS)
        return rtc_exl3_gemv_dot_tile<bits, cb>(A, B, size_k, n_tiles, tile_n, lane, my_sh_b, my_sh_b_quant, kb_begin, kb_end);
    return rtc_exl3_gemv_dot_tile_direct<bits, cb>(A, B, n_tiles, tile_n, lane, kb_begin, kb_end);
}

// =============================================================================
// Split-K wrapper over T adjacent N-tiles and M rows
// =============================================================================

template <int bits, int cb, int WARPS_PER_BLOCK, int M, bool A_LDS, int T, typename OldCore>
RTC_INLINE void rtc_exl3_gemv_dot_tile_splitk_t
(
    const int core,
    const int tpb,
    const rtc_half* __restrict__ A,
    const int lda,
    const u16* __restrict__ B,
    const int size_k,
    const int n_tiles,
    const int tile_n0,
    const int warp_id,
    const int lane,
    float* sh_red,
    float* out,
    OldCore old,
    const int rows_valid = M
)
{
    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int kb0 = rtc_exl3_uni(warp_id) * chunk;
    const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;

    float acc[T * M];
    RTC_UNROLL
    for (int i = 0; i < T * M; ++i) acc[i] = 0.0f;
    if (kb0 < kb1)
    {
        if (core == RTC_EXL3_GEMV_CORE_TILES)
        {
            if (T > 1 && tpb == T)
                rtc_exl3_gemv_dot_tile_tiles<bits, cb, M, A_LDS, rtc_exl3_tiles_u_splitk<bits, M, T>(), T>
                    (A, lda, B, n_tiles, tile_n0, lane, kb0, kb1, acc, rows_valid);
            else
                rtc_exl3_gemv_dot_tile_tiles<bits, cb, M, A_LDS, rtc_exl3_tiles_u_splitk<bits, M, 1>(), 1>
                    (A, lda, B, n_tiles, tile_n0, lane, kb0, kb1, acc, rows_valid);
        }
        else
        {
            for (int t = 0; t < tpb; ++t)
                old(tile_n0 + t, kb0, kb1, acc + t * M);
        }
    }

    if (lane < 16)
    {
        RTC_UNROLL
        for (int i = 0; i < T * M; ++i)
            if (i < tpb * M) sh_red[(warp_id * T * M + i) * 16 + lane] = acc[i];
    }
    __syncthreads();

    if (warp_id == 0 && lane < 16)
    {
        RTC_UNROLL
        for (int i = 0; i < T * M; ++i)
        {
            if (i >= tpb * M) break;
            float total = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < WARPS_PER_BLOCK; ++w)
                total += sh_red[(w * T * M + i) * 16 + lane];
            out[i] = total;
        }
    }
}

template <int bits, int cb, int WARPS_PER_BLOCK, bool A_LDS = false>
RTC_INLINE float rtc_exl3_gemv_dot_tile_splitk
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    const int size_k,
    const int n_tiles,
    const int tile_n,
    const int warp_id,
    const int lane,
    rtc_half* my_sh_b,
    u16* my_sh_b_quant,
    float* sh_red,
    const int core
)
{
    float total[1] = {0.0f};
    rtc_exl3_gemv_dot_tile_splitk_t<bits, cb, WARPS_PER_BLOCK, 1, A_LDS, 1>
    (
        core, 1, A, 0, B, size_k, n_tiles, tile_n, warp_id, lane, sh_red, total,
        [&](int tn, int k0, int k1, float* o)
        {
            o[0] = (core == RTC_EXL3_GEMV_CORE_LDS)
                ? rtc_exl3_gemv_dot_tile<bits, cb>(A, B, size_k, n_tiles, tn, lane, my_sh_b, my_sh_b_quant, k0, k1)
                : rtc_exl3_gemv_dot_tile_direct<bits, cb>(A, B, n_tiles, tn, lane, k0, k1);
        }
    );
    return total[0];
}

// =============================================================================
// Slot resolution for multi-matrix / MoE paths
// =============================================================================

RTC_INLINE int rtc_exl3_mgemv_mat_index
(
    const i64* __restrict__ indices,
    int j,
    int bszm,
    int min_index,
    int max_index,
    int* orig_pos
)
{
    if (!indices)
    {
        *orig_pos = j;
        return j;
    }
    if (min_index < 0)
    {
        *orig_pos = j;
        return (int) indices[j];
    }
    int seen = 0;
    for (int i = 0; i < bszm; ++i)
    {
        int idx = (int) indices[i];
        if (idx >= min_index && idx < max_index)
        {
            if (seen == j)
            {
                *orig_pos = i;
                return idx - min_index;
            }
            seen++;
        }
    }
    return -1;
}

RTC_INLINE int rtc_exl3_mgemv_packed_count
(
    const i64* __restrict__ indices,
    int bszm,
    int min_index,
    int max_index
)
{
    if (!indices || min_index < 0) return bszm;
    int seen = 0;
    for (int i = 0; i < bszm; ++i)
    {
        int idx = (int) indices[i];
        if (idx >= min_index && idx < max_index) seen++;
    }
    return seen;
}

// =============================================================================
// 128-point Hadamard prologue & fused epilogue helpers
// =============================================================================

RTC_INLINE rtc_half2 rtc_exl3_pin_h2(rtc_half2 h)
{
    u32 u = h.raw;
    asm volatile ("" : "+v"(u));
    return rtc_h2_from_u32(u);
}

RTC_INLINE void rtc_exl3_gemv_had_in_128
(
    const rtc_half* __restrict__ input_ptr,
    rtc_half* output_ptr,
    const rtc_half* __restrict__ scale,
    const int lane
)
{
    rtc_half4 v = ((const rtc_half4*) input_ptr)[lane];
    rtc_half4 scales = ((const rtc_half4*) scale)[lane];
    v.x = rtc_exl3_pin_h2(rtc_h2_mul(v.x, scales.x));
    v.y = rtc_exl3_pin_h2(rtc_h2_mul(v.y, scales.y));

    float v0 = rtc_h2_lo_f(v.x);
    float v1 = rtc_h2_hi_f(v.x);
    float v2 = rtc_h2_lo_f(v.y);
    float v3 = rtc_h2_hi_f(v.y);
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane);
    const float r_scale = 0.088388347648f;  // 1/sqrt(128)
    v.x = rtc_f2_to_h2(h0 * r_scale, h1 * r_scale);
    v.y = rtc_f2_to_h2(h2 * r_scale, h3 * r_scale);

    ((rtc_half4*) output_ptr)[lane] = v;
}

template <int WARPS_PER_BLOCK>
RTC_INLINE void rtc_exl3_gemv_rotate_in
(
    const rtc_half* __restrict__ A_j,
    const rtc_half* __restrict__ suh,
    rtc_half* sh_a,
    const int size_k,
    const int warp_id,
    const int lane
)
{
    const int k_segs = size_k / 128;
    for (int seg = warp_id; seg < k_segs; seg += WARPS_PER_BLOCK)
        rtc_exl3_gemv_had_in_128(A_j + seg * 128, sh_a + seg * 128, suh + seg * 128, lane);
}

RTC_INLINE void rtc_exl3_gemv_had_out_128_h
(
    rtc_half* io,
    const rtc_half* __restrict__ scale,
    const float r_scale,
    const int lane
)
{
    rtc_half4 v = ((const rtc_half4*) io)[lane];
    float v0 = rtc_h2_lo_f(v.x);
    float v1 = rtc_h2_hi_f(v.x);
    float v2 = rtc_h2_lo_f(v.y);
    float v3 = rtc_h2_hi_f(v.y);
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane);
    v.x = rtc_f2_to_h2(h0 * r_scale, h1 * r_scale);
    v.y = rtc_f2_to_h2(h2 * r_scale, h3 * r_scale);

    rtc_half4 scales = ((const rtc_half4*) scale)[lane];
    v.x = rtc_h2_mul(v.x, scales.x);
    v.y = rtc_h2_mul(v.y, scales.y);

    ((rtc_half4*) io)[lane] = v;
}

RTC_INLINE float4 rtc_exl3_gemv_had_out_128_f_reg
(
    const float* __restrict__ io,
    const rtc_half* __restrict__ scale,
    const float r_scale,
    const int lane
)
{
    float4 v = ((const float4*) io)[lane];
    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;

    rtc_shuffle_had_f4x32(v.x, v.y, v.z, v.w, lane);
    v.x *= r_scale;
    v.y *= r_scale;
    v.z *= r_scale;
    v.w *= r_scale;

    rtc_half4 scales = ((const rtc_half4*) scale)[lane];
    v.x *= rtc_h2_lo_f(scales.x);
    v.y *= rtc_h2_hi_f(scales.x);
    v.z *= rtc_h2_lo_f(scales.y);
    v.w *= rtc_h2_hi_f(scales.y);
    return v;
}

RTC_INLINE void rtc_exl3_gemv_had_out_128_f
(
    float* io,
    const rtc_half* __restrict__ scale,
    const float r_scale,
    const int lane
)
{
    ((float4*) io)[lane] = rtc_exl3_gemv_had_out_128_f_reg(io, scale, r_scale, lane);
}

template <bool c_fp32>
RTC_INLINE void rtc_exl3_gemv_fused_epilogue_batch
(
    const float* acc,
    const int tpb,
    void* Cb,
    const i64 row_off,
    const int size_n,
    const int tile_n,
    const int lane,
    const rtc_half* __restrict__ svh,
    const float scale,
    int* seg_counter,
    int* red_counter,
    const int red_target,
    const int num_tokens,
    float* out_dst = nullptr,
    const int out_ld = 0
)
{
    if (lane < 16)
    {
        for (int t = 0; t < tpb; ++t)
        {
            const i64 out_idx = row_off + (tile_n + t) * 16 + lane;
            if constexpr (c_fp32)
                ((float*) Cb)[out_idx] = acc[t];
            else
                ((rtc_half*) Cb)[out_idx] = rtc_f_to_h(acc[t]);
        }
    }

    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, tpb);
    old = rtc_shfl(old, 0);
    if (old != 8 - tpb) return;

    __threadfence();
    if (lane == 0) *seg_counter = 0;
    const int seg = tile_n / 8;
    const i64 seg_off = row_off + (i64) seg * 128;
    if constexpr (c_fp32)
        rtc_exl3_gemv_had_out_128_f(((float*) Cb) + seg_off, svh + seg * 128, scale, lane);
    else
        rtc_exl3_gemv_had_out_128_h(((rtc_half*) Cb) + seg_off, svh + seg * 128, scale, lane);

    if (!red_counter) return;

    __threadfence();
    if (lane == 0) old = atomicAdd(red_counter, 1);
    old = rtc_shfl(old, 0);
    if (old != red_target - 1) return;

    __threadfence();
    if (lane == 0) *red_counter = 0;
    const int stride = red_target / num_tokens;
    const int col0 = seg * 128 + lane;
    for (int t = 0; t < num_tokens; ++t)
    {
        if constexpr (c_fp32)
        {
            const float* C_ = ((const float*) Cb) + (i64) t * stride * size_n + col0;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int jj = 0; jj < stride; ++jj)
            {
                RTC_UNROLL
                for (int c = 0; c < 4; ++c) sum[c] += C_[c * 32];
                C_ += size_n;
            }
            if (out_dst)
            {
                RTC_UNROLL
                for (int c = 0; c < 4; ++c)
                {
                    const int col = col0 + c * 32;
                    if (col < out_ld)
                        out_dst[(i64) t * out_ld + col] = sum[c];
                }
            }
            else
            {
                RTC_UNROLL
                for (int c = 0; c < 4; ++c)
                    ((float*) Cb)[(i64) t * size_n + col0 + c * 32] = sum[c];
            }
        }
        else
        {
            const rtc_half* C_ = ((const rtc_half*) Cb) + (i64) t * stride * size_n + col0;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int jj = 0; jj < stride; ++jj)
            {
                RTC_UNROLL
                for (int c = 0; c < 4; ++c) sum[c] += rtc_h_to_f(C_[c * 32]);
                C_ += size_n;
            }
            RTC_UNROLL
            for (int c = 0; c < 4; ++c)
                ((rtc_half*) Cb)[(i64) t * size_n + col0 + c * 32] = rtc_f_to_h(sum[c]);
        }
    }
}

template <bool c_fp32>
RTC_INLINE void rtc_exl3_gemv_fused_epilogue
(
    const float accum,
    void* Cb,
    const i64 row_off,
    const int size_n,
    const int tile_n,
    const int lane,
    const rtc_half* __restrict__ svh,
    const float scale,
    int* seg_counter,
    int* red_counter,
    const int red_target,
    const int num_tokens,
    float* out_dst = nullptr,
    const int out_ld = 0
)
{
    rtc_exl3_gemv_fused_epilogue_batch<c_fp32>(
        &accum, 1, Cb, row_off, size_n, tile_n, lane, svh, scale,
        seg_counter, red_counter, red_target, num_tokens, out_dst, out_ld);
}

#endif  // RTC_ROCM
