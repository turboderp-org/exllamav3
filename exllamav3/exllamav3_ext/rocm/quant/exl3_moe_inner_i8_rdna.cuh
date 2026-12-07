#pragma once

// =============================================================================
// Pipelined INT8 WMMA MoE GEMM mainloop for RDNA3/4 (EXL3_ROCM_MOE_INT8)
// =============================================================================
//
// Same register-pipelined B ring + double-buffered LDS A chunk schedule as
// exl3_moe_inner_rdna.cuh, upgraded to native INT8 WMMA (v_wmma_i32_16x16x16_iu8)
// for mul1 (cb == 2) weights:
//   - 2x WMMA compute throughput on RDNA4 (gfx12: 2048 vs 1024 ops/clk/CU; default ON on gfx12,
//     OFF on gfx11 where INT8 WMMA runs at 1x FP16 rate = 512 ops/clk/CU)
//   - 1/2 decoded-B LDS footprint (256 B vs 512 B per 16x16 tile, zero bank conflicts
//     at BT_STRIDE = 16 with zero swizzle or padding)
//   - 1/2 A memory traffic and 1/2 A LDS footprint (AG = 4 for all M <= 64 inside <= 32 KB)
//   - 1/2 A/B operand VGPRs (4 VGPRs/frag on gfx11, 2 VGPRs/frag on gfx12)
//   - Zero extra VRAM allocations: A rows are quantized in-place into each row's
//     existing 2*size_k-byte half slot ([0..size_k) = int8, [size_k..+4) = float scale).
//   - Output C is dequantized to half at reduce() using row_scale * RECON_INT8_SCALE_MUL1,
//     so downstream had_guad / had_d_out / exl3_moe_gather are untouched.

#include "../rdna_wmma.cuh"
#include "exl3_gemv_tiles_rdna.cuh"
#include "exl3_moe_inner_rdna.cuh"

namespace moe_pipe_i8
{

static constexpr float RECON_INT8_SCALE_MUL1 = 4.0f * (1774.0f / 262144.0f);

// Decode two 16-bit mul1 indices directly to two signed int8 weights packed into uint16_t
// (lo byte = src0, hi byte = src1), bit-identical to reconstruct.cu's mul1_to_i8_byte.
template <bool HI0, bool HI1>
__device__ __forceinline__ uint16_t exl3_dq_pair_i8(uint32_t src0, uint32_t src1)
{
    uint32_t p0 = exl3_hmul16<0x83DCD12Du, 0u, HI0>(src0);
    uint32_t p1 = exl3_hmul16<0x83DCD12Du, 0u, HI1>(src1);
    // v_sad_u8 adds src2 = -509 (0xFFFFFE03u) modulo 2^32, producing exact (int)sad - 509 in one op
    int s0 = ((int) __builtin_amdgcn_sad_u8(p0, 0u, 0xFFFFFE03u)) >> 2;
    int s1 = ((int) __builtin_amdgcn_sad_u8(p1, 0u, 0xFFFFFE03u)) >> 2;
    return (uint16_t) __builtin_amdgcn_perm((uint32_t) s1, (uint32_t) s0, 0x0c0c0400u);
}

template <int bits>
__device__ __forceinline__ void exl3_dq_tile_decode_i8
(
    const uint32_t* raw,
    const Exl3LanePlan<bits>& lp,
    uint16_t& p00, uint16_t& p01,
    uint16_t& p10, uint16_t& p11
)
{
    if constexpr (Exl3Width<bits>::half)
    {
        constexpr int KA = Exl3Width<bits>::ka;
        uint32_t w7 = __funnelshift_r(raw[1], raw[0], lp.sh[0]);
        uint32_t w6 = w7 >> (KA + 1);
        uint32_t w5 = w6 >> KA;
        uint32_t w4 = w5 >> (KA + 1);
        uint32_t w3 = __funnelshift_r(raw[3], raw[2], lp.sh[1]);
        uint32_t w2 = w3 >> (KA + 1);
        uint32_t w1 = w2 >> KA;
        uint32_t w0 = w1 >> (KA + 1);
        p00 = exl3_dq_pair_i8<false, false>(w0, w1);
        p01 = exl3_dq_pair_i8<false, false>(w2, w3);
        p10 = exl3_dq_pair_i8<false, false>(w4, w5);
        p11 = exl3_dq_pair_i8<false, false>(w6, w7);
    }
    else if constexpr (bits == 1)
    {
        uint32_t b = __funnelshift_r(raw[1], raw[0], lp.sh[0]);
        p00 = exl3_dq_pair_i8<false, false>(b >> 7, b >> 6);
        p01 = exl3_dq_pair_i8<false, false>(b >> 5, b >> 4);
        p10 = exl3_dq_pair_i8<false, false>(b >> 3, b >> 2);
        p11 = exl3_dq_pair_i8<false, false>(b >> 1, b);
    }
    else if constexpr (bits == 2)
    {
        uint32_t b = __funnelshift_r(raw[1], raw[0], lp.sh[0]);
        p00 = exl3_dq_pair_i8<false, false>(b >> 14, b >> 12);
        p01 = exl3_dq_pair_i8<false, false>(b >> 10, b >> 8);
        p10 = exl3_dq_pair_i8<false, false>(b >> 6,  b >> 4);
        p11 = exl3_dq_pair_i8<false, false>(b >> 2,  b);
    }
    else if constexpr (bits == 4)
    {
        uint32_t s = __funnelshift_r(raw[1], raw[0], 20);
        p00 = exl3_dq_pair_i8<false, false>(s >> 8,  s >> 4);
        p01 = exl3_dq_pair_i8<false, true >(s,       raw[1]);
        p10 = exl3_dq_pair_i8<false, false>(raw[1] >> 12, raw[1] >> 8);
        p11 = exl3_dq_pair_i8<false, false>(raw[1] >> 4,  raw[1]);
    }
    else if constexpr (bits == 3)
    {
        uint32_t w7 = fshift(raw[1], raw[0], lp.sh[0]);
        uint32_t w6 = w7 >> 3;
        uint32_t w5 = w6 >> 3;
        uint32_t w4 = w5 >> 3;
        uint32_t w3 = fshift(raw[1], raw[0], lp.sh[0] + 12);
        uint32_t w2 = w3 >> 3;
        uint32_t w1 = w2 >> 3;
        uint32_t w0 = w1 >> 3;
        p00 = exl3_dq_pair_i8<false, false>(w0, w1);
        p01 = exl3_dq_pair_i8<false, false>(w2, w3);
        p10 = exl3_dq_pair_i8<false, false>(w4, w5);
        p11 = exl3_dq_pair_i8<false, false>(w6, w7);
    }
    else if constexpr (bits == 7)
    {
        auto dq2 = [] (uint32_t a, uint32_t b, int s2) {
            return exl3_dq_pair_i8<false, false>(fshift(b, a, s2 + 7), fshift(b, a, s2));
        };
        p00 = dq2(raw[0], raw[1], lp.sh[0]);
        p01 = dq2(raw[2], raw[3], lp.sh[1]);
        p10 = dq2(raw[4], raw[5], lp.sh[2]);
        p11 = dq2(raw[6], raw[7], lp.sh[3]);
    }
    else
    {
        auto dq4 = [] (uint32_t a, uint32_t b, int s2, uint16_t& q0, uint16_t& q1) {
            uint32_t w3 = fshift(b, a, s2);
            uint32_t w2 = fshift(b, a, s2 + bits);
            uint32_t w1 = fshift(b, a, s2 + bits * 2);
            uint32_t w0 = fshift(b, a, s2 + bits * 3);
            q0 = exl3_dq_pair_i8<false, false>(w0, w1);
            q1 = exl3_dq_pair_i8<false, false>(w2, w3);
        };
        dq4(raw[0], raw[1], lp.sh[0], p00, p01);
        dq4(raw[2], raw[3], lp.sh[1], p10, p11);
    }
}

constexpr int BT_STRIDE = 16;   // int8 bytes per N-row of a 16x16 B block (zero bank conflicts)
constexpr int BT_SETS = 2;      // double-buffered B staging for all shapes
constexpr int AG_I8 = 4;        // 4 K-tiles per A chunk (<= 16 KB for 64 rows x 32 B x 2 bufs)

template <int TILEBLOCKS_M, int TILESIZE_K, int TILESIZE_N>
constexpr int smem_bytes()
{
    constexpr int TILEBLOCKS_K = TILESIZE_K / 16;
    constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
    constexpr int NUM_WARPS = EXL3_GEMM_BASE_THREADS / 32;
    constexpr int FN = TILEBLOCKS_N / NUM_WARPS;
    constexpr int WARPS = NUM_WARPS * TILEBLOCKS_K;
    constexpr int bt_bytes = BT_SETS * WARPS * FN * 16 * BT_STRIDE;
    constexpr int a_bytes  = 2 * AG_I8 * (TILEBLOCKS_M * 16) * TILESIZE_K;
    return bt_bytes + a_bytes;
}

template <int TILESIZE_K, int TILESIZE_N>
constexpr int smem_launch_bytes()
{
    return smem_bytes<4, TILESIZE_K, TILESIZE_N>();  // <= 32768 B (16 KB B + 16 KB A)
}

// Quantize one rotated row (stored as `cols` halves in `row_h`, owned exclusively by this wave)
// in-place into [0..cols) int8 + float scale at byte offset `cols`.
__device__ __forceinline__ void quantize_row_inplace_wave(half* row_h, int cols, float local_amax, int lane)
{
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, d));

    const float row_scale = local_amax * (1.0f / 127.0f);
    const float inv_scale = (local_amax > 0.0f) ? (127.0f / local_amax) : 0.0f;

    int8_t* dst = (int8_t*) row_h;
    const int chunks = cols >> 7;
    for (int ch = 0; ch < chunks; ++ch)
    {
        half4 v = ((const half4*) (row_h + ch * 128))[lane];
        if (ch == 0) __syncwarp();  // ensure all 32 lanes finish reading ch=0 halves before overwriting [0..127]
        int q0 = __float2int_rn(__half2float(__low2half(v.x))  * inv_scale);
        int q1 = __float2int_rn(__half2float(__high2half(v.x)) * inv_scale);
        int q2 = __float2int_rn(__half2float(__low2half(v.y))  * inv_scale);
        int q3 = __float2int_rn(__half2float(__high2half(v.y)) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        uint32_t p01 = __byte_perm((uint32_t) q0, (uint32_t) q1, 0x0040u);
        uint32_t p23 = __byte_perm((uint32_t) q2, (uint32_t) q3, 0x0040u);
        ((uint32_t*) (dst + ch * 128))[lane] = __byte_perm(p01, p23, 0x5410u);
    }
    if (lane == 0)
        *(float*) (dst + cols) = row_scale;
}

template <int bits, int TILEBLOCKS_M, int TILESIZE_K, int TILESIZE_N>
__device__ __forceinline__
void moe_gemm_pipe_i8
(
    const half* __restrict__ A_packed,  // each row r sits at byte offset r * (2*size_k): [0..size_k) int8, [size_k..+4) float scale
    const uint16_t* __restrict__ B,
    half* __restrict__ C,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks
)
{
    constexpr int DB = (TILEBLOCKS_M >= 4 && EXL3_MOE_PIPE_DB > 2) ? 2 : EXL3_MOE_PIPE_DB;
    constexpr int AG = AG_I8;

    constexpr int TILEBLOCKS_K = TILESIZE_K / 16;
    constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
    constexpr int NUM_WARPS = EXL3_GEMM_BASE_THREADS / 32;       // 8 per sub_k
    constexpr int FN = TILEBLOCKS_N / NUM_WARPS;                 // 1 (N=128) or 2 (N=256)
    constexpr int BLK_BYTES = Exl3Width<bits>::tile_bytes;
    constexpr int SH_A_STRIDE = TILESIZE_K;                      // 32 int8 bytes
    constexpr int A_ROWS = TILEBLOCKS_M * 16;
    constexpr int A_VEC = TILESIZE_K / 16;                       // 2 uint4 per A row per k-tile
    constexpr int A_BUF = AG * A_ROWS * SH_A_STRIDE;             // bytes per A chunk buffer
    constexpr int THREADS = EXL3_GEMM_BASE_THREADS * TILEBLOCKS_K;
    constexpr int WARPS = NUM_WARPS * TILEBLOCKS_K;
    constexpr int BT_WARP = FN * 16 * BT_STRIDE;                 // 256 * FN bytes per warp per set
    constexpr int BT_SET = WARPS * BT_WARP;                      // 4096 * FN bytes per set

    static_assert(TILESIZE_K == 32 && TILESIZE_N % 128 == 0, "Invalid kernel params");
    static_assert(TILEBLOCKS_N % NUM_WARPS == 0 && FN >= 1, "Invalid kernel params");
    static_assert(AG * A_ROWS * A_VEC <= THREADS, "A chunk must be at most one uint4 per thread");
    static_assert(4 * EXL3_GEMM_BASE_THREADS * FN * 4 <= BT_SET, "half-frag sub_k reduction must fit BT_SET");
    static_assert(smem_bytes<TILEBLOCKS_M, TILESIZE_K, TILESIZE_N>() <= 32768, "LDS exceeds 32 KB");
    constexpr bool A_ALL = AG * A_ROWS * A_VEC == THREADS;

    extern __shared__ half shared[];
    int8_t* sh_bt = (int8_t*) shared;                            // [2 sets][WARPS][FN][16 n][16 k]
    int8_t* sh_a  = sh_bt + BT_SETS * BT_SET;                    // [2 bufs][AG][A_ROWS][32 k]

    const int t       = threadIdx.x % EXL3_GEMM_BASE_THREADS;
    const int sub_k   = threadIdx.x / EXL3_GEMM_BASE_THREADS;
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

    // ---- B ring state (identical addressing to FP16 moe_pipe) ----------------
    constexpr int R = Exl3LanePlan<bits>::R;
    const Exl3LanePlan<bits> lp = exl3_lane_plan<bits>(lane_id);
    uint32_t b_loff[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) b_loff[i] = lp.off[i];

    const int u_sub_k   = exl3_uni(sub_k);
    const int u_warp_id = exl3_uni(warp_id);
    const uint32_t b_k_step = (uint32_t) (blocks_n * TILEBLOCKS_K * BLK_BYTES);
    const uint32_t b_n_step = (uint32_t) (TILEBLOCKS_N * BLK_BYTES);
    const exl3_g_char* b_origin = exl3_uni_ptr((exl3_g_char*) B)
        + (size_t) (u_sub_k * blocks_n + u_warp_id * FN) * BLK_BYTES;

    int bf_k = k0;
    int bf_n = n0;
    int bf_j = 0;
    uint32_t rb[DB][FN][R];

    auto fetch_b = [&] (uint32_t (&dst)[FN][R])
    {
        #pragma unroll
        for (int i = 0; i < R; ++i) exl3_opaque(b_loff[i]);
        const exl3_g_char* base = b_origin + (size_t) bf_k * b_k_step + (size_t) bf_n * b_n_step;
        #pragma unroll
        for (int n = 0; n < FN; ++n)
            #pragma unroll
            for (int i = 0; i < R; ++i)
                dst[n][i] = exl3_ld_g(base + n * BLK_BYTES, b_loff[i]);
        // Advance, but never past the last tile: the ring's tail prefetches re-read it
        // (unconditional loads keep the compiler's vmcnt bookkeeping exact)
        if (bf_j < slice_len - 1)
        {
            if (++bf_k == tiles_k) { bf_k = 0; bf_n++; }
        }
        bf_j++;
    };

    // ---- A chunk state: row r starts at byte offset r * (2 * size_k) ---------
    typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
    typedef __attribute__((address_space(1))) const u32x4_t g_u4;
    const int a_vec = threadIdx.x % A_VEC;                       // 0 or 1 (16-byte chunk)
    const int a_row = (threadIdx.x / A_VEC) % A_ROWS;
    const int a_jj  = threadIdx.x / (A_VEC * A_ROWS);            // 0 .. AG - 1
    const int a_row_stride_bytes = 2 * size_k;
    const exl3_g_char* a_base = exl3_uni_ptr((exl3_g_char*) A_packed);
    uint32_t a_goff = (uint32_t) ((a_row < size_m ? a_row : 0) * a_row_stride_bytes + a_vec * 16);
    auto a_swz = [] (int r) { return (r >> 2) & 1; };
    const int a_soff = (a_jj * A_ROWS + a_row) * SH_A_STRIDE + ((a_vec ^ a_swz(a_row)) << 4);
    int ac_k = k0;
    u32x4_t a_reg;

    auto fetch_a_chunk = [&] ()
    {
        exl3_opaque(a_goff);
        int kk = ac_k + a_jj;
        while (kk >= tiles_k) kk -= tiles_k;
        if (A_ALL || threadIdx.x < AG * A_ROWS * A_VEC)
            a_reg = *(g_u4*) (a_base + kk * TILESIZE_K + a_goff);
        ac_k += AG;
        while (ac_k >= tiles_k) ac_k -= tiles_k;
    };
    auto store_a_chunk = [&] (int buf)
    {
        if (A_ALL || threadIdx.x < AG * A_ROWS * A_VEC)
            *((u32x4_t*) (sh_a + buf * A_BUF + a_soff)) = a_reg;
    };

    // ---- compute / output state ----------------------------------------------
    int c_k  = k0;
    int c_k0 = k0;
    int c_n  = n0;
    int c_j  = 0;
    int a_buf = 0;

    WmmaFragC_i32 frag_c[TILEBLOCKS_M][FN];
    auto clear_frag_c = [&] ()
    {
        #pragma unroll
        for (int m = 0; m < TILEBLOCKS_M; ++m)
            #pragma unroll
            for (int n = 0; n < FN; ++n)
                frag_c[m][n].clear();
    };

    // B staging in int8 [16 n][16 k] (BT_STRIDE = 16 bytes -> bank-conflict-free)
    int8_t* my_bt = sh_bt + gw * BT_WARP;
    const int bt_row = (lane_id % 4) * 2;
    const int bt_col = (lane_id >> 3) * 2 + ((lane_id >> 2) & 1);
    const int st_00 = (bt_col    ) * BT_STRIDE + bt_row;
    const int st_08 = (bt_col    ) * BT_STRIDE + bt_row + 8;
    const int st_80 = (bt_col + 8) * BT_STRIDE + bt_row;
    const int st_88 = (bt_col + 8) * BT_STRIDE + bt_row + 8;
#if RDNA_WMMA_GFX12
    const int ld_b_off = c_row * BT_STRIDE + ((lane_id & 16) >> 1);
#else
    const int ld_b_off = c_row * BT_STRIDE;
#endif

    auto decode_b = [&] (const uint32_t (&qb)[FN][R], int par)
    {
        #pragma unroll
        for (int n = 0; n < FN; ++n)
        {
            uint16_t p00, p01, p10, p11;
            exl3_dq_tile_decode_i8<bits>(qb[n], lp, p00, p01, p10, p11);
            int8_t* bt = my_bt + par * BT_SET + n * 16 * BT_STRIDE;
            *(uint16_t*) (bt + st_00) = p00;
            *(uint16_t*) (bt + st_08) = p01;
            *(uint16_t*) (bt + st_80) = p10;
            *(uint16_t*) (bt + st_88) = p11;
        }
    };

    auto load_b_frags = [&] (WmmaFragB_i8 (&frag_b)[FN], int par)
    {
        #pragma unroll
        for (int n = 0; n < FN; ++n)
        {
            const int8_t* bt = my_bt + par * BT_SET + n * 16 * BT_STRIDE;
#if RDNA_WMMA_GFX12
            frag_b[n].data = *(const int32x2_t*) (bt + ld_b_off);
#else
            frag_b[n].data = *(const int32x4_t*) (bt + ld_b_off);
#endif
        }
    };

    auto mma = [&] (const WmmaFragB_i8 (&frag_b)[FN], int a_slot)
    {
        const int8_t* a_tile = sh_a + a_buf * A_BUF + a_slot * A_ROWS * SH_A_STRIDE;
        #pragma unroll
        for (int m = 0; m < TILEBLOCKS_M; ++m)
        {
            WmmaFragA_i8 frag_a;
            const int r = m * 16 + c_row;
            const int8_t* a_row_p = a_tile + r * SH_A_STRIDE;
            const int a_off = (sub_k ^ a_swz(r)) << 4;
#if RDNA_WMMA_GFX12
            frag_a.data = *(const int32x2_t*) (a_row_p + a_off + ((lane_id & 16) >> 1));
#else
            frag_a.data = *(const int32x4_t*) (a_row_p + a_off);
#endif
            #pragma unroll
            for (int n = 0; n < FN; ++n)
                rdna_wmma::mma_sync_i8<true, true, false>(frag_c[m][n], frag_a, frag_b[n]);
        }
    };

    auto out_col = [&] (int n, int j)
    {
        return (warp_id * FN + n) * 16 + rdna_wmma::frag_c_col(lane_id, j);
    };

    const int8_t* a_base_i8 = (const int8_t*) A_packed;

    auto reduce = [&] (int par)
    {
        half* gl_c = C + c_n * TILESIZE_N;

        if constexpr (TILEBLOCKS_K > 1)
        {
            int32_t* sh_c = (int32_t*) (sh_bt + par * BT_SET);
            moe_pipe::block_lds_sync();
            #pragma unroll
            for (int m = 0; m < TILEBLOCKS_M; ++m)
            {
                #pragma unroll
                for (int half_j = 0; half_j < 2; ++half_j)
                {
                    int32_t* sh_red = sh_c + 4 * FN * t;
                    if (sub_k == 1)
                    {
                        #pragma unroll
                        for (int n = 0; n < FN; ++n)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                sh_red[n * 4 + j] = frag_c[m][n][half_j * 4 + j];
                    }
                    moe_pipe::block_lds_sync();
                    if (sub_k == 0)
                    {
                        #pragma unroll
                        for (int n = 0; n < FN; ++n)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                frag_c[m][n][half_j * 4 + j] += sh_red[n * 4 + j];
                    }
                    moe_pipe::block_lds_sync();
                }
            }
        }

        int lock_i = tiles_k - c_k - 1;
        int lock_d = c_k - c_k0 + 1;
        int* lock = &locks[c_n];

        barrier_acquire(lock, lock_i);

        bool first = lock_i == 0;
        bool last  = lock_i + lock_d == tiles_k;

        if (!sub_k)
        {
            #pragma unroll
            for (int m = 0; m < TILEBLOCKS_M; ++m)
            {
                const int row = m * 16 + c_row;
                if (row >= size_m) continue;
                const float sc = (*(const float*) (a_base_i8 + (size_t) row * a_row_stride_bytes + size_k)) * RECON_INT8_SCALE_MUL1;
                half* rp = gl_c + row * size_n;
                if (first)
                {
                    #pragma unroll
                    for (int n = 0; n < FN; ++n)
                    {
#if RDNA_WMMA_GFX12
                        half* dst = rp + out_col(n, 0);
                        half2 h0 = __floats2half2_rn((float) frag_c[m][n][0] * sc, (float) frag_c[m][n][1] * sc);
                        half2 h1 = __floats2half2_rn((float) frag_c[m][n][2] * sc, (float) frag_c[m][n][3] * sc);
                        half2 h2 = __floats2half2_rn((float) frag_c[m][n][4] * sc, (float) frag_c[m][n][5] * sc);
                        half2 h3 = __floats2half2_rn((float) frag_c[m][n][6] * sc, (float) frag_c[m][n][7] * sc);
                        moe_pipe::u32x4_t v = {
                            __builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                            __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3)
                        };
                        *(moe_pipe::u32x4_t*) dst = v;
#else
                        #pragma unroll
                        for (int j = 0; j < 8; ++j)
                            rp[out_col(n, j)] = __float2half((float) frag_c[m][n][j] * sc);
#endif
                    }
                }
                else
                {
                    #pragma unroll
                    for (int n = 0; n < FN; ++n)
                    {
#if RDNA_WMMA_GFX12
                        half* dst = rp + out_col(n, 0);
                        // Unpack as one half8_t: __builtin_bit_cast(half2, v[i]) on the u32x4_t elements is
                        // miscompiled by AMD clang (23 and 24 at least): only v[0] is loaded and its two halves
                        // are used for all eight values.
                        const half8_t prev = __builtin_bit_cast(half8_t, *(const moe_pipe::u32x4_t*) dst);
                        half2 h0 = __floats2half2_rn((float) prev[0] + (float) frag_c[m][n][0] * sc,
                                                     (float) prev[1] + (float) frag_c[m][n][1] * sc);
                        half2 h1 = __floats2half2_rn((float) prev[2] + (float) frag_c[m][n][2] * sc,
                                                     (float) prev[3] + (float) frag_c[m][n][3] * sc);
                        half2 h2 = __floats2half2_rn((float) prev[4] + (float) frag_c[m][n][4] * sc,
                                                     (float) prev[5] + (float) frag_c[m][n][5] * sc);
                        half2 h3 = __floats2half2_rn((float) prev[6] + (float) frag_c[m][n][6] * sc,
                                                     (float) prev[7] + (float) frag_c[m][n][7] * sc);
                        moe_pipe::u32x4_t v = {
                            __builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1),
                            __builtin_bit_cast(uint32_t, h2), __builtin_bit_cast(uint32_t, h3)
                        };
                        *(moe_pipe::u32x4_t*) dst = v;
#else
                        #pragma unroll
                        for (int j = 0; j < 8; ++j)
                        {
                            int col = out_col(n, j);
                            rp[col] = __float2half(__half2float(rp[col]) + (float) frag_c[m][n][j] * sc);
                        }
#endif
                    }
                }
            }
        }

        barrier_release(lock, lock_d, last);
        clear_frag_c();
    };

    // ---- prologue ------------------------------------------------------------
    #pragma unroll
    for (int s = 0; s < DB; ++s) fetch_b(rb[s]);
    fetch_a_chunk();
    store_a_chunk(0);
    fetch_a_chunk();
    decode_b(rb[0], 0);
    clear_frag_c();

    // ---- main loop -----------------------------------------------------------
    constexpr int U0 = (DB > AG) ? DB : AG;
    constexpr int U = (U0 > 2) ? U0 : 2;
    static_assert(U % DB == 0 && U % AG == 0 && U % 2 == 0, "unroll");
    while (true)
    {
        #pragma unroll
        for (int s = 0; s < U; ++s)
        {
            if (s % AG == 0)
            {
                moe_pipe::block_lds_sync();
                store_a_chunk(a_buf ^ 1);
                fetch_a_chunk();
            }
            WmmaFragB_i8 frag_b[FN];
            moe_pipe::wave_lds_sync();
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

}  // namespace moe_pipe_i8
