// NVRTC / hipRTC EXL3 weight reconstruction kernels (ported from quant/reconstruct.cu).
// Zero system headers.
//
// Compile-time macros:
//   KERNEL_KIND:
//     0 = reconstruct_rtc            (K_BITS, K_CB, K_HALF)
//     1 = reconstruct_batch_rtc      (K_BITS, K_CB, K_HALF)
//     2 = reconstruct_had_rtc        (K_BITS, K_CB, K_HALF)
//     3 = reconstruct_had_batch_rtc  (K_BITS, K_CB, K_HALF)
//     4 = reconstruct_int8_rtc       (K_BITS, K_HALF)
//     5 = reconstruct_had_t_rtc      (K_BITS, K_CB, K_HALF) [ROCm transposed [N, K]]

#include "rtc_compat.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif
#ifndef K_BITS
#define K_BITS 4
#endif
#ifndef K_CB
#define K_CB 2
#endif
#ifndef K_HALF
#define K_HALF 0
#endif

// ============================================================================================
// Reconstruct (rotated basis)
// ============================================================================================

#if KERNEL_KIND == 0 || KERNEL_KIND == 1

template <int K, int cb, bool HALF>
RTC_INLINE void rtc_reconstruct_tile
(
    rtc_half* __restrict__ g_unpacked,
    const u16* __restrict__ g_packed,
    int packed_blocks_n,
    int packed_n_offset
)
{
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);

    int t = threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    int k = blockIdx.y;
    int n = blockIdx.x * 8;
    int tiles_n = gridDim.x;
    int out_blocks_n = tiles_n * 8;

    __shared__ u32 s_packed[8][packed_size / 2];
    g_packed += ((u64) k * packed_blocks_n + packed_n_offset + n) * packed_size;
    if (t < packed_size)
        ((int4*) s_packed)[t] = ((const int4*) g_packed)[t];
    __syncthreads();

    const RtcDqLaneMeta<K, HALF> dq_meta(lane_id);
    RtcFragB frag[2];
    rtc_dq_dispatch_pre<K, cb, HALF>(s_packed[warp_id], dq_meta, frag[0], frag[1]);

    __shared__ rtc_half2 tile[16][8][8];

    rtc_half2 n0 = rtc_shfl_down_h2(frag[0][0], 4);
    rtc_half2 n1 = rtc_shfl_down_h2(frag[0][1], 4);
    rtc_half2 n2 = rtc_shfl_down_h2(frag[1][0], 4);
    rtc_half2 n3 = rtc_shfl_down_h2(frag[1][1], 4);

    if (!(lane_id & 4))
    {
        rtc_half2 m0 = rtc_h2_lows(frag[0][0], n0);
        rtc_half2 m1 = rtc_h2_highs(frag[0][0], n0);
        rtc_half2 m2 = rtc_h2_lows(frag[0][1], n1);
        rtc_half2 m3 = rtc_h2_highs(frag[0][1], n1);
        rtc_half2 m4 = rtc_h2_lows(frag[1][0], n2);
        rtc_half2 m5 = rtc_h2_highs(frag[1][0], n2);
        rtc_half2 m6 = rtc_h2_lows(frag[1][1], n3);
        rtc_half2 m7 = rtc_h2_highs(frag[1][1], n3);
        int r0 = (lane_id & 3) << 1;
        int r1 = r0 + 1;
        int r2 = r0 + 8;
        int r3 = r0 + 9;
        int c0 = lane_id >> 3;
        int c1 = c0 + 4;
        tile[r0][warp_id][c0] = m0;
        tile[r1][warp_id][c0] = m1;
        tile[r2][warp_id][c0] = m2;
        tile[r3][warp_id][c0] = m3;
        tile[r0][warp_id][c1] = m4;
        tile[r1][warp_id][c1] = m5;
        tile[r2][warp_id][c1] = m6;
        tile[r3][warp_id][c1] = m7;
    }
    __syncthreads();

    int r = t >> 4;
    int c = t & 15;
    int4* tile_int4 = reinterpret_cast<int4*>(tile);
    int4* out_int4 = ((int4*) g_unpacked) + ((u64) (k * 16 + r) * 2 * out_blocks_n) + n * 2 + c;
    *out_int4 = tile_int4[t];
}

#endif

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(256)
void reconstruct_rtc
(
    rtc_half* __restrict__ g_unpacked,
    const u16* __restrict__ g_packed,
    int packed_blocks_n,
    int packed_n_offset
)
{
    rtc_reconstruct_tile<K_BITS, K_CB, (K_HALF != 0)>(g_unpacked, g_packed, packed_blocks_n, packed_n_offset);
}

#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(256)
void reconstruct_batch_rtc
(
    rtc_half* __restrict__ g_unpacked,
    const u16* const* __restrict__ packed_ptrs,
    int packed_blocks_n,
    u64 out_stride
)
{
    int b = blockIdx.z;
    rtc_reconstruct_tile<K_BITS, K_CB, (K_HALF != 0)>(
        g_unpacked + (u64) b * out_stride, packed_ptrs[b], packed_blocks_n, 0);
}

// ============================================================================================
// Fused reconstruct + both-side Hadamard (original basis)
// ============================================================================================

#elif KERNEL_KIND == 2 || KERNEL_KIND == 3 || KERNEL_KIND == 5

#define RH_THREADS 256

template <int K, int cb, bool HALF, bool TRANS = false>
RTC_INLINE void rtc_reconstruct_had_tile
(
    rtc_half* __restrict__ g_unpacked,
    const u16* __restrict__ g_packed,
    const rtc_half* __restrict__ suh,
    const rtc_half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset
)
{
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);
    constexpr float r_scale = 0.08838834764831845f;

    int t = threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    int kb = blockIdx.y;
    int nb = blockIdx.x;
    int n = nb * 8;
    int row_len = gridDim.x * 128;

#if !RTC_ROCM && (RTC_SM >= 800)
    // Tensor Core 2D Sylvester H128 = (H8 x H16) W (H8 x H16) / 128
    static_assert(RH_THREADS == 256, "MMA reconstruct_had_tile requires 8 warps");
    union SharedBuf
    {
        u32 packed[8][8][packed_size / 2];
        uint4 tile_u4[128 * 16];
    };
    __shared__ SharedBuf smem;

    constexpr u32 j_int4 = packed_size / 8;
    for (u32 u = (u32) t; u < 64u * j_int4; u += RH_THREADS)
    {
        u32 j = u / (8u * j_int4);
        u32 r = u % (8u * j_int4);
        const u16* gp = g_packed +
            ((u64) ((kb * 8 + (int) j) * packed_blocks_n + packed_n_offset + n)) * packed_size;
        ((int4*) smem.packed[j])[r] = ((const int4*) gp)[r];
    }
    __syncthreads();

    const RtcDqLaneMeta<K, HALF> dq_meta(lane_id);
    const uint2 h16_ps = rtc_had_sylvester_mma_ps_128<true>(lane_id);
    const int wn = warp_id;

    rtc_half2 reg[8][4];
    RTC_UNROLL
    for (int j = 0; j < 8; ++j)
    {
        RtcFragB frag[2];
        rtc_dq_dispatch_pre<K, cb, HALF>(smem.packed[j][wn], dq_meta, frag[0], frag[1]);

        const u32 b00 = frag[0][0].raw;
        const u32 b01 = frag[0][1].raw;
        const u32 b10 = frag[1][0].raw;
        const u32 b11 = frag[1][1].raw;

        const float4 u0 = rtc_had_mma_m16n8k16_zero(h16_ps, b00, b01);
        const float4 u1 = rtc_had_mma_m16n8k16_zero(h16_ps, b10, b11);

        const u32 a0 = rtc_had_pack_h2(u0.x, u0.y);
        const u32 a1 = rtc_had_pack_h2(u0.z, u0.w);
        const u32 a2 = rtc_had_pack_h2(u1.x, u1.y);
        const u32 a3 = rtc_had_pack_h2(u1.z, u1.w);

        const float4 v0 = rtc_had_mma_m16n8k16_ab_zero(a0, a1, a2, a3, h16_ps.x, h16_ps.x);
        const float4 v1 = rtc_had_mma_m16n8k16_ab_zero(a0, a1, a2, a3, h16_ps.x, h16_ps.y);

        reg[j][0] = rtc_f2_to_h2(v0.x, v0.y);
        reg[j][1] = rtc_f2_to_h2(v0.z, v0.w);
        reg[j][2] = rtc_f2_to_h2(v1.x, v1.y);
        reg[j][3] = rtc_f2_to_h2(v1.z, v1.w);
    }
    __syncthreads();

    const int group = lane_id >> 2;
    const int tid = lane_id & 3;
    const rtc_half2 quarter2 = rtc_f2_to_h2(0.25f, 0.25f);
    rtc_half2* stile_h2 = reinterpret_cast<rtc_half2*>(smem.tile_u4);

    RTC_UNROLL
    for (int k = 0; k < 4; ++k)
    {
        rtc_half2 t0 = rtc_h2_add(reg[0][k], reg[1][k]), t1 = rtc_h2_sub(reg[0][k], reg[1][k]);
        rtc_half2 t2 = rtc_h2_add(reg[2][k], reg[3][k]), t3 = rtc_h2_sub(reg[2][k], reg[3][k]);
        rtc_half2 t4 = rtc_h2_add(reg[4][k], reg[5][k]), t5 = rtc_h2_sub(reg[4][k], reg[5][k]);
        rtc_half2 t6 = rtc_h2_add(reg[6][k], reg[7][k]), t7 = rtc_h2_sub(reg[6][k], reg[7][k]);

        rtc_half2 u0 = rtc_h2_add(t0, t2), u2 = rtc_h2_sub(t0, t2);
        rtc_half2 u1 = rtc_h2_add(t1, t3), u3 = rtc_h2_sub(t1, t3);
        rtc_half2 u4 = rtc_h2_add(t4, t6), u6 = rtc_h2_sub(t4, t6);
        rtc_half2 u5 = rtc_h2_add(t5, t7), u7 = rtc_h2_sub(t5, t7);

        const int q_swz = (wn * 2 + (k >> 1)) ^ group;
        const int col_h2 = q_swz * 4 + tid;
        const int r_base = ((k & 1) << 3) + group;

        stile_h2[(0 * 16 + r_base) * 64 + col_h2] = rtc_h2_mul(rtc_h2_add(u0, u4), quarter2);
        stile_h2[(4 * 16 + r_base) * 64 + col_h2] = rtc_h2_mul(rtc_h2_sub(u0, u4), quarter2);
        stile_h2[(1 * 16 + r_base) * 64 + col_h2] = rtc_h2_mul(rtc_h2_add(u1, u5), quarter2);
        stile_h2[(5 * 16 + r_base) * 64 + col_h2] = rtc_h2_mul(rtc_h2_sub(u1, u5), quarter2);
        stile_h2[(2 * 16 + r_base) * 64 + col_h2] = rtc_h2_mul(rtc_h2_add(u2, u6), quarter2);
        stile_h2[(6 * 16 + r_base) * 64 + col_h2] = rtc_h2_mul(rtc_h2_sub(u2, u6), quarter2);
        stile_h2[(3 * 16 + r_base) * 64 + col_h2] = rtc_h2_mul(rtc_h2_add(u3, u7), quarter2);
        stile_h2[(7 * 16 + r_base) * 64 + col_h2] = rtc_h2_mul(rtc_h2_sub(u3, u7), quarter2);
    }
    __syncthreads();

    const int row_half = lane_id >> 4;
    const int q = lane_id & 15;
    const rtc_half2 sgn2 = (lane_id & 2) ? rtc_f2_to_h2(-1.0f, -1.0f) : rtc_f2_to_h2(1.0f, 1.0f);
    const rtc_half2 sgn4 = (lane_id & 4) ? rtc_f2_to_h2(-1.0f, -1.0f) : rtc_f2_to_h2(1.0f, 1.0f);
    const rtc_half2 sgn8 = (lane_id & 8) ? rtc_f2_to_h2(-1.0f, -1.0f) : rtc_f2_to_h2(1.0f, 1.0f);
    const rtc_half2 half2_val = rtc_f2_to_h2(0.5f, 0.5f);
    const uint4 sv_u4 = ((const uint4*) (svh + nb * 128))[q];
    const rtc_half2 sv0 = rtc_h2_from_u32(sv_u4.x);
    const rtc_half2 sv1 = rtc_h2_from_u32(sv_u4.y);
    const rtc_half2 sv2 = rtc_h2_from_u32(sv_u4.z);
    const rtc_half2 sv3 = rtc_h2_from_u32(sv_u4.w);

    RTC_UNROLL
    for (int rr = 0; rr < 8; ++rr)
    {
        const int R = warp_id * 16 + rr * 2 + row_half;
        const uint4 raw = smem.tile_u4[R * 16 + (q ^ (R & 7))];
        rtc_half2 h0 = rtc_h2_from_u32(raw.x);
        rtc_half2 h1 = rtc_h2_from_u32(raw.y);
        rtc_half2 h2 = rtc_h2_from_u32(raw.z);
        rtc_half2 h3 = rtc_h2_from_u32(raw.w);

        h0 = rtc_h2_fma(h0, sgn2, rtc_h2_from_u32(rtc_shfl_xor(h0.raw, 2)));
        h1 = rtc_h2_fma(h1, sgn2, rtc_h2_from_u32(rtc_shfl_xor(h1.raw, 2)));
        h2 = rtc_h2_fma(h2, sgn2, rtc_h2_from_u32(rtc_shfl_xor(h2.raw, 2)));
        h3 = rtc_h2_fma(h3, sgn2, rtc_h2_from_u32(rtc_shfl_xor(h3.raw, 2)));

        h0 = rtc_h2_fma(h0, sgn4, rtc_h2_from_u32(rtc_shfl_xor(h0.raw, 4)));
        h1 = rtc_h2_fma(h1, sgn4, rtc_h2_from_u32(rtc_shfl_xor(h1.raw, 4)));
        h2 = rtc_h2_fma(h2, sgn4, rtc_h2_from_u32(rtc_shfl_xor(h2.raw, 4)));
        h3 = rtc_h2_fma(h3, sgn4, rtc_h2_from_u32(rtc_shfl_xor(h3.raw, 4)));

        h0 = rtc_h2_fma(h0, sgn8, rtc_h2_from_u32(rtc_shfl_xor(h0.raw, 8)));
        h1 = rtc_h2_fma(h1, sgn8, rtc_h2_from_u32(rtc_shfl_xor(h1.raw, 8)));
        h2 = rtc_h2_fma(h2, sgn8, rtc_h2_from_u32(rtc_shfl_xor(h2.raw, 8)));
        h3 = rtc_h2_fma(h3, sgn8, rtc_h2_from_u32(rtc_shfl_xor(h3.raw, 8)));

        const rtc_half2 su2 = rtc_h2_mul(rtc_h2_splat(suh[kb * 128 + R]), half2_val);
        const rtc_half2 o0 = rtc_h2_mul(rtc_h2_mul(h0, su2), sv0);
        const rtc_half2 o1 = rtc_h2_mul(rtc_h2_mul(h1, su2), sv1);
        const rtc_half2 o2 = rtc_h2_mul(rtc_h2_mul(h2, su2), sv2);
        const rtc_half2 o3 = rtc_h2_mul(rtc_h2_mul(h3, su2), sv3);
        uint4 out = make_uint4(o0.raw, o1.raw, o2.raw, o3.raw);
        ((uint4*) (g_unpacked + (u64) (kb * 128 + R) * row_len + nb * 128))[q] = out;
    }

#elif RTC_ROCM && (defined(__GFX11__) || defined(__GFX12__))
    // RDNA3 (gfx11) / RDNA4 (gfx12) wave32 16x16x16 WMMA 2D Sylvester H128
    static_assert(RH_THREADS == 256, "WMMA reconstruct_had_tile requires 8 waves");
    using rh_half8_t  = _Float16 __attribute__((ext_vector_type(8)));
    using rh_half16_t = _Float16 __attribute__((ext_vector_type(16)));
    using rh_float8_t = float    __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
    using rh_frag_t = rh_half8_t;
#else
    using rh_frag_t = rh_half16_t;
#endif

    union SharedBuf
    {
        struct
        {
            u32 packed[8][8][packed_size / 2];
            rtc_half2 stage[8][16][8];
        } p1;
        uint4 tile_u4[128 * 16];
    };
    __shared__ SharedBuf smem;

    constexpr u32 j_int4 = packed_size / 8;
    for (u32 u = (u32) t; u < 64u * j_int4; u += RH_THREADS)
    {
        u32 j = u / (8u * j_int4);
        u32 r = u % (8u * j_int4);
        const u16* gp = g_packed +
            ((u64) ((kb * 8 + (int) j) * packed_blocks_n + packed_n_offset + n)) * packed_size;
        ((int4*) smem.p1.packed[j])[r] = ((const int4*) gp)[r];
    }
    __syncthreads();

    rh_frag_t h16;
    {
        const u32 idx = (u32) lane_id & 15u;
#if defined(__GFX12__)
        const u32 k0 = ((u32) lane_id & 16u) >> 1;
        RTC_UNROLL
        for (u32 k = 0; k < 8u; ++k)
            h16[k] = (__popc(idx & (k0 + k)) & 1u) ? (_Float16)(-0.25f) : (_Float16)(0.25f);
#else
        RTC_UNROLL
        for (u32 k = 0; k < 16u; ++k)
            h16[k] = (__popc(idx & k) & 1u) ? (_Float16)(-0.25f) : (_Float16)(0.25f);
#endif
    }

    const RtcDqLaneMeta<K, HALF> dq_meta(lane_id);
    const int wn = warp_id;
    const int dc = lane_id >> 2;
    const int dg = lane_id & 3;
    const int lane16 = lane_id & 15;
    const int half_wave = lane_id >> 4;
    const bool hi_wave = (lane_id >= 16);

    rtc_half2 reg[8][4];
    RTC_UNROLL
    for (int j = 0; j < 8; ++j)
    {
        RtcFragB frag[2];
        rtc_dq_dispatch_pre<K, cb, HALF>(smem.p1.packed[j][wn], dq_meta, frag[0], frag[1]);

        smem.p1.stage[wn][dc    ][dg    ] = frag[0][0];
        smem.p1.stage[wn][dc    ][dg + 4] = frag[0][1];
        smem.p1.stage[wn][dc + 8][dg    ] = frag[1][0];
        smem.p1.stage[wn][dc + 8][dg + 4] = frag[1][1];
        rtc_syncwarp();

        rh_frag_t wb;
        const uint4* sp = reinterpret_cast<const uint4*>(smem.p1.stage[wn][lane16]);
#if defined(__GFX12__)
        *reinterpret_cast<uint4*>(&wb) = sp[half_wave];
        rh_float8_t u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wb, h16, u);
        rh_half8_t au;
        RTC_UNROLL
        for (int i = 0; i < 8; ++i) au[i] = (_Float16) u[i];
        rh_float8_t v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(h16, au, v);
#else
        uint4* wbp = reinterpret_cast<uint4*>(&wb);
        wbp[0] = sp[0];
        wbp[1] = sp[1];
        rh_float8_t u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(wb, h16, u);

        const u32 up0 = rtc_had_pack_h2(u[0], u[1]);
        const u32 up1 = rtc_had_pack_h2(u[2], u[3]);
        const u32 up2 = rtc_had_pack_h2(u[4], u[5]);
        const u32 up3 = rtc_had_pack_h2(u[6], u[7]);
        const u32 uq0 = rtc_shfl_xor(up0, 16);
        const u32 uq1 = rtc_shfl_xor(up1, 16);
        const u32 uq2 = rtc_shfl_xor(up2, 16);
        const u32 uq3 = rtc_shfl_xor(up3, 16);
        const u32 ev0 = hi_wave ? uq0 : up0, od0 = hi_wave ? up0 : uq0;
        const u32 ev1 = hi_wave ? uq1 : up1, od1 = hi_wave ? up1 : uq1;
        const u32 ev2 = hi_wave ? uq2 : up2, od2 = hi_wave ? up2 : uq2;
        const u32 ev3 = hi_wave ? uq3 : up3, od3 = hi_wave ? up3 : uq3;
        rh_half16_t au;
        u32* aup = reinterpret_cast<u32*>(&au);
        aup[0] = rtc_byte_perm(ev0, od0, 0x5410u);
        aup[1] = rtc_byte_perm(ev0, od0, 0x7632u);
        aup[2] = rtc_byte_perm(ev1, od1, 0x5410u);
        aup[3] = rtc_byte_perm(ev1, od1, 0x7632u);
        aup[4] = rtc_byte_perm(ev2, od2, 0x5410u);
        aup[5] = rtc_byte_perm(ev2, od2, 0x7632u);
        aup[6] = rtc_byte_perm(ev3, od3, 0x5410u);
        aup[7] = rtc_byte_perm(ev3, od3, 0x7632u);

        rh_float8_t v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h16, au, v);
#endif
        reg[j][0] = rtc_f2_to_h2(v[0], v[1]);
        reg[j][1] = rtc_f2_to_h2(v[2], v[3]);
        reg[j][2] = rtc_f2_to_h2(v[4], v[5]);
        reg[j][3] = rtc_f2_to_h2(v[6], v[7]);
    }
    __syncthreads();

    const rtc_half2 quarter2 = rtc_f2_to_h2(0.25f, 0.25f);
    RTC_UNROLL
    for (int k = 0; k < 4; ++k)
    {
        rtc_half2 t0 = rtc_h2_add(reg[0][k], reg[1][k]), t1 = rtc_h2_sub(reg[0][k], reg[1][k]);
        rtc_half2 t2 = rtc_h2_add(reg[2][k], reg[3][k]), t3 = rtc_h2_sub(reg[2][k], reg[3][k]);
        rtc_half2 t4 = rtc_h2_add(reg[4][k], reg[5][k]), t5 = rtc_h2_sub(reg[4][k], reg[5][k]);
        rtc_half2 t6 = rtc_h2_add(reg[6][k], reg[7][k]), t7 = rtc_h2_sub(reg[6][k], reg[7][k]);

        rtc_half2 u0 = rtc_h2_add(t0, t2), u2 = rtc_h2_sub(t0, t2);
        rtc_half2 u1 = rtc_h2_add(t1, t3), u3 = rtc_h2_sub(t1, t3);
        rtc_half2 u4 = rtc_h2_add(t4, t6), u6 = rtc_h2_sub(t4, t6);
        rtc_half2 u5 = rtc_h2_add(t5, t7), u7 = rtc_h2_sub(t5, t7);

        reg[0][k] = rtc_h2_mul(rtc_h2_add(u0, u4), quarter2);
        reg[4][k] = rtc_h2_mul(rtc_h2_sub(u0, u4), quarter2);
        reg[1][k] = rtc_h2_mul(rtc_h2_add(u1, u5), quarter2);
        reg[5][k] = rtc_h2_mul(rtc_h2_sub(u1, u5), quarter2);
        reg[2][k] = rtc_h2_mul(rtc_h2_add(u2, u6), quarter2);
        reg[6][k] = rtc_h2_mul(rtc_h2_sub(u2, u6), quarter2);
        reg[3][k] = rtc_h2_mul(rtc_h2_add(u3, u7), quarter2);
        reg[7][k] = rtc_h2_mul(rtc_h2_sub(u3, u7), quarter2);
    }

    RTC_UNROLL
    for (int j = 0; j < 8; ++j)
    {
        const u32 p0 = reg[j][0].raw;
        const u32 p1 = reg[j][1].raw;
        const u32 p2 = reg[j][2].raw;
        const u32 p3 = reg[j][3].raw;
#if defined(__GFX12__)
        const uint4 out_u4 = make_uint4(p0, p1, p2, p3);
#else
        const u32 keep0 = hi_wave ? p2 : p0;
        const u32 keep1 = hi_wave ? p3 : p1;
        const u32 send0 = hi_wave ? p0 : p2;
        const u32 send1 = hi_wave ? p1 : p3;
        const u32 peer0 = rtc_shfl_xor(send0, 16);
        const u32 peer1 = rtc_shfl_xor(send1, 16);
        const u32 ev0 = hi_wave ? peer0 : keep0;
        const u32 ev1 = hi_wave ? peer1 : keep1;
        const u32 od0 = hi_wave ? keep0 : peer0;
        const u32 od1 = hi_wave ? keep1 : peer1;
        const uint4 out_u4 = make_uint4(
            rtc_byte_perm(ev0, od0, 0x5410u),
            rtc_byte_perm(ev0, od0, 0x7632u),
            rtc_byte_perm(ev1, od1, 0x5410u),
            rtc_byte_perm(ev1, od1, 0x7632u));
#endif
        const int R = j * 16 + lane16;
        smem.tile_u4[R * 16 + ((wn * 2 + half_wave) ^ (R & 7))] = out_u4;
    }
    __syncthreads();

    const int row_half = half_wave;
    const int q = lane16;
    const rtc_half2 sgn2 = (lane_id & 2) ? rtc_f2_to_h2(-1.0f, -1.0f) : rtc_f2_to_h2(1.0f, 1.0f);
    const rtc_half2 sgn4 = (lane_id & 4) ? rtc_f2_to_h2(-1.0f, -1.0f) : rtc_f2_to_h2(1.0f, 1.0f);
    const rtc_half2 sgn8 = (lane_id & 8) ? rtc_f2_to_h2(-1.0f, -1.0f) : rtc_f2_to_h2(1.0f, 1.0f);
    const rtc_half2 half2_val = rtc_f2_to_h2(0.5f, 0.5f);
    const uint4 sv_u4 = ((const uint4*) (svh + nb * 128))[q];
    const rtc_half2 sv0 = rtc_h2_from_u32(sv_u4.x);
    const rtc_half2 sv1 = rtc_h2_from_u32(sv_u4.y);
    const rtc_half2 sv2 = rtc_h2_from_u32(sv_u4.z);
    const rtc_half2 sv3 = rtc_h2_from_u32(sv_u4.w);

    RTC_UNROLL
    for (int rr = 0; rr < 8; ++rr)
    {
        const int R = warp_id * 16 + rr * 2 + row_half;
        const uint4 raw = smem.tile_u4[R * 16 + (q ^ (R & 7))];
        rtc_half2 h0 = rtc_h2_from_u32(raw.x);
        rtc_half2 h1 = rtc_h2_from_u32(raw.y);
        rtc_half2 h2 = rtc_h2_from_u32(raw.z);
        rtc_half2 h3 = rtc_h2_from_u32(raw.w);

        h0 = rtc_h2_fma(h0, sgn2, rtc_h2_from_u32(rtc_shfl_xor(h0.raw, 2)));
        h1 = rtc_h2_fma(h1, sgn2, rtc_h2_from_u32(rtc_shfl_xor(h1.raw, 2)));
        h2 = rtc_h2_fma(h2, sgn2, rtc_h2_from_u32(rtc_shfl_xor(h2.raw, 2)));
        h3 = rtc_h2_fma(h3, sgn2, rtc_h2_from_u32(rtc_shfl_xor(h3.raw, 2)));

        h0 = rtc_h2_fma(h0, sgn4, rtc_h2_from_u32(rtc_shfl_xor(h0.raw, 4)));
        h1 = rtc_h2_fma(h1, sgn4, rtc_h2_from_u32(rtc_shfl_xor(h1.raw, 4)));
        h2 = rtc_h2_fma(h2, sgn4, rtc_h2_from_u32(rtc_shfl_xor(h2.raw, 4)));
        h3 = rtc_h2_fma(h3, sgn4, rtc_h2_from_u32(rtc_shfl_xor(h3.raw, 4)));

        h0 = rtc_h2_fma(h0, sgn8, rtc_h2_from_u32(rtc_shfl_xor(h0.raw, 8)));
        h1 = rtc_h2_fma(h1, sgn8, rtc_h2_from_u32(rtc_shfl_xor(h1.raw, 8)));
        h2 = rtc_h2_fma(h2, sgn8, rtc_h2_from_u32(rtc_shfl_xor(h2.raw, 8)));
        h3 = rtc_h2_fma(h3, sgn8, rtc_h2_from_u32(rtc_shfl_xor(h3.raw, 8)));

        const rtc_half2 su2 = rtc_h2_mul(rtc_h2_splat(suh[kb * 128 + R]), half2_val);
        const rtc_half2 o0 = rtc_h2_mul(rtc_h2_mul(h0, su2), sv0);
        const rtc_half2 o1 = rtc_h2_mul(rtc_h2_mul(h1, su2), sv1);
        const rtc_half2 o2 = rtc_h2_mul(rtc_h2_mul(h2, su2), sv2);
        const rtc_half2 o3 = rtc_h2_mul(rtc_h2_mul(h3, su2), sv3);
        uint4 out = make_uint4(o0.raw, o1.raw, o2.raw, o3.raw);
        if constexpr (TRANS)
        {
            rtc_syncwarp();
            smem.tile_u4[R * 16 + (q ^ (R >> 3))] = out;
        }
        else
        {
            ((uint4*) (g_unpacked + (u64) (kb * 128 + R) * row_len + nb * 128))[q] = out;
        }
    }
    if constexpr (TRANS)
    {
        __syncthreads();
        const u64 k_len = (u64) gridDim.y * 128;
        const int q_col = warp_id * 2 + row_half;
        const int rb = q;
        const int col_swz = q_col ^ rb;
        const uint4 v0 = smem.tile_u4[(rb * 8 + 0) * 16 + col_swz];
        const uint4 v1 = smem.tile_u4[(rb * 8 + 1) * 16 + col_swz];
        const uint4 v2 = smem.tile_u4[(rb * 8 + 2) * 16 + col_swz];
        const uint4 v3 = smem.tile_u4[(rb * 8 + 3) * 16 + col_swz];
        const uint4 v4 = smem.tile_u4[(rb * 8 + 4) * 16 + col_swz];
        const uint4 v5 = smem.tile_u4[(rb * 8 + 5) * 16 + col_swz];
        const uint4 v6 = smem.tile_u4[(rb * 8 + 6) * 16 + col_swz];
        const uint4 v7 = smem.tile_u4[(rb * 8 + 7) * 16 + col_swz];
        const u64 row_base = (u64) (nb * 128 + q_col * 8) * k_len + (u64) kb * 128;
        auto store_pair = [&] (int pair_idx, u32 u0, u32 u1, u32 u2, u32 u3,
                               u32 u4, u32 u5, u32 u6, u32 u7)
        {
            uint4 ev = make_uint4(
                rtc_byte_perm(u0, u1, 0x5410u), rtc_byte_perm(u2, u3, 0x5410u),
                rtc_byte_perm(u4, u5, 0x5410u), rtc_byte_perm(u6, u7, 0x5410u));
            uint4 od = make_uint4(
                rtc_byte_perm(u0, u1, 0x7632u), rtc_byte_perm(u2, u3, 0x7632u),
                rtc_byte_perm(u4, u5, 0x7632u), rtc_byte_perm(u6, u7, 0x7632u));
            ((uint4*) (g_unpacked + row_base + (u64) (pair_idx * 2 + 0) * k_len))[rb] = ev;
            ((uint4*) (g_unpacked + row_base + (u64) (pair_idx * 2 + 1) * k_len))[rb] = od;
        };
        store_pair(0, v0.x, v1.x, v2.x, v3.x, v4.x, v5.x, v6.x, v7.x);
        store_pair(1, v0.y, v1.y, v2.y, v3.y, v4.y, v5.y, v6.y, v7.y);
        store_pair(2, v0.z, v1.z, v2.z, v3.z, v4.z, v5.z, v6.z, v7.z);
        store_pair(3, v0.w, v1.w, v2.w, v3.w, v4.w, v5.w, v6.w, v7.w);
    }

#else
    __shared__ u32 s_packed[8][8][packed_size / 2];
    __shared__ rtc_half2 stile[128 * 64];

    auto tix = [&] (int R, int q, int p)
    {
        return R * 64 + (q ^ ((R >> 2) & 31)) * 2 + p;
    };

    constexpr u32 j_int4 = packed_size / 8;
    for (u32 u = (u32) t; u < 64u * j_int4; u += RH_THREADS)
    {
        u32 j = u / (8u * j_int4);
        u32 r = u % (8u * j_int4);
        const u16* gp = g_packed +
            ((u64) ((kb * 8 + (int) j) * packed_blocks_n + packed_n_offset + n)) * packed_size;
        ((int4*) s_packed[j])[r] = ((const int4*) gp)[r];
    }
    __syncthreads();

    const RtcDqLaneMeta<K, HALF> dq_meta(lane_id);
    const int r0_base = (lane_id & 3) << 1;
    const int c0 = lane_id >> 3;
    const int wn = warp_id & 7;
    const int q0 = (wn * 8 + c0) >> 1, p0 = c0 & 1;
    const int q1 = (wn * 8 + c0 + 4) >> 1, p1 = c0 & 1;

    for (int jj = 0; jj < 8 * 8 / (RH_THREADS / 32); ++jj)
    {
        int j = (warp_id >> 3) * (8 / (RH_THREADS / 256)) + jj;
        RtcFragB frag[2];
        rtc_dq_dispatch_pre<K, cb, HALF>(s_packed[j][wn], dq_meta, frag[0], frag[1]);

        rtc_half2 n0 = rtc_shfl_down_h2(frag[0][0], 4);
        rtc_half2 n1 = rtc_shfl_down_h2(frag[0][1], 4);
        rtc_half2 n2 = rtc_shfl_down_h2(frag[1][0], 4);
        rtc_half2 n3 = rtc_shfl_down_h2(frag[1][1], 4);

        if (!(lane_id & 4))
        {
            rtc_half2 m0 = rtc_h2_lows(frag[0][0], n0);
            rtc_half2 m1 = rtc_h2_highs(frag[0][0], n0);
            rtc_half2 m2 = rtc_h2_lows(frag[0][1], n1);
            rtc_half2 m3 = rtc_h2_highs(frag[0][1], n1);
            rtc_half2 m4 = rtc_h2_lows(frag[1][0], n2);
            rtc_half2 m5 = rtc_h2_highs(frag[1][0], n2);
            rtc_half2 m6 = rtc_h2_lows(frag[1][1], n3);
            rtc_half2 m7 = rtc_h2_highs(frag[1][1], n3);
            int r0 = (j << 4) + r0_base;
            int r1 = r0 + 1;
            int r2 = r0 + 8;
            int r3 = r0 + 9;
            stile[tix(r0, q0, p0)] = m0;
            stile[tix(r1, q0, p0)] = m1;
            stile[tix(r2, q0, p0)] = m2;
            stile[tix(r3, q0, p0)] = m3;
            stile[tix(r0, q1, p1)] = m4;
            stile[tix(r1, q1, p1)] = m5;
            stile[tix(r2, q1, p1)] = m6;
            stile[tix(r3, q1, p1)] = m7;
        }
    }
    __syncthreads();

    const rtc_half2 rs2 = rtc_f2_to_h2(r_scale, r_scale);
    constexpr int CHUNKS_PW = 32 / (RH_THREADS / 32);
    RTC_UNROLL
    for (int qq = 0; qq < CHUNKS_PW; ++qq)
    {
        int q = warp_id * CHUNKS_PW + qq;
        int qs = q ^ lane_id;
        rtc_half2 a[4], b[4];
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
        {
            rtc_half4 v = *((const rtc_half4*) (stile + (lane_id * 4 + i) * 64 + qs * 2));
            a[i] = v.x;
            b[i] = v.y;
        }
        RTC_UNROLL
        for (int x = 0; x < 2; ++x)
        {
            rtc_half2* v = x == 0 ? a : b;
            rtc_half2 s0 = rtc_h2_add(v[0], v[1]), d0 = rtc_h2_sub(v[0], v[1]);
            rtc_half2 s1 = rtc_h2_add(v[2], v[3]), d1 = rtc_h2_sub(v[2], v[3]);
            v[0] = rtc_h2_mul(rtc_h2_add(s0, s1), rs2);
            v[1] = rtc_h2_mul(rtc_h2_add(d0, d1), rs2);
            v[2] = rtc_h2_mul(rtc_h2_sub(s0, s1), rs2);
            v[3] = rtc_h2_mul(rtc_h2_sub(d0, d1), rs2);
            RTC_UNROLL
            for (int i = 0; i < 4; ++i)
                v[i] = rtc_shuffle_had_h2x32(v[i], lane_id);
        }
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
        {
            rtc_half4 v;
            v.x = a[i];
            v.y = b[i];
            *((rtc_half4*) (stile + (lane_id * 4 + i) * 64 + qs * 2)) = v;
        }
    }
    __syncthreads();

    constexpr int ROWS_PW = 128 / (RH_THREADS / 32);
    const rtc_half4 sv4 = ((const rtc_half4*) svh)[nb * 32 + lane_id];
    RTC_UNROLL
    for (int rr = 0; rr < ROWS_PW; ++rr)
    {
        int R = warp_id * ROWS_PW + rr;
        int base = R * 64 + (lane_id ^ ((R >> 2) & 31)) * 2;
        rtc_half2 v01 = stile[base];
        rtc_half2 v23 = stile[base + 1];
        float v0 = rtc_h2_lo_f(v01), v1 = rtc_h2_hi_f(v01);
        float v2 = rtc_h2_lo_f(v23), v3 = rtc_h2_hi_f(v23);
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        rtc_half2 h01 = rtc_h2_mul(rtc_f2_to_h2(s0 + s1, d0 + d1), rs2);
        rtc_half2 h23 = rtc_h2_mul(rtc_f2_to_h2(s0 - s1, d0 - d1), rs2);
        h01 = rtc_shuffle_had_h2x32(h01, lane_id);
        h23 = rtc_shuffle_had_h2x32(h23, lane_id);
        rtc_half2 su2 = rtc_h2_splat(suh[kb * 128 + R]);
        rtc_half4 v;
        v.x = rtc_h2_mul(rtc_h2_mul(h01, su2), sv4.x);
        v.y = rtc_h2_mul(rtc_h2_mul(h23, su2), sv4.y);
#if RTC_ROCM
        if constexpr (TRANS)
        {
            stile[base] = v.x;
            stile[base + 1] = v.y;
        }
        else
#endif
        {
            *((rtc_half4*) (g_unpacked + (u64) (kb * 128 + R) * row_len + nb * 128 + lane_id * 4)) = v;
        }
    }
#if RTC_ROCM
    if constexpr (TRANS)
    {
        __syncthreads();
        const u64 k_len = (u64) gridDim.y * 128;
        RTC_UNROLL
        for (int qq = 0; qq < CHUNKS_PW; ++qq)
        {
            int q = warp_id * CHUNKS_PW + qq;
            int qs = q ^ lane_id;
            rtc_half4 r0 = *((const rtc_half4*) (stile + (lane_id * 4 + 0) * 64 + qs * 2));
            rtc_half4 r1 = *((const rtc_half4*) (stile + (lane_id * 4 + 1) * 64 + qs * 2));
            rtc_half4 r2 = *((const rtc_half4*) (stile + (lane_id * 4 + 2) * 64 + qs * 2));
            rtc_half4 r3 = *((const rtc_half4*) (stile + (lane_id * 4 + 3) * 64 + qs * 2));
            rtc_half4 c0 = { rtc_h2_lows(r0.x, r1.x), rtc_h2_lows(r2.x, r3.x) };
            rtc_half4 c1 = { rtc_h2_highs(r0.x, r1.x), rtc_h2_highs(r2.x, r3.x) };
            rtc_half4 c2 = { rtc_h2_lows(r0.y, r1.y), rtc_h2_lows(r2.y, r3.y) };
            rtc_half4 c3 = { rtc_h2_highs(r0.y, r1.y), rtc_h2_highs(r2.y, r3.y) };
            u64 col_base = (u64) (nb * 128 + q * 4) * k_len + (u64) kb * 128 + lane_id * 4;
            *((rtc_half4*) (g_unpacked + col_base + (u64) 0 * k_len)) = c0;
            *((rtc_half4*) (g_unpacked + col_base + (u64) 1 * k_len)) = c1;
            *((rtc_half4*) (g_unpacked + col_base + (u64) 2 * k_len)) = c2;
            *((rtc_half4*) (g_unpacked + col_base + (u64) 3 * k_len)) = c3;
        }
    }
#endif
#endif
}

#if KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(RH_THREADS)
void reconstruct_had_rtc
(
    rtc_half* __restrict__ g_unpacked,
    const u16* __restrict__ g_packed,
    const rtc_half* __restrict__ suh,
    const rtc_half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset
)
{
    rtc_reconstruct_had_tile<K_BITS, K_CB, (K_HALF != 0), false>(
        g_unpacked, g_packed, suh, svh, packed_blocks_n, packed_n_offset);
}

#elif KERNEL_KIND == 5

extern "C" __global__ __launch_bounds__(RH_THREADS)
void reconstruct_had_t_rtc
(
    rtc_half* __restrict__ g_unpacked,
    const u16* __restrict__ g_packed,
    const rtc_half* __restrict__ suh,
    const rtc_half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset
)
{
    rtc_reconstruct_had_tile<K_BITS, K_CB, (K_HALF != 0), true>(
        g_unpacked, g_packed, suh, svh, packed_blocks_n, packed_n_offset);
}

#else

extern "C" __global__ __launch_bounds__(RH_THREADS)
void reconstruct_had_batch_rtc
(
    rtc_half* __restrict__ g_unpacked,
    const u16* const* __restrict__ packed_ptrs,
    const rtc_half* const* __restrict__ suh_ptrs,
    const rtc_half* const* __restrict__ svh_ptrs,
    int packed_blocks_n,
    u64 out_stride
)
{
    int b = blockIdx.z;
    rtc_reconstruct_had_tile<K_BITS, K_CB, (K_HALF != 0)>(
        g_unpacked + (u64) b * out_stride,
        packed_ptrs[b],
        suh_ptrs[b],
        svh_ptrs[b],
        packed_blocks_n,
        0);
}

#endif

// ============================================================================================
// Reconstruct int8 (mul1 only, transposed [N_slice, K] int8)
// ============================================================================================

#elif KERNEL_KIND == 4

RTC_INLINE u32 rtc_mul1_to_i8_byte(u32 w)
{
#if RTC_ROCM
    u32 prod;
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
    constexpr u32 k_hi = 0x83DC0000u;
    constexpr u32 c_lo = 0xD12Du;
    u32 r;
    asm ("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(w), "s"(k_hi));
    asm ("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(prod) : "v"(w), "s"(c_lo), "v"(r));
#else
    prod = w * 0x83DCD12Du;
#endif
    int s = (int) __builtin_amdgcn_sad_u8(prod, 0u, 0u) - 509;
    return (u32) (s >> 2);
#else
    u32 prod = w * 0x83DCD12Du;
    i32 s = rtc_dp4a_us(prod, 0x01010101u, -509);
    return (u32) (s >> 2);
#endif
}

template <int K, bool HALF>
RTC_INLINE void rtc_reconstruct_int8_body
(
    i8* __restrict__ g_unpacked,
    const u16* __restrict__ g_packed,
    int packed_blocks_n,
    int packed_n_offset,
    int size_k
)
{
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);
    constexpr int row_int4 = 2 * (packed_size / 8);

    int t = threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    int kb = blockIdx.y;
    int nb = blockIdx.x;

    __shared__ u32 s_packed[8][2][packed_size / 2];
    __shared__ u32 s_out[32][36];

    const u16* gp = g_packed +
        ((u64) (kb * 8 + warp_id) * packed_blocks_n + packed_n_offset + nb * 2) * packed_size;
    if (lane_id < row_int4)
        ((int4*) s_packed[warp_id])[lane_id] = ((const int4*) gp)[lane_id];
    rtc_syncwarp();

    const RtcDqLaneMeta<K, HALF> dq_meta(lane_id);
    const int col0 = lane_id >> 2;
    const int k_u32_0 = warp_id * 4 + ((lane_id & 2) >> 1);
    const int k_u32_1 = k_u32_0 + 2;

    RTC_UNROLL
    for (int ni = 0; ni < 2; ++ni)
    {
        u32 w0, w1, w2, w3, w4, w5, w6, w7;
        rtc_dq_extract_w8_pre<K, HALF>(s_packed[warp_id][ni], dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
        u32 p01 = rtc_byte_perm(rtc_mul1_to_i8_byte(w0), rtc_mul1_to_i8_byte(w1), 0x0040u);
        u32 p23 = rtc_byte_perm(rtc_mul1_to_i8_byte(w2), rtc_mul1_to_i8_byte(w3), 0x0040u);
        u32 p45 = rtc_byte_perm(rtc_mul1_to_i8_byte(w4), rtc_mul1_to_i8_byte(w5), 0x0040u);
        u32 p67 = rtc_byte_perm(rtc_mul1_to_i8_byte(w6), rtc_mul1_to_i8_byte(w7), 0x0040u);

        u32 q01 = rtc_shfl_down(p01, 1);
        u32 q23 = rtc_shfl_down(p23, 1);
        u32 q45 = rtc_shfl_down(p45, 1);
        u32 q67 = rtc_shfl_down(p67, 1);

        if (!(lane_id & 1))
        {
            int row_n0 = ni * 16 + col0;
            int row_n1 = row_n0 + 8;
            s_out[row_n0][k_u32_0] = rtc_byte_perm(p01, q01, 0x5410u);
            s_out[row_n0][k_u32_1] = rtc_byte_perm(p23, q23, 0x5410u);
            s_out[row_n1][k_u32_0] = rtc_byte_perm(p45, q45, 0x5410u);
            s_out[row_n1][k_u32_1] = rtc_byte_perm(p67, q67, 0x5410u);
        }
    }
    __syncthreads();

    int row_n = t >> 3;
    int vec_k = t & 7;
    int4 val = ((const int4*) s_out[row_n])[vec_k];
    int4* dst = ((int4*) g_unpacked) + (u64) (nb * 32 + row_n) * (size_k >> 4) + (kb * 8 + vec_k);
    *dst = val;
}

extern "C" __global__ __launch_bounds__(256)
void reconstruct_int8_rtc
(
    i8* __restrict__ g_unpacked,
    const u16* __restrict__ g_packed,
    int packed_blocks_n,
    int packed_n_offset,
    int size_k
)
{
    rtc_reconstruct_int8_body<K_BITS, (K_HALF != 0)>(
        g_unpacked, g_packed, packed_blocks_n, packed_n_offset, size_k);
}

#endif
