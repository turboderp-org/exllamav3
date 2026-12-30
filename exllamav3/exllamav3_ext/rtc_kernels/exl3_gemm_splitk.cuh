#pragma once

// Runtime-compiled (NVRTC) non-cooperative Split-K EXL3 GEMM kernel for M <= 16.
// Zero system headers; matches quant/exl3_gemm_splitk.cuh bit-for-bit.

#include "rtc_types.cuh"

#if !RTC_ROCM

#include "rtc_compat.cuh"

template <
    int bits,
    bool half_k,
    bool c_fp32,
    int cb,
    int TILESIZE_N,
    int KSTEP,
    int SH_STAGES,
    int THREADS,
    int MIN_BLKS
>
RTC_INLINE void exl3_gemm_splitk_body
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
    (void) A_had;

    static_assert(KSTEP == 4, "exl3_gemm_splitk requires KSTEP == 4");
    static_assert(SH_STAGES == 2 || SH_STAGES == 3, "exl3_gemm_splitk supports SH_STAGES 2 or 3");
    static_assert(THREADS == 128 || THREADS == 256, "exl3_gemm_splitk supports 128 or 256 threads");
    static_assert(TILESIZE_N % 128 == 0, "TILESIZE_N must be a multiple of 128");

    constexpr int WARPS = THREADS / 32;
    constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
    constexpr int FRAGS_N_PER_WARP = (2 * TILEBLOCKS_N) / WARPS;
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_INT4 = TILE_U16 / 8;
    constexpr int ROW_INT4 = TILEBLOCKS_N * TILE_INT4;
    constexpr int STAGE_INT4 = KSTEP * ROW_INT4;
    constexpr int LOAD_B_ITERS = RTC_CEIL_DIV(STAGE_INT4, THREADS);

    constexpr int SH_A_BYTES = 2 * 16 * 128 * (int) sizeof(rtc_half);

#if (RTC_SM == 860 || RTC_SM == 890 || RTC_SM == 1200)
    constexpr bool USE_H_ACC = true;
#else
    constexpr bool USE_H_ACC = false;
#endif

    extern __shared__ u8 smem_raw[];
    rtc_half* sh_a_base = reinterpret_cast<rtc_half*>(smem_raw);
    int4* sh_b_base = reinterpret_cast<int4*>(smem_raw + SH_A_BYTES);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int tile_n = blockIdx.x;
    const int slice = blockIdx.z;
    const int ksplit = gridDim.z;

    const int kchunks_total = size_k >> 7;
    const int kc0 = (kchunks_total * slice) / ksplit;
    const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
    const int nchunks = kc1 - kc0;
    if (nchunks <= 0) return;

    const int nsteps = nchunks * 2;

    const int blocks_n_full = size_n >> 4;
    const size_t gl_b_stride_k_i4 = (size_t) blocks_n_full * TILE_INT4;
    const int4* gl_b_base = reinterpret_cast<const int4*>(B)
        + (size_t) (kc0 * 8) * gl_b_stride_k_i4
        + (size_t) (tile_n * TILEBLOCKS_N) * TILE_INT4;

    int load_b_gl[LOAD_B_ITERS];
    RTC_UNROLL
    for (int i = 0; i < LOAD_B_ITERS; ++i)
    {
        int idx = i * THREADS + tid;
        int kt = idx / ROW_INT4;
        int col = idx % ROW_INT4;
        load_b_gl[i] = (int) ((size_t) kt * gl_b_stride_k_i4 + col);
    }

    auto load_b_stage = [&] (int step_idx, int stage_slot)
    {
        if (step_idx < nsteps)
        {
            const int4* src = gl_b_base + (size_t) (step_idx * KSTEP) * gl_b_stride_k_i4;
            int4* dst = sh_b_base + stage_slot * STAGE_INT4;
            RTC_UNROLL
            for (int i = 0; i < LOAD_B_ITERS; ++i)
            {
                int idx = i * THREADS + tid;
                if constexpr (STAGE_INT4 % THREADS == 0)
                    rtc_cp_async_16(dst + idx, src + load_b_gl[i]);
                else if (idx < STAGE_INT4)
                    rtc_cp_async_16(dst + idx, src + load_b_gl[i]);
            }
        }
        rtc_cp_async_commit();
    };

    auto load_had_a_chunk = [&] (int kc, int a_buf)
    {
#if (RTC_SM >= 800)
        uint4* sh_a_u4 = reinterpret_cast<uint4*>(sh_a_base + a_buf * (16 * 128));
        const int sub = lane_id >> 4;
        const int col_i4 = lane_id & 15;
        const uint2 h0_ps = rtc_had_sylvester_mma_ps_128<true>(lane_id);
        const uint2 h1_ps = rtc_had_sylvester_mma_ps_128<false>(lane_id);
        const uint4 suh_v = reinterpret_cast<const uint4*>(suh + kc * 128)[col_i4];
        constexpr float MMA_SCALE = 0.088388347648f * 4.0f;

        RTC_UNROLL
        for (int r0 = warp_id * 2; r0 < 16; r0 += WARPS * 2)
        {
            if (r0 >= size_m) break;
            const int r = r0 + sub;
            const bool valid = r < size_m;
            uint4 raw = valid
                ? reinterpret_cast<const uint4*>(A + (size_t) r * size_k + kc * 128)[col_i4]
                : uint4{0u, 0u, 0u, 0u};
            raw = rtc_had_mul_u4_h2(raw, suh_v);
            uint4 res = rtc_had_mma_128_tile(raw, h0_ps, h1_ps, MMA_SCALE);
            if (valid)
                sh_a_u4[r * 16 + (col_i4 ^ (r & 7))] = res;
        }
#else
        rtc_half4* sh_a_h4 = reinterpret_cast<rtc_half4*>(sh_a_base + a_buf * (16 * 128));
        const int col_i4 = lane_id >> 1;
        const int sub_h4 = lane_id & 1;
        const rtc_half4 suh_v = reinterpret_cast<const rtc_half4*>(suh + kc * 128)[lane_id];

        RTC_UNROLL
        for (int r = warp_id; r < 16; r += WARPS)
        {
            if (r < size_m)
            {
                rtc_half4 v = reinterpret_cast<const rtc_half4*>(A + (size_t) r * size_k + kc * 128)[lane_id];
                v.x = rtc_h2_mul(v.x, suh_v.x);
                v.y = rtc_h2_mul(v.y, suh_v.y);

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
                rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane_id);

                constexpr float R_SCALE = 0.088388347648f;
                v.x = rtc_f2_to_h2(h0 * R_SCALE, h1 * R_SCALE);
                v.y = rtc_f2_to_h2(h2 * R_SCALE, h3 * R_SCALE);

                int sw_i4 = col_i4 ^ (r & 7);
                sh_a_h4[r * 32 + (sw_i4 << 1) + sub_h4] = v;
            }
        }
#endif
    };

    RtcFragC frag_c[FRAGS_N_PER_WARP];
    RTC_UNROLL
    for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c[n] = {};

    RtcFragC_h frag_c_h[USE_H_ACC ? FRAGS_N_PER_WARP : 1];
    if constexpr (USE_H_ACC)
    {
        RTC_UNROLL
        for (int n = 0; n < FRAGS_N_PER_WARP; ++n) frag_c_h[n] = {};
    }

    auto fold_h = [&] ()
    {
        if constexpr (USE_H_ACC)
        {
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
            {
                float2 f0 = rtc_h2_to_f2(frag_c_h[n][0]);
                float2 f1 = rtc_h2_to_f2(frag_c_h[n][1]);
                frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
                frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
                frag_c_h[n] = {};
            }
        }
    };

    const RtcDqLaneMeta<bits, half_k> dq_meta(lane_id);

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c_bit = lane_id >> 4;
    const int ld_sw = ld_r & 7;
    const int warp_n_tile_base = warp_id * (FRAGS_N_PER_WARP / 2);

    RTC_UNROLL
    for (int i = 0; i < SH_STAGES - 1; ++i)
        load_b_stage(i, i);

    auto compute_stage = [&] (int stage_slot, int a_buf, int k_half_off)
    {
        const int4* sh_a_i4 = reinterpret_cast<const int4*>(sh_a_base + a_buf * (16 * 128));
        const u16* sh_b_u16 = reinterpret_cast<const u16*>(sh_b_base + stage_slot * STAGE_INT4);

        RTC_UNROLL
        for (int ks = 0; ks < KSTEP; ++ks)
        {
            int k_tile = k_half_off + ks;
            int col_i4 = (k_tile << 1) | ld_c_bit;
            RtcFragA frag_a;
            rtc_ldsm4(frag_a, sh_a_i4 + ld_r * 16 + (col_i4 ^ ld_sw));

            const u16* sh_b_row = sh_b_u16 + (ks * TILEBLOCKS_N + warp_n_tile_base) * TILE_U16;
            RTC_UNROLL
            for (int n2 = 0; n2 < FRAGS_N_PER_WARP; n2 += 2)
            {
                const u32* shb = reinterpret_cast<const u32*>(sh_b_row + (n2 >> 1) * TILE_U16);
                RtcFragB fb0, fb1;
                rtc_dq_dispatch_pre<bits, cb, half_k>(shb, dq_meta, fb0, fb1);
                if constexpr (USE_H_ACC)
                {
                    rtc_mma(frag_a, fb0, frag_c_h[n2]);
                    rtc_mma(frag_a, fb1, frag_c_h[n2 + 1]);
                }
                else
                {
                    rtc_mma(frag_a, fb0, frag_c[n2]);
                    rtc_mma(frag_a, fb1, frag_c[n2 + 1]);
                }
            }
        }
    };

    int step = 0;
    int b_slot = 0;
    int nxt_slot = (SH_STAGES - 1) % SH_STAGES;

    for (int ci = 0; ci < nchunks; ++ci)
    {
        const int a_buf = ci & 1;

        load_had_a_chunk(kc0 + ci, a_buf);
        rtc_cp_async_wait<SH_STAGES - 2>();
        __syncthreads();
        load_b_stage(step + (SH_STAGES - 1), nxt_slot);
        compute_stage(b_slot, a_buf, 0);

        step++;
        if (++b_slot == SH_STAGES) b_slot = 0;
        if (++nxt_slot == SH_STAGES) nxt_slot = 0;

        rtc_cp_async_wait<SH_STAGES - 2>();
        __syncthreads();
        load_b_stage(step + (SH_STAGES - 1), nxt_slot);
        compute_stage(b_slot, a_buf, 4);

        step++;
        if (++b_slot == SH_STAGES) b_slot = 0;
        if (++nxt_slot == SH_STAGES) nxt_slot = 0;

        fold_h();
    }

    rtc_cp_async_wait<0>();
    __syncthreads();

    float* sh_c = reinterpret_cast<float*>(smem_raw);
    {
        const int r0 = lane_id >> 2;
        const int r1 = r0 + 8;
        const int c = (lane_id & 3) * 2;
        const int n0 = warp_id * FRAGS_N_PER_WARP;
        if (r0 < size_m)
        {
            float* dst = sh_c + r0 * TILESIZE_N + n0 * 8 + c;
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                *reinterpret_cast<float2*>(dst + n * 8) = float2{frag_c[n][0], frag_c[n][1]};
        }
        if (r1 < size_m)
        {
            float* dst = sh_c + r1 * TILESIZE_N + n0 * 8 + c;
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                *reinterpret_cast<float2*>(dst + n * 8) = float2{frag_c[n][2], frag_c[n][3]};
        }
    }
    __syncthreads();

    if (ksplit > 1)
    {
        __shared__ int is_last_sh;
        const int total_f4 = (size_m * TILESIZE_N) >> 2;
        float4* sh_c4 = reinterpret_cast<float4*>(sh_c);
        float* partials = reinterpret_cast<float*>(locks + RTC_SLOT_OFFSET);
        const size_t slice_stride_f4 = ((size_t) size_m * TILESIZE_N) >> 2;
        float4* tile_partials4 = reinterpret_cast<float4*>(partials)
            + (size_t) (tile_n * ksplit) * slice_stride_f4;
        float4* my_slot4 = tile_partials4 + (size_t) slice * slice_stride_f4;

        for (int idx = tid; idx < total_f4; idx += THREADS)
            rtc_stcg_f4(&my_slot4[idx], sh_c4[idx]);

        rtc_threadfence();
        __syncthreads();

        if (tid == 0)
        {
            int done = rtc_atomic_add_i32(&locks[tile_n], 1);
            int last = (done == ksplit - 1) ? 1 : 0;
            if (last) locks[tile_n] = 0;
            is_last_sh = last;
        }
        __syncthreads();
        if (!is_last_sh) return;

        for (int idx = tid; idx < total_f4; idx += THREADS)
        {
            const float4 own = sh_c4[idx];
            float4 acc = float4{0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s < ksplit; ++s)
            {
                float4 v = own;
                if (s != slice) v = rtc_ldcg_f4(&tile_partials4[(size_t) s * slice_stride_f4 + idx]);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            sh_c4[idx] = acc;
        }
        __syncthreads();
    }

    constexpr int COLS_128 = TILESIZE_N / 128;
    const int col_base = tile_n * TILESIZE_N;
    for (int sh_warp = warp_id; ; sh_warp += WARPS)
    {
        int col = sh_warp % COLS_128;
        int row = sh_warp / COLS_128;
        if (row >= size_m) break;

        const float* had_in = sh_c + row * TILESIZE_N + col * 128;
        const rtc_half* post_scale_c = svh + col_base + col * 128;

        if constexpr (c_fp32)
        {
            float* had_out = reinterpret_cast<float*>(C) + (size_t) row * size_n + col_base + col * 128;
            rtc_had_ff_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
        }
        else
        {
            rtc_half* had_out = reinterpret_cast<rtc_half*>(C) + (size_t) row * size_n + col_base + col * 128;
            rtc_had_fh_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
        }
    }
}

#endif  // !RTC_ROCM
