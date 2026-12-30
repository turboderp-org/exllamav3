#pragma once

// Runtime-compiled (NVRTC) CUDA Tensor-Core inner loop for EXL3 GEMM / MGEMM.
// Zero system headers; uses rtc_compat.cuh primitives.

#include "rtc_types.cuh"

#if !RTC_ROCM

#include "rtc_compat.cuh"

#ifndef RTC_EXL3_GEMM_BASE_THREADS
    #define RTC_EXL3_GEMM_BASE_THREADS 256
#endif
#ifndef RTC_EXL3_SMEM_MAX_CUDA
    #define RTC_EXL3_SMEM_MAX_CUDA (90 * 1024)
#endif

// On consumer Ampere (sm_86) and Ada (sm_89), HMMA with fp32 accumulation runs at half rate vs
// fp16 accumulation across all shapes. Accumulate MMA results in fp16 and fold into fp32 every
// 16 K-tiles (and at slice end).
#if (RTC_SM == 860 || RTC_SM == 890)
    #define RTC_EXL3_GEMM_H_ACC 1
#else
    #define RTC_EXL3_GEMM_H_ACC 0
#endif

RTC_INLINE constexpr int rtc_exl3_gemm_smem_bytes_cuda(
    int tilesize_m, int tilesize_k, int tilesize_n, int sh_stages, int bits, bool half_k, bool shmem_out_had)
{
    int tileblocks_m = tilesize_m / 16;
    int tileblocks_k = tilesize_k / 16;
    int tileblocks_n = tilesize_n / 16;
    int tile_u16 = 16 * bits + (half_k ? 8 : 0);
    int sh_a_stage_size = tilesize_m * tilesize_k;
    int sh_b_stage_size = tileblocks_k * tileblocks_n * tile_u16;
    int frags_n_per_warp = 2 * tileblocks_n / 8;
    int sh_c_size = 4 * RTC_EXL3_GEMM_BASE_THREADS * frags_n_per_warp * tileblocks_m;
    int sh_c_had = shmem_out_had ? tilesize_n * tilesize_m : 0;
    if (sh_c_had > sh_c_size) sh_c_size = sh_c_had;
    return sh_stages * (2 * sh_a_stage_size + 2 * sh_b_stage_size) + 4 * sh_c_size;
}

template <
    int bits,
    bool half_k,
    bool c_fp32,
    int cb,
    int TILESIZE_M,
    int TILESIZE_K,
    int TILESIZE_N,
    int SH_STAGES,
    int FRAG_STAGES,
    bool shmem_out_had
>
RTC_INLINE void exl3_gemm_kernel_inner_rtc
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    void* __restrict__ C,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks,
    const rtc_half* post_scale,
    int size_n_stride = 0,
    float* slots = nullptr,
    int slot_base = 0
)
{
    constexpr int TILEBLOCKS_M = TILESIZE_M / 16;
    if (size_n_stride == 0) size_n_stride = size_n;
    const int blocks_n_full = size_n_stride / 16;
    constexpr int TILEBLOCKS_K = TILESIZE_K / 16;
    constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
    constexpr int FRAGS_N_PER_WARP = 2 * TILEBLOCKS_N / 8;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int sh_a_stage_size = TILESIZE_M * TILESIZE_K;
    constexpr int sh_b_stage_size = TILEBLOCKS_K * TILEBLOCKS_N * TILE_U16;
    constexpr int sh_c_size = RTC_MAX(
        4 * RTC_EXL3_GEMM_BASE_THREADS * FRAGS_N_PER_WARP * TILEBLOCKS_M,
        shmem_out_had ? TILESIZE_N * TILESIZE_M : 0
    );

    constexpr int A_COLS = TILESIZE_K / 8;
    constexpr int A_SWIZZLE_MASK = A_COLS - 1;
    constexpr int A_SWIZZLE_SHIFT = (A_COLS <= 2) ? 2 : 1;

    static_assert(RTC_EXL3_GEMM_BASE_THREADS == 256, "BASE_THREADS must be 256");
    static_assert(TILESIZE_M >= 16 && TILESIZE_M % 16 == 0, "Invalid TILESIZE_M");
    static_assert(TILESIZE_K % 16 == 0, "Invalid TILESIZE_K");
    static_assert(TILESIZE_N % 128 == 0, "Invalid TILESIZE_N");
    static_assert(
        RTC_EXL3_SMEM_MAX_CUDA >= SH_STAGES * (2 * sh_a_stage_size + 2 * sh_b_stage_size) + 4 * sh_c_size,
        "Insufficient shared memory for shape"
    );

    extern __shared__ uint4 shared_raw[];
    rtc_half* sh_a = (rtc_half*) shared_raw;
    u16* sh_b = (u16*) (sh_a + SH_STAGES * sh_a_stage_size);
    float* sh_c = (float*) (sh_b + sh_b_stage_size * SH_STAGES);

    const int t = threadIdx.x % RTC_EXL3_GEMM_BASE_THREADS;
    const int sub_k = threadIdx.x / RTC_EXL3_GEMM_BASE_THREADS;
    const int warp_id = t / 32;
    const int lane_id = t % 32;

    const int tiles_k = size_k / TILESIZE_K;
    const int tiles_n = size_n / TILESIZE_N;
    const int blocks_n = tiles_n * TILEBLOCKS_N;

    const int num_slices = gridDim.x;
    const int slice_beg = tiles_k * tiles_n * blockIdx.x / num_slices;
    const int slice_end = tiles_k * tiles_n * (blockIdx.x + 1) / num_slices;
    const int slice_len = slice_end - slice_beg;
    if (slice_len < 1) return;

    auto index_k = [&] (int slice_i) { return slice_i % tiles_k; };
    auto index_n = [&] (int slice_i) { return slice_i / tiles_k; };

    const int slice_m = 0;

    // Pipe 0: global -> shared
    int slice0_k = index_k(slice_beg);
    int slice0_n = index_n(slice_beg);
    int slice0_iters = slice_len;

    const int gl_a_stride_m = TILESIZE_M * size_k;
    constexpr int gl_a_stride_k = TILESIZE_K;
    constexpr int sh0_a_stride_m = TILESIZE_M * TILESIZE_K;
    const rtc_half* gl_a_ptr = A + slice_m * gl_a_stride_m + slice0_k * gl_a_stride_k;
    rtc_half* sh0_a_ptr = sh_a + (slice0_iters % SH_STAGES) * sh_a_stage_size;

    constexpr int load_a_iters = RTC_CEIL_DIV(sh0_a_stride_m / 8, RTC_EXL3_GEMM_BASE_THREADS);
    bool pred_a_gl[load_a_iters];
    int load_a_gl[load_a_iters];
    int load_a_sh[load_a_iters];
    RTC_UNROLL
    for (int i = 0; i < load_a_iters; ++i)
    {
        int k = (i * RTC_EXL3_GEMM_BASE_THREADS + t) % (gl_a_stride_k / 8);
        int m = (i * RTC_EXL3_GEMM_BASE_THREADS + t) / (gl_a_stride_k / 8);
        load_a_gl[i] = m * size_k / 8 + k;
        load_a_sh[i] = m * A_COLS + (k ^ ((m >> A_SWIZZLE_SHIFT) & A_SWIZZLE_MASK));
        pred_a_gl[i] = m < size_m;
    }

    const int gl_b_stride_k = blocks_n_full * TILEBLOCKS_K * TILE_U16;
    constexpr int gl_b_stride_n = TILEBLOCKS_N * TILE_U16;
    constexpr int sh0_b_stride_k = TILEBLOCKS_K * TILEBLOCKS_N * TILE_U16;
    const u16* gl_b_ptr = B + slice0_k * gl_b_stride_k + slice0_n * gl_b_stride_n;
    u16* sh0_b_ptr = sh_b + (slice0_iters % SH_STAGES) * sh_b_stage_size;

    constexpr int load_b_iters = RTC_CEIL_DIV(sh0_b_stride_k / 8, RTC_EXL3_GEMM_BASE_THREADS);
    bool pred_b_gl[load_b_iters];
    int load_b_gl[load_b_iters];
    RTC_UNROLL
    for (int i = 0; i < load_b_iters; ++i)
    {
        int n = (i * RTC_EXL3_GEMM_BASE_THREADS + t) % (gl_b_stride_n / 8);
        int k = (i * RTC_EXL3_GEMM_BASE_THREADS + t) / (gl_b_stride_n / 8);
        load_b_gl[i] = k * (blocks_n_full * TILE_U16 / 8) + n;
        pred_b_gl[i] = i * RTC_EXL3_GEMM_BASE_THREADS + t < sh0_b_stride_k / 8;
    }

    auto advance0 = [&] ()
    {
        slice0_k++;
        slice0_iters--;

        int stage = slice0_iters % SH_STAGES;
        sh0_a_ptr = sh_a + stage * sh_a_stage_size;
        sh0_b_ptr = sh_b + stage * sh_b_stage_size;

        if (slice0_k >= tiles_k)
        {
            slice0_k = 0;
            slice0_n++;
            gl_a_ptr = A + slice_m * gl_a_stride_m + slice0_k * gl_a_stride_k;
            gl_b_ptr = B + slice0_k * gl_b_stride_k + slice0_n * gl_b_stride_n;
        }
        else
        {
            gl_a_ptr += gl_a_stride_k;
            gl_b_ptr += gl_b_stride_k;
        }
    };

    // Pipe 1: shared -> registers
    int slice1_k = slice0_k;
    int slice1_n = slice0_n;
    int slice1_iters = slice0_iters;

    rtc_half* sh1_a_ptr = sh_a + (slice1_iters % SH_STAGES) * sh_a_stage_size;
    u16* sh1_b_ptr = sh_b + (slice1_iters % SH_STAGES) * sh_b_stage_size;

    auto advance1 = [&] ()
    {
        slice1_k++;
        slice1_iters--;

        int stage = slice1_iters % SH_STAGES;
        sh1_a_ptr = sh_a + stage * sh_a_stage_size;
        sh1_b_ptr = sh_b + stage * sh_b_stage_size;

        if (slice1_k >= tiles_k)
        {
            slice1_k = 0;
            slice1_n++;
        }
    };

    // Pipe 2: matmul & reduction
    int slice2_k = slice0_k;
    int slice2_k0 = slice0_k;
    int slice2_n = slice0_n;
    int slice2_iters = slice0_iters;

    constexpr int gl_c_stride_n = TILESIZE_N;
    const int gl_c_stride_m = TILESIZE_M * size_n_stride;

    rtc_half* gl_c_ptr_16 = ((rtc_half*) C) + slice_m * gl_c_stride_m + slice2_n * gl_c_stride_n;
    float* gl_c_ptr_32 = ((float*) C) + slice_m * gl_c_stride_m + slice2_n * gl_c_stride_n;

    constexpr bool USE_H_ACC = (RTC_EXL3_GEMM_H_ACC != 0);
    RtcFragA frag_a[TILEBLOCKS_M == 1 ? FRAG_STAGES : TILEBLOCKS_M];
    RtcFragB frag_b[FRAG_STAGES][FRAGS_N_PER_WARP];
    RtcFragC frag_c[TILEBLOCKS_M][FRAGS_N_PER_WARP];
    RtcFragC_h frag_c_h[USE_H_ACC ? TILEBLOCKS_M : 1][USE_H_ACC ? FRAGS_N_PER_WARP : 1];

    auto advance2 = [&] ()
    {
        slice2_k++;
        slice2_iters--;

        if (slice2_k >= tiles_k)
        {
            slice2_k = 0;
            slice2_k0 = 0;
            slice2_n++;
            if constexpr (c_fp32)
                gl_c_ptr_32 += gl_c_stride_n;
            else
                gl_c_ptr_16 += gl_c_stride_n;
        }
    };

    auto async_load_gl = [&] ()
    {
        if (sub_k)
        {
            rtc_cp_async_commit();
            return;
        }

        if (slice0_iters)
        {
            {
                const int4* gl = (const int4*) gl_a_ptr;
                int4* sh = (int4*) sh0_a_ptr;
                RTC_UNROLL
                for (int i = 0; i < load_a_iters; ++i)
                {
                    if (pred_a_gl[i]) rtc_cp_async_16(sh + load_a_sh[i], gl + load_a_gl[i]);
                }
            }
            {
                const int4* gl = (const int4*) gl_b_ptr;
                int4* sh = (int4*) sh0_b_ptr;
                RTC_UNROLL
                for (int i = 0; i < load_b_iters; ++i)
                {
                    if (pred_b_gl[i]) rtc_cp_async_16(sh + RTC_EXL3_GEMM_BASE_THREADS * i + t, gl + load_b_gl[i]);
                }
            }
            advance0();
        }

        rtc_cp_async_commit();
    };

    const RtcDqLaneMeta<bits, half_k> dq_meta(lane_id);

    auto load_frags = [&] (int buf)
    {
        if (!slice1_iters) return;

        {
            int r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
            int base_c = (lane_id >> 4) + (sub_k << 1);
            RTC_UNROLL
            for (int m = 0; m < TILEBLOCKS_M; ++m)
            {
                int R = r + m * 16;
                int c_swizzled = base_c ^ ((R >> A_SWIZZLE_SHIFT) & A_SWIZZLE_MASK);
                rtc_ldsm4(frag_a[TILEBLOCKS_M == 1 ? buf : m], (int4*) sh1_a_ptr + R * A_COLS + c_swizzled);
            }
        }

        RTC_UNROLL
        for (int n2 = 0; n2 < FRAGS_N_PER_WARP; n2 += 2)
        {
            int sub_n2 = warp_id * FRAGS_N_PER_WARP / 2 + n2 / 2;
            const u32* shb = (const u32*) (sh1_b_ptr + (sub_k * TILEBLOCKS_N + sub_n2) * TILE_U16);
            rtc_dq_dispatch_pre<bits, cb, half_k>(shb, dq_meta, frag_b[buf][n2], frag_b[buf][n2 + 1]);
        }

        __syncthreads();
        advance1();
    };

    auto clear_frag_c = [&] ()
    {
        if constexpr (TILEBLOCKS_M == 1)
        {
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                frag_c[0][n] = {};
            if constexpr (USE_H_ACC)
            {
                RTC_UNROLL
                for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                    frag_c_h[0][n] = {};
            }
        }
        else
        {
            RTC_UNROLL
            for (int m = 0; m < TILEBLOCKS_M; ++m)
                RTC_UNROLL
                for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                    frag_c[m][n] = {};
            if constexpr (USE_H_ACC)
            {
                RTC_UNROLL
                for (int m = 0; m < TILEBLOCKS_M; ++m)
                    RTC_UNROLL
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                        frag_c_h[m][n] = {};
            }
        }
    };

    auto threadblock_reduce = [&] ()
    {
        auto store = [&] (int i)
        {
            if (sub_k == i)
            {
                if constexpr (TILEBLOCKS_M == 1)
                {
                    float* sh_red = sh_c + (FRAGS_N_PER_WARP * 4) * t;
                    RTC_UNROLL
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                    {
                        RTC_UNROLL
                        for (int j = 0; j < 4; ++j) *sh_red++ = frag_c[0][n][j];
                    }
                }
                else
                {
                    float4* sh_red = reinterpret_cast<float4*>(sh_c) + (FRAGS_N_PER_WARP * TILEBLOCKS_M * 32) * warp_id + lane_id;
                    RTC_UNROLL
                    for (int m = 0; m < TILEBLOCKS_M; ++m)
                        RTC_UNROLL
                        for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                        {
                            *sh_red = float4{frag_c[m][n][0], frag_c[m][n][1], frag_c[m][n][2], frag_c[m][n][3]};
                            sh_red += 32;
                        }
                }
            }
            __syncthreads();
        };

        auto add = [&] (int i)
        {
            if (sub_k == i)
            {
                if constexpr (TILEBLOCKS_M == 1)
                {
                    float* sh_red = sh_c + (FRAGS_N_PER_WARP * 4) * t;
                    RTC_UNROLL
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                    {
                        RTC_UNROLL
                        for (int j = 0; j < 4; ++j) frag_c[0][n][j] += *sh_red++;
                    }
                }
                else
                {
                    const float4* sh_red = reinterpret_cast<const float4*>(sh_c) + (FRAGS_N_PER_WARP * TILEBLOCKS_M * 32) * warp_id + lane_id;
                    RTC_UNROLL
                    for (int m = 0; m < TILEBLOCKS_M; ++m)
                        RTC_UNROLL
                        for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                        {
                            float4 v = *sh_red;
                            sh_red += 32;
                            frag_c[m][n][0] += v.x;
                            frag_c[m][n][1] += v.y;
                            frag_c[m][n][2] += v.z;
                            frag_c[m][n][3] += v.w;
                        }
                }
            }
        };

        auto store_small = [&] (int i)
        {
            if constexpr (TILEBLOCKS_M == 1)
            {
                if (sub_k == i && lane_id / 4 < size_m)
                {
                    float* sh_red = sh_c + (FRAGS_N_PER_WARP * 4) * t;
                    RTC_UNROLL
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                    {
                        *sh_red++ = frag_c[0][n][0];
                        *sh_red++ = frag_c[0][n][1];
                    }
                }
                __syncthreads();
            }
            else
            {
                if (sub_k == i)
                {
                    float* sh_red = sh_c + (FRAGS_N_PER_WARP * 4 * TILEBLOCKS_M) * t;
                    RTC_UNROLL
                    for (int m = 0; m < TILEBLOCKS_M; ++m)
                    {
                        bool row_ok = (m * 16 + lane_id / 4) < size_m;
                        RTC_UNROLL
                        for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                        {
                            if (row_ok) { *sh_red = frag_c[m][n][0]; *(sh_red + 1) = frag_c[m][n][1]; }
                            sh_red += 2;
                        }
                    }
                }
                __syncthreads();
            }
        };

        auto add_small = [&] (int i)
        {
            if constexpr (TILEBLOCKS_M == 1)
            {
                if (sub_k == i && lane_id / 4 < size_m)
                {
                    float* sh_red = sh_c + (FRAGS_N_PER_WARP * 4) * t;
                    RTC_UNROLL
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                    {
                        frag_c[0][n][0] += *sh_red++;
                        frag_c[0][n][1] += *sh_red++;
                    }
                }
            }
            else
            {
                if (sub_k == i)
                {
                    float* sh_red = sh_c + (FRAGS_N_PER_WARP * 4 * TILEBLOCKS_M) * t;
                    RTC_UNROLL
                    for (int m = 0; m < TILEBLOCKS_M; ++m)
                    {
                        bool row_ok = (m * 16 + lane_id / 4) < size_m;
                        RTC_UNROLL
                        for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                        {
                            if (row_ok) { frag_c[m][n][0] += *sh_red; frag_c[m][n][1] += *(sh_red + 1); }
                            sh_red += 2;
                        }
                    }
                }
            }
        };

        if (size_m <= 8)
        {
            if constexpr (TILEBLOCKS_K == 2) { store_small(1); add_small(0); }
            if constexpr (TILEBLOCKS_K == 3) { store_small(1); add_small(0); store_small(2); add_small(0); }
            if constexpr (TILEBLOCKS_K == 4) { store_small(3); add_small(2); store_small(1); add_small(0); store_small(2); add_small(0); }
        }
        else
        {
            if constexpr (TILEBLOCKS_K == 2) { store(1); add(0); }
            if constexpr (TILEBLOCKS_K == 3) { store(1); add(0); store(2); add(0); }
            if constexpr (TILEBLOCKS_K == 4) { store(3); add(2); store(1); add(0); store(2); add(0); }
        }
    };

    auto write_sum_tile_sh = [&]()
    {
        const int n0 = warp_id * FRAGS_N_PER_WARP;
        if constexpr (TILEBLOCKS_M == 1)
        {
            const int r0 = lane_id / 4;
            const int r1 = r0 + 8;
            if (r0 < size_m)
            {
                const int c = (lane_id % 4) * 2;
                RTC_UNROLL
                for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                {
                    float* c_ptr = sh_c + r0 * TILESIZE_N + (n0 + n) * 8 + c;
                    *c_ptr++ = frag_c[0][n][0];
                    *c_ptr++ = frag_c[0][n][1];
                }
            }
            if (r1 < size_m)
            {
                const int c = (lane_id % 4) * 2;
                RTC_UNROLL
                for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                {
                    float* c_ptr = sh_c + r1 * TILESIZE_N + (n0 + n) * 8 + c;
                    *c_ptr++ = frag_c[0][n][2];
                    *c_ptr++ = frag_c[0][n][3];
                }
            }
        }
        else
        {
            RTC_UNROLL
            for (int m = 0; m < TILEBLOCKS_M; ++m)
            {
                const int r0 = m * 16 + lane_id / 4;
                const int r1 = r0 + 8;
                if (r0 < size_m)
                {
                    const int c = (lane_id % 4) * 2;
                    RTC_UNROLL
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                    {
                        float* c_ptr = sh_c + r0 * TILESIZE_N + (n0 + n) * 8 + c;
                        *c_ptr++ = frag_c[m][n][0];
                        *c_ptr++ = frag_c[m][n][1];
                    }
                }
                if (r1 < size_m)
                {
                    const int c = (lane_id % 4) * 2;
                    RTC_UNROLL
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                    {
                        float* c_ptr = sh_c + r1 * TILESIZE_N + (n0 + n) * 8 + c;
                        *c_ptr++ = frag_c[m][n][2];
                        *c_ptr++ = frag_c[m][n][3];
                    }
                }
            }
        }
    };

    auto output_had_sh_gl = [&]()
    {
        int sh_warp = warp_id;
        for (;; sh_warp += 8)
        {
            int col = sh_warp % (TILESIZE_N / 128);
            int row = sh_warp / (TILESIZE_N / 128);
            if (row >= size_m) break;

            const float* had_in = sh_c + row * TILESIZE_N + col * 128;
            const rtc_half* post_scale_c = post_scale + slice2_n * gl_c_stride_n + col * 128;

            if constexpr (c_fp32)
            {
                float* had_out = gl_c_ptr_32 + row * size_n_stride + col * 128;
                rtc_had_ff_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
            }
            else
            {
                rtc_half* had_out = gl_c_ptr_16 + row * size_n_stride + col * 128;
                rtc_had_fh_r_128_inner<false, true>(had_in, had_out, post_scale_c, 0.088388347648f);
            }
        }
    };

    auto write_slot = [&] (int slot)
    {
        const int r0 = lane_id / 4;
        const int r1 = r0 + 8;
        float* base = slots + (size_t) slot * (RTC_SLOT_ROWS * TILESIZE_N)
                      + warp_id * FRAGS_N_PER_WARP * 8 + (lane_id % 4) * 2;
        if (r0 < size_m)
        {
            float* dst0 = base + r0 * TILESIZE_N;
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                *(float2*) (dst0 + n * 8) = float2{frag_c[0][n][0], frag_c[0][n][1]};
        }
        if (r1 < size_m)
        {
            float* dst1 = base + r1 * TILESIZE_N;
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                *(float2*) (dst1 + n * 8) = float2{frag_c[0][n][2], frag_c[0][n][3]};
        }
    };

    auto read_slot = [&] (int slot)
    {
        const int r0 = lane_id / 4;
        const int r1 = r0 + 8;
        const float* base = slots + (size_t) slot * (RTC_SLOT_ROWS * TILESIZE_N)
                            + warp_id * FRAGS_N_PER_WARP * 8 + (lane_id % 4) * 2;
        if (r0 < size_m)
        {
            const float* src0 = base + r0 * TILESIZE_N;
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
            {
                float2 v = *(const float2*) (src0 + n * 8);
                frag_c[0][n][0] += v.x;
                frag_c[0][n][1] += v.y;
            }
        }
        if (r1 < size_m)
        {
            const float* src1 = base + r1 * TILESIZE_N;
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
            {
                float2 v = *(const float2*) (src1 + n * 8);
                frag_c[0][n][2] += v.x;
                frag_c[0][n][3] += v.y;
            }
        }
    };

    auto read_sum_gl = [&]()
    {
        const int n0 = warp_id * FRAGS_N_PER_WARP;
        if constexpr (TILEBLOCKS_M == 1)
        {
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
            {
                int r0 = lane_id / 4;
                int r1 = r0 + 8;
                int c = (lane_id % 4) * 2;
                if (r0 < size_m)
                {
                    if constexpr (c_fp32)
                    {
                        float* c_ptr = gl_c_ptr_32 + r0 * size_n_stride + (n0 + n) * 8 + c;
                        frag_c[0][n][0] += *c_ptr++;
                        frag_c[0][n][1] += *c_ptr++;
                    }
                    else
                    {
                        rtc_half2* c_ptr = (rtc_half2*) (gl_c_ptr_16 + r0 * size_n_stride + (n0 + n) * 8 + c);
                        float2 interm = rtc_h2_to_f2(*c_ptr);
                        frag_c[0][n][0] += interm.x;
                        frag_c[0][n][1] += interm.y;
                    }
                }
                if (r1 < size_m)
                {
                    if constexpr (c_fp32)
                    {
                        float* c_ptr = gl_c_ptr_32 + r1 * size_n_stride + (n0 + n) * 8 + c;
                        frag_c[0][n][2] += *c_ptr++;
                        frag_c[0][n][3] += *c_ptr++;
                    }
                    else
                    {
                        rtc_half2* c_ptr = (rtc_half2*) (gl_c_ptr_16 + r1 * size_n_stride + (n0 + n) * 8 + c);
                        float2 interm = rtc_h2_to_f2(*c_ptr);
                        frag_c[0][n][2] += interm.x;
                        frag_c[0][n][3] += interm.y;
                    }
                }
            }
        }
        else
        {
            RTC_UNROLL
            for (int m = 0; m < TILEBLOCKS_M; ++m)
                RTC_UNROLL
                for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                {
                    int r0 = m * 16 + lane_id / 4;
                    int r1 = r0 + 8;
                    int c = (lane_id % 4) * 2;
                    if (r0 < size_m)
                    {
                        if constexpr (c_fp32)
                        {
                            float* c_ptr = gl_c_ptr_32 + r0 * size_n_stride + (n0 + n) * 8 + c;
                            frag_c[m][n][0] += *c_ptr++;
                            frag_c[m][n][1] += *c_ptr++;
                        }
                        else
                        {
                            rtc_half2* c_ptr = (rtc_half2*) (gl_c_ptr_16 + r0 * size_n_stride + (n0 + n) * 8 + c);
                            float2 interm = rtc_h2_to_f2(*c_ptr);
                            frag_c[m][n][0] += interm.x;
                            frag_c[m][n][1] += interm.y;
                        }
                    }
                    if (r1 < size_m)
                    {
                        if constexpr (c_fp32)
                        {
                            float* c_ptr = gl_c_ptr_32 + r1 * size_n_stride + (n0 + n) * 8 + c;
                            frag_c[m][n][2] += *c_ptr++;
                            frag_c[m][n][3] += *c_ptr++;
                        }
                        else
                        {
                            rtc_half2* c_ptr = (rtc_half2*) (gl_c_ptr_16 + r1 * size_n_stride + (n0 + n) * 8 + c);
                            float2 interm = rtc_h2_to_f2(*c_ptr);
                            frag_c[m][n][2] += interm.x;
                            frag_c[m][n][3] += interm.y;
                        }
                    }
                }
        }
    };

    auto write_sum_gl = [&]()
    {
        const int n0 = warp_id * FRAGS_N_PER_WARP;
        if constexpr (TILEBLOCKS_M == 1)
        {
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
            {
                int r0 = lane_id / 4;
                int r1 = r0 + 8;
                int c = (lane_id % 4) * 2;
                if (r0 < size_m)
                {
                    if constexpr (c_fp32)
                    {
                        float* c_ptr = gl_c_ptr_32 + r0 * size_n_stride + (n0 + n) * 8 + c;
                        *c_ptr++ = frag_c[0][n][0];
                        *c_ptr++ = frag_c[0][n][1];
                    }
                    else
                    {
                        rtc_half2* c_ptr = (rtc_half2*) (gl_c_ptr_16 + r0 * size_n_stride + (n0 + n) * 8 + c);
                        *c_ptr = rtc_f2_to_h2(frag_c[0][n][0], frag_c[0][n][1]);
                    }
                }
                if (r1 < size_m)
                {
                    if constexpr (c_fp32)
                    {
                        float* c_ptr = gl_c_ptr_32 + r1 * size_n_stride + (n0 + n) * 8 + c;
                        *c_ptr++ = frag_c[0][n][2];
                        *c_ptr++ = frag_c[0][n][3];
                    }
                    else
                    {
                        rtc_half2* c_ptr = (rtc_half2*) (gl_c_ptr_16 + r1 * size_n_stride + (n0 + n) * 8 + c);
                        *c_ptr = rtc_f2_to_h2(frag_c[0][n][2], frag_c[0][n][3]);
                    }
                }
            }
        }
        else
        {
            RTC_UNROLL
            for (int m = 0; m < TILEBLOCKS_M; ++m)
                RTC_UNROLL
                for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                {
                    int r0 = m * 16 + lane_id / 4;
                    int r1 = r0 + 8;
                    int c = (lane_id % 4) * 2;
                    if (r0 < size_m)
                    {
                        if constexpr (c_fp32)
                        {
                            float* c_ptr = gl_c_ptr_32 + r0 * size_n_stride + (n0 + n) * 8 + c;
                            *c_ptr++ = frag_c[m][n][0];
                            *c_ptr++ = frag_c[m][n][1];
                        }
                        else
                        {
                            rtc_half2* c_ptr = (rtc_half2*) (gl_c_ptr_16 + r0 * size_n_stride + (n0 + n) * 8 + c);
                            *c_ptr = rtc_f2_to_h2(frag_c[m][n][0], frag_c[m][n][1]);
                        }
                    }
                    if (r1 < size_m)
                    {
                        if constexpr (c_fp32)
                        {
                            float* c_ptr = gl_c_ptr_32 + r1 * size_n_stride + (n0 + n) * 8 + c;
                            *c_ptr++ = frag_c[m][n][2];
                            *c_ptr++ = frag_c[m][n][3];
                        }
                        else
                        {
                            rtc_half2* c_ptr = (rtc_half2*) (gl_c_ptr_16 + r1 * size_n_stride + (n0 + n) * 8 + c);
                            *c_ptr = rtc_f2_to_h2(frag_c[m][n][2], frag_c[m][n][3]);
                        }
                    }
                }
        }
    };

    auto fold_h = [&] ()
    {
        if constexpr (USE_H_ACC)
        {
            if constexpr (TILEBLOCKS_M == 1)
            {
                RTC_UNROLL
                for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                {
                    float2 f0 = rtc_h2_to_f2(frag_c_h[0][n][0]);
                    float2 f1 = rtc_h2_to_f2(frag_c_h[0][n][1]);
                    frag_c[0][n][0] += f0.x; frag_c[0][n][1] += f0.y;
                    frag_c[0][n][2] += f1.x; frag_c[0][n][3] += f1.y;
                    frag_c_h[0][n] = {};
                }
            }
            else
            {
                RTC_UNROLL
                for (int m = 0; m < TILEBLOCKS_M; ++m)
                    RTC_UNROLL
                    for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                    {
                        float2 f0 = rtc_h2_to_f2(frag_c_h[m][n][0]);
                        float2 f1 = rtc_h2_to_f2(frag_c_h[m][n][1]);
                        frag_c[m][n][0] += f0.x; frag_c[m][n][1] += f0.y;
                        frag_c[m][n][2] += f1.x; frag_c[m][n][3] += f1.y;
                        frag_c_h[m][n] = {};
                    }
            }
        }
    };

    auto reduce = [&] ()
    {
        if constexpr (USE_H_ACC) fold_h();

        threadblock_reduce();

        int lock_i = tiles_k - slice2_k - 1;
        int lock_d = slice2_k - slice2_k0 + 1;
        int* lock = &locks[slice_m * blocks_n + slice2_n];

        bool first = lock_i == 0;
        bool last = lock_i + lock_d == tiles_k;

        if constexpr (TILEBLOCKS_M == 1)
        {
            if (slots && !last)
            {
                if (!sub_k) write_slot(slot_base + blockIdx.x);
                rtc_barrier_release(lock, lock_d, false);
                clear_frag_c();
                return;
            }
        }

        rtc_barrier_acquire(lock, lock_i);

        if constexpr (TILEBLOCKS_M == 1)
        {
            if (slots && !first && !sub_k)
            {
                const int total = tiles_k * tiles_n;
                const int col_end = slice2_n * tiles_k + tiles_k - 1;
                for (int b = blockIdx.x + 1; b < num_slices; ++b)
                {
                    const int beg = total * b / num_slices;
                    if (beg > col_end) break;
                    if (total * (b + 1) / num_slices > beg) read_slot(slot_base + b);
                }
            }
        }

        if (!sub_k && !first && !slots) read_sum_gl();
        if (!sub_k && !last)            write_sum_gl();

        if (!sub_k && last)
        {
            if constexpr (shmem_out_had) write_sum_tile_sh();
            else                         write_sum_gl();
        }

        if constexpr (shmem_out_had)
        {
            if (last) __syncthreads();
            if (!sub_k && last) output_had_sh_gl();
        }

        rtc_barrier_release(lock, lock_d, last);
        clear_frag_c();
    };

    auto wait_stage = [&] ()
    {
        rtc_cp_async_wait<SH_STAGES - 2>();
        __syncthreads();
    };

    auto matmul = [&] (int buf)
    {
        if constexpr (TILEBLOCKS_M == 1)
        {
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
            {
                if constexpr (USE_H_ACC)
                    rtc_mma(frag_a[buf], frag_b[buf][n], frag_c_h[0][n]);
                else
                    rtc_mma(frag_a[buf], frag_b[buf][n], frag_c[0][n]);
            }
        }
        else
        {
            RTC_UNROLL
            for (int m = 0; m < TILEBLOCKS_M; ++m)
                RTC_UNROLL
                for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                {
                    if constexpr (USE_H_ACC)
                        rtc_mma(frag_a[m], frag_b[buf][n], frag_c_h[m][n]);
                    else
                        rtc_mma(frag_a[m], frag_b[buf][n], frag_c[m][n]);
                }
        }
    };

    RTC_UNROLL
    for (int i = 0; i < SH_STAGES - 1; ++i)
        async_load_gl();
    wait_stage();

    clear_frag_c();
    if constexpr (FRAG_STAGES > 1)
        load_frags(0);

    #define RTC_MAYBE_FOLD_H() if constexpr (USE_H_ACC) { if ((slice2_k & 15) == 15) fold_h(); }

    #define RTC_FSTAGE_OLD(_load, _mul) \
        async_load_gl(); \
        wait_stage(); \
        load_frags(_load); \
        matmul(_mul); \
        if (slice2_k == tiles_k - 1 || slice2_iters == 1) { reduce(); slice2_k0 = slice2_k + 1; } \
        else { RTC_MAYBE_FOLD_H(); } \
        advance2(); \
        if (!slice2_iters) break;

    #define RTC_FSTAGE(_load, _mul) \
        async_load_gl(); \
        wait_stage(); \
        matmul(_mul); \
        if (slice2_k == tiles_k - 1 || slice2_iters == 1) { reduce(); slice2_k0 = slice2_k + 1; } \
        else { RTC_MAYBE_FOLD_H(); } \
        advance2(); \
        if (!slice2_iters) break; \
        load_frags(_load);

    if constexpr (FRAG_STAGES == 1) { while (true) { RTC_FSTAGE_OLD(0, 0); } }
    if constexpr (FRAG_STAGES == 2) { while (true) { RTC_FSTAGE(1, 0); RTC_FSTAGE(0, 1); } }
    if constexpr (FRAG_STAGES == 3) { while (true) { RTC_FSTAGE(1, 0); RTC_FSTAGE(2, 1); RTC_FSTAGE(0, 2); } }
    if constexpr (FRAG_STAGES == 4) { while (true) { RTC_FSTAGE(1, 0); RTC_FSTAGE(2, 1); RTC_FSTAGE(3, 2); RTC_FSTAGE(0, 3); } }
    if constexpr (FRAG_STAGES == 5) { while (true) { RTC_FSTAGE(1, 0); RTC_FSTAGE(2, 1); RTC_FSTAGE(3, 2); RTC_FSTAGE(4, 3); RTC_FSTAGE(0, 4); } }

    #undef RTC_FSTAGE
    #undef RTC_FSTAGE_OLD
    #undef RTC_MAYBE_FOLD_H
}

#endif  // !RTC_ROCM
