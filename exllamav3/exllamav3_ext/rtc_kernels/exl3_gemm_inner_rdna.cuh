#pragma once

// Runtime-compiled (hipRTC) RDNA WMMA inner loop for EXL3 GEMM / MGEMM.
// Zero system/HIP headers; supports gfx12 (native 8-half WMMA), gfx11 (native 16-half WMMA),
// and gfx1030 (wave32 shuffle emulation).

#include "rtc_types.cuh"

#if RTC_ROCM

#include "rtc_compat.cuh"

#ifndef RTC_EXL3_GEMM_BASE_THREADS
    #define RTC_EXL3_GEMM_BASE_THREADS 256
#endif
#ifndef RTC_EXL3_SMEM_MAX_ROCM
    #define RTC_EXL3_SMEM_MAX_ROCM (64 * 1024)
#endif
#ifndef RTC_EXL3_SH_B_DQ_STRIDE
    #define RTC_EXL3_SH_B_DQ_STRIDE 18
#endif

#if defined(__GFX12__) && !defined(EXL3_FORCE_WMMA_EMULATION)
    #define RTC_RDNA_WMMA_GFX12 1
    #define RTC_RDNA_WMMA_EMU   0
#elif defined(__GFX11__) && !defined(EXL3_FORCE_WMMA_EMULATION)
    #define RTC_RDNA_WMMA_GFX12 0
    #define RTC_RDNA_WMMA_EMU   0
#else
    #define RTC_RDNA_WMMA_GFX12 0
    #define RTC_RDNA_WMMA_EMU   1
#endif

namespace rtc_rdna_wmma {

typedef _Float16 half8_t  __attribute__((ext_vector_type(8)));
typedef _Float16 half16_t __attribute__((ext_vector_type(16)));
typedef float    float8_t __attribute__((ext_vector_type(8)));

struct FragA
{
#if RTC_RDNA_WMMA_GFX12
    half8_t data;
#else
    half16_t data;
#endif
};

struct FragB
{
#if RTC_RDNA_WMMA_GFX12
    half8_t data;
#else
    half16_t data;
#endif
};

struct FragC
{
    float8_t data;
    RTC_INLINE void clear()
    {
        RTC_UNROLL
        for (int i = 0; i < 8; ++i) ((float*) &data)[i] = 0.0f;
    }
    RTC_INLINE float& operator[](int i) { return ((float*) &data)[i]; }
    RTC_INLINE const float& operator[](int i) const { return ((const float*) &data)[i]; }
};

RTC_INLINE int frag_c_col(int lane, int i)
{
#if RTC_RDNA_WMMA_GFX12
    return i + ((lane & 16) >> 1);
#else
    return (i << 1) + (lane >> 4);
#endif
}

RTC_INLINE void load_matrix_a(FragA& frag, const rtc_half* A, int stride)
{
    const int lane = threadIdx.x & 31;
    const int row = lane & 15;
    const _Float16* src = reinterpret_cast<const _Float16*>(A);
#if RTC_RDNA_WMMA_GFX12
    const int k0 = (lane & 16) >> 1;
    frag.data = *reinterpret_cast<const half8_t*>(src + row * stride + k0);
#else
    frag.data = *reinterpret_cast<const half16_t*>(src + row * stride);
#endif
}

RTC_INLINE void load_matrix_b(FragB& frag, const rtc_half* B, int stride)
{
    const int lane = threadIdx.x & 31;
    const int col = lane & 15;
    const _Float16* src = reinterpret_cast<const _Float16*>(B);
#if RTC_RDNA_WMMA_GFX12
    const int k0 = (lane & 16) >> 1;
    RTC_UNROLL
    for (int k = 0; k < 8; ++k)
        ((_Float16*) &frag.data)[k] = src[(k0 + k) * stride + col];
#else
    RTC_UNROLL
    for (int k = 0; k < 16; ++k)
        ((_Float16*) &frag.data)[k] = src[k * stride + col];
#endif
}

#if RTC_RDNA_WMMA_EMU
RTC_INLINE float8_t emu_mma_f32_f16(half16_t x, half16_t y, float8_t c)
{
    const _Float16* yp = (const _Float16*) &y;
    const int* x_words = (const int*) &x;
    const int hi = (threadIdx.x >> 4) & 1;
    RTC_UNROLL
    for (int v = 0; v < 8; ++v)
    {
        const int src_lane = 2 * v + hi;
        int xr[8];
        RTC_UNROLL
        for (int j = 0; j < 8; ++j) xr[j] = rtc_shfl(x_words[j], src_lane);
        const _Float16* xp = (const _Float16*) xr;
        float s = 0.0f;
        RTC_UNROLL
        for (int k = 0; k < 16; ++k) s = fmaf((float) xp[k], (float) yp[k], s);
        c[v] += s;
    }
    return c;
}
#endif

RTC_INLINE void mma_sync(FragC& c, const FragA& a, const FragB& b)
{
#if RTC_RDNA_WMMA_GFX12
    c.data = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(b.data, a.data, c.data);
#elif RTC_RDNA_WMMA_EMU
    c.data = emu_mma_f32_f16(b.data, a.data, c.data);
#else
    c.data = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b.data, a.data, c.data);
#endif
}

}  // namespace rtc_rdna_wmma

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
    int size_n_stride = 0
)
{
    if (size_n_stride == 0) size_n_stride = size_n;

    constexpr int TILEBLOCKS_M = TILESIZE_M / 16;
    constexpr int TILEBLOCKS_K = TILESIZE_K / 16;
    constexpr int TILEBLOCKS_N = TILESIZE_N / 16;
    constexpr int NUM_WARPS = RTC_EXL3_GEMM_BASE_THREADS / 32;
    constexpr int FRAGS_N_PER_WARP = TILEBLOCKS_N / NUM_WARPS;

    constexpr int SH_A_STRIDE = TILESIZE_K + 8;
    constexpr int sh_a_stage_size = TILESIZE_M * SH_A_STRIDE;
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int sh_b_stage_size = TILEBLOCKS_K * TILEBLOCKS_N * TILE_U16;
    constexpr int SH_B_DQ_STRIDE = RTC_EXL3_SH_B_DQ_STRIDE;
    constexpr int sh_b_dq_size = NUM_WARPS * TILEBLOCKS_K * 16 * SH_B_DQ_STRIDE;

    constexpr int sh_c_reduce = (TILEBLOCKS_K > 1)
        ? (8 * RTC_EXL3_GEMM_BASE_THREADS * FRAGS_N_PER_WARP) : 0;
    constexpr int sh_c_size = RTC_MAX(sh_c_reduce, shmem_out_had ? TILESIZE_N * TILESIZE_M : 0);

    static_assert(RTC_EXL3_GEMM_BASE_THREADS == 256, "BASE_THREADS must be 256");
    static_assert(TILESIZE_M == 16, "RDNA inner requires TILESIZE_M == 16");
    static_assert(TILESIZE_K % 16 == 0, "Invalid TILESIZE_K");
    static_assert(TILESIZE_N % 128 == 0, "Invalid TILESIZE_N");
    static_assert(TILEBLOCKS_N % NUM_WARPS == 0, "TILEBLOCKS_N must divide NUM_WARPS");
    static_assert(FRAGS_N_PER_WARP >= 1, "FRAGS_N_PER_WARP must be >= 1");
    static_assert(
        RTC_EXL3_SMEM_MAX_ROCM >= 2 * SH_STAGES * sh_a_stage_size
                                + 2 * SH_STAGES * sh_b_stage_size
                                + 2 * sh_b_dq_size
                                + 4 * sh_c_size,
        "Insufficient LDS for RDNA shape"
    );

    extern __shared__ uint4 shared_raw[];
    rtc_half* sh_a    = (rtc_half*) shared_raw;
    u16*      sh_b    = (u16*) (sh_a + SH_STAGES * sh_a_stage_size);
    rtc_half* sh_b_dq = (rtc_half*) (sh_b + SH_STAGES * sh_b_stage_size);
    float*    sh_c    = (float*) (sh_b_dq + sh_b_dq_size);

    const int t       = threadIdx.x % RTC_EXL3_GEMM_BASE_THREADS;
    const int sub_k   = threadIdx.x / RTC_EXL3_GEMM_BASE_THREADS;
    const int warp_id = t / 32;
    const int lane_id = t % 32;
    const int c_row   = lane_id & 15;

    const int tiles_k       = size_k / TILESIZE_K;
    const int tiles_n       = size_n / TILESIZE_N;
    const int blocks_n      = tiles_n * TILEBLOCKS_N;
    const int blocks_n_full = size_n_stride / 16;

    const int num_slices = gridDim.x;
    const int slice_beg  = tiles_k * tiles_n * blockIdx.x / num_slices;
    const int slice_end  = tiles_k * tiles_n * (blockIdx.x + 1) / num_slices;
    const int slice_len  = slice_end - slice_beg;
    if (slice_len < 1) return;

    auto index_k = [&] (int slice_i) { return slice_i % tiles_k; };
    auto index_n = [&] (int slice_i) { return slice_i / tiles_k; };
    const int slice_m = 0;

    // Pipe 0: global -> LDS
    int slice0_k     = index_k(slice_beg);
    int slice0_n     = index_n(slice_beg);
    int slice0_iters = slice_len;

    const int gl_a_stride_m = TILESIZE_M * size_k;
    constexpr int gl_a_stride_k = TILESIZE_K;
    const rtc_half* gl_a_ptr = A + slice_m * gl_a_stride_m + slice0_k * gl_a_stride_k;
    rtc_half* sh0_a_ptr = sh_a + (slice0_iters % SH_STAGES) * sh_a_stage_size;

    constexpr int A_VEC_PER_ROW = TILESIZE_K / 8;
    constexpr int load_a_iters  = RTC_CEIL_DIV(TILESIZE_M * A_VEC_PER_ROW, RTC_EXL3_GEMM_BASE_THREADS);
    bool pred_a_gl[load_a_iters];
    int  load_a_gl[load_a_iters];
    int  load_a_sh[load_a_iters];
    RTC_UNROLL
    for (int i = 0; i < load_a_iters; ++i)
    {
        int idx = i * RTC_EXL3_GEMM_BASE_THREADS + t;
        int k = idx % A_VEC_PER_ROW;
        int m = idx / A_VEC_PER_ROW;
        load_a_gl[i] = m * (size_k / 8) + k;
        load_a_sh[i] = m * (SH_A_STRIDE / 8) + k;
        pred_a_gl[i] = (idx < TILESIZE_M * A_VEC_PER_ROW) && (m < size_m);
    }

    const int gl_b_stride_k = blocks_n_full * TILEBLOCKS_K * TILE_U16;
    constexpr int gl_b_stride_n = TILEBLOCKS_N * TILE_U16;
    const u16* gl_b_ptr = B + slice0_k * gl_b_stride_k + slice0_n * gl_b_stride_n;
    u16* sh0_b_ptr = sh_b + (slice0_iters % SH_STAGES) * sh_b_stage_size;

    constexpr int load_b_iters = RTC_CEIL_DIV(sh_b_stage_size / 8, RTC_EXL3_GEMM_BASE_THREADS);
    bool pred_b_gl[load_b_iters];
    int  load_b_gl[load_b_iters];
    RTC_UNROLL
    for (int i = 0; i < load_b_iters; ++i)
    {
        int idx = i * RTC_EXL3_GEMM_BASE_THREADS + t;
        int n = idx % (gl_b_stride_n / 8);
        int k = idx / (gl_b_stride_n / 8);
        load_b_gl[i] = k * (blocks_n_full * TILE_U16 / 8) + n;
        pred_b_gl[i] = idx < sh_b_stage_size / 8;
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
            gl_a_ptr = A + slice_m * gl_a_stride_m;
            gl_b_ptr = B + slice0_n * gl_b_stride_n;
        }
        else
        {
            gl_a_ptr += gl_a_stride_k;
            gl_b_ptr += gl_b_stride_k;
        }
    };

    // Pipe 1: LDS -> registers
    int slice1_k     = slice0_k;
    int slice1_n     = slice0_n;
    int slice1_iters = slice0_iters;

    rtc_half* sh1_a_ptr = sh_a + (slice1_iters % SH_STAGES) * sh_a_stage_size;
    u16*      sh1_b_ptr = sh_b + (slice1_iters % SH_STAGES) * sh_b_stage_size;

    auto advance1 = [&] ()
    {
        slice1_k++;
        slice1_iters--;

        int stage = slice1_iters % SH_STAGES;
        sh1_a_ptr = sh_a + stage * sh_a_stage_size;
        sh1_b_ptr = sh_b + stage * sh_b_stage_size;

        if (slice1_k >= tiles_k) { slice1_k = 0; slice1_n++; }
    };

    // Pipe 2: matmul & reduction
    int slice2_k     = slice0_k;
    int slice2_k0    = slice0_k;
    int slice2_n     = slice0_n;
    int slice2_iters = slice0_iters;

    constexpr int gl_c_stride_n = TILESIZE_N;
    const int gl_c_stride_m = TILESIZE_M * size_n_stride;

    rtc_half* gl_c_ptr_16 = ((rtc_half*) C) + slice_m * gl_c_stride_m + slice2_n * gl_c_stride_n;
    float*    gl_c_ptr_32 = ((float*) C)    + slice_m * gl_c_stride_m + slice2_n * gl_c_stride_n;

    rtc_rdna_wmma::FragA frag_a[FRAG_STAGES][TILEBLOCKS_M];
    rtc_rdna_wmma::FragB frag_b[FRAG_STAGES][FRAGS_N_PER_WARP];
    rtc_rdna_wmma::FragC frag_c[TILEBLOCKS_M][FRAGS_N_PER_WARP];

    auto advance2 = [&] ()
    {
        slice2_k++;
        slice2_iters--;

        if (slice2_k >= tiles_k)
        {
            slice2_k = 0;
            slice2_k0 = 0;
            slice2_n++;
            if constexpr (c_fp32) gl_c_ptr_32 += gl_c_stride_n;
            else                  gl_c_ptr_16 += gl_c_stride_n;
        }
    };

    auto clear_frag_c = [&] ()
    {
        RTC_UNROLL
        for (int m = 0; m < TILEBLOCKS_M; ++m)
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                frag_c[m][n].clear();
    };

    auto load_gl = [&] ()
    {
        if (sub_k) return;
        if (!slice0_iters) return;

        {
            const uint4* gl = (const uint4*) gl_a_ptr;
            uint4* sh = (uint4*) sh0_a_ptr;
            RTC_UNROLL
            for (int i = 0; i < load_a_iters; ++i)
                if (pred_a_gl[i]) sh[load_a_sh[i]] = gl[load_a_gl[i]];
        }
        {
            const uint4* gl = (const uint4*) gl_b_ptr;
            uint4* sh = (uint4*) sh0_b_ptr;
            RTC_UNROLL
            for (int i = 0; i < load_b_iters; ++i)
                if (pred_b_gl[i]) sh[i * RTC_EXL3_GEMM_BASE_THREADS + t] = gl[load_b_gl[i]];
        }
        advance0();
    };

    const RtcDqLaneMeta<bits, half_k> dq_meta(lane_id);

    auto load_frags = [&] (int buf)
    {
        if (!slice1_iters) return;

        RTC_UNROLL
        for (int m = 0; m < TILEBLOCKS_M; ++m)
        {
            const rtc_half* a_ptr = sh1_a_ptr + m * 16 * SH_A_STRIDE + sub_k * 16;
            rtc_rdna_wmma::load_matrix_a(frag_a[buf][m], a_ptr, SH_A_STRIDE);
        }

        RTC_UNROLL
        for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
        {
            const int n_idx = warp_id * FRAGS_N_PER_WARP + n;
            rtc_half* B_lds = sh_b_dq + (warp_id + sub_k * NUM_WARPS) * 16 * SH_B_DQ_STRIDE;
            const u32* b_quant = (const u32*) (sh1_b_ptr + (sub_k * TILEBLOCKS_N + n_idx) * TILE_U16);

            RtcFragB frag0, frag1;
            rtc_dq_dispatch_pre<bits, cb, half_k>(b_quant, dq_meta, frag0, frag1);

            rtc_half2 n0 = rtc_shfl_down_h2(frag0[0], 4);
            rtc_half2 n1 = rtc_shfl_down_h2(frag0[1], 4);
            rtc_half2 n2 = rtc_shfl_down_h2(frag1[0], 4);
            rtc_half2 n3 = rtc_shfl_down_h2(frag1[1], 4);

            if (!(lane_id & 4))
            {
                const int r0 = (lane_id % 4) * 2;
                const int r1 = r0 + 1;
                const int r2 = r0 + 8;
                const int r3 = r0 + 9;
                const int c0 = (lane_id / 8) * 2;
                const int c1 = c0 + 8;

                #define RTC_B_IDX(row, col) ((row) * SH_B_DQ_STRIDE + (col))
                B_lds[RTC_B_IDX(r0, c0)]     = rtc_h2_lo(frag0[0]);
                B_lds[RTC_B_IDX(r0, c0 + 1)] = rtc_h2_lo(n0);
                B_lds[RTC_B_IDX(r1, c0)]     = rtc_h2_hi(frag0[0]);
                B_lds[RTC_B_IDX(r1, c0 + 1)] = rtc_h2_hi(n0);

                B_lds[RTC_B_IDX(r2, c0)]     = rtc_h2_lo(frag0[1]);
                B_lds[RTC_B_IDX(r2, c0 + 1)] = rtc_h2_lo(n1);
                B_lds[RTC_B_IDX(r3, c0)]     = rtc_h2_hi(frag0[1]);
                B_lds[RTC_B_IDX(r3, c0 + 1)] = rtc_h2_hi(n1);

                B_lds[RTC_B_IDX(r0, c1)]     = rtc_h2_lo(frag1[0]);
                B_lds[RTC_B_IDX(r0, c1 + 1)] = rtc_h2_lo(n2);
                B_lds[RTC_B_IDX(r1, c1)]     = rtc_h2_hi(frag1[0]);
                B_lds[RTC_B_IDX(r1, c1 + 1)] = rtc_h2_hi(n2);

                B_lds[RTC_B_IDX(r2, c1)]     = rtc_h2_lo(frag1[1]);
                B_lds[RTC_B_IDX(r2, c1 + 1)] = rtc_h2_lo(n3);
                B_lds[RTC_B_IDX(r3, c1)]     = rtc_h2_hi(frag1[1]);
                B_lds[RTC_B_IDX(r3, c1 + 1)] = rtc_h2_hi(n3);
                #undef RTC_B_IDX
            }

            rtc_syncwarp();
            rtc_rdna_wmma::load_matrix_b(frag_b[buf][n], B_lds, SH_B_DQ_STRIDE);
            rtc_syncwarp();
        }
        advance1();
    };

    auto matmul = [&] (int buf)
    {
        RTC_UNROLL
        for (int m = 0; m < TILEBLOCKS_M; ++m)
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                rtc_rdna_wmma::mma_sync(frag_c[m][n], frag_a[buf][m], frag_b[buf][n]);
    };

    auto threadblock_reduce = [&] ()
    {
        if constexpr (TILEBLOCKS_K > 1)
        {
            for (int src = 1; src < TILEBLOCKS_K; ++src)
            {
                if (sub_k == src)
                {
                    float* sh_red = sh_c + 8 * FRAGS_N_PER_WARP * t;
                    RTC_UNROLL
                    for (int m = 0; m < TILEBLOCKS_M; ++m)
                        RTC_UNROLL
                        for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                            RTC_UNROLL
                            for (int j = 0; j < 8; ++j) *sh_red++ = frag_c[m][n][j];
                }
                __syncthreads();
                if (sub_k == 0)
                {
                    float* sh_red = sh_c + 8 * FRAGS_N_PER_WARP * t;
                    RTC_UNROLL
                    for (int m = 0; m < TILEBLOCKS_M; ++m)
                        RTC_UNROLL
                        for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                            RTC_UNROLL
                            for (int j = 0; j < 8; ++j) frag_c[m][n][j] += *sh_red++;
                }
                __syncthreads();
            }
        }
    };

    auto out_col = [&] (int n, int j)
    {
        return (warp_id * FRAGS_N_PER_WARP + n) * 16 + rtc_rdna_wmma::frag_c_col(lane_id, j);
    };

    auto read_sum_gl = [&] ()
    {
        RTC_UNROLL
        for (int m = 0; m < TILEBLOCKS_M; ++m)
        {
            int row = m * 16 + c_row;
            if (row >= size_m) continue;
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                RTC_UNROLL
                for (int j = 0; j < 8; ++j)
                {
                    int col = out_col(n, j);
                    if constexpr (c_fp32)
                        frag_c[m][n][j] += gl_c_ptr_32[row * size_n_stride + col];
                    else
                        frag_c[m][n][j] += rtc_h_to_f(gl_c_ptr_16[row * size_n_stride + col]);
                }
        }
    };

    auto write_sum_gl = [&] ()
    {
        RTC_UNROLL
        for (int m = 0; m < TILEBLOCKS_M; ++m)
        {
            int row = m * 16 + c_row;
            if (row >= size_m) continue;
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                RTC_UNROLL
                for (int j = 0; j < 8; ++j)
                {
                    int col = out_col(n, j);
                    if constexpr (c_fp32)
                        gl_c_ptr_32[row * size_n_stride + col] = frag_c[m][n][j];
                    else
                        gl_c_ptr_16[row * size_n_stride + col] = rtc_f_to_h(frag_c[m][n][j]);
                }
        }
    };

    auto write_sum_tile_sh = [&] ()
    {
        RTC_UNROLL
        for (int m = 0; m < TILEBLOCKS_M; ++m)
        {
            int row = m * 16 + c_row;
            if (row >= size_m) continue;
            RTC_UNROLL
            for (int n = 0; n < FRAGS_N_PER_WARP; ++n)
                RTC_UNROLL
                for (int j = 0; j < 8; ++j)
                    sh_c[row * TILESIZE_N + out_col(n, j)] = frag_c[m][n][j];
        }
    };

    auto output_had_sh_gl = [&] ()
    {
        int sh_warp = warp_id;
        constexpr int active_warps = RTC_EXL3_GEMM_BASE_THREADS / 32;
        for (;; sh_warp += active_warps)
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

    auto reduce = [&] ()
    {
        threadblock_reduce();

        int lock_i = tiles_k - slice2_k - 1;
        int lock_d = slice2_k - slice2_k0 + 1;
        int* lock = &locks[slice_m * blocks_n + slice2_n];

        rtc_barrier_acquire(lock, lock_i);

        bool first = lock_i == 0;
        bool last  = lock_i + lock_d == tiles_k;

        if (!sub_k && !first) read_sum_gl();
        if (!sub_k && !last)  write_sum_gl();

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

    auto wait_stage = [&] () { __syncthreads(); };

    RTC_UNROLL
    for (int i = 0; i < SH_STAGES - 1; ++i)
        load_gl();
    wait_stage();

    clear_frag_c();
    if constexpr (FRAG_STAGES > 1)
        load_frags(0);

    #define RTC_FSTAGE_OLD(_load, _mul) \
        load_gl(); \
        wait_stage(); \
        load_frags(_load); \
        matmul(_mul); \
        if (slice2_k == tiles_k - 1 || slice2_iters == 1) { reduce(); slice2_k0 = slice2_k + 1; } \
        advance2(); \
        if (!slice2_iters) break;

    #define RTC_FSTAGE(_load, _mul) \
        load_gl(); \
        wait_stage(); \
        matmul(_mul); \
        if (slice2_k == tiles_k - 1 || slice2_iters == 1) { reduce(); slice2_k0 = slice2_k + 1; } \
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
}

#endif  // RTC_ROCM
