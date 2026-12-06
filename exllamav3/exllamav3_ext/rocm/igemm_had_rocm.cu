// ROCm INT8 WMMA GEMM for RDNA3 (gfx1100/gfx1101/gfx1151) and RDNA4 (gfx1200/gfx1201),
// with rdna_wmma_emu fallback for targets without native WMMA.
//
// Implements:
//   - igemm_had_dequant: a [M, K] int8 @ b [N, K]^T int8 + fused 128-pt output Hadamard +
//     row_scales[m] * w_scale + optional svh -> y [M, N] fp16/fp32 (zero int32 scratch).
//   - igemm_recon:       a [M, K] int8 @ b [N, K]^T int8 -> c [M, N] int32 (any K%4==0, N%4==0).
//
// RDNA INT8 WMMA (v_wmma_i32_16x16x16_iu8):
//   - gfx11 (RDNA3): 1x FP16 WMMA rate (512 ops/clk/CU), still saving ~2x weight/activation/
//     reconstruct traffic and fusing the 128-pt output Hadamard + dequant + svh epilogue.
//   - gfx12 (RDNA4): 2x FP16 WMMA rate (2048 ops/clk/CU) plus the same bandwidth/fusion savings.
// Passing operands in (B, A, C) order gives every lane 8 elements of the SAME output row
// (row = lane & 15):
//   - gfx11 / emu: 16B/lane operands (all 16 K bytes), C cols = 2*i + (lane >> 4)
//   - gfx12:       8B/lane operands (K = 8*(lane >> 4)..+7), C cols = i + 8*(lane >> 4) (contiguous)
//
// LDS layout: double-buffered A + B (32 KB for BM=128, 24 KB for BM=64), bank-conflict-free
// XOR swizzle `chunk16 ^ ((row >> 1) & 3)` achieving 100% peak LDS bandwidth on both 16B writes
// and gfx11 16B / gfx12 8B WMMA reads. The Hadamard epilogue aliases the same LDS in 32-row
// passes (32 * 132 * 4 = 16,896 B), so total LDS never exceeds 32 KB (2+ blocks/WGP).

#include <cuda_fp16.h>
#include "../hgemm.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "../quant/hadamard_inner.cuh"
#include "rdna_wmma_emu.cuh"
#include <limits>

namespace igemm_had_rocm
{

constexpr int BN = 128;
constexpr int BK = 64;
constexpr int THREADS = 256;
constexpr int GROUP_M = 8;
constexpr int EPI_ROWS = 32;
constexpr int EPI_STRIDE = 132;  // 128 + 4 ints (16B aligned, bank-conflict-free)

#if defined(__GFX12__) && !defined(EXL3_WMMA_EMULATED)
    #define IGEMM_ROCM_GFX12 1
    typedef int wmma_op_t __attribute__((ext_vector_type(2)));
#else
    #define IGEMM_ROCM_GFX12 0
    typedef int wmma_op_t __attribute__((ext_vector_type(4)));
#endif
typedef int v8i_t __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
typedef int32_t i32x4_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ v8i_t wmma_i8(wmma_op_t b, wmma_op_t a, v8i_t c)
{
#if IGEMM_ROCM_GFX12
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b, true, a, c, false);
#elif defined(EXL3_WMMA_EMULATED)
    return rdna_wmma_emu::mma_i32_i8<true, true, false>(b, a, c);
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, c, false);
#endif
}

// Bank-conflict-free byte offset within a [rows, BK=64] int8 LDS tile for 16-byte chunk `c16` (0..3).
// Even rows occupy banks 0..15 and odd rows occupy banks 16..31; XORing c16 with (row >> 1) & 3
// maps every 16-row WMMA read evenly across all 32 LDS banks (2 lanes/bank = peak 128 B/cycle).
__device__ __forceinline__ int swz_off(int row, int c16)
{
    return (row << 6) + ((c16 ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ wmma_op_t load_wmma_op(const int8_t* __restrict__ tile, int row, int c16, int lane_hi)
{
    int off = swz_off(row, c16);
#if IGEMM_ROCM_GFX12
    off += lane_hi << 3;
#else
    (void) lane_hi;
#endif
    return *(const wmma_op_t*) (tile + off);
}

__device__ __forceinline__ void sched_barrier_all()
{
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
}

// Bounds-checked 16-byte load for arbitrary K % 4 == 0 tails (zero-padded past K).
__device__ __forceinline__ u32x4_t load_i8x16_checked(const int8_t* __restrict__ row_ptr, int k0, int K, bool row_ok)
{
    u32x4_t v = { 0u, 0u, 0u, 0u };
    if (row_ok)
    {
        if (k0 + 16 <= K)
        {
            v = *(const u32x4_t*) (row_ptr + k0);
        }
        else
        {
            if (k0 + 0  < K) v[0] = *(const uint32_t*) (row_ptr + k0 + 0);
            if (k0 + 4  < K) v[1] = *(const uint32_t*) (row_ptr + k0 + 4);
            if (k0 + 8  < K) v[2] = *(const uint32_t*) (row_ptr + k0 + 8);
            if (k0 + 12 < K) v[3] = *(const uint32_t*) (row_ptr + k0 + 12);
        }
    }
    return v;
}

// Fused INT8 WMMA GEMM + 128-point output Hadamard + dequantization + optional svh epilogue.
// Requires K % 64 == 0 and N % 128 == 0.
template <int BM, int MWARPS, int NWARPS, bool OUT_F32, bool HAS_SVH>
__global__ __launch_bounds__(THREADS, 2)
void igemm_had_rdna_kernel
(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    void* __restrict__ Y,
    const float* __restrict__ row_scales,
    const half* __restrict__ svh,
    const float w_scale_r,
    const int M,
    const int N,
    const int K,
    const int64_t ldy
)
{
    static_assert(MWARPS * NWARPS == THREADS / 32, "expected 8 waves");
    static_assert(BM == MWARPS * 32, "expected WM=32 per wave");
    static_assert(BN % NWARPS == 0, "NWARPS must divide BN");
    constexpr int WM = BM / MWARPS;        // 32
    constexpr int WN = BN / NWARPS;        // 64 (BM=128) or 32 (BM=64)
    constexpr int MT = WM / 16;            // 2
    constexpr int NT = WN / 16;            // 4 (BM=128) or 2 (BM=64)
    constexpr int A_LOADS = BM / 64;       // 2 (BM=128) or 1 (BM=64)
    constexpr int B_LOADS = BN / 64;       // 2
    constexpr int A_STAGE_BYTES = BM * BK;
    constexpr int B_STAGE_BYTES = BN * BK;

    union SharedMem
    {
        struct
        {
            alignas(16) int8_t a[2][A_STAGE_BYTES];
            alignas(16) int8_t b[2][B_STAGE_BYTES];
        } gemm;
        alignas(16) int32_t epi[EPI_ROWS][EPI_STRIDE];
    };
    static_assert(sizeof(SharedMem) <= 32768, "LDS exceeds 32 KB target");
    __shared__ SharedMem smem;

    // Grouped tile rasterization for L2/Infinity Cache reuse of A and B
    const int tiles_m = CEIL_DIVIDE(M, BM);
    const int tiles_n = N / BN;
    const int tiles_in_group = GROUP_M * tiles_n;
    const int tile_id = blockIdx.x;
    const int group_id = tile_id / tiles_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = MIN(tiles_m - first_m, GROUP_M);
    const int in_group = tile_id - group_id * tiles_in_group;
    const int block_m = first_m + (in_group % group_size_m);
    const int block_n = in_group / group_size_m;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_hi = lane >> 4;
    const int m_warp = warp_id / NWARPS;
    const int n_warp = warp_id % NWARPS;

    const int m0 = block_m * BM;
    const int n0 = block_n * BN;

    // Cooperative global -> LDS load coordinates (64 rows x 4 chunks of 16 bytes per pass).
    // Rows past M are clamped to row m0 (always valid since m0 < M); their outputs are masked
    // out in the epilogue, eliminating divergent branches inside the K-loop.
    const int load_r0 = tid >> 2;          // 0..63
    const int load_c16 = tid & 3;          // 0..3
    const int load_k_off = load_c16 << 4;  // 0, 16, 32, 48

    const int8_t* a_base = A + (size_t) m0 * K;
    const int8_t* b_base = B + (size_t) n0 * K;
    uint32_t a_gl_off[A_LOADS];
    int a_lds_off[A_LOADS];
    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i)
    {
        int r = i * 64 + load_r0;
        int r_clamped = (m0 + r < M) ? r : 0;
        a_gl_off[i] = (uint32_t) r_clamped * (uint32_t) K + (uint32_t) load_k_off;
        a_lds_off[i] = swz_off(r, load_c16);
    }

    uint32_t b_gl_off[B_LOADS];
    int b_lds_off[B_LOADS];
    #pragma unroll
    for (int i = 0; i < B_LOADS; ++i)
    {
        int r = i * 64 + load_r0;
        b_gl_off[i] = (uint32_t) r * (uint32_t) K + (uint32_t) load_k_off;
        b_lds_off[i] = swz_off(r, load_c16);
    }

    // Initialize accumulators
    v8i_t acc[MT][NT];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < NT; ++n)
            acc[m][n] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const int num_k_tiles = K / BK;
    u32x4_t reg_a[A_LOADS];
    u32x4_t reg_b[B_LOADS];

    // Prologue: load K-tile 0 into stage 0
    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i)
        reg_a[i] = *(const u32x4_t*) (a_base + a_gl_off[i]);
    #pragma unroll
    for (int i = 0; i < B_LOADS; ++i)
        reg_b[i] = *(const u32x4_t*) (b_base + b_gl_off[i]);
    a_base += BK;
    b_base += BK;
    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i)
        *(u32x4_t*) (smem.gemm.a[0] + a_lds_off[i]) = reg_a[i];
    #pragma unroll
    for (int i = 0; i < B_LOADS; ++i)
        *(u32x4_t*) (smem.gemm.b[0] + b_lds_off[i]) = reg_b[i];
    __syncthreads();

    const int a_row_base = m_warp * WM + lane16;
    const int b_row_base = n_warp * WN + lane16;

    auto compute_tile = [&] (const int8_t* sa, const int8_t* sb)
    {
        wmma_op_t a_op[2][MT];
        wmma_op_t b_op[2][NT];
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            a_op[0][m] = load_wmma_op(sa, a_row_base + m * 16, 0, lane_hi);
        #pragma unroll
        for (int n = 0; n < NT; ++n)
            b_op[0][n] = load_wmma_op(sb, b_row_base + n * 16, 0, lane_hi);
        sched_barrier_all();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            const int st = ks & 1;
            const int nst = st ^ 1;
            if (ks < 3)
            {
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    a_op[nst][m] = load_wmma_op(sa, a_row_base + m * 16, ks + 1, lane_hi);
                #pragma unroll
                for (int n = 0; n < NT; ++n)
                    b_op[nst][n] = load_wmma_op(sb, b_row_base + n * 16, ks + 1, lane_hi);
                sched_barrier_all();
            }

            #pragma unroll
            for (int m = 0; m < MT; ++m)
                #pragma unroll
                for (int n = 0; n < NT; ++n)
                    acc[m][n] = wmma_i8(b_op[st][n], a_op[st][m], acc[m][n]);
            sched_barrier_all();
        }
    };

    // Main double-buffered K-loop (branchless): prefetch tile k+1 into registers while executing
    // tile k WMMAs. Peeling the last K-tile prevents MachineSink from sinking WMMAs past __syncthreads().
    for (int kt = 0; kt < num_k_tiles - 1; ++kt)
    {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;

        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i)
            reg_a[i] = *(const u32x4_t*) (a_base + a_gl_off[i]);
        #pragma unroll
        for (int i = 0; i < B_LOADS; ++i)
            reg_b[i] = *(const u32x4_t*) (b_base + b_gl_off[i]);
        a_base += BK;
        b_base += BK;
        sched_barrier_all();

        compute_tile(smem.gemm.a[cur], smem.gemm.b[cur]);

        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i)
            *(u32x4_t*) (smem.gemm.a[nxt] + a_lds_off[i]) = reg_a[i];
        #pragma unroll
        for (int i = 0; i < B_LOADS; ++i)
            *(u32x4_t*) (smem.gemm.b[nxt] + b_lds_off[i]) = reg_b[i];
        __syncthreads();
    }

    // Final K-tile
    {
        const int last = (num_k_tiles - 1) & 1;
        compute_tile(smem.gemm.a[last], smem.gemm.b[last]);
    }

    // Drain GEMM LDS reads before reusing LDS for epilogue staging
    __syncthreads();

    half4 svh_v;
    if constexpr (HAS_SVH)
        svh_v = ((const half4*) (svh + n0))[lane];

    // Epilogue: 32-row passes through smem.epi -> 128-pt Hadamard + row_scales * w_scale_r + svh
    #pragma unroll
    for (int pass = 0; pass < MWARPS; ++pass)
    {
        const int pass_m0 = m0 + pass * EPI_ROWS;
        if (pass_m0 >= M) break;

        if (m_warp == pass)
        {
            #pragma unroll
            for (int m = 0; m < MT; ++m)
            {
                const int lr = m * 16 + lane16;
                #pragma unroll
                for (int n = 0; n < NT; ++n)
                {
                    const int nc = n_warp * WN + n * 16;
#if IGEMM_ROCM_GFX12
                    const int c0 = nc + (lane_hi << 3);
                    int4 v0 = make_int4(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
                    int4 v1 = make_int4(acc[m][n][4], acc[m][n][5], acc[m][n][6], acc[m][n][7]);
                    *(int4*) (&smem.epi[lr][c0])     = v0;
                    *(int4*) (&smem.epi[lr][c0 + 4]) = v1;
#else
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        smem.epi[lr][nc + (i << 1) + lane_hi] = acc[m][n][i];
#endif
                }
            }
        }
        __syncthreads();

        // All 8 waves cooperate: 4 rows per wave across 32 rows
        #pragma unroll
        for (int r = 0; r < EPI_ROWS / 8; ++r)
        {
            const int lr = warp_id + r * 8;
            const int gm = pass_m0 + lr;
            if (gm >= M) continue;

            int4 vi = ((const int4*) smem.epi[lr])[lane];
            float v0 = (float) vi.x;
            float v1 = (float) vi.y;
            float v2 = (float) vi.z;
            float v3 = (float) vi.w;
            float s0 = v0 + v1, d0 = v0 - v1;
            float s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1;
            float h2 = s0 - s1, h3 = d0 - d1;
            shuffle_had_f4x32(h0, h1, h2, h3, lane);

            float sc = row_scales[gm] * w_scale_r;
            h0 *= sc; h1 *= sc; h2 *= sc; h3 *= sc;

            if constexpr (OUT_F32)
            {
                if constexpr (HAS_SVH)
                {
                    h0 *= __half2float(__low2half(svh_v.x));
                    h1 *= __half2float(__high2half(svh_v.x));
                    h2 *= __half2float(__low2half(svh_v.y));
                    h3 *= __half2float(__high2half(svh_v.y));
                }
                float* out_row = ((float*) Y) + (size_t) gm * ldy + n0;
                ((float4*) out_row)[lane] = make_float4(h0, h1, h2, h3);
            }
            else
            {
                half4 out_h;
                out_h.x = __floats2half2_rn(h0, h1);
                out_h.y = __floats2half2_rn(h2, h3);
                if constexpr (HAS_SVH)
                {
                    out_h.x = __hmul2(out_h.x, svh_v.x);
                    out_h.y = __hmul2(out_h.y, svh_v.y);
                }
                half* out_row = ((half*) Y) + (size_t) gm * ldy + n0;
                ((half4*) out_row)[lane] = out_h;
            }
        }

        if (pass + 1 < MWARPS)
            __syncthreads();
    }
}

// Direct INT8 WMMA GEMM -> INT32 output (igemm_recon).
// CHECK_KN = false: fast path for K % 64 == 0 and N % 128 == 0.
// CHECK_KN = true:  general path for any K % 4 == 0 and N % 4 == 0.
template <int BM, int MWARPS, int NWARPS, bool CHECK_KN>
__global__ __launch_bounds__(THREADS, 2)
void igemm_int32_rdna_kernel
(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    int32_t* __restrict__ C,
    const int M,
    const int N,
    const int K,
    const int64_t ldc
)
{
    static_assert(MWARPS * NWARPS == THREADS / 32, "expected 8 waves");
    constexpr int WM = BM / MWARPS;
    constexpr int WN = BN / NWARPS;
    constexpr int MT = WM / 16;
    constexpr int NT = WN / 16;
    constexpr int A_LOADS = BM / 64;
    constexpr int B_LOADS = BN / 64;
    constexpr int A_STAGE_BYTES = BM * BK;
    constexpr int B_STAGE_BYTES = BN * BK;

    __shared__ alignas(16) int8_t s_a[2][A_STAGE_BYTES];
    __shared__ alignas(16) int8_t s_b[2][B_STAGE_BYTES];

    const int tiles_m = CEIL_DIVIDE(M, BM);
    const int tiles_n = CEIL_DIVIDE(N, BN);
    const int tiles_in_group = GROUP_M * tiles_n;
    const int tile_id = blockIdx.x;
    const int group_id = tile_id / tiles_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = MIN(tiles_m - first_m, GROUP_M);
    const int in_group = tile_id - group_id * tiles_in_group;
    const int block_m = first_m + (in_group % group_size_m);
    const int block_n = in_group / group_size_m;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_hi = lane >> 4;
    const int m_warp = warp_id / NWARPS;
    const int n_warp = warp_id % NWARPS;

    const int m0 = block_m * BM;
    const int n0 = block_n * BN;

    const int load_r0 = tid >> 2;
    const int load_c16 = tid & 3;
    const int load_k_off = load_c16 << 4;

    const int8_t* a_base = A + (size_t) m0 * K;
    const int8_t* b_base = B + (size_t) n0 * K;
    uint32_t a_gl_off[A_LOADS];
    bool a_valid[A_LOADS];
    int a_lds_off[A_LOADS];
    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i)
    {
        int r = i * 64 + load_r0;
        int gr = m0 + r;
        a_valid[i] = (gr < M);
        int r_clamped = a_valid[i] ? r : 0;
        a_gl_off[i] = (uint32_t) r_clamped * (uint32_t) K + (uint32_t) load_k_off;
        a_lds_off[i] = swz_off(r, load_c16);
    }

    uint32_t b_gl_off[B_LOADS];
    bool b_valid[B_LOADS];
    int b_lds_off[B_LOADS];
    #pragma unroll
    for (int i = 0; i < B_LOADS; ++i)
    {
        int r = i * 64 + load_r0;
        int gn = n0 + r;
        b_valid[i] = CHECK_KN ? (gn < N) : true;
        int r_clamped = b_valid[i] ? r : 0;
        b_gl_off[i] = (uint32_t) r_clamped * (uint32_t) K + (uint32_t) load_k_off;
        b_lds_off[i] = swz_off(r, load_c16);
    }

    v8i_t acc[MT][NT];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < NT; ++n)
            acc[m][n] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const int num_k_tiles = CEIL_DIVIDE(K, BK);
    u32x4_t reg_a[A_LOADS];
    u32x4_t reg_b[B_LOADS];

    auto fetch_a = [&] (int k_base, u32x4_t (&dst)[A_LOADS])
    {
        const int k0 = k_base + load_k_off;
        const int8_t* ap = a_base + k_base;
        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i)
        {
            if constexpr (CHECK_KN)
                dst[i] = load_i8x16_checked(a_base + (a_gl_off[i] - load_k_off), k0, K, a_valid[i]);
            else
                dst[i] = *(const u32x4_t*) (ap + a_gl_off[i]);
        }
    };

    auto fetch_b = [&] (int k_base, u32x4_t (&dst)[B_LOADS])
    {
        const int k0 = k_base + load_k_off;
        const int8_t* bp = b_base + k_base;
        #pragma unroll
        for (int i = 0; i < B_LOADS; ++i)
        {
            if constexpr (CHECK_KN)
                dst[i] = load_i8x16_checked(b_base + (b_gl_off[i] - load_k_off), k0, K, b_valid[i]);
            else
                dst[i] = *(const u32x4_t*) (bp + b_gl_off[i]);
        }
    };

    fetch_a(0, reg_a);
    fetch_b(0, reg_b);
    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i) *(u32x4_t*) (s_a[0] + a_lds_off[i]) = reg_a[i];
    #pragma unroll
    for (int i = 0; i < B_LOADS; ++i) *(u32x4_t*) (s_b[0] + b_lds_off[i]) = reg_b[i];
    __syncthreads();

    const int a_row_base = m_warp * WM + lane16;
    const int b_row_base = n_warp * WN + lane16;

    auto compute_tile = [&] (const int8_t* sa, const int8_t* sb)
    {
        wmma_op_t a_op[2][MT];
        wmma_op_t b_op[2][NT];
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            a_op[0][m] = load_wmma_op(sa, a_row_base + m * 16, 0, lane_hi);
        #pragma unroll
        for (int n = 0; n < NT; ++n)
            b_op[0][n] = load_wmma_op(sb, b_row_base + n * 16, 0, lane_hi);
        sched_barrier_all();

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            const int st = ks & 1;
            const int nst = st ^ 1;
            if (ks < 3)
            {
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    a_op[nst][m] = load_wmma_op(sa, a_row_base + m * 16, ks + 1, lane_hi);
                #pragma unroll
                for (int n = 0; n < NT; ++n)
                    b_op[nst][n] = load_wmma_op(sb, b_row_base + n * 16, ks + 1, lane_hi);
                sched_barrier_all();
            }

            #pragma unroll
            for (int m = 0; m < MT; ++m)
                #pragma unroll
                for (int n = 0; n < NT; ++n)
                    acc[m][n] = wmma_i8(b_op[st][n], a_op[st][m], acc[m][n]);
            sched_barrier_all();
        }
    };

    for (int kt = 0; kt < num_k_tiles - 1; ++kt)
    {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;

        fetch_a((kt + 1) * BK, reg_a);
        fetch_b((kt + 1) * BK, reg_b);
        sched_barrier_all();

        compute_tile(s_a[cur], s_b[cur]);

        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i) *(u32x4_t*) (s_a[nxt] + a_lds_off[i]) = reg_a[i];
        #pragma unroll
        for (int i = 0; i < B_LOADS; ++i) *(u32x4_t*) (s_b[nxt] + b_lds_off[i]) = reg_b[i];
        __syncthreads();
    }

    {
        const int last = (num_k_tiles - 1) & 1;
        compute_tile(s_a[last], s_b[last]);
    }

    // Store int32 accumulators directly to C
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        const int gm = m0 + m_warp * WM + m * 16 + lane16;
        if (gm >= M) continue;
        int32_t* c_row = C + (size_t) gm * ldc;
        #pragma unroll
        for (int n = 0; n < NT; ++n)
        {
            const int gn0 = n0 + n_warp * WN + n * 16;
#if IGEMM_ROCM_GFX12
            const int c0 = gn0 + (lane_hi << 3);
            if (!CHECK_KN || c0 + 8 <= N)
            {
                *(int4*) (c_row + c0)     = make_int4(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
                *(int4*) (c_row + c0 + 4) = make_int4(acc[m][n][4], acc[m][n][5], acc[m][n][6], acc[m][n][7]);
            }
            else
            {
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (c0 + i < N) c_row[c0 + i] = acc[m][n][i];
            }
#else
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const int gc = gn0 + (i << 1) + lane_hi;
                if (!CHECK_KN || gc < N) c_row[gc] = acc[m][n][i];
            }
#endif
        }
    }
}

#undef IGEMM_ROCM_GFX12

}  // namespace igemm_had_rocm

void igemm_had_dequant
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor y,
    at::Tensor row_scales,
    const c10::optional<at::Tensor>& svh,
    float w_scale
)
{
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && y.is_cuda() && row_scales.is_cuda() &&
                a.device() == b.device() && a.device() == y.device() && a.device() == row_scales.device(),
                "igemm_had_dequant: all tensors must be on the same CUDA device");
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(a, kChar);
    TORCH_CHECK_DTYPE(b, kChar);
    TORCH_CHECK_DTYPE(row_scales, kFloat);
    bool out_f32 = y.dtype() == at::kFloat;
    TORCH_CHECK(out_f32 || y.dtype() == at::kHalf, "igemm_had_dequant: y must be float16 or float32");
    TORCH_CHECK_DIM(a, 2);
    TORCH_CHECK_DIM(b, 2);
    TORCH_CHECK_DIM(y, 2);
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && row_scales.is_contiguous(),
                "igemm_had_dequant: a, b, and row_scales must be contiguous");
    TORCH_CHECK(y.stride(1) == 1, "igemm_had_dequant: y must have contiguous columns");
    TORCH_CHECK_SHAPES(a, 1, b, 1, 1);
    TORCH_CHECK_SHAPES(a, 0, y, 0, 1);
    TORCH_CHECK_SHAPES(b, 0, y, 1, 1);
    TORCH_CHECK(row_scales.numel() == a.size(0), "igemm_had_dequant: row_scales size mismatch");

    int M = (int) a.size(0);
    int K = (int) a.size(1);
    int N = (int) b.size(0);
    int64_t ldy = y.stride(0);
    TORCH_CHECK(ldy >= N, "igemm_had_dequant: invalid y row stride");
    TORCH_CHECK(K % 64 == 0 && N % 128 == 0, "igemm_had_dequant: requires K % 64 == 0 and N % 128 == 0");

    if (!M || !N) return;
    if (!K)
    {
        const size_t es = y.element_size();
        cuda_check(cudaMemset2DAsync(y.data_ptr(), ldy * es, 0, N * es, M, stream));
        return;
    }

    bool has_svh = svh.has_value();
    const half* svh_ptr = has_svh ? (const half*) OPTPTR(svh) : nullptr;
    if (has_svh)
    {
        TORCH_CHECK_DTYPE(svh.value(), kHalf);
        TORCH_CHECK(svh.value().is_contiguous() && svh.value().numel() >= N,
                    "igemm_had_dequant: svh must be contiguous half of length >= N");
    }

    float w_scale_r = w_scale * 0.088388347648f;
    const bool use_bm128 = (M > 64) && ((int64_t) CEIL_DIVIDE(M, 128) * (N / igemm_had_rocm::BN) >= 96);
    dim3 block(igemm_had_rocm::THREADS);

    auto launch = [&] (auto bm_tag, auto mw_tag, auto nw_tag)
    {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int MW = decltype(mw_tag)::value;
        constexpr int NW = decltype(nw_tag)::value;
        dim3 grid(CEIL_DIVIDE(M, BM) * (N / igemm_had_rocm::BN));
        if (out_f32)
        {
            if (has_svh)
                igemm_had_rocm::igemm_had_rdna_kernel<BM, MW, NW, true, true><<<grid, block, 0, stream>>>
                ((const int8_t*) a.data_ptr(), (const int8_t*) b.data_ptr(), y.data_ptr(),
                 (const float*) row_scales.data_ptr(), svh_ptr, w_scale_r, M, N, K, ldy);
            else
                igemm_had_rocm::igemm_had_rdna_kernel<BM, MW, NW, true, false><<<grid, block, 0, stream>>>
                ((const int8_t*) a.data_ptr(), (const int8_t*) b.data_ptr(), y.data_ptr(),
                 (const float*) row_scales.data_ptr(), nullptr, w_scale_r, M, N, K, ldy);
        }
        else
        {
            if (has_svh)
                igemm_had_rocm::igemm_had_rdna_kernel<BM, MW, NW, false, true><<<grid, block, 0, stream>>>
                ((const int8_t*) a.data_ptr(), (const int8_t*) b.data_ptr(), y.data_ptr(),
                 (const float*) row_scales.data_ptr(), svh_ptr, w_scale_r, M, N, K, ldy);
            else
                igemm_had_rocm::igemm_had_rdna_kernel<BM, MW, NW, false, false><<<grid, block, 0, stream>>>
                ((const int8_t*) a.data_ptr(), (const int8_t*) b.data_ptr(), y.data_ptr(),
                 (const float*) row_scales.data_ptr(), nullptr, w_scale_r, M, N, K, ldy);
        }
    };

    if (use_bm128)
        launch(std::integral_constant<int, 128>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    else
        launch(std::integral_constant<int, 64>{},  std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});

    cuda_check(cudaPeekAtLastError());
}

void igemm_recon
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor c
)
{
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && c.is_cuda() &&
                a.device() == b.device() && a.device() == c.device(),
                "igemm_recon: all tensors must be on the same CUDA device");
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(a, kChar);
    TORCH_CHECK_DTYPE(b, kChar);
    TORCH_CHECK_DTYPE(c, kInt);
    TORCH_CHECK_DIM(a, 2);
    TORCH_CHECK_DIM(b, 2);
    TORCH_CHECK_DIM(c, 2);
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "igemm_recon: a and b must be contiguous");
    TORCH_CHECK(c.stride(1) == 1, "igemm_recon: c must have contiguous columns");
    TORCH_CHECK_SHAPES(a, 1, b, 1, 1);
    TORCH_CHECK_SHAPES(a, 0, c, 0, 1);
    TORCH_CHECK_SHAPES(b, 0, c, 1, 1);

    int M = (int) a.size(0);
    int K = (int) a.size(1);
    int N = (int) b.size(0);
    int64_t ldc = c.stride(0);
    TORCH_CHECK(ldc >= N && ldc <= std::numeric_limits<int>::max(),
                "igemm_recon: invalid c row stride");
    TORCH_CHECK((K & 3) == 0 && (N & 3) == 0 && (ldc & 3) == 0,
                "igemm_recon: K, N, and c row stride must be divisible by 4");

    if (!M || !N) return;
    if (!K)
    {
        const size_t es = c.element_size();
        cuda_check(cudaMemset2DAsync(c.data_ptr(), ldc * es, 0, N * es, M, stream));
        return;
    }

    const bool aligned = (K % 64 == 0) && (N % 128 == 0);
    const bool use_bm128 = aligned && (M > 64) && ((int64_t) CEIL_DIVIDE(M, 128) * (N / igemm_had_rocm::BN) >= 96);
    dim3 block(igemm_had_rocm::THREADS);

    if (use_bm128)
    {
        dim3 grid(CEIL_DIVIDE(M, 128) * (N / igemm_had_rocm::BN));
        igemm_had_rocm::igemm_int32_rdna_kernel<128, 4, 2, false><<<grid, block, 0, stream>>>
        ((const int8_t*) a.data_ptr(), (const int8_t*) b.data_ptr(), (int32_t*) c.data_ptr(), M, N, K, ldc);
    }
    else if (aligned)
    {
        dim3 grid(CEIL_DIVIDE(M, 64) * (N / igemm_had_rocm::BN));
        igemm_had_rocm::igemm_int32_rdna_kernel<64, 2, 4, false><<<grid, block, 0, stream>>>
        ((const int8_t*) a.data_ptr(), (const int8_t*) b.data_ptr(), (int32_t*) c.data_ptr(), M, N, K, ldc);
    }
    else
    {
        dim3 grid(CEIL_DIVIDE(M, 64) * CEIL_DIVIDE(N, igemm_had_rocm::BN));
        igemm_had_rocm::igemm_int32_rdna_kernel<64, 2, 4, true><<<grid, block, 0, stream>>>
        ((const int8_t*) a.data_ptr(), (const int8_t*) b.data_ptr(), (int32_t*) c.data_ptr(), M, N, K, ldc);
    }
    cuda_check(cudaPeekAtLastError());
}
