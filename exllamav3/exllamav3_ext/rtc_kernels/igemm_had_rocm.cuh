// Runtime-compiled ROCm INT8 WMMA GEMM kernels (RDNA3/RDNA4 + RDNA1/2 wave32 emulation).
//
// Compile-time defines:
//   KERNEL_KIND == 0: igemm_had_rdna_rtc   (K_BM, K_MWARPS, K_NWARPS, K_OUT_F32, K_HAS_SVH)
//   KERNEL_KIND == 1: igemm_int32_rdna_rtc (K_BM, K_MWARPS, K_NWARPS, K_CHECK_KN)
//
// Zero system headers; targets hipRTC (ROCm).

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_hadamard.cuh"

#ifndef KERNEL_KIND
    #define KERNEL_KIND 0
#endif

#if RTC_ROCM

namespace igemm_had_rocm_rtc
{

constexpr int BN = 128;
constexpr int BK = 64;
constexpr int THREADS = 256;
constexpr int GROUP_M = 8;
constexpr int EPI_ROWS = 32;
constexpr int EPI_STRIDE = 132;  // 128 + 4 ints (16B aligned, bank-conflict-free)

#if defined(EXL3_FORCE_WMMA_EMULATION) || (!defined(__GFX11__) && !defined(__GFX12__))
    #define IGEMM_ROCM_EMU 1
#else
    #define IGEMM_ROCM_EMU 0
#endif

#if defined(__GFX12__) && !IGEMM_ROCM_EMU
    #define IGEMM_ROCM_GFX12 1
    using wmma_op_t = i32 __attribute__((ext_vector_type(2)));
#else
    #define IGEMM_ROCM_GFX12 0
    using wmma_op_t = i32 __attribute__((ext_vector_type(4)));
#endif

using v8i_t   = i32 __attribute__((ext_vector_type(8)));
using u32x4_t = u32 __attribute__((ext_vector_type(4)));

#if IGEMM_ROCM_EMU
__device__ __noinline__ v8i_t wmma_i8(wmma_op_t b, wmma_op_t a, v8i_t c)
{
    // RDNA1/2 wave32 emulation (matches rocm/rdna_wmma_emu.cuh); __noinline__ avoids
    // unrolling 64 copies of the 128-MAC loop across compute_tile on gfx10.
    const i32* bs = (const i32*) &b;
    const i8* yp = (const i8*) &a;
    for (int v = 0; v < 8; ++v)
    {
        const int src_lane = 2 * v + (((int) threadIdx.x >> 4) & 1);
        i32 xr[4];
        RTC_UNROLL
        for (int j = 0; j < 4; ++j)
            xr[j] = rtc_shfl(bs[j], src_lane);
        const i8* xp = (const i8*) xr;
        i32 s = 0;
        RTC_UNROLL
        for (int k = 0; k < 16; ++k)
            s += (i32) xp[k] * (i32) yp[k];
        c[v] += s;
    }
    return c;
}
#else
RTC_INLINE v8i_t wmma_i8(wmma_op_t b, wmma_op_t a, v8i_t c)
{
#if IGEMM_ROCM_GFX12
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, b, true, a, c, false);
#else
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, b, true, a, c, false);
#endif
}
#endif

// Bank-conflict-free byte offset within a [rows, BK=64] int8 LDS tile for 16-byte chunk `c16` (0..3).
RTC_INLINE int swz_off(int row, int c16)
{
    return (row << 6) + ((c16 ^ ((row >> 1) & 3)) << 4);
}

RTC_INLINE wmma_op_t load_wmma_op(const i8* __restrict__ tile, int row, int c16, int lane_hi)
{
    int off = swz_off(row, c16);
#if IGEMM_ROCM_GFX12
    off += lane_hi << 3;
#else
    (void) lane_hi;
#endif
    return *(const wmma_op_t*) (tile + off);
}

RTC_INLINE void sched_barrier_all()
{
    __builtin_amdgcn_sched_barrier(0);
}

// Bounds-checked 16-byte load for arbitrary K % 4 == 0 tails (zero-padded past K).
RTC_INLINE u32x4_t load_i8x16_checked(const i8* __restrict__ row_ptr, int k0, int K, bool row_ok)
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
            if (k0 + 0  < K) v[0] = *(const u32*) (row_ptr + k0 + 0);
            if (k0 + 4  < K) v[1] = *(const u32*) (row_ptr + k0 + 4);
            if (k0 + 8  < K) v[2] = *(const u32*) (row_ptr + k0 + 8);
            if (k0 + 12 < K) v[3] = *(const u32*) (row_ptr + k0 + 12);
        }
    }
    return v;
}

}  // namespace igemm_had_rocm_rtc

#if KERNEL_KIND == 0

#ifndef K_BM
    #define K_BM 64
#endif
#ifndef K_MWARPS
    #define K_MWARPS 2
#endif
#ifndef K_NWARPS
    #define K_NWARPS 4
#endif
#ifndef K_OUT_F32
    #define K_OUT_F32 0
#endif
#ifndef K_HAS_SVH
    #define K_HAS_SVH 0
#endif

// Fused INT8 WMMA GEMM + 128-point output Hadamard + dequantization + optional svh epilogue.
// Requires K % 64 == 0 and N % 128 == 0.
extern "C" __global__ __launch_bounds__(256, 2)
void igemm_had_rdna_rtc
(
    const i8* __restrict__ A,
    const i8* __restrict__ B,
    void* __restrict__ Y,
    const float* __restrict__ row_scales,
    const rtc_half* __restrict__ svh,
    const float w_scale_r,
    const int M,
    const int N,
    const int K,
    const i64 ldy
)
{
    using namespace igemm_had_rocm_rtc;
    constexpr int BM = K_BM;
    constexpr int MWARPS = K_MWARPS;
    constexpr int NWARPS = K_NWARPS;
    constexpr bool OUT_F32 = (K_OUT_F32 != 0);
    constexpr bool HAS_SVH = (K_HAS_SVH != 0);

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
            alignas(16) i8 a[2][A_STAGE_BYTES];
            alignas(16) i8 b[2][B_STAGE_BYTES];
        } gemm;
        alignas(16) i32 epi[EPI_ROWS][EPI_STRIDE];
    };
    static_assert(sizeof(SharedMem) <= 32768, "LDS exceeds 32 KB target");
    __shared__ SharedMem smem;

    // Grouped tile rasterization for L2/Infinity Cache reuse of A and B
    const int tiles_m = RTC_CEIL_DIV(M, BM);
    const int tiles_n = N / BN;
    const int tiles_in_group = GROUP_M * tiles_n;
    const int tile_id = blockIdx.x;
    const int group_id = tile_id / tiles_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = RTC_MIN(tiles_m - first_m, GROUP_M);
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

    const int load_r0 = tid >> 2;          // 0..63
    const int load_c16 = tid & 3;          // 0..3
    const int load_k_off = load_c16 << 4;  // 0, 16, 32, 48

    const i8* a_base = A + (u64) m0 * (u64) K;
    const i8* b_base = B + (u64) n0 * (u64) K;
    u32 a_gl_off[A_LOADS];
    int a_lds_off[A_LOADS];
    RTC_UNROLL
    for (int i = 0; i < A_LOADS; ++i)
    {
        int r = i * 64 + load_r0;
        int r_clamped = (m0 + r < M) ? r : 0;
        a_gl_off[i] = (u32) r_clamped * (u32) K + (u32) load_k_off;
        a_lds_off[i] = swz_off(r, load_c16);
    }

    u32 b_gl_off[B_LOADS];
    int b_lds_off[B_LOADS];
    RTC_UNROLL
    for (int i = 0; i < B_LOADS; ++i)
    {
        int r = i * 64 + load_r0;
        b_gl_off[i] = (u32) r * (u32) K + (u32) load_k_off;
        b_lds_off[i] = swz_off(r, load_c16);
    }

    v8i_t acc[MT][NT];
    RTC_UNROLL
    for (int m = 0; m < MT; ++m)
        RTC_UNROLL
        for (int n = 0; n < NT; ++n)
            acc[m][n] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const int num_k_tiles = K / BK;
    u32x4_t reg_a[A_LOADS];
    u32x4_t reg_b[B_LOADS];

    // Prologue: load K-tile 0 into stage 0
    RTC_UNROLL
    for (int i = 0; i < A_LOADS; ++i)
        reg_a[i] = *(const u32x4_t*) (a_base + a_gl_off[i]);
    RTC_UNROLL
    for (int i = 0; i < B_LOADS; ++i)
        reg_b[i] = *(const u32x4_t*) (b_base + b_gl_off[i]);
    a_base += BK;
    b_base += BK;
    RTC_UNROLL
    for (int i = 0; i < A_LOADS; ++i)
        *(u32x4_t*) (smem.gemm.a[0] + a_lds_off[i]) = reg_a[i];
    RTC_UNROLL
    for (int i = 0; i < B_LOADS; ++i)
        *(u32x4_t*) (smem.gemm.b[0] + b_lds_off[i]) = reg_b[i];
    __syncthreads();

    const int a_row_base = m_warp * WM + lane16;
    const int b_row_base = n_warp * WN + lane16;

    auto compute_tile = [&] (const i8* sa, const i8* sb)
    {
        wmma_op_t a_op[2][MT];
        wmma_op_t b_op[2][NT];
        RTC_UNROLL
        for (int m = 0; m < MT; ++m)
            a_op[0][m] = load_wmma_op(sa, a_row_base + m * 16, 0, lane_hi);
        RTC_UNROLL
        for (int n = 0; n < NT; ++n)
            b_op[0][n] = load_wmma_op(sb, b_row_base + n * 16, 0, lane_hi);
        sched_barrier_all();

        RTC_UNROLL
        for (int ks = 0; ks < 4; ++ks)
        {
            const int st = ks & 1;
            const int nst = st ^ 1;
            if (ks < 3)
            {
                RTC_UNROLL
                for (int m = 0; m < MT; ++m)
                    a_op[nst][m] = load_wmma_op(sa, a_row_base + m * 16, ks + 1, lane_hi);
                RTC_UNROLL
                for (int n = 0; n < NT; ++n)
                    b_op[nst][n] = load_wmma_op(sb, b_row_base + n * 16, ks + 1, lane_hi);
                sched_barrier_all();
            }

            RTC_UNROLL
            for (int m = 0; m < MT; ++m)
                RTC_UNROLL
                for (int n = 0; n < NT; ++n)
                    acc[m][n] = wmma_i8(b_op[st][n], a_op[st][m], acc[m][n]);
            sched_barrier_all();
        }
    };

    for (int kt = 0; kt < num_k_tiles - 1; ++kt)
    {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;

        RTC_UNROLL
        for (int i = 0; i < A_LOADS; ++i)
            reg_a[i] = *(const u32x4_t*) (a_base + a_gl_off[i]);
        RTC_UNROLL
        for (int i = 0; i < B_LOADS; ++i)
            reg_b[i] = *(const u32x4_t*) (b_base + b_gl_off[i]);
        a_base += BK;
        b_base += BK;
        sched_barrier_all();

        compute_tile(smem.gemm.a[cur], smem.gemm.b[cur]);

        RTC_UNROLL
        for (int i = 0; i < A_LOADS; ++i)
            *(u32x4_t*) (smem.gemm.a[nxt] + a_lds_off[i]) = reg_a[i];
        RTC_UNROLL
        for (int i = 0; i < B_LOADS; ++i)
            *(u32x4_t*) (smem.gemm.b[nxt] + b_lds_off[i]) = reg_b[i];
        __syncthreads();
    }

    {
        const int last = (num_k_tiles - 1) & 1;
        compute_tile(smem.gemm.a[last], smem.gemm.b[last]);
    }

    __syncthreads();

    rtc_half4 svh_v;
    if constexpr (HAS_SVH)
        svh_v = ((const rtc_half4*) (svh + n0))[lane];

    // Epilogue: 32-row passes through smem.epi -> 128-pt Hadamard + row_scales * w_scale_r + svh
    RTC_UNROLL
    for (int pass = 0; pass < MWARPS; ++pass)
    {
        const int pass_m0 = m0 + pass * EPI_ROWS;
        if (pass_m0 >= M) break;

        if (m_warp == pass)
        {
            RTC_UNROLL
            for (int m = 0; m < MT; ++m)
            {
                const int lr = m * 16 + lane16;
                RTC_UNROLL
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
                    RTC_UNROLL
                    for (int i = 0; i < 8; ++i)
                        smem.epi[lr][nc + (i << 1) + lane_hi] = acc[m][n][i];
#endif
                }
            }
        }
        __syncthreads();

        // All 8 waves cooperate: 4 rows per wave across 32 rows
        RTC_UNROLL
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
            rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane);

            float sc = row_scales[gm] * w_scale_r;
            h0 *= sc; h1 *= sc; h2 *= sc; h3 *= sc;

            if constexpr (OUT_F32)
            {
                if constexpr (HAS_SVH)
                {
                    h0 *= rtc_h2_lo_f(svh_v.x);
                    h1 *= rtc_h2_hi_f(svh_v.x);
                    h2 *= rtc_h2_lo_f(svh_v.y);
                    h3 *= rtc_h2_hi_f(svh_v.y);
                }
                float* out_row = ((float*) Y) + (u64) gm * (u64) ldy + n0;
                ((float4*) out_row)[lane] = make_float4(h0, h1, h2, h3);
            }
            else
            {
                rtc_half4 out_h;
                out_h.x = rtc_f2_to_h2(h0, h1);
                out_h.y = rtc_f2_to_h2(h2, h3);
                if constexpr (HAS_SVH)
                {
                    out_h.x = rtc_h2_mul(out_h.x, svh_v.x);
                    out_h.y = rtc_h2_mul(out_h.y, svh_v.y);
                }
                rtc_half* out_row = ((rtc_half*) Y) + (u64) gm * (u64) ldy + n0;
                ((rtc_half4*) out_row)[lane] = out_h;
            }
        }

        if (pass + 1 < MWARPS)
            __syncthreads();
    }
}

#elif KERNEL_KIND == 1

#ifndef K_BM
    #define K_BM 64
#endif
#ifndef K_MWARPS
    #define K_MWARPS 2
#endif
#ifndef K_NWARPS
    #define K_NWARPS 4
#endif
#ifndef K_CHECK_KN
    #define K_CHECK_KN 0
#endif

// Direct INT8 WMMA GEMM -> INT32 output (igemm_recon).
// K_CHECK_KN == 0: fast path for K % 64 == 0 and N % 128 == 0.
// K_CHECK_KN == 1: general path for any K % 4 == 0 and N % 4 == 0.
extern "C" __global__ __launch_bounds__(256, 2)
void igemm_int32_rdna_rtc
(
    const i8* __restrict__ A,
    const i8* __restrict__ B,
    i32* __restrict__ C,
    const int M,
    const int N,
    const int K,
    const i64 ldc
)
{
    using namespace igemm_had_rocm_rtc;
    constexpr int BM = K_BM;
    constexpr int MWARPS = K_MWARPS;
    constexpr int NWARPS = K_NWARPS;
    constexpr bool CHECK_KN = (K_CHECK_KN != 0);

    static_assert(MWARPS * NWARPS == THREADS / 32, "expected 8 waves");
    constexpr int WM = BM / MWARPS;
    constexpr int WN = BN / NWARPS;
    constexpr int MT = WM / 16;
    constexpr int NT = WN / 16;
    constexpr int A_LOADS = BM / 64;
    constexpr int B_LOADS = BN / 64;
    constexpr int A_STAGE_BYTES = BM * BK;
    constexpr int B_STAGE_BYTES = BN * BK;

    __shared__ alignas(16) i8 s_a[2][A_STAGE_BYTES];
    __shared__ alignas(16) i8 s_b[2][B_STAGE_BYTES];

    const int tiles_m = RTC_CEIL_DIV(M, BM);
    const int tiles_n = RTC_CEIL_DIV(N, BN);
    const int tiles_in_group = GROUP_M * tiles_n;
    const int tile_id = blockIdx.x;
    const int group_id = tile_id / tiles_in_group;
    const int first_m = group_id * GROUP_M;
    const int group_size_m = RTC_MIN(tiles_m - first_m, GROUP_M);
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

    const i8* a_base = A + (u64) m0 * (u64) K;
    const i8* b_base = B + (u64) n0 * (u64) K;
    u32 a_gl_off[A_LOADS];
    bool a_valid[A_LOADS];
    int a_lds_off[A_LOADS];
    RTC_UNROLL
    for (int i = 0; i < A_LOADS; ++i)
    {
        int r = i * 64 + load_r0;
        int gr = m0 + r;
        a_valid[i] = (gr < M);
        int r_clamped = a_valid[i] ? r : 0;
        a_gl_off[i] = (u32) r_clamped * (u32) K + (u32) load_k_off;
        a_lds_off[i] = swz_off(r, load_c16);
    }

    u32 b_gl_off[B_LOADS];
    bool b_valid[B_LOADS];
    int b_lds_off[B_LOADS];
    RTC_UNROLL
    for (int i = 0; i < B_LOADS; ++i)
    {
        int r = i * 64 + load_r0;
        int gn = n0 + r;
        b_valid[i] = CHECK_KN ? (gn < N) : true;
        int r_clamped = b_valid[i] ? r : 0;
        b_gl_off[i] = (u32) r_clamped * (u32) K + (u32) load_k_off;
        b_lds_off[i] = swz_off(r, load_c16);
    }

    v8i_t acc[MT][NT];
    RTC_UNROLL
    for (int m = 0; m < MT; ++m)
        RTC_UNROLL
        for (int n = 0; n < NT; ++n)
            acc[m][n] = { 0, 0, 0, 0, 0, 0, 0, 0 };

    const int num_k_tiles = RTC_CEIL_DIV(K, BK);
    u32x4_t reg_a[A_LOADS];
    u32x4_t reg_b[B_LOADS];

    auto fetch_a = [&] (int k_base, u32x4_t (&dst)[A_LOADS])
    {
        const int k0 = k_base + load_k_off;
        const i8* ap = a_base + k_base;
        RTC_UNROLL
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
        const i8* bp = b_base + k_base;
        RTC_UNROLL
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
    RTC_UNROLL
    for (int i = 0; i < A_LOADS; ++i) *(u32x4_t*) (s_a[0] + a_lds_off[i]) = reg_a[i];
    RTC_UNROLL
    for (int i = 0; i < B_LOADS; ++i) *(u32x4_t*) (s_b[0] + b_lds_off[i]) = reg_b[i];
    __syncthreads();

    const int a_row_base = m_warp * WM + lane16;
    const int b_row_base = n_warp * WN + lane16;

    auto compute_tile = [&] (const i8* sa, const i8* sb)
    {
        wmma_op_t a_op[2][MT];
        wmma_op_t b_op[2][NT];
        RTC_UNROLL
        for (int m = 0; m < MT; ++m)
            a_op[0][m] = load_wmma_op(sa, a_row_base + m * 16, 0, lane_hi);
        RTC_UNROLL
        for (int n = 0; n < NT; ++n)
            b_op[0][n] = load_wmma_op(sb, b_row_base + n * 16, 0, lane_hi);
        sched_barrier_all();

        RTC_UNROLL
        for (int ks = 0; ks < 4; ++ks)
        {
            const int st = ks & 1;
            const int nst = st ^ 1;
            if (ks < 3)
            {
                RTC_UNROLL
                for (int m = 0; m < MT; ++m)
                    a_op[nst][m] = load_wmma_op(sa, a_row_base + m * 16, ks + 1, lane_hi);
                RTC_UNROLL
                for (int n = 0; n < NT; ++n)
                    b_op[nst][n] = load_wmma_op(sb, b_row_base + n * 16, ks + 1, lane_hi);
                sched_barrier_all();
            }

            RTC_UNROLL
            for (int m = 0; m < MT; ++m)
                RTC_UNROLL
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

        RTC_UNROLL
        for (int i = 0; i < A_LOADS; ++i) *(u32x4_t*) (s_a[nxt] + a_lds_off[i]) = reg_a[i];
        RTC_UNROLL
        for (int i = 0; i < B_LOADS; ++i) *(u32x4_t*) (s_b[nxt] + b_lds_off[i]) = reg_b[i];
        __syncthreads();
    }

    {
        const int last = (num_k_tiles - 1) & 1;
        compute_tile(s_a[last], s_b[last]);
    }

    // Store int32 accumulators directly to C
    RTC_UNROLL
    for (int m = 0; m < MT; ++m)
    {
        const int gm = m0 + m_warp * WM + m * 16 + lane16;
        if (gm >= M) continue;
        i32* c_row = C + (u64) gm * (u64) ldc;
        RTC_UNROLL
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
                RTC_UNROLL
                for (int i = 0; i < 8; ++i)
                    if (c0 + i < N) c_row[c0 + i] = acc[m][n][i];
            }
#else
            RTC_UNROLL
            for (int i = 0; i < 8; ++i)
            {
                const int gc = gn0 + (i << 1) + lane_hi;
                if (!CHECK_KN || gc < N) c_row[gc] = acc[m][n][i];
            }
#endif
        }
    }
}

#endif  // KERNEL_KIND

#undef IGEMM_ROCM_GFX12
#undef IGEMM_ROCM_EMU

#endif  // RTC_ROCM
