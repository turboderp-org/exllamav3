// Self-contained NVRTC kernels for GeForce FP16-accumulator dense GEMM (CUDA sm_80+ only):
//   KERNEL_KIND == 0: hgemm_f16acc_rtc      (K_OUT_F32, K_TILE_N, K_TUNED)
//   KERNEL_KIND == 1: hgemm_f16acc_rate_rtc (K_F16)

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

RTC_INLINE void f16acc_mma_f16(u32* c, const u32* a, const u32* b)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
#endif
}

RTC_INLINE void f16acc_mma_f32(float* c, const u32* a, const u32* b)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
#endif
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: hgemm_f16acc_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

#ifndef K_OUT_F32
#define K_OUT_F32 0
#endif
#ifndef K_TILE_N
#define K_TILE_N 128
#endif
#ifndef K_TUNED
#define K_TUNED 0
#endif

template <int TILE_N, bool TUNED> struct F16AccConfig
{
    static constexpr int BM = 128, BN = TILE_N, BK = 64, PAD = TUNED ? 0 : 8;
    static constexpr int WARPS_M = 2, WARPS_N = BN / 32;
    static constexpr int THREADS = WARPS_M * WARPS_N * 32;
    static constexpr int STAGES = 2, GROUP_M = TUNED ? 16 : 8;
    static constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
    static constexpr int MT = WM / 16, NT = WN / 8;
    static constexpr int AS_STRIDE = BK + PAD, BS_STRIDE = BN + PAD;
    static constexpr int A_STAGE = BM * AS_STRIDE, B_STAGE = BK * BS_STRIDE;
};

RTC_INLINE void f16acc_add_half_pair(float& a, float& b, u32 h)
{
#if !RTC_ROCM && (RTC_SM >= 1000)
    asm volatile("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; "
                 "add.rn.f32.f16 %0, lo, %0; add.rn.f32.f16 %1, hi, %1; }"
                 : "+f"(a), "+f"(b) : "r"(h));
#else
    float2 f = rtc_h2_to_f2(rtc_h2_from_u32(h));
    a += f.x;
    b += f.y;
#endif
}

RTC_INLINE u32 f16acc_smem_u32(const void* p)
{
#if !RTC_ROCM
    return (u32) __cvta_generic_to_shared(p);
#else
    return 0u;
#endif
}

RTC_INLINE void f16acc_cp_async16(void* smem, const void* gmem, bool pred)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(f16acc_smem_u32(smem)), "l"(gmem), "r"(src_size));
#else
    (void) smem; (void) gmem; (void) pred;
#endif
}

RTC_INLINE void f16acc_cp_async_commit()
{
#if !RTC_ROCM && (RTC_SM >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
RTC_INLINE void f16acc_cp_async_wait()
{
#if !RTC_ROCM && (RTC_SM >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

RTC_INLINE void f16acc_ldmatrix_x4(u32* r, const void* p)
{
#if !RTC_ROCM && (RTC_SM >= 750)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(f16acc_smem_u32(p)));
#else
    (void) r; (void) p;
#endif
}

RTC_INLINE void f16acc_ldmatrix_x4_trans(u32* r, const void* p)
{
#if !RTC_ROCM && (RTC_SM >= 750)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(f16acc_smem_u32(p)));
#else
    (void) r; (void) p;
#endif
}

using F16AccCF = F16AccConfig<K_TILE_N, K_TUNED != 0>;

extern "C" __global__ __launch_bounds__((F16AccCF::THREADS), 1)
void hgemm_f16acc_rtc
(
    const rtc_half* __restrict__ A,
    const rtc_half* __restrict__ B,
    void* __restrict__ C,
    int M, int N, int K, int ldc,
    i64 strideA, i64 strideB, i64 strideC,
    const int* __restrict__ tiles
)
{
    constexpr int BM = F16AccCF::BM, BN = F16AccCF::BN, BK = F16AccCF::BK, THREADS = F16AccCF::THREADS;
    constexpr int STAGES = F16AccCF::STAGES, GROUP_M = F16AccCF::GROUP_M;
    constexpr int WARPS_N = F16AccCF::WARPS_N;
    constexpr int WM = F16AccCF::WM, WN = F16AccCF::WN, MT = F16AccCF::MT, NT = F16AccCF::NT;
    constexpr int AS_STRIDE = F16AccCF::AS_STRIDE, BS_STRIDE = F16AccCF::BS_STRIDE;
    constexpr int A_STAGE = F16AccCF::A_STAGE, B_STAGE = F16AccCF::B_STAGE;

    extern __shared__ __align__(16) rtc_half smem[];
    rtc_half* As = smem;
    rtc_half* Bs = smem + STAGES * A_STAGE;

    const int grid_n = (int) gridDim.x, grid_m = (int) gridDim.y;
    const int bid = (int) blockIdx.y * grid_n + (int) blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group = bid / group_size;
    const int first_m = group * GROUP_M;
    const int gm_eff = RTC_MIN(GROUP_M, grid_m - first_m);
    const int in_group = bid - group * group_size;
    const int mt = first_m + in_group % gm_eff;
    const int bn = (in_group / gm_eff) * BN;

    const int bz = (int) blockIdx.z;
    const int bm = tiles ? tiles[4 * mt] : mt * BM;
    const int m_end = tiles ? bm + tiles[4 * mt + 1] : M;
    A += (i64) bz * strideA;
    B += (i64) (tiles ? tiles[4 * mt + 2] : bz) * strideB;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WARPS_N, wn = warp % WARPS_N;

    constexpr int A_CPR = BK / 8, B_CPR = BN / 8;
    constexpr int A_ITERS = BM * A_CPR / THREADS, B_ITERS = BK * B_CPR / THREADS;
    auto load_tile = [&](int stage, int kt)
    {
        const int k0 = kt * BK;
        rtc_half* as = As + stage * A_STAGE;
        rtc_half* bs = Bs + stage * B_STAGE;
        RTC_UNROLL
        for (int i = 0; i < A_ITERS; ++i)
        {
            int c = tid + i * THREADS;
            int row = c / A_CPR, chunk = c % A_CPR;
            int grow = bm + row;
            bool pred = grow < m_end;
            const rtc_half* src = A + (i64) (pred ? grow : 0) * K + k0 + chunk * 8;
#if K_TUNED
            f16acc_cp_async16(as + row * AS_STRIDE + (chunk ^ (row % A_CPR)) * 8, src, pred);
#else
            f16acc_cp_async16(as + row * AS_STRIDE + chunk * 8, src, pred);
#endif
        }
        RTC_UNROLL
        for (int i = 0; i < B_ITERS; ++i)
        {
            int c = tid + i * THREADS;
            int row = c / B_CPR, chunk = c % B_CPR;
            const rtc_half* src = B + (i64) (k0 + row) * N + bn + chunk * 8;
#if K_TUNED
            f16acc_cp_async16(bs + row * BS_STRIDE + (chunk ^ (row % B_CPR)) * 8, src, true);
#else
            f16acc_cp_async16(bs + row * BS_STRIDE + chunk * 8, src, true);
#endif
        }
    };

    float acc[MT][NT][4];
    u32 hacc[MT][NT][2];
    RTC_UNROLL
    for (int i = 0; i < MT; ++i)
        RTC_UNROLL
        for (int j = 0; j < NT; ++j)
        {
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
            hacc[i][j][0] = hacc[i][j][1] = 0u;
        }
    auto flush = [&]()
    {
        RTC_UNROLL
        for (int i = 0; i < MT; ++i)
            RTC_UNROLL
            for (int j = 0; j < NT; ++j)
            {
                float2 f0 = rtc_h2_to_f2(rtc_h2_from_u32(hacc[i][j][0]));
                float2 f1 = rtc_h2_to_f2(rtc_h2_from_u32(hacc[i][j][1]));
                acc[i][j][0] += f0.x; acc[i][j][1] += f0.y;
                acc[i][j][2] += f1.x; acc[i][j][3] += f1.y;
                hacc[i][j][0] = 0u; hacc[i][j][1] = 0u;
            }
    };

    const int KT = K / BK;
    RTC_UNROLL
    for (int s = 0; s < STAGES - 1; ++s)
    {
        if (s < KT) load_tile(s, s);
        f16acc_cp_async_commit();
    }

    const int a_lrow = lane & 15, a_lcol = (lane >> 4) * 8;
    const int b_lrow = (lane & 7) + ((lane >> 3) & 1) * 8, b_lcol = (lane >> 4) * 8;
    constexpr int KK = BK / 16;

    u32 af[2][MT][4];
    u32 bf[2][NT][2];
    auto load_frags = [&](int buf, const rtc_half* as, const rtc_half* bs, int kk)
    {
        RTC_UNROLL
        for (int i = 0; i < MT; ++i)
#if K_TUNED
            f16acc_ldmatrix_x4(af[buf][i], as + (i * 16 + a_lrow) * AS_STRIDE +
                               (((kk * 16 + a_lcol) / 8) ^ ((i * 16 + a_lrow) % A_CPR)) * 8);
#else
            f16acc_ldmatrix_x4(af[buf][i], as + (i * 16 + a_lrow) * AS_STRIDE + kk * 16 + a_lcol);
#endif
        RTC_UNROLL
        for (int j = 0; j < NT; j += 2)
        {
            u32 r[4];
#if K_TUNED
            f16acc_ldmatrix_x4_trans(r, bs - wn * WN + (kk * 16 + b_lrow) * BS_STRIDE +
                                     (((wn * WN + j * 8 + b_lcol) / 8) ^ ((kk * 16 + b_lrow) % B_CPR)) * 8);
#else
            f16acc_ldmatrix_x4_trans(r, bs + (kk * 16 + b_lrow) * BS_STRIDE + j * 8 + b_lcol);
#endif
            bf[buf][j][0] = r[0]; bf[buf][j][1] = r[1]; bf[buf][j + 1][0] = r[2]; bf[buf][j + 1][1] = r[3];
        }
    };

    for (int kt = 0; kt < KT; ++kt)
    {
        f16acc_cp_async_wait<STAGES - 2>();
        __syncthreads();
        {
            int nk = kt + STAGES - 1;
            if (nk < KT) load_tile(nk % STAGES, nk);
            f16acc_cp_async_commit();
        }
        const rtc_half* as = As + (kt % STAGES) * A_STAGE + wm * WM * AS_STRIDE;
        const rtc_half* bs = Bs + (kt % STAGES) * B_STAGE + wn * WN;

#if K_TUNED
        RTC_UNROLL
        for (int kk = 0; kk < KK; kk += 2)
        {
            load_frags(0, as, bs, kk);
            load_frags(1, as, bs, kk + 1);
            RTC_UNROLL
            for (int i = 0; i < MT; ++i)
                RTC_UNROLL
                for (int j = 0; j < NT; ++j)
                {
                    u32 h[2] = {0u, 0u};
                    f16acc_mma_f16(h, af[0][i], bf[0][j]);
                    f16acc_mma_f16(h, af[1][i], bf[1][j]);
                    f16acc_add_half_pair(acc[i][j][0], acc[i][j][1], h[0]);
                    f16acc_add_half_pair(acc[i][j][2], acc[i][j][3], h[1]);
                }
        }
#else
        load_frags(0, as, bs, 0);
        RTC_UNROLL
        for (int kk = 0; kk < KK; ++kk)
        {
            if (kk + 1 < KK) load_frags((kk + 1) & 1, as, bs, kk + 1);
            const int cur = kk & 1;
            RTC_UNROLL
            for (int i = 0; i < MT; ++i)
                RTC_UNROLL
                for (int j = 0; j < NT; ++j)
                    f16acc_mma_f16(hacc[i][j], af[cur][i], bf[cur][j]);
            if (kk & 1) flush();
        }
#endif
    }

    const int g = lane >> 2, t = lane & 3;
    RTC_UNROLL
    for (int i = 0; i < MT; ++i)
        RTC_UNROLL
        for (int j = 0; j < NT; ++j)
        {
            int col = bn + wn * WN + j * 8 + t * 2;
            RTC_UNROLL
            for (int h = 0; h < 2; ++h)
            {
                int row = bm + wm * WM + i * 16 + g + h * 8;
                if (row >= m_end) continue;
                float v0 = acc[i][j][h * 2], v1 = acc[i][j][h * 2 + 1];
#if K_OUT_F32
                float* c = (float*) C + (i64) bz * strideC + (i64) row * ldc + col;
                *(float2*) c = make_float2(v0, v1);
#else
                rtc_half* c = (rtc_half*) C + (i64) bz * strideC + (i64) row * ldc + col;
                *(rtc_half2*) c = rtc_f2_to_h2(v0, v1);
#endif
            }
        }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: hgemm_f16acc_rate_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

#ifndef K_F16
#define K_F16 1
#endif

extern "C" __global__ __launch_bounds__(256)
void hgemm_f16acc_rate_rtc(int iters, float* sink)
{
    u32 a0 = (u32) threadIdx.x, a1 = a0 + 1u, a2 = a0 + 2u, a3 = a0 + 3u, b0 = a0 + 5u, b1 = a0 + 7u;
    u32 a[4] = { a0, a1, a2, a3 }, b[2] = { b0, b1 };
    u32 h[8][2] = {};
    float f[8][4] = {};
    for (int i = 0; i < iters; ++i)
    {
        RTC_UNROLL
        for (int c = 0; c < 8; ++c)
        {
#if K_F16
            f16acc_mma_f16(h[c], a, b);
#else
            f16acc_mma_f32(f[c], a, b);
#endif
        }
    }
    float s = 0.0f;
    RTC_UNROLL
    for (int c = 0; c < 8; ++c)
    {
#if K_F16
        s += rtc_int_as_float((i32) (h[c][0] ^ h[c][1]));
#else
        s += f[c][0] + f[c][3];
#endif
    }
    if (s == 123.456f) sink[threadIdx.x] = s;
}

#endif
