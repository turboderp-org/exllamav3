// Self-contained NVRTC kernel for CUDA INT8 tensor-core GEMM with fused 128-point Hadamard + dequant epilogue:
//   KERNEL_KIND == 0: igemm_had_rtc (K_OUT_F32, K_HAS_SVH)  [CUDA sm_80+ only]

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_hadamard.cuh"

#ifndef K_OUT_F32
#define K_OUT_F32 0
#endif
#ifndef K_HAS_SVH
#define K_HAS_SVH 0
#endif

static constexpr int IGH_BM = 128, IGH_BN = 128, IGH_BK = 64;
static constexpr int IGH_WARPS_M = 2, IGH_WARPS_N = 4, IGH_THREADS = IGH_WARPS_M * IGH_WARPS_N * 32;
static constexpr int IGH_WM = IGH_BM / IGH_WARPS_M, IGH_WN = IGH_BN / IGH_WARPS_N;
static constexpr int IGH_MT = IGH_WM / 16, IGH_NT = IGH_WN / 8;
static constexpr int IGH_STAGES = 3;
static constexpr int IGH_GROUP_M = 8;
static constexpr int IGH_A_STAGE = IGH_BM * IGH_BK;
static constexpr int IGH_B_STAGE = IGH_BN * IGH_BK;
static constexpr int IGH_STAGE_STRIDE = IGH_A_STAGE + IGH_B_STAGE;
static constexpr int IGH_SMEM_BYTES = IGH_STAGES * IGH_STAGE_STRIDE;
static constexpr int IGH_EP_STRIDE = 132;

static_assert(IGH_SMEM_BYTES == 49152, "expected 48 KB shared memory");
static_assert(64 * IGH_EP_STRIDE * (int) sizeof(i32) <= IGH_SMEM_BYTES, "epilogue staging exceeds SMEM");

RTC_INLINE u32 igh_smem_u32(const void* p)
{
#if !RTC_ROCM
    return (u32) __cvta_generic_to_shared(p);
#else
    return 0u;
#endif
}

RTC_INLINE void igh_cp_async16_u32(u32 smem_addr, const void* gmem, bool pred)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(src_size));
#else
    (void) smem_addr; (void) gmem; (void) pred;
#endif
}

RTC_INLINE void igh_cp_async16_u32_unpred(u32 smem_addr, const void* gmem)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem));
#else
    (void) smem_addr; (void) gmem;
#endif
}

RTC_INLINE void igh_cp_async_commit()
{
#if !RTC_ROCM && (RTC_SM >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
RTC_INLINE void igh_cp_async_wait()
{
#if !RTC_ROCM && (RTC_SM >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

RTC_INLINE void igh_ldmatrix_x4_u32(u32* r, u32 smem_addr)
{
#if !RTC_ROCM && (RTC_SM >= 750)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr));
#else
    (void) r; (void) smem_addr;
#endif
}

RTC_INLINE void igh_mma_s8(i32* c, const u32* a, const u32* b)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
#endif
}

extern "C" __global__ __launch_bounds__(IGH_THREADS, 2)
void igemm_had_rtc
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
    __shared__ __align__(16) i8 smem[IGH_SMEM_BYTES];
    const u32 smem_base = igh_smem_u32(smem);

    const int grid_n = (int) gridDim.x;
    const int grid_m = (int) gridDim.y;
    const int bid = (int) blockIdx.y * grid_n + (int) blockIdx.x;
    const int group_size = IGH_GROUP_M * grid_n;
    const int group = bid / group_size;
    const int first_m = group * IGH_GROUP_M;
    const int gm_eff = RTC_MIN(IGH_GROUP_M, grid_m - first_m);
    const int in_group = bid - group * group_size;
    const int bm = (first_m + in_group % gm_eff) * IGH_BM;
    const int bn = (in_group / gm_eff) * IGH_BN;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;

    const int r0 = tid >> 2, ch0 = tid & 3;
    const int r1 = r0 + 64;
    const int sw0 = ch0 ^ ((r0 >> 1) & 3);
    const int sw1 = ch0 ^ ((r1 >> 1) & 3);
    const bool pred0 = (bm + r0) < M;
    const bool pred1 = (bm + r1) < M;

    const i8* gA0 = A + (u64) (pred0 ? (bm + r0) : 0) * (u64) K + ch0 * 16;
    const i8* gA1 = A + (u64) (pred1 ? (bm + r1) : 0) * (u64) K + ch0 * 16;
    const i8* gB0 = B + (u64) (bn + r0) * (u64) K + ch0 * 16;
    const i8* gB1 = B + (u64) (bn + r1) * (u64) K + ch0 * 16;

    const u32 sA_wr0 = smem_base + (u32) (r0 * IGH_BK + sw0 * 16);
    const u32 sA_wr1 = smem_base + (u32) (r1 * IGH_BK + sw1 * 16);
    const u32 sB_wr0 = smem_base + (u32) (IGH_A_STAGE + r0 * IGH_BK + sw0 * 16);
    const u32 sB_wr1 = smem_base + (u32) (IGH_A_STAGE + r1 * IGH_BK + sw1 * 16);

    const int lrow = lane & 15;
    const int lchunk = lane >> 4;
    u32 sA_rd[IGH_MT][2];
    RTC_UNROLL
    for (int i = 0; i < IGH_MT; ++i)
    {
        int ra = wm * IGH_WM + i * 16 + lrow;
        int sw = (ra >> 1) & 3;
        sA_rd[i][0] = smem_base + (u32) (ra * IGH_BK + (lchunk ^ sw) * 16);
        sA_rd[i][1] = smem_base + (u32) (ra * IGH_BK + ((2 + lchunk) ^ sw) * 16);
    }
    u32 sB_rd[2][2];
    RTC_UNROLL
    for (int j = 0; j < 2; ++j)
    {
        int rb = wn * IGH_WN + j * 16 + lrow;
        int sw = (rb >> 1) & 3;
        sB_rd[j][0] = smem_base + (u32) (IGH_A_STAGE + rb * IGH_BK + (lchunk ^ sw) * 16);
        sB_rd[j][1] = smem_base + (u32) (IGH_A_STAGE + rb * IGH_BK + ((2 + lchunk) ^ sw) * 16);
    }

    i32 acc[IGH_MT][IGH_NT][4];
    RTC_UNROLL
    for (int i = 0; i < IGH_MT; ++i)
        RTC_UNROLL
        for (int j = 0; j < IGH_NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    const int KT = K / IGH_BK;
    auto issue_stage = [&](u32 st_off)
    {
        igh_cp_async16_u32(sA_wr0 + st_off, gA0, pred0);
        igh_cp_async16_u32(sA_wr1 + st_off, gA1, pred1);
        igh_cp_async16_u32_unpred(sB_wr0 + st_off, gB0);
        igh_cp_async16_u32_unpred(sB_wr1 + st_off, gB1);
        gA0 += IGH_BK; gA1 += IGH_BK; gB0 += IGH_BK; gB1 += IGH_BK;
    };

    if (0 < KT) issue_stage(0u);
    igh_cp_async_commit();
    if (1 < KT) issue_stage((u32) IGH_STAGE_STRIDE);
    igh_cp_async_commit();

    u32 af[2][4];
    u32 bf[2][IGH_NT][2];
    auto load_b = [&](int buf, u32 st_off, int kk)
    {
        u32 ra[4], rb[4];
        igh_ldmatrix_x4_u32(ra, sB_rd[0][kk] + st_off);
        igh_ldmatrix_x4_u32(rb, sB_rd[1][kk] + st_off);
        bf[buf][0][0] = ra[0]; bf[buf][0][1] = ra[2];
        bf[buf][1][0] = ra[1]; bf[buf][1][1] = ra[3];
        bf[buf][2][0] = rb[0]; bf[buf][2][1] = rb[2];
        bf[buf][3][0] = rb[1]; bf[buf][3][1] = rb[3];
    };

    u32 rd_off = 0u;
    u32 wr_off = (u32) (2 * IGH_STAGE_STRIDE);

    igh_cp_async_wait<1>();
    __syncthreads();

    for (int kt = 0; kt < KT; ++kt)
    {
        load_b(0, rd_off, 0);
        igh_ldmatrix_x4_u32(af[0], sA_rd[0][0] + rd_off);
        RTC_UNROLL
        for (int i = 0; i < IGH_MT; ++i)
        {
            if (i + 1 < IGH_MT) igh_ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][0] + rd_off);
            else                load_b(1, rd_off, 1);
            const int cur = i & 1;
            RTC_UNROLL
            for (int j = 0; j < IGH_NT; ++j)
                igh_mma_s8(acc[i][j], af[cur], bf[0][j]);
        }

        if (kt + 2 < KT) issue_stage(wr_off);
        igh_cp_async_commit();

        igh_ldmatrix_x4_u32(af[0], sA_rd[0][1] + rd_off);
        RTC_UNROLL
        for (int i = 0; i < IGH_MT; ++i)
        {
            if (i + 1 < IGH_MT) igh_ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][1] + rd_off);
            const int cur = i & 1;
            RTC_UNROLL
            for (int j = 0; j < IGH_NT; ++j)
                igh_mma_s8(acc[i][j], af[cur], bf[1][j]);
        }

        rd_off = (rd_off == (u32) (2 * IGH_STAGE_STRIDE)) ? 0u : (rd_off + (u32) IGH_STAGE_STRIDE);
        wr_off = (wr_off == (u32) (2 * IGH_STAGE_STRIDE)) ? 0u : (wr_off + (u32) IGH_STAGE_STRIDE);

        if (kt + 1 < KT)
        {
            igh_cp_async_wait<1>();
            __syncthreads();
        }
    }

    igh_cp_async_wait<0>();
    __syncthreads();

    rtc_half4 svh_reg;
#if K_HAS_SVH
    svh_reg = ((const rtc_half4*) (svh + bn))[lane];
#endif

    i32* s_ep = (i32*) smem;
    const int g = lane >> 2;
    const int t = lane & 3;

    RTC_UNROLL
    for (int p = 0; p < 2; ++p)
    {
        if (p > 0) __syncthreads();
        const int i_base = p * 2;

        RTC_UNROLL
        for (int ii = 0; ii < 2; ++ii)
        {
            const int i = i_base + ii;
            RTC_UNROLL
            for (int j = 0; j < IGH_NT; ++j)
            {
                int col = wn * IGH_WN + j * 8 + t * 2;
                int ep_r0 = wm * 32 + ii * 16 + g;
                int ep_r1 = ep_r0 + 8;
                *(int2*) (s_ep + ep_r0 * IGH_EP_STRIDE + col) = make_int2(acc[i][j][0], acc[i][j][1]);
                *(int2*) (s_ep + ep_r1 * IGH_EP_STRIDE + col) = make_int2(acc[i][j][2], acc[i][j][3]);
            }
        }
        __syncthreads();

        RTC_UNROLL
        for (int rr = 0; rr < 8; ++rr)
        {
            int r = warp + rr * 8;
            int local_m = (r < 32) ? (i_base * 16 + r) : (64 + i_base * 16 + (r - 32));
            int grow = bm + local_m;
            if (grow >= M) continue;

            int4 vi = ((const int4*) (s_ep + r * IGH_EP_STRIDE))[lane];
            float v0 = (float) vi.x;
            float v1 = (float) vi.y;
            float v2 = (float) vi.z;
            float v3 = (float) vi.w;
            float s0 = v0 + v1, d0 = v0 - v1;
            float s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1;
            float h2 = s0 - s1, h3 = d0 - d1;
            rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane);

            float sc = row_scales[grow] * w_scale_r;
            h0 *= sc; h1 *= sc; h2 *= sc; h3 *= sc;

#if K_OUT_F32
#if K_HAS_SVH
            h0 *= rtc_h2_lo_f(svh_reg.x);
            h1 *= rtc_h2_hi_f(svh_reg.x);
            h2 *= rtc_h2_lo_f(svh_reg.y);
            h3 *= rtc_h2_hi_f(svh_reg.y);
#endif
            float* dst = (float*) Y + (u64) grow * (u64) ldy + (u64) bn;
            ((float4*) dst)[lane] = make_float4(h0, h1, h2, h3);
#else
            rtc_half4 out_h;
            out_h.x = rtc_f2_to_h2(h0, h1);
            out_h.y = rtc_f2_to_h2(h2, h3);
#if K_HAS_SVH
            out_h.x = rtc_h2_mul(out_h.x, svh_reg.x);
            out_h.y = rtc_h2_mul(out_h.y, svh_reg.y);
#endif
            rtc_half* dst = (rtc_half*) Y + (u64) grow * (u64) ldy + (u64) bn;
            ((rtc_half4*) dst)[lane] = out_h;
#endif
        }
    }
}
