// CUDA-only INT8 tensor-core GEMM with fused output 128-point Hadamard + dequantization epilogue,
// plus cached cublasLtMatmul INT8->INT32 path (igemm_recon).
// Excluded from ROCm builds via HIP_EXCLUDED_SOURCES (util/cuda_flags.py).

#include <cuda_fp16.h>
#include <cublasLt.h>
#include "hgemm.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "quant/hadamard_inner.cuh"
#include "quant/exl3_devctx.cuh"
#include <limits>
#include <mutex>
#include <unordered_map>

namespace igemm_had
{

constexpr int BM = 128, BN = 128, BK = 64;
constexpr int WARPS_M = 2, WARPS_N = 4, THREADS = WARPS_M * WARPS_N * 32;
constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;
constexpr int MT = WM / 16, NT = WN / 8;
constexpr int STAGES = 3;
constexpr int GROUP_M = 8;
constexpr int A_STAGE = BM * BK;
constexpr int B_STAGE = BN * BK;
constexpr int STAGE_STRIDE = A_STAGE + B_STAGE;  // 16384 B (interleaved A+B per stage)
constexpr int SMEM_BYTES = STAGES * STAGE_STRIDE;  // 48 KB
constexpr int EP_STRIDE = 132;  // 128 + 4 ints (16B aligned, 64 * 132 * 4 = 33,792 B <= 48 KB)

static_assert(SMEM_BYTES == 49152, "expected 48 KB shared memory");
static_assert(64 * EP_STRIDE * (int) sizeof(int32_t) <= SMEM_BYTES, "epilogue staging exceeds SMEM");

__device__ __forceinline__ uint32_t smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_u32(uint32_t smem_addr, const void* gmem, bool pred)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(src_size));
#else
    (void) smem_addr; (void) gmem; (void) pred;
#endif
}

__device__ __forceinline__ void cp_async16_u32_unpred(uint32_t smem_addr, const void* gmem)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem));
#else
    (void) smem_addr; (void) gmem;
#endif
}

__device__ __forceinline__ void cp_async_commit()
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait()
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#else
    (void) N;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_u32(uint32_t* r, uint32_t smem_addr)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr));
#else
    (void) r; (void) smem_addr;
#endif
}

__device__ __forceinline__ void mma_s8(int32_t* c, const uint32_t* a, const uint32_t* b)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
#endif
}

// Compute Y[m, :] = ((A[m, :] @ B^T) * (row_scales[m] * w_scale) @ H_128 / sqrt(128)) * svh
// A: [M, K] int8 row-major, B: [N, K] int8 row-major (col-major [K, N]), Y: [M, N] fp16 or fp32 (ldy >= N).
// Requires K % 64 == 0, N % 128 == 0; M arbitrary. Zero int32 global scratch buffer.
template <bool OUT_F32, bool HAS_SVH>
__global__ void __launch_bounds__(THREADS, 2)
igemm_had_kernel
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
    __shared__ __align__(16) int8_t smem[SMEM_BYTES];
    const uint32_t smem_base = smem_u32(smem);

    // L2-friendly grouped tile rasterization
    const int grid_n = gridDim.x;
    const int grid_m = gridDim.y;
    const int bid = blockIdx.y * grid_n + blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group = bid / group_size;
    const int first_m = group * GROUP_M;
    const int gm_eff = min(GROUP_M, grid_m - first_m);
    const int in_group = bid - group * group_size;
    const int bm = (first_m + in_group % gm_eff) * BM;
    const int bn = (in_group / gm_eff) * BN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;

    // Precompute global pointers & bank-conflict-free XOR-swizzled SMEM offsets once outside K-loop
    const int r0 = tid >> 2, ch0 = tid & 3;
    const int r1 = r0 + 64;
    const int sw0 = ch0 ^ ((r0 >> 1) & 3);
    const int sw1 = ch0 ^ ((r1 >> 1) & 3);
    const bool pred0 = (bm + r0) < M;
    const bool pred1 = (bm + r1) < M;

    const int8_t* gA0 = A + (size_t) (pred0 ? (bm + r0) : 0) * K + ch0 * 16;
    const int8_t* gA1 = A + (size_t) (pred1 ? (bm + r1) : 0) * K + ch0 * 16;
    const int8_t* gB0 = B + (size_t) (bn + r0) * K + ch0 * 16;
    const int8_t* gB1 = B + (size_t) (bn + r1) * K + ch0 * 16;

    const uint32_t sA_wr0 = smem_base + r0 * BK + sw0 * 16;
    const uint32_t sA_wr1 = smem_base + r1 * BK + sw1 * 16;
    const uint32_t sB_wr0 = smem_base + A_STAGE + r0 * BK + sw0 * 16;
    const uint32_t sB_wr1 = smem_base + A_STAGE + r1 * BK + sw1 * 16;

    const int lrow = lane & 15;
    const int lchunk = lane >> 4;
    uint32_t sA_rd[MT][2];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
    {
        int ra = wm * WM + i * 16 + lrow;
        int sw = (ra >> 1) & 3;
        sA_rd[i][0] = smem_base + ra * BK + (lchunk ^ sw) * 16;
        sA_rd[i][1] = smem_base + ra * BK + ((2 + lchunk) ^ sw) * 16;
    }
    uint32_t sB_rd[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j)
    {
        int rb = wn * WN + j * 16 + lrow;
        int sw = (rb >> 1) & 3;
        sB_rd[j][0] = smem_base + A_STAGE + rb * BK + (lchunk ^ sw) * 16;
        sB_rd[j][1] = smem_base + A_STAGE + rb * BK + ((2 + lchunk) ^ sw) * 16;
    }

    int32_t acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0;

    const int KT = K / BK;
    auto issue_stage = [&](uint32_t st_off)
    {
        cp_async16_u32(sA_wr0 + st_off, gA0, pred0);
        cp_async16_u32(sA_wr1 + st_off, gA1, pred1);
        cp_async16_u32_unpred(sB_wr0 + st_off, gB0);
        cp_async16_u32_unpred(sB_wr1 + st_off, gB1);
        gA0 += BK; gA1 += BK; gB0 += BK; gB1 += BK;
    };

    // Prologue: prefetch stages 0 and 1
    if (0 < KT) issue_stage(0);
    cp_async_commit();
    if (1 < KT) issue_stage(STAGE_STRIDE);
    cp_async_commit();

    uint32_t af[2][4];
    uint32_t bf[2][NT][2];
    auto load_b = [&](int buf, uint32_t st_off, int kk)
    {
        uint32_t ra[4], rb[4];
        ldmatrix_x4_u32(ra, sB_rd[0][kk] + st_off);
        ldmatrix_x4_u32(rb, sB_rd[1][kk] + st_off);
        bf[buf][0][0] = ra[0]; bf[buf][0][1] = ra[2];
        bf[buf][1][0] = ra[1]; bf[buf][1][1] = ra[3];
        bf[buf][2][0] = rb[0]; bf[buf][2][1] = rb[2];
        bf[buf][3][0] = rb[1]; bf[buf][3][1] = rb[3];
    };

    uint32_t rd_off = 0;
    uint32_t wr_off = 2 * STAGE_STRIDE;

    cp_async_wait<1>();
    __syncthreads();

    for (int kt = 0; kt < KT; ++kt)
    {
        // kk = 0 (overlaps kk=1 B load with final i=3 MMAs)
        load_b(0, rd_off, 0);
        ldmatrix_x4_u32(af[0], sA_rd[0][0] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i)
        {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][0] + rd_off);
            else            load_b(1, rd_off, 1);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_s8(acc[i][j], af[cur], bf[0][j]);
        }

        // Issue next stage mid-tile so cp.async overlaps kk = 1 MMAs without stalling kk = 0 ldmatrix
        if (kt + 2 < KT) issue_stage(wr_off);
        cp_async_commit();

        // kk = 1
        ldmatrix_x4_u32(af[0], sA_rd[0][1] + rd_off);
        #pragma unroll
        for (int i = 0; i < MT; ++i)
        {
            if (i + 1 < MT) ldmatrix_x4_u32(af[(i + 1) & 1], sA_rd[i + 1][1] + rd_off);
            const int cur = i & 1;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                mma_s8(acc[i][j], af[cur], bf[1][j]);
        }

        rd_off = (rd_off == 2 * STAGE_STRIDE) ? 0 : (rd_off + STAGE_STRIDE);
        wr_off = (wr_off == 2 * STAGE_STRIDE) ? 0 : (wr_off + STAGE_STRIDE);

        if (kt + 1 < KT)
        {
            cp_async_wait<1>();
            __syncthreads();
        }
    }

    // Drain async copies and repurpose SMEM for the fused 128-point Hadamard + dequant epilogue
    cp_async_wait<0>();
    __syncthreads();

    half4 svh_reg;
    if constexpr (HAS_SVH)
        svh_reg = ((const half4*) (svh + bn))[lane];

    int32_t* s_ep = reinterpret_cast<int32_t*>(smem);
    const int g = lane >> 2;
    const int t = lane & 3;

    // Two passes of 64 rows each (32 rows per wm) to fit 64 x 132 x 4B = 33 KB inside 48 KB SMEM
    #pragma unroll
    for (int p = 0; p < 2; ++p)
    {
        if (p > 0) __syncthreads();
        const int i_base = p * 2;

        #pragma unroll
        for (int ii = 0; ii < 2; ++ii)
        {
            const int i = i_base + ii;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
            {
                int col = wn * WN + j * 8 + t * 2;
                int ep_r0 = wm * 32 + ii * 16 + g;
                int ep_r1 = ep_r0 + 8;
                *reinterpret_cast<int2*>(s_ep + ep_r0 * EP_STRIDE + col) = make_int2(acc[i][j][0], acc[i][j][1]);
                *reinterpret_cast<int2*>(s_ep + ep_r1 * EP_STRIDE + col) = make_int2(acc[i][j][2], acc[i][j][3]);
            }
        }
        __syncthreads();

        // 8 warps x 8 rows = 64 rows, each warp transforms one full 128-col row in registers
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr)
        {
            int r = warp + rr * 8;
            int local_m = (r < 32) ? (i_base * 16 + r) : (64 + i_base * 16 + (r - 32));
            int grow = bm + local_m;
            if (grow >= M) continue;

            int4 vi = ((const int4*) (s_ep + r * EP_STRIDE))[lane];
            float v0 = (float) vi.x;
            float v1 = (float) vi.y;
            float v2 = (float) vi.z;
            float v3 = (float) vi.w;
            float s0 = v0 + v1, d0 = v0 - v1;
            float s1 = v2 + v3, d1 = v2 - v3;
            float h0 = s0 + s1, h1 = d0 + d1;
            float h2 = s0 - s1, h3 = d0 - d1;
            shuffle_had_f4x32(h0, h1, h2, h3, lane);

            float sc = row_scales[grow] * w_scale_r;
            h0 *= sc; h1 *= sc; h2 *= sc; h3 *= sc;

            if constexpr (OUT_F32)
            {
                if constexpr (HAS_SVH)
                {
                    h0 *= __half2float(__low2half(svh_reg.x));
                    h1 *= __half2float(__high2half(svh_reg.x));
                    h2 *= __half2float(__low2half(svh_reg.y));
                    h3 *= __half2float(__high2half(svh_reg.y));
                }
                float* dst = reinterpret_cast<float*>(Y) + (size_t) grow * ldy + bn;
                ((float4*) dst)[lane] = make_float4(h0, h1, h2, h3);
            }
            else
            {
                half4 out_h;
                out_h.x = __floats2half2_rn(h0, h1);
                out_h.y = __floats2half2_rn(h2, h3);
                if constexpr (HAS_SVH)
                {
                    out_h.x = __hmul2(out_h.x, svh_reg.x);
                    out_h.y = __hmul2(out_h.y, svh_reg.y);
                }
                half* dst = reinterpret_cast<half*>(Y) + (size_t) grow * ldy + bn;
                ((half4*) dst)[lane] = out_h;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Cached cublasLtMatmul INT8->INT32 path (significantly faster than cublasGemmEx on Ampere/Ada/Blackwell)

struct LtKey
{
    int device, m, n, k, ldc;
    bool operator==(const LtKey& o) const
    {
        return device == o.device && m == o.m && n == o.n && k == o.k && ldc == o.ldc;
    }
};

struct LtKeyHash
{
    size_t operator()(const LtKey& k) const
    {
        size_t h = (size_t) k.device;
        h = h * 1315423911u ^ (size_t) k.m;
        h = h * 1315423911u ^ (size_t) k.n;
        h = h * 1315423911u ^ (size_t) k.k;
        h = h * 1315423911u ^ (size_t) k.ldc;
        return h;
    }
};

static std::mutex g_lt_mu;
static std::unordered_map<LtKey, cublasLtMatmulAlgo_t, LtKeyHash> g_lt_cache;

// Request max SMEM carveout (100 KB on sm_86/89/120) so 2 x 48 KB CTAs/SM fit concurrently.
static bool g_carveout_set[MAX_DEVICES] = {};
static std::mutex g_carveout_mu;
static void ensure_carveout(int device)
{
    if (device < 0 || device >= MAX_DEVICES || g_carveout_set[device]) return;
    std::lock_guard<std::mutex> lk(g_carveout_mu);
    if (g_carveout_set[device]) return;
    const void* fns[4] = {
        (const void*) igemm_had_kernel<false, false>,
        (const void*) igemm_had_kernel<false, true>,
        (const void*) igemm_had_kernel<true, false>,
        (const void*) igemm_had_kernel<true, true>,
    };
    for (const void* fn : fns)
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    g_carveout_set[device] = true;
}

}  // namespace igemm_had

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

    igemm_had::ensure_carveout(a.get_device());
    float w_scale_r = w_scale * 0.088388347648f;
    dim3 block(igemm_had::THREADS);
    dim3 grid(N / igemm_had::BN, CEIL_DIVIDE(M, igemm_had::BM));

    if (out_f32)
    {
        if (has_svh)
            igemm_had::igemm_had_kernel<true, true><<<grid, block, 0, stream>>>
            ((const int8_t*) a.data_ptr(), (const int8_t*) b.data_ptr(), y.data_ptr(),
             (const float*) row_scales.data_ptr(), svh_ptr, w_scale_r, M, N, K, ldy);
        else
            igemm_had::igemm_had_kernel<true, false><<<grid, block, 0, stream>>>
            ((const int8_t*) a.data_ptr(), (const int8_t*) b.data_ptr(), y.data_ptr(),
             (const float*) row_scales.data_ptr(), nullptr, w_scale_r, M, N, K, ldy);
    }
    else
    {
        if (has_svh)
            igemm_had::igemm_had_kernel<false, true><<<grid, block, 0, stream>>>
            ((const int8_t*) a.data_ptr(), (const int8_t*) b.data_ptr(), y.data_ptr(),
             (const float*) row_scales.data_ptr(), svh_ptr, w_scale_r, M, N, K, ldy);
        else
            igemm_had::igemm_had_kernel<false, false><<<grid, block, 0, stream>>>
            ((const int8_t*) a.data_ptr(), (const int8_t*) b.data_ptr(), y.data_ptr(),
             (const float*) row_scales.data_ptr(), nullptr, w_scale_r, M, N, K, ldy);
    }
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

    int size_m = (int) a.size(0);
    int size_k = (int) a.size(1);
    int size_n = (int) b.size(0);
    int64_t c_stride_m = c.stride(0);
    TORCH_CHECK(c_stride_m >= size_n && c_stride_m <= std::numeric_limits<int>::max(),
                "igemm_recon: invalid c row stride");
    TORCH_CHECK((size_k & 3) == 0 && (size_n & 3) == 0 && (c_stride_m & 3) == 0,
                "igemm_recon: K, N, and c row stride must be divisible by 4");

    if (!size_m || !size_n) return;
    if (!size_k)
    {
        const size_t es = c.element_size();
        cuda_check(cudaMemset2DAsync(c.data_ptr(), c_stride_m * es, 0, size_n * es, size_m, stream));
        return;
    }

    int device = a.get_device();
    void* ws = DevCtx::instance().get_ws(device);
    size_t ws_size = WORKSPACE_SIZE;
    cublasLtHandle_t lt = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t desc;
    cublas_check(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32I, CUDA_R_32I));
    cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
    cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
    cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));

    cublasLtMatrixLayout_t layA, layB, layC;
    cublas_check(cublasLtMatrixLayoutCreate(&layA, CUDA_R_8I, size_k, size_n, size_k));
    cublas_check(cublasLtMatrixLayoutCreate(&layB, CUDA_R_8I, size_k, size_m, size_k));
    cublas_check(cublasLtMatrixLayoutCreate(&layC, CUDA_R_32I, size_n, size_m, (int64_t) c_stride_m));

    igemm_had::LtKey key{device, size_m, size_n, size_k, (int) c_stride_m};
    cublasLtMatmulAlgo_t algo;
    bool have_algo = false;
    {
        std::lock_guard<std::mutex> lk(igemm_had::g_lt_mu);
        auto it = igemm_had::g_lt_cache.find(key);
        if (it != igemm_had::g_lt_cache.end())
        {
            algo = it->second;
            have_algo = true;
        }
    }
    if (!have_algo)
    {
        cublasLtMatmulPreference_t pref;
        cublas_check(cublasLtMatmulPreferenceCreate(&pref));
        cublas_check(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)));
        cublasLtMatmulHeuristicResult_t heur;
        int ret_cnt = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            lt, desc, layA, layB, layC, layC, pref, 1, &heur, &ret_cnt);
        cublasLtMatmulPreferenceDestroy(pref);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS && ret_cnt > 0,
                    "igemm_recon: cublasLt heuristic failed (status ", (int) st, ")");
        algo = heur.algo;
        std::lock_guard<std::mutex> lk(igemm_had::g_lt_mu);
        if (igemm_had::g_lt_cache.size() < 4096)
            igemm_had::g_lt_cache.emplace(key, algo);
    }

    int32_t alpha_ = 1;
    int32_t beta_ = 0;
    cublasStatus_t r = cublasLtMatmul(
        lt, desc,
        &alpha_, b.data_ptr(), layA,
                 a.data_ptr(), layB,
        &beta_,  c.data_ptr(), layC,
                 c.data_ptr(), layC,
        &algo, ws, ws_size, stream
    );
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);
    cublas_check(r);
    cuda_check(cudaPeekAtLastError());
}
