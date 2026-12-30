// Pure-C++ host launcher for CUDA INT8 tensor-core GEMM with fused Hadamard + dequant epilogue,
// plus cached cublasLtMatmul INT8->INT32 path (igemm_recon).
// Excluded from ROCm builds via HIP_EXCLUDED_SOURCES (util/cuda_flags.py).
// Device kernel is runtime-compiled via NVRTC from rtc_kernels/igemm_had.cuh.

#include <cublasLt.h>
#include "hgemm.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>

#include "util.h"
#include "quant/exl3_devctx.cuh"
#include "rtc_kernel.h"

namespace igemm_had
{

constexpr int BM = 128, BN = 128;
constexpr int THREADS = 256;

inline void igh_cuda_check(cudaError_t err, const char* where)
{
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, where, ": CUDA error: ", cudaGetErrorString(err));
    }
}

inline void igh_cublas_check(cublasStatus_t st, const char* where)
{
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, where, ": cuBLASLt error status ", (int) st);
}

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
        igemm_had::igh_cuda_check(
            cudaMemset2DAsync(y.data_ptr(), ldy * es, 0, N * es, M, stream),
            "igemm_had_dequant"
        );
        return;
    }

    bool has_svh = svh.has_value();
    const void* svh_ptr = has_svh ? OPTPTR(svh) : nullptr;
    if (has_svh)
    {
        TORCH_CHECK_DTYPE(svh.value(), kHalf);
        TORCH_CHECK(svh.value().is_contiguous() && svh.value().numel() >= N,
                    "igemm_had_dequant: svh must be contiguous half of length >= N");
    }

    int f32_i = out_f32 ? 1 : 0;
    int svh_i = has_svh ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "igemm_had_f%d_s%d", f32_i, svh_i);
    auto kern = rtc_get_or_compile(
        a.get_device(),
        key,
        {"rtc_kernels/igemm_had.cuh"},
        "igemm_had_rtc",
        {
            {"K_OUT_F32", std::to_string(f32_i)},
            {"K_HAS_SVH", std::to_string(svh_i)},
        },
        {},
        igemm_had::THREADS, 1, 1,
        0
    );
    // Request max SMEM carveout (100 KB on sm_86/89/120) so 2 x 48 KB CTAs/SM fit concurrently
    kern->set_preferred_smem_carveout(100);

    const void* a_ptr = a.data_ptr();
    const void* b_ptr = b.data_ptr();
    void* y_ptr = y.data_ptr();
    const void* rs_ptr = row_scales.data_ptr();
    float w_scale_r = w_scale * 0.088388347648f;

    void* args[] =
    {
        &a_ptr, &b_ptr, &y_ptr, &rs_ptr, &svh_ptr,
        &w_scale_r, &M, &N, &K, &ldy
    };
    kern->launch(N / igemm_had::BN, CEIL_DIVIDE(M, igemm_had::BM), 1, args, stream);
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
        igemm_had::igh_cuda_check(
            cudaMemset2DAsync(c.data_ptr(), c_stride_m * es, 0, size_n * es, size_m, stream),
            "igemm_recon"
        );
        return;
    }

    int device = a.get_device();
    void* ws = DevCtx::instance().get_ws(device);
    size_t ws_size = WORKSPACE_SIZE;
    cublasLtHandle_t lt = at::cuda::getCurrentCUDABlasLtHandle();

    cublasLtMatmulDesc_t desc;
    igemm_had::igh_cublas_check(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32I, CUDA_R_32I), "igemm_recon");
    cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
    igemm_had::igh_cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)), "igemm_recon");
    igemm_had::igh_cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)), "igemm_recon");

    cublasLtMatrixLayout_t layA, layB, layC;
    igemm_had::igh_cublas_check(cublasLtMatrixLayoutCreate(&layA, CUDA_R_8I, size_k, size_n, size_k), "igemm_recon");
    igemm_had::igh_cublas_check(cublasLtMatrixLayoutCreate(&layB, CUDA_R_8I, size_k, size_m, size_k), "igemm_recon");
    igemm_had::igh_cublas_check(cublasLtMatrixLayoutCreate(&layC, CUDA_R_32I, size_n, size_m, (int64_t) c_stride_m), "igemm_recon");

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
        igemm_had::igh_cublas_check(cublasLtMatmulPreferenceCreate(&pref), "igemm_recon");
        igemm_had::igh_cublas_check(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_size, sizeof(ws_size)), "igemm_recon");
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
    igemm_had::igh_cublas_check(r, "igemm_recon");
    igemm_had::igh_cuda_check(cudaPeekAtLastError(), "igemm_recon");
}
