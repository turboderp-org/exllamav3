// Pure-C++ host launcher for FP16 row-major matmul (cuBLAS/hipBLAS + ROCm narrow-N RTC split-K).

#include "hgemm.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <limits>
#include <memory>

#include "util.h"
#include "quant/exl3_devctx.cuh"
#include "cublas_handle.cuh"
#if defined(USE_ROCM)
    #include "rtc_kernel.h"
    #include "rocm/wmma_gemm.cuh"
#endif

namespace {

inline void hgemm_cublas_check(cublasStatus_t r, const char* where)
{
    TORCH_CHECK(r == CUBLAS_STATUS_SUCCESS, where, ": cuBLAS error status ", (int) r);
}

#if defined(USE_ROCM)
constexpr int HGEMM_NARROW_MAX_M = 8;
constexpr int HGEMM_NARROW_MAX_N = 256;
constexpr int HGEMM_NARROW_THREADS = 256;
constexpr int HGEMM_NARROW_MAX_SPLITS = 64;
constexpr int HGEMM_NARROW_MIN_K_PER_SPLIT = 64;

bool hgemm_narrow_try
(
    const void* a_ptr,
    const void* b_ptr,
    void* c_ptr,
    bool output_fp32,
    int size_m,
    int size_k,
    int size_n,
    int64_t c_stride_m,
    int device,
    cudaStream_t stream
)
{
    if (size_m < 1 || size_m > HGEMM_NARROW_MAX_M || size_n < 1 || size_n > HGEMM_NARROW_MAX_N || size_k < 1)
        return false;

    int k_per_split = MAX(HGEMM_NARROW_MIN_K_PER_SPLIT, CEIL_DIVIDE(size_k, HGEMM_NARROW_MAX_SPLITS));
    int splits = CEIL_DIVIDE(size_k, k_per_split);
    void* ws = DevCtx::instance().get_ws(device);
    if (!ws || (size_t) splits * size_m * size_n * sizeof(float) > (size_t) WORKSPACE_SIZE) return false;

    auto k_part = rtc_get_or_compile(
        device,
        "util_hgemm_narrow_partial",
        {"rtc_kernels/util_kernels.cuh"},
        "hgemm_narrow_partial_rtc",
        {{"KERNEL_KIND", "6"}},
        {},
        HGEMM_NARROW_THREADS, 1, 1,
        0
    );
    void* part_args[] = { &a_ptr, &b_ptr, &ws, &size_m, &size_k, &size_n, &k_per_split };
    k_part->launch(splits, 1, 1, part_args, stream);

    auto k_red = rtc_get_or_compile(
        device,
        output_fp32 ? "util_hgemm_narrow_red_f32" : "util_hgemm_narrow_red_f16",
        {"rtc_kernels/util_kernels.cuh"},
        "hgemm_narrow_reduce_rtc",
        {
            {"KERNEL_KIND", "7"},
            {"K_FP32",      output_fp32 ? "1" : "0"},
        },
        {},
        HGEMM_NARROW_THREADS, 1, 1,
        0
    );
    int blocks = CEIL_DIVIDE(size_m * size_n, HGEMM_NARROW_THREADS);
    void* red_args[] = { &ws, &c_ptr, &size_m, &size_n, &splits, &c_stride_m };
    k_red->launch(blocks, 1, 1, red_args, stream);
    return true;
}
#endif

void hgemm_gemmex_impl
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor c,
    cudaStream_t stream
)
{
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && c.is_cuda() &&
                a.device() == b.device() && a.device() == c.device(),
                "hgemm: all tensors must be on the same CUDA device");
    const at::cuda::OptionalCUDAGuard device_guard(a.device());

    bool output_fp32 = c.dtype() == at::kFloat;
    bool output_fp16 = c.dtype() == at::kHalf;

    TORCH_CHECK(output_fp32 || output_fp16, "c must be float32 or float16");

    TORCH_CHECK_DTYPE(a, kHalf);
    TORCH_CHECK_DTYPE(b, kHalf);
    TORCH_CHECK_DIM(b, 2);
    TORCH_CHECK(c.dim() >= 2, "c must have at least 2 dimensions");
    TORCH_CHECK_SHAPES(a, -1, b, 0, 1);
    TORCH_CHECK_SHAPES(b, 1, c, -1, 1);
    TORCH_CHECK(c.stride(-1) == 1, "c must have contiguous columns");

    const void* a_ptr = a.data_ptr();
    const void* b_ptr = b.data_ptr();

    int size_k = (int) a.size(-1);
    int64_t size_m_ = 1;
    for (int d = 0; d < a.dim() - 1; ++d) size_m_ *= a.size(d);
    int size_m = (int) size_m_;
    int size_n = (int) b.size(-1);
    int64_t c_stride_m = c.stride(-2);
    TORCH_CHECK(c_stride_m >= size_n, "c row stride is too small");
    TORCH_CHECK(c_stride_m <= std::numeric_limits<int>::max(), "c row stride is too large");

    if (!size_m || !size_n) return;
    if (!size_k)
    {
        const size_t es = c.element_size();
        cuda_check(cudaMemset2DAsync(c.data_ptr(), c_stride_m * es, 0, size_n * es, size_m, stream));
        return;
    }

#if defined(USE_ROCM)
    if (hgemm_narrow_try(a_ptr, b_ptr, c.data_ptr(), output_fp32, size_m, size_k, size_n, c_stride_m, a.get_device(), stream))
        return;

    if (wmma_gemm_try((const half*) a_ptr, (const half*) b_ptr, c.data_ptr(), output_fp32, size_m, size_k, size_n, c_stride_m, a.get_device(), stream))
    {
        cuda_check(cudaPeekAtLastError());
        return;
    }
#endif

    cublasHandle_t cublas_handle = exl3_cublas_handle(stream);

    float alpha_ = 1.0f;
    float beta_ = 0.0f;
    cudaDataType_t c_type = output_fp32 ? CUDA_R_32F : CUDA_R_16F;
    auto r = cublasGemmEx
    (
        cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        size_n, size_m, size_k,
        &alpha_, b_ptr, CUDA_R_16F, size_n,
                 a_ptr, CUDA_R_16F, size_k,
        &beta_,  c.data_ptr(), c_type, (int) c_stride_m,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    hgemm_cublas_check(r, "hgemm");
    cuda_check(cudaPeekAtLastError());
}

}  // namespace

void hgemm_gr
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor c,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
    hgemm_gemmex_impl(a, b, c, stream);

    if (graph) graph->need_cublas = true;
}

void hgemm
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor c
)
{
    hgemm_gr(a, b, c, nullptr);
}

#if defined(USE_ROCM)
void hgemm_recon(at::Tensor a, at::Tensor b, at::Tensor c)
{
    hgemm(a, b, c);
}
#endif

void hgemm_batched
(
    at::Tensor a,
    at::Tensor w,
    at::Tensor c
)
{
    TORCH_CHECK(a.is_cuda() && w.is_cuda() && c.is_cuda() &&
                a.device() == w.device() && a.device() == c.device(),
                "hgemm_batched: all tensors must be on the same CUDA device");
#if !defined(USE_ROCM)
    if (hgemm_f16acc_try(a, w, c)) return;
#endif

    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(a, kHalf);
    TORCH_CHECK_DTYPE(w, kHalf);
    bool output_fp32 = c.dtype() == at::kFloat;
    TORCH_CHECK(output_fp32 || c.dtype() == at::kHalf, "hgemm_batched: c must be float32 or float16");
    TORCH_CHECK_DIM(a, 3);
    TORCH_CHECK_DIM(w, 3);
    TORCH_CHECK_DIM(c, 3);
    TORCH_CHECK(a.is_contiguous() && w.is_contiguous() && c.is_contiguous(), "hgemm_batched: tensors must be contiguous");
    TORCH_CHECK_SHAPES(a, 0, w, 0, 1);
    TORCH_CHECK_SHAPES(a, 0, c, 0, 1);
    TORCH_CHECK_SHAPES(a, 2, w, 1, 1);
    TORCH_CHECK_SHAPES(a, 1, c, 1, 1);
    TORCH_CHECK_SHAPES(w, 2, c, 2, 1);

    int batch = (int) a.size(0);
    int size_m = (int) a.size(1);
    int size_k = (int) a.size(2);
    int size_n = (int) w.size(2);
    if (!batch || !size_m || !size_n) return;
    if (!size_k)
    {
        cuda_check(cudaMemsetAsync(c.data_ptr(), 0, c.nbytes(), stream));
        return;
    }

    cublasHandle_t cublas_handle = exl3_cublas_handle(stream);

    float alpha_ = 1.0f;
    float beta_ = 0.0f;
    auto r = cublasGemmStridedBatchedEx
    (
        cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        size_n, size_m, size_k,
        &alpha_, w.data_ptr(), CUDA_R_16F, size_n, (long long) size_k * size_n,
                 a.data_ptr(), CUDA_R_16F, size_k, (long long) size_m * size_k,
        &beta_,  c.data_ptr(), output_fp32 ? CUDA_R_32F : CUDA_R_16F, size_n, (long long) size_m * size_n,
        batch,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    hgemm_cublas_check(r, "hgemm_batched");
    cuda_check(cudaPeekAtLastError());
}
