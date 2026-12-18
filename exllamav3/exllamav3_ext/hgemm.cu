#include <cuda_fp16.h>
#include "hgemm.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "quant/exl3_devctx.cuh"
#include "cublas_handle.cuh"
#include <limits>
#if defined(USE_ROCM)
    #include "rocm/wmma_gemm.cuh"
    #include "rocm/hgemm_narrow_rdna.cuh"
#endif

/*

Row-major matmul using cuBLAS, a @ b -> c
- if c is float16, operation is float16 @ float16 -> float16 (float16 accumulate)
- if c is float32, operation is float16 @ float16 -> float32 (float32 accumulate)
*/

using bfloat16 = __nv_bfloat16;

static void hgemm_gemmex_impl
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

    // Check shapes of a,b,c are compatible
    TORCH_CHECK_DTYPE(a, kHalf);
    TORCH_CHECK_DTYPE(b, kHalf);
    TORCH_CHECK_DIM(b, 2);
    TORCH_CHECK(c.dim() >= 2, "c must have at least 2 dimensions");
    TORCH_CHECK_SHAPES(a, -1, b, 0, 1);
    TORCH_CHECK_SHAPES(b, 1, c, -1, 1);
    TORCH_CHECK(c.stride(-1) == 1, "c must have contiguous columns");

    const half* a_ptr = (const half*) a.data_ptr();
    const half* b_ptr = (const half*) b.data_ptr();

    int size_k = a.size(-1);
    int64_t size_m_ = 1;
    for (int d = 0; d < a.dim() - 1; ++d) size_m_ *= a.size(d);
    int size_m = (int) size_m_;
    int size_n = b.size(-1);
    int64_t c_stride_m = c.stride(-2);
    TORCH_CHECK(c_stride_m >= size_n, "c row stride is too small");
    TORCH_CHECK(c_stride_m <= std::numeric_limits<int>::max(), "c row stride is too large");

    // No rows or no output columns: nothing to compute. Empty reduction (k = 0): the product is zero
    if (!size_m || !size_n) return;
    if (!size_k)
    {
        const size_t es = c.element_size();
        cuda_check(cudaMemset2DAsync(c.data_ptr(), c_stride_m * es, 0, size_n * es, size_m, stream));
        return;
    }

#if defined(USE_ROCM)
    // RDNA: narrow outputs at decode-class row counts on a split-K GEMV (rocm/hgemm_narrow_rdna.cuh)
    if (hgemm_narrow_try(a_ptr, b_ptr, c.data_ptr(), output_fp32, size_m, size_k, size_n, c_stride_m, a.get_device(), stream))
        return;

    // RDNA: the WMMA GEMM (rocm/wmma_gemm.cu) for the shapes its per-arch table routes there, mainly fp32
    // output, for which rocBLAS/hipBLASLt have no matrix-core kernels on these parts
    if (wmma_gemm_try(a_ptr, b_ptr, c.data_ptr(), output_fp32, size_m, size_k, size_n, c_stride_m, a.get_device(), stream))
    {
        cuda_check(cudaPeekAtLastError());
        return;
    }
#endif

    // Set cuBLAS modes and workspace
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
    cublas_check(r);
    cuda_check(cudaPeekAtLastError());
}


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
// Reconstruct-path GEMM. On CUDA this lives in hgemm_f16acc.cu, which ROCm builds leave out: always hipBLAS
void hgemm_recon(at::Tensor a, at::Tensor b, at::Tensor c)
{
    hgemm(a, b, c);
}
#endif

// Row-major matmul a [M, K] @ b_t [N, K]^T -> c [M, N] (fp16 or fp32), fp32 accumulation.
// Matches PyTorch F.linear's TN col-major layout, avoiding rocBLAS Tensile NN fallbacks on RDNA4.
void hgemm_recon_nt(at::Tensor a, at::Tensor b_t, at::Tensor c)
{
    TORCH_CHECK(a.is_cuda() && b_t.is_cuda() && c.is_cuda() &&
                a.device() == b_t.device() && a.device() == c.device(),
                "hgemm_recon_nt: all tensors must be on the same CUDA device");
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    bool output_fp32 = c.dtype() == at::kFloat;
    bool output_fp16 = c.dtype() == at::kHalf;
    TORCH_CHECK(output_fp32 || output_fp16, "hgemm_recon_nt: c must be float32 or float16");
    TORCH_CHECK_DTYPE(a, kHalf);
    TORCH_CHECK_DTYPE(b_t, kHalf);
    TORCH_CHECK_DIM(b_t, 2);
    TORCH_CHECK(c.dim() >= 2, "hgemm_recon_nt: c must have at least 2 dimensions");
    TORCH_CHECK(a.is_contiguous() && b_t.is_contiguous(), "hgemm_recon_nt: a and b_t must be contiguous");
    TORCH_CHECK_SHAPES(a, -1, b_t, 1, 1);
    TORCH_CHECK_SHAPES(b_t, 0, c, -1, 1);
    TORCH_CHECK(c.stride(-1) == 1, "hgemm_recon_nt: c must have contiguous columns");

    int size_k = a.size(-1);
    int64_t size_m_ = 1;
    for (int d = 0; d < a.dim() - 1; ++d) size_m_ *= a.size(d);
    int size_m = (int) size_m_;
    int size_n = b_t.size(0);
    int64_t c_stride_m = c.stride(-2);
    TORCH_CHECK(c_stride_m >= size_n && c_stride_m <= std::numeric_limits<int>::max(),
                "hgemm_recon_nt: invalid c row stride");

    if (!size_m || !size_n) return;
    if (!size_k)
    {
        const size_t es = c.element_size();
        cuda_check(cudaMemset2DAsync(c.data_ptr(), c_stride_m * es, 0, size_n * es, size_m, stream));
        return;
    }

    cublasHandle_t cublas_handle = exl3_cublas_handle(stream);
    float alpha_ = 1.0f;
    float beta_ = 0.0f;
    cudaDataType_t c_type = output_fp32 ? CUDA_R_32F : CUDA_R_16F;
    auto r = cublasGemmEx
    (
        cublas_handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        size_n, size_m, size_k,
        &alpha_, b_t.data_ptr(), CUDA_R_16F, size_k,
                 a.data_ptr(), CUDA_R_16F, size_k,
        &beta_,  c.data_ptr(), c_type, (int) c_stride_m,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    cublas_check(r);
    cuda_check(cudaPeekAtLastError());
}

/*
Strided-batched row-major matmul, a[b] @ w[b] -> c[b] for b in [0, B), fp16 inputs with fp32
accumulation (same cuBLAS setup as hgemm). a: [B, m, k], w: [B, k, n], c: [B, m, n], all
contiguous; c fp16 or fp32. Used by the batched expert reconstruct path (moe_batch_recon.py).
*/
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
    // Reconstruct-path GEMM: the fp16-accumulator kernel where it pays (GeForce), else cuBLAS. The ROCm build
    // has no fp16-accumulator kernel (hgemm_f16acc.cu is CUDA-only)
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

    int batch = a.size(0);
    int size_m = a.size(1);
    int size_k = a.size(2);
    int size_n = w.size(2);
    // No batches, rows or output columns: nothing to compute. Empty reduction (k = 0): the product is zero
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
    cublas_check(r);
    cuda_check(cudaPeekAtLastError());
}
