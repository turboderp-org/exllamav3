#include <cuda_fp16.h>
#include "util.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "../cublas_handle.cuh"

#define NUM_THREADS 1024
#define BLOCK_SIZE 32768

#define uint64_cu unsigned long long int

__device__ inline uint64_cu warp_reduce_sum(uint64_cu v)
{
    for (int offset = 32 >> 1; offset > 0; offset >>= 1)
    {
        uint64_cu other_v = __shfl_down_sync(0xffffffff, v, offset);
        v += other_v;
    }
    return v;
}

__device__ inline uint64_cu block_reduce_sum(uint64_cu v)
{
    __shared__ uint64_cu shared[NUM_THREADS / 32];

    int lane_id = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    v = warp_reduce_sum(v);

    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();

    int max_warp_id = NUM_THREADS / 32;
    if (warp_id == 0)
    {
        v = lane_id < max_warp_id ? shared[lane_id] : 0;
        v = warp_reduce_sum(v);
    }
    __syncthreads();
    return v;
}

__device__ inline bool isinf(half v)
{
    return isinf(__half2float(v));
}

__device__ inline bool isnan(half v)
{
    return isnan(__half2float(v));
}

template <typename T>
__global__ __launch_bounds__(NUM_THREADS)
void count_inf_nan_kernel
(
    const T* __restrict__ x,
    uint64_cu* __restrict__ y,
    uint64_cu numel
)
{
    uint64_cu idx = (uint64_cu) blockIdx.x * BLOCK_SIZE + threadIdx.x;
    uint64_cu max_idx = MIN((uint64_cu) blockIdx.x * BLOCK_SIZE + BLOCK_SIZE, numel);
    uint64_cu thread_inf = 0;
    uint64_cu thread_nan = 0;
    for (; idx < max_idx; idx += NUM_THREADS)
    {
        T val = x[idx];
        if (isinf(val)) thread_inf++;
        if (isnan(val)) thread_nan++;
    }

    thread_inf = block_reduce_sum(thread_inf);
    thread_nan = block_reduce_sum(thread_nan);

    if (threadIdx.x == 0)
    {
        atomicAdd(y + 0, thread_inf);
        atomicAdd(y + 1, thread_nan);
    }
}

/*
Count number of inf and NaN values in tensor

x: Tensor to test
y: Output, dtype kLong, shape (2,)
*/

void count_inf_nan
(
    at::Tensor x,
    at::Tensor y
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(y, kLong);
    TORCH_CHECK(y.numel() >= 2, "count_inf_nan: y must hold two counters (inf, NaN)");
    TORCH_CHECK(x.dtype() == at::kHalf || x.dtype() == at::kFloat, "Unsupported dtype");

    uint64_cu numel = x.numel();
    if (!numel) return;
    uint64_cu num_blocks = CEIL_DIVIDE(numel, BLOCK_SIZE);

    if (x.dtype() == at::kHalf)
        count_inf_nan_kernel<half><<<num_blocks, NUM_THREADS, 0, stream>>>
        (
            (const half*) x.data_ptr(),
            (uint64_cu*) y.data_ptr(),
            numel
        );
    else if (x.dtype() == at::kFloat)
        count_inf_nan_kernel<float><<<num_blocks, NUM_THREADS, 0, stream>>>
        (
            (const float*) x.data_ptr(),
            (uint64_cu*) y.data_ptr(),
            numel
        );
    else
        TORCH_CHECK(false, "Unsupported dtype");
    cuda_check(cudaPeekAtLastError());
}

#define ROW_THREADS 256
#define PACK_BLOCK 64

template <typename T>
__device__ inline T zero_val();
template <> __device__ inline half zero_val<half>() { return __float2half(0.0f); }
template <> __device__ inline float zero_val<float>() { return 0.0f; }

template <typename T>
__global__ __launch_bounds__(ROW_THREADS)
void count_inf_nan_rows_kernel
(
    T* __restrict__ x,
    uint64_cu* __restrict__ inf_nan,
    uint8_t* __restrict__ row_finite,
    uint64_cu* __restrict__ bad_rows,
    int64_t rows,
    int64_t dim,
    bool zero_bad_inplace
)
{
    int64_t r = (int64_t) blockIdx.x;
    if (r >= rows) return;

    T* row_ptr = x + r * dim;
    uint64_cu t_inf = 0;
    uint64_cu t_nan = 0;
    for (int64_t c = threadIdx.x; c < dim; c += ROW_THREADS)
    {
        T val = row_ptr[c];
        if (isinf(val)) t_inf++;
        if (isnan(val)) t_nan++;
    }

    __shared__ uint64_cu s_inf[ROW_THREADS];
    __shared__ uint64_cu s_nan[ROW_THREADS];
    s_inf[threadIdx.x] = t_inf;
    s_nan[threadIdx.x] = t_nan;
    __syncthreads();

    for (int stride = ROW_THREADS >> 1; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
        {
            s_inf[threadIdx.x] += s_inf[threadIdx.x + stride];
            s_nan[threadIdx.x] += s_nan[threadIdx.x + stride];
        }
        __syncthreads();
    }

    bool ok = (s_inf[0] == 0) && (s_nan[0] == 0);
    if (threadIdx.x == 0)
    {
        if (s_inf[0]) atomicAdd(inf_nan + 0, s_inf[0]);
        if (s_nan[0]) atomicAdd(inf_nan + 1, s_nan[0]);
        if (row_finite) row_finite[r] = ok ? 1 : 0;
        if (bad_rows && !ok) atomicAdd(bad_rows, (uint64_cu) 1);
    }

    if (zero_bad_inplace && !ok)
    {
        T z = zero_val<T>();
        for (int64_t c = threadIdx.x; c < dim; c += ROW_THREADS)
            row_ptr[c] = z;
    }
}

/*
Single-pass row-wise inf/NaN counter and finite-row marker/sanitizer.

x: 2D contiguous (rows, dim), kHalf or kFloat
inf_nan: (2,) kLong device counter [inf, nan] (accumulated in place)
row_finite: optional (rows,) kByte/kBool device mask (1 = finite row, 0 = non-finite)
bad_rows: optional (1,) kLong device counter of non-finite rows (accumulated in place)
zero_bad_inplace: if true, zeros non-finite rows in x (zero writes on finite rows)
*/
void count_inf_nan_rows
(
    at::Tensor x,
    at::Tensor inf_nan,
    c10::optional<at::Tensor> row_finite,
    c10::optional<at::Tensor> bad_rows,
    bool zero_bad_inplace
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "count_inf_nan_rows: x must be 2D contiguous");
    TORCH_CHECK_DTYPE(inf_nan, kLong);
    TORCH_CHECK(inf_nan.numel() >= 2, "count_inf_nan_rows: inf_nan must hold two counters (inf, NaN)");
    TORCH_CHECK(x.dtype() == at::kHalf || x.dtype() == at::kFloat, "count_inf_nan_rows: unsupported dtype");

    int64_t rows = x.size(0);
    int64_t dim = x.size(1);
    if (!rows || !dim) return;

    uint8_t* rf_ptr = nullptr;
    if (row_finite.has_value())
    {
        TORCH_CHECK(row_finite->is_contiguous() && row_finite->numel() == rows &&
                    (row_finite->dtype() == at::kByte || row_finite->dtype() == at::kBool),
                    "count_inf_nan_rows: row_finite must be contiguous uint8/bool of length rows");
        rf_ptr = (uint8_t*) row_finite->data_ptr();
    }

    uint64_cu* bad_ptr = nullptr;
    if (bad_rows.has_value())
    {
        TORCH_CHECK_DTYPE(*bad_rows, kLong);
        TORCH_CHECK(bad_rows->numel() >= 1, "count_inf_nan_rows: bad_rows must hold at least 1 counter");
        bad_ptr = (uint64_cu*) bad_rows->data_ptr();
    }

    if (x.dtype() == at::kHalf)
        count_inf_nan_rows_kernel<half><<<(unsigned int) rows, ROW_THREADS, 0, stream>>>
        (
            (half*) x.data_ptr(),
            (uint64_cu*) inf_nan.data_ptr(),
            rf_ptr,
            bad_ptr,
            rows,
            dim,
            zero_bad_inplace
        );
    else
        count_inf_nan_rows_kernel<float><<<(unsigned int) rows, ROW_THREADS, 0, stream>>>
        (
            (float*) x.data_ptr(),
            (uint64_cu*) inf_nan.data_ptr(),
            rf_ptr,
            bad_ptr,
            rows,
            dim,
            zero_bad_inplace
        );
    cuda_check(cudaPeekAtLastError());
}

__global__ __launch_bounds__(ROW_THREADS)
void pack_upper_add_kernel
(
    float* __restrict__ packed_H,
    const float* __restrict__ gram,
    int n,
    int nb
)
{
    int pid = blockIdx.x;
    int bi = 0;
    int base = 0;
    for (int r = 0; r < nb; ++r)
    {
        int row_len = nb - r;
        if (pid >= base && pid < base + row_len)
        {
            bi = r;
            break;
        }
        base += row_len;
    }
    int bj = bi + (pid - base);
    int r0 = bi * PACK_BLOCK;
    int c0 = bj * PACK_BLOCK;
    float* dst = packed_H + (int64_t) pid * (PACK_BLOCK * PACK_BLOCK);

    for (int idx = threadIdx.x; idx < PACK_BLOCK * PACK_BLOCK; idx += ROW_THREADS)
    {
        int r = idx >> 6;
        int c = idx & 63;
        int gr = r0 + r;
        int gc = c0 + c;
        if (gr < n && gc < n)
            dst[idx] += gram[(int64_t) gr * n + gc];
    }
}

/*
Accumulate x^T @ x into block-packed upper-triangular FP32 Hessian packed_H using cuBLAS
fp32-accumulated GEMM into a reusable (n, n) scratch buffer followed by packed upper-triangle add.
Matches hessian_packed.accumulate_ layout (PACK_BLOCK = 64).
*/
void syrk_packed_add
(
    at::Tensor packed_H,
    at::Tensor x,
    at::Tensor gram_scratch
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "syrk_packed_add: x must be 2D contiguous");
    TORCH_CHECK_DTYPE(packed_H, kFloat);
    TORCH_CHECK_DTYPE(gram_scratch, kFloat);
    TORCH_CHECK(gram_scratch.is_contiguous(), "syrk_packed_add: gram_scratch must be contiguous");

    int T = (int) x.size(0);
    int n = (int) x.size(1);
    if (!T || !n) return;

    int nb = (n + PACK_BLOCK - 1) / PACK_BLOCK;
    int num_blks = nb * (nb + 1) / 2;
    TORCH_CHECK(packed_H.numel() == (int64_t) num_blks * PACK_BLOCK * PACK_BLOCK, "syrk_packed_add: packed_H size mismatch");
    TORCH_CHECK(gram_scratch.numel() >= (int64_t) n * n, "syrk_packed_add: gram_scratch too small");

    cublasHandle_t handle = exl3_cublas_handle(stream);
    float alpha = 1.0f;
    float beta = 0.0f;
    // Row-major x (T, n) is column-major A (n, T); C (n, n) = A @ A^T = x^T @ x
    cudaDataType_t x_type = x.dtype() == at::kHalf ? CUDA_R_16F : CUDA_R_32F;
    TORCH_CHECK(x.dtype() == at::kHalf || x.dtype() == at::kFloat, "syrk_packed_add: unsupported dtype");
    auto r = cublasGemmEx
    (
        handle,
        CUBLAS_OP_N, CUBLAS_OP_T,
        n, n, T,
        &alpha, x.data_ptr(), x_type, n,
                x.data_ptr(), x_type, n,
        &beta,  gram_scratch.data_ptr(), CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT
    );
    cublas_check(r);

    pack_upper_add_kernel<<<num_blks, ROW_THREADS, 0, stream>>>
    (
        (float*) packed_H.data_ptr(),
        (const float*) gram_scratch.data_ptr(),
        n,
        nb
    );
    cuda_check(cudaPeekAtLastError());
}