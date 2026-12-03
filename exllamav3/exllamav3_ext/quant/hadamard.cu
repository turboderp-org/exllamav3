#include <cuda_fp16.h>
#include "quantize.cuh"
#include "hadamard.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty_like.h>
#include "../util.h"
#include "../util.cuh"
#include "hadamard_inner.cuh"

template <bool pre_scale, bool post_scale>
__global__ __launch_bounds__(32)
void had_hf_r_128_kernel
(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const float r_scale
)
{
    input_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    output_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    had_hf_r_128_inner<pre_scale, post_scale>(input_ptr, output_ptr, scale, r_scale);
}

template <bool pre_scale, bool post_scale>
__global__ __launch_bounds__(32)
void had_ff_r_128_kernel
(
    const float* __restrict__ input_ptr,
    float* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const float r_scale
)
{
    input_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    output_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    had_ff_r_128_inner<pre_scale, post_scale>(input_ptr, output_ptr, scale, r_scale);
}

template <bool pre_scale, bool post_scale>
__global__ __launch_bounds__(32)
void had_hf_r_128_dual_kernel
(
    const half* __restrict__ input1_ptr,
    half* __restrict__ output1_ptr,
    const half* __restrict__ scale_1,
    const half* __restrict__ input2_ptr,
    half* __restrict__ output2_ptr,
    const half* __restrict__ scale_2,
    const float r_scale
)
{
    input1_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    output1_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    had_hf_r_128_inner<pre_scale, post_scale>(input1_ptr, output1_ptr, scale_1, r_scale);

    input2_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    output2_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    had_hf_r_128_inner<pre_scale, post_scale>(input2_ptr, output2_ptr, scale_2, r_scale);
}

template <bool pre_scale, bool post_scale>
__global__ __launch_bounds__(32)
void had_ff_r_128_dual_kernel
(
    const float* __restrict__ input1_ptr,
    float* __restrict__ output1_ptr,
    const half* __restrict__ scale_1,
    const float* __restrict__ input2_ptr,
    float* __restrict__ output2_ptr,
    const half* __restrict__ scale_2,
    const float r_scale
)
{
    input1_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    output1_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    had_ff_r_128_inner<pre_scale, post_scale>(input1_ptr, output1_ptr, scale_1, r_scale);

    input2_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    output2_ptr += (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    had_ff_r_128_inner<pre_scale, post_scale>(input2_ptr, output2_ptr, scale_2, r_scale);
}

// Batched-expert variant: the rows are B blocks of rows_per_expert rows, and the scale vector
// of a row comes from a [E, cols] table selected by ids[row / rows_per_expert] (the slab
// layout of moe_batch_recon.py)
template <bool pre_scale, bool post_scale>
__global__ __launch_bounds__(32)
void had_hf_r_128_batch_kernel
(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ table,
    const int64_t* __restrict__ ids,
    const int rows_per_expert,
    const float r_scale
)
{
    size_t off = (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    const half* scale = table + (size_t) ids[blockIdx.x / rows_per_expert] * gridDim.y * 128;
    had_hf_r_128_inner<pre_scale, post_scale>(input_ptr + off, output_ptr + off, scale, r_scale);
}

template <bool pre_scale, bool post_scale>
__global__ __launch_bounds__(32)
void had_ff_r_128_batch_kernel
(
    const float* __restrict__ input_ptr,
    float* __restrict__ output_ptr,
    const half* __restrict__ table,
    const int64_t* __restrict__ ids,
    const int rows_per_expert,
    const float r_scale
)
{
    size_t off = (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    const half* scale = table + (size_t) ids[blockIdx.x / rows_per_expert] * gridDim.y * 128;
    had_ff_r_128_inner<pre_scale, post_scale>(input_ptr + off, output_ptr + off, scale, r_scale);
}

/*
Compute y = (x.view(-1, 128) @ had_128).view(x.shape)
Works inplace if y == x
x and y must be same dtype, either float16 or float32
*/
void had_r_128
(
    const at::Tensor& input,
    const at::Tensor& output,
    const c10::optional<at::Tensor>& pre_scale,
    const c10::optional<at::Tensor>& post_scale,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_DIV(input, 1, 128);
    int rows = input.size(0);
    int cols = input.size(1);

    int blocks = cols / 128;
    float r_scale = scale * 0.088388347648f; // scale / sqrt(128)

    dim3 blockDim(32);
    dim3 gridDim(rows, blocks);

    if (input.dtype() == at::kHalf)
    {
        TORCH_CHECK_DTYPE(output, kHalf);
        if (!rows || !blocks) return;
        if (pre_scale.has_value())
            had_hf_r_128_kernel<true, false><<<gridDim, blockDim, 0, stream>>>
            (
                (const half*) input.data_ptr(),
                (half*) output.data_ptr(),
                (const half*) OPTPTR(pre_scale),
                r_scale
            );
        else if (post_scale.has_value())
            had_hf_r_128_kernel<false, true><<<gridDim, blockDim, 0, stream>>>
            (
                (const half*) input.data_ptr(),
                (half*) output.data_ptr(),
                (const half*) OPTPTR(post_scale),
                r_scale
            );
        else
            had_hf_r_128_kernel<false, false><<<gridDim, blockDim, 0, stream>>>
            (
                (const half*) input.data_ptr(),
                (half*) output.data_ptr(),
                (const half*) nullptr,
                r_scale
            );
        cuda_check(cudaPeekAtLastError());
    }

    else if (input.dtype() == at::kFloat)
    {
        TORCH_CHECK_DTYPE(output, kFloat);
        if (!rows || !blocks) return;
        if (pre_scale.has_value())
            had_ff_r_128_kernel<true, false><<<gridDim, blockDim, 0, stream>>>
            (
                (const float*) input.data_ptr(),
                (float*) output.data_ptr(),
                (const half*) OPTPTR(pre_scale),
                r_scale
            );
        else if (post_scale.has_value())
            had_ff_r_128_kernel<false, true><<<gridDim, blockDim, 0, stream>>>
            (
                (const float*) input.data_ptr(),
                (float*) output.data_ptr(),
                (const half*) OPTPTR(post_scale),
                r_scale
            );
        else
            had_ff_r_128_kernel<false, false><<<gridDim, blockDim, 0, stream>>>
            (
                (const float*) input.data_ptr(),
                (float*) output.data_ptr(),
                (const half*) nullptr,
                r_scale
            );
        cuda_check(cudaPeekAtLastError());
    }

    else TORCH_CHECK(false, "unsupported datatype");
}

void had_r_128_dual
(
    const at::Tensor& input1,
    const at::Tensor& output1,
    const c10::optional<at::Tensor>& pre_scale1,
    const c10::optional<at::Tensor>& post_scale1,
    const at::Tensor& input2,
    const at::Tensor& output2,
    const c10::optional<at::Tensor>& pre_scale2,
    const c10::optional<at::Tensor>& post_scale2,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input1.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_FULL(input1, output1);
    TORCH_CHECK_SHAPES_FULL(input1, input2);
    TORCH_CHECK_SHAPES_FULL(output1, output2);
    TORCH_CHECK_DIM(input1, 2);
    TORCH_CHECK_DIV(input1, 1, 128);
    int rows = input1.size(0);
    int cols = input1.size(1);

    TORCH_CHECK(
        pre_scale1.has_value() == pre_scale2.has_value() &&
        post_scale1.has_value() == post_scale2.has_value(),
        "Cannot mix scaling modes in dual had"
    )

    int blocks = cols / 128;
    float r_scale = scale * 0.088388347648f; // scale / sqrt(128)

    dim3 blockDim(32);
    dim3 gridDim(rows, blocks);

    if (input1.dtype() == at::kHalf)
    {
        TORCH_CHECK_DTYPE(output1, kHalf);
        if (!rows || !blocks) return;
        if (pre_scale1.has_value())
            had_hf_r_128_dual_kernel<true, false><<<gridDim, blockDim, 0, stream>>>
            (
                (const half*) input1.data_ptr(),
                (half*) output1.data_ptr(),
                (const half*) OPTPTR(pre_scale1),
                (const half*) input2.data_ptr(),
                (half*) output2.data_ptr(),
                (const half*) OPTPTR(pre_scale2),
                r_scale
            );
        else if (post_scale1.has_value())
            had_hf_r_128_dual_kernel<false, true><<<gridDim, blockDim, 0, stream>>>
            (
                (const half*) input1.data_ptr(),
                (half*) output1.data_ptr(),
                (const half*) OPTPTR(post_scale1),
                (const half*) input2.data_ptr(),
                (half*) output2.data_ptr(),
                (const half*) OPTPTR(post_scale2),
                r_scale
            );
        else
            had_hf_r_128_dual_kernel<false, false><<<gridDim, blockDim, 0, stream>>>
            (
                (const half*) input1.data_ptr(),
                (half*) output1.data_ptr(),
                (const half*) nullptr,
                (const half*) input2.data_ptr(),
                (half*) output2.data_ptr(),
                (const half*) nullptr,
                r_scale
            );
        cuda_check(cudaPeekAtLastError());
    }

    else if (input1.dtype() == at::kFloat)
    {
        TORCH_CHECK_DTYPE(output1, kFloat);
        if (!rows || !blocks) return;
        if (pre_scale1.has_value())
            had_ff_r_128_dual_kernel<true, false><<<gridDim, blockDim, 0, stream>>>
            (
                (const float*) input1.data_ptr(),
                (float*) output1.data_ptr(),
                (const half*) OPTPTR(pre_scale1),
                (const float*) input2.data_ptr(),
                (float*) output2.data_ptr(),
                (const half*) OPTPTR(pre_scale2),
                r_scale
            );
        else if (post_scale1.has_value())
            had_ff_r_128_dual_kernel<false, true><<<gridDim, blockDim, 0, stream>>>
            (
                (const float*) input1.data_ptr(),
                (float*) output1.data_ptr(),
                (const half*) OPTPTR(post_scale1),
                (const float*) input2.data_ptr(),
                (float*) output2.data_ptr(),
                (const half*) OPTPTR(post_scale2),
                r_scale
            );
        else
            had_ff_r_128_dual_kernel<false, false><<<gridDim, blockDim, 0, stream>>>
            (
                (const float*) input1.data_ptr(),
                (float*) output1.data_ptr(),
                (const half*) nullptr,
                (const float*) input2.data_ptr(),
                (float*) output2.data_ptr(),
                (const half*) nullptr,
                r_scale
            );
        cuda_check(cudaPeekAtLastError());
    }

    else TORCH_CHECK(false, "unsupported datatype");
}


/*
had_r_128 over a [B * rows_per_expert, cols] slab with per-expert pre/post scale vectors: the
scale of row r is table[ids[r / rows_per_expert]], tables are [E, cols] half. Works in place.
*/
void had_r_128_batch
(
    const at::Tensor& input,
    const at::Tensor& output,
    const c10::optional<at::Tensor>& pre_table,
    const c10::optional<at::Tensor>& post_table,
    const at::Tensor& ids,
    int rows_per_expert,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_DIV(input, 1, 128);
    TORCH_CHECK_DTYPE(ids, kLong);
    TORCH_CHECK(ids.is_contiguous(), "ids must be contiguous");
    TORCH_CHECK(rows_per_expert > 0, "rows_per_expert must be positive");
    TORCH_CHECK(pre_table.has_value() != post_table.has_value(), "exactly one of pre_table / post_table");
    int rows = input.size(0);
    int cols = input.size(1);
    TORCH_CHECK(rows % rows_per_expert == 0, "rows must be a multiple of rows_per_expert");
    TORCH_CHECK(ids.numel() >= rows / rows_per_expert, "ids too short for the slab");
    const at::Tensor& table = pre_table.has_value() ? pre_table.value() : post_table.value();
    TORCH_CHECK_DTYPE(table, kHalf);
    TORCH_CHECK_DIM(table, 2);
    TORCH_CHECK(table.is_contiguous() && table.size(1) == cols, "scale table must be contiguous [E, cols]");

    int blocks = cols / 128;
    float r_scale = scale * 0.088388347648f;
    dim3 blockDim(32);
    dim3 gridDim(rows, blocks);
    bool pre = pre_table.has_value();

    if (input.dtype() == at::kHalf)
    {
        TORCH_CHECK_DTYPE(output, kHalf);
        if (!rows || !blocks) return;
        if (pre)
            had_hf_r_128_batch_kernel<true, false><<<gridDim, blockDim, 0, stream>>>
            ((const half*) input.data_ptr(), (half*) output.data_ptr(), (const half*) table.data_ptr(),
             (const int64_t*) ids.data_ptr(), rows_per_expert, r_scale);
        else
            had_hf_r_128_batch_kernel<false, true><<<gridDim, blockDim, 0, stream>>>
            ((const half*) input.data_ptr(), (half*) output.data_ptr(), (const half*) table.data_ptr(),
             (const int64_t*) ids.data_ptr(), rows_per_expert, r_scale);
    }
    else if (input.dtype() == at::kFloat)
    {
        TORCH_CHECK_DTYPE(output, kFloat);
        if (!rows || !blocks) return;
        if (pre)
            had_ff_r_128_batch_kernel<true, false><<<gridDim, blockDim, 0, stream>>>
            ((const float*) input.data_ptr(), (float*) output.data_ptr(), (const half*) table.data_ptr(),
             (const int64_t*) ids.data_ptr(), rows_per_expert, r_scale);
        else
            had_ff_r_128_batch_kernel<false, true><<<gridDim, blockDim, 0, stream>>>
            ((const float*) input.data_ptr(), (float*) output.data_ptr(), (const half*) table.data_ptr(),
             (const int64_t*) ids.data_ptr(), rows_per_expert, r_scale);
    }
    else TORCH_CHECK(false, "unsupported datatype");
    cuda_check(cudaPeekAtLastError());
}

#if !defined(USE_ROCM)

template <bool pre_scale>
__global__ __launch_bounds__(256)
void had_r_128_quant_int8_smem_kernel
(
    const half* __restrict__ input_ptr,
    int8_t* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const half* __restrict__ scale_ptr,
    const int cols,
    const float r_scale
)
{
    extern __shared__ half s_row[];
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int blocks = cols >> 7;

    const half* x_row = input_ptr + (size_t) row * cols;
    int8_t* xq_row = output_ptr + (size_t) row * cols;

    float local_amax = 0.0f;
    for (int ch = warp; ch < blocks; ch += 8)
    {
        half4 v = ((const half4*) (x_row + ch * 128))[lane];
        if constexpr (pre_scale)
        {
            half4 sc = ((const half4*) (scale_ptr + ch * 128))[lane];
            v.x = __hmul2(v.x, sc.x);
            v.y = __hmul2(v.y, sc.y);
        }
        float v0 = __half2float(__low2half(v.x));
        float v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y));
        float v3 = __half2float(__high2half(v.y));
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1;
        float h2 = s0 - s1, h3 = d0 - d1;
        shuffle_had_f4x32(h0, h1, h2, h3, lane);
        h0 *= r_scale; h1 *= r_scale; h2 *= r_scale; h3 *= r_scale;
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))));
        half4 out_h;
        out_h.x = __floats2half2_rn(h0, h1);
        out_h.y = __floats2half2_rn(h2, h3);
        ((half4*) (s_row + ch * 128))[lane] = out_h;
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, d));
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (t == 0)
    {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    float inv_scale = s_inv_scale;
    int vecs = cols >> 2;
    for (int i = t; i < vecs; i += 256)
    {
        half4 v = ((const half4*) s_row)[i];
        int q0 = __float2int_rn(__half2float(__low2half(v.x))  * inv_scale);
        int q1 = __float2int_rn(__half2float(__high2half(v.x)) * inv_scale);
        int q2 = __float2int_rn(__half2float(__low2half(v.y))  * inv_scale);
        int q3 = __float2int_rn(__half2float(__high2half(v.y)) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        uint32_t p01 = __byte_perm((uint32_t) q0, (uint32_t) q1, 0x0040u);
        uint32_t p23 = __byte_perm((uint32_t) q2, (uint32_t) q3, 0x0040u);
        ((uint32_t*) xq_row)[i] = __byte_perm(p01, p23, 0x5410u);
    }
}

__global__ __launch_bounds__(256)
void quant_rows_int8_kernel
(
    const half* __restrict__ input_ptr,
    int8_t* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const int cols
)
{
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;
    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int vecs = cols >> 2;

    const half* x_row = input_ptr + (size_t) row * cols;
    int8_t* xq_row = output_ptr + (size_t) row * cols;

    float local_amax = 0.0f;
    for (int i = t; i < vecs; i += 256)
    {
        half4 v = ((const half4*) x_row)[i];
        float v0 = fabsf(__half2float(__low2half(v.x)));
        float v1 = fabsf(__half2float(__high2half(v.x)));
        float v2 = fabsf(__half2float(__low2half(v.y)));
        float v3 = fabsf(__half2float(__high2half(v.y)));
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, d));
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();
    if (t == 0)
    {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();
    float inv_scale = s_inv_scale;
    for (int i = t; i < vecs; i += 256)
    {
        half4 v = ((const half4*) x_row)[i];
        int q0 = __float2int_rn(__half2float(__low2half(v.x))  * inv_scale);
        int q1 = __float2int_rn(__half2float(__high2half(v.x)) * inv_scale);
        int q2 = __float2int_rn(__half2float(__low2half(v.y))  * inv_scale);
        int q3 = __float2int_rn(__half2float(__high2half(v.y)) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        uint32_t p01 = __byte_perm((uint32_t) q0, (uint32_t) q1, 0x0040u);
        uint32_t p23 = __byte_perm((uint32_t) q2, (uint32_t) q3, 0x0040u);
        ((uint32_t*) xq_row)[i] = __byte_perm(p01, p23, 0x5410u);
    }
}

void had_r_128_quant_int8
(
    const at::Tensor& input,
    const at::Tensor& output,
    const at::Tensor& row_scales,
    const c10::optional<at::Tensor>& pre_scale,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DTYPE(input, kHalf);
    TORCH_CHECK_DTYPE(output, kChar);
    TORCH_CHECK_DTYPE(row_scales, kFloat);
    TORCH_CHECK(input.is_contiguous() && output.is_contiguous() && row_scales.is_contiguous(),
                "had_r_128_quant_int8: tensors must be contiguous");
    TORCH_CHECK(row_scales.numel() == input.size(0), "had_r_128_quant_int8: row_scales size mismatch");
    TORCH_CHECK_DIV(input, 1, 128);

    int rows = (int) input.size(0);
    int cols = (int) input.size(1);
    if (!rows || !cols) return;

    float r_scale = scale * 0.088388347648f;
    if (cols <= 24576)
    {
        size_t smem = (size_t) cols * sizeof(half);
        if (pre_scale.has_value())
        {
            had_r_128_quant_int8_smem_kernel<true><<<rows, 256, smem, stream>>>
            (
                (const half*) input.data_ptr(),
                (int8_t*) output.data_ptr(),
                (float*) row_scales.data_ptr(),
                (const half*) OPTPTR(pre_scale),
                cols,
                r_scale
            );
        }
        else
        {
            had_r_128_quant_int8_smem_kernel<false><<<rows, 256, smem, stream>>>
            (
                (const half*) input.data_ptr(),
                (int8_t*) output.data_ptr(),
                (float*) row_scales.data_ptr(),
                nullptr,
                cols,
                r_scale
            );
        }
    }
    else
    {
        at::Tensor tmp = at::empty_like(input);
        had_r_128(input, tmp, pre_scale, c10::nullopt, scale);
        quant_rows_int8_kernel<<<rows, 256, 0, stream>>>
        (
            (const half*) tmp.data_ptr(),
            (int8_t*) output.data_ptr(),
            (float*) row_scales.data_ptr(),
            cols
        );
    }
    cuda_check(cudaPeekAtLastError());
}

template <bool out_fp32, bool post_scale>
__global__ __launch_bounds__(32)
void had_r_128_dequant_int32_kernel
(
    const int32_t* __restrict__ input_ptr,
    void* __restrict__ output_ptr,
    const float* __restrict__ row_scales,
    const half* __restrict__ scale_ptr,
    const int64_t in_stride,
    const int64_t out_stride,
    const float w_scale_r
)
{
    int row = blockIdx.x;
    int col_blk = blockIdx.y;
    int t = threadIdx.x & 31;

    int4 vi = ((const int4*) (input_ptr + (size_t) row * in_stride + col_blk * 128))[t];
    float v0 = (float) vi.x;
    float v1 = (float) vi.y;
    float v2 = (float) vi.z;
    float v3 = (float) vi.w;
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, t);

    float sc = row_scales[row] * w_scale_r;
    h0 *= sc; h1 *= sc; h2 *= sc; h3 *= sc;

    if constexpr (out_fp32)
    {
        if constexpr (post_scale)
        {
            half4 ps = ((const half4*) (scale_ptr + col_blk * 128))[t];
            h0 *= __half2float(__low2half(ps.x));
            h1 *= __half2float(__high2half(ps.x));
            h2 *= __half2float(__low2half(ps.y));
            h3 *= __half2float(__high2half(ps.y));
        }
        float* out_row = ((float*) output_ptr) + (size_t) row * out_stride + col_blk * 128;
        ((float4*) out_row)[t] = make_float4(h0, h1, h2, h3);
    }
    else
    {
        half4 out_h;
        out_h.x = __floats2half2_rn(h0, h1);
        out_h.y = __floats2half2_rn(h2, h3);
        if constexpr (post_scale)
        {
            half4 ps = ((const half4*) (scale_ptr + col_blk * 128))[t];
            out_h.x = __hmul2(out_h.x, ps.x);
            out_h.y = __hmul2(out_h.y, ps.y);
        }
        half* out_row = ((half*) output_ptr) + (size_t) row * out_stride + col_blk * 128;
        ((half4*) out_row)[t] = out_h;
    }
}

void had_r_128_dequant_int32
(
    const at::Tensor& input,
    const at::Tensor& output,
    const at::Tensor& row_scales,
    const c10::optional<at::Tensor>& post_scale,
    const float w_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DTYPE(input, kInt);
    TORCH_CHECK_DTYPE(row_scales, kFloat);
    TORCH_CHECK(input.stride(1) == 1 && output.stride(1) == 1,
                "had_r_128_dequant_int32: last dim must be contiguous");
    TORCH_CHECK(row_scales.is_contiguous() && row_scales.numel() == input.size(0),
                "had_r_128_dequant_int32: row_scales size mismatch");
    TORCH_CHECK_DIV(input, 1, 128);

    int rows = (int) input.size(0);
    int cols = (int) input.size(1);
    if (!rows || !cols) return;

    int blocks = cols / 128;
    float w_scale_r = w_scale * 0.088388347648f;
    dim3 blockDim(32);
    dim3 gridDim(rows, blocks);
    bool has_post = post_scale.has_value();
    const half* ps_ptr = has_post ? (const half*) OPTPTR(post_scale) : nullptr;
    int64_t in_stride = input.stride(0);
    int64_t out_stride = output.stride(0);

    if (output.dtype() == at::kHalf)
    {
        if (has_post)
            had_r_128_dequant_int32_kernel<false, true><<<gridDim, blockDim, 0, stream>>>
            ((const int32_t*) input.data_ptr(), output.data_ptr(), (const float*) row_scales.data_ptr(),
             ps_ptr, in_stride, out_stride, w_scale_r);
        else
            had_r_128_dequant_int32_kernel<false, false><<<gridDim, blockDim, 0, stream>>>
            ((const int32_t*) input.data_ptr(), output.data_ptr(), (const float*) row_scales.data_ptr(),
             nullptr, in_stride, out_stride, w_scale_r);
    }
    else if (output.dtype() == at::kFloat)
    {
        if (has_post)
            had_r_128_dequant_int32_kernel<true, true><<<gridDim, blockDim, 0, stream>>>
            ((const int32_t*) input.data_ptr(), output.data_ptr(), (const float*) row_scales.data_ptr(),
             ps_ptr, in_stride, out_stride, w_scale_r);
        else
            had_r_128_dequant_int32_kernel<true, false><<<gridDim, blockDim, 0, stream>>>
            ((const int32_t*) input.data_ptr(), output.data_ptr(), (const float*) row_scales.data_ptr(),
             nullptr, in_stride, out_stride, w_scale_r);
    }
    else TORCH_CHECK(false, "had_r_128_dequant_int32: unsupported output dtype");
    cuda_check(cudaPeekAtLastError());
}

#endif
