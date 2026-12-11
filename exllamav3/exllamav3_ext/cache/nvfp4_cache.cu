#include <cuda_fp16.h>
#include "nvfp4_cache.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "../fp_formats.cuh"

#define NVFP4_PAGE_SIZE 256
#define NVFP4_THREADS 256

// One thread per 16-value block, format as vLLM Qwen 4 _store_qat_row

__device__ __forceinline__ void quant_block(const half* in, uint8_t* out, uint8_t* out_scale)
{
    float x[16];
    uint4 raw[2] = { ((const uint4*) in)[0], ((const uint4*) in)[1] };
    const half* h = (const half*) raw;
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        x[j] = __half2float(h[j]);
        float a = fabsf(x[j]);
        if ((__float_as_uint(a) & 0x7fffffff) > 0x7f800000) a = INFINITY;   // NaN counts as inf
        amax = fmaxf(amax, a);
    }

    // inf / 6 clamps to 448: codes use that scale, only the stored byte becomes 0x7f
    uint8_t sb = float_to_e4m3_rn(fminf(fmaxf(amax * (1.0f / 6.0f), 0.001953125f), 448.0f));
    float s = e4m3_to_float(sb);
    *out_scale = amax < INFINITY ? sb : 0x7f;

    uint32_t packed[2] = { 0, 0 };
    #pragma unroll
    for (int j = 0; j < 16; ++j)
    {
        float a = fabsf(x[j]);
        uint32_t c = (a > 0.25f * s) + (a >= 0.75f * s) + (a > 1.25f * s) + (a >= 1.75f * s)
                   + (a > 2.5f * s) + (a >= 3.5f * s) + (a > 5.0f * s);
        c |= (__float_as_uint(x[j]) >> 31) << 3;
        packed[j / 8] |= c << ((j % 8) * 4);
    }
    *((uint2*) out) = make_uint2(packed[0], packed[1]);
}

__device__ __forceinline__ void dequant_block(const uint8_t* in, uint8_t scale, half* out)
{
    uint2 p = *((const uint2*) in);
    uint32_t w[2] = { p.x, p.y };
    float s = e4m3_to_float(scale);
    uint4 raw[2];
    half* h = (half*) raw;
    #pragma unroll
    for (int j = 0; j < 16; ++j)
        h[j] = __float2half_rn(e2m1_to_float((w[j / 8] >> ((j % 8) * 4)) & 0xf) * s);
    ((uint4*) out)[0] = raw[0];
    ((uint4*) out)[1] = raw[1];
}

__global__ void nvfp4_quant_cache_paged_kernel
(
    const half* __restrict__ k_in,
    uint8_t* __restrict__ k_out,
    uint8_t* __restrict__ k_out_scales,
    const half* __restrict__ v_in,
    uint8_t* __restrict__ v_out,
    uint8_t* __restrict__ v_out_scales,
    const uint32_t* __restrict__ cache_seqlens,
    const uint32_t* __restrict__ block_table,
    const int blocks_per_seq,      // block_table.size(1)
    const int blocks_per_token,    // token_dim / 16
    const int in_contiguous        // 1: k_in is (bsz, seq_len, ...), 0: k_in is pool-shaped
)
{
    int b = blockIdx.z;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks_per_token) return;
    int t = cache_seqlens[b] + blockIdx.y;
    int pos = block_table[b * blocks_per_seq + t / NVFP4_PAGE_SIZE] * NVFP4_PAGE_SIZE + t % NVFP4_PAGE_SIZE;
    int in_pos = in_contiguous ? b * gridDim.y + blockIdx.y : pos;
    size_t blk = (size_t) pos * blocks_per_token + i;
    size_t in_blk = (size_t) in_pos * blocks_per_token + i;

    quant_block(k_in + in_blk * 16, k_out + blk * 8, k_out_scales + blk);
    quant_block(v_in + in_blk * 16, v_out + blk * 8, v_out_scales + blk);
}

__global__ void nvfp4_dequant_cache_paged_kernel
(
    const uint8_t* __restrict__ k_in,
    const uint8_t* __restrict__ k_in_scales,
    half* __restrict__ k_out,
    const uint8_t* __restrict__ v_in,
    const uint8_t* __restrict__ v_in_scales,
    half* __restrict__ v_out,
    const uint32_t* __restrict__ cache_seqlens,
    const uint32_t* __restrict__ block_table,
    const int blocks_per_seq,
    const int blocks_per_token
)
{
    int b = blockIdx.y;
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int t = id / blocks_per_token;
    if (t >= cache_seqlens[b]) return;
    int i = id % blocks_per_token;
    int pos = block_table[b * blocks_per_seq + t / NVFP4_PAGE_SIZE] * NVFP4_PAGE_SIZE + t % NVFP4_PAGE_SIZE;
    size_t blk = (size_t) pos * blocks_per_token + i;

    dequant_block(k_in + blk * 8, k_in_scales[blk], k_out + blk * 16);
    dequant_block(v_in + blk * 8, v_in_scales[blk], v_out + blk * 16);
}

static int nvfp4_blocks_per_token(const at::Tensor& x, const at::Tensor& q, const at::Tensor& qs)
{
    int dim;
    if (x.dim() == 4) dim = x.size(2) * x.size(3);
    else if (x.dim() == 3) dim = x.size(2);
    else TORCH_CHECK(false, "nvfp4 cache: fp16 tensor must be 3D or 4D");
    TORCH_CHECK(dim % 16 == 0, "nvfp4 cache: dim must be a multiple of 16");
    TORCH_CHECK(q.dim() == 3 && q.size(2) == dim / 2, "nvfp4 cache: packed tensor must have shape (num_pages, page_size, dim // 2)");
    TORCH_CHECK(qs.dim() == 3 && qs.size(2) == dim / 16, "nvfp4 cache: scales must have shape (num_pages, page_size, dim // 16)");
    TORCH_CHECK(q.is_contiguous() && qs.is_contiguous() && x.is_contiguous(), "nvfp4 cache: tensors must be contiguous");
    return dim / 16;
}

void nvfp4_quant_cache_paged
(
    const at::Tensor& k_in,
    const at::Tensor& k_out,
    const at::Tensor& k_out_scales,
    const at::Tensor& v_in,
    const at::Tensor& v_out,
    const at::Tensor& v_out_scales,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    int page_size,
    int seq_len,
    bool in_contiguous
)
{
    const at::cuda::OptionalCUDAGuard device_guard(k_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(k_in, kHalf);
    TORCH_CHECK_DTYPE(v_in, kHalf);
    TORCH_CHECK_DTYPE(k_out, kByte);
    TORCH_CHECK_DTYPE(v_out, kByte);
    TORCH_CHECK_DTYPE(k_out_scales, kByte);
    TORCH_CHECK_DTYPE(v_out_scales, kByte);
    TORCH_CHECK_DTYPE(cache_seqlens, kInt);
    TORCH_CHECK_DTYPE(block_table, kInt);
    TORCH_CHECK_SHAPES_FULL(k_in, v_in);
    TORCH_CHECK_SHAPES_FULL(k_out, v_out);
    TORCH_CHECK_SHAPES_FULL(k_out_scales, v_out_scales);
    TORCH_CHECK(page_size == NVFP4_PAGE_SIZE, "Page size mismatch");
    TORCH_CHECK(seq_len >= 0, "nvfp4_quant_cache_paged: negative seq_len");
    int blocks_per_token = nvfp4_blocks_per_token(k_in, k_out, k_out_scales);

    int bsz = block_table.size(0);
    int blocks_per_seq = block_table.size(1);
    if (!seq_len || !bsz || !blocks_per_token) return;
    TORCH_CHECK(blocks_per_seq > 0, "nvfp4_quant_cache_paged: tokens to write but no pages in block table");

    int threads = MIN(blocks_per_token, NVFP4_THREADS);
    dim3 blocks(CEIL_DIVIDE(blocks_per_token, threads), seq_len, bsz);
    nvfp4_quant_cache_paged_kernel<<<blocks, threads, 0, stream>>>
    (
        (const half*) k_in.data_ptr(),
        (uint8_t*) k_out.data_ptr(),
        (uint8_t*) k_out_scales.data_ptr(),
        (const half*) v_in.data_ptr(),
        (uint8_t*) v_out.data_ptr(),
        (uint8_t*) v_out_scales.data_ptr(),
        (const uint32_t*) cache_seqlens.data_ptr(),
        (const uint32_t*) block_table.data_ptr(),
        blocks_per_seq,
        blocks_per_token,
        in_contiguous ? 1 : 0
    );
    cuda_check(cudaPeekAtLastError());
}

void nvfp4_dequant_cache_paged
(
    const at::Tensor& k_in,
    const at::Tensor& k_in_scales,
    const at::Tensor& k_out,
    const at::Tensor& v_in,
    const at::Tensor& v_in_scales,
    const at::Tensor& v_out,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    int page_size
)
{
    const at::cuda::OptionalCUDAGuard device_guard(k_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(k_in, kByte);
    TORCH_CHECK_DTYPE(v_in, kByte);
    TORCH_CHECK_DTYPE(k_in_scales, kByte);
    TORCH_CHECK_DTYPE(v_in_scales, kByte);
    TORCH_CHECK_DTYPE(k_out, kHalf);
    TORCH_CHECK_DTYPE(v_out, kHalf);
    TORCH_CHECK_DTYPE(cache_seqlens, kInt);
    TORCH_CHECK_DTYPE(block_table, kInt);
    TORCH_CHECK_SHAPES_FULL(k_in, v_in);
    TORCH_CHECK_SHAPES_FULL(k_in_scales, v_in_scales);
    TORCH_CHECK_SHAPES_FULL(k_out, v_out);
    TORCH_CHECK(page_size == NVFP4_PAGE_SIZE, "Page size mismatch");
    int blocks_per_token = nvfp4_blocks_per_token(k_out, k_in, k_in_scales);

    int bsz = block_table.size(0);
    int blocks_per_seq = block_table.size(1);
    if (!bsz || !blocks_per_seq || !blocks_per_token) return;

    int64_t per_seq = (int64_t) blocks_per_seq * NVFP4_PAGE_SIZE * blocks_per_token;
    dim3 blocks(CEIL_DIVIDE(per_seq, NVFP4_THREADS), bsz);
    nvfp4_dequant_cache_paged_kernel<<<blocks, NVFP4_THREADS, 0, stream>>>
    (
        (const uint8_t*) k_in.data_ptr(),
        (const uint8_t*) k_in_scales.data_ptr(),
        (half*) k_out.data_ptr(),
        (const uint8_t*) v_in.data_ptr(),
        (const uint8_t*) v_in_scales.data_ptr(),
        (half*) v_out.data_ptr(),
        (const uint32_t*) cache_seqlens.data_ptr(),
        (const uint32_t*) block_table.data_ptr(),
        blocks_per_seq,
        blocks_per_token
    );
    cuda_check(cudaPeekAtLastError());
}
