#include <cuda_fp16.h>
#include "sparse_head.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include "util.h"
#include "util.cuh"
#include "reduction.cuh"
#include "quant/exl3_devctx.cuh"

// Sparse draft head: x (m, k) fp16 times the column buffer w (k, n_alloc) fp16 or group/column-scaled int8,
// fp32 accumulation, plus optional bias, columns at or past n_active masked out, argmax per row, winning
// column mapped to its vocabulary id and optionally its embedding row gathered.
//
// Optimizations:
//  - Templated on M in {1, 2, 3, 4} and KS1 (ksplit == 1) to cut register & SMEM footprint and eliminate
//    runtime row branches in the streaming loop.
//  - Vectorized 128B/half-warp loads (uint4 = 8 halfs for fp16, uint2 = 8 int8s for int8; two k-rows per
//    warp step, 100% coalesced across cache lines).
//  - When ksplit == 1, block-local argmax runs directly inside Kernel 1 and writes one ValIdx per tile.
//  - When ksplit > 1, a parallel multi-block reduce (up to 64 blocks/row) replaces the single-block scan,
//    followed by a 1-block select + vectorized uint4 embedding row copy.

#define SH_THREADS 256
#define SH_WARPS 8
#define SH_COLS 128
#define SH_MAX_ROWS 4
#define SH_MAX_KSPLIT 16

// GNU attribute syntax on a lambda declarator is rejected when nvcc's host compiler is MSVC
#if defined(_MSC_VER)
    #define SH_LAMBDA_INLINE
#else
    #define SH_LAMBDA_INLINE __attribute__((always_inline))
#endif

template <int M, bool KS1>
__device__ __forceinline__ void sh_epilogue
(
    float (&acc)[M][8],
    float* __restrict__ red,
    const int warp,
    const int lane,
    const int ks,
    const int n_alloc,
    const int n_active,
    const float* __restrict__ bias,
    float* __restrict__ part,
    ValIdx* __restrict__ block_best
)
{
    const int half_lane = lane & 15;
    const int half_id = lane >> 4;
    const int col_tile = blockIdx.x * SH_COLS;

    // Combine the two half-warps (even/odd k-rows) inside each warp
    #pragma unroll
    for (int r = 0; r < M; ++r)
    {
        #pragma unroll
        for (int c = 0; c < 8; ++c)
            acc[r][c] += __shfl_xor_sync(0xffffffffu, acc[r][c], 16);
    }

    if (half_id == 0)
    {
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            float* dst = red + (warp * M + r) * SH_COLS + half_lane * 8;
            *reinterpret_cast<float4*>(dst)     = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
        }
    }
    __syncthreads();

    if constexpr (!KS1)
    {
        if (threadIdx.x < SH_COLS)
        {
            const int c = threadIdx.x;
            #pragma unroll
            for (int r = 0; r < M; ++r)
            {
                float v = 0.0f;
                #pragma unroll
                for (int s = 0; s < SH_WARPS; ++s)
                    v += red[(s * M + r) * SH_COLS + c];
                part[((size_t)ks * M + r) * n_alloc + col_tile + c] = v;
            }
        }
    }
    else
    {
        __shared__ ValIdx wbest[4];
        const int tid = threadIdx.x;
        const int col = col_tile + tid;
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            if (tid < SH_COLS)
            {
                float v = -INFINITY;
                int idx = 0;
                if (col < n_active)
                {
                    v = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < SH_WARPS; ++s)
                        v += red[(s * M + r) * SH_COLS + tid];
                    if (bias) v += bias[col];
                    idx = col;
                }
                ValIdx best{v, idx};
                best = warp_reduce_argmax(best);
                if ((tid & 31) == 0) wbest[tid >> 5] = best;
            }
            __syncthreads();
            if (tid == 0)
            {
                ValIdx best = wbest[0];
                #pragma unroll
                for (int w = 1; w < 4; ++w)
                    if (wbest[w].val > best.val) best = wbest[w];
                block_best[(size_t)r * gridDim.x + blockIdx.x] = best;
            }
            if constexpr (M > 1) __syncthreads();
        }
    }
}

template <int M, bool KS1>
__launch_bounds__(SH_THREADS)
__global__ void sparse_head_partial_fp16_kernel
(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const int k,
    const int n_alloc,
    const int n_active,
    const int ksplit,
    const float* __restrict__ bias,
    float* __restrict__ part,
    ValIdx* __restrict__ block_best
)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int half_lane = lane & 15;
    const int half_id = lane >> 4;
    const int col_tile = blockIdx.x * SH_COLS;
    const int col_off = half_lane * 8;
    const int ks = KS1 ? 0 : blockIdx.y;
    const int kb = KS1 ? k : (k / ksplit);
    const int kbase = ks * kb;
    const int kw = kb / SH_WARPS;
    const int i0 = warp * kw;

    extern __shared__ char smem_raw[];
    half* xs = reinterpret_cast<half*>(smem_raw);
    const size_t xs_bytes = (((size_t)M * kb * sizeof(half) + 15) & ~size_t(15));
    float* red = reinterpret_cast<float*>(smem_raw + xs_bytes);

    for (int idx = threadIdx.x; idx < M * kb; idx += SH_THREADS)
    {
        const int r = idx / kb;
        const int i = idx - r * kb;
        xs[idx] = x[(size_t)r * k + kbase + i];
    }
    __syncthreads();

    float acc[M][8];
    #pragma unroll
    for (int r = 0; r < M; ++r)
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    const uint4* wp = reinterpret_cast<const uint4*>(w + (size_t)kbase * n_alloc + col_tile + col_off);
    const size_t wstride = (size_t)n_alloc >> 3;

    auto accum_u4 = [&] (const uint4& wv, int row_i) SH_LAMBDA_INLINE
    {
        const half2 h0 = *reinterpret_cast<const half2*>(&wv.x);
        const half2 h1 = *reinterpret_cast<const half2*>(&wv.y);
        const half2 h2 = *reinterpret_cast<const half2*>(&wv.z);
        const half2 h3 = *reinterpret_cast<const half2*>(&wv.w);
        const float w0 = __low2float(h0), w1 = __high2float(h0);
        const float w2 = __low2float(h1), w3 = __high2float(h1);
        const float w4 = __low2float(h2), w5 = __high2float(h2);
        const float w6 = __low2float(h3), w7 = __high2float(h3);
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            const float xv = __half2float(xs[r * kb + row_i]);
            acc[r][0] = fmaf(xv, w0, acc[r][0]);
            acc[r][1] = fmaf(xv, w1, acc[r][1]);
            acc[r][2] = fmaf(xv, w2, acc[r][2]);
            acc[r][3] = fmaf(xv, w3, acc[r][3]);
            acc[r][4] = fmaf(xv, w4, acc[r][4]);
            acc[r][5] = fmaf(xv, w5, acc[r][5]);
            acc[r][6] = fmaf(xv, w6, acc[r][6]);
            acc[r][7] = fmaf(xv, w7, acc[r][7]);
        }
    };

    constexpr int UP = (M <= 2) ? 4 : 2;
    int i = i0;
    for (; i + 2 * UP <= i0 + kw; i += 2 * UP)
    {
        uint4 wv[UP];
        #pragma unroll
        for (int u = 0; u < UP; ++u)
            wv[u] = wp[(size_t)(i + 2 * u + half_id) * wstride];
        #pragma unroll
        for (int u = 0; u < UP; ++u)
            accum_u4(wv[u], i + 2 * u + half_id);
    }
    for (; i + 2 <= i0 + kw; i += 2)
    {
        uint4 wv = wp[(size_t)(i + half_id) * wstride];
        accum_u4(wv, i + half_id);
    }
    if (i < i0 + kw && half_id == 0)
    {
        uint4 wv = wp[(size_t)i * wstride];
        accum_u4(wv, i);
    }

    sh_epilogue<M, KS1>(acc, red, warp, lane, ks, n_alloc, n_active, bias, part, block_best);
}

template <int M, bool KS1>
__launch_bounds__(SH_THREADS)
__global__ void sparse_head_partial_i8_kernel
(
    const half* __restrict__ x,
    const int8_t* __restrict__ w,
    const half* __restrict__ w_scale,
    const int group_size,
    const int k,
    const int n_alloc,
    const int n_active,
    const int ksplit,
    const float* __restrict__ bias,
    float* __restrict__ part,
    ValIdx* __restrict__ block_best
)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int half_lane = lane & 15;
    const int half_id = lane >> 4;
    const int col_tile = blockIdx.x * SH_COLS;
    const int col_off = half_lane * 8;
    const int ks = KS1 ? 0 : blockIdx.y;
    const int kb = KS1 ? k : (k / ksplit);
    const int kbase = ks * kb;
    const int kw = kb / SH_WARPS;
    const int i0 = warp * kw;

    extern __shared__ char smem_raw[];
    half* xs = reinterpret_cast<half*>(smem_raw);
    const size_t xs_bytes = (((size_t)M * kb * sizeof(half) + 15) & ~size_t(15));
    float* red = reinterpret_cast<float*>(smem_raw + xs_bytes);

    for (int idx = threadIdx.x; idx < M * kb; idx += SH_THREADS)
    {
        const int r = idx / kb;
        const int i = idx - r * kb;
        xs[idx] = x[(size_t)r * k + kbase + i];
    }
    __syncthreads();

    float acc[M][8];
    #pragma unroll
    for (int r = 0; r < M; ++r)
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    // 16 lanes x uint2 (8 int8s = 8B) = 128 contiguous bytes (one cache line) per half-warp
    const uint2* wp = reinterpret_cast<const uint2*>(w + (size_t)kbase * n_alloc + col_tile + col_off);
    const size_t wstride = (size_t)n_alloc >> 3;

    constexpr int UP = (M <= 2) ? 4 : 2;
    for (int g_start = i0; g_start < i0 + kw; )
    {
        const int g_idx = (kbase + g_start) / group_size;
        int g_end = (g_idx + 1) * group_size - kbase;
        if (g_end > i0 + kw) g_end = i0 + kw;

        float gacc[M][8];
        #pragma unroll
        for (int r = 0; r < M; ++r)
            #pragma unroll
            for (int c = 0; c < 8; ++c) gacc[r][c] = 0.0f;

        auto accum_u2 = [&] (const uint2& wv, int row_i) SH_LAMBDA_INLINE
        {
            const uint32_t ux = wv.x, uy = wv.y;
            const float w0 = static_cast<float>(static_cast<int8_t>(ux));
            const float w1 = static_cast<float>(static_cast<int8_t>(ux >> 8));
            const float w2 = static_cast<float>(static_cast<int8_t>(ux >> 16));
            const float w3 = static_cast<float>(static_cast<int8_t>(ux >> 24));
            const float w4 = static_cast<float>(static_cast<int8_t>(uy));
            const float w5 = static_cast<float>(static_cast<int8_t>(uy >> 8));
            const float w6 = static_cast<float>(static_cast<int8_t>(uy >> 16));
            const float w7 = static_cast<float>(static_cast<int8_t>(uy >> 24));
            #pragma unroll
            for (int r = 0; r < M; ++r)
            {
                const float xv = __half2float(xs[r * kb + row_i]);
                gacc[r][0] = fmaf(xv, w0, gacc[r][0]);
                gacc[r][1] = fmaf(xv, w1, gacc[r][1]);
                gacc[r][2] = fmaf(xv, w2, gacc[r][2]);
                gacc[r][3] = fmaf(xv, w3, gacc[r][3]);
                gacc[r][4] = fmaf(xv, w4, gacc[r][4]);
                gacc[r][5] = fmaf(xv, w5, gacc[r][5]);
                gacc[r][6] = fmaf(xv, w6, gacc[r][6]);
                gacc[r][7] = fmaf(xv, w7, gacc[r][7]);
            }
        };

        int i = g_start;
        for (; i + 2 * UP <= g_end; i += 2 * UP)
        {
            uint2 wv[UP];
            #pragma unroll
            for (int u = 0; u < UP; ++u)
                wv[u] = wp[(size_t)(i + 2 * u + half_id) * wstride];
            #pragma unroll
            for (int u = 0; u < UP; ++u)
                accum_u2(wv[u], i + 2 * u + half_id);
        }
        for (; i + 2 <= g_end; i += 2)
        {
            uint2 wv = wp[(size_t)(i + half_id) * wstride];
            accum_u2(wv, i + half_id);
        }
        if (i < g_end && half_id == 0)
        {
            uint2 wv = wp[(size_t)i * wstride];
            accum_u2(wv, i);
        }

        const uint4 sv = *reinterpret_cast<const uint4*>(w_scale + (size_t)g_idx * n_alloc + col_tile + col_off);
        const half2 sh0 = *reinterpret_cast<const half2*>(&sv.x);
        const half2 sh1 = *reinterpret_cast<const half2*>(&sv.y);
        const half2 sh2 = *reinterpret_cast<const half2*>(&sv.z);
        const half2 sh3 = *reinterpret_cast<const half2*>(&sv.w);
        const float sc0 = __low2float(sh0), sc1 = __high2float(sh0);
        const float sc2 = __low2float(sh1), sc3 = __high2float(sh1);
        const float sc4 = __low2float(sh2), sc5 = __high2float(sh2);
        const float sc6 = __low2float(sh3), sc7 = __high2float(sh3);
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            acc[r][0] = fmaf(gacc[r][0], sc0, acc[r][0]);
            acc[r][1] = fmaf(gacc[r][1], sc1, acc[r][1]);
            acc[r][2] = fmaf(gacc[r][2], sc2, acc[r][2]);
            acc[r][3] = fmaf(gacc[r][3], sc3, acc[r][3]);
            acc[r][4] = fmaf(gacc[r][4], sc4, acc[r][4]);
            acc[r][5] = fmaf(gacc[r][5], sc5, acc[r][5]);
            acc[r][6] = fmaf(gacc[r][6], sc6, acc[r][6]);
            acc[r][7] = fmaf(gacc[r][7], sc7, acc[r][7]);
        }

        g_start = g_end;
    }

    sh_epilogue<M, KS1>(acc, red, warp, lane, ks, n_alloc, n_active, bias, part, block_best);
}

// Stage 2a (ksplit > 1): parallel multi-block partial sum + bias + argmax reduction across n_blocks blocks/row
__launch_bounds__(SH_THREADS)
__global__ void sparse_head_reduce_kernel
(
    const float* __restrict__ part,
    const int ksplit,
    const int m,
    const int n_alloc,
    const int n_active,
    const float* __restrict__ bias,
    ValIdx* __restrict__ block_best
)
{
    const int b = blockIdx.x;
    const int r = blockIdx.y;
    const int stride = gridDim.x * SH_THREADS;

    ValIdx best{-INFINITY, 0};
    for (int c = b * SH_THREADS + threadIdx.x; c < n_active; c += stride)
    {
        float v = 0.0f;
        for (int ks = 0; ks < ksplit; ++ks)
            v += part[((size_t)ks * m + r) * n_alloc + c];
        if (bias) v += bias[c];
        if (v > best.val) { best.val = v; best.idx = c; }
    }

    best = warp_reduce_argmax(best);
    __shared__ ValIdx warp_best[SH_WARPS];
    if ((threadIdx.x & 31) == 0) warp_best[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        best = warp_best[0];
        #pragma unroll
        for (int s = 1; s < SH_WARPS; ++s)
            if (warp_best[s].val > best.val) best = warp_best[s];
        block_best[(size_t)r * gridDim.x + b] = best;
    }
}

__device__ __forceinline__ void sh_copy_emb
(
    const half* __restrict__ emb_rows,
    half* __restrict__ out_emb,
    const int s_idx,
    const int r,
    const int hidden
)
{
    const half* src = emb_rows + (size_t)s_idx * hidden;
    half* dst = out_emb + (size_t)r * hidden;
    if ((hidden & 7) == 0 && (((uintptr_t)src | (uintptr_t)dst) & 15) == 0)
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        const int h8 = hidden >> 3;
        for (int h = threadIdx.x; h < h8; h += SH_THREADS)
            dst4[h] = src4[h];
    }
    else
    {
        for (int h = threadIdx.x; h < hidden; h += SH_THREADS)
            dst[h] = src[h];
    }
}

// Stage 2b: final reduction over n_items ValIdx candidates per row + transform + id map + vectorized emb gather
__launch_bounds__(SH_THREADS)
__global__ void sparse_head_select_kernel
(
    const ValIdx* __restrict__ block_best,
    const int n_items,
    const int64_t* __restrict__ cols,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_conf,
    const half* __restrict__ emb_rows,
    half* __restrict__ out_emb,
    const int hidden,
    const float pre_scale,
    const float softcap,
    const float post_scale
)
{
    const int r = blockIdx.x;
    const ValIdx* row_in = block_best + (size_t)r * n_items;

    ValIdx best{-INFINITY, 0};
    for (int i = threadIdx.x; i < n_items; i += SH_THREADS)
    {
        ValIdx v = row_in[i];
        if (v.val > best.val) best = v;
    }

    best = warp_reduce_argmax(best);
    __shared__ ValIdx warp_best[SH_WARPS];
    __shared__ int s_idx;
    if ((threadIdx.x & 31) == 0) warp_best[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        best = warp_best[0];
        #pragma unroll
        for (int s = 1; s < SH_WARPS; ++s)
            if (warp_best[s].val > best.val) best = warp_best[s];
        s_idx = best.idx;
        float conf = best.val * pre_scale;
        if (softcap != 0.0f) conf = tanhf(conf / softcap) * softcap;
        out_conf[r] = conf * post_scale;
        out_ids[r] = cols[best.idx];
    }
    __syncthreads();
    if (emb_rows)
        sh_copy_emb(emb_rows, out_emb, s_idx, r, hidden);
}

// Single-block fallback when n_active <= SH_THREADS or scratch has no room for Stage 2a block_best
__launch_bounds__(SH_THREADS)
__global__ void sparse_head_final_kernel
(
    const float* __restrict__ part,
    const int ksplit,
    const int m,
    const int n_alloc,
    const int n_active,
    const float* __restrict__ bias,
    const int64_t* __restrict__ cols,
    int64_t* __restrict__ out_ids,
    float* __restrict__ out_conf,
    const half* __restrict__ emb_rows,
    half* __restrict__ out_emb,
    const int hidden,
    const float pre_scale,
    const float softcap,
    const float post_scale
)
{
    const int r = blockIdx.x;
    ValIdx best{-INFINITY, 0};
    for (int c = threadIdx.x; c < n_active; c += SH_THREADS)
    {
        float v = 0.0f;
        for (int ks = 0; ks < ksplit; ++ks)
            v += part[((size_t)ks * m + r) * n_alloc + c];
        if (bias) v += bias[c];
        if (v > best.val) { best.val = v; best.idx = c; }
    }
    best = warp_reduce_argmax(best);
    __shared__ ValIdx warp_best[SH_WARPS];
    __shared__ int s_idx;
    if ((threadIdx.x & 31) == 0) warp_best[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        best = warp_best[0];
        #pragma unroll
        for (int s = 1; s < SH_WARPS; ++s)
            if (warp_best[s].val > best.val) best = warp_best[s];
        s_idx = best.idx;
        float conf = best.val * pre_scale;
        if (softcap != 0.0f) conf = tanhf(conf / softcap) * softcap;
        out_conf[r] = conf * post_scale;
        out_ids[r] = cols[best.idx];
    }
    __syncthreads();
    if (emb_rows)
        sh_copy_emb(emb_rows, out_emb, s_idx, r, hidden);
}

void sparse_head_argmax
(
    at::Tensor x,
    at::Tensor w,
    const c10::optional<at::Tensor>& bias,
    int64_t n_active,
    at::Tensor cols,
    at::Tensor out_ids,
    at::Tensor out_conf,
    at::Tensor scratch,
    const c10::optional<at::Tensor>& emb_rows,
    const c10::optional<at::Tensor>& out_emb,
    float pre_scale,
    float softcap,
    float post_scale,
    const c10::optional<at::Tensor>& w_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool is_i8 = (w.scalar_type() == at::kChar);
    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK(is_i8 || w.scalar_type() == at::kHalf, "sparse_head_argmax: w must be fp16 or int8");
    TORCH_CHECK_DTYPE(cols, kLong);
    TORCH_CHECK_DTYPE(out_ids, kLong);
    TORCH_CHECK_DTYPE(out_conf, kFloat);
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "sparse_head_argmax: x and w must be contiguous");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "sparse_head_argmax: x (m, k), w (k, n)");
    const int m = (int)x.size(0);
    const int k = (int)x.size(1);
    const int n_alloc = (int)w.size(1);
    TORCH_CHECK(m >= 1 && m <= SH_MAX_ROWS, "sparse_head_argmax: at most 4 rows");
    TORCH_CHECK(w.size(0) == k && k % SH_WARPS == 0, "sparse_head_argmax: k mismatch or not divisible by 8");
    TORCH_CHECK(n_alloc % SH_COLS == 0 && n_alloc >= SH_COLS, "sparse_head_argmax: n must be a multiple of 128");
    TORCH_CHECK(n_active >= 1 && n_active <= n_alloc, "sparse_head_argmax: n_active out of range");
    TORCH_CHECK(cols.size(0) >= n_alloc, "sparse_head_argmax: cols too short");

    const half* w_scale_ptr = nullptr;
    int group_size = k;
    if (is_i8)
    {
        TORCH_CHECK(w_scale.has_value() && w_scale->defined(), "sparse_head_argmax: int8 w requires w_scale");
        TORCH_CHECK_DTYPE((*w_scale), kHalf);
        TORCH_CHECK(w_scale->is_contiguous(), "sparse_head_argmax: w_scale must be contiguous");
        int num_groups = 1;
        if (w_scale->dim() == 1)
        {
            TORCH_CHECK(w_scale->size(0) == n_alloc, "sparse_head_argmax: 1D w_scale length mismatch");
        }
        else
        {
            TORCH_CHECK(w_scale->dim() == 2 && w_scale->size(1) == n_alloc,
                "sparse_head_argmax: w_scale must be (num_groups, n_alloc)");
            num_groups = (int)w_scale->size(0);
        }
        TORCH_CHECK(num_groups >= 1 && (k % num_groups) == 0,
            "sparse_head_argmax: k must be divisible by w_scale num_groups");
        group_size = k / num_groups;
        w_scale_ptr = (const half*)w_scale->data_ptr();
    }

    const int tiles = n_alloc / SH_COLS;
    const int device = x.get_device();
    const int num_sms = DevCtx::instance().get_num_sms(device);
    const int max_kb = (m <= 2) ? 2048 : 1024;

    // Pick power-of-2 ksplit: keep per-block xs within max_kb, target ~2x num_sms blocks so the GPU stays
    // saturated (preferring ksplit == 1 when tiles already fills >= 2x num_sms, skipping partial writes)
    int ksplit = 0;
    const int target_blocks = std::max(num_sms * 2, 1);
    for (int c = 1; c <= SH_MAX_KSPLIT; c <<= 1)
    {
        if (k % (c * SH_WARPS) != 0) continue;
        if (k / c > max_kb) continue;
        if (ksplit == 0) ksplit = c;
        else if (k / (c * SH_WARPS) >= 32) ksplit = c;
        else break;
        if (tiles * ksplit >= target_blocks) break;
    }
    TORCH_CHECK(ksplit > 0, "sparse_head_argmax: unsupported k");

    const size_t scratch_bytes = (size_t)scratch.numel() * (size_t)scratch.element_size();
    const size_t req_bytes = (ksplit == 1)
        ? (size_t)m * tiles * sizeof(ValIdx)
        : (size_t)ksplit * m * n_alloc * sizeof(float);
    TORCH_CHECK(scratch_bytes >= req_bytes, "sparse_head_argmax: scratch too small");

    const float* bias_ptr = nullptr;
    if (bias.has_value() && bias->defined())
    {
        TORCH_CHECK_DTYPE((*bias), kFloat);
        TORCH_CHECK(bias->size(0) >= n_alloc, "sparse_head_argmax: bias too short");
        bias_ptr = (const float*)bias->data_ptr();
    }

    const half* emb_ptr = nullptr;
    half* out_emb_ptr = nullptr;
    int hidden = 0;
    if (emb_rows.has_value() && emb_rows->defined())
    {
        TORCH_CHECK(out_emb.has_value() && out_emb->defined(), "sparse_head_argmax: out_emb required with emb_rows");
        TORCH_CHECK_DTYPE((*emb_rows), kHalf);
        TORCH_CHECK_DTYPE((*out_emb), kHalf);
        TORCH_CHECK(emb_rows->is_contiguous() && out_emb->is_contiguous(), "sparse_head_argmax: embedding tensors must be contiguous");
        hidden = (int)emb_rows->size(1);
        TORCH_CHECK(emb_rows->size(0) >= n_alloc && out_emb->size(0) >= m && out_emb->size(1) == hidden,
            "sparse_head_argmax: embedding shapes");
        emb_ptr = (const half*)emb_rows->data_ptr();
        out_emb_ptr = (half*)out_emb->data_ptr();
    }

    const int kb = k / ksplit;
    const size_t smem_bytes = (((size_t)m * kb * sizeof(half) + 15) & ~size_t(15))
                            + (size_t)SH_WARPS * m * SH_COLS * sizeof(float);

    float* part_ptr = (float*)scratch.data_ptr();
    ValIdx* ks1_best_ptr = reinterpret_cast<ValIdx*>(scratch.data_ptr());
    dim3 grid1(tiles, ksplit);

    auto launch_partial = [&] (auto m_tag, auto ks1_tag)
    {
        constexpr int M = decltype(m_tag)::value;
        constexpr bool KS1 = decltype(ks1_tag)::value;
        if (is_i8)
        {
            sparse_head_partial_i8_kernel<M, KS1><<<grid1, SH_THREADS, smem_bytes, stream>>>
            (
                (const half*)x.data_ptr(), (const int8_t*)w.data_ptr(), w_scale_ptr, group_size,
                k, n_alloc, (int)n_active, ksplit, bias_ptr, part_ptr, ks1_best_ptr
            );
        }
        else
        {
            sparse_head_partial_fp16_kernel<M, KS1><<<grid1, SH_THREADS, smem_bytes, stream>>>
            (
                (const half*)x.data_ptr(), (const half*)w.data_ptr(),
                k, n_alloc, (int)n_active, ksplit, bias_ptr, part_ptr, ks1_best_ptr
            );
        }
    };

    auto dispatch_m = [&] (auto ks1_tag)
    {
        switch (m)
        {
            case 1: launch_partial(std::integral_constant<int, 1>{}, ks1_tag); break;
            case 2: launch_partial(std::integral_constant<int, 2>{}, ks1_tag); break;
            case 3: launch_partial(std::integral_constant<int, 3>{}, ks1_tag); break;
            case 4: launch_partial(std::integral_constant<int, 4>{}, ks1_tag); break;
        }
    };

    if (ksplit == 1)
    {
        dispatch_m(std::true_type{});
        sparse_head_select_kernel<<<m, SH_THREADS, 0, stream>>>
        (
            ks1_best_ptr, tiles, (const int64_t*)cols.data_ptr(),
            (int64_t*)out_ids.data_ptr(), (float*)out_conf.data_ptr(),
            emb_ptr, out_emb_ptr, hidden, pre_scale, softcap, post_scale
        );
    }
    else
    {
        dispatch_m(std::false_type{});
        const int n_blocks = std::min(64, CEIL_DIVIDE((int)n_active, SH_THREADS));
        const size_t part_aligned = (req_bytes + 7) & ~size_t(7);
        const size_t tail_bytes = (size_t)m * n_blocks * sizeof(ValIdx);
        if (n_blocks > 1 && scratch_bytes >= part_aligned + tail_bytes)
        {
            ValIdx* block_best = reinterpret_cast<ValIdx*>(reinterpret_cast<char*>(scratch.data_ptr()) + part_aligned);
            sparse_head_reduce_kernel<<<dim3(n_blocks, m), SH_THREADS, 0, stream>>>
            (
                part_ptr, ksplit, m, n_alloc, (int)n_active, bias_ptr, block_best
            );
            sparse_head_select_kernel<<<m, SH_THREADS, 0, stream>>>
            (
                block_best, n_blocks, (const int64_t*)cols.data_ptr(),
                (int64_t*)out_ids.data_ptr(), (float*)out_conf.data_ptr(),
                emb_ptr, out_emb_ptr, hidden, pre_scale, softcap, post_scale
            );
        }
        else
        {
            sparse_head_final_kernel<<<m, SH_THREADS, 0, stream>>>
            (
                part_ptr, ksplit, m, n_alloc, (int)n_active, bias_ptr, (const int64_t*)cols.data_ptr(),
                (int64_t*)out_ids.data_ptr(), (float*)out_conf.data_ptr(),
                emb_ptr, out_emb_ptr, hidden, pre_scale, softcap, post_scale
            );
        }
    }
    cuda_check(cudaPeekAtLastError());
}
