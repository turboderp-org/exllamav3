#include <cuda_fp16.h>
#include "attn_res.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Functions.h>
#include "util.h"
#include "util.cuh"

#define AR_THREADS 1024         // norm of a row: one wide block
#define AR_MIX_THREADS 256      // mix of a row: every warp reduces every source's sums, so the block stays narrow
#define AR_MAX_SRC 8
#define AR_MIX_PER 16           // channels a mix thread keeps in registers: dim <= AR_MIX_PER * AR_MIX_THREADS
#define AR_MAX_Q 4
#define HC_THREADS 128
#define HC_MAX_DIM 128          // head_clip with bank: clipped vector staged in shared memory

// Sum over the block; sh holds one float per warp
__device__ __forceinline__ float ar_block_sum(float v, float* sh)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffff, v, offset);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
    if (warps == 1) return v;
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    v = lane < warps ? sh[lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
}

struct AttnResMixSrc
{
    int n;
    int slot[AR_MAX_SRC];
};

// Warp sum of v, left by lane 0 in sh[warp]
#define AR_WARP_PUT(v, sh)                                                                          \
{                                                                                                   \
    float a_ = (v);                                                                                 \
    for (int o_ = 16; o_ > 0; o_ /= 2) a_ += __shfl_xor_sync(0xffffffff, a_, o_);                   \
    if (lane == 0) (sh)[warp] = a_;                                                                 \
}

// One block per (row, output). An output is one query over one of up to two source sets, so that mixes of the
// same stack that do not depend on each other (a later loop pass mixes the states and the messages) share a
// launch. The source count is a run-time value under a fixed, unrolled bound, which keeps the accumulators in
// registers. Without NORM the kernel can leave each output's rms factor, rsqrt(mean square + norm_eps), for
// the message gates
template <bool NORM>
__global__ __launch_bounds__(AR_MIX_THREADS)
void attn_res_mix_kernel
(
    const float* __restrict__ x,            // (rows, slots, dim)
    const float* __restrict__ q0,           // (n_q0, dim)
    const float* __restrict__ q1,           // second set: (n_q1, dim)
    const float* __restrict__ nw,           // NORM: (n_w, dim)
    void* __restrict__ out0,                // (n_q0, rows, dim): half with NORM, else float
    void* __restrict__ out1,                // second set: (n_q1, rows, dim), float
    float* __restrict__ rms0,               // (n_q0, rows) or null
    float* __restrict__ rms1,               // second set: (n_q1, rows) or null
    const AttnResMixSrc src0,
    const AttnResMixSrc src1,
    const int rows,
    const int slots,
    const int dim,
    const int n_q0,
    const int n_w,
    const float mix_eps,
    const float norm_eps
)
{
    // One row of warp sums per reduced value: the sources' sums of squares, then their dot products
    static_assert(AR_MIX_THREADS / 32 >= AR_MAX_SRC, "a warp per source finishes the block sums");
    __shared__ float sh[2 * AR_MAX_SRC][AR_MIX_THREADS / 32];
    __shared__ float cs[AR_MAX_SRC];
    const int t = threadIdx.x;
    const int warp = t / 32, lane = t % 32, warps = AR_MIX_THREADS / 32;
    const int row = blockIdx.x;
    const bool second = (int) blockIdx.y >= n_q0;
    const int r = second ? (int) blockIdx.y - n_q0 : (int) blockIdx.y;
    const int n = second ? src1.n : src0.n;
    const float* xr = x + (size_t) row * slots * dim;
    const float* qr = (second ? q1 : q0) + (size_t) r * dim;

    const float* xs[AR_MAX_SRC];
    #pragma unroll
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        const int jj = j < n ? j : 0;
        xs[j] = xr + (size_t) (second ? src1.slot[jj] : src0.slot[jj]) * dim;
    }

    // Sum of squares of every source and its dot product with the query
    float ss[AR_MAX_SRC];
    float dq[AR_MAX_SRC];
    #pragma unroll
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        ss[j] = 0.0f;
        dq[j] = 0.0f;
    }
    for (int d = t; d < dim; d += AR_MIX_THREADS)
    {
        const float qv = qr[d];
        #pragma unroll
        for (int j = 0; j < AR_MAX_SRC; ++j)
        {
            if (j < n)
            {
                const float v = xs[j][d];
                ss[j] = fmaf(v, v, ss[j]);
                dq[j] = fmaf(v, qv, dq[j]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        if (j < n)
        {
            AR_WARP_PUT(ss[j], sh[j])
            AR_WARP_PUT(dq[j], sh[AR_MAX_SRC + j])
        }
    }
    __syncthreads();
    // Warp j finishes the two sums of source j
    if (warp < n)
    {
        float a = lane < warps ? sh[warp][lane] : 0.0f;
        float b = lane < warps ? sh[AR_MAX_SRC + warp][lane] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o /= 2)
        {
            a += __shfl_xor_sync(0xffffffff, a, o);
            b += __shfl_xor_sync(0xffffffff, b, o);
        }
        if (lane == 0)
        {
            sh[warp][0] = a;
            sh[AR_MAX_SRC + warp][0] = b;
        }
    }
    __syncthreads();

    // Softmax over the normed sources, by one warp for the block; c folds each source's rms factor into its
    // weight
    if (warp == 0)
    {
        float c[AR_MAX_SRC];
        const float sm_scale = rsqrtf((float) dim);
        float top = -INFINITY;
        #pragma unroll
        for (int j = 0; j < AR_MAX_SRC; ++j)
        {
            ss[j] = j < n ? rsqrtf(sh[j][0] / (float) dim + mix_eps) : 0.0f;
            c[j] = j < n ? sh[AR_MAX_SRC + j][0] * ss[j] * sm_scale : -INFINITY;
            top = fmaxf(top, c[j]);
        }
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < AR_MAX_SRC; ++j)
        {
            c[j] = j < n ? __expf(c[j] - top) : 0.0f;
            sum += c[j];
        }
        if (lane == 0)
        {
            #pragma unroll
            for (int j = 0; j < AR_MAX_SRC; ++j)
                cs[j] = j < n ? c[j] / sum * ss[j] : 0.0f;
        }
    }
    __syncthreads();
    float c[AR_MAX_SRC];
    #pragma unroll
    for (int j = 0; j < AR_MAX_SRC; ++j) c[j] = cs[j];

    // The mix at channel d
    #define AR_MIXED(mv, d)                                                                         \
    {                                                                                               \
        mv = 0.0f;                                                                                  \
        for (int j = 0; j < AR_MAX_SRC; ++j)                                                        \
            if (j < n) mv = fmaf(c[j], xs[j][d], mv);                                               \
    }

    const size_t o_base = ((size_t) r * rows + row) * dim;
    if constexpr (NORM)
    {
        half* o = (half*) out0 + o_base;
        const float* w = nw + (size_t) (r < n_w ? r : n_w - 1) * dim;
        if (dim <= AR_MIX_PER * AR_MIX_THREADS)
        {
            // A thread's channels of the mixed row stay in registers between the sum of squares and the write
            float mvs[AR_MIX_PER];
            float f = 0.0f;
            #pragma unroll
            for (int i = 0; i < AR_MIX_PER; ++i)
            {
                const int d = t + i * AR_MIX_THREADS;
                mvs[i] = 0.0f;
                if (d < dim)
                {
                    AR_MIXED(mvs[i], d)
                    f = fmaf(mvs[i], mvs[i], f);
                }
            }
            f = rsqrtf(ar_block_sum(f, sh[0]) / (float) dim + norm_eps);
            #pragma unroll
            for (int i = 0; i < AR_MIX_PER; ++i)
            {
                const int d = t + i * AR_MIX_THREADS;
                if (d < dim) o[d] = __float2half_rn(mvs[i] * f * w[d]);
            }
        }
        else
        {
            float f = 0.0f;
            for (int d = t; d < dim; d += AR_MIX_THREADS)
            {
                float mv;
                AR_MIXED(mv, d)
                f = fmaf(mv, mv, f);
            }
            f = rsqrtf(ar_block_sum(f, sh[0]) / (float) dim + norm_eps);
            for (int d = t; d < dim; d += AR_MIX_THREADS)
            {
                float mv;
                AR_MIXED(mv, d)
                o[d] = __float2half_rn(mv * f * w[d]);
            }
        }
    }
    else
    {
        float* o = (float*) (second ? out1 : out0) + o_base;
        float* rms = second ? rms1 : rms0;
        float f = 0.0f;
        for (int d = t; d < dim; d += AR_MIX_THREADS)
        {
            float mv;
            AR_MIXED(mv, d)
            o[d] = mv;
            f = fmaf(mv, mv, f);
        }
        if (rms)
        {
            f = ar_block_sum(f, sh[0]);
            if (t == 0) rms[(size_t) r * rows + row] = rsqrtf(f / (float) dim + norm_eps);
        }
    }
    #undef AR_MIXED
}

static AttnResMixSrc attn_res_mix_src(const std::vector<int>& src_slots, int slots)
{
    TORCH_CHECK(!src_slots.empty() && src_slots.size() <= AR_MAX_SRC, "attn_res_mix: 1 to 8 source slots");
    AttnResMixSrc src;
    src.n = (int) src_slots.size();
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        const int slot = src_slots[j < src.n ? j : 0];
        TORCH_CHECK(slot >= 0 && slot < slots, "attn_res_mix: source slot out of range");
        src.slot[j] = slot;
    }
    return src;
}

// Shapes of one set of outputs: queries (n, dim), out (n, rows, dim)
static int attn_res_mix_set(const at::Tensor& x, const at::Tensor& queries, const at::Tensor& out, int64_t rows)
{
    const int dim = (int) x.size(-1);
    TORCH_CHECK_DTYPE(queries, kFloat);
    TORCH_CHECK(queries.is_contiguous() && out.is_contiguous(), "attn_res_mix: queries and out must be contiguous");
    const int n_q = (int) queries.size(0);
    TORCH_CHECK(queries.dim() == 2 && queries.size(1) == dim && n_q >= 1 && n_q <= AR_MAX_Q, "attn_res_mix: queries must be (1..4, dim)");
    TORCH_CHECK(out.numel() == rows * n_q * dim, "attn_res_mix: out must be (queries, rows, dim)");
    return n_q;
}

void attn_res_mix
(
    const at::Tensor& x,
    const std::vector<int>& src_slots,
    const at::Tensor& queries,
    const c10::optional<at::Tensor>& norm_w,
    at::Tensor& out,
    float mix_eps,
    float norm_eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK(x.dim() >= 2 && x.is_contiguous(), "attn_res_mix: x must be contiguous (rows.., slots, dim)");
    const int dim = (int) x.size(-1);
    const int slots = (int) x.size(-2);
    const int64_t rows = dim && slots ? x.numel() / ((int64_t) slots * dim) : 0;
    const int n_q = attn_res_mix_set(x, queries, out, rows);
    const AttnResMixSrc src = attn_res_mix_src(src_slots, slots);
    int n_w = 0;
    if (norm_w.has_value())
    {
        const at::Tensor& w = norm_w.value();
        TORCH_CHECK_DTYPE(w, kFloat);
        TORCH_CHECK_DTYPE(out, kHalf);
        n_w = (int) w.size(0);
        TORCH_CHECK(w.dim() == 2 && w.size(1) == dim && w.is_contiguous() && (n_w == 1 || n_w == n_q),
                    "attn_res_mix: norm_w must be (1 or queries, dim)");
    }
    else
        TORCH_CHECK_DTYPE(out, kFloat);
    if (!rows) return;

    #define MIX_ARGS (const float*) x.data_ptr(), (const float*) queries.data_ptr(), nullptr, (const float*) OPTPTR(norm_w), \
                     (void*) out.data_ptr(), nullptr, nullptr, nullptr, src, src, (int) rows, slots, dim, n_q, n_w, \
                     mix_eps, norm_eps
    const dim3 grid((unsigned) rows, n_q);
    if (n_w) attn_res_mix_kernel<true><<<grid, AR_MIX_THREADS, 0, stream>>>(MIX_ARGS);
    else     attn_res_mix_kernel<false><<<grid, AR_MIX_THREADS, 0, stream>>>(MIX_ARGS);
    #undef MIX_ARGS
    cuda_check(cudaPeekAtLastError());
}

void attn_res_mix2
(
    const at::Tensor& x,
    const std::vector<int>& src_slots0,
    const at::Tensor& queries0,
    at::Tensor& out0,
    const std::vector<int>& src_slots1,
    const at::Tensor& queries1,
    at::Tensor& out1,
    float mix_eps,
    const c10::optional<at::Tensor>& rms0,
    const c10::optional<at::Tensor>& rms1,
    float rms_eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK_DTYPE(out0, kFloat);
    TORCH_CHECK_DTYPE(out1, kFloat);
    TORCH_CHECK(x.dim() >= 2 && x.is_contiguous(), "attn_res_mix: x must be contiguous (rows.., slots, dim)");
    const int dim = (int) x.size(-1);
    const int slots = (int) x.size(-2);
    const int64_t rows = dim && slots ? x.numel() / ((int64_t) slots * dim) : 0;
    const int n_q0 = attn_res_mix_set(x, queries0, out0, rows);
    const int n_q1 = attn_res_mix_set(x, queries1, out1, rows);
    const AttnResMixSrc src0 = attn_res_mix_src(src_slots0, slots);
    const AttnResMixSrc src1 = attn_res_mix_src(src_slots1, slots);
    TORCH_CHECK(rms0.has_value() == rms1.has_value(), "attn_res_mix: rms factors for both sets or neither");
    if (rms0.has_value())
    {
        TORCH_CHECK_DTYPE(rms0.value(), kFloat);
        TORCH_CHECK_DTYPE(rms1.value(), kFloat);
        TORCH_CHECK(rms0.value().is_contiguous() && rms0.value().numel() == n_q0 * rows &&
                    rms1.value().is_contiguous() && rms1.value().numel() == n_q1 * rows,
                    "attn_res_mix: rms factors must be (queries, rows)");
    }
    if (!rows) return;

    attn_res_mix_kernel<false><<<dim3((unsigned) rows, n_q0 + n_q1), AR_MIX_THREADS, 0, stream>>>
    (
        (const float*) x.data_ptr(), (const float*) queries0.data_ptr(), (const float*) queries1.data_ptr(), nullptr,
        (void*) out0.data_ptr(), (void*) out1.data_ptr(), (float*) OPTPTR(rms0), (float*) OPTPTR(rms1),
        src0, src1, (int) rows, slots, dim, n_q0, 0, mix_eps, rms_eps
    );
    cuda_check(cudaPeekAtLastError());
}

// Message gates in three kernels, so that a decode step's few rows spread over the device: a row of the down
// projection per block, a few channels of the blend per block. Every load is coalesced over the lanes of a
// warp: forget and gain are stored (rank, dim) so that neighbouring lanes read neighbouring channels.

#define ARG_THREADS 256
#define ARG_SPLIT 4                             // the blend splits the rank over this many thread groups
#define ARG_COLS (ARG_THREADS / ARG_SPLIT)      // channels of the blend per block

// d = D cat(rms(a), rms(m)). One block per (row, gate, row of D). The rms factors of a and m come from the
// mix that made them (attn_res_mix2), or are computed here
__global__ __launch_bounds__(ARG_THREADS)
void attn_res_gate_down_kernel
(
    const float* __restrict__ a,            // (n_a, rows, dim)
    const float* __restrict__ m,            // (gates, rows, dim)
    const float* __restrict__ down,         // (gates, rank, 2 * dim)
    const float* __restrict__ rms_a,        // (n_a, rows) or null
    const float* __restrict__ rms_m,        // (gates, rows) or null
    float* __restrict__ dvec,               // (gates, rows, rank)
    const int rows,
    const int dim,
    const int rank,
    const int n_a,
    const float gate_eps
)
{
    __shared__ float sh[4][ARG_THREADS / 32];
    const int t = threadIdx.x;
    const int warp = t / 32, lane = t % 32, warps = ARG_THREADS / 32;
    const int row = blockIdx.x;
    const int g = blockIdx.y;
    const int k = blockIdx.z;
    const int ga = g < n_a ? g : n_a - 1;
    const float* ar = a + ((size_t) ga * rows + row) * dim;
    const float* mr = m + ((size_t) g * rows + row) * dim;
    const float* dk = down + ((size_t) g * rank + k) * 2 * dim;
    const bool own_rms = rms_a == nullptr;

    // Dot products with both halves of the row, and the sums of squares where the factors are not given
    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int d = t; d < dim; d += ARG_THREADS)
    {
        const float av = ar[d], mv = mr[d];
        v[0] = fmaf(dk[d], av, v[0]);
        v[1] = fmaf(dk[dim + d], mv, v[1]);
        if (own_rms)
        {
            v[2] = fmaf(av, av, v[2]);
            v[3] = fmaf(mv, mv, v[3]);
        }
    }
    const int nv = own_rms ? 4 : 2;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        if (i < nv) AR_WARP_PUT(v[i], sh[i])
    __syncthreads();
    if (warp != 0) return;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        if (i < nv)
        {
            v[i] = lane < warps ? sh[i][lane] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o /= 2) v[i] += __shfl_xor_sync(0xffffffff, v[i], o);
        }
    }
    if (lane != 0) return;
    const float ra = own_rms ? rsqrtf(v[2] / (float) dim + gate_eps) : rms_a[(size_t) ga * rows + row];
    const float rm = own_rms ? rsqrtf(v[3] / (float) dim + gate_eps) : rms_m[(size_t) g * rows + row];
    dvec[((size_t) g * rows + row) * rank + k] = v[0] * ra + v[1] * rm;
}

// out = (1 - tanh(F d)) * a + tanh(G d) * m. One block per (row, gate, ARG_COLS channels): each channel's
// products are split over ARG_SPLIT threads, by ranges of the rank
__global__ __launch_bounds__(ARG_THREADS)
void attn_res_gate_blend_kernel
(
    const float* __restrict__ a,            // (n_a, rows, dim)
    const float* __restrict__ m,            // (gates, rows, dim)
    const float* __restrict__ dvec,         // (gates, rows, rank)
    const float* __restrict__ forget,       // (gates, rank, dim)
    const float* __restrict__ gain,         // (gates, rank, dim)
    float* __restrict__ out,                // (gates, rows, dim)
    const int rows,
    const int dim,
    const int rank,
    const int n_a
)
{
    __shared__ float part[2][ARG_SPLIT][ARG_COLS];
    extern __shared__ float dv[];           // [rank]
    const int t = threadIdx.x;
    const int col = t % ARG_COLS, range = t / ARG_COLS;
    const int row = blockIdx.x;
    const int g = blockIdx.y;
    const int d = blockIdx.z * ARG_COLS + col;

    const float* dr = dvec + ((size_t) g * rows + row) * rank;
    for (int j = t; j < rank; j += ARG_THREADS) dv[j] = dr[j];
    __syncthreads();

    const int per = CEIL_DIVIDE(rank, ARG_SPLIT);
    const int j0 = range * per;
    const int j1 = j0 + per < rank ? j0 + per : rank;
    float f = 0.0f, gn = 0.0f;
    if (d < dim)
    {
        const float* fg = forget + (size_t) g * rank * dim + d;
        const float* gg = gain + (size_t) g * rank * dim + d;
        #pragma unroll 4
        for (int j = j0; j < j1; ++j)
        {
            f = fmaf(fg[(size_t) j * dim], dv[j], f);
            gn = fmaf(gg[(size_t) j * dim], dv[j], gn);
        }
    }
    part[0][range][col] = f;
    part[1][range][col] = gn;
    __syncthreads();
    if (range != 0 || d >= dim) return;
    #pragma unroll
    for (int i = 1; i < ARG_SPLIT; ++i)
    {
        f += part[0][i][col];
        gn += part[1][i][col];
    }
    const size_t ia = ((size_t) (g < n_a ? g : n_a - 1) * rows + row) * dim + d;
    const size_t im = ((size_t) g * rows + row) * dim + d;
    out[im] = (1.0f - tanhf(f)) * a[ia] + tanhf(gn) * m[im];
}

// Weighted RMS norm of the blended rows, fp16 out. One block per (row, gate)
__global__ __launch_bounds__(AR_THREADS)
void attn_res_gate_norm_kernel
(
    const float* __restrict__ x,            // (gates, rows, dim)
    const float* __restrict__ nw,           // (n_w, dim)
    half* __restrict__ out,                 // (gates, rows, dim)
    const int rows,
    const int dim,
    const int n_w,
    const float norm_eps
)
{
    __shared__ float sh[AR_THREADS / 32];
    const int t = threadIdx.x;
    const int row = blockIdx.x;
    const int g = blockIdx.y;
    const float* xr = x + ((size_t) g * rows + row) * dim;
    float ssn = 0.0f;
    for (int d = t; d < dim; d += AR_THREADS)
        ssn = fmaf(xr[d], xr[d], ssn);
    const float fn = rsqrtf(ar_block_sum(ssn, sh) / (float) dim + norm_eps);
    const float* w = nw + (size_t) (g < n_w ? g : n_w - 1) * dim;
    half* o = out + ((size_t) g * rows + row) * dim;
    for (int d = t; d < dim; d += AR_THREADS)
        o[d] = __float2half_rn(xr[d] * fn * w[d]);
}

// Last step of the gates for many rows, where the low-rank products run as matrix products ahead of it:
// out = (1 - tanh(f)) * a + tanh(g) * m of one gate, then the optional norm. One block per row; a thread keeps
// its channels of the blended row between the sum of squares and the write
#define ARG_WIDE_ROWS 256       // rows above which attn_res_gate takes this form
#define ARG_FIN_PER 4           // channels per thread: dim <= ARG_FIN_PER * AR_THREADS

template <bool NORM>
__global__ __launch_bounds__(AR_THREADS)
void attn_res_gate_finish_kernel
(
    const float* __restrict__ a,            // (rows, dim), the gate's a
    const float* __restrict__ m,            // (rows, dim), the gate's m
    const float* __restrict__ f,            // (rows, dim), F d
    const float* __restrict__ g,            // (rows, dim), G d
    const float* __restrict__ nw,           // (dim), NORM
    void* __restrict__ out,                 // (rows, dim) fp16 with NORM, else fp32
    const int dim,
    const float norm_eps
)
{
    __shared__ float sh[AR_THREADS / 32];
    const int t = threadIdx.x;
    const size_t base = (size_t) blockIdx.x * dim;
    float v[ARG_FIN_PER];
    float ssn = 0.0f;
    #pragma unroll
    for (int i = 0; i < ARG_FIN_PER; ++i)
    {
        const int d = t + i * AR_THREADS;
        v[i] = 0.0f;
        if (d < dim)
        {
            v[i] = (1.0f - tanhf(f[base + d])) * a[base + d] + tanhf(g[base + d]) * m[base + d];
            ssn = fmaf(v[i], v[i], ssn);
        }
    }
    if constexpr (NORM)
    {
        const float fn = rsqrtf(ar_block_sum(ssn, sh) / (float) dim + norm_eps);
        half* o = (half*) out + base;
        #pragma unroll
        for (int i = 0; i < ARG_FIN_PER; ++i)
        {
            const int d = t + i * AR_THREADS;
            if (d < dim) o[d] = __float2half_rn(v[i] * fn * nw[d]);
        }
    }
    else
    {
        float* o = (float*) out + base;
        #pragma unroll
        for (int i = 0; i < ARG_FIN_PER; ++i)
        {
            const int d = t + i * AR_THREADS;
            if (d < dim) o[d] = v[i];
        }
    }
}

void attn_res_gate
(
    const at::Tensor& a,
    const at::Tensor& m,
    const at::Tensor& down,
    const at::Tensor& forget,
    const at::Tensor& gain,
    const c10::optional<at::Tensor>& norm_w,
    at::Tensor& out,
    float gate_eps,
    float norm_eps,
    const c10::optional<at::Tensor>& dvec_in,
    const c10::optional<at::Tensor>& blend_in,
    const c10::optional<at::Tensor>& rms_a,
    const c10::optional<at::Tensor>& rms_m
)
{
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(a, kFloat);
    TORCH_CHECK_DTYPE(m, kFloat);
    TORCH_CHECK_DTYPE(down, kFloat);
    TORCH_CHECK_DTYPE(forget, kFloat);
    TORCH_CHECK_DTYPE(gain, kFloat);
    TORCH_CHECK(a.dim() == 3 && m.dim() == 3 && down.dim() == 3 && forget.dim() == 3 && gain.dim() == 3,
                "attn_res_gate: a, m (n, rows, dim), down (gates, rank, 2 dim), forget, gain (gates, rank, dim)");
    TORCH_CHECK(a.is_contiguous() && m.is_contiguous() && down.is_contiguous() && forget.is_contiguous() &&
                gain.is_contiguous() && out.is_contiguous(), "attn_res_gate: tensors must be contiguous");
    const int gates = (int) m.size(0);
    const int rows = (int) m.size(1);
    const int dim = (int) m.size(2);
    const int rank = (int) down.size(1);
    const int n_a = (int) a.size(0);
    TORCH_CHECK((n_a == 1 || n_a == gates) && a.size(1) == rows && a.size(2) == dim, "attn_res_gate: a must be (1 or gates, rows, dim)");
    TORCH_CHECK(down.size(0) == gates && down.size(2) == 2 * dim && forget.sizes() == gain.sizes() &&
                forget.size(0) == gates && forget.size(1) == rank && forget.size(2) == dim, "attn_res_gate: weight shapes");
    TORCH_CHECK(rank >= 1 && rank <= 65535, "attn_res_gate: rank");
    TORCH_CHECK(out.numel() == (int64_t) gates * rows * dim, "attn_res_gate: out must be (gates, rows, dim)");
    int n_w = 0;
    if (norm_w.has_value())
    {
        const at::Tensor& w = norm_w.value();
        TORCH_CHECK_DTYPE(w, kFloat);
        TORCH_CHECK_DTYPE(out, kHalf);
        n_w = (int) w.size(0);
        TORCH_CHECK(w.dim() == 2 && w.size(1) == dim && w.is_contiguous() && (n_w == 1 || n_w == gates),
                    "attn_res_gate: norm_w must be (1 or gates, dim)");
    }
    else
        TORCH_CHECK_DTYPE(out, kFloat);
    if (!rows || !gates) return;

    // Many rows: the low-rank products as matrix products, one gate at a time through two (rows, dim) buffers
    if (rows > ARG_WIDE_ROWS && dim <= ARG_FIN_PER * AR_THREADS)
    {
        at::Tensor a3 = a, m3 = m;
        at::Tensor ra = rms_a.has_value() ? rms_a.value().view({n_a, rows}) : a3.square().mean(std::vector<int64_t>{-1}, false).add(gate_eps).rsqrt();
        at::Tensor rm = rms_m.has_value() ? rms_m.value().view({gates, rows}) : m3.square().mean(std::vector<int64_t>{-1}, false).add(gate_eps).rsqrt();
        at::Tensor fbuf = at::empty({rows, dim}, a.options());
        at::Tensor gbuf = at::empty({rows, dim}, a.options());
        for (int g = 0; g < gates; ++g)
        {
            const int ga = g < n_a ? g : n_a - 1;
            at::Tensor ag = a3.select(0, ga), mg = m3.select(0, g), dg = down.select(0, g);
            at::Tensor d = at::mm(ag, dg.narrow(1, 0, dim).t()).mul(ra.select(0, ga).unsqueeze(1));
            d.addcmul_(at::mm(mg, dg.narrow(1, dim, dim).t()), rm.select(0, g).unsqueeze(1));
            at::mm_out(fbuf, d, forget.select(0, g));
            at::mm_out(gbuf, d, gain.select(0, g));
            const float* nw = n_w ? (const float*) norm_w.value().data_ptr() + (size_t) (g < n_w ? g : n_w - 1) * dim : nullptr;
            const size_t og = (size_t) g * rows * dim;
            #define FINISH_ARGS                                                                         \
                (const float*) ag.data_ptr(), (const float*) mg.data_ptr(), (const float*) fbuf.data_ptr(),     \
                (const float*) gbuf.data_ptr(), nw
            if (n_w)
                attn_res_gate_finish_kernel<true><<<(unsigned) rows, AR_THREADS, 0, stream>>>
                    (FINISH_ARGS, (void*) ((half*) out.data_ptr() + og), dim, norm_eps);
            else
                attn_res_gate_finish_kernel<false><<<(unsigned) rows, AR_THREADS, 0, stream>>>
                    (FINISH_ARGS, (void*) ((float*) out.data_ptr() + og), dim, norm_eps);
            #undef FINISH_ARGS
        }
        cuda_check(cudaPeekAtLastError());
        return;
    }

    // Scratch for the low-rank vectors and, ahead of the norm, the blended rows
    at::Tensor dvec = dvec_in.has_value() ? dvec_in.value() : at::empty({gates, rows, rank}, a.options());
    at::Tensor blend = !n_w ? out : blend_in.has_value() ? blend_in.value() : at::empty({gates, rows, dim}, a.options());
    TORCH_CHECK(dvec.dtype() == at::kFloat && dvec.is_contiguous() && dvec.numel() >= (int64_t) gates * rows * rank &&
                blend.is_contiguous() && blend.numel() >= (int64_t) gates * rows * dim && (!n_w || blend.dtype() == at::kFloat),
                "attn_res_gate: scratch must be contiguous fp32 (gates, rows, rank) and (gates, rows, dim)");

    TORCH_CHECK(rms_a.has_value() == rms_m.has_value(), "attn_res_gate: rms factors for both a and m or neither");
    if (rms_a.has_value())
    {
        TORCH_CHECK_DTYPE(rms_a.value(), kFloat);
        TORCH_CHECK_DTYPE(rms_m.value(), kFloat);
        TORCH_CHECK(rms_a.value().is_contiguous() && rms_a.value().numel() == (int64_t) n_a * rows &&
                    rms_m.value().is_contiguous() && rms_m.value().numel() == (int64_t) gates * rows,
                    "attn_res_gate: rms factors must be (n, rows)");
    }

    attn_res_gate_down_kernel<<<dim3(rows, gates, rank), ARG_THREADS, 0, stream>>>
    (
        (const float*) a.data_ptr(), (const float*) m.data_ptr(), (const float*) down.data_ptr(),
        (const float*) OPTPTR(rms_a), (const float*) OPTPTR(rms_m),
        (float*) dvec.data_ptr(), rows, dim, rank, n_a, gate_eps
    );
    attn_res_gate_blend_kernel<<<dim3(rows, gates, CEIL_DIVIDE(dim, ARG_COLS)), ARG_THREADS, sizeof(float) * rank, stream>>>
    (
        (const float*) a.data_ptr(), (const float*) m.data_ptr(), (const float*) dvec.data_ptr(),
        (const float*) forget.data_ptr(), (const float*) gain.data_ptr(), (float*) blend.data_ptr(),
        rows, dim, rank, n_a
    );
    if (n_w)
        attn_res_gate_norm_kernel<<<dim3(rows, gates), AR_THREADS, 0, stream>>>
        (
            (const float*) blend.data_ptr(), (const float*) OPTPTR(norm_w), (half*) out.data_ptr(),
            rows, dim, n_w, norm_eps
        );
    cuda_check(cudaPeekAtLastError());
}

// stack[row, 0] += y, or the running state moved to push_slot and restarted from y
__global__ __launch_bounds__(ARG_THREADS)
void attn_res_apply_kernel
(
    const float* __restrict__ y,            // (rows, dim)
    float* __restrict__ stack,              // (rows, slots, dim)
    const int slots,
    const int dim,
    const int push_slot
)
{
    const int d = blockIdx.x * ARG_THREADS + threadIdx.x;
    if (d >= dim) return;
    const int row = blockIdx.y;
    float* sr = stack + (size_t) row * slots * dim;
    const float v = y[(size_t) row * dim + d];
    if (push_slot >= 0)
    {
        sr[(size_t) push_slot * dim + d] = sr[d];
        sr[d] = v;
    }
    else
        sr[d] += v;
}

void attn_res_apply
(
    const at::Tensor& y,
    at::Tensor& stack,
    int push_slot
)
{
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(y, kFloat);
    TORCH_CHECK_DTYPE(stack, kFloat);
    TORCH_CHECK(y.dim() >= 1 && stack.dim() >= 2 && y.is_contiguous() && stack.is_contiguous(),
                "attn_res_apply: y (rows.., dim) and stack (rows.., slots, dim) must be contiguous");
    const int dim = (int) y.size(-1);
    const int slots = (int) stack.size(-2);
    const int64_t rows = dim ? y.numel() / dim : 0;
    TORCH_CHECK(stack.size(-1) == dim && stack.numel() == rows * slots * dim, "attn_res_apply: stack must be (rows.., slots, dim)");
    TORCH_CHECK(push_slot < slots && push_slot != 0, "attn_res_apply: push slot out of range");
    if (!rows) return;

    attn_res_apply_kernel<<<dim3(CEIL_DIVIDE(dim, ARG_THREADS), (unsigned) rows), ARG_THREADS, 0, stream>>>
    (
        (const float*) y.data_ptr(), (float*) stack.data_ptr(), slots, dim, push_slot
    );
    cuda_check(cudaPeekAtLastError());
}

__device__ __forceinline__ float hc_get(const half v) { return __half2float(v); }
__device__ __forceinline__ float hc_get(const float v) { return v; }

// One block per (row, head) vector
template <typename TX, bool BANK>
__global__ __launch_bounds__(HC_THREADS)
void head_clip_kernel
(
    const TX* __restrict__ x,               // (rows, heads, dim)
    const float* __restrict__ scale,        // (heads, dim) or null
    const int64_t* __restrict__ positions,  // (rows) or null
    const float* __restrict__ bank,         // BANK: (dim, extent)
    half* __restrict__ out,                 // (rows, heads, dim), or (rows, heads, extent) with BANK
    const int heads,
    const int dim,
    const int extent,
    const float threshold,
    const float log_alpha,
    const float log_floor
)
{
    __shared__ float sh[HC_THREADS / 32];
    __shared__ float st[BANK ? HC_MAX_DIM : 1];
    const int t = threadIdx.x;
    const int vec = blockIdx.x;
    const int row = vec / heads, head = vec % heads;
    const TX* xv = x + (size_t) vec * dim;
    const float* sv = scale ? scale + (size_t) head * dim : nullptr;

    float ss = 0.0f;
    for (int d = t; d < dim; d += HC_THREADS)
    {
        float v = hc_get(xv[d]) * (sv ? sv[d] : 1.0f);
        ss = fmaf(v, v, ss);
    }
    const float norm = sqrtf(ar_block_sum(ss, sh));
    float f = fminf(threshold / (norm + 1e-6f), 1.0f);
    if (positions)
        f *= 1.0f + log_alpha * logf(fmaxf((float) (positions[row] + 1) / log_floor, 1.0f));

    if constexpr (BANK)
    {
        for (int d = t; d < dim; d += HC_THREADS)
            st[d] = hc_get(xv[d]) * (sv ? sv[d] : 1.0f) * f;
        __syncthreads();
        half* o = out + (size_t) vec * extent;
        for (int e = t; e < extent; e += HC_THREADS)
        {
            float acc = 0.0f;
            for (int d = 0; d < dim; ++d) acc = fmaf(st[d], bank[(size_t) d * extent + e], acc);
            o[e] = __float2half_rn(acc);
        }
    }
    else
    {
        half* o = out + (size_t) vec * dim;
        for (int d = t; d < dim; d += HC_THREADS)
            o[d] = __float2half_rn(hc_get(xv[d]) * (sv ? sv[d] : 1.0f) * f);
    }
}

void head_clip_gr
(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& bank,
    at::Tensor& out,
    float threshold,
    float log_alpha,
    float log_floor,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_FLOAT_HALF(x);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK_DTYPE_OPT(scale, kFloat);
    TORCH_CHECK_DTYPE_OPT(positions, kLong);
    TORCH_CHECK_DTYPE_OPT(bank, kFloat);
    TORCH_CHECK(x.dim() >= 2 && x.is_contiguous() && out.is_contiguous(), "head_clip: x and out must be contiguous");
    const int dim = (int) x.size(-1);
    const int heads = (int) x.size(-2);
    const int64_t vecs = dim ? x.numel() / dim : 0;
    const int64_t rows = heads ? vecs / heads : 0;
    TORCH_CHECK(!scale.has_value() || (scale.value().is_contiguous() && scale.value().numel() == (int64_t) heads * dim),
                "head_clip: scale must be (heads, dim)");
    TORCH_CHECK(!positions.has_value() || (positions.value().is_contiguous() && positions.value().numel() == rows && log_floor > 0.0f),
                "head_clip: positions must be (rows), with a positive log_floor");
    int extent = dim;
    if (bank.has_value())
    {
        const at::Tensor& b = bank.value();
        TORCH_CHECK(b.dim() == 2 && b.size(0) == dim && b.is_contiguous() && dim <= HC_MAX_DIM, "head_clip: bank must be (dim <= 128, extent)");
        extent = (int) b.size(1);
    }
    TORCH_CHECK(out.numel() == vecs * extent, "head_clip: out size");
    if (!vecs) return;

    #define CLIP_ARGS(TX) (const TX*) x.data_ptr(), (const float*) OPTPTR(scale), (const int64_t*) OPTPTR(positions), \
                          (const float*) OPTPTR(bank), (half*) out.data_ptr(), heads, dim, extent, threshold, \
                          log_alpha, log_floor
    // positions is kernel param 2, patched when running in a graph
    #define CLIP_LAUNCH(TX, BANK)                                                                   \
    {                                                                                               \
        head_clip_kernel<TX, BANK><<<(unsigned) vecs, HC_THREADS, 0, stream>>>(CLIP_ARGS(TX));      \
        if (graph)                                                                                  \
        {                                                                                           \
            graph->record_param((void*) &head_clip_kernel<TX, BANK>, GP_head_clip_positions, 2);    \
            graph->record_param((void*) &head_clip_kernel<TX, BANK>, GP_end, 0);                    \
        }                                                                                           \
    }
    const bool fp16 = x.dtype() == at::kHalf;
    if (bank.has_value())
    {
        if (fp16) CLIP_LAUNCH(half, true)
        else      CLIP_LAUNCH(float, true)
    }
    else
    {
        if (fp16) CLIP_LAUNCH(half, false)
        else      CLIP_LAUNCH(float, false)
    }
    #undef CLIP_LAUNCH
    #undef CLIP_ARGS
    cuda_check(cudaPeekAtLastError());
}

void head_clip
(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& bank,
    at::Tensor& out,
    float threshold,
    float log_alpha,
    float log_floor
)
{
    head_clip_gr(x, scale, positions, bank, out, threshold, log_alpha, log_floor, nullptr);
}

// One block per (row, RP_N_PER_BLOCK output features), RP_PER threads per feature: every load is coalesced over
// the lanes of a warp, and a feature's walk over the row is short
#define RP_THREADS 256
#define RP_PER 128
#define RP_N_PER_BLOCK (RP_THREADS / RP_PER)

template <typename TX>
__global__ __launch_bounds__(RP_THREADS)
void row_proj_kernel
(
    const TX* __restrict__ x,               // (rows, dim)
    const float* __restrict__ w,            // (n, dim)
    const float* __restrict__ bias,         // (n) or null
    float* __restrict__ out,                // (rows, n)
    const int dim,
    const int n
)
{
    __shared__ float sh[RP_N_PER_BLOCK][RP_PER / 32];
    const int f = threadIdx.x / RP_PER, tf = threadIdx.x % RP_PER;
    const int warp = tf / 32, lane = tf % 32, warps = RP_PER / 32;
    const int row = blockIdx.x;
    const int j = blockIdx.y * RP_N_PER_BLOCK + f;
    float acc = 0.0f;
    if (j < n)
    {
        const TX* xr = x + (size_t) row * dim;
        const float* wj = w + (size_t) j * dim;
        #pragma unroll 4
        for (int i = tf; i < dim; i += RP_PER)
            acc = fmaf(wj[i], hc_get(xr[i]), acc);
    }
    AR_WARP_PUT(acc, sh[f])
    __syncthreads();
    if (warp != 0 || j >= n) return;
    acc = lane < warps ? sh[f][lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) acc += __shfl_xor_sync(0xffffffff, acc, offset);
    if (lane == 0) out[(size_t) row * n + j] = acc + (bias ? bias[j] : 0.0f);
}

void row_proj_gr
(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& out,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_FLOAT_HALF(x);
    TORCH_CHECK_DTYPE(w, kFloat);
    TORCH_CHECK_DTYPE_OPT(bias, kFloat);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(x.dim() >= 1 && w.dim() == 2 && x.is_contiguous() && w.is_contiguous() && out.is_contiguous(),
                "row_proj: x (rows.., dim), w (n, dim) and out (rows.., n) must be contiguous");
    const int dim = (int) x.size(-1);
    const int n = (int) w.size(0);
    const int64_t rows = dim ? x.numel() / dim : 0;
    TORCH_CHECK(w.size(1) == dim && out.numel() == rows * n, "row_proj: shape mismatch");
    TORCH_CHECK(!bias.has_value() || (bias.value().is_contiguous() && bias.value().numel() == n), "row_proj: bias must be (n)");
    if (!rows || !n) return;

    // x is kernel param 0, patched when running in a graph
    #define RP_LAUNCH(TX)                                                                           \
    {                                                                                               \
        row_proj_kernel<TX><<<dim3((unsigned) rows, CEIL_DIVIDE(n, RP_N_PER_BLOCK)), RP_THREADS, 0, stream>>>     \
        (                                                                                           \
            (const TX*) x.data_ptr(), (const float*) w.data_ptr(), (const float*) OPTPTR(bias),     \
            (float*) out.data_ptr(), dim, n                                                         \
        );                                                                                          \
        if (graph)                                                                                  \
        {                                                                                           \
            graph->record_param((void*) &row_proj_kernel<TX>, GP_row_proj_x, 0);                    \
            graph->record_param((void*) &row_proj_kernel<TX>, GP_end, 0);                           \
        }                                                                                           \
    }
    if (x.dtype() == at::kHalf) RP_LAUNCH(half)
    else                        RP_LAUNCH(float)
    #undef RP_LAUNCH
    cuda_check(cudaPeekAtLastError());
}

void row_proj(const at::Tensor& x, const at::Tensor& w, const c10::optional<at::Tensor>& bias, at::Tensor& out)
{
    row_proj_gr(x, w, bias, out, nullptr);
}
