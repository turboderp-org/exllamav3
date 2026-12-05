#include <cuda_fp16.h>
#include "markov_head.cuh"
#include "sparse_head.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"

#define MH_THREADS 256
#define MH_Z_PER 64                             // threads per feature of z
#define MH_Z_N (MH_THREADS / MH_Z_PER)          // features of z per block
#define MH_Y_N (MH_THREADS / 32)                // features of y per block, a warp each

// z = terms + W_step [state, w1[prev]]. One block per (row, MH_Z_N features)
__global__ __launch_bounds__(MH_THREADS)
void markov_head_z_kernel
(
    const float* __restrict__ state,        // (rows, rank)
    const int64_t* __restrict__ prev_ids,   // (rows)
    const float* __restrict__ terms,        // (rows, 3 * rank)
    const half* __restrict__ w1,            // (vocab, rank)
    const float* __restrict__ w_step,       // (3 * rank, 2 * rank)
    float* __restrict__ z,                  // (rows, 3 * rank)
    const int rank
)
{
    __shared__ float sh[MH_Z_N][MH_Z_PER / 32];
    const int f = threadIdx.x / MH_Z_PER, tf = threadIdx.x % MH_Z_PER;
    const int warp = tf / 32, lane = tf % 32, warps = MH_Z_PER / 32;
    const int row = blockIdx.x;
    const int j = blockIdx.y * MH_Z_N + f;
    const int n = 3 * rank;
    float acc = 0.0f;
    if (j < n)
    {
        const float* sr = state + (size_t) row * rank;
        const half* er = w1 + (size_t) prev_ids[row] * rank;
        const float* wj = w_step + (size_t) j * 2 * rank;
        #pragma unroll 4
        for (int i = tf; i < rank; i += MH_Z_PER)
        {
            acc = fmaf(wj[i], sr[i], acc);
            acc = fmaf(wj[rank + i], __half2float(er[i]), acc);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) acc += __shfl_xor_sync(0xffffffff, acc, offset);
    if (lane == 0) sh[f][warp] = acc;
    __syncthreads();
    if (warp != 0 || j >= n) return;
    acc = lane < warps ? sh[f][lane] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) acc += __shfl_xor_sync(0xffffffff, acc, offset);
    if (lane == 0) z[(size_t) row * n + j] = acc + terms[(size_t) row * n + j];
}

// y = hidden + W_out tanh(out) + b_out, one block per (row, MH_Y_N features); the row's first block also
// settles the state, which nothing else in this launch reads
__global__ __launch_bounds__(MH_THREADS)
void markov_head_y_kernel
(
    float* __restrict__ state,              // (rows, rank)
    const float* __restrict__ z,            // (rows, 3 * rank): gate, cand, out
    const float* __restrict__ hidden,       // (rows, dim)
    const float* __restrict__ w_out,        // (dim, rank)
    const float* __restrict__ b_out,        // (dim)
    half* __restrict__ y,                   // (rows, y_stride), y_stride >= dim
    const int rank,
    const int dim,
    const int y_stride
)
{
    extern __shared__ float th[];           // [rank]: tanh(out)
    const int t = threadIdx.x;
    const int warp = t / 32, lane = t % 32;
    const int row = blockIdx.x;
    const float* zr = z + (size_t) row * 3 * rank;

    for (int i = t; i < rank; i += MH_THREADS) th[i] = tanhf(zr[2 * rank + i]);
    if (blockIdx.y == 0)
    {
        float* sr = state + (size_t) row * rank;
        for (int i = t; i < rank; i += MH_THREADS)
        {
            const float g = 1.0f / (1.0f + __expf(-zr[i]));
            sr[i] = g * sr[i] + (1.0f - g) * tanhf(zr[rank + i]);
        }
    }
    __syncthreads();

    const int j = blockIdx.y * MH_Y_N + warp;
    if (j >= dim) return;
    const float* wj = w_out + (size_t) j * rank;
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = lane; i < rank; i += 32)
        acc = fmaf(wj[i], th[i], acc);
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) acc += __shfl_xor_sync(0xffffffff, acc, offset);
    if (lane == 0) y[(size_t) row * y_stride + j] = __float2half_rn(hidden[(size_t) row * dim + j] + acc + b_out[j]);
}

struct MarkovHeadWeights
{
    const half* w1;
    const float* w_step;
    const float* w_out;
    const float* b_out;
    int rank;
    int dim;
};

static MarkovHeadWeights markov_head_weights
(
    const at::Tensor& w1,
    const at::Tensor& w_step,
    const at::Tensor& w_out,
    const at::Tensor& b_out
)
{
    TORCH_CHECK_DTYPE(w1, kHalf);
    TORCH_CHECK_DTYPE(w_step, kFloat);
    TORCH_CHECK_DTYPE(w_out, kFloat);
    TORCH_CHECK_DTYPE(b_out, kFloat);
    TORCH_CHECK(w1.is_contiguous() && w_step.is_contiguous() && w_out.is_contiguous() && b_out.is_contiguous(),
                "markov_head: weights must be contiguous");
    TORCH_CHECK(w1.dim() == 2 && w_step.dim() == 2 && w_out.dim() == 2, "markov_head: weight shapes");
    MarkovHeadWeights w;
    w.rank = (int) w1.size(1);
    w.dim = (int) w_out.size(0);
    TORCH_CHECK(w.rank >= 1 && w_step.size(0) == 3 * w.rank && w_step.size(1) == 2 * w.rank &&
                w_out.size(1) == w.rank && b_out.numel() == w.dim, "markov_head: weight shapes");
    w.w1 = (const half*) w1.data_ptr();
    w.w_step = (const float*) w_step.data_ptr();
    w.w_out = (const float*) w_out.data_ptr();
    w.b_out = (const float*) b_out.data_ptr();
    return w;
}

static void markov_head_launch
(
    const MarkovHeadWeights& w,
    float* state,
    const int64_t* prev_ids,
    const float* terms,
    const float* hidden,
    float* z,
    half* y,
    int y_stride,
    int64_t rows,
    cudaStream_t stream
)
{
    markov_head_z_kernel<<<dim3((unsigned) rows, CEIL_DIVIDE(3 * w.rank, MH_Z_N)), MH_THREADS, 0, stream>>>
    (
        state, prev_ids, terms, w.w1, w.w_step, z, w.rank
    );
    markov_head_y_kernel<<<dim3((unsigned) rows, CEIL_DIVIDE(w.dim, MH_Y_N)), MH_THREADS, sizeof(float) * w.rank, stream>>>
    (
        state, z, hidden, w.w_out, w.b_out, y, w.rank, w.dim, y_stride
    );
}

void markov_head_step
(
    at::Tensor& state,
    const at::Tensor& prev_ids,
    const at::Tensor& terms,
    const at::Tensor& hidden,
    const at::Tensor& w1,
    const at::Tensor& w_step,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    at::Tensor& z,
    at::Tensor& y
)
{
    const at::cuda::OptionalCUDAGuard device_guard(state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const MarkovHeadWeights w = markov_head_weights(w1, w_step, w_out, b_out);
    TORCH_CHECK_DTYPE(state, kFloat);
    TORCH_CHECK_DTYPE(prev_ids, kLong);
    TORCH_CHECK_DTYPE(terms, kFloat);
    TORCH_CHECK_DTYPE(hidden, kFloat);
    TORCH_CHECK_DTYPE(z, kFloat);
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK(state.is_contiguous() && prev_ids.is_contiguous() && terms.is_contiguous() && hidden.is_contiguous() &&
                z.is_contiguous() && y.is_contiguous(), "markov_head_step: tensors must be contiguous");
    TORCH_CHECK(state.dim() == 2 && state.size(1) == w.rank, "markov_head_step: state must be (rows, rank)");
    const int64_t rows = state.size(0);
    TORCH_CHECK(prev_ids.numel() == rows && terms.numel() == rows * 3 * w.rank && z.numel() == rows * 3 * w.rank &&
                hidden.numel() == rows * w.dim && y.numel() == rows * w.dim, "markov_head_step: row shapes");
    if (!rows) return;

    markov_head_launch
    (
        w, (float*) state.data_ptr(), (const int64_t*) prev_ids.data_ptr(), (const float*) terms.data_ptr(),
        (const float*) hidden.data_ptr(), (float*) z.data_ptr(), (half*) y.data_ptr(), w.dim, rows, stream
    );
    cuda_check(cudaPeekAtLastError());
}

void markov_head_walk
(
    at::Tensor& state,
    at::Tensor& ids,
    const at::Tensor& terms,
    const at::Tensor& hidden,
    const at::Tensor& w1,
    const at::Tensor& w_step,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    at::Tensor& z,
    at::Tensor& y,
    at::Tensor& conf,
    const at::Tensor& sh_w,
    const c10::optional<at::Tensor>& sh_bias,
    int64_t sh_n_active,
    const at::Tensor& sh_cols,
    at::Tensor& sh_scratch,
    float pre_scale,
    float softcap,
    float post_scale,
    const c10::optional<at::Tensor>& sh_w_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const MarkovHeadWeights w = markov_head_weights(w1, w_step, w_out, b_out);
    TORCH_CHECK_DTYPE(state, kFloat);
    TORCH_CHECK_DTYPE(ids, kLong);
    TORCH_CHECK_DTYPE(terms, kFloat);
    TORCH_CHECK_DTYPE(hidden, kFloat);
    TORCH_CHECK_DTYPE(z, kFloat);
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK_DTYPE(conf, kFloat);
    TORCH_CHECK(state.is_contiguous() && ids.is_contiguous() && terms.is_contiguous() && hidden.is_contiguous() &&
                z.is_contiguous() && y.is_contiguous() && conf.is_contiguous(), "markov_head_walk: tensors must be contiguous");
    TORCH_CHECK(state.dim() == 2 && state.size(1) == w.rank, "markov_head_walk: state must be (rows, rank)");
    TORCH_CHECK(terms.dim() == 3 && hidden.dim() == 3 && y.dim() == 3 && ids.dim() == 2 && conf.dim() == 2,
                "markov_head_walk: terms, hidden, y (steps, rows, n), ids (steps + 1, rows), conf (steps, rows)");
    const int64_t rows = state.size(0);
    const int64_t steps = terms.size(0);
    const int64_t k = y.size(2);
    TORCH_CHECK(terms.size(1) == rows && terms.size(2) == 3 * w.rank && hidden.size(0) == steps && hidden.size(1) == rows &&
                hidden.size(2) == w.dim && y.size(0) == steps && y.size(1) == rows && k >= w.dim &&
                ids.size(0) == steps + 1 && ids.size(1) == rows && conf.size(0) == steps && conf.size(1) == rows &&
                z.numel() == rows * 3 * w.rank, "markov_head_walk: shapes");
    if (!rows) return;

    for (int64_t i = 0; i < steps; ++i)
    {
        markov_head_launch
        (
            w, (float*) state.data_ptr(), (const int64_t*) ids.data_ptr() + i * rows,
            (const float*) terms.data_ptr() + i * rows * 3 * w.rank, (const float*) hidden.data_ptr() + i * rows * w.dim,
            (float*) z.data_ptr(), (half*) y.data_ptr() + i * rows * k, (int) k, rows, stream
        );
        sparse_head_argmax
        (
            y.select(0, i), sh_w, sh_bias, sh_n_active, sh_cols, ids.select(0, i + 1), conf.select(0, i), sh_scratch,
            c10::nullopt, c10::nullopt, pre_scale, softcap, post_scale, sh_w_scale
        );
    }
    cuda_check(cudaPeekAtLastError());
}
