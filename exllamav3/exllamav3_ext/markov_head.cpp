// Pure-C++ host launcher for Markov head (Inkling2 recurrent correction head).
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/heads.cuh.

#include "markov_head.cuh"
#include "sparse_head.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include "util.h"
#include "rtc_kernel.h"

namespace {

constexpr int MH_THREADS = 256;
constexpr int MH_Z_PER   = 64;
constexpr int MH_Z_N     = MH_THREADS / MH_Z_PER;
constexpr int MH_Y_N     = MH_THREADS / 32;

struct MarkovHeadWeights
{
    const void* w1;
    const float* w_step;
    const float* w_out;
    const float* b_out;
    int rank;
    int dim;
};

MarkovHeadWeights markov_head_weights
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
    w.w1 = w1.data_ptr();
    w.w_step = (const float*) w_step.data_ptr();
    w.w_out = (const float*) w_out.data_ptr();
    w.b_out = (const float*) b_out.data_ptr();
    return w;
}

void markov_head_launch
(
    int device,
    const MarkovHeadWeights& w,
    float* state,
    const int64_t* prev_ids,
    const float* terms,
    const float* hidden,
    float* z,
    void* y,
    int y_stride,
    int64_t rows,
    cudaStream_t stream
)
{
    auto kz = rtc_get_or_compile(
        device,
        "mh_z",
        {"rtc_kernels/heads.cuh"},
        "markov_head_z_rtc",
        {{"KERNEL_KIND", "0"}},
        {},
        MH_THREADS, 1, 1,
        0
    );

    auto ky = rtc_get_or_compile(
        device,
        "mh_y",
        {"rtc_kernels/heads.cuh"},
        "markov_head_y_rtc",
        {{"KERNEL_KIND", "1"}},
        {},
        MH_THREADS, 1, 1,
        0
    );

    int rank = w.rank;
    int dim = w.dim;
    const void* w1_p = w.w1;
    const float* w_step_p = w.w_step;
    const float* w_out_p = w.w_out;
    const float* b_out_p = w.b_out;

    void* args_z[] = { &state, &prev_ids, &terms, &w1_p, &w_step_p, &z, &rank };
    kz->launch((int) rows, CEIL_DIVIDE(3 * w.rank, MH_Z_N), 1, args_z, stream);

    size_t smem = sizeof(float) * (size_t) w.rank;
    if (smem > 49152) ky->set_max_dynamic_smem(smem);
    void* args_y[] = { &state, &z, &hidden, &w_out_p, &b_out_p, &y, &rank, &dim, &y_stride };
    ky->launch((int) rows, CEIL_DIVIDE(w.dim, MH_Y_N), 1, args_y, stream, (int) smem);
}

}  // namespace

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
        state.get_device(), w, (float*) state.data_ptr(), (const int64_t*) prev_ids.data_ptr(),
        (const float*) terms.data_ptr(), (const float*) hidden.data_ptr(), (float*) z.data_ptr(),
        y.data_ptr(), w.dim, rows, stream
    );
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

    const int device = state.get_device();
    for (int64_t i = 0; i < steps; ++i)
    {
        markov_head_launch
        (
            device, w, (float*) state.data_ptr(), (const int64_t*) ids.data_ptr() + i * rows,
            (const float*) terms.data_ptr() + i * rows * 3 * w.rank, (const float*) hidden.data_ptr() + i * rows * w.dim,
            (float*) z.data_ptr(), (uint16_t*) y.data_ptr() + i * rows * k, (int) k, rows, stream
        );
        sparse_head_argmax
        (
            y.select(0, i), sh_w, sh_bias, sh_n_active, sh_cols, ids.select(0, i + 1), conf.select(0, i), sh_scratch,
            c10::nullopt, c10::nullopt, pre_scale, softcap, post_scale, sh_w_scale
        );
    }
}
