// Pure-C++ host launcher for Gumbel noise kernels (f16, f32, log).
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/gen_misc.cuh.

#include "gumbel.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include "../util.h"
#include "../rtc_kernel.h"

namespace {

constexpr int GN_THREADS = 1024;

}  // namespace

void gumbel_noise_f16
(
    const at::Tensor& logits_in,
    at::Tensor& logits,
    uint32_t random
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(logits_in, kHalf);
    TORCH_CHECK_DTYPE(logits, kHalf);
    TORCH_CHECK_SHAPES_FULL(logits_in, logits);

    int size = (int) logits.numel();
    if (!size) return;

    auto k = rtc_get_or_compile(
        logits.get_device(),
        "gen_gumbel_f16",
        {"rtc_kernels/gen_misc.cuh"},
        "gumbel_noise_f16_rtc",
        {{"KERNEL_KIND", "6"}},
        {},
        GN_THREADS, 1, 1,
        0
    );

    const void* in_p = logits_in.data_ptr();
    void* out_p = logits.data_ptr();
    void* args[] = { &in_p, &out_p, &size, &random };
    k->launch(CEIL_DIVIDE(CEIL_DIVIDE(size, 2), GN_THREADS), 1, 1, args, stream);
}

void gumbel_noise_f32
(
    const at::Tensor& logits_in,
    at::Tensor& logits,
    uint32_t random
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(logits_in, kFloat);
    TORCH_CHECK_DTYPE(logits, kFloat);
    TORCH_CHECK_SHAPES_FULL(logits_in, logits);

    int size = (int) logits.numel();
    if (!size) return;

    auto k = rtc_get_or_compile(
        logits.get_device(),
        "gen_gumbel_f32",
        {"rtc_kernels/gen_misc.cuh"},
        "gumbel_noise_f32_rtc",
        {{"KERNEL_KIND", "7"}},
        {},
        GN_THREADS, 1, 1,
        0
    );

    const float* in_p = (const float*) logits_in.data_ptr();
    float* out_p = (float*) logits.data_ptr();
    void* args[] = { &in_p, &out_p, &size, &random };
    k->launch(CEIL_DIVIDE(size, GN_THREADS), 1, 1, args, stream);
}

void gumbel_noise_log
(
    const at::Tensor& probs,
    at::Tensor& logits,
    uint32_t random
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(probs, kFloat);
    TORCH_CHECK_DTYPE(logits, kFloat);
    TORCH_CHECK_SHAPES_FULL(probs, logits);

    int size = (int) probs.numel();
    if (!size) return;

    auto k = rtc_get_or_compile(
        logits.get_device(),
        "gen_gumbel_log",
        {"rtc_kernels/gen_misc.cuh"},
        "gumbel_noise_log_rtc",
        {{"KERNEL_KIND", "8"}},
        {},
        GN_THREADS, 1, 1,
        0
    );

    const float* in_p = (const float*) probs.data_ptr();
    float* out_p = (float*) logits.data_ptr();
    void* args[] = { &in_p, &out_p, &size, &random };
    k->launch(CEIL_DIVIDE(size, GN_THREADS), 1, 1, args, stream);
}
