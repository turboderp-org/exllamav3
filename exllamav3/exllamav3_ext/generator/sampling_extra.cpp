// Pure-C++ host launcher for adaptive-P Gumbel noise sampling.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/gen_misc.cuh.

#include "sampling_extra.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include "../util.h"
#include "../rtc_kernel.h"

namespace {

constexpr int SE_THREADS = 1024;

}  // namespace

void adaptivep_gumbel_noise_f32
(
    const at::Tensor& probs_in,
    at::Tensor& logits,
    uint32_t random,
    float adapted_target,
    float inv_width,
    float peak_logit_value,
    float sharpness
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(probs_in, kFloat);
    TORCH_CHECK_DTYPE(logits, kFloat);
    TORCH_CHECK_SHAPES_FULL(probs_in, logits);

    int size = (int) logits.numel();
    if (!size) return;

    auto k = rtc_get_or_compile(
        logits.get_device(),
        "gen_adaptivep_gumbel_f32",
        {"rtc_kernels/gen_misc.cuh"},
        "adaptivep_gumbel_noise_f32_rtc",
        {{"KERNEL_KIND", "11"}},
        {},
        SE_THREADS, 1, 1,
        0
    );

    const float* probs_p = (const float*) probs_in.data_ptr();
    float* logits_p = (float*) logits.data_ptr();
    void* args[] = { &probs_p, &logits_p, &size, &random, &adapted_target, &inv_width, &peak_logit_value, &sharpness };
    k->launch(CEIL_DIVIDE(size, SE_THREADS), 1, 1, args, stream);
}
