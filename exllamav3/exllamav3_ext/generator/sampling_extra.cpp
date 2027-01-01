// Pure-C++ host launcher for adaptive-P Gumbel noise sampling.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/gen_misc.cuh.

#include "sampling_extra.cuh"
#include "../gpu_guard.h"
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
    const Exl3DeviceGuard device_guard(logits.device());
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

void top_n_sigma
(
    const at::Tensor& logits_in,
    at::Tensor& logits_out,
    float n_sigma
)
{
    const Exl3DeviceGuard device_guard(logits_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(logits_in, 2);
    TORCH_CHECK_DIM(logits_out, 2);
    TORCH_CHECK(logits_in.is_contiguous() && logits_out.is_contiguous(),
                "top_n_sigma: tensors must be contiguous");
    TORCH_CHECK_SHAPES_FULL(logits_in, logits_out);
    TORCH_CHECK_DTYPE(logits_out, kFloat);
    bool is_half = logits_in.dtype() == at::kHalf;
    bool is_float = logits_in.dtype() == at::kFloat;
    TORCH_CHECK(is_half || is_float, "top_n_sigma: logits_in must be half or float");

    int bsz = (int) logits_in.size(0);
    int dim = (int) logits_in.size(1);
    if (!bsz || !dim) return;

    const char* key = is_half ? "gen_top_n_sigma_f16" : "gen_top_n_sigma_f32";
    auto k = rtc_get_or_compile(
        logits_in.get_device(),
        key,
        {"rtc_kernels/gen_misc.cuh"},
        "top_n_sigma_rtc",
        {{"KERNEL_KIND", "12"}, {"K_FP16", is_half ? "1" : "0"}},
        {},
        SE_THREADS, 1, 1,
        0
    );

    const void* in_p = logits_in.data_ptr();
    float* out_p = (float*) logits_out.data_ptr();
    void* args[] = { &in_p, &out_p, &dim, &n_sigma };
    k->launch(bsz, 1, 1, args, stream);
}
