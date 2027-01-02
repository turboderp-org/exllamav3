// Pure-C++ host launcher for Gumbel noise kernels (f16, f32, log).
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/gen_misc.cuh.

#include "gumbel.cuh"
#include "../gpu_guard.h"
#include <ATen/Functions.h>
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
    const Exl3DeviceGuard device_guard(logits.device());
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
    const Exl3DeviceGuard device_guard(logits.device());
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
    const Exl3DeviceGuard device_guard(logits.device());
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

at::Tensor curand_tape_uniforms
(
    const at::Tensor& rand_u32,
    const at::Tensor& token_ids
)
{
    const Exl3DeviceGuard device_guard(token_ids.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(rand_u32.is_cuda() && token_ids.is_cuda(), "curand_tape_uniforms: inputs must be CUDA tensors");
    TORCH_CHECK_DTYPE(rand_u32, kLong);
    TORCH_CHECK_DTYPE(token_ids, kLong);
    TORCH_CHECK(rand_u32.dim() == 1 && token_ids.dim() == 2 && rand_u32.size(0) == token_ids.size(0),
                "curand_tape_uniforms: expected rand_u32 (P,) and token_ids (P, K)");

    auto r_cont = rand_u32.contiguous();
    auto t_cont = token_ids.contiguous();
    int P = (int) t_cont.size(0);
    int K = (int) t_cont.size(1);
    auto out = at::empty({P, K}, token_ids.options().dtype(at::kFloat));
    int total = P * K;
    if (total == 0) return out;

    auto k = rtc_get_or_compile(
        token_ids.get_device(),
        "gen_curand_tape_uniforms",
        {"rtc_kernels/gen_misc.cuh"},
        "curand_tape_uniforms_rtc",
        {{"KERNEL_KIND", "14"}},
        {},
        GN_THREADS, 1, 1,
        0
    );

    const int64_t* r_ptr = (const int64_t*) r_cont.data_ptr();
    const int64_t* t_ptr = (const int64_t*) t_cont.data_ptr();
    float* out_ptr = (float*) out.data_ptr();
    void* args[] = { &r_ptr, &t_ptr, &out_ptr, &P, &K };
    k->launch(CEIL_DIVIDE(total, GN_THREADS), 1, 1, args, stream);
    return out;
}
