// Pure-C++ host launcher for repetition, presence, and frequency penalties.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/gen_misc.cuh.

#include "rep_pen.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include "../util.h"
#include "../rtc_kernel.h"

namespace {

constexpr int RP_VOCAB_SPAN = 4096;
constexpr int RP_THREADS    = 1024;

}  // namespace

void apply_rep_pens
(
    const at::Tensor& in_logits,
    const at::Tensor& out_logits,
    const at::Tensor& past_ids,
    float rep_p,
    int sustain_range,
    int decay_range
)
{
    const at::cuda::OptionalCUDAGuard device_guard(in_logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(out_logits, kFloat);
    TORCH_CHECK_DTYPE(past_ids, kLong);
    TORCH_CHECK(in_logits.size(0) <= 1, "rep. penalties only implemented for bsz 1");
    TORCH_CHECK_SHAPES(past_ids, 0, in_logits, 0, 1);
    TORCH_CHECK_SHAPES_FULL(in_logits, out_logits);

    int past_len = (int) past_ids.size(1);
    int vocab_size = (int) in_logits.size(1);
    if (!in_logits.size(0) || !vocab_size) return;

    const bool is_fp16 = (in_logits.dtype() == at::kHalf);
    auto k = rtc_get_or_compile(
        in_logits.get_device(),
        is_fp16 ? "gen_rep_pen_f16" : "gen_rep_pen_f32",
        {"rtc_kernels/gen_misc.cuh"},
        "apply_rep_pens_rtc",
        {
            {"KERNEL_KIND", "4"},
            {"K_FP16",      is_fp16 ? "1" : "0"},
        },
        {},
        RP_THREADS, 1, 1,
        0
    );

    const void* in_p = in_logits.data_ptr();
    float* out_p = (float*) out_logits.data_ptr();
    const uint64_t* past_p = (const uint64_t*) past_ids.data_ptr();
    void* args[] = { &in_p, &out_p, &past_p, &past_len, &vocab_size, &rep_p, &sustain_range, &decay_range };
    k->launch(CEIL_DIVIDE(vocab_size, RP_VOCAB_SPAN), 1, 1, args, stream);
}

void apply_pres_freq_pens
(
    const at::Tensor& in_logits,
    const at::Tensor& out_logits,
    const at::Tensor& past_ids,
    float pres_p,
    float freq_p,
    int sustain_range,
    int decay_range
)
{
    const at::cuda::OptionalCUDAGuard device_guard(in_logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(out_logits, kFloat);
    TORCH_CHECK_DTYPE(past_ids, kLong);
    TORCH_CHECK(in_logits.size(0) <= 1, "rep. penalties only implemented for bsz 1");
    TORCH_CHECK_SHAPES(past_ids, 0, in_logits, 0, 1);
    TORCH_CHECK_SHAPES_FULL(in_logits, out_logits);

    int past_len = (int) past_ids.size(1);
    int vocab_size = (int) in_logits.size(1);
    if (!in_logits.size(0) || !vocab_size) return;

    const bool is_fp16 = (in_logits.dtype() == at::kHalf);
    auto k = rtc_get_or_compile(
        in_logits.get_device(),
        is_fp16 ? "gen_pres_freq_pen_f16" : "gen_pres_freq_pen_f32",
        {"rtc_kernels/gen_misc.cuh"},
        "apply_pres_freq_pens_rtc",
        {
            {"KERNEL_KIND", "5"},
            {"K_FP16",      is_fp16 ? "1" : "0"},
        },
        {},
        RP_THREADS, 1, 1,
        0
    );

    const void* in_p = in_logits.data_ptr();
    float* out_p = (float*) out_logits.data_ptr();
    const uint64_t* past_p = (const uint64_t*) past_ids.data_ptr();
    void* args[] = { &in_p, &out_p, &past_p, &past_len, &vocab_size, &pres_p, &freq_p, &sustain_range, &decay_range };
    k->launch(CEIL_DIVIDE(vocab_size, RP_VOCAB_SPAN), 1, 1, args, stream);
}
