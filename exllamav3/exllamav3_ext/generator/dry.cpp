// Pure-C++ host launcher for DRY repetition penalty.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/gen_misc.cuh.

#include "dry.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include "../util.h"
#include "../rtc_kernel.h"

namespace {

constexpr int DRY_THREADS         = 1024;
constexpr int DRY_MAX_SCAN_BLOCKS = 32;

}  // namespace

void dry_penalty
(
    const at::Tensor& in_logits,
    const at::Tensor& out_logits,
    const at::Tensor& past_ids,
    const std::optional<at::Tensor>& breakers,
    const at::Tensor& workspace,
    const at::Tensor& counters,
    float multiplier,
    float base,
    int allowed_length,
    int range,
    int max_exponent,
    int match_cap
)
{
    const at::cuda::OptionalCUDAGuard device_guard(in_logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(out_logits, kFloat);
    TORCH_CHECK_DTYPE(past_ids, kLong);
    TORCH_CHECK_DTYPE(workspace, kInt);
    TORCH_CHECK_DTYPE(counters, kInt);
    TORCH_CHECK_SHAPES_FULL(in_logits, out_logits);
    TORCH_CHECK_SHAPES(past_ids, 0, in_logits, 0, 1);
    TORCH_CHECK(in_logits.dim() == 2 && past_ids.dim() == 2, "dry_penalty: expected (bsz, dim) logits and (bsz, len) ids");
    TORCH_CHECK(in_logits.is_contiguous() && out_logits.is_contiguous() && past_ids.is_contiguous(), "dry_penalty: inputs must be contiguous");
    TORCH_CHECK(past_ids.device() == in_logits.device(), "dry_penalty: past_ids must be on the logits device");

    int bsz = (int) in_logits.size(0);
    int dim = (int) in_logits.size(1);
    int past_len = (int) past_ids.size(1);
    TORCH_CHECK(workspace.numel() >= (int64_t) bsz * dim && counters.numel() >= bsz, "dry_penalty: workspace too small");

    const uint8_t* breakers_ptr = nullptr;
    if (breakers.has_value())
    {
        TORCH_CHECK_DTYPE(breakers.value(), kBool);
        TORCH_CHECK(breakers.value().numel() == dim, "dry_penalty: breakers mask must cover the vocabulary");
        breakers_ptr = (const uint8_t*) breakers.value().data_ptr();
    }

    const bool is_fp16 = (in_logits.dtype() == at::kHalf);
    if (!is_fp16) TORCH_CHECK_DTYPE(in_logits, kFloat);
    if (!bsz || !dim) return;

    auto k = rtc_get_or_compile(
        in_logits.get_device(),
        is_fp16 ? "gen_dry_f16" : "gen_dry_f32",
        {"rtc_kernels/gen_misc.cuh"},
        "dry_penalty_rtc",
        {
            {"KERNEL_KIND", "3"},
            {"K_FP16",      is_fp16 ? "1" : "0"},
        },
        {},
        DRY_THREADS, 1, 1,
        0
    );

    int m = range > 0 ? MIN(past_len, range) : past_len;
    int scan_blocks = MIN(DRY_MAX_SCAN_BLOCKS, MAX(1, CEIL_DIVIDE(m, DRY_THREADS)));

    const void* in_p = in_logits.data_ptr();
    float* out_p = (float*) out_logits.data_ptr();
    const int64_t* past_p = (const int64_t*) past_ids.data_ptr();
    int32_t* ws_p = (int32_t*) workspace.data_ptr();
    int32_t* cnt_p = (int32_t*) counters.data_ptr();
    void* args[] = {
        &in_p, &out_p, &past_p, &past_len, &breakers_ptr, &ws_p, &cnt_p,
        &dim, &multiplier, &base, &allowed_length, &range, &max_exponent, &match_cap
    };
    k->launch(scan_blocks, bsz, 1, args, stream);
}
