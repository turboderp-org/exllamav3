// Pure-C++ host launcher for basic argmax and Gumbel sampling.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/gen_misc.cuh.

#include "sampling_basic.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include "../util.h"
#include "../rtc_kernel.h"

namespace {

constexpr int SB_THREADS = 1024;

void sb_common
(
    const at::Tensor& logits,
    at::Tensor& ids,
    int& bsz,
    int& num_logits,
    int& max_logit,
    const char* fn
)
{
    TORCH_CHECK_DIM(logits, 2);
    TORCH_CHECK_DIM(ids, 2);
    TORCH_CHECK_DTYPE(logits, kHalf);
    TORCH_CHECK_DTYPE(ids, kLong);
    TORCH_CHECK_SHAPES(logits, 0, ids, 0, 1);

    bsz = (int) logits.size(0);
    num_logits = (int) logits.size(1);
    if (max_logit > num_logits) max_logit = num_logits;
    TORCH_CHECK(max_logit > 0, fn, ": sampling over an empty vocabulary");
}

}  // namespace

void argmax_sample
(
    const at::Tensor& logits,
    at::Tensor& ids,
    int max_logit
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (!max_logit) max_logit = (int) logits.size(-1);

    int bsz, num_logits;
    sb_common(logits, ids, bsz, num_logits, max_logit, "argmax_sample");
    if (!bsz) return;

    auto k = rtc_get_or_compile(
        logits.get_device(),
        "gen_argmax_sample",
        {"rtc_kernels/gen_misc.cuh"},
        "argmax_sample_rtc",
        {{"KERNEL_KIND", "9"}},
        {},
        SB_THREADS, 1, 1,
        0
    );

    const void* logits_p = logits.data_ptr();
    uint64_t* ids_p = (uint64_t*) ids.data_ptr();
    void* args[] = { &logits_p, &ids_p, &num_logits, &max_logit };
    k->launch(bsz, 1, 1, args, stream);
}

void gumbel_sample
(
    const at::Tensor& logits,
    at::Tensor& ids,
    int max_logit,
    uint32_t random
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (!max_logit) max_logit = (int) logits.size(-1);

    int bsz, num_logits;
    sb_common(logits, ids, bsz, num_logits, max_logit, "gumbel_sample");
    if (!bsz) return;

    auto k = rtc_get_or_compile(
        logits.get_device(),
        "gen_gumbel_sample",
        {"rtc_kernels/gen_misc.cuh"},
        "gumbel_sample_rtc",
        {{"KERNEL_KIND", "10"}},
        {},
        SB_THREADS, 1, 1,
        0
    );

    const void* logits_p = logits.data_ptr();
    uint64_t* ids_p = (uint64_t*) ids.data_ptr();
    void* args[] = { &logits_p, &ids_p, &num_logits, &max_logit, &random };
    k->launch(bsz, 1, 1, args, stream);
}
