// Pure-C++ host launcher for tensor value histogram.
// Device kernel is runtime-compiled via NVRTC / hipRTC from rtc_kernels/util_kernels.cuh.

#include "histogram.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <memory>

#include "util.h"
#include "rtc_kernel.h"

void histogram
(
    at::Tensor& input,
    at::Tensor& output,
    float min_value,
    float max_value,
    bool exclusive
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    bool float32;
    if (input.dtype() == at::kFloat)
        float32 = true;
    else if (input.dtype() == at::kHalf)
        float32 = false;
    else
        TORCH_CHECK(false, "incorrect input datatype");

    TORCH_CHECK_DTYPE(output, kLong);

    uint64_t numel = (uint64_t) input.numel();
    uint64_t num_bins = (uint64_t) output.numel();
    TORCH_CHECK(num_bins <= 1024, "Too many bins");
    TORCH_CHECK(num_bins > 0, "histogram: empty output (no bins)");

    int dev = input.get_device();
    auto k = rtc_get_or_compile(
        dev,
        float32 ? "util_hist_f32" : "util_hist_f16",
        {"rtc_kernels/util_kernels.cuh"},
        "histogram_rtc",
        {
            {"KERNEL_KIND", "3"},
            {"K_FP32",      float32 ? "1" : "0"},
        },
        {},
        1024, 1, 1,
        0
    );

    const void* in_p = input.data_ptr();
    void* out_p = output.data_ptr();
    int excl = exclusive ? 1 : 0;
    void* args[] = { &in_p, &out_p, &numel, &num_bins, &min_value, &max_value, &excl };
    k->launch(1, 1, 1, args, stream);
}
