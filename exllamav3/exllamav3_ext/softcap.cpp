// Pure-C++ host launcher for softcap: y <- scale * tanh(x / scale).
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/util_kernels.cuh.

#include "softcap.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <memory>

#include "util.h"
#include "rtc_kernel.h"

void softcap
(
    at::Tensor x,
    at::Tensor y,
    float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    uint64_t numel = (uint64_t) x.numel();
    TORCH_CHECK(x.dtype() == at::kFloat || x.dtype() == at::kHalf, "softcap wrong dtype");
    TORCH_CHECK(y.dtype() == x.dtype() && (uint64_t) y.numel() == numel, "softcap: y must match x's dtype and size");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "softcap: x and y must be contiguous");
    if (!numel) return;

    int dev = x.get_device();
    const void* x_p = x.data_ptr();
    void* y_p = y.data_ptr();
    void* args[] = { &x_p, &y_p, &numel, &scale };

    if (x.dtype() == at::kFloat)
    {
        auto k = rtc_get_or_compile(
            dev,
            "util_softcap_f32",
            {"rtc_kernels/util_kernels.cuh"},
            "softcap_f32_rtc",
            {{"KERNEL_KIND", "1"}},
            {},
            1024, 1, 1,
            0
        );
        k->launch((int) CEIL_DIVIDE(numel, (uint64_t) 1024), 1, 1, args, stream);
    }
    else
    {
        auto k = rtc_get_or_compile(
            dev,
            "util_softcap_f16",
            {"rtc_kernels/util_kernels.cuh"},
            "softcap_f16_rtc",
            {{"KERNEL_KIND", "2"}},
            {},
            1024, 1, 1,
            0
        );
        k->launch((int) CEIL_DIVIDE(CEIL_DIVIDE(numel, (uint64_t) 2), (uint64_t) 1024), 1, 1, args, stream);
    }
}
