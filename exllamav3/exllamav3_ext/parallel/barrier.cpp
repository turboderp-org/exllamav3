// Pure-C++ host launcher for pg_barrier.
// Device kernel is runtime-compiled via NVRTC / hipRTC from rtc_kernels/parallel.cuh.

#include "barrier.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include "../util.h"
#include "../rtc_kernel.h"

void pg_barrier
(
    uintptr_t ctx,
    uintptr_t ctx_dev,
    std::vector<uintptr_t> devices,
    int this_device,
    at::Tensor& abort_flag
)
{
    const at::cuda::OptionalCUDAGuard device_guard(this_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pg_check_timeout(ctx);

    uint32_t device_mask = 0;
    for (int i : devices) device_mask |= (1u << i);
    int coordinator_device = (int) devices[0];

    auto k = rtc_get_or_compile(
        this_device,
        "pg_barrier",
        {"rtc_kernels/parallel.cuh"},
        "pg_barrier_rtc",
        {{"KERNEL_KIND", "0"}},
        {},
        1, 1, 1,
        0
    );

    void* ctx_p = (void*) ctx_dev;
    uint32_t* abort_p = (uint32_t*) abort_flag.data_ptr();
    void* args[] = { &ctx_p, &device_mask, &this_device, &coordinator_device, &abort_p };
    k->launch(1, 1, 1, args, stream);
}
