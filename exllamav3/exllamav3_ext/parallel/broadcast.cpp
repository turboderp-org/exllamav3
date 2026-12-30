// Pure-C++ host launcher for pg_broadcast and pg_broadcast_ll.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/parallel.cuh.

#include "broadcast.cuh"
#include "context.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdio>
#include "../util.h"
#include "../rtc_kernel.h"

namespace {

constexpr int BC_THREADS    = 1024;
constexpr int BC_THREADS_LL = 256;

}  // namespace

void pg_broadcast
(
    uintptr_t ctx,
    uintptr_t ctx_dev,
    std::vector<uintptr_t> devices,
    int this_device,
    int src_device,
    at::Tensor& tensor,
    uintptr_t shbuf_dev,
    size_t shbuf_size,
    at::Tensor& abort_flag
)
{
    const at::cuda::OptionalCUDAGuard device_guard(this_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pg_check_timeout(ctx);

    uint8_t* data_ptr = (uint8_t*) tensor.data_ptr();
    uint8_t* shbuf_ptr = (uint8_t*) shbuf_dev;
    uint64_t data_size = (uint64_t) tensor.numel() * (uint64_t) tensor.element_size();
    TORCH_CHECK(data_size % 2 == 0, "data_size must be multiple of 2");
    TORCH_CHECK(((uintptr_t) data_ptr & 1) == 0, "data_ptr must be aligned to 2 bytes");
    TORCH_CHECK(((uintptr_t) shbuf_ptr & 1) == 0, "shbuf_ptr must be aligned to 2 bytes");

    uint32_t device_mask = 0;
    for (int i : devices) device_mask |= (1u << i);

    const int is_prod = (this_device == src_device) ? 1 : 0;
    const int is_wide = ((((uintptr_t) data_ptr | (uintptr_t) shbuf_ptr) & 15) == 0) ? 1 : 0;

    char key[48];
    snprintf(key, sizeof(key), "pg_bcast_p%d_w%d", is_prod, is_wide);
    auto k = rtc_get_or_compile(
        this_device,
        key,
        {"rtc_kernels/parallel.cuh"},
        "pg_broadcast_rtc",
        {
            {"KERNEL_KIND", "2"},
            {"K_PRODUCER",  is_prod ? "1" : "0"},
            {"K_WIDE",      is_wide ? "1" : "0"},
        },
        {},
        BC_THREADS, 1, 1,
        0
    );

    void* ctx_p = (void*) ctx_dev;
    uint64_t shbuf_sz = (uint64_t) shbuf_size;
    uint32_t* abort_p = (uint32_t*) abort_flag.data_ptr();
    void* args[] = { &ctx_p, &device_mask, &this_device, &src_device, &data_ptr, &shbuf_ptr, &data_size, &shbuf_sz, &abort_p };
    k->launch(1, 1, 1, args, stream);
}

void pg_broadcast_ll
(
    uintptr_t ctx,
    uintptr_t ctx_dev,
    std::vector<uintptr_t> devices,
    int this_device,
    int src_device,
    at::Tensor& tensor,
    uintptr_t shbuf_dev,
    size_t shbuf_size,
    at::Tensor& abort_flag
)
{
    const at::cuda::OptionalCUDAGuard device_guard(this_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pg_check_timeout(ctx);

    uint8_t* data_ptr = (uint8_t*) tensor.data_ptr();
    uint8_t* shbuf_ptr = (uint8_t*) shbuf_dev;
    uint64_t data_size = (uint64_t) tensor.numel() * (uint64_t) tensor.element_size();
    TORCH_CHECK(data_size % 2 == 0, "data_size must be multiple of 2");
    TORCH_CHECK(((uintptr_t) data_ptr & 1) == 0, "data_ptr must be aligned to 2 bytes");
    TORCH_CHECK(((uintptr_t) shbuf_ptr & 7) == 0, "shbuf_ptr must be aligned to 8 bytes");

    uint32_t device_mask = 0;
    for (int i : devices) device_mask |= (1u << i);

    const int is_prod = (this_device == src_device) ? 1 : 0;
    const int is_wide = (((uintptr_t) data_ptr & 3) == 0) ? 1 : 0;

    char key[48];
    snprintf(key, sizeof(key), "pg_bcast_ll_p%d_w%d", is_prod, is_wide);
    auto k = rtc_get_or_compile(
        this_device,
        key,
        {"rtc_kernels/parallel.cuh"},
        "pg_broadcast_ll_rtc",
        {
            {"KERNEL_KIND", "3"},
            {"K_PRODUCER",  is_prod ? "1" : "0"},
            {"K_WIDE",      is_wide ? "1" : "0"},
        },
        {},
        BC_THREADS_LL, 1, 1,
        0
    );

    void* ctx_p = (void*) ctx_dev;
    uint64_t shbuf_sz = (uint64_t) shbuf_size;
    uint32_t* abort_p = (uint32_t*) abort_flag.data_ptr();
    void* args[] = { &ctx_p, &device_mask, &this_device, &src_device, &data_ptr, &shbuf_ptr, &data_size, &shbuf_sz, &abort_p };
    k->launch(1, 1, 1, args, stream);
}
