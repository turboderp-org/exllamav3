// Pure-C++ host launcher for pg_all_reduce (ring all-reduce).
// Device kernel is runtime-compiled via NVRTC / hipRTC from rtc_kernels/parallel.cuh.

#include "all_reduce.cuh"
#include "context.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include "../util.h"
#include "../rtc_kernel.h"

namespace {

constexpr int AR_MAX_NUM_THREADS = 1024;

uint32_t* get_ar_grid_barrier(int device)
{
    static std::mutex mu;
    static auto* bufs = new std::unordered_map<int, uint32_t*>();  // leaked: avoids static dtor at CUDA teardown
    std::lock_guard<std::mutex> lk(mu);
    auto it = bufs->find(device);
    if (it != bufs->end()) return it->second;
    uint32_t* ptr = nullptr;
    cuda_check(cudaMalloc((void**) &ptr, sizeof(uint32_t)));
    cuda_check(cudaMemset(ptr, 0, sizeof(uint32_t)));
    (*bufs)[device] = ptr;
    return ptr;
}

}  // namespace

void pg_all_reduce
(
    uintptr_t ctx,
    uintptr_t ctx_dev,
    std::vector<uintptr_t> devices,
    int this_device,
    int master_device,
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
    TORCH_CHECK(data_size % 16 == 0, "data_size must be multiple of 16");

    uint32_t device_mask = 0;
    for (int i : devices) device_mask |= (1u << i);
    long num_ranks = (long) devices.size();

    int threads = (int) (CEIL_DIVIDE(CEIL_DIVIDE((long long) data_size / 16ll, num_ranks), 32ll) * 32ll);
    threads = MIN(MAX(threads, 32), AR_MAX_NUM_THREADS);

    char key[48];
    snprintf(key, sizeof(key), "pg_all_reduce_t%d", threads);
    auto k = rtc_get_or_compile(
        this_device,
        key,
        {"rtc_kernels/parallel.cuh"},
        "pg_all_reduce_rtc",
        {{"KERNEL_KIND", "1"}},
        {},
        threads, 1, 1,
        0
    );

    void* ctx_p = (void*) ctx_dev;
    uint64_t shbuf_sz = (uint64_t) shbuf_size;
    uint32_t* abort_p = (uint32_t*) abort_flag.data_ptr();
    uint32_t* barrier_p = get_ar_grid_barrier(this_device);
    void* args[] = {
        &ctx_p, &device_mask, &this_device, &master_device,
        &data_ptr, &shbuf_ptr, &data_size, &shbuf_sz, &abort_p, &barrier_p
    };
    k->launch_cooperative(2, 1, 1, args, stream);
}
