// Pure-C++ host launcher for pg_gather and pg_gather_small.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/parallel.cuh.

#include "gather.cuh"
#include "context.cuh"
#include "../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include "../util.h"
#include "../cuda_drv.h"
#include "../rtc_kernel.h"

namespace {

constexpr int GATHER_THREADS       = 1024;
constexpr int GATHER_THREADS_SMALL = 256;

struct Offsets
{
    int v[MAX_DEVICES + 1];
};

int gather_batch(const at::Tensor& t)
{
    int64_t b = 1;
    for (int i = 0; i < t.dim() - 1; ++i) b *= t.size(i);
    return (int) b;
}

uint32_t* get_gather_grid_barrier(int device)
{
    static std::mutex mu;
    static auto* bufs = new std::unordered_map<int, uint32_t*>();  // leaked: avoids static dtor at CUDA teardown
    std::lock_guard<std::mutex> lk(mu);
    auto it = bufs->find(device);
    if (it != bufs->end()) return it->second;
    uint32_t* ptr = (uint32_t*) exl3_gpu_malloc(sizeof(uint32_t), "gather_grid_barrier");
    exl3_gpu_memset(ptr, 0, sizeof(uint32_t));
    (*bufs)[device] = ptr;
    return ptr;
}

}  // namespace

void pg_gather_small
(
    uintptr_t ctx,
    uintptr_t ctx_dev,
    std::vector<uintptr_t> devices,
    int this_device,
    int out_device,
    at::Tensor& tensor,
    c10::optional<at::Tensor>& out_tensor,
    std::vector<size_t> ldims,
    uintptr_t shbuf_dev,
    size_t shbuf_size,
    at::Tensor& abort_flag
)
{
    const Exl3DeviceGuard device_guard(this_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pg_check_timeout(ctx);

    uint8_t* data_ptr = (uint8_t*) tensor.data_ptr();
    uint8_t* out_data_ptr = (uint8_t*) OPTPTR(out_tensor);
    uint8_t* shbuf_ptr = (uint8_t*) shbuf_dev;

    size_t esize = tensor.element_size();
    uint64_t send_size = (uint64_t) tensor.numel() * (uint64_t) esize;
    TORCH_CHECK(devices.size() == ldims.size(), "Must have one ldim per active device");
    int batch = gather_batch(out_tensor.has_value() ? out_tensor.value() : tensor);

    Offsets all_offsets = {};
    for (int i = 0; i < MAX_DEVICES + 1; ++i) all_offsets.v[i] = 0;
    for (size_t i = 0; i < devices.size(); ++i) all_offsets.v[devices[i]] = (int) (ldims[i] * esize);
    int p = 0;
    for (int i = 0; i < MAX_DEVICES + 1; ++i) { int q = p; p += all_offsets.v[i]; all_offsets.v[i] = q; }
    if (out_tensor.has_value())
        TORCH_CHECK((size_t) p == (size_t) out_tensor.value().size(-1) * esize, "Gather small: Output tensor last dimension mismatch");
    TORCH_CHECK((size_t) p * (size_t) batch <= shbuf_size, "Gather small: Shared buffer too small");
    if (!batch || !p) return;

    uint32_t device_mask = 0;
    for (int i : devices) device_mask |= (1u << i);

    auto k = rtc_get_or_compile(
        this_device,
        "pg_gather_small",
        {"rtc_kernels/parallel.cuh"},
        "pg_gather_small_rtc",
        {{"KERNEL_KIND", "5"}},
        {},
        GATHER_THREADS_SMALL, 1, 1,
        0
    );

    void* ctx_p = (void*) ctx_dev;
    uint32_t* abort_p = (uint32_t*) abort_flag.data_ptr();
    void* args[] = {
        &ctx_p, &device_mask, &this_device, &out_device,
        &data_ptr, &out_data_ptr, &all_offsets, &batch, &shbuf_ptr, &send_size, &abort_p
    };
    k->launch(1, 1, 1, args, stream);
}

void pg_gather
(
    uintptr_t ctx,
    uintptr_t ctx_dev,
    std::vector<uintptr_t> devices,
    int this_device,
    int out_device,
    at::Tensor& tensor,
    c10::optional<at::Tensor>& out_tensor,
    std::vector<size_t> ldims,
    uintptr_t shbuf_dev,
    size_t shbuf_size,
    at::Tensor& abort_flag
)
{
    const Exl3DeviceGuard device_guard(this_device);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    pg_check_timeout(ctx);

    uint8_t* data_ptr = (uint8_t*) tensor.data_ptr();
    uint8_t* out_data_ptr = (uint8_t*) OPTPTR(out_tensor);
    uint8_t* shbuf_ptr = (uint8_t*) shbuf_dev;

    size_t esize = tensor.element_size();
    uint64_t send_size = (uint64_t) tensor.numel() * (uint64_t) esize;
    size_t send_ldim = (size_t) tensor.size(-1) * esize;
    TORCH_CHECK(send_ldim % 128 == 0, "send_ldim must be multiple of 128");
    TORCH_CHECK(devices.size() == ldims.size(), "Must have one ldim per active device");
    int batch = gather_batch(out_tensor.has_value() ? out_tensor.value() : tensor);

    Offsets all_offsets = {};
    for (int i = 0; i < MAX_DEVICES + 1; ++i) all_offsets.v[i] = 0;
    for (size_t i = 0; i < devices.size(); ++i) all_offsets.v[devices[i]] = (int) (ldims[i] * esize);
    int p = 0;
    for (int i = 0; i < MAX_DEVICES + 1; ++i) { int q = p; p += all_offsets.v[i]; all_offsets.v[i] = q; }
    if (out_tensor.has_value())
        TORCH_CHECK((size_t) p == (size_t) out_tensor.value().size(-1) * esize, "Gather: Output tensor last dimension mismatch");
    if (!batch || !p) return;

    uint32_t device_mask = 0;
    for (int i : devices) device_mask |= (1u << i);
    int num_ranks = (int) devices.size();
    int num_blocks = (this_device == out_device) ? num_ranks : 1;

    auto k = rtc_get_or_compile(
        this_device,
        "pg_gather",
        {"rtc_kernels/parallel.cuh"},
        "pg_gather_rtc",
        {{"KERNEL_KIND", "4"}},
        {},
        GATHER_THREADS, 1, 1,
        0
    );

    void* ctx_p = (void*) ctx_dev;
    uint64_t shbuf_sz = (uint64_t) shbuf_size;
    uint32_t* abort_p = (uint32_t*) abort_flag.data_ptr();
    uint32_t* barrier_p = get_gather_grid_barrier(this_device);
    void* args[] = {
        &ctx_p, &device_mask, &this_device, &out_device,
        &data_ptr, &out_data_ptr, &all_offsets, &batch, &shbuf_ptr, &send_size, &shbuf_sz, &abort_p, &barrier_p
    };
#if defined(USE_ROCM)
    k->launch(num_blocks, 1, 1, args, stream);
#else
    k->launch_cooperative(num_blocks, 1, 1, args, stream);
#endif
}
