#pragma once

// Launch of the grid-synchronizing EXL3 GEMM kernels. ROCm's cooperative launch faults in the runtime when these
// are submitted back to back, so ROCm launches them as plain kernels and the kernels synchronize through a device
// barrier instead (EXL3_GRID_SYNC, exl3_gemm_kernel.cuh). Every candidate grid is at most one block per
// multiprocessor, so all blocks are resident either way
#if defined(USE_ROCM)
    #define EXL3_COOP_LAUNCH cudaLaunchKernel
#else
    #define EXL3_COOP_LAUNCH cudaLaunchCooperativeKernel
#endif

#include <ATen/Tensor.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

struct CoopAutotuneCandidate
{
    void* kernel;
    int block_dim;
    int max_num_sms;
    int max_concurrency;
    int total_sms;
    int tag;
    int tiles_n = 0;
    // Dynamic shared memory bytes: -1 uses the call's default smem; >= 0 overrides it (including 0)
    int smem = -1;
    // Non-cooperative Split-K mode: launched via cudaLaunchKernel with grid (grid_x, 1, ksplit),
    // where ksplit is tuned over [1 .. max_ksplit] instead of num_sms.
    bool non_coop = false;
    int grid_x = 0;
    int max_ksplit = 0;
    // Fixed grid: evaluate only at max_num_sms (or grid_x when non_coop) without expanding sub-grids
    bool fixed_grid = false;
    // Optional per-candidate kernel args used during autotuning (nullptr = use call's default kernel_args)
    void** kernel_args = nullptr;
    // Optional tie-breaking latency multiplier (e.g. >1.0 for lossy kernels so exact kernels win ties)
    float latency_penalty = 1.0f;
    // True when `kernel` points to a const RTCKernel (launched via CUDA/HIP Driver API)
    bool is_rtc = false;
};

struct CoopAutotuneLaunch
{
    void* kernel;
    int block_dim;
    int num_sms;
    int concurrency;
    int tag;
    int smem = -1;
    bool non_coop = false;
    bool is_rtc = false;

    // Kernel handle suitable for Graph::record_param (CUfunction for RTC kernels, host fn ptr otherwise)
    void* graph_handle() const;
};

class CoopKernelAutotuner
{
public:
    // Register a read-only CUDA tensor (e.g. model weights) via a non-owning weak reference so
    // autotuning can cleanly evict L2 by reading existing VRAM without allocating large buffers.
    static void register_ro_tensor(const at::Tensor& tensor);

    // Raise the kernel's dynamic shared memory limit on the current device to at least smem. Every launch of a
    // kernel the autotuner also launches has to set the limit through here, never directly
    static void raise_smem_limit(void* kernel, size_t smem, bool is_rtc = false);

    static bool lookup_locked
    (
        uint64_t hash,
        CoopAutotuneLaunch* out_launch_config
    );

    static void launch_selected
    (
        const CoopAutotuneLaunch& launch_config,
        void** kernel_args,
        size_t smem,
        cudaStream_t stream
    );

    static CoopAutotuneLaunch select
    (
        uint64_t hash,
        const std::vector<CoopAutotuneCandidate>& candidates,
        void** kernel_args,
        size_t smem,
        cudaStream_t stream,
        size_t numel_B = 1e9,
        const void* exclude_ptr = nullptr,
        size_t exclude_bytes = 0,
        const void* warm_ptr = nullptr,
        size_t warm_bytes = 0
    );

    static bool launch_locked
    (
        uint64_t hash,
        void** kernel_args,
        size_t smem,
        cudaStream_t stream,
        CoopAutotuneLaunch* launch_config = nullptr
    );

    static CoopAutotuneLaunch launch
    (
        uint64_t hash,
        const std::vector<CoopAutotuneCandidate>& candidates,
        void** kernel_args,
        size_t smem,
        cudaStream_t stream,
        size_t numel_B = 1e9,
        const void* exclude_ptr = nullptr,
        size_t exclude_bytes = 0,
        const void* warm_ptr = nullptr,
        size_t warm_bytes = 0
    );
};
