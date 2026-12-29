#pragma once

#include <ATen/Tensor.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// Runtime-compiled (NVRTC / hipRTC) kernel loaded via the CUDA/HIP Driver API.
//
// Unlike TritonKernel, RTCKernel carries no hidden trailing scratch parameters, supports arbitrary
// 3D block dimensions, exposes occupancy queries and cooperative launches, and provides a
// stack-allocated zero-overhead launch() for C++ hot paths and Graph capture/replay.
// Compatible with Graph::record_param: Driver-API kernel nodes captured from cuLaunchKernel /
// hipModuleLaunchKernel are matched by handle() == (void*) fn.
//
// The module is loaded into the primary context of the device that is current at construction.

struct RTCKernel
{
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    std::string name;
    int block_x = 1;
    int block_y = 1;
    int block_z = 1;
    int shared_bytes = 0;
    mutable int cached_occ = -1;

    RTCKernel(const void* image_data, size_t image_size, std::string name,
              int bx, int by, int bz, int shared_bytes);
    RTCKernel(py::bytes image, std::string name, int bx, int by, int bz, int shared_bytes);
    ~RTCKernel();

    RTCKernel(const RTCKernel&) = delete;
    RTCKernel& operator=(const RTCKernel&) = delete;

    // Zero-allocation C++ launch: arg_ptrs[i] points to the i-th kernel parameter value.
    void launch(int gx, int gy, int gz, void** arg_ptrs, cudaStream_t stream, int shared_override = -1) const;

    // Cooperative grid launch (on ROCm, launches as a normal kernel sized to resident occupancy).
    void launch_cooperative(int gx, int gy, int gz, void** arg_ptrs, cudaStream_t stream, int shared_override = -1) const;

    // Maximum active blocks per SM/CU for this kernel's block_dim and shared_bytes.
    int max_active_blocks_per_sm(int shared_override = -1) const;

    void* handle() const { return (void*) fn; }

    // Python convenience launcher for unit tests: accepts Tensor, int, float args.
    void launch_py(std::tuple<int, int, int> grid, py::sequence args, int shared_override = -1) const;
};

// C++ lookup-or-compile cache backed by exllamav3.util.rtc.compile_for_cpp on cold misses only.
// Hot path hits an in-memory map under a shared lock without touching Python or the GIL.
std::shared_ptr<RTCKernel> rtc_get_or_compile
(
    int device_id,
    const std::string& cache_key,
    const std::vector<std::string>& source_paths,
    const std::string& entry_name,
    const std::vector<std::pair<std::string, std::string>>& defines,
    const std::vector<std::string>& options,
    int bx, int by, int bz,
    int shared_bytes = 0
);

void rtc_clear_cpp_cache();
size_t rtc_cpp_cache_size();

// Unit-test helper: captures `kernel` into a Graph with `init_args`, records `patch_indices`
// (slot indices in `init_args` that are Tensor pointers), and replays with `replay_args`.
void rtc_test_graph_replay
(
    const std::shared_ptr<RTCKernel>& kernel,
    std::tuple<int, int, int> grid,
    py::sequence init_args,
    py::sequence replay_args,
    const std::vector<int>& patch_indices,
    int shared_override = -1
);
