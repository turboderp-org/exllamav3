#pragma once

#include <cuda.h>

// CUDA driver API entry points, resolved at runtime from the driver library so the extension
// never links against libcuda (only the runtime is needed at build time). Symbol names are
// stringified after macro expansion, so versioned entry points (cuGraphKernelNodeGetParams_v2
// etc.) resolve to the same ABI the headers were compiled against.

//
// ROCm: the hipModule* / hipGraph* counterparts are exported by the HIP runtime library the extension already
// links, so they are bound directly. There is no dynamic shared memory opt-in on AMD (a kernel may use all of
// the LDS without one), hence no func_set_attribute.

struct CudaDrv
{
    decltype(&cuModuleLoadData)                 module_load_data;
    decltype(&cuModuleUnload)                   module_unload;
    decltype(&cuModuleGetFunction)              module_get_function;
#if !defined(USE_ROCM)
    decltype(&cuFuncSetAttribute)               func_set_attribute;
#endif
    decltype(&cuLaunchKernel)                               launch_kernel;
    decltype(&cuLaunchCooperativeKernel)                    launch_cooperative_kernel;
    decltype(&cuOccupancyMaxActiveBlocksPerMultiprocessor)  occupancy_max_active_blocks_per_mp;
    decltype(&cuGraphKernelNodeGetParams)                   graph_kernel_node_get_params;
    decltype(&cuGraphExecKernelNodeSetParams)               graph_exec_kernel_node_set_params;

    static const CudaDrv& instance();
};

#define cuda_check_drv(res) \
do \
{ \
    CUresult res_ = (res); \
    if (res_ != CUDA_SUCCESS) \
    { \
        fprintf(stderr, "CUDA driver error %d: %s %d\n", (int) res_, __FILE__, __LINE__); \
        TORCH_CHECK(false, "CUDA driver error"); \
    } \
} \
while(false)
