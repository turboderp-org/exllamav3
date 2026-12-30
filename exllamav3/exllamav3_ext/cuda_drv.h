#pragma once

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <c10/util/Exception.h>

// CUDA driver API entry points, resolved at runtime from libcuda.so.1 / nvcuda.dll so the
// CUDA extension never links against libcuda or libcudart (eliminating CUDA 12/13 runtime
// library dependencies and cudaDeviceProp struct ABI sensitivity).
//
// ROCm: the hipModule* / hipGraph* / hip* counterparts are exported by the HIP runtime
// library the extension already links, so they are bound directly.

struct CudaDrv
{
    decltype(&cuModuleLoadData)                             module_load_data;
    decltype(&cuModuleUnload)                               module_unload;
    decltype(&cuModuleGetFunction)                          module_get_function;
    decltype(&cuLaunchKernel)                               launch_kernel;
    decltype(&cuLaunchCooperativeKernel)                    launch_cooperative_kernel;
    decltype(&cuOccupancyMaxActiveBlocksPerMultiprocessor)  occupancy_max_active_blocks_per_mp;
    decltype(&cuGraphKernelNodeGetParams)                   graph_kernel_node_get_params;
    decltype(&cuGraphExecKernelNodeSetParams)               graph_exec_kernel_node_set_params;

#if !defined(USE_ROCM)
    using FnGraphInstantiateWithFlags = CUresult (CUDAAPI *)(CUgraphExec*, CUgraph, unsigned long long);
    using FnEventElapsedTime = CUresult (CUDAAPI *)(float*, CUevent, CUevent);

    decltype(&cuInit)                                       init;
    decltype(&cuGetErrorString)                             get_error_string;
    decltype(&cuCtxGetCurrent)                              ctx_get_current;
    decltype(&cuCtxSetCurrent)                              ctx_set_current;
    decltype(&cuCtxGetDevice)                               ctx_get_device;
    decltype(&cuCtxSynchronize)                             ctx_synchronize;
    decltype(&cuDeviceGet)                                  device_get;
    decltype(&cuDeviceGetAttribute)                         device_get_attribute;
    decltype(&cuDeviceGetName)                              device_get_name;
    decltype(&cuDevicePrimaryCtxRetain)                     device_primary_ctx_retain;
    decltype(&cuFuncSetAttribute)                           func_set_attribute;

    decltype(&cuMemAlloc)                                   mem_alloc;
    decltype(&cuMemFree)                                    mem_free;
    decltype(&cuMemGetInfo)                                 mem_get_info;
    decltype(&cuMemsetD8)                                   memset_d8;
    decltype(&cuMemsetD8Async)                              memset_d8_async;
    decltype(&cuMemsetD2D8Async)                            memset_d2d8_async;
    decltype(&cuMemcpyHtoDAsync)                            memcpy_htod_async;
    decltype(&cuMemcpyDtoHAsync)                            memcpy_dtoh_async;
    decltype(&cuMemcpyDtoDAsync)                            memcpy_dtod_async;
    decltype(&cuMemAllocHost)                               mem_alloc_host;
    decltype(&cuMemFreeHost)                                mem_free_host;
    decltype(&cuMemHostRegister)                            mem_host_register;
    decltype(&cuMemHostUnregister)                          mem_host_unregister;
    decltype(&cuMemHostGetDevicePointer)                    mem_host_get_device_pointer;

    decltype(&cuStreamCreate)                               stream_create;
    decltype(&cuStreamDestroy)                              stream_destroy;
    decltype(&cuStreamSynchronize)                          stream_synchronize;
    decltype(&cuStreamWaitEvent)                            stream_wait_event;
    decltype(&cuStreamIsCapturing)                          stream_is_capturing;
    decltype(&cuStreamBeginCapture)                         stream_begin_capture;
    decltype(&cuStreamEndCapture)                           stream_end_capture;

    decltype(&cuEventCreate)                                event_create;
    decltype(&cuEventDestroy)                               event_destroy;
    decltype(&cuEventRecord)                                event_record;
    decltype(&cuEventSynchronize)                           event_synchronize;
    FnEventElapsedTime                                      event_elapsed_time;

    FnGraphInstantiateWithFlags                             graph_instantiate_with_flags;
    decltype(&cuGraphGetNodes)                              graph_get_nodes;
    decltype(&cuGraphNodeGetType)                           graph_node_get_type;
    decltype(&cuGraphLaunch)                                graph_launch;
    decltype(&cuGraphDestroy)                               graph_destroy;
    decltype(&cuGraphExecDestroy)                           graph_exec_destroy;
#endif

    static const CudaDrv& instance();
};

const char* exl3_drv_error_string(CUresult res);

#define cuda_check_drv(res) \
do \
{ \
    CUresult res_ = (res); \
    if (res_ != CUDA_SUCCESS) \
    { \
        const char* msg_ = exl3_drv_error_string(res_); \
        fprintf(stderr, "CUDA driver error %d (%s): %s %d\n", (int) res_, msg_, __FILE__, __LINE__); \
        TORCH_CHECK(false, "CUDA driver error ", (int) res_, ": ", msg_, " (", __FILE__, ":", __LINE__, ")"); \
    } \
} \
while(false)

// Portable host-side GPU runtime helpers: backed by CudaDrv (libcuda) + c10::cuda on CUDA
// (zero libcudart dependency) and by the HIP runtime on ROCm.
int exl3_gpu_current_device();
bool exl3_gpu_set_device(int device, std::string* err = nullptr);
void exl3_gpu_ensure_context();

int exl3_gpu_cc_major(int device);
int exl3_gpu_cc_minor(int device);
int exl3_gpu_sm_count(int device);
int exl3_gpu_l2_bytes(int device);
int exl3_gpu_max_optin_smem(int device);
int exl3_gpu_max_threads_per_block(int device);
std::string exl3_gpu_device_name(int device);

void* exl3_gpu_malloc(size_t nbytes, const char* what = "exl3_gpu_malloc");
void exl3_gpu_free(void* ptr);
bool exl3_gpu_mem_get_info(size_t* free_bytes, size_t* total_bytes);
void exl3_gpu_memset(void* ptr, int value, size_t nbytes);
void exl3_gpu_memset_async(void* ptr, int value, size_t nbytes, cudaStream_t stream);
void exl3_gpu_memset_2d_async(void* ptr, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream);
void exl3_gpu_memcpy_d2d_async(void* dst, const void* src, size_t nbytes, cudaStream_t stream);

void exl3_gpu_stream_create_nonblocking(cudaStream_t* stream);
void exl3_gpu_stream_destroy(cudaStream_t stream);
void exl3_gpu_stream_sync(cudaStream_t stream);
void exl3_gpu_stream_wait_event(cudaStream_t stream, cudaEvent_t event);
bool exl3_gpu_stream_is_capturing(cudaStream_t stream);
void exl3_gpu_device_sync();

void exl3_gpu_event_create(cudaEvent_t* event, bool disable_timing = false);
void exl3_gpu_event_destroy(cudaEvent_t event);
void exl3_gpu_event_record(cudaEvent_t event, cudaStream_t stream);
void exl3_gpu_event_sync(cudaEvent_t event);
float exl3_gpu_event_elapsed_ms(cudaEvent_t start, cudaEvent_t end);
