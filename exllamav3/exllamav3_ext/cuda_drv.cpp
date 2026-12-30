#include <cstdio>
#include <mutex>
#include <c10/util/Exception.h>
#include <c10/cuda/CUDAFunctions.h>
#include "cuda_drv.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define DRV_STR2(x) #x
#define DRV_STR(x) DRV_STR2(x)

#if !defined(USE_ROCM)
static void* drv_sym(void* lib, const char* name)
{
    #ifdef _WIN32
        void* fp = (void*) GetProcAddress((HMODULE) lib, name);
    #else
        void* fp = dlsym(lib, name);
    #endif
    TORCH_CHECK(fp, "CUDA driver symbol not found: ", name);
    return fp;
}
#endif

const CudaDrv& CudaDrv::instance()
{
    static CudaDrv d = []
    {
        #if defined(USE_ROCM)
            CudaDrv d{};
            d.module_load_data                  = &cuModuleLoadData;
            d.module_unload                     = &cuModuleUnload;
            d.module_get_function               = &cuModuleGetFunction;
            d.launch_kernel                     = &cuLaunchKernel;
            d.launch_cooperative_kernel         = &cuLaunchCooperativeKernel;
            d.occupancy_max_active_blocks_per_mp = &cuOccupancyMaxActiveBlocksPerMultiprocessor;
            d.graph_kernel_node_get_params      = &cuGraphKernelNodeGetParams;
            d.graph_exec_kernel_node_set_params = &cuGraphExecKernelNodeSetParams;
            return d;
        #else
        #ifdef _WIN32
            void* lib = (void*) LoadLibraryA("nvcuda.dll");
        #else
            void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
            if (!lib) lib = dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
        #endif
        TORCH_CHECK(lib, "Could not load the CUDA driver library");

        CudaDrv d{};
        d.module_load_data                  = (decltype(&cuModuleLoadData))                             drv_sym(lib, DRV_STR(cuModuleLoadData));
        d.module_unload                     = (decltype(&cuModuleUnload))                               drv_sym(lib, DRV_STR(cuModuleUnload));
        d.module_get_function               = (decltype(&cuModuleGetFunction))                          drv_sym(lib, DRV_STR(cuModuleGetFunction));
        d.launch_kernel                     = (decltype(&cuLaunchKernel))                               drv_sym(lib, DRV_STR(cuLaunchKernel));
        d.launch_cooperative_kernel         = (decltype(&cuLaunchCooperativeKernel))                    drv_sym(lib, DRV_STR(cuLaunchCooperativeKernel));
        d.occupancy_max_active_blocks_per_mp = (decltype(&cuOccupancyMaxActiveBlocksPerMultiprocessor)) drv_sym(lib, DRV_STR(cuOccupancyMaxActiveBlocksPerMultiprocessor));
        d.graph_kernel_node_get_params      = (decltype(&cuGraphKernelNodeGetParams))                   drv_sym(lib, DRV_STR(cuGraphKernelNodeGetParams));
        d.graph_exec_kernel_node_set_params = (decltype(&cuGraphExecKernelNodeSetParams))               drv_sym(lib, DRV_STR(cuGraphExecKernelNodeSetParams));

        d.init                              = (decltype(&cuInit))                                       drv_sym(lib, DRV_STR(cuInit));
        d.get_error_string                  = (decltype(&cuGetErrorString))                             drv_sym(lib, DRV_STR(cuGetErrorString));
        d.ctx_get_current                   = (decltype(&cuCtxGetCurrent))                              drv_sym(lib, DRV_STR(cuCtxGetCurrent));
        d.ctx_set_current                   = (decltype(&cuCtxSetCurrent))                              drv_sym(lib, DRV_STR(cuCtxSetCurrent));
        d.ctx_get_device                    = (decltype(&cuCtxGetDevice))                               drv_sym(lib, DRV_STR(cuCtxGetDevice));
        d.ctx_synchronize                   = (decltype(&cuCtxSynchronize))                             drv_sym(lib, DRV_STR(cuCtxSynchronize));
        d.device_get                        = (decltype(&cuDeviceGet))                                  drv_sym(lib, DRV_STR(cuDeviceGet));
        d.device_get_attribute              = (decltype(&cuDeviceGetAttribute))                         drv_sym(lib, DRV_STR(cuDeviceGetAttribute));
        d.device_get_name                   = (decltype(&cuDeviceGetName))                              drv_sym(lib, DRV_STR(cuDeviceGetName));
        d.device_primary_ctx_retain         = (decltype(&cuDevicePrimaryCtxRetain))                     drv_sym(lib, DRV_STR(cuDevicePrimaryCtxRetain));
        d.func_set_attribute                = (decltype(&cuFuncSetAttribute))                           drv_sym(lib, DRV_STR(cuFuncSetAttribute));

        d.mem_alloc                         = (decltype(&cuMemAlloc))                                   drv_sym(lib, DRV_STR(cuMemAlloc));
        d.mem_free                          = (decltype(&cuMemFree))                                    drv_sym(lib, DRV_STR(cuMemFree));
        d.mem_get_info                      = (decltype(&cuMemGetInfo))                                 drv_sym(lib, DRV_STR(cuMemGetInfo));
        d.memset_d8                         = (decltype(&cuMemsetD8))                                   drv_sym(lib, DRV_STR(cuMemsetD8));
        d.memset_d8_async                   = (decltype(&cuMemsetD8Async))                              drv_sym(lib, DRV_STR(cuMemsetD8Async));
        d.memset_d2d8_async                 = (decltype(&cuMemsetD2D8Async))                            drv_sym(lib, DRV_STR(cuMemsetD2D8Async));
        d.memcpy_htod_async                 = (decltype(&cuMemcpyHtoDAsync))                            drv_sym(lib, DRV_STR(cuMemcpyHtoDAsync));
        d.memcpy_dtoh_async                 = (decltype(&cuMemcpyDtoHAsync))                            drv_sym(lib, DRV_STR(cuMemcpyDtoHAsync));
        d.memcpy_dtod_async                 = (decltype(&cuMemcpyDtoDAsync))                            drv_sym(lib, DRV_STR(cuMemcpyDtoDAsync));
        d.mem_alloc_host                    = (decltype(&cuMemAllocHost))                               drv_sym(lib, DRV_STR(cuMemAllocHost));
        d.mem_free_host                     = (decltype(&cuMemFreeHost))                                drv_sym(lib, DRV_STR(cuMemFreeHost));
        d.mem_host_register                 = (decltype(&cuMemHostRegister))                            drv_sym(lib, DRV_STR(cuMemHostRegister));
        d.mem_host_unregister               = (decltype(&cuMemHostUnregister))                          drv_sym(lib, DRV_STR(cuMemHostUnregister));
        d.mem_host_get_device_pointer       = (decltype(&cuMemHostGetDevicePointer))                    drv_sym(lib, DRV_STR(cuMemHostGetDevicePointer));

        d.stream_create                     = (decltype(&cuStreamCreate))                               drv_sym(lib, DRV_STR(cuStreamCreate));
        d.stream_destroy                    = (decltype(&cuStreamDestroy))                              drv_sym(lib, DRV_STR(cuStreamDestroy));
        d.stream_synchronize                = (decltype(&cuStreamSynchronize))                          drv_sym(lib, DRV_STR(cuStreamSynchronize));
        d.stream_wait_event                 = (decltype(&cuStreamWaitEvent))                            drv_sym(lib, DRV_STR(cuStreamWaitEvent));
        d.stream_is_capturing               = (decltype(&cuStreamIsCapturing))                          drv_sym(lib, DRV_STR(cuStreamIsCapturing));
        d.stream_begin_capture              = (decltype(&cuStreamBeginCapture))                         drv_sym(lib, DRV_STR(cuStreamBeginCapture));
        d.stream_end_capture                = (decltype(&cuStreamEndCapture))                           drv_sym(lib, DRV_STR(cuStreamEndCapture));

        d.event_create                      = (decltype(&cuEventCreate))                                drv_sym(lib, DRV_STR(cuEventCreate));
        d.event_destroy                     = (decltype(&cuEventDestroy))                               drv_sym(lib, DRV_STR(cuEventDestroy));
        d.event_record                      = (decltype(&cuEventRecord))                                drv_sym(lib, DRV_STR(cuEventRecord));
        d.event_synchronize                 = (decltype(&cuEventSynchronize))                           drv_sym(lib, DRV_STR(cuEventSynchronize));
        // Always resolve the unversioned cuEventElapsedTime symbol (present in all drivers since CUDA 2.0;
        // cuEventElapsedTime_v2 was only added in CUDA 12.9/13.0 and has the same C signature)
        d.event_elapsed_time                = (FnEventElapsedTime)                                      drv_sym(lib, "cuEventElapsedTime");

        // cuGraphInstantiateWithFlags is stable across CUDA 11.4, 12.x, and 13.x drivers
        d.graph_instantiate_with_flags      = (FnGraphInstantiateWithFlags)                             drv_sym(lib, "cuGraphInstantiateWithFlags");
        d.graph_get_nodes                   = (decltype(&cuGraphGetNodes))                              drv_sym(lib, DRV_STR(cuGraphGetNodes));
        d.graph_node_get_type               = (decltype(&cuGraphNodeGetType))                           drv_sym(lib, DRV_STR(cuGraphNodeGetType));
        d.graph_launch                      = (decltype(&cuGraphLaunch))                                drv_sym(lib, DRV_STR(cuGraphLaunch));
        d.graph_destroy                     = (decltype(&cuGraphDestroy))                               drv_sym(lib, DRV_STR(cuGraphDestroy));
        d.graph_exec_destroy                = (decltype(&cuGraphExecDestroy))                           drv_sym(lib, DRV_STR(cuGraphExecDestroy));

        (void) d.init(0);
        return d;
        #endif
    }
    ();
    return d;
}

const char* exl3_drv_error_string(CUresult res)
{
#if defined(USE_ROCM)
    return cudaGetErrorString(res);
#else
    const char* s = nullptr;
    if (CudaDrv::instance().get_error_string(res, &s) == CUDA_SUCCESS && s)
        return s;
    return "unknown CUDA driver error";
#endif
}

#if !defined(USE_ROCM)
namespace
{

constexpr int EXL3_DRV_MAX_DEVS = 64;
std::mutex g_primary_ctx_mu;
CUcontext g_primary_ctx[EXL3_DRV_MAX_DEVS] = {};

CUresult get_primary_ctx(int device, CUcontext* out_ctx)
{
    const CudaDrv& drv = CudaDrv::instance();
    if (device >= 0 && device < EXL3_DRV_MAX_DEVS)
    {
        std::lock_guard<std::mutex> lk(g_primary_ctx_mu);
        if (!g_primary_ctx[device])
        {
            CUdevice cudev = 0;
            CUresult r = drv.device_get(&cudev, device);
            if (r != CUDA_SUCCESS) return r;
            r = drv.device_primary_ctx_retain(&g_primary_ctx[device], cudev);
            if (r != CUDA_SUCCESS) return r;
        }
        *out_ctx = g_primary_ctx[device];
        return CUDA_SUCCESS;
    }
    CUdevice cudev = 0;
    CUresult r = drv.device_get(&cudev, device);
    if (r != CUDA_SUCCESS) return r;
    return drv.device_primary_ctx_retain(out_ctx, cudev);
}

int query_drv_attr(CUdevice_attribute attr, int device)
{
    const CudaDrv& drv = CudaDrv::instance();
    CUdevice cudev = 0;
    cuda_check_drv(drv.device_get(&cudev, device));
    int val = 0;
    cuda_check_drv(drv.device_get_attribute(&val, attr, cudev));
    return val;
}

} // namespace
#endif

int exl3_gpu_current_device()
{
    return (int) c10::cuda::current_device();
}

bool exl3_gpu_set_device(int device, std::string* err)
{
#if defined(USE_ROCM)
    cudaError_t cr = cudaSetDevice(device);
    if (cr != cudaSuccess)
    {
        if (err) *err = cudaGetErrorString(cr);
        return false;
    }
    return true;
#else
    cudaError_t cr = c10::cuda::SetDevice(static_cast<c10::DeviceIndex>(device), true);
    if (cr != cudaSuccess)
    {
        if (err) *err = "c10::cuda::SetDevice failed (" + std::to_string((int) cr) + ")";
        return false;
    }
    const CudaDrv& drv = CudaDrv::instance();
    CUdevice target = 0;
    CUresult r = drv.device_get(&target, device);
    if (r != CUDA_SUCCESS)
    {
        if (err) *err = exl3_drv_error_string(r);
        return false;
    }
    CUcontext cur = nullptr;
    CUdevice cur_dev = -1;
    if (drv.ctx_get_current(&cur) != CUDA_SUCCESS || !cur ||
        drv.ctx_get_device(&cur_dev) != CUDA_SUCCESS || cur_dev != target)
    {
        CUcontext pctx = nullptr;
        r = get_primary_ctx(device, &pctx);
        if (r != CUDA_SUCCESS)
        {
            if (err) *err = exl3_drv_error_string(r);
            return false;
        }
        r = drv.ctx_set_current(pctx);
        if (r != CUDA_SUCCESS)
        {
            if (err) *err = exl3_drv_error_string(r);
            return false;
        }
    }
    return true;
#endif
}

void exl3_gpu_ensure_context()
{
#if defined(USE_ROCM)
    cudaFree(nullptr);
#else
    const CudaDrv& drv = CudaDrv::instance();
    CUcontext cur = nullptr;
    if (drv.ctx_get_current(&cur) == CUDA_SUCCESS && cur != nullptr)
        return;
    int dev = (int) c10::cuda::current_device();
    std::string err;
    TORCH_CHECK(exl3_gpu_set_device(dev, &err), "exl3_gpu_ensure_context: ", err);
#endif
}

int exl3_gpu_cc_major(int device)
{
#if defined(USE_ROCM)
    int val = 0;
    TORCH_CHECK(cudaDeviceGetAttribute(&val, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess,
                "cudaDeviceGetAttribute(major) failed");
    return val;
#else
    return query_drv_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
#endif
}

int exl3_gpu_cc_minor(int device)
{
#if defined(USE_ROCM)
    int val = 0;
    TORCH_CHECK(cudaDeviceGetAttribute(&val, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess,
                "cudaDeviceGetAttribute(minor) failed");
    return val;
#else
    return query_drv_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
#endif
}

int exl3_gpu_sm_count(int device)
{
#if defined(USE_ROCM)
    int val = 0;
    TORCH_CHECK(cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, device) == cudaSuccess,
                "cudaDeviceGetAttribute(MultiProcessorCount) failed");
    return val;
#else
    return query_drv_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
#endif
}

int exl3_gpu_l2_bytes(int device)
{
#if defined(USE_ROCM)
    int val = 0;
    TORCH_CHECK(cudaDeviceGetAttribute(&val, cudaDevAttrL2CacheSize, device) == cudaSuccess,
                "cudaDeviceGetAttribute(L2CacheSize) failed");
    return val;
#else
    return query_drv_attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, device);
#endif
}

int exl3_gpu_max_optin_smem(int device)
{
#if defined(USE_ROCM)
    int val = 0;
    TORCH_CHECK(cudaDeviceGetAttribute(&val, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess,
                "cudaDeviceGetAttribute(MaxSharedMemoryPerBlockOptin) failed");
    return val;
#else
    return query_drv_attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device);
#endif
}

int exl3_gpu_max_threads_per_block(int device)
{
#if defined(USE_ROCM)
    int val = 0;
    TORCH_CHECK(cudaDeviceGetAttribute(&val, cudaDevAttrMaxThreadsPerBlock, device) == cudaSuccess,
                "cudaDeviceGetAttribute(MaxThreadsPerBlock) failed");
    return val;
#else
    return query_drv_attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device);
#endif
}

std::string exl3_gpu_device_name(int device)
{
#if defined(USE_ROCM)
    cudaDeviceProp prop {};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess)
        return std::string(prop.name);
    return {};
#else
    const CudaDrv& drv = CudaDrv::instance();
    CUdevice cudev = 0;
    if (drv.device_get(&cudev, device) != CUDA_SUCCESS) return {};
    char buf[256] = {};
    if (drv.device_get_name(buf, (int) sizeof(buf), cudev) != CUDA_SUCCESS) return {};
    return std::string(buf);
#endif
}

void* exl3_gpu_malloc(size_t nbytes, const char* what)
{
    if (nbytes == 0) return nullptr;
#if defined(USE_ROCM)
    void* ptr = nullptr;
    cudaError_t cr = cudaMalloc(&ptr, nbytes);
    TORCH_CHECK(cr == cudaSuccess, what, ": cudaMalloc(", nbytes, ") failed: ", cudaGetErrorString(cr));
    return ptr;
#else
    exl3_gpu_ensure_context();
    CUdeviceptr dptr = 0;
    CUresult r = CudaDrv::instance().mem_alloc(&dptr, nbytes);
    TORCH_CHECK(r == CUDA_SUCCESS, what, ": cuMemAlloc(", nbytes, ") failed: ", exl3_drv_error_string(r));
    return reinterpret_cast<void*>(dptr);
#endif
}

void exl3_gpu_free(void* ptr)
{
    if (!ptr) return;
#if defined(USE_ROCM)
    (void) cudaFree(ptr);
#else
    (void) CudaDrv::instance().mem_free(reinterpret_cast<CUdeviceptr>(ptr));
#endif
}

bool exl3_gpu_mem_get_info(size_t* free_bytes, size_t* total_bytes)
{
#if defined(USE_ROCM)
    if (cudaMemGetInfo(free_bytes, total_bytes) != cudaSuccess)
    {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#else
    exl3_gpu_ensure_context();
    return CudaDrv::instance().mem_get_info(free_bytes, total_bytes) == CUDA_SUCCESS;
#endif
}

void exl3_gpu_memset(void* ptr, int value, size_t nbytes)
{
    if (nbytes == 0) return;
#if defined(USE_ROCM)
    cudaError_t cr = cudaMemset(ptr, value, nbytes);
    TORCH_CHECK(cr == cudaSuccess, "cudaMemset failed: ", cudaGetErrorString(cr));
#else
    cuda_check_drv(CudaDrv::instance().memset_d8(
        reinterpret_cast<CUdeviceptr>(ptr), static_cast<unsigned char>(value), nbytes));
#endif
}

void exl3_gpu_memset_async(void* ptr, int value, size_t nbytes, cudaStream_t stream)
{
    if (nbytes == 0) return;
#if defined(USE_ROCM)
    cudaError_t cr = cudaMemsetAsync(ptr, value, nbytes, stream);
    TORCH_CHECK(cr == cudaSuccess, "cudaMemsetAsync failed: ", cudaGetErrorString(cr));
#else
    cuda_check_drv(CudaDrv::instance().memset_d8_async(
        reinterpret_cast<CUdeviceptr>(ptr), static_cast<unsigned char>(value), nbytes, (CUstream) stream));
#endif
}

void exl3_gpu_memset_2d_async(void* ptr, size_t pitch, int value, size_t width, size_t height, cudaStream_t stream)
{
    if (width == 0 || height == 0) return;
#if defined(USE_ROCM)
    cudaError_t cr = cudaMemset2DAsync(ptr, pitch, value, width, height, stream);
    TORCH_CHECK(cr == cudaSuccess, "cudaMemset2DAsync failed: ", cudaGetErrorString(cr));
#else
    cuda_check_drv(CudaDrv::instance().memset_d2d8_async(
        reinterpret_cast<CUdeviceptr>(ptr), pitch, static_cast<unsigned char>(value), width, height, (CUstream) stream));
#endif
}

void exl3_gpu_memcpy_d2d_async(void* dst, const void* src, size_t nbytes, cudaStream_t stream)
{
    if (nbytes == 0) return;
#if defined(USE_ROCM)
    cudaError_t cr = cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyDeviceToDevice, stream);
    TORCH_CHECK(cr == cudaSuccess, "cudaMemcpyAsync(D2D) failed: ", cudaGetErrorString(cr));
#else
    cuda_check_drv(CudaDrv::instance().memcpy_dtod_async(
        reinterpret_cast<CUdeviceptr>(dst), reinterpret_cast<CUdeviceptr>(src), nbytes, (CUstream) stream));
#endif
}

void exl3_gpu_stream_create_nonblocking(cudaStream_t* stream)
{
#if defined(USE_ROCM)
    cudaError_t cr = cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking);
    TORCH_CHECK(cr == cudaSuccess, "cudaStreamCreateWithFlags failed: ", cudaGetErrorString(cr));
#else
    exl3_gpu_ensure_context();
    CUstream s = nullptr;
    cuda_check_drv(CudaDrv::instance().stream_create(&s, CU_STREAM_NON_BLOCKING));
    *stream = (cudaStream_t) s;
#endif
}

void exl3_gpu_stream_destroy(cudaStream_t stream)
{
    if (!stream) return;
#if defined(USE_ROCM)
    (void) cudaStreamDestroy(stream);
#else
    (void) CudaDrv::instance().stream_destroy((CUstream) stream);
#endif
}

void exl3_gpu_stream_sync(cudaStream_t stream)
{
#if defined(USE_ROCM)
    cudaError_t cr = cudaStreamSynchronize(stream);
    TORCH_CHECK(cr == cudaSuccess, "cudaStreamSynchronize failed: ", cudaGetErrorString(cr));
#else
    cuda_check_drv(CudaDrv::instance().stream_synchronize((CUstream) stream));
#endif
}

void exl3_gpu_stream_wait_event(cudaStream_t stream, cudaEvent_t event)
{
#if defined(USE_ROCM)
    cudaError_t cr = cudaStreamWaitEvent(stream, event, 0);
    TORCH_CHECK(cr == cudaSuccess, "cudaStreamWaitEvent failed: ", cudaGetErrorString(cr));
#else
    cuda_check_drv(CudaDrv::instance().stream_wait_event((CUstream) stream, (CUevent) event, 0));
#endif
}

bool exl3_gpu_stream_is_capturing(cudaStream_t stream)
{
#if defined(USE_ROCM)
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
#else
    CUstreamCaptureStatus st = CU_STREAM_CAPTURE_STATUS_NONE;
    return CudaDrv::instance().stream_is_capturing((CUstream) stream, &st) == CUDA_SUCCESS &&
           st != CU_STREAM_CAPTURE_STATUS_NONE;
#endif
}

void exl3_gpu_device_sync()
{
#if defined(USE_ROCM)
    cudaError_t cr = cudaDeviceSynchronize();
    TORCH_CHECK(cr == cudaSuccess, "cudaDeviceSynchronize failed: ", cudaGetErrorString(cr));
#else
    exl3_gpu_ensure_context();
    cuda_check_drv(CudaDrv::instance().ctx_synchronize());
#endif
}

void exl3_gpu_event_create(cudaEvent_t* event, bool disable_timing)
{
#if defined(USE_ROCM)
    unsigned int flags = disable_timing ? cudaEventDisableTiming : cudaEventDefault;
    cudaError_t cr = cudaEventCreateWithFlags(event, flags);
    TORCH_CHECK(cr == cudaSuccess, "cudaEventCreateWithFlags failed: ", cudaGetErrorString(cr));
#else
    exl3_gpu_ensure_context();
    unsigned int flags = disable_timing ? CU_EVENT_DISABLE_TIMING : CU_EVENT_DEFAULT;
    CUevent ev = nullptr;
    cuda_check_drv(CudaDrv::instance().event_create(&ev, flags));
    *event = (cudaEvent_t) ev;
#endif
}

void exl3_gpu_event_destroy(cudaEvent_t event)
{
    if (!event) return;
#if defined(USE_ROCM)
    (void) cudaEventDestroy(event);
#else
    (void) CudaDrv::instance().event_destroy((CUevent) event);
#endif
}

void exl3_gpu_event_record(cudaEvent_t event, cudaStream_t stream)
{
#if defined(USE_ROCM)
    cudaError_t cr = cudaEventRecord(event, stream);
    TORCH_CHECK(cr == cudaSuccess, "cudaEventRecord failed: ", cudaGetErrorString(cr));
#else
    cuda_check_drv(CudaDrv::instance().event_record((CUevent) event, (CUstream) stream));
#endif
}

void exl3_gpu_event_sync(cudaEvent_t event)
{
#if defined(USE_ROCM)
    cudaError_t cr = cudaEventSynchronize(event);
    TORCH_CHECK(cr == cudaSuccess, "cudaEventSynchronize failed: ", cudaGetErrorString(cr));
#else
    cuda_check_drv(CudaDrv::instance().event_synchronize((CUevent) event));
#endif
}

float exl3_gpu_event_elapsed_ms(cudaEvent_t start, cudaEvent_t end)
{
    float ms = 0.0f;
#if defined(USE_ROCM)
    cudaError_t cr = cudaEventElapsedTime(&ms, start, end);
    TORCH_CHECK(cr == cudaSuccess, "cudaEventElapsedTime failed: ", cudaGetErrorString(cr));
#else
    cuda_check_drv(CudaDrv::instance().event_elapsed_time(&ms, (CUevent) start, (CUevent) end));
#endif
    return ms;
}
