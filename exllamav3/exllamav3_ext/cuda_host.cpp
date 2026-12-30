#include "cuda_host.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include "gpu_guard.h"
#include "util.h"
#include "cuda_drv.h"

#if defined(USE_ROCM)
// The runtime records a failed call's error as the last error as well. Errors these functions report (or deliberately
// ignore) must be consumed, or the next cudaGetLastError() elsewhere (torch's launch checks) attributes them to
// something unrelated
static void consume_error(cudaError_t cr)
{
    if (cr != cudaSuccess) cudaGetLastError();
}
#endif

void cuda_host_register(uintptr_t ptr, size_t nbytes, unsigned int flags)
{
#if defined(USE_ROCM)
    cudaError_t cr = cudaHostRegister(reinterpret_cast<void*>(ptr), nbytes, flags);
    consume_error(cr);
    if (cr == cudaErrorHostMemoryAlreadyRegistered) return;
    TORCH_CHECK(
        cr == cudaSuccess,
        "cudaHostRegister(", reinterpret_cast<void*>(ptr), ", ", nbytes, ") failed: ",
        cudaGetErrorString(cr)
    );
#else
    exl3_gpu_ensure_context();
    CUresult r = CudaDrv::instance().mem_host_register(reinterpret_cast<void*>(ptr), nbytes, flags);
    // A region can only be pinned once per process, but ranks sharing an arena may each try to register it
    if (r == CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED) return;
    TORCH_CHECK(
        r == CUDA_SUCCESS,
        "cuMemHostRegister(", reinterpret_cast<void*>(ptr), ", ", nbytes, ") failed: ",
        exl3_drv_error_string(r)
    );
#endif
}

void cuda_host_unregister(uintptr_t ptr)
{
#if defined(USE_ROCM)
    cudaError_t cr = cudaHostUnregister(reinterpret_cast<void*>(ptr));
    consume_error(cr);
    if (cr == cudaErrorHostMemoryNotRegistered || cr == cudaErrorCudartUnloading) return;
    TORCH_CHECK(
        cr == cudaSuccess,
        "cudaHostUnregister(", reinterpret_cast<void*>(ptr), ") failed: ", cudaGetErrorString(cr)
    );
#else
    CUresult r = CudaDrv::instance().mem_host_unregister(reinterpret_cast<void*>(ptr));
    // Teardown is racy by nature: the region may already have been released, or the driver may
    // be deinitializing while shared segments are still being torn down. Both are benign here
    if (r == CUDA_ERROR_HOST_MEMORY_NOT_REGISTERED || r == CUDA_ERROR_DEINITIALIZED) return;
    TORCH_CHECK(
        r == CUDA_SUCCESS,
        "cuMemHostUnregister(", reinterpret_cast<void*>(ptr), ") failed: ", exl3_drv_error_string(r)
    );
#endif
}

void cuda_memcpy_async(uintptr_t dst, uintptr_t src, size_t nbytes, int kind)
{
    TORCH_CHECK(kind == 1 || kind == 2, "cuda_memcpy_async: kind must be 1 (host to device) or 2 (device to host)");
    if (nbytes == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
#if defined(USE_ROCM)
    cudaError_t cr = cudaMemcpyAsync(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), nbytes,
                                     kind == 1 ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, stream);
    consume_error(cr);
    TORCH_CHECK(cr == cudaSuccess, "cudaMemcpyAsync failed: ", cudaGetErrorString(cr));
#else
    const CudaDrv& drv = CudaDrv::instance();
    CUresult r = (kind == 1)
        ? drv.memcpy_htod_async(static_cast<CUdeviceptr>(dst), reinterpret_cast<const void*>(src), nbytes, (CUstream) stream)
        : drv.memcpy_dtoh_async(reinterpret_cast<void*>(dst), static_cast<CUdeviceptr>(src), nbytes, (CUstream) stream);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuMemcpyAsync failed: ", exl3_drv_error_string(r));
#endif
}

uintptr_t cuda_host_get_device_pointer(uintptr_t ptr)
{
    // Device-side alias of memory registered with cudaHostRegisterMapped. Equal to the host
    // pointer under UVA (Linux desktop), but distinct under WDDM (native Windows, and potentially
    // WSL2), where the host pointer is not usable in kernels and this alias must be passed instead
#if defined(USE_ROCM)
    void* dev_ptr = nullptr;
    cudaError_t cr = cudaHostGetDevicePointer(&dev_ptr, reinterpret_cast<void*>(ptr), 0);
    consume_error(cr);
    TORCH_CHECK(
        cr == cudaSuccess,
        "cudaHostGetDevicePointer(", reinterpret_cast<void*>(ptr), ") failed: ",
        cudaGetErrorString(cr)
    );
    return reinterpret_cast<uintptr_t>(dev_ptr);
#else
    exl3_gpu_ensure_context();
    CUdeviceptr dev_ptr = 0;
    CUresult r = CudaDrv::instance().mem_host_get_device_pointer(&dev_ptr, reinterpret_cast<void*>(ptr), 0);
    TORCH_CHECK(
        r == CUDA_SUCCESS,
        "cuMemHostGetDevicePointer(", reinterpret_cast<void*>(ptr), ") failed: ",
        exl3_drv_error_string(r)
    );
    return static_cast<uintptr_t>(dev_ptr);
#endif
}

int cuda_device_get_attribute(int attr, int device)
{
    int value = 0;
#if defined(USE_ROCM)
    // The caller passes CUDA's cudaDeviceAttr numbering (model_tp_cuda.py), which HIP's attribute enum does
    // not share: translate the values in use rather than query whatever attribute HIP has at that number
    TORCH_CHECK(attr == 91, "cuda_device_get_attribute: CUDA attribute ", attr, " has no HIP mapping here");
    cudaError_t cr = cudaDeviceGetAttribute(&value, cudaDevAttrCanUseHostPointerForRegisteredMem, device);
    consume_error(cr);
    TORCH_CHECK(
        cr == cudaSuccess,
        "cudaDeviceGetAttribute(", attr, ", ", device, ") failed: ", cudaGetErrorString(cr)
    );
#else
    const CudaDrv& drv = CudaDrv::instance();
    CUdevice cudev = 0;
    CUresult r = drv.device_get(&cudev, device);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuDeviceGet(", device, ") failed: ", exl3_drv_error_string(r));
    r = drv.device_get_attribute(&value, static_cast<CUdevice_attribute>(attr), cudev);
    TORCH_CHECK(
        r == CUDA_SUCCESS,
        "cuDeviceGetAttribute(", attr, ", ", device, ") failed: ", exl3_drv_error_string(r)
    );
#endif
    return value;
}

at::Tensor pinned_cuda_view(const at::Tensor& t, int64_t device)
{
    // CUDA-device alias of a pinned host tensor: same storage, but with a device dtype/layout
    // so torch ops (matmul/cuBLAS) and extension kernels accept it directly, reading over PCIe
    // (zero-copy). The view does NOT own the memory; the caller must keep the pinned source
    // tensor alive for the alias's lifetime. Uses cudaHostGetDevicePointer under CUDAGuard so
    // the alias resolves against the target device's context (needed under WDDM) and for_blob
    // with explicit target_device so portable mapped memory pinned under another device's
    // context is accepted on `device`
    TORCH_CHECK(t.device().is_cpu(), "pinned_cuda_view: tensor must be a CPU tensor");
    TORCH_CHECK(t.is_pinned(), "pinned_cuda_view: tensor must be pinned");
    auto dev_idx = static_cast<c10::DeviceIndex>(device);
    Exl3DeviceGuard device_guard(dev_idx);
    void* dev_ptr = nullptr;
#if defined(USE_ROCM)
    cudaError_t cr = cudaHostGetDevicePointer(&dev_ptr, t.data_ptr(), 0);
    consume_error(cr);
    TORCH_CHECK(
        cr == cudaSuccess,
        "cudaHostGetDevicePointer(", t.data_ptr(), ") failed: ", cudaGetErrorString(cr)
    );
#else
    exl3_gpu_ensure_context();
    CUdeviceptr dptr = 0;
    CUresult r = CudaDrv::instance().mem_host_get_device_pointer(&dptr, t.data_ptr(), 0);
    TORCH_CHECK(
        r == CUDA_SUCCESS,
        "cuMemHostGetDevicePointer(", t.data_ptr(), ") failed: ", exl3_drv_error_string(r)
    );
    dev_ptr = reinterpret_cast<void*>(dptr);
#endif
    auto target = c10::Device(at::kCUDA, dev_idx);
    return at::for_blob(dev_ptr, t.sizes())
        .strides(t.strides())
        .deleter([](void*) {})
        .options(t.options().device(target))
        .target_device(target)
        .make_tensor();
}
