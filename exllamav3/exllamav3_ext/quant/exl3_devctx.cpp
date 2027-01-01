#include <cuda_runtime.h>
#include "../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include "exl3_devctx.cuh"
#include "../util.h"
#include "../cuda_drv.h"
#if defined(USE_ROCM)
    #include "../rocm/quant/exl3_rdna3.cuh"
#endif

DevCtx& DevCtx::instance()
{
    static DevCtx ctx;
    return ctx;
}

int DevCtx::get_num_sms(int device)
{
    std::lock_guard<std::mutex> lock(mtx);
    if (!num_sms[device])
        num_sms[device] = exl3_gpu_sm_count(device);
    return num_sms[device];
}

int DevCtx::get_cc(int device)
{
    std::lock_guard<std::mutex> lock(mtx);
    if (!cc[device])
    {
#if defined(USE_ROCM)
        cc[device] = CC_OLD;
#else
        int major = exl3_gpu_cc_major(device);
        int minor = exl3_gpu_cc_minor(device);
        if (major >= 10) cc[device] = CC_BLACKWELL;
        else if (major >= 9) cc[device] = CC_HOPPER;
        else if (major >= 8 && minor >= 9) cc[device] = CC_ADA;
        else if (major >= 8) cc[device] = CC_AMPERE;
        else cc[device] = CC_OLD;
#endif
    }
    return cc[device];
}

int DevCtx::get_smem_max(int device)
{
    std::lock_guard<std::mutex> lock(mtx);
    if (!smem_max[device])
        smem_max[device] = exl3_gpu_max_optin_smem(device);
    return smem_max[device];
}

int DevCtx::get_smem_request(int device)
{
    return MIN(get_smem_max(device), EXL3_SMEM_MAX_DEFAULT);
}

void* DevCtx::get_ws(int device)
{
    std::lock_guard<std::mutex> lock(mtx);
    if (!ws[device])
    {
        Exl3DeviceGuard guard(device);
        ws[device] = exl3_gpu_malloc(WORKSPACE_SIZE, "exl3 workspace");
    }
    return ws[device];
}

int* DevCtx::get_locks(int device)
{
    std::lock_guard<std::mutex> lock(mtx);
    if (!locks[device])
    {
        Exl3DeviceGuard guard(device);
#if defined(USE_ROCM)
        size_t size = (MAX_TILES_C + MAX_BARRIERS * 2 + MOE_SCHED_INTS + EXL3_GRID_BARRIER_INTS) * sizeof(int);
#else
        size_t size = (EXL3_SLOT_OFFSET + EXL3_SLOT_FLOATS) * sizeof(int);
#endif
        locks[device] = exl3_gpu_malloc(size, "exl3 lock buffer");
        exl3_gpu_memset(locks[device], 0, size);
    }
    return (int*) locks[device];
}

int g_get_cc(int device)
{
    return DevCtx::instance().get_cc(device);
}

int g_get_num_sms(int device)
{
    return DevCtx::instance().get_num_sms(device);
}

int g_get_smem_max(int device)
{
    return DevCtx::instance().get_smem_max(device);
}

void prepare_ctx(int device)
{
    DevCtx::instance().get_num_sms(device);
    DevCtx::instance().get_cc(device);
    DevCtx::instance().get_smem_max(device);
    DevCtx::instance().get_locks(device);
#if defined(USE_ROCM)
    exl3_rdna3_prepare(device);
#endif
}
