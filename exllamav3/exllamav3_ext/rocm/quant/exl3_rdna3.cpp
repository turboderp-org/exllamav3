// =============================================================================
// Pure-C++ RDNA3 (gfx11) split-K small-m EXL3 matmul host dispatch (hipRTC)
// =============================================================================
// Kernels live in rtc_kernels/exl3_rdna3.cuh.

#include <cuda_fp16.h>
#include "../../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include "../../util.h"
#include "../../rtc_kernel.h"
#include "../../graph.cuh"
#include "../../quant/exl3_devctx.cuh"
#include "exl3_rdna3.cuh"

namespace
{
    struct Exl3Rdna3Params
    {
        const uint32_t* B;
        void* C;
        const half* svh;
    };

    std::mutex g_mtx;
    float* g_ws[MAX_DEVICES] = {};
    int* g_counters[MAX_DEVICES] = {};
    uint2* g_xh[MAX_DEVICES] = {};
    float* g_xcs[MAX_DEVICES] = {};
    Exl3Rdna3Params* g_params[MAX_DEVICES] = {};
    int g_arch_class[MAX_DEVICES] = {};   // 0 = unknown, 1 = unsupported, 2 = gfx11 (default on), 3 = gfx12 (opt-in)
}

bool exl3_rdna3_enabled(int device)
{
#if defined(USE_ROCM)
    if (device < 0 || device >= MAX_DEVICES) return false;
    const char* e = std::getenv("EXL3_RDNA3_GEMM");
    if (e && e[0] == '0') return false;
    if (g_arch_class[device] == 0)
    {
        std::lock_guard<std::mutex> lock(g_mtx);
        if (g_arch_class[device] == 0)
        {
            int cls = 1;
            cudaDeviceProp prop;
            if (cudaGetDeviceProperties(&prop, device) == cudaSuccess)
            {
                if (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0) cls = 2;
                else if (std::strncmp(prop.gcnArchName, "gfx12", 5) == 0) cls = 3;
            }
            else
            {
                (void) cudaGetLastError();
            }
            g_arch_class[device] = cls;
        }
    }
    if (g_arch_class[device] == 2) return true;
    if (g_arch_class[device] == 3) return e && e[0] == '1';
    return false;
#else
    (void) device;
    return false;
#endif
}

void exl3_rdna3_prepare(int device)
{
#if defined(USE_ROCM)
    if (!exl3_rdna3_enabled(device)) return;
    std::lock_guard<std::mutex> lock(g_mtx);
    if (g_ws[device]) return;
    Exl3DeviceGuard guard(device);
    cuda_check(cudaMalloc(&g_ws[device], EXL3_RDNA3_WS_BYTES));
    cuda_check(cudaMalloc(&g_counters[device], EXL3_RDNA3_MAX_COUNTERS * sizeof(int)));
    cuda_check(cudaMemset(g_counters[device], 0, EXL3_RDNA3_MAX_COUNTERS * sizeof(int)));
    cuda_check(cudaMalloc(&g_xh[device], EXL3_RDNA3_XH_BYTES));
    cuda_check(cudaMalloc(&g_xcs[device], EXL3_RDNA3_XCS_FLOATS * sizeof(float)));
    cuda_check(cudaMalloc(&g_params[device], sizeof(Exl3Rdna3Params)));
    cuda_check(cudaDeviceSynchronize());
#else
    (void) device;
#endif
}

#if defined(USE_ROCM)
namespace
{
    int select_mr(int size_m)
    {
        if (size_m <= 1)  return 1;
        if (size_m <= 2)  return 2;
        if (size_m <= 3)  return 3;
        if (size_m <= 4)  return 4;
        if (size_m <= 5)  return 5;
        if (size_m <= 6)  return 6;
        if (size_m <= 8)  return 8;
        if (size_m <= 12) return 12;
        return 16;
    }

    void choose_splits(int items, int kblocks, size_t ws_per_split, int device, int& splits, int& ks_per_split)
    {
        const int tb = 6 * DevCtx::instance().get_num_sms(device);
        splits = (tb + items - 1) / items;
        splits = MAX(1, MIN(splits, kblocks));
        while (splits > 1 && (size_t) splits * ws_per_split > EXL3_RDNA3_WS_BYTES) splits--;
        if (splits > 1 && items > EXL3_RDNA3_MAX_COUNTERS) splits = 1;
        int kb_per_split = (kblocks + splits - 1) / splits;
        splits = (kblocks + kb_per_split - 1) / kb_per_split;
        ks_per_split = kb_per_split * 8;
    }
}
#endif

bool exl3_rdna3_gemm
(
    const half* A,
    const uint16_t* B,
    void* C,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    const half* suh,
    const half* svh,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
#if defined(USE_ROCM)
    if (!exl3_rdna3_enabled(device)) return false;
    if (!suh || !svh) return false;
    if (size_k % 128 || size_n % 128) return false;
    if (half_k)
    {
        if (K < 1 || K > 3 || cb != 2) return false;
    }
    else
    {
        if (K < 1 || K > 8 || cb < 0 || cb > 2) return false;
    }

    const int mr = select_mr(size_m);
    const int kblocks = size_k / 128;
    const int max_rows = (int) MIN((size_t) EXL3_RDNA3_XH_BYTES / ((size_t) size_k * 2),
                                   (size_t) EXL3_RDNA3_XCS_FLOATS / (size_t) kblocks);
    if (max_rows < 1 || (graph && size_m > max_rows)) return false;

    if (!g_ws[device])
    {
        if (graph) return false;
        exl3_rdna3_prepare(device);
    }

    auto had_k = rtc_get_or_compile(
        device,
        "exl3_rdna3_had",
        {"rtc_kernels/exl3_rdna3.cuh"},
        "exl3_rdna3_had_rtc",
        {{"KERNEL_KIND", "0"}},
        {},
        256, 1, 1,
        0
    );

    char key[96];
    std::snprintf(key, sizeof(key), "exl3_rdna3_b%d_h%d_cb%d_mr%d_f%d",
                  K, half_k ? 1 : 0, cb, mr, c_fp32 ? 1 : 0);
    auto gemm_k = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_rdna3.cuh"},
        "exl3_rdna3_gemm_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_BITS",      std::to_string(K)},
            {"K_HALF",      half_k ? "1" : "0"},
            {"K_CB",        std::to_string(cb)},
            {"K_MR",        std::to_string(mr)},
            {"K_C_FP32",    c_fp32 ? "1" : "0"},
        },
        {},
        EXL3_RDNA3_THREADS, 1, 1,
        0
    );

    const int groups = size_n / 128;
    const uint32_t* B32 = (const uint32_t*) B;
    const size_t c_elem = c_fp32 ? 4 : 2;
    uint2* xh_ptr = g_xh[device];
    float* xcs_ptr = g_xcs[device];
    int* ctr_ptr = g_counters[device];
    float* ws_ptr = g_ws[device];
    Exl3Rdna3Params* pb_ptr = graph ? g_params[device] : nullptr;
    void* a_had_dummy = nullptr;

    for (int r0 = 0; r0 < size_m; r0 += max_rows)
    {
        const int m = MIN(max_rows, size_m - r0);
        const int row_chunks = (m + mr - 1) / mr;

        int splits = 1, ks_per_split = kblocks * 8;
        choose_splits(groups * row_chunks, kblocks, (size_t) m * size_n * sizeof(float), device, splits, ks_per_split);

        const half* A_chunk = A + (size_t) r0 * size_k;
        void* C_chunk = (char*) C + (size_t) r0 * size_n * c_elem;
        int m_i = m;

        const int had_tasks = m * kblocks;
        void* had_args[] = {
            &A_chunk, &B32, &C_chunk, &suh, &a_had_dummy, &svh,
            &pb_ptr, &xh_ptr, &xcs_ptr, &m_i, &size_k
        };
        had_k->launch((had_tasks + 7) / 8, 1, 1, had_args, stream);

        void* gemm_args[] = {
            &xh_ptr, &B32, &C_chunk, &m_i, &size_k, &size_n,
            &ctr_ptr, &xcs_ptr, &ws_ptr, &svh, &pb_ptr, &splits, &ks_per_split
        };
        gemm_k->launch(groups * splits, row_chunks, 1, gemm_args, stream);

        if (graph)
        {
            void* hk = had_k->handle();
            graph->record_param(hk, GP_gemm_A, 0);
            graph->record_param(hk, GP_gemm_B_trellis, 1);
            graph->record_param(hk, GP_gemm_C, 2);
            graph->record_param(hk, GP_gemm_B_suh, 3);
            graph->record_param(hk, GP_gemm_A_had, 4);
            graph->record_param(hk, GP_gemm_B_svh, 5);
            graph->record_param(hk, GP_end, 0);
        }
    }
    return true;
#else
    (void) A; (void) B; (void) C; (void) size_m; (void) size_k; (void) size_n;
    (void) K; (void) half_k; (void) cb; (void) c_fp32; (void) suh; (void) svh;
    (void) device; (void) stream; (void) graph;
    return false;
#endif
}
