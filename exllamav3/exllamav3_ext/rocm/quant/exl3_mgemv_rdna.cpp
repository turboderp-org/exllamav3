// =============================================================================
// Pure-C++ RDNA multi-matrix (expert-batched) GEMV host dispatch (hipRTC)
// =============================================================================
// Kernels live in rtc_kernels/exl3_mgemv_rdna.cuh (backed by rtc_headers/rtc_gemv_rdna_core.cuh).

#include <cuda_fp16.h>
#include "../../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include "../../rtc_kernel.h"
#include "../../util.h"
#include "../../graph.cuh"
#include "exl3_mgemv_rdna.cuh"
#include "exl3_gemv_multirow_rdna.cuh"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

#define EXL3_MGEMV_WARPS 8

static bool exl3_mgemv_enabled()
{
    const char* env = std::getenv("EXL3_MGEMV");
    if (!env) return true;
    return atoi(env) != 0;
}

static Exl3MgemvParams* exl3_mgemv_param_block(int device, bool allow_alloc)
{
    static std::mutex mtx;
    static Exl3MgemvParams* blocks[64] = {};
    if (device < 0 || device >= 64) return nullptr;
    std::lock_guard<std::mutex> lock(mtx);
    if (!blocks[device] && allow_alloc)
    {
        void* p = nullptr;
        if (cudaMalloc(&p, sizeof(Exl3MgemvParams)) != cudaSuccess)
        {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (cudaMemset(p, 0, sizeof(Exl3MgemvParams)) != cudaSuccess)
        {
            (void) cudaGetLastError();
            cudaFree(p);
            return nullptr;
        }
        blocks[device] = (Exl3MgemvParams*) p;
    }
    return blocks[device];
}

static void exl3_mgemv_record_sites(Graph* graph, void* k)
{
    graph->record_param(k, GP_mgemm_A, 0);
    graph->record_param(k, GP_mgemm_C, 1);
    graph->record_param(k, GP_mgemm_indices, 2);
    graph->record_param(k, GP_mgemm_weights, 3);
    graph->record_param(k, GP_end, 0);
}

bool exl3_mgemv_try_launch
(
    const half* A_ptr,
    const uintptr_t* B_ptr_ptr,
    void* C_ptr,
    const uintptr_t* suh_ptr_ptr,
    half* A_had_ptr,
    const uintptr_t* svh_ptr_ptr,
    const int64_t* indices_ptr,
    const half* weights_ptr,
    int size_m,
    int size_k,
    int size_n,
    int K,
    int cb,
    bool c_fp32,
    int bszm_in,
    int bszm_out,
    int min_index,
    int max_index,
    int num_tokens,
    const int* size_n_list,
    void** c_list,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    if (size_m != 1) return false;
    if (K < 1 || K > 8) return false;
    if (size_k % 128 || size_n % 128) return false;
    if ((size_n_list != nullptr) != (c_list != nullptr)) return false;
    if (size_n_list && (weights_ptr || num_tokens != 1 || min_index >= 0)) return false;
    if (num_tokens > 1 && min_index >= 0) return false;
    if (!exl3_mgemv_enabled()) return false;

    int bszm = MAX(bszm_in, bszm_out);
    if (bszm < 1 || bszm > 128) return false;
    if (num_tokens < 1) return false;

    Exl3MgemvParams* pb = exl3_mgemv_param_block(device, graph == nullptr);
    if (!pb) return false;
    if (!graph) exl3_gemv_multirow_prewarm(device);

    (void) A_had_ptr;

    const int n_segs = size_n / 128;
    const bool fuse_out = exl3_gemv_fuse_out_enabled()
        && bszm * n_segs <= EXL3_MGEMV_SEG_COUNTERS
        && n_segs <= EXL3_MGEMV_RED_COUNTERS;
    int fuse_out_i = fuse_out ? 1 : 0;

    // 1. GEMV with fused input rotation prologue (and optional fused output epilogue)
    {
        int n_tiles = size_n / 16;
        bool splitk = exl3_gemv_splitk_enabled() && n_tiles <= EXL3_GEMV_SPLITK_MAX_TILES;
        int lds_core = exl3_gemv_core_mode();

        int warps = splitk ? exl3_gemv_splitk_warps(size_k / 16, n_tiles, bszm)
                           : EXL3_MGEMV_WARPS;
        int tpb = splitk ? exl3_gemv_tiles_tpb(lds_core, device, n_tiles, bszm, warps) : 1;

        int grid_x = splitk ? (n_tiles / tpb) : CEIL_DIVIDE(n_tiles, warps);
        size_t smem = exl3_gemv_smem_bytes_fused(lds_core, warps, splitk, size_k);

        char key[96];
        snprintf(key, sizeof(key), "exl3_mgemv_rdna_%s_b%d_f%d_cb%d_w%d",
                 splitk ? "sk" : "sw", K, c_fp32 ? 1 : 0, cb, warps);
        auto kern = rtc_get_or_compile(
            device,
            key,
            {"rtc_kernels/exl3_mgemv_rdna.cuh"},
            splitk ? "exl3_mgemv_dot_splitk_rtc" : "exl3_mgemv_dot_rtc",
            {
                {"KERNEL_KIND", splitk ? "1" : "0"},
                {"K_BITS",      std::to_string(K)},
                {"K_C_FP32",    c_fp32 ? "1" : "0"},
                {"K_CB",        std::to_string(cb)},
                {"K_WARPS",     std::to_string(warps)},
            },
            {},
            warps * 32, 1, 1,
            0
        );

        void* args_sk[] = {
            &A_ptr, &C_ptr, &indices_ptr, &weights_ptr, &pb, &B_ptr_ptr, &suh_ptr_ptr,
            &size_k, &size_n, &bszm_in, &bszm, &min_index, &max_index,
            &size_n_list, &c_list, &svh_ptr_ptr, &num_tokens, &lds_core, &fuse_out_i, &tpb
        };
        kern->launch(grid_x, bszm, 1, args_sk, stream, (int) smem);
        if (graph) exl3_mgemv_record_sites(graph, kern->handle());
    }

    if (fuse_out) return true;

    // 2. Output rotation (+ routing weight) -- fallback form
    {
        int n_warps = size_n / 128;
        int blocks = CEIL_DIVIDE(bszm * n_warps * 32, 256);
        auto out_k = rtc_get_or_compile(
            device,
            c_fp32 ? "exl3_mgemv_had_out_f32" : "exl3_mgemv_had_out_f16",
            {"rtc_kernels/exl3_mgemv_rdna.cuh"},
            "exl3_mgemv_had_out_rtc",
            {
                {"KERNEL_KIND", "2"},
                {"K_C_FP32",    c_fp32 ? "1" : "0"},
            },
            {},
            256, 1, 1,
            0
        );
        void* out_args[] = { &pb, &svh_ptr_ptr, &size_n, &bszm, &min_index, &max_index, &size_n_list, &c_list };
        out_k->launch(blocks, 1, 1, out_args, stream);
    }

    // 3. Weighted-sum epilogue -- fallback form
    if (weights_ptr)
    {
        int blocks = CEIL_DIVIDE(size_n, 256);
        auto red_k = rtc_get_or_compile(
            device,
            c_fp32 ? "exl3_mgemv_reduce_f32" : "exl3_mgemv_reduce_f16",
            {"rtc_kernels/exl3_mgemv_rdna.cuh"},
            "exl3_mgemv_reduce_rtc",
            {
                {"KERNEL_KIND", "3"},
                {"K_C_FP32",    c_fp32 ? "1" : "0"},
            },
            {},
            256, 1, 1,
            0
        );
        void* red_args[] = { &pb, &size_n, &num_tokens, &bszm, &min_index, &max_index };
        red_k->launch(blocks, 1, 1, red_args, stream);
    }

    return true;
}
