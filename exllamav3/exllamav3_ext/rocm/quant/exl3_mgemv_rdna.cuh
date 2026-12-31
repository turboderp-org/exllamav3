#pragma once

// =============================================================================
// Multi-matrix & single-matrix GEMV for RDNA -- pure-C++ host interface
// =============================================================================
//
// See exl3_mgemv_rdna.cpp, exl3_gemv_rdna.cpp, and rtc_headers/rtc_gemv_rdna_core.cuh.

#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

class Graph;

// Shared LDS / core-mode constants (must match rtc_headers/rtc_gemv_rdna_core.cuh)
#define EXL3_GEMV_SH_STRIDE         18
#define EXL3_GEMV_SH_QUANT_U16      (16 * 8)
#define EXL3_GEMV_CORE_DIRECT       0
#define EXL3_GEMV_CORE_LDS          1
#define EXL3_GEMV_CORE_TILES        2
#define EXL3_GEMV_TILES_TMAX        2
#define EXL3_GEMV_SPLITK_MAX_TILES  2048

static inline size_t exl3_gemv_smem_bytes(int warps_per_block)
{
    return (size_t) warps_per_block *
           (16 * EXL3_GEMV_SH_STRIDE * sizeof(uint16_t) +
            EXL3_GEMV_SH_QUANT_U16 * sizeof(uint16_t));
}

static inline size_t exl3_gemv_smem_bytes_lds_b(int core, int warps_per_block)
{
    return core == EXL3_GEMV_CORE_LDS ? exl3_gemv_smem_bytes(warps_per_block) : 0;
}

static inline size_t exl3_gemv_smem_bytes_splitk(int core, int warps_per_block)
{
    return exl3_gemv_smem_bytes_lds_b(core, warps_per_block) +
           (size_t) warps_per_block * 16 * EXL3_GEMV_TILES_TMAX * sizeof(float);
}

static inline size_t exl3_gemv_smem_bytes_fused(int core, int warps_per_block, bool splitk, int size_k)
{
    size_t base = splitk ? exl3_gemv_smem_bytes_splitk(core, warps_per_block)
                         : exl3_gemv_smem_bytes_lds_b(core, warps_per_block);
    return base + (size_t) size_k * sizeof(uint16_t);
}

// Device-side parameter blocks (ABI-identical to RtcExl3MgemvParams / RtcExl3GemvGraphParams).
#define EXL3_MGEMV_SEG_COUNTERS (128 * 256)
#define EXL3_MGEMV_RED_COUNTERS 1024
struct Exl3MgemvParams
{
    void* C;
    const int64_t* indices;
    const half* weights;
    int seg_counters[EXL3_MGEMV_SEG_COUNTERS];
    int red_counters[EXL3_MGEMV_RED_COUNTERS];
};

#define EXL3_GEMV_SEG_COUNTERS 1024
struct Exl3GemvGraphParams
{
    const uint16_t* B;
    void* C;
    half* A_had;
    const half* svh;
    int seg_counters[EXL3_GEMV_SEG_COUNTERS];
};

bool exl3_gemv_graph_try_launch
(
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int size_m,
    int size_k,
    int size_n,
    int K,
    int cb,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
);

// Switches & heuristics defined in exl3_gemv_rdna.cpp
bool exl3_gemv_splitk_enabled();
bool exl3_gemv_fuse_out_enabled();
bool exl3_gemv_lds_core();
int exl3_gemv_core_mode();
int exl3_gemv_tiles_tpb(int core, int device, int n_tiles, int bszm, int warps);
int exl3_gemv_splitk_warps(int k_tiles, int n_tiles, int bszm);

static inline bool exl3_gemv_rdna_pays(int size_k, int size_n)
{
    (void) size_k;
    (void) size_n;
    return true;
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
);
