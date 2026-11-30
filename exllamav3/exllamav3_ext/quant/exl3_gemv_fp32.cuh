#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "../graph.cuh"
#include "exl3_moe_coop.cuh"

// Non-cooperative, FP32-exact streaming decode GEMV for high-bit (K = 7, 8) mul1 tensors.
// Zero activation quantization: exploits mul1's affine byte-sum structure directly in fp32
// (fmaf(a, (float)__dp4a(w * M, 0x01010101u, 0u), acc)), with 3-word modulo-free extraction
// and 128-column block granularity (works for any size_n % 128 == 0).
// Env: EXL3_FP32_GEMV=0 disables this path (default: 1).

bool exl3_gemv_fp32_enabled();

bool exl3_gemv_fp32_try_launch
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
    bool half_k,
    int cb,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
);

bool exl3_mgemm_fp32_try_launch
(
    const half* A_ptr,
    const uintptr_t* B_ptr_ptr,
    void* C_ptr,
    const uintptr_t* suh_ptr_ptr,
    const uintptr_t* svh_ptr_ptr,
    const int64_t* indices_ptr,
    const half* weights_ptr,
    const int* size_n_list_ptr,
    void** c_list_ptr,
    const int* n_stride_list_ptr,
    const int* had_src_list_ptr,
    int size_m,
    int size_k,
    int size_n,
    int bszm_in,
    int bszm_out,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
);

bool exl3_moe_coop_fp32_try_launch
(
    const MoeCoopParams& p,
    float K_gu,
    float K_d,
    int cb,
    int device,
    cudaStream_t stream
);
