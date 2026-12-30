#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "../graph.cuh"
#include "exl3_moe_coop.cuh"

// Non-cooperative, FP32-exact streaming decode GEMV for integer K = 1..8 mul1 tensors.
// Zero activation quantization: exploits mul1's affine byte-sum structure directly in fp32
// via the IEEE-754 0x4B000000u bit-hack (dp4a.u32.u32(w * M, 0x01010101u, 0x4B000000u) ->
// __uint_as_float - 8389118.0f, zero I2F). Uses 4-tile register-streaming for K = 1..4
// (zero SMEM weight staging, 100% immediate shifts) and 3-word cp.async SMEM staging for
// K = 5..8, with 128-column block granularity (works for any size_n % 128 == 0).
// Env: EXL3_FP32_GEMV=0 disables this path; 1 (default) handles all eligible calls that
// exl3_gemv_int8 declines (K > max_k, 128-mod-256 widths, EXL3_INT8_GEMV=0, all m=1 exl3_mgemm,
// single-slot MoE K = 5..8) and goes ahead of exl3_gemv_int8 at m = 1 where it is the faster
// kernel for the architecture, K and shape (exl3_gemv_fp32_first); 2 always goes ahead of
// exl3_gemv_int8 at m = 1.

bool exl3_gemv_fp32_enabled();
bool exl3_gemv_fp32_is_forced();
bool exl3_gemv_fp32_first(int device, int K, int size_k, int size_n);

struct GemvFp32Candidate
{
    void* kernel = nullptr;
    int grid = 0;
    int block_dim = 0;
    size_t smem = 0;
    int* ws = nullptr;
    int ksplit = 0;
    bool is_rtc = true;
};

bool exl3_gemv_fp32_get_candidate
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    bool has_suh,
    bool has_svh,
    int device,
    GemvFp32Candidate* out
);

void exl3_gemv_fp32_launch_tuned
(
    void* kernel,
    int grid,
    int block_dim,
    size_t smem,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int size_k,
    int size_n,
    int device,
    cudaStream_t stream,
    Graph* graph
);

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

// Fused sliced mgemm + GDN causal conv1d + SiLU epilogue (mul1, c_fp32=true, M=1 for K=1..8,
// M=2..4 for K=5..8). Slices with conv_col_off_list[mat_idx] >= 0 run depthwise conv1d + SiLU +
// conv_state update directly after the output Hadamard transform into conv_out (skipping s.qkv
// HBM traffic and the separate conv1d launch); slices with < 0 (z) write fp32 output normally.
bool exl3_mgemm_fp32_conv1d_try_launch
(
    const half* A_ptr,
    const uintptr_t* B_ptr_ptr,
    void* C_ptr,
    const uintptr_t* suh_ptr_ptr,
    const uintptr_t* svh_ptr_ptr,
    const int* size_n_list_ptr,
    void** c_list_ptr,
    const int* n_stride_list_ptr,
    const int* had_src_list_ptr,
    const int* conv_col_off_list_ptr,
    void* conv_state_ptr,
    const int* conv_slots_ptr,
    const void* conv_weight_ptr,
    const void* conv_bias_ptr,
    void* conv_out_ptr,
    int conv_dim,
    int conv_state_size,
    int conv_K,
    int conv_bsz,
    bool conv_history,
    int size_m,
    int size_k,
    int size_n,
    int bszm_in,
    int bszm_out,
    int K,
    bool half_k,
    int cb,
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
