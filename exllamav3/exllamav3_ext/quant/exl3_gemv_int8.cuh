#pragma once

#include <ATen/Tensor.h>
#include <cuda_runtime.h>

#include "../graph.cuh"

// Fused int8-activation GEMV for mul1 (cb 2) tensors: single launch covering input Hadamard,
// activation quantization, dp4a GEMV and output Hadamard, compiled at runtime via NVRTC/hipRTC
// from rtc_kernels/exl3_gemv_int8.cuh.
// EXL3_INT8_GEMV=2 (default on CUDA) is the plain int8 mode (competes inside CoopKernelAutotuner
// at m == 1), =1 the error-feedback residual mode (~15-16 bit effective activation precision),
// =0 disables the path, =3 forces plain int8 ahead of the autotuner at m == 1.

int exl3_gemv_int8_mode();
bool exl3_gemv_int8_enabled();
bool exl3_gemv_int8_is_forced();

// Highest K the int8 path accepts on `device` (per-arch, EXL3_INT8_GEMV_MAX_K override). Also
// bound to Python so the mgemm fusion heuristic can mirror the gate
int exl3_gemv_int8_max_k(int device);

struct GemvInt8Candidate
{
    void* kernel = nullptr;
    int grid = 0;
    int block_dim = 0;
    size_t smem = 0;
    int* ws_ptr = nullptr;
    int tag = 0;            // 95 = sq (non_coop), 96 = coop
    bool non_coop = false;
    bool lossy = false;     // true for plain int8 (mode >= 2), false for residual (mode == 1)
    bool is_rtc = true;
};

bool exl3_gemv_int8_get_candidate
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    bool mul1,
    bool c_fp32,
    bool has_had,
    int device,
    GemvInt8Candidate* out
);

// Explicit variant query for test harness / backend registry (force_coop=false -> sq, true -> coop)
bool exl3_gemv_int8_get_variant
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    bool mul1,
    bool c_fp32,
    bool has_had,
    bool force_coop,
    bool residual,
    int device,
    GemvInt8Candidate* out
);

void exl3_gemv_int8_launch_tuned
(
    void* kernel,
    int grid,
    int block_dim,
    size_t smem,
    int tag,
    bool non_coop,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_m,
    int size_k,
    int size_n,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int device,
    cudaStream_t stream,
    Graph* graph
);

// Returns true if the operation was handled (false -> caller should fall through to the regular kernel)
bool exl3_gemv_int8
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    cudaStream_t stream,
    Graph* graph
);
