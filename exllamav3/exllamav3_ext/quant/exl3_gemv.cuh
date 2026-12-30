#pragma once

#include <ATen/Tensor.h>
#include <cuda_runtime.h>

// QTIP-style small-m GEMV path (CUDA: runtime-compiled via rtc_kernels/exl3_gemv.cuh;
// ROCm: RDNA fdot2 kernel in rocm/quant/exl3_gemv_rdna.cu). Dispatched from exl3_gemm when
// eligible; also exposed directly for testing. Same kernel arguments as exl3_gemm_kernel,
// so graph recording/patching is identical.

// Try to dispatch a GEMM call to the GEMV kernel. Returns false (launching nothing) if the
// call is not eligible. On success *launched_kernel receives the graph-recordable kernel handle
// (CUfunction for RTC kernels, host function pointer otherwise). `force` bypasses the shape
// heuristic but not the hard constraints.
bool exl3_gemv_try_launch
(
    void** kernel_args,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    bool has_su_sv,
    int device,
    cudaStream_t stream,
    void** launched_kernel,
    bool force
);

// True when EXL3_GEMV >= 2 (explicit test override that forces the GEMV path ahead of autotuning)
bool exl3_gemv_is_forced();

// Populate a cooperative GEMV candidate (kernel, block_dim, grid, is_rtc) for CoopKernelAutotuner
// when eligible (EXL3_GEMV != 0 and hard constraints satisfied). Returns false if ineligible.
bool exl3_gemv_get_candidate
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    bool has_su_sv,
    int device,
    void** out_kernel,
    int* out_block_dim,
    int* out_grid,
    bool* out_is_rtc = nullptr
);

// Direct entry point (testing): errors if the call is not hard-eligible
void exl3_gemv
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    bool mcg,
    bool mul1
);
