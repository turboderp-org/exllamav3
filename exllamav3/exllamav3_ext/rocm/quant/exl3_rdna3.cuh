#pragma once

// EXL3 split-K small-m matmul for AMD RDNA3/RDNA4 (gfx11/gfx12, wave32), compiled via hipRTC
// from rtc_kernels/exl3_rdna3.cuh. Adapted from PR #547 / exllamav3-rocm (MIT).
//
// Dispatched by exl3_gemm ahead of the RDNA GEMVs on gfx11 and gfx12 by default (return code 94).
// EXL3_RDNA3_GEMM=0 disables it. Other architectures never take it.

#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define EXL3_RDNA3_NT 8
#define EXL3_RDNA3_THREADS (EXL3_RDNA3_NT * 32)
#define EXL3_RDNA3_WS_BYTES (16ull << 20)
#define EXL3_RDNA3_MAX_COUNTERS (1 << 16)
#define EXL3_RDNA3_XH_BYTES (4ull << 20)
#define EXL3_RDNA3_XCS_FLOATS (1 << 16)

class Graph;

bool exl3_rdna3_enabled(int device);
void exl3_rdna3_prepare(int device);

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
);
