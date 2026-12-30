// =============================================================================
// wmma_gemm.cuh -- WMMA GEMM backend for hgemm on RDNA3 / RDNA3.5 (hipRTC)
// =============================================================================
//
// ROCm-only. Wraps the MIT-licensed rocm_wmma_gemm kernels (Copyright (c) 2024 Adel Johar,
// ported to self-contained hipRTC in rtc_kernels/wmma_gemm_rdna.cuh; see LICENSE under
// rocm/vendor/rocm_wmma_gemm/) as a faster backend for hgemm / hgemm_recon:
// A[M,K] fp16 row-major, B[K,N] fp16 row-major, C[M,N] fp32 or fp16 row-major, fp32 accumulation.
//
// Selection (wmma_gemm.cpp): runtime gcnArchName -> per-arch table (wmma_gemm_table.cuh)
// built from the library's tuned configs plus local tuning, then the library's own
// rule -- exact (M,N,K) hit, else the entries with the closest K, then the closest (M,N)
// by squared distance. The chosen entry's route flags decide whether the call runs here
// or on hipBLAS for its output dtype. Tables: gfx1151 (library + local tuning), gfx1100/gfx1101
// (library only: fp32 output, m >= 512). Anything else (gfx1200/1201, gfx1150, ...) has no
// table and stays on hipBLAS.
// =============================================================================

#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

// Must agree with the arch bits in wmma_gemm_table.cuh and wmma_arch_bit() in wmma_gemm.cpp.
#define EXL3_WMMA_ARCH_GFX1151 1
#define EXL3_WMMA_ARCH_GFX1100 2

struct Exl3WmmaCfg
{
    int warps_m, warps_n, warp_tile_m, warp_tile_n, k_slices, single_buffer, swizzle, bits;
    int arch_mask;
};

struct Exl3WmmaEntry
{
    int m, n, k;
    int cfg;
    int route;      // 1: route fp32 output, 2: route fp16 output (shapes where WMMA wins)
};

struct Exl3WmmaTable
{
    int arch_bit;
    const Exl3WmmaEntry* entries;
    int count;
    int min_m;      // > 0 for tables without local tuning
};

// Entry point used by hgemm_gemmex_impl (hgemm.cpp). Returns false, having
// launched nothing, whenever the call is not covered; the caller then uses hipBLAS.
// Once compiled into the C++ RTC cache, zero allocation and zero host sync (graph-safe).
bool wmma_gemm_try
(
    const void* a_ptr,
    const void* b_ptr,
    void* c_ptr,
    bool output_fp32,
    int size_m,
    int size_k,
    int size_n,
    int64_t c_stride_m,
    int device,
    cudaStream_t stream
);
