#pragma once

#include <cuda_fp16.h>
#include <stdint.h>
#include "../arch.cuh"

// Shape table and runtime-compiled (NVRTC / hipRTC) kernel registry for EXL3 GEMM, MGEMM, and
// Split-K GEMM (rtc_kernels/exl3_gemm.cuh).
//
// Shape macros and exl3_gemm_smem_bytes() remain shared with exl3_gemm_inner.cuh and
// exl3_moe_kernel.cuh (until Tier 1c ports MoE to RTC).

class RTCKernel;

// Thread count of one row group of the GEMM block (blockDim is this times TILESIZE_K / 16)
#define EXL3_GEMM_BASE_THREADS 256

// Dynamic shared memory the kernel instantiations are compiled against: the static_asserts in the
// inner kernels must accept every shape in the table below. What a launch actually requests is
// the per-device value (DevCtx::get_smem_request), which is this capped by the device's limit
#define SMEM_MAX EXL3_SMEM_MAX_DEFAULT

// Max slots for MGEMM expert-range filtering (matches static v_indices[128] in exl3_gemm.cuh)
#define MAX_INDICES 128

int select_gemm_shape(int cc, int size_m, int size_k, int size_n, int bits, bool multi, int bszm_in = 1, int bszm_out = 1);
int exl3_gemm_num_kernel_shapes();
bool exl3_gemm_rate_supported(int K, int cb, bool half_k = false);
bool exl3_gemm_shape_compat(int shape_idx, int size_m, int size_k, int size_n, int bits, bool half_k = false);
// Dynamic shared memory (bytes) a (shape, bitrate) instantiation requests at launch
int exl3_gemm_shape_smem(int shape_idx, int bits, bool half_k);
// Throws if the shape does not fit the current device; for paths that bypass shape_compat
void exl3_gemm_check_smem(int shape_idx, int bits, bool half_k, const char* who);

// Template / arg macros retained for exl3_gemm_inner.cuh, exl3_gemv_kernel.cuh, and exl3_moe_kernel.cuh
#define EXL3_GEMM_T_ARGS \
    const int bits, \
    const bool half_k, \
    const bool c_fp32, \
    const int cb, \
    const int TILESIZE_M, \
    const int TILESIZE_K, \
    const int TILESIZE_N, \
    const int SH_STAGES, \
    const int FRAG_STAGES

#define EXL3_GEMM_ARGS \
    const half* __restrict__  A, \
    const uint16_t* __restrict__ B, \
    void* __restrict__ C, \
    const int size_m, \
    const int size_k, \
    const int size_n, \
    int* __restrict__ locks, \
    const half* __restrict__ suh, \
    half* __restrict__ A_had, \
    const half* __restrict__ svh

// Shape table: TILESIZE_M, TILESIZE_K, TILESIZE_N, SH_STAGES, FRAG_STAGES. EXL3_GEMM_FOREACH_SHAPE(X, ...)
// expands X(shape_idx, ...) once per shape, in index order; the parallel tables are indexed by shape
// with an unused slot 0.
#if defined(USE_ROCM)

#define EXL3_GEMM_SHAPE_1     16,     16,    128,     4,     3
#define EXL3_GEMM_SHAPE_2     16,     16,    256,     3,     3
#define EXL3_GEMM_SHAPE_3     16,     16,    384,     3,     3
#define EXL3_GEMM_SHAPE_4     16,     16,    512,     3,     3

#define EXL3_GEMM_TILESIZE_M  0, 16, 16, 16, 16
#define EXL3_GEMM_TILESIZE_K  0, 16, 16, 16, 16
#define EXL3_GEMM_TILESIZE_N  0, 128, 256, 384, 512
#define EXL3_GEMM_BLOCKDIM    0, 256, 256, 256, 256

#define EXL3_GEMM_NUM_SHAPES 4
#define EXL3_GEMM_FOREACH_SHAPE(X, ...) \
    X(1, __VA_ARGS__) X(2, __VA_ARGS__) X(3, __VA_ARGS__) X(4, __VA_ARGS__)

#define EXL3_GEMM_SH_B_DQ_STRIDE 18

#else

#define EXL3_GEMM_SHAPE_1     16,     16,    128,     6,     5
#define EXL3_GEMM_SHAPE_2     16,     32,    128,     4,     3
#define EXL3_GEMM_SHAPE_3     16,     32,    256,     4,     3
#define EXL3_GEMM_SHAPE_4     16,     16,    512,     4,     3
#define EXL3_GEMM_SHAPE_5     32,     32,    128,     3,     3
#define EXL3_GEMM_SHAPE_6     48,     32,    128,     3,     3
#define EXL3_GEMM_SHAPE_7     64,     32,    128,     3,     3
#define EXL3_GEMM_SHAPE_8     32,     32,    256,     3,     2
#define EXL3_GEMM_SHAPE_9    128,     16,    128,     3,     2

#define EXL3_GEMM_TILESIZE_M  0, 16, 16, 16, 16, 32, 48, 64, 32, 128
#define EXL3_GEMM_TILESIZE_K  0, 16, 32, 32, 16, 32, 32, 32, 32, 16
#define EXL3_GEMM_TILESIZE_N  0, 128, 128, 256, 512, 128, 128, 128, 256, 128
#define EXL3_GEMM_BLOCKDIM    0, 256, 512, 512, 256, 512, 512, 512, 512, 256

#define EXL3_GEMM_NUM_SHAPES 9
#define EXL3_GEMM_FOREACH_SHAPE(X, ...) \
    X(1, __VA_ARGS__) X(2, __VA_ARGS__) X(3, __VA_ARGS__) X(4, __VA_ARGS__) \
    X(5, __VA_ARGS__) X(6, __VA_ARGS__) X(7, __VA_ARGS__) \
    X(8, __VA_ARGS__) X(9, __VA_ARGS__)

// Non-cooperative Split-K M <= 16 shapes (rtc_kernels/exl3_gemm_splitk.cuh).
// Tagged starting at EXL3_SPLITK_TAG_BASE + 1 (101..103) in CoopKernelAutotuner and force_shape_idx.
#define EXL3_SPLITK_TAG_BASE 100
#define EXL3_SPLITK_NUM_SHAPES 3
#define EXL3_SPLITK_TILESIZE_N 0, 128, 256, 256
#define EXL3_SPLITK_BLOCKDIM   0, 128, 128, 256

__host__ __device__ constexpr int exl3_splitk_smem_bytes(
    int tilesize_n, int kstep, int sh_stages, int bits, bool half_k)
{
    int tile_u16 = 16 * bits + (half_k ? 8 : 0);
    int tile_int4 = tile_u16 / 8;
    int tileblocks_n = tilesize_n / 16;
    int stage_int4 = kstep * tileblocks_n * tile_int4;
    int sh_a_bytes = 2 * 16 * 128 * (int) sizeof(half);   // 8,192 B (double-buffered 16x128 half)
    int sh_b_bytes = sh_stages * stage_int4 * 16;
    int main_bytes = sh_a_bytes + sh_b_bytes;
    int epi_bytes = 16 * tilesize_n * (int) sizeof(float);
    return main_bytes > epi_bytes ? main_bytes : epi_bytes;
}

__host__ __device__ constexpr int exl3_splitk_stages_for_shape(int sk_idx, int bits)
{
    return (sk_idx == 1) ? 3 : (bits <= 4 ? 3 : 2);
}

__host__ __device__ constexpr int exl3_splitk_smem_bytes_for_shape(int sk_idx, int bits, bool half_k)
{
    int tn = (sk_idx == 1) ? 128 : 256;
    return exl3_splitk_smem_bytes(tn, 4, exl3_splitk_stages_for_shape(sk_idx, bits), bits, half_k);
}

#endif

__host__ __device__ constexpr int exl3_gemm_smem_bytes(
    int tilesize_m, int tilesize_k, int tilesize_n, int sh_stages, int frag_stages,
    int bits, bool half_k, bool shmem_out_had)
{
    (void) frag_stages;
    int tileblocks_m = tilesize_m / 16;
    int tileblocks_k = tilesize_k / 16;
    int tileblocks_n = tilesize_n / 16;
    int tile_u16 = 16 * bits + (half_k ? 8 : 0);
    int sh_b_stage_size = tileblocks_k * tileblocks_n * tile_u16;
    int sh_c_had = shmem_out_had ? tilesize_n * tilesize_m : 0;
#if defined(USE_ROCM)
    (void) tileblocks_m;
    int frags_n_per_warp = tileblocks_n / (EXL3_GEMM_BASE_THREADS / 32);
    int sh_a_stage_size = tilesize_m * (tilesize_k + 8);
    int sh_b_dq_size = (EXL3_GEMM_BASE_THREADS / 32) * tileblocks_k * 16 * EXL3_GEMM_SH_B_DQ_STRIDE;
    int sh_c_reduce = tileblocks_k > 1 ? 8 * EXL3_GEMM_BASE_THREADS * frags_n_per_warp : 0;
    int sh_c_size = sh_c_reduce > sh_c_had ? sh_c_reduce : sh_c_had;
    return sh_stages * (2 * sh_a_stage_size + 2 * sh_b_stage_size) + 2 * sh_b_dq_size + 4 * sh_c_size;
#else
    int frags_n_per_warp = 2 * tileblocks_n / 8;
    int sh_a_stage_size = tilesize_m * tilesize_k;
    int sh_c_size = 4 * EXL3_GEMM_BASE_THREADS * frags_n_per_warp * tileblocks_m;
    if (sh_c_had > sh_c_size) sh_c_size = sh_c_had;
    return sh_stages * (2 * sh_a_stage_size + 2 * sh_b_stage_size) + 4 * sh_c_size;
#endif
}

#define EXL3_GEMM_SMEM_FOR_SHAPE(_shape, _bits, _half, _had) \
    exl3_gemm_smem_bytes(_shape, _bits, _half, _had)
#define EXL3_GEMM_SMEM_CASE(S, _bits, _half, _had) \
    case S: return EXL3_GEMM_SMEM_FOR_SHAPE(EXL3_GEMM_SHAPE_##S, _bits, _half, _had);

__host__ __device__ constexpr int exl3_gemm_smem_bytes_for_shape(
    int shape_idx, int bits, bool half_k, bool shmem_out_had)
{
    switch (shape_idx)
    {
        EXL3_GEMM_FOREACH_SHAPE(EXL3_GEMM_SMEM_CASE, bits, half_k, shmem_out_had)
        default: return 0;
    }
}

const RTCKernel* select_exl3_gemm_kernel
(
    int device,
    int cc,
    int size_m,
    int size_k,
    int size_n,
    int bits,
    bool c_fp32,
    int force_shape_idx,
    int* out_block_dim,
    int* out_shape_idx,
    int* out_num_sms,
    int cb,
    bool half_k = false
);

const RTCKernel* select_exl3_mgemm_kernel
(
    int device,
    int cc,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool c_fp32,
    int force_shape_idx,
    int* out_block_dim,
    int* out_shape_idx,
    int* out_num_sms,
    int cb,
    int bszm_in,
    int bszm_out,
    bool half_k = false
);

const RTCKernel* get_gemm_kernel_ptr(int device, int K, int shape_idx, bool c_fp32, int cb, bool half_k = false);
const RTCKernel* get_mgemm_kernel_ptr(int device, int K, int shape_idx, bool c_fp32, int cb, bool half_k = false);
#if !defined(USE_ROCM)
const RTCKernel* get_splitk_kernel_ptr(int device, int K, int sk_idx, bool c_fp32, int cb, bool half_k = false);
int exl3_splitk_shape_smem(int sk_idx, int K, bool half_k);
extern int exl3_splitk_tilesize_n[];
extern int exl3_splitk_blockdim[];
#endif
