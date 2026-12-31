// Runtime-compiled ROCm RDNA single-matrix GEMV kernels (m == 1, plain & graph-captured).
//
// Compile-time defines:
//   KERNEL_KIND == 0: exl3_gemv_rdna_had_in_rtc       ()
//   KERNEL_KIND == 1: exl3_gemv_rdna_had_out_rtc      (K_C_FP32)
//   KERNEL_KIND == 2: exl3_gemv_dot_rtc               (K_BITS, K_C_FP32, K_CB, K_WARPS)
//   KERNEL_KIND == 3: exl3_gemv_dot_splitk_rtc        (K_BITS, K_C_FP32, K_CB, K_WARPS)
//   KERNEL_KIND == 4: exl3_gemv_graph_dot_rtc         (K_BITS, K_C_FP32, K_CB, K_WARPS)
//   KERNEL_KIND == 5: exl3_gemv_graph_dot_splitk_rtc  (K_BITS, K_C_FP32, K_CB, K_WARPS)
//   KERNEL_KIND == 6: exl3_gemv_graph_had_out_rtc     (K_C_FP32)

#include "rtc_gemv_rdna_core.cuh"

#ifndef KERNEL_KIND
    #define KERNEL_KIND 0
#endif

#if RTC_ROCM

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(256)
void exl3_gemv_rdna_had_in_rtc
(
    const rtc_half* __restrict__ input,
    rtc_half* __restrict__ output,
    const rtc_half* __restrict__ scales,
    const int size
)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int total_warps = size / 128;
    if (warp_id < total_warps)
    {
        int offset = warp_id * 128;
        rtc_had_hf_r_128_inner<true, false>(input + offset, output + offset, scales + offset, 0.088388347648f);
    }
}

#elif KERNEL_KIND == 1

#ifndef K_C_FP32
    #define K_C_FP32 0
#endif

extern "C" __global__ __launch_bounds__(256)
void exl3_gemv_rdna_had_out_rtc
(
    void* __restrict__ io,
    const rtc_half* __restrict__ scales,
    const int size
)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int total_warps = size / 128;
    if (warp_id < total_warps)
    {
        int offset = warp_id * 128;
#if K_C_FP32
        rtc_had_ff_r_128_inner<false, true>(((const float*) io) + offset, ((float*) io) + offset, scales + offset, 0.088388347648f);
#else
        rtc_had_hf_r_128_inner<false, true>(((const rtc_half*) io) + offset, ((rtc_half*) io) + offset, scales + offset, 0.088388347648f);
#endif
    }
}

#elif KERNEL_KIND == 2

#ifndef K_BITS
    #define K_BITS 4
#endif
#ifndef K_C_FP32
    #define K_C_FP32 0
#endif
#ifndef K_CB
    #define K_CB 2
#endif
#ifndef K_WARPS
    #define K_WARPS 8
#endif

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_gemv_dot_rtc
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    void* __restrict__ C,
    const int size_k,
    const int size_n,
    const int core,
    const int tpb,
    const int kb_begin,
    const int kb_end,
    float* __restrict__ acc_buf,
    const int kslab_flags
)
{
    constexpr int bits = K_BITS;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int cb = K_CB;
    constexpr int WARPS_PER_BLOCK = K_WARPS;

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int n_tiles = size_n / 16;
    const bool pair = (tpb >= 2) && (core == RTC_EXL3_GEMV_CORE_TILES);
    const int tile_n = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * (pair ? 2 : 1);
    if (tile_n >= n_tiles) return;

    extern __shared__ char shared_mem[];
    constexpr int SH_STRIDE = RTC_EXL3_GEMV_SH_STRIDE;
    rtc_half* sh_b_dq = (rtc_half*) shared_mem;
    u16* sh_b_quant = (u16*) (sh_b_dq + WARPS_PER_BLOCK * 16 * SH_STRIDE);
    rtc_half* my_sh_b = sh_b_dq + warp_id * 16 * SH_STRIDE;
    u16* my_sh_b_quant = sh_b_quant + warp_id * RTC_EXL3_GEMV_SH_QUANT_U16;

    #define RTC_EXL3_GEMV_STORE(tn, v) \
        if (lane < 16) { \
            const int out_idx = (tn) * 16 + lane; \
            float val = (v); \
            if (kslab_flags & 1) \
                val += acc_buf ? acc_buf[out_idx] : ((const float*) C)[out_idx]; \
            if (kslab_flags & 2) { \
                if (acc_buf) acc_buf[out_idx] = val; \
                else ((float*) C)[out_idx] = val; \
            } else { \
                if constexpr (c_fp32) ((float*) C)[out_idx] = val; \
                else ((rtc_half*) C)[out_idx] = rtc_f_to_h(val); \
            } \
        }

    if (pair && tile_n + 1 < n_tiles)
    {
        float o[2];
        rtc_exl3_gemv_dot_tile_tiles<bits, cb, 1, false, rtc_exl3_tiles_u_single_t2<bits>(), 2>(
            A, 0, B, n_tiles, tile_n, lane, kb_begin, kb_end, o);
        RTC_EXL3_GEMV_STORE(tile_n, o[0])
        RTC_EXL3_GEMV_STORE(tile_n + 1, o[1])
        return;
    }

    float accum = rtc_exl3_gemv_dot_tile_sel<bits, cb, false, true>(
        core, A, B, size_k, n_tiles, tile_n, lane, my_sh_b, my_sh_b_quant, kb_begin, kb_end);

    RTC_EXL3_GEMV_STORE(tile_n, accum)
    #undef RTC_EXL3_GEMV_STORE
}

#elif KERNEL_KIND == 3

#ifndef K_BITS
    #define K_BITS 4
#endif
#ifndef K_C_FP32
    #define K_C_FP32 0
#endif
#ifndef K_CB
    #define K_CB 2
#endif
#ifndef K_WARPS
    #define K_WARPS 8
#endif

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_gemv_dot_splitk_rtc
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    void* __restrict__ C,
    const int size_k,
    const int size_n,
    const int core
)
{
    constexpr int bits = K_BITS;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int cb = K_CB;
    constexpr int WARPS_PER_BLOCK = K_WARPS;

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tile_n = blockIdx.x;
    const int n_tiles = size_n / 16;

    extern __shared__ char shared_mem[];
    constexpr int SH_STRIDE = RTC_EXL3_GEMV_SH_STRIDE;
    rtc_half* sh_b_dq = (rtc_half*) shared_mem;
    u16* sh_b_quant = (u16*) (sh_b_dq + WARPS_PER_BLOCK * 16 * SH_STRIDE);
    float* sh_red = (float*) (shared_mem + rtc_exl3_gemv_smem_bytes_lds_b(core, WARPS_PER_BLOCK));
    rtc_half* my_sh_b = sh_b_dq + warp_id * 16 * SH_STRIDE;
    u16* my_sh_b_quant = sh_b_quant + warp_id * RTC_EXL3_GEMV_SH_QUANT_U16;

    float accum = rtc_exl3_gemv_dot_tile_splitk<bits, cb, WARPS_PER_BLOCK>(
        A, B, size_k, n_tiles, tile_n, warp_id, lane, my_sh_b, my_sh_b_quant, sh_red, core);

    if (warp_id == 0 && lane < 16)
    {
        const int out_idx = tile_n * 16 + lane;
        if constexpr (c_fp32)
            ((float*) C)[out_idx] = accum;
        else
            ((rtc_half*) C)[out_idx] = rtc_f_to_h(accum);
    }
}

#elif KERNEL_KIND == 4

#ifndef K_BITS
    #define K_BITS 4
#endif
#ifndef K_C_FP32
    #define K_C_FP32 0
#endif
#ifndef K_CB
    #define K_CB 2
#endif
#ifndef K_WARPS
    #define K_WARPS 8
#endif

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_gemv_graph_dot_rtc
(
    const rtc_half* __restrict__ A,        // 0: GP_gemm_A
    const u16* __restrict__ B,             // 1: GP_gemm_B_trellis
    void* __restrict__ C,                  // 2: GP_gemm_C
    const rtc_half* __restrict__ suh,      // 3: GP_gemm_B_suh
    rtc_half* __restrict__ A_had,          // 4: GP_gemm_A_had (patch host only)
    const rtc_half* __restrict__ svh,      // 5: GP_gemm_B_svh
    RtcExl3GemvGraphParams* __restrict__ pb,
    const int size_k,
    const int size_n,
    const int core,
    const int fuse_out
)
{
    constexpr int bits = K_BITS;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int cb = K_CB;
    constexpr int WARPS_PER_BLOCK = K_WARPS;

    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        pb->B = B;
        pb->C = C;
        pb->A_had = A_had;
        pb->svh = svh;
    }

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int n_tiles = size_n / 16;

    extern __shared__ char shared_mem[];
    constexpr int SH_STRIDE = RTC_EXL3_GEMV_SH_STRIDE;
    rtc_half* sh_b_dq = (rtc_half*) shared_mem;
    u16* sh_b_quant = (u16*) (sh_b_dq + WARPS_PER_BLOCK * 16 * SH_STRIDE);
    rtc_half* sh_a = (rtc_half*) (shared_mem + rtc_exl3_gemv_smem_bytes_lds_b(core, WARPS_PER_BLOCK));
    rtc_half* my_sh_b = sh_b_dq + warp_id * 16 * SH_STRIDE;
    u16* my_sh_b_quant = sh_b_quant + warp_id * RTC_EXL3_GEMV_SH_QUANT_U16;

    rtc_exl3_gemv_rotate_in<WARPS_PER_BLOCK>(A, suh, sh_a, size_k, warp_id, lane);
    __syncthreads();

    const int tile_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (tile_n >= n_tiles) return;

    float accum = rtc_exl3_gemv_dot_tile_sel<bits, cb, true, true>(
        core, sh_a, B, size_k, n_tiles, tile_n, lane, my_sh_b, my_sh_b_quant, 0, size_k / 16);

    if (fuse_out)
        rtc_exl3_gemv_fused_epilogue<c_fp32>(
            accum, C, 0, size_n, tile_n, lane, svh, 0.088388347648f,
            pb->seg_counters + tile_n / 8, nullptr, 0, 1);
    else if (lane < 16)
    {
        const int out_idx = tile_n * 16 + lane;
        if constexpr (c_fp32)
            ((float*) C)[out_idx] = accum;
        else
            ((rtc_half*) C)[out_idx] = rtc_f_to_h(accum);
    }
}

#elif KERNEL_KIND == 5

#ifndef K_BITS
    #define K_BITS 4
#endif
#ifndef K_C_FP32
    #define K_C_FP32 0
#endif
#ifndef K_CB
    #define K_CB 2
#endif
#ifndef K_WARPS
    #define K_WARPS 8
#endif

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_gemv_graph_dot_splitk_rtc
(
    const rtc_half* __restrict__ A,        // 0: GP_gemm_A
    const u16* __restrict__ B,             // 1: GP_gemm_B_trellis
    void* __restrict__ C,                  // 2: GP_gemm_C
    const rtc_half* __restrict__ suh,      // 3: GP_gemm_B_suh
    rtc_half* __restrict__ A_had,          // 4: GP_gemm_A_had (patch host only)
    const rtc_half* __restrict__ svh,      // 5: GP_gemm_B_svh
    RtcExl3GemvGraphParams* __restrict__ pb,
    const int size_k,
    const int size_n,
    const int core,
    const int fuse_out
)
{
    constexpr int bits = K_BITS;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int cb = K_CB;
    constexpr int WARPS_PER_BLOCK = K_WARPS;

    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        pb->B = B;
        pb->C = C;
        pb->A_had = A_had;
        pb->svh = svh;
    }

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tile_n = blockIdx.x;
    const int n_tiles = size_n / 16;

    extern __shared__ char shared_mem[];
    constexpr int SH_STRIDE = RTC_EXL3_GEMV_SH_STRIDE;
    rtc_half* sh_b_dq = (rtc_half*) shared_mem;
    u16* sh_b_quant = (u16*) (sh_b_dq + WARPS_PER_BLOCK * 16 * SH_STRIDE);
    float* sh_red = (float*) (shared_mem + rtc_exl3_gemv_smem_bytes_lds_b(core, WARPS_PER_BLOCK));
    rtc_half* sh_a = (rtc_half*) (sh_red + WARPS_PER_BLOCK * 16 * RTC_EXL3_GEMV_TILES_TMAX);
    rtc_half* my_sh_b = sh_b_dq + warp_id * 16 * SH_STRIDE;
    u16* my_sh_b_quant = sh_b_quant + warp_id * RTC_EXL3_GEMV_SH_QUANT_U16;

    rtc_exl3_gemv_rotate_in<WARPS_PER_BLOCK>(A, suh, sh_a, size_k, warp_id, lane);
    __syncthreads();

    float accum = rtc_exl3_gemv_dot_tile_splitk<bits, cb, WARPS_PER_BLOCK, true>(
        sh_a, B, size_k, n_tiles, tile_n, warp_id, lane, my_sh_b, my_sh_b_quant, sh_red, core);

    if (warp_id != 0) return;
    if (fuse_out)
        rtc_exl3_gemv_fused_epilogue<c_fp32>(
            accum, C, 0, size_n, tile_n, lane, svh, 0.088388347648f,
            pb->seg_counters + tile_n / 8, nullptr, 0, 1);
    else if (lane < 16)
    {
        const int out_idx = tile_n * 16 + lane;
        if constexpr (c_fp32)
            ((float*) C)[out_idx] = accum;
        else
            ((rtc_half*) C)[out_idx] = rtc_f_to_h(accum);
    }
}

#elif KERNEL_KIND == 6

#ifndef K_C_FP32
    #define K_C_FP32 0
#endif

extern "C" __global__ __launch_bounds__(256)
void exl3_gemv_graph_had_out_rtc
(
    const RtcExl3GemvGraphParams* __restrict__ pb,
    const int size_n
)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (warp_id >= size_n / 128) return;
    int offset = warp_id * 128;
#if K_C_FP32
    rtc_had_ff_r_128_inner<false, true>(((const float*) pb->C) + offset, ((float*) pb->C) + offset, pb->svh + offset, 0.088388347648f);
#else
    rtc_had_hf_r_128_inner<false, true>(((const rtc_half*) pb->C) + offset, ((rtc_half*) pb->C) + offset, pb->svh + offset, 0.088388347648f);
#endif
}

#endif  // KERNEL_KIND

#endif  // RTC_ROCM
