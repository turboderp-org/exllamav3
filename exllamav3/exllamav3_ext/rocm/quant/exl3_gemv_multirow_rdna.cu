// =============================================================================
// Multi-row GEMV for RDNA, m = 2..8
// =============================================================================
//
// The GEMV fast paths take m == 1 only; at m = 2..8 -- speculative-decoding
// verify steps (MTP, DFlash, n-gram drafts) -- every dense linear used to fall
// to the cooperative tile GEMM, which pads the rows to a 16-row tile and walks
// the weights at a fraction of the GEMV's bandwidth, making the dense linears
// the largest kernel class of a verify step.
//
// This path reads the weights once for up to 8 rows. The dot core is the
// barrier-free m == 1 core (exl3_gemv_dot_tile_direct) with a row tile M in
// {2, 4, 8} chosen as the smallest >= m: one B dequant per k-tile feeds M
// pairs of fdot2 accumulators, and each row's chain is exactly the m == 1
// chain, so row r of an m-row call is bit-identical to a separate m == 1 call
// on that row. Rows past m are
// computed on row m - 1's data and never stored.
//
// Structure is the pre-fusion three-kernel form, deliberately. The fused
// m == 1 kernels rotate the input into LDS in their prologue, which does not
// extend to m rows on a 64 KB-per-workgroup part (8 x 12288 halves is 196 KB,
// and the rotation is redundant across a matrix's N-tile blocks). So:
//
//   1. exl3_gemv_mr_had_in_{single,multi}   rotates the m rows of every slab
//      into A_had (global; L2-resident thereafter) and hosts the graph patch
//      sites, republishing the patchable pointers the dot kernel needs through
//      a per-device Exl3GemvMrParams block (the pattern of exl3_mgemv_rdna.cu)
//   2. exl3_gemv_mr_dot_{single,multi}      split-K GEMV, one block per
//      (slot, N-tile), M rows per warp; the fused output epilogue (last-
//      arriving warp per 128-wide segment, exl3_gemv_kernel_rdna.cuh)
//      rotates the m row segments in place
//
// Two launches per call at m > 1 is irrelevant: the verify step is GPU-bound.
// A part with more LDS could rotate the rows in-kernel (the
// helpers are shared), gated on a runtime LDS budget; not done here.
//
// Routing: exl3_gemm_gr and exl3_mgemm_gr call the two try_launch entry
// points for 2 <= m <= EXL3_GEMV_MAX_M (default 8; 1 switches the path off)
// before the cooperative kernels, in and out of graph capture. The
// multi-matrix form declines sliced mode.
//
// Routing weights (the MoE down projection's weighted reduce):
// at m == 1 the multi-matrix form takes weighted calls too, with the
// exl3_mgemv fused epilogue verbatim (exl3_gemv_fused_epilogue: rotate the
// segment with scale * weights[orig_pos], then the last rotated slot runs the
// grouped num_tokens reduction in exl3_mgemv_reduce_kernel's order), so the
// output is bit-identical to the LDS-prologue exl3_mgemv_dot_kernel_splitk it
// replaces there -- the dot core, wave count and N-tiles per block are the
// same rule on the same shape; only where the rotated input lives differs
// (A_had in L2 instead of per-block LDS).
// EXL3_ROCM_MR_WEIGHTED=0 restores the decline (weighted calls go back to
// exl3_mgemv_try_launch). num_tokens > 1 is accepted without range packing
// (min_index < 0), the case the grouped reduction divides evenly.
// =============================================================================

#include <cuda_fp16.h>
#include <hip/hip_bf16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../../util.h"
#include "../../util.cuh"
#include "../../compat.cuh"
#include "../../graph.cuh"
#include "../../quant/exl3_moe_coop.cuh"
#include "exl3_mgemv_rdna.cuh"
#include "exl3_gemv_kernel_rdna.cuh"
#include "exl3_gemv_multirow_rdna.cuh"
#include "exl3_moe_fold_rdna.cuh"

#include <cstdlib>
#include <type_traits>
#include <mutex>

int exl3_gemv_max_m()
{
    const char* env = std::getenv("EXL3_GEMV_MAX_M");
    if (!env) return 8;
    int v = atoi(env);
    return v < 1 ? 1 : (v > 8 ? 8 : v);
}

// m == 1 goes through this structure too, with a row tile of 1 -- rows read
// from L2, no rotated row in LDS -- ahead of the fused m == 1 kernels
// (EXL3_GEMV_MR_M1=0 restores those): the fused kernels' LDS prologue costs
// occupancy, which outweighs the saved launch. Logits are bit-identical
// either way. The fused kernels keep the weighted-reduce MoE down projection
// (this path declines weights) and lm_head-scale widths (the m == 1 single-warp form; leaving them there
// keeps the two routes bit-identical where both split K).
static bool exl3_gemv_mr_m1_enabled()
{
    const char* env = std::getenv("EXL3_GEMV_MR_M1");
    if (!env) return true;
    return atoi(env) != 0;
}

static bool exl3_gemv_mr_weighted_enabled()
{
    static const bool on = []
    {
        const char* env = std::getenv("EXL3_ROCM_MR_WEIGHTED");
        return !env || atoi(env) != 0;
    }();
    return on;
}

static inline int exl3_gemv_mr_min_m(int n_tiles)
{
    return (exl3_gemv_mr_m1_enabled() && n_tiles <= EXL3_GEMV_SPLITK_MAX_TILES) ? 1 : 2;
}

// Half-integer bitrates (EXL3_HALF_BITS(K), K = 1..3, mul1): the tiles core's
// dq8_half decoder (exl3_gemv_tiles_rdna.cuh) on the same bodies. Callers
// pass the pseudo width only for half-rate weights and only while this is on;
// re-read per call (half-rate calls only -- integer calls never reach it).
bool exl3_rocm_half_gemv_enabled()
{
    const char* env = std::getenv("EXL3_ROCM_HALF_GEMV");
    return !env || atoi(env) != 0;
}

// Widths this file dispatches: integer 1..8 (any codebook), half 1.5 / 2.5 / 3.5 (mul1)
static inline bool exl3_gemv_mr_k_ok(int K, int cb)
{
    if (K >= 1 && K <= 8) return true;
    return K >= EXL3_HALF_BITS(1) && K <= EXL3_HALF_BITS(3) && cb == 2;
}

// Exl3GemvMrParams is defined in exl3_moe_fold_rdna.cuh (shared with fold-MoE comp_units).

static Exl3GemvMrParams* exl3_gemv_mr_param_block_slot(int device, int slot, bool allow_alloc)
{
    static std::mutex mtx;
    static Exl3GemvMrParams* blocks[64][2] = {};
    if (device < 0 || device >= 64 || slot < 0 || slot >= 2) return nullptr;
    std::lock_guard<std::mutex> lock(mtx);
    if (!blocks[device][slot] && allow_alloc)
    {
        void* p = nullptr;
        if (cudaMalloc(&p, sizeof(Exl3GemvMrParams)) != cudaSuccess)
        {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (cudaMemset(p, 0, sizeof(Exl3GemvMrParams)) != cudaSuccess)
        {
            (void) cudaGetLastError();
            cudaFree(p);
            return nullptr;
        }
        blocks[device][slot] = (Exl3GemvMrParams*) p;
    }
    return blocks[device][slot];
}

static Exl3GemvMrParams* exl3_gemv_mr_param_block(int device, bool allow_alloc)
{
    return exl3_gemv_mr_param_block_slot(device, 0, allow_alloc);
}

// Dedicated param block for exl3_rocm_moe_decode so routed MoE on the main stream never races
// on seg_counters/red_counters with shared_experts running concurrently on an aux stream.
static Exl3GemvMrParams* exl3_moe_dec_param_block(int device, bool allow_alloc)
{
    return exl3_gemv_mr_param_block_slot(device, 1, allow_alloc);
}

void exl3_gemv_multirow_prewarm(int device)
{
    (void) exl3_gemv_mr_param_block(device, true);
    (void) exl3_moe_dec_param_block(device, true);
}

// exl3_gemv_dot_tile_direct_mr is defined in exl3_moe_fold_rdna.cuh.

// Split-K form: the m == 1 chunking and reduction order (exl3_gemv_dot_tile_
// splitk), M rows wide. sh_red holds WARPS_PER_BLOCK * M * 16 floats. Every
// thread of the block enters; out is meaningful for warp 0, lanes 0-15.
template <int bits, int cb, int WARPS_PER_BLOCK, int M>
__device__ __forceinline__ void exl3_gemv_dot_tile_splitk_mr
(
    const half* __restrict__ A,
    const int lda,
    const uint16_t* __restrict__ B,
    const int size_k,
    const int n_tiles,
    const int tile_n,
    const int warp_id,
    const int lane,
    float* sh_red,
    float* out
)
{
    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int kb0 = warp_id * chunk;
    const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;

    float acc[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.0f;
    if (kb0 < kb1)
        exl3_gemv_dot_tile_direct_mr<bits, cb, M>(A, lda, B, n_tiles, tile_n, lane, kb0, kb1, acc);

    if (lane < 16)
    {
        #pragma unroll
        for (int r = 0; r < M; ++r) sh_red[(warp_id * M + r) * 16 + lane] = acc[r];
    }
    __syncthreads();

    if (warp_id == 0 && lane < 16)
    {
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w)
                total += sh_red[(w * M + r) * 16 + lane];
            out[r] = total;
        }
    }
}

static inline size_t exl3_gemv_mr_smem_bytes(int warps, int M)
{
    return (size_t) warps * M * EXL3_GEMV_TILES_TMAX * 16 * sizeof(float);
}

// exl3_gemv_fused_epilogue_mr is defined in exl3_moe_fold_rdna.cuh.

// Output Hadamard 128-point transform in registers without storing back to C (for fused epilogues)
__device__ __forceinline__ float4 exl3_gemv_had_out_128_f_reg
(
    const float* __restrict__ io,
    const half* __restrict__ scale,
    const float r_scale,
    const int lane
)
{
    float4 v = ((const float4*) io)[lane];

    float v0 = v.x;
    float v1 = v.y;
    float v2 = v.z;
    float v3 = v.w;
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;

    shuffle_had_f2x32(v.x, v.y, lane);
    shuffle_had_f2x32(v.z, v.w, lane);
    v.x *= r_scale;
    v.y *= r_scale;
    v.z *= r_scale;
    v.w *= r_scale;

    half4 scales = ((const half4*) scale)[lane];
    v.x *= __low2float(scales.x);
    v.y *= __high2float(scales.x);
    v.z *= __low2float(scales.y);
    v.w *= __high2float(scales.y);
    return v;
}

template <int M>
__device__ __forceinline__ void exl3_gemv_fused_epilogue_mr_conv1d
(
    const float* acc,
    void* Cb,
    const int64_t row_off,
    const int ldc,
    const int rows_valid,
    const int tile_n,
    const int lane,
    const half* __restrict__ svh,
    int* seg_counter,
    const int conv_off,
    void* __restrict__ conv_state,
    const int* __restrict__ conv_slots,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    void* __restrict__ conv_out,
    const int conv_dim,
    const int conv_state_size,
    const int conv_K,
    const int conv_bsz,
    const int conv_history,
    const int tpb = 1
)
{
    if (lane < 16)
    {
        for (int t = 0; t < tpb; ++t)
        {
            #pragma unroll
            for (int r = 0; r < M; ++r)
            {
                if (r >= rows_valid) break;
                const int64_t out_idx = row_off + (int64_t) r * ldc + (tile_n + t) * 16 + lane;
                ((float*) Cb)[out_idx] = acc[t * M + r];
            }
        }
    }

    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, tpb);
    old = __shfl(old, 0, 32);
    if (old != 8 - tpb) return;

    __threadfence();
    if (lane == 0) *seg_counter = 0;
    const int seg = tile_n / 8;
    const float r_scale = 0.088388347648f;  // 1/sqrt(128)

    if (conv_off < 0)
    {
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            if (r >= rows_valid) break;
            const int64_t seg_off = row_off + (int64_t) r * ldc + (int64_t) seg * 128;
            exl3_gemv_had_out_128_f(((float*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
        }
        return;
    }

    float4 vals[M];
    #pragma unroll
    for (int r = 0; r < M; ++r)
    {
        if (r < rows_valid)
        {
            const int64_t seg_off = row_off + (int64_t) r * ldc + (int64_t) seg * 128;
            vals[r] = exl3_gemv_had_out_128_f_reg(((const float*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
        }
    }

    __hip_bfloat16* out_bf = (__hip_bfloat16*) conv_out;
    const int d0 = conv_off + seg * 128 + lane * 4;

    #pragma unroll
    for (int ci = 0; ci < 4; ++ci)
    {
        const int d = d0 + ci;
        float x_in[M];
        #pragma unroll
        for (int r = 0; r < M; ++r)
            x_in[r] = (&vals[r].x)[ci];

        const __hip_bfloat16* w_d = ((const __hip_bfloat16*) conv_weight) + (size_t) d * conv_K;
        const float bias_d = conv_bias ? __bfloat162float(((const __hip_bfloat16*) conv_bias)[d]) : 0.0f;

        if (conv_K == 4)
        {
            uint2 wv = *(const uint2*) w_d;
            const __hip_bfloat16* wp = reinterpret_cast<const __hip_bfloat16*>(&wv);
            const float w0 = __bfloat162float(wp[0]);
            const float w1 = __bfloat162float(wp[1]);
            const float w2 = __bfloat162float(wp[2]);
            const float w3 = __bfloat162float(wp[3]);

            if (conv_bsz == 1)
            {
                const int slot = conv_slots ? conv_slots[0] : 0;
                __hip_bfloat16* state_d = ((__hip_bfloat16*) conv_state) + ((size_t) slot * conv_dim + d) * conv_state_size;
                const float os0 = __bfloat162float(state_d[0]);
                const float os1 = __bfloat162float(state_d[1]);
                const float os2 = __bfloat162float(state_d[2]);
                const float os3 = __bfloat162float(state_d[3]);
                float x0 = os1, x1 = os2, x2 = os3;
                #pragma unroll
                for (int m = 0; m < M; ++m)
                {
                    if (m >= rows_valid) break;
                    const float x3 = x_in[m];
                    float a = fmaf(w3, x3, fmaf(w2, x2, fmaf(w1, x1, fmaf(w0, x0, bias_d))));
                    a *= 1.0f / (1.0f + __expf(-a));
                    out_bf[(size_t) m * conv_dim + d] = __float2bfloat16_rn(a);
                    x0 = x1; x1 = x2; x2 = x3;
                }
                const float os[4] = { os0, os1, os2, os3 };
                if (!conv_history)
                {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                    {
                        int src_t = rows_valid + k;
                        float v = (src_t < 4) ? os[src_t] : x_in[src_t - 4];
                        state_d[k] = __float2bfloat16_rn(v);
                    }
                }
                else
                {
                    const int total = 4 + rows_valid;
                    const int write_size = conv_state_size < total ? conv_state_size : total;
                    const int dst_start = conv_state_size - write_size;
                    const int src_start = total - write_size;
                    for (int j = 0; j < write_size; ++j)
                    {
                        int src_t = src_start + j;
                        float v = (src_t < 4) ? os[src_t] : x_in[src_t - 4];
                        state_d[dst_start + j] = __float2bfloat16_rn(v);
                    }
                }
            }
            else
            {
                #pragma unroll
                for (int b = 0; b < M; ++b)
                {
                    if (b >= rows_valid) break;
                    const int slot = conv_slots ? conv_slots[b] : b;
                    __hip_bfloat16* state_d = ((__hip_bfloat16*) conv_state) + ((size_t) slot * conv_dim + d) * conv_state_size;
                    const float os0 = __bfloat162float(state_d[0]);
                    const float os1 = __bfloat162float(state_d[1]);
                    const float os2 = __bfloat162float(state_d[2]);
                    const float os3 = __bfloat162float(state_d[3]);
                    const float x3 = x_in[b];
                    float a = fmaf(w3, x3, fmaf(w2, os3, fmaf(w1, os2, fmaf(w0, os1, bias_d))));
                    a *= 1.0f / (1.0f + __expf(-a));
                    out_bf[(size_t) b * conv_dim + d] = __float2bfloat16_rn(a);
                    if (!conv_history)
                    {
                        state_d[0] = __float2bfloat16_rn(os1);
                        state_d[1] = __float2bfloat16_rn(os2);
                        state_d[2] = __float2bfloat16_rn(os3);
                        state_d[3] = __float2bfloat16_rn(x3);
                    }
                    else
                    {
                        const float sv[5] = { os0, os1, os2, os3, x3 };
                        const int write_size = conv_state_size < 5 ? conv_state_size : 5;
                        const int dst_start = conv_state_size - write_size;
                        const int src_start = 5 - write_size;
                        for (int j = 0; j < write_size; ++j)
                            state_d[dst_start + j] = __float2bfloat16_rn(sv[src_start + j]);
                    }
                }
            }
        }
        else
        {
            constexpr int MAX_K = 16;
            float w[MAX_K];
            #pragma unroll
            for (int k = 0; k < MAX_K; ++k)
                if (k < conv_K) w[k] = __bfloat162float(w_d[k]);
            const int seqlen = (conv_bsz == 1) ? rows_valid : 1;
            for (int b = 0; b < conv_bsz; ++b)
            {
                const int slot = conv_slots ? conv_slots[b] : b;
                __hip_bfloat16* state_d = ((__hip_bfloat16*) conv_state) + ((size_t) slot * conv_dim + d) * conv_state_size;
                float os[MAX_K], win[MAX_K];
                #pragma unroll
                for (int k = 0; k < MAX_K; ++k)
                    if (k < conv_K) os[k] = __bfloat162float(state_d[k]);
                #pragma unroll
                for (int k = 0; k < MAX_K - 1; ++k)
                    if (k < conv_K - 1) win[k] = os[k + 1];
                const int last = conv_K > 0 ? conv_K - 1 : 0;
                for (int s = 0; s < seqlen; ++s)
                {
                    const int row = b * seqlen + s;
                    win[last] = x_in[row];
                    float a = bias_d;
                    #pragma unroll
                    for (int k = 0; k < MAX_K; ++k)
                        if (k < conv_K) a = fmaf(w[k], win[k], a);
                    a *= 1.0f / (1.0f + __expf(-a));
                    out_bf[(size_t) row * conv_dim + d] = __float2bfloat16_rn(a);
                    #pragma unroll
                    for (int k = 0; k < MAX_K - 1; ++k)
                        if (k < conv_K - 1) win[k] = win[k + 1];
                }
                if (!conv_history)
                {
                    for (int k = 0; k < conv_K; ++k)
                    {
                        int src_t = seqlen + k;
                        float v = (src_t < conv_K) ? os[src_t] : x_in[b * seqlen + src_t - conv_K];
                        state_d[k] = __float2bfloat16_rn(v);
                    }
                }
                else
                {
                    const int total = conv_K + seqlen;
                    const int write_size = conv_state_size < total ? conv_state_size : total;
                    const int dst_start = conv_state_size - write_size;
                    const int src_start = total - write_size;
                    for (int j = 0; j < write_size; ++j)
                    {
                        int src_t = src_start + j;
                        float v = (src_t < conv_K) ? os[src_t] : x_in[b * seqlen + src_t - conv_K];
                        state_d[dst_start + j] = __float2bfloat16_rn(v);
                    }
                }
            }
        }
    }
}

// =============================================================================
// Kernel 1: input rotation, m rows per slab, and the graph patch sites
// =============================================================================
// One warp per (slab, row, 128-block). The single-matrix form hosts the six
// GP_gemm_* sites (argument order 0-5 load-bearing; B, C, svh are patch hosts
// only) and the multi-matrix form the four GP_mgemm_* sites (0-3; weights is a
// patch host only -- the path declines weighted calls).

static __global__
__launch_bounds__(256)
void exl3_gemv_mr_had_in_single
(
    const half* __restrict__ A,        // 0: GP_gemm_A
    const uint16_t* __restrict__ B,    // 1: GP_gemm_B_trellis (patch host only)
    void* __restrict__ C,              // 2: GP_gemm_C (patch host only)
    const half* __restrict__ suh,      // 3: GP_gemm_B_suh
    half* __restrict__ A_had,          // 4: GP_gemm_A_had
    const half* __restrict__ svh,      // 5: GP_gemm_B_svh (patch host only)
    Exl3GemvMrParams* __restrict__ pb,
    const int size_k,
    const int size_m
)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        pb->B = B;
        pb->C = C;
        pb->A_had = A_had;
        pb->svh = svh;
    }
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= size_m * k_segs) return;
    const int row = warp_id / k_segs;
    const int seg = warp_id % k_segs;
    const int64_t off = (int64_t) row * size_k + seg * 128;
    exl3_gemv_had_in_128(A + off, A_had + off, suh + seg * 128, lane);
}

static __global__
__launch_bounds__(256)
void exl3_gemv_mr_had_in_multi
(
    const half* __restrict__ A,          // 0: GP_mgemm_A
    void* __restrict__ C,                // 1: GP_mgemm_C (patch host only)
    const int64_t* __restrict__ indices, // 2: GP_mgemm_indices
    const half* __restrict__ weights,    // 3: GP_mgemm_weights (patch host only)
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ suh_list,
    half* __restrict__ A_had,
    const int size_k,
    const int size_m,
    const int bszm_in,
    const int bszm,
    const int min_index,
    const int max_index,
    const int* __restrict__ had_src_list,
    const int num_had_src
)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        pb->Cm = C;
        pb->indices = indices;
        pb->weights = weights;
    }
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    const int n_slabs = had_src_list ? num_had_src : bszm;
    if (warp_id >= n_slabs * size_m * k_segs) return;
    const int j   = warp_id / (size_m * k_segs);
    const int row = (warp_id / k_segs) % size_m;
    const int seg = warp_id % k_segs;

    if (had_src_list)
    {
        const half* suh = (const half*) suh_list[j];
        const int a_idx = (bszm_in == 1) ? 0 : had_src_list[bszm + j];
        const half* A_src = A + ((int64_t) a_idx * size_m + row) * size_k + seg * 128;
        half* dst = A_had + ((int64_t) j * size_m + row) * size_k + seg * 128;
        exl3_gemv_had_in_128(A_src, dst, suh + seg * 128, lane);
        return;
    }

    int orig_pos;
    int mat_index = exl3_mgemv_mat_index(indices, j, bszm, min_index, max_index, &orig_pos);
    if (mat_index < 0) return;

    const half* suh = (const half*) suh_list[mat_index];
    // A slab j (or the broadcast input), row `row`; A_had slabs follow packed slot numbering
    const half* A_src = (bszm_in == 1 ? A : A + (int64_t) j * size_m * size_k)
                        + (int64_t) row * size_k + seg * 128;
    half* dst = A_had + ((int64_t) j * size_m + row) * size_k + seg * 128;
    exl3_gemv_had_in_128(A_src, dst, suh + seg * 128, lane);
}

// Sliced input rotation for fused GDN conv1d: hosts GP_mgemm_A (0), GP_conv1d_state (1), GP_conv1d_slots (2)
static __global__
__launch_bounds__(256)
void exl3_gemv_mr_had_in_conv1d
(
    const half* __restrict__ A,          // 0: GP_mgemm_A
    void* __restrict__ conv_state,       // 1: GP_conv1d_state (patch host)
    const int* __restrict__ conv_slots,  // 2: GP_conv1d_slots (patch host)
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ suh_list,
    half* __restrict__ A_had,
    const int size_k,
    const int size_m,
    const int bszm_in,
    const int bszm,
    const int* __restrict__ had_src_list,
    const int num_had_src
)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        pb->conv_state = conv_state;
        pb->conv_slots = conv_slots;
    }
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= num_had_src * size_m * k_segs) return;
    const int src = warp_id / (size_m * k_segs);
    const int row = (warp_id / k_segs) % size_m;
    const int seg = warp_id % k_segs;

    const half* suh = (const half*) suh_list[src];
    const int a_idx = (bszm_in == 1) ? 0 : had_src_list[bszm + src];
    const half* A_src = A + ((int64_t) a_idx * size_m + row) * size_k + seg * 128;
    half* dst = A_had + ((int64_t) src * size_m + row) * size_k + seg * 128;
    exl3_gemv_had_in_128(A_src, dst, suh + seg * 128, lane);
}

// Weighted form, skipped slot: exl3_gemv_fused_epilogue with a zero tile and no
// rotation (the whole segment is zero, and so is its rotation), then the same
// reduction arrival -- and, as the last rotated slot, the same grouped sum.
template <bool c_fp32>
__device__ __forceinline__ void exl3_gemv_mr_zero_epilogue
(
    void* Cb,
    const int64_t row_off,
    const int size_n,
    const int tile_n,
    const int lane,
    int* seg_counter,
    int* red_counter,
    const int red_target,
    const int num_tokens,
    float* out_dst = nullptr,
    const int out_ld = 0
)
{
    if (lane < 16)
    {
        const int64_t out_idx = row_off + tile_n * 16 + lane;
        if constexpr (c_fp32) ((float*) Cb)[out_idx] = 0.0f;
        else                  ((half*) Cb)[out_idx] = __float2half(0.0f);
    }
    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, 1);
    old = __shfl(old, 0, 32);
    if (old != 7) return;
    __threadfence();
    if (lane == 0) *seg_counter = 0;

    __threadfence();
    if (lane == 0) old = atomicAdd(red_counter, 1);
    old = __shfl(old, 0, 32);
    if (old != red_target - 1) return;
    __threadfence();
    if (lane == 0) *red_counter = 0;
    const int seg = tile_n / 8;
    const int stride = red_target / num_tokens;
    const int col0 = seg * 128 + lane;
    for (int t = 0; t < num_tokens; ++t)
    {
        if constexpr (c_fp32)
        {
            const float* C_ = ((const float*) Cb) + (int64_t) t * stride * size_n + col0;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int jj = 0; jj < stride; ++jj)
            {
                #pragma unroll
                for (int c = 0; c < 4; ++c) sum[c] += C_[c * 32];
                C_ += size_n;
            }
            if (out_dst)
            {
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    const int col = col0 + c * 32;
                    if (col < out_ld)
                        out_dst[(int64_t) t * out_ld + col] = sum[c];
                }
            }
            else
            {
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    ((float*) Cb)[(int64_t) t * size_n + col0 + c * 32] = sum[c];
            }
        }
        else
        {
            const half* C_ = ((const half*) Cb) + (int64_t) t * stride * size_n + col0;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int jj = 0; jj < stride; ++jj)
            {
                #pragma unroll
                for (int c = 0; c < 4; ++c) sum[c] += __half2float(C_[c * 32]);
                C_ += size_n;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                ((half*) Cb)[(int64_t) t * size_n + col0 + c * 32] = __float2half_rn(sum[c]);
        }
    }
}

// Folded shared-expert epilogue, exl3_gemv_dot_tile_splitk_t4, and exl3_gemv_mr_body
// are defined in exl3_moe_fold_rdna.cuh.

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_gemv_mr_dot_single
(
    Exl3GemvMrParams* __restrict__ pb,
    const int size_k,
    const int size_n,
    const int size_m,
    const int core,
    const int tpb,
    const bool batch_seg
)
{
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;
    exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M>
    (
        pb->A_had, size_k, pb->B, size_k, n_tiles, tile_n,
        pb->C, 0, size_n, size_m, pb->svh,
        pb->seg_counters, warp_id, lane, core, tpb, batch_seg
    );
}

// -----------------------------------------------------------------------------
// Single-matrix form with the input rotation fused in (EXL3_GEMV_MR_FUSE_IN)
// -----------------------------------------------------------------------------
// One launch instead of exl3_gemv_mr_had_in_single + exl3_gemv_mr_dot_single.
// The rotated rows live in LDS (size_m * size_k halves, row stride size_k --
// the A_had layout), after the split-K reduction slots. There is no block
// barrier: each warp rotates only the 128-segments its own split-K chunk
// touches (the chunk rule of exl3_gemv_dot_tile_splitk_t, restated here) and
// then reads only that chunk, so it consumes nothing but its own LDS writes.
// A segment straddling two chunks is rotated by both warps into the same
// location with the same bits. The rotation is exl3_gemv_had_in_128 and the
// dot core is the same template reading LDS instead of global memory, so the
// output is bit-identical to the two-kernel form. Hosts the six GP_gemm_*
// sites itself (argument order 0-5; A_had is a patch host only).

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_gemv_mr_fused_single
(
    const half* __restrict__ A,        // 0: GP_gemm_A
    const uint16_t* __restrict__ B,    // 1: GP_gemm_B_trellis
    void* __restrict__ C,              // 2: GP_gemm_C
    const half* __restrict__ suh,      // 3: GP_gemm_B_suh
    half* __restrict__ A_had,          // 4: GP_gemm_A_had (patch host only)
    const half* __restrict__ svh,      // 5: GP_gemm_B_svh
    Exl3GemvMrParams* __restrict__ pb,
    const int size_k,
    const int size_n,
    const int size_m,
    const int core,
    const int tpb,
    const bool batch_seg
)
{
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;

    extern __shared__ char shared_mem[];
    half* sh_a = (half*) (shared_mem + WARPS_PER_BLOCK * M * EXL3_GEMV_TILES_TMAX * 16 * sizeof(float));

    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    if ((chunk & 7) == 0)
    {
        // Each wave's K-chunk starts and ends on a 128-element (8-tile) segment boundary,
        // so waves rotate disjoint segments into LDS and need only a wavefront barrier.
        const int kb0 = exl3_uni(warp_id) * chunk;
        const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;
        if (kb0 < kb1)
        {
            const int s0 = kb0 / 8;
            const int s1 = (kb1 + 7) / 8;
            for (int row = 0; row < size_m; ++row)
                for (int seg = s0; seg < s1; ++seg)
                {
                    const int64_t off = (int64_t) row * size_k + seg * 128;
                    exl3_gemv_had_in_128(A + off, sh_a + off, suh + seg * 128, lane);
                }
        }
        // The wave's LDS writes before its reads (cross-lane, same wave)
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }
    else
    {
        // Chunk boundaries straddle 128-element Hadamard segments: assign disjoint segments
        // round-robin across waves and synchronize the block before reading sh_a.
        const int num_segs = size_k / 128;
        for (int row = 0; row < size_m; ++row)
            for (int seg = warp_id; seg < num_segs; seg += WARPS_PER_BLOCK)
            {
                const int64_t off = (int64_t) row * size_k + seg * 128;
                exl3_gemv_had_in_128(A + off, sh_a + off, suh + seg * 128, lane);
            }
        __syncthreads();
    }

    exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M, true>
    (
        sh_a, size_k, B, size_k, n_tiles, tile_n,
        C, 0, size_n, size_m, svh,
        pb->seg_counters, warp_id, lane, core, tpb, batch_seg
    );
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_gemv_mr_dot_multi
(
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ B_list,
    const uintptr_t* __restrict__ svh_list,
    const half* __restrict__ A_had,
    const int size_k,
    const int size_n,
    const int size_m,
    const int bszm,
    const int min_index,
    const int max_index,
    const int* __restrict__ size_n_list,  // per-matrix widths; size_n is the max
    void* const* __restrict__ c_list,     // per-matrix output bases (m rows, stride n_j or n_stride)
    const int* __restrict__ n_stride_list,// sliced mode: full source width (B and C row stride)
    const int* __restrict__ had_src_list, // sliced mode: A_had source index per slice
    const int core,
    const int tpb,
    const int num_tokens,                 // weighted form: reduction groups (0: unweighted)
    const int weighted,
    const bool batch_seg
)
{
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;

    int orig_pos;
    int mat_index = exl3_mgemv_mat_index(pb->indices, j, bszm, min_index, max_index, &orig_pos);
    if (mat_index < 0)   // block-uniform
    {
        // Weighted form: a skipped slot (negative index, no packing) still has to arrive
        // at the grouped reduce, as an all-zero row -- adding +0 leaves every sum exactly
        // what skipping the row gives, which is the cooperative kernel's semantics
        if (M == 1 && weighted && min_index < 0 && warp_id == 0)
        {
            const int n_segs0 = size_n / 128;
            const int red_target = exl3_mgemv_packed_count(pb->indices, bszm, min_index, max_index);
            for (int t = 0; t < tpb; ++t)
                exl3_gemv_mr_zero_epilogue<c_fp32>
                (
                    pb->Cm, (int64_t) j * size_n, size_n, tile_n + t, lane,
                    pb->seg_counters + j * n_segs0 + (tile_n + t) / 8,
                    pb->red_counters + (tile_n + t) / 8, red_target, num_tokens
                );
        }
        return;
    }
    const int n_j = size_n_list ? size_n_list[mat_index] : size_n;
    const int n_tiles_j = n_j / 16;
    if (tile_n >= n_tiles_j) return;   // block-uniform

    const int b_n_tiles = n_stride_list ? (n_stride_list[mat_index] / 16) : n_tiles_j;
    void* Cb = c_list ? c_list[mat_index] : pb->Cm;
    const int64_t row_off = c_list ? 0 : (int64_t) j * size_m * size_n;
    const int ldc = n_stride_list ? n_stride_list[mat_index] : (c_list ? n_j : size_n);
    const int had_slot = had_src_list ? had_src_list[j] : j;
    const int n_segs = size_n / 128;
    if (M == 1 && weighted)   // launch-uniform; size_m == 1, no lists (entry point)
    {
        const half* weights = pb->weights;
        const float w_scale = 0.088388347648f * __half2float(weights[orig_pos]);
        const int red_target = exl3_mgemv_packed_count(pb->indices, bszm, min_index, max_index);
        exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M>
        (
            A_had + (int64_t) had_slot * size_m * size_k, size_k,
            (const uint16_t*) B_list[mat_index], size_k, b_n_tiles, tile_n,
            Cb, row_off, ldc, size_m, (const half*) svh_list[mat_index],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb, batch_seg,
            w_scale, pb->red_counters, red_target, size_n, num_tokens
        );
        return;
    }
    exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M>
    (
        A_had + (int64_t) had_slot * size_m * size_k, size_k,
        (const uint16_t*) B_list[mat_index], size_k, b_n_tiles, tile_n,
        Cb, row_off, ldc, size_m, (const half*) svh_list[mat_index],
        pb->seg_counters + j * n_segs, warp_id, lane, core, tpb, batch_seg
    );
}

// Sliced multi-matrix GEMV with fused GDN conv1d + SiLU epilogue (c_fp32=true, cb=2, M in {1,2,4})
template <int bits, int WARPS_PER_BLOCK, int M>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_gemv_mr_dot_conv1d
(
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ B_list,
    const uintptr_t* __restrict__ svh_list,
    const half* __restrict__ A_had,
    const int size_k,
    const int size_n,
    const int size_m,
    const int* __restrict__ size_n_list,
    void* const* __restrict__ c_list,
    const int* __restrict__ n_stride_list,
    const int* __restrict__ had_src_list,
    const int* __restrict__ conv_col_off_list,
    const void* __restrict__ conv_weight,
    const void* __restrict__ conv_bias,
    void* __restrict__ conv_out,
    const int conv_dim,
    const int conv_state_size,
    const int conv_K,
    const int conv_bsz,
    const int conv_history,
    const int core,
    const int tpb,
    const bool batch_seg
)
{
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;

    const int n_j = size_n_list[j];
    const int n_tiles_j = n_j / 16;
    if (tile_n >= n_tiles_j) return;

    const int n_stride = n_stride_list[j];
    const int b_n_tiles = n_stride / 16;
    const int had_slot = had_src_list[j];
    const int n_segs = size_n / 128;
    const half* A_slab = A_had + (int64_t) had_slot * size_m * size_k;
    const uint16_t* B_mat = (const uint16_t*) B_list[j];

    extern __shared__ char shared_mem[];
    float* sh_red = (float*) shared_mem;

    constexpr int T = EXL3_GEMV_TILES_TMAX;
    float acc[T * M];
    exl3_gemv_dot_tile_splitk_t<bits, 2, WARPS_PER_BLOCK, M, false, T>
    (
        core, tpb, A_slab, size_k, B_mat, size_k, b_n_tiles, tile_n, warp_id, lane, sh_red, acc,
        [&](int tn, int k0, int k1, float* o)
        {
            exl3_gemv_dot_tile_direct_mr<bits, 2, M>(A_slab, size_k, B_mat, b_n_tiles, tn, lane, k0, k1, o, size_m);
        },
        size_m
    );
    if (warp_id != 0) return;

    void* Cb = c_list[j];
    const half* svh = (const half*) svh_list[j];
    int* seg_counters = pb->seg_counters + j * n_segs;
    const int conv_off = conv_col_off_list[j];
    void* conv_state = pb->conv_state;
    const int* conv_slots = pb->conv_slots;

    if (batch_seg && tpb > 1)
        exl3_gemv_fused_epilogue_mr_conv1d<M>
        (
            acc, Cb, 0, n_stride, size_m, tile_n, lane, svh,
            seg_counters + tile_n / 8, conv_off,
            conv_state, conv_slots, conv_weight, conv_bias, conv_out,
            conv_dim, conv_state_size, conv_K, conv_bsz, conv_history, tpb
        );
    else
        for (int t = 0; t < tpb; ++t)
            exl3_gemv_fused_epilogue_mr_conv1d<M>
            (
                acc + t * M, Cb, 0, n_stride, size_m, tile_n + t, lane, svh,
                seg_counters + (tile_n + t) / 8, conv_off,
                conv_state, conv_slots, conv_weight, conv_bias, conv_out,
                conv_dim, conv_state_size, conv_K, conv_bsz, conv_history, 1
            );
}

// =============================================================================
// Host dispatch
// =============================================================================

// EXL3_GEMV_MR_FUSE_IN=1: the single-matrix form rotates its input inside the
// dot kernel (exl3_gemv_mr_fused_single), one launch per call instead of two,
// whenever the rotated rows plus reduction slots fit within 8 KiB of LDS per
// block (single-row decode; larger calls keep the two-kernel form). Read once.
static constexpr size_t EXL3_GEMV_MR_FUSE_IN_MAX_BYTES = 8 * 1024;

static bool exl3_gemv_mr_fuse_in_enabled()
{
    static const bool on = []
    {
        const char* env = std::getenv("EXL3_GEMV_MR_FUSE_IN");
        return env && atoi(env) != 0;
    }();
    return on;
}

// Graph patch sites of the single-matrix form, against the launched instance
static void exl3_gemv_mr_record_single(Graph* graph, void* k)
{
    graph->record_param(k, GP_gemm_A, 0);
    graph->record_param(k, GP_gemm_B_trellis, 1);
    graph->record_param(k, GP_gemm_C, 2);
    graph->record_param(k, GP_gemm_B_suh, 3);
    graph->record_param(k, GP_gemm_A_had, 4);
    graph->record_param(k, GP_gemm_B_svh, 5);
    graph->record_param(k, GP_end, 0);
}

static inline int exl3_gemv_mr_row_tile(int size_m)
{
    return size_m <= 1 ? 1 : (size_m <= 2 ? 2 : (size_m <= 4 ? 4 : 8));
}

// Split-K wave count: the m == 1 rule (shape-aware; EXL3_GEMV_SPLITK_WARPS
// overrides), which keeps row r of an m-row call bit-identical to the m == 1
// split-K result for the same shape. Above the m == 1 single-warp threshold
// (lm_head-scale outputs) the m == 1 path uses one warp per tile; here the
// block count alone saturates the device, so the narrowest split is used.
static inline int exl3_gemv_mr_warps(int size_k, int n_tiles, int bszm)
{
    if (n_tiles > EXL3_GEMV_SPLITK_MAX_TILES) return 4;
    return exl3_gemv_splitk_warps(size_k / 16, n_tiles, bszm);
}

#define LAUNCH_MR_M(bits_val, codebook, warps_val, m_tile, kernel_name, ...) \
    if (c_fp32) { \
        hipLaunchKernelGGL((kernel_name<bits_val, true, codebook, warps_val, m_tile>), \
            grid, block, smem, stream, __VA_ARGS__); \
        if (mr_rec) exl3_gemv_mr_record_single(mr_rec, \
            (void*) &kernel_name<bits_val, true, codebook, warps_val, m_tile>); \
    } else { \
        hipLaunchKernelGGL((kernel_name<bits_val, false, codebook, warps_val, m_tile>), \
            grid, block, smem, stream, __VA_ARGS__); \
        if (mr_rec) exl3_gemv_mr_record_single(mr_rec, \
            (void*) &kernel_name<bits_val, false, codebook, warps_val, m_tile>); \
    }
#define LAUNCH_MR_W(bits_val, codebook, warps_val, kernel_name, ...) \
    switch (m_tile) { \
        case 1: LAUNCH_MR_M(bits_val, codebook, warps_val, 1, kernel_name, __VA_ARGS__) break; \
        case 2: LAUNCH_MR_M(bits_val, codebook, warps_val, 2, kernel_name, __VA_ARGS__) break; \
        case 4: LAUNCH_MR_M(bits_val, codebook, warps_val, 4, kernel_name, __VA_ARGS__) break; \
        case 8: LAUNCH_MR_M(bits_val, codebook, warps_val, 8, kernel_name, __VA_ARGS__) break; \
    }
#define LAUNCH_MR_CB(bits_val, codebook, kernel_name, ...) \
    switch (warps) { \
        case 4:  LAUNCH_MR_W(bits_val, codebook, 4,  kernel_name, __VA_ARGS__) break; \
        case 8:  LAUNCH_MR_W(bits_val, codebook, 8,  kernel_name, __VA_ARGS__) break; \
        case 16: LAUNCH_MR_W(bits_val, codebook, 16, kernel_name, __VA_ARGS__) break; \
    }
#define LAUNCH_MR_K(bits_val, kernel_name, ...) \
    switch (cb) { \
        case 0: LAUNCH_MR_CB(bits_val, 0, kernel_name, __VA_ARGS__); break; \
        case 1: LAUNCH_MR_CB(bits_val, 1, kernel_name, __VA_ARGS__); break; \
        case 2: LAUNCH_MR_CB(bits_val, 2, kernel_name, __VA_ARGS__); break; \
    }
#define LAUNCH_MR(kernel_name, ...) \
    switch (K) { \
        case 1: LAUNCH_MR_K(1, kernel_name, __VA_ARGS__); break; \
        case 2: LAUNCH_MR_K(2, kernel_name, __VA_ARGS__); break; \
        case 3: LAUNCH_MR_K(3, kernel_name, __VA_ARGS__); break; \
        case 4: LAUNCH_MR_K(4, kernel_name, __VA_ARGS__); break; \
        case 5: LAUNCH_MR_K(5, kernel_name, __VA_ARGS__); break; \
        case 6: LAUNCH_MR_K(6, kernel_name, __VA_ARGS__); break; \
        case 7: LAUNCH_MR_K(7, kernel_name, __VA_ARGS__); break; \
        case 8: LAUNCH_MR_K(8, kernel_name, __VA_ARGS__); break; \
        case EXL3_HALF_BITS(1): LAUNCH_MR_CB(EXL3_HALF_BITS(1), 2, kernel_name, __VA_ARGS__); break; \
        case EXL3_HALF_BITS(2): LAUNCH_MR_CB(EXL3_HALF_BITS(2), 2, kernel_name, __VA_ARGS__); break; \
        case EXL3_HALF_BITS(3): LAUNCH_MR_CB(EXL3_HALF_BITS(3), 2, kernel_name, __VA_ARGS__); break; \
    }

bool exl3_gemv_multirow_try_launch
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
)
{
    if (size_m < exl3_gemv_mr_min_m(size_n / 16) || size_m > exl3_gemv_max_m()) return false;
    if (!exl3_gemv_mr_k_ok(K, cb)) return false;
    if (size_k % 128 || size_n % 128) return false;
    if (!suh_ptr || !A_had_ptr || !svh_ptr) return false;
    if (size_n / 128 > EXL3_MGEMV_SEG_COUNTERS) return false;
    Exl3GemvMrParams* pb = exl3_gemv_mr_param_block(device, graph == nullptr);
    if (!pb) return false;

    // Fused form: one launch, rotation into LDS (see exl3_gemv_mr_fused_single). Not when the output
    // overlaps the input: other blocks may still be reading A while the first ones store C
    const char* a_lo = (const char*) A_ptr;
    const char* a_hi = a_lo + (size_t) size_m * size_k * sizeof(half);
    const char* c_lo = (const char*) C_ptr;
    const char* c_hi = c_lo + (size_t) size_m * size_n * (c_fp32 ? sizeof(float) : sizeof(half));
    const bool c_over_a = c_lo < a_hi && a_lo < c_hi;
    if (exl3_gemv_mr_fuse_in_enabled() && !c_over_a)
    {
        const int n_tiles = size_n / 16;
        const int warps = exl3_gemv_mr_warps(size_k, n_tiles, 1);
        const int m_tile = exl3_gemv_mr_row_tile(size_m);
        const size_t smem = exl3_gemv_mr_smem_bytes(warps, m_tile)
                          + (size_t) size_m * size_k * sizeof(half);
        if (smem <= EXL3_GEMV_MR_FUSE_IN_MAX_BYTES)
        {
            const int core = exl3_gemv_core_mode();
            const int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, 1, warps);
            const bool batch_seg = exl3_rocm_gemv_batch_seg_enabled();
            dim3 grid(n_tiles / tpb, 1);
            dim3 block(warps * 32);
            Graph* mr_rec = graph;
            LAUNCH_MR(exl3_gemv_mr_fused_single, A_ptr, B_ptr, C_ptr, suh_ptr, A_had_ptr, svh_ptr,
                      pb, size_k, size_n, size_m, core, tpb, batch_seg)
            return true;
        }
    }

    // 1. Rotation + patch sites
    {
        int blocks = CEIL_DIVIDE(size_m * (size_k / 128) * 32, 256);
        hipLaunchKernelGGL
        (
            exl3_gemv_mr_had_in_single,
            dim3(blocks), dim3(256), 0, stream,
            A_ptr, B_ptr, C_ptr, suh_ptr, A_had_ptr, svh_ptr, pb, size_k, size_m
        );
        if (graph)
        {
            void* k = (void*) exl3_gemv_mr_had_in_single;
            graph->record_param(k, GP_gemm_A, 0);
            graph->record_param(k, GP_gemm_B_trellis, 1);
            graph->record_param(k, GP_gemm_C, 2);
            graph->record_param(k, GP_gemm_B_suh, 3);
            graph->record_param(k, GP_gemm_A_had, 4);
            graph->record_param(k, GP_gemm_B_svh, 5);
            graph->record_param(k, GP_end, 0);
        }
    }

    // 2. GEMV, M rows per warp, fused output epilogue
    {
        const int n_tiles = size_n / 16;
        const int warps = exl3_gemv_mr_warps(size_k, n_tiles, 1);
        const int m_tile = exl3_gemv_mr_row_tile(size_m);
        const int core = exl3_gemv_core_mode();
        const int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, 1, warps);
        const bool batch_seg = exl3_rocm_gemv_batch_seg_enabled();
        dim3 grid(n_tiles / tpb, 1);
        dim3 block(warps * 32);
        size_t smem = exl3_gemv_mr_smem_bytes(warps, m_tile);
        Graph* mr_rec = nullptr;
        LAUNCH_MR(exl3_gemv_mr_dot_single, pb, size_k, size_n, size_m, core, tpb, batch_seg)
    }
    return true;
}

bool exl3_mgemv_multirow_try_launch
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
    const int* n_stride_list,
    const int* had_src_list,
    int num_had_src,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    if (size_m < exl3_gemv_mr_min_m(size_n / 16) || size_m > exl3_gemv_max_m()) return false;
    if (!exl3_gemv_mr_k_ok(K, cb)) return false;
    if (size_k % 128 || size_n % 128) return false;
    // Weighted calls (MoE down) at m == 1 with the mgemv epilogue; see the header
    const bool weighted = weights_ptr != nullptr;
    if (weighted && (size_m != 1 || !exl3_gemv_mr_weighted_enabled())) return false;
    if (weighted)
    {
        // The weighted form stands in for exl3_mgemv_try_launch, so it honors that
        // path's kill switch (EXL3_MGEMV=0 pins the cooperative kernel)
        const char* mg = std::getenv("EXL3_MGEMV");
        if (mg && atoi(mg) == 0) return false;
    }
    if (num_tokens < 1 || (num_tokens != 1 && min_index >= 0)) return false;
    if (weighted && size_n_list) return false;
    if (weighted && (!exl3_gemv_fuse_out_enabled() || size_n / 128 > EXL3_MGEMV_RED_COUNTERS)) return false;
    if ((size_n_list != nullptr) != (c_list != nullptr)) return false;
    if (size_n_list && min_index >= 0) return false;
    if ((had_src_list != nullptr) != (n_stride_list != nullptr)) return false;
    if (had_src_list && (!size_n_list || num_had_src <= 0 || indices_ptr || weighted || min_index >= 0)) return false;
    if (!suh_ptr_ptr || !A_had_ptr || !svh_ptr_ptr) return false;
    int bszm = had_src_list ? bszm_out : MAX(bszm_in, bszm_out);
    if (bszm < 1 || bszm > 128) return false;
    if (bszm * (size_n / 128) > EXL3_MGEMV_SEG_COUNTERS) return false;
    Exl3GemvMrParams* pb = exl3_gemv_mr_param_block(device, graph == nullptr);
    if (!pb) return false;

    // 1. Rotation + patch sites
    {
        const int n_slabs = had_src_list ? num_had_src : bszm;
        int blocks = CEIL_DIVIDE(n_slabs * size_m * (size_k / 128) * 32, 256);
        hipLaunchKernelGGL
        (
            exl3_gemv_mr_had_in_multi,
            dim3(blocks), dim3(256), 0, stream,
            A_ptr, C_ptr, indices_ptr, weights_ptr, pb, suh_ptr_ptr, A_had_ptr,
            size_k, size_m, bszm_in, bszm, min_index, max_index, had_src_list, num_had_src
        );
        if (graph)
        {
            void* k = (void*) exl3_gemv_mr_had_in_multi;
            graph->record_param(k, GP_mgemm_A, 0);
            graph->record_param(k, GP_mgemm_C, 1);
            graph->record_param(k, GP_mgemm_indices, 2);
            graph->record_param(k, GP_mgemm_weights, 3);
            graph->record_param(k, GP_end, 0);
        }
    }

    // 2. GEMV
    {
        const int n_tiles = size_n / 16;
        // Multi-token calls (num_tokens groups of slots, the batched MoE route) size
        // the split-K from one token's slot count, so every slot keeps the reduction
        // order of a single-token call on the same experts (bit-identical rows)
        const int bszm_rule = (num_tokens > 1 && bszm % num_tokens == 0) ? bszm / num_tokens : bszm;
        const int warps = exl3_gemv_mr_warps(size_k, n_tiles, bszm_rule);
        const int m_tile = exl3_gemv_mr_row_tile(size_m);
        const int core = exl3_gemv_core_mode();
        const int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, bszm, warps);
        const bool batch_seg = exl3_rocm_gemv_batch_seg_enabled();
        dim3 grid(n_tiles / tpb, bszm);
        dim3 block(warps * 32);
        size_t smem = exl3_gemv_mr_smem_bytes(warps, m_tile);
        Graph* mr_rec = nullptr;
        LAUNCH_MR(exl3_gemv_mr_dot_multi, pb, B_ptr_ptr, svh_ptr_ptr, A_had_ptr,
                  size_k, size_n, size_m, bszm, min_index, max_index, size_n_list, c_list,
                  n_stride_list, had_src_list, core, tpb,
                  num_tokens, weighted ? 1 : 0, batch_seg)
    }
    return true;
}

bool exl3_mgemv_multirow_conv1d_try_launch
(
    const half* A_ptr,
    const uintptr_t* B_ptr_ptr,
    void* C_ptr,
    const uintptr_t* suh_ptr_ptr,
    half* A_had_ptr,
    const uintptr_t* svh_ptr_ptr,
    const int* size_n_list_ptr,
    void** c_list_ptr,
    const int* n_stride_list_ptr,
    const int* had_src_list_ptr,
    int num_had_src,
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
    int cb,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    (void) C_ptr;
    if (size_m < 1 || size_m > 4 || size_m < exl3_gemv_mr_min_m(size_n / 16) || size_m > exl3_gemv_max_m()) return false;
    if (cb != 2 || !exl3_gemv_mr_k_ok(K, cb)) return false;
    if (size_k % 128 || size_n % 128) return false;
    if (conv_K <= 0 || conv_K > 16 || conv_state_size < conv_K) return false;
    if (conv_bsz != 1 && conv_bsz != size_m) return false;
    if (!size_n_list_ptr || !c_list_ptr || !n_stride_list_ptr || !had_src_list_ptr || num_had_src <= 0) return false;
    if (!conv_col_off_list_ptr || !conv_state_ptr || !conv_weight_ptr || !conv_out_ptr) return false;
    if (!suh_ptr_ptr || !A_had_ptr || !svh_ptr_ptr) return false;
    if (bszm_out < 1 || bszm_out > 128) return false;
    if (bszm_out * (size_n / 128) > EXL3_MGEMV_SEG_COUNTERS) return false;
    Exl3GemvMrParams* pb = exl3_gemv_mr_param_block(device, graph == nullptr);
    if (!pb) return false;

    // 1. Sliced input rotation + graph patch sites (GP_mgemm_A, GP_conv1d_state, GP_conv1d_slots)
    {
        int blocks = CEIL_DIVIDE(num_had_src * size_m * (size_k / 128) * 32, 256);
        hipLaunchKernelGGL
        (
            exl3_gemv_mr_had_in_conv1d,
            dim3(blocks), dim3(256), 0, stream,
            A_ptr, conv_state_ptr, conv_slots_ptr, pb, suh_ptr_ptr, A_had_ptr,
            size_k, size_m, bszm_in, bszm_out, had_src_list_ptr, num_had_src
        );
        if (graph)
        {
            void* k = (void*) exl3_gemv_mr_had_in_conv1d;
            graph->record_param(k, GP_mgemm_A, 0);
            graph->record_param(k, GP_conv1d_state, 1);
            graph->record_param(k, GP_conv1d_slots, 2);
            graph->record_param(k, GP_end, 0);
        }
    }

    // 2. Sliced GEMV with fused output Hadamard + GDN conv1d + SiLU epilogue
    {
        const int n_tiles = size_n / 16;
        const int warps = exl3_gemv_mr_warps(size_k, n_tiles, bszm_out);
        const int m_tile = exl3_gemv_mr_row_tile(size_m);
        const int core = exl3_gemv_core_mode();
        const int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, bszm_out, warps);
        const bool batch_seg = exl3_rocm_gemv_batch_seg_enabled();
        const int conv_hist_i = conv_history ? 1 : 0;
        dim3 grid(n_tiles / tpb, bszm_out);
        dim3 block(warps * 32);
        size_t smem = exl3_gemv_mr_smem_bytes(warps, m_tile);

        #define LAUNCH_CONV_M(bits_val, warps_val, m_val) \
            hipLaunchKernelGGL((exl3_gemv_mr_dot_conv1d<bits_val, warps_val, m_val>), \
                grid, block, smem, stream, \
                pb, B_ptr_ptr, svh_ptr_ptr, A_had_ptr, size_k, size_n, size_m, \
                size_n_list_ptr, c_list_ptr, n_stride_list_ptr, had_src_list_ptr, \
                conv_col_off_list_ptr, conv_weight_ptr, conv_bias_ptr, conv_out_ptr, \
                conv_dim, conv_state_size, conv_K, conv_bsz, conv_hist_i, core, tpb, batch_seg);
        #define LAUNCH_CONV_W(bits_val, warps_val) \
            switch (m_tile) { \
                case 1: LAUNCH_CONV_M(bits_val, warps_val, 1) break; \
                case 2: LAUNCH_CONV_M(bits_val, warps_val, 2) break; \
                default: LAUNCH_CONV_M(bits_val, warps_val, 4) break; \
            }
        #define LAUNCH_CONV_K(bits_val) \
            switch (warps) { \
                case 4:  LAUNCH_CONV_W(bits_val, 4)  break; \
                case 8:  LAUNCH_CONV_W(bits_val, 8)  break; \
                case 16: LAUNCH_CONV_W(bits_val, 16) break; \
            }
        switch (K)
        {
            case 1: LAUNCH_CONV_K(1); break;
            case 2: LAUNCH_CONV_K(2); break;
            case 3: LAUNCH_CONV_K(3); break;
            case 4: LAUNCH_CONV_K(4); break;
            case 5: LAUNCH_CONV_K(5); break;
            case 6: LAUNCH_CONV_K(6); break;
            case 7: LAUNCH_CONV_K(7); break;
            case 8: LAUNCH_CONV_K(8); break;
            case EXL3_HALF_BITS(1): LAUNCH_CONV_K(EXL3_HALF_BITS(1)); break;
            case EXL3_HALF_BITS(2): LAUNCH_CONV_K(EXL3_HALF_BITS(2)); break;
            case EXL3_HALF_BITS(3): LAUNCH_CONV_K(EXL3_HALF_BITS(3)); break;
        }
        #undef LAUNCH_CONV_K
        #undef LAUNCH_CONV_W
        #undef LAUNCH_CONV_M
    }
    return true;
}

#undef LAUNCH_MR
#undef LAUNCH_MR_K
#undef LAUNCH_MR_CB
#undef LAUNCH_MR_W
#undef LAUNCH_MR_M

// =============================================================================
// Routed-MoE decode in four launches: exl3_rocm::moe_decode
// =============================================================================
//
// The per-token MoE route runs a routed expert block as exl3_mgemm(gate) +
// exl3_mgemm(up) + silu_mul + exl3_mgemm(down, weighted): seven dependent
// launches per layer at m == 1 (each mgemm is a rotation + a dot kernel here),
// and every one of them costs a command-processor gap on top of its run time --
// decode is GPU-bound (the host runs ahead), so launches are paid in GPU time.
// This op runs the same arithmetic in four:
//
//   1. exl3_moe_dec_had_gu    rotate each token's input once per (slot, gate|up)
//                             into yh -- slot j < S is gate[sel[j]], j >= S is
//                             up[sel[j - S]]; token = (j mod S) / top_k, read in
//                             place (no replicated input rows at bsz > 1)
//   2. exl3_moe_dec_dot       gate and up as one 2S-slot split-K GEMV (the
//                             multi-row body, row tile 1, fused output rotation)
//   3. exl3_moe_dec_had_act   silu(gate) * up in registers (act_mul_kernel_h's
//                             half2 arithmetic and act_limit clamp, verbatim),
//                             rotated with the down projection's suh into A_had
//   4. exl3_moe_dec_dot       down, weighted, with the mgemv fused epilogue's
//                             grouped reduce: token t's routed sum -> out row t
//
// Every value is the one the four-mgemm route produces: the rotations, dot core
// and epilogues are the same functions; the split-K wave count is sized from one
// token's slot count per matrix (top_k), exactly the rule the separate calls
// apply; the activation is elementwise in the same half2 ops. Pointer tables:
// gate and up concatenated (2E entries, built once at load). SILU with a gated
// MLP only; the caller falls back to the mgemm route otherwise.

// exl3_moe_silu_h2 and exl3_moe_had_in_128_v are defined in exl3_moe_fold_rdna.cuh.

// fp32 activation helpers (matching exl3_moe_coop_kernel.cuh verbatim)
__device__ __forceinline__ float exl3_moe_act_silu(float x)
{
    return x * __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float exl3_moe_act_gelu(float x)
{
    const float c = 0.797884560803f;
    float t = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh_opt(t));
}

__device__ __forceinline__ float exl3_moe_act_relu2(float x)
{
    x = fmaxf(0.0f, x);
    return x * x;
}

__device__ __forceinline__ float exl3_moe_act_gate(int act, bool gated, float g, float u, float limit, float limit2)
{
    if (act == MOE_COOP_ACT_SILU_OAI)
    {
        if (limit != 0.0f)
        {
            g = fminf(g, limit);
            u = fminf(fmaxf(u, -limit), limit);
        }
        float glu = g * (1.0f / (1.0f + __expf(-1.702f * g)));
        return (u + 1.0f) * glu;
    }
    if (act == MOE_COOP_ACT_SOFTCAP)
    {
        float gc = limit * tanhf(g / limit);
        float uc = limit2 * tanhf(u / limit2);
        return gc * (1.0f / (1.0f + __expf(-g))) * uc;
    }
    if (act == MOE_COOP_ACT_CLAMPED_RELU2)
    {
        if (u <= 0.0f) return 0.0f;
        float r = limit * tanhf(u / limit);
        return r * r;
    }
    float x;
    if (!gated) x = fmaxf(0.0f, u);
    else if (act == MOE_COOP_ACT_SILU) x = exl3_moe_act_silu(g);
    else if (act == MOE_COOP_ACT_GELU) x = exl3_moe_act_gelu(g);
    else x = exl3_moe_act_relu2(g);
    if (limit != 0.0f)
    {
        u = fminf(fmaxf(u, -limit), limit);
        x = fminf(x, limit);
    }
    return x * u;
}

// 128-element input Hadamard directly from 4 fp32 values per lane
__device__ __forceinline__ void exl3_moe_had_in_128_f4
(
    float v0, float v1, float v2, float v3,
    half* output_ptr,
    const half* __restrict__ scale,
    const int lane
)
{
    half4 scales = ((const half4*) scale)[lane];
    v0 *= __low2float(scales.x);
    v1 *= __high2float(scales.x);
    v2 *= __low2float(scales.y);
    v3 *= __high2float(scales.y);

    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    shuffle_had_f4x32(h0, h1, h2, h3, lane);
    const float r_scale = 0.088388347648f;  // 1/sqrt(128)
    half4 out;
    out.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    out.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
    ((half4*) output_ptr)[lane] = out;
}

// -1 = auto (group at bsz >= 4, or bsz >= 2 when S / E >= 0.25), 0 = off, 1 = force on
static int exl3_rocm_moe_group_mode()
{
    const char* env = std::getenv("EXL3_ROCM_MOE_GROUP");
    if (!env) return -1;
    return atoi(env) != 0 ? 1 : 0;
}

// One-block (256-thread, 2-warp ballot) GPU planner fused into exl3_moe_dec_had_gu's extra block:
// groups active slots (S <= 64) by (local_expert, slot_idx) into runs of at most max_run (power of 2, <= 8)
// slots sharing the same expert, sorted descending by run count so the largest runs launch first.
__device__ __forceinline__ void exl3_moe_dec_build_groups
(
    Exl3GemvMrParams* __restrict__ pb,
    const int64_t* __restrict__ sel,
    const half* __restrict__ weights,
    const int S,
    const int min_expert,
    const int max_expert,
    const int max_run
)
{
    __shared__ int16_t sh_local[64];
    __shared__ int16_t sh_order[64];
    __shared__ int16_t sh_pos_in_exp[64];
    __shared__ int sh_run_start[65];
    __shared__ uint32_t sh_mask[2];
    __shared__ uint32_t sh_w_starts[2];
    __shared__ uint32_t sh_bm[9][2];
    __shared__ int sh_n_active;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    // 1. Load sel[t], check active, build 64-bit active mask via __ballot
    bool ok = false;
    int local_e = -1;
    if (t < S)
    {
        int64_t e = sel[t];
        ok = true;
        if (min_expert >= 0)
        {
            ok = (e >= min_expert && e < max_expert);
            e -= min_expert;
        }
        if (weights && __half2float(weights[t]) == 0.0f) ok = false;
        if (ok) local_e = (int) e;
    }
    if (warp < 2)
    {
        uint32_t bm = (uint32_t) __ballot(ok);
        if (lane == 0) sh_mask[warp] = bm;
        sh_local[t] = (int16_t) local_e;
    }
    __syncthreads();

    // 2. Single O(S) rank loop: compute both rank and pos_in_exp = rank - first
    if (warp < 2 && local_e >= 0)
    {
        int rank = 0;
        int first = 0;
        for (int u = 0; u < S; ++u)
        {
            const int eu = (int) sh_local[u];
            if (eu >= 0)
            {
                if (eu < local_e) { first++; rank++; }
                else if (eu == local_e && u < t) { rank++; }
            }
        }
        sh_order[rank] = (int16_t) t;
        sh_pos_in_exp[rank] = (int16_t) (rank - first);
    }
    if (t == 0)
    {
        uint64_t mask = (uint64_t) sh_mask[0] | ((uint64_t) sh_mask[1] << 32);
        pb->moe_active_mask = mask;
        sh_n_active = __popcll(mask);
    }
    __syncthreads();

    // 3. Identify run starts and prefix-sum with __ballot + __popc
    const int n_active = sh_n_active;
    const bool is_start = (t < n_active) && (((int) sh_pos_in_exp[t] & (max_run - 1)) == 0);
    uint32_t sb = 0;
    if (warp < 2)
    {
        sb = (uint32_t) __ballot(is_start);
        if (lane == 0) sh_w_starts[warp] = (uint32_t) __popc(sb);
    }
    __syncthreads();

    const int ng = (int) (sh_w_starts[0] + sh_w_starts[1]);
    if (warp < 2 && is_start)
    {
        const int run_id = (warp ? (int) sh_w_starts[0] : 0) + __popc(sb & ((1u << lane) - 1));
        sh_run_start[run_id] = t;
    }
    if (t == 0)
    {
        sh_run_start[ng] = n_active;
        pb->moe_num_groups = ng;
        pb->moe_active_slots = n_active;
    }
    __syncthreads();

    // 4. Sort groups descending by cnt (1..max_run) via 1-barrier ballot bitmasks
    int start = 0;
    int my_cnt = 0;
    if (t < ng)
    {
        start = sh_run_start[t];
        my_cnt = sh_run_start[t + 1] - start;
    }
    if (warp < 2)
    {
        for (int c = 1; c <= max_run; ++c)
        {
            uint32_t bm = (uint32_t) __ballot(my_cnt == c);
            if (lane == 0) sh_bm[c][warp] = bm;
        }
    }
    __syncthreads();

    if (t < ng)
    {
        int dst_g = 0;
        for (int c = max_run; c > my_cnt; --c)
            dst_g += __popc(sh_bm[c][0]) + __popc(sh_bm[c][1]);
        if (warp == 1) dst_g += __popc(sh_bm[my_cnt][0]);
        dst_g += __popc(sh_bm[my_cnt][warp] & ((1u << lane) - 1));

        pb->moe_group_expert[dst_g] = (int) sh_local[sh_order[start]];
        pb->moe_group_count[dst_g] = my_cnt;
        for (int r = 0; r < my_cnt; ++r)
            pb->moe_group_slots[dst_g][r] = (int) sh_order[start + r];
    }
}

static __global__
__launch_bounds__(256)
void exl3_moe_dec_had_gu
(
    Exl3GemvMrParams* __restrict__ pb,
    const half* __restrict__ y,            // (bsz, H_in)
    const int64_t* __restrict__ sel,       // (S)
    const half* __restrict__ weights,      // (S)
    const uintptr_t* __restrict__ suh_gu,  // (n_proj * E)
    half* __restrict__ yh,                 // (n_proj * S, size_k)
    const int H_in,
    const int size_k,
    const int S,
    const int top_k,
    const int E,
    const int n_proj,
    const int rot_blocks,
    const int build_groups,
    const int min_expert,
    const int max_expert,
    const int max_run
)
{
    if (build_groups && (int) blockIdx.x == rot_blocks)
    {
        exl3_moe_dec_build_groups(pb, sel, weights, S, min_expert, max_expert, max_run);
        return;
    }
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= n_proj * S * k_segs) return;
    const int j = warp_id / k_segs;
    const int seg = warp_id % k_segs;
    const int js = j < S ? j : j - S;
    int64_t e = sel[js];
    if (min_expert >= 0)
    {
        if (e < min_expert || e >= max_expert) return;
        e -= min_expert;
    }
    const int mat = (int) e + (j < S ? 0 : E);
    const int token = js / top_k;
    const half* suh = (const half*) suh_gu[mat];
    if (H_in == size_k)
    {
        exl3_gemv_had_in_128(y + (int64_t) token * H_in + seg * 128,
                             yh + (int64_t) j * size_k + seg * 128, suh + seg * 128, lane);
    }
    else
    {
        const int col = seg * 128 + lane * 4;
        const half* xr = y + (int64_t) token * H_in;
        half4 v;
        if (col + 3 < H_in)
        {
            v = ((const half4*) (xr + col))[0];
        }
        else
        {
            half h0 = (col + 0 < H_in) ? xr[col + 0] : __float2half(0.0f);
            half h1 = (col + 1 < H_in) ? xr[col + 1] : __float2half(0.0f);
            half h2 = (col + 2 < H_in) ? xr[col + 2] : __float2half(0.0f);
            half h3 = (col + 3 < H_in) ? xr[col + 3] : __float2half(0.0f);
            v.x = __halves2half2(h0, h1);
            v.y = __halves2half2(h2, h3);
        }
        exl3_moe_had_in_128_v(v, yh + (int64_t) j * size_k + seg * 128, suh + seg * 128, lane);
    }
}

static __global__
__launch_bounds__(256)
void exl3_moe_dec_had_act
(
    const half* __restrict__ gu,           // (n_proj * S, size_k): gate then up if gated, else up
    const int64_t* __restrict__ sel,       // (S)
    const uintptr_t* __restrict__ suh_d,   // (E)
    const uintptr_t* __restrict__ g_bias,  // (E) or nullptr
    const uintptr_t* __restrict__ u_bias,  // (E) or nullptr
    half* __restrict__ a_had,              // (S, size_k)
    const int size_k,
    const int S,
    const int act,
    const int gated,
    const float act_limit,
    const float act_limit2,
    const int min_expert,
    const int max_expert
)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= S * k_segs) return;
    const int j = warp_id / k_segs;
    const int seg = warp_id % k_segs;
    int64_t e = sel[j];
    if (min_expert >= 0)
    {
        if (e < min_expert || e >= max_expert) return;
        e -= min_expert;
    }
    const int local = (int) e;
    const int64_t off = (int64_t) j * size_k + seg * 128;
    const half* suh = (const half*) suh_d[local];

    // Fast path for the default gated SiLU without biases: exact half2 arithmetic of act_mul_kernel_h
    if (gated && act == MOE_COOP_ACT_SILU && !g_bias && !u_bias)
    {
        half4 g = ((const half4*) (gu + off))[lane];
        half4 u = ((const half4*) (gu + (int64_t) S * size_k + off))[lane];
        half2 xg[2] = { g.x, g.y };
        half2 yu[2] = { u.x, u.y };
        #pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            half2 x2 = exl3_moe_silu_h2(xg[i]);
            half2 y2 = yu[i];
            if (act_limit != 0.0f)
            {
                y2 = __hmax2(y2, __float2half2_rn(-act_limit));
                y2 = __hmin2(y2, __float2half2_rn(act_limit));
                x2 = __hmin2(x2, __float2half2_rn(act_limit));
            }
            xg[i] = __hmul2(x2, y2);
        }
        half4 a;
        a.x = xg[0];
        a.y = xg[1];
        exl3_moe_had_in_128_v(a, a_had + off, suh + seg * 128, lane);
        return;
    }

    // General path: all activations (SILU / GELU / RELU2 / SILU_OAI / SOFTCAP), gated or non-gated,
    // with optional per-expert gate and up biases (fp32 arithmetic matching exl3_moe_coop).
    half4 uh = ((const half4*) (gu + (gated ? (int64_t) S * size_k : 0) + off))[lane];
    float u0 = __low2float(uh.x);
    float u1 = __high2float(uh.x);
    float u2 = __low2float(uh.y);
    float u3 = __high2float(uh.y);
    if (u_bias)
    {
        half4 ub = ((const half4*) (((const half*) u_bias[local]) + seg * 128))[lane];
        u0 += __low2float(ub.x);
        u1 += __high2float(ub.x);
        u2 += __low2float(ub.y);
        u3 += __high2float(ub.y);
    }

    float g0 = u0, g1 = u1, g2 = u2, g3 = u3;
    if (gated)
    {
        half4 gh = ((const half4*) (gu + off))[lane];
        g0 = __low2float(gh.x);
        g1 = __high2float(gh.x);
        g2 = __low2float(gh.y);
        g3 = __high2float(gh.y);
        if (g_bias)
        {
            half4 gb = ((const half4*) (((const half*) g_bias[local]) + seg * 128))[lane];
            g0 += __low2float(gb.x);
            g1 += __high2float(gb.x);
            g2 += __low2float(gb.y);
            g3 += __high2float(gb.y);
        }
    }

    const bool bgated = gated != 0;
    float a0 = exl3_moe_act_gate(act, bgated, g0, u0, act_limit, act_limit2);
    float a1 = exl3_moe_act_gate(act, bgated, g1, u1, act_limit, act_limit2);
    float a2 = exl3_moe_act_gate(act, bgated, g2, u2, act_limit, act_limit2);
    float a3 = exl3_moe_act_gate(act, bgated, g3, u3, act_limit, act_limit2);
    exl3_moe_had_in_128_f4(a0, a1, a2, a3, a_had + off, suh + seg * 128, lane);
}

// Gate|up (weighted = false: 2S slots, table split at S) or down (weighted: S slots)
template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_moe_dec_dot
(
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ B_list,
    const uintptr_t* __restrict__ svh_list,
    const int64_t* __restrict__ sel,
    const half* __restrict__ weights,      // (S) for the weighted form, else nullptr
    const half* __restrict__ A_had,        // (slots, size_k)
    void* __restrict__ C,                  // (slots, size_n)
    float* __restrict__ out_dst,           // (num_tokens, out_ld) trimmed output, or nullptr
    const int out_ld,
    const int size_k,
    const int size_n,
    const int S,
    const int E,
    const int num_tokens,
    const int core,
    const int tpb,
    const bool batch_seg
)
{
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;
    const int n_segs = size_n / 128;
    const int js = j < S ? j : j - S;
    const int mat = (int) sel[js] + (j < S ? 0 : E);
    const int64_t row_off = (int64_t) j * size_n;

    if (weights)
    {
        const float w_scale = 0.088388347648f * __half2float(weights[j]);
        exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 1>
        (
            A_had + (int64_t) j * size_k, size_k, (const uint16_t*) B_list[mat], size_k, n_tiles, tile_n,
            C, row_off, size_n, 1, (const half*) svh_list[mat],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb, batch_seg,
            w_scale, pb->red_counters, S, size_n, num_tokens, out_dst, out_ld
        );
    }
    else
    {
        exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 1>
        (
            A_had + (int64_t) j * size_k, size_k, (const uint16_t*) B_list[mat], size_k, n_tiles, tile_n,
            C, row_off, size_n, 1, (const half*) svh_list[mat],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb, batch_seg
        );
    }
}

static void exl3_moe_dec_launch_dot
(
    Exl3GemvMrParams* pb, const uintptr_t* B_list, const uintptr_t* svh_list, const int64_t* sel,
    const half* weights, const half* A_had, void* C, float* out_dst, int out_ld, int size_k, int size_n, int S, int E,
    int num_tokens, int slots, int top_k, int K, int cb, bool c_fp32, int device, cudaStream_t stream
)
{
    const int n_tiles = size_n / 16;
    // One token's slots per matrix: the rule the separate per-matrix calls apply
    const int warps = exl3_gemv_mr_warps(size_k, n_tiles, top_k);
    const int core = exl3_gemv_core_mode();
    const int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, slots, warps);
    const bool batch_seg = exl3_rocm_gemv_batch_seg_enabled();
    dim3 grid(n_tiles / tpb, slots);
    dim3 block(warps * 32);
    size_t smem = exl3_gemv_mr_smem_bytes(warps, 1);

    #define MOE_DEC_L3(bits_val, codebook, warps_val) \
        if (c_fp32) hipLaunchKernelGGL((exl3_moe_dec_dot<bits_val, true, codebook, warps_val>), grid, block, smem, stream, \
            pb, B_list, svh_list, sel, weights, A_had, C, out_dst, out_ld, size_k, size_n, S, E, num_tokens, core, tpb, batch_seg); \
        else hipLaunchKernelGGL((exl3_moe_dec_dot<bits_val, false, codebook, warps_val>), grid, block, smem, stream, \
            pb, B_list, svh_list, sel, weights, A_had, C, out_dst, out_ld, size_k, size_n, S, E, num_tokens, core, tpb, batch_seg);
    #define MOE_DEC_L2(bits_val, codebook) \
        switch (warps) { \
            case 4:  MOE_DEC_L3(bits_val, codebook, 4)  break; \
            case 8:  MOE_DEC_L3(bits_val, codebook, 8)  break; \
            case 16: MOE_DEC_L3(bits_val, codebook, 16) break; \
        }
    #define MOE_DEC_L1(bits_val) \
        switch (cb) { \
            case 0: MOE_DEC_L2(bits_val, 0) break; \
            case 1: MOE_DEC_L2(bits_val, 1) break; \
            case 2: MOE_DEC_L2(bits_val, 2) break; \
        }
    switch (K)
    {
        case 1: MOE_DEC_L1(1) break;
        case 2: MOE_DEC_L1(2) break;
        case 3: MOE_DEC_L1(3) break;
        case 4: MOE_DEC_L1(4) break;
        case 5: MOE_DEC_L1(5) break;
        case 6: MOE_DEC_L1(6) break;
        case 7: MOE_DEC_L1(7) break;
        case 8: MOE_DEC_L1(8) break;
        case EXL3_HALF_BITS(1): MOE_DEC_L2(EXL3_HALF_BITS(1), 2) break;
        case EXL3_HALF_BITS(2): MOE_DEC_L2(EXL3_HALF_BITS(2), 2) break;
        case EXL3_HALF_BITS(3): MOE_DEC_L2(EXL3_HALF_BITS(3), 2) break;
    }
    #undef MOE_DEC_L1
    #undef MOE_DEC_L2
    #undef MOE_DEC_L3
}

// -----------------------------------------------------------------------------
// Grouped multi-row MoE dot core & epilogues (TILES core only; reads each unique
// expert's weights once for up to M colliding slots, reading/writing rows at their
// original slot indices so gate/up/act/down stay bit-identical to ungrouped).
// -----------------------------------------------------------------------------

template <int bits, int cb, int M, int U, int T>
__device__ __forceinline__ void exl3_moe_dot_tile_tiles_idx
(
    const half* __restrict__ A,
    const int lda,
    const int* slots,
    const uint16_t* __restrict__ B,
    const int n_tiles,
    const int tile_n,
    const int lane,
    const int kb_begin,
    const int kb_end,
    float* out,
    const int rows_valid
)
{
    A = exl3_uni_ptr(A);
    B = exl3_uni_ptr(B);
    const int n_tiles_u = exl3_uni(n_tiles);
    const int tile_n_u = exl3_uni(tile_n);
    const int kb_begin_u = exl3_uni(kb_begin);
    const int kb_end_u = exl3_uni(kb_end);
    const int lda_u = exl3_uni(lda);

    constexpr int tile_bytes = Exl3Width<bits>::tile_bytes;
    const Exl3LanePlan<bits> lp = exl3_lane_plan<bits>(lane);
    constexpr int R = Exl3LanePlan<bits>::R;
    uint32_t off[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) off[i] = lp.off[i];
    uint32_t a_off = (uint32_t) (lane & 3) * 4;

    float accA[T * M], accB[T * M];
    #pragma unroll
    for (int r = 0; r < T * M; ++r) { accA[r] = 0.0f; accB[r] = 0.0f; }

    const uint32_t b_stride = (uint32_t) n_tiles_u * tile_bytes;
    exl3_g_char* b_c = (exl3_g_char*) (const char*) B + ((size_t) kb_begin_u * n_tiles_u + tile_n_u) * tile_bytes;
    const char* a_c = (const char*) (A + kb_begin_u * 16);
    const int lda_b = lda_u * 2;
    uint32_t a_row[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) a_row[r] = (uint32_t) (exl3_uni(slots[r]) * lda_b);

    int k = kb_begin_u;
    if constexpr (U > 1)
    {
        for (; k + U <= kb_end_u; k += U)
        {
            exl3_tiles_step<bits, cb, M, false, U, T>(a_c, a_row, b_c, b_stride, off, a_off, lp, accA, accB);
            b_c += (size_t) U * b_stride;
            a_c += U * 32;
        }
    }
    for (; k < kb_end_u; k++)
    {
        exl3_tiles_step<bits, cb, M, false, 1, T>(a_c, a_row, b_c, b_stride, off, a_off, lp, accA, accB);
        b_c += b_stride;
        a_c += 32;
    }

    #pragma unroll
    for (int r = 0; r < T * M; ++r)
    {
        accA[r] += __shfl_xor(accA[r], 1, 32);
        accA[r] += __shfl_xor(accA[r], 2, 32);
        accB[r] += __shfl_xor(accB[r], 1, 32);
        accB[r] += __shfl_xor(accB[r], 2, 32);
        float vA = __shfl(accA[r], (lane & 7) * 4, 32);
        float vB = __shfl(accB[r], (lane & 7) * 4, 32);
        out[r] = (lane & 8) ? vB : vA;
    }
}

template <int bits, int cb, int WARPS_PER_BLOCK, int M, int T>
__device__ __forceinline__ void exl3_moe_dot_tile_splitk_t_idx
(
    const int tpb,
    const half* __restrict__ A,
    const int lda,
    const int* slots,
    const uint16_t* __restrict__ B,
    const int size_k,
    const int n_tiles,
    const int tile_n0,
    const int warp_id,
    const int lane,
    float* sh_red,
    float* out,
    const int rows_valid
)
{
    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int kb0 = exl3_uni(warp_id) * chunk;
    const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;

    float acc[T * M];
    #pragma unroll
    for (int i = 0; i < T * M; ++i) acc[i] = 0.0f;
    if (kb0 < kb1)
    {
        if constexpr (M == 1)
        {
            const half* A_row = A + (int64_t) exl3_uni(slots[0]) * lda;
            if (T > 1 && tpb == T)
                exl3_gemv_dot_tile_tiles<bits, cb, 1, false, exl3_tiles_u_splitk<bits, 1, T>(), T>
                    (A_row, lda, B, n_tiles, tile_n0, lane, kb0, kb1, acc, 1);
            else
                exl3_gemv_dot_tile_tiles<bits, cb, 1, false, exl3_tiles_u_splitk<bits, 1, 1>(), 1>
                    (A_row, lda, B, n_tiles, tile_n0, lane, kb0, kb1, acc, 1);
        }
        else
        {
            if (T > 1 && tpb == T)
                exl3_moe_dot_tile_tiles_idx<bits, cb, M, exl3_tiles_u_splitk<bits, M, T>(), T>
                    (A, lda, slots, B, n_tiles, tile_n0, lane, kb0, kb1, acc, rows_valid);
            else
                exl3_moe_dot_tile_tiles_idx<bits, cb, M, exl3_tiles_u_splitk<bits, M, 1>(), 1>
                    (A, lda, slots, B, n_tiles, tile_n0, lane, kb0, kb1, acc, rows_valid);
        }
    }

    if (lane < 16)
    {
        #pragma unroll
        for (int i = 0; i < T * M; ++i)
            if (i < tpb * M) sh_red[(warp_id * T * M + i) * 16 + lane] = acc[i];
    }
    __syncthreads();

    if (warp_id == 0 && lane < 16)
    {
        #pragma unroll
        for (int i = 0; i < T * M; ++i)
        {
            if (i >= tpb * M) break;
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w)
                total += sh_red[(w * T * M + i) * 16 + lane];
            out[i] = total;
        }
    }
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M>
__device__ __forceinline__ void exl3_moe_dec_dot_grouped_body
(
    const half* __restrict__ A_base,
    const uint16_t* __restrict__ B,
    const half* __restrict__ svh,
    const half* __restrict__ d_bias,
    const half* __restrict__ weights,
    void* __restrict__ C_base,
    float* __restrict__ out_dst,
    const int out_ld,
    const int* slots,
    const int cnt,
    const int size_k,
    const int size_n,
    const int n_tiles,
    const int tile_n,
    int* seg_counters,
    int* red_counters,
    const int active_slots,
    const uint64_t active_mask,
    const int top_k,
    const int num_tokens,
    const int warp_id,
    const int lane,
    const int tpb,
    const bool batch_seg
)
{
    extern __shared__ char shared_mem[];
    float* sh_red = (float*) shared_mem;
    constexpr int T = EXL3_GEMV_TILES_TMAX;
    float acc[T * M];

    exl3_moe_dot_tile_splitk_t_idx<bits, cb, WARPS_PER_BLOCK, M, T>
    (
        tpb, A_base, size_k, slots, B, size_k, n_tiles, tile_n,
        warp_id, lane, sh_red, acc, cnt
    );
    if (warp_id != 0) return;

    const int step = batch_seg ? tpb : 1;
    for (int ti0 = 0; ti0 < tpb; ti0 += step)
    {
        if (lane < 16)
        {
            for (int ti = ti0; ti < ti0 + step; ++ti)
            {
                const int tn = tile_n + ti;
                #pragma unroll
                for (int r = 0; r < M; ++r)
                {
                    if (r >= cnt) break;
                    const int64_t out_idx = (int64_t) slots[r] * size_n + tn * 16 + lane;
                    if constexpr (c_fp32)
                        ((float*) C_base)[out_idx] = acc[ti * M + r];
                    else
                        ((half*) C_base)[out_idx] = __float2half(acc[ti * M + r]);
                }
            }
        }

        __threadfence();
        int old = 0;
        const int seg = (tile_n + ti0) / 8;
        if (lane == 0) old = atomicAdd(seg_counters + seg, step);
        old = __shfl(old, 0, 32);
        if (old != 8 - step) continue;

        __threadfence();
        if (lane == 0) seg_counters[seg] = 0;

        if constexpr (c_fp32)
        {
            // Weighted down projection (with optional per-expert bias applied before routing weight)
            if (d_bias)
            {
                half4 bh = ((const half4*) (d_bias + seg * 128))[lane];
                const float b0 = __low2float(bh.x);
                const float b1 = __high2float(bh.x);
                const float b2 = __low2float(bh.y);
                const float b3 = __high2float(bh.y);
                #pragma unroll
                for (int r = 0; r < M; ++r)
                {
                    if (r >= cnt) break;
                    const float rw = __half2float(weights[slots[r]]);
                    const int64_t seg_off = (int64_t) slots[r] * size_n + (int64_t) seg * 128;
                    float4 v = exl3_gemv_had_out_128_f_reg(((const float*) C_base) + seg_off, svh + seg * 128, 0.088388347648f, lane);
                    v.x = (v.x + b0) * rw;
                    v.y = (v.y + b1) * rw;
                    v.z = (v.z + b2) * rw;
                    v.w = (v.w + b3) * rw;
                    ((float4*) (((float*) C_base) + seg_off))[lane] = v;
                }
            }
            else
            {
                #pragma unroll
                for (int r = 0; r < M; ++r)
                {
                    if (r >= cnt) break;
                    const float w_scale = 0.088388347648f * __half2float(weights[slots[r]]);
                    const int64_t seg_off = (int64_t) slots[r] * size_n + (int64_t) seg * 128;
                    exl3_gemv_had_out_128_f(((float*) C_base) + seg_off, svh + seg * 128, w_scale, lane);
                }
            }

            __threadfence();
            if (lane == 0) old = atomicAdd(red_counters + seg, cnt);
            old = __shfl(old, 0, 32);
            if (old + cnt != active_slots) continue;

            __threadfence();
            if (lane == 0) red_counters[seg] = 0;
            const int col0 = seg * 128 + lane;
            for (int t = 0; t < num_tokens; ++t)
            {
                const float* C_ = ((const float*) C_base) + (int64_t) t * top_k * size_n + col0;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int jj = 0; jj < top_k; ++jj)
                {
                    if ((active_mask >> (t * top_k + jj)) & 1ULL)
                    {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) sum[c] += C_[c * 32];
                    }
                    C_ += size_n;
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    const int col = col0 + c * 32;
                    if (col < out_ld)
                        out_dst[(int64_t) t * out_ld + col] = sum[c];
                }
            }
        }
        else
        {
            // Unweighted gate|up projection
            #pragma unroll
            for (int r = 0; r < M; ++r)
            {
                if (r >= cnt) break;
                const int64_t seg_off = (int64_t) slots[r] * size_n + (int64_t) seg * 128;
                exl3_gemv_had_out_128_h(((half*) C_base) + seg_off, svh + seg * 128, 0.088388347648f, lane);
            }
        }
    }
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_moe_dec_dot_grouped
(
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ B_list,
    const uintptr_t* __restrict__ svh_list,
    const uintptr_t* __restrict__ d_bias_list,
    const half* __restrict__ weights,
    const half* __restrict__ A_had,
    void* __restrict__ C,
    float* __restrict__ out_dst,
    const int out_ld,
    const int size_k,
    const int size_n,
    const int S,
    const int E,
    const int n_proj,
    const int top_k,
    const int num_tokens,
    const int tpb,
    const bool batch_seg
)
{
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int by = blockIdx.y;
    const int g = (n_proj == 2) ? (by >> 1) : by;
    const int proj = (n_proj == 2) ? (by & 1) : 0;
    const int tile_n = blockIdx.x * tpb;
    const int ng = pb->moe_num_groups;

    if (ng == 0)
    {
        if constexpr (c_fp32)
        {
            if (by == 0 && warp_id == 0 && lane < 16)
            {
                for (int t = 0; t < num_tokens; ++t)
                    for (int ti = 0; ti < tpb; ++ti)
                    {
                        const int col = (tile_n + ti) * 16 + lane;
                        if (col < out_ld) out_dst[(int64_t) t * out_ld + col] = 0.0f;
                    }
            }
        }
        return;
    }
    if (g >= ng) return;

    const int expert = pb->moe_group_expert[g];
    const int cnt = pb->moe_group_count[g];
    const int last_slot = pb->moe_group_slots[g][cnt - 1];
    int slots[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        slots[r] = (r < cnt) ? pb->moe_group_slots[g][r] : last_slot;

    const int mat = expert + (proj ? E : 0);
    const int n_tiles = size_n / 16;
    const int n_segs = size_n / 128;
    const half* A_base = A_had + (proj ? (int64_t) S * size_k : 0);
    void* C_base = proj ? (void*) (((half*) C) + (int64_t) S * size_n) : C;
    int* seg_ctr = pb->seg_counters + (g * n_proj + proj) * n_segs;
    const uint16_t* B = (const uint16_t*) B_list[mat];
    const half* svh = (const half*) svh_list[mat];
    const half* d_bias = (c_fp32 && d_bias_list) ? (const half*) d_bias_list[expert] : nullptr;
    const int active_slots = pb->moe_active_slots;
    const uint64_t active_mask = pb->moe_active_mask;

    if (cnt == 1)
    {
        exl3_moe_dec_dot_grouped_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 1>(
            A_base, B, svh, d_bias, weights, C_base, out_dst, out_ld, slots, 1,
            size_k, size_n, n_tiles, tile_n, seg_ctr, pb->red_counters,
            active_slots, active_mask, top_k, num_tokens, warp_id, lane, tpb, batch_seg);
    }
    else if (cnt == 2)
    {
        exl3_moe_dec_dot_grouped_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 2>(
            A_base, B, svh, d_bias, weights, C_base, out_dst, out_ld, slots, 2,
            size_k, size_n, n_tiles, tile_n, seg_ctr, pb->red_counters,
            active_slots, active_mask, top_k, num_tokens, warp_id, lane, tpb, batch_seg);
    }
    else if (cnt <= 4)
    {
        exl3_moe_dec_dot_grouped_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 4>(
            A_base, B, svh, d_bias, weights, C_base, out_dst, out_ld, slots, cnt,
            size_k, size_n, n_tiles, tile_n, seg_ctr, pb->red_counters,
            active_slots, active_mask, top_k, num_tokens, warp_id, lane, tpb, batch_seg);
    }
    else
    {
        exl3_moe_dec_dot_grouped_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 8>(
            A_base, B, svh, d_bias, weights, C_base, out_dst, out_ld, slots, cnt,
            size_k, size_n, n_tiles, tile_n, seg_ctr, pb->red_counters,
            active_slots, active_mask, top_k, num_tokens, warp_id, lane, tpb, batch_seg);
    }
}

static void exl3_moe_dec_launch_dot_grouped
(
    Exl3GemvMrParams* pb, const uintptr_t* B_list, const uintptr_t* svh_list,
    const uintptr_t* d_bias_list, const half* weights, const half* A_had, void* C,
    float* out_dst, int out_ld, int size_k, int size_n, int S, int E, int n_proj,
    int num_tokens, int slots, int top_k, int K, int cb, bool c_fp32,
    int max_run, int device, cudaStream_t stream
)
{
    const int n_tiles = size_n / 16;
    const int warps = exl3_gemv_mr_warps(size_k, n_tiles, top_k);
    const int tpb = exl3_gemv_tiles_tpb(EXL3_GEMV_CORE_TILES, device, n_tiles, slots, warps);
    const bool batch_seg = exl3_rocm_gemv_batch_seg_enabled();
    dim3 grid(n_tiles / tpb, slots);
    dim3 block(warps * 32);
    size_t smem = exl3_gemv_mr_smem_bytes(warps, max_run);

    #define MOE_DEC_G3(bits_val, codebook, warps_val) \
        if (c_fp32) hipLaunchKernelGGL((exl3_moe_dec_dot_grouped<bits_val, true, codebook, warps_val>), grid, block, smem, stream, \
            pb, B_list, svh_list, d_bias_list, weights, A_had, C, out_dst, out_ld, size_k, size_n, S, E, n_proj, top_k, num_tokens, tpb, batch_seg); \
        else hipLaunchKernelGGL((exl3_moe_dec_dot_grouped<bits_val, false, codebook, warps_val>), grid, block, smem, stream, \
            pb, B_list, svh_list, d_bias_list, weights, A_had, C, out_dst, out_ld, size_k, size_n, S, E, n_proj, top_k, num_tokens, tpb, batch_seg);
    #define MOE_DEC_G2(bits_val, codebook) \
        switch (warps) { \
            case 4:  MOE_DEC_G3(bits_val, codebook, 4)  break; \
            case 8:  MOE_DEC_G3(bits_val, codebook, 8)  break; \
            case 16: MOE_DEC_G3(bits_val, codebook, 16) break; \
        }
    #define MOE_DEC_G1(bits_val) \
        switch (cb) { \
            case 0: MOE_DEC_G2(bits_val, 0) break; \
            case 1: MOE_DEC_G2(bits_val, 1) break; \
            case 2: MOE_DEC_G2(bits_val, 2) break; \
        }
    switch (K)
    {
        case 1: MOE_DEC_G1(1) break;
        case 2: MOE_DEC_G1(2) break;
        case 3: MOE_DEC_G1(3) break;
        case 4: MOE_DEC_G1(4) break;
        case 5: MOE_DEC_G1(5) break;
        case 6: MOE_DEC_G1(6) break;
        case 7: MOE_DEC_G1(7) break;
        case 8: MOE_DEC_G1(8) break;
        case EXL3_HALF_BITS(1): MOE_DEC_G2(EXL3_HALF_BITS(1), 2) break;
        case EXL3_HALF_BITS(2): MOE_DEC_G2(EXL3_HALF_BITS(2), 2) break;
        case EXL3_HALF_BITS(3): MOE_DEC_G2(EXL3_HALF_BITS(3), 2) break;
    }
    #undef MOE_DEC_G1
    #undef MOE_DEC_G2
    #undef MOE_DEC_G3
}

// Whether exl3_rocm_moe_decode takes a call of S slots (bsz * top_k) at these widths: the same bounds the
// op checks, for callers that fall back instead of raising
bool exl3_rocm_moe_decode_fits(int S, int Hi, int I, int Ho, int K_gu, int cb_gu, int K_d, int cb_d, bool gated)
{
    const int n_proj = gated ? 2 : 1;
    return Hi % 128 == 0 && I % 128 == 0 && Ho % 128 == 0
        && S > 0 && S <= 64
        && n_proj * S <= 128 && n_proj * S * (I / 128) <= EXL3_MGEMV_SEG_COUNTERS && Ho / 128 <= EXL3_MGEMV_RED_COUNTERS
        && S * (Ho / 128) <= EXL3_MGEMV_SEG_COUNTERS
        && I / 16 <= EXL3_GEMV_SPLITK_MAX_TILES && Ho / 16 <= EXL3_GEMV_SPLITK_MAX_TILES
        && cb_gu >= 0 && cb_gu <= 2 && cb_d >= 0 && cb_d <= 2
        && exl3_gemv_mr_k_ok(K_gu, cb_gu) && exl3_gemv_mr_k_ok(K_d, cb_d);
}

// cb: 0 = 3inst, 1 = mcg, 2 = mul1 (exl3_mgemm_gr's encoding). K: integer 1..8, or
// EXL3_HALF_BITS(k) = 16 + k for a k + 0.5 bpw mul1 matrix (the caller passes it only for
// half-rate layers, and only while EXL3_ROCM_HALF_GEMV is on)
void exl3_rocm_moe_decode
(
    const at::Tensor& y,            // (bsz, H_in) half (H_in <= Hi)
    const at::Tensor& sel,          // (bsz, top_k) int64
    const at::Tensor& weights,      // (bsz, top_k) half
    const at::Tensor& gu_trellis,   // (n_proj * E) int64 pointer tables (gate+up if gated, else up)
    const at::Tensor& gu_suh,
    const at::Tensor& gu_svh,
    const at::Tensor& d_trellis,    // (E)
    const at::Tensor& d_suh,
    const at::Tensor& d_svh,
    const c10::optional<at::Tensor>& g_bias,
    const c10::optional<at::Tensor>& u_bias,
    const c10::optional<at::Tensor>& d_bias,
    at::Tensor& yh,                 // (>= n_proj * S, Hi) half scratch
    at::Tensor& gu,                 // (>= n_proj * S, I) half scratch
    at::Tensor& a_had,              // (>= S, I) half scratch
    at::Tensor& out,                // (>= S, Ho) float scratch
    at::Tensor& out_dst,            // (bsz, H) float output (H <= Ho)
    int64_t K_gu,
    int64_t cb_gu,
    int64_t K_d,
    int64_t cb_d,
    int64_t act,
    bool gated,
    double act_limit,
    double act_limit2,
    int64_t min_expert,
    int64_t max_expert
)
{
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK_DTYPE(weights, kHalf);
    TORCH_CHECK_DTYPE(yh, kHalf);
    TORCH_CHECK_DTYPE(gu, kHalf);
    TORCH_CHECK_DTYPE(a_had, kHalf);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK_DTYPE(out_dst, kFloat);
    TORCH_CHECK(y.is_contiguous() && sel.is_contiguous() && weights.is_contiguous(), "moe_decode: inputs must be contiguous");
    TORCH_CHECK(yh.is_contiguous() && gu.is_contiguous() && a_had.is_contiguous() && out.is_contiguous() && out_dst.is_contiguous(), "moe_decode: buffers must be contiguous");

    const int bsz = (int) y.size(0);
    const int H_in = (int) y.size(-1);
    const int Hi = (int) yh.size(-1);
    const int top_k = (int) sel.size(-1);
    const int S = bsz * top_k;
    const int E = (int) d_trellis.size(0);
    const int I = (int) gu.size(-1);
    const int Ho = (int) out.size(-1);
    const int H = (int) out_dst.size(-1);
    const int n_proj = gated ? 2 : 1;
    TORCH_CHECK(H_in <= Hi && out_dst.size(0) == bsz && H <= Ho, "moe_decode: out_dst/input shape");
    TORCH_CHECK(sel.numel() == S && weights.numel() == S, "moe_decode: sel/weights shape");
    TORCH_CHECK(gu_trellis.size(0) == n_proj * E && gu_suh.size(0) == n_proj * E && gu_svh.size(0) == n_proj * E, "moe_decode: gate|up table length");
    TORCH_CHECK(Hi % 128 == 0 && I % 128 == 0 && Ho % 128 == 0, "moe_decode: dims must be multiples of 128");
    TORCH_CHECK(yh.numel() >= (int64_t) n_proj * S * Hi && gu.numel() >= (int64_t) n_proj * S * I
                && a_had.numel() >= (int64_t) S * I && out.numel() >= (int64_t) S * Ho, "moe_decode: scratch too small");
    TORCH_CHECK(S > 0 && S <= 64 && n_proj * S <= 128 && n_proj * S * (I / 128) <= EXL3_MGEMV_SEG_COUNTERS
                && Ho / 128 <= EXL3_MGEMV_RED_COUNTERS && S * (Ho / 128) <= EXL3_MGEMV_SEG_COUNTERS,
                "moe_decode: shape exceeds the arrival counters");
    TORCH_CHECK(I / 16 <= EXL3_GEMV_SPLITK_MAX_TILES && Ho / 16 <= EXL3_GEMV_SPLITK_MAX_TILES, "moe_decode: output too wide");
    TORCH_CHECK(cb_gu >= 0 && cb_gu <= 2 && cb_d >= 0 && cb_d <= 2
                && exl3_gemv_mr_k_ok((int) K_gu, (int) cb_gu) && exl3_gemv_mr_k_ok((int) K_d, (int) cb_d), "moe_decode: K/cb");

    int device = y.get_device();
    Exl3GemvMrParams* pb = exl3_moe_dec_param_block(device, true);
    TORCH_CHECK(pb, "moe_decode: parameter block allocation failed");

    const int64_t* sel_p = (const int64_t*) sel.data_ptr();
    const half* weights_p = (const half*) weights.data_ptr();
    const uintptr_t* g_bias_p = (gated && g_bias) ? (const uintptr_t*) g_bias->data_ptr() : nullptr;
    const uintptr_t* u_bias_p = u_bias ? (const uintptr_t*) u_bias->data_ptr() : nullptr;
    const uintptr_t* d_bias_p = d_bias ? (const uintptr_t*) d_bias->data_ptr() : nullptr;

    const bool need_grouped = (min_expert >= 0) || (d_bias_p != nullptr);
    const int grp_mode = exl3_rocm_moe_group_mode();
    const bool want_group = (grp_mode == 1) || (grp_mode < 0 && (bsz >= 4 || (bsz >= 2 && S * 4 >= E)));
    const bool use_grouped = need_grouped || (want_group && bsz > 1 && exl3_gemv_core_mode() == EXL3_GEMV_CORE_TILES);
    const int max_run = (bsz <= 1) ? 1 : (bsz <= 2 ? 2 : (bsz <= 4 ? 4 : 8));

    // 1. gate|up input rotation (+ fused 1-block group planner when grouped)
    {
        int rot_blocks = CEIL_DIVIDE(n_proj * S * (Hi / 128) * 32, 256);
        int blocks = rot_blocks + (use_grouped ? 1 : 0);
        hipLaunchKernelGGL(exl3_moe_dec_had_gu, dim3(blocks), dim3(256), 0, stream,
            pb, (const half*) y.data_ptr(), sel_p, weights_p, (const uintptr_t*) gu_suh.data_ptr(),
            (half*) yh.data_ptr(), H_in, Hi, S, top_k, E, n_proj, rot_blocks, use_grouped ? 1 : 0,
            (int) min_expert, (int) max_expert, max_run);
    }
    // 2. gate|up (or up-only) GEMV
    if (use_grouped)
    {
        exl3_moe_dec_launch_dot_grouped(pb, (const uintptr_t*) gu_trellis.data_ptr(), (const uintptr_t*) gu_svh.data_ptr(),
            nullptr, nullptr, (const half*) yh.data_ptr(), gu.data_ptr(), nullptr, 0, Hi, I, S, E, n_proj,
            1, n_proj * S, top_k, (int) K_gu, (int) cb_gu, false, max_run, device, stream);
    }
    else
    {
        exl3_moe_dec_launch_dot(pb, (const uintptr_t*) gu_trellis.data_ptr(), (const uintptr_t*) gu_svh.data_ptr(),
            sel_p, nullptr, (const half*) yh.data_ptr(), gu.data_ptr(), nullptr, 0, Hi, I, S, E, 1, n_proj * S, top_k,
            (int) K_gu, (int) cb_gu, false, device, stream);
    }
    // 3. activation (+ optional gate/up biases) + down input rotation
    {
        int blocks = CEIL_DIVIDE(S * (I / 128) * 32, 256);
        hipLaunchKernelGGL(exl3_moe_dec_had_act, dim3(blocks), dim3(256), 0, stream,
            (const half*) gu.data_ptr(), sel_p, (const uintptr_t*) d_suh.data_ptr(),
            g_bias_p, u_bias_p, (half*) a_had.data_ptr(), I, S, (int) act, gated ? 1 : 0,
            (float) act_limit, (float) act_limit2, (int) min_expert, (int) max_expert);
    }
    // 4. down GEMV, weighted, grouped per token -> trimmed out_dst
    if (use_grouped)
    {
        exl3_moe_dec_launch_dot_grouped(pb, (const uintptr_t*) d_trellis.data_ptr(), (const uintptr_t*) d_svh.data_ptr(),
            d_bias_p, weights_p, (const half*) a_had.data_ptr(), out.data_ptr(), (float*) out_dst.data_ptr(), H,
            I, Ho, S, 0, 1, bsz, S, top_k, (int) K_d, (int) cb_d, true, max_run, device, stream);
    }
    else
    {
        exl3_moe_dec_launch_dot(pb, (const uintptr_t*) d_trellis.data_ptr(), (const uintptr_t*) d_svh.data_ptr(),
            sel_p, weights_p, (const half*) a_had.data_ptr(), out.data_ptr(),
            (float*) out_dst.data_ptr(), H, I, Ho, S, 0, bsz,
            S, top_k, (int) K_d, (int) cb_d, true, device, stream);
    }
    cuda_check(cudaPeekAtLastError());
}


// =============================================================================
// Two-launch routed-MoE decode with expert-range masking: exl3_rocm_moe_decode_fx
// =============================================================================
//
// The routed decode route this branch ran before the upstream rewrite of exl3_rocm_moe_decode (token grouping,
// all activations and biases), kept in its own namespace next to it: gated SiLU experts without biases, an
// optional expert range (TP/EP ranks), and with EXL3_MOE_DEC_FUSE_IN the input rotations fused into the two dot
// kernels. The kernels share the multi-row GEMV body and epilogues above; their names only resolve inside the
// namespace, so they do not collide with the upstream route's.

namespace exl3_moe_fx {

// =============================================================================
// Two-launch routed-MoE decode (EXL3_MOE_DEC_FUSE_IN): gate|up (FUSE=1) and
// down (FUSE=2) rotate their own input into LDS per warp and reduce directly
// into out_dst (trimmed to H <= Ho). Callers fall back to upstream
// exl3_rocm_moe_decode when exl3_rocm_moe_decode_fx_fits returns false
// (including when the per-block LDS would exceed 64 KB).
// =============================================================================

// Gate|up (FUSE == 1, c_fp32 == false: 2S slots, table split at S) or
// down (FUSE == 2, c_fp32 == true: S slots, weighted grouped reduce).
// Each warp rotates only the 128-segments its split-K chunk touches into LDS
// (FUSE 1 from y, FUSE 2 from silu(gate) * up of gu), with no block barrier.
template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int FUSE>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_moe_dec_dot
(
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ B_list,
    const uintptr_t* __restrict__ svh_list,
    const int64_t* __restrict__ sel,
    const half* __restrict__ weights,      // (S) for FUSE == 2, else nullptr
    const half* __restrict__ A_src,        // FUSE 1: y (bsz, size_k); FUSE 2: gu (2S, size_k)
    void* __restrict__ C,                  // (slots, size_n)
    float* __restrict__ out_dst,           // FUSE 2: trimmed fp32 destination (bsz, out_ld), else nullptr
    const int out_ld,
    const int size_k,
    const int size_n,
    const int S,
    const int E,
    const int num_tokens,
    const int core,
    const int tpb,
    const int min_e,
    const int max_e,
    const uintptr_t* __restrict__ suh_list,             // input rotation scales
    const int top_k,                                    // FUSE 1: slot -> token
    const float act_limit,                              // FUSE 2
    const bool batch_seg
)
{
    static_assert(FUSE == 1 || FUSE == 2, "exl3_moe_fx: fused-rotation forms only");
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;
    const int n_segs = size_n / 128;
    const int js = j < S ? j : j - S;
    const int e_loc = exl3_moe_local(sel[js], min_e, max_e);
    const int64_t row_off = (int64_t) j * size_n;
    if (e_loc < 0)   // block-uniform: a pick on another rank
    {
        // Weighted (down): the slot still arrives at the grouped reduce as an all-zero row,
        // exl3_gemv_mr_dot_multi's rule for skipped slots. Unweighted (gate|up): nothing to do
        if constexpr (FUSE == 2)
            if (warp_id == 0)
                for (int t = 0; t < tpb; ++t)
                    exl3_gemv_mr_zero_epilogue<c_fp32>
                    (
                        C, row_off, size_n, tile_n + t, lane,
                        pb->seg_counters + j * n_segs + (tile_n + t) / 8,
                        pb->red_counters + (tile_n + t) / 8, S, num_tokens,
                        out_dst, out_ld
                    );
        return;
    }
    const int mat = e_loc + (j < S ? 0 : E);

    extern __shared__ char shared_mem[];
    half* sh_a = (half*) (shared_mem + WARPS_PER_BLOCK * EXL3_GEMV_TILES_TMAX * 16 * sizeof(float));
    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int kb0 = exl3_uni(warp_id) * chunk;
    const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;
    const half* suh = (const half*) suh_list[mat];
    if (kb0 < kb1)
    {
        for (int seg = kb0 / 8; seg < (kb1 + 7) / 8; ++seg)
        {
            if constexpr (FUSE == 1)
                exl3_gemv_had_in_128(A_src + (int64_t) (js / top_k) * size_k + seg * 128,
                                     sh_a + seg * 128, suh + seg * 128, lane);
            else
            {
                half4 a = exl3_moe_act_128(A_src, (int64_t) j * size_k + seg * 128,
                                           (int64_t) S * size_k, act_limit, lane);
                exl3_moe_had_in_128_v(a, sh_a + seg * 128, suh + seg * 128, lane);
            }
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

    if constexpr (FUSE == 2)
    {
        const float w_scale = 0.088388347648f * __half2float(weights[j]);
        exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 1, true>
        (
            sh_a, size_k, (const uint16_t*) B_list[mat], size_k, n_tiles, tile_n,
            C, row_off, size_n, 1, (const half*) svh_list[mat],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb, batch_seg,
            w_scale, pb->red_counters, S, size_n, num_tokens, out_dst, out_ld
        );
    }
    else
    {
        exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 1, true>
        (
            sh_a, size_k, (const uint16_t*) B_list[mat], size_k, n_tiles, tile_n,
            C, row_off, size_n, 1, (const half*) svh_list[mat],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb, batch_seg
        );
    }
}

// exl3_moe_dec_dot_fold (and its helpers) are defined in exl3_moe_fold_rdna.cuh and
// instantiated across parallel compilation units under rocm/quant/comp_units/.

static void exl3_moe_dec_launch_dot
(
    Exl3GemvMrParams* pb, const uintptr_t* B_list, const uintptr_t* svh_list, const int64_t* sel,
    const half* weights, const half* A_src, void* C, float* out_dst, int out_ld, int size_k, int size_n, int S, int E,
    int num_tokens, int slots, int top_k, int K, int cb, int device, cudaStream_t stream,
    int min_e, int max_e,
    int fuse, const uintptr_t* suh_list, float act_limit
)
{
    const int n_tiles = size_n / 16;
    // One token's slots per matrix: the rule the separate per-matrix calls apply
    const int warps = exl3_gemv_mr_warps(size_k, n_tiles, top_k);
    const int core = exl3_gemv_core_mode();
    const int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, slots, warps);
    const bool batch_seg = exl3_rocm_gemv_batch_seg_enabled();
    dim3 grid(n_tiles / tpb, slots);
    dim3 block(warps * 32);
    size_t smem = exl3_gemv_mr_smem_bytes(warps, 1) + (size_t) size_k * sizeof(half);

    #define MOE_DEC_L3(bits_val, codebook, warps_val) \
        if (fuse == 1) hipLaunchKernelGGL((exl3_moe_dec_dot<bits_val, false, codebook, warps_val, 1>), grid, block, smem, stream, \
            pb, B_list, svh_list, sel, weights, A_src, C, nullptr, 0, size_k, size_n, S, E, num_tokens, core, tpb, min_e, max_e, \
            suh_list, top_k, act_limit, batch_seg); \
        else hipLaunchKernelGGL((exl3_moe_dec_dot<bits_val, true, codebook, warps_val, 2>), grid, block, smem, stream, \
            pb, B_list, svh_list, sel, weights, A_src, C, out_dst, out_ld, size_k, size_n, S, E, num_tokens, core, tpb, min_e, max_e, \
            suh_list, top_k, act_limit, batch_seg);
    #define MOE_DEC_L2(bits_val, codebook) \
        switch (warps) { \
            case 4:  MOE_DEC_L3(bits_val, codebook, 4)  break; \
            case 8:  MOE_DEC_L3(bits_val, codebook, 8)  break; \
            case 16: MOE_DEC_L3(bits_val, codebook, 16) break; \
        }
    #define MOE_DEC_L1(bits_val) \
        switch (cb) { \
            case 0: MOE_DEC_L2(bits_val, 0) break; \
            case 1: MOE_DEC_L2(bits_val, 1) break; \
            case 2: MOE_DEC_L2(bits_val, 2) break; \
        }
    switch (K)
    {
        case 1: MOE_DEC_L1(1) break;
        case 2: MOE_DEC_L1(2) break;
        case 3: MOE_DEC_L1(3) break;
        case 4: MOE_DEC_L1(4) break;
        case 5: MOE_DEC_L1(5) break;
        case 6: MOE_DEC_L1(6) break;
        case 7: MOE_DEC_L1(7) break;
        case 8: MOE_DEC_L1(8) break;
        case EXL3_HALF_BITS(1): MOE_DEC_L2(EXL3_HALF_BITS(1), 2) break;
        case EXL3_HALF_BITS(2): MOE_DEC_L2(EXL3_HALF_BITS(2), 2) break;
        case EXL3_HALF_BITS(3): MOE_DEC_L2(EXL3_HALF_BITS(3), 2) break;
    }
    #undef MOE_DEC_L1
    #undef MOE_DEC_L2
    #undef MOE_DEC_L3
}

// N-tiles per block in the folded MoE decode launches: halves the block count (and therefore the
// per-block fused input rotations) when the quartered grid still clears the part's multiProcessorCount
// wave floor (same 1024 * sms / 20 scale as exl3_gemv_tiles_tpb), so smaller-CU parts and batched/MTP
// passes take 4 while larger-CU parts stay on 2 at small grids. EXL3_GEMV_TILES_T overrides when set.
static int exl3_moe_fold_tpb(int core, int device, int n_tiles, int slots, int routed_slots, int warps)
{
    if (core != EXL3_GEMV_CORE_TILES) return 1;
    if (std::getenv("EXL3_GEMV_TILES_T"))
        return exl3_gemv_tiles_tpb(core, device, n_tiles, routed_slots, warps);
    if ((n_tiles % 4) == 0)
    {
        static int mpc[64] = {};
        int sms = 20;
        if (device >= 0 && device < 64)
        {
            if (!mpc[device])
            {
                int v = 0;
                if (hipDeviceGetAttribute(&v, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess || v <= 0)
                {
                    (void) hipGetLastError();
                    v = 20;
                }
                mpc[device] = v;
            }
            sms = mpc[device];
        }
        const long waves_t4 = (long) (n_tiles / 4) * slots * warps;
        if (waves_t4 >= 1024L * sms / 20) return 4;
    }
    return exl3_gemv_tiles_tpb(core, device, n_tiles, routed_slots, warps);
}

// Launch of exl3_moe_dec_dot_fold; K_sh is the shared expert's width for this launch (gate|up or
// down), 2..8. exl3_rocm_moe_decode_fold_fits() gates the call
static void exl3_moe_dec_launch_fold
(
    Exl3GemvMrParams* pb, const uintptr_t* B_list, const uintptr_t* svh_list, const int64_t* sel,
    const half* weights, const half* A_src, void* C, float* out_dst, int out_ld, int size_k, int size_n, int S, int E,
    int B, int routed_slots, int top_k, int K, int cb, int device, cudaStream_t stream,
    int min_e, int max_e, int fuse, const uintptr_t* suh_list, float act_limit,
    const uintptr_t* sh_B, const uintptr_t* sh_svh, const uintptr_t* sh_suh, half* sh_gu,
    int I_sh, float sh_act_limit, const half* y, const half* gate_w, int Hi, int K_sh, bool fast_dn
)
{
    const int n_tiles = size_n / 16;
    const int warps = exl3_gemv_mr_warps(size_k, n_tiles, top_k);
    const int core = exl3_gemv_core_mode();
    const int slots = routed_slots + (fuse == 1 ? 2 * B : B);
    const int tpb = exl3_moe_fold_tpb(core, device, n_tiles, slots, routed_slots, warps);
    const bool batch_seg = exl3_rocm_gemv_batch_seg_enabled();
    dim3 grid(n_tiles / tpb, slots);
    dim3 block(warps * 32);
    // Colliding routed slots computed in pairs (MR = 2) on tiles core when B > 1 and LDS permits;
    // groups of 4 or 8 exceeded the occupancy sweet spot on RDNA4.
    int mr = (B > 1 && core == EXL3_GEMV_CORE_TILES) ? 2 : 1;
    const int tmax = (tpb == 4) ? 4 : EXL3_GEMV_TILES_TMAX;
    auto smem_of = [&](int m) { return (size_t) warps * m * tmax * 16 * sizeof(float) + (size_t) MAX(m * size_k, I_sh) * sizeof(half); };
    while (mr > 1 && smem_of(mr) > 65536) mr /= 2;
    size_t smem = smem_of(mr);

    auto dispatch = [&](auto kfuse, auto kmr, auto ktmax) {
        exl3_moe_fold_dispatch<decltype(kfuse)::value, decltype(kmr)::value, decltype(ktmax)::value>(
            grid, block, smem, stream, K, cb, warps,
            pb, B_list, svh_list, sel, weights, A_src, C, out_dst, out_ld, size_k, size_n, S, E, B,
            core, tpb, min_e, max_e, suh_list, top_k, act_limit,
            sh_B, sh_svh, sh_suh, sh_gu, I_sh, sh_act_limit, y, gate_w, Hi, K_sh, fast_dn, batch_seg);
    };
    auto dispatch_t = [&](auto kfuse, auto kmr) {
        if (tpb == 4) dispatch(kfuse, kmr, std::integral_constant<int, 4>{});
        else dispatch(kfuse, kmr, std::integral_constant<int, EXL3_GEMV_TILES_TMAX>{});
    };
    auto dispatch_m = [&](auto kfuse) {
        if (mr == 2) dispatch_t(kfuse, std::integral_constant<int, 2>{});
        else dispatch_t(kfuse, std::integral_constant<int, 1>{});
    };
    if (fuse == 1) dispatch_m(std::integral_constant<int, 1>{});
    else dispatch_m(std::integral_constant<int, 2>{});
}

// This namespace's decode bounds (defined below). Declared here so that the call below resolves to it and not to
// the global exl3_rocm_moe_decode_fits, which limits a call to 64 picks
bool exl3_rocm_moe_decode_fits(int S, int Hi, int I, int Ho, int K_gu, int cb_gu, int K_d, int cb_d);

// Whether exl3_rocm_moe_decode_fold takes a call: the decode op's bounds plus the shared slots and 64 KB LDS
// fit at mr=1 with FOLD_TMAX=4 (exl3_moe_dec_launch_fold already halves mr if mr=2 would exceed 64 KB)
bool exl3_rocm_moe_decode_fold_fits(int S, int B, int Hi, int I, int Ho, int K_gu, int K_d, int cb,
                                     int I_sh, int K_sh_gu, int K_sh_d, int cb_sh)
{
    // Routed widths: every width the decode op takes (exl3_gemv_mr_k_ok, checked by exl3_rocm_moe_decode_fits)
    const size_t min_smem = (size_t) 16 * 4 * 16 * sizeof(float)
                          + (size_t) MAX(MAX(Hi, I), I_sh) * sizeof(half);
    return exl3_rocm_moe_decode_fits(S, Hi, I, Ho, K_gu, cb, K_d, cb)
        && min_smem <= 65536
        && K_sh_gu >= 2 && K_sh_gu <= 8 && K_sh_d >= 2 && K_sh_d <= 8 && cb_sh == cb
        && I_sh % 128 == 0 && I_sh > 0 && I_sh <= I
        && (2 * S + 2 * B) * (I / 128) <= EXL3_MGEMV_SEG_COUNTERS
        && (S + B) * (Ho / 128) <= EXL3_MGEMV_SEG_COUNTERS;
}

// exl3_rocm_moe_decode_ep with the shared expert folded into its two launches (rotations fused, as
// EXL3_MOE_DEC_FUSE_IN): out_dst rows 0..bsz-1 (H <= Ho) = routed sum + gate * this rank's shared-expert slice
void exl3_rocm_moe_decode_fold
(
    const at::Tensor& y, const at::Tensor& sel, const at::Tensor& weights,
    const at::Tensor& gu_trellis, const at::Tensor& gu_suh, const at::Tensor& gu_svh,
    const at::Tensor& d_trellis, const at::Tensor& d_suh, const at::Tensor& d_svh,
    at::Tensor& gu, at::Tensor& out, at::Tensor& out_dst,
    int64_t K_gu, int64_t cb, int64_t K_d, double act_limit, int64_t min_expert, int64_t max_expert,
    const at::Tensor& sh_gu_trellis, const at::Tensor& sh_gu_suh, const at::Tensor& sh_gu_svh,   // (2)
    const at::Tensor& sh_d_trellis, const at::Tensor& sh_d_suh, const at::Tensor& sh_d_svh,      // (1)
    at::Tensor& sh_gu, int64_t K_sh_gu, int64_t K_sh_d, double sh_act_limit,
    const c10::optional<at::Tensor>& gate_w
)
{
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(out_dst, kFloat);
    TORCH_CHECK(out_dst.is_contiguous(), "moe_decode_fold: out_dst must be contiguous");
    const int bsz = (int) y.size(0);
    const int Hi = (int) y.size(-1);
    const int top_k = (int) sel.size(-1);
    const int S = bsz * top_k;
    const int E = (int) d_trellis.size(0);
    const int I = (int) gu.size(-1);
    const int Ho = (int) out.size(-1);
    const int H = (int) out_dst.size(-1);
    const int I_sh = (int) sh_gu.size(-1);
    TORCH_CHECK(out_dst.size(0) == bsz && H <= Ho, "moe_decode_fold: out_dst shape");
    TORCH_CHECK(exl3_rocm_moe_decode_fold_fits(S, bsz, Hi, I, Ho, (int) K_gu, (int) K_d, (int) cb, I_sh,
                (int) K_sh_gu, (int) K_sh_d, (int) cb), "moe_decode_fold: shape outside the op's bounds");
    TORCH_CHECK(gu.numel() >= (int64_t) 2 * S * I && out.numel() >= (int64_t) (S + bsz) * Ho
                && sh_gu.numel() >= (int64_t) 2 * bsz * I_sh, "moe_decode_fold: scratch too small");
    int device = y.get_device();
    Exl3GemvMrParams* pb = exl3_gemv_mr_param_block(device, true);
    TORCH_CHECK(pb, "moe_decode_fold: parameter block allocation failed");
    const int64_t* sel_p = (const int64_t*) sel.data_ptr();
    const half* yp = (const half*) y.data_ptr();
    const half* gw = gate_w ? (const half*) gate_w->data_ptr() : nullptr;

    // The gate|up launch's first slot row hands the down launch each token's shared gate and active
    // reduce count whenever there is at least one block per token in that row
    const int n_tiles_gu = I / 16;
    const int warps_gu = exl3_gemv_mr_warps(Hi, n_tiles_gu, top_k);
    const int tpb_gu = exl3_moe_fold_tpb(exl3_gemv_core_mode(), device, n_tiles_gu, 2 * S + 2 * bsz, 2 * S, warps_gu);
    const bool fast_dn = bsz <= EXL3_MOE_FOLD_MAX_B && n_tiles_gu / tpb_gu >= bsz;

    exl3_moe_dec_launch_fold(pb, (const uintptr_t*) gu_trellis.data_ptr(), (const uintptr_t*) gu_svh.data_ptr(),
        sel_p, nullptr, yp, gu.data_ptr(), nullptr, 0, Hi, I, S, E, bsz, 2 * S, top_k, (int) K_gu, (int) cb, device, stream,
        (int) min_expert, (int) max_expert, 1, (const uintptr_t*) gu_suh.data_ptr(), 0.0f,
        (const uintptr_t*) sh_gu_trellis.data_ptr(), (const uintptr_t*) sh_gu_svh.data_ptr(),
        (const uintptr_t*) sh_gu_suh.data_ptr(), (half*) sh_gu.data_ptr(), I_sh, (float) sh_act_limit, yp, gw, Hi,
        (int) K_sh_gu, fast_dn);
    exl3_moe_dec_launch_fold(pb, (const uintptr_t*) d_trellis.data_ptr(), (const uintptr_t*) d_svh.data_ptr(),
        sel_p, (const half*) weights.data_ptr(), (const half*) gu.data_ptr(), out.data_ptr(),
        (float*) out_dst.data_ptr(), H, I, Ho, S, 0, bsz,
        S, top_k, (int) K_d, (int) cb, device, stream, (int) min_expert, (int) max_expert, 2,
        (const uintptr_t*) d_suh.data_ptr(), (float) act_limit,
        (const uintptr_t*) sh_d_trellis.data_ptr(), (const uintptr_t*) sh_d_svh.data_ptr(),
        (const uintptr_t*) sh_d_suh.data_ptr(), (half*) sh_gu.data_ptr(), I_sh, (float) sh_act_limit, yp, gw, Hi,
        (int) K_sh_d, fast_dn);
    cuda_check(cudaPeekAtLastError());
}

// Whether exl3_rocm_moe_decode_fx takes a call of S slots (bsz * top_k) at these widths: the same bounds the
// op checks (including 64 KB LDS fit for the fused input rotation), for callers that fall back instead of raising.
// The slot count is bounded only by the arrival counters (one per slot and 128-wide output segment) and the callers'
// scratch, not by a fixed slot limit, so an MTP verify pass of 7-8 rows at top_k 10 stays on this op
bool exl3_rocm_moe_decode_fits(int S, int Hi, int I, int Ho, int K_gu, int cb_gu, int K_d, int cb_d)
{
    return Hi % 128 == 0 && I % 128 == 0 && Ho % 128 == 0
        && exl3_gemv_mr_smem_bytes(16, 1) + (size_t) MAX(Hi, I) * sizeof(half) <= 65536
        && S >= 1 && 2 * S * (I / 128) <= EXL3_MGEMV_SEG_COUNTERS && Ho / 128 <= EXL3_MGEMV_RED_COUNTERS
        && S * (Ho / 128) <= EXL3_MGEMV_SEG_COUNTERS
        && I / 16 <= EXL3_GEMV_SPLITK_MAX_TILES && Ho / 16 <= EXL3_GEMV_SPLITK_MAX_TILES
        && cb_gu >= 0 && cb_gu <= 2 && cb_d >= 0 && cb_d <= 2
        && exl3_gemv_mr_k_ok(K_gu, cb_gu) && exl3_gemv_mr_k_ok(K_d, cb_d);
}

// cb: 0 = 3inst, 1 = mcg, 2 = mul1 (exl3_mgemm_gr's encoding). K: integer 1..8, or
// EXL3_HALF_BITS(k) = 16 + k for a k + 0.5 bpw mul1 matrix (the caller passes it only for
// half-rate layers, and only while EXL3_ROCM_HALF_GEMV is on)
void exl3_rocm_moe_decode_ep
(
    const at::Tensor& y,            // (bsz, Hi) half
    const at::Tensor& sel,          // (bsz, top_k) int64
    const at::Tensor& weights,      // (bsz, top_k) half
    const at::Tensor& gu_trellis,   // (2E) int64 pointer tables, gate then up
    const at::Tensor& gu_suh,
    const at::Tensor& gu_svh,
    const at::Tensor& d_trellis,    // (E)
    const at::Tensor& d_suh,
    const at::Tensor& d_svh,
    at::Tensor& yh,                 // (>= 2S, Hi) half scratch
    at::Tensor& gu,                 // (>= 2S, I) half scratch
    at::Tensor& a_had,              // (>= S, I) half scratch
    at::Tensor& out,                // (>= S, Ho) float scratch
    at::Tensor& out_dst,            // (bsz, H) float output (H <= Ho)
    int64_t K_gu,
    int64_t cb_gu,
    int64_t K_d,
    int64_t cb_d,
    double act_limit,
    int64_t min_expert,
    int64_t max_expert
)
{
    const int min_e = (int) min_expert;
    const int max_e = (int) max_expert;
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK_DTYPE(weights, kHalf);
    TORCH_CHECK_DTYPE(yh, kHalf);
    TORCH_CHECK_DTYPE(gu, kHalf);
    TORCH_CHECK_DTYPE(a_had, kHalf);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK_DTYPE(out_dst, kFloat);
    TORCH_CHECK(y.is_contiguous() && sel.is_contiguous() && weights.is_contiguous(), "moe_decode: inputs must be contiguous");
    TORCH_CHECK(yh.is_contiguous() && gu.is_contiguous() && a_had.is_contiguous() && out.is_contiguous() && out_dst.is_contiguous(), "moe_decode: buffers must be contiguous");

    const int bsz = (int) y.size(0);
    const int Hi = (int) y.size(-1);
    const int top_k = (int) sel.size(-1);
    const int S = bsz * top_k;
    const int E = (int) d_trellis.size(0);
    const int I = (int) gu.size(-1);
    const int Ho = (int) out.size(-1);
    const int H = (int) out_dst.size(-1);
    TORCH_CHECK(out_dst.size(0) == bsz && H <= Ho, "moe_decode: out_dst shape");
    TORCH_CHECK(sel.numel() == S && weights.numel() == S, "moe_decode: sel/weights shape");
    TORCH_CHECK(gu_trellis.size(0) == 2 * E && gu_suh.size(0) == 2 * E && gu_svh.size(0) == 2 * E, "moe_decode: gate|up tables must hold 2E entries");
    TORCH_CHECK(Hi % 128 == 0 && I % 128 == 0 && Ho % 128 == 0, "moe_decode: dims must be multiples of 128");
    TORCH_CHECK(yh.numel() >= (int64_t) 2 * S * Hi && gu.numel() >= (int64_t) 2 * S * I
                && a_had.numel() >= (int64_t) S * I && out.numel() >= (int64_t) S * Ho, "moe_decode: scratch too small");
    TORCH_CHECK(S >= 1 && 2 * S * (I / 128) <= EXL3_MGEMV_SEG_COUNTERS && Ho / 128 <= EXL3_MGEMV_RED_COUNTERS
                && S * (Ho / 128) <= EXL3_MGEMV_SEG_COUNTERS, "moe_decode: shape exceeds the arrival counters");
    TORCH_CHECK(I / 16 <= EXL3_GEMV_SPLITK_MAX_TILES && Ho / 16 <= EXL3_GEMV_SPLITK_MAX_TILES, "moe_decode: output too wide");
    TORCH_CHECK(cb_gu >= 0 && cb_gu <= 2 && cb_d >= 0 && cb_d <= 2
                && exl3_gemv_mr_k_ok((int) K_gu, (int) cb_gu) && exl3_gemv_mr_k_ok((int) K_d, (int) cb_d), "moe_decode: K/cb");

    int device = y.get_device();
    Exl3GemvMrParams* pb = exl3_moe_dec_param_block(device, true);
    TORCH_CHECK(pb, "moe_decode: parameter block allocation failed");

    const int64_t* sel_p = (const int64_t*) sel.data_ptr();

    TORCH_CHECK(exl3_gemv_mr_smem_bytes(16, 1) + (size_t) MAX(Hi, I) * sizeof(half) <= 65536,
                "moe_decode_fx: input exceeds 64 KB LDS");

    // Two-launch fused-rotation form (gate|up FUSE=1, down FUSE=2 -> trimmed out_dst)
    exl3_moe_dec_launch_dot(pb, (const uintptr_t*) gu_trellis.data_ptr(), (const uintptr_t*) gu_svh.data_ptr(),
        sel_p, nullptr, (const half*) y.data_ptr(), gu.data_ptr(), nullptr, 0, Hi, I, S, E, 1, 2 * S, top_k,
        (int) K_gu, (int) cb_gu, device, stream, min_e, max_e,
        1, (const uintptr_t*) gu_suh.data_ptr(), 0.0f);
    exl3_moe_dec_launch_dot(pb, (const uintptr_t*) d_trellis.data_ptr(), (const uintptr_t*) d_svh.data_ptr(),
        sel_p, (const half*) weights.data_ptr(), (const half*) gu.data_ptr(), out.data_ptr(),
        (float*) out_dst.data_ptr(), H, I, Ho, S, 0, bsz,
        S, top_k, (int) K_d, (int) cb_d, device, stream, min_e, max_e,
        2, (const uintptr_t*) d_suh.data_ptr(), (float) act_limit);
    cuda_check(cudaPeekAtLastError());
}


}  // namespace exl3_moe_fx

bool exl3_rocm_moe_decode_fold_fits(int S, int B, int Hi, int I, int Ho, int K_gu, int K_d, int cb,
                                     int I_sh, int K_sh_gu, int K_sh_d, int cb_sh)
{
    return exl3_moe_fx::exl3_rocm_moe_decode_fold_fits(S, B, Hi, I, Ho, K_gu, K_d, cb, I_sh, K_sh_gu, K_sh_d, cb_sh);
}

void exl3_rocm_moe_decode_fold
(
    const at::Tensor& y, const at::Tensor& sel, const at::Tensor& weights,
    const at::Tensor& gu_trellis, const at::Tensor& gu_suh, const at::Tensor& gu_svh,
    const at::Tensor& d_trellis, const at::Tensor& d_suh, const at::Tensor& d_svh,
    at::Tensor& gu, at::Tensor& out, at::Tensor& out_dst,
    int64_t K_gu, int64_t cb, int64_t K_d, double act_limit, int64_t min_expert, int64_t max_expert,
    const at::Tensor& sh_gu_trellis, const at::Tensor& sh_gu_suh, const at::Tensor& sh_gu_svh,
    const at::Tensor& sh_d_trellis, const at::Tensor& sh_d_suh, const at::Tensor& sh_d_svh,
    at::Tensor& sh_gu, int64_t K_sh_gu, int64_t K_sh_d, double sh_act_limit,
    const c10::optional<at::Tensor>& gate_w
)
{
    exl3_moe_fx::exl3_rocm_moe_decode_fold(y, sel, weights, gu_trellis, gu_suh, gu_svh, d_trellis, d_suh, d_svh,
                                           gu, out, out_dst, K_gu, cb, K_d, act_limit, min_expert, max_expert,
                                           sh_gu_trellis, sh_gu_suh, sh_gu_svh, sh_d_trellis, sh_d_suh, sh_d_svh,
                                           sh_gu, K_sh_gu, K_sh_d, sh_act_limit, gate_w);
}

bool exl3_rocm_moe_decode_fx_fits(int S, int Hi, int I, int Ho, int K_gu, int cb_gu, int K_d, int cb_d)
{
    return exl3_moe_fx::exl3_rocm_moe_decode_fits(S, Hi, I, Ho, K_gu, cb_gu, K_d, cb_d);
}

void exl3_rocm_moe_decode_fx
(
    const at::Tensor& y,
    const at::Tensor& sel,
    const at::Tensor& weights,
    const at::Tensor& gu_trellis,
    const at::Tensor& gu_suh,
    const at::Tensor& gu_svh,
    const at::Tensor& d_trellis,
    const at::Tensor& d_suh,
    const at::Tensor& d_svh,
    at::Tensor& yh,
    at::Tensor& gu,
    at::Tensor& a_had,
    at::Tensor& out,
    at::Tensor& out_dst,
    int64_t K_gu,
    int64_t cb_gu,
    int64_t K_d,
    int64_t cb_d,
    double act_limit,
    int64_t min_expert,
    int64_t max_expert
)
{
    exl3_moe_fx::exl3_rocm_moe_decode_ep(y, sel, weights, gu_trellis, gu_suh, gu_svh, d_trellis, d_suh, d_svh,
                                         yh, gu, a_had, out, out_dst, K_gu, cb_gu, K_d, cb_d, act_limit, min_expert, max_expert);
}
