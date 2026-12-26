#pragma once

// =============================================================================
// Shared pure-device helpers and folded MoE decode kernel (EXL3_ROCM_MOE_SH_FOLD)
// =============================================================================
// Included by exl3_gemv_multirow_rdna.cu and the parallel fold-MoE compilation
// units under rocm/quant/comp_units/. Contains no host static state and no
// global kernels outside the static template exl3_moe_dec_dot_fold.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
#include "../../util.h"
#include "../../util.cuh"
#include "../../compat.cuh"
#include "exl3_mgemv_rdna.cuh"
#include "exl3_gemv_kernel_rdna.cuh"
#include "exl3_gemv_multirow_rdna.cuh"

// -----------------------------------------------------------------------------
// Per-device parameter block: the patchable pointers the dot kernels read
// (republished by the rotation kernels, which host the graph sites) and the
// fused epilogue's arrival counters, [slot][segment], self-resetting.
// -----------------------------------------------------------------------------
#define EXL3_MOE_FOLD_MAX_B 64

struct Exl3GemvMrParams
{
    const uint16_t* B;      // single-matrix
    void* C;
    half* A_had;
    const half* svh;
    void* Cm;               // multi-matrix
    const int64_t* indices;
    const half* weights;
    void* conv_state;       // fused GDN conv1d epilogue (patched on graph replay)
    const int* conv_slots;
    int seg_counters[EXL3_MGEMV_SEG_COUNTERS];
    int red_counters[EXL3_MGEMV_RED_COUNTERS];   // weighted reduce, per output segment
    // MoE token-collision grouping metadata (slot 1 / exl3_rocm_moe_decode, S <= 64)
    int moe_num_groups;
    int moe_active_slots;
    uint64_t moe_active_mask;
    int moe_group_expert[64];
    int moe_group_count[64];
    int moe_group_slots[64][8];
    // Folded MoE fast down launch, written by the gate|up launch of the same call:
    // the shared gate per token and the number of rows the down launch's grouped reduce waits for
    float fold_gate[EXL3_MOE_FOLD_MAX_B];
    int fold_red_target;
};

// =============================================================================
// Multi-row dot core: exl3_gemv_dot_tile_direct with M rows per warp
// =============================================================================
// Same B path, same per-row fdot2 chain and the same quad reduction as the
// m == 1 core, so each row is bit-identical to it. A is the slab's rotated
// rows, lda halves apart, rows_valid of them (<= M): rows past that re-read
// the last valid row rather than memory beyond the slab (their outputs are
// discarded). out[r] is row r's column-lane value (lanes 0-15).

template <int bits, int cb, int M>
__device__ __forceinline__ void exl3_gemv_dot_tile_direct_mr
(
    const half* __restrict__ A,
    const int lda,
    const uint16_t* __restrict__ B,
    const int n_tiles,
    const int tile_n,
    const int lane,
    const int kb_begin,
    const int kb_end,
    float* out,
    const int rows_valid = M
)
{
    constexpr int tile_elements = Exl3Width<bits>::tile_u16;   // 16 * bits (integer K)
    const int r0 = (lane & 3) * 2;
    const int row_last = rows_valid - 1;
    int a_row[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) a_row[r] = (r < row_last ? r : row_last) * lda;

    float accA[M], accB[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) { accA[r] = 0.0f; accB[r] = 0.0f; }

    for (int k_tile = kb_begin; k_tile < kb_end; k_tile++)
    {
        const uint32_t* b_ptr = (const uint32_t*)
            (B + (k_tile * n_tiles + tile_n) * tile_elements);

        FragB frag0, frag1;
        dq_dispatch<Exl3Width<bits>::ka, cb, Exl3Width<bits>::half>(b_ptr, lane << 3, frag0, frag1);

        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            const half2* a2 = (const half2*) (A + a_row[r] + k_tile * 16);
            half2 a01 = a2[r0 >> 1];
            half2 a89 = a2[(r0 >> 1) + 4];
            accA[r] = exl3_fdot2(a01, frag0[0], accA[r]);
            accA[r] = exl3_fdot2(a89, frag0[1], accA[r]);
            accB[r] = exl3_fdot2(a01, frag1[0], accB[r]);
            accB[r] = exl3_fdot2(a89, frag1[1], accB[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < M; ++r)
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

// =============================================================================
// Multi-row fused output epilogue: the m == 1 handshake, m row segments
// =============================================================================
// Entered by the warp holding the tile's M rows in acc (lanes 0-15); stores
// rows < rows_valid, arrives once per tile, and as the last of the segment's
// 8 tiles rotates each valid row's segment in place with the shared helper --
// per row the arithmetic of the m == 1 epilogue exactly.

template <bool c_fp32, int M, int STRIDE = M>
__device__ __forceinline__ void exl3_gemv_fused_epilogue_mr_batch
(
    const float* acc,
    const int tpb,
    void* Cb,
    const int64_t row_off,       // slab base within Cb (j * m * n, or 0 for list outputs)
    const int ldc,               // row stride of C
    const int rows_valid,        // m (<= M)
    const int tile_n,
    const int lane,
    const half* __restrict__ svh,
    int* seg_counter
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
                if constexpr (c_fp32)
                    ((float*) Cb)[out_idx] = acc[t * STRIDE + r];
                else
                    ((half*) Cb)[out_idx] = __float2half(acc[t * STRIDE + r]);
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
    #pragma unroll
    for (int r = 0; r < M; ++r)
    {
        if (r >= rows_valid) break;
        const int64_t seg_off = row_off + (int64_t) r * ldc + (int64_t) seg * 128;
        if constexpr (c_fp32)
            exl3_gemv_had_out_128_f(((float*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
        else
            exl3_gemv_had_out_128_h(((half*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
    }
}

template <bool c_fp32, int M>
__device__ __forceinline__ void exl3_gemv_fused_epilogue_mr
(
    const float* acc,
    void* Cb,
    const int64_t row_off,       // slab base within Cb (j * m * n, or 0 for list outputs)
    const int ldc,               // row stride of C
    const int rows_valid,        // m (<= M)
    const int tile_n,
    const int lane,
    const half* __restrict__ svh,
    int* seg_counter
)
{
    exl3_gemv_fused_epilogue_mr_batch<c_fp32, M, M>
    (
        acc, 1, Cb, row_off, ldc, rows_valid, tile_n, lane, svh, seg_counter
    );
}

// -----------------------------------------------------------------------------
// Folded shared expert (EXL3_ROCM_MOE_SH_FOLD): grouped reduce with one extra row
// -----------------------------------------------------------------------------
// Expert-parallel skip of the down launch's grouped reduce (fast_dn): sel null keeps every row
struct Exl3MoeFoldSkip
{
    const int64_t* sel;
    int min_e;
    int max_e;
};

// Expert-parallel slot mapping: a global pick -> local table index, or -1 for a pick on another rank
// (min_e < 0: no range, the pick is already local)
__device__ __forceinline__ int exl3_moe_local(int64_t e, int min_e, int max_e)
{
    if (min_e < 0) return (int) e;
    return (e >= min_e && e < max_e) ? (int) (e - min_e) : -1;
}

// The down launch of exl3_rocm_moe_decode with the shared expert folded in has
// red_target = S + B slots for B = num_tokens tokens: S = B * top_k routed rows
// (token t's at t * top_k ..), then one shared row per token at S + t, already
// scaled by its gate. Token t's sum is its routed rows in order, then its shared
// row, written directly to out_dst row t (trimmed to out_ld <= size_n) or in place
// to C row t when out_dst is null; every row read for token t is >= t and every
// row written before it is < t, so the in-place fallback never clobbers a pending read.
__device__ __forceinline__ void exl3_moe_fold_reduce
(
    float* C, const int size_n, const int seg, const int lane, const int S, const int num_tokens,
    const Exl3MoeFoldSkip skip, float* out_dst = nullptr, const int out_ld = 0
)
{
    const int top_k = S / num_tokens;
    const int col0 = seg * 128 + lane;
    constexpr int KMAX = 16;
    for (int t = 0; t < num_tokens; ++t)
    {
        const float* C_ = C + (int64_t) t * top_k * size_n + col0;
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (skip.sel && top_k <= KMAX)
        {
            // fast_dn: the rows of picks on other ranks were never written (their blocks exit at
            // once) and are left out; they held +0.0, and a sum that starts at +0.0 is unchanged by adding +0.0,
            // so the result is the same. A token's rows are loaded together, then added in the same order
            const int64_t* sel_t = skip.sel + t * top_k;
            bool loc[KMAX];
            float v[KMAX][4];
            #pragma unroll
            for (int jj = 0; jj < KMAX; ++jj)
            {
                loc[jj] = jj < top_k && exl3_moe_local(sel_t[jj], skip.min_e, skip.max_e) >= 0;
                if (loc[jj])
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) v[jj][c] = C_[(int64_t) jj * size_n + c * 32];
            }
            #pragma unroll
            for (int jj = 0; jj < KMAX; ++jj)
                if (loc[jj])
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) sum[c] += v[jj][c];
        }
        else
        {
            for (int jj = 0; jj < top_k; ++jj)
            {
                #pragma unroll
                for (int c = 0; c < 4; ++c) sum[c] += C_[c * 32];
                C_ += size_n;
            }
        }
        const float* Cs = C + (int64_t) (S + t) * size_n + col0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) sum[c] += Cs[c * 32];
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
            for (int c = 0; c < 4; ++c) C[(int64_t) t * size_n + col0 + c * 32] = sum[c];
        }
    }
}

// exl3_gemv_fused_epilogue_batch<true> (store tpb tiles, single segment arrival, rotation, reduction arrival) with the fold reduce
template <int STRIDE = 1>
__device__ __forceinline__ void exl3_moe_fold_epilogue_batch
(
    const float* acc, const int tpb, float* C, const int64_t row_off, const int size_n, const int tile_n, const int lane,
    const half* __restrict__ svh, const float scale, int* seg_counter, int* red_counter,
    const int red_target, const int num_tokens, const int S, const Exl3MoeFoldSkip skip,
    float* out_dst = nullptr, const int out_ld = 0
)
{
    if (lane < 16)
        for (int t = 0; t < tpb; ++t)
            C[row_off + (tile_n + t) * 16 + lane] = acc[t * STRIDE];
    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, tpb);
    old = __shfl(old, 0, 32);
    if (old != 8 - tpb) return;
    __threadfence();
    if (lane == 0) *seg_counter = 0;
    const int seg = tile_n / 8;
    exl3_gemv_had_out_128_f(C + row_off + (int64_t) seg * 128, svh + seg * 128, scale, lane);
    __threadfence();
    if (lane == 0) old = atomicAdd(red_counter, 1);
    old = __shfl(old, 0, 32);
    if (old != red_target - 1) return;
    __threadfence();
    if (lane == 0) *red_counter = 0;
    exl3_moe_fold_reduce(C, size_n, seg, lane, S, num_tokens, skip, out_dst, out_ld);
}

// exl3_gemv_fused_epilogue<true> (store, segment arrival, rotation, reduction arrival) with the fold reduce
__device__ __forceinline__ void exl3_moe_fold_epilogue
(
    const float accum, float* C, const int64_t row_off, const int size_n, const int tile_n, const int lane,
    const half* __restrict__ svh, const float scale, int* seg_counter, int* red_counter,
    const int red_target, const int num_tokens, const int S, const Exl3MoeFoldSkip skip,
    float* out_dst = nullptr, const int out_ld = 0
)
{
    exl3_moe_fold_epilogue_batch<1>
    (
        &accum, 1, C, row_off, size_n, tile_n, lane, svh, scale, seg_counter, red_counter,
        red_target, num_tokens, S, skip, out_dst, out_ld
    );
}

// exl3_gemv_mr_zero_epilogue<true> with the fold reduce (a routed pick on another rank)
__device__ __forceinline__ void exl3_moe_fold_zero_epilogue
(
    float* C, const int64_t row_off, const int size_n, const int tile_n, const int lane,
    int* seg_counter, int* red_counter, const int red_target, const int num_tokens,
    float* out_dst = nullptr, const int out_ld = 0
)
{
    const Exl3MoeFoldSkip none = {nullptr, 0, 0};
    if (lane < 16) C[row_off + tile_n * 16 + lane] = 0.0f;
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
    exl3_moe_fold_reduce(C, size_n, tile_n / 8, lane, red_target - num_tokens, num_tokens, none, out_dst, out_ld);
}

// =============================================================================
// Split-K GEMV body (M rows per warp, T = 2 or 4 adjacent N-tiles per block)
// =============================================================================

template <int bits, int cb, int WARPS_PER_BLOCK, int M, bool A_LDS>
__device__ __forceinline__ void exl3_gemv_dot_tile_splitk_t4
(
    const half* __restrict__ A, const int lda,
    const uint16_t* __restrict__ B, const int size_k, const int n_tiles, const int tile_n0,
    const int warp_id, const int lane, float* sh_red, float* out, const int rows_valid = M
)
{
    constexpr int T = 4;
    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int kb0 = exl3_uni(warp_id) * chunk;
    const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;

    float acc[T * M];
    #pragma unroll
    for (int i = 0; i < T * M; ++i) acc[i] = 0.0f;
    if (kb0 < kb1)
    {
        exl3_gemv_dot_tile_tiles<bits, cb, M, A_LDS, exl3_tiles_u_splitk<bits, M, T>(), T>
            (A, lda, B, n_tiles, tile_n0, lane, kb0, kb1, acc, rows_valid);
    }

    if (lane < 16)
    {
        #pragma unroll
        for (int i = 0; i < T * M; ++i)
            sh_red[(warp_id * T * M + i) * 16 + lane] = acc[i];
    }
    __syncthreads();

    if (warp_id == 0 && lane < 16)
    {
        #pragma unroll
        for (int i = 0; i < T * M; ++i)
        {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w)
                total += sh_red[(w * T * M + i) * 16 + lane];
            out[i] = total;
        }
    }
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M, bool A_LDS = false, int T = EXL3_GEMV_TILES_TMAX>
__device__ __forceinline__ void exl3_gemv_mr_body
(
    const half* __restrict__ A,     // this slab's rotated rows (LDS when A_LDS)
    const int lda,
    const uint16_t* __restrict__ B,
    const int size_k,
    const int n_tiles_j,
    const int tile_n,               // first of the block's tpb tiles
    void* Cb,
    const int64_t row_off,
    const int ldc,
    const int rows_valid,
    const half* __restrict__ svh,
    int* seg_counters,              // this slot's counters, indexed by segment
    const int warp_id,
    const int lane,
    const int core,
    const int tpb,
    const bool batch_seg = true,
    const float w_scale = 0.0f,        // weighted form (M == 1): 1/sqrt(128) * weights[orig_pos]
    int* red_counters = nullptr,       // weighted form: per-segment rotated-slot counters
    const int red_target = 0,          // weighted form: packed slot count
    const int size_n = 0,              // weighted form: row stride of C (reduction)
    const int num_tokens = 1,
    float* out_dst = nullptr,          // weighted form: optional trimmed fp32 destination
    const int out_ld = 0,
    const bool fold = false,           // weighted form: the folded-shared reduce (exl3_moe_fold_reduce)
    const int fold_S = 0,              // fold: routed rows ahead of the shared ones
    const Exl3MoeFoldSkip fold_skip = {nullptr, 0, 0}
)
{
    extern __shared__ char shared_mem[];
    float* sh_red = (float*) shared_mem;

    // tpb adjacent N-tiles per block with the tiles core (1 otherwise); each
    // tile's rows keep the one-tile chain and reduction order
    float acc[T * M];
    if constexpr (T == 4)
    {
        exl3_gemv_dot_tile_splitk_t4<bits, cb, WARPS_PER_BLOCK, M, A_LDS>
            (A, lda, B, size_k, n_tiles_j, tile_n, warp_id, lane, sh_red, acc, rows_valid);
    }
    else
    {
        exl3_gemv_dot_tile_splitk_t<bits, cb, WARPS_PER_BLOCK, M, A_LDS, T>
        (
            core, tpb, A, lda, B, size_k, n_tiles_j, tile_n, warp_id, lane, sh_red, acc,
            [&](int tn, int k0, int k1, float* o)
            {
                exl3_gemv_dot_tile_direct_mr<bits, cb, M>(A, lda, B, n_tiles_j, tn, lane, k0, k1, o, rows_valid);
            },
            rows_valid
        );
    }
    if (warp_id != 0) return;
    if constexpr (M == 1)
    {
        if (red_counters && fold)
        {
            if constexpr (c_fp32)
            {
                if (batch_seg && tpb > 1)
                    exl3_moe_fold_epilogue_batch<1>
                    (
                        acc, tpb, (float*) Cb, row_off, size_n, tile_n, lane, svh, w_scale,
                        seg_counters + tile_n / 8, red_counters + tile_n / 8,
                        red_target, num_tokens, fold_S, fold_skip, out_dst, out_ld
                    );
                else
                    for (int t = 0; t < tpb; ++t)
                        exl3_moe_fold_epilogue
                        (
                            acc[t], (float*) Cb, row_off, size_n, tile_n + t, lane, svh, w_scale,
                            seg_counters + (tile_n + t) / 8, red_counters + (tile_n + t) / 8,
                            red_target, num_tokens, fold_S, fold_skip, out_dst, out_ld
                        );
            }
            return;
        }
        if (red_counters)
        {
            // Weighted reduce: exactly exl3_mgemv_store_or_fuse's fused call
            if (batch_seg && tpb > 1)
                exl3_gemv_fused_epilogue_batch<c_fp32>
                (
                    acc, tpb, Cb, row_off, size_n, tile_n, lane, svh, w_scale,
                    seg_counters + tile_n / 8, red_counters + tile_n / 8,
                    red_target, num_tokens, out_dst, out_ld
                );
            else
                for (int t = 0; t < tpb; ++t)
                    exl3_gemv_fused_epilogue<c_fp32>
                    (
                        acc[t], Cb, row_off, size_n, tile_n + t, lane, svh, w_scale,
                        seg_counters + (tile_n + t) / 8, red_counters + (tile_n + t) / 8,
                        red_target, num_tokens, out_dst, out_ld
                    );
            return;
        }
    }
    if (batch_seg && tpb > 1)
        exl3_gemv_fused_epilogue_mr_batch<c_fp32, M, M>
        (
            acc, tpb, Cb, row_off, ldc, rows_valid, tile_n, lane, svh,
            seg_counters + tile_n / 8
        );
    else
        for (int t = 0; t < tpb; ++t)
            exl3_gemv_fused_epilogue_mr<c_fp32, M>
            (
                acc + t * M, Cb, row_off, ldc, rows_valid, tile_n + t, lane, svh,
                seg_counters + (tile_n + t) / 8
            );
}

// -----------------------------------------------------------------------------
// SiLU and register-input Hadamard rotation helpers (shared with exl3_rocm_moe_decode)
// -----------------------------------------------------------------------------

__device__ __forceinline__ half2 exl3_moe_silu_h2(half2 x)   // activation_kernels.cuh _silu(half2)
{
    half2 one = __float2half2_rn(1.0f);
    half2 neg_x = __hneg2(x);
    half2 e = h2exp(neg_x);
    half2 sum = __hadd2(one, e);
    half2 r = h2rcp(sum);
    half2 result = __hmul2(x, r);
    return result;
}

// exl3_gemv_had_in_128 with the 128 input halves already in registers (v)
__device__ __forceinline__ void exl3_moe_had_in_128_v
(
    half4 v,
    half* output_ptr,
    const half* __restrict__ scale,
    const int lane
)
{
    half4 scales = ((const half4*) scale)[lane];
    v.x = exl3_pin_h2(__hmul2(v.x, scales.x));
    v.y = exl3_pin_h2(__hmul2(v.y, scales.y));

    float v0 = __half2float(__low2half(v.x));
    float v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y));
    float v3 = __half2float(__high2half(v.y));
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
    v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);

    ((half4*) output_ptr)[lane] = v;
}

// =============================================================================
// Folded MoE decode kernel and per-(FUSE, MR, FOLD_TMAX) TU dispatch
// =============================================================================

namespace exl3_moe_fx {

// silu(gate) * up for this lane's 4 halves of a 128-segment: act_mul_kernel_h<ACT_SILU>'s half2
// arithmetic and act_limit clamp, verbatim. gu + off is the gate segment, gu + up_off + off the up one.
__device__ __forceinline__ half4 exl3_moe_act_128
(
    const half* __restrict__ gu,
    const int64_t off,
    const int64_t up_off,
    const float act_limit,
    const int lane
)
{
    half4 g = ((const half4*) (gu + off))[lane];
    half4 u = ((const half4*) (gu + up_off + off))[lane];

    // act_mul_kernel_h<ACT_SILU>, per half2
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
    return a;
}

template <typename F>
__device__ __forceinline__ void exl3_moe_fold_sh_bits(const int bits_sh, F&& f)
{
    switch (bits_sh)
    {
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        case 6: f(std::integral_constant<int, 6>{}); break;
        case 7: f(std::integral_constant<int, 7>{}); break;
        case 8: f(std::integral_constant<int, 8>{}); break;
    }
}

// Token-collision grouping in the fold: the routed slots of one launch half that pick
// the same local expert, in slot order, run in groups of up to MR. The block of a group's first slot computes all of
// them with the M-row tiles core (M = MR, rows_valid = cnt), so each expert tile is decoded once for the group, and
// hands every row to the per-slot epilogue the ungrouped block uses, at the slot's own output row and counters. A
// row's dot is the same fdot2 chain as with M = 1, so the output is bit-identical.
template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int FUSE, int M, int T = EXL3_GEMV_TILES_TMAX>
__device__ __forceinline__ void exl3_moe_fold_group_dot
(
    Exl3GemvMrParams* __restrict__ pb,
    const half* __restrict__ sh_a,         // cnt rotated rows, size_k apart
    const uint16_t* __restrict__ B,
    const half* __restrict__ svh,
    const half* __restrict__ weights,
    void* __restrict__ C,
    float* __restrict__ out_dst,
    const int out_ld,
    const int* gs,                         // the group's slots (indices into sel), cnt of them
    const int cnt,
    const int row_base,                    // output row of sel index 0 (gate|up: 0 or S; down: 0)
    const int size_k,
    const int size_n,
    const int tile_n,
    const int core,
    const int tpb,
    const int warp_id,
    const int lane,
    const int red_target,
    const int B_tok,
    const int S,
    const Exl3MoeFoldSkip skip,
    const bool batch_seg
)
{
    extern __shared__ char shared_mem[];
    float* sh_red = (float*) shared_mem;
    const int n_tiles = size_n / 16;
    const int n_segs = size_n / 128;
    float acc[T * M];
    if constexpr (T == 4)
    {
        exl3_gemv_dot_tile_splitk_t4<bits, cb, WARPS_PER_BLOCK, M, true>
            (sh_a, size_k, B, size_k, n_tiles, tile_n, warp_id, lane, sh_red, acc, cnt);
    }
    else
    {
        exl3_gemv_dot_tile_splitk_t<bits, cb, WARPS_PER_BLOCK, M, true, T>
        (
            core, tpb, sh_a, size_k, B, size_k, n_tiles, tile_n, warp_id, lane, sh_red, acc,
            [&](int tn, int k0, int k1, float* o)
            {
                exl3_gemv_dot_tile_direct_mr<bits, cb, M>(sh_a, size_k, B, n_tiles, tn, lane, k0, k1, o, cnt);
            },
            cnt
        );
    }
    if (warp_id != 0) return;
    #pragma unroll
    for (int r = 0; r < M; ++r)
    {
        if (r >= cnt) break;
        const int jr = row_base + gs[r];
        const int64_t row_off = (int64_t) jr * size_n;
        if (batch_seg && tpb > 1)
        {
            if constexpr (FUSE == 2)
                exl3_moe_fold_epilogue_batch<M>
                (
                    acc + r, tpb, (float*) C, row_off, size_n, tile_n, lane, svh,
                    0.088388347648f * __half2float(weights[jr]),
                    pb->seg_counters + jr * n_segs + tile_n / 8, pb->red_counters + tile_n / 8,
                    red_target, B_tok, S, skip, out_dst, out_ld
                );
            else
                exl3_gemv_fused_epilogue_mr_batch<c_fp32, 1, M>
                (
                    acc + r, tpb, C, row_off, size_n, 1, tile_n, lane, svh,
                    pb->seg_counters + jr * n_segs + tile_n / 8
                );
        }
        else
        {
            for (int t = 0; t < tpb; ++t)
            {
                if constexpr (FUSE == 2)
                    exl3_moe_fold_epilogue
                    (
                        acc[t * M + r], (float*) C, row_off, size_n, tile_n + t, lane, svh,
                        0.088388347648f * __half2float(weights[jr]),
                        pb->seg_counters + jr * n_segs + (tile_n + t) / 8, pb->red_counters + (tile_n + t) / 8,
                        red_target, B_tok, S, skip, out_dst, out_ld
                    );
                else
                    exl3_gemv_fused_epilogue_mr<c_fp32, 1>
                    (
                        acc + t * M + r, C, row_off, size_n, 1, tile_n + t, lane, svh,
                        pb->seg_counters + jr * n_segs + (tile_n + t) / 8
                    );
            }
        }
    }
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int FUSE, int MR = 1, int FOLD_TMAX = EXL3_GEMV_TILES_TMAX>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_moe_dec_dot_fold
(
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ B_list,
    const uintptr_t* __restrict__ svh_list,
    const int64_t* __restrict__ sel,
    const half* __restrict__ weights,      // (S) for the down launch, else nullptr
    const half* __restrict__ A_src,        // FUSE 1: y (B, size_k); FUSE 2: routed gu (2S, size_k)
    void* __restrict__ C,                  // routed output (slots, size_n); down: + B shared rows
    float* __restrict__ out_dst,           // FUSE 2: trimmed fp32 destination (B, out_ld), else nullptr
    const int out_ld,
    const int size_k,
    const int size_n,
    const int S,
    const int E,
    const int num_tokens,                  // B
    const int core,
    const int tpb,
    const int min_e,
    const int max_e,
    const uintptr_t* __restrict__ suh_list,
    const int top_k,
    const float act_limit,
    const uintptr_t* __restrict__ sh_B,
    const uintptr_t* __restrict__ sh_svh,
    const uintptr_t* __restrict__ sh_suh,
    half* __restrict__ sh_gu,              // (2B, I_sh)
    const int I_sh,
    const float sh_act_limit,
    const half* __restrict__ y,            // (B, Hi), for the shared gate
    const half* __restrict__ gate_w,       // (Hi) or nullptr
    const int Hi,
    const int bits_sh,                     // shared expert width of this launch's matrices, 2..8
    const bool fast_dn,                    // fast down-launch path (both launches of a call agree)
    const bool batch_seg
)
{
    static_assert(FUSE == 1 || FUSE == 2, "fold: fused-rotation forms only");
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;
    const int n_segs = size_n / 128;
    const int B = num_tokens;
    const int routed_slots = FUSE == 1 ? 2 * S : S;
    // down: the rows the grouped reduce waits for -- every routed slot and every shared row, or with fast_dn
    // only this rank's picks and the shared rows (counted by the gate|up launch)
    const int red_target = (FUSE == 2 && fast_dn) ? pb->fold_red_target : S + B;
    const Exl3MoeFoldSkip skip = {fast_dn ? sel : nullptr, min_e, max_e};

    // Shared gate sigmoid(y_t . gate_w), every lane summing h = lane, lane + 32, .. then the xor tree
    auto shared_gate = [&](const int t) -> float
    {
        float acc = 0.0f;
        for (int h = lane; h < Hi; h += 32)
            acc += __half2float(y[(int64_t) t * Hi + h]) * __half2float(gate_w[h]);
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 32);
        return 1.0f / (1.0f + expf(-acc));
    };

    // fast_dn, gate|up launch: per-call state for the down launch, from the first slot row (dispatched first):
    // block t's warp 0 computes token t's shared gate once (the down launch read it in every wave of every
    // shared block), block 0's warp 1 counts this rank's picks
    if constexpr (FUSE == 1)
    {
        if (fast_dn && blockIdx.y == 0)
        {
            if (warp_id == 0 && gate_w && (int) blockIdx.x < B)
            {
                const float g = shared_gate(blockIdx.x);
                if (lane == 0) pb->fold_gate[blockIdx.x] = g;
            }
            if (warp_id == 1 && blockIdx.x == 0)
            {
                int n = 0;
                for (int i = lane; i < S; i += 32) n += exl3_moe_local(sel[i], min_e, max_e) >= 0 ? 1 : 0;
                for (int o = 16; o > 0; o >>= 1) n += __shfl_xor(n, o, 32);
                if (lane == 0) pb->fold_red_target = n + B;
            }
        }
    }

    extern __shared__ char shared_mem[];
    half* sh_a = (half*) (shared_mem + WARPS_PER_BLOCK * MR * FOLD_TMAX * 16 * sizeof(float));

    // Rotation of this warp's split-K chunk of a k-wide input into sh_a; seg_fn(seg) rotates one segment
    auto rotate = [&](const int k, auto seg_fn)
    {
        const int num_k_tiles = k / 16;
        const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        const int kb0 = exl3_uni(warp_id) * chunk;
        const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;
        if (kb0 < kb1)
            for (int seg = kb0 / 8; seg < (kb1 + 7) / 8; ++seg) seg_fn(seg);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    };

    if (j < routed_slots)
    {
        const int n_tiles = size_n / 16;
        const int js = j < S ? j : j - S;
        const int e_loc = exl3_moe_local(sel[js], min_e, max_e);
        const int64_t row_off = (int64_t) j * size_n;
        if (e_loc < 0)
        {
            if (fast_dn) return;           // left out of the reduce (exl3_moe_fold_reduce)
            if constexpr (FUSE == 2)
                if (warp_id == 0)
                    for (int t = 0; t < tpb; ++t)
                        exl3_moe_fold_zero_epilogue
                        (
                            (float*) C, row_off, size_n, tile_n + t, lane,
                            pb->seg_counters + j * n_segs + (tile_n + t) / 8,
                            pb->red_counters + (tile_n + t) / 8, red_target, B, out_dst, out_ld
                        );
            return;
        }
        const int mat = e_loc + (j < S ? 0 : E);
        const half* suh = (const half*) suh_list[mat];
        if constexpr (MR > 1)
        {
            // This half's slots with the same local expert: js's position among them, and the group from js on
            int gs[MR];
            int cnt = 0;
            int before = 0;
            for (int c0 = 0; c0 < S; c0 += 32)
            {
                const int i = c0 + lane;
                const bool m = i < S && exl3_moe_local(sel[i], min_e, max_e) == e_loc;
                uint32_t bm = (uint32_t) __ballot(m);
                const int lo = js - c0;
                const uint32_t below = lo <= 0 ? 0u : (lo >= 32 ? 0xffffffffu : ((1u << lo) - 1u));
                before += __popc(bm & below);
                bm &= ~below;
                while (bm && cnt < MR)
                {
                    const int idx = c0 + __ffs(bm) - 1;
                    #pragma unroll
                    for (int r = 0; r < MR; ++r) if (r == cnt) gs[r] = idx;
                    ++cnt;
                    bm &= bm - 1;
                }
            }
            if (before % MR != 0) return;   // block-uniform: computed by the block of its group's first slot
            if (cnt > 1)
            {
                const int row_base = j - js;
                #pragma unroll
                for (int r = 0; r < MR; ++r)
                {
                    if (r >= cnt) break;
                    const int jr = row_base + gs[r];
                    half* dst = sh_a + r * size_k;
                    if constexpr (FUSE == 1)
                        rotate(size_k, [&](int seg) {
                            exl3_gemv_had_in_128(A_src + (int64_t) (gs[r] / top_k) * size_k + seg * 128,
                                                 dst + seg * 128, suh + seg * 128, lane);
                        });
                    else
                        rotate(size_k, [&](int seg) {
                            half4 a = exl3_moe_act_128(A_src, (int64_t) jr * size_k + seg * 128,
                                                       (int64_t) S * size_k, act_limit, lane);
                            exl3_moe_had_in_128_v(a, dst + seg * 128, suh + seg * 128, lane);
                        });
                }
                const uint16_t* Bm = (const uint16_t*) B_list[mat];
                const half* svh = (const half*) svh_list[mat];
                exl3_moe_fold_group_dot<bits, c_fp32, cb, WARPS_PER_BLOCK, FUSE, MR, FOLD_TMAX>
                    (pb, sh_a, Bm, svh, weights, C, out_dst, out_ld, gs, cnt, row_base, size_k, size_n, tile_n,
                     core, tpb, warp_id, lane, red_target, B, S, skip, batch_seg);
                return;
            }
        }
        if constexpr (FUSE == 1)
            rotate(size_k, [&](int seg) {
                exl3_gemv_had_in_128(A_src + (int64_t) (js / top_k) * size_k + seg * 128,
                                     sh_a + seg * 128, suh + seg * 128, lane);
            });
        else
            rotate(size_k, [&](int seg) {
                half4 a = exl3_moe_act_128(A_src, (int64_t) j * size_k + seg * 128,
                                           (int64_t) S * size_k, act_limit, lane);
                exl3_moe_had_in_128_v(a, sh_a + seg * 128, suh + seg * 128, lane);
            });
        if constexpr (FUSE == 2)
        {
            const float w_scale = 0.088388347648f * __half2float(weights[j]);
            exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 1, true, FOLD_TMAX>
            (
                sh_a, size_k, (const uint16_t*) B_list[mat], size_k, n_tiles, tile_n,
                C, row_off, size_n, 1, (const half*) svh_list[mat],
                pb->seg_counters + j * n_segs, warp_id, lane, core, tpb, batch_seg,
                w_scale, pb->red_counters, red_target, size_n, B, out_dst, out_ld, true, S, skip
            );
        }
        else
        {
            exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 1, true, FOLD_TMAX>
            (
                sh_a, size_k, (const uint16_t*) B_list[mat], size_k, n_tiles, tile_n,
                C, row_off, size_n, 1, (const half*) svh_list[mat],
                pb->seg_counters + j * n_segs, warp_id, lane, core, tpb, batch_seg
            );
        }
        return;
    }

    // Shared expert slots
    if constexpr (FUSE == 1)
    {
        const int js2 = j - routed_slots;
        const int w = js2 / B;             // 0 gate, 1 up
        const int t = js2 - w * B;
        const int n_tiles_sh = I_sh / 16;
        if (tile_n >= n_tiles_sh) return;  // block-uniform
        const half* suh = (const half*) sh_suh[w];
        rotate(size_k, [&](int seg) {
            exl3_gemv_had_in_128(A_src + (int64_t) t * size_k + seg * 128, sh_a + seg * 128, suh + seg * 128, lane);
        });
        exl3_moe_fold_sh_bits(bits_sh, [&](auto kb)
        {
            exl3_gemv_mr_body<decltype(kb)::value, false, cb, WARPS_PER_BLOCK, 1, true, FOLD_TMAX>
            (
                sh_a, size_k, (const uint16_t*) sh_B[w], size_k, n_tiles_sh, tile_n,
                sh_gu, (int64_t) js2 * I_sh, I_sh, 1, (const half*) sh_svh[w],
                pb->seg_counters + j * n_segs, warp_id, lane, core, tpb, batch_seg
            );
        });
    }
    else
    {
        const int t = j - routed_slots;
        const int n_tiles = size_n / 16;
        const half* suh = (const half*) sh_suh[0];
        rotate(I_sh, [&](int seg) {
            half4 a = exl3_moe_act_128(sh_gu, (int64_t) t * I_sh + seg * 128, (int64_t) B * I_sh, sh_act_limit, lane);
            exl3_moe_had_in_128_v(a, sh_a + seg * 128, suh + seg * 128, lane);
        });
        // Shared gate, computed by every warp in the same order (identical in all of them), or with fast_dn
        // once by the gate|up launch
        float g = 1.0f;
        if (gate_w) g = fast_dn ? pb->fold_gate[t] : shared_gate(t);
        exl3_moe_fold_sh_bits(bits_sh, [&](auto kb)
        {
            exl3_gemv_mr_body<decltype(kb)::value, c_fp32, cb, WARPS_PER_BLOCK, 1, true, FOLD_TMAX>
            (
                sh_a, I_sh, (const uint16_t*) sh_B[0], I_sh, n_tiles, tile_n,
                C, (int64_t) j * size_n, size_n, 1, (const half*) sh_svh[0],
                pb->seg_counters + j * n_segs, warp_id, lane, core, tpb, batch_seg,
                0.088388347648f * g, pb->red_counters, red_target, size_n, B, out_dst, out_ld, true, S, skip
            );
        });
    }
}

// Per-(FUSE, MR, FOLD_TMAX) launch dispatchers defined in rocm/quant/comp_units/exl3_moe_fold_*.cu
template <int FUSE, int MR, int FOLD_TMAX>
void exl3_moe_fold_dispatch
(
    dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    int K, int cb, int warps,
    Exl3GemvMrParams* pb, const uintptr_t* B_list, const uintptr_t* svh_list, const int64_t* sel,
    const half* weights, const half* A_src, void* C, float* out_dst, int out_ld, int size_k, int size_n, int S, int E, int B,
    int core, int tpb, int min_e, int max_e, const uintptr_t* suh_list, int top_k, float act_limit,
    const uintptr_t* sh_B, const uintptr_t* sh_svh, const uintptr_t* sh_suh, half* sh_gu,
    int I_sh, float sh_act_limit, const half* y, const half* gate_w, int Hi, int K_sh, bool fast_dn, bool batch_seg
);

#define EXL3_MOE_FOLD_LAUNCH_ONE(bits_val, codebook, warps_val, fuse_val, mr_val, tmax_val) \
    hipLaunchKernelGGL( \
        (exl3_moe_dec_dot_fold<bits_val, (fuse_val == 2), codebook, warps_val, fuse_val, mr_val, tmax_val>), \
        grid, block, smem, stream, \
        pb, B_list, svh_list, sel, weights, A_src, C, out_dst, out_ld, size_k, size_n, S, E, B, core, tpb, min_e, max_e, \
        suh_list, top_k, act_limit, sh_B, sh_svh, sh_suh, sh_gu, I_sh, sh_act_limit, y, gate_w, Hi, K_sh, fast_dn, batch_seg)

#define EXL3_MOE_FOLD_DEFINE_DISPATCH(FUSE_V, MR_V, TMAX_V) \
namespace exl3_moe_fx { \
template <> \
void exl3_moe_fold_dispatch<FUSE_V, MR_V, TMAX_V> \
( \
    dim3 grid, dim3 block, size_t smem, cudaStream_t stream, \
    int K, int cb, int warps, \
    Exl3GemvMrParams* pb, const uintptr_t* B_list, const uintptr_t* svh_list, const int64_t* sel, \
    const half* weights, const half* A_src, void* C, float* out_dst, int out_ld, int size_k, int size_n, int S, int E, int B, \
    int core, int tpb, int min_e, int max_e, const uintptr_t* suh_list, int top_k, float act_limit, \
    const uintptr_t* sh_B, const uintptr_t* sh_svh, const uintptr_t* sh_suh, half* sh_gu, \
    int I_sh, float sh_act_limit, const half* y, const half* gate_w, int Hi, int K_sh, bool fast_dn, bool batch_seg \
) \
{ \
    auto launch_w = [&](auto kb, auto kcb) { \
        constexpr int B_V = decltype(kb)::value; \
        constexpr int CB_V = decltype(kcb)::value; \
        switch (warps) { \
            case 4:  EXL3_MOE_FOLD_LAUNCH_ONE(B_V, CB_V, 4,  FUSE_V, MR_V, TMAX_V); break; \
            case 8:  EXL3_MOE_FOLD_LAUNCH_ONE(B_V, CB_V, 8,  FUSE_V, MR_V, TMAX_V); break; \
            case 16: EXL3_MOE_FOLD_LAUNCH_ONE(B_V, CB_V, 16, FUSE_V, MR_V, TMAX_V); break; \
        } \
    }; \
    auto launch_cb = [&](auto kb) { \
        switch (cb) { \
            case 0: launch_w(kb, std::integral_constant<int, 0>{}); break; \
            case 1: launch_w(kb, std::integral_constant<int, 1>{}); break; \
            case 2: launch_w(kb, std::integral_constant<int, 2>{}); break; \
        } \
    }; \
    switch (K) \
    { \
        case 1: launch_cb(std::integral_constant<int, 1>{}); break; \
        case 2: launch_cb(std::integral_constant<int, 2>{}); break; \
        case 3: launch_cb(std::integral_constant<int, 3>{}); break; \
        case 4: launch_cb(std::integral_constant<int, 4>{}); break; \
        case 5: launch_cb(std::integral_constant<int, 5>{}); break; \
        case 6: launch_cb(std::integral_constant<int, 6>{}); break; \
        case 7: launch_cb(std::integral_constant<int, 7>{}); break; \
        case 8: launch_cb(std::integral_constant<int, 8>{}); break; \
        case EXL3_HALF_BITS(1): launch_w(std::integral_constant<int, EXL3_HALF_BITS(1)>{}, std::integral_constant<int, 2>{}); break; \
        case EXL3_HALF_BITS(2): launch_w(std::integral_constant<int, EXL3_HALF_BITS(2)>{}, std::integral_constant<int, 2>{}); break; \
        case EXL3_HALF_BITS(3): launch_w(std::integral_constant<int, EXL3_HALF_BITS(3)>{}, std::integral_constant<int, 2>{}); break; \
    } \
} \
}

}  // namespace exl3_moe_fx
