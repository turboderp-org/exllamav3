#pragma once

#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>

#include "exl3_moe_common.cuh"
#include "../util.h"
#include "../util.cuh"
#include "exl3_kernel_map.cuh"
#include "hadamard_inner.cuh"
#if defined(USE_ROCM)
    // The RDNA inner (WMMA) and the pipelined mainloop the PIPE instances run (rocm/quant). With
    // MOE_TILESIZE_K = 32 this kernel is the RDNA inner's only live caller of its split-K path (every RDNA
    // GEMM shape has TILESIZE_K = 16), so a wrong fused-MoE output on RDNA points there first
    #include "../rocm/quant/exl3_gemm_inner_rdna.cuh"
    #include "../rocm/quant/exl3_moe_inner_rdna.cuh"
    #include "../rocm/quant/exl3_moe_inner_i8_rdna.cuh"
#else
    #include "exl3_gemm_inner.cuh"
#endif
#include "exl3_devctx.cuh"
#include "../ptx.cuh"

// M_TILE: rows per GEMM tile. 16 is the general instance; 32 and 64 (mul1 only) amortise the
// B dequant over more rows and are launched separately over the experts whose token count
// warrants them ([count_lo, count_hi], see exl3_moe). Separate instances rather than one
// kernel with a runtime tier switch: the tiers' register frames would otherwise share one
// 128-register budget and the 16-row path pays for tiles it never runs. On RDNA the inner implements
// the 16-row tile only; the wide tiles come from the pipelined mainloop below
template<int t_bits, int cb, int MT, int N_TILE, bool t_half>
__device__ __forceinline__
void moe_gemm_tile
(
    const half* __restrict__ in_addr,
    const uint16_t* __restrict__ trellis,
    half* __restrict__ out_addr,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks,
    const int K
)
{
    // Fragment pipeline depth: the 64-row tile keeps two B stages so its A fragments fit
    constexpr int FS = (MT >= 64) ? 2 : MOE_FRAG_STAGES;
    #define ARGS in_addr, trellis, out_addr, MIN(size_m, MT), size_k, size_n, locks, nullptr
    #define SHAPE_ARGS MT, MOE_TILESIZE_K, N_TILE, MOE_SH_STAGES, FS
    // Compile-time rate: t_bits, or t_bits + 0.5 with t_half (mul1 codebook only). Otherwise the runtime K
    // arrives in half-bit units (2 * bits + half, see bits_k.cuh): even = integer rates, odd = the
    // half-integer rates 1.5 / 2.5 / 3.5 (mul1 codebook only, the host checks)
    if constexpr (t_bits)
        exl3_gemm_kernel_inner<t_bits, t_half, false, cb, SHAPE_ARGS, false>(ARGS);
    else switch(K)
    {
        case 2:  exl3_gemm_kernel_inner<1, false, false, cb, SHAPE_ARGS, false>(ARGS); break;
        case 4:  exl3_gemm_kernel_inner<2, false, false, cb, SHAPE_ARGS, false>(ARGS); break;
        case 6:  exl3_gemm_kernel_inner<3, false, false, cb, SHAPE_ARGS, false>(ARGS); break;
        case 8:  exl3_gemm_kernel_inner<4, false, false, cb, SHAPE_ARGS, false>(ARGS); break;
        case 10: exl3_gemm_kernel_inner<5, false, false, cb, SHAPE_ARGS, false>(ARGS); break;
        case 12: exl3_gemm_kernel_inner<6, false, false, cb, SHAPE_ARGS, false>(ARGS); break;
        case 14: exl3_gemm_kernel_inner<7, false, false, cb, SHAPE_ARGS, false>(ARGS); break;
        case 16: exl3_gemm_kernel_inner<8, false, false, cb, SHAPE_ARGS, false>(ARGS); break;
        case 3:  if constexpr (cb == 2) exl3_gemm_kernel_inner<1, true, false, cb, SHAPE_ARGS, false>(ARGS); break;
        case 5:  if constexpr (cb == 2) exl3_gemm_kernel_inner<2, true, false, cb, SHAPE_ARGS, false>(ARGS); break;
        case 7:  if constexpr (cb == 2) exl3_gemm_kernel_inner<3, true, false, cb, SHAPE_ARGS, false>(ARGS); break;
    };
    #undef ARGS
    #undef SHAPE_ARGS
}

#if defined(USE_ROCM)

// Pipelined mainloop (rocm/quant/exl3_moe_inner_rdna.cuh): one expert GEMM of size_m rows in row tiles of
// 64 / 48 / 32 / 16 (the smallest that covers the rest, capped at 64), sharing each dequantized B
// fragment across the row blocks. Mixed-K mul1 kernels (t_bits == 0, cb == 2) also handle half-integer
// rates (1.5 / 2.5 / 3.5 bpw) and wide row tiles (64 / 32 / 16) for the common 2.0..4.0 bpw mixed rates,
// so mixed-bitrate models (e.g. 3.0/3.5 or 3.0/4.0) stay pipelined and amortize B loads at prefill.
//
// OPT (EXL3_ROCM_MOE_PIPE_OPT, host-side default on for gfx12, N_TILE == 128 only): row tiles up
// to 128 rows for compile-time rates - 80 / 96 / 128 cover an expert of 65..128 rows in ONE pass,
// so the trellis of prefill-sized experts (the majority at a 4k prefill with EXL3_MOE_FUSED_ROWS =
// 128, average ~80 rows at Qwen3-Next geometry) is streamed and decoded once, not twice as the
// 64 + 16 split does. At N = 128 (FN = 1), 128 rows use 64 accumulator VGPRs and double-buffered
// B staging fits in 32 KB LDS, keeping two 512-thread blocks per WGP with zero register spills;
// N = 256 (FN = 2) stays on the plain pipelined kernel (<= 64 rows) because wider tiles exceed the
// 192-VGPR budget. Runtime-K mul1 gets the 128-row tile on top of the existing wide chain. Each
// row block accumulates the same k order regardless of how rows are grouped into tiles, and the
// stream-K slices depend only on (size_k, size_n, grid), so an expert's output is bit-identical
// between the OPT and the existing dispatch.
template<int t_bits, int cb, int N_TILE, bool t_half, bool OPT = false>
__device__ __forceinline__
void moe_gemm_rows_pipe
(
    const half* in_addr,
    const uint16_t* trellis,
    half* out_addr,
    int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks,
    const int K
)
{
    static_assert(!OPT || N_TILE == 128, "PIPE_OPT wide tiles are for N_TILE == 128 only");
    constexpr int PB = t_half ? EXL3_HALF_BITS(t_bits) : t_bits;
    #define PIPE_ARGS(MT) in_addr, trellis, out_addr, MIN(size_m, MT), size_k, size_n, locks
    #define PIPE_DISPATCH_WIDE(BITS) \
        do { \
            if constexpr (OPT) { \
                if (size_m > 80)      { moe_pipe::moe_gemm_pipe<BITS, cb, 8, MOE_TILESIZE_K, N_TILE, true>(PIPE_ARGS(128)); tm = 128; } \
                else if (size_m > 48) { moe_pipe::moe_gemm_pipe<BITS, cb, 4, MOE_TILESIZE_K, N_TILE, true>(PIPE_ARGS(64)); tm = 64; } \
                else if (size_m > 16) { moe_pipe::moe_gemm_pipe<BITS, cb, 2, MOE_TILESIZE_K, N_TILE, true>(PIPE_ARGS(32)); tm = 32; } \
                else                  { moe_pipe::moe_gemm_pipe<BITS, cb, 1, MOE_TILESIZE_K, N_TILE, true>(PIPE_ARGS(16)); tm = 16; } \
            } else { \
                if (size_m > 24) { moe_pipe::moe_gemm_pipe<BITS, cb, 4, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(64)); tm = 64; } \
                else             { moe_pipe::moe_gemm_pipe<BITS, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); tm = 16; } \
            } \
        } while (0)
    while (size_m > 0)
    {
        int tm = 16;
        if constexpr (t_bits)
        {
            if constexpr (OPT)
            {
                if (size_m > 96)      { moe_pipe::moe_gemm_pipe<PB, cb, 8, MOE_TILESIZE_K, N_TILE, true>(PIPE_ARGS(128)); tm = 128; }
                else if (size_m > 80) { moe_pipe::moe_gemm_pipe<PB, cb, 6, MOE_TILESIZE_K, N_TILE, true>(PIPE_ARGS(96)); tm = 96; }
                else if (size_m > 64) { moe_pipe::moe_gemm_pipe<PB, cb, 5, MOE_TILESIZE_K, N_TILE, true>(PIPE_ARGS(80)); tm = 80; }
                else if (size_m > 48) { moe_pipe::moe_gemm_pipe<PB, cb, 4, MOE_TILESIZE_K, N_TILE, true>(PIPE_ARGS(64)); tm = 64; }
                else if (size_m > 32) { moe_pipe::moe_gemm_pipe<PB, cb, 3, MOE_TILESIZE_K, N_TILE, true>(PIPE_ARGS(48)); tm = 48; }
                else if (size_m > 16) { moe_pipe::moe_gemm_pipe<PB, cb, 2, MOE_TILESIZE_K, N_TILE, true>(PIPE_ARGS(32)); tm = 32; }
                else                  { moe_pipe::moe_gemm_pipe<PB, cb, 1, MOE_TILESIZE_K, N_TILE, true>(PIPE_ARGS(16)); tm = 16; }
            }
            else
            {
                if (size_m > 48)      { moe_pipe::moe_gemm_pipe<PB, cb, 4, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(64)); tm = 64; }
                else if (size_m > 32) { moe_pipe::moe_gemm_pipe<PB, cb, 3, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(48)); tm = 48; }
                else if (size_m > 16) { moe_pipe::moe_gemm_pipe<PB, cb, 2, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(32)); tm = 32; }
                else                  { moe_pipe::moe_gemm_pipe<PB, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); tm = 16; }
            }
        }
        else if constexpr (cb == 2)
        {
            // Runtime K in half-bit units (integer + mul1 half-integer rates), with wide row tiles
            // for 2.0..4.0 bpw where mixed-bitrate MoE models spend nearly all of prefill
            switch (K)
            {
                case 2:  moe_pipe::moe_gemm_pipe<1, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 3:  moe_pipe::moe_gemm_pipe<EXL3_HALF_BITS(1), cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 4:  PIPE_DISPATCH_WIDE(2); break;
                case 5:  PIPE_DISPATCH_WIDE(EXL3_HALF_BITS(2)); break;
                case 6:  PIPE_DISPATCH_WIDE(3); break;
                case 7:  PIPE_DISPATCH_WIDE(EXL3_HALF_BITS(3)); break;
                case 8:  PIPE_DISPATCH_WIDE(4); break;
                case 10: moe_pipe::moe_gemm_pipe<5, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 12: moe_pipe::moe_gemm_pipe<6, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 14: moe_pipe::moe_gemm_pipe<7, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 16: moe_pipe::moe_gemm_pipe<8, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
            }
        }
        else
        {
            // Runtime K in half-bit units, integer rates only (mcg)
            switch (K)
            {
                case 2:  moe_pipe::moe_gemm_pipe<1, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 4:  moe_pipe::moe_gemm_pipe<2, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 6:  moe_pipe::moe_gemm_pipe<3, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 8:  moe_pipe::moe_gemm_pipe<4, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 10: moe_pipe::moe_gemm_pipe<5, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 12: moe_pipe::moe_gemm_pipe<6, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 14: moe_pipe::moe_gemm_pipe<7, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
                case 16: moe_pipe::moe_gemm_pipe<8, cb, 1, MOE_TILESIZE_K, N_TILE>(PIPE_ARGS(16)); break;
            }
        }
        in_addr += tm * size_k;
        out_addr += tm * size_n;
        size_m -= tm;
    }
    #undef PIPE_DISPATCH_WIDE
    #undef PIPE_ARGS
}

// Pipelined INT8 WMMA mainloop (rocm/quant/exl3_moe_inner_i8_rdna.cuh): mul1 only, compile-time K.
// Input rows sit in-place inside each row's 2*size_k-byte half slot ([0..size_k) int8 + float scale at size_k),
// so advancing `const half* in_addr += tm * size_k` advances by tm * 2*size_k bytes automatically.
template<int t_bits, int N_TILE, bool t_half>
__device__ __forceinline__
void moe_gemm_rows_pipe_i8
(
    const half* in_addr,
    const uint16_t* trellis,
    half* out_addr,
    int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks
)
{
    constexpr int PB = t_half ? EXL3_HALF_BITS(t_bits) : t_bits;
    #define PIPE_I8_ARGS(MT) in_addr, trellis, out_addr, MIN(size_m, MT), size_k, size_n, locks
    while (size_m > 0)
    {
        int tm;
        if (size_m > 48)      { moe_pipe_i8::moe_gemm_pipe_i8<PB, 4, MOE_TILESIZE_K, N_TILE>(PIPE_I8_ARGS(64)); tm = 64; }
        else if (size_m > 32) { moe_pipe_i8::moe_gemm_pipe_i8<PB, 3, MOE_TILESIZE_K, N_TILE>(PIPE_I8_ARGS(48)); tm = 48; }
        else if (size_m > 16) { moe_pipe_i8::moe_gemm_pipe_i8<PB, 2, MOE_TILESIZE_K, N_TILE>(PIPE_I8_ARGS(32)); tm = 32; }
        else                  { moe_pipe_i8::moe_gemm_pipe_i8<PB, 1, MOE_TILESIZE_K, N_TILE>(PIPE_I8_ARGS(16)); tm = 16; }
        in_addr += tm * size_k;
        out_addr += tm * size_n;
        size_m -= tm;
    }
    #undef PIPE_I8_ARGS
}

// The pipelined instances are built for EXL3_MOE_PIPE_WPE waves per SIMD, so two blocks fit one WGP; the
// host launches that many only after the runtime occupancy query confirms it (exl3_moe.cu)
#define EXL3_MOE_KERNEL_ATTR __attribute__((amdgpu_waves_per_eu((PIPE || PIPE_I8) ? EXL3_MOE_PIPE_WPE : 1)))

#else
#define EXL3_MOE_KERNEL_ATTR
#endif

// PIPE (RDNA only): true = the g/u/d GEMMs run the pipelined mainloop (EXL3_ROCM_MOE_PIPE=1, default),
// false = the shared inner through moe_gemm_tile (the CUDA path, EXL3_ROCM_MOE_PIPE=0 on RDNA).
// PIPE_I8 (RDNA only, mul1): true = INT8 WMMA pipelined mainloop (EXL3_ROCM_MOE_INT8=1, gfx11/gfx12).
// PIPE_OPT (RDNA only, N = 128 only): pipelined mainloop with wide 80 / 96 / 128-row tiles and
// double-buffered B staging (EXL3_ROCM_MOE_PIPE_OPT, default on for gfx12). CUDA never instantiates it.
template<int t_bits, int MOE_TILESIZE_N, int cb, int M_TILE = MOE_TILESIZE_M, bool t_half = false, bool PIPE = false, bool PIPE_I8 = false, bool PIPE_OPT = false>
__global__ __launch_bounds__(EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16)
EXL3_MOE_KERNEL_ATTR
void exl3_moe_kernel(EXL3_MOE_KERNEL_ARGS)
{
#if !defined(USE_ROCM)
    static_assert(!PIPE && !PIPE_I8, "the pipelined mainloops exist for RDNA only");
#endif
    const int group_idx = blockIdx.z;
    const int block_idx = blockIdx.x;
    const int group_size = gridDim.x;  // SMs per expert, set at launch
    const int num_groups = gridDim.z;
    const int block_threads = EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16;  // blockDim.x
    const int group_threads = group_size * block_threads;
    const int warp_id = threadIdx.x / 32;
    const int warps_per_group = group_threads / 32;
    const int warps_per_block = block_threads / 32;
    const int warp_idx0 = block_idx * warps_per_block + warp_id;

    // Buffers for group
    temp_state_g += group_idx * max_tokens_per_expert * hidden_dim;
    temp_state_u += group_idx * max_tokens_per_expert * hidden_dim;
    temp_intermediate_g += group_idx * max_tokens_per_expert * intermediate_dim;
    temp_intermediate_u += group_idx * max_tokens_per_expert * intermediate_dim;

    // Barriers for group sync
    int* barrier_counters_sense = locks + BARRIER_LOCKS_OFFSET;

    // Expert scheduler state, self-resetting: [0] next ticket, [1] retired groups, [2 + g] ticket for group g
    int* sched = locks + MOE_SCHED_OFFSET;

    // Individual GEMM barriers per group
    locks += group_idx * MAX(hidden_dim, intermediate_dim) / 128;

    // Dynamic expert assignment: each group processes the expert its current ticket names. Initial tickets are the
    // group indices; after finishing an expert, a group draws the next unclaimed ticket, so load balances greedily
    // without assuming uniform cost per expert. Tickets name experts through the host's order table when there is
    // one (largest first: an expert's cost follows its row tiles, and groups that draw big experts last finish far
    // apart), else the active experts are numbered in scan order
    int ticket = group_idx;

    // Loop over the experts this group draws
    int start = 0;
    int end = 0;
    int expert_idx = 0;
    int expert_idx_assign = 0;
    for (;;)
    {
        int token_count = 0;
        if (order)
        {
            if (ticket >= num_order) break;
            expert_idx = order[ticket];
            start = 0;
            for (int i = 0; i < expert_idx; ++i) start += (int) expert_count[i];
            token_count = (int) expert_count[expert_idx];
            end = start + token_count;
        }
        else
        {
            bool found = false;
            for (; expert_idx < num_experts; ++expert_idx)
            {
                // Token span for current expert
                start = end;
                end += expert_count[expert_idx];
                token_count = end - start;

                // Skip if no tokens or too many tokens for fused kernel (batch is handled by reconstruct path
                // outside kernel)
                if (token_count == 0) continue;
                if (token_count > max_tokens_per_expert) continue;
                // Skip if outside this launch's row-tile tier
                if (token_count < count_lo || token_count > count_hi) continue;

                // Skip if expert is claimed by a different group
                if (expert_idx_assign++ != ticket) continue;
                found = true;
                break;
            }
            if (!found) break;
        }

        // EXL3 weights for g, u, d
        const uint16_t* exp_gate_trellis = gate_trellis[expert_idx];
        const half* exp_gate_suh = gate_suh[expert_idx];
        const half* exp_gate_svh = gate_svh[expert_idx];
        const uint16_t* exp_up_trellis = up_trellis[expert_idx];
        const half* exp_up_suh = up_suh[expert_idx];
        const half* exp_up_svh = up_svh[expert_idx];
        const uint16_t* exp_down_trellis = down_trellis[expert_idx];
        const half* exp_down_suh = down_suh[expert_idx];
        const half* exp_down_svh = down_svh[expert_idx];

        // Gather + input hadamard for g, u. Non-gated mode skips the g staging (and the g GEMM
        // below); the activation synthesizes the gate lane from u
        const bool gated = act_function != MOE_ACT_RELU2_NOGATE && act_function != MOE_ACT_CLAMPED_RELU2_NOGATE;
        auto had_gather_gu_in = [&]()
        {
            const int warps_per_token = hidden_dim / 128;
            const int64_t* top_x = token_sorted + start;
#if defined(USE_ROCM)
            if constexpr (PIPE_I8)
            {
                const int lane = threadIdx.x & 31;
                const int total_jobs = gated ? (token_count * 2) : token_count;
                for (int job = warp_idx0; job < total_jobs; job += warps_per_group)
                {
                    const int row = gated ? (job >> 1) : job;
                    const bool is_up = gated ? ((job & 1) != 0) : true;
                    const int token_idx = (int) top_x[row];
                    const half* in_row = hidden_state + (size_t) token_idx * hidden_dim;
                    const half* suh = is_up ? exp_up_suh : exp_gate_suh;
                    half* dst_h = (is_up ? temp_state_u : temp_state_g) + (size_t) row * hidden_dim;
                    float local_amax = 0.0f;
                    for (int ch = 0; ch < warps_per_token; ++ch)
                    {
                        had_hf_r_128_inner<true, false>(
                            in_row + ch * 128,
                            dst_h + ch * 128,
                            suh + ch * 128,
                            0.088388347648f
                        );
                        half4 v = ((const half4*) (dst_h + ch * 128))[lane];
                        local_amax = fmaxf(local_amax, fmaxf(
                            fmaxf(fabsf(__half2float(__low2half(v.x))), fabsf(__half2float(__high2half(v.x)))),
                            fmaxf(fabsf(__half2float(__low2half(v.y))), fabsf(__half2float(__high2half(v.y))))
                        ));
                    }
                    moe_pipe_i8::quantize_row_inplace_wave(dst_h, hidden_dim, local_amax, lane);
                }
                group_barrier(group_idx, group_size, barrier_counters_sense);
                return;
            }
#endif
            const int total_warps = token_count * warps_per_token;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int token_idx = top_x[warp_idx / warps_per_token];
                int token_off = warp_idx % warps_per_token;
                const half* in_ptr = hidden_state + token_idx * hidden_dim + token_off * 128;
                if (gated)
                    had_hf_r_128_inner<true, false>
                    (
                        in_ptr,
                        temp_state_g + 128 * warp_idx,
                        exp_gate_suh + 128 * token_off,
                        0.088388347648f
                    );
                had_hf_r_128_inner<true, false>
                (
                    in_ptr,
                    temp_state_u + 128 * warp_idx,
                    exp_up_suh + 128 * token_off,
                    0.088388347648f
                );
            }
            group_barrier(group_idx, group_size, barrier_counters_sense);
        };

        had_gather_gu_in();

        // GEMM over the expert's rows in tiles of M_TILE. The wide instances finish an
        // expert's remainder with the largest smaller tile that covers it (64 -> 32 -> 16) so a
        // 96-row expert runs 64 + 32 instead of two 64-row tiles with half of one idle
        auto gemm = [&](const half* in_addr, half* out_addr, const uint16_t* trellis, const int K,
                        const int size_k, const int size_n)
        {
            int size_m = token_count;
            while (size_m > 0)
            {
                int tm;
                if constexpr (M_TILE >= 64)
                {
                    if (size_m > 32)      { moe_gemm_tile<t_bits, cb, 64, MOE_TILESIZE_N, t_half>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks, K); tm = 64; }
                    else if (size_m > 16) { moe_gemm_tile<t_bits, cb, 32, MOE_TILESIZE_N, t_half>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks, K); tm = 32; }
                    else                  { moe_gemm_tile<t_bits, cb, 16, MOE_TILESIZE_N, t_half>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks, K); tm = 16; }
                }
                else if constexpr (M_TILE == 32)
                {
                    if (size_m > 16)      { moe_gemm_tile<t_bits, cb, 32, MOE_TILESIZE_N, t_half>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks, K); tm = 32; }
                    else                  { moe_gemm_tile<t_bits, cb, 16, MOE_TILESIZE_N, t_half>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks, K); tm = 16; }
                }
                else
                {
                    moe_gemm_tile<t_bits, cb, 16, MOE_TILESIZE_N, t_half>(in_addr, trellis, out_addr, size_m, size_k, size_n, locks, K); tm = 16;
                }
                in_addr += tm * size_k;
                out_addr += tm * size_n;
                size_m -= tm;
            }
        };

        // Output hadamard for g, u + activation+gate + input hadamard for d
        auto had_guad = [&]()
        {
            const int warps_per_token = intermediate_dim / 128;
#if defined(USE_ROCM)
            if constexpr (PIPE_I8)
            {
                const int lane = threadIdx.x & 31;
                for (int row = warp_idx0; row < token_count; row += warps_per_group)
                {
                    half* row_g = temp_intermediate_g + (size_t) row * intermediate_dim;
                    half* row_u = temp_intermediate_u + (size_t) row * intermediate_dim;
                    float local_amax = 0.0f;
                    for (int ch = 0; ch < warps_per_token; ++ch)
                    {
                        had_hf_r_128_guad_inner
                        (
                            row_g + ch * 128,
                            row_u + ch * 128,
                            row_g + ch * 128,
                            exp_gate_svh + ch * 128,
                            exp_up_svh + ch * 128,
                            exp_down_suh + ch * 128,
                            0.088388347648f,
                            act_limit,
                            act_limit2,
                            act_function
                        );
                        half4 v = ((const half4*) (row_g + ch * 128))[lane];
                        local_amax = fmaxf(local_amax, fmaxf(
                            fmaxf(fabsf(__half2float(__low2half(v.x))), fabsf(__half2float(__high2half(v.x)))),
                            fmaxf(fabsf(__half2float(__low2half(v.y))), fabsf(__half2float(__high2half(v.y))))
                        ));
                    }
                    moe_pipe_i8::quantize_row_inplace_wave(row_g, intermediate_dim, local_amax, lane);
                }
                group_barrier(group_idx, group_size, barrier_counters_sense);
                return;
            }
#endif
            const int total_warps = token_count * warps_per_token;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int token_off = warp_idx % warps_per_token;
                had_hf_r_128_guad_inner
                (
                    temp_intermediate_g + 128 * warp_idx,
                    temp_intermediate_u + 128 * warp_idx,
                    temp_intermediate_g + 128 * warp_idx,
                    exp_gate_svh + 128 * token_off,
                    exp_up_svh + 128 * token_off,
                    exp_down_suh + 128 * token_off,
                    0.088388347648f,
                    act_limit,
                    act_limit2,
                    act_function
                );
            }
            group_barrier(group_idx, group_size, barrier_counters_sense);
        };

#if defined(USE_ROCM)
        // g, u and d through ONE call site: with three, clang outlines the GEMM lambda (FLAT loads,
        // callee-saved spills), and the outlined runtime-K instance hangs on gfx11 for half-integer rates at
        // the N = 256 tile (every wave returns into the lambda's own epilogue: s[30:31] holds the epilogue
        // address when s_setpc_b64 runs). Same order and barriers as the CUDA sequence below
        #pragma nounroll
        for (int p = gated ? 0 : 1; p < 3; ++p)
        {
            if (p == 2)
            {
                group_barrier(group_idx, group_size, barrier_counters_sense);
                had_guad();
            }
            const half* in_addr     = p == 0 ? temp_state_g : (p == 1 ? temp_state_u : temp_intermediate_g);
            half* out_addr          = p == 0 ? temp_intermediate_g : (p == 1 ? temp_intermediate_u : temp_state_g);
            const uint16_t* trellis = p == 0 ? exp_gate_trellis : (p == 1 ? exp_up_trellis : exp_down_trellis);
            const int K             = p == 0 ? K_gate : (p == 1 ? K_up : K_down);
            const int size_k        = p == 2 ? intermediate_dim : hidden_dim;
            const int size_n        = p == 2 ? hidden_dim : intermediate_dim;
            if constexpr (PIPE_I8)
                moe_gemm_rows_pipe_i8<t_bits, MOE_TILESIZE_N, t_half>(in_addr, trellis, out_addr, token_count, size_k, size_n, locks);
            else if constexpr (PIPE)
                moe_gemm_rows_pipe<t_bits, cb, MOE_TILESIZE_N, t_half, PIPE_OPT>(in_addr, trellis, out_addr, token_count, size_k, size_n, locks, K);
            else
                gemm(in_addr, out_addr, trellis, K, size_k, size_n);
        }
#else
        auto gemm_up = [&](const half* in_addr, half* out_addr, const uint16_t* trellis, const int K)
        {
            gemm(in_addr, out_addr, trellis, K, hidden_dim, intermediate_dim);
        };
        auto gemm_down = [&](const half* in_addr, half* out_addr, const uint16_t* trellis, const int K)
        {
            gemm(in_addr, out_addr, trellis, K, intermediate_dim, hidden_dim);
        };

        if (gated)
            gemm_up(temp_state_g, temp_intermediate_g, exp_gate_trellis, K_gate);
        gemm_up(temp_state_u, temp_intermediate_u, exp_up_trellis, K_up);
        group_barrier(group_idx, group_size, barrier_counters_sense);
        had_guad();
        gemm_down(temp_intermediate_g, temp_state_g, exp_down_trellis, K_down);
#endif
        group_barrier(group_idx, group_size, barrier_counters_sense);

        // Output hadamard for d + scatter add
        auto had_d_out = [&]()
        {
            const int warps_per_token = hidden_dim / 128;
            const int total_warps = token_count * warps_per_token;
            const int64_t* top_x = token_sorted + start;
            const half* weights = weight_sorted + start;
            // Deterministic mode (output_scratch set): every fused assignment owns a compact
            // slot (fused_base[expert] + row within the expert) and the weighted output is
            // stored there; exl3_moe_gather then sums each token's top-k slots in a fixed
            // order. Otherwise the contributions are atomically added into the token row in
            // arrival order, which is not bit-reproducible run to run
            const int64_t slot_base = output_scratch ? fused_base[expert_idx] : 0;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int row = warp_idx / warps_per_token;
                int token_idx = top_x[row];
                half weight = weights[row];
                int token_off = warp_idx % warps_per_token;
                if (output_scratch)
                {
                    float* out_ptr = output_scratch + (slot_base + row) * hidden_dim + token_off * 128;
                    had_hf_r_128_d_inner<false>
                    (
                        temp_state_g + 128 * warp_idx,
                        out_ptr,
                        exp_down_svh + 128 * token_off,
                        0.088388347648f * __half2float(weight)
                    );
                }
                else
                {
                    float* out_ptr = output_state + token_idx * hidden_dim + token_off * 128;
                    had_hf_r_128_d_inner<true>
                    (
                        temp_state_g + 128 * warp_idx,
                        out_ptr,
                        exp_down_svh + 128 * token_off,
                        0.088388347648f * __half2float(weight)
                    );
                }
            }
        };

        had_d_out();

        // Draw the next ticket and publish it to the group through the end-of-expert barrier, which also protects
        // the temp buffers for reuse. Grabbed tickets continue from num_groups since 0..num_groups-1 are implicit
        if (block_idx == 0 && threadIdx.x == 0)
            sched[2 + group_idx] = num_groups + atomicAdd(&sched[0], 1);
        group_barrier(group_idx, group_size, barrier_counters_sense);
        ticket = sched[2 + group_idx];
        // (the scan resumes behind this expert)
        if (!order) ++expert_idx;
    }

    // Retire group; last group out resets the scheduler for the next launch. The acq_rel increment orders each
    // group's earlier ticket grabs before the last group's reset (plain atomics are relaxed, so without this a
    // straggler's in-flight grab could land after the reset and leak into the next launch)
    if (block_idx == 0 && threadIdx.x == 0)
    {
        cuda::atomic_ref<int, cuda::thread_scope_device> next_ticket(sched[0]);
        cuda::atomic_ref<int, cuda::thread_scope_device> retired_groups(sched[1]);
        int retired = retired_groups.fetch_add(1, cuda::memory_order_acq_rel);
        if (retired == num_groups - 1)
        {
            next_ticket.store(0, cuda::memory_order_relaxed);
            retired_groups.store(0, cuda::memory_order_relaxed);
        }
    }
}
