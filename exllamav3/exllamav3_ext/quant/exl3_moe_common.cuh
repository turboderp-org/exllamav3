#pragma once

#include <cuda_fp16.h>
#include <stdint.h>
#include "exl3_kernel_map.cuh"   // EXL3_GEMM_BASE_THREADS, SMEM_MAX

#define MOE_ACT_SILU 0
#define MOE_ACT_GELU 1
#define MOE_ACT_RELU2_NOGATE 2  // non-gated relu2 (NemotronH): gate GEMM and staging skipped
#define MOE_ACT_SOFTCAP 5       // Inkling2 softcapped swiglu: act_limit caps the gate factor, act_limit2 the up lane
#define MOE_ACT_CLAMPED_RELU2_NOGATE 6  // NemoChonk non-gated clamped relu2: relu(act_limit * tanh(u / act_limit))^2

#define MOE_SMS_PER_EXPERT 8       // default/minimum group width, also sets max concurrency (buffer count)
#define MOE_MAX_SMS_PER_EXPERT 32  // widest expert group when few experts are active
#define MOE_TILESIZE_K 32
#define MOE_TILESIZE_M 16          // default row tile; the 32 / 64 row tiles are separate kernel instances
#define MOE_SH_STAGES 3
#define MOE_FRAG_STAGES 3

#define EXL3_MOE_KERNEL_ARGS                    \
    const half* __restrict__ hidden_state,      \
    half* __restrict__ temp_state_g,            \
    half* __restrict__ temp_state_u,            \
    half* __restrict__ temp_intermediate_g,     \
    half* __restrict__ temp_intermediate_u,     \
    float* __restrict__ output_state,           \
                                                \
    const uint16_t** __restrict__ gate_trellis, \
    const half** __restrict__ gate_suh,         \
    const half** __restrict__ gate_svh,         \
    const uint16_t** __restrict__ up_trellis,   \
    const half** __restrict__ up_suh,           \
    const half** __restrict__ up_svh,           \
    const uint16_t** __restrict__ down_trellis, \
    const half** __restrict__ down_suh,         \
    const half** __restrict__ down_svh,         \
                                                \
    const int64_t* __restrict__ expert_count,   \
    const int64_t* __restrict__ token_sorted,   \
    const half* __restrict__ weight_sorted,     \
                                                \
    const int hidden_dim,                       \
    const int intermediate_dim,                 \
    const int num_experts,                      \
    const int num_experts_per_tok,              \
    const int max_tokens_per_expert,            \
    const int concurrency,                      \
    const float act_limit,                      \
    const float act_limit2,                     \
    const int act_function,                     \
    const int K_gate,                           \
    const int K_up,                             \
    const int K_down,                           \
                                                \
    int* __restrict__ locks,                    \
                                                \
    float* __restrict__ output_scratch,         \
    const int64_t* __restrict__ fused_base,     \
                                                \
    const int count_lo,                         \
    const int count_hi,                         \
                                                \
    const int* __restrict__ order,              \
    const int num_order
