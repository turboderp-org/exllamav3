#pragma once

// Shared ABI-identical parameter block for exl3_moe_coop (host C++ & NVRTC/hipRTC device).
// Host includes via quant/exl3_moe_coop.cuh; device includes via rtc_kernels/exl3_moe_coop.cuh.

#if defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)
    #include "rtc_types.cuh"
    #include "rtc_fp16.cuh"
    using moe_coop_half = rtc_half;
    using moe_coop_i64  = i64;
#else
    #include <cuda_fp16.h>
    #include <cstdint>
    using moe_coop_half = half;
    using moe_coop_i64  = int64_t;
#endif

static_assert(sizeof(moe_coop_half) == 2 && alignof(moe_coop_half) == 2, "moe_coop_half ABI");
static_assert(sizeof(moe_coop_i64)  == 8 && alignof(moe_coop_i64)  == 8, "moe_coop_i64 ABI");
static_assert(sizeof(bool) == 1 && alignof(bool) == 1, "bool ABI");

#define MOE_COOP_ACT_SILU 0
#define MOE_COOP_ACT_GELU 1
#define MOE_COOP_ACT_RELU2 2
#define MOE_COOP_ACT_SILU_OAI 3
#define MOE_COOP_ACT_SOFTCAP 4          // Inkling2 softcapped swiglu: act_limit caps the gate factor, act_limit2 the up lane
#define MOE_COOP_ACT_CLAMPED_RELU2 5    // NemoChonk non-gated clamped relu2: relu(act_limit * tanh(u / act_limit))^2

#define MOE_COOP_THREADS 512
#define MOE_COOP_WNT 2                  // adjacent 16-column tiles per warp (32-column groups per block)
#define MOE_COOP_COLS (MOE_COOP_WNT * 16)

struct MoeCoopParams
{
    // Inputs
    const moe_coop_half* x;             // (bsz, H), row stride x_stride
    int x_stride;
    const moe_coop_i64* sel;            // (bsz, topk) global expert indices
    const moe_coop_half* rw;            // (bsz, topk) routing weights
    int bsz;
    int topk;
    int H;                              // x width (the experts' input width before padding)
    int Hi;                             // gate/up in_features, padded (multiple of 128)
    int I;                              // intermediate width, padded (multiple of 128)
    int Ho;                             // down out_features, padded (multiple of 128)
    int H_out;                          // output width (<= Ho)
    int min_expert;                     // -1: no expert-range filtering; else sel in [min, max) is local
    int max_expert;

    // Per-expert pointer tables (int64 device arrays indexed by local expert)
    const moe_coop_i64* g_trellis;   const moe_coop_i64* g_suh;   const moe_coop_i64* g_svh;
    const moe_coop_i64* u_trellis;   const moe_coop_i64* u_suh;   const moe_coop_i64* u_svh;
    const moe_coop_i64* d_trellis;   const moe_coop_i64* d_suh;   const moe_coop_i64* d_svh;
    const moe_coop_i64* g_bias;         // nullable
    const moe_coop_i64* u_bias;
    const moe_coop_i64* d_bias;
    int act;                            // MOE_COOP_ACT_*
    float act_limit;
    float act_limit2;                   // MOE_COOP_ACT_SOFTCAP: up softcap
    bool gated;                         // false: no gate projection, activation is relu(u) * u

    // Scratch (leading dim >= bsz * topk)
    moe_coop_half* had_g;               // (slots, Hi) rotated gate input (bsz > 1, written by the rot kernel)
    moe_coop_half* had_u;               // (slots, Hi) rotated up input
    bool a_global;                      // true: the GEMV reads had_g / had_u; false (bsz 1): rotated in-block
    void* gu_g;                         // (slots, I) gate GEMV output, half or float (gu_f32)
    void* gu_u;                         // (slots, I)
    bool gu_f32;
    moe_coop_half* act_out;             // (slots, I) activation, rotated for the down projection
    float* d_out;                       // (slots, Ho) down GEMV output before the output rotation
    int* ctr_a;                         // (slots_max, I / 128) completion counters of the gate/up stage
    int* ctr_b;                         // (MAX_BSZN, Ho / 128) completion counters of the down stage
    int ctr_a_len;
    int ctr_b_len;
    int ksplit_a;                       // split-k blocks per chunk per stage (launcher; partial rows at slot + q * slots)
    int ksplit_b;
    int dbg;                            // diagnostics (EXL3_MOE_COOP_DBG): 1 skip A epilogue, 2 skip B reduction
    int* runs;                          // run table (bsz > 1): [n_runs, -, run_start[slots_max + 1], order[slots_max]]
    int slots_max;
    int rows_max;                       // token rows the output scratch holds
    int n_local;                        // entries in the pointer tables
    int sh_gate_n;                      // shared gate weight length (checked against H per call)

    // Output
    float* out;                         // (bsz, H_out), row stride out_stride
    int out_stride;

    // Shared expert (nullable): out += gate * sh_out, gate = sigmoid(x . sh_gate_w) or 1
    const float* sh_out;                // (bsz, H), row stride H
    const moe_coop_half* sh_gate_w;     // (H,) or null
};
