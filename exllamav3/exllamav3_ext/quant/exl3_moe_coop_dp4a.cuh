#pragma once

#include <cuda_runtime.h>
#include <memory>
#include "../rtc_kernel.h"
#include "exl3_moe_coop.cuh"

// Register-streaming 4-tile-per-warp FP32-exact dp4a (0x4B000000u IEEE-754 bit-hack) MoE kernels
// for mul1 (cb == 2) low bitrates (K in {1, 1.5, 2, 2.5, 3, 3.5, 4}).
//
// Each warp owns 4 adjacent 16x16 tiles (64 output columns). For integer K = 1..4, 4 consecutive
// runs (32 weights = all 16 k-rows of two exclusive output columns per lane) span exactly K uint32
// words per lane -> 100% compile-time immediate bit shifts, 1 __shfl_sync per 32 weights, zero
// SMEM weight staging, zero shuffle reductions, and uniform-broadcast activation reads.
//
// Env override: EXL3_MOE_DP4A=0 disables the path (falls back to exl3_moe_coop_a/b_rtc).

struct MoeCoopDp4aKernel
{
    std::shared_ptr<RTCKernel> kernel;
    int smem;
    int tcols;      // output columns per block (64 or 128)
    int threads;    // 256
};

bool exl3_moe_coop_dp4a_enabled();

// Per-stage kernel selectors (return {nullptr, 0, 0, 0} if unsupported or disabled).
MoeCoopDp4aKernel exl3_moe_coop_dp4a_select_a(float K_gu, int cb, int Hi, int I, int slots, bool bsz1, int device, int wide_override);
MoeCoopDp4aKernel exl3_moe_coop_dp4a_select_b(float K_d,  int cb, int I, int Ho, int slots, bool bsz1, int device, int wide_override);
