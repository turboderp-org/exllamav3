#pragma once

#include <ATen/Tensor.h>
#include "graph.cuh"

// Runtime LoRA delta for the graph-captured decode paths: y += (x @ A) @ B, recorded with
// patchable I/O sites (GP_lora_x, GP_lora_y) so it can sit inside a captured graph next to the
// quantized GEMM it extends (BC_LinearEXL3::lora_gr / BC_LinearFP16::lora_gr).
//
// Two implementations:
//   - Scalar two-launch (lora_a_gr + lora_b_gr): fp32 rank intermediate, low overhead at small
//     (m <= 8 && R <= 32) and fallback for SM < 80 / ROCm.
//   - Single-launch fused tensor-core (lora_fused_gr on SM80+ when m > 8 || R > 32): m16n8k16
//     MMA for both shrink and expand with deterministic last-block split-K reduction to fp16 t_h,
//     a co-resident sense-reversing grid barrier, and 1 graph node recording both GP_lora_x and
//     GP_lora_y. Zero cudaMemset and bit-exact deterministic across replays.
//
// Shapes:
//   x:       half (.., K) contiguous
//   a:       half (R, >= K) contiguous
//   b:       half (R, >= N) contiguous
//   y:       half or fp32 (.., N), unit column stride, uniformly strided rows
//   t_part:  fp32 1D scratch (>= max(m * R, S_K * M_blocks * R_blocks * BM * 16)); reused as
//            (m, R) fp32 scratch on the scalar fallback path
//   t_h:     half (>= m, R) contiguous intermediate produced by Phase 1 for Phase 2
//   barrier: int32 (>= 2 + M_blocks * R_blocks) contiguous, zero-initialized once
//            [counter, sense, done_ctr[0..]]
//
// Columns of a beyond K, or of b beyond N, are never read: a padded adapter over an unpadded
// activation (and vice versa) needs no staging.

void lora_a_gr
(
    const at::Tensor& x,
    const at::Tensor& a,
    at::Tensor& t,
    Graph* graph
);

void lora_b_gr
(
    const at::Tensor& t,
    const at::Tensor& b,
    at::Tensor& y,
    Graph* graph
);

void lora_fused_gr
(
    const at::Tensor& x,
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& y,
    at::Tensor& t_part,
    at::Tensor& t_h,
    at::Tensor& barrier,
    Graph* graph
);
