#pragma once

#include <ATen/Tensor.h>
#include "../graph.cuh"

int exl3_moe_max_concurrency(int device);

void exl3_moe
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& expert_count,
    const at::Tensor& token_sorted,
    const at::Tensor& weight_sorted,

    const at::Tensor& temp_state_g,
    const at::Tensor& temp_state_u,
    const at::Tensor& temp_intermediate_g,
    const at::Tensor& temp_intermediate_u,

    const int act_function,

    const float K_gate,
    const float K_up,
    const float K_down,

    const at::Tensor& gate_ptrs_trellis,
    const at::Tensor& gate_ptrs_suh,
    const at::Tensor& gate_ptrs_svh,
    const at::Tensor& up_ptrs_trellis,
    const at::Tensor& up_ptrs_suh,
    const at::Tensor& up_ptrs_svh,
    const at::Tensor& down_ptrs_trellis,
    const at::Tensor& down_ptrs_suh,
    const at::Tensor& down_ptrs_svh,

    const bool gate_mcg,
    const bool gate_mul1,
    const bool up_mcg,
    const bool up_mul1,
    const bool down_mcg,
    const bool down_mul1,

    const float act_limit,
    const float act_limit2,
    const int num_active,
    const c10::optional<at::Tensor>& output_scratch,
    const c10::optional<at::Tensor>& fused_base,
    const int count_lo,
    const int count_hi,
    const int m_tile,
    const c10::optional<at::Tensor>& order      // (num_active,) int32 processing order, or none (index order)
);

void exl3_moe_gather
(
    at::Tensor output_state,
    const at::Tensor& output_scratch,
    const at::Tensor& flat_expert,
    const at::Tensor& inv_order,
    const at::Tensor& expert_start,
    const at::Tensor& slot_base,
    const at::Tensor& slot_kind,
    const at::Tensor& weight_sorted
);

void exl3_moe_rows
(
    const at::Tensor& x,                // [tokens (+ sentinel), dim] fp16
    const at::Tensor& token_sorted,     // token of every sorted assignment
    const at::Tensor& seg_start,        // (segments,) first sorted assignment of each
    const at::Tensor& seg_count,        // (segments,) rows of each
    at::Tensor out,                     // [sum of counts, dim] (cmax == 0) or [segments * cmax, dim] fp16
    int64_t cmax = 0                    // 0 = ragged back-to-back; > 0 = padded to cmax rows per segment (zeros past count)
);
