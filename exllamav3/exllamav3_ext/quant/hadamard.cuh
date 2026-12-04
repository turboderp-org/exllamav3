#pragma once

#include <ATen/Tensor.h>

void had_r_128
(
    const at::Tensor& input,
    const at::Tensor& output,
    const c10::optional<at::Tensor>& pre_scale,
    const c10::optional<at::Tensor>& post_scale,
    const float scale
);

void had_r_128_dual
(
    const at::Tensor& input1,
    const at::Tensor& output1,
    const c10::optional<at::Tensor>& pre_scale1,
    const c10::optional<at::Tensor>& post_scale1,
    const at::Tensor& input2,
    const at::Tensor& output2,
    const c10::optional<at::Tensor>& pre_scale2,
    const c10::optional<at::Tensor>& post_scale2,
    const float scale
);

void had_r_128_batch
(
    const at::Tensor& input,
    const at::Tensor& output,
    const c10::optional<at::Tensor>& pre_table,
    const c10::optional<at::Tensor>& post_table,
    const at::Tensor& ids,
    int rows_per_expert,
    const float scale
);

#if !defined(USE_ROCM)
// Fused input 128-point Hadamard (with optional pre_scale suh) + per-row amax + symmetric int8 quant.
void had_r_128_quant_int8
(
    const at::Tensor& input,
    const at::Tensor& output,
    const at::Tensor& row_scales,
    const c10::optional<at::Tensor>& pre_scale,
    const float scale
);

// Fused gated activation (silu/gelu/relu2) + 128-point Hadamard (with optional pre_scale suh) + per-row int8 quant.
// Eliminates the intermediate activation tensor round-trip between gate/up and down_proj.
void act_mul_had_r_128_quant_int8
(
    const at::Tensor& g,
    const at::Tensor& u,
    const at::Tensor& output,
    const at::Tensor& row_scales,
    const c10::optional<at::Tensor>& pre_scale,
    const int act_type,
    const float act_limit,
    const float scale
);

// Fused int32 -> fp32 * (row_scales[m] * w_scale) + output 128-point Hadamard + optional post_scale svh -> fp16/fp32.
// output may be column-sliced (stride(0) >= cols, stride(1) == 1).
void had_r_128_dequant_int32
(
    const at::Tensor& input,
    const at::Tensor& output,
    const at::Tensor& row_scales,
    const c10::optional<at::Tensor>& post_scale,
    const float w_scale
);
#endif
