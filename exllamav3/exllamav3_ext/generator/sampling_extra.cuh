#pragma once

#include <ATen/Tensor.h>

void adaptivep_gumbel_noise_f32
(
    const at::Tensor& probs_in,
    at::Tensor& logits,
    uint32_t random,
    float adapted_target,
    float inv_width,
    float peak_logit_value,
    float sharpness
);

void top_n_sigma
(
    const at::Tensor& logits_in,
    at::Tensor& logits_out,
    float n_sigma
);
