#pragma once

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

void sparse_head_argmax
(
    at::Tensor x,
    at::Tensor w,
    const c10::optional<at::Tensor>& bias,
    int64_t n_active,
    at::Tensor cols,
    at::Tensor out_ids,
    at::Tensor out_conf,
    at::Tensor scratch,
    const c10::optional<at::Tensor>& emb_rows,
    const c10::optional<at::Tensor>& out_emb,
    // Output transforms of the head, applied to the winning logit (out_conf)
    float pre_scale = 1.0f,
    float softcap = 0.0f,
    float post_scale = 1.0f,
    // Optional per-group (or per-column) fp16 scale (num_groups, n_alloc) when w is int8
    const c10::optional<at::Tensor>& w_scale = c10::nullopt
);
