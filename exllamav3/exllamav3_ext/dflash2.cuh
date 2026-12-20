#pragma once

#include <ATen/Tensor.h>

void dflash2_dynconv
(
    const at::Tensor& x,
    const at::Tensor& dyn,
    const at::Tensor& base,
    at::Tensor& out,
    int64_t group_size,
    bool accumulate
);

void dflash2_selector_walk
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    at::Tensor& out,
    const c10::optional<at::Tensor>& conf
);

void dflash2_topk
(
    const at::Tensor& logits,
    int64_t vocab,
    double scale,
    double softcap,
    at::Tensor& values,
    at::Tensor& indices
);

void dflash2_selector_tree
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& gate,
    const at::Tensor& pred_cb,
    const at::Tensor& succ_cb,
    const at::Tensor& anchor,
    double temp_scale,
    int64_t tree_size,
    bool force_spine,
    at::Tensor& out_ids,
    at::Tensor& out_parent,
    at::Tensor& out_depth,
    at::Tensor& out_tree_meta
);

void compact_kv_rows
(
    const at::Tensor& ptrs,
    const at::Tensor& row_bytes,
    const at::Tensor& src_rows,
    const at::Tensor& dst_rows
);
