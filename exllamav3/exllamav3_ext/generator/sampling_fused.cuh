#pragma once

#include <ATen/Tensor.h>

#define FUSED_SAMPLER_MAX_BLOCKS 128

// Histogram buffer geometry for mode 3 (top-K/top-P): per row, a coarse and a refinement
// histogram (u64 mass[BUCKETS] + u32 count[BUCKETS] each) plus a control block
#define FUSED_SAMPLER_HIST_BUCKETS 1024
#define FUSED_SAMPLER_HIST_STRIDE (2 * FUSED_SAMPLER_HIST_BUCKETS * 12 + 64)

// Filter flag bits for mode 2/3
#define FUSED_SAMPLER_F_TOPK   1
#define FUSED_SAMPLER_F_TOPP   2
#define FUSED_SAMPLER_F_MINP   4
#define FUSED_SAMPLER_F_NSIGMA 8

// Top-K rejection verification limits / control-block stride
#define FUSED_SAMPLER_MAX_REJ_K 32
#define FUSED_SAMPLER_REJ_CTRL_BYTES 320

void fused_sampler
(
    const at::Tensor& logits,
    const c10::optional<at::Tensor>& logit_mask,
    const c10::optional<at::Tensor>& logit_bitmask,
    at::Tensor& out,
    at::Tensor& workspace,
    int size,
    float inv_temp,
    float minp_log,
    uint32_t random,
    int mode,
    int filters,
    int top_k,
    float top_p,
    float inv_temp_filter,
    const c10::optional<at::Tensor>& histogram,
    float n_sigma = 0.0f
);

void fused_rejection_verify
(
    const at::Tensor& logits,
    const c10::optional<at::Tensor>& logit_mask,
    const c10::optional<at::Tensor>& logit_bitmask,
    const at::Tensor& draft_ids,
    const at::Tensor& draft_cands,
    const at::Tensor& draft_probs,
    at::Tensor& out,
    at::Tensor& workspace,
    at::Tensor& rej_ctrl,
    int size,
    float inv_temp,
    float minp_log,
    uint32_t random,
    int mode,
    int filters,
    int top_k,
    float top_p,
    float inv_temp_filter,
    const c10::optional<at::Tensor>& histogram,
    float n_sigma = 0.0f
);

void draft_topk_sample
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& inv_temp,
    const at::Tensor& minp_log,
    at::Tensor& out_ids,
    at::Tensor& out_conf,
    at::Tensor& out_probs,
    at::Tensor& out_idx,
    uint32_t seed
);

void apply_logit_bitmask
(
    const at::Tensor& logits_in,
    at::Tensor& logits_out,
    const at::Tensor& bitmask
);
