#pragma once

#include <ATen/Tensor.h>

class Graph;

// Fused mHC HyperConnection mix / HyperHead collapse

int hc_mix_num_chunks(int R, int row_len);

void hc_mix
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor collapsed,
    bool transpose_comb = true
);

void hc_mix_nocomb
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    double post_eps,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor collapsed
);

void hc_mix_carry
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor collapsed,
    const c10::optional<at::Tensor>& pre_in,
    at::Tensor pre_out
);

void hc_mix_fused
(
    at::Tensor x,
    const c10::optional<at::Tensor>& y,
    const c10::optional<at::Tensor>& post_a,
    const c10::optional<at::Tensor>& comb_a,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor collapsed,
    const c10::optional<at::Tensor>& norm_w,
    const c10::optional<at::Tensor>& norm_y,
    double norm_eps,
    double norm_bias,
    double norm_scale,
    bool transpose_comb = true
);

void hc_head
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    at::Tensor partials,
    at::Tensor collapsed
);

void hc_apply
(
    at::Tensor x,
    const at::Tensor& y,
    const at::Tensor& post,
    const c10::optional<at::Tensor>& comb,
    const c10::optional<at::Tensor>& wn,
    c10::optional<at::Tensor> xw
);

void gr_mix
(
    at::Tensor streams,
    const c10::optional<at::Tensor>& wstreams,
    const at::Tensor& fn,
    const at::Tensor& upt,
    const at::Tensor& w,
    double rms_eps,
    at::Tensor dots,
    c10::optional<at::Tensor> post,
    at::Tensor mixed,
    const c10::optional<at::Tensor>& y_prev = c10::nullopt,
    const c10::optional<at::Tensor>& post_prev = c10::nullopt
);

// Tiled deterministic GatedResidual mix for prefill row counts (hc_mix_tiled.cu)

int gr_mix_tiled_slices(int R, int D, int Mpad);

void gr_mix_tiled
(
    at::Tensor streams,
    const at::Tensor& w,
    const at::Tensor& proj_i8,
    const at::Tensor& proj_sb,
    const at::Tensor& up_i8,
    const at::Tensor& up_sb,
    double rms_eps,
    int M,
    at::Tensor dm_part,
    at::Tensor ss_part,
    at::Tensor rmr,
    at::Tensor t_i8,
    at::Tensor t_s,
    c10::optional<at::Tensor> post,
    at::Tensor mixed,
    const c10::optional<at::Tensor>& y_prev = c10::nullopt,
    const c10::optional<at::Tensor>& post_prev = c10::nullopt
);

// Direct-upx FP16 Tensor-Core GatedResidual mix (CUDA sm_80+ and ROCm RDNA3/4 wave32, hc_mix.cu)
void gr_mix_norm_apply
(
    at::Tensor s3,
    const c10::optional<at::Tensor>& y_prev,
    const c10::optional<at::Tensor>& post_prev,
    const at::Tensor& w_h,
    at::Tensor xw_out,
    double eps
);

void gr_mix_silu_post
(
    const at::Tensor& dm,
    at::Tensor t_out,
    c10::optional<at::Tensor> post_out,
    int64_t H
);

void gr_mix_gate_upx
(
    const at::Tensor& t_in,
    const at::Tensor& upx_h,
    const at::Tensor& xw_in,
    at::Tensor mixed_out
);
