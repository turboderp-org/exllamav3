#pragma once

#include <ATen/Tensor.h>

class Graph;

void ple_gate
(
    const at::Tensor& gate,
    const at::Tensor& value,
    at::Tensor& out,
    float gate_scale
);

void ple_gate_gr
(
    const at::Tensor& gate,
    const at::Tensor& value,
    at::Tensor& out,
    float gate_scale,
    Graph* graph
);

void ple_forward_streams_fused
(
    const at::Tensor& streams,
    const at::Tensor& emb,
    const at::Tensor& kv_w,
    const at::Tensor& norm_key_w,
    const at::Tensor& norm_query_w,
    double rms_eps,
    double norm_bias,
    double gate_scale,
    at::Tensor delta
);

void ple_forward_streams
(
    const at::Tensor& streams,
    const at::Tensor& emb,
    const at::Tensor& key_w,
    const at::Tensor& value_w,
    const at::Tensor& norm_key_w,
    const at::Tensor& norm_query_w,
    const at::Tensor& norm_conv_w,
    const at::Tensor& conv_w,
    const c10::optional<at::Tensor>& conv_state,
    double rms_eps,
    double gate_scale,
    int64_t conv_dilation,
    at::Tensor delta,
    at::Tensor conv_stream
);

void ple_forward_streams_decode
(
    at::Tensor streams,
    const at::Tensor& emb,
    const at::Tensor& key_w,
    const at::Tensor& value_w,
    const at::Tensor& norm_key_w,
    const at::Tensor& norm_query_w,
    const c10::optional<at::Tensor>& norm_conv_w,
    const c10::optional<at::Tensor>& conv_w,
    c10::optional<at::Tensor> conv_state,
    at::Tensor key_buf,
    at::Tensor val_buf,
    double rms_eps,
    double norm_bias,
    double gate_scale,
    int64_t conv_dilation,
    double keep_scale
);
