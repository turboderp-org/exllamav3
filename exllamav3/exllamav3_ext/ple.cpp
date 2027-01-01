// Pure-C++ host launcher for PLE (Per-Layer Embeddings / Engram) kernels.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/ple.cuh.

#include <ATen/ATen.h>
#include "ple.cuh"
#include "gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <cstdio>
#include <string>

#include "util.h"
#include "graph.cuh"
#include "norm.cuh"
#include "rtc_kernel.h"

namespace py = pybind11;

namespace {

constexpr int PLE_THREADS = 256;

}  // namespace

void ple_gate_gr
(
    const at::Tensor& gate,
    const at::Tensor& value,
    at::Tensor& out,
    float gate_scale,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(out.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(gate, kFloat);
    TORCH_CHECK_DTYPE(value, kHalf);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(out.dim() == 4, "out must be [B, S, H, D]");
    TORCH_CHECK(gate.dim() == 3, "gate must be [B, S, H]");
    TORCH_CHECK(value.dim() == 3, "value must be [B, S, D]");
    TORCH_CHECK(out.size(0) == gate.size(0) && out.size(1) == gate.size(1) &&
                out.size(2) == gate.size(2), "out and gate have incompatible shapes");
    TORCH_CHECK(out.size(0) == value.size(0) && out.size(1) == value.size(1) &&
                out.size(3) == value.size(2), "out and value have incompatible shapes");
    TORCH_CHECK(gate.is_contiguous() && value.is_contiguous() && out.is_contiguous(),
                "ple_gate: tensors must be contiguous");
    TORCH_CHECK(out.size(3) % 4 == 0, "out.size(3) must be a multiple of 4");

    uint64_t numel = (uint64_t) out.numel();
    if (!numel) return;

    auto kern = rtc_get_or_compile(
        out.get_device(),
        "ple_gate",
        {"rtc_kernels/ple.cuh"},
        "ple_gate_rtc",
        {{"KERNEL_KIND", "0"}},
        {},
        PLE_THREADS, 1, 1,
        0
    );

    const void* gate_ptr = gate.data_ptr();
    const void* value_ptr = value.data_ptr();
    void* out_ptr = out.data_ptr();
    int h_streams = (int) out.size(2);
    int dim = (int) out.size(3);

    void* args[] =
    {
        &gate_ptr, &value_ptr, &out_ptr, &numel, &h_streams, &dim, &gate_scale
    };
    int blocks = (int) CEIL_DIVIDE(numel, (uint64_t) (4 * PLE_THREADS));
    kern->launch(blocks, 1, 1, args, stream);
}

void ple_gate
(
    const at::Tensor& gate,
    const at::Tensor& value,
    at::Tensor& out,
    float gate_scale
)
{
    ple_gate_gr(gate, value, out, gate_scale, nullptr);
}

// Gates from the normed keys and queries, (B, S, H) fp32, and values, (B, S, D)
static std::pair<at::Tensor, at::Tensor> ple_gate_and_value
(
    const at::Tensor& streams,
    const at::Tensor& emb,
    const at::Tensor& key_w,
    const at::Tensor& value_w,
    const at::Tensor& norm_key_w,
    const at::Tensor& norm_query_w,
    float rms_eps,
    float norm_bias
)
{
    int64_t bsz = streams.size(0);
    int64_t seq = streams.size(1);
    int64_t H = streams.size(2);
    int64_t D = streams.size(3);
    int64_t R = bsz * seq;

    at::Tensor emb2 = emb.view({R, emb.size(2)});
    at::Tensor key = at::matmul(emb2, key_w);
    at::Tensor key_n = at::empty({R * H, D}, streams.options());
    rms_norm(key.view({R * H, D}), norm_key_w, key_n, rms_eps, norm_bias, 1.0f, false, false, (int) H);

    at::Tensor query_n = at::empty({R * H, D}, streams.options());
    at::Tensor s2 = streams.view({R * H, D});
    rms_norm(s2, norm_query_w, query_n, rms_eps, norm_bias, 1.0f, false, false, (int) H);

    at::Tensor gate = at::bmm(query_n.view({R * H, 1, D}), key_n.view({R * H, D, 1}))
        .view({bsz, seq, H});
    at::Tensor value = at::matmul(emb2, value_w).view({bsz, seq, D}).contiguous();
    return {gate.contiguous(), value};
}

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
)
{
    py::gil_scoped_release release;
    const Exl3DeviceGuard device_guard(streams.device());
    int64_t bsz = streams.size(0);
    int64_t seq = streams.size(1);
    int64_t H = streams.size(2);
    int64_t D = streams.size(3);
    int64_t R = bsz * seq;
    int64_t hc = H * D;
    TORCH_CHECK(streams.is_contiguous() && emb.is_contiguous() && delta.is_contiguous(), "ple_forward_streams_fused: contiguous tensors");
    TORCH_CHECK(kv_w.dim() == 2 && kv_w.size(1) == hc + D, "ple_forward_streams_fused: kv_w must be (ple_dim, H * D + D)");
    TORCH_CHECK(D > 0, "ple_forward_streams_fused: norm over an empty stream dimension");
    if (!R || !H) return;
    auto [gate, value] = ple_gate_and_value(streams, emb, kv_w.narrow(1, 0, hc), kv_w.narrow(1, hc, D),
                                            norm_key_w, norm_query_w, (float) rms_eps, (float) norm_bias);
    ple_gate(gate, value, delta, (float) gate_scale);
}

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
)
{
    py::gil_scoped_release release;
    const Exl3DeviceGuard device_guard(streams.device());

    int64_t bsz = streams.size(0);
    int64_t seq = streams.size(1);
    int64_t H = streams.size(2);
    int64_t D = streams.size(3);
    int64_t R = bsz * seq;
    int64_t hc = H * D;
    int64_t state_len = conv_stream.size(2) - seq;
    float eps = (float) rms_eps;
    TORCH_CHECK(streams.is_contiguous() && emb.is_contiguous(), "ple_forward_streams: contiguous inputs");
    TORCH_CHECK(delta.is_contiguous() && conv_stream.is_contiguous(), "ple_forward_streams: contiguous outputs");
    TORCH_CHECK(D > 0, "ple_forward_streams: norm over an empty stream dimension");
    TORCH_CHECK(conv_w.dim() == 3 && state_len == (conv_w.size(2) - 1) * conv_dilation,
                "ple_forward_streams: conv_stream must hold (ksize - 1) * dilation state columns before seq");
    TORCH_CHECK(!conv_state || conv_state->sizes() == at::IntArrayRef({bsz, hc, state_len}),
                "ple_forward_streams: conv_state must be (bsz, H * D, state_len)");

    if (state_len > 0)
    {
        if (conv_state)
            conv_stream.narrow(2, 0, state_len).copy_(conv_state.value());
        else
            conv_stream.narrow(2, 0, state_len).zero_();
    }
    if (!R || !H) return;

    auto opts_f = streams.options();
    auto opts_h = emb.options();

    auto [gate, value] = ple_gate_and_value(streams, emb, key_w, value_w, norm_key_w, norm_query_w, eps, 1.0f);
    at::Tensor gated = at::empty({bsz, seq, H, D}, opts_f);
    ple_gate(gate, value, gated, (float) gate_scale);

    at::Tensor normed = at::empty({R * H, D}, opts_h);
    rms_norm(gated.view({R * H, D}), norm_conv_w, normed, eps, 1.0f, 1.0f, false, false, (int) H);

    conv_stream.narrow(2, state_len, seq)
        .copy_(normed.view({bsz, seq, hc}).transpose(1, 2));
    at::Tensor y = at::conv1d(conv_stream, conv_w, c10::nullopt,
                              at::IntArrayRef {1}, at::IntArrayRef {0},
                              at::IntArrayRef {conv_dilation}, hc);
    at::Tensor conv_out = at::silu(y).transpose(1, 2);

    at::Tensor d2 = delta.view({bsz, seq, hc});
    at::add_out(d2, gated.view({bsz, seq, hc}), conv_out);
}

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
)
{
    py::gil_scoped_release release;
    const Exl3DeviceGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(streams.dim() == 4 && streams.size(0) == 1 && streams.size(1) >= 1 &&
                streams.is_contiguous() && streams.dtype() == at::kFloat,
                "ple_forward_streams_decode: streams must be contiguous (1, S, H, D) float32");
    const int64_t S = streams.size(1);
    TORCH_CHECK(emb.dim() == 3 && emb.size(0) == 1 && emb.size(1) == S &&
                emb.is_contiguous() && emb.dtype() == at::kHalf,
                "ple_forward_streams_decode: emb must be contiguous (1, S, ple_dim) half");

    const int64_t H = streams.size(2);
    const int64_t D = streams.size(3);
    const int64_t hc = H * D;
    TORCH_CHECK(D > 0 && D % 4 == 0, "ple_forward_streams_decode: D must be a positive multiple of 4");
    if (!H) return;

    TORCH_CHECK(key_buf.is_contiguous() && key_buf.dtype() == at::kHalf &&
                key_buf.dim() == 2 && key_buf.size(0) == S && key_buf.size(1) == hc,
                "ple_forward_streams_decode: key_buf must be contiguous (S, H * D) half");
    TORCH_CHECK(val_buf.is_contiguous() && val_buf.dtype() == at::kHalf &&
                val_buf.dim() == 2 && val_buf.size(0) == S && val_buf.size(1) == D,
                "ple_forward_streams_decode: val_buf must be contiguous (S, D) half");
    TORCH_CHECK(norm_key_w.is_contiguous() && norm_key_w.numel() == hc &&
                norm_query_w.is_contiguous() && norm_query_w.numel() == hc &&
                norm_key_w.dtype() == norm_query_w.dtype(),
                "ple_forward_streams_decode: norm weights must be contiguous (H * D) with matching dtype");
    const auto w_dtype = norm_key_w.dtype();
    TORCH_CHECK(w_dtype == at::kHalf || w_dtype == at::kBFloat16,
                "ple_forward_streams_decode: norm weights must be half or bfloat16");

    const bool has_conv = conv_w.has_value();
    int conv_k = 0;
    int state_stride = 0;
    void* conv_state_ptr = nullptr;
    const void* conv_w_ptr = nullptr;
    const void* norm_conv_ptr = nullptr;

    if (has_conv)
    {
        TORCH_CHECK(norm_conv_w.has_value() && norm_conv_w->is_contiguous() &&
                    norm_conv_w->numel() == hc && norm_conv_w->dtype() == w_dtype,
                    "ple_forward_streams_decode: norm_conv_w must match norm_key_w");
        TORCH_CHECK(conv_w->dim() == 3 && conv_w->size(0) == hc && conv_w->size(1) == 1 &&
                    conv_w->size(2) >= 1 && conv_w->is_contiguous() && conv_w->dtype() == at::kHalf,
                    "ple_forward_streams_decode: conv_w must be contiguous (H * D, 1, ksize) half");
        conv_k = (int) conv_w->size(2);
        const int64_t win = (conv_k - 1) * conv_dilation;
        TORCH_CHECK(S == 1 || win == 0 || conv_state.has_value(),
                    "ple_forward_streams_decode: multi-step conv decode requires conv_state");
        if (conv_state.has_value())
        {
            TORCH_CHECK(conv_state->dim() == 2 && conv_state->size(0) == hc &&
                        conv_state->size(1) >= win && conv_state->stride(1) == 1 &&
                        conv_state->dtype() == at::kHalf,
                        "ple_forward_streams_decode: conv_state must be (H * D, >=win) half with unit inner stride");
            state_stride = (int) conv_state->stride(0);
            conv_state_ptr = conv_state->data_ptr();
        }
        conv_w_ptr = conv_w->data_ptr();
        norm_conv_ptr = norm_conv_w->data_ptr();
    }

    at::Tensor emb2 = emb.view({S, emb.size(2)});
    at::mm_out(key_buf, emb2, key_w);
    at::mm_out(val_buf, emb2, value_w);

    int w_bf16 = w_dtype == at::kBFloat16 ? 1 : 0;
    int hc_flag = has_conv ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "ple_decode_bf%d_c%d", w_bf16, hc_flag);
    auto kern = rtc_get_or_compile(
        streams.get_device(),
        key,
        {"rtc_kernels/ple.cuh"},
        "ple_decode_fused_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_W_BF16", std::to_string(w_bf16)},
            {"K_HAS_CONV", std::to_string(hc_flag)},
        },
        {},
        PLE_THREADS, 1, 1,
        0
    );

    void* streams_ptr = streams.data_ptr();
    const void* key_ptr = key_buf.data_ptr();
    const void* val_ptr = val_buf.data_ptr();
    const void* norm_key_ptr = norm_key_w.data_ptr();
    const void* norm_query_ptr = norm_query_w.data_ptr();
    int S_i = (int) S;
    int H_i = (int) H;
    int D_i = (int) D;
    int conv_dil_i = (int) conv_dilation;
    float eps_f = (float) rms_eps;
    float bias_f = (float) norm_bias;
    float gate_f = (float) gate_scale;
    float keep_f = (float) keep_scale;

    void* args[] =
    {
        &streams_ptr, &key_ptr, &val_ptr,
        &norm_key_ptr, &norm_query_ptr, &norm_conv_ptr,
        &conv_w_ptr, &conv_state_ptr,
        &S_i, &H_i, &D_i, &conv_k, &conv_dil_i, &state_stride,
        &eps_f, &bias_f, &gate_f, &keep_f
    };
    kern->launch(H_i, 1, 1, args, stream);
}
