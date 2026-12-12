#include <cuda_fp16.h>
#include <ATen/ATen.h>
#include "ple.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <pybind11/pybind11.h>
#include "util.h"
#include "util.cuh"
#include "graph.cuh"
#include "norm.cuh"

namespace py = pybind11;

#define NUM_THREADS 256

// PLE stream gate (Qwen3.8-Flash-Next): out = sigmoid(signed_sqrt(gate * gate_scale)) * value,
// the shared value row broadcast over the hyper-connection streams:
//
//     out[b, s, h, :] = sigmoid(ss(gate[b, s, h] * gate_scale)) * value[b, s, :]
//     ss(g) = sign(g) * sqrt(max(|g|, 1e-6)), with sign(0) = 0 (matching torch.sign)
//
// gate (B, S, H) fp32 raw dot products, value (B, S, D) fp16, out (B, S, H, D) fp32.

__global__ __launch_bounds__(NUM_THREADS)
void ple_gate_kernel
(
    const float* __restrict__ gate,
    const half* __restrict__ value,
    float* __restrict__ out,
    const size_t numel,          // B * S * H * D
    const int h_streams,
    const int dim,
    const float gate_scale
)
{
    size_t idx = ((size_t) blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 4) return;
    size_t e = idx * 4;
    size_t rh = e / dim;
    size_t d = e - rh * dim;
    size_t r = rh / h_streams;

    float g = gate[rh] * gate_scale;
    float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
    float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
    float s = __fdividef(1.0f, 1.0f + __expf(-ss));

    half4 v4 = *(const half4*) (value + r * dim + d);
    float4 o4;
    o4.x = s * LOW_TO_FLOAT(v4.x);
    o4.y = s * HIGH_TO_FLOAT(v4.x);
    o4.z = s * LOW_TO_FLOAT(v4.y);
    o4.w = s * HIGH_TO_FLOAT(v4.y);
    *(float4*) (out + e) = o4;
}

void ple_gate_gr
(
    const at::Tensor& gate,
    const at::Tensor& value,
    at::Tensor& out,
    float gate_scale,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(out.device());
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

    size_t numel = out.numel();
    if (!numel) return;
    size_t blocks = CEIL_DIVIDE(numel, 4 * NUM_THREADS);
    ple_gate_kernel<<<blocks, NUM_THREADS, 0, stream>>>
    (
        (const float*) gate.data_ptr(),
        (const half*) value.data_ptr(),
        (float*) out.data_ptr(),
        numel,
        (int) out.size(2),
        (int) out.size(3),
        gate_scale
    );

    cuda_check(cudaPeekAtLastError());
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

// Whole PLE forward_streams as one C++ call: the layer sits at the very front of the forward
// pass and its many tiny ops made it host-bound (~250us/token mostly GPU idle) when issued
// from python. No graph capture -- just the same op sequence (ATen + the ext kernels) without
// the python/C++ transitions. Mirrors PLELayer.forward_streams (the retained python
// reference) exactly:
//
//   key    = norm_key(emb @ key_w.T)          grouped RMS (streams of D), fp32 out
//   query  = norm_query(streams)              fp32 out
//   gate   = per-stream key . query dots      batched (1, D) x (D, 1) bmm
//   gated  = sigmoid(ss(gate * scale)) * (emb @ value_w.T)     (ple_gate kernel)
//   normed = norm_conv(gated)                 half out
//   conv_stream = [conv_state | normed^T]; out = silu(depthwise dilated conv1d)
//   delta  = gated + out^T

// DeepSeek-V4.1 Engram form of ple_forward_streams: one projection of the n-gram rows gives the keys and the
// value together, there is no conv, and the norms carry their own constant bias. delta receives the gated
// value broadcast over the streams directly
void ple_forward_streams_fused
(
    const at::Tensor& streams,       // (bsz, seq, H, D) fp32 contiguous
    const at::Tensor& emb,           // (bsz, seq, ple_dim) half
    const at::Tensor& kv_w,          // (ple_dim, H * D + D) half (the fp16 Linear's matmul layout)
    const at::Tensor& norm_key_w,    // (H * D) half/bf16 raw weight
    const at::Tensor& norm_query_w,
    double rms_eps,
    double norm_bias,
    double gate_scale,
    at::Tensor delta                 // (bsz, seq, H, D) fp32 out
)
{
    py::gil_scoped_release release;
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    int64_t bsz = streams.size(0);
    int64_t seq = streams.size(1);
    int64_t H = streams.size(2);
    int64_t D = streams.size(3);
    int64_t R = bsz * seq;
    int64_t hc = H * D;
    float eps = (float) rms_eps;
    float bias = (float) norm_bias;
    TORCH_CHECK(streams.is_contiguous() && emb.is_contiguous() && delta.is_contiguous(), "ple_forward_streams_fused: contiguous tensors");
    TORCH_CHECK(kv_w.dim() == 2 && kv_w.size(1) == hc + D, "ple_forward_streams_fused: kv_w must be (ple_dim, H * D + D)");
    TORCH_CHECK(D > 0, "ple_forward_streams_fused: norm over an empty stream dimension");
    if (!R || !H) return;
    auto opts_f = streams.options();
    at::Tensor emb2 = emb.view({R, emb.size(2)});
    at::Tensor key = at::matmul(emb2, kv_w.narrow(1, 0, hc));                 // (R, hc) half
    at::Tensor key_n = at::empty({R * H, D}, opts_f);
    rms_norm(key.view({R * H, D}), norm_key_w, key_n, eps, bias, 1.0f, false, false, (int) H);
    at::Tensor query_n = at::empty({R * H, D}, opts_f);
    at::Tensor s2 = streams.view({R * H, D});
    rms_norm(s2, norm_query_w, query_n, eps, bias, 1.0f, false, false, (int) H);
    at::Tensor gate = at::bmm(query_n.view({R * H, 1, D}), key_n.view({R * H, D, 1}))
        .view({bsz, seq, H});
    at::Tensor value = at::matmul(emb2, kv_w.narrow(1, hc, D)).view({bsz, seq, D}).contiguous();
    ple_gate(gate.contiguous(), value, delta, (float) gate_scale);
}

void ple_forward_streams
(
    const at::Tensor& streams,       // (bsz, seq, H, D) fp32 contiguous
    const at::Tensor& emb,           // (bsz, seq, ple_dim) half
    const at::Tensor& key_w,         // (ple_dim, H * D) half (the fp16 Linear's matmul layout)
    const at::Tensor& value_w,       // (ple_dim, D) half
    const at::Tensor& norm_key_w,    // (H * D) half/bf16 raw weight (+1 constant bias)
    const at::Tensor& norm_query_w,
    const at::Tensor& norm_conv_w,
    const at::Tensor& conv_w,        // (H * D, 1, ksize) half
    const c10::optional<at::Tensor>& conv_state,   // (bsz, H * D, state_len) half, or none
    double rms_eps,
    double gate_scale,
    int64_t conv_dilation,
    at::Tensor delta,                // (bsz, seq, H, D) fp32 out
    at::Tensor conv_stream           // (bsz, H * D, state_len + seq) half out
)
{
    py::gil_scoped_release release;
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());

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
    // The causal conv over [state | new columns] must yield exactly seq outputs
    TORCH_CHECK(conv_w.dim() == 3 && state_len == (conv_w.size(2) - 1) * conv_dilation,
                "ple_forward_streams: conv_stream must hold (ksize - 1) * dilation state columns before seq");
    TORCH_CHECK(!conv_state || conv_state->sizes() == at::IntArrayRef({bsz, hc, state_len}),
                "ple_forward_streams: conv_state must be (bsz, H * D, state_len)");

    // conv column stream: [state | new columns]. With no tokens (or no streams) there is no delta
    // and the conv stream is just the carried state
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

    at::Tensor emb2 = emb.view({R, emb.size(2)});
    at::Tensor key = at::matmul(emb2, key_w);                                // (R, hc) half
    at::Tensor key_n = at::empty({R * H, D}, opts_f);
    rms_norm(key.view({R * H, D}), norm_key_w, key_n, eps, 1.0f, 1.0f, false, false, (int) H);

    at::Tensor query_n = at::empty({R * H, D}, opts_f);
    at::Tensor s2 = streams.view({R * H, D});
    rms_norm(s2, norm_query_w, query_n, eps, 1.0f, 1.0f, false, false, (int) H);

    at::Tensor gate = at::bmm(query_n.view({R * H, 1, D}), key_n.view({R * H, D, 1}))
        .view({bsz, seq, H});
    at::Tensor value = at::matmul(emb2, value_w).view({bsz, seq, D}).contiguous();

    at::Tensor gated = at::empty({bsz, seq, H, D}, opts_f);
    ple_gate(gate.contiguous(), value, gated, (float) gate_scale);

    at::Tensor normed = at::empty({R * H, D}, opts_h);
    rms_norm(gated.view({R * H, D}), norm_conv_w, normed, eps, 1.0f, 1.0f, false, false, (int) H);

    // new conv columns, then the dilated depthwise conv
    conv_stream.narrow(2, state_len, seq)
        .copy_(normed.view({bsz, seq, hc}).transpose(1, 2));
    at::Tensor y = at::conv1d(conv_stream, conv_w, c10::nullopt,
                              at::IntArrayRef {1}, at::IntArrayRef {0},
                              at::IntArrayRef {conv_dilation}, hc);
    at::Tensor conv_out = at::silu(y).transpose(1, 2);                        // (bsz, seq, hc)

    at::Tensor d2 = delta.view({bsz, seq, hc});
    at::add_out(d2, gated.view({bsz, seq, hc}), conv_out);
}

// Single-token (bsz == 1, seq == 1) fused PLE decode kernel: collapses all post-projection ops
// (norm_key, norm_query, per-stream dot product, signed-sqrt sigmoid gate, norm_conv, dilated
// causal depthwise conv1d + SiLU, in-place conv_state shift, and in-place streams residual add)
// into a single kernel launch of H blocks (one block per residual stream).
//
// Exploits two algebraic identities to eliminate intermediate buffers and extra passes:
//   1. dot(rms(k) * wk, rms(q) * wq) = (rmf_k * rmf_q) * dot(k * wk, q * wq)
//   2. rms(s * v)                    = sqrt(s^2 * mean(v^2) + eps)
// so all four reductions complete in a single pass + one block reduction.

#define PLE_DEC_THREADS 256
using ple_bfloat16 = __nv_bfloat16;

template <bool clamp>
__device__ __forceinline__ void ple_read_half4(float4& f4, const half4* addr)
{
    half4 h4;
    READ64(h4, addr);
    f4.x = LOW_TO_FLOAT(h4.x);
    f4.y = HIGH_TO_FLOAT(h4.x);
    f4.z = LOW_TO_FLOAT(h4.y);
    f4.w = HIGH_TO_FLOAT(h4.y);
    if constexpr (clamp)
    {
        f4.x = CLAMP_FP16(f4.x);
        f4.y = CLAMP_FP16(f4.y);
        f4.z = CLAMP_FP16(f4.z);
        f4.w = CLAMP_FP16(f4.w);
    }
}

template <typename weight_t>
__device__ __forceinline__ void ple_read_weight4(float4& f4, const weight_t* base, int col)
{
    if constexpr (std::is_same_v<weight_t, ple_bfloat16>)
    {
        bfloat164 h4;
        READ64(h4, ((const bfloat164*) base) + col);
        f4.x = __bfloat162float(__low2bfloat16(h4.x));
        f4.y = __bfloat162float(__high2bfloat16(h4.x));
        f4.z = __bfloat162float(__low2bfloat16(h4.y));
        f4.w = __bfloat162float(__high2bfloat16(h4.y));
    }
    else
    {
        ple_read_half4<false>(f4, ((const half4*) base) + col);
    }
}

template <typename weight_t>
__device__ __forceinline__ float ple_read_weight_scalar(const weight_t* addr)
{
    if constexpr (std::is_same_v<weight_t, ple_bfloat16>)
        return __bfloat162float(*addr);
    else
        return __half2float(*addr);
}

template <typename weight_t, bool HAS_CONV>
__global__ __launch_bounds__(PLE_DEC_THREADS)
void ple_decode_fused_kernel
(
    float* __restrict__ streams,              // (S, H, D) fp32, updated in place
    const half* __restrict__ key,             // (S, H, D) fp16
    const half* __restrict__ value,           // (S, D) fp16
    const weight_t* __restrict__ norm_key_w,  // (H, D)
    const weight_t* __restrict__ norm_query_w,// (H, D)
    const weight_t* __restrict__ norm_conv_w, // (H, D) or null
    const half* __restrict__ conv_w,          // (H * D, conv_k) fp16 or null
    half* __restrict__ conv_state,            // (H * D, state_stride) fp16 or null, updated in place
    const int S,
    const int H,
    const int D,
    const int conv_k,
    const int conv_dil,
    const int state_stride,
    const float rms_eps,
    const float norm_bias,
    const float gate_scale,
    const float keep_scale
)
{
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid / warpSize;
    const int lane_id = tid % warpSize;
    const int num_warps = PLE_DEC_THREADS / warpSize;
    const int columns = D >> 2;
    const size_t h_off = (size_t) h * (size_t) D;
    const size_t hc = (size_t) H * (size_t) D;

    const weight_t* wk_ptr = norm_key_w + h_off;
    const weight_t* wq_ptr = norm_query_w + h_off;

    __shared__ float s_k2[32];
    __shared__ float s_q2[32];
    __shared__ float s_dot[32];
    __shared__ float s_v2[32];
    __shared__ float s_params[2];

    for (int t = 0; t < S; ++t)
    {
        const size_t s_off = (size_t) t * hc + h_off;
        const size_t v_off = (size_t) t * (size_t) D;
        const half4* key_h4 = (const half4*) (key + s_off);
        const float4* q_f4 = (const float4*) (streams + s_off);
        const half4* val_h4 = (const half4*) (value + v_off);

        float sum_k2 = 0.0f;
        float sum_q2 = 0.0f;
        float sum_dot = 0.0f;
        float sum_v2 = 0.0f;

        for (int col = tid; col < columns; col += PLE_DEC_THREADS)
        {
            float4 k4, q4, wk4, wq4;
            ple_read_half4<true>(k4, key_h4 + col);
            READ128(q4, q_f4 + col);
            ple_read_weight4(wk4, wk_ptr, col);
            ple_read_weight4(wq4, wq_ptr, col);

            sum_k2 = fmaf(k4.x, k4.x, sum_k2);
            sum_k2 = fmaf(k4.y, k4.y, sum_k2);
            sum_k2 = fmaf(k4.z, k4.z, sum_k2);
            sum_k2 = fmaf(k4.w, k4.w, sum_k2);

            sum_q2 = fmaf(q4.x, q4.x, sum_q2);
            sum_q2 = fmaf(q4.y, q4.y, sum_q2);
            sum_q2 = fmaf(q4.z, q4.z, sum_q2);
            sum_q2 = fmaf(q4.w, q4.w, sum_q2);

            sum_dot = fmaf(k4.x * (wk4.x + norm_bias), q4.x * (wq4.x + norm_bias), sum_dot);
            sum_dot = fmaf(k4.y * (wk4.y + norm_bias), q4.y * (wq4.y + norm_bias), sum_dot);
            sum_dot = fmaf(k4.z * (wk4.z + norm_bias), q4.z * (wq4.z + norm_bias), sum_dot);
            sum_dot = fmaf(k4.w * (wk4.w + norm_bias), q4.w * (wq4.w + norm_bias), sum_dot);

            if constexpr (HAS_CONV)
            {
                float4 v4;
                ple_read_half4<false>(v4, val_h4 + col);
                sum_v2 = fmaf(v4.x, v4.x, sum_v2);
                sum_v2 = fmaf(v4.y, v4.y, sum_v2);
                sum_v2 = fmaf(v4.z, v4.z, sum_v2);
                sum_v2 = fmaf(v4.w, v4.w, sum_v2);
            }
        }

        for (int off = warpSize / 2; off > 0; off >>= 1)
        {
            sum_k2  += __shfl_xor_sync(0xffffffff, sum_k2, off);
            sum_q2  += __shfl_xor_sync(0xffffffff, sum_q2, off);
            sum_dot += __shfl_xor_sync(0xffffffff, sum_dot, off);
            if constexpr (HAS_CONV)
                sum_v2 += __shfl_xor_sync(0xffffffff, sum_v2, off);
        }
        if (lane_id == 0)
        {
            s_k2[warp_id] = sum_k2;
            s_q2[warp_id] = sum_q2;
            s_dot[warp_id] = sum_dot;
            if constexpr (HAS_CONV) s_v2[warp_id] = sum_v2;
        }
        __syncthreads();

        if (warp_id == 0)
        {
            sum_k2  = lane_id < num_warps ? s_k2[lane_id]  : 0.0f;
            sum_q2  = lane_id < num_warps ? s_q2[lane_id]  : 0.0f;
            sum_dot = lane_id < num_warps ? s_dot[lane_id] : 0.0f;
            if constexpr (HAS_CONV)
                sum_v2 = lane_id < num_warps ? s_v2[lane_id] : 0.0f;
            for (int off = warpSize / 2; off > 0; off >>= 1)
            {
                sum_k2  += __shfl_xor_sync(0xffffffff, sum_k2, off);
                sum_q2  += __shfl_xor_sync(0xffffffff, sum_q2, off);
                sum_dot += __shfl_xor_sync(0xffffffff, sum_dot, off);
                if constexpr (HAS_CONV)
                    sum_v2 += __shfl_xor_sync(0xffffffff, sum_v2, off);
            }
            if (lane_id == 0)
            {
                float rmf_k = rsqrtf(sum_k2 / (float) D + rms_eps);
                float rmf_q = rsqrtf(sum_q2 / (float) D + rms_eps);
                float gate = sum_dot * (rmf_k * rmf_q);
                float g = gate * gate_scale;
                float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
                float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
                float s = __fdividef(1.0f, 1.0f + __expf(-ss));
                s_params[0] = s;
                if constexpr (HAS_CONV)
                    s_params[1] = rsqrtf((s * s * sum_v2) / (float) D + rms_eps);
            }
        }
        __syncthreads();

        const float s = s_params[0];

        if constexpr (HAS_CONV)
        {
            const float rmf_g = s_params[1];
            const int win = (conv_k - 1) * conv_dil;
            const half* val_t = value + v_off;
            float* streams_t = streams + (size_t) t * hc;
            for (int d = tid; d < D; d += PLE_DEC_THREADS)
            {
                const size_t c = h_off + (size_t) d;
                float v_f = __half2float(val_t[d]);
                float g_f = s * v_f;
                float wc = ple_read_weight_scalar(norm_conv_w + c) + norm_bias;
                half normed_h = __float2half_rn((g_f * wc) * rmf_g);

                const half* cw = conv_w + c * (size_t) conv_k;
                float acc = 0.0f;
                if (conv_state && win > 0)
                {
                    half* row = conv_state + c * (size_t) state_stride;
                    for (int k = 0; k < conv_k - 1; ++k)
                        acc = fmaf(__half2float(row[k * conv_dil]), __half2float(cw[k]), acc);
                    for (int j = 0; j < win - 1; ++j)
                        row[j] = row[j + 1];
                    row[win - 1] = normed_h;
                }
                acc = fmaf(__half2float(normed_h), __half2float(cw[conv_k - 1]), acc);
                float conv_out = acc * __fdividef(1.0f, 1.0f + __expf(-acc));
                streams_t[c] += (g_f + conv_out) * keep_scale;
            }
        }
        else
        {
            const float sk = s * keep_scale;
            float4* s_f4 = (float4*) (streams + s_off);
            for (int col = tid; col < columns; col += PLE_DEC_THREADS)
            {
                float4 v4, q4;
                ple_read_half4<false>(v4, val_h4 + col);
                READ128(q4, s_f4 + col);
                q4.x = fmaf(sk, v4.x, q4.x);
                q4.y = fmaf(sk, v4.y, q4.y);
                q4.z = fmaf(sk, v4.z, q4.z);
                q4.w = fmaf(sk, v4.w, q4.w);
                WRITE128(s_f4 + col, q4);
            }
        }
        if (t + 1 < S) __syncthreads();
    }
}

void ple_forward_streams_decode
(
    at::Tensor streams,                          // (1, S, H, D) fp32 contiguous, updated in place
    const at::Tensor& emb,                       // (1, S, ple_dim) half contiguous
    const at::Tensor& key_w,                     // (ple_dim, H * D) half
    const at::Tensor& value_w,                   // (ple_dim, D) half
    const at::Tensor& norm_key_w,                // (H * D) half/bf16 contiguous
    const at::Tensor& norm_query_w,              // (H * D) half/bf16 contiguous
    const c10::optional<at::Tensor>& norm_conv_w,// (H * D) half/bf16 contiguous, or none
    const c10::optional<at::Tensor>& conv_w,     // (H * D, 1, ksize) half contiguous, or none
    c10::optional<at::Tensor> conv_state,        // (H * D, state_stride) half, stride(1)==1, updated in place, or none
    at::Tensor key_buf,                          // (S, H * D) half contiguous scratch
    at::Tensor val_buf,                          // (S, D) half contiguous scratch
    double rms_eps,
    double norm_bias,
    double gate_scale,
    int64_t conv_dilation,
    double keep_scale
)
{
    py::gil_scoped_release release;
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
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
    half* conv_state_ptr = nullptr;
    const half* conv_w_ptr = nullptr;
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
            conv_state_ptr = (half*) conv_state->data_ptr();
        }
        conv_w_ptr = (const half*) conv_w->data_ptr();
        norm_conv_ptr = norm_conv_w->data_ptr();
    }

    at::Tensor emb2 = emb.view({S, emb.size(2)});
    at::mm_out(key_buf, emb2, key_w);
    at::mm_out(val_buf, emb2, value_w);

    auto launch = [&] (auto tag_w, auto tag_conv)
    {
        using wt = decltype(tag_w);
        constexpr bool hc_flag = decltype(tag_conv)::value;
        ple_decode_fused_kernel<wt, hc_flag><<<(unsigned int) H, PLE_DEC_THREADS, 0, stream>>>
        (
            (float*) streams.data_ptr(),
            (const half*) key_buf.data_ptr(),
            (const half*) val_buf.data_ptr(),
            (const wt*) norm_key_w.data_ptr(),
            (const wt*) norm_query_w.data_ptr(),
            (const wt*) norm_conv_ptr,
            conv_w_ptr,
            conv_state_ptr,
            (int) S,
            (int) H,
            (int) D,
            conv_k,
            (int) conv_dilation,
            state_stride,
            (float) rms_eps,
            (float) norm_bias,
            (float) gate_scale,
            (float) keep_scale
        );
    };

    if (w_dtype == at::kHalf)
    {
        if (has_conv) launch(half{}, std::true_type{});
        else          launch(half{}, std::false_type{});
    }
    else
    {
        if (has_conv) launch(ple_bfloat16{}, std::true_type{});
        else          launch(ple_bfloat16{}, std::false_type{});
    }
    cuda_check(cudaPeekAtLastError());
}
