#pragma once

#include <ATen/Tensor.h>
#include <vector>
#include "graph.cuh"

// Block attention residuals and the attention pieces around them (Inkling2 family); see
// modules/attn_residual.py and modules/rel_bias.py

// Mix of the residual stack's states by learned queries: per row, softmax over the RMS-normed source slots,
// one output per query. With norm_w the outputs are RMS-normed and weighted and written as fp16, else fp32.
// The output is query-major, (queries, rows, dim), so that each query's rows are contiguous
void attn_res_mix
(
    const at::Tensor& x,                        // (rows.., slots, dim) fp32
    const std::vector<int>& src_slots,          // slots that take part, at most 8
    const at::Tensor& queries,                  // (queries, dim) fp32, at most 4
    const c10::optional<at::Tensor>& norm_w,    // (1 or queries, dim) fp32
    at::Tensor& out,                            // (queries, rows, dim) fp16 with norm_w, else fp32
    float mix_eps,
    float norm_eps
);

// Two such mixes of the same stack in one launch, fp32: a later loop pass mixes the states and the messages.
// With rms0 / rms1 it also leaves each output row's rms factor, rsqrt(mean square + rms_eps), which the message
// gates take in place of computing it
void attn_res_mix2
(
    const at::Tensor& x,                        // (rows.., slots, dim) fp32
    const std::vector<int>& src_slots0,
    const at::Tensor& queries0,                 // (queries, dim) fp32, at most 4
    at::Tensor& out0,                           // (queries, rows, dim) fp32
    const std::vector<int>& src_slots1,
    const at::Tensor& queries1,
    at::Tensor& out1,
    float mix_eps,
    const c10::optional<at::Tensor>& rms0 = c10::nullopt,   // (queries, rows) fp32
    const c10::optional<at::Tensor>& rms1 = c10::nullopt,
    float rms_eps = 0.0f
);

// Message gates: out[g] = (1 - tanh(F_g d)) * a + tanh(G_g d) * m_g with d = D_g cat(rms(a), rms(m_g)), for
// every gate of a site, then the same optional norm as attn_res_mix. Decode-sized steps run the low-rank
// products per row in the kernels; with more rows they run as matrix products and one kernel per gate blends
// and norms (the scratch arguments are then unused). forget and gain are passed transposed, (rank, dim). The
// caller may supply the scratch: dvec (gates, rows, rank) fp32 and, with norm_w, blend (gates, rows, dim)
// fp32; and the rms factors of a and m as attn_res_mix2 leaves them, (n, rows) fp32 with gate_eps
void attn_res_gate
(
    const at::Tensor& a,                        // (1 or gates, rows, dim) fp32
    const at::Tensor& m,                        // (gates, rows, dim) fp32
    const at::Tensor& down,                     // (gates, rank, 2 * dim) fp32
    const at::Tensor& forget,                   // (gates, rank, dim) fp32
    const at::Tensor& gain,                     // (gates, rank, dim) fp32
    const c10::optional<at::Tensor>& norm_w,    // (1 or gates, dim) fp32
    at::Tensor& out,                            // (gates, rows, dim) fp16 with norm_w, else fp32
    float gate_eps,
    float norm_eps,
    const c10::optional<at::Tensor>& dvec = c10::nullopt,
    const c10::optional<at::Tensor>& blend = c10::nullopt,
    const c10::optional<at::Tensor>& rms_a = c10::nullopt,
    const c10::optional<at::Tensor>& rms_m = c10::nullopt
);

// Sublayer output into the residual stack: stack[row, 0] += y, or with push_slot >= 0 the running state
// moves to that slot first and starts over from y
void attn_res_apply
(
    const at::Tensor& y,                        // (rows.., dim) fp32
    at::Tensor& stack,                          // (rows.., slots, dim) fp32
    int push_slot
);

// out = x w^T (+ bias): a few output features per row from fp32 weights, as the narrow unquantized projections
// around an attention block need them (per-query sink logits, per-token convolution taps)
void row_proj_gr
(
    const at::Tensor& x,                        // (rows.., dim) fp16 or fp32
    const at::Tensor& w,                        // (n, dim) fp32
    const c10::optional<at::Tensor>& bias,      // (n) fp32
    at::Tensor& out,                            // (rows.., n) fp32
    Graph* graph
);

// Per-head L2 clip: each (row, head) vector, after an optional learned scale, is scaled down to `threshold`
// when longer. With positions, the row's log position scale 1 + log_alpha * log(max((p + 1) / log_floor, 1))
// follows. With bank, the clipped vectors (dim wide) are projected through it to `extent` outputs each: the
// relative position bias table
void head_clip
(
    const at::Tensor& x,                        // (rows.., heads, dim) fp16 or fp32
    const c10::optional<at::Tensor>& scale,     // (heads, dim) fp32
    const c10::optional<at::Tensor>& positions, // (rows) int64
    const c10::optional<at::Tensor>& bank,      // (dim, extent) fp32
    at::Tensor& out,                            // fp16, x's shape, or (rows.., heads, extent) with bank
    float threshold,
    float log_alpha,
    float log_floor
);

void head_clip_gr
(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& bank,
    at::Tensor& out,
    float threshold,
    float log_alpha,
    float log_floor,
    Graph* graph
);

void row_proj(const at::Tensor& x, const at::Tensor& w, const c10::optional<at::Tensor>& bias, at::Tensor& out);
