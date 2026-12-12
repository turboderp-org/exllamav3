#pragma once

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

// One step of a recurrent correction head over a drafted block (Inkling2 family drafter; see
// modules/arch_specific/inkling2_mtp.py, Inkling2MarkovHead), per row:
//
//   gate, cand, out = terms + W_step [state, w1[prev]]
//   state           = sigmoid(gate) * state + (1 - sigmoid(gate)) * tanh(cand)
//   y               = hidden + W_out tanh(out) + b_out
//
// Two launches, the second of which also settles the state in place. The previous tokens are read on the
// device, so a walk over a block never waits for the host
void markov_head_step
(
    at::Tensor& state,                          // (rows, rank) fp32, updated in place
    const at::Tensor& prev_ids,                 // (rows) int64
    const at::Tensor& terms,                    // (rows, 3 * rank) fp32
    const at::Tensor& hidden,                   // (rows, dim) fp32
    const at::Tensor& w1,                       // (vocab, rank) fp16
    const at::Tensor& w_step,                   // (3 * rank, 2 * rank) fp32
    const at::Tensor& w_out,                    // (dim, rank) fp32
    const at::Tensor& b_out,                    // (dim) fp32
    at::Tensor& z,                              // scratch, (rows, 3 * rank) fp32
    at::Tensor& y                               // (rows, dim) fp16
);

// A whole walk over a block in one call, each step's token taken from a sparse output head on the same device
// (sparse_head_argmax; the sh_ arguments and the output transforms are its own). Step-major tensors; y is as
// wide as the sparse head's input, k >= dim, and the caller leaves its columns past dim zero
void markov_head_walk
(
    at::Tensor& state,                          // (rows, rank) fp32: zero for a new block, updated in place
    at::Tensor& ids,                            // (steps + 1, rows) int64: row 0 the tokens before the block, the rest written
    const at::Tensor& terms,                    // (steps, rows, 3 * rank) fp32
    const at::Tensor& hidden,                   // (steps, rows, dim) fp32
    const at::Tensor& w1,
    const at::Tensor& w_step,
    const at::Tensor& w_out,
    const at::Tensor& b_out,
    at::Tensor& z,                              // scratch, (rows, 3 * rank) fp32
    at::Tensor& y,                              // (steps, rows, k) fp16
    at::Tensor& conf,                           // (steps, rows) fp32: each step's winning logit
    const at::Tensor& sh_w,
    const c10::optional<at::Tensor>& sh_bias,
    int64_t sh_n_active,
    const at::Tensor& sh_cols,
    at::Tensor& sh_scratch,
    float pre_scale,
    float softcap,
    float post_scale,
    const c10::optional<at::Tensor>& sh_w_scale = c10::nullopt
);
