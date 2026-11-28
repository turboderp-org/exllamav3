#pragma once

#include <ATen/Tensor.h>
#include <vector>
#include <pybind11/pybind11.h>
namespace py = pybind11;

// Site of a block-attention-residual stack (modules/attn_residual.py, AttnResidual) for decode-sized steps:
// each of the site's two halves around the sublayer as one call.
//
// mix():   the sublayer's inputs from the stack. First pass: one kernel (mix of the source slots by the
//          site's queries, role norms). Later pass of a loop: the same mix without norms together with the
//          mix of the message slots, then the message gates with the role norms.
// apply(): the sublayer's output into the stack: the output convolution over the layer's conv tails, then the
//          add to the running state (or the push that starts a block).
//
// Neither is captured as a graph: a site is one to four launches, which replay no faster than they launch
// (as with the fused decode kernels of BC_BlockSparseMLP). Scratch comes from the caller, one flat fp32
// buffer of at least scratch_size(rows) elements.

struct BC_AttnResidual
{
    int dim;
    std::vector<int> src_slots;
    std::vector<int> prev_slots;
    c10::optional<at::Tensor> queries;          // (roles, dim) fp32; a site without mixes only applies
    c10::optional<at::Tensor> norm_w;           // (1 or roles, dim) fp32; without, the mix is written fp32
    c10::optional<at::Tensor> msg_queries;      // (gates, dim) fp32
    c10::optional<at::Tensor> gate_down;        // (gates, rank, 2 * dim) fp32
    c10::optional<at::Tensor> gate_forget;      // (gates, rank, dim) fp32
    c10::optional<at::Tensor> gate_gain;        // (gates, rank, dim) fp32
    float mix_eps;
    float norm_eps;
    float gate_eps;
    c10::optional<at::Tensor> conv_weight;      // (dim, K) fp32, see CausalConv
    int conv_offset;                            // the convolution's first channel in the layer's tail bank
    int push_slot;                              // -1: add to the running state

    BC_AttnResidual
    (
        int dim,
        std::vector<int> src_slots,
        std::vector<int> prev_slots,
        c10::optional<at::Tensor> queries,
        c10::optional<at::Tensor> norm_w,
        c10::optional<at::Tensor> msg_queries,
        c10::optional<at::Tensor> gate_down,
        c10::optional<at::Tensor> gate_forget,
        c10::optional<at::Tensor> gate_gain,
        float mix_eps,
        float norm_eps,
        float gate_eps,
        c10::optional<at::Tensor> conv_weight,
        int conv_offset,
        int push_slot
    );

    // Elements of scratch a step of `rows` rows can use (a later-pass mix, or the conv output of an apply)
    int64_t scratch_size(int64_t rows) const;

    // x (rows.., slots, dim) fp32 -> out (roles, rows, dim): fp16 with the role norms, else fp32
    void mix
    (
        const at::Tensor& x,
        at::Tensor& out,
        bool later,
        const c10::optional<at::Tensor>& scratch
    );

    // y (bsz, seq, dim) fp32 into x. conv_state, slots: the layer's conv tails and the batch's slots in them.
    // mode: 0 settled step, 1 speculative pass (recurrent history), 2 incremental speculative step
    void apply
    (
        const at::Tensor& y,
        at::Tensor& x,
        const c10::optional<at::Tensor>& conv_state,
        const c10::optional<at::Tensor>& slots,
        int mode,
        const c10::optional<at::Tensor>& scratch
    );
};
