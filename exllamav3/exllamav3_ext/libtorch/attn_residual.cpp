#include <Python.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "attn_residual.h"
#include "../util.h"
#include "../attn_res.cuh"
#include "../gdn.cuh"

BC_AttnResidual::BC_AttnResidual
(
    int _dim,
    std::vector<int> _src_slots,
    std::vector<int> _prev_slots,
    c10::optional<at::Tensor> _queries,
    c10::optional<at::Tensor> _norm_w,
    c10::optional<at::Tensor> _msg_queries,
    c10::optional<at::Tensor> _gate_down,
    c10::optional<at::Tensor> _gate_forget,
    c10::optional<at::Tensor> _gate_gain,
    float _mix_eps,
    float _norm_eps,
    float _gate_eps,
    c10::optional<at::Tensor> _conv_weight,
    int _conv_offset,
    int _push_slot
) :
    dim             (_dim),
    src_slots       (std::move(_src_slots)),
    prev_slots      (std::move(_prev_slots)),
    queries         (std::move(_queries)),
    norm_w          (std::move(_norm_w)),
    msg_queries     (std::move(_msg_queries)),
    gate_down       (std::move(_gate_down)),
    gate_forget     (std::move(_gate_forget)),
    gate_gain       (std::move(_gate_gain)),
    mix_eps         (_mix_eps),
    norm_eps        (_norm_eps),
    gate_eps        (_gate_eps),
    conv_weight     (std::move(_conv_weight)),
    conv_offset     (_conv_offset),
    push_slot       (_push_slot)
{
    TORCH_CHECK(!queries || (queries.value().dim() == 2 && queries.value().size(1) == dim), "BC_AttnResidual: queries must be (roles, dim)");
    TORCH_CHECK(!msg_queries || (queries && gate_down && gate_forget && gate_gain && !prev_slots.empty()),
                "BC_AttnResidual: message queries need the site's queries, the gate weights and the message slots");
}

int64_t BC_AttnResidual::scratch_size(int64_t rows) const
{
    int64_t n = conv_weight ? rows * dim : 0;
    if (msg_queries)
    {
        const int64_t gates = msg_queries.value().size(0);
        const int64_t rank = gate_down.value().size(1);
        const int64_t n_a = queries.value().size(0);
        const int64_t mix = (n_a + gates * (norm_w ? 2 : 1)) * rows * dim + gates * rows * rank + (n_a + gates) * rows;
        n = std::max(n, mix);
    }
    return n;
}

void BC_AttnResidual::mix
(
    const at::Tensor& x,
    at::Tensor& out,
    bool later,
    const c10::optional<at::Tensor>& scratch
)
{
    py::gil_scoped_release release;
    TORCH_CHECK(queries, "BC_AttnResidual: site without queries");
    if (!later)
    {
        attn_res_mix(x, src_slots, queries.value(), norm_w, out, mix_eps, norm_eps);
        return;
    }

    // Later pass: both mixes in fp32, then the gates; a, m, their rms factors, blend and the low-rank vectors live
    // in the scratch
    TORCH_CHECK(msg_queries, "BC_AttnResidual: later pass on a site without gates");
    TORCH_CHECK(x.dim() >= 2, "BC_AttnResidual: x must be (rows.., slots, dim)");
    const int64_t rows = x.numel() / (x.size(-2) * dim);
    const int64_t n_a = queries.value().size(0);
    const int64_t gates = msg_queries.value().size(0);
    const int64_t rank = gate_down.value().size(1);
    TORCH_CHECK(scratch && scratch.value().dtype() == at::kFloat && scratch.value().dim() == 1 && scratch.value().is_contiguous() &&
                scratch.value().numel() >= scratch_size(rows), "BC_AttnResidual: scratch must be flat fp32 of scratch_size(rows)");
    const at::Tensor& sc = scratch.value();
    int64_t pos = 0;
    auto take = [&](int64_t n, int64_t last) { at::Tensor t = sc.narrow(0, pos, n * rows * last).view({n, rows, last}); pos += n * rows * last; return t; };
    at::Tensor a = take(n_a, dim);
    at::Tensor m = take(gates, dim);
    at::Tensor dvec = take(gates, rank);
    c10::optional<at::Tensor> blend;
    if (norm_w) blend = take(gates, dim);
    at::Tensor rms_a = take(n_a, 1);
    at::Tensor rms_m = take(gates, 1);

    attn_res_mix2(x, src_slots, queries.value(), a, prev_slots, msg_queries.value(), m, mix_eps, rms_a, rms_m, gate_eps);
    attn_res_gate(a, m, gate_down.value(), gate_forget.value(), gate_gain.value(), norm_w, out, gate_eps, norm_eps, dvec, blend,
                  rms_a, rms_m);
}

void BC_AttnResidual::apply
(
    const at::Tensor& y,
    at::Tensor& x,
    const c10::optional<at::Tensor>& conv_state,
    const c10::optional<at::Tensor>& slots,
    int mode,
    const c10::optional<at::Tensor>& scratch
)
{
    py::gil_scoped_release release;
    TORCH_CHECK(y.dim() == 3 && y.size(2) == dim, "BC_AttnResidual: y must be (bsz, seq, dim)");
    TORCH_CHECK(0 <= mode && mode <= 2, "BC_AttnResidual: bad conv mode");
    if (!conv_weight)
    {
        attn_res_apply(y, x, push_slot);
        return;
    }
    const int64_t rows = y.size(0) * y.size(1);
    TORCH_CHECK(conv_state && slots, "BC_AttnResidual: a site with a convolution needs the conv state and slots");
    TORCH_CHECK(scratch && scratch.value().dtype() == at::kFloat && scratch.value().dim() == 1 && scratch.value().is_contiguous() &&
                scratch.value().numel() >= rows * dim, "BC_AttnResidual: scratch must be flat fp32 of scratch_size(rows)");
    at::Tensor state = conv_state.value();
    at::Tensor t = scratch.value().narrow(0, 0, rows * dim).view({y.size(0), y.size(1), (int64_t) dim});
    cuda_causal_conv1d_update(y, state, slots, conv_weight.value(), c10::nullopt, t, false, mode >= 1, mode == 2,
                              c10::nullopt, true, conv_offset);
    attn_res_apply(t, x, push_slot);
}
