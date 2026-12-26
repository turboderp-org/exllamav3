#pragma once

#include <ATen/Tensor.h>
#include <memory>
#include <vector>
#include <pybind11/pybind11.h>
namespace py = pybind11;

#include "linear.h"
#include "../graph.cuh"

// Rows the statics of the one-call decode paths are sized for, on every backend. Must match MAX_BSZN in
// modules/mlp.py. Which batches take those paths is DECODE_MAX_BSZ (util/backend.py)
#define MAX_BSZN 32

// Gate and up projections run as one fused MGEMM when the pointer tables are given, otherwise
// as two separate GEMV/GEMM calls -- for num_tokens > 1 these go directly through exl3_gemm_gr
// using this class's OWN scratch (down_xh) rather than gate/up/down's BC_LinearEXL3::run_gr,
// which hard-refuses graphing above bsz 1 and whose own xh scratch is a single globally-shared
// cache entry (reused by every quantized Linear layer of the same shape) -- growing that would
// affect the whole model's dense-layer path, not just this one

struct BC_GatedMLP
{
    at::Tensor guh;
    at::Tensor gu;
    at::Tensor a;
    at::Tensor down_xh;
    c10::optional<at::Tensor> gu_ptrs_trellis;
    c10::optional<at::Tensor> gu_ptrs_suh;
    c10::optional<at::Tensor> gu_ptrs_svh;
    float gu_K;
    bool gu_mcg;
    bool gu_mul1;
    bool act_silu;
    bool act_gelu;
    bool act_relu2;
    bool act_softcap;
    std::shared_ptr<BC_LinearEXL3> gate;
    std::shared_ptr<BC_LinearEXL3> up;
    std::shared_ptr<BC_LinearEXL3> down;
    float act_limit;
    float act_limit2;

    // graph_bszN[num_tokens - 1] covers num_tokens 1..MAX_BSZN (LoRA off / none attached);
    // graph_bszN_lora holds the adapted graphs lazily so toggling use_lora never invalidates either
    Graph graph_bszN[MAX_BSZN];
    std::unique_ptr<Graph> graph_bszN_lora[MAX_BSZN];

    bool any_lora() const
    {
        return (gate && gate->has_lora()) || (up && up->has_lora()) || (down && down->has_lora());
    }

    // guh/gu hold TWO slots (gate, up) side by side; the fused mgemm kernel addresses slot j at
    // raw offset j*size_m*size_k from the base pointer, which only lines up with a slice of the
    // (2, MAX_BSZN, width) static buffer when num_tokens == MAX_BSZN (slicing dim 1 leaves dim
    // 0's stride at MAX_BSZN*width, not num_tokens*width, corrupting the slot-1 address for any
    // other num_tokens). Reshaping the static's leading 2*num_tokens*width elements instead gives
    // the exact (2, num_tokens, width) layout without a per-layer allocation (the statics are
    // shared by every layer on the device, these buffers are only live within one replay)
    static at::Tensor slot_pair_view(const at::Tensor& t, int num_tokens)
    {
        int64_t width = t.size(2);
        return t.view({-1}).narrow(0, 0, 2 * num_tokens * width).view({2, num_tokens, width});
    }

    BC_GatedMLP
    (
        at::Tensor _guh,
        at::Tensor _gu,
        at::Tensor _a,
        at::Tensor _down_xh,
        c10::optional<at::Tensor> _gu_ptrs_trellis,
        c10::optional<at::Tensor> _gu_ptrs_suh,
        c10::optional<at::Tensor> _gu_ptrs_svh,
        float _gu_K,
        bool _gu_mcg,
        bool _gu_mul1,
        bool _act_silu,
        bool _act_gelu,
        bool _act_relu2,
        std::shared_ptr<BC_LinearEXL3> _gate,
        std::shared_ptr<BC_LinearEXL3> _up,
        std::shared_ptr<BC_LinearEXL3> _down,
        float _act_limit,
        bool _act_softcap = false,
        float _act_limit2 = 0.0f
    ) :
        guh                 (std::move(_guh)),
        gu                  (std::move(_gu)),
        a                   (std::move(_a)),
        down_xh             (std::move(_down_xh)),
        gu_ptrs_trellis     (std::move(_gu_ptrs_trellis)),
        gu_ptrs_suh         (std::move(_gu_ptrs_suh)),
        gu_ptrs_svh         (std::move(_gu_ptrs_svh)),
        gu_K                (_gu_K),
        gu_mcg              (_gu_mcg),
        gu_mul1             (_gu_mul1),
        act_silu            (_act_silu),
        act_gelu            (_act_gelu),
        act_relu2           (_act_relu2),
        act_softcap         (_act_softcap),
        gate                (_gate),
        up                  (_up),
        down                (_down),
        act_limit           (_act_limit),
        act_limit2          (_act_limit2)
    {
        TORCH_CHECK(gu_ptrs_trellis.has_value() || (gate && up), "BC_GatedMLP: need fused mgemm tensors or gate/up handles");
        TORCH_CHECK(guh.is_contiguous() && gu.is_contiguous() && guh.size(1) == MAX_BSZN && gu.size(1) == MAX_BSZN,
                    "BC_GatedMLP: guh/gu must be contiguous (2, MAX_BSZN, width) statics");
    }

    void run_bszN_gr
    (
        const at::Tensor& x,
        at::Tensor& d,
        int num_tokens,
        bool active_lora,
        Graph* graph
    );

    void run_bszN
    (
        const at::Tensor& x,
        at::Tensor& d,
        bool use_lora = true
    );
};


// Non-gated MLP (up -> act -> down), e.g. NemotronH's relu2 layers. The activation reuses the
// act*y kernels with a ones vector (exact: the multiply is by 1.0f in fp32), applied in place on
// the up output. Padded projection dims stage through zero-padded statics like BC_Attention

struct BC_MLP
{
    c10::optional<at::Tensor> xp;   // (1, K_padded) half, zero-padded input staging
    at::Tensor u;                   // (1, 1, interm) half, up output / activation (in place)
    at::Tensor ones;                // (1, 1, interm) half
    c10::optional<at::Tensor> yp;   // (1, N_padded) out dtype, padded down output
    bool act_silu;
    bool act_gelu;
    bool act_relu2;
    bool act_clamped_relu2;
    std::shared_ptr<BC_LinearEXL3> up;
    std::shared_ptr<BC_LinearEXL3> down;
    float act_limit;
    int hidden_size;                // exact width of x
    int out_size;                   // exact width of d

    Graph graph_bsz1;
    std::unique_ptr<Graph> graph_bsz1_lora;

    bool any_lora() const
    {
        return (up && up->has_lora()) || (down && down->has_lora());
    }

    BC_MLP
    (
        c10::optional<at::Tensor> _xp,
        at::Tensor _u,
        at::Tensor _ones,
        c10::optional<at::Tensor> _yp,
        bool _act_silu,
        bool _act_gelu,
        bool _act_relu2,
        std::shared_ptr<BC_LinearEXL3> _up,
        std::shared_ptr<BC_LinearEXL3> _down,
        float _act_limit,
        int _hidden_size,
        int _out_size,
        bool _act_clamped_relu2 = false
    ) :
        xp          (std::move(_xp)),
        u           (std::move(_u)),
        ones        (std::move(_ones)),
        yp          (std::move(_yp)),
        act_silu    (_act_silu),
        act_gelu    (_act_gelu),
        act_relu2   (_act_relu2),
        act_clamped_relu2 (_act_clamped_relu2),
        up          (_up),
        down        (_down),
        act_limit   (_act_limit),
        hidden_size (_hidden_size),
        out_size    (_out_size)
    {}

    void run_bsz1_gr
    (
        const at::Tensor& x,
        at::Tensor& d,
        bool active_lora,
        Graph* graph
    );

    void run_bsz1
    (
        const at::Tensor& x,
        at::Tensor& d,
        bool use_lora = true
    );
};