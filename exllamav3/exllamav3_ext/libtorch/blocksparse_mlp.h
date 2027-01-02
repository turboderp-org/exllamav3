#pragma once

#include <ATen/Tensor.h>
#include <vector>
#include <pybind11/pybind11.h>
namespace py = pybind11;

#include "mlp.h"
#include "linear.h"
#include "../graph.cuh"
#include "../quant/exl3_moe_coop.cuh"

#define MAX_EXPERTS 512
#define TEMP_ROWS_GRAPH 32  // must match TEMP_ROWS_GRAPH in BlockSparseMLP.py
// MAX_BSZN comes from mlp.h (included above); must match MAX_BSZN in BlockSparseMLP.py

std::tuple<at::Tensor, at::Tensor> blocksparse_mlp_routing(
    int bsz,
    const py::object& cfg,
    const at::Tensor& y,
    const py::dict& params
);

struct BC_BlockSparseMLP
{
    at::Tensor yh2;
    at::Tensor yh;
    at::Tensor interm_gu;
    at::Tensor interm_g;
    at::Tensor interm_u;
    at::Tensor interm_a;
    at::Tensor interm_a2;
    at::Tensor out_d;
    at::Tensor out_d2;
    c10::optional<at::Tensor> out_d_sh;
    at::Tensor coop_ctr;    // int32 completion counters of the fused decode kernels (zeroed at creation)
    at::Tensor had_u;       // (MAX_BSZN * top_k, Hi) rotated up input of the fused decode kernels (yh holds the gate's)
    at::Tensor dq_temp_up;
    at::Tensor dq_temp_down;
    int min_expert;
    int max_expert;
    at::Tensor gate_ptrs_trellis;   at::Tensor gate_ptrs_trellis_cpu;
    at::Tensor gate_ptrs_suh;       at::Tensor gate_ptrs_suh_cpu;
    at::Tensor gate_ptrs_svh;       at::Tensor gate_ptrs_svh_cpu;
    float gate_K;
    bool gate_mcg;
    bool gate_mul1;
    at::Tensor up_ptrs_trellis;     at::Tensor up_ptrs_trellis_cpu;
    at::Tensor up_ptrs_suh;         at::Tensor up_ptrs_suh_cpu;
    at::Tensor up_ptrs_svh;         at::Tensor up_ptrs_svh_cpu;
    float up_K;
    bool up_mcg;
    bool up_mul1;
    at::Tensor down_ptrs_trellis;   at::Tensor down_ptrs_trellis_cpu;
    at::Tensor down_ptrs_suh;       at::Tensor down_ptrs_suh_cpu;
    at::Tensor down_ptrs_svh;       at::Tensor down_ptrs_svh_cpu;
    float down_K;
    bool down_mcg;
    bool down_mul1;
    bool act_silu;
    bool act_gelu;
    bool act_silu_oai;
    bool act_relu2;     // non-gated relu2 (NemotronH): no gate projections, act on up alone
    bool act_softcap;   // Inkling2 softcapped swiglu: act_limit caps the gate factor, act_limit2 the up lane
    bool act_clamped_relu2; // NemoChonk non-gated clamped relu2: relu(act_limit * tanh(u / act_limit))^2
    float act_limit2;
    bool gated;         // derived: false when the gates vector is empty
    std::shared_ptr<BC_GatedMLP> shared_experts;
    std::shared_ptr<BC_LinearFP16> shared_gate;
    float act_limit;
    std::vector<std::shared_ptr<BC_LinearEXL3>> gates;
    std::vector<std::shared_ptr<BC_LinearEXL3>> ups;
    std::vector<std::shared_ptr<BC_LinearEXL3>> downs;
    at::Tensor gu_trellis_ptr;
    at::Tensor gu_suh_ptr;
    at::Tensor gu_svh_ptr;

    // Per-expert bias pointer tables (int64 device tensors) for models with biased experts
    // (gpt-oss); the down bias applies before the routing weight
    c10::optional<at::Tensor> gate_bias_ptrs;
    c10::optional<at::Tensor> up_bias_ptrs;
    c10::optional<at::Tensor> down_bias_ptrs;

    // Output of the fused decode path (run_bszN): the trimmed, reduced row per token
    at::Tensor out_bszn;    // (MAX_BSZN, H) fp32

    // Validated static parameter block of the fused decode kernels (built in the constructor)
    MoeCoopParams coop_p;
    float coop_K_gu, coop_K_d; int coop_cb;

    // Shared expert as its own one-expert fused launch (at its own bit width) instead of the
    // three latency-bound GEMV launches of the BC_GatedMLP graph; the routed launch merges its
    // output (through the sigmoid gate when there is one) exactly as before. Built when enabled
    // and the shared MLP is EXL3 with 128-aligned widths
    bool sh_coop = false;
    MoeCoopParams sh_coop_p;
    float sh_K_gu = 0, sh_K_d = 0; int sh_cb = 0;
    std::vector<at::Tensor> sh_tables;      // int64 pointer tables (one expert) and scratch, kept alive
    at::Tensor sh_sel, sh_rw;               // (MAX_BSZN, 1): expert 0, weight 1

    // A runtime LoRA on any shared expert projection: the fused launch reads the pointer tables
    // and has no LoRA stage, so run_bszN takes the BC_GatedMLP graph (which has one) instead.
    // The shared gate is not covered: the routed launch projects it from the raw weight, so a
    // LoRA there keeps the whole layer off this path (python guard)
    bool shared_experts_lora() const
    {
        auto& se = shared_experts;
        return se && ((se->gate && se->gate->has_lora()) || (se->up && se->up->has_lora()) ||
                      (se->down && se->down->has_lora()));
    }

#if defined(USE_ROCM)
    // RDNA fused decode (rocm/quant/exl3_gemv_multirow_rdna.cu, exl3_rocm_moe_decode): taken by run_bszN
    // across all activations, gated/non-gated experts, expert biases, and TP/EP expert-range masking
    bool rdna_moe = false;
    bool rdna_fx = false;
    at::Tensor rdna_gu_trellis, rdna_gu_suh, rdna_gu_svh;     // (2E) gate+up tables if gated, else (E) up tables
    int rdna_K_gu = 0, rdna_K_d = 0, rdna_cb = 0, rdna_act = 0;
    // EXL3_ROCM_MOE_SH_FOLD: this rank's shared-expert slice folded into the routed decode launches
    at::Tensor sh_rdna_gu_t, sh_rdna_gu_s, sh_rdna_gu_v;    // (2): gate, up
    at::Tensor sh_rdna_d_t, sh_rdna_d_s, sh_rdna_d_v;       // (1)
    int sh_rdna_K_gu = 0, sh_rdna_K_d = 0, sh_rdna_cb = 0;
    float sh_rdna_act_limit = 0.0f;
    bool sh_fold = false;
    int sh_fold_I = 0;
    at::Tensor sh_fold_gu;                                  // (2 * MAX_BSZN, I_sh) half
    bool rdna_sh_owned(int bsz, int top_k) const;
    bool run_bszN_rdna(
        const at::Tensor& y,
        const at::Tensor& selected_experts,
        const at::Tensor& routing_weights,
        const c10::optional<at::Tensor>& sh_o,
        cudaEvent_t sh_ready_ev
    );
#endif

    int max_experts_per_token;
    int max_tokens_per_expert;
    std::vector<at::Tensor> interm_g_single;
    std::vector<at::Tensor> interm_u_single;
    std::vector<at::Tensor> interm_a_single;
    std::vector<at::Tensor> out_d_single;

    bool use_mgemm;

    Graph graph_single[TEMP_ROWS_GRAPH];

    BC_BlockSparseMLP
    (
        at::Tensor _yh2,
        at::Tensor _yh,
        at::Tensor _interm_gu,
        at::Tensor _interm_g,
        at::Tensor _interm_u,
        at::Tensor _interm_a,
        at::Tensor _interm_a2,
        at::Tensor _out_d,
        at::Tensor _out_d2,
        c10::optional<at::Tensor> _out_d_sh,
        at::Tensor _coop_ctr,
        at::Tensor _had_u,
        at::Tensor _dq_temp_up,
        at::Tensor _dq_temp_down,
        int _min_expert,
        int _max_expert,
        at::Tensor _gate_ptrs_trellis,
        at::Tensor _gate_ptrs_suh,
        at::Tensor _gate_ptrs_svh,
        float _gate_K,
        bool _gate_mcg,
        bool _gate_mul1,
        at::Tensor _up_ptrs_trellis,
        at::Tensor _up_ptrs_suh,
        at::Tensor _up_ptrs_svh,
        float _up_K,
        bool _up_mcg,
        bool _up_mul1,
        at::Tensor _down_ptrs_trellis,
        at::Tensor _down_ptrs_suh,
        at::Tensor _down_ptrs_svh,
        float _down_K,
        bool _down_mcg,
        bool _down_mul1,
        bool _act_silu,
        bool _act_gelu,
        bool _act_silu_oai,
        std::shared_ptr<BC_GatedMLP> _shared_experts,
        std::shared_ptr<BC_LinearFP16> _shared_gate,
        float _act_limit,
        std::vector<std::shared_ptr<BC_LinearEXL3>> _gates,
        std::vector<std::shared_ptr<BC_LinearEXL3>> _ups,
        std::vector<std::shared_ptr<BC_LinearEXL3>> _downs,
        at::Tensor _gu_trellis_ptr,
        at::Tensor _gu_suh_ptr,
        at::Tensor _gu_svh_ptr,
        at::Tensor _out_bszn,
        c10::optional<at::Tensor> _gate_bias_ptrs,
        c10::optional<at::Tensor> _up_bias_ptrs,
        c10::optional<at::Tensor> _down_bias_ptrs,
        bool _act_relu2 = false,
        bool _sh_coop = false,
        bool _act_softcap = false,
        float _act_limit2 = 0.0f,
        bool _act_clamped_relu2 = false
    );

    cudaEvent_t launch_shared_expert
    (
        const at::Tensor& y,
        int num_tokens,
        c10::optional<at::Tensor>& sh_o,
        bool allow_aux_stream,
        bool use_lora = true
    );

    void run_bszN_impl
    (
        const at::Tensor& y,
        at::Tensor& selected_experts,
        at::Tensor& routing_weights,
        const c10::optional<at::Tensor>& sh_o,
        cudaEvent_t sh_ready_ev
    );

    void run_bszN
    (
        const at::Tensor& y,
        at::Tensor& selected_experts,
        at::Tensor& routing_weights,
        bool allow_aux_stream = true,
        bool use_lora = true
    );

    // Router of the fused decode path (set_router): with it, run_bszN_routed is the whole layer for a
    // decode-sized step, the routing kernels (router_mode 0 = routing_ds3_nogroup, 1 = routing_std,
    // into the caller's buffers) followed by the expert launches of run_bszN
    bool has_router = false;
    int router_mode = 0;    // 0: dots (routing_ds3_nogroup), 1: std / std_bias (routing_std)
    at::Tensor router_gate;
    c10::optional<at::Tensor> router_bias;
    c10::optional<at::Tensor> router_per_expert_scale;
    c10::optional<at::Tensor> router_gate_t;
    c10::optional<at::Tensor> router_gate_i8;
    c10::optional<at::Tensor> router_gate_sb;
    float router_scale = 1.0f;
    int router_act = 0;

    void set_router
    (
        at::Tensor gate,
        c10::optional<at::Tensor> bias,
        float scaling_factor,
        c10::optional<at::Tensor> gate_t,
        int act_fn,
        c10::optional<at::Tensor> gate_i8,
        c10::optional<at::Tensor> gate_sb,
        int mode = 0,
        c10::optional<at::Tensor> per_expert_scale = c10::nullopt
    );

    void run_bszN_routed
    (
        const at::Tensor& y,
        at::Tensor scores,
        at::Tensor& selected_experts,
        at::Tensor& routing_weights,
        bool use_lora = true
    );

    void run_single_expert_gr
    (
        const at::Tensor& y,
        const int expert_idx,
        Graph* graph
    );

    void run_single_expert
    (
        const at::Tensor& y,
        const int expert_idx
    );

    void run_single_expert_dq
    (
        const at::Tensor& y,
        const int expert_idx,
        at::Tensor& yh,
        at::Tensor& interm,
        at::Tensor& interm_a,
        at::Tensor& out
    );
};

void moe_capture_experts
(
    const at::Tensor& x,
    const std::vector<std::shared_ptr<BC_LinearFP16>>& ups,
    const std::vector<std::shared_ptr<BC_LinearFP16>>& gates,
    int act_id,
    float act_limit,
    float act_limit2,
    bool interm_fp32,
    const std::vector<c10::optional<at::Tensor>>& down_H,
    const std::vector<c10::optional<at::Tensor>>& down_inf_nan,
    at::Tensor down_bad_rows,
    const c10::optional<at::Tensor>& tok_all,
    const std::vector<int64_t>& r_counts,
    const c10::optional<at::Tensor>& g_routed,
    const c10::optional<at::Tensor>& u_routed,
    const std::vector<std::shared_ptr<BC_LinearFP16>>& downs = {},
    const c10::optional<at::Tensor>& routed_out = c10::nullopt,
    const c10::optional<at::Tensor>& routed_w_all = c10::nullopt,
    const std::vector<at::Tensor>& up_packed = {},
    const std::vector<c10::optional<at::Tensor>>& up_scales = {},
    const std::vector<c10::optional<at::Tensor>>& up_biases = {},
    const std::vector<at::Tensor>& gate_packed = {},
    const std::vector<c10::optional<at::Tensor>>& gate_scales = {},
    const std::vector<c10::optional<at::Tensor>>& gate_biases = {},
    const std::vector<at::Tensor>& down_packed = {},
    const std::vector<c10::optional<at::Tensor>>& down_scales = {},
    const std::vector<c10::optional<at::Tensor>>& down_biases = {},
    const std::vector<int64_t>& up_meta = {},
    double up_gs = 1.0,
    const std::vector<int64_t>& down_meta = {},
    double down_gs = 1.0,
    int64_t interm_dim = 0
);