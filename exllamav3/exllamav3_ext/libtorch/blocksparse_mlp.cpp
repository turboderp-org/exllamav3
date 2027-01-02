#include <Python.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include "blocksparse_mlp.h"
#include "../gpu_guard.h"
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include "../util.h"
#include "../cuda_drv.h"
#include "../hgemm.cuh"
#include "../quant/exl3_gemm.cuh"
#include "../quant/hadamard.cuh"
#include "../quant/reconstruct.cuh"
#include "../quant/exl3_devctx.cuh"
#include "../quant/util.cuh"
#include "../activation.cuh"
#include "../add.cuh"
#include "../routing.cuh"
#include "../dequant_blocks.cuh"
#if defined(USE_ROCM)
    #include "../rocm/quant/exl3_gemv_multirow_rdna.cuh"
#endif

std::tuple<at::Tensor, at::Tensor> blocksparse_mlp_routing(
    int bsz,
    const py::object& cfg,
    const at::Tensor& y,
    const py::dict& params
)
{
    bool activate_all = false;
    if (params.contains("activate_all_experts"))
        activate_all = params["activate_all_experts"].cast<bool>();

    at::Tensor gate_tensor = cfg.attr("gate_tensor").cast<at::Tensor>();
    int64_t num_experts = cfg.attr("num_experts").cast<int64_t>();
    int64_t num_exp_per_tok = cfg.attr("num_experts_per_tok").cast<int64_t>();

    if (!activate_all && bsz == 1)
    {
        at::Tensor router_logits_bsz1 = cfg.attr("router_logits_bsz1").cast<at::Tensor>();
        at::Tensor routing_weights_bsz1 = cfg.attr("routing_weights_bsz1").cast<at::Tensor>();
        at::Tensor selected_experts_bsz1 = cfg.attr("selected_experts_bsz1").cast<at::Tensor>();

        at::matmul_out(router_logits_bsz1, y, gate_tensor);
        at::topk_out
        (
            routing_weights_bsz1,
            selected_experts_bsz1,
            router_logits_bsz1,
            num_exp_per_tok,
            -1,
            true,
            false
        );

        at::softmax_out(routing_weights_bsz1, routing_weights_bsz1, -1);
        return {selected_experts_bsz1, routing_weights_bsz1};
    }
    else
    {
        int64_t k = activate_all ? num_experts : num_exp_per_tok;

        at::Tensor router_logits = at::matmul(y, gate_tensor);

        auto topk_result = at::topk(router_logits, k, -1);
        at::Tensor routing_weights = std::get<0>(topk_result);
        at::Tensor selected_experts = std::get<1>(topk_result);

        routing_weights = at::softmax(routing_weights, -1);

        return {selected_experts, routing_weights};
    }
}

// EXL3_MOE_SHARED_STREAM: unset (auto) runs the shared expert on a dedicated non-blocking aux
// stream whenever the caller allows it (pure-GPU MoE on CUDA and ROCm, overlapping routing +
// routed MoE before joining on main_stream right before routed Kernel B / shared-expert merge;
// disabled by default for ROCm CPU-split decode where cross-stream events stall behind
// hipStreamWaitValue64, issue #706). Set EXL3_MOE_SHARED_STREAM=0 to force single-stream or =1
// to force aux-stream everywhere.
static int moe_shared_stream_mode()
{
    static int mode = -2;
    if (mode == -2)
    {
        const char* e = std::getenv("EXL3_MOE_SHARED_STREAM");
        if (!e || !*e) mode = -1;
        else mode = (*e == '0') ? 0 : 1;
    }
    return mode;
}

static bool moe_shared_stream_use(bool allow_aux_stream)
{
    const int mode = moe_shared_stream_mode();
    return mode == 1 || (mode == -1 && allow_aux_stream);
}

struct MoeSharedStreamCtx
{
    std::atomic<bool> ready{false};
    std::mutex mu;
    cudaStream_t raw = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;
};

static MoeSharedStreamCtx& moe_shared_stream_ctx(int device)
{
    static MoeSharedStreamCtx ctxs[MAX_DEVICES];
    TORCH_CHECK(device >= 0 && device < MAX_DEVICES, "moe_shared_stream_ctx: device out of range");
    MoeSharedStreamCtx& c = ctxs[device];
    if (!c.ready.load(std::memory_order_acquire))
    {
        std::lock_guard<std::mutex> lock(c.mu);
        if (!c.ready.load(std::memory_order_relaxed))
        {
            Exl3DeviceGuard g(device);
            exl3_gpu_stream_create_nonblocking(&c.raw);
            exl3_gpu_event_create(&c.ev_fork, true);
            exl3_gpu_event_create(&c.ev_join, true);
            c.ready.store(true, std::memory_order_release);
        }
    }
    return c;
}

cudaEvent_t BC_BlockSparseMLP::launch_shared_expert
(
    const at::Tensor& y,
    int num_tokens,
    c10::optional<at::Tensor>& sh_o,
    bool allow_aux_stream,
    bool use_lora
)
{
    const bool se_lora = use_lora && shared_experts_lora();
#if defined(USE_ROCM)
    // On RDNA, BC_GatedMLP::run_bszN runs the fast fdot2 GEMV graph; keep sh_coop only when
    // rdna_moe is unavailable or there is no shared_experts BC_GatedMLP.
    const bool run_sh_coop = sh_coop && !rdna_moe && !se_lora && (num_tokens == 1 || !shared_experts);
#else
    const bool run_sh_coop = sh_coop && !se_lora && (num_tokens == 1 || !shared_experts);
#endif
    // A runtime LoRA on the shared experts takes the BC_GatedMLP graph below: the one-expert
    // fused launch reads the pointer tables and cannot apply it
    if (!run_sh_coop && !shared_experts)
        return nullptr;

    cudaEvent_t sh_ready_ev = nullptr;
    c10::optional<Exl3StreamGuard> aux_guard;

    if (moe_shared_stream_use(allow_aux_stream) && out_d_sh)
    {
        int device = y.get_device();
        cudaStream_t main_stream = at::cuda::getCurrentCUDAStream(device).stream();
        if (!exl3_gpu_stream_is_capturing(main_stream))
        {
            MoeSharedStreamCtx& ctx = moe_shared_stream_ctx(device);
            exl3_gpu_event_record(ctx.ev_fork, main_stream);
            exl3_gpu_stream_wait_event(ctx.raw, ctx.ev_fork);
            aux_guard.emplace(c10::cuda::getStreamFromExternal(ctx.raw, device));
            sh_ready_ev = ctx.ev_join;
        }
    }

    if (run_sh_coop)
    {
        // One-expert fused launch at single-token decode (exl3_moe_coop_fp32 at K >= 5 / dp4a at
        // K <= 4); for num_tokens > 1, the CUDA-graphed BC_GatedMLP beats the generic cooperative
        // shared-expert launch on K = 8 (and avoids the extra exl3_moe_coop_rot_kernel launch).
        at::Tensor out_d_sh_n = out_d_sh.value().slice(1, 0, num_tokens);
        exl3_moe_coop_run(sh_coop_p, sh_K_gu, sh_K_d, sh_cb, y, sh_sel.slice(0, 0, num_tokens), sh_rw.slice(0, 0, num_tokens), c10::nullopt);
        sh_o = out_d_sh_n;
    }
    else if (shared_experts)
    {
        // The BC_GatedMLP graph: three launches, but its gate/up/down handles emit the runtime
        // LoRA nodes (and the graph re-records on an adapter change), which the one-expert fused
        // launch above, reading the pointer tables, cannot
        at::Tensor x_dense = y.unsqueeze(0);
        at::Tensor out_d_sh_n = out_d_sh.value().slice(1, 0, num_tokens);
        shared_experts->run_bszN(x_dense, out_d_sh_n, use_lora);
        sh_o = out_d_sh_n;
    }

    if (sh_ready_ev)
    {
        cudaStream_t aux_stream = at::cuda::getCurrentCUDAStream(y.get_device()).stream();
        exl3_gpu_event_record(sh_ready_ev, aux_stream);
    }
    return sh_ready_ev;
}

void BC_BlockSparseMLP::run_bszN_impl
(
    const at::Tensor& y,
    at::Tensor& selected_experts,
    at::Tensor& routing_weights,
    const c10::optional<at::Tensor>& sh_o,
    cudaEvent_t sh_ready_ev
)
{
    exl3_moe_coop_run(coop_p, coop_K_gu, coop_K_d, coop_cb, y, selected_experts, routing_weights, sh_o, sh_ready_ev);
}

void BC_BlockSparseMLP::run_bszN
(
    const at::Tensor& y,
    at::Tensor& selected_experts,
    at::Tensor& routing_weights,
    bool allow_aux_stream,
    bool use_lora
)
{
    // Two fused launches per layer cover every (token, expert) slot of the batch (see
    // exl3_moe_coop_kernel.cuh): input rotation + gate/up GEMVs + activation, then down GEMVs +
    // the weighted per-token reduction, with expert biases, padded dims (x zero-padded to the
    // quantized input width in the kernel, output trimmed to H) and expert-range masking
    // (out-of-range picks contribute exact zeros to the partial sum) handled inside. Nothing is
    // captured or patched: routing tensors are read directly, so no per-bsz statics or graphs
    int num_tokens = (int) y.size(0);
    TORCH_CHECK(num_tokens >= 1 && num_tokens <= MAX_BSZN, "run_bszN: bsz out of supported range");

    Exl3DeviceGuard device_guard(y.device());

    // Shared experts run on an aux stream (default when allowed, unless EXL3_MOE_SHARED_STREAM=0)
    // so they overlap routed MoE execution before merging the result (through the sigmoid gate if any).
    // ROCm, EXL3_ROCM_MOE_SH_FOLD: the shared expert is folded into the routed launches instead
#if defined(USE_ROCM)
    if (rdna_sh_owned(num_tokens, (int) selected_experts.size(-1))
        && run_bszN_rdna(y, selected_experts, routing_weights, c10::nullopt, nullptr)) return;
#endif
    c10::optional<at::Tensor> sh_o;
    cudaEvent_t sh_ready_ev = launch_shared_expert(y, num_tokens, sh_o, allow_aux_stream, use_lora);
#if defined(USE_ROCM)
    if (rdna_moe && run_bszN_rdna(y, selected_experts, routing_weights, sh_o, sh_ready_ev)) return;
#endif
    run_bszN_impl(y, selected_experts, routing_weights, sh_o, sh_ready_ev);
}

void BC_BlockSparseMLP::set_router
(
    at::Tensor gate,
    c10::optional<at::Tensor> bias,
    float scaling_factor,
    c10::optional<at::Tensor> gate_t,
    int act_fn,
    c10::optional<at::Tensor> gate_i8,
    c10::optional<at::Tensor> gate_sb,
    int mode,
    c10::optional<at::Tensor> per_expert_scale
)
{
    router_gate = std::move(gate);
    router_bias = std::move(bias);
    router_scale = scaling_factor;
    router_gate_t = std::move(gate_t);
    router_act = act_fn;
    router_gate_i8 = std::move(gate_i8);
    router_gate_sb = std::move(gate_sb);
    router_mode = mode;
    router_per_expert_scale = std::move(per_expert_scale);
    has_router = true;
}

void BC_BlockSparseMLP::run_bszN_routed
(
    const at::Tensor& y,
    at::Tensor scores,
    at::Tensor& selected_experts,
    at::Tensor& routing_weights,
    bool use_lora
)
{
    TORCH_CHECK(has_router, "run_bszN_routed: no router set");
#if defined(USE_ROCM)
    const bool sh_aux = !rdna_sh_owned((int) y.size(0), (int) selected_experts.size(-1));
#else
    const bool sh_aux = true;
#endif
    if (sh_aux && moe_shared_stream_use(true) && (sh_coop || shared_experts) && out_d_sh)
    {
        int num_tokens = (int) y.size(0);
        TORCH_CHECK(num_tokens >= 1 && num_tokens <= MAX_BSZN, "run_bszN: bsz out of supported range");
        Exl3DeviceGuard device_guard(y.device());

        // Fork the shared expert onto the aux stream BEFORE routing so it overlaps both
        // routing and routed MoE execution, joining on main_stream right before merging.
        c10::optional<at::Tensor> sh_o;
        cudaEvent_t sh_ready_ev = launch_shared_expert(y, num_tokens, sh_o, true, use_lora);
        if (router_mode == 1)
        {
            routing_std(y, router_gate, scores, selected_experts, routing_weights, router_per_expert_scale,
                        router_gate_t, router_bias, router_gate_i8, router_gate_sb);
        }
        else
        {
            routing_ds3_nogroup(y, router_gate, scores, router_bias, selected_experts, routing_weights, router_scale,
                                router_gate_t, router_act, router_gate_i8, router_gate_sb);
        }
#if defined(USE_ROCM)
        if (rdna_moe && run_bszN_rdna(y, selected_experts, routing_weights, sh_o, sh_ready_ev)) return;
#endif
        run_bszN_impl(y, selected_experts, routing_weights, sh_o, sh_ready_ev);
        return;
    }
    if (router_mode == 1)
    {
        routing_std(y, router_gate, scores, selected_experts, routing_weights, router_per_expert_scale,
                    router_gate_t, router_bias, router_gate_i8, router_gate_sb);
    }
    else
    {
        routing_ds3_nogroup(y, router_gate, scores, router_bias, selected_experts, routing_weights, router_scale,
                            router_gate_t, router_act, router_gate_i8, router_gate_sb);
    }
    run_bszN(y, selected_experts, routing_weights, true, use_lora);
}

#if defined(USE_ROCM)
// True when the RDNA route will fold the shared expert into the routed launches for bsz rows of top_k picks
// (EXL3_ROCM_MOE_SH_FOLD): the callers then neither launch it on the aux stream nor merge it. Anything else
// keeps the shared expert on the caller's path (launch_shared_expert, merged in run_bszN_rdna or run_bszN_impl)
bool BC_BlockSparseMLP::rdna_sh_owned(int bsz, int top_k) const
{
    if (!sh_fold || bsz < 1 || bsz > MAX_BSZN) return false;
    const int S = bsz * top_k;
    const int Hi = (int) yh2.size(-1);
    const int I = (int) interm_a2.size(-1);
    const int Ho = (int) out_d2.size(-1);
    if (interm_gu.numel() < (int64_t) 2 * S * I || out_d2.numel() < (int64_t) (S + bsz) * Ho) return false;
    return exl3_rocm_moe_decode_fold_fits(S, bsz, Hi, I, Ho, rdna_K_gu, rdna_K_d, rdna_cb,
                                          sh_fold_I, sh_rdna_K_gu, sh_rdna_K_d, sh_rdna_cb);
}

// RDNA route of run_bszN: four launches through exl3_rocm_moe_decode into out_d2, then merge the
// shared expert (which may already be running on the aux stream, joining on sh_ready_ev right
// before the merge) into out_bszn. Returns false, having launched nothing, when outside bounds.
bool BC_BlockSparseMLP::run_bszN_rdna
(
    const at::Tensor& y,
    const at::Tensor& selected_experts,
    const at::Tensor& routing_weights,
    const c10::optional<at::Tensor>& sh_o,
    cudaEvent_t sh_ready_ev
)
{
    const int bsz = (int) y.size(0);
    const int top_k = (int) selected_experts.size(-1);
    const int S = bsz * top_k;
    const int Hi = (int) yh2.size(-1);
    const int I = (int) interm_a2.size(-1);
    const int Ho = (int) out_d2.size(-1);
    const int n_proj = gated ? 2 : 1;
    if (y.size(-1) > Hi || !y.is_contiguous() || !selected_experts.is_contiguous() || !routing_weights.is_contiguous()) return false;
    if (selected_experts.scalar_type() != at::kLong || routing_weights.scalar_type() != at::kHalf) return false;

    const int H = (int) out_bszn.size(-1);
    at::Tensor dst = out_bszn.slice(0, 0, bsz);

    // Shared-expert slice folded into the two routed launches (EXL3_ROCM_MOE_SH_FOLD): out_dst holds
    // the whole sum
    if (!sh_o && y.size(-1) == Hi && rdna_sh_owned(bsz, top_k))
    {
        c10::optional<at::Tensor> gw;
        if (shared_gate) gw = shared_gate->weight;
        exl3_rocm_moe_decode_fold
        (
            y, selected_experts, routing_weights,
            rdna_gu_trellis, rdna_gu_suh, rdna_gu_svh,
            down_ptrs_trellis, down_ptrs_suh, down_ptrs_svh,
            interm_gu, out_d2, dst,
            rdna_K_gu, rdna_cb, rdna_K_d, act_limit, min_expert, max_expert,
            sh_rdna_gu_t, sh_rdna_gu_s, sh_rdna_gu_v, sh_rdna_d_t, sh_rdna_d_s, sh_rdna_d_v,
            sh_fold_gu, sh_rdna_K_gu, sh_rdna_K_d, sh_rdna_act_limit, gw
        );
        return true;
    }

    if (rdna_fx && y.size(-1) == Hi
        && exl3_rocm_moe_decode_fx_fits(S, Hi, I, Ho, rdna_K_gu, rdna_cb, rdna_K_d, rdna_cb)
        && interm_gu.numel() >= (int64_t) 2 * S * I && out_d2.numel() >= (int64_t) S * Ho)
    {
        exl3_rocm_moe_decode_fx
        (
            y, selected_experts, routing_weights,
            rdna_gu_trellis, rdna_gu_suh, rdna_gu_svh,
            down_ptrs_trellis, down_ptrs_suh, down_ptrs_svh,
            interm_gu, out_d2, dst,
            rdna_K_gu, rdna_cb, rdna_K_d, rdna_cb,
            act_limit, min_expert, max_expert
        );
    }
    else
    {
        if (!exl3_rocm_moe_decode_fits(S, Hi, I, Ho, rdna_K_gu, rdna_cb, rdna_K_d, rdna_cb, gated)) return false;
        if (yh2.numel() < (int64_t) n_proj * S * Hi || interm_gu.numel() < (int64_t) n_proj * S * I
            || interm_a2.numel() < (int64_t) S * I || out_d2.numel() < (int64_t) S * Ho) return false;

        exl3_rocm_moe_decode
        (
            y, selected_experts, routing_weights,
            rdna_gu_trellis, rdna_gu_suh, rdna_gu_svh,
            down_ptrs_trellis, down_ptrs_suh, down_ptrs_svh,
            gate_bias_ptrs, up_bias_ptrs, down_bias_ptrs,
            yh2, interm_gu, interm_a2, out_d2, dst,
            rdna_K_gu, rdna_cb, rdna_K_d, rdna_cb,
            rdna_act, gated, act_limit, act_limit2,
            min_expert, max_expert
        );
    }

    if (sh_o)
    {
        if (sh_ready_ev)
        {
            cudaStream_t main_stream = at::cuda::getCurrentCUDAStream(y.get_device()).stream();
            exl3_gpu_stream_wait_event(main_stream, sh_ready_ev);
        }
        at::Tensor sh = sh_o.value().view({bsz, -1}).slice(1, 0, H);
        if (shared_gate)
        {
            if (sh.is_contiguous() && dst.is_contiguous() && shared_gate->weight.is_contiguous() &&
                shared_gate->weight.scalar_type() == at::kHalf && shared_gate->weight.size(-1) == 1 &&
                y.size(-1) == H)
            {
                add_sigmoid_gate_proj(sh, y, dst, shared_gate->weight);
            }
            else
            {
                at::Tensor g = at::sigmoid(at::matmul(y.to(at::kFloat), shared_gate->weight.reshape({-1, 1}).to(at::kFloat)));
                dst.addcmul_(g, sh);
            }
        }
        else
            dst.add_(sh);
    }
    return true;
}
#endif

BC_BlockSparseMLP::BC_BlockSparseMLP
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
    bool _act_relu2,
    bool _sh_coop,
    bool _act_softcap,
    float _act_limit2,
    bool _act_clamped_relu2
) :
        yh2                 (std::move(_yh2)),
        yh                  (std::move(_yh)),
        interm_gu           (std::move(_interm_gu)),
        interm_g            (std::move(_interm_g)),
        interm_u            (std::move(_interm_u)),
        interm_a            (std::move(_interm_a)),
        interm_a2           (std::move(_interm_a2)),
        out_d               (std::move(_out_d)),
        out_d2              (std::move(_out_d2)),
        out_d_sh            (std::move(_out_d_sh)),
        coop_ctr            (std::move(_coop_ctr)),
        had_u               (std::move(_had_u)),
        dq_temp_up          (std::move(_dq_temp_up)),
        dq_temp_down        (std::move(_dq_temp_down)),
        min_expert          (_min_expert),
        max_expert          (_max_expert),
        gate_ptrs_trellis   (std::move(_gate_ptrs_trellis)),
        gate_ptrs_suh       (std::move(_gate_ptrs_suh)),
        gate_ptrs_svh       (std::move(_gate_ptrs_svh)),
        gate_K              (_gate_K),
        gate_mcg            (_gate_mcg),
        gate_mul1           (_gate_mul1),
        up_ptrs_trellis     (std::move(_up_ptrs_trellis)),
        up_ptrs_suh         (std::move(_up_ptrs_suh)),
        up_ptrs_svh         (std::move(_up_ptrs_svh)),
        up_K                (_up_K),
        up_mcg              (_up_mcg),
        up_mul1             (_up_mul1),
        down_ptrs_trellis   (std::move(_down_ptrs_trellis)),
        down_ptrs_suh       (std::move(_down_ptrs_suh)),
        down_ptrs_svh       (std::move(_down_ptrs_svh)),
        down_K              (_down_K),
        down_mcg            (_down_mcg),
        down_mul1           (_down_mul1),
        act_silu            (_act_silu),
        act_gelu            (_act_gelu),
        act_silu_oai        (_act_silu_oai),
        act_relu2           (_act_relu2),
        act_softcap         (_act_softcap),
        act_clamped_relu2   (_act_clamped_relu2),
        act_limit2          (_act_limit2),
        shared_experts      (_shared_experts),
        shared_gate         (_shared_gate),
        act_limit           (_act_limit),
        gates               (_gates),
        ups                 (_ups),
        downs               (_downs),
        gu_trellis_ptr      (_gu_trellis_ptr),
        gu_suh_ptr          (_gu_suh_ptr),
        gu_svh_ptr          (_gu_svh_ptr),
        gate_bias_ptrs      (std::move(_gate_bias_ptrs)),
        up_bias_ptrs        (std::move(_up_bias_ptrs)),
        down_bias_ptrs      (std::move(_down_bias_ptrs)),
        out_bszn            (std::move(_out_bszn))
{
    // Non-gated experts (NemotronH): python passes an empty gates vector (the gate pointer
    // tables are unused placeholders) and act_relu2; the gate GEMMs are skipped throughout
    gated = !gates.empty();
    TORCH_CHECK(gated || act_relu2 || act_clamped_relu2, "BC_BlockSparseMLP: gateless experts require act_relu2 or act_clamped_relu2");
    // The fused decode kernels decode all three projections with one codebook instantiation
    TORCH_CHECK(gate_mcg == up_mcg && up_mcg == down_mcg && gate_mul1 == up_mul1 && up_mul1 == down_mul1,
                "BC_BlockSparseMLP: gate/up/down must share a codebook");
    TORCH_CHECK(!shared_gate || shared_experts, "BC_BlockSparseMLP: shared gate without shared experts");
    TORCH_CHECK(!gated || gate_K == up_K, "BC_BlockSparseMLP: gate and up must share a bit width");
    TORCH_CHECK(coop_ctr.scalar_type() == at::kInt && coop_ctr.numel() >=
                exl3_moe_coop_ctr_len(interm_u.size(0), out_bszn.size(0), interm_u.size(-1), out_d.size(-1)),
                "BC_BlockSparseMLP: counter scratch too small");
    gate_ptrs_trellis_cpu   = gate_ptrs_trellis.cpu();
    gate_ptrs_suh_cpu       = gate_ptrs_suh.cpu();
    gate_ptrs_svh_cpu       = gate_ptrs_svh.cpu();
    up_ptrs_trellis_cpu     = up_ptrs_trellis.cpu();
    up_ptrs_suh_cpu         = up_ptrs_suh.cpu();
    up_ptrs_svh_cpu         = up_ptrs_svh.cpu();
    down_ptrs_trellis_cpu   = down_ptrs_trellis.cpu();
    down_ptrs_suh_cpu       = down_ptrs_suh.cpu();
    down_ptrs_svh_cpu       = down_ptrs_svh.cpu();

    max_experts_per_token = interm_g.size(0);
    max_tokens_per_expert = max_experts_per_token;

    // Static part of the fused decode kernels' parameters, validated once
    {
        int act = act_softcap ? MOE_COOP_ACT_SOFTCAP :
                  act_clamped_relu2 ? MOE_COOP_ACT_CLAMPED_RELU2 :
                  act_silu_oai ? MOE_COOP_ACT_SILU_OAI :
                  act_gelu ? MOE_COOP_ACT_GELU :
                  act_relu2 ? MOE_COOP_ACT_RELU2 :
                  MOE_COOP_ACT_SILU;
        c10::optional<at::Tensor> sh_w;
        if (shared_gate) sh_w = shared_gate->weight;
        coop_p = exl3_moe_coop_prepare
        (
            (int) yh.size(-1),
            gate_ptrs_trellis, gate_ptrs_suh, gate_ptrs_svh,
            up_ptrs_trellis, up_ptrs_suh, up_ptrs_svh,
            down_ptrs_trellis, down_ptrs_suh, down_ptrs_svh,
            gate_bias_ptrs, up_bias_ptrs, down_bias_ptrs,
            gate_K, up_K, down_K,
            up_mcg, up_mul1,
            act, act_limit, act_limit2, gated,
            yh, had_u, interm_g, interm_u, interm_a, out_d, coop_ctr, out_bszn,
            sh_w, coop_K_gu, coop_K_d, coop_cb
        );
        coop_p.min_expert = min_expert;
        coop_p.max_expert = max_expert;
    }

#if defined(USE_ROCM)
    {
        // Bit width code of the RDNA GEMVs: integer K, or EXL3_HALF_BITS(k) for a k + 0.5 mul1 rate; 0 = none
        auto kcode = [&] (float K) -> int
        {
            const int k = (int) K;
            if ((float) k == K) return k;
            if (up_mul1 && K - (float) k == 0.5f && k >= 1 && k <= 3 && exl3_rocm_half_gemv_enabled())
                return EXL3_HALF_BITS(k);
            return 0;
        };
        rdna_K_gu = kcode(up_K);
        rdna_K_d = kcode(down_K);
        rdna_cb = up_mul1 ? 2 : up_mcg ? 1 : 0;
        rdna_act = act_softcap ? MOE_COOP_ACT_SOFTCAP :
                   act_clamped_relu2 ? MOE_COOP_ACT_CLAMPED_RELU2 :
                   act_silu_oai ? MOE_COOP_ACT_SILU_OAI :
                   act_gelu ? MOE_COOP_ACT_GELU :
                   act_relu2 ? MOE_COOP_ACT_RELU2 :
                   MOE_COOP_ACT_SILU;
        // EXL3_ROCM_MOE_DECODE=0 keeps run_bszN on the kernels above
        const char* env = std::getenv("EXL3_ROCM_MOE_DECODE");
        rdna_moe = !(env && env[0] == '0')
            && rdna_K_gu && rdna_K_d
            && interm_gu.scalar_type() == at::kHalf && interm_a2.scalar_type() == at::kHalf
            && out_d2.scalar_type() == at::kFloat;
        const bool rdna_fx_ok = rdna_moe && gated && rdna_act == MOE_COOP_ACT_SILU && act_limit2 == 0.0f
            && !gate_bias_ptrs && !up_bias_ptrs && !down_bias_ptrs;
        const char* env_fi = std::getenv("EXL3_MOE_DEC_FUSE_IN");
        rdna_fx = rdna_fx_ok && env_fi && atoi(env_fi) != 0;
        if (rdna_moe)
        {
            if (gated)
            {
                rdna_gu_trellis = at::cat({gate_ptrs_trellis, up_ptrs_trellis}).contiguous();
                rdna_gu_suh = at::cat({gate_ptrs_suh, up_ptrs_suh}).contiguous();
                rdna_gu_svh = at::cat({gate_ptrs_svh, up_ptrs_svh}).contiguous();
            }
            else
            {
                rdna_gu_trellis = up_ptrs_trellis;
                rdna_gu_suh = up_ptrs_suh;
                rdna_gu_svh = up_ptrs_svh;
            }
        }
    }
#endif

    // Shared expert fused launch. The shared BC_GatedMLP carries its gate and up either as one
    // merged pointer table (gu_ptrs_*: [gate, up], the multi-GEMM form) or as separate bound
    // linears; the down projection is always a bound linear
    if (_sh_coop && shared_experts && out_d_sh && shared_experts->down && (shared_experts->gu_ptrs_trellis || (shared_experts->gate && shared_experts->up)))
    {
        auto& se = shared_experts; auto& d = se->down;
        auto dev = yh.device();
        auto lopt = at::TensorOptions().dtype(at::kLong);
        auto table = [&](const at::Tensor& t) { return at::tensor({(int64_t) t.data_ptr()}, lopt).to(dev); };
        at::Tensor gt, gs, gv, ut, us, uv;
        float Kgu; int Hi_sh, I_sh; bool mcg_gu, mul1_gu;
        c10::optional<at::Tensor> gb, ub;
        if (se->gu_ptrs_trellis)
        {
            gt = se->gu_ptrs_trellis->slice(0, 0, 1).contiguous(); ut = se->gu_ptrs_trellis->slice(0, 1, 2).contiguous();
            gs = se->gu_ptrs_suh->slice(0, 0, 1).contiguous();     us = se->gu_ptrs_suh->slice(0, 1, 2).contiguous();
            gv = se->gu_ptrs_svh->slice(0, 0, 1).contiguous();     uv = se->gu_ptrs_svh->slice(0, 1, 2).contiguous();
            Kgu = se->gu_K; mcg_gu = se->gu_mcg; mul1_gu = se->gu_mul1;
            Hi_sh = (int) se->guh.size(-1); I_sh = (int) se->gu.size(-1);
        }
        else
        {
            auto& g = se->gate; auto& u = se->up;
            gt = table(g->trellis); gs = table(g->suh); gv = table(g->svh);
            ut = table(u->trellis); us = table(u->suh); uv = table(u->svh);
            Kgu = g->K; mcg_gu = u->mcg; mul1_gu = u->mul1;
            Hi_sh = (int) g->trellis.size(0) * 16; I_sh = (int) g->trellis.size(1) * 16;
            if (g->K != u->K || g->mcg != u->mcg || g->mul1 != u->mul1) Kgu = -1;
            if (g->bias) gb = table(g->bias.value());
            if (u->bias) ub = table(u->bias.value());
        }
        const int Ho_sh = (int) d->trellis.size(1) * 16;
        const bool ok = Kgu >= 1 && Hi_sh % 128 == 0 && I_sh % 128 == 0 && Ho_sh % 128 == 0 &&
                        (int) d->trellis.size(0) * 16 == I_sh && mcg_gu == d->mcg && mul1_gu == d->mul1 &&
                        out_d_sh->size(-1) <= Ho_sh && (int) yh.size(-1) == Hi_sh;
        if (ok)
        {
            at::Tensor dt = table(d->trellis), ds = table(d->suh), dv = table(d->svh);
            c10::optional<at::Tensor> db;
            if (d->bias) db = table(d->bias.value());
            auto hopt = at::TensorOptions().dtype(at::kHalf).device(dev);
            auto gopt = at::TensorOptions().dtype(interm_g.scalar_type()).device(dev);
            at::Tensor had_g_sh = at::empty({MAX_BSZN, Hi_sh}, hopt), had_u_sh = at::empty({MAX_BSZN, Hi_sh}, hopt);
            at::Tensor gu_g_sh = at::empty({MAX_BSZN, I_sh}, gopt), gu_u_sh = at::empty({MAX_BSZN, I_sh}, gopt);
            at::Tensor act_out_sh = at::empty({MAX_BSZN, I_sh}, hopt);
            at::Tensor d_out_sh = at::empty({MAX_BSZN, Ho_sh}, at::TensorOptions().dtype(at::kFloat).device(dev));
            at::Tensor ctr_sh = at::zeros({exl3_moe_coop_ctr_len(MAX_BSZN, MAX_BSZN, I_sh, Ho_sh)}, at::TensorOptions().dtype(at::kInt).device(dev));
            int act_sh = se->act_gelu ? MOE_COOP_ACT_GELU : se->act_relu2 ? MOE_COOP_ACT_RELU2 : MOE_COOP_ACT_SILU;
            sh_coop_p = exl3_moe_coop_prepare
            (
                Hi_sh, gt, gs, gv, ut, us, uv, dt, ds, dv, gb, ub, db,
                Kgu, Kgu, d->K, mcg_gu, mul1_gu, act_sh, se->act_limit, 0.0f, true,
                had_g_sh, had_u_sh, gu_g_sh, gu_u_sh, act_out_sh, d_out_sh, ctr_sh, out_d_sh.value(),
                c10::nullopt, sh_K_gu, sh_K_d, sh_cb
            );
            sh_coop_p.min_expert = -1;
            sh_coop_p.max_expert = -1;
            sh_tables = { gt, gs, gv, ut, us, uv, dt, ds, dv, had_g_sh, had_u_sh, gu_g_sh, gu_u_sh, act_out_sh, d_out_sh, ctr_sh };
            if (gb) sh_tables.push_back(gb.value());
            if (ub) sh_tables.push_back(ub.value());
            if (db) sh_tables.push_back(db.value());
            sh_sel = at::zeros({MAX_BSZN, 1}, lopt.device(dev));
            sh_rw = at::ones({MAX_BSZN, 1}, hopt);
            sh_coop = true;
#if defined(USE_ROCM)
            const char* env_sf = std::getenv("EXL3_ROCM_MOE_SH_FOLD");
            const bool want_fold = env_sf && atoi(env_sf) != 0;
            const bool rdna_fold_ok = rdna_moe && gated && rdna_act == MOE_COOP_ACT_SILU && act_limit2 == 0.0f
                && !gate_bias_ptrs && !up_bias_ptrs && !down_bias_ptrs;
            if (rdna_fold_ok && want_fold)
            {
                auto kc = [&] (float K) -> int { const int k = (int) K; return ((float) k == K && k >= 2 && k <= 8) ? k : 0; };
                const int kgu = kc(Kgu), kd = kc(d->K);
                const int cb_sh = mul1_gu ? 2 : mcg_gu ? 1 : 0;
                const bool silu = !se->act_gelu && !se->act_relu2;
                const bool gate_ok = !shared_gate || (shared_gate->weight.scalar_type() == at::kHalf
                    && shared_gate->weight.is_contiguous() && shared_gate->weight.numel() == Hi_sh);
                if (kgu && kd && silu && gate_ok && !gb && !ub && !db && cb_sh == rdna_cb
                    && Hi_sh == (int) yh2.size(-1) && I_sh <= (int) interm_a2.size(-1)
                    && Ho_sh == (int) out_d2.size(-1))
                {
                    sh_rdna_gu_t = at::cat({gt, ut}).contiguous();
                    sh_rdna_gu_s = at::cat({gs, us}).contiguous();
                    sh_rdna_gu_v = at::cat({gv, uv}).contiguous();
                    sh_rdna_d_t = dt; sh_rdna_d_s = ds; sh_rdna_d_v = dv;
                    sh_rdna_K_gu = kgu; sh_rdna_K_d = kd; sh_rdna_cb = cb_sh;
                    sh_rdna_act_limit = se->act_limit;
                    sh_fold_I = I_sh;
                    sh_fold_gu = at::empty({2 * MAX_BSZN, I_sh}, hopt);
                    sh_fold = true;
                }
            }
#endif
        }
    }
    for (int i = 0; i < max_tokens_per_expert; ++i)
    {
        interm_g_single.push_back(interm_g.squeeze(1).slice(0, 0, i + 1));
        interm_u_single.push_back(interm_u.squeeze(1).slice(0, 0, i + 1));
        interm_a_single.push_back(interm_a.squeeze(1).slice(0, 0, i + 1));
        out_d_single.push_back(out_d.squeeze(1).slice(0, 0, i + 1));
    }

    TORCH_CHECK(max_expert <= MAX_EXPERTS, "BC_BlockSparseMLP: Too many experts");

    use_mgemm = gate_K == up_K;
}

void BC_BlockSparseMLP::run_single_expert_gr
(
    const at::Tensor& y,
    const int expert_idx,
    Graph* graph
)
{
    int bsz = y.size(0);

    at::Tensor ai = interm_a2.slice(0, 0, bsz);
    at::Tensor oi = out_d2.slice(0, 0, bsz);

    {
        at::Tensor gi = interm_gu.slice(0, 0, bsz);
        at::Tensor ui = interm_gu.slice(0, bsz, bsz * 2);

        if (gated)
            exl3_gemm_gr
            (
                y,
                gates[expert_idx]->trellis,
                gi,
                gates[expert_idx]->suh,
                yh,
                gates[expert_idx]->svh,
                -1,
                gate_mcg,
                gate_mul1,
                0,
                graph
            );

        exl3_gemm_gr
        (
            y,
            ups[expert_idx]->trellis,
            ui,
            ups[expert_idx]->suh,
            yh,
            ups[expert_idx]->svh,
            -1,
            up_mcg,
            up_mul1,
            0,
            graph
        );

        if (!gated)
        {
            if (act_clamped_relu2)
                clamped_relu2_mul_gr(ui, ui, ai, act_limit, graph);
            else
                relu_mul_gr(ui, ui, ai, act_limit, graph);
        }
        else if (act_silu)
            silu_mul_gr(gi, ui, ai, act_limit, graph);
        else if (act_gelu)
            gelu_mul_gr(gi, ui, ai, act_limit, graph);
        else if (act_silu_oai)
            silu_oai_mul_gr(gi, ui, ai, act_limit, graph);
        else if (act_softcap)
            softcap_swiglu_mul_gr(gi, ui, ai, act_limit, act_limit2, graph);
        else if (act_relu2)
            relu2_mul_gr(gi, ui, ai, act_limit, graph);
    }

    // A_had must not alias A (autotune relaunches on the first call); the gate slice is free
    // after the activation (view as half when interm_gu is fp32)
    at::Tensor gi_scratch = interm_gu.slice(0, 0, bsz).view(at::kHalf);
    exl3_gemm_gr
    (
        ai,
        downs[expert_idx]->trellis,
        oi,
        downs[expert_idx]->suh,
        gi_scratch,
        downs[expert_idx]->svh,
        -1,
        down_mcg,
        down_mul1,
        0,
        graph
    );
}

void BC_BlockSparseMLP::run_single_expert
(
    const at::Tensor& y,
    const int expert_idx
)
{
    int bsz = y.size(0);
    TORCH_CHECK(bsz <= TEMP_ROWS_GRAPH);
    int graphidx = bsz - 1;

    Exl3DeviceGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (graph_single[graphidx].disabled || (!graph_single[graphidx].ready && !graph_single[graphidx].ready_to_record))
    {
        run_single_expert_gr(y, expert_idx, nullptr);
        graph_single[graphidx].ready_to_record = true;
    }
    else
    {
        if (!graph_single[graphidx].ready)
        {
            prepare_ctx(y.get_device());

            GraphCapture capture(graph_single[graphidx]);
            run_single_expert_gr(y, expert_idx, &graph_single[graphidx]);
            capture.finish();
        }

        auto args = std::vector<PPTR>();
        if (gated)
        {
            args.push_back(PPTR(GP_gemm_A,             (void*) y.data_ptr()));
            args.push_back(PPTR(GP_gemm_B_trellis,     (void*) gates[expert_idx]->trellis.data_ptr()));
            args.push_back(PPTR(GP_gemm_B_suh,         (void*) gates[expert_idx]->suh.data_ptr()));
            args.push_back(PPTR(GP_gemm_B_svh,         (void*) gates[expert_idx]->svh.data_ptr()));
            args.push_back(PPTR(GP_end,                nullptr));
        }
        args.push_back(PPTR(GP_gemm_A,             (void*) y.data_ptr()));
        args.push_back(PPTR(GP_gemm_B_trellis,     (void*) ups[expert_idx]->trellis.data_ptr()));
        args.push_back(PPTR(GP_gemm_B_suh,         (void*) ups[expert_idx]->suh.data_ptr()));
        args.push_back(PPTR(GP_gemm_B_svh,         (void*) ups[expert_idx]->svh.data_ptr()));
        args.push_back(PPTR(GP_end,                nullptr));
        args.push_back(PPTR(GP_gemm_B_trellis,     (void*) downs[expert_idx]->trellis.data_ptr()));
        args.push_back(PPTR(GP_gemm_B_suh,         (void*) downs[expert_idx]->suh.data_ptr()));
        args.push_back(PPTR(GP_gemm_B_svh,         (void*) downs[expert_idx]->svh.data_ptr()));

        graph_single[graphidx].launch(args, stream);
    }
}


static bool single_expert_int8_eligible(int device)
{
    static int mode = -1;
    if (mode < 0)
    {
        const char* e = std::getenv("EXL3_INT8_PREFILL");
        mode = (e && *e) ? std::atoi(e) : 1;
    }
    if (mode != 1) return false;

    static int dev_ok[MAX_DEVICES];
    static bool dev_known[MAX_DEVICES];
    if (device < 0 || device >= MAX_DEVICES) return false;
    if (dev_known[device]) return dev_ok[device] != 0;
#if defined(USE_ROCM)
    const auto* prop = at::cuda::getDeviceProperties(device);
    bool ok = (std::strncmp(prop->gcnArchName, "gfx11", 5) == 0) ||
              (std::strncmp(prop->gcnArchName, "gfx12", 5) == 0);
#else
    bool ok = exl3_gpu_cc_major(device) >= 8;
#endif
    dev_ok[device] = ok ? 1 : 0;
    dev_known[device] = true;
    return ok;
}

static float single_expert_int8_max_k()
{
    static float v = -1.0f;
    if (v < 0.0f)
    {
        const char* e = std::getenv("EXL3_INT8_PREFILL_MAX_K");
        v = (e && *e) ? (float) std::atof(e) : 5.0f;
    }
    return v;
}

void BC_BlockSparseMLP::run_single_expert_dq
(
    const at::Tensor& y,
    const int expert_idx,
    at::Tensor& yh,
    at::Tensor& interm,
    at::Tensor& interm_a,
    at::Tensor& out
)
{
    int64_t bsz = y.size(0);
    int64_t Hi = y.size(1);
    int64_t I = interm_a.size(1);
    int64_t Ho = out.size(1);

    at::Tensor interm1 = interm.slice(0, 0, bsz);
    at::Tensor interm2 = interm.slice(0, bsz, bsz * 2);

    // INT8 tensor-core / WMMA fast path for mul1 experts: zero extra scratch (reuses yh and
    // dq_temp_up/down), eliminates both output had_r_128 passes and fuses gated act + down had_r_128.
    const float max_k = single_expert_int8_max_k();
    const bool int8_ok =
        bsz > 0 &&
        y.dtype() == at::kHalf &&
        (Hi % 128 == 0) && (I % 128 == 0) && (Ho % 128 == 0) &&
        up_mul1 && !up_mcg && up_K <= max_k &&
        down_mul1 && !down_mcg && down_K <= max_k &&
        (!gated || (gate_mul1 && !gate_mcg && gate_K <= max_k)) &&
        yh.is_contiguous() && yh.dtype() == at::kHalf &&
        dq_temp_up.is_contiguous() && dq_temp_down.is_contiguous() &&
        interm1.stride(1) == 1 && interm2.stride(1) == 1 && out.stride(1) == 1 &&
        single_expert_int8_eligible(y.get_device());

    if (int8_ok)
    {
        at::Tensor y_c = y.is_contiguous() ? y : y.contiguous();
        at::Tensor yh_bytes = yh.view(at::kChar).reshape({-1});
        at::Tensor xq = yh_bytes.narrow(0, 0, bsz * Hi).view({bsz, Hi});
        at::Tensor rs = yh_bytes.narrow(0, bsz * Hi, bsz * 4).view(at::kFloat).view({bsz});
        at::Tensor wq_up = dq_temp_up.view(at::kChar).reshape({-1}).narrow(0, 0, I * Hi).view({I, Hi});

        if (gated)
        {
            had_r_128_quant_int8(y_c, xq, rs, gates[expert_idx]->suh, 1.0f);
            float ws_g = reconstruct_int8_slice(wq_up, gates[expert_idx]->trellis, gate_K, false, true, 0);
            igemm_had_dequant(xq, wq_up, interm1, rs, gates[expert_idx]->svh, ws_g);
        }

        had_r_128_quant_int8(y_c, xq, rs, ups[expert_idx]->suh, 1.0f);
        float ws_u = reconstruct_int8_slice(wq_up, ups[expert_idx]->trellis, up_K, false, true, 0);
        igemm_had_dequant(xq, wq_up, interm2, rs, ups[expert_idx]->svh, ws_u);

        // Down input buffer in yh (disjoint from interm1/interm2/interm_a); allocate only if I > ~4*Hi
        at::Tensor xq_d, rs_d;
        if (yh_bytes.numel() >= bsz * I + bsz * 4)
        {
            xq_d = yh_bytes.narrow(0, 0, bsz * I).view({bsz, I});
            rs_d = yh_bytes.narrow(0, bsz * I, bsz * 4).view(at::kFloat).view({bsz});
        }
        else
        {
            xq_d = at::empty({bsz, I}, y.options().dtype(at::kChar));
            rs_d = at::empty({bsz}, y.options().dtype(at::kFloat));
        }

        const int fused_act = gated ? (act_silu ? 0 : (act_gelu ? 1 : (act_relu2 ? 2 : -1))) : -1;
        if (fused_act >= 0 && interm1.is_contiguous() && interm2.is_contiguous())
        {
            act_mul_had_r_128_quant_int8(
                interm1, interm2, xq_d, rs_d, downs[expert_idx]->suh, fused_act, act_limit, 1.0f);
        }
        else
        {
            if (!gated)
            {
                if (act_clamped_relu2)
                    clamped_relu2_mul(interm2, interm2, interm_a, act_limit);
                else
                    relu_mul(interm2, interm2, interm_a, act_limit);
            }
            else if (act_silu)
                silu_mul(interm1, interm2, interm_a, act_limit);
            else if (act_gelu)
                gelu_mul(interm1, interm2, interm_a, act_limit);
            else if (act_silu_oai)
                silu_oai_mul(interm1, interm2, interm_a, act_limit);
            else if (act_softcap)
                softcap_swiglu_mul(interm1, interm2, interm_a, act_limit, act_limit2);
            else if (act_relu2)
                relu2_mul(interm1, interm2, interm_a, act_limit);

            at::Tensor ia_c = interm_a.is_contiguous() ? interm_a : interm_a.contiguous();
            had_r_128_quant_int8(ia_c, xq_d, rs_d, downs[expert_idx]->suh, 1.0f);
        }

        at::Tensor wq_down = dq_temp_down.view(at::kChar).reshape({-1}).narrow(0, 0, Ho * I).view({Ho, I});
        float ws_d = reconstruct_int8_slice(wq_down, downs[expert_idx]->trellis, down_K, false, true, 0);
        igemm_had_dequant(xq_d, wq_down, out, rs_d, downs[expert_idx]->svh, ws_d);
        return;
    }

    at::Tensor yh1 = yh.slice(0, 0, bsz);
    at::Tensor yh2 = yh.slice(0, bsz, bsz * 2);

    if (gated)
    {
        had_r_128_dual(y, yh1, gates[expert_idx]->suh, c10::nullopt,
                       y, yh2, ups[expert_idx]->suh, c10::nullopt, 1.0);

        reconstruct(dq_temp_up, gates[expert_idx]->trellis, gate_K, gate_mcg, gate_mul1);
        hgemm_recon(yh1, dq_temp_up, interm1);
        reconstruct(dq_temp_up, ups[expert_idx]->trellis, up_K, up_mcg, up_mul1);
        hgemm_recon(yh2, dq_temp_up, interm2);

        had_r_128_dual(interm1, interm1, c10::nullopt, gates[expert_idx]->svh,
                       interm2, interm2, c10::nullopt, ups[expert_idx]->svh, 1.0);
    }
    else
    {
        had_r_128(y, yh2, ups[expert_idx]->suh, c10::nullopt, 1.0);
        reconstruct(dq_temp_up, ups[expert_idx]->trellis, up_K, up_mcg, up_mul1);
        hgemm_recon(yh2, dq_temp_up, interm2);
        had_r_128(interm2, interm2, c10::nullopt, ups[expert_idx]->svh, 1.0);
    }

    if (!gated)
    {
        if (act_clamped_relu2)
            clamped_relu2_mul(interm2, interm2, interm_a, act_limit);
        else
            relu_mul(interm2, interm2, interm_a, act_limit);
    }
    else if (act_silu)
        silu_mul(interm1, interm2, interm_a, act_limit);
    else if (act_gelu)
        gelu_mul(interm1, interm2, interm_a, act_limit);
    else if (act_silu_oai)
        silu_oai_mul(interm1, interm2, interm_a, act_limit);
    else if (act_softcap)
        softcap_swiglu_mul(interm1, interm2, interm_a, act_limit, act_limit2);
    else if (act_relu2)
        relu2_mul(interm1, interm2, interm_a, act_limit);

    had_r_128(interm_a, interm_a, downs[expert_idx]->suh, c10::nullopt, 1.0);
    reconstruct(dq_temp_down, downs[expert_idx]->trellis, down_K, down_mcg, down_mul1);
    hgemm_recon(interm_a, dq_temp_down, out);
    had_r_128(out, out, c10::nullopt, downs[expert_idx]->svh, 1.0);
}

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
    const std::vector<std::shared_ptr<BC_LinearFP16>>& downs,
    const c10::optional<at::Tensor>& routed_out,
    const c10::optional<at::Tensor>& routed_w_all,
    const std::vector<at::Tensor>& up_packed,
    const std::vector<c10::optional<at::Tensor>>& up_scales,
    const std::vector<c10::optional<at::Tensor>>& up_biases,
    const std::vector<at::Tensor>& gate_packed,
    const std::vector<c10::optional<at::Tensor>>& gate_scales,
    const std::vector<c10::optional<at::Tensor>>& gate_biases,
    const std::vector<at::Tensor>& down_packed,
    const std::vector<c10::optional<at::Tensor>>& down_scales,
    const std::vector<c10::optional<at::Tensor>>& down_biases,
    const std::vector<int64_t>& up_meta,
    double up_gs,
    const std::vector<int64_t>& down_meta,
    double down_gs,
    int64_t interm_dim
)
{
    const bool packed_ug = !up_packed.empty();
    const size_t E = packed_ug ? up_packed.size() : ups.size();
    if (!E) return;
    const bool gated = packed_ug ? !gate_packed.empty() : !gates.empty();
    const bool has_routed_out = routed_out.has_value();
    const bool packed_down = !down_packed.empty();
    TORCH_CHECK(down_H.size() == E && down_inf_nan.size() == E,
                "moe_capture_experts: mismatched expert list lengths");
    if (gated)
        TORCH_CHECK((packed_ug ? gate_packed.size() : gates.size()) == E,
                    "moe_capture_experts: mismatched gate list length");
    if (packed_ug)
    {
        TORCH_CHECK(up_scales.size() == E && up_biases.size() == E && up_meta.size() == 4,
                    "moe_capture_experts: invalid packed up descriptors");
        if (gated)
            TORCH_CHECK(gate_scales.size() == E && gate_biases.size() == E,
                        "moe_capture_experts: invalid packed gate descriptors");
    }
    if (has_routed_out)
    {
        TORCH_CHECK(tok_all.has_value() && routed_w_all.has_value(),
                    "moe_capture_experts: routed_out requires tok_all and routed_w_all");
        TORCH_CHECK((packed_down ? down_packed.size() : downs.size()) == E,
                    "moe_capture_experts: mismatched down list length");
        if (packed_down)
            TORCH_CHECK(down_scales.size() == E && down_biases.size() == E && down_meta.size() == 4,
                        "moe_capture_experts: invalid packed down descriptors");
    }
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && x.dtype() == at::kHalf,
                "moe_capture_experts: x must be 2D contiguous fp16");

    const Exl3DeviceGuard device_guard(x.device());
    const int64_t T = x.size(0);
    const int64_t in_f = x.size(1);
    const int64_t I = packed_ug ? interm_dim : ups[0]->weight.size(1);
    TORCH_CHECK(I > 0, "moe_capture_experts: interm_dim must be positive");
    const bool has_u_routed = tok_all.has_value() && u_routed.has_value();
    const bool has_g_routed = tok_all.has_value() && g_routed.has_value() && gated;
    const bool has_routed = has_u_routed || has_g_routed || has_routed_out;
    if (has_routed)
        TORCH_CHECK(r_counts.size() == E, "moe_capture_experts: r_counts length mismatch");

    py::gil_scoped_release release;
    static std::mutex dev_mutexes[32];
    std::lock_guard<std::mutex> dev_lock(dev_mutexes[x.device().index() & 31]);

    auto interm_opts = x.options().dtype(interm_fp32 ? at::kFloat : at::kHalf);
    at::Tensor u = at::empty({T, I}, interm_opts);
    at::Tensor g = gated ? at::empty({T, I}, interm_opts) : at::Tensor();
    at::Tensor a = interm_fp32 ? at::empty({T, I}, x.options()) : u;
    at::Tensor gram;
    for (size_t j = 0; j < E; ++j)
    {
        if (down_H[j].has_value())
        {
            gram = at::empty({I, I}, x.options().dtype(at::kFloat));
            break;
        }
    }

    // Reused FP16 weight scratch buffers when weights stay packed (MXFP4/FP8). Zero-initialized once so
    // any padded border stays zero across experts while dequant_blocks overwrites the active region.
    at::Tensor w_ug_scratch = packed_ug ? at::zeros({in_f, I}, x.options()) : at::Tensor();
    at::Tensor w_down_scratch = (has_routed_out && packed_down)
        ? at::zeros({I, routed_out->size(1)}, x.options()) : at::Tensor();

    int64_t max_r = 0;
    if (has_routed)
        for (size_t j = 0; j < E; ++j)
            if (r_counts[j] > max_r) max_r = r_counts[j];

    at::Tensor a_r_buf = (has_routed_out && max_r > 0) ? at::empty({max_r, I}, x.options()) : at::Tensor();
    at::Tensor y_r_buf = (has_routed_out && max_r > 0)
        ? at::empty({max_r, routed_out->size(1)}, x.options().dtype(at::kFloat)) : at::Tensor();
    at::Tensor x_r_buf;
    at::Tensor u_r_buf;
    at::Tensor g_r_buf;

    auto run_linear = [&](const at::Tensor& inp, const at::Tensor& w, const c10::optional<at::Tensor>& bias, at::Tensor& out)
    {
        if (inp.dtype() == out.dtype())
            at::matmul_out(out, inp, w);
        else
            hgemm(inp, w, out);
        if (bias.has_value())
            add(out, *bias, out);
    };

    auto run_up = [&](size_t j, const at::Tensor& inp, at::Tensor& out)
    {
        if (packed_ug)
        {
            dequant_blocks(up_packed[j], up_scales[j], w_ug_scratch,
                           up_meta[0], up_gs, 0, up_meta[1] != 0, up_meta[2], up_meta[3]);
            run_linear(inp, w_ug_scratch, up_biases[j], out);
        }
        else
        {
            ups[j]->run(inp, out);
        }
    };

    auto run_gate = [&](size_t j, const at::Tensor& inp, at::Tensor& out)
    {
        if (packed_ug)
        {
            dequant_blocks(gate_packed[j], gate_scales[j], w_ug_scratch,
                           up_meta[0], up_gs, 0, up_meta[1] != 0, up_meta[2], up_meta[3]);
            run_linear(inp, w_ug_scratch, gate_biases[j], out);
        }
        else
        {
            gates[j]->run(inp, out);
        }
    };

    auto run_down = [&](size_t j, const at::Tensor& inp, at::Tensor& out)
    {
        if (packed_down)
        {
            dequant_blocks(down_packed[j], down_scales[j], w_down_scratch,
                           down_meta[0], down_gs, 0, down_meta[1] != 0, down_meta[2], down_meta[3]);
            run_linear(inp, w_down_scratch, down_biases[j], out);
        }
        else
        {
            downs[j]->run(inp, out);
        }
    };

    auto run_act = [&](const at::Tensor& g_in, const at::Tensor& u_in, at::Tensor& a_out)
    {
        switch (act_id)
        {
            case 0: silu_mul(g_in, u_in, a_out, act_limit); break;
            case 1: gelu_mul(g_in, u_in, a_out, act_limit); break;
            case 2: relu2_mul(g_in, u_in, a_out, act_limit); break;
            case 3: silu_oai_mul(g_in, u_in, a_out, act_limit); break;
            case 4: softcap_swiglu_mul(g_in, u_in, a_out, act_limit, act_limit2); break;
            case 5: relu_mul(u_in, u_in, a_out, act_limit); break;
            case 6: clamped_relu2_mul(u_in, u_in, a_out, act_limit); break;
            default: TORCH_CHECK(false, "moe_capture_experts: unsupported act_id");
        }
    };

    int64_t r_off = 0;
    for (size_t j = 0; j < E; ++j)
    {
        const bool need_H = down_H[j].has_value();
        const bool need_inf = down_inf_nan[j].has_value();
        const bool need_full = need_H || need_inf;
        const int64_t cnt = has_routed ? r_counts[j] : 0;

        if (!need_full)
        {
            // Non-captured expert on pass 0 of a multi-pass latent MoE: only compute the routed rows
            if (cnt > 0 && (has_routed_out || has_u_routed || has_g_routed))
            {
                if (!x_r_buf.defined())
                {
                    x_r_buf = at::empty({max_r, in_f}, x.options());
                    u_r_buf = at::empty({max_r, I}, interm_opts);
                    if (gated) g_r_buf = at::empty({max_r, I}, interm_opts);
                }
                at::Tensor rt = tok_all->narrow(0, r_off, cnt);
                at::Tensor x_r = x_r_buf.narrow(0, 0, cnt);
                at::Tensor u_r = u_r_buf.narrow(0, 0, cnt);
                at::index_select_out(x_r, x, 0, rt);
                run_up(j, x_r, u_r);
                if (has_u_routed) u_routed->narrow(0, r_off, cnt).copy_(u_r);
                at::Tensor g_r;
                if (gated)
                {
                    g_r = g_r_buf.narrow(0, 0, cnt);
                    run_gate(j, x_r, g_r);
                    if (has_g_routed) g_routed->narrow(0, r_off, cnt).copy_(g_r);
                }
                if (has_routed_out)
                {
                    at::Tensor a_r = a_r_buf.narrow(0, 0, cnt);
                    run_act(g_r, u_r, a_r);
                    at::Tensor y_r = y_r_buf.narrow(0, 0, cnt);
                    run_down(j, a_r, y_r);
                    y_r.mul_(routed_w_all->narrow(0, r_off, cnt).unsqueeze(1));
                    routed_out->index_add_(0, rt, y_r);
                }
            }
            r_off += cnt;
            continue;
        }

        run_up(j, x, u);
        if (gated) run_gate(j, x, g);

        if (cnt > 0 && (has_u_routed || has_g_routed))
        {
            at::Tensor rt = tok_all->narrow(0, r_off, cnt);
            if (has_u_routed)
            {
                at::Tensor ur_s = u_routed->narrow(0, r_off, cnt);
                at::index_select_out(ur_s, u, 0, rt);
            }
            if (has_g_routed)
            {
                at::Tensor gr_s = g_routed->narrow(0, r_off, cnt);
                at::index_select_out(gr_s, g, 0, rt);
            }
        }

        run_act(g, u, a);

        // Extract routed activations before count_inf_nan_rows zeroes non-finite rows in-place for SYRK
        if (has_routed_out && cnt > 0)
        {
            at::Tensor rt = tok_all->narrow(0, r_off, cnt);
            at::Tensor a_r = a_r_buf.narrow(0, 0, cnt);
            at::index_select_out(a_r, a, 0, rt);
            at::Tensor y_r = y_r_buf.narrow(0, 0, cnt);
            run_down(j, a_r, y_r);
            y_r.mul_(routed_w_all->narrow(0, r_off, cnt).unsqueeze(1));
            routed_out->index_add_(0, rt, y_r);
        }

        if (need_inf)
        {
            count_inf_nan_rows(
                a,
                *down_inf_nan[j],
                c10::nullopt,
                need_H ? c10::optional<at::Tensor>(down_bad_rows.narrow(0, (int64_t) j, 1)) : c10::nullopt,
                need_H
            );
            if (need_H)
                syrk_packed_add(*down_H[j], a, gram);
        }

        r_off += cnt;
    }
}
