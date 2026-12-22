#pragma once

#include <ATen/Tensor.h>
#include <vector>
#include <pybind11/pybind11.h>
namespace py = pybind11;

#include "../graph.cuh"
#include "../quant/coop_autotune.cuh"

// Runtime LoRA delta attached to a linear: y += (x @ A) @ B on top of the base product, emitted by
// gr() right after the GEMM of a captured decode block (single-launch fused tensor-core kernel on
// SM80+ when m > 8 || R > 32, scalar two-launch fallback otherwise). A is stored transposed, (R, K)
// with K the linear's (padded) in_features; B is (R, N) with the alpha/r scale folded in; several
// adapters on one linear are stacked along R. Scratch holds the split-K fp32 partials (also reused
// on the scalar path), fp16 rank intermediate, and sense-reversing barrier + done counters, sized
// for up to MAX_ROWS tokens (BC_Attention::MAX_BSZ * MAX_QLEN). The linears' run_gr() stays
// adapter-free: the python Linear.forward applies the adapter on that path, graph owners call
// lora_gr() explicitly per projection and lora_args() to patch its sites at replay. Owned by
// BC_LinearEXL3 and BC_LinearFP16, which forward to it
struct BC_LoRA
{
    static constexpr int MAX_ROWS = 128;
    c10::optional<at::Tensor> a;
    c10::optional<at::Tensor> b;
    at::Tensor t;
    at::Tensor t_h;
    at::Tensor barrier;

    // Attach (both given) or detach (both nullopt); K and N are the owner's padded in/out widths.
    // Bumps the graph structure epoch so every captured graph re-records on its next run. The
    // rank intermediate t is allocated lazily on the first eager gr() call so non-graphed linears
    // (routed MoE experts, lm_head) never hold unused scratch
    void set(c10::optional<at::Tensor> a_, c10::optional<at::Tensor> b_, int64_t K, int64_t N, const at::Device& device);
    inline bool has() const { return a.has_value(); }
    // y += (x @ A) @ B; no-op without an adapter. x (.., K) half, y (.., N) half or fp32
    void gr(const at::Tensor& x, at::Tensor& y, Graph* graph);
    // The replay patches for gr()'s nodes, in recording order; inline no-op without an adapter
    inline void args(std::vector<PPTR>& params, void* x, void* y) const
    {
        if (!a) return;
        params.emplace_back(GP_lora_x, x);
        params.emplace_back(GP_lora_y, y);
    }
};

struct BC_LinearFP16
{
    at::Tensor weight;       // (K, N) half
    c10::optional<at::Tensor> bias;
    BC_LoRA lora;

    BC_LinearFP16
    (
        at::Tensor _weight,
        c10::optional<at::Tensor> _bias
    ) :
        weight(std::move(_weight)),
        bias(std::move(_bias))
    {
        CoopKernelAutotuner::register_ro_tensor(weight);
    }

    void run_gr(const at::Tensor& x, at::Tensor& y, Graph* graph);
    void run(const at::Tensor& x, at::Tensor& y);
    // void run_cublas(const at::Tensor& x, at::Tensor& y);

    void set_lora(c10::optional<at::Tensor> a, c10::optional<at::Tensor> b)
        { lora.set(std::move(a), std::move(b), weight.size(0), weight.size(1), weight.device()); }
    inline bool has_lora() const { return lora.has(); }
    inline void lora_gr(const at::Tensor& x, at::Tensor& y, Graph* graph) { if (lora.has()) lora.gr(x, y, graph); }
    void run_lora(const at::Tensor& x, at::Tensor& y) { lora.gr(x, y, nullptr); }
    inline void lora_args(std::vector<PPTR>& params, void* x, void* y) const { lora.args(params, x, y); }
};

struct BC_LinearEXL3
{
    at::Tensor trellis;
    at::Tensor suh;
    at::Tensor svh;
    float K;                      // bitrate, integer or half-integer (see quant/bits_k.cuh)
    c10::optional<at::Tensor> bias;
    bool mcg;
    bool mul1;
    at::Tensor xh;

    // Runtime LoRA (see BC_LoRA)
    BC_LoRA lora;

    BC_LinearEXL3
    (
        at::Tensor _trellis,
        at::Tensor _suh,
        at::Tensor _svh,
        float _K,
        c10::optional<at::Tensor> _bias,
        bool _mcg,
        bool _mul1,
        at::Tensor _xh
    ) :
        trellis(std::move(_trellis)),
        suh(std::move(_suh)),
        svh(std::move(_svh)),
        K(_K),
        bias(std::move(_bias)),
        mcg(_mcg),
        mul1(_mul1),
        xh(std::move(_xh))
    {
        CoopKernelAutotuner::register_ro_tensor(trellis);
    }

    void run_gr(const at::Tensor& x, at::Tensor& y, Graph* graph);
    void run(const at::Tensor& x, at::Tensor& y);
    at::Tensor run_alloc(const at::Tensor& x, int64_t out_features, bool output_fp32);

    void set_lora(c10::optional<at::Tensor> a, c10::optional<at::Tensor> b)
        { lora.set(std::move(a), std::move(b), trellis.size(0) * 16, trellis.size(1) * 16, trellis.device()); }
    inline bool has_lora() const { return lora.has(); }
    inline void lora_gr(const at::Tensor& x, at::Tensor& y, Graph* graph) { if (lora.has()) lora.gr(x, y, graph); }
    void run_lora(const at::Tensor& x, at::Tensor& y) { lora.gr(x, y, nullptr); }
    inline void lora_args(std::vector<PPTR>& params, void* x, void* y) const { lora.args(params, x, y); }
};
