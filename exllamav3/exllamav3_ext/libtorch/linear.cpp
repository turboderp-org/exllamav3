#include <Python.h>
#include "linear.h"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include "../util.h"
#include "../hgemm.cuh"
#include "../quant/exl3_gemm.cuh"
#include "../add.cuh"
#include "../lora.cuh"

void BC_LinearFP16::run_gr(const at::Tensor& x, at::Tensor& y, Graph* graph)
{
    if (x.dtype() == y.dtype() && !graph)
        at::matmul_out(y, x, weight);
    else
        hgemm_gr(x, weight, y, graph);

    if (bias)
        add_gr(y, bias.value(), y, graph);
}

void BC_LinearFP16::run(const at::Tensor& x, at::Tensor& y)
{
    run_gr(x, y, nullptr);
}

//void BC_LinearFP16::run_cublas(const at::Tensor& x, at::Tensor& y)
//{
//    hgemm(x, weight, y);
//    if (bias)
//        y.add_(bias.value());
//}

void BC_LinearEXL3::run_gr(const at::Tensor& x, at::Tensor& y, Graph* graph)
{
    if (x.numel() == x.size(-1))
    {
        exl3_gemm_gr(x, trellis, y, suh, xh, svh, -1, mcg, mul1, 0, graph);
    }
    else
    {
        TORCH_CHECK(!graph || graph->disabled, "BC_LinearEXL3 invoked with graph and bsz > 1");
        at::Tensor xh_ = at::empty_like(x);
        exl3_gemm(x, trellis, y, suh, xh_, svh, -1, mcg, mul1, 0);
    }

    if (bias)
        add_gr(y, bias.value(), y, graph);
}

void BC_LinearEXL3::run(const at::Tensor& x, at::Tensor& y)
{
    run_gr(x, y, nullptr);
}

at::Tensor BC_LinearEXL3::run_alloc(const at::Tensor& x, int64_t out_features, bool output_fp32)
{
    std::vector<int64_t> out_shape = x.sizes().vec();
    out_shape.back() = out_features;

    at::Tensor y = at::empty(
        out_shape,
        x.options().dtype(output_fp32 ? at::kFloat : at::kHalf)
    );
    if (out_features == 0) return y;

    at::Tensor x_flat = x.view({-1, x.size(-1)});
    at::Tensor y_flat = y.view({-1, out_features});
    run(x_flat, y_flat);
    return y;
}

void BC_LoRA::set(c10::optional<at::Tensor> a_, c10::optional<at::Tensor> b_, int64_t K, int64_t N, const at::Device& device)
{
    TORCH_CHECK(a_.has_value() == b_.has_value(), "BC_LoRA::set: A and B must be given together");
    if (!a_ && !a) return;

    if (a_)
    {
        const at::Tensor& av = a_.value();
        const at::Tensor& bv = b_.value();
        TORCH_CHECK_DTYPE(av, kHalf);
        TORCH_CHECK_DTYPE(bv, kHalf);
        TORCH_CHECK_DIM(av, 2);
        TORCH_CHECK_DIM(bv, 2);
        TORCH_CHECK(av.is_contiguous() && bv.is_contiguous(), "BC_LoRA::set: A and B must be contiguous");
        TORCH_CHECK(av.device() == device && bv.device() == device, "BC_LoRA::set: A and B must be on the weight's device");
        TORCH_CHECK(av.size(0) == bv.size(0) && av.size(0) > 0, "BC_LoRA::set: A (R, K) and B (R, N) ranks differ");
        // The python Linear pads to 128 columns, the trellis to 16: A and B may be wider than the stored weight
        // (the kernels read only the first K / N columns), never narrower
        TORCH_CHECK(av.size(1) >= K, "BC_LoRA::set: A is narrower than the linear's in_features");
        TORCH_CHECK(bv.size(1) >= N, "BC_LoRA::set: B is narrower than the linear's out_features");
    }

    // Release any previous scratch; gr() allocates on the first eager warmup run so non-graphed
    // linears (routed MoE experts, lm_head) never hold unused scratch memory
    t = at::Tensor();
    t_h = at::Tensor();
    barrier = at::Tensor();
    a = std::move(a_);
    b = std::move(b_);
    Graph::bump_structure_epoch();
}

void BC_LoRA::gr(const at::Tensor& x, at::Tensor& y, Graph* graph)
{
    if (!a) return;
    TORCH_CHECK(x.numel() / x.size(-1) <= MAX_ROWS, "BC_LoRA::gr: too many rows for the LoRA scratch");
    if (!t.defined())
    {
        TORCH_CHECK(!graph, "BC_LoRA::gr: scratch must be allocated on an eager run before graph capture");
        const int64_t R = a->size(0);
        const int64_t R_blocks = (R + 15) / 16;
        const int64_t R_pad = R_blocks * 16;
        const int64_t t_elems = std::max<int64_t>(16LL * 32 * R_pad, (int64_t) MAX_ROWS * R_pad);
        t = at::empty({t_elems}, a->options().dtype(at::kFloat));
        t_h = at::empty({MAX_ROWS, R}, a->options().dtype(at::kHalf));
        barrier = at::zeros({2 + (MAX_ROWS / 16) * R_blocks}, a->options().dtype(at::kInt));
    }
    lora_fused_gr(x, a.value(), b.value(), y, t, t_h, barrier, graph);
}
