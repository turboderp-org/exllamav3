// Pure-C++ host launcher for RMSNorm and Gated RMSNorm.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/norm_rope.cuh.

#include "norm.cuh"
#include "graph.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdio>
#include <memory>
#include <string>

#include "util.h"
#include "rtc_kernel.h"

namespace {

constexpr int NORM_MAX_THREADS = 1024;
constexpr int RES_NONE = 0;
constexpr int RES_POST = 1;
constexpr int RES_IN = 2;

void rms_norm_impl
(
    at::Tensor x,
    c10::optional<at::Tensor> w,
    at::Tensor y,
    c10::optional<at::Tensor> r,
    float epsilon,
    float constant_bias,
    float constant_scale,
    bool span_heads,
    int res_mode,
    Graph* graph = nullptr,
    int w_groups = 1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    if (span_heads)
    {
        x = x.flatten(-2);
        y = y.flatten(-2);
    }

    TORCH_CHECK_DIV(x, -1, 4);
    TORCH_CHECK_SHAPES_FULL(x, y);
    TORCH_CHECK(w_groups == 1 || !span_heads, "rms_norm: w_groups and span_heads are exclusive");
    TORCH_CHECK(w_groups >= 1, "rms_norm: w_groups must be positive");

    auto tx = x.scalar_type();
    auto tw = at::kHalf;
    auto ty = y.scalar_type();

    const void* w_ptr = OPTPTR(w);
    if (w.has_value())
    {
        if (w_groups == 1)
        {
            TORCH_CHECK_SHAPES(x, -1, w.value(), 0, 1);
        }
        else
        {
            TORCH_CHECK(w.value().numel() == (int64_t) w_groups * x.size(-1),
                        "rms_norm: w must have w_groups * dim elements");
        }
        tw = w.value().scalar_type();
    }

    void* r_ptr = OPTPTR(r);
    if (res_mode == RES_IN)
    {
        TORCH_CHECK(r.has_value(), "rms_norm: res_mode RES_IN requires residual tensor");
        TORCH_CHECK_SHAPES_FULL(x, r.value());
    }

    int rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= (int) x.size(i);
    int dim = (int) x.size(-1);
    TORCH_CHECK(dim > 0, "rms_norm: norm over an empty dimension");

    auto tr = res_mode == RES_IN ? r.value().scalar_type() : tx;

    bool x_ok = (tx == at::kHalf || tx == at::kFloat);
    bool w_ok = (tw == at::kHalf || tw == at::kBFloat16);
    bool y_ok = (res_mode == RES_IN) ? (ty == at::kHalf) : (ty == at::kHalf || ty == at::kFloat);
    bool r_ok = (tr == at::kHalf || tr == at::kFloat);
    TORCH_CHECK(x_ok && w_ok && y_ok && r_ok, "rms_norm: Invalid datatypes for input/output");

    if (!rows) return;

    int threads = MIN(NORM_MAX_THREADS, CEIL_DIVIDE(dim / 4, 32) * 32);
    int tx_f32 = tx == at::kFloat ? 1 : 0;
    int ty_f32 = ty == at::kFloat ? 1 : 0;
    int tw_bf16 = tw == at::kBFloat16 ? 1 : 0;
    int tr_f16 = tr == at::kHalf ? 1 : 0;

    char key[80];
    snprintf(key, sizeof(key), "norm_rms_m%d_x%d_y%d_w%d_r%d_t%d",
             res_mode, tx_f32, ty_f32, tw_bf16, tr_f16, threads);
    auto k = rtc_get_or_compile(
        x.get_device(),
        key,
        {"rtc_kernels/norm_rope.cuh"},
        "rms_norm_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_RES_MODE",  std::to_string(res_mode)},
            {"K_TX_FP32",   std::to_string(tx_f32)},
            {"K_TY_FP32",   std::to_string(ty_f32)},
            {"K_TW_BF16",   std::to_string(tw_bf16)},
            {"K_TR_FP16",   std::to_string(tr_f16)},
        },
        {},
        threads, 1, 1,
        0
    );

    const void* x_p = x.data_ptr();
    void* y_p = y.data_ptr();
    void* args[] = { &x_p, &w_ptr, &y_p, &r_ptr, &epsilon, &rows, &dim, &constant_bias, &constant_scale, &w_groups };
    k->launch(rows, 1, 1, args, stream);
}

}  // namespace

void rms_norm_gr
(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& w,
    at::Tensor& y,
    float epsilon,
    float constant_bias,
    float constant_scale,
    bool span_heads,
    Graph* graph
)
{
    c10::optional<at::Tensor> no_r = {};
    rms_norm_impl(x, w, y, no_r, epsilon, constant_bias, constant_scale, span_heads, RES_NONE, graph);
}

void rms_norm
(
    at::Tensor x,
    c10::optional<at::Tensor> w,
    at::Tensor y,
    float epsilon,
    float constant_bias,
    float constant_scale,
    bool span_heads,
    bool add_residual,
    int w_groups
)
{
    rms_norm_impl(x, w, y, {}, epsilon, constant_bias, constant_scale, span_heads,
                  add_residual ? RES_POST : RES_NONE, nullptr, w_groups);
}

void rms_norm_gr
(
    at::Tensor x,
    c10::optional<at::Tensor> w,
    at::Tensor y,
    float epsilon,
    float constant_bias,
    float constant_scale,
    Graph* graph
)
{
    rms_norm_impl(x, w, y, {}, epsilon, constant_bias, constant_scale, false, RES_NONE, graph);
}

void rms_norm_res_in
(
    at::Tensor x,
    c10::optional<at::Tensor> w,
    at::Tensor y,
    at::Tensor r,
    float epsilon,
    float constant_bias,
    float constant_scale
)
{
    rms_norm_impl(x, w, y, r, epsilon, constant_bias, constant_scale, false, RES_IN);
}

void gated_rms_norm_gr
(
    at::Tensor x,
    at::Tensor w,
    at::Tensor y,
    at::Tensor g,
    float epsilon,
    float constant_bias,
    Graph* graph,
    int w_groups,
    bool gate_first,
    int gate_act
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIV(x, -1, 4);
    TORCH_CHECK(w_groups >= 1, "gated_rms_norm: w_groups must be positive");
    if (w_groups == 1)
    {
        TORCH_CHECK_SHAPES(x, -1, w, 0, 1);
    }
    else
    {
        TORCH_CHECK(w.numel() == (int64_t) w_groups * x.size(-1),
                    "gated_rms_norm: w must have w_groups * dim elements");
    }
    TORCH_CHECK_SHAPES_FULL(x, g);
    TORCH_CHECK_NUMEL(y, x);
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.is_contiguous() && g.is_contiguous(),
                "gated_rms_norm: x, w, y and g must be contiguous");

    int rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= (int) x.size(i);
    int dim = (int) x.size(-1);
    TORCH_CHECK(dim > 0, "gated_rms_norm: norm over an empty dimension");

    auto tx = x.dtype();
    auto tw = w.dtype();
    auto ty = y.dtype();
    auto tg = g.dtype();
    bool ok = (tx == at::kBFloat16) &&
              (tw == at::kFloat || tw == at::kBFloat16) &&
              (ty == at::kHalf  || ty == at::kFloat) &&
              (tg == at::kBFloat16 || tg == at::kFloat);
    TORCH_CHECK(ok, "gated_rms_norm: Invalid datatypes for input/output");

    if (!rows) return;

    int threads = (dim <= 256) ? 32 : NORM_MAX_THREADS;
    int ty_f32 = ty == at::kFloat ? 1 : 0;
    int tw_bf16 = tw == at::kBFloat16 ? 1 : 0;
    int tg_f32 = tg == at::kFloat ? 1 : 0;

    char key[64];
    snprintf(key, sizeof(key), "norm_grms_y%d_w%d_g%d_t%d", ty_f32, tw_bf16, tg_f32, threads);
    auto k = rtc_get_or_compile(
        x.get_device(),
        key,
        {"rtc_kernels/norm_rope.cuh"},
        "gated_rms_norm_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_TY_FP32",   std::to_string(ty_f32)},
            {"K_TW_BF16",   std::to_string(tw_bf16)},
            {"K_TG_FP32",   std::to_string(tg_f32)},
            {"K_THREADS",   std::to_string(threads)},
        },
        {},
        threads, 1, 1,
        0
    );

    const void* x_p = x.data_ptr();
    const void* w_p = w.data_ptr();
    void* y_p = y.data_ptr();
    const void* g_p = g.data_ptr();
    int gf = gate_first ? 1 : 0;
    void* args[] = { &x_p, &w_p, &y_p, &g_p, &epsilon, &rows, &dim, &constant_bias, &w_groups, &gf, &gate_act };
    k->launch(rows, 1, 1, args, stream);
}

void gated_rms_norm
(
    at::Tensor x,
    at::Tensor w,
    at::Tensor y,
    at::Tensor g,
    float epsilon,
    float constant_bias,
    int w_groups,
    bool gate_first,
    int gate_act
)
{
    gated_rms_norm_gr(x, w, y, g, epsilon, constant_bias, nullptr, w_groups, gate_first, gate_act);
}
