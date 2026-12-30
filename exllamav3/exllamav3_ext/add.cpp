// Pure-C++ host launcher for elementwise add, strided copy2d, and MoE bias add kernels.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/add_act.cuh.

#include "add.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "util.h"
#include "rtc_kernel.h"

namespace {

constexpr int ADD_THREADS = 1024;
constexpr int C2D_THREADS = 256;

}  // namespace

void add_gr
(
    const at::Tensor& x,
    const at::Tensor& y,
    at::Tensor& z,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    uint64_t numel_x = (uint64_t) x.numel();
    uint64_t numel_y = (uint64_t) y.numel();
    if (numel_y != numel_x)
    {
        TORCH_CHECK(numel_y > 0, "Tensor shape mismatch (empty y cannot broadcast to x)");
        TORCH_CHECK(numel_y < numel_x || numel_x == 0, "Tensor shape mismatch (y > x)");
        TORCH_CHECK(numel_x % numel_y == 0, "Tensor shape mismatch (y must divide x)");
    }
    TORCH_CHECK((uint64_t) z.numel() == numel_x, "Tensor shape mismatch (z must match x)");
    TORCH_CHECK_FLOAT_HALF(x);
    TORCH_CHECK_FLOAT_HALF(y);
    TORCH_CHECK_FLOAT_HALF(z);
    if (!numel_x) return;

    int tx = x.dtype() == at::kFloat ? 1 : 0;
    int ty = y.dtype() == at::kFloat ? 1 : 0;
    int tz = z.dtype() == at::kFloat ? 1 : 0;

    char key[48];
    snprintf(key, sizeof(key), "el_add_%d%d%d", tx, ty, tz);
    auto k = rtc_get_or_compile(
        x.get_device(),
        key,
        {"rtc_kernels/add_act.cuh"},
        "add_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_TX",        std::to_string(tx)},
            {"K_TY",        std::to_string(ty)},
            {"K_TZ",        std::to_string(tz)},
        },
        {},
        ADD_THREADS, 1, 1,
        0
    );

    const void* x_p = x.data_ptr();
    const void* y_p = y.data_ptr();
    void* z_p = z.data_ptr();
    void* args[] = { &x_p, &y_p, &z_p, &numel_x, &numel_y };
    int blocks = (int) CEIL_DIVIDE(numel_x, (uint64_t) ADD_THREADS);
    k->launch(blocks, 1, 1, args, stream);

    if (graph)
    {
        void* kh = k->handle();
        graph->record_param(kh, GP_add_x, 0);
        graph->record_param(kh, GP_add_y, 1);
        graph->record_param(kh, GP_add_z, 2);
        graph->record_param(kh, GP_end, 0);
    }
}

void add
(
    const at::Tensor& x,
    const at::Tensor& y,
    at::Tensor& z
)
{
    add_gr(x, y, z, nullptr);
}

void copy2d_gr
(
    const at::Tensor& src,
    at::Tensor& dst,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(src.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(src.dim() == 2 && dst.dim() == 2, "copy2d: tensors must be 2D");
    TORCH_CHECK(src.size(0) == dst.size(0), "copy2d: row count mismatch");
    TORCH_CHECK(src.dtype() == dst.dtype(), "copy2d: dtype mismatch");
    TORCH_CHECK(src.dtype() == at::kHalf || src.dtype() == at::kFloat, "copy2d: unsupported dtype");
    int rows = (int) src.size(0);
    int width = (int) MIN(src.size(1), dst.size(1));
    if (!rows || !width) return;

    bool fp32 = src.dtype() == at::kFloat;
    auto k = rtc_get_or_compile(
        src.get_device(),
        fp32 ? "el_copy2d_f32" : "el_copy2d_f16",
        {"rtc_kernels/add_act.cuh"},
        "copy2d_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_FP32",      fp32 ? "1" : "0"},
        },
        {},
        C2D_THREADS, 1, 1,
        0
    );

    const void* src_p = src.data_ptr();
    void* dst_p = dst.data_ptr();
    int src_stride = (int) src.stride(0);
    int dst_stride = (int) dst.stride(0);
    void* args[] = { &src_p, &dst_p, &src_stride, &dst_stride, &width };
    k->launch(CEIL_DIVIDE(width, C2D_THREADS), rows, 1, args, stream);

    if (graph)
    {
        void* kh = k->handle();
        graph->record_param(kh, GP_copy2d_src, 0);
        graph->record_param(kh, GP_copy2d_dst, 1);
        graph->record_param(kh, GP_end, 0);
    }
}

void moe_bias_add_gr
(
    at::Tensor& interm,
    const at::Tensor& bias_ptrs,
    const at::Tensor& sel,
    int min_expert,
    int max_expert,
    Graph* graph,
    int num_tokens
)
{
    const at::cuda::OptionalCUDAGuard device_guard(interm.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(interm, kHalf);
    TORCH_CHECK_DTYPE(sel, kLong);
    int num_sel = (int) sel.numel();
    int width = (int) interm.size(-1);
    int stride = (int) interm.stride(0);
    if (!num_sel || !width) return;

    auto k = rtc_get_or_compile(
        interm.get_device(),
        "el_moe_bias_add",
        {"rtc_kernels/add_act.cuh"},
        "moe_bias_add_rtc",
        {{"KERNEL_KIND", "2"}},
        {},
        C2D_THREADS, 1, 1,
        0
    );

    void* interm_p = interm.data_ptr();
    const void* bp_p = bias_ptrs.data_ptr();
    const void* sel_p = sel.data_ptr();
    int packed = num_tokens == 1 ? 1 : 0;
    void* args[] = { &interm_p, &bp_p, &sel_p, &stride, &width, &min_expert, &max_expert, &packed };
    k->launch(CEIL_DIVIDE(width, C2D_THREADS), num_sel, 1, args, stream);

    if (graph)
    {
        void* kh = k->handle();
        graph->record_param(kh, GP_moe_bias_add_sel, 2);
        graph->record_param(kh, GP_end, 0);
    }
}

void moe_bias_add_weighted_gr
(
    at::Tensor& out,
    const at::Tensor& bias_ptrs,
    const at::Tensor& sel,
    const at::Tensor& weights,
    int min_expert,
    int max_expert,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(out.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK_DTYPE(weights, kHalf);
    int num_tokens = (int) sel.size(0);
    int num_sel = (int) sel.size(-1);
    int width = (int) out.size(-1);
    int out_stride = (int) out.stride(0);
    if (!num_tokens || !width) return;

    auto k = rtc_get_or_compile(
        out.get_device(),
        "el_moe_bias_add_weighted",
        {"rtc_kernels/add_act.cuh"},
        "moe_bias_add_weighted_rtc",
        {{"KERNEL_KIND", "3"}},
        {},
        C2D_THREADS, 1, 1,
        0
    );

    void* out_p = out.data_ptr();
    const void* bp_p = bias_ptrs.data_ptr();
    const void* sel_p = sel.data_ptr();
    const void* w_p = weights.data_ptr();
    void* args[] = { &out_p, &bp_p, &sel_p, &w_p, &num_sel, &width, &min_expert, &max_expert, &out_stride };
    k->launch(CEIL_DIVIDE(width, C2D_THREADS), num_tokens, 1, args, stream);

    if (graph)
    {
        void* kh = k->handle();
        graph->record_param(kh, GP_moe_bias_add_weighted_sel, 2);
        graph->record_param(kh, GP_moe_bias_add_weighted_weights, 3);
        graph->record_param(kh, GP_end, 0);
    }
}
