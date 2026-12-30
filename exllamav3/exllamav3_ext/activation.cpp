// Pure-C++ host launcher for gated activations, xIELU, sigmoid/softplus gates, and deinterleave_qg.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/add_act.cuh.

#include "activation.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "util.h"
#include "rtc_kernel.h"

namespace {

constexpr int ACT_THREADS = 256;
constexpr int ACT_THREADS_P = 1024;

constexpr int ACT_SILU          = 0;
constexpr int ACT_GELU          = 1;
constexpr int ACT_RELU2         = 2;
constexpr int ACT_SILU_OAI      = 3;
constexpr int ACT_RELU          = 4;
constexpr int ACT_CLAMPED_RELU2 = 5;

void act_mul_check
(
    const at::Tensor& x,
    const at::Tensor& y,
    const at::Tensor& z
)
{
    TORCH_CHECK_NUMEL(y, x);
    TORCH_CHECK_NUMEL(z, x);
    TORCH_CHECK(x.numel() % 2 == 0, "x.numel() must be even");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && z.is_contiguous(), "x, y and z must be contiguous");
    TORCH_CHECK(((uintptr_t) x.data_ptr()) % (2 * x.element_size()) == 0 &&
                ((uintptr_t) y.data_ptr()) % (2 * y.element_size()) == 0 &&
                ((uintptr_t) z.data_ptr()) % (2 * z.element_size()) == 0, "x, y and z must be aligned to element pairs");
    TORCH_CHECK(x.is_cuda() && y.device() == x.device() && z.device() == x.device(), "x, y and z must be on the same CUDA device");
}

void act_mul_launch
(
    int act_type,
    const at::Tensor& x,
    const at::Tensor& y,
    at::Tensor& z,
    float act_limit,
    int gp_x, int gp_y, int gp_z,
    Graph* graph
)
{
    act_mul_check(x, y, z);

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    bool float_input = x.dtype() == at::kFloat;
    if (float_input)
    {
        TORCH_CHECK_DTYPE(y, kFloat);
    }
    else
    {
        TORCH_CHECK_DTYPE(x, kHalf);
        TORCH_CHECK_DTYPE(y, kHalf);
    }
    TORCH_CHECK_DTYPE(z, kHalf);

    uint64_t numel = (uint64_t) x.numel();
    if (!numel) return;

    char key[48];
    snprintf(key, sizeof(key), "el_actmul_a%d_f%d", act_type, float_input ? 1 : 0);
    auto k = rtc_get_or_compile(
        x.get_device(),
        key,
        {"rtc_kernels/add_act.cuh"},
        "act_mul_rtc",
        {
            {"KERNEL_KIND", "4"},
            {"K_ACT",       std::to_string(act_type)},
            {"K_FP32",      float_input ? "1" : "0"},
        },
        {},
        ACT_THREADS, 1, 1,
        0
    );

    const void* x_p = x.data_ptr();
    const void* y_p = y.data_ptr();
    void* z_p = z.data_ptr();
    void* args[] = { &x_p, &y_p, &z_p, &act_limit, &numel };
    int blocks = (int) CEIL_DIVIDE(numel, (uint64_t) (2 * ACT_THREADS));
    k->launch(blocks, 1, 1, args, stream);

    if (graph)
    {
        void* kh = k->handle();
        graph->record_param(kh, gp_x, 0);
        graph->record_param(kh, gp_y, 1);
        graph->record_param(kh, gp_z, 2);
        graph->record_param(kh, GP_end, 0);
    }
}

}  // namespace

void silu_mul_gr(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit, Graph* graph)
{
    act_mul_launch(ACT_SILU, x, y, z, act_limit, GP_silu_mul_x, GP_silu_mul_y, GP_silu_mul_z, graph);
}
void silu_mul(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit)
{
    silu_mul_gr(x, y, z, act_limit, nullptr);
}

void silu_oai_mul_gr(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit, Graph* graph)
{
    act_mul_launch(ACT_SILU_OAI, x, y, z, act_limit, GP_silu_mul_x, GP_silu_mul_y, GP_silu_mul_z, graph);
}
void silu_oai_mul(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit)
{
    silu_oai_mul_gr(x, y, z, act_limit, nullptr);
}

void gelu_mul_gr(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit, Graph* graph)
{
    act_mul_launch(ACT_GELU, x, y, z, act_limit, GP_gelu_mul_x, GP_gelu_mul_y, GP_gelu_mul_z, graph);
}
void gelu_mul(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit)
{
    gelu_mul_gr(x, y, z, act_limit, nullptr);
}

void relu2_mul_gr(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit, Graph* graph)
{
    act_mul_launch(ACT_RELU2, x, y, z, act_limit, GP_relu2_mul_x, GP_relu2_mul_y, GP_relu2_mul_z, graph);
}
void relu2_mul(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit)
{
    relu2_mul_gr(x, y, z, act_limit, nullptr);
}

void clamped_relu2_mul_gr(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit, Graph* graph)
{
    act_mul_check(x, y, z);
    TORCH_CHECK(act_limit > 0.0f, "clamped_relu2_mul: act_limit must be positive");
    act_mul_launch(ACT_CLAMPED_RELU2, x, y, z, act_limit, GP_relu2_mul_x, GP_relu2_mul_y, GP_relu2_mul_z, graph);
}
void clamped_relu2_mul(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit)
{
    clamped_relu2_mul_gr(x, y, z, act_limit, nullptr);
}

void relu_mul_gr(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit, Graph* graph)
{
    act_mul_launch(ACT_RELU, x, y, z, act_limit, GP_relu_mul_x, GP_relu_mul_y, GP_relu_mul_z, graph);
}
void relu_mul(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float act_limit)
{
    relu_mul_gr(x, y, z, act_limit, nullptr);
}

void softcap_swiglu_mul_gr
(
    const at::Tensor& x,
    const at::Tensor& y,
    at::Tensor& z,
    const float limit_g,
    const float limit_u,
    Graph* graph
)
{
    act_mul_check(x, y, z);
    TORCH_CHECK(limit_g > 0.0f && limit_u > 0.0f, "softcap_swiglu_mul: both limits must be positive");

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    bool float_input = x.dtype() == at::kFloat;
    if (float_input)
    {
        TORCH_CHECK_DTYPE(y, kFloat);
    }
    else
    {
        TORCH_CHECK_DTYPE(x, kHalf);
        TORCH_CHECK_DTYPE(y, kHalf);
    }
    TORCH_CHECK_DTYPE(z, kHalf);

    uint64_t numel = (uint64_t) x.numel();
    if (!numel) return;

    auto k = rtc_get_or_compile(
        x.get_device(),
        float_input ? "el_softcap_swiglu_f32" : "el_softcap_swiglu_f16",
        {"rtc_kernels/add_act.cuh"},
        "softcap_swiglu_rtc",
        {
            {"KERNEL_KIND", "5"},
            {"K_FP32",      float_input ? "1" : "0"},
        },
        {},
        ACT_THREADS, 1, 1,
        0
    );

    const void* x_p = x.data_ptr();
    const void* y_p = y.data_ptr();
    void* z_p = z.data_ptr();
    float lg = limit_g, lu = limit_u;
    void* args[] = { &x_p, &y_p, &z_p, &lg, &lu, &numel };
    k->launch((int) CEIL_DIVIDE(numel, (uint64_t) (2 * ACT_THREADS)), 1, 1, args, stream);

    if (graph)
    {
        void* kh = k->handle();
        graph->record_param(kh, GP_silu_mul_x, 0);
        graph->record_param(kh, GP_silu_mul_y, 1);
        graph->record_param(kh, GP_silu_mul_z, 2);
        graph->record_param(kh, GP_end, 0);
    }
}

void softcap_swiglu_mul(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const float limit_g, const float limit_u)
{
    softcap_swiglu_mul_gr(x, y, z, limit_g, limit_u, nullptr);
}

void xielu_gr
(
    const at::Tensor& x,
    at::Tensor& y,
    const at::Tensor& alpha_p,
    const at::Tensor& alpha_n,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    bool float_input = x.dtype() == at::kFloat;
    if (!float_input) TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK_NUMEL(y, x);
    TORCH_CHECK(x.numel() % 2 == 0, "xielu: x.numel() must be even");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "xielu: x and y must be contiguous");
    TORCH_CHECK(((uintptr_t) x.data_ptr()) % (2 * x.element_size()) == 0 &&
                ((uintptr_t) y.data_ptr()) % (2 * y.element_size()) == 0, "xielu: x and y must be aligned to element pairs");

    auto get_alpha = [&] (const at::Tensor& t)
    {
        TORCH_CHECK(t.device().is_cpu(), "alpha_p and alpha_n must be CPU tensors");
        float v = 0.0f;
        if (t.dtype() == at::kFloat) v = *((const float*) t.data_ptr());
        else if (t.dtype() == at::kHalf) v = static_cast<float>(*((const at::Half*) t.data_ptr()));
        else if (t.dtype() == at::kBFloat16) v = static_cast<float>(*((const at::BFloat16*) t.data_ptr()));
        else TORCH_CHECK(false, "Unsupported dtype for alpha_p or alpha_n");
        return v > 20.0f ? v : std::log1pf(std::expf(v));
    };

    float p = get_alpha(alpha_p);
    float n = get_alpha(alpha_n) + 0.5f;

    uint64_t numel = (uint64_t) x.numel();
    if (!numel && float_input) return;
    TORCH_CHECK(float_input, "xielu not implemented for float16 input dtype");

    auto k = rtc_get_or_compile(
        x.get_device(),
        "el_xielu_f32",
        {"rtc_kernels/add_act.cuh"},
        "xielu_rtc",
        {{"KERNEL_KIND", "6"}},
        {},
        ACT_THREADS, 1, 1,
        0
    );

    const void* x_p = x.data_ptr();
    void* y_p = y.data_ptr();
    void* args[] = { &x_p, &y_p, &numel, &p, &n };
    k->launch((int) CEIL_DIVIDE(numel, (uint64_t) (2 * ACT_THREADS)), 1, 1, args, stream);

    if (graph)
    {
        void* kh = k->handle();
        graph->record_param(kh, GP_xielu_x, 0);
        graph->record_param(kh, GP_xielu_y, 1);
        graph->record_param(kh, GP_end, 0);
    }
}

void xielu(const at::Tensor& x, at::Tensor& y, const at::Tensor& alpha_p, const at::Tensor& alpha_n)
{
    xielu_gr(x, y, alpha_p, alpha_n, nullptr);
}

void add_sigmoid_gate_gr
(
    const at::Tensor& x,
    const at::Tensor& y,
    at::Tensor& z,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK_DTYPE(y, kFloat);
    TORCH_CHECK_DTYPE(z, kFloat);

    uint64_t dim = (uint64_t) x.size(-1);
    int gdim = (int) y.size(-1);
    TORCH_CHECK(gdim == 1, "gate must have size(-1) == 1");
    TORCH_CHECK_NUMEL(z, x);
    TORCH_CHECK((uint64_t) y.numel() * dim == (uint64_t) x.numel(), "add_sigmoid_gate: gate must have one element per row of x");
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && z.is_contiguous(), "add_sigmoid_gate: x, y and z must be contiguous");

    uint64_t numel = (uint64_t) x.numel();
    if (!numel) return;

    auto k = rtc_get_or_compile(
        x.get_device(),
        "el_add_sigmoid_gate",
        {"rtc_kernels/add_act.cuh"},
        "add_sigmoid_gate_rtc",
        {{"KERNEL_KIND", "7"}},
        {},
        ACT_THREADS, 1, 1,
        0
    );

    const void* x_p = x.data_ptr();
    const void* y_p = y.data_ptr();
    void* z_p = z.data_ptr();
    void* args[] = { &x_p, &y_p, &z_p, &numel, &dim };
    k->launch((int) CEIL_DIVIDE(numel, (uint64_t) ACT_THREADS), 1, 1, args, stream);

    if (graph)
    {
        void* kh = k->handle();
        graph->record_param(kh, GP_add_sigmoid_gate_x, 0);
        graph->record_param(kh, GP_add_sigmoid_gate_y, 1);
        graph->record_param(kh, GP_add_sigmoid_gate_z, 2);
        graph->record_param(kh, GP_end, 0);
    }
}

void add_sigmoid_gate(const at::Tensor& x, const at::Tensor& y, at::Tensor& z)
{
    add_sigmoid_gate_gr(x, y, z, nullptr);
}

void mul_sigmoid__gr(at::Tensor& x, const at::Tensor& y, Graph* graph)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK_SHAPES_FULL(x, y);
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(y.is_contiguous(), "y must be contiguous");
    TORCH_CHECK(x.numel() % 2 == 0, "x.numel() must be even");
    TORCH_CHECK(((uintptr_t) x.data_ptr()) % 4 == 0 && ((uintptr_t) y.data_ptr()) % 4 == 0,
                "mul_sigmoid_: x and y must be aligned to element pairs");

    uint64_t numel = (uint64_t) x.numel();
    if (!numel) return;

    auto k = rtc_get_or_compile(
        x.get_device(),
        "el_mul_sigmoid",
        {"rtc_kernels/add_act.cuh"},
        "mul_sigmoid_rtc",
        {{"KERNEL_KIND", "8"}},
        {},
        ACT_THREADS, 1, 1,
        0
    );

    void* x_p = x.data_ptr();
    const void* y_p = y.data_ptr();
    void* args[] = { &x_p, &y_p, &numel };
    k->launch((int) CEIL_DIVIDE(numel, (uint64_t) (2 * ACT_THREADS)), 1, 1, args, stream);
}

void mul_sigmoid_(at::Tensor& x, const at::Tensor& y)
{
    mul_sigmoid__gr(x, y, nullptr);
}

void mul_sigmoid_broadcast__gr(at::Tensor& x, const at::Tensor& y, Graph* graph)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK(x.dim() == 4, "x must be [B, S, H, D]");
    TORCH_CHECK(y.dim() == 3, "y must be [B, S, H]");
    TORCH_CHECK(x.size(0) == y.size(0), "x and y have incompatible shapes");
    TORCH_CHECK(x.size(1) == y.size(1), "x and y have incompatible shapes");
    TORCH_CHECK(x.size(2) == y.size(2), "x and y have incompatible shapes");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(y.is_contiguous(), "y must be contiguous");
    TORCH_CHECK(x.size(3) % 2 == 0, "x.size(3) must be even");
    TORCH_CHECK(((uintptr_t) x.data_ptr()) % 4 == 0, "mul_sigmoid_broadcast_: x must be aligned to element pairs");

    uint64_t numel = (uint64_t) x.numel();
    if (!numel) return;
    uint64_t dim = (uint64_t) x.size(3);

    auto k = rtc_get_or_compile(
        x.get_device(),
        "el_mul_sigmoid_bcast",
        {"rtc_kernels/add_act.cuh"},
        "mul_sigmoid_broadcast_rtc",
        {{"KERNEL_KIND", "9"}},
        {},
        ACT_THREADS, 1, 1,
        0
    );

    void* x_p = x.data_ptr();
    const void* y_p = y.data_ptr();
    void* args[] = { &x_p, &y_p, &numel, &dim };
    k->launch((int) CEIL_DIVIDE(numel, (uint64_t) (2 * ACT_THREADS)), 1, 1, args, stream);
}

void mul_sigmoid_broadcast_(at::Tensor& x, const at::Tensor& y)
{
    mul_sigmoid_broadcast__gr(x, y, nullptr);
}

void mul_softplus_broadcast__gr(at::Tensor& x, const at::Tensor& y, Graph* graph)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK(x.dim() == 4, "x must be [B, S, H, D]");
    TORCH_CHECK(y.dim() == 3, "y must be [B, S, H]");
    TORCH_CHECK(x.size(0) == y.size(0), "x and y have incompatible shapes");
    TORCH_CHECK(x.size(1) == y.size(1), "x and y have incompatible shapes");
    TORCH_CHECK(x.size(2) == y.size(2), "x and y have incompatible shapes");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(y.is_contiguous(), "y must be contiguous");
    TORCH_CHECK(x.size(3) % 2 == 0, "x.size(3) must be even");
    TORCH_CHECK(((uintptr_t) x.data_ptr()) % 4 == 0, "mul_softplus_broadcast_: x must be aligned to element pairs");

    uint64_t numel = (uint64_t) x.numel();
    if (!numel) return;
    uint64_t dim = (uint64_t) x.size(3);

    auto k = rtc_get_or_compile(
        x.get_device(),
        "el_mul_softplus_bcast",
        {"rtc_kernels/add_act.cuh"},
        "mul_softplus_broadcast_rtc",
        {{"KERNEL_KIND", "10"}},
        {},
        ACT_THREADS, 1, 1,
        0
    );

    void* x_p = x.data_ptr();
    const void* y_p = y.data_ptr();
    void* args[] = { &x_p, &y_p, &numel, &dim };
    k->launch((int) CEIL_DIVIDE(numel, (uint64_t) (2 * ACT_THREADS)), 1, 1, args, stream);
}

void mul_softplus_broadcast_(at::Tensor& x, const at::Tensor& y)
{
    mul_softplus_broadcast__gr(x, y, nullptr);
}

void add_sigmoid_gate_proj_gr
(
    const at::Tensor& x,
    const at::Tensor& y,
    at::Tensor& z,
    const at::Tensor& w,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK_DTYPE(z, kFloat);
    TORCH_CHECK_DTYPE(w, kHalf);

    uint64_t dim = (uint64_t) x.size(-1);
    int gdim = (int) w.size(-1);
    TORCH_CHECK(gdim == 1, "gate must have size(-1) == 1");
    TORCH_CHECK_SHAPES(x, -1, w, -2, 1);
    TORCH_CHECK_SHAPES(x, -1, y, -1, 1);
    TORCH_CHECK_NUMEL(y, x);
    TORCH_CHECK_NUMEL(z, x);
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && z.is_contiguous() && w.is_contiguous(),
                "add_sigmoid_gate_proj: x, y, z and w must be contiguous");

    if (!x.numel()) return;
    uint64_t bsz = (uint64_t) x.numel() / dim;

    auto k = rtc_get_or_compile(
        x.get_device(),
        "el_add_sigmoid_proj",
        {"rtc_kernels/add_act.cuh"},
        "add_sigmoid_proj_rtc",
        {{"KERNEL_KIND", "11"}},
        {},
        ACT_THREADS_P, 1, 1,
        0
    );

    const void* x_p = x.data_ptr();
    const void* y_p = y.data_ptr();
    void* z_p = z.data_ptr();
    const void* w_p = w.data_ptr();
    void* args[] = { &x_p, &y_p, &z_p, &w_p, &bsz, &dim };
    k->launch((int) bsz, 1, 1, args, stream);

    if (graph)
    {
        void* kh = k->handle();
        graph->record_param(kh, GP_add_sigmoid_gate_proj_x, 0);
        graph->record_param(kh, GP_add_sigmoid_gate_proj_y, 1);
        graph->record_param(kh, GP_add_sigmoid_gate_proj_z, 2);
        graph->record_param(kh, GP_end, 0);
    }
}

void add_sigmoid_gate_proj(const at::Tensor& x, const at::Tensor& y, at::Tensor& z, const at::Tensor& w)
{
    add_sigmoid_gate_proj_gr(x, y, z, w, nullptr);
}

void deinterleave_qg_gr
(
    const at::Tensor& qg,
    at::Tensor& q,
    at::Tensor& g,
    int head_dim,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(qg.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(qg, kHalf);
    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(g, kHalf);
    TORCH_CHECK(head_dim > 0 && head_dim % 8 == 0, "head_dim must be a positive multiple of 8");
    TORCH_CHECK(qg.is_contiguous() && q.is_contiguous() && g.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK(q.numel() == g.numel() && q.numel() * 2 == qg.numel(), "size mismatch");
    TORCH_CHECK(q.numel() % head_dim == 0, "size mismatch (not a whole number of heads)");
    TORCH_CHECK(((uintptr_t) qg.data_ptr()) % 16 == 0 && ((uintptr_t) q.data_ptr()) % 16 == 0 &&
                ((uintptr_t) g.data_ptr()) % 16 == 0, "deinterleave_qg: tensors must be 16-byte aligned");
    if (!q.numel()) return;

    int hd8 = head_dim / 8;
    uint64_t n8 = (uint64_t) q.numel() / 8;

    auto k = rtc_get_or_compile(
        qg.get_device(),
        "el_deinterleave_qg",
        {"rtc_kernels/add_act.cuh"},
        "deinterleave_qg_rtc",
        {{"KERNEL_KIND", "12"}},
        {},
        ACT_THREADS, 1, 1,
        0
    );

    const void* qg_p = qg.data_ptr();
    void* q_p = q.data_ptr();
    void* g_p = g.data_ptr();
    void* args[] = { &qg_p, &q_p, &g_p, &hd8, &n8 };
    k->launch((int) CEIL_DIVIDE(n8, (uint64_t) ACT_THREADS), 1, 1, args, stream);
}

void deinterleave_qg(const at::Tensor& qg, at::Tensor& q, at::Tensor& g, int head_dim)
{
    deinterleave_qg_gr(qg, q, g, head_dim, nullptr);
}
