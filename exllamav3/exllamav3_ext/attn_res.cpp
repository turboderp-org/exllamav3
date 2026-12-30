// Pure-C++ host launcher for block attention residuals, message gates, head_clip, and row_proj.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/attn_res.cuh.

#include "attn_res.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Functions.h>
#include <cstdint>
#include <cstdio>
#include <string>

#include "util.h"
#include "rtc_kernel.h"

namespace {

constexpr int AR_THREADS = 1024;
constexpr int AR_MIX_THREADS = 256;
constexpr int AR_MAX_SRC = 8;
constexpr int AR_MAX_Q = 4;
constexpr int ARG_THREADS = 256;
constexpr int ARG_SPLIT = 4;
constexpr int ARG_COLS = ARG_THREADS / ARG_SPLIT;
constexpr int ARG_WIDE_ROWS = 256;
constexpr int ARG_FIN_PER = 4;
constexpr int HC_THREADS = 128;
constexpr int HC_MAX_DIM = 128;
constexpr int RP_THREADS = 256;
constexpr int RP_PER = 128;
constexpr int RP_N_PER_BLOCK = RP_THREADS / RP_PER;

struct AttnResMixSrc
{
    int n;
    int slot[AR_MAX_SRC];
};
static_assert(sizeof(AttnResMixSrc) == 36, "AttnResMixSrc layout");

AttnResMixSrc attn_res_mix_src(const std::vector<int>& src_slots, int slots)
{
    TORCH_CHECK(!src_slots.empty() && src_slots.size() <= AR_MAX_SRC, "attn_res_mix: 1 to 8 source slots");
    AttnResMixSrc src;
    src.n = (int) src_slots.size();
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        const int slot = src_slots[j < src.n ? j : 0];
        TORCH_CHECK(slot >= 0 && slot < slots, "attn_res_mix: source slot out of range");
        src.slot[j] = slot;
    }
    return src;
}

int attn_res_mix_set(const at::Tensor& x, const at::Tensor& queries, const at::Tensor& out, int64_t rows)
{
    const int dim = (int) x.size(-1);
    TORCH_CHECK_DTYPE(queries, kFloat);
    TORCH_CHECK(queries.is_contiguous() && out.is_contiguous(), "attn_res_mix: queries and out must be contiguous");
    const int n_q = (int) queries.size(0);
    TORCH_CHECK(queries.dim() == 2 && queries.size(1) == dim && n_q >= 1 && n_q <= AR_MAX_Q, "attn_res_mix: queries must be (1..4, dim)");
    TORCH_CHECK(out.numel() == rows * n_q * dim, "attn_res_mix: out must be (queries, rows, dim)");
    return n_q;
}

}  // namespace

void attn_res_mix
(
    const at::Tensor& x,
    const std::vector<int>& src_slots,
    const at::Tensor& queries,
    const c10::optional<at::Tensor>& norm_w,
    at::Tensor& out,
    float mix_eps,
    float norm_eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK(x.dim() >= 2 && x.is_contiguous(), "attn_res_mix: x must be contiguous (rows.., slots, dim)");
    const int dim = (int) x.size(-1);
    const int slots = (int) x.size(-2);
    const int64_t rows = dim && slots ? x.numel() / ((int64_t) slots * dim) : 0;
    const int n_q = attn_res_mix_set(x, queries, out, rows);
    AttnResMixSrc src = attn_res_mix_src(src_slots, slots);
    int n_w = 0;
    if (norm_w.has_value())
    {
        const at::Tensor& w = norm_w.value();
        TORCH_CHECK_DTYPE(w, kFloat);
        TORCH_CHECK_DTYPE(out, kHalf);
        n_w = (int) w.size(0);
        TORCH_CHECK(w.dim() == 2 && w.size(1) == dim && w.is_contiguous() && (n_w == 1 || n_w == n_q),
                    "attn_res_mix: norm_w must be (1 or queries, dim)");
    }
    else
        TORCH_CHECK_DTYPE(out, kFloat);
    if (!rows) return;

    int k_norm = n_w ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "attn_res_mix_n%d", k_norm);
    auto kern = rtc_get_or_compile(
        x.get_device(),
        key,
        {"rtc_kernels/attn_res.cuh"},
        "attn_res_mix_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_NORM", std::to_string(k_norm)},
        },
        {},
        AR_MIX_THREADS, 1, 1,
        0
    );

    const void* x_ptr = x.data_ptr();
    const void* q0_ptr = queries.data_ptr();
    const void* q1_ptr = nullptr;
    const void* nw_ptr = OPTPTR(norm_w);
    void* out0_ptr = out.data_ptr();
    void* out1_ptr = nullptr;
    void* rms0_ptr = nullptr;
    void* rms1_ptr = nullptr;
    int rows_i = (int) rows;
    int slots_i = slots;
    int dim_i = dim;
    int n_q0 = n_q;

    void* args[] =
    {
        &x_ptr, &q0_ptr, &q1_ptr, &nw_ptr,
        &out0_ptr, &out1_ptr, &rms0_ptr, &rms1_ptr,
        &src, &src, &rows_i, &slots_i, &dim_i, &n_q0, &n_w,
        &mix_eps, &norm_eps
    };
    kern->launch(rows_i, n_q, 1, args, stream);
}

void attn_res_mix2
(
    const at::Tensor& x,
    const std::vector<int>& src_slots0,
    const at::Tensor& queries0,
    at::Tensor& out0,
    const std::vector<int>& src_slots1,
    const at::Tensor& queries1,
    at::Tensor& out1,
    float mix_eps,
    const c10::optional<at::Tensor>& rms0,
    const c10::optional<at::Tensor>& rms1,
    float rms_eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK_DTYPE(out0, kFloat);
    TORCH_CHECK_DTYPE(out1, kFloat);
    TORCH_CHECK(x.dim() >= 2 && x.is_contiguous(), "attn_res_mix: x must be contiguous (rows.., slots, dim)");
    const int dim = (int) x.size(-1);
    const int slots = (int) x.size(-2);
    const int64_t rows = dim && slots ? x.numel() / ((int64_t) slots * dim) : 0;
    int n_q0 = attn_res_mix_set(x, queries0, out0, rows);
    int n_q1 = attn_res_mix_set(x, queries1, out1, rows);
    AttnResMixSrc src0 = attn_res_mix_src(src_slots0, slots);
    AttnResMixSrc src1 = attn_res_mix_src(src_slots1, slots);
    TORCH_CHECK(rms0.has_value() == rms1.has_value(), "attn_res_mix: rms factors for both sets or neither");
    if (rms0.has_value())
    {
        TORCH_CHECK_DTYPE(rms0.value(), kFloat);
        TORCH_CHECK_DTYPE(rms1.value(), kFloat);
        TORCH_CHECK(rms0.value().is_contiguous() && rms0.value().numel() == n_q0 * rows &&
                    rms1.value().is_contiguous() && rms1.value().numel() == n_q1 * rows,
                    "attn_res_mix: rms factors must be (queries, rows)");
    }
    if (!rows) return;

    auto kern = rtc_get_or_compile(
        x.get_device(),
        "attn_res_mix_n0",
        {"rtc_kernels/attn_res.cuh"},
        "attn_res_mix_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_NORM", "0"},
        },
        {},
        AR_MIX_THREADS, 1, 1,
        0
    );

    const void* x_ptr = x.data_ptr();
    const void* q0_ptr = queries0.data_ptr();
    const void* q1_ptr = queries1.data_ptr();
    const void* nw_ptr = nullptr;
    void* out0_ptr = out0.data_ptr();
    void* out1_ptr = out1.data_ptr();
    void* rms0_ptr = OPTPTR(rms0);
    void* rms1_ptr = OPTPTR(rms1);
    int rows_i = (int) rows;
    int slots_i = slots;
    int dim_i = dim;
    int n_w = 0;

    void* args[] =
    {
        &x_ptr, &q0_ptr, &q1_ptr, &nw_ptr,
        &out0_ptr, &out1_ptr, &rms0_ptr, &rms1_ptr,
        &src0, &src1, &rows_i, &slots_i, &dim_i, &n_q0, &n_w,
        &mix_eps, &rms_eps
    };
    kern->launch(rows_i, n_q0 + n_q1, 1, args, stream);
}

void attn_res_gate
(
    const at::Tensor& a,
    const at::Tensor& m,
    const at::Tensor& down,
    const at::Tensor& forget,
    const at::Tensor& gain,
    const c10::optional<at::Tensor>& norm_w,
    at::Tensor& out,
    float gate_eps,
    float norm_eps,
    const c10::optional<at::Tensor>& dvec_in,
    const c10::optional<at::Tensor>& blend_in,
    const c10::optional<at::Tensor>& rms_a,
    const c10::optional<at::Tensor>& rms_m
)
{
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(a, kFloat);
    TORCH_CHECK_DTYPE(m, kFloat);
    TORCH_CHECK_DTYPE(down, kFloat);
    TORCH_CHECK_DTYPE(forget, kFloat);
    TORCH_CHECK_DTYPE(gain, kFloat);
    TORCH_CHECK(a.dim() == 3 && m.dim() == 3 && down.dim() == 3 && forget.dim() == 3 && gain.dim() == 3,
                "attn_res_gate: a, m (n, rows, dim), down (gates, rank, 2 dim), forget, gain (gates, rank, dim)");
    TORCH_CHECK(a.is_contiguous() && m.is_contiguous() && down.is_contiguous() && forget.is_contiguous() &&
                gain.is_contiguous() && out.is_contiguous(), "attn_res_gate: tensors must be contiguous");
    int gates = (int) m.size(0);
    int rows = (int) m.size(1);
    int dim = (int) m.size(2);
    int rank = (int) down.size(1);
    int n_a = (int) a.size(0);
    TORCH_CHECK((n_a == 1 || n_a == gates) && a.size(1) == rows && a.size(2) == dim, "attn_res_gate: a must be (1 or gates, rows, dim)");
    TORCH_CHECK(down.size(0) == gates && down.size(2) == 2 * dim && forget.sizes() == gain.sizes() &&
                forget.size(0) == gates && forget.size(1) == rank && forget.size(2) == dim, "attn_res_gate: weight shapes");
    TORCH_CHECK(rank >= 1 && rank <= 65535, "attn_res_gate: rank");
    TORCH_CHECK(out.numel() == (int64_t) gates * rows * dim, "attn_res_gate: out must be (gates, rows, dim)");
    int n_w = 0;
    if (norm_w.has_value())
    {
        const at::Tensor& w = norm_w.value();
        TORCH_CHECK_DTYPE(w, kFloat);
        TORCH_CHECK_DTYPE(out, kHalf);
        n_w = (int) w.size(0);
        TORCH_CHECK(w.dim() == 2 && w.size(1) == dim && w.is_contiguous() && (n_w == 1 || n_w == gates),
                    "attn_res_gate: norm_w must be (1 or gates, dim)");
    }
    else
        TORCH_CHECK_DTYPE(out, kFloat);
    if (!rows || !gates) return;

    if (rows > ARG_WIDE_ROWS && dim <= ARG_FIN_PER * AR_THREADS)
    {
        int k_norm = n_w ? 1 : 0;
        char key[64];
        snprintf(key, sizeof(key), "attn_res_gate_fin_n%d", k_norm);
        auto kern_fin = rtc_get_or_compile(
            a.get_device(),
            key,
            {"rtc_kernels/attn_res.cuh"},
            "attn_res_gate_finish_rtc",
            {
                {"KERNEL_KIND", "4"},
                {"K_NORM", std::to_string(k_norm)},
            },
            {},
            AR_THREADS, 1, 1,
            0
        );

        at::Tensor a3 = a, m3 = m;
        at::Tensor ra = rms_a.has_value() ? rms_a.value().view({n_a, rows}) : a3.square().mean(std::vector<int64_t>{-1}, false).add(gate_eps).rsqrt();
        at::Tensor rm = rms_m.has_value() ? rms_m.value().view({gates, rows}) : m3.square().mean(std::vector<int64_t>{-1}, false).add(gate_eps).rsqrt();
        at::Tensor fbuf = at::empty({rows, dim}, a.options());
        at::Tensor gbuf = at::empty({rows, dim}, a.options());
        for (int g = 0; g < gates; ++g)
        {
            const int ga = g < n_a ? g : n_a - 1;
            at::Tensor ag = a3.select(0, ga), mg = m3.select(0, g), dg = down.select(0, g);
            at::Tensor d = at::mm(ag, dg.narrow(1, 0, dim).t()).mul(ra.select(0, ga).unsqueeze(1));
            d.addcmul_(at::mm(mg, dg.narrow(1, dim, dim).t()), rm.select(0, g).unsqueeze(1));
            at::mm_out(fbuf, d, forget.select(0, g));
            at::mm_out(gbuf, d, gain.select(0, g));

            const void* ag_ptr = ag.data_ptr();
            const void* mg_ptr = mg.data_ptr();
            const void* f_ptr = fbuf.data_ptr();
            const void* g_ptr = gbuf.data_ptr();
            const void* nw_ptr = n_w ? (const float*) norm_w.value().data_ptr() + (size_t) (g < n_w ? g : n_w - 1) * dim : nullptr;
            const size_t og = (size_t) g * rows * dim;
            void* out_g_ptr = n_w
                ? (void*) ((uint16_t*) out.data_ptr() + og)
                : (void*) ((float*) out.data_ptr() + og);

            void* args[] = { &ag_ptr, &mg_ptr, &f_ptr, &g_ptr, &nw_ptr, &out_g_ptr, &dim, &norm_eps };
            kern_fin->launch(rows, 1, 1, args, stream);
        }
        return;
    }

    at::Tensor dvec = dvec_in.has_value() ? dvec_in.value() : at::empty({gates, rows, rank}, a.options());
    at::Tensor blend = !n_w ? out : blend_in.has_value() ? blend_in.value() : at::empty({gates, rows, dim}, a.options());
    TORCH_CHECK(dvec.dtype() == at::kFloat && dvec.is_contiguous() && dvec.numel() >= (int64_t) gates * rows * rank &&
                blend.is_contiguous() && blend.numel() >= (int64_t) gates * rows * dim && (!n_w || blend.dtype() == at::kFloat),
                "attn_res_gate: scratch must be contiguous fp32 (gates, rows, rank) and (gates, rows, dim)");

    TORCH_CHECK(rms_a.has_value() == rms_m.has_value(), "attn_res_gate: rms factors for both a and m or neither");
    if (rms_a.has_value())
    {
        TORCH_CHECK_DTYPE(rms_a.value(), kFloat);
        TORCH_CHECK_DTYPE(rms_m.value(), kFloat);
        TORCH_CHECK(rms_a.value().is_contiguous() && rms_a.value().numel() == (int64_t) n_a * rows &&
                    rms_m.value().is_contiguous() && rms_m.value().numel() == (int64_t) gates * rows,
                    "attn_res_gate: rms factors must be (n, rows)");
    }

    auto kern_down = rtc_get_or_compile(
        a.get_device(),
        "attn_res_gate_down",
        {"rtc_kernels/attn_res.cuh"},
        "attn_res_gate_down_rtc",
        {{"KERNEL_KIND", "1"}},
        {},
        ARG_THREADS, 1, 1,
        0
    );
    auto kern_blend = rtc_get_or_compile(
        a.get_device(),
        "attn_res_gate_blend",
        {"rtc_kernels/attn_res.cuh"},
        "attn_res_gate_blend_rtc",
        {{"KERNEL_KIND", "2"}},
        {},
        ARG_THREADS, 1, 1,
        0
    );

    const void* a_ptr = a.data_ptr();
    const void* m_ptr = m.data_ptr();
    const void* down_ptr = down.data_ptr();
    const void* rms_a_ptr = OPTPTR(rms_a);
    const void* rms_m_ptr = OPTPTR(rms_m);
    void* dvec_ptr = dvec.data_ptr();

    void* args_down[] =
    {
        &a_ptr, &m_ptr, &down_ptr, &rms_a_ptr, &rms_m_ptr,
        &dvec_ptr, &rows, &dim, &rank, &n_a, &gate_eps
    };
    kern_down->launch(rows, gates, rank, args_down, stream);

    size_t smem = sizeof(float) * (size_t) rank;
    if (smem > 49152) kern_blend->set_max_dynamic_smem(smem);
    const void* forget_ptr = forget.data_ptr();
    const void* gain_ptr = gain.data_ptr();
    void* blend_ptr = blend.data_ptr();

    void* args_blend[] =
    {
        &a_ptr, &m_ptr, &dvec_ptr, &forget_ptr, &gain_ptr, &blend_ptr,
        &rows, &dim, &rank, &n_a
    };
    kern_blend->launch(rows, gates, CEIL_DIVIDE(dim, ARG_COLS), args_blend, stream, (int) smem);

    if (n_w)
    {
        auto kern_norm = rtc_get_or_compile(
            a.get_device(),
            "attn_res_gate_norm",
            {"rtc_kernels/attn_res.cuh"},
            "attn_res_gate_norm_rtc",
            {{"KERNEL_KIND", "3"}},
            {},
            AR_THREADS, 1, 1,
            0
        );
        const void* nw_ptr = OPTPTR(norm_w);
        void* out_ptr = out.data_ptr();
        void* args_norm[] =
        {
            &blend_ptr, &nw_ptr, &out_ptr, &rows, &dim, &n_w, &norm_eps
        };
        kern_norm->launch(rows, gates, 1, args_norm, stream);
    }
}

void attn_res_apply
(
    const at::Tensor& y,
    at::Tensor& stack,
    int push_slot
)
{
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(y, kFloat);
    TORCH_CHECK_DTYPE(stack, kFloat);
    TORCH_CHECK(y.dim() >= 1 && stack.dim() >= 2 && y.is_contiguous() && stack.is_contiguous(),
                "attn_res_apply: y (rows.., dim) and stack (rows.., slots, dim) must be contiguous");
    int dim = (int) y.size(-1);
    int slots = (int) stack.size(-2);
    int64_t rows = dim ? y.numel() / dim : 0;
    TORCH_CHECK(stack.size(-1) == dim && stack.numel() == rows * slots * dim, "attn_res_apply: stack must be (rows.., slots, dim)");
    TORCH_CHECK(push_slot < slots && push_slot != 0, "attn_res_apply: push slot out of range");
    if (!rows) return;

    auto kern = rtc_get_or_compile(
        y.get_device(),
        "attn_res_apply",
        {"rtc_kernels/attn_res.cuh"},
        "attn_res_apply_rtc",
        {{"KERNEL_KIND", "5"}},
        {},
        ARG_THREADS, 1, 1,
        0
    );

    const void* y_ptr = y.data_ptr();
    void* stack_ptr = stack.data_ptr();
    void* args[] = { &y_ptr, &stack_ptr, &slots, &dim, &push_slot };
    kern->launch(CEIL_DIVIDE(dim, ARG_THREADS), (int) rows, 1, args, stream);
}

void head_clip_gr
(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& bank,
    at::Tensor& out,
    float threshold,
    float log_alpha,
    float log_floor,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_FLOAT_HALF(x);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK_DTYPE_OPT(scale, kFloat);
    TORCH_CHECK_DTYPE_OPT(positions, kLong);
    TORCH_CHECK_DTYPE_OPT(bank, kFloat);
    TORCH_CHECK(x.dim() >= 2 && x.is_contiguous() && out.is_contiguous(), "head_clip: x and out must be contiguous");
    int dim = (int) x.size(-1);
    int heads = (int) x.size(-2);
    int64_t vecs = dim ? x.numel() / dim : 0;
    int64_t rows = heads ? vecs / heads : 0;
    TORCH_CHECK(!scale.has_value() || (scale.value().is_contiguous() && scale.value().numel() == (int64_t) heads * dim),
                "head_clip: scale must be (heads, dim)");
    TORCH_CHECK(!positions.has_value() || (positions.value().is_contiguous() && positions.value().numel() == rows && log_floor > 0.0f),
                "head_clip: positions must be (rows), with a positive log_floor");
    int extent = dim;
    if (bank.has_value())
    {
        const at::Tensor& b = bank.value();
        TORCH_CHECK(b.dim() == 2 && b.size(0) == dim && b.is_contiguous() && dim <= HC_MAX_DIM, "head_clip: bank must be (dim <= 128, extent)");
        extent = (int) b.size(1);
    }
    TORCH_CHECK(out.numel() == vecs * extent, "head_clip: out size");
    if (!vecs) return;

    int fp16 = x.dtype() == at::kHalf ? 1 : 0;
    int has_bank = bank.has_value() ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "head_clip_f%d_b%d", fp16, has_bank);
    auto kern = rtc_get_or_compile(
        x.get_device(),
        key,
        {"rtc_kernels/attn_res.cuh"},
        "head_clip_rtc",
        {
            {"KERNEL_KIND", "6"},
            {"K_FP16", std::to_string(fp16)},
            {"K_BANK", std::to_string(has_bank)},
        },
        {},
        HC_THREADS, 1, 1,
        0
    );

    const void* x_ptr = x.data_ptr();
    const void* scale_ptr = OPTPTR(scale);
    const void* pos_ptr = OPTPTR(positions);
    const void* bank_ptr = OPTPTR(bank);
    void* out_ptr = out.data_ptr();

    void* args[] =
    {
        &x_ptr, &scale_ptr, &pos_ptr, &bank_ptr, &out_ptr,
        &heads, &dim, &extent, &threshold, &log_alpha, &log_floor
    };
    kern->launch((int) vecs, 1, 1, args, stream);

    if (graph)
    {
        void* kfn = kern->handle();
        graph->record_param(kfn, GP_head_clip_positions, 2);
        graph->record_param(kfn, GP_end, 0);
    }
}

void head_clip
(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& bank,
    at::Tensor& out,
    float threshold,
    float log_alpha,
    float log_floor
)
{
    head_clip_gr(x, scale, positions, bank, out, threshold, log_alpha, log_floor, nullptr);
}

void row_proj_gr
(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& out,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_FLOAT_HALF(x);
    TORCH_CHECK_DTYPE(w, kFloat);
    TORCH_CHECK_DTYPE_OPT(bias, kFloat);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(x.dim() >= 1 && w.dim() == 2 && x.is_contiguous() && w.is_contiguous() && out.is_contiguous(),
                "row_proj: x (rows.., dim), w (n, dim) and out (rows.., n) must be contiguous");
    int dim = (int) x.size(-1);
    int n = (int) w.size(0);
    int64_t rows = dim ? x.numel() / dim : 0;
    TORCH_CHECK(w.size(1) == dim && out.numel() == rows * n, "row_proj: shape mismatch");
    TORCH_CHECK(!bias.has_value() || (bias.value().is_contiguous() && bias.value().numel() == n), "row_proj: bias must be (n)");
    if (!rows || !n) return;

    int fp16 = x.dtype() == at::kHalf ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "row_proj_f%d", fp16);
    auto kern = rtc_get_or_compile(
        x.get_device(),
        key,
        {"rtc_kernels/attn_res.cuh"},
        "row_proj_rtc",
        {
            {"KERNEL_KIND", "7"},
            {"K_FP16", std::to_string(fp16)},
        },
        {},
        RP_THREADS, 1, 1,
        0
    );

    const void* x_ptr = x.data_ptr();
    const void* w_ptr = w.data_ptr();
    const void* bias_ptr = OPTPTR(bias);
    void* out_ptr = out.data_ptr();

    void* args[] = { &x_ptr, &w_ptr, &bias_ptr, &out_ptr, &dim, &n };
    kern->launch((int) rows, CEIL_DIVIDE(n, RP_N_PER_BLOCK), 1, args, stream);

    if (graph)
    {
        void* kfn = kern->handle();
        graph->record_param(kfn, GP_row_proj_x, 0);
        graph->record_param(kfn, GP_end, 0);
    }
}

void row_proj(const at::Tensor& x, const at::Tensor& w, const c10::optional<at::Tensor>& bias, at::Tensor& out)
{
    row_proj_gr(x, w, bias, out, nullptr);
}
