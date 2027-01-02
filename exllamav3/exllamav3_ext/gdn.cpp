#include <ATen/Tensor.h>
#include "gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include "util.h"
#include "graph.cuh"
#include "gdn.cuh"
#include "rtc_kernel.h"

namespace
{

constexpr int SUBK = 4;
constexpr int FUSED_OP_2_THREADS = 512;
constexpr int FUSED_OP_3_THREADS = 256;
constexpr int CONV1D_MAX_K = 16;
constexpr int CONV1D_NUM_THREADS = 256;
constexpr int CONV1D_RUN = 32;
constexpr int CONV1D_RUNS_MIN_SEQLEN = 64;
constexpr int BA_GEMV_WARPS = 8;
constexpr int BA_GEMV_ROWS_MAX = 16;
constexpr int LR_GEMV_WARPS = 8;
constexpr int REPLAY_MAX_JOBS = 48;
constexpr int REWIND_MAX_JOBS = 64;
constexpr int REWIND_CONV_THREADS = 256;

constexpr int SCAN_INPLACE = 0;
constexpr int SCAN_SPEC = 1;

struct ScanReplayJobBatch
{
    ScanReplayJob jobs[REPLAY_MAX_JOBS];
    int num_jobs;
};

struct ConvRewindJobBatch
{
    ConvRewindJob jobs[REWIND_MAX_JOBS];
    int num_jobs;
};

static_assert(sizeof(ScanReplayJob) == 56, "ScanReplayJob ABI mismatch");
static_assert(sizeof(ScanReplayJobBatch) == 2696, "ScanReplayJobBatch ABI mismatch");
static_assert(sizeof(ConvRewindJob) == 32, "ConvRewindJob ABI mismatch");
static_assert(sizeof(ConvRewindJobBatch) == 2056, "ConvRewindJobBatch ABI mismatch");

// ---- RTC kernel cache getters -----------------------------------------------

std::shared_ptr<RTCKernel> get_gdn_fused_op_kernel(int device, int max_hd, int threads)
{
    std::string key = "gdn_fused_op_m" + std::to_string(max_hd) + "_t" + std::to_string(threads);
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/gdn.cuh"}, "gated_delta_net_fused_op_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_MAX_HEAD_DIM", std::to_string(max_hd)},
        },
        {}, threads, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdn_fused_op_2_kernel(int device, bool alog_bf16, int threads)
{
    std::string key = "gdn_fused_op_2_ab" + std::string(alog_bf16 ? "1" : "0") + "_t" + std::to_string(threads);
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/gdn.cuh"}, "gated_delta_net_fused_op_2_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_ALOG_BF16", alog_bf16 ? "1" : "0"},
        },
        {}, threads, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_mamba2_dt_op_kernel(int device, int threads)
{
    return rtc_get_or_compile(
        device, "mamba2_dt_op_t" + std::to_string(threads),
        {"rtc_kernels/gdn.cuh"}, "mamba2_dt_op_rtc",
        {{"KERNEL_KIND", "2"}},
        {}, threads, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdn_rule_kernel(
    int device, int max_hd, int mode, int v_split, bool mamba2, bool state_half, int bx)
{
    std::string key = "gdn_rule_m" + std::to_string(max_hd)
                    + "_md" + std::to_string(mode)
                    + "_vs" + std::to_string(v_split)
                    + "_mb" + (mamba2 ? "1" : "0")
                    + "_sh" + (state_half ? "1" : "0")
                    + "_bx" + std::to_string(bx);
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/gdn.cuh"}, "cuda_recurrent_gated_delta_rule_rtc",
        {
            {"KERNEL_KIND", "3"},
            {"K_MAX_HEAD_DIM", std::to_string(max_hd)},
            {"K_MODE", std::to_string(mode)},
            {"K_V_SPLIT", std::to_string(v_split)},
            {"K_MAMBA2", mamba2 ? "1" : "0"},
            {"K_STATE_HALF", state_half ? "1" : "0"},
        },
        {}, bx, SUBK, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdn_rule_128_kernel(
    int device, int mode, int v_split, bool channelwise, bool state_half)
{
    std::string key = "gdn_rule_128_md" + std::to_string(mode)
                    + "_vs" + std::to_string(v_split)
                    + "_cw" + (channelwise ? "1" : "0")
                    + "_sh" + (state_half ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/gdn.cuh"}, "cuda_recurrent_gated_delta_rule_128_rtc",
        {
            {"KERNEL_KIND", "4"},
            {"K_MODE", std::to_string(mode)},
            {"K_V_SPLIT", std::to_string(v_split)},
            {"K_CHANNELWISE", channelwise ? "1" : "0"},
            {"K_STATE_HALF", state_half ? "1" : "0"},
        },
        {}, 128 / v_split, SUBK, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_scan_replay_kernel(
    int device, int max_hd, int v_split, bool mamba2, bool state_half, int bx)
{
    std::string key = "scan_replay_m" + std::to_string(max_hd)
                    + "_vs" + std::to_string(v_split)
                    + "_mb" + (mamba2 ? "1" : "0")
                    + "_sh" + (state_half ? "1" : "0")
                    + "_bx" + std::to_string(bx);
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/gdn.cuh"}, "scan_replay_rtc",
        {
            {"KERNEL_KIND", "5"},
            {"K_MAX_HEAD_DIM", std::to_string(max_hd)},
            {"K_V_SPLIT", std::to_string(v_split)},
            {"K_MAMBA2", mamba2 ? "1" : "0"},
            {"K_STATE_HALF", state_half ? "1" : "0"},
        },
        {}, bx, SUBK, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_scan_replay_128_kernel(
    int device, int v_split, bool channelwise, bool state_half)
{
    std::string key = "scan_replay_128_vs" + std::to_string(v_split)
                    + "_cw" + (channelwise ? "1" : "0")
                    + "_sh" + (state_half ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/gdn.cuh"}, "scan_replay_128_rtc",
        {
            {"KERNEL_KIND", "6"},
            {"K_V_SPLIT", std::to_string(v_split)},
            {"K_CHANNELWISE", channelwise ? "1" : "0"},
            {"K_STATE_HALF", state_half ? "1" : "0"},
        },
        {}, 128 / v_split, SUBK, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_mamba2_fused_op_kernel(int device)
{
    return rtc_get_or_compile(
        device, "mamba2_fused_op", {"rtc_kernels/gdn.cuh"}, "mamba2_fused_op_rtc",
        {{"KERNEL_KIND", "7"}},
        {}, FUSED_OP_3_THREADS, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_conv1d_update_kernel(
    int device, int k_conv, bool act, bool history, bool incremental,
    int tx, int ts, int tw, int to, bool token_major, bool dyn)
{
    std::string key = "conv1d_upd_k" + std::to_string(k_conv)
                    + "_a" + std::string(act ? "1" : "0")
                    + "_h" + (history ? "1" : "0")
                    + "_i" + (incremental ? "1" : "0")
                    + "_tx" + std::to_string(tx)
                    + "_ts" + std::to_string(ts)
                    + "_tw" + std::to_string(tw)
                    + "_to" + std::to_string(to)
                    + "_tm" + (token_major ? "1" : "0")
                    + "_dy" + (dyn ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/gdn.cuh"}, "conv1d_update_rtc",
        {
            {"KERNEL_KIND", "8"},
            {"K_CONV", std::to_string(k_conv)},
            {"K_ACT", act ? "1" : "0"},
            {"K_HISTORY", history ? "1" : "0"},
            {"K_INCREMENTAL", incremental ? "1" : "0"},
            {"K_TX", std::to_string(tx)},
            {"K_TS", std::to_string(ts)},
            {"K_TW", std::to_string(tw)},
            {"K_TO", std::to_string(to)},
            {"K_TOKEN_MAJOR", token_major ? "1" : "0"},
            {"K_DYN", dyn ? "1" : "0"},
        },
        {}, CONV1D_NUM_THREADS, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_conv1d_settle_runs_kernel(
    int device, int k_conv, int tx, int to, bool dyn, bool stack)
{
    std::string key = "conv1d_runs_k" + std::to_string(k_conv)
                    + "_tx" + std::to_string(tx)
                    + "_to" + std::to_string(to)
                    + "_dy" + (dyn ? "1" : "0")
                    + "_st" + (stack ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/gdn.cuh"}, "conv1d_settle_runs_rtc",
        {
            {"KERNEL_KIND", "9"},
            {"K_CONV", std::to_string(k_conv)},
            {"K_TX", std::to_string(tx)},
            {"K_TO", std::to_string(to)},
            {"K_DYN", dyn ? "1" : "0"},
            {"K_STACK", stack ? "1" : "0"},
        },
        {}, CONV1D_NUM_THREADS, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdn_fused_op_3_kernel(int device, bool alog_bf16)
{
    return rtc_get_or_compile(
        device, "gdn_fused_op_3_ab" + std::string(alog_bf16 ? "1" : "0"),
        {"rtc_kernels/gdn.cuh"}, "gated_delta_net_fused_op_3_rtc",
        {
            {"KERNEL_KIND", "10"},
            {"K_ALOG_BF16", alog_bf16 ? "1" : "0"},
        },
        {}, FUSED_OP_3_THREADS, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdn_ba_gemv_kernel(int device)
{
    return rtc_get_or_compile(
        device, "gdn_ba_gemv", {"rtc_kernels/gdn.cuh"}, "gdn_ba_gemv_rtc",
        {{"KERNEL_KIND", "11"}},
        {}, BA_GEMV_WARPS * 32, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdn_ba_gemv_rows_kernel(int device, int rows)
{
    return rtc_get_or_compile(
        device, "gdn_ba_gemv_r" + std::to_string(rows),
        {"rtc_kernels/gdn.cuh"}, "gdn_ba_gemv_rows_rtc",
        {
            {"KERNEL_KIND", "12"},
            {"K_ROWS", std::to_string(rows)},
        },
        {}, BA_GEMV_WARPS * 32, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdn_ba_gate_gemv_kernel(int device, bool alog_bf16)
{
    return rtc_get_or_compile(
        device, "gdn_ba_gate_gemv_ab" + std::string(alog_bf16 ? "1" : "0"),
        {"rtc_kernels/gdn.cuh"}, "gdn_ba_gate_gemv_rtc",
        {
            {"KERNEL_KIND", "13"},
            {"K_ALOG_BF16", alog_bf16 ? "1" : "0"},
        },
        {}, BA_GEMV_WARPS * 32, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdn_ba_gate_gemv_rows_kernel(int device, int rows, bool alog_bf16)
{
    std::string key = "gdn_ba_gate_gemv_r" + std::to_string(rows) + "_ab" + (alog_bf16 ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/gdn.cuh"}, "gdn_ba_gate_gemv_rows_rtc",
        {
            {"KERNEL_KIND", "14"},
            {"K_ROWS", std::to_string(rows)},
            {"K_ALOG_BF16", alog_bf16 ? "1" : "0"},
        },
        {}, BA_GEMV_WARPS * 32, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdn_lowrank_gemv_f_kernel(int device)
{
    return rtc_get_or_compile(
        device, "gdn_lowrank_gemv_f", {"rtc_kernels/gdn.cuh"}, "gdn_lowrank_gemv_f_rtc",
        {{"KERNEL_KIND", "15"}},
        {}, LR_GEMV_WARPS * 32, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_kda_gate_op_kernel(int device, bool alog_bf16)
{
    return rtc_get_or_compile(
        device, "kda_gate_op_ab" + std::string(alog_bf16 ? "1" : "0"),
        {"rtc_kernels/gdn.cuh"}, "kda_gate_op_rtc",
        {
            {"KERNEL_KIND", "16"},
            {"K_ALOG_BF16", alog_bf16 ? "1" : "0"},
        },
        {}, 256, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_batched_conv_rewind_kernel(int device)
{
    return rtc_get_or_compile(
        device, "batched_conv_rewind", {"rtc_kernels/gdn.cuh"}, "batched_conv_rewind_rtc",
        {{"KERNEL_KIND", "17"}},
        {}, REWIND_CONV_THREADS, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdp_ba_gate_op_kernel(int device, bool dt_bf16, bool alog_bf16)
{
    std::string key = "gdp_ba_gate_op_dt" + std::string(dt_bf16 ? "1" : "0") + "_ab" + (alog_bf16 ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/gdn.cuh"}, "gdp_ba_gate_op_rtc",
        {
            {"KERNEL_KIND", "18"},
            {"K_DT_BF16", dt_bf16 ? "1" : "0"},
            {"K_ALOG_BF16", alog_bf16 ? "1" : "0"},
        },
        {}, 256, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdp_pack_qkv_kernel(int device)
{
    return rtc_get_or_compile(
        device, "gdp_pack_qkv", {"rtc_kernels/gdn.cuh"}, "gdp_pack_qkv_rtc",
        {{"KERNEL_KIND", "19"}},
        {}, 256, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdp_expand_conv_kernel(int device, bool vec8)
{
    return rtc_get_or_compile(
        device, "gdp_expand_conv_v" + std::string(vec8 ? "1" : "0"),
        {"rtc_kernels/gdn.cuh"}, "gdp_expand_conv_rtc",
        {
            {"KERNEL_KIND", "20"},
            {"K_VEC8", vec8 ? "1" : "0"},
        },
        {}, 256, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdp_expand_qkv_kernel(int device, bool vec8)
{
    return rtc_get_or_compile(
        device, "gdp_expand_qkv_v" + std::string(vec8 ? "1" : "0"),
        {"rtc_kernels/gdn.cuh"}, "gdp_expand_qkv_rtc",
        {
            {"KERNEL_KIND", "21"},
            {"K_VEC8", vec8 ? "1" : "0"},
        },
        {}, 256, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gdp_extract_last_step_kernel(int device)
{
    return rtc_get_or_compile(
        device, "gdp_extract_last_step", {"rtc_kernels/gdn.cuh"}, "gdp_extract_last_step_rtc",
        {{"KERNEL_KIND", "22"}},
        {}, 256, 1, 1, 0
    );
}

} // namespace

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

void gated_delta_net_fused_op
(
    const at::Tensor& mixed_qkvz,
    const at::Tensor& mixed_ba,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& mixed_qkv,
    at::Tensor& z,
    at::Tensor& beta,
    at::Tensor& g,
    size_t num_k_heads,
    size_t num_v_heads,
    size_t k_head_dim,
    size_t v_head_dim,
    const float beta_scale
)
{
    const Exl3DeviceGuard device_guard(mixed_qkvz.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    uint64_t B = (uint64_t) mixed_qkvz.size(0);
    uint64_t S = (uint64_t) mixed_qkvz.size(1);
    uint64_t Nk = (uint64_t) num_k_heads;
    uint64_t Hk = (uint64_t) k_head_dim;
    uint64_t Hv = (uint64_t) v_head_dim;
    uint64_t Nv = (uint64_t) num_v_heads;

    TORCH_CHECK(Nk > 0 && Nv > 0 && Hk > 0 && Hv > 0, "gated_delta_net_fused_op: head counts and head dims must be positive");
    TORCH_CHECK(Nv % Nk == 0, "num_v_heads must be divisible by num_k_heads");
    uint64_t Ng = Nv / Nk;
    TORCH_CHECK(Ng <= MAX(Hk, Hv), "gated_delta_net_fused_op: num_v_heads / num_k_heads exceeds max(k_head_dim, v_head_dim)");

    const uint64_t Fseg = 2 * Hk + 2 * Ng * Hv;
    TORCH_CHECK((uint64_t) mixed_qkvz.size(2) == Nk * Fseg, "mixed_qkvz last dim should be Nk*(2*Hk + 2*Ng*Hv)");
    TORCH_CHECK(mixed_ba.dim() == 3 && (uint64_t) mixed_ba.size(0) == B && (uint64_t) mixed_ba.size(1) == S &&
                (uint64_t) mixed_ba.size(2) == Nk * (2 * Ng),
                "mixed_ba must be [B, S, Nk*(2*Ng)]");
    TORCH_CHECK((uint64_t) mixed_qkv.size(0) == B && (uint64_t) mixed_qkv.size(1) == 2 * Nk * Hk + Nv * Hv &&
                (uint64_t) mixed_qkv.size(2) == S, "mixed_qkv must be [B, 2*Nk*Hk + Nv*Hv, S]");
    TORCH_CHECK((uint64_t) z.numel() == B * S * Nv * Hv, "gated_delta_net_fused_op: z must be [B, S, Nv, Hv]");
    TORCH_CHECK((uint64_t) beta.numel() == B * S * Nv && (uint64_t) g.numel() == B * S * Nv,
                "gated_delta_net_fused_op: beta and g must be [B, S, Nv]");
    TORCH_CHECK((uint64_t) dt_bias.numel() == Nv && (uint64_t) a_log.numel() == Nv,
                "gated_delta_net_fused_op: dt_bias and a_log must be [Nv]");
    TORCH_CHECK(mixed_qkvz.is_contiguous() && mixed_ba.is_contiguous() && dt_bias.is_contiguous() && a_log.is_contiguous() &&
                mixed_qkv.is_contiguous() && z.is_contiguous() && beta.is_contiguous() && g.is_contiguous(),
                "gated_delta_net_fused_op: tensors must be contiguous");

    TORCH_CHECK_DTYPE(mixed_qkvz, kFloat);
    TORCH_CHECK_DTYPE(mixed_ba, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kBFloat16);
    TORCH_CHECK_DTYPE(a_log, kBFloat16);
    TORCH_CHECK_DTYPE(mixed_qkv, kBFloat16);
    TORCH_CHECK_DTYPE(z, kBFloat16);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    if (B * S == 0) return;

    const int blocks = (int) (B * S * Nk);
    const int threads = (int) MAX(Hk, Hv);
    int max_hd = 0;
    if (threads <= 128) max_hd = 128;
    else if (threads <= 256) max_hd = 256;
    else TORCH_CHECK(false, "Max head dim exceeded");

    const float* in_qkvz_p = (const float*) mixed_qkvz.data_ptr();
    const float* in_ba_p = (const float*) mixed_ba.data_ptr();
    const void* dt_bias_p = dt_bias.data_ptr();
    const void* a_log_p = a_log.data_ptr();
    void* out_qkv_p = mixed_qkv.data_ptr();
    void* out_z_p = z.data_ptr();
    void* out_beta_p = beta.data_ptr();
    float* out_g_p = (float*) g.data_ptr();
    float bs_f = beta_scale;

    auto k = get_gdn_fused_op_kernel(mixed_qkvz.device().index(), max_hd, threads);
    void* args[] = {
        &in_qkvz_p, &in_ba_p, &dt_bias_p, &a_log_p,
        &out_qkv_p, &out_z_p, &out_beta_p, &out_g_p,
        &B, &S, &Nk, &Ng, &Hk, &Hv, &bs_f
    };
    k->launch(blocks, 1, 1, args, stream);
}

void gated_delta_net_fused_op_2
(
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& beta,
    at::Tensor& g,
    const float beta_scale
)
{
    const Exl3DeviceGuard device_guard(b.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(b, kFloat);
    TORCH_CHECK_DTYPE(a, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kBFloat16);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    bool a_log_fp32 = a_log.dtype() == at::kFloat;
    bool a_log_bf16 = a_log.dtype() == at::kBFloat16;
    TORCH_CHECK(a_log_fp32 || a_log_bf16, "gated_delta_net_fused_op_2: unsupported dtype");

    TORCH_CHECK_SHAPES_FULL(b, a);
    TORCH_CHECK_SHAPES(b, 2, dt_bias, 0, 1);
    TORCH_CHECK_SHAPES(b, 2, a_log, 0, 1);
    TORCH_CHECK_SHAPES_FULL(b, beta);
    TORCH_CHECK_SHAPES_FULL(b, g);

    int B = (int) b.size(0);
    int S = (int) b.size(1);
    int H = (int) b.size(2);
    TORCH_CHECK(H <= FUSED_OP_2_THREADS, "gated_delta_net_fused_op_2: too many heads");
    if (b.numel() == 0) return;

    int rows_per_block = FUSED_OP_2_THREADS / H;
    int threads = rows_per_block * H;
    int blocks = CEIL_DIVIDE(B * S, rows_per_block);

    const float* in_b_p = (const float*) b.data_ptr();
    const float* in_a_p = (const float*) a.data_ptr();
    const void* dt_bias_p = dt_bias.data_ptr();
    const void* a_log_p = a_log.data_ptr();
    void* out_beta_p = beta.data_ptr();
    float* out_g_p = (float*) g.data_ptr();
    float bs_f = beta_scale;

    auto k = get_gdn_fused_op_2_kernel(b.device().index(), a_log_bf16, threads);
    void* args[] = {
        &in_b_p, &in_a_p, &dt_bias_p, &a_log_p,
        &out_beta_p, &out_g_p,
        &B, &S, &H, &rows_per_block, &bs_f
    };
    k->launch(blocks, 1, 1, args, stream);
}

void mamba2_dt_op
(
    const at::Tensor& dt_raw,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& dt,
    at::Tensor& g,
    float dt_min,
    float dt_max
)
{
    const Exl3DeviceGuard device_guard(dt_raw.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(dt_raw, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kFloat);
    TORCH_CHECK_DTYPE(a_log, kFloat);
    TORCH_CHECK_DTYPE(dt, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    TORCH_CHECK_SHAPES(dt_raw, 2, dt_bias, 0, 1);
    TORCH_CHECK_SHAPES(dt_raw, 2, a_log, 0, 1);
    TORCH_CHECK_SHAPES_FULL(dt_raw, dt);
    TORCH_CHECK_SHAPES_FULL(dt_raw, g);
    TORCH_CHECK(dt_raw.is_contiguous() && dt_bias.is_contiguous() && a_log.is_contiguous() && dt.is_contiguous() && g.is_contiguous(),
                "mamba2_dt_op: tensors must be contiguous");

    int B = (int) dt_raw.size(0);
    int S = (int) dt_raw.size(1);
    int H = (int) dt_raw.size(2);
    TORCH_CHECK(H <= FUSED_OP_2_THREADS, "mamba2_dt_op: too many heads");
    if (dt_raw.numel() == 0) return;

    int rows = B * S;
    int rows_per_block = FUSED_OP_2_THREADS / H;
    int threads = rows_per_block * H;
    int blocks = CEIL_DIVIDE(rows, rows_per_block);

    const float* in_dt_p = (const float*) dt_raw.data_ptr();
    const float* in_dt_bias_p = (const float*) dt_bias.data_ptr();
    const float* in_a_log_p = (const float*) a_log.data_ptr();
    void* out_dt_p = dt.data_ptr();
    float* out_g_p = (float*) g.data_ptr();

    auto k = get_mamba2_dt_op_kernel(dt_raw.device().index(), threads);
    void* args[] = {
        &in_dt_p, &in_dt_bias_p, &in_a_log_p, &out_dt_p, &out_g_p,
        &rows, &H, &rows_per_block, &dt_min, &dt_max
    };
    k->launch(blocks, 1, 1, args, stream);
}

void cuda_recurrent_gated_delta_rule_gr
(
    const at::Tensor& mixed_qkv,
    const at::Tensor& g,
    const at::Tensor& beta,
    at::Tensor& recurrent_state,
    at::Tensor& core_attn_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    const c10::optional<at::Tensor>& slots,
    bool history,
    const c10::optional<at::Tensor>& slots_in,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(mixed_qkv.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(!graph || slots.has_value(), "cuda_recurrent_gated_delta_rule: graph capture requires slots");
    TORCH_CHECK(!history || (slots.has_value() && slots_in.has_value()),
                "cuda_recurrent_gated_delta_rule: a speculative pass needs slots and slots_in");

    int bsz = (int) mixed_qkv.size(0);
    int seqlen = (int) mixed_qkv.size(1);
    int qkv_dim = (int) mixed_qkv.size(2);

    TORCH_CHECK(num_k_heads > 0, "num_k_heads must be positive");
    TORCH_CHECK(num_v_heads % num_k_heads == 0, "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(k_head_dim >= 32 && k_head_dim % (8 * SUBK) == 0, "k_head_dim must be a positive multiple of 32");
    TORCH_CHECK(MAX(k_head_dim, v_head_dim) <= 256, "Max head dim exceeded");

    TORCH_CHECK(qkv_dim == 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim,
                "mixed_qkv must be [bsz, seqlen, 2*num_k_heads*k_head_dim + num_v_heads*v_head_dim]");
    bool channelwise = g.dim() == 4;
    if (channelwise)
    {
        TORCH_CHECK(g.size(0) == bsz && g.size(1) == seqlen && g.size(2) == num_v_heads &&
                    g.size(3) == k_head_dim,
                    "channelwise g must be [bsz, seqlen, num_v_heads, k_head_dim]");
        TORCH_CHECK(k_head_dim == 128 && v_head_dim == 128,
                    "channelwise decay (KDA) requires 128x128 head dims");
        TORCH_CHECK(g.is_contiguous(), "channelwise g must be contiguous");
    }
    else
    {
        TORCH_CHECK(g.dim() == 3 && g.size(0) == bsz && g.size(1) == seqlen && g.size(2) == num_v_heads,
                    "g must be [bsz, seqlen, num_v_heads]");
    }
    TORCH_CHECK(beta.dim() == 3 && beta.size(0) == bsz && beta.size(1) == seqlen && beta.size(2) == num_v_heads,
                "beta must be [bsz, seqlen, num_v_heads]");
    TORCH_CHECK(recurrent_state.dim() == 5 &&
                recurrent_state.size(0) >= (slots.has_value() ? 1 : bsz) &&
                recurrent_state.size(1) >= 1 &&
                recurrent_state.size(2) == num_v_heads &&
                recurrent_state.size(3) == k_head_dim &&
                recurrent_state.size(4) == v_head_dim,
                "recurrent_state must be [num_rows, 1, num_v_heads, k_head_dim, v_head_dim]");
    TORCH_CHECK(core_attn_out.dim() == 4 &&
                core_attn_out.size(0) == bsz &&
                core_attn_out.size(1) == seqlen &&
                core_attn_out.size(2) == num_v_heads &&
                core_attn_out.size(3) == v_head_dim,
                "core_attn_out must be [bsz, seqlen, num_v_heads, v_head_dim]");

    TORCH_CHECK_DTYPE(mixed_qkv, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK(recurrent_state.scalar_type() == at::kFloat || recurrent_state.scalar_type() == at::kHalf,
                "recurrent_state must be float32 or float16");
    const bool state_half = recurrent_state.scalar_type() == at::kHalf;
    TORCH_CHECK_DTYPE(core_attn_out, kBFloat16);
    TORCH_CHECK_DTYPE_OPT(slots, kInt);
    TORCH_CHECK_DTYPE_OPT(slots_in, kInt);
    TORCH_CHECK(mixed_qkv.is_contiguous() && g.is_contiguous() && beta.is_contiguous() &&
                recurrent_state.is_contiguous() && core_attn_out.is_contiguous(),
                "cuda_recurrent_gated_delta_rule: tensors must be contiguous");

    const int* slots_ptr = (const int*) OPTPTR(slots);
    if (slots_ptr)
    {
        TORCH_CHECK(slots.value().dim() == 1 && slots.value().size(0) == bsz, "slots must be [bsz]");
        TORCH_CHECK(slots.value().device() == mixed_qkv.device(), "slots must be on the same device as mixed_qkv");
    }
    const int* slots_in_ptr = history ? (const int*) OPTPTR(slots_in) : nullptr;
    if (slots_in_ptr)
    {
        TORCH_CHECK(slots_in.value().dim() == 1 && slots_in.value().size(0) == bsz, "slots_in must be [bsz]");
        TORCH_CHECK(slots_in.value().device() == mixed_qkv.device(), "slots_in must be on the same device as mixed_qkv");
    }

    int v_split = (bsz == 1 && k_head_dim <= 128 && v_head_dim == 128 && num_v_heads <= 64) ? 4 : 1;
    TORCH_CHECK(v_head_dim % v_split == 0, "v_head_dim must be divisible by v_split");

    if (bsz == 0 || seqlen == 0 || num_v_heads == 0 || v_head_dim == 0) return;

    const int dev = mixed_qkv.device().index();
    const int mode = history ? SCAN_SPEC : SCAN_INPLACE;
    const int bx = MAX(k_head_dim, v_head_dim / v_split);
    int history_stride = (int) recurrent_state.size(1);
    float scale = 1.0f / std::sqrt((float) k_head_dim);

    const void* qkv_p = mixed_qkv.data_ptr();
    const float* g_p = (const float*) g.data_ptr();
    const void* beta_p = beta.data_ptr();
    void* state_p = recurrent_state.data_ptr();
    void* out_p = core_attn_out.data_ptr();
    const float* D_null = nullptr;

    std::shared_ptr<RTCKernel> k;
    if (channelwise || (k_head_dim == 128 && v_head_dim == 128))
    {
        k = get_gdn_rule_128_kernel(dev, mode, v_split, channelwise, state_half);
    }
    else if (bx <= 128)
    {
        k = get_gdn_rule_kernel(dev, 128, mode, v_split, false, state_half, bx);
    }
    else if (bx <= 256)
    {
        k = get_gdn_rule_kernel(dev, 256, mode, 1, false, state_half, bx);
    }
    else
    {
        TORCH_CHECK(false, "Max head dim exceeded");
    }

    void* args[] = {
        &qkv_p, &g_p, &beta_p, &state_p, &out_p,
        &bsz, &seqlen, &num_k_heads, &num_v_heads, &k_head_dim, &v_head_dim,
        &scale, &slots_ptr, &history_stride, &D_null, &slots_in_ptr
    };
    k->launch(bsz, num_v_heads, v_split, args, stream);

    if (graph)
    {
        graph->record_param(k->handle(), GP_gdn_rule_state, 3);
        graph->record_param(k->handle(), GP_gdn_rule_slots, 12);
        if (history)
            graph->record_param(k->handle(), GP_gdn_rule_slots_in, 15);
        graph->record_param(k->handle(), GP_end, 0);
    }
}

void cuda_recurrent_gated_delta_rule
(
    const at::Tensor& mixed_qkv,
    const at::Tensor& g,
    const at::Tensor& beta,
    at::Tensor& recurrent_state,
    at::Tensor& core_attn_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    const c10::optional<at::Tensor>& slots,
    bool history,
    const c10::optional<at::Tensor>& slots_in
)
{
    cuda_recurrent_gated_delta_rule_gr(
        mixed_qkv, g, beta, recurrent_state, core_attn_out,
        num_k_heads, num_v_heads, k_head_dim, v_head_dim, slots, history, slots_in, nullptr);
}

void mamba2_fused_op_gr
(
    const at::Tensor& proj,
    at::Tensor& xbc,
    at::Tensor& dt,
    at::Tensor& g,
    at::Tensor& z_gate,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    int v_dim,
    int dt_first,
    float dt_min,
    float dt_max,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(proj.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(proj, kFloat);
    TORCH_CHECK_DTYPE(xbc, kBFloat16);
    TORCH_CHECK_DTYPE(dt, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);
    TORCH_CHECK_DTYPE(z_gate, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kFloat);
    TORCH_CHECK_DTYPE(a_log, kFloat);

    int B = (int) proj.size(0);
    int S = (int) proj.size(1);
    int N = (int) proj.size(2);
    if (B * S == 0) return;
    int F = (int) (xbc.numel() / (B * S));
    int H = (int) (dt.numel() / (B * S));
    TORCH_CHECK(N >= v_dim + F + dt_first + H, "mamba2_fused_op: proj too narrow");
    TORCH_CHECK(dt_bias.numel() == H && a_log.numel() == H && g.numel() == (int64_t) B * S * H, "mamba2_fused_op: bad H");
    TORCH_CHECK(z_gate.numel() == (int64_t) B * S * v_dim, "mamba2_fused_op: bad z_gate size");

    int BS = B * S;
    int total = BS * (F + H + v_dim);
    int blocks = CEIL_DIVIDE(total, FUSED_OP_3_THREADS);

    const float* proj_p = (const float*) proj.data_ptr();
    void* xbc_p = xbc.data_ptr();
    void* dt_p = dt.data_ptr();
    float* g_p = (float*) g.data_ptr();
    float* z_p = (float*) z_gate.data_ptr();
    const float* dtb_p = (const float*) dt_bias.data_ptr();
    const float* al_p = (const float*) a_log.data_ptr();

    auto k = get_mamba2_fused_op_kernel(proj.device().index());
    void* args[] = {
        &proj_p, &xbc_p, &dt_p, &g_p, &z_p, &dtb_p, &al_p,
        &v_dim, &F, &H, &dt_first, &dt_min, &dt_max, &BS, &S, &N
    };
    k->launch(blocks, 1, 1, args, stream);
}

void cuda_recurrent_mamba2_gr
(
    const at::Tensor& mixed_xbc,
    const at::Tensor& g,
    const at::Tensor& dt,
    const at::Tensor& D,
    at::Tensor& recurrent_state,
    at::Tensor& core_attn_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    const c10::optional<at::Tensor>& slots,
    bool history,
    const c10::optional<at::Tensor>& slots_in,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(mixed_xbc.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(!graph || slots.has_value(), "cuda_recurrent_mamba2: graph capture requires slots");
    TORCH_CHECK(!history || (slots.has_value() && slots_in.has_value()),
                "cuda_recurrent_mamba2: a speculative pass needs slots and slots_in");

    int bsz = (int) mixed_xbc.size(0);
    int seqlen = (int) mixed_xbc.size(1);
    int xbc_dim = (int) mixed_xbc.size(2);

    TORCH_CHECK(num_k_heads > 0, "num_k_heads must be positive");
    TORCH_CHECK(num_v_heads % num_k_heads == 0, "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(k_head_dim >= 32 && k_head_dim % (8 * SUBK) == 0, "k_head_dim must be a positive multiple of 32");
    TORCH_CHECK(MAX(k_head_dim, v_head_dim) <= 256, "Max head dim exceeded");

    TORCH_CHECK(xbc_dim == 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim,
                "mixed_xbc must be [bsz, seqlen, num_v_heads*v_head_dim + 2*num_k_heads*k_head_dim]");
    TORCH_CHECK(g.dim() == 3 && g.size(0) == bsz && g.size(1) == seqlen && g.size(2) == num_v_heads,
                "g must be [bsz, seqlen, num_v_heads]");
    TORCH_CHECK(dt.dim() == 3 && dt.size(0) == bsz && dt.size(1) == seqlen && dt.size(2) == num_v_heads,
                "dt must be [bsz, seqlen, num_v_heads]");
    TORCH_CHECK(D.dim() == 1 && D.size(0) == num_v_heads, "D must be [num_v_heads]");
    TORCH_CHECK(recurrent_state.dim() == 5 &&
                recurrent_state.size(0) >= (slots.has_value() ? 1 : bsz) &&
                recurrent_state.size(1) >= 1 &&
                recurrent_state.size(2) == num_v_heads &&
                recurrent_state.size(3) == k_head_dim &&
                recurrent_state.size(4) == v_head_dim,
                "recurrent_state must be [num_rows, 1, num_v_heads, k_head_dim, v_head_dim]");
    TORCH_CHECK(core_attn_out.dim() == 4 &&
                core_attn_out.size(0) == bsz &&
                core_attn_out.size(1) == seqlen &&
                core_attn_out.size(2) == num_v_heads &&
                core_attn_out.size(3) == v_head_dim,
                "core_attn_out must be [bsz, seqlen, num_v_heads, v_head_dim]");

    TORCH_CHECK_DTYPE(mixed_xbc, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);
    TORCH_CHECK_DTYPE(dt, kBFloat16);
    TORCH_CHECK_DTYPE(D, kFloat);
    TORCH_CHECK(recurrent_state.scalar_type() == at::kFloat || recurrent_state.scalar_type() == at::kHalf,
                "recurrent_state must be float32 or float16");
    const bool state_half = recurrent_state.scalar_type() == at::kHalf;
    TORCH_CHECK_DTYPE(core_attn_out, kBFloat16);
    TORCH_CHECK_DTYPE_OPT(slots, kInt);
    TORCH_CHECK_DTYPE_OPT(slots_in, kInt);
    TORCH_CHECK(mixed_xbc.is_contiguous() && g.is_contiguous() && dt.is_contiguous() && D.is_contiguous() &&
                recurrent_state.is_contiguous() && core_attn_out.is_contiguous(),
                "cuda_recurrent_mamba2: tensors must be contiguous");

    const int* slots_ptr = (const int*) OPTPTR(slots);
    if (slots_ptr)
    {
        TORCH_CHECK(slots.value().dim() == 1 && slots.value().size(0) == bsz, "slots must be [bsz]");
        TORCH_CHECK(slots.value().device() == mixed_xbc.device(), "slots must be on the same device as mixed_xbc");
    }
    const int* slots_in_ptr = history ? (const int*) OPTPTR(slots_in) : nullptr;
    if (slots_in_ptr)
    {
        TORCH_CHECK(slots_in.value().dim() == 1 && slots_in.value().size(0) == bsz, "slots_in must be [bsz]");
        TORCH_CHECK(slots_in.value().device() == mixed_xbc.device(), "slots_in must be on the same device as mixed_xbc");
    }

    if (bsz == 0 || seqlen == 0 || num_v_heads == 0 || v_head_dim == 0) return;

    const int dev = mixed_xbc.device().index();
    const int mode = history ? SCAN_SPEC : SCAN_INPLACE;
    const int bx = MAX(k_head_dim, v_head_dim);
    int max_hd = 0;
    if (bx <= 128) max_hd = 128;
    else if (bx <= 256) max_hd = 256;
    else TORCH_CHECK(false, "Max head dim exceeded");

    int history_stride = (int) recurrent_state.size(1);
    float scale = 1.0f;

    const void* xbc_p = mixed_xbc.data_ptr();
    const float* g_p = (const float*) g.data_ptr();
    const void* dt_p = dt.data_ptr();
    void* state_p = recurrent_state.data_ptr();
    void* out_p = core_attn_out.data_ptr();
    const float* D_p = (const float*) D.data_ptr();

    auto k = get_gdn_rule_kernel(dev, max_hd, mode, 1, true, state_half, bx);
    void* args[] = {
        &xbc_p, &g_p, &dt_p, &state_p, &out_p,
        &bsz, &seqlen, &num_k_heads, &num_v_heads, &k_head_dim, &v_head_dim,
        &scale, &slots_ptr, &history_stride, &D_p, &slots_in_ptr
    };
    k->launch(bsz, num_v_heads, 1, args, stream);

    if (graph)
    {
        graph->record_param(k->handle(), GP_gdn_rule_state, 3);
        graph->record_param(k->handle(), GP_gdn_rule_slots, 12);
        if (history)
            graph->record_param(k->handle(), GP_gdn_rule_slots_in, 15);
        graph->record_param(k->handle(), GP_end, 0);
    }
}

void cuda_recurrent_mamba2
(
    const at::Tensor& mixed_xbc,
    const at::Tensor& g,
    const at::Tensor& dt,
    const at::Tensor& D,
    at::Tensor& recurrent_state,
    at::Tensor& core_attn_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    const c10::optional<at::Tensor>& slots,
    bool history,
    const c10::optional<at::Tensor>& slots_in
)
{
    cuda_recurrent_mamba2_gr(
        mixed_xbc, g, dt, D, recurrent_state, core_attn_out,
        num_k_heads, num_v_heads, k_head_dim, v_head_dim, slots, history, slots_in, nullptr);
}

void cuda_causal_conv1d_update_gr
(
    const at::Tensor& x,
    at::Tensor& conv_state,
    const c10::optional<at::Tensor>& slots,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& out,
    bool activation,
    bool history,
    Graph* graph,
    bool incremental,
    const c10::optional<at::Tensor>& dyn,
    bool token_major,
    int state_offset
)
{
    TORCH_CHECK(!incremental || history, "cuda_causal_conv1d_update: incremental steps are history steps");
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(!graph || slots.has_value(), "cuda_causal_conv1d_update: graph capture requires slots");

    const bool fp = conv_state.scalar_type() == at::kHalf;
    const bool bf16_tm_f32 = !fp && token_major && x.scalar_type() == at::kFloat;

    TORCH_CHECK(x.dim() == 3, "x must be (bsz, dim, seqlen), or (bsz, seqlen, dim) with token_major");
    int bsz = (int) x.size(0);
    int dim = (int) (token_major ? x.size(2) : x.size(1));
    int seqlen = (int) (token_major ? x.size(1) : x.size(2));
    int state_size = (int) conv_state.size(2);
    int K = (int) weight.size(1);

    TORCH_CHECK(K >= 0 && K <= CONV1D_MAX_K, "conv kernel size must be in 0..CONV1D_MAX_K");
    TORCH_CHECK(state_size >= K, "conv_state must have at least K entries");
    TORCH_CHECK(x.is_contiguous() && conv_state.is_contiguous() && weight.is_contiguous() && out.is_contiguous(),
                "x, conv_state, weight and out must be contiguous");
    TORCH_CHECK(conv_state.dim() == 3, "conv_state must be (num_slots, dim, state_size)");
    int state_dim = (int) conv_state.size(1);
    TORCH_CHECK(state_offset >= 0 && state_offset + dim <= state_dim && (fp || state_dim == dim),
                "conv_state must be (num_slots, dim, state_size)");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == dim, "weight must be (dim, K)");
    TORCH_CHECK(out.dim() == 3 && out.size(0) == bsz && out.size(1) == seqlen && out.size(2) == dim,
                "out must be (bsz, seqlen, dim)");
    TORCH_CHECK(!bias.has_value() || (bias.value().dim() == 1 && bias.value().size(0) == dim && bias.value().is_contiguous()),
                "bias must be a contiguous (dim) tensor");
    if (fp)
    {
        TORCH_CHECK(token_major && !activation && !bias.has_value(),
                    "cuda_causal_conv1d_update: the fp16-state form is token-major, without activation or bias");
        TORCH_CHECK_DTYPE(weight, kFloat);
        TORCH_CHECK((x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat) &&
                    (out.scalar_type() == x.scalar_type() || (out.scalar_type() == at::kFloat && !dyn.has_value())),
                    "cuda_causal_conv1d_update: x fp16 or fp32, out of the same type or fp32");
    }
    else
    {
        TORCH_CHECK(!dyn.has_value() && (!token_major || bf16_tm_f32),
                    "cuda_causal_conv1d_update: the bf16 form is channel-major bf16 or token-major fp32, without dynamic taps");
        if (!bf16_tm_f32) TORCH_CHECK_DTYPE(x, kBFloat16);
        TORCH_CHECK_DTYPE(conv_state, kBFloat16);
        TORCH_CHECK_DTYPE(weight, kBFloat16);
        TORCH_CHECK_DTYPE_OPT(bias, kBFloat16);
        TORCH_CHECK_DTYPE(out, kBFloat16);
    }
    TORCH_CHECK_DTYPE_OPT(slots, kInt);

    const int* slots_ptr = (const int*) OPTPTR(slots);
    if (slots_ptr)
    {
        TORCH_CHECK(slots.value().dim() == 1 && slots.value().size(0) == bsz, "slots must be (bsz)");
    }
    else
    {
        TORCH_CHECK(conv_state.size(0) >= bsz, "conv_state too small for batch without slots");
    }

    const float* dyn_ptr = nullptr;
    int dyn_group = 1;
    if (dyn.has_value())
    {
        const at::Tensor& dy = dyn.value();
        TORCH_CHECK_DTYPE(dy, kFloat);
        TORCH_CHECK(dy.is_contiguous() && dy.dim() == 4 && dy.size(0) == bsz && dy.size(1) == seqlen && dy.size(3) == K &&
                    dy.size(2) > 0 && dim % dy.size(2) == 0, "dyn must be a contiguous (bsz, seqlen, groups, K) tensor");
        TORCH_CHECK(x.scalar_type() == at::kHalf, "cuda_causal_conv1d_update: dynamic taps take fp16 activations");
        dyn_ptr = (const float*) dy.data_ptr();
        dyn_group = dim / (int) dy.size(2);
    }

    if (bsz == 0 || dim == 0 || seqlen == 0) return;

    const int dev = x.device().index();
    const void* x_p = x.data_ptr();
    void* state_p = conv_state.data_ptr();
    const void* weight_p = weight.data_ptr();
    const void* bias_p = OPTPTR(bias);
    void* out_p = out.data_ptr();

    const char* x_lo = (const char*) x_p;
    const char* o_lo = (const char*) out_p;
    const bool disjoint = x_lo + x.nbytes() <= o_lo || o_lo + out.nbytes() <= x_lo;

    if (fp && !history && !graph && seqlen >= CONV1D_RUNS_MIN_SEQLEN && disjoint)
    {
        const int tx = (x.scalar_type() == at::kFloat) ? 2 : 1;
        const int to = (out.scalar_type() == at::kFloat) ? 2 : 1;
        const bool has_dyn = (dyn_ptr != nullptr);
        int stack_slots = 0;
        int push_slot = -1;
        auto k = get_conv1d_settle_runs_kernel(dev, K, tx, to, has_dyn, false);
        void* args[] = {
            &x_p, &state_p, &slots_ptr, &weight_p, &out_p,
            &dim, &seqlen, &state_size, &K, &state_dim, &state_offset,
            &dyn_ptr, &dyn_group, &stack_slots, &push_slot
        };
        k->launch(CEIL_DIVIDE(dim, CONV1D_NUM_THREADS), bsz, CEIL_DIVIDE(seqlen, CONV1D_RUN), args, stream);
        return;
    }

    int tx, ts, tw, to;
    bool tm_flag, act_flag, dyn_flag;
    if (fp)
    {
        tx = (x.scalar_type() == at::kFloat) ? 2 : 1;
        ts = 1;
        tw = 2;
        to = (out.scalar_type() == at::kFloat) ? 2 : 1;
        tm_flag = true;
        act_flag = false;
        dyn_flag = (dyn_ptr != nullptr);
    }
    else if (bf16_tm_f32)
    {
        tx = 2; ts = 0; tw = 0; to = 0;
        tm_flag = true;
        act_flag = activation;
        dyn_flag = false;
    }
    else
    {
        tx = 0; ts = 0; tw = 0; to = 0;
        tm_flag = false;
        act_flag = activation;
        dyn_flag = false;
    }

    auto k = get_conv1d_update_kernel(dev, K, act_flag, history, incremental, tx, ts, tw, to, tm_flag, dyn_flag);
    void* args[] = {
        &x_p, &state_p, &slots_ptr, &weight_p, &bias_p, &out_p,
        &dim, &seqlen, &state_size, &K, &state_dim, &state_offset,
        &dyn_ptr, &dyn_group
    };
    k->launch(CEIL_DIVIDE(dim, CONV1D_NUM_THREADS), bsz, 1, args, stream);

    if (graph)
    {
        graph->record_param(k->handle(), GP_conv1d_state, 1);
        graph->record_param(k->handle(), GP_conv1d_slots, 2);
        graph->record_param(k->handle(), GP_end, 0);
    }
}

void causal_conv1d_into_stack
(
    const at::Tensor& x,
    at::Tensor& conv_state,
    const c10::optional<at::Tensor>& slots,
    const at::Tensor& weight,
    at::Tensor& stack,
    int push_slot,
    int state_offset
)
{
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(x.dim() == 3 && x.is_contiguous() && (x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat),
                "causal_conv1d_into_stack: x must be a contiguous (bsz, seqlen, dim) fp16 or fp32 tensor");
    int bsz = (int) x.size(0), seqlen = (int) x.size(1), dim = (int) x.size(2);
    TORCH_CHECK_DTYPE(conv_state, kHalf);
    TORCH_CHECK_DTYPE(weight, kFloat);
    TORCH_CHECK_DTYPE(stack, kFloat);
    TORCH_CHECK_DTYPE_OPT(slots, kInt);
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.is_contiguous(), "conv_state must be (num_slots, dim, state_size)");
    int state_dim = (int) conv_state.size(1), state_size = (int) conv_state.size(2);
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == dim && weight.is_contiguous(), "weight must be (dim, K)");
    int K = (int) weight.size(1);
    TORCH_CHECK(K >= 0 && K <= CONV1D_MAX_K && state_size >= K, "conv kernel size exceeds CONV1D_MAX_K or the state");
    TORCH_CHECK(state_offset >= 0 && state_offset + dim <= state_dim, "state_offset out of range");
    TORCH_CHECK(stack.dim() == 4 && stack.is_contiguous() && stack.size(0) == bsz && stack.size(1) == seqlen &&
                stack.size(3) == dim, "stack must be a contiguous (bsz, seqlen, slots, dim) tensor");
    int stack_slots = (int) stack.size(2);
    TORCH_CHECK(push_slot < stack_slots && push_slot != 0, "push_slot must be another slot of the stack, or negative");
    const int* slots_ptr = (const int*) OPTPTR(slots);
    TORCH_CHECK(slots_ptr ? slots.value().dim() == 1 && slots.value().size(0) == bsz : conv_state.size(0) >= bsz,
                "slots must be (bsz), or conv_state hold the batch");
    const char* x_lo = (const char*) x.data_ptr();
    const char* o_lo = (const char*) stack.data_ptr();
    TORCH_CHECK(x_lo + x.nbytes() <= o_lo || o_lo + stack.nbytes() <= x_lo, "x and stack must not overlap");
    if (bsz == 0 || dim == 0 || seqlen == 0) return;

    const int tx = (x.scalar_type() == at::kFloat) ? 2 : 1;
    const void* x_p = x.data_ptr();
    void* state_p = conv_state.data_ptr();
    const float* weight_p = (const float*) weight.data_ptr();
    void* stack_p = stack.data_ptr();
    const float* dyn_null = nullptr;
    int dyn_group = 1;

    auto k = get_conv1d_settle_runs_kernel(x.device().index(), K, tx, 2, false, true);
    void* args[] = {
        &x_p, &state_p, &slots_ptr, &weight_p, &stack_p,
        &dim, &seqlen, &state_size, &K, &state_dim, &state_offset,
        &dyn_null, &dyn_group, &stack_slots, &push_slot
    };
    k->launch(CEIL_DIVIDE(dim, CONV1D_NUM_THREADS), bsz, CEIL_DIVIDE(seqlen, CONV1D_RUN), args, stream);
}

void cuda_causal_conv1d_update
(
    const at::Tensor& x,
    at::Tensor& conv_state,
    const c10::optional<at::Tensor>& slots,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& out,
    bool activation,
    bool history,
    bool incremental,
    const c10::optional<at::Tensor>& dyn,
    bool token_major,
    int state_offset
)
{
    cuda_causal_conv1d_update_gr(x, conv_state, slots, weight, bias, out, activation, history, nullptr, incremental,
                                 dyn, token_major, state_offset);
}

void gated_delta_net_fused_op_3_gr
(
    const at::Tensor& qkv,
    const at::Tensor& ba,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& mixed_qkv,
    at::Tensor& beta,
    at::Tensor& g,
    const float beta_scale,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(qkv.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(qkv, kFloat);
    TORCH_CHECK_DTYPE(ba, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kBFloat16);
    TORCH_CHECK_DTYPE(mixed_qkv, kBFloat16);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    int B = (int) qkv.size(0);
    int S = (int) qkv.size(1);
    int F = (int) qkv.size(2);
    int H = (int) beta.size(-1);

    TORCH_CHECK(ba.size(-1) == 2 * H && ba.numel() == (int64_t) B * S * 2 * H, "ba must be [B,S,2H]");
    TORCH_CHECK(mixed_qkv.numel() == (int64_t) B * S * F, "mixed_qkv must be [B,F,S]");
    TORCH_CHECK(beta.numel() == (int64_t) B * S * H, "beta must be [B,S,H]");
    TORCH_CHECK(g.numel() == (int64_t) B * S * H, "g must be [B,S,H]");

    bool a_log_fp32 = a_log.dtype() == at::kFloat;
    bool a_log_bf16 = a_log.dtype() == at::kBFloat16;
    TORCH_CHECK(a_log_fp32 || a_log_bf16, "gated_delta_net_fused_op_3: unsupported a_log dtype");

    int BS = B * S;
    int total = BS * (F + H);
    if (total == 0) return;
    int blocks = CEIL_DIVIDE(total, FUSED_OP_3_THREADS);

    const float* qkv_p = (const float*) qkv.data_ptr();
    const float* ba_p = (const float*) ba.data_ptr();
    const void* dtb_p = dt_bias.data_ptr();
    const void* al_p = a_log.data_ptr();
    void* mqkv_p = mixed_qkv.data_ptr();
    void* beta_p = beta.data_ptr();
    float* g_p = (float*) g.data_ptr();
    float bs_f = beta_scale;

    auto k = get_gdn_fused_op_3_kernel(qkv.device().index(), a_log_bf16);
    void* args[] = {
        &qkv_p, &ba_p, &dtb_p, &al_p, &mqkv_p, &beta_p, &g_p,
        &BS, &S, &F, &H, &bs_f
    };
    k->launch(blocks, 1, 1, args, stream);
}

void gdn_ba_gemv_gr
(
    const at::Tensor& x,
    const at::Tensor& w_t,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(w_t, kHalf);
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_DTYPE(y, kFloat);

    int k = (int) x.size(-1);
    int n = (int) w_t.size(0);
    int rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= (int) x.size(i);
    TORCH_CHECK(w_t.dim() == 2 && w_t.size(1) == k, "w_t must be [n, k]");
    TORCH_CHECK(y.numel() == (int64_t) rows * n, "y must be [rows, n]");
    TORCH_CHECK(k % 2 == 0, "k must be even");
    TORCH_CHECK(x.is_contiguous() && w_t.is_contiguous() && y.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK((((uintptr_t) x.data_ptr() | (uintptr_t) w_t.data_ptr()) & 3) == 0,
                "gdn_ba_gemv: x and w_t must be 4-byte aligned (half2 loads)");
    TORCH_CHECK(!bias.has_value() || bias.value().numel() == n, "gdn_ba_gemv: bias must be [n]");

    if (rows == 0 || n == 0) return;

    const int dev = x.device().index();
    const void* x_p = x.data_ptr();
    const void* w_p = w_t.data_ptr();
    const void* bias_p = OPTPTR(bias);
    float* y_p = (float*) y.data_ptr();

    const bool vec16 = k % 8 == 0 && (((uintptr_t) x_p | (uintptr_t) w_p) & 15) == 0;
    if (vec16 && rows <= BA_GEMV_ROWS_MAX)
    {
        auto kern = get_gdn_ba_gemv_rows_kernel(dev, rows);
        void* args[] = { &x_p, &w_p, &bias_p, &y_p, &k, &n };
        kern->launch(n, 1, 1, args, stream);
        if (graph)
        {
            graph->record_param(kern->handle(), GP_gdn_ba_x, 0);
            graph->record_param(kern->handle(), GP_end, 0);
        }
        return;
    }

    auto kern = get_gdn_ba_gemv_kernel(dev);
    void* args[] = { &x_p, &w_p, &bias_p, &y_p, &k, &n };
    kern->launch(CEIL_DIVIDE(n, BA_GEMV_WARPS), rows, 1, args, stream);
    if (graph)
    {
        graph->record_param(kern->handle(), GP_gdn_ba_x, 0);
        graph->record_param(kern->handle(), GP_end, 0);
    }
}

void gdn_ba_gemv
(
    const at::Tensor& x,
    const at::Tensor& w_t,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y
)
{
    gdn_ba_gemv_gr(x, w_t, bias, y, nullptr);
}

void gdn_ba_gate_gemv_gr
(
    const at::Tensor& x,
    const at::Tensor& w_t,
    const c10::optional<at::Tensor>& bias,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& beta,
    at::Tensor& g,
    const float beta_scale,
    Graph* graph,
    int num_householder,
    bool has_lower_bound,
    float lower_bound
)
{
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(w_t, kHalf);
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_DTYPE(dt_bias, kBFloat16);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    int P = num_householder;
    TORCH_CHECK(P >= 1, "gdn_ba_gate_gemv: num_householder must be >= 1");
    int k = (int) x.size(-1);
    int n = (int) w_t.size(0);
    int H = (int) beta.size(-1);
    int rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= (int) x.size(i);
    TORCH_CHECK(w_t.dim() == 2 && w_t.size(1) == k && n == (P + 1) * H,
                "gdn_ba_gate_gemv: w_t must be [(P+1)*H, k]");
    TORCH_CHECK(beta.numel() == (int64_t) rows * P * H && g.numel() == (int64_t) rows * P * H,
                "gdn_ba_gate_gemv: beta/g shape");
    TORCH_CHECK(dt_bias.numel() == H && a_log.numel() == H, "gdn_ba_gate_gemv: dt_bias/a_log must be [H]");
    TORCH_CHECK(k % 2 == 0, "gdn_ba_gate_gemv: k must be even");
    TORCH_CHECK(x.is_contiguous() && w_t.is_contiguous() && dt_bias.is_contiguous() && a_log.is_contiguous() &&
                beta.is_contiguous() && g.is_contiguous(), "gdn_ba_gate_gemv: tensors must be contiguous");
    TORCH_CHECK((((uintptr_t) x.data_ptr() | (uintptr_t) w_t.data_ptr()) & 3) == 0,
                "gdn_ba_gate_gemv: x and w_t must be 4-byte aligned (half2 loads)");
    TORCH_CHECK(!bias.has_value() || bias.value().numel() == n, "gdn_ba_gate_gemv: bias must be [(P+1)*H]");

    if (rows == 0 || H == 0) return;

    const bool a_log_fp32 = a_log.dtype() == at::kFloat;
    const bool a_log_bf16 = a_log.dtype() == at::kBFloat16;
    TORCH_CHECK(a_log_fp32 || a_log_bf16, "gdn_ba_gate_gemv: unsupported a_log dtype");

    const int dev = x.device().index();
    const void* x_p = x.data_ptr();
    const void* w_p = w_t.data_ptr();
    const void* bias_p = OPTPTR(bias);
    const void* dtb_p = dt_bias.data_ptr();
    const void* al_p = a_log.data_ptr();
    void* beta_p = beta.data_ptr();
    float* g_p = (float*) g.data_ptr();
    float bs_f = beta_scale;
    int hlb = has_lower_bound ? 1 : 0;

    void* args[] = {
        &x_p, &w_p, &bias_p, &dtb_p, &al_p, &beta_p, &g_p,
        &k, &H, &P, &bs_f, &hlb, &lower_bound
    };

    const bool vec16 = k % 8 == 0 && (((uintptr_t) x_p | (uintptr_t) w_p) & 15) == 0;
    if (vec16 && rows <= BA_GEMV_ROWS_MAX)
    {
        auto kern = get_gdn_ba_gate_gemv_rows_kernel(dev, rows, a_log_bf16);
        kern->launch((P + 1) * H, 1, 1, args, stream);
        if (graph)
        {
            graph->record_param(kern->handle(), GP_gdn_ba_x, 0);
            graph->record_param(kern->handle(), GP_end, 0);
        }
        return;
    }

    auto kern = get_gdn_ba_gate_gemv_kernel(dev, a_log_bf16);
    kern->launch(CEIL_DIVIDE(n, BA_GEMV_WARPS), rows, 1, args, stream);
    if (graph)
    {
        graph->record_param(kern->handle(), GP_gdn_ba_x, 0);
        graph->record_param(kern->handle(), GP_end, 0);
    }
}

void gdn_lowrank_gemv_f_gr
(
    const at::Tensor& x,
    const at::Tensor& w_t,
    at::Tensor& y,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK_DTYPE(w_t, kHalf);
    TORCH_CHECK_DTYPE(y, kFloat);
    int k = (int) x.size(-1);
    int n = (int) w_t.size(0);
    int rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= (int) x.size(i);
    TORCH_CHECK(w_t.dim() == 2 && w_t.size(1) == k, "w_t must be [n, k]");
    TORCH_CHECK(y.numel() == (int64_t) rows * n, "y must be [rows, n]");
    TORCH_CHECK(x.is_contiguous() && w_t.is_contiguous() && y.is_contiguous(), "tensors must be contiguous");

    if (rows == 0 || n == 0) return;

    const float* x_p = (const float*) x.data_ptr();
    const void* w_p = w_t.data_ptr();
    float* y_p = (float*) y.data_ptr();

    auto kern = get_gdn_lowrank_gemv_f_kernel(x.device().index());
    void* args[] = { &x_p, &w_p, &y_p, &k, &n };
    kern->launch(CEIL_DIVIDE(n, LR_GEMV_WARPS), rows, 1, args, stream);
}

void kda_gate_op_gr
(
    const at::Tensor& qkv,
    const at::Tensor& b,
    const at::Tensor& f,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& mixed_qkv,
    at::Tensor& beta,
    at::Tensor& g,
    const float lower_bound,
    const float beta_scale,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(qkv.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(qkv, kFloat);
    TORCH_CHECK_DTYPE(b, kFloat);
    TORCH_CHECK_DTYPE(f, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kBFloat16);
    TORCH_CHECK_DTYPE(mixed_qkv, kBFloat16);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);
    TORCH_CHECK(a_log.dtype() == at::kFloat || a_log.dtype() == at::kBFloat16, "kda_gate_op: unsupported a_log dtype");
    TORCH_CHECK_DIM(qkv, 3);

    int B = (int) qkv.size(0);
    int S = (int) qkv.size(1);
    int F = (int) qkv.size(2);
    int H = (int) b.size(-1);
    int Dk = H ? (int) (f.size(-1) / H) : 0;
    int BS = B * S;
    TORCH_CHECK(f.size(-1) == (int64_t) H * Dk && f.numel() == (int64_t) BS * H * Dk, "f must be [B,S,H*Dk]");
    TORCH_CHECK(g.numel() == (int64_t) BS * H * Dk, "g must be [B,S,H,Dk]");
    TORCH_CHECK(b.numel() == (int64_t) BS * H, "kda_gate_op: b must be [B,S,H]");
    TORCH_CHECK(beta.numel() == (int64_t) BS * H, "kda_gate_op: beta must be [B,S,H]");
    TORCH_CHECK(mixed_qkv.numel() == (int64_t) BS * F, "kda_gate_op: mixed_qkv must be [B,F,S]");
    TORCH_CHECK(dt_bias.numel() == (int64_t) H * Dk && a_log.numel() == H, "kda_gate_op: dt_bias must be [H*Dk] and a_log [H]");
    TORCH_CHECK(qkv.is_contiguous() && b.is_contiguous() && f.is_contiguous() && dt_bias.is_contiguous() && a_log.is_contiguous() &&
                mixed_qkv.is_contiguous() && beta.is_contiguous() && g.is_contiguous(),
                "kda_gate_op: tensors must be contiguous");

    int total = BS * F + BS * H + BS * H * Dk;
    if (total == 0) return;

    const float* qkv_p = (const float*) qkv.data_ptr();
    const float* b_p = (const float*) b.data_ptr();
    const float* f_p = (const float*) f.data_ptr();
    const void* dtb_p = dt_bias.data_ptr();
    const void* al_p = a_log.data_ptr();
    void* mqkv_p = mixed_qkv.data_ptr();
    void* beta_p = beta.data_ptr();
    float* g_p = (float*) g.data_ptr();
    float lb_f = lower_bound;
    float bs_f = beta_scale;

    auto kern = get_kda_gate_op_kernel(qkv.device().index(), a_log.dtype() == at::kBFloat16);
    void* args[] = {
        &qkv_p, &b_p, &f_p, &dtb_p, &al_p, &mqkv_p, &beta_p, &g_p,
        &BS, &S, &F, &H, &Dk, &lb_f, &bs_f
    };
    kern->launch(CEIL_DIVIDE(total, 256), 1, 1, args, stream);
}

void batched_conv_rewind(std::vector<ConvRewindJob> const& jobs, int device_index)
{
    if (jobs.empty()) return;
    Exl3DeviceGuard device_guard((c10::DeviceIndex) device_index);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto kern = get_batched_conv_rewind_kernel(device_index);

    for (size_t base = 0; base < jobs.size(); base += REWIND_MAX_JOBS)
    {
        int n = (int) MIN(jobs.size() - base, (size_t) REWIND_MAX_JOBS);
        ConvRewindJobBatch batch {};
        batch.num_jobs = n;
        int max_dim = 0;
        for (int i = 0; i < n; ++i)
        {
            batch.jobs[i] = jobs[base + i];
            TORCH_CHECK(batch.jobs[i].cdim <= CONV1D_MAX_K, "batched_conv_rewind: cdim exceeds CONV1D_MAX_K");
            max_dim = MAX(max_dim, batch.jobs[i].dim);
        }

        void* args[] = { &batch };
        kern->launch(CEIL_DIVIDE(max_dim, REWIND_CONV_THREADS), n, 1, args, stream);
    }
}

void batched_scan_replay
(
    std::vector<ScanReplayJob> const& jobs,
    int device_index,
    int kind,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    bool state_half
)
{
    if (jobs.empty()) return;
    Exl3DeviceGuard device_guard((c10::DeviceIndex) device_index);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(num_k_heads > 0 && num_v_heads % num_k_heads == 0, "batched_scan_replay: bad head counts");
    TORCH_CHECK(k_head_dim >= 32 && k_head_dim % (8 * SUBK) == 0 && MAX(k_head_dim, v_head_dim) <= 256,
                "batched_scan_replay: bad head dims");
    TORCH_CHECK(kind != 2 || (k_head_dim == 128 && v_head_dim == 128),
                "batched_scan_replay: channelwise decay (KDA) requires 128x128 head dims");
    bool mamba2 = (kind == 1);
    bool channelwise = (kind == 2);
    float scale = 1.0f / std::sqrt((float) k_head_dim);
    bool can_v_split = !mamba2 && k_head_dim <= 128 && v_head_dim == 128;

    for (size_t base = 0; base < jobs.size(); base += REPLAY_MAX_JOBS)
    {
        int n = (int) MIN(jobs.size() - base, (size_t) REPLAY_MAX_JOBS);
        int v_split = (can_v_split && (int64_t) n * num_v_heads <= 64) ? 4 : 1;
        int bx = MAX(k_head_dim, v_head_dim / v_split);

        ScanReplayJobBatch batch {};
        batch.num_jobs = n;
        for (int i = 0; i < n; ++i)
        {
            batch.jobs[i] = jobs[base + i];
            TORCH_CHECK(batch.jobs[i].prefix >= 1, "batched_scan_replay: prefix must be at least 1");
            TORCH_CHECK(batch.jobs[i].tstride >= 1, "batched_scan_replay: tstride must be at least 1");
            TORCH_CHECK(batch.jobs[i].base != batch.jobs[i].scratch, "batched_scan_replay: base and scratch rows must differ");
            TORCH_CHECK(!mamba2 || batch.jobs[i].D, "batched_scan_replay: Mamba2 jobs need D");
        }

        if (channelwise || (!mamba2 && k_head_dim == 128 && v_head_dim == 128))
        {
            auto kern = get_scan_replay_128_kernel(device_index, v_split, channelwise, state_half);
            void* args[] = { &batch, &num_k_heads, &num_v_heads, &scale };
            kern->launch(n, num_v_heads, v_split, args, stream);
        }
        else
        {
            int max_hd = 0;
            if (bx <= 128) max_hd = 128;
            else if (bx <= 256) max_hd = 256;
            else TORCH_CHECK(false, "Max head dim exceeded");
            int launch_vs = (max_hd == 128 && !mamba2) ? v_split : 1;
            auto kern = get_scan_replay_kernel(device_index, max_hd, launch_vs, mamba2, state_half, bx);
            void* args[] = { &batch, &num_k_heads, &num_v_heads, &k_head_dim, &v_head_dim, &scale };
            kern->launch(n, num_v_heads, launch_vs, args, stream);
        }
    }
}

void rewind_recurrent_layers
(
    std::vector<RewindLayer> const& layers,
    int slot,
    int last_history,
    int num_tokens,
    int spec_row,
    int bsz,
    int seqlen,
    int tstride,
    int base_row,
    int scratch_row
)
{
    TORCH_CHECK(0 <= num_tokens && num_tokens <= last_history + 1,
                "rewind_recurrent_layers: ", num_tokens, " tokens outside the recorded history of ", last_history);
    int prefix = last_history + 1 - num_tokens;
    TORCH_CHECK(num_tokens == 0 || prefix == 0 || (prefix <= seqlen && 0 <= spec_row && spec_row < bsz),
                "rewind_recurrent_layers: prefix or batch row outside the staged pass");
    size_t row0 = tstride == 1 ? (size_t) spec_row * (size_t) seqlen : (size_t) spec_row;

    std::map<int, std::vector<ConvRewindJob>> conv;
    std::map<std::array<int, 7>, std::vector<ScanReplayJob>> replay;
    for (const RewindLayer& l : layers)
    {
        TORCH_CHECK(num_tokens <= l.conv_cols - l.conv_k,
                    "rewind_recurrent_layers: ", num_tokens, " tokens exceeds conv ring history of ", l.conv_cols - l.conv_k);
        uintptr_t ring = l.conv + (size_t) slot * (size_t) l.qkv_dim * (size_t) l.conv_cols * sizeof(uint16_t);
        size_t window = (size_t) (l.conv_cols - num_tokens - l.conv_k) * sizeof(uint16_t);
        conv[l.device_index].emplace_back(ring + window, ring, l.qkv_dim, l.conv_k, l.conv_cols);
        if (num_tokens == 0 || prefix == 0) continue;

        size_t state_row = (size_t) l.num_v_heads * (size_t) l.k_head_dim * (size_t) l.v_head_dim *
                           (l.state_half ? sizeof(uint16_t) : sizeof(float));
        int P = l.steps_per_token > 0 ? l.steps_per_token : 1;
        int sq_dim = l.step_qkv_dim > 0 ? l.step_qkv_dim : l.qkv_dim;
        size_t r0 = row0 * (size_t) P;
        replay[{l.device_index, l.kind, l.num_k_heads, l.num_v_heads, l.k_head_dim, l.v_head_dim, l.state_half ? 1 : 0}].emplace_back(
            l.qkv + r0 * (size_t) sq_dim * sizeof(uint16_t),
            l.g + r0 * (size_t) l.g_dim * sizeof(float),
            l.beta + r0 * (size_t) l.num_v_heads * sizeof(uint16_t),
            l.state + (size_t) base_row * state_row,
            l.state + (size_t) scratch_row * state_row,
            l.D, prefix * P, tstride);
    }
    for (auto const& [device_index, jobs] : conv)
        batched_conv_rewind(jobs, device_index);
    for (auto const& [key, jobs] : replay)
        batched_scan_replay(jobs, key[0], key[1], key[2], key[3], key[4], key[5], key[6] != 0);
}

void gdp_ba_gate_op_gr
(
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& beta,
    at::Tensor& g,
    int num_householder,
    float beta_scale,
    bool has_lower_bound,
    float lower_bound,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(b.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(b, kFloat);
    TORCH_CHECK_DTYPE(a, kFloat);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    int P = num_householder;
    TORCH_CHECK(P >= 1, "gdp_ba_gate_op: num_householder must be >= 1");
    TORCH_CHECK(b.dim() == 3 && a.dim() == 3, "gdp_ba_gate_op: b and a must be 3D [B, S, C]");
    int B = (int) b.size(0);
    int S = (int) b.size(1);
    int H = (int) a.size(2);
    int rows = B * S;
    TORCH_CHECK(a.size(0) == B && a.size(1) == S && b.size(2) == H * P,
                "gdp_ba_gate_op: shape mismatch between b and a");
    TORCH_CHECK(b.stride(2) == 1 && a.stride(2) == 1 &&
                (B <= 1 || b.stride(0) == S * b.stride(1)) &&
                (B <= 1 || a.stride(0) == S * a.stride(1)),
                "gdp_ba_gate_op: b and a must have uniform row stride");
    TORCH_CHECK(beta.is_contiguous() && g.is_contiguous() && dt_bias.is_contiguous() && a_log.is_contiguous(),
                "gdp_ba_gate_op: outputs and parameters must be contiguous");
    TORCH_CHECK(beta.numel() == (int64_t) rows * P * H && g.numel() == (int64_t) rows * P * H,
                "gdp_ba_gate_op: beta/g numel mismatch");
    TORCH_CHECK(dt_bias.numel() == H && a_log.numel() == H, "gdp_ba_gate_op: dt_bias/a_log must be [H]");

    if (rows == 0 || H == 0) return;

    int b_stride = (int) b.stride(1);
    int a_stride = (int) a.stride(1);
    int total = rows * P * H;

    const bool dt_f32 = dt_bias.dtype() == at::kFloat;
    const bool dt_bf16 = dt_bias.dtype() == at::kBFloat16;
    const bool al_f32 = a_log.dtype() == at::kFloat;
    const bool al_bf16 = a_log.dtype() == at::kBFloat16;
    TORCH_CHECK((dt_f32 || dt_bf16) && (al_f32 || al_bf16),
                "gdp_ba_gate_op: dt_bias and a_log must be float32 or bfloat16");

    const float* b_p = (const float*) b.data_ptr();
    const float* a_p = (const float*) a.data_ptr();
    const void* dtb_p = dt_bias.data_ptr();
    const void* al_p = a_log.data_ptr();
    void* beta_p = beta.data_ptr();
    float* g_p = (float*) g.data_ptr();
    int hlb = has_lower_bound ? 1 : 0;

    auto kern = get_gdp_ba_gate_op_kernel(b.device().index(), dt_bf16, al_bf16);
    void* args[] = {
        &b_p, &a_p, &dtb_p, &al_p, &beta_p, &g_p,
        &rows, &H, &P, &b_stride, &a_stride, &beta_scale, &hlb, &lower_bound
    };
    kern->launch(CEIL_DIVIDE(total, 256), 1, 1, args, stream);
}

void gdp_ba_gate_op
(
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& beta,
    at::Tensor& g,
    int num_householder,
    float beta_scale,
    bool has_lower_bound,
    float lower_bound
)
{
    gdp_ba_gate_op_gr(b, a, dt_bias, a_log, beta, g, num_householder, beta_scale, has_lower_bound, lower_bound, nullptr);
}

void gdp_pack_qkv_gr
(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& qkv,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(q.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kFloat);
    TORCH_CHECK_DTYPE(k, kFloat);
    TORCH_CHECK_DTYPE(v, kFloat);
    TORCH_CHECK_DTYPE(qkv, kFloat);
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && qkv.is_contiguous(),
                "gdp_pack_qkv: tensors must be contiguous");

    int dq = (int) q.size(-1);
    int dk = (int) k.size(-1);
    int dv = (int) v.size(-1);
    int rows = (int) (q.numel() / dq);
    TORCH_CHECK(k.numel() == (int64_t) rows * dk && v.numel() == (int64_t) rows * dv &&
                qkv.numel() == (int64_t) rows * (dq + dk + dv),
                "gdp_pack_qkv: shape mismatch");
    if (rows == 0) return;

    const float* q_p = (const float*) q.data_ptr();
    const float* k_p = (const float*) k.data_ptr();
    const float* v_p = (const float*) v.data_ptr();
    float* qkv_p = (float*) qkv.data_ptr();

    auto kern = get_gdp_pack_qkv_kernel(q.device().index());
    void* args[] = { &q_p, &k_p, &v_p, &qkv_p, &dq, &dk, &dv };
    kern->launch(rows, 1, 1, args, stream);
}

void gdp_expand_conv_gr
(
    const at::Tensor& conv_raw,
    at::Tensor& conv_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    int num_householder,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(conv_raw.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(conv_raw, kBFloat16);
    TORCH_CHECK_DTYPE(conv_out, kBFloat16);
    TORCH_CHECK(conv_raw.is_contiguous() && conv_out.is_contiguous(),
                "gdp_expand_conv: tensors must be contiguous");

    int P = num_householder;
    int k_dim = num_k_heads * k_head_dim;
    int v_dim = num_v_heads * v_head_dim;
    int fdim_qkv = k_dim * (1 + P) + v_dim * P;
    int step_dim = 2 * k_dim + v_dim;
    TORCH_CHECK(conv_raw.dim() == 3 && conv_raw.size(2) == fdim_qkv,
                "gdp_expand_conv: conv_raw must be [B, S, fdim_qkv]");
    int rows = (int) (conv_raw.size(0) * conv_raw.size(1));
    TORCH_CHECK(conv_out.numel() == (int64_t) rows * P * step_dim,
                "gdp_expand_conv: conv_out numel mismatch");
    if (rows == 0) return;

    const void* raw_p = conv_raw.data_ptr();
    void* out_p = conv_out.data_ptr();
    const bool vec8 = ((k_head_dim | v_head_dim) & 7) == 0 &&
                      (((uintptr_t) raw_p | (uintptr_t) out_p) & 15) == 0;

    auto kern = get_gdp_expand_conv_kernel(conv_raw.device().index(), vec8);
    void* args[] = { &raw_p, &out_p, &num_k_heads, &num_v_heads, &k_head_dim, &v_head_dim, &P };
    kern->launch(rows * P, 1, 1, args, stream);
}

void gdp_expand_conv
(
    const at::Tensor& conv_raw,
    at::Tensor& conv_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    int num_householder
)
{
    gdp_expand_conv_gr(conv_raw, conv_out, num_k_heads, num_v_heads, k_head_dim, v_head_dim, num_householder, nullptr);
}

void gdp_expand_qkv
(
    const at::Tensor& conv_raw,
    at::Tensor& q_exp,
    at::Tensor& k_exp,
    at::Tensor& v_exp,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    int num_householder
)
{
    const Exl3DeviceGuard device_guard(conv_raw.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(conv_raw, kBFloat16);
    TORCH_CHECK_DTYPE(q_exp, kBFloat16);
    TORCH_CHECK_DTYPE(k_exp, kBFloat16);
    TORCH_CHECK_DTYPE(v_exp, kBFloat16);
    TORCH_CHECK(conv_raw.is_contiguous() && q_exp.is_contiguous() && k_exp.is_contiguous() && v_exp.is_contiguous(),
                "gdp_expand_qkv: tensors must be contiguous");

    int P = num_householder;
    int k_dim = num_k_heads * k_head_dim;
    int v_dim = num_v_heads * v_head_dim;
    int fdim_qkv = k_dim * (1 + P) + v_dim * P;
    TORCH_CHECK(conv_raw.dim() == 3 && conv_raw.size(2) == fdim_qkv,
                "gdp_expand_qkv: conv_raw must be [B, S, fdim_qkv]");
    int rows = (int) (conv_raw.size(0) * conv_raw.size(1));
    TORCH_CHECK(q_exp.numel() == (int64_t) rows * P * k_dim &&
                k_exp.numel() == (int64_t) rows * P * k_dim &&
                v_exp.numel() == (int64_t) rows * P * v_dim,
                "gdp_expand_qkv: output numel mismatch");
    if (rows == 0) return;

    const void* raw_p = conv_raw.data_ptr();
    void* q_p = q_exp.data_ptr();
    void* k_p = k_exp.data_ptr();
    void* v_p = v_exp.data_ptr();
    const bool vec8 = ((k_head_dim | v_head_dim) & 7) == 0 &&
                      (((uintptr_t) raw_p | (uintptr_t) q_p | (uintptr_t) k_p | (uintptr_t) v_p) & 15) == 0;

    auto kern = get_gdp_expand_qkv_kernel(conv_raw.device().index(), vec8);
    void* args[] = { &raw_p, &q_p, &k_p, &v_p, &num_k_heads, &num_v_heads, &k_head_dim, &v_head_dim, &P };
    kern->launch(rows * P, 1, 1, args, stream);
}

void gdp_extract_last_step_gr
(
    const at::Tensor& core_attn_out_exp,
    at::Tensor& core_attn_out,
    int num_householder,
    Graph* graph
)
{
    const Exl3DeviceGuard device_guard(core_attn_out_exp.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(core_attn_out_exp, kBFloat16);
    TORCH_CHECK_DTYPE(core_attn_out, kBFloat16);
    TORCH_CHECK(core_attn_out_exp.is_contiguous() && core_attn_out.is_contiguous(),
                "gdp_extract_last_step: tensors must be contiguous");

    int P = num_householder;
    int B = (int) core_attn_out.size(0);
    int S = (int) core_attn_out.size(1);
    int rows = B * S;
    int row_elems = (int) (core_attn_out.size(2) * core_attn_out.size(3));
    TORCH_CHECK(core_attn_out_exp.numel() == (int64_t) rows * P * row_elems,
                "gdp_extract_last_step: shape mismatch");
    if (rows == 0) return;

    const void* src_p = core_attn_out_exp.data_ptr();
    void* dst_p = core_attn_out.data_ptr();

    auto kern = get_gdp_extract_last_step_kernel(core_attn_out_exp.device().index());
    void* args[] = { &src_p, &dst_p, &row_elems, &P };
    kern->launch(rows, 1, 1, args, stream);
}
