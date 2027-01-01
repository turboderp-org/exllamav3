// Pure-C++ host launcher for MoE routing, router projections, & CPU-split handoff.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/routing.cuh.

#include "routing.cuh"
#include "hgemm.cuh"
#include "gpu_guard.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>

#include "util.h"
#include "rtc_kernel.h"

namespace {

constexpr int MAX_NUM_EXPERTS = 512;
constexpr int MAX_K = 32;
constexpr int ROUTING_ACT_SIGMOID = 0;
constexpr int ROUTING_ACT_SQRTSP = 1;
constexpr int RGEMV_WARPS = 8;
constexpr int RGEMV_ROWS_THREADS = 128;
constexpr int RGEMM32_ET = 4;
constexpr int RGEMM32_RT = 4;
constexpr int RGEMM32_WARPS = 4;

#if defined(USE_ROCM)
constexpr int RG_RDNA_WARPS = 2;
constexpr int RGW_WARPS = 4;
constexpr int RGW_U = 8;
constexpr int RGEMV_ROWS_MAX = 8;

at::Tensor& routing_fused_counter(int device)
{
    static std::mutex mu;
    static auto* counters = new std::map<int, at::Tensor>();
    std::lock_guard<std::mutex> lk(mu);
    auto it = counters->find(device);
    if (it == counters->end())
    {
        auto t = at::zeros({1}, at::TensorOptions().dtype(at::kInt).device(at::Device(at::kCUDA, device)));
        it = counters->emplace(device, std::move(t)).first;
    }
    return it->second;
}

// Columns to a lane for routing_rows_ahead, 0 if k does not suit it
int routing_ahead_cols(int k) { return k % 256 || k > 4096 ? 0 : k / 64; }

bool routing_gemv_rdna_try(const at::Tensor& hidden, const at::Tensor& gate_t, at::Tensor& scores, cudaStream_t stream)
{
    int k = (int) hidden.size(-1);
    int E = (int) scores.size(-1);
    if ((k & 1) || !hidden.is_contiguous() || !gate_t.is_contiguous()) return false;
    int m = (int) (hidden.numel() / k);
    if (m < 1 || m > 8 || scores.numel() != (int64_t) m * E) return false;

    const void* xp = hidden.data_ptr();
    const void* wp = gate_t.data_ptr();
    void* sp = scores.data_ptr();
    int dev = hidden.get_device();
    const size_t smem_w = (size_t) (k / 2 + RGW_WARPS * RGW_U * 128) * 4;
    if (m == 1 && !(k & 7) && !(((uintptr_t) xp | (uintptr_t) wp) & 15) && smem_w <= 48 * 1024)
    {
        auto kern = rtc_get_or_compile(
            dev,
            "routing_gemv_rdna_w16_u8",
            {"rtc_kernels/routing.cuh"},
            "routing_gemv_rdna_w16_rtc",
            {{"KERNEL_KIND", "11"}, {"K_U", std::to_string(RGW_U)}},
            {},
            RGW_WARPS * 32, 1, 1,
            0
        );
        void* args[] = { &xp, &wp, &sp, &k, &E };
        kern->launch(CEIL_DIVIDE(E, RGW_WARPS), 1, 1, args, stream, (int) smem_w);
        return true;
    }

    int k_m = (m == 1) ? 1 : (m <= 2 ? 2 : (m <= 4 ? 4 : 8));
    char key[64];
    int cols = routing_ahead_cols(k);
    snprintf(key, sizeof(key), "routing_gemv_rdna_m%d_c%d", k_m, cols);
    auto kern = rtc_get_or_compile(
        dev,
        key,
        {"rtc_kernels/routing.cuh"},
        "routing_gemv_rdna_rtc",
        {{"KERNEL_KIND", "10"}, {"K_M", std::to_string(k_m)}, {"K_COLS", std::to_string(cols)}},
        {},
        RG_RDNA_WARPS * 32, 1, 1,
        0
    );
    void* args[] = { &xp, &wp, &sp, &k, &E, &m };
    kern->launch(CEIL_DIVIDE(E, RG_RDNA_WARPS), 1, 1, args, stream);
    return true;
}

bool routing_ds3_nogroup_fused_try
(
    const at::Tensor& hidden,
    const c10::optional<at::Tensor>& gate_t,
    at::Tensor& scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& topk_indices,
    at::Tensor& topk_weights,
    float scaling_factor,
    int act_fn,
    cudaStream_t stream
)
{
    if (!gate_t.has_value() || !hidden.is_contiguous() || !gate_t.value().is_contiguous()) return false;
    int k = (int) hidden.size(-1);
    int E = (int) scores.size(-1);
    if (hidden.numel() != k || scores.numel() != E || topk_indices.size(0) != 1) return false;
    if (hidden.dtype() != at::kHalf || gate_t.value().dtype() != at::kHalf) return false;
    if (scores.dtype() != at::kHalf || topk_indices.dtype() != at::kLong || topk_weights.dtype() != at::kHalf) return false;
    if (bias.has_value() && bias.value().dtype() != at::kHalf) return false;
    int K = (int) topk_indices.size(1);
    if (E > MAX_NUM_EXPERTS || K > MAX_K || K > E || K > 32) return false;
    if (k & 7) return false;
    const void* xp = hidden.data_ptr();
    const void* wp = gate_t.value().data_ptr();
    if (((uintptr_t) xp | (uintptr_t) wp) & 15) return false;
    if (k / 2 < 2 * E) return false;
    const size_t smem = (size_t) (k / 2 + RGW_WARPS * RGW_U * 128) * 4;
    if (smem > 48 * 1024) return false;

    int act = (act_fn == ROUTING_ACT_SQRTSP) ? ROUTING_ACT_SQRTSP : ROUTING_ACT_SIGMOID;
    int dev = hidden.get_device();
    char key[64];
    snprintf(key, sizeof(key), "routing_ds3_fused_rdna_a%d_u%d", act, RGW_U);
    auto kern = rtc_get_or_compile(
        dev,
        key,
        {"rtc_kernels/routing.cuh"},
        "routing_ds3_nogroup_fused_rdna_rtc",
        {
            {"KERNEL_KIND", "12"},
            {"K_ACT", std::to_string(act)},
            {"K_U", std::to_string(RGW_U)},
        },
        {},
        RGW_WARPS * 32, 1, 1,
        0
    );

    void* sp = scores.data_ptr();
    const void* bp = bias.has_value() ? bias.value().data_ptr() : nullptr;
    void* idx_p = topk_indices.data_ptr();
    void* wt_p = topk_weights.data_ptr();
    void* cnt_p = routing_fused_counter(dev).data_ptr();
    void* args[] = { &xp, &wp, &sp, &bp, &idx_p, &wt_p, &cnt_p, &scaling_factor, &k, &E, &K };
    kern->launch(CEIL_DIVIDE(E, RGW_WARPS), 1, 1, args, stream, (int) smem);
    return true;
}
#else
void launch_routing_gemv_rows
(
    int device,
    bool out_f32,
    const void* x,
    const void* gate_t,
    void* scores,
    int k,
    int E,
    int R,
    cudaStream_t stream
)
{
    const bool vec16 = ((k & 7) == 0) && !(((uintptr_t) x | (uintptr_t) gate_t) & 15);
    const int rb = (R == 1) ? 1 : (R == 2 ? 2 : (R <= 4 ? 4 : 8));
    const int f32_i = out_f32 ? 1 : 0;
    const int vec_i = vec16 ? 1 : 0;

    char key[64];
    snprintf(key, sizeof(key), "routing_gemv_rows_f%d_rb%d_v%d", f32_i, rb, vec_i);
    auto kern = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/routing.cuh"},
        "routing_gemv_rows_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_OUT_F32", std::to_string(f32_i)},
            {"K_RB", std::to_string(rb)},
            {"K_VEC16", std::to_string(vec_i)},
        },
        {},
        RGEMV_ROWS_THREADS, 1, 1,
        0
    );

    void* args[] = { &x, &gate_t, &scores, &k, &E, &R };
    kern->launch(E, CEIL_DIVIDE(R, rb), 1, args, stream);
}
#endif

void routing_gemv
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    const c10::optional<at::Tensor>& gate_t,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb,
    at::Tensor& scores,
    cudaStream_t stream
)
{
    int k = (int) hidden.size(-1);
    int E = (int) scores.size(-1);
    if (k == 0) { scores.zero_(); return; }

    int64_t R = hidden.numel() / k;
    bool bsz1 = (R == 1);

#if defined(USE_ROCM)
    if (gate_t.has_value() && (!gate_i8.has_value() || R <= (routing_ahead_cols(k) ? RGEMV_ROWS_MAX : 3)) &&
        routing_gemv_rdna_try(hidden, gate_t.value(), scores, stream)) return;
#else
    if (R <= 8 && gate_t.has_value() &&
        hidden.is_contiguous() && gate_t.value().is_contiguous() && scores.is_contiguous() &&
        !(k & 1) && !(((uintptr_t) hidden.data_ptr() | (uintptr_t) gate_t.value().data_ptr()) & 3))
    {
        launch_routing_gemv_rows(
            hidden.get_device(), false,
            hidden.data_ptr(), gate_t.value().data_ptr(), scores.data_ptr(),
            k, E, (int) R, stream
        );
        return;
    }
#endif

    if (!bsz1 && gate_i8.has_value() && gate_sb.has_value() && routing_gemm_det_fits(hidden, gate_i8.value(), gate_sb.value(), scores))
    {
        routing_gemm_det_(hidden, gate_i8.value(), gate_sb.value(), scores, stream);
    }
    else if (bsz1 && gate_t.has_value() && !(k & 1) && !(((uintptr_t) hidden.data_ptr() | (uintptr_t) gate_t.value().data_ptr()) & 3))
    {
        auto kern = rtc_get_or_compile(
            hidden.get_device(),
            "routing_gemv",
            {"rtc_kernels/routing.cuh"},
            "routing_gemv_rtc",
            {{"KERNEL_KIND", "0"}},
            {},
            RGEMV_WARPS * 32, 1, 1,
            0
        );
        const void* xp = hidden.data_ptr();
        const void* wp = gate_t.value().data_ptr();
        void* sp = scores.data_ptr();
        void* args[] = { &xp, &wp, &sp, &k, &E };
        kern->launch(CEIL_DIVIDE(E, RGEMV_WARPS), 1, 1, args, stream);
    }
    else
    {
        hgemm(hidden, gate, scores);
    }
}

void routing_proj_f32
(
    const at::Tensor& hidden,
    const at::Tensor& gate_t,
    at::Tensor& scores,
    cudaStream_t stream
)
{
    TORCH_CHECK_DTYPE(hidden, kHalf);
    TORCH_CHECK_DTYPE(gate_t, kHalf);
    TORCH_CHECK_DTYPE(scores, kFloat);
    TORCH_CHECK(gate_t.dim() == 2, "routing_proj_f32: gate_t must be (E, k)");
    int k = (int) gate_t.size(1);
    int E = (int) gate_t.size(0);
    TORCH_CHECK(k > 0 || hidden.numel() == 0, "routing_proj_f32: empty hidden dim");
    if (k == 0) { scores.zero_(); return; }
    int64_t R = hidden.numel() / k;
    TORCH_CHECK(hidden.numel() == R * k && scores.numel() == R * E, "routing_proj_f32: shape mismatch");
    TORCH_CHECK(hidden.is_contiguous() && gate_t.is_contiguous() && scores.is_contiguous(),
                "routing_proj_f32: tensors must be contiguous");
    TORCH_CHECK(!(k & 1) && !(((uintptr_t) hidden.data_ptr() | (uintptr_t) gate_t.data_ptr()) & 3),
                "routing_proj_f32: hidden dim must be even and the operands 4-byte aligned");
    if (R == 0) return;

#if !defined(USE_ROCM)
    launch_routing_gemv_rows(
        hidden.get_device(), true,
        hidden.data_ptr(), gate_t.data_ptr(), scores.data_ptr(),
        k, E, (int) R, stream
    );
#else
    int dev = hidden.get_device();
    const void* xp = hidden.data_ptr();
    const void* wp = gate_t.data_ptr();
    void* sp = scores.data_ptr();
    int cols = routing_ahead_cols(k);
    char key[64];
    if (R == 1)
    {
        snprintf(key, sizeof(key), "routing_gemv_f32_c%d", cols);
        auto kern = rtc_get_or_compile(
            dev, key, {"rtc_kernels/routing.cuh"},
            "routing_gemv_f32_rtc", {{"KERNEL_KIND", "7"}, {"K_COLS", std::to_string(cols)}}, {}, RGEMV_WARPS * 32, 1, 1, 0
        );
        void* args[] = { &xp, &wp, &sp, &k, &E };
        kern->launch(CEIL_DIVIDE(E, RGEMV_WARPS), 1, 1, args, stream);
    }
    else if (R <= RGEMV_ROWS_MAX)
    {
        int rt = (int) R;
        snprintf(key, sizeof(key), "routing_gemv_rows_f32_rdna_r%d_c%d", rt, cols);
        auto kern = rtc_get_or_compile(
            dev, key, {"rtc_kernels/routing.cuh"},
            "routing_gemv_rows_f32_rdna_rtc",
            {{"KERNEL_KIND", "9"}, {"K_RT", std::to_string(rt)}, {"K_COLS", std::to_string(cols)}},
            {}, RGEMV_WARPS * 32, 1, 1, 0
        );
        void* args[] = { &xp, &wp, &sp, &k, &E };
        kern->launch(CEIL_DIVIDE(E, RGEMV_WARPS), 1, 1, args, stream);
    }
    else
    {
        auto kern = rtc_get_or_compile(
            dev, "routing_gemm_f32", {"rtc_kernels/routing.cuh"},
            "routing_gemm_f32_rtc", {{"KERNEL_KIND", "8"}}, {}, RGEMM32_WARPS * 32, 1, 1, 0
        );
        int R_i = (int) R;
        void* args[] = { &xp, &wp, &sp, &k, &E, &R_i };
        kern->launch(CEIL_DIVIDE(E, RGEMM32_WARPS * RGEMM32_ET), CEIL_DIVIDE(R_i, RGEMM32_RT), 1, args, stream);
    }
#endif
}

void launch_ds3_nogroup_topk
(
    int device,
    const at::Tensor& scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& topk_indices,
    at::Tensor& topk_weights,
    float scaling_factor,
    int act_fn,
    int bsz,
    int num_experts,
    int K,
    int num_threads,
    cudaStream_t stream
)
{
    int act = (act_fn == ROUTING_ACT_SQRTSP) ? ROUTING_ACT_SQRTSP : ROUTING_ACT_SIGMOID;
    char key[64];
    snprintf(key, sizeof(key), "routing_ds3_ng_topk_a%d_t%d", act, num_threads);
    auto kern = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/routing.cuh"},
        "routing_ds3_nogroup_topk_rtc",
        {{"KERNEL_KIND", "2"}, {"K_ACT", std::to_string(act)}},
        {},
        num_threads, 1, 1,
        0
    );
    size_t shmem = (size_t) num_experts * 2 * sizeof(float);
    if (shmem > 49152) kern->set_max_dynamic_smem(shmem);

    const void* s_ptr = scores.data_ptr();
    const void* b_ptr = OPTPTR(bias);
    void* idx_ptr = topk_indices.data_ptr();
    void* wt_ptr = topk_weights.data_ptr();
    void* args[] = { &s_ptr, &b_ptr, &idx_ptr, &wt_ptr, &scaling_factor, &num_experts, &K, &bsz };
    kern->launch(bsz, 1, 1, args, stream, (int) shmem);
}

void launch_std_topk
(
    int device,
    bool f32,
    const at::Tensor& scores,
    at::Tensor& topk_indices,
    at::Tensor& topk_weights,
    const c10::optional<at::Tensor>& per_expert_scale,
    const c10::optional<at::Tensor>& bias,
    int bsz,
    int num_experts,
    int K,
    int num_warps,
    int num_threads,
    cudaStream_t stream
)
{
    int f32_i = f32 ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "routing_std_topk_f%d_t%d", f32_i, num_threads);
    auto kern = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/routing.cuh"},
        "routing_std_topk_rtc",
        {{"KERNEL_KIND", "4"}, {"K_FP32", std::to_string(f32_i)}},
        {},
        num_threads, 1, 1,
        0
    );
    size_t shmem = (size_t) (num_experts + num_warps) * sizeof(float);
    if (shmem > 49152) kern->set_max_dynamic_smem(shmem);

    const void* s_ptr = scores.data_ptr();
    void* idx_ptr = topk_indices.data_ptr();
    void* wt_ptr = topk_weights.data_ptr();
    const void* pes_ptr = OPTPTR(per_expert_scale);
    const void* b_ptr = OPTPTR(bias);
    void* args[] = { &s_ptr, &idx_ptr, &wt_ptr, &pes_ptr, &b_ptr, &num_experts, &K, &bsz };
    kern->launch(bsz, 1, 1, args, stream, (int) shmem);
}

}  // namespace

void routing_ds3_group
(
    const at::Tensor& scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const float scaling_factor,
    const int act_fn,
    const int n_group,
    const int topk_group,
    const bool bias_on_logits
)
{
    const Exl3DeviceGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(scores, kFloat);
    TORCH_CHECK_DTYPE_OPT(bias, kFloat);
    TORCH_CHECK_DTYPE(topk_indices, kLong);
    TORCH_CHECK_DTYPE(topk_weights, kHalf);
    TORCH_CHECK_SHAPES(scores, 0, topk_indices, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_weights, 0, 1);
    TORCH_CHECK_SHAPES(topk_indices, 1, topk_weights, 1, 1);
    TORCH_CHECK(scores.is_contiguous() && topk_indices.is_contiguous() && topk_weights.is_contiguous(),
                "routing_ds3_group: tensors must be contiguous");

    int bsz = (int) scores.size(0);
    int num_experts = (int) scores.size(1);
    int K = (int) topk_indices.size(1);

    TORCH_CHECK(num_experts <= MAX_NUM_EXPERTS, "Too many experts");
    TORCH_CHECK(K <= MAX_K, "Too many experts per token");
    TORCH_CHECK(num_experts > 0 && K > 0 && K <= num_experts, "routing_ds3_group: bad K / expert count");
    TORCH_CHECK(n_group > 0 && num_experts % n_group == 0, "routing_ds3_group: n_group must divide the expert count");
    TORCH_CHECK(n_group <= MAX_NUM_EXPERTS, "routing_ds3_group: too many groups");
    TORCH_CHECK(topk_group > 0 && topk_group <= n_group, "routing_ds3_group: topk_group out of range");
    TORCH_CHECK(K <= topk_group * (num_experts / n_group), "routing_ds3_group: K exceeds the eligible experts");
    TORCH_CHECK(!bias.has_value() || bias.value().numel() == num_experts, "routing_ds3_group: bias size");
    if (bsz == 0) return;

    int num_warps = CEIL_DIVIDE(num_experts, 32);
    int num_threads = num_warps * 32;
    size_t shmem = (size_t) num_experts * 2 * sizeof(float) + (size_t) n_group * (sizeof(float) + sizeof(int));

    int act = (act_fn == ROUTING_ACT_SQRTSP) ? ROUTING_ACT_SQRTSP : ROUTING_ACT_SIGMOID;
    int lb = bias_on_logits ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "routing_ds3_grp_a%d_lb%d_t%d", act, lb, num_threads);
    auto kern = rtc_get_or_compile(
        scores.get_device(),
        key,
        {"rtc_kernels/routing.cuh"},
        "routing_ds3_group_topk_rtc",
        {
            {"KERNEL_KIND", "6"},
            {"K_ACT", std::to_string(act)},
            {"K_LOGIT_BIAS", std::to_string(lb)},
        },
        {},
        num_threads, 1, 1,
        0
    );
    if (shmem > 49152) kern->set_max_dynamic_smem(shmem);

    const void* s_ptr = scores.data_ptr();
    const void* b_ptr = OPTPTR(bias);
    void* idx_ptr = topk_indices.data_ptr();
    void* wt_ptr = topk_weights.data_ptr();
    float sf = scaling_factor;
    int ng = n_group, tg = topk_group;
    void* args[] = { &s_ptr, &b_ptr, &idx_ptr, &wt_ptr, &sf, &num_experts, &K, &ng, &tg };
    kern->launch(bsz, 1, 1, args, stream, (int) shmem);
}

void routing_gemv_f32
(
    const at::Tensor& hidden,
    const at::Tensor& gate_t,
    at::Tensor scores
)
{
    const Exl3DeviceGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    routing_proj_f32(hidden, gate_t, scores, stream);
}

void routing_ds3_nogroup
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    at::Tensor scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const float scaling_factor,
    const c10::optional<at::Tensor>& gate_t,
    const int act_fn,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb
)
{
    const Exl3DeviceGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(hidden, kHalf);
    TORCH_CHECK_DTYPE(gate, kHalf);
    TORCH_CHECK_SHAPES_OPT(bias, 0, scores, 1, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_indices, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_weights, 0, 1);
    TORCH_CHECK_SHAPES(hidden, -1, gate, 0, 1);
    TORCH_CHECK_SHAPES(gate, 1, scores, -1, 1);
    TORCH_CHECK_SHAPES(topk_indices, 1, topk_weights, 1, 1);
    TORCH_CHECK_DTYPE(scores, kHalf);
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_DTYPE(topk_indices, kLong);
    TORCH_CHECK_DTYPE(topk_weights, kHalf);

    int bsz = (int) scores.size(0);
    int num_experts = (int) scores.size(1);
    int K = (int) topk_indices.size(1);

    TORCH_CHECK(num_experts <= MAX_NUM_EXPERTS, "Too many experts");
    TORCH_CHECK(K <= MAX_K, "Too many experts per token");
    TORCH_CHECK(K <= num_experts, "K cannot exceed number of experts");
    TORCH_CHECK(num_experts > 0, "routing_ds3_nogroup: top-k over an empty expert set");
    TORCH_CHECK(K > 0, "routing_ds3_nogroup: K = 0 (the weights normalize over an empty selection)");
    TORCH_CHECK(hidden.numel() == (int64_t) bsz * hidden.size(-1), "routing_ds3_nogroup: hidden and scores row counts differ");
    if (bsz == 0) return;

#if defined(USE_ROCM)
    if (routing_ds3_nogroup_fused_try(hidden, gate_t, scores, bias, topk_indices, topk_weights, scaling_factor, act_fn, stream))
        return;
#endif

    routing_gemv(hidden, gate, gate_t, gate_i8, gate_sb, scores, stream);

    int num_warps = CEIL_DIVIDE(num_experts, 32);
    int num_threads = num_warps * 32;
    launch_ds3_nogroup_topk(
        scores.get_device(), scores, bias, topk_indices, topk_weights,
        scaling_factor, act_fn, bsz, num_experts, K, num_threads, stream
    );
}

void routing_ds3_nogroup_logits
(
    at::Tensor scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const float scaling_factor,
    const bool use_topk,
    const int act_fn
)
{
    const Exl3DeviceGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_OPT(bias, 0, scores, 1, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_indices, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_weights, 0, 1);
    TORCH_CHECK_SHAPES(topk_indices, 1, topk_weights, 1, 1);
    TORCH_CHECK_DTYPE(scores, kHalf);
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_DTYPE(topk_indices, kLong);
    TORCH_CHECK_DTYPE(topk_weights, kHalf);

    int bsz = (int) scores.size(0);
    int num_experts = (int) scores.size(1);
    int K = (int) topk_indices.size(1);

    TORCH_CHECK(num_experts <= MAX_NUM_EXPERTS, "Too many experts");
    TORCH_CHECK(K <= MAX_K, "Too many experts per token");
    TORCH_CHECK(K <= num_experts, "K cannot exceed number of experts");
    TORCH_CHECK(num_experts > 0, "routing_ds3_nogroup_logits: top-k over an empty expert set");
    TORCH_CHECK(K > 0, "routing_ds3_nogroup_logits: K = 0 (the weights normalize over an empty selection)");

    int num_warps = CEIL_DIVIDE(num_experts, 32);
    int num_threads = num_warps * 32;

    TORCH_CHECK(use_topk || K <= 16, "routing_ds3_nogroup_logits: radix-sort kernel supports K <= 16");
    if (bsz == 0) return;

    if (use_topk)
    {
        launch_ds3_nogroup_topk(
            scores.get_device(), scores, bias, topk_indices, topk_weights,
            scaling_factor, act_fn, bsz, num_experts, K, num_threads, stream
        );
    }
    else
    {
        int K_ = K + (K & 1);
        size_t shmem = (size_t) num_warps * K_ * (2 * sizeof(float) + sizeof(int))
                     + (size_t) num_threads * sizeof(int)
                     + (size_t) num_warps * sizeof(float);
        int act = (act_fn == ROUTING_ACT_SQRTSP) ? ROUTING_ACT_SQRTSP : ROUTING_ACT_SIGMOID;
        char key[64];
        snprintf(key, sizeof(key), "routing_ds3_ng_radix_a%d_t%d", act, num_threads);
        auto kern = rtc_get_or_compile(
            scores.get_device(),
            key,
            {"rtc_kernels/routing.cuh"},
            "routing_ds3_nogroup_rtc",
            {{"KERNEL_KIND", "3"}, {"K_ACT", std::to_string(act)}},
            {},
            num_threads, 1, 1,
            0
        );
        if (shmem > 49152) kern->set_max_dynamic_smem(shmem);

        const void* s_ptr = scores.data_ptr();
        const void* b_ptr = OPTPTR(bias);
        void* idx_ptr = topk_indices.data_ptr();
        void* wt_ptr = topk_weights.data_ptr();
        float sf = scaling_factor;
        void* args[] = { &s_ptr, &b_ptr, &idx_ptr, &wt_ptr, &sf, &num_experts, &K, &bsz };
        kern->launch(bsz, 1, 1, args, stream, (int) shmem);
    }
}

void moe_split_map
(
    at::Tensor sel,
    const at::Tensor& map,
    const c10::optional<at::Tensor>& hist,
    at::Tensor sel_cpu,
    const int64_t first_cpu_slot
)
{
    const Exl3DeviceGuard device_guard(sel.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK_DTYPE(map, kLong);
    void* hist_ptr = nullptr;
    if (hist.has_value())
    {
        TORCH_CHECK_DTYPE(hist.value(), kFloat);
        hist_ptr = hist.value().data_ptr();
    }
    TORCH_CHECK_DTYPE(sel_cpu, kLong);
    int n = (int) sel.numel();
    TORCH_CHECK(sel_cpu.numel() >= n, "moe_split_map: sel_cpu too small");
    if (n == 0) return;

    auto kern = rtc_get_or_compile(
        sel.get_device(),
        "routing_moe_split_map",
        {"rtc_kernels/routing.cuh"},
        "moe_split_map_rtc",
        {{"KERNEL_KIND", "13"}},
        {},
        256, 1, 1,
        0
    );

    void* sel_ptr = sel.data_ptr();
    const void* map_ptr = map.data_ptr();
    void* sel_cpu_ptr = sel_cpu.data_ptr();
    int first_cpu = (int) first_cpu_slot;
    void* args[] = { &sel_ptr, &map_ptr, &hist_ptr, &sel_cpu_ptr, &n, &first_cpu };
    kern->launch(CEIL_DIVIDE(n, 256), 1, 1, args, stream);
}

void moe_split_issue
(
    at::Tensor sel,
    const c10::optional<at::Tensor>& map,
    const c10::optional<at::Tensor>& hist,
    const at::Tensor& y,
    const at::Tensor& w,
    int64_t h_sel_ptr,
    int64_t h_x_ptr,
    int64_t h_w_ptr,
    at::Tensor dev_count,
    const int64_t slot_idx,
    const int64_t hi,
    const int64_t first_cpu
)
{
    const Exl3DeviceGuard device_guard(sel.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK_DTYPE(w, kHalf);
    TORCH_CHECK_DTYPE(dev_count, kInt);
    TORCH_CHECK(y.is_contiguous() && w.is_contiguous() && sel.is_contiguous(),
                "moe_split_issue: inputs must be contiguous");
    TORCH_CHECK(map.has_value() == hist.has_value(), "moe_split_issue: map requires hist");
    TORCH_CHECK_DTYPE_OPT(map, kLong);
    TORCH_CHECK_DTYPE_OPT(hist, kFloat);
    TORCH_CHECK_DIM(y, 2);
    int n = (int) sel.numel();
    int rows = (int) y.size(0);
    int h_ = (int) y.size(1);
    TORCH_CHECK(w.numel() == n && (rows ? n % rows == 0 : n == 0), "moe_split_issue: sel and w must hold rows * topk entries");

    auto kern = rtc_get_or_compile(
        sel.get_device(),
        "routing_moe_split_issue",
        {"rtc_kernels/routing.cuh"},
        "moe_split_issue_rtc",
        {{"KERNEL_KIND", "14"}},
        {},
        1024, 1, 1,
        0
    );

    void* sel_ptr = sel.data_ptr();
    const void* map_ptr = map ? map.value().data_ptr() : nullptr;
    void* hist_ptr = hist ? hist.value().data_ptr() : nullptr;
    const void* y_ptr = y.data_ptr();
    const void* w_ptr = w.data_ptr();
    void* hs_p = reinterpret_cast<void*>(h_sel_ptr);
    void* hx_p = reinterpret_cast<void*>(h_x_ptr);
    void* hw_p = reinterpret_cast<void*>(h_w_ptr);
    void* dc_ptr = dev_count.data_ptr();
    int hi_i = (int) hi;
    int fc_i = (int) first_cpu;
    int slot_i = (int) slot_idx;

    void* args[] =
    {
        &sel_ptr, &map_ptr, &hist_ptr, &y_ptr, &w_ptr,
        &hs_p, &hx_p, &hw_p, &dc_ptr,
        &n, &rows, &h_, &hi_i, &fc_i, &slot_i
    };
    kern->launch(1, 1, 1, args, stream);
}

void moe_split_collect_add
(
    at::Tensor final_out,
    int64_t h_out_ptr,
    const c10::optional<at::Tensor>& dev_count,
    const int64_t slot_idx,
    const int64_t ho,
    const int64_t num_workers,
    const int64_t worker_stride_b,
    const bool accumulate
)
{
    const Exl3DeviceGuard device_guard(final_out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(final_out, kFloat);
    TORCH_CHECK(final_out.is_contiguous(), "moe_split_collect_add: output must be contiguous");
    TORCH_CHECK(num_workers >= 1, "moe_split_collect_add: num_workers must be >= 1");
    TORCH_CHECK(num_workers == 1 || (worker_stride_b > 0 && (worker_stride_b & 3) == 0),
                "moe_split_collect_add: worker_stride_b must be positive and 4-byte aligned");
    const void* dc_ptr = nullptr;
    if (dev_count.has_value() && dev_count->defined())
    {
        TORCH_CHECK_DTYPE(*dev_count, kInt);
        dc_ptr = dev_count->data_ptr();
    }
    int rows = (int) final_out.size(0);
    int h_ = (int) final_out.size(1);
    int total = rows * h_;
    if (total == 0) return;

    void* out_p = final_out.data_ptr();
    const void* hout_p = reinterpret_cast<const void*>(h_out_ptr);
    int slot_i = (int) slot_idx;
    int nw_i = (int) num_workers;
    int acc_i = accumulate ? 1 : 0;

    const bool can_vec4 = ((h_ & 3) == 0) && ((ho & 3) == 0) &&
                          (num_workers == 1 || (worker_stride_b & 15) == 0) &&
                          (((reinterpret_cast<uintptr_t>(out_p) | static_cast<uintptr_t>(h_out_ptr)) & 15u) == 0);
    if (can_vec4)
    {
        auto kern = rtc_get_or_compile(
            final_out.get_device(),
            "routing_moe_split_collect_v4",
            {"rtc_kernels/routing.cuh"},
            "moe_split_collect_add_vec4_rtc",
            {{"KERNEL_KIND", "15"}},
            {},
            256, 1, 1,
            0
        );
        int total4 = total >> 2;
        int h4 = h_ >> 2;
        int ho4 = (int) (ho >> 2);
        uint64_t ws4 = (uint64_t) (worker_stride_b >> 4);
        void* args[] = { &out_p, &hout_p, &dc_ptr, &total4, &h4, &ho4, &slot_i, &nw_i, &ws4, &acc_i };
        kern->launch(CEIL_DIVIDE(total4, 256), 1, 1, args, stream);
    }
    else
    {
        auto kern = rtc_get_or_compile(
            final_out.get_device(),
            "routing_moe_split_collect",
            {"rtc_kernels/routing.cuh"},
            "moe_split_collect_add_rtc",
            {{"KERNEL_KIND", "16"}},
            {},
            256, 1, 1,
            0
        );
        int ho_i = (int) ho;
        uint64_t wsf = (uint64_t) (worker_stride_b >> 2);
        void* args[] = { &out_p, &hout_p, &dc_ptr, &total, &h_, &ho_i, &slot_i, &nw_i, &wsf, &acc_i };
        kern->launch(CEIL_DIVIDE(total, 256), 1, 1, args, stream);
    }
}

void routing_sel_norm
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    at::Tensor scores,
    const at::Tensor& selected,
    at::Tensor weights,
    const float scaling_factor,
    const c10::optional<at::Tensor>& gate_t,
    const int act_fn,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb
)
{
    const Exl3DeviceGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(hidden, kHalf);
    TORCH_CHECK_DTYPE(gate, kHalf);
    TORCH_CHECK_DTYPE(scores, kHalf);
    TORCH_CHECK_DTYPE(selected, kLong);
    TORCH_CHECK_DTYPE(weights, kHalf);
    TORCH_CHECK_SHAPES(hidden, -1, gate, 0, 1);
    TORCH_CHECK_SHAPES(gate, 1, scores, -1, 1);
    TORCH_CHECK_SHAPES(scores, 0, selected, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, weights, 0, 1);
    TORCH_CHECK_SHAPES(selected, 1, weights, 1, 1);

    int bsz = (int) scores.size(0);
    int num_experts = (int) scores.size(1);
    int K = (int) selected.size(1);
    TORCH_CHECK(K <= 32, "routing_sel_norm: K > 32");
    TORCH_CHECK(num_experts > 0, "routing_sel_norm: empty expert set");
    TORCH_CHECK(K > 0, "routing_sel_norm: K = 0 (the weights normalize over an empty selection)");
    TORCH_CHECK(hidden.numel() == (int64_t) bsz * hidden.size(-1), "routing_sel_norm: hidden and scores row counts differ");
    if (bsz == 0) return;

    routing_gemv(hidden, gate, gate_t, gate_i8, gate_sb, scores, stream);

    auto kern = rtc_get_or_compile(
        scores.get_device(),
        "routing_sel_norm",
        {"rtc_kernels/routing.cuh"},
        "routing_sel_norm_rtc",
        {{"KERNEL_KIND", "17"}},
        {},
        32, 1, 1,
        0
    );

    const void* s_ptr = scores.data_ptr();
    const void* sel_ptr = selected.data_ptr();
    void* wt_ptr = weights.data_ptr();
    float sf = scaling_factor;
    int af = act_fn;
    void* args[] = { &s_ptr, &sel_ptr, &wt_ptr, &sf, &num_experts, &K, &af };
    kern->launch(bsz, 1, 1, args, stream);
}

void routing_std
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    at::Tensor scores,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const c10::optional<at::Tensor>& per_expert_scale,
    const c10::optional<at::Tensor>& gate_t,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb
)
{
    const Exl3DeviceGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(hidden, kHalf);
    TORCH_CHECK_DTYPE(gate, kHalf);
    TORCH_CHECK_SHAPES(scores, 0, topk_indices, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_weights, 0, 1);
    TORCH_CHECK_SHAPES(hidden, -1, gate, 0, 1);
    TORCH_CHECK_SHAPES(gate, 1, scores, -1, 1);
    TORCH_CHECK_SHAPES(topk_indices, 1, topk_weights, 1, 1);
    TORCH_CHECK_SHAPES_OPT(per_expert_scale, 0, scores, 1, 1);
    const bool f32 = scores.scalar_type() == at::kFloat;
    TORCH_CHECK(f32 || scores.scalar_type() == at::kHalf, "routing_std: scores must be float16 or float32");
    TORCH_CHECK_DTYPE(topk_indices, kLong);
    TORCH_CHECK_DTYPE(topk_weights, kHalf);
    TORCH_CHECK_DTYPE_OPT(per_expert_scale, kBFloat16);

    int bsz = (int) scores.size(0);
    int num_experts = (int) scores.size(1);
    int K = (int) topk_indices.size(1);

    TORCH_CHECK(num_experts <= MAX_NUM_EXPERTS, "Too many experts");
    TORCH_CHECK(K <= MAX_K, "Too many experts per token");
    TORCH_CHECK(K <= num_experts, "K cannot exceed number of experts");
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_SHAPES_OPT(bias, 0, scores, 1, 1);
    TORCH_CHECK(num_experts > 0, "routing_std: top-k over an empty expert set");
    TORCH_CHECK(K > 0, "routing_std: K = 0 (the weights normalize over an empty selection)");
    TORCH_CHECK(hidden.numel() == (int64_t) bsz * hidden.size(-1), "routing_std: hidden and scores row counts differ");
    if (bsz == 0) return;

    int num_warps = CEIL_DIVIDE(num_experts, 32);
    int num_threads = num_warps * 32;

    if (f32)
    {
        TORCH_CHECK(gate_t.has_value(), "routing_std: float32 logits need the transposed gate");
        routing_proj_f32(hidden, gate_t.value(), scores, stream);
    }
    else
    {
        routing_gemv(hidden, gate, gate_t, gate_i8, gate_sb, scores, stream);
    }
    launch_std_topk(
        scores.get_device(), f32, scores, topk_indices, topk_weights,
        per_expert_scale, bias, bsz, num_experts, K, num_warps, num_threads, stream
    );
}

void routing_std_logits
(
    at::Tensor scores,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const c10::optional<at::Tensor>& per_expert_scale,
    const bool use_topk,
    const c10::optional<at::Tensor>& bias
)
{
    const Exl3DeviceGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES(scores, 0, topk_indices, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_weights, 0, 1);
    TORCH_CHECK_SHAPES(topk_indices, 1, topk_weights, 1, 1);
    TORCH_CHECK_SHAPES_OPT(per_expert_scale, 0, scores, 1, 1);
    const bool f32 = scores.scalar_type() == at::kFloat;
    TORCH_CHECK(f32 || scores.scalar_type() == at::kHalf, "routing_std_logits: scores must be float16 or float32");
    TORCH_CHECK_DTYPE(topk_indices, kLong);
    TORCH_CHECK_DTYPE(topk_weights, kHalf);
    TORCH_CHECK_DTYPE_OPT(per_expert_scale, kBFloat16);
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_SHAPES_OPT(bias, 0, scores, 1, 1);

    int bsz = (int) scores.size(0);
    int num_experts = (int) scores.size(1);
    int K = (int) topk_indices.size(1);

    TORCH_CHECK(num_experts <= MAX_NUM_EXPERTS, "Too many experts");
    TORCH_CHECK(K <= MAX_K, "Too many experts per token");
    TORCH_CHECK(K <= num_experts, "K cannot exceed number of experts");
    TORCH_CHECK(num_experts > 0, "routing_std_logits: top-k over an empty expert set");
    TORCH_CHECK(K > 0, "routing_std_logits: K = 0 (the weights normalize over an empty selection)");

    int num_warps = CEIL_DIVIDE(num_experts, 32);
    int num_threads = num_warps * 32;

    TORCH_CHECK(use_topk || K <= 16, "routing_std_logits: radix-sort kernel supports K <= 16");
    TORCH_CHECK(use_topk || (!f32 && !bias.has_value()), "routing_std_logits: radix-sort kernel requires half scores without bias");
    if (bsz == 0) return;

    if (use_topk)
    {
        launch_std_topk(
            scores.get_device(), f32, scores, topk_indices, topk_weights,
            per_expert_scale, bias, bsz, num_experts, K, num_warps, num_threads, stream
        );
    }
    else
    {
        int K_ = K + (K & 1);
        size_t shmem = (size_t) num_warps * K_ * (sizeof(float) + sizeof(int))
                     + (size_t) num_threads * sizeof(int)
                     + (size_t) num_warps * sizeof(float);
        char key[64];
        snprintf(key, sizeof(key), "routing_std_radix_t%d", num_threads);
        auto kern = rtc_get_or_compile(
            scores.get_device(),
            key,
            {"rtc_kernels/routing.cuh"},
            "routing_std_rtc",
            {{"KERNEL_KIND", "5"}},
            {},
            num_threads, 1, 1,
            0
        );
        if (shmem > 49152) kern->set_max_dynamic_smem(shmem);

        const void* s_ptr = scores.data_ptr();
        void* idx_ptr = topk_indices.data_ptr();
        void* wt_ptr = topk_weights.data_ptr();
        const void* pes_ptr = OPTPTR(per_expert_scale);
        void* args[] = { &s_ptr, &idx_ptr, &wt_ptr, &pes_ptr, &num_experts, &K, &bsz };
        kern->launch(bsz, 1, 1, args, stream, (int) shmem);
    }
}
