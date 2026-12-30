#include "hc_mix.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include "util.h"
#include "rtc_kernel.h"

namespace
{

constexpr int HC = 4;
#if defined(USE_ROCM)
constexpr int DOTS_BM = 64;
constexpr int DOTS_STAGES = 1;
#else
constexpr int DOTS_BM = 32;
constexpr int DOTS_STAGES = 2;
#endif
constexpr int DOTS_BN = 128;
constexpr int DOTS_KCH = 128;
constexpr int DOTS_THREADS = 512;
constexpr int DOTS_MAXN = 512;
constexpr int DOTS_A_BYTES = 2 * DOTS_BM * DOTS_KCH;
constexpr int DOTS_B_BYTES = 2 * DOTS_BN * DOTS_KCH;
constexpr int DOTS_STAGE_BYTES = DOTS_A_BYTES + DOTS_B_BYTES;
constexpr int DOTS_SMEM = DOTS_STAGES * DOTS_STAGE_BYTES;

constexpr int GATE_BM = 64;
#if defined(USE_ROCM)
constexpr int GATE_TD = 32;
constexpr int GATE_THREADS = 256;
#else
constexpr int GATE_TD = 16;
constexpr int GATE_THREADS = 512;
#endif
constexpr int GATE_KCH = 64;
constexpr int GATE_A_BYTES = 2 * GATE_BM * GATE_KCH;
constexpr int GATE_B_BYTES = 2 * HC * GATE_TD * GATE_KCH;
constexpr int GATE_STAGE_BYTES = GATE_A_BYTES + GATE_B_BYTES;
constexpr int GATE_SMEM = 2 * GATE_STAGE_BYTES;

std::shared_ptr<RTCKernel> get_gr_dots_i8_kernel(int device, int nb, bool fold_apply, bool y_fp32)
{
    std::string key = "gr_dots_i8_nb" + std::to_string(nb)
                    + "_fa" + (fold_apply ? "1" : "0")
                    + "_yf" + (y_fp32 ? "1" : "0");
    auto k = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/hc_mix_tiled.cuh"},
        "gr_dots_i8_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_NB", std::to_string(nb)},
            {"K_FOLD_APPLY", fold_apply ? "1" : "0"},
            {"K_Y_FP32", y_fp32 ? "1" : "0"},
        },
        {},
        DOTS_THREADS, 1, 1, DOTS_SMEM
    );
#if !defined(USE_ROCM)
    k->set_max_dynamic_smem((size_t) DOTS_SMEM);
    k->set_preferred_smem_carveout(100);
#endif
    return k;
}

std::shared_ptr<RTCKernel> get_gr_latent_i8_kernel(int device, int Mpad)
{
    return rtc_get_or_compile(
        device,
        "gr_latent_i8_b" + std::to_string(Mpad),
        {"rtc_kernels/hc_mix_tiled.cuh"},
        "gr_latent_i8_rtc",
        {{"KERNEL_KIND", "1"}},
        {},
        Mpad, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gr_gate_i8_kernel(int device)
{
    auto k = rtc_get_or_compile(
        device,
        "gr_gate_i8",
        {"rtc_kernels/hc_mix_tiled.cuh"},
        "gr_gate_i8_rtc",
        {{"KERNEL_KIND", "2"}},
        {},
        GATE_THREADS, 1, 1, GATE_SMEM
    );
    k->set_max_dynamic_smem((size_t) GATE_SMEM);
#if !defined(USE_ROCM)
    k->set_preferred_smem_carveout(100);
#endif
    return k;
}

int gr_dots_slices_per_stream(int R, int D, int Mpad)
{
    static const int ladder[] = { 1, 2, 4, 5, 8, 10, 16, 20 };
    // Fixed 32-row grid formula so slice count S is identical across CUDA and ROCm
    const int rb = (R + 31) / 32;
    int q = 1;
    for (int cand : ladder)
    {
        if (D % cand != 0 || (D / cand) % 128 != 0) continue;
        q = cand;
        if (rb * HC * q >= 256) break;
    }
    (void) Mpad;
    return q;
}

} // namespace

int gr_mix_tiled_slices(int R, int D, int Mpad)
{
    return HC * gr_dots_slices_per_stream(R, D, Mpad);
}

void gr_mix_tiled
(
    at::Tensor streams,                  // (R, H, D) float, updated in-place when y_prev/post_prev given
    const at::Tensor& w,                 // (H * D) half norm weight (incl +1)
    const at::Tensor& proj_i8,           // (2, Mpad, H * D) int8 hi / lo, rows >= M zero
    const at::Tensor& proj_sb,           // (Mpad) fp32
    const at::Tensor& up_i8,             // (2, H * D, LR) int8
    const at::Tensor& up_sb,             // (H * D) fp32
    double rms_eps,
    int M,                               // proj rows in use: LR (+ H with post)
    at::Tensor dm_part,                  // (S, Rpad, Mpad) float workspace
    at::Tensor ss_part,                  // (S, Rpad) float workspace
    at::Tensor rmr,                      // (R, H) float workspace
    at::Tensor t_i8,                     // (2, R, LR) int8 workspace
    at::Tensor t_s,                      // (R, LR / 64) float workspace
    c10::optional<at::Tensor> post,      // (R, H) float out, or none (final-mixer form)
    at::Tensor mixed,                    // (R, D) half out
    const c10::optional<at::Tensor>& y_prev,    // (R, D) half or float, or none (folded hc_apply)
    const c10::optional<at::Tensor>& post_prev  // (R, H) float, or none
)
{
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK_DTYPE(w, kHalf);
    TORCH_CHECK_DTYPE(proj_i8, kChar);
    TORCH_CHECK_DTYPE(up_i8, kChar);
    TORCH_CHECK_DTYPE(proj_sb, kFloat);
    TORCH_CHECK_DTYPE(up_sb, kFloat);
    TORCH_CHECK_DTYPE(dm_part, kFloat);
    TORCH_CHECK_DTYPE(ss_part, kFloat);
    TORCH_CHECK_DTYPE(rmr, kFloat);
    TORCH_CHECK_DTYPE(t_i8, kChar);
    TORCH_CHECK_DTYPE(t_s, kFloat);
    TORCH_CHECK_DTYPE(mixed, kHalf);
    TORCH_CHECK(streams.is_contiguous() && w.is_contiguous() && proj_i8.is_contiguous() && up_i8.is_contiguous() &&
                proj_sb.is_contiguous() && up_sb.is_contiguous() && dm_part.is_contiguous() && ss_part.is_contiguous() &&
                rmr.is_contiguous() && t_i8.is_contiguous() && t_s.is_contiguous() && mixed.is_contiguous(),
                "gr_mix_tiled: contiguous tensors required");

    int R = (int) streams.size(0);
    const int H = (int) streams.size(1);
    int D = (int) streams.size(2);
    const int HD = H * D;
    int Mpad = (int) proj_i8.size(1);
    int LR = (int) up_i8.size(2);
    int Rpad = (R + GATE_BM - 1) / GATE_BM * GATE_BM;
    const int q = gr_dots_slices_per_stream(R, D, Mpad);
    int S = HC * q;

    TORCH_CHECK(H == HC, "gr_mix_tiled: H = 4 only");
    TORCH_CHECK(D % 128 == 0 && LR % GATE_KCH == 0, "gr_mix_tiled: D must be a multiple of 128 and LR of 64");
    TORCH_CHECK(D > 0, "gr_mix_tiled: norm over an empty stream dimension");
    TORCH_CHECK(LR > 0, "gr_mix_tiled: LR must be a positive multiple of 64");
    TORCH_CHECK(proj_i8.size(0) == 2 && proj_i8.size(2) == HD && up_i8.size(0) == 2 && up_i8.size(1) == HD && w.numel() == HD, "gr_mix_tiled: dims");
    TORCH_CHECK(proj_sb.numel() == Mpad && up_sb.numel() == HD, "gr_mix_tiled: scales");
    TORCH_CHECK(M == LR + (post ? H : 0) && M <= Mpad, "gr_mix_tiled: proj rows must be LR (+ H with post)");
    TORCH_CHECK(Mpad % 64 == 0 && Mpad <= DOTS_MAXN, "gr_mix_tiled: proj rows must be padded to a multiple of 64, at most 512");
    TORCH_CHECK(dm_part.size(0) >= S && dm_part.size(1) >= Rpad && dm_part.size(2) == Mpad, "gr_mix_tiled: dm_part workspace");
    TORCH_CHECK(ss_part.size(0) >= S && ss_part.size(1) >= Rpad, "gr_mix_tiled: ss_part workspace");
    TORCH_CHECK(rmr.size(0) == R && rmr.size(1) == H, "gr_mix_tiled: rmr workspace");
    TORCH_CHECK(t_i8.size(0) == 2 && t_i8.size(1) == R && t_i8.size(2) == LR && t_s.size(0) == R && t_s.size(1) == LR / 64, "gr_mix_tiled: latent workspace");
    TORCH_CHECK(mixed.size(0) == R && mixed.size(1) == D, "gr_mix_tiled: mixed shape");
    if (post)
    {
        TORCH_CHECK_DTYPE(post.value(), kFloat);
        TORCH_CHECK(post.value().is_contiguous() && post.value().size(0) == R && post.value().size(1) == H, "gr_mix_tiled: post shape");
    }
    const bool fold = y_prev.has_value();
    TORCH_CHECK(fold == post_prev.has_value(), "gr_mix_tiled: y_prev and post_prev must both be given or both omitted");
    bool y_half = true;
    if (fold)
    {
        y_half = y_prev->dtype() == at::kHalf;
        if (!y_half) TORCH_CHECK_DTYPE(y_prev.value(), kFloat);
        TORCH_CHECK_DTYPE(post_prev.value(), kFloat);
        TORCH_CHECK(y_prev->is_contiguous() && post_prev->is_contiguous(), "gr_mix_tiled: contiguous y_prev/post_prev required");
        TORCH_CHECK(y_prev->numel() == (int64_t) R * D && post_prev->numel() == (int64_t) R * H, "gr_mix_tiled: y_prev/post_prev shape");
    }
    if (!R) return;

    const int dev = streams.device().index();

    float* s_p = (float*) streams.data_ptr();
    const void* w_p = w.data_ptr();
    const signed char* phi = (const signed char*) proj_i8.data_ptr();
    const signed char* plo = phi + (size_t) Mpad * (size_t) HD;
    const float* psb_p = (const float*) proj_sb.data_ptr();
    const signed char* uhi = (const signed char*) up_i8.data_ptr();
    const signed char* ulo = uhi + (size_t) HD * (size_t) LR;
    const float* usb_p = (const float*) up_sb.data_ptr();
    float* dm_p = (float*) dm_part.data_ptr();
    float* ss_p = (float*) ss_part.data_ptr();
    float* rmr_p = (float*) rmr.data_ptr();
    signed char* thi = (signed char*) t_i8.data_ptr();
    signed char* tlo = thi + (size_t) R * (size_t) LR;
    float* ts_p = (float*) t_s.data_ptr();
    float* post_p = post ? (float*) post.value().data_ptr() : nullptr;
    void* mixed_p = mixed.data_ptr();
    const void* y_p = fold ? y_prev->data_ptr() : nullptr;
    const float* post_prev_p = fold ? (const float*) post_prev->data_ptr() : nullptr;

    const int nb = (Mpad + DOTS_BN - 1) / DOTS_BN;
    TORCH_CHECK(nb >= 1 && nb <= 4, "gr_mix_tiled: unsupported Mpad");
    int kslice = D / q;

    int gx_a = (R + DOTS_BM - 1) / DOTS_BM;
    int gy_a = S;
    int gz_a = 1;
    int launch_nb = nb;
#if defined(USE_ROCM)
    if (!fold && nb > 1 && at::cuda::getDeviceProperties(dev)->major == 12)
    {
        gz_a = nb;
        launch_nb = 1;
    }
#endif
    {
        auto k = get_gr_dots_i8_kernel(dev, launch_nb, fold, fold && !y_half);
        void* args[] = {
            &s_p, &w_p, &phi, &plo, &psb_p, &y_p, &post_prev_p,
            &dm_p, &ss_p, &R, &D, &Mpad, &kslice, &Rpad
        };
        k->launch(gx_a, gy_a, gz_a, args, stream);
    }

    {
        float eps_f = (float) rms_eps;
        auto k = get_gr_latent_i8_kernel(dev, Mpad);
        void* args[] = {
            &dm_p, &ss_p, &rmr_p, &thi, &tlo, &ts_p, &post_p,
            &R, &D, &LR, &M, &Mpad, &S, &Rpad, &eps_f
        };
        k->launch(R, 1, 1, args, stream);
    }

    {
        auto k = get_gr_gate_i8_kernel(dev);
        int gx_c = (D / GATE_TD) * (Rpad / GATE_BM);
        void* args[] = {
            &s_p, &rmr_p, &w_p, &thi, &tlo, &ts_p, &uhi, &ulo, &usb_p,
            &mixed_p, &R, &D, &LR
        };
        k->launch(gx_c, 1, 1, args, stream);
    }
}
