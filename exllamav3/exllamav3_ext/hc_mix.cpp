#include "hc_mix.cuh"
#include "gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include "util.h"
#include "cuda_drv.h"
#include "rtc_kernel.h"

namespace
{

constexpr int NUM_THREADS = 256;
constexpr int NUM_THREADS_A = 64;
constexpr int HC_TILED_BM = 8;
constexpr int GR_THREADS_A = 128;

constexpr int GR_DECODE_THREADS_A = 64;
constexpr int GR_DECODE_TILED_THREADS_A = 128;
constexpr int GR_DECODE_TILED_JB = 4;
constexpr int GR_DECODE_UNROLL = 5;
constexpr int GR_DECODE_MAX_R = 8;
constexpr int GR_MAX_DEVICES = 32;

struct HcPendingApply
{
    const void* y;
    bool y_half;
    const float* post;
    const float* comb;
};

struct HcNormArgs
{
    const void* w;
    bool w_bf16;
    void* y;
    float eps;
    float constant_bias;
    float constant_scale;
};

// ---- RTC kernel cache getters -----------------------------------------------

std::shared_ptr<RTCKernel> get_hc_mix_partials_kernel(int device, int H, int M, bool fn_half)
{
    std::string key = "hc_mix_partials_h" + std::to_string(H)
                    + "_m" + std::to_string(M)
                    + "_fh" + (fn_half ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "hc_mix_partials_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_H", std::to_string(H)},
            {"K_M", std::to_string(M)},
            {"K_FN_HALF", fn_half ? "1" : "0"},
        },
        {}, NUM_THREADS_A, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_hc_mix_partials_tiled_kernel(int device, int H, int M, bool fn_half)
{
    int nt = (M == 4) ? 128 : 256;
    std::string key = "hc_mix_partials_tiled_h" + std::to_string(H)
                    + "_m" + std::to_string(M)
                    + "_fh" + (fn_half ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "hc_mix_partials_tiled_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_H", std::to_string(H)},
            {"K_M", std::to_string(M)},
            {"K_FN_HALF", fn_half ? "1" : "0"},
        },
        {}, nt, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_hc_apply_partials_kernel(int device, int H, int M, bool fn_half, bool y_fp32)
{
    std::string key = "hc_apply_partials_h" + std::to_string(H)
                    + "_m" + std::to_string(M)
                    + "_fh" + (fn_half ? "1" : "0")
                    + "_yf" + (y_fp32 ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "hc_apply_partials_rtc",
        {
            {"KERNEL_KIND", "2"},
            {"K_H", std::to_string(H)},
            {"K_M", std::to_string(M)},
            {"K_FN_HALF", fn_half ? "1" : "0"},
            {"K_Y_FP32", y_fp32 ? "1" : "0"},
        },
        {}, H * NUM_THREADS_A, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_hc_mix_finalize_kernel(int device, int H, int M, bool head, bool half_out, bool norm)
{
    std::string key = "hc_mix_finalize_h" + std::to_string(H)
                    + "_m" + std::to_string(M)
                    + "_hd" + (head ? "1" : "0")
                    + "_ho" + (half_out ? "1" : "0")
                    + "_nm" + (norm ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "hc_mix_finalize_rtc",
        {
            {"KERNEL_KIND", "3"},
            {"K_H", std::to_string(H)},
            {"K_M", std::to_string(M)},
            {"K_HEAD", head ? "1" : "0"},
            {"K_HALF_OUT", half_out ? "1" : "0"},
            {"K_NORM", norm ? "1" : "0"},
        },
        {}, NUM_THREADS, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_hc_apply_kernel(int device, int H, bool y_fp32, bool has_comb, bool xw)
{
    std::string key = "hc_apply_h" + std::to_string(H)
                    + "_yf" + (y_fp32 ? "1" : "0")
                    + "_cb" + (has_comb ? "1" : "0")
                    + "_xw" + (xw ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "hc_apply_rtc",
        {
            {"KERNEL_KIND", "4"},
            {"K_H", std::to_string(H)},
            {"K_Y_FP32", y_fp32 ? "1" : "0"},
            {"K_HAS_COMB", has_comb ? "1" : "0"},
            {"K_XW", xw ? "1" : "0"},
        },
        {}, NUM_THREADS, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gr_dots_kernel(int device, int H, bool weighted)
{
    std::string key = "gr_dots_h" + std::to_string(H) + "_w" + (weighted ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "gr_dots_rtc",
        {
            {"KERNEL_KIND", "5"},
            {"K_H", std::to_string(H)},
            {"K_WEIGHTED", weighted ? "1" : "0"},
        },
        {}, GR_THREADS_A, 1, 1, 0
    );
}

#if defined(USE_ROCM)
std::shared_ptr<RTCKernel> get_gr_dots_rows_rdna_kernel(int device, int H, int rb, int ni, bool weighted)
{
    std::string key = "gr_dots_rows_rdna_h" + std::to_string(H)
                    + "_rb" + std::to_string(rb)
                    + "_ni" + std::to_string(ni)
                    + "_w" + (weighted ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "gr_dots_rows_rdna_rtc",
        {
            {"KERNEL_KIND", "6"},
            {"K_H", std::to_string(H)},
            {"K_RB", std::to_string(rb)},
            {"K_NI", std::to_string(ni)},
            {"K_WEIGHTED", weighted ? "1" : "0"},
        },
        {}, GR_THREADS_A, 1, 1, 0
    );
}
#endif

std::shared_ptr<RTCKernel> get_gr_finalize_kernel(int device, int H, bool half_out)
{
    std::string key = "gr_finalize_h" + std::to_string(H) + "_ho" + (half_out ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "gr_finalize_rtc",
        {
            {"KERNEL_KIND", "7"},
            {"K_H", std::to_string(H)},
            {"K_HALF_OUT", half_out ? "1" : "0"},
        },
        {}, NUM_THREADS, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gr_dots_decode_kernel(int device, int H, int block_t, int unroll, int rb, bool weighted, bool fold_apply, bool y_fp32)
{
    std::string key = "gr_dots_dec_h" + std::to_string(H)
                    + "_bt" + std::to_string(block_t)
                    + "_u" + std::to_string(unroll)
                    + "_rb" + std::to_string(rb)
                    + "_w" + (weighted ? "1" : "0")
                    + "_fa" + (fold_apply ? "1" : "0")
                    + "_yf" + (y_fp32 ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "gr_dots_decode_rtc",
        {
            {"KERNEL_KIND", "8"},
            {"K_H", std::to_string(H)},
            {"K_BLOCK_T", std::to_string(block_t)},
            {"K_UNROLL", std::to_string(unroll)},
            {"K_RB", std::to_string(rb)},
            {"K_WEIGHTED", weighted ? "1" : "0"},
            {"K_FOLD_APPLY", fold_apply ? "1" : "0"},
            {"K_Y_FP32", y_fp32 ? "1" : "0"},
        },
        {}, block_t, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gr_dots_decode_tiled_kernel(int device, int H, int block_t, int jb, int rb, bool weighted, bool fold_apply, bool y_fp32)
{
    std::string key = "gr_dots_dec_tiled_h" + std::to_string(H)
                    + "_bt" + std::to_string(block_t)
                    + "_jb" + std::to_string(jb)
                    + "_rb" + std::to_string(rb)
                    + "_w" + (weighted ? "1" : "0")
                    + "_fa" + (fold_apply ? "1" : "0")
                    + "_yf" + (y_fp32 ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "gr_dots_decode_tiled_rtc",
        {
            {"KERNEL_KIND", "9"},
            {"K_H", std::to_string(H)},
            {"K_BLOCK_T", std::to_string(block_t)},
            {"K_JB", std::to_string(jb)},
            {"K_RB", std::to_string(rb)},
            {"K_WEIGHTED", weighted ? "1" : "0"},
            {"K_FOLD_APPLY", fold_apply ? "1" : "0"},
            {"K_Y_FP32", y_fp32 ? "1" : "0"},
        },
        {}, block_t, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gr_finalize_decode_kernel(int device, int H, int unroll, int rb, bool half_out, bool fold_apply, bool y_fp32, int cpb)
{
    std::string key = "gr_fin_dec_h" + std::to_string(H)
                    + "_u" + std::to_string(unroll)
                    + "_rb" + std::to_string(rb)
                    + "_ho" + (half_out ? "1" : "0")
                    + "_fa" + (fold_apply ? "1" : "0")
                    + "_yf" + (y_fp32 ? "1" : "0")
                    + "_cpb" + std::to_string(cpb);
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "gr_finalize_decode_rtc",
        {
            {"KERNEL_KIND", "10"},
            {"K_H", std::to_string(H)},
            {"K_UNROLL", std::to_string(unroll)},
            {"K_RB", std::to_string(rb)},
            {"K_HALF_OUT", half_out ? "1" : "0"},
            {"K_FOLD_APPLY", fold_apply ? "1" : "0"},
            {"K_Y_FP32", y_fp32 ? "1" : "0"},
            {"K_CPB", std::to_string(cpb)},
        },
        {}, H * 32 * cpb, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gr_norm_decode_kernel(int device, int H, bool weighted, bool fold_apply, bool y_fp32)
{
    std::string key = "gr_norm_dec_h" + std::to_string(H)
                    + "_w" + (weighted ? "1" : "0")
                    + "_fa" + (fold_apply ? "1" : "0")
                    + "_yf" + (y_fp32 ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "gr_norm_decode_rtc",
        {
            {"KERNEL_KIND", "11"},
            {"K_H", std::to_string(H)},
            {"K_WEIGHTED", weighted ? "1" : "0"},
            {"K_FOLD_APPLY", fold_apply ? "1" : "0"},
            {"K_Y_FP32", y_fp32 ? "1" : "0"},
        },
        {}, 256, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gr_dots_decode_mma_kernel(int device, int H, int nwarps)
{
    std::string key = "gr_dots_dec_mma_h" + std::to_string(H) + "_nw" + std::to_string(nwarps);
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "gr_dots_decode_mma_rtc",
        {
            {"KERNEL_KIND", "12"},
            {"K_H", std::to_string(H)},
            {"K_NWARPS", std::to_string(nwarps)},
        },
        {}, nwarps * 32, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gr_finalize_decode_mma_kernel(int device, int H, bool half_out)
{
    std::string key = "gr_fin_dec_mma_h" + std::to_string(H) + "_ho" + (half_out ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "gr_finalize_decode_mma_rtc",
        {
            {"KERNEL_KIND", "13"},
            {"K_H", std::to_string(H)},
            {"K_HALF_OUT", half_out ? "1" : "0"},
        },
        {}, H * 64, 1, 1, 0
    );
}

int gr_decode_mma_min_r(int device)
{
    static int mode = -1;
    if (mode < 0)
    {
        const char* e = std::getenv("EXL3_GR_DECODE_MMA");
        if (!e || !e[0]) mode = 1;
        else if (e[0] == '0') mode = 0;
        else
        {
            int v = std::atoi(e);
            mode = (v >= 2 && v <= GR_DECODE_MAX_R) ? v : 1;
        }
    }
    if (!mode) return GR_DECODE_MAX_R + 1;
    static int min_r[GR_MAX_DEVICES];
#if defined(USE_ROCM)
    static bool can_wmma[GR_MAX_DEVICES];
#endif
    static bool cc_known[GR_MAX_DEVICES];
    if (device < 0 || device >= GR_MAX_DEVICES) return GR_DECODE_MAX_R + 1;
    if (!cc_known[device])
    {
#if defined(USE_ROCM)
        cudaDeviceProp prop;
        const bool ok = (cudaGetDeviceProperties(&prop, device) == cudaSuccess &&
                         prop.warpSize == 32 && prop.major >= 11);
        can_wmma[device] = ok;
        min_r[device] = (ok && prop.major >= 12) ? 5 : (GR_DECODE_MAX_R + 1);
#else
        int major = exl3_gpu_cc_major(device);
        min_r[device] = (major >= 10) ? 3 : ((major >= 8) ? 2 : (GR_DECODE_MAX_R + 1));
#endif
        cc_known[device] = true;
    }
#if defined(USE_ROCM)
    if (!can_wmma[device]) return GR_DECODE_MAX_R + 1;
#endif
    if (mode >= 2) return mode;
    return min_r[device];
}

void* gr_get_norm_buf(int device, size_t need_elems)
{
    static std::mutex mu;
    static void* ptrs[GR_MAX_DEVICES] = {};
    static size_t caps[GR_MAX_DEVICES] = {};
    std::lock_guard<std::mutex> lk(mu);
    if (caps[device] < need_elems)
    {
        if (ptrs[device]) exl3_gpu_free(ptrs[device]);
        size_t alloc_elems = std::max(need_elems, (size_t) (8 * 4 * 4096));
        ptrs[device] = exl3_gpu_malloc(alloc_elems * sizeof(uint16_t), "gr_get_norm_buf");
        caps[device] = alloc_elems;
    }
    return ptrs[device];
}

#if !defined(USE_ROCM)

std::shared_ptr<RTCKernel> get_gr_mix_norm_apply_kernel(int device, bool has_apply, bool y_fp32)
{
    std::string key = "gr_mix_norm_apply_ha" + std::string(has_apply ? "1" : "0")
                    + "_yf" + (y_fp32 ? "1" : "0");
    return rtc_get_or_compile(
        device, key, {"rtc_kernels/hc_mix.cuh"}, "gr_mix_norm_apply_rtc",
        {
            {"KERNEL_KIND", "14"},
            {"K_HAS_APPLY", has_apply ? "1" : "0"},
            {"K_Y_FP32", y_fp32 ? "1" : "0"},
        },
        {}, 256, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gr_mix_silu_post_kernel(int device)
{
    return rtc_get_or_compile(
        device, "gr_mix_silu_post", {"rtc_kernels/hc_mix.cuh"}, "gr_mix_silu_post_rtc",
        {{"KERNEL_KIND", "15"}},
        {}, 256, 1, 1, 0
    );
}

std::shared_ptr<RTCKernel> get_gr_mix_gate_upx_kernel(int device)
{
    return rtc_get_or_compile(
        device, "gr_mix_gate_upx", {"rtc_kernels/hc_mix.cuh"}, "gr_mix_gate_upx_rtc",
        {{"KERNEL_KIND", "16"}},
        {}, 128, 1, 1, 0
    );
}

#endif // !defined(USE_ROCM)

#if defined(USE_ROCM)
bool gr_fin_cpb_auto_device()
{
    static int ok[64] = {};   // 0 = unknown, 1 = yes, 2 = no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!ok[dev])
    {
        cudaDeviceProp prop;
        ok[dev] = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                   std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0) ? 1 : 2;
    }
    return ok[dev] == 1;
}
#endif

int gr_fin_cpb(int R, int D)
{
#if defined(USE_ROCM)
    static const int mode = []{
        const char* e = std::getenv("EXL3_ROCM_GR_FIN_CPB");
        if (!e || !e[0]) return 0;
        const int v = std::atoi(e);
        return (v == 2 || v == 4) ? v : 1;
    }();
    const int cpb = mode ? mode : (gr_fin_cpb_auto_device() ? (R <= 4 ? 2 : 4) : 1);
    if (cpb > 1 && (D / 4) % cpb == 0) return cpb;
#else
    (void) R; (void) D;
#endif
    return 1;
}

void hc_mix_launch
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    float rms_eps,
    float hc_eps,
    int sinkhorn_iters,
    at::Tensor& partials,
    at::Tensor* post,
    at::Tensor* comb,
    at::Tensor& collapsed,
    const HcPendingApply* pend = nullptr,
    const HcNormArgs* nrm = nullptr,
    const float* pre_in = nullptr,
    float* pre_out = nullptr,
    int carry = 0,
    float post_eps = 0.0f,
    bool transpose_comb = true
)
{
    const Exl3DeviceGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK(streams.is_contiguous() && fn.is_contiguous(), "hc_mix: contiguous inputs required");
    int R = (int) streams.size(0);
    int H = (int) streams.size(1);
    int D = (int) streams.size(2);
    int row_len = H * D;
    int M = (int) fn.size(0);
    bool head = M == H;
    bool nocomb = M == 2 * H;
    TORCH_CHECK(H == 2 || H == 4, "hc_mix: H = 2 or 4 only");
    TORCH_CHECK(head || nocomb || M == 2 * H + H * H, "hc_mix: fn rows must be H, 2H or 2H + H^2");
    TORCH_CHECK(!nocomb || (!pend && !nrm && !carry), "hc_mix: no folds or carried weights without a comb matrix");
    TORCH_CHECK(fn.size(1) == row_len && D % 4 == 0, "hc_mix: dims");
    bool fn_half = fn.dtype() == at::kHalf;
    if (!fn_half) TORCH_CHECK_DTYPE(fn, kFloat);
    TORCH_CHECK_DTYPE(base, kFloat);
    TORCH_CHECK_DTYPE(scale, kFloat);
    TORCH_CHECK(D > 0, "hc_mix: norm over an empty stream dimension");
    TORCH_CHECK(partials.size(1) > 0, "hc_mix: partials workspace too small");

    bool half_out = collapsed.dtype() == at::kHalf;
    if (pend || nrm) TORCH_CHECK(!head && half_out, "hc_mix: folds are for the half-output mix");
    if (nrm) TORCH_CHECK(D / 4 <= 1024, "hc_mix: folded norm needs D <= 4096");
    if (head) TORCH_CHECK(H == 4, "hc_head: H = 4 only");
    if (!R) return;

    const int dev = streams.device().index();

    int n_chunks_a = (int) partials.size(1);
    int chunk_cols = ((row_len / n_chunks_a + 4 * NUM_THREADS_A - 1) / (4 * NUM_THREADS_A)) * (4 * NUM_THREADS_A);
    n_chunks_a = (row_len + chunk_cols - 1) / chunk_cols;
    TORCH_CHECK(n_chunks_a <= partials.size(1), "hc_mix: partials workspace too small");

    int chunks_c = std::min(32, std::max(1, 256 / R));
    int chunk_cols_c = ((D / chunks_c + 4 * NUM_THREADS - 1) / (4 * NUM_THREADS)) * (4 * NUM_THREADS);
    int n_chunks_c = (D + chunk_cols_c - 1) / chunk_cols_c;

    const float* streams_p = (const float*) streams.data_ptr();
    float* streams_mut_p = (float*) streams.data_ptr();
    const void* fn_p = fn.data_ptr();
    float* partials_p = (float*) partials.data_ptr();
    const float* base_p = (const float*) base.data_ptr();
    const float* scale_p = (const float*) scale.data_ptr();
    void* collapsed_p = collapsed.data_ptr();

    auto launch_partials = [&](int M_cur)
    {
        if (R > 32)
        {
            auto k = get_hc_mix_partials_tiled_kernel(dev, H, M_cur, fn_half);
            void* args[] = { &streams_p, &fn_p, &partials_p, &R, &row_len, &chunk_cols };
            k->launch(n_chunks_a, (R + HC_TILED_BM - 1) / HC_TILED_BM, 1, args, stream);
        }
        else
        {
            auto k = get_hc_mix_partials_kernel(dev, H, M_cur, fn_half);
            void* args[] = { &streams_p, &fn_p, &partials_p, &row_len, &chunk_cols };
            k->launch(n_chunks_a, R, 1, args, stream);
        }
    };

    auto launch_finalize = [&](int M_cur, bool is_head, bool is_half_out, bool is_norm,
                               int gx_f, int gy_f, int cc_c, float* post_p, float* comb_p,
                               const HcNormArgs* norm_args)
    {
        int tcomb = transpose_comb ? 1 : 0;
        const void* norm_w = norm_args ? norm_args->w : nullptr;
        int norm_w_bf16 = (norm_args && norm_args->w_bf16) ? 1 : 0;
        void* norm_y = norm_args ? norm_args->y : nullptr;
        float norm_eps = norm_args ? norm_args->eps : 0.0f;
        float norm_bias = norm_args ? norm_args->constant_bias : 0.0f;
        float norm_scale = norm_args ? norm_args->constant_scale : 1.0f;

        auto k = get_hc_mix_finalize_kernel(dev, H, M_cur, is_head, is_half_out, is_norm);
        void* args[] = {
            &streams_p, &partials_p, &base_p, &scale_p,
            &post_p, &comb_p, &collapsed_p,
            &D, &n_chunks_a, &cc_c, &rms_eps, &hc_eps, &sinkhorn_iters,
            &pre_in, &pre_out, &carry, &post_eps, &tcomb,
            &norm_w, &norm_w_bf16, &norm_y, &norm_eps, &norm_bias, &norm_scale
        };
        k->launch(gx_f, gy_f, 1, args, stream);
    };

    const int M_COMB = 2 * H + H * H;
    const int M_NOCOMB = 2 * H;

    if (pend || nrm)
    {
        const bool fusable = pend && (D % chunk_cols) == 0 && (n_chunks_a % H) == 0;
        if (pend && !fusable)
        {
            int chunks_p = std::min(32, std::max(1, 256 / R));
            int chunk_cols_p = ((D / chunks_p + 4 * NUM_THREADS - 1) / (4 * NUM_THREADS)) * (4 * NUM_THREADS);
            int gx_p = (D + chunk_cols_p - 1) / chunk_cols_p;
            const void* yp = pend->y;
            const float* pp = pend->post;
            const float* cp = pend->comb;
            const void* wn_null = nullptr;
            float* xw_null = nullptr;
            auto ka = get_hc_apply_kernel(dev, H, !pend->y_half, true, false);
            void* args[] = { &streams_mut_p, &yp, &pp, &cp, &wn_null, &xw_null, &D, &chunk_cols_p };
            ka->launch(gx_p, R, 1, args, stream);
        }
        if (fusable)
        {
            const void* yp = pend->y;
            const float* pp = pend->post;
            const float* cp = pend->comb;
            auto kf = get_hc_apply_partials_kernel(dev, H, M_COMB, fn_half, !pend->y_half);
            void* args[] = {
                &streams_mut_p, &yp, &pp, &cp, &fn_p, &partials_p,
                &row_len, &chunk_cols, &n_chunks_a
            };
            kf->launch(n_chunks_a / H, R, 1, args, stream);
        }
        else
        {
            launch_partials(M_COMB);
        }
        float* post_p = (float*) post->data_ptr();
        float* comb_p = (float*) comb->data_ptr();
        if (nrm)
        {
            int chunk_cols_c_n = ((D + 3) / 4) * 4;
            launch_finalize(M_COMB, false, true, true, 1, R, chunk_cols_c_n, post_p, comb_p, nrm);
        }
        else
        {
            launch_finalize(M_COMB, false, true, false, n_chunks_c, R, chunk_cols_c, post_p, comb_p, nullptr);
        }
        return;
    }

    if (nocomb)
    {
        launch_partials(M_NOCOMB);
        float* post_p = (float*) post->data_ptr();
        launch_finalize(M_NOCOMB, false, half_out, false, n_chunks_c, R, chunk_cols_c, post_p, nullptr, nullptr);
    }
    else if (!head)
    {
        launch_partials(M_COMB);
        float* post_p = (float*) post->data_ptr();
        float* comb_p = (float*) comb->data_ptr();
        launch_finalize(M_COMB, false, half_out, false, n_chunks_c, R, chunk_cols_c, post_p, comb_p, nullptr);
    }
    else
    {
        launch_partials(4);
        launch_finalize(4, true, half_out, false, n_chunks_c, R, chunk_cols_c, nullptr, nullptr, nullptr);
    }
}

} // namespace

int hc_mix_num_chunks(int R, int row_len)
{
    if (row_len <= 0) return 0;
    int chunks_a = std::min(128, std::max(1, 512 / std::max(R, 1)));
    int chunk_cols = ((row_len / chunks_a + 4 * NUM_THREADS_A - 1) / (4 * NUM_THREADS_A)) * (4 * NUM_THREADS_A);
    return (row_len + chunk_cols - 1) / chunk_cols;
}

void hc_mix
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor collapsed,
    bool transpose_comb
)
{
    hc_mix_launch(
        streams, fn, base, scale, (float) rms_eps, (float) hc_eps, (int) sinkhorn_iters,
        partials, &post, &comb, collapsed, nullptr, nullptr, nullptr, nullptr, 0, 0.0f, transpose_comb);
}

void hc_mix_nocomb
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    double post_eps,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor collapsed
)
{
    TORCH_CHECK(streams.dim() == 3 && fn.size(0) == 2 * streams.size(1), "hc_mix_nocomb: fn must have 2H rows");
    TORCH_CHECK(base.numel() == fn.size(0) && scale.numel() >= 2, "hc_mix_nocomb: base and scale shapes");
    TORCH_CHECK(partials.dim() == 3 && partials.size(0) == streams.size(0) && partials.size(2) == fn.size(0) + 1,
                "hc_mix_nocomb: partials shape");
    TORCH_CHECK_DTYPE(post, kFloat);
    TORCH_CHECK(post.is_contiguous() && post.numel() == streams.size(0) * streams.size(1), "hc_mix_nocomb: post shape");
    TORCH_CHECK(collapsed.is_contiguous() && collapsed.numel() == streams.size(0) * streams.size(2),
                "hc_mix_nocomb: collapsed shape");
    hc_mix_launch(
        streams, fn, base, scale, (float) rms_eps, (float) hc_eps, 0,
        partials, &post, nullptr, collapsed, nullptr, nullptr, nullptr, nullptr, 0, (float) post_eps);
}

void hc_mix_carry
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor collapsed,
    const c10::optional<at::Tensor>& pre_in,
    at::Tensor pre_out
)
{
    const int R = (int) streams.size(0);
    const int H = (int) streams.size(1);
    TORCH_CHECK_DTYPE(pre_out, kFloat);
    TORCH_CHECK(pre_out.is_contiguous() && pre_out.numel() == (int64_t) R * H, "hc_mix_carry: pre_out shape");
    const float* pre_in_p = nullptr;
    if (pre_in.has_value())
    {
        TORCH_CHECK_DTYPE(pre_in.value(), kFloat);
        TORCH_CHECK(pre_in->is_contiguous() && pre_in->numel() == (int64_t) R * H, "hc_mix_carry: pre_in shape");
        pre_in_p = (const float*) pre_in->data_ptr();
    }
    hc_mix_launch(
        streams, fn, base, scale, (float) rms_eps, (float) hc_eps, (int) sinkhorn_iters,
        partials, &post, &comb, collapsed, nullptr, nullptr,
        pre_in_p, (float*) pre_out.data_ptr(), pre_in_p ? 1 : 2);
}

void hc_mix_fused
(
    at::Tensor x,
    const c10::optional<at::Tensor>& y,
    const c10::optional<at::Tensor>& post_a,
    const c10::optional<at::Tensor>& comb_a,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor collapsed,
    const c10::optional<at::Tensor>& norm_w,
    const c10::optional<at::Tensor>& norm_y,
    double norm_eps,
    double norm_bias,
    double norm_scale,
    bool transpose_comb
)
{
    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK(x.dim() == 3 && (x.size(1) == 2 || x.size(1) == 4) && x.is_contiguous(),
                "hc_mix_fused: x must be (R, 2|4, D) contiguous");
    const int R = (int) x.size(0);
    const int H = (int) x.size(1);
    const int D = (int) x.size(2);

    HcPendingApply pend {};
    const HcPendingApply* pend_p = nullptr;
    if (y.has_value())
    {
        TORCH_CHECK(post_a.has_value() && comb_a.has_value(), "hc_mix_fused: a pending apply needs y, post and comb");
        TORCH_CHECK_DTYPE(post_a.value(), kFloat);
        TORCH_CHECK_DTYPE(comb_a.value(), kFloat);
        TORCH_CHECK(y->is_contiguous() && post_a->is_contiguous() && comb_a->is_contiguous(), "hc_mix_fused: contiguous inputs required");
        TORCH_CHECK(y->size(0) == R && y->size(-1) == D && y->numel() == (int64_t) R * D &&
                    post_a->size(0) == R && post_a->numel() == (int64_t) R * H &&
                    comb_a->size(0) == R && comb_a->numel() == (int64_t) R * H * H, "hc_mix_fused: shapes");
        const bool y_half = y->dtype() == at::kHalf;
        if (!y_half) TORCH_CHECK_DTYPE(y.value(), kFloat);
        pend = { y->data_ptr(), y_half, (const float*) post_a->data_ptr(), (const float*) comb_a->data_ptr() };
        pend_p = &pend;
    }

    HcNormArgs nrm {};
    const HcNormArgs* nrm_p = nullptr;
    if (norm_y.has_value())
    {
        TORCH_CHECK_DTYPE(norm_y.value(), kHalf);
        TORCH_CHECK(norm_y->is_contiguous() && norm_y->numel() == (int64_t) R * D, "hc_mix_fused: norm_y shape");
        bool w_bf16 = false;
        const void* w = nullptr;
        if (norm_w.has_value())
        {
            TORCH_CHECK(norm_w->numel() == D && norm_w->is_contiguous(), "hc_mix_fused: norm weight shape");
            w_bf16 = norm_w->dtype() == at::kBFloat16;
            if (!w_bf16) TORCH_CHECK_DTYPE(norm_w.value(), kHalf);
            w = norm_w->data_ptr();
        }
        nrm = { w, w_bf16, norm_y->data_ptr(), (float) norm_eps, (float) norm_bias, (float) norm_scale };
        nrm_p = &nrm;
    }

    hc_mix_launch(
        x, fn, base, scale, (float) rms_eps, (float) hc_eps, (int) sinkhorn_iters,
        partials, &post, &comb, collapsed, pend_p, nrm_p, nullptr, nullptr, 0, 0.0f, transpose_comb);
}

void hc_head
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    at::Tensor partials,
    at::Tensor collapsed
)
{
    hc_mix_launch(
        streams, fn, base, scale, (float) rms_eps, (float) hc_eps, 0,
        partials, nullptr, nullptr, collapsed);
}

void hc_apply
(
    at::Tensor x,
    const at::Tensor& y,
    const at::Tensor& post,
    const c10::optional<at::Tensor>& comb,
    const c10::optional<at::Tensor>& wn,
    c10::optional<at::Tensor> xw
)
{
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK_DTYPE(post, kFloat);
    TORCH_CHECK_FLOAT_HALF(y);
    TORCH_CHECK_DIM(x, 3);
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && post.is_contiguous(), "hc_apply: contiguous inputs required");
    int R = (int) x.size(0);
    int H = (int) x.size(1);
    int D = (int) x.size(2);
    TORCH_CHECK(H == 2 || H == 4, "hc_apply: H = 2 or 4 only");
    TORCH_CHECK(D % 4 == 0, "hc_apply: dims");
    TORCH_CHECK(y.size(0) == R && y.size(-1) == D && y.numel() == (int64_t) R * D, "hc_apply: y shape");
    TORCH_CHECK(post.size(0) == R && post.numel() == (int64_t) R * H, "hc_apply: gate shapes");
    const float* comb_p = nullptr;
    if (comb)
    {
        TORCH_CHECK_DTYPE(comb.value(), kFloat);
        TORCH_CHECK(comb.value().is_contiguous() && comb.value().size(0) == R && comb.value().numel() == (int64_t) R * H * H,
                    "hc_apply: comb shape");
        comb_p = (const float*) comb.value().data_ptr();
    }
    const void* wn_p = nullptr;
    float* xw_p = nullptr;
    if (xw)
    {
        TORCH_CHECK(wn, "hc_apply: xw needs wn");
        TORCH_CHECK_DTYPE(wn.value(), kHalf);
        TORCH_CHECK_DTYPE(xw.value(), kFloat);
        TORCH_CHECK(wn.value().is_contiguous() && wn.value().numel() == H * D, "hc_apply: wn shape");
        TORCH_CHECK(xw.value().is_contiguous() && xw.value().sizes() == x.sizes(), "hc_apply: xw shape");
        wn_p = wn.value().data_ptr();
        xw_p = (float*) xw.value().data_ptr();
    }
    TORCH_CHECK(!(comb_p && xw_p), "hc_apply: xw is for the comb-less (GatedResidual) form");
    if (!R || !D) return;

    int chunks_c = std::min(32, std::max(1, 256 / R));
    int chunk_cols = ((D / chunks_c + 4 * NUM_THREADS - 1) / (4 * NUM_THREADS)) * (4 * NUM_THREADS);
    int n_chunks = (D + chunk_cols - 1) / chunk_cols;

    const int dev = x.device().index();
    bool y_fp32 = (y.dtype() != at::kHalf);
    float* x_p = (float*) x.data_ptr();
    const void* y_p = y.data_ptr();
    const float* post_p = (const float*) post.data_ptr();

    auto k = get_hc_apply_kernel(dev, H, y_fp32, comb_p != nullptr, xw_p != nullptr);
    void* args[] = { &x_p, &y_p, &post_p, &comb_p, &wn_p, &xw_p, &D, &chunk_cols };
    k->launch(n_chunks, R, 1, args, stream);
}

void gr_mix
(
    at::Tensor streams,
    const c10::optional<at::Tensor>& wstreams,
    const at::Tensor& fn,
    const at::Tensor& upt,
    const at::Tensor& w,
    double rms_eps,
    at::Tensor dots,
    c10::optional<at::Tensor> post,
    at::Tensor mixed,
    const c10::optional<at::Tensor>& y_prev,
    const c10::optional<at::Tensor>& post_prev
)
{
    const Exl3DeviceGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK_DTYPE(fn, kHalf);
    TORCH_CHECK_DTYPE(upt, kHalf);
    TORCH_CHECK_DTYPE(w, kHalf);
    TORCH_CHECK_DTYPE(dots, kFloat);
    TORCH_CHECK(streams.is_contiguous() && fn.is_contiguous() && upt.is_contiguous() &&
                w.is_contiguous() && dots.is_contiguous(), "gr_mix: contiguous inputs required");
    int R = (int) streams.size(0);
    int H = (int) streams.size(1);
    int D = (int) streams.size(2);
    int M = (int) fn.size(0);
    TORCH_CHECK(upt.dim() == 4 && upt.size(0) == H && upt.size(1) == D / 4 && upt.size(3) == 4,
                "gr_mix: upt must be the (H, D / 4, LR, 4) repacked layout");
    int LR = (int) upt.size(2);
    TORCH_CHECK(H == 4, "gr_mix: H = 4 only");
    TORCH_CHECK(D % 8 == 0, "gr_mix: dims");
    TORCH_CHECK(M == LR + (post ? H : 0), "gr_mix: fn rows must be LR (+ H with post)");
    TORCH_CHECK(fn.size(1) == H * D && w.numel() == H * D, "gr_mix: dims");
    TORCH_CHECK(dots.size(0) == R && dots.size(1) == M + 1 && dots.size(2) == H, "gr_mix: dots shape");
    TORCH_CHECK(y_prev.has_value() == post_prev.has_value(), "gr_mix: y_prev and post_prev must be passed together");
    TORCH_CHECK(!(wstreams && y_prev), "gr_mix: wstreams cannot be combined with folded y_prev");

    const float* ws_p = nullptr;
    if (wstreams)
    {
        TORCH_CHECK_DTYPE(wstreams.value(), kFloat);
        TORCH_CHECK(wstreams.value().is_contiguous() && wstreams.value().sizes() == streams.sizes(), "gr_mix: wstreams shape");
        ws_p = (const float*) wstreams.value().data_ptr();
    }
    const void* yp_p = nullptr;
    const float* pp_p = nullptr;
    bool yp_half = false;
    if (y_prev)
    {
        TORCH_CHECK_FLOAT_HALF(y_prev.value());
        TORCH_CHECK_DTYPE(post_prev.value(), kFloat);
        TORCH_CHECK(y_prev->is_contiguous() && post_prev->is_contiguous(), "gr_mix: contiguous y_prev/post_prev required");
        TORCH_CHECK(y_prev->size(0) == R && y_prev->size(-1) == D && y_prev->numel() == (int64_t) R * D, "gr_mix: y_prev shape");
        TORCH_CHECK(post_prev->size(0) == R && post_prev->numel() == (int64_t) R * H, "gr_mix: post_prev shape");
        TORCH_CHECK(!post || post->data_ptr() != post_prev->data_ptr(), "gr_mix: post and post_prev must not alias");
        TORCH_CHECK(mixed.data_ptr() != y_prev->data_ptr(), "gr_mix: mixed and y_prev must not alias");
        yp_p = y_prev->data_ptr();
        pp_p = (const float*) post_prev->data_ptr();
        yp_half = y_prev->dtype() == at::kHalf;
    }
    TORCH_CHECK(D > 0, "gr_mix: norm over an empty stream dimension");
    if (!R) return;

    const int dev = streams.device().index();
    const void* w_p = w.data_ptr();
    float* s_p = (float*) streams.data_ptr();
    const float* s_cp = (const float*) streams.data_ptr();
    const void* fn_p = fn.data_ptr();
    const void* up_p = upt.data_ptr();
    float* dots_p = (float*) dots.data_ptr();
    float* post_p = post ? (float*) post.value().data_ptr() : nullptr;
    void* mix_p = mixed.data_ptr();
    const bool hout = mixed.dtype() == at::kHalf;
    float eps_f = (float) rms_eps;

    const size_t smem_dec = (size_t) (R * LR + R * 4) * sizeof(float);
    const bool fast = R <= GR_DECODE_MAX_R && LR > 0 && (LR % 2 == 0) && smem_dec <= 48 * 1024;
    const bool fold_fast = fast && yp_p != nullptr;
    if (yp_p != nullptr && !fold_fast)
    {
        hc_apply(streams, y_prev.value(), post_prev.value(), c10::nullopt, c10::nullopt, c10::nullopt);
        yp_p = nullptr;
        pp_p = nullptr;
    }

    if (fast)
    {
        const size_t smem_mma = (size_t) R * (size_t) (LR + 8) * sizeof(uint16_t);
        if (R >= gr_decode_mma_min_r(dev) && (D % 64 == 0) && (LR % 16 == 0) && smem_mma <= 32 * 1024)
        {
            void* norm_p = gr_get_norm_buf(dev, (size_t) R * 4 * (size_t) D);
            bool y_fp32 = fold_fast ? !yp_half : true;
            bool weighted = !fold_fast && (ws_p != nullptr);
            const float* ws_arg = weighted ? ws_p : nullptr;
            const void* y_arg = fold_fast ? yp_p : nullptr;
            const float* pp_arg = fold_fast ? pp_p : nullptr;

            {
                auto kn = get_gr_norm_decode_kernel(dev, 4, weighted, fold_fast, y_fp32);
                void* args[] = { &s_p, &ws_arg, &w_p, &y_arg, &pp_arg, &norm_p, &D, &eps_f };
                kn->launch(4, R, 1, args, stream);
            }
            {
#if defined(USE_ROCM)
                const int grid_dm = ((M + 15) / 16) * 4;
#else
                const int grid_dm = ((M + 7) / 8) * 4;
#endif
                auto kd = get_gr_dots_decode_mma_kernel(dev, 4, 8);
                void* args[] = { &norm_p, &fn_p, &dots_p, &M, &D, &R };
                kd->launch(grid_dm, 1, 1, args, stream);
            }
            {
                const int grid_fm = D / 16;
                auto kf = get_gr_finalize_decode_mma_kernel(dev, 4, hout);
                void* args[] = { &norm_p, &dots_p, &up_p, &post_p, &mix_p, &D, &LR, &R };
                kf->launch(grid_fm, 1, 1, args, stream, (int) smem_mma);
            }
            return;
        }

#if !defined(USE_ROCM)
        const int grid_a = M * 4 + 4;
#endif
        const int grid_a_tiled = ((M + GR_DECODE_TILED_JB - 1) / GR_DECODE_TILED_JB) * 4 + 4;
        const int grid_c = D / 4;
        const int fin_cpb = gr_fin_cpb(R, D);
        const int rb = (R == 1) ? 1 : (R == 2 ? 2 : (R <= 4 ? 4 : 8));
        const bool y_fp32 = fold_fast ? !yp_half : true;
        const bool weighted = !fold_fast && (ws_p != nullptr);
        const float* ws_arg = weighted ? ws_p : nullptr;
        const void* y_arg = fold_fast ? yp_p : nullptr;
        const float* pp_arg = fold_fast ? pp_p : nullptr;

        if (rb == 1)
        {
#if defined(USE_ROCM)
            auto kd = get_gr_dots_decode_tiled_kernel(dev, 4, GR_DECODE_THREADS_A, GR_DECODE_TILED_JB, 1, weighted, fold_fast, y_fp32);
            void* args[] = { &s_cp, &ws_arg, &fn_p, &w_p, &y_arg, &pp_arg, &dots_p, &M, &D, &R };
            kd->launch(grid_a_tiled, 1, 1, args, stream);
#else
            auto kd = get_gr_dots_decode_kernel(dev, 4, GR_DECODE_THREADS_A, GR_DECODE_UNROLL, 1, weighted, fold_fast, y_fp32);
            void* args[] = { &s_cp, &ws_arg, &fn_p, &w_p, &y_arg, &pp_arg, &dots_p, &M, &D, &R };
            kd->launch(grid_a, 1, 1, args, stream);
#endif
        }
        else
        {
            auto kd = get_gr_dots_decode_tiled_kernel(dev, 4, GR_DECODE_TILED_THREADS_A, GR_DECODE_TILED_JB, rb, weighted, fold_fast, y_fp32);
            void* args[] = { &s_cp, &ws_arg, &fn_p, &w_p, &y_arg, &pp_arg, &dots_p, &M, &D, &R };
            kd->launch(grid_a_tiled, 1, 1, args, stream);
        }

        {
            auto kf = get_gr_finalize_decode_kernel(dev, 4, GR_DECODE_UNROLL, rb, hout, fold_fast, y_fp32, fin_cpb);
            void* args[] = { &s_p, &y_arg, &pp_arg, &dots_p, &up_p, &w_p, &post_p, &mix_p, &D, &LR, &R, &eps_f };
            kf->launch(grid_c / fin_cpb, 1, 1, args, stream, (int) smem_dec);
        }
        return;
    }

    bool launched_dots = false;
#if defined(USE_ROCM)
    {
        constexpr int RB_ROCM = 4;
        const int ni = (D / 8 + GR_THREADS_A - 1) / GR_THREADS_A;
        if (ni >= 1 && ni <= 3 && (D % 8) == 0)
        {
            auto kd = get_gr_dots_rows_rdna_kernel(dev, 4, RB_ROCM, ni, ws_p != nullptr);
            void* args[] = { &s_cp, &ws_p, &fn_p, &w_p, &dots_p, &M, &D };
            kd->launch((M + RB_ROCM - 1) / RB_ROCM + 1, R, 1, args, stream);
            launched_dots = true;
        }
    }
#endif
    if (!launched_dots)
    {
        auto kd = get_gr_dots_kernel(dev, 4, ws_p != nullptr);
        void* args[] = { &s_cp, &ws_p, &fn_p, &w_p, &dots_p, &M, &D };
        kd->launch(M + 1, R, 1, args, stream);
    }

    const int gran = 4 * (NUM_THREADS / 32);
    int chunks_c = std::max(1, std::min((D + gran - 1) / gran, 512 / R));
    int chunk_cols = ((D / chunks_c + gran - 1) / gran) * gran;
    int n_chunks = (D + chunk_cols - 1) / chunk_cols;
    size_t smem = (size_t) LR * sizeof(float);
    {
        auto kf = get_gr_finalize_kernel(dev, 4, hout);
        if (smem > 48 * 1024) kf->set_max_dynamic_smem(smem);
        void* args[] = { &s_cp, &dots_p, &up_p, &w_p, &post_p, &mix_p, &D, &LR, &chunk_cols, &eps_f };
        kf->launch(n_chunks, R, 1, args, stream, (int) smem);
    }
}

#if !defined(USE_ROCM)

void gr_mix_norm_apply
(
    at::Tensor s3,
    const c10::optional<at::Tensor>& y_prev,
    const c10::optional<at::Tensor>& post_prev,
    const at::Tensor& w_h,
    at::Tensor xw_out,
    double eps
)
{
    const Exl3DeviceGuard device_guard(s3.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    int R = (int) s3.size(0);
    int H = (int) s3.size(1);
    int D = (int) s3.size(2);
    int blocks = R * H;
    if (blocks == 0) return;
    TORCH_CHECK((D & 3) == 0, "gr_mix_norm_apply: D must be a multiple of 4");
    bool has_apply = y_prev.has_value() && y_prev->defined();
    TORCH_CHECK(has_apply == (post_prev.has_value() && post_prev->defined()), "gr_mix_norm_apply: y_prev/post_prev mismatch");

    const int dev = s3.device().index();
    bool y_fp32 = has_apply && (y_prev->dtype() == at::kFloat);
    float* s3_p = (float*) s3.data_ptr();
    const void* yp = has_apply ? y_prev->data_ptr() : nullptr;
    const float* pp = has_apply ? (const float*) post_prev->data_ptr() : nullptr;
    const void* wp = w_h.data_ptr();
    void* xwp = xw_out.data_ptr();
    float eps_f = (float) eps;

    auto k = get_gr_mix_norm_apply_kernel(dev, has_apply, y_fp32);
    void* args[] = { &s3_p, &yp, &pp, &wp, &xwp, &R, &H, &D, &eps_f };
    k->launch(blocks, 1, 1, args, stream);
}

void gr_mix_silu_post
(
    const at::Tensor& dm,
    at::Tensor t_out,
    c10::optional<at::Tensor> post_out,
    int64_t H_arg
)
{
    const Exl3DeviceGuard device_guard(dm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    int R = (int) dm.size(0);
    int M = (int) dm.size(1);
    int RANK = (int) t_out.size(1);
    int H = (int) H_arg;
    if (R == 0) return;

    const int dev = dm.device().index();
    const void* dm_p = dm.data_ptr();
    void* t_p = t_out.data_ptr();
    float* pp = (post_out.has_value() && post_out->defined()) ? (float*) post_out->data_ptr() : nullptr;

    auto k = get_gr_mix_silu_post_kernel(dev);
    void* args[] = { &dm_p, &t_p, &pp, &R, &M, &RANK, &H };
    k->launch(R, 1, 1, args, stream);
}

void gr_mix_gate_upx
(
    const at::Tensor& t_in,
    const at::Tensor& upx_h,
    const at::Tensor& xw_in,
    at::Tensor mixed_out
)
{
    const Exl3DeviceGuard device_guard(t_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    int R = (int) t_in.size(0);
    int RANK = (int) t_in.size(1);
    int H = (int) upx_h.size(0);
    int D = (int) mixed_out.size(1);
    if (R == 0) return;
    TORCH_CHECK((D & 31) == 0 && (RANK & 15) == 0, "gr_mix_gate_upx: D%32==0 and RANK%16==0 required");

    const int dev = t_in.device().index();
    const void* t_p = t_in.data_ptr();
    const void* u_p = upx_h.data_ptr();
    const void* xw_p = xw_in.data_ptr();
    void* m_p = mixed_out.data_ptr();
    size_t smem_bytes = (size_t) (16 * RANK + 512) * sizeof(uint16_t);

    auto k = get_gr_mix_gate_upx_kernel(dev);
    if (smem_bytes > 48 * 1024) k->set_max_dynamic_smem(smem_bytes);
    void* args[] = { &t_p, &u_p, &xw_p, &m_p, &R, &H, &D, &RANK };
    k->launch(D / 32, (R + 15) / 16, 1, args, stream, (int) smem_bytes);
}

#else

void gr_mix_norm_apply(at::Tensor, const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&, const at::Tensor&, at::Tensor, double)
{
    TORCH_CHECK(false, "gr_mix_norm_apply is CUDA-only");
}
void gr_mix_silu_post(const at::Tensor&, at::Tensor, c10::optional<at::Tensor>, int64_t)
{
    TORCH_CHECK(false, "gr_mix_silu_post is CUDA-only");
}
void gr_mix_gate_upx(const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor)
{
    TORCH_CHECK(false, "gr_mix_gate_upx is CUDA-only");
}

#endif
