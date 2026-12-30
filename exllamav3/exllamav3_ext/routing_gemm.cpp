// Pure-C++ host launcher for deterministic int8 router GEMM & weight quantization.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/routing_gemm.cuh.

#include "routing.cuh"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <string>

#include "util.h"
#include "rtc_kernel.h"

namespace {

constexpr int RG_BM = 128;
constexpr int RG_BN = 64;
constexpr int RG_THREADS = 512;
#if defined(USE_ROCM)
constexpr int RG_STAGES = 1;
#else
constexpr int RG_STAGES = 2;
#endif
constexpr int RG_KCH = 128;
constexpr int RG_A_BYTES = 2 * RG_BM * RG_KCH;
constexpr int RG_B_BYTES = 2 * RG_BN * RG_KCH;
constexpr int RG_S_BYTES = RG_BM * 4;
constexpr int RG_STAGE_BYTES = RG_A_BYTES + RG_B_BYTES + RG_S_BYTES;
constexpr int RG_SMEM = RG_STAGES * RG_STAGE_BYTES;
constexpr int RG_STATIC_ROWS = 64;

int rg_slices(int R, int E, int KC)
{
    const int tiles = CEIL_DIVIDE(E, RG_BN) * CEIL_DIVIDE(R, RG_BM);
    int S = 1;
    while (tiles * S < 256 && S < 8 && S * 2 <= KC) S *= 2;
    return S;
}

struct RGWorkspace { at::Tensor ahi, alo, sa, part; int K = 0, E = 0; };
// Leaked: a static array would free its tensors from a static destructor at exit, after the CUDA
// allocator has gone (a cudaMallocAsync free at teardown terminates the process)
RGWorkspace* const g_rg_ws = new RGWorkspace[32];

}  // namespace

bool routing_gemm_det_fits(const at::Tensor& hidden, const at::Tensor& gate_i8, const at::Tensor& gate_sb, const at::Tensor& scores)
{
    if (hidden.dtype() != at::kHalf || gate_i8.dtype() != at::kChar || gate_sb.dtype() != at::kFloat || scores.dtype() != at::kHalf) return false;
    if (!hidden.is_contiguous() || !gate_i8.is_contiguous() || !gate_sb.is_contiguous() || !scores.is_contiguous()) return false;
    if (((uintptr_t) hidden.data_ptr() | (uintptr_t) gate_i8.data_ptr()) & 15) return false;
    const int K = (int) hidden.size(-1);
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, hidden.get_device());
    if (cc_major < 8) return false;
    return K % 16 == 0 && gate_i8.dim() == 3 && gate_i8.size(0) == 2 && gate_i8.size(2) == K && gate_sb.numel() == gate_i8.size(1);
}

void routing_gemm_det_(const at::Tensor& hidden, const at::Tensor& gate_i8, const at::Tensor& gate_sb, at::Tensor& scores, cudaStream_t stream)
{
    int K = (int) hidden.size(-1);
    int R = 1;
    for (int i = 0; i < hidden.dim() - 1; ++i) R *= (int) hidden.size(i);
    int E = (int) gate_i8.size(1);
    int KC = CEIL_DIVIDE(K, RG_KCH);
    TORCH_CHECK(scores.numel() == (int64_t) R * E, "routing_gemm_det: scores shape");
    if (R == 0 || E == 0) return;
    if (K == 0) { scores.zero_(); return; }
    int S = rg_slices(R, E, KC);
    int kslice = CEIL_DIVIDE(KC, S) * RG_KCH;
    int S_eff = CEIL_DIVIDE(K, kslice);

    int dev = hidden.get_device();
    at::Tensor ahi, alo, sa, part;
    if (R <= RG_STATIC_ROWS)
    {
        RGWorkspace& ws = g_rg_ws[dev];
        if (ws.K != K || ws.E != E || !ws.ahi.defined() || ws.ahi.device() != hidden.device())
        {
            const int KCs = CEIL_DIVIDE(K, RG_KCH);
            const int Smax = rg_slices(1, E, KCs);
            auto opt = hidden.options();
            ws.ahi = at::empty({RG_STATIC_ROWS, K}, opt.dtype(at::kChar));
            ws.alo = at::empty({RG_STATIC_ROWS, K}, opt.dtype(at::kChar));
            ws.sa = at::empty({RG_STATIC_ROWS, KCs}, opt.dtype(at::kFloat));
            ws.part = at::empty({Smax, RG_STATIC_ROWS, E}, opt.dtype(at::kFloat));
            ws.K = K; ws.E = E;
        }
        ahi = ws.ahi; alo = ws.alo; sa = ws.sa; part = ws.part;
    }
    else
    {
        auto opt = hidden.options();
        ahi = at::empty({R, K}, opt.dtype(at::kChar));
        alo = at::empty({R, K}, opt.dtype(at::kChar));
        sa = at::empty({R, KC}, opt.dtype(at::kFloat));
        if (S_eff > 1) part = at::empty({S_eff, R, E}, opt.dtype(at::kFloat));
    }
    TORCH_CHECK(S_eff == 1 || part.numel() >= (int64_t) S_eff * R * E, "routing_gemm_det: partials workspace");

    auto kern_qa = rtc_get_or_compile(
        dev,
        "rg_quant_a",
        {"rtc_kernels/routing_gemm.cuh"},
        "quant_a_rtc",
        {{"KERNEL_KIND", "0"}},
        {},
        256, 1, 1,
        0
    );
    const void* a_ptr = hidden.data_ptr();
    void* ahi_ptr = ahi.data_ptr();
    void* alo_ptr = alo.data_ptr();
    void* sa_ptr = sa.data_ptr();
    void* args_qa[] = { &a_ptr, &ahi_ptr, &alo_ptr, &sa_ptr, &R, &K, &KC };
    kern_qa->launch(CEIL_DIVIDE(R * KC * 8, 256), 1, 1, args_qa, stream);

    auto kern_i8 = rtc_get_or_compile(
        dev,
        "rg_i8",
        {"rtc_kernels/routing_gemm.cuh"},
        "routing_gemm_i8_rtc",
        {{"KERNEL_KIND", "1"}},
        {},
        RG_THREADS, 1, 1,
        RG_SMEM
    );
    const void* bhi_ptr = gate_i8.data_ptr();
    const void* blo_ptr = (const int8_t*) bhi_ptr + (size_t) E * K;
    const void* sb_ptr = gate_sb.data_ptr();
    void* c_ptr = scores.data_ptr();
    void* part_ptr = S_eff > 1 ? part.data_ptr() : nullptr;
    void* args_i8[] =
    {
        &ahi_ptr, &alo_ptr, &sa_ptr,
        &bhi_ptr, &blo_ptr, &sb_ptr,
        &c_ptr, &part_ptr, &R, &E, &K, &KC, &kslice
    };
    kern_i8->launch(CEIL_DIVIDE(E, RG_BN), CEIL_DIVIDE(R, RG_BM), S_eff, args_i8, stream);

    if (S_eff > 1)
    {
        auto kern_red = rtc_get_or_compile(
            dev,
            "rg_reduce",
            {"rtc_kernels/routing_gemm.cuh"},
            "routing_gemm_reduce_rtc",
            {{"KERNEL_KIND", "2"}},
            {},
            256, 1, 1,
            0
        );
        int n = R * E;
        void* args_red[] = { &part_ptr, &c_ptr, &n, &S_eff };
        kern_red->launch(CEIL_DIVIDE(n, 256), 1, 1, args_red, stream);
    }
}

void routing_gemm_det
(
    const at::Tensor& hidden,
    const at::Tensor& gate_i8,
    const at::Tensor& gate_sb,
    at::Tensor scores
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(routing_gemm_det_fits(hidden, gate_i8, gate_sb, scores), "routing_gemm_det: half activations, (2, E, K) int8 gate, fp32 scales, contiguous and 16-byte aligned, K % 16 == 0");
    routing_gemm_det_(hidden, gate_i8, gate_sb, scores, stream);
}

void det_quant_weight
(
    const at::Tensor& w,
    at::Tensor w_i8,
    at::Tensor w_s
)
{
    const at::cuda::OptionalCUDAGuard device_guard(w.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(w, kHalf);
    TORCH_CHECK(w.dim() == 2 && w.is_contiguous() && w_i8.is_contiguous() && w_s.is_contiguous(), "det_quant_weight: layout");
    int N = (int) w.size(0), K = (int) w.size(1);
    TORCH_CHECK(w_i8.size(0) == 2 && w_i8.size(1) == N && w_i8.size(2) == K && w_s.numel() == N, "det_quant_weight: shapes");
    if (N == 0) return;

    const void* w_p = w.data_ptr();
    void* hi_p = w_i8.data_ptr();
    void* lo_p = (int8_t*) hi_p + (size_t) N * K;
    void* s_p = w_s.data_ptr();

    const bool vec_ok = K > 0 && (K & 7) == 0 && (((uintptr_t) w_p & 15) == 0) && (((uintptr_t) hi_p & 7) == 0) && (((uintptr_t) lo_p & 7) == 0);
    int dev = w.get_device();
    void* args[] = { &w_p, &hi_p, &lo_p, &s_p, &N, &K };

    if (vec_ok && K <= 512)
    {
        auto kern = rtc_get_or_compile(
            dev, "rg_quant_gate_warp_vec", {"rtc_kernels/routing_gemm.cuh"},
            "quant_gate_warp_vec_rtc", {{"KERNEL_KIND", "5"}}, {}, 256, 1, 1, 0
        );
        kern->launch(CEIL_DIVIDE(N, 8), 1, 1, args, stream);
    }
    else if (vec_ok)
    {
        auto kern = rtc_get_or_compile(
            dev, "rg_quant_gate_vec", {"rtc_kernels/routing_gemm.cuh"},
            "quant_gate_vec_rtc", {{"KERNEL_KIND", "4"}}, {}, 256, 1, 1, 0
        );
        kern->launch(N, 1, 1, args, stream);
    }
    else
    {
        auto kern = rtc_get_or_compile(
            dev, "rg_quant_gate", {"rtc_kernels/routing_gemm.cuh"},
            "quant_gate_rtc", {{"KERNEL_KIND", "3"}}, {}, 256, 1, 1, 0
        );
        kern->launch(N, 1, 1, args, stream);
    }
}

void det_quant_upx
(
    const at::Tensor& upx,
    at::Tensor w_i8,
    at::Tensor w_s
)
{
    const at::cuda::OptionalCUDAGuard device_guard(upx.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(upx, kHalf);
    TORCH_CHECK_DTYPE(w_i8, kChar);
    TORCH_CHECK_DTYPE(w_s, kFloat);
    TORCH_CHECK(upx.dim() == 4 && upx.size(3) == 4 && upx.is_contiguous() && w_i8.is_contiguous() && w_s.is_contiguous(),
                "det_quant_upx: layout");
    int N_quads = (int) (upx.size(0) * upx.size(1));
    int N = N_quads * 4;
    int LR = (int) upx.size(2);
    TORCH_CHECK(w_i8.size(0) == 2 && w_i8.size(1) == N && w_i8.size(2) == LR && w_s.numel() == N,
                "det_quant_upx: shapes");
    if (N == 0) return;

    auto kern = rtc_get_or_compile(
        upx.get_device(),
        "rg_det_quant_upx",
        {"rtc_kernels/routing_gemm.cuh"},
        "det_quant_upx_rtc",
        {{"KERNEL_KIND", "6"}},
        {},
        256, 1, 1,
        0
    );

    const void* upx_ptr = upx.data_ptr();
    void* hi_ptr = w_i8.data_ptr();
    void* lo_ptr = (int8_t*) hi_ptr + (size_t) N * LR;
    void* sb_ptr = w_s.data_ptr();
    void* args[] = { &upx_ptr, &hi_ptr, &lo_ptr, &sb_ptr, &N_quads, &LR };
    kern->launch(CEIL_DIVIDE(N_quads, 8), 1, 1, args, stream);
}

void det_math_test(const at::Tensor& x, at::Tensor y)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    int n = (int) x.numel();
    TORCH_CHECK(y.numel() == 3 * n, "det_math_test: y must hold 3 x n");
    if (n == 0) return;

    auto kern = rtc_get_or_compile(
        x.get_device(),
        "rg_det_math",
        {"rtc_kernels/routing_gemm.cuh"},
        "det_math_rtc",
        {{"KERNEL_KIND", "7"}},
        {},
        256, 1, 1,
        0
    );
    const void* x_ptr = x.data_ptr();
    void* y_ptr = y.data_ptr();
    void* args[] = { &x_ptr, &y_ptr, &n };
    kern->launch(CEIL_DIVIDE(n, 256), 1, 1, args, stream);
}
