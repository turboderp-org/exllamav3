// Pure-C++ host launcher for Turing (sm_75+) Flash-Attention forward (head_dim 256).
// Device kernel is runtime-compiled via NVRTC from rtc_kernels/fa75.cuh.

#if !defined(USE_ROCM)

#include "fa75.cuh"
#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

#include "../rtc_kernel.h"

namespace {

constexpr int FA75_HD = 256;
constexpr int FA75_BM = 64;
constexpr int FA75_NTHREADS = 128;

}  // namespace

void fa75_fwd(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor o, double scale, bool causal)
{
    const at::cuda::OptionalCUDAGuard guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(q.dtype() == at::kHalf && k.dtype() == at::kHalf && v.dtype() == at::kHalf && o.dtype() == at::kHalf, "fp16");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && o.dim() == 3, "3-d tensors");
    TORCH_CHECK(q.size(2) == FA75_HD && k.size(2) == FA75_HD && v.size(2) == FA75_HD, "head_dim 256");
    TORCH_CHECK(q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1 && o.is_contiguous(), "contiguous head dim");
    TORCH_CHECK(q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0 && k.stride(0) % 8 == 0 && k.stride(1) % 8 == 0 &&
                v.stride(0) % 8 == 0 && v.stride(1) % 8 == 0, "16-byte aligned strides");
    int Tq = (int) q.size(0), Hq = (int) q.size(1), Tkv = (int) k.size(0), Hkv = (int) k.size(1);
    TORCH_CHECK(Hq % Hkv == 0 && v.size(0) == Tkv && v.size(1) == Hkv, "shapes");
    if (Tq == 0 || Hq == 0) return;

    auto kern = rtc_get_or_compile(
        q.get_device(),
        "fa75_fwd",
        {"rtc_kernels/fa75.cuh"},
        "fa75_rtc",
        {},
        {},
        FA75_NTHREADS, 1, 1,
        0
    );

    const void* q_ptr = q.data_ptr();
    int64_t q_row = q.stride(0), q_head = q.stride(1);
    const void* k_ptr = k.data_ptr();
    int64_t k_row = k.stride(0), k_head = k.stride(1);
    const void* v_ptr = v.data_ptr();
    int64_t v_row = v.stride(0), v_head = v.stride(1);
    void* o_ptr = o.data_ptr();
    void* po_ptr = nullptr;
    void* pml_ptr = nullptr;
    int n_bh = 0, bh0 = 0, resume = 0;
    float scale_log2 = (float) (scale * 1.4426950408889634);
    int causal_i = causal ? 1 : 0;
    int offs = Tkv - Tq;

    void* args[] =
    {
        &q_ptr, &q_row, &q_head,
        &k_ptr, &k_row, &k_head,
        &v_ptr, &v_row, &v_head,
        &o_ptr, &po_ptr, &pml_ptr, &n_bh, &bh0, &resume,
        &Tq, &Tkv, &Hq, &Hkv, &scale_log2, &causal_i, &offs
    };
    kern->launch((Tq + FA75_BM - 1) / FA75_BM, Hq, 1, args, stream);
}

void fa75_fwd_slice(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor partial_o, at::Tensor partial_ml,
                    int64_t n_bh, int64_t bh0, double scale, int64_t offs, bool resume)
{
    const at::cuda::OptionalCUDAGuard guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(q.dtype() == at::kHalf && k.dtype() == at::kHalf && v.dtype() == at::kHalf, "fp16");
    TORCH_CHECK(partial_o.dtype() == at::kFloat && partial_ml.dtype() == at::kFloat, "fp32 partials");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3, "3-d tensors");
    TORCH_CHECK(q.size(2) == FA75_HD && k.size(2) == FA75_HD && v.size(2) == FA75_HD,
                "fa75_fwd_slice: head_dim 256 only");
    TORCH_CHECK(q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1, "contiguous head dim");
    TORCH_CHECK(q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0 && k.stride(0) % 8 == 0 && k.stride(1) % 8 == 0 &&
                v.stride(0) % 8 == 0 && v.stride(1) % 8 == 0, "16-byte aligned strides");
    int Tq = (int) q.size(0), Hq = (int) q.size(1), Tkv = (int) k.size(0), Hkv = (int) k.size(1);
    TORCH_CHECK(Hq % Hkv == 0 && v.size(0) == Tkv && v.size(1) == Hkv, "shapes");
    TORCH_CHECK(bh0 >= 0 && bh0 + Hq <= n_bh, "head/batch base within n_bh");
    int grid_x = (Tq + FA75_BM - 1) / FA75_BM;
    int64_t n_slots = (int64_t) grid_x * n_bh;
    TORCH_CHECK(partial_o.is_contiguous() && partial_o.numel() >= n_slots * FA75_BM * FA75_HD,
                "partial_o must hold grid.x * n_bh * BM * 256 floats");
    TORCH_CHECK(partial_ml.is_contiguous() && partial_ml.numel() >= n_slots * FA75_BM * 2,
                "partial_ml must hold grid.x * n_bh * BM * 2 floats");
    if (Tq == 0 || Hq == 0) return;

    auto kern = rtc_get_or_compile(
        q.get_device(),
        "fa75_fwd",
        {"rtc_kernels/fa75.cuh"},
        "fa75_rtc",
        {},
        {},
        FA75_NTHREADS, 1, 1,
        0
    );

    const void* q_ptr = q.data_ptr();
    int64_t q_row = q.stride(0), q_head = q.stride(1);
    const void* k_ptr = k.data_ptr();
    int64_t k_row = k.stride(0), k_head = k.stride(1);
    const void* v_ptr = v.data_ptr();
    int64_t v_row = v.stride(0), v_head = v.stride(1);
    void* o_ptr = nullptr;
    void* po_ptr = partial_o.data_ptr();
    void* pml_ptr = partial_ml.data_ptr();
    int n_bh_i = (int) n_bh;
    int bh0_i = (int) bh0;
    int resume_i = resume ? 1 : 0;
    float scale_log2 = (float) (scale * 1.4426950408889634);
    int causal_i = 1;
    int offs_i = (int) offs;

    void* args[] =
    {
        &q_ptr, &q_row, &q_head,
        &k_ptr, &k_row, &k_head,
        &v_ptr, &v_row, &v_head,
        &o_ptr, &po_ptr, &pml_ptr, &n_bh_i, &bh0_i, &resume_i,
        &Tq, &Tkv, &Hq, &Hkv, &scale_log2, &causal_i, &offs_i
    };
    kern->launch(grid_x, Hq, 1, args, stream);
}

#else

#include "fa75.cuh"
#include <ATen/ATen.h>
#include <c10/util/Optional.h>

void fa75_fwd(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor o, double scale, bool causal)
{
    TORCH_CHECK(false, "Turing (sm_75) kernel not available on ROCm");
}

void fa75_fwd_slice(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor partial_o, at::Tensor partial_ml,
                    int64_t n_bh, int64_t bh0, double scale, int64_t offs, bool resume)
{
    TORCH_CHECK(false, "Turing (sm_75) kernel not available on ROCm");
}

#endif
