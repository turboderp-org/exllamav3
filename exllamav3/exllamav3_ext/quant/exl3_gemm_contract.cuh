#pragma once

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <cuda_fp16.h>
#include "../util.h"

// Validated descriptor for an EXL3 GEMM / GEMV invocation.
// All front-door entry points (exl3_gemm_gr, exl3_gemv, exl3_gemm_list_backends,
// exl3_gemm_run_backend) validate through validate_gemm_contract() before dispatch.
struct GemmSpec
{
    int size_m = 0;
    int size_k = 0;
    int size_n = 0;
    int K = 0;
    bool half_k = false;
    int cb = 0;           // 0 = 3inst, 1 = mcg, 2 = mul1
    bool c_fp32 = false;
    int device = 0;

    const half* A_ptr = nullptr;
    const uint16_t* B_ptr = nullptr;
    void* C_ptr = nullptr;
    const half* suh_ptr = nullptr;
    half* A_had_ptr = nullptr;
    const half* svh_ptr = nullptr;

    bool has_had() const { return suh_ptr != nullptr && A_had_ptr != nullptr && svh_ptr != nullptr; }
    bool is_empty() const { return size_m == 0 || size_n == 0; }
};

static inline GemmSpec validate_gemm_contract
(
    const char* op_name,
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    bool mcg,
    bool mul1,
    bool require_had = false
)
{
    TORCH_CHECK_DIM(B, 3);
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda(), op_name, ": A, B, and C must be CUDA tensors");
    TORCH_CHECK(B.get_device() == A.get_device() && C.get_device() == A.get_device(),
                op_name, ": A, B, and C must reside on the same device");
    TORCH_CHECK(B.is_contiguous(), op_name, ": B must be contiguous");
    TORCH_CHECK(A.is_contiguous(), op_name, ": A must be contiguous");
    TORCH_CHECK(C.is_contiguous(), op_name, ": C must be contiguous");
    TORCH_CHECK_SHAPES(A, -1, B, 0, 16);
    TORCH_CHECK_SHAPES(C, -1, B, 1, 16);
    TORCH_CHECK_DTYPE(A, kHalf);
    TORCH_CHECK_DTYPE(B, kShort);
    bool c_fp32 = C.dtype() == at::kFloat;
    if (!c_fp32) TORCH_CHECK_DTYPE(C, kHalf);
    TORCH_CHECK(!(mcg && mul1), "Specified both mcg and mul1");

    int size_m = 1;
    int dim = A.dim();
    for (int d = 0; d < dim - 1; ++d) size_m *= A.size(d);
    int size_k = A.size(-1);
    int size_n = B.size(1) * 16;
    TORCH_CHECK(C.numel() >= (int64_t) size_m * size_n, op_name, ": C must hold one output row per row of A");

    const int tile_u16 = B.size(2);
    const bool half_k = (tile_u16 % 16) != 0;
    const int K = tile_u16 / 16;
    TORCH_CHECK(!half_k || (tile_u16 % 16 == 8 && mul1), op_name, ": half-integer bitrates require the mul1 codebook");
    TORCH_CHECK(K >= 1 && K <= 8, op_name, ": trellis tile width must encode 1..8 bits per weight");

    if (require_had)
        TORCH_CHECK(suh.has_value() && A_had.has_value() && svh.has_value(),
                    op_name, " requires suh, A_had and svh");

    const half* suh_ptr = nullptr;
    half* A_had_ptr = nullptr;
    if (suh.has_value())
    {
        const at::Tensor& t_suh = suh.value();
        TORCH_CHECK(t_suh.is_cuda() && t_suh.get_device() == A.get_device(), op_name, ": suh must be on same device as A");
        TORCH_CHECK(t_suh.is_contiguous(), op_name, ": suh must be contiguous");
        TORCH_CHECK_DTYPE(t_suh, kHalf);
        TORCH_CHECK(t_suh.numel() == size_k, op_name, ": suh numel (", t_suh.numel(), ") must equal K (", size_k, ")");
        suh_ptr = (const half*) t_suh.data_ptr();

        TORCH_CHECK(A_had.has_value(), op_name, ": A_had must be supplied when suh is provided");
        const at::Tensor& t_ah = A_had.value();
        TORCH_CHECK(t_ah.is_cuda() && t_ah.get_device() == A.get_device(), op_name, ": A_had must be on same device as A");
        TORCH_CHECK(t_ah.is_contiguous(), op_name, ": A_had must be contiguous");
        TORCH_CHECK_DTYPE(t_ah, kHalf);
        TORCH_CHECK(t_ah.numel() >= (int64_t) size_m * size_k,
                    op_name, ": A_had numel (", t_ah.numel(), ") must be >= M*K (", (int64_t) size_m * size_k, ")");
        A_had_ptr = (half*) t_ah.data_ptr();
    }

    const half* svh_ptr = nullptr;
    if (svh.has_value())
    {
        const at::Tensor& t_svh = svh.value();
        TORCH_CHECK(t_svh.is_cuda() && t_svh.get_device() == A.get_device(), op_name, ": svh must be on same device as A");
        TORCH_CHECK(t_svh.is_contiguous(), op_name, ": svh must be contiguous");
        TORCH_CHECK_DTYPE(t_svh, kHalf);
        TORCH_CHECK(t_svh.numel() == size_n, op_name, ": svh numel (", t_svh.numel(), ") must equal N (", size_n, ")");
        svh_ptr = (const half*) t_svh.data_ptr();
    }

    GemmSpec spec;
    spec.size_m = size_m;
    spec.size_k = size_k;
    spec.size_n = size_n;
    spec.K = K;
    spec.half_k = half_k;
    spec.cb = mcg ? 1 : (mul1 ? 2 : 0);
    spec.c_fp32 = c_fp32;
    spec.device = A.get_device();
    spec.A_ptr = (const half*) A.data_ptr();
    spec.B_ptr = (const uint16_t*) B.data_ptr();
    spec.C_ptr = (void*) C.data_ptr();
    spec.suh_ptr = suh_ptr;
    spec.A_had_ptr = A_had_ptr;
    spec.svh_ptr = svh_ptr;
    return spec;
}
