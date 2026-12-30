// Pure-C++ ROCm host launcher for INT8 WMMA GEMM (igemm_had_dequant + igemm_recon).
// Kernels live in rtc_kernels/igemm_had_rocm.cuh and are compiled on demand via hipRTC.

#include "../hgemm.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../rtc_kernel.h"
#include "../util.h"
#include <cstdio>
#include <limits>
#include <string>

namespace igemm_had_rocm
{
    constexpr int BN = 128;
    constexpr int THREADS = 256;
}

void igemm_had_dequant
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor y,
    at::Tensor row_scales,
    const c10::optional<at::Tensor>& svh,
    float w_scale
)
{
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && y.is_cuda() && row_scales.is_cuda() &&
                a.device() == b.device() && a.device() == y.device() && a.device() == row_scales.device(),
                "igemm_had_dequant: all tensors must be on the same CUDA device");
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(a, kChar);
    TORCH_CHECK_DTYPE(b, kChar);
    TORCH_CHECK_DTYPE(row_scales, kFloat);
    bool out_f32 = y.dtype() == at::kFloat;
    TORCH_CHECK(out_f32 || y.dtype() == at::kHalf, "igemm_had_dequant: y must be float16 or float32");
    TORCH_CHECK_DIM(a, 2);
    TORCH_CHECK_DIM(b, 2);
    TORCH_CHECK_DIM(y, 2);
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && row_scales.is_contiguous(),
                "igemm_had_dequant: a, b, and row_scales must be contiguous");
    TORCH_CHECK(y.stride(1) == 1, "igemm_had_dequant: y must have contiguous columns");
    TORCH_CHECK_SHAPES(a, 1, b, 1, 1);
    TORCH_CHECK_SHAPES(a, 0, y, 0, 1);
    TORCH_CHECK_SHAPES(b, 0, y, 1, 1);
    TORCH_CHECK(row_scales.numel() == a.size(0), "igemm_had_dequant: row_scales size mismatch");

    int M = (int) a.size(0);
    int K = (int) a.size(1);
    int N = (int) b.size(0);
    int64_t ldy = y.stride(0);
    TORCH_CHECK(ldy >= N, "igemm_had_dequant: invalid y row stride");
    TORCH_CHECK(K % 64 == 0 && N % 128 == 0, "igemm_had_dequant: requires K % 64 == 0 and N % 128 == 0");

    if (!M || !N) return;
    if (!K)
    {
        const size_t es = y.element_size();
        cuda_check(cudaMemset2DAsync(y.data_ptr(), ldy * es, 0, N * es, M, stream));
        return;
    }

    bool has_svh = svh.has_value();
    const void* svh_ptr = has_svh ? OPTPTR(svh) : nullptr;
    if (has_svh)
    {
        TORCH_CHECK_DTYPE(svh.value(), kHalf);
        TORCH_CHECK(svh.value().is_contiguous() && svh.value().numel() >= N,
                    "igemm_had_dequant: svh must be contiguous half of length >= N");
    }

    float w_scale_r = w_scale * 0.088388347648f;
    const bool use_bm128 = (M > 64) && ((int64_t) CEIL_DIVIDE(M, 128) * (N / igemm_had_rocm::BN) >= 96);
    const int bm = use_bm128 ? 128 : 64;
    const int mw = use_bm128 ? 4 : 2;
    const int nw = use_bm128 ? 2 : 4;

    char key[64];
    snprintf(key, sizeof(key), "igemm_had_rdna_bm%d_f%d_s%d", bm, out_f32 ? 1 : 0, has_svh ? 1 : 0);
    auto kern = rtc_get_or_compile(
        a.get_device(),
        key,
        {"rtc_kernels/igemm_had_rocm.cuh"},
        "igemm_had_rdna_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_BM",        std::to_string(bm)},
            {"K_MWARPS",    std::to_string(mw)},
            {"K_NWARPS",    std::to_string(nw)},
            {"K_OUT_F32",   out_f32 ? "1" : "0"},
            {"K_HAS_SVH",   has_svh ? "1" : "0"},
        },
        {},
        igemm_had_rocm::THREADS, 1, 1,
        0
    );

    const void* a_ptr = a.data_ptr();
    const void* b_ptr = b.data_ptr();
    void* y_ptr = y.data_ptr();
    const void* rs_ptr = row_scales.data_ptr();
    void* args[] = { &a_ptr, &b_ptr, &y_ptr, &rs_ptr, &svh_ptr, &w_scale_r, &M, &N, &K, &ldy };
    const int grid_x = CEIL_DIVIDE(M, bm) * (N / igemm_had_rocm::BN);
    kern->launch(grid_x, 1, 1, args, stream);
    cuda_check(cudaPeekAtLastError());
}

void igemm_recon
(
    at::Tensor a,
    at::Tensor b,
    at::Tensor c
)
{
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && c.is_cuda() &&
                a.device() == b.device() && a.device() == c.device(),
                "igemm_recon: all tensors must be on the same CUDA device");
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(a, kChar);
    TORCH_CHECK_DTYPE(b, kChar);
    TORCH_CHECK_DTYPE(c, kInt);
    TORCH_CHECK_DIM(a, 2);
    TORCH_CHECK_DIM(b, 2);
    TORCH_CHECK_DIM(c, 2);
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "igemm_recon: a and b must be contiguous");
    TORCH_CHECK(c.stride(1) == 1, "igemm_recon: c must have contiguous columns");
    TORCH_CHECK_SHAPES(a, 1, b, 1, 1);
    TORCH_CHECK_SHAPES(a, 0, c, 0, 1);
    TORCH_CHECK_SHAPES(b, 0, c, 1, 1);

    int M = (int) a.size(0);
    int K = (int) a.size(1);
    int N = (int) b.size(0);
    int64_t ldc = c.stride(0);
    TORCH_CHECK(ldc >= N && ldc <= std::numeric_limits<int>::max(),
                "igemm_recon: invalid c row stride");
    TORCH_CHECK((K & 3) == 0 && (N & 3) == 0 && (ldc & 3) == 0,
                "igemm_recon: K, N, and c row stride must be divisible by 4");

    if (!M || !N) return;
    if (!K)
    {
        const size_t es = c.element_size();
        cuda_check(cudaMemset2DAsync(c.data_ptr(), ldc * es, 0, N * es, M, stream));
        return;
    }

    const bool aligned = (K % 64 == 0) && (N % 128 == 0);
    const bool use_bm128 = aligned && (M > 64) && ((int64_t) CEIL_DIVIDE(M, 128) * (N / igemm_had_rocm::BN) >= 96);
    const int bm = use_bm128 ? 128 : 64;
    const int mw = use_bm128 ? 4 : 2;
    const int nw = use_bm128 ? 2 : 4;
    const bool check_kn = !aligned;

    char key[64];
    snprintf(key, sizeof(key), "igemm_int32_rdna_bm%d_ck%d", bm, check_kn ? 1 : 0);
    auto kern = rtc_get_or_compile(
        a.get_device(),
        key,
        {"rtc_kernels/igemm_had_rocm.cuh"},
        "igemm_int32_rdna_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_BM",        std::to_string(bm)},
            {"K_MWARPS",    std::to_string(mw)},
            {"K_NWARPS",    std::to_string(nw)},
            {"K_CHECK_KN",  check_kn ? "1" : "0"},
        },
        {},
        igemm_had_rocm::THREADS, 1, 1,
        0
    );

    const void* a_ptr = a.data_ptr();
    const void* b_ptr = b.data_ptr();
    void* c_ptr = c.data_ptr();
    void* args[] = { &a_ptr, &b_ptr, &c_ptr, &M, &N, &K, &ldc };
    const int grid_x = CEIL_DIVIDE(M, bm) * (aligned ? (N / igemm_had_rocm::BN) : CEIL_DIVIDE(N, igemm_had_rocm::BN));
    kern->launch(grid_x, 1, 1, args, stream);
    cuda_check(cudaPeekAtLastError());
}
