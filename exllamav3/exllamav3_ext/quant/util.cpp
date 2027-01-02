// Pure-C++ host launcher for quant utility kernels (count_inf_nan, count_inf_nan_rows, syrk_packed_add).

#include "util.cuh"
#include "../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

#include "../util.h"
#include "../cublas_handle.cuh"
#include "../rtc_kernel.h"

namespace {

constexpr uint64_t BLOCK_SIZE = 32768;
constexpr int PACK_BLOCK = 64;

}  // namespace

void count_inf_nan
(
    at::Tensor x,
    at::Tensor y
)
{
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(y, kLong);
    TORCH_CHECK(y.numel() >= 2, "count_inf_nan: y must hold two counters (inf, NaN)");
    TORCH_CHECK(x.dtype() == at::kHalf || x.dtype() == at::kFloat, "Unsupported dtype");

    uint64_t numel = (uint64_t) x.numel();
    if (!numel) return;
    uint64_t num_blocks = CEIL_DIVIDE(numel, BLOCK_SIZE);

    const bool fp32 = (x.dtype() == at::kFloat);
    auto k = rtc_get_or_compile(
        x.get_device(),
        fp32 ? "count_inf_nan_f32_rtc" : "count_inf_nan_f16_rtc",
        {"rtc_kernels/quant_misc.cuh"},
        "count_inf_nan_rtc",
        {{"KERNEL_KIND", "5"}, {"K_FP32", fp32 ? "1" : "0"}},
        {},
        1024, 1, 1,
        0
    );

    const void* x_ptr = x.data_ptr();
    void* y_ptr = y.data_ptr();
    void* args[] = { &x_ptr, &y_ptr, &numel };
    k->launch((int) num_blocks, 1, 1, args, stream, 0);
}

void count_inf_nan_rows
(
    at::Tensor x,
    at::Tensor inf_nan,
    c10::optional<at::Tensor> row_finite,
    c10::optional<at::Tensor> bad_rows,
    bool zero_bad_inplace
)
{
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "count_inf_nan_rows: x must be 2D contiguous");
    TORCH_CHECK_DTYPE(inf_nan, kLong);
    TORCH_CHECK(inf_nan.numel() >= 2, "count_inf_nan_rows: inf_nan must hold two counters (inf, NaN)");
    TORCH_CHECK(x.dtype() == at::kHalf || x.dtype() == at::kFloat, "count_inf_nan_rows: unsupported dtype");

    int64_t rows = x.size(0);
    int64_t dim = x.size(1);
    if (!rows || !dim) return;

    uint8_t* rf_ptr = nullptr;
    if (row_finite.has_value())
    {
        TORCH_CHECK(row_finite->is_contiguous() && row_finite->numel() == rows &&
                    (row_finite->dtype() == at::kByte || row_finite->dtype() == at::kBool),
                    "count_inf_nan_rows: row_finite must be contiguous uint8/bool of length rows");
        rf_ptr = (uint8_t*) row_finite->data_ptr();
    }

    uint64_t* bad_ptr = nullptr;
    if (bad_rows.has_value())
    {
        TORCH_CHECK_DTYPE(*bad_rows, kLong);
        TORCH_CHECK(bad_rows->numel() >= 1, "count_inf_nan_rows: bad_rows must hold at least 1 counter");
        bad_ptr = (uint64_t*) bad_rows->data_ptr();
    }

    const bool fp32 = (x.dtype() == at::kFloat);
    auto k = rtc_get_or_compile(
        x.get_device(),
        fp32 ? "count_inf_nan_rows_f32_rtc" : "count_inf_nan_rows_f16_rtc",
        {"rtc_kernels/quant_misc.cuh"},
        "count_inf_nan_rows_rtc",
        {{"KERNEL_KIND", "6"}, {"K_FP32", fp32 ? "1" : "0"}},
        {},
        256, 1, 1,
        0
    );

    void* x_ptr = x.data_ptr();
    void* inf_ptr = inf_nan.data_ptr();
    int zero_i = zero_bad_inplace ? 1 : 0;
    void* args[] = { &x_ptr, &inf_ptr, &rf_ptr, &bad_ptr, &rows, &dim, &zero_i };
    k->launch((int) rows, 1, 1, args, stream, 0);
}

void syrk_packed_add
(
    at::Tensor packed_H,
    at::Tensor x,
    at::Tensor gram_scratch
)
{
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "syrk_packed_add: x must be 2D contiguous");
    TORCH_CHECK_DTYPE(packed_H, kFloat);
    TORCH_CHECK_DTYPE(gram_scratch, kFloat);
    TORCH_CHECK(gram_scratch.is_contiguous(), "syrk_packed_add: gram_scratch must be contiguous");

    int T = (int) x.size(0);
    int n = (int) x.size(1);
    if (!T || !n) return;

    int nb = (n + PACK_BLOCK - 1) / PACK_BLOCK;
    int num_blks = nb * (nb + 1) / 2;
    TORCH_CHECK(packed_H.numel() == (int64_t) num_blks * PACK_BLOCK * PACK_BLOCK, "syrk_packed_add: packed_H size mismatch");
    TORCH_CHECK(gram_scratch.numel() >= (int64_t) n * n, "syrk_packed_add: gram_scratch too small");

    cublasHandle_t handle = exl3_cublas_handle(stream);
    float alpha = 1.0f;
    float beta = 0.0f;
    cudaDataType_t x_type = x.dtype() == at::kHalf ? CUDA_R_16F : CUDA_R_32F;
    TORCH_CHECK(x.dtype() == at::kHalf || x.dtype() == at::kFloat, "syrk_packed_add: unsupported dtype");
    const size_t x_elem = (x.dtype() == at::kHalf) ? sizeof(uint16_t) : sizeof(float);
    const char* x_bytes = (const char*) x.data_ptr();
    float* g_ptr = (float*) gram_scratch.data_ptr();

    // pack_upper_add_rtc only consumes upper-triangle PACK_BLOCK x PACK_BLOCK tiles.
    // For large n, compute upper row-strips of height SYRK_STRIP (a multiple of PACK_BLOCK)
    // to skip redundant lower-triangle FLOPs while keeping large GEMM shapes.
    constexpr int SYRK_STRIP = 1024;
    static_assert(SYRK_STRIP % PACK_BLOCK == 0, "SYRK_STRIP must be a multiple of PACK_BLOCK");
    if (n > 2048)
    {
        for (int r0 = 0; r0 < n; r0 += SYRK_STRIP)
        {
            const int rm = MIN(SYRK_STRIP, n - r0);
            const int cn = n - r0;
            auto r = CublasDrv::instance().gemm_ex
            (
                handle,
                CUBLAS_OP_N, CUBLAS_OP_T,
                cn, rm, T,
                &alpha, x_bytes + (size_t) r0 * x_elem, x_type, n,
                        x_bytes + (size_t) r0 * x_elem, x_type, n,
                &beta,  g_ptr + (int64_t) r0 * n + r0, CUDA_R_32F, n,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT
            );
            TORCH_CHECK(r == CUBLAS_STATUS_SUCCESS, "syrk_packed_add: cublasGemmEx failed with status ", (int) r);
        }
    }
    else
    {
        auto r = CublasDrv::instance().gemm_ex
        (
            handle,
            CUBLAS_OP_N, CUBLAS_OP_T,
            n, n, T,
            &alpha, x_bytes, x_type, n,
                    x_bytes, x_type, n,
            &beta,  g_ptr, CUDA_R_32F, n,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        );
        TORCH_CHECK(r == CUBLAS_STATUS_SUCCESS, "syrk_packed_add: cublasGemmEx failed with status ", (int) r);
    }

    auto k = rtc_get_or_compile(
        x.get_device(),
        "pack_upper_add_rtc",
        {"rtc_kernels/quant_misc.cuh"},
        "pack_upper_add_rtc",
        {{"KERNEL_KIND", "7"}},
        {},
        256, 1, 1,
        0
    );

    float* ph_ptr = (float*) packed_H.data_ptr();
    const float* g_cptr = (const float*) gram_scratch.data_ptr();
    void* args[] = { &ph_ptr, &g_cptr, &n, &nb };
    k->launch(num_blks, 1, 1, args, stream, 0);
}
