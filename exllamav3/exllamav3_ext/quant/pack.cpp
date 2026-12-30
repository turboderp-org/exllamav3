// Pure-C++ host launcher for trellis packing/unpacking and sign packing (RTC).

#include "pack.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdio>
#include <string>

#include "../util.h"
#include "../rtc_kernel.h"

void pack_trellis
(
    at::Tensor packed,
    at::Tensor unpacked,
    int K
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(K >= 1 && K <= 8, "pack_trellis: K must be 1..8");
    TORCH_CHECK_DTYPE(packed, kShort);
    TORCH_CHECK_DTYPE(unpacked, kShort);
    TORCH_CHECK(packed.is_contiguous() && unpacked.is_contiguous(), "pack_trellis: packed and unpacked must be contiguous");
    TORCH_CHECK_SHAPES(packed, 0, unpacked, 0, 1);
    TORCH_CHECK_SHAPES(packed, 1, unpacked, 1, 1);
    TORCH_CHECK_SIZE(unpacked, 2, 256);
    TORCH_CHECK_SIZE(packed, 2, 256 * K / 16);

    int rows = (int) packed.size(0);
    int cols = (int) packed.size(1);
    if (!rows || !cols) return;

    char key[48];
    snprintf(key, sizeof(key), "pack_trellis_k%d", K);
    auto k = rtc_get_or_compile(
        unpacked.get_device(),
        key,
        {"rtc_kernels/quant_misc.cuh"},
        "pack_trellis_rtc",
        {{"KERNEL_KIND", "0"}, {"K_BITS", std::to_string(K)}},
        {},
        128, 1, 1,
        0
    );

    void* p_ptr = packed.data_ptr();
    const void* u_ptr = unpacked.data_ptr();
    void* args[] = { &p_ptr, &u_ptr };
    k->launch(rows, cols, 1, args, stream, 0);
}

void unpack_trellis
(
    at::Tensor unpacked,
    at::Tensor packed,
    int K
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(K >= 1 && K <= 8, "unpack_trellis: K must be 1..8");
    TORCH_CHECK_DTYPE(packed, kShort);
    TORCH_CHECK_DTYPE(unpacked, kShort);
    TORCH_CHECK(packed.is_contiguous() && unpacked.is_contiguous(), "unpack_trellis: packed and unpacked must be contiguous");
    TORCH_CHECK_SHAPES(packed, 0, unpacked, 0, 1);
    TORCH_CHECK_SHAPES(packed, 1, unpacked, 1, 1);
    TORCH_CHECK_SIZE(unpacked, 2, 256);
    TORCH_CHECK_SIZE(packed, 2, 256 * K / 16);

    int rows = (int) packed.size(0);
    int cols = (int) packed.size(1);
    if (!rows || !cols) return;

    char key[48];
    snprintf(key, sizeof(key), "unpack_trellis_k%d", K);
    auto k = rtc_get_or_compile(
        unpacked.get_device(),
        key,
        {"rtc_kernels/quant_misc.cuh"},
        "unpack_trellis_rtc",
        {{"KERNEL_KIND", "1"}, {"K_BITS", std::to_string(K)}},
        {},
        128, 1, 1,
        0
    );

    void* u_ptr = unpacked.data_ptr();
    const void* p_ptr = packed.data_ptr();
    void* args[] = { &u_ptr, &p_ptr };
    k->launch(cols, rows, 1, args, stream, 0);
}

void pack_signs
(
    at::Tensor packed,
    at::Tensor unpacked
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DTYPE(packed, kShort);

    int cols = (int) packed.size(0);
    if (!cols) return;

    auto k = rtc_get_or_compile(
        unpacked.get_device(),
        "pack_signs_rtc",
        {"rtc_kernels/quant_misc.cuh"},
        "pack_signs_rtc",
        {{"KERNEL_KIND", "2"}},
        {},
        32, 1, 1,
        0
    );

    void* p_ptr = packed.data_ptr();
    const void* u_ptr = unpacked.data_ptr();
    void* args[] = { &p_ptr, &u_ptr, &cols };
    k->launch(CEIL_DIVIDE(cols, 32), 1, 1, args, stream, 0);
}
