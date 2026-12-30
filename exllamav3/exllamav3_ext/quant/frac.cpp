// Pure-C++ host launcher for fractional-rate trellis packing/unpacking (RTC).

#include "frac.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

#include "../util.h"
#include "../rtc_kernel.h"

namespace {

int frac_bpb(int KA, int64_t MASK)
{
    TORCH_CHECK(KA >= 1 && KA <= 7 && MASK >= 0 && MASK <= 0xFFFF, "frac: KA must be 1..7, MASK 16 bits");
    int extra = 0;
    for (int64_t m = MASK; m; m &= m - 1) extra++;
    const int bpb = 16 * KA + extra;
    TORCH_CHECK(bpb % 2 == 0, "frac: bits per 16 weights must be even (whole 32-bit words per tile)");
    return bpb;
}

}  // namespace

void pack_trellis_frac(at::Tensor packed, at::Tensor unpacked, int KA, int64_t MASK)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int bpb = frac_bpb(KA, MASK);
    TORCH_CHECK_DIM(packed, 3); TORCH_CHECK_DIM(unpacked, 3);
    TORCH_CHECK_SHAPES(packed, 0, unpacked, 0, 1); TORCH_CHECK_SHAPES(packed, 1, unpacked, 1, 1);
    TORCH_CHECK_SIZE(unpacked, 2, 256); TORCH_CHECK_SIZE(packed, 2, bpb);
    TORCH_CHECK(packed.is_contiguous() && unpacked.is_contiguous(), "frac: contiguous");
    TORCH_CHECK_DTYPE(packed, kShort); TORCH_CHECK_DTYPE(unpacked, kShort);
    int num_tiles = (int) (packed.size(0) * packed.size(1));
    if (!num_tiles) return;

    auto k = rtc_get_or_compile(
        unpacked.get_device(),
        "pack_trellis_frac_rtc",
        {"rtc_kernels/quant_misc.cuh"},
        "pack_trellis_frac_rtc",
        {{"KERNEL_KIND", "3"}},
        {},
        128, 1, 1,
        0
    );

    void* p_ptr = packed.data_ptr();
    const void* u_ptr = unpacked.data_ptr();
    uint32_t mask32 = (uint32_t) MASK;
    int bpb_v = bpb;
    void* args[] = { &p_ptr, &u_ptr, &num_tiles, &KA, &mask32, &bpb_v };
    k->launch((num_tiles + 127) / 128, 1, 1, args, stream, 0);
}

void unpack_trellis_frac(at::Tensor unpacked, at::Tensor packed, int KA, int64_t MASK)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int bpb = frac_bpb(KA, MASK);
    TORCH_CHECK_DIM(packed, 3); TORCH_CHECK_DIM(unpacked, 3);
    TORCH_CHECK_SHAPES(packed, 0, unpacked, 0, 1); TORCH_CHECK_SHAPES(packed, 1, unpacked, 1, 1);
    TORCH_CHECK_SIZE(unpacked, 2, 256); TORCH_CHECK_SIZE(packed, 2, bpb);
    TORCH_CHECK(packed.is_contiguous() && unpacked.is_contiguous(), "frac: contiguous");
    TORCH_CHECK_DTYPE(packed, kShort); TORCH_CHECK_DTYPE(unpacked, kShort);
    int num_tiles = (int) (packed.size(0) * packed.size(1));
    if (!num_tiles) return;

    auto k = rtc_get_or_compile(
        unpacked.get_device(),
        "unpack_trellis_frac_rtc",
        {"rtc_kernels/quant_misc.cuh"},
        "unpack_trellis_frac_rtc",
        {{"KERNEL_KIND", "4"}},
        {},
        32, 1, 1,
        0
    );

    void* u_ptr = unpacked.data_ptr();
    const void* p_ptr = packed.data_ptr();
    uint32_t mask32 = (uint32_t) MASK;
    int bpb_v = bpb;
    void* args[] = { &u_ptr, &p_ptr, &KA, &mask32, &bpb_v };
    k->launch(num_tiles, 1, 1, args, stream, 0);
}
