// Pure-C++ host launcher for CPU-offloaded MoE trellis unswizzle.
// Device kernel is runtime-compiled via NVRTC / hipRTC from rtc_kernels/util_kernels.cuh.

#include "moe_unswizzle.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "util.h"
#include "rtc_kernel.h"
#include "quant/bits_k.cuh"

void moe_unswizzle_trellis
(
    const at::Tensor& src,
    const at::Tensor& dst,
    int64_t num_experts,
    int64_t expert_stride_b,
    int64_t proj_off_b,
    int64_t tiles_k,
    int64_t tiles_n,
    double K,
    int64_t group,
    int64_t planar
)
{
    const at::cuda::OptionalCUDAGuard device_guard(src.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(src.is_cuda() && dst.is_cuda() && src.device() == dst.device(), "moe_unswizzle: tensors must share a CUDA device");
    TORCH_CHECK(src.is_contiguous() && dst.is_contiguous(), "moe_unswizzle: tensors must be contiguous");
    TORCH_CHECK(tiles_n % 8 == 0, "moe_unswizzle: tiles_n must be a multiple of 8");
    TORCH_CHECK(group == 0 || group == 2 || group == 8, "moe_unswizzle: group must be 0, 2 or 8");
    TORCH_CHECK(planar == 0 || planar == 1, "moe_unswizzle: planar must be 0 or 1");
    TORCH_CHECK(!planar || group, "moe_unswizzle: planar requires a swizzled projection");
    TORCH_CHECK(num_experts >= 0 && tiles_k >= 0 && tiles_n >= 0 && expert_stride_b >= 0 && proj_off_b >= 0,
                "moe_unswizzle: negative size or offset");
    const BitsK bk = bits_from_K((float) K);
    const int tile_b = bk.bits * 32 + (bk.half ? 16 : 0);
    TORCH_CHECK(!planar || !bk.half || group == 2,
                "moe_unswizzle: fractional planar layout requires group 2");
    TORCH_CHECK((expert_stride_b | proj_off_b) % 16 == 0, "moe_unswizzle: offsets must be 16-byte aligned");

    if (!num_experts || !tiles_k || !tiles_n) return;

    const int64_t proj_b = tiles_k * tiles_n * tile_b;
    const int64_t need = (num_experts - 1) * expert_stride_b + proj_off_b + proj_b;
    TORCH_CHECK(need <= (int64_t) src.numel() * src.element_size()
                && need <= (int64_t) dst.numel() * dst.element_size(), "moe_unswizzle: batch exceeds the buffers");

    int q = 0;
    if (planar && bk.half)
        q = 2 * bk.bits + 1;
    else if (planar && !bk.half && group == 2)
        q = 2 * bk.bits;

    char key[48];
    snprintf(key, sizeof(key), "util_moe_unswizzle_q%d", q);
    auto k = rtc_get_or_compile(
        src.get_device(),
        key,
        {"rtc_kernels/util_kernels.cuh"},
        "moe_unswizzle_rtc",
        {
            {"KERNEL_KIND", "4"},
            {"K_Q",         std::to_string(q)},
        },
        {},
        128, 1, 1,
        0
    );

    const void* src_p = src.data_ptr();
    void* dst_p = dst.data_ptr();
    uint64_t exp_sb = (uint64_t) expert_stride_b;
    uint64_t p_off = (uint64_t) proj_off_b;
    int tk = (int) tiles_k;
    int tn = (int) tiles_n;
    int tb = tile_b;
    int grp = (int) group;
    int pln = (int) planar;
    void* args[] = { &src_p, &dst_p, &exp_sb, &p_off, &tk, &tn, &tb, &grp, &pln };
    k->launch((int) (tiles_k * (tiles_n / 8)), (int) num_experts, 1, args, stream);
}
