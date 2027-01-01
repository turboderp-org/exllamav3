// Pure-C++ host launcher for CPU-offloaded MoE trellis unswizzle.
// Device kernel is runtime-compiled via NVRTC / hipRTC from rtc_kernels/util_kernels.cuh.

#include "moe_unswizzle.cuh"
#include "gpu_guard.h"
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
    const Exl3DeviceGuard device_guard(src.device());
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

namespace {

constexpr int MOE_NSPLIT_MAX_WORKERS = 8;

struct NsplitDesc
{
    int num_workers;
    int split_along_k;
    uint64_t w_base_b[MOE_NSPLIT_MAX_WORKERS];
    uint64_t w_expert_stride_b[MOE_NSPLIT_MAX_WORKERS];
    uint64_t w_proj_off_b[MOE_NSPLIT_MAX_WORKERS];
    int w_tile_start[MOE_NSPLIT_MAX_WORKERS];
    int w_tile_count[MOE_NSPLIT_MAX_WORKERS];
};

} // namespace

void moe_unswizzle_trellis_nsplit
(
    const at::Tensor& src,
    const at::Tensor& dst,
    int64_t num_experts,
    int64_t dst_expert_stride_b,
    int64_t dst_proj_off_b,
    int64_t tiles_k,
    int64_t tiles_n,
    double K,
    int64_t group,
    int64_t planar,
    bool split_along_k,
    const std::vector<int64_t>& w_base_b,
    const std::vector<int64_t>& w_expert_stride_b,
    const std::vector<int64_t>& w_proj_off_b,
    const std::vector<int64_t>& w_tile_start,
    const std::vector<int64_t>& w_tile_count
)
{
    const Exl3DeviceGuard device_guard(src.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(src.is_cuda() && dst.is_cuda() && src.device() == dst.device(), "moe_unswizzle_nsplit: tensors must share a CUDA device");
    TORCH_CHECK(src.is_contiguous() && dst.is_contiguous(), "moe_unswizzle_nsplit: tensors must be contiguous");
    TORCH_CHECK(tiles_n % 8 == 0, "moe_unswizzle_nsplit: tiles_n must be a multiple of 8");
    TORCH_CHECK(group == 0 || group == 2 || group == 8, "moe_unswizzle_nsplit: group must be 0, 2 or 8");
    TORCH_CHECK(planar == 0 || planar == 1, "moe_unswizzle_nsplit: planar must be 0 or 1");
    TORCH_CHECK(!planar || group, "moe_unswizzle_nsplit: planar requires a swizzled projection");
    const int64_t W = (int64_t) w_base_b.size();
    TORCH_CHECK(W >= 1 && W <= MOE_NSPLIT_MAX_WORKERS, "moe_unswizzle_nsplit: worker count out of range");
    TORCH_CHECK((int64_t) w_expert_stride_b.size() == W && (int64_t) w_proj_off_b.size() == W &&
                (int64_t) w_tile_start.size() == W && (int64_t) w_tile_count.size() == W,
                "moe_unswizzle_nsplit: per-worker descriptor lengths must match");
    const BitsK bk = bits_from_K((float) K);
    const int tile_b = bk.bits * 32 + (bk.half ? 16 : 0);
    TORCH_CHECK(!planar || !bk.half || group == 2, "moe_unswizzle_nsplit: fractional planar requires group 2");
    TORCH_CHECK((dst_expert_stride_b | dst_proj_off_b) % 16 == 0, "moe_unswizzle_nsplit: dst offsets must be 16-byte aligned");

    if (!num_experts || !tiles_k || !tiles_n) return;

    const int64_t src_bytes = (int64_t) src.numel() * src.element_size();
    const int64_t dst_bytes = (int64_t) dst.numel() * dst.element_size();
    const int64_t dst_need = (num_experts - 1) * dst_expert_stride_b + dst_proj_off_b + tiles_k * tiles_n * tile_b;
    TORCH_CHECK(dst_need <= dst_bytes, "moe_unswizzle_nsplit: batch exceeds dst buffer");

    NsplitDesc desc{};
    desc.num_workers = (int) W;
    desc.split_along_k = split_along_k ? 1 : 0;
    int64_t expected_start = 0;
    for (int64_t w = 0; w < W; ++w)
    {
        TORCH_CHECK((w_base_b[w] | w_expert_stride_b[w] | w_proj_off_b[w]) % 16 == 0,
                    "moe_unswizzle_nsplit: worker offsets must be 16-byte aligned");
        TORCH_CHECK(w_tile_start[w] == expected_start && w_tile_count[w] > 0,
                    "moe_unswizzle_nsplit: worker tile ranges must partition axis contiguously");
        if (!split_along_k)
            TORCH_CHECK((w_tile_start[w] % 8 == 0) && (w_tile_count[w] % 8 == 0),
                        "moe_unswizzle_nsplit: N-split tile ranges must be multiples of 8");
        const int64_t w_proj_b = (split_along_k ? w_tile_count[w] * tiles_n : tiles_k * w_tile_count[w]) * tile_b;
        const int64_t w_need = w_base_b[w] + (num_experts - 1) * w_expert_stride_b[w] + w_proj_off_b[w] + w_proj_b;
        TORCH_CHECK(w_need <= src_bytes, "moe_unswizzle_nsplit: worker batch exceeds src buffer");
        desc.w_base_b[w] = (uint64_t) w_base_b[w];
        desc.w_expert_stride_b[w] = (uint64_t) w_expert_stride_b[w];
        desc.w_proj_off_b[w] = (uint64_t) w_proj_off_b[w];
        desc.w_tile_start[w] = (int) w_tile_start[w];
        desc.w_tile_count[w] = (int) w_tile_count[w];
        expected_start += w_tile_count[w];
    }
    TORCH_CHECK(expected_start == (split_along_k ? tiles_k : tiles_n),
                "moe_unswizzle_nsplit: worker tile ranges must cover full axis");

    int q = 0;
    if (planar && bk.half)
        q = 2 * bk.bits + 1;
    else if (planar && !bk.half && group == 2)
        q = 2 * bk.bits;

    char key[56];
    snprintf(key, sizeof(key), "util_moe_unswizzle_nsplit_q%d", q);
    auto k = rtc_get_or_compile(
        src.get_device(),
        key,
        {"rtc_kernels/util_kernels.cuh"},
        "moe_unswizzle_nsplit_rtc",
        {
            {"KERNEL_KIND", "8"},
            {"K_Q",         std::to_string(q)},
        },
        {},
        128, 1, 1,
        0
    );

    const void* src_p = src.data_ptr();
    void* dst_p = dst.data_ptr();
    uint64_t exp_sb = (uint64_t) dst_expert_stride_b;
    uint64_t p_off = (uint64_t) dst_proj_off_b;
    int tk = (int) tiles_k;
    int tn = (int) tiles_n;
    int tb = tile_b;
    int grp = (int) group;
    int pln = (int) planar;
    void* args[] = { &src_p, &dst_p, &exp_sb, &p_off, &tk, &tn, &tb, &grp, &pln, &desc };
    k->launch((int) (tiles_k * (tiles_n / 8)), (int) num_experts, 1, args, stream);
}
