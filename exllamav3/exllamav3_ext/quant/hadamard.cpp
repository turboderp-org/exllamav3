// Pure-C++ host launcher for 128-element Hadamard transform and fused int8 quant/dequant kernels.
// All device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/hadamard.cuh.

#include "hadamard.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#include "../util.h"
#include "../rtc_kernel.h"

namespace {

bool had_device_supports_mma_or_wmma(int dev)
{
    static std::atomic<int> cached[64];
    if (dev < 0 || dev >= 64) return false;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0)
    {
        auto* prop = at::cuda::getDeviceProperties(dev);
#if !defined(USE_ROCM)
        bool ok = prop && prop->major >= 8;
#else
        bool ok = prop && (std::strncmp(prop->gcnArchName, "gfx11", 5) == 0 ||
                           std::strncmp(prop->gcnArchName, "gfx12", 5) == 0);
#endif
        v = ok ? 1 : -1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0;
}

std::shared_ptr<RTCKernel> get_had_mma_rtc(int dev, int kind, const char* entry, bool pre, bool post, bool even, int warps)
{
    char key[96];
    snprintf(key, sizeof(key), "had_mma_k%d_p%d_q%d_e%d_w%d", kind, pre ? 1 : 0, post ? 1 : 0, even ? 1 : 0, warps);
    return rtc_get_or_compile(
        dev,
        key,
        {"rtc_kernels/hadamard.cuh"},
        entry,
        {
            {"KERNEL_KIND", std::to_string(kind)},
            {"K_PRE",       pre ? "1" : "0"},
            {"K_POST",      post ? "1" : "0"},
            {"K_EVEN",      even ? "1" : "0"},
            {"K_WARPS",     std::to_string(warps)},
        },
        {},
        warps * 32, 1, 1,
        0
    );
}

std::shared_ptr<RTCKernel> get_had_simt_rtc(int dev, int kind, const char* entry, bool fp32, bool pre, bool post, int warps)
{
    char key[96];
    snprintf(key, sizeof(key), "had_simt_k%d_f%d_p%d_q%d_w%d", kind, fp32 ? 1 : 0, pre ? 1 : 0, post ? 1 : 0, warps);
    return rtc_get_or_compile(
        dev,
        key,
        {"rtc_kernels/hadamard.cuh"},
        entry,
        {
            {"KERNEL_KIND", std::to_string(kind)},
            {"K_FP32",      fp32 ? "1" : "0"},
            {"K_PRE",       pre ? "1" : "0"},
            {"K_POST",      post ? "1" : "0"},
            {"K_WARPS",     std::to_string(warps)},
        },
        {},
        warps * 32, 1, 1,
        0
    );
}

std::shared_ptr<RTCKernel> get_had_q8_smem_rtc(int dev, bool use_mma, bool pre)
{
    char key[64];
    snprintf(key, sizeof(key), "had_q8_smem_m%d_p%d", use_mma ? 1 : 0, pre ? 1 : 0);
    return rtc_get_or_compile(
        dev,
        key,
        {"rtc_kernels/hadamard.cuh"},
        use_mma ? "had_r_128_quant_int8_smem_mma_rtc" : "had_r_128_quant_int8_smem_simt_rtc",
        {
            {"KERNEL_KIND", use_mma ? "6" : "7"},
            {"K_PRE",       pre ? "1" : "0"},
        },
        {},
        256, 1, 1,
        0
    );
}

std::shared_ptr<RTCKernel> get_quant_rows_int8_rtc(int dev)
{
    return rtc_get_or_compile(
        dev,
        "quant_rows_int8",
        {"rtc_kernels/hadamard.cuh"},
        "quant_rows_int8_rtc",
        {{"KERNEL_KIND", "8"}},
        {},
        256, 1, 1,
        0
    );
}

std::shared_ptr<RTCKernel> get_act_had_q8_rtc(int dev, bool smem_path, int act_type, bool input_fp32, bool pre)
{
    char key[80];
    snprintf(key, sizeof(key), "act_had_q8_s%d_a%d_f%d_p%d", smem_path ? 1 : 0, act_type, input_fp32 ? 1 : 0, pre ? 1 : 0);
    return rtc_get_or_compile(
        dev,
        key,
        {"rtc_kernels/hadamard.cuh"},
        smem_path ? "act_mul_had_r_128_quant_int8_smem_rtc" : "act_mul_had_r_128_tmp_rtc",
        {
            {"KERNEL_KIND", smem_path ? "9" : "10"},
            {"K_ACT",       std::to_string(act_type)},
            {"K_FP32",      input_fp32 ? "1" : "0"},
            {"K_PRE",       pre ? "1" : "0"},
        },
        {},
        smem_path ? 256 : 32, 1, 1,
        0
    );
}

std::shared_ptr<RTCKernel> get_had_dequant_i32_rtc(int dev, bool out_fp32, bool post, int warps)
{
    char key[64];
    snprintf(key, sizeof(key), "had_dq32_f%d_q%d_w%d", out_fp32 ? 1 : 0, post ? 1 : 0, warps);
    return rtc_get_or_compile(
        dev,
        key,
        {"rtc_kernels/hadamard.cuh"},
        "had_r_128_dequant_int32_rtc",
        {
            {"KERNEL_KIND", "11"},
            {"K_OUT_FP32",  out_fp32 ? "1" : "0"},
            {"K_POST",      post ? "1" : "0"},
            {"K_WARPS",     std::to_string(warps)},
        },
        {},
        warps * 32, 1, 1,
        0
    );
}

}  // namespace

/*
Compute y = (x.view(-1, 128) @ had_128).view(x.shape)
Works inplace if y == x
x and y must be same dtype, either float16 or float32
*/
void had_r_128
(
    const at::Tensor& input,
    const at::Tensor& output,
    const c10::optional<at::Tensor>& pre_scale,
    const c10::optional<at::Tensor>& post_scale,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_DIV(input, 1, 128);
    int rows = (int) input.size(0);
    int cols = (int) input.size(1);

    int blocks = cols / 128;
    float r_scale = scale * 0.088388347648f; // scale / sqrt(128)
    int64_t num_vecs = (int64_t) rows * blocks;
    int dev = input.get_device();

    const bool has_pre = pre_scale.has_value();
    const bool has_post = !has_pre && post_scale.has_value();
    const void* sc_ptr = has_pre ? OPTPTR(pre_scale) : (has_post ? OPTPTR(post_scale) : nullptr);

    if (input.dtype() == at::kHalf)
    {
        TORCH_CHECK_DTYPE(output, kHalf);
        if (!rows || !blocks) return;
        const bool aligned16 = (((uintptr_t) input.data_ptr() | (uintptr_t) output.data_ptr() | (uintptr_t) sc_ptr) & 15u) == 0u;
        if (aligned16 && had_device_supports_mma_or_wmma(dev))
        {
            const int64_t total_tiles = (num_vecs + 1) >> 1;
            const bool even_blocks = (blocks & 1) == 0;
            float mma_scale = r_scale * 4.0f;
            int warps = (total_tiles >= 64) ? 8 : 1;
            int grid = (warps == 8) ? (int) ((total_tiles + 15) >> 4) : (int) total_tiles;
            auto k = get_had_mma_rtc(dev, 0, "had_r_128_mma_rtc", has_pre, has_post, even_blocks, warps);
            const void* x_p = input.data_ptr();
            void* o_p = output.data_ptr();
            void* args[] = { &x_p, &o_p, &sc_ptr, &num_vecs, &blocks, &mma_scale };
            k->launch(grid, 1, 1, args, stream);
            return;
        }
        int warps = (num_vecs >= 64) ? 8 : 1;
        int grid = (warps == 8) ? (int) ((num_vecs + 7) >> 3) : (int) num_vecs;
        auto k = get_had_simt_rtc(dev, 3, "had_r_128_simt_rtc", false, has_pre, has_post, warps);
        const void* x_p = input.data_ptr();
        void* o_p = output.data_ptr();
        void* args[] = { &x_p, &o_p, &sc_ptr, &num_vecs, &blocks, &r_scale };
        k->launch(grid, 1, 1, args, stream);
    }
    else if (input.dtype() == at::kFloat)
    {
        TORCH_CHECK_DTYPE(output, kFloat);
        if (!rows || !blocks) return;
        int warps = (num_vecs >= 64) ? 8 : 1;
        int grid = (warps == 8) ? (int) ((num_vecs + 7) >> 3) : (int) num_vecs;
        auto k = get_had_simt_rtc(dev, 3, "had_r_128_simt_rtc", true, has_pre, has_post, warps);
        const void* x_p = input.data_ptr();
        void* o_p = output.data_ptr();
        void* args[] = { &x_p, &o_p, &sc_ptr, &num_vecs, &blocks, &r_scale };
        k->launch(grid, 1, 1, args, stream);
    }
    else TORCH_CHECK(false, "unsupported datatype");
}

void had_r_128_dual
(
    const at::Tensor& input1,
    const at::Tensor& output1,
    const c10::optional<at::Tensor>& pre_scale1,
    const c10::optional<at::Tensor>& post_scale1,
    const at::Tensor& input2,
    const at::Tensor& output2,
    const c10::optional<at::Tensor>& pre_scale2,
    const c10::optional<at::Tensor>& post_scale2,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input1.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_FULL(input1, output1);
    TORCH_CHECK_SHAPES_FULL(input1, input2);
    TORCH_CHECK_SHAPES_FULL(output1, output2);
    TORCH_CHECK_DIM(input1, 2);
    TORCH_CHECK_DIV(input1, 1, 128);
    int rows = (int) input1.size(0);
    int cols = (int) input1.size(1);

    TORCH_CHECK(
        pre_scale1.has_value() == pre_scale2.has_value() &&
        post_scale1.has_value() == post_scale2.has_value(),
        "Cannot mix scaling modes in dual had"
    );

    int blocks = cols / 128;
    float r_scale = scale * 0.088388347648f;
    int64_t num_vecs = (int64_t) rows * blocks;
    int dev = input1.get_device();

    const bool has_pre = pre_scale1.has_value();
    const bool has_post = !has_pre && post_scale1.has_value();
    const void* sc1 = has_pre ? OPTPTR(pre_scale1) : (has_post ? OPTPTR(post_scale1) : nullptr);
    const void* sc2 = has_pre ? OPTPTR(pre_scale2) : (has_post ? OPTPTR(post_scale2) : nullptr);

    if (input1.dtype() == at::kHalf)
    {
        TORCH_CHECK_DTYPE(output1, kHalf);
        if (!rows || !blocks) return;
        const bool aligned16 = (
            ((uintptr_t) input1.data_ptr() | (uintptr_t) output1.data_ptr() |
             (uintptr_t) input2.data_ptr() | (uintptr_t) output2.data_ptr() |
             (uintptr_t) sc1 | (uintptr_t) sc2) & 15u
        ) == 0u;
        if (aligned16 && had_device_supports_mma_or_wmma(dev))
        {
            const int64_t total_tiles = (num_vecs + 1) >> 1;
            const bool even_blocks = (blocks & 1) == 0;
            float mma_scale = r_scale * 4.0f;
            int warps = (total_tiles >= 64) ? 8 : 1;
            int grid = (warps == 8) ? (int) ((total_tiles + 7) >> 3) : (int) total_tiles;
            auto k = get_had_mma_rtc(dev, 1, "had_r_128_dual_mma_rtc", has_pre, has_post, even_blocks, warps);
            const void* x1_p = input1.data_ptr();
            void* o1_p = output1.data_ptr();
            const void* x2_p = input2.data_ptr();
            void* o2_p = output2.data_ptr();
            void* args[] = { &x1_p, &o1_p, &sc1, &x2_p, &o2_p, &sc2, &num_vecs, &blocks, &mma_scale };
            k->launch(grid, 1, 1, args, stream);
            return;
        }
        int warps = (num_vecs >= 64) ? 8 : 1;
        int grid = (warps == 8) ? (int) ((num_vecs + 7) >> 3) : (int) num_vecs;
        auto k = get_had_simt_rtc(dev, 4, "had_r_128_dual_simt_rtc", false, has_pre, has_post, warps);
        const void* x1_p = input1.data_ptr();
        void* o1_p = output1.data_ptr();
        const void* x2_p = input2.data_ptr();
        void* o2_p = output2.data_ptr();
        void* args[] = { &x1_p, &o1_p, &sc1, &x2_p, &o2_p, &sc2, &num_vecs, &blocks, &r_scale };
        k->launch(grid, 1, 1, args, stream);
    }
    else if (input1.dtype() == at::kFloat)
    {
        TORCH_CHECK_DTYPE(output1, kFloat);
        if (!rows || !blocks) return;
        int warps = (num_vecs >= 64) ? 8 : 1;
        int grid = (warps == 8) ? (int) ((num_vecs + 7) >> 3) : (int) num_vecs;
        auto k = get_had_simt_rtc(dev, 4, "had_r_128_dual_simt_rtc", true, has_pre, has_post, warps);
        const void* x1_p = input1.data_ptr();
        void* o1_p = output1.data_ptr();
        const void* x2_p = input2.data_ptr();
        void* o2_p = output2.data_ptr();
        void* args[] = { &x1_p, &o1_p, &sc1, &x2_p, &o2_p, &sc2, &num_vecs, &blocks, &r_scale };
        k->launch(grid, 1, 1, args, stream);
    }
    else TORCH_CHECK(false, "unsupported datatype");
}

/*
had_r_128 over a [B * rows_per_expert, cols] slab with per-expert pre/post scale vectors: the
scale of row r is table[ids[r / rows_per_expert]], tables are [E, cols] half. Works in place.
*/
void had_r_128_batch
(
    const at::Tensor& input,
    const at::Tensor& output,
    const c10::optional<at::Tensor>& pre_table,
    const c10::optional<at::Tensor>& post_table,
    const at::Tensor& ids,
    int rows_per_expert,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_DIV(input, 1, 128);
    TORCH_CHECK_DTYPE(ids, kLong);
    TORCH_CHECK(ids.is_contiguous(), "ids must be contiguous");
    TORCH_CHECK(rows_per_expert > 0, "rows_per_expert must be positive");
    TORCH_CHECK(pre_table.has_value() != post_table.has_value(), "exactly one of pre_table / post_table");
    int rows = (int) input.size(0);
    int cols = (int) input.size(1);
    TORCH_CHECK(rows % rows_per_expert == 0, "rows must be a multiple of rows_per_expert");
    TORCH_CHECK(ids.numel() >= rows / rows_per_expert, "ids too short for the slab");
    const at::Tensor& table = pre_table.has_value() ? pre_table.value() : post_table.value();
    TORCH_CHECK_DTYPE(table, kHalf);
    TORCH_CHECK_DIM(table, 2);
    TORCH_CHECK(table.is_contiguous() && table.size(1) == cols, "scale table must be contiguous [E, cols]");

    int blocks = cols / 128;
    float r_scale = scale * 0.088388347648f;
    int64_t num_vecs = (int64_t) rows * blocks;
    bool pre = pre_table.has_value();
    int dev = input.get_device();

    if (input.dtype() == at::kHalf)
    {
        TORCH_CHECK_DTYPE(output, kHalf);
        if (!rows || !blocks) return;
        const bool aligned16 = (
            ((uintptr_t) input.data_ptr() | (uintptr_t) output.data_ptr() | (uintptr_t) table.data_ptr()) & 15u
        ) == 0u;
        if (aligned16 && had_device_supports_mma_or_wmma(dev))
        {
            const int64_t total_tiles = (num_vecs + 1) >> 1;
            float mma_scale = r_scale * 4.0f;
            int warps = (total_tiles >= 64) ? 8 : 1;
            int grid = (warps == 8) ? (int) ((total_tiles + 15) >> 4) : (int) total_tiles;
            auto k = get_had_mma_rtc(dev, 2, "had_r_128_batch_mma_rtc", pre, !pre, true, warps);
            const void* x_p = input.data_ptr();
            void* o_p = output.data_ptr();
            const void* t_p = table.data_ptr();
            const void* id_p = ids.data_ptr();
            void* args[] = { &x_p, &o_p, &t_p, &id_p, &num_vecs, &blocks, &rows_per_expert, &mma_scale };
            k->launch(grid, 1, 1, args, stream);
            return;
        }
        int warps = (num_vecs >= 64) ? 8 : 1;
        int grid = (warps == 8) ? (int) ((num_vecs + 7) >> 3) : (int) num_vecs;
        auto k = get_had_simt_rtc(dev, 5, "had_r_128_batch_simt_rtc", false, pre, !pre, warps);
        const void* x_p = input.data_ptr();
        void* o_p = output.data_ptr();
        const void* t_p = table.data_ptr();
        const void* id_p = ids.data_ptr();
        void* args[] = { &x_p, &o_p, &t_p, &id_p, &num_vecs, &blocks, &rows_per_expert, &r_scale };
        k->launch(grid, 1, 1, args, stream);
    }
    else if (input.dtype() == at::kFloat)
    {
        TORCH_CHECK_DTYPE(output, kFloat);
        if (!rows || !blocks) return;
        int warps = (num_vecs >= 64) ? 8 : 1;
        int grid = (warps == 8) ? (int) ((num_vecs + 7) >> 3) : (int) num_vecs;
        auto k = get_had_simt_rtc(dev, 5, "had_r_128_batch_simt_rtc", true, pre, !pre, warps);
        const void* x_p = input.data_ptr();
        void* o_p = output.data_ptr();
        const void* t_p = table.data_ptr();
        const void* id_p = ids.data_ptr();
        void* args[] = { &x_p, &o_p, &t_p, &id_p, &num_vecs, &blocks, &rows_per_expert, &r_scale };
        k->launch(grid, 1, 1, args, stream);
    }
    else TORCH_CHECK(false, "unsupported datatype");
}

void had_r_128_quant_int8
(
    const at::Tensor& input,
    const at::Tensor& output,
    const at::Tensor& row_scales,
    const c10::optional<at::Tensor>& pre_scale,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DTYPE(input, kHalf);
    TORCH_CHECK_DTYPE(output, kChar);
    TORCH_CHECK_DTYPE(row_scales, kFloat);
    TORCH_CHECK(input.is_contiguous() && output.is_contiguous() && row_scales.is_contiguous(),
                "had_r_128_quant_int8: tensors must be contiguous");
    TORCH_CHECK(row_scales.numel() == input.size(0), "had_r_128_quant_int8: row_scales size mismatch");
    TORCH_CHECK_DIV(input, 1, 128);

    int rows = (int) input.size(0);
    int cols = (int) input.size(1);
    if (!rows || !cols) return;

    int dev = input.get_device();
    float r_scale = scale * 0.088388347648f;
    size_t smem = (size_t) cols * 2;  // sizeof(half)
    int max_smem = 49152 - 64;
    if (smem > (size_t) max_smem && cols <= 24576)
    {
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (optin >= (int) smem + 64) max_smem = optin - 64;
    }
    if (cols <= 24576 && (int) smem <= max_smem)
    {
        bool has_pre = pre_scale.has_value();
        const void* sc = has_pre ? OPTPTR(pre_scale) : nullptr;
        const bool aligned = ((((uintptr_t) input.data_ptr() | (uintptr_t) sc) & 15u) == 0u) &&
                             (((uintptr_t) output.data_ptr() & 7u) == 0u);
        const bool use_mma = aligned && had_device_supports_mma_or_wmma(dev);
        auto k = get_had_q8_smem_rtc(dev, use_mma, has_pre);
        if (smem + 64 > 49152)
            k->set_max_dynamic_smem(smem);
        const void* x_p = input.data_ptr();
        void* o_p = output.data_ptr();
        void* rs_p = row_scales.data_ptr();
        float sc_val = use_mma ? (r_scale * 4.0f) : r_scale;
        void* args[] = { &x_p, &o_p, &rs_p, &sc, &cols, &sc_val };
        k->launch(rows, 1, 1, args, stream, (int) smem);
    }
    else
    {
        at::Tensor tmp = at::empty_like(input);
        had_r_128(input, tmp, pre_scale, c10::nullopt, scale);
        auto k = get_quant_rows_int8_rtc(dev);
        const void* tmp_p = tmp.data_ptr();
        void* o_p = output.data_ptr();
        void* rs_p = row_scales.data_ptr();
        void* args[] = { &tmp_p, &o_p, &rs_p, &cols };
        k->launch(rows, 1, 1, args, stream);
    }
}

void act_mul_had_r_128_quant_int8
(
    const at::Tensor& g,
    const at::Tensor& u,
    const at::Tensor& output,
    const at::Tensor& row_scales,
    const c10::optional<at::Tensor>& pre_scale,
    const int act_type,
    const float act_limit,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(g.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(g, 2);
    TORCH_CHECK_SHAPES_FULL(g, u);
    TORCH_CHECK_SHAPES_FULL(g, output);
    TORCH_CHECK(g.dtype() == u.dtype(), "act_mul_had_r_128_quant_int8: g and u must have same dtype");
    bool input_fp32 = g.dtype() == at::kFloat;
    TORCH_CHECK(input_fp32 || g.dtype() == at::kHalf, "act_mul_had_r_128_quant_int8: g/u must be half or float");
    TORCH_CHECK_DTYPE(output, kChar);
    TORCH_CHECK_DTYPE(row_scales, kFloat);
    TORCH_CHECK(g.is_contiguous() && u.is_contiguous() && output.is_contiguous() && row_scales.is_contiguous(),
                "act_mul_had_r_128_quant_int8: tensors must be contiguous");
    TORCH_CHECK(row_scales.numel() == g.size(0), "act_mul_had_r_128_quant_int8: row_scales size mismatch");
    TORCH_CHECK_DIV(g, 1, 128);
    TORCH_CHECK(act_type >= 0 && act_type <= 2, "act_mul_had_r_128_quant_int8: act_type must be 0 (silu), 1 (gelu), or 2 (relu2)");

    int rows = (int) g.size(0);
    int cols = (int) g.size(1);
    if (!rows || !cols) return;

    int dev = g.get_device();
    float r_scale = scale * 0.088388347648f;
    float act_lim = act_limit;
    bool has_pre = pre_scale.has_value();
    const void* pre_ptr = has_pre ? OPTPTR(pre_scale) : nullptr;
    size_t smem = (size_t) cols * 2;  // sizeof(half)

    // Single-pass SMEM up to 48 KB (cols <= 24576), extended to 96 KB (cols <= 49152) where supported.
    // Reserve 64 B for static shared memory (s_amax[8] + s_inv_scale) so RDNA's 64 KB LDS cap is never exceeded.
    int max_smem = 49152 - 64;
    if (smem > (size_t) max_smem && smem <= 98304)
    {
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (optin >= (int) smem + 64) max_smem = optin - 64;
    }

    if ((int) smem <= max_smem)
    {
        auto k = get_act_had_q8_rtc(dev, true, act_type, input_fp32, has_pre);
        if (smem + 64 > 49152)
            k->set_max_dynamic_smem(smem);
        const void* g_p = g.data_ptr();
        const void* u_p = u.data_ptr();
        void* o_p = output.data_ptr();
        void* rs_p = row_scales.data_ptr();
        void* args[] = { &g_p, &u_p, &o_p, &rs_p, &pre_ptr, &cols, &act_lim, &r_scale };
        k->launch(rows, 1, 1, args, stream, (int) smem);
    }
    else
    {
        at::Tensor tmp = at::empty({rows, cols}, g.options().dtype(at::kHalf));
        auto k_tmp = get_act_had_q8_rtc(dev, false, act_type, input_fp32, has_pre);
        const void* g_p = g.data_ptr();
        const void* u_p = u.data_ptr();
        void* tmp_p = tmp.data_ptr();
        void* args_tmp[] = { &g_p, &u_p, &tmp_p, &pre_ptr, &act_lim, &r_scale };
        k_tmp->launch(rows, cols / 128, 1, args_tmp, stream);

        auto k_q = get_quant_rows_int8_rtc(dev);
        const void* tmp_cp = tmp.data_ptr();
        void* o_p = output.data_ptr();
        void* rs_p = row_scales.data_ptr();
        void* args_q[] = { &tmp_cp, &o_p, &rs_p, &cols };
        k_q->launch(rows, 1, 1, args_q, stream);
    }
}

void had_r_128_dequant_int32
(
    const at::Tensor& input,
    const at::Tensor& output,
    const at::Tensor& row_scales,
    const c10::optional<at::Tensor>& post_scale,
    const float w_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DTYPE(input, kInt);
    TORCH_CHECK_DTYPE(row_scales, kFloat);
    TORCH_CHECK(input.stride(1) == 1 && output.stride(1) == 1,
                "had_r_128_dequant_int32: last dim must be contiguous");
    TORCH_CHECK(row_scales.is_contiguous() && row_scales.numel() == input.size(0),
                "had_r_128_dequant_int32: row_scales size mismatch");
    TORCH_CHECK_DIV(input, 1, 128);

    int rows = (int) input.size(0);
    int cols = (int) input.size(1);
    if (!rows || !cols) return;

    bool out_fp32 = output.dtype() == at::kFloat;
    TORCH_CHECK(out_fp32 || output.dtype() == at::kHalf, "had_r_128_dequant_int32: unsupported output dtype");

    int blocks = cols / 128;
    int64_t num_vecs = (int64_t) rows * blocks;
    float w_scale_r = w_scale * 0.088388347648f;
    bool has_post = post_scale.has_value();
    const void* ps_ptr = has_post ? OPTPTR(post_scale) : nullptr;
    int64_t in_stride = input.stride(0);
    int64_t out_stride = output.stride(0);
    int dev = input.get_device();

    int warps = (num_vecs >= 64) ? 8 : 1;
    int grid = (warps == 8) ? (int) ((num_vecs + 7) >> 3) : (int) num_vecs;
    auto k = get_had_dequant_i32_rtc(dev, out_fp32, has_post, warps);
    const void* in_p = input.data_ptr();
    void* out_p = output.data_ptr();
    const void* rs_p = row_scales.data_ptr();
    void* args[] = { &in_p, &out_p, &rs_p, &ps_ptr, &num_vecs, &blocks, &in_stride, &out_stride, &w_scale_r };
    k->launch(grid, 1, 1, args, stream);
}
