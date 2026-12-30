// Pure-C++ host launcher for sparse draft head argmax (fp16 and int8 weights).
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/heads.cuh.

#include "sparse_head.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include "util.h"
#include "rtc_kernel.h"
#include "quant/exl3_devctx.cuh"

namespace {

constexpr int SH_THREADS    = 256;
constexpr int SH_WARPS      = 8;
constexpr int SH_COLS       = 128;
constexpr int SH_MAX_ROWS   = 4;
constexpr int SH_MAX_KSPLIT = 16;

struct ShValIdx
{
    float val;
    int idx;
};

}  // namespace

void sparse_head_argmax
(
    at::Tensor x,
    at::Tensor w,
    const c10::optional<at::Tensor>& bias,
    int64_t n_active,
    at::Tensor cols,
    at::Tensor out_ids,
    at::Tensor out_conf,
    at::Tensor scratch,
    const c10::optional<at::Tensor>& emb_rows,
    const c10::optional<at::Tensor>& out_emb,
    float pre_scale,
    float softcap,
    float post_scale,
    const c10::optional<at::Tensor>& w_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool is_i8 = (w.scalar_type() == at::kChar);
    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK(is_i8 || w.scalar_type() == at::kHalf, "sparse_head_argmax: w must be fp16 or int8");
    TORCH_CHECK_DTYPE(cols, kLong);
    TORCH_CHECK_DTYPE(out_ids, kLong);
    TORCH_CHECK_DTYPE(out_conf, kFloat);
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "sparse_head_argmax: x and w must be contiguous");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "sparse_head_argmax: x (m, k), w (k, n)");
    int m = (int) x.size(0);
    int k = (int) x.size(1);
    int n_alloc = (int) w.size(1);
    TORCH_CHECK(m >= 1 && m <= SH_MAX_ROWS, "sparse_head_argmax: at most 4 rows");
    TORCH_CHECK(w.size(0) == k && k % SH_WARPS == 0, "sparse_head_argmax: k mismatch or not divisible by 8");
    TORCH_CHECK(n_alloc % SH_COLS == 0 && n_alloc >= SH_COLS, "sparse_head_argmax: n must be a multiple of 128");
    TORCH_CHECK(n_active >= 1 && n_active <= n_alloc, "sparse_head_argmax: n_active out of range");
    TORCH_CHECK(cols.size(0) >= n_alloc, "sparse_head_argmax: cols too short");

    const void* w_scale_ptr = nullptr;
    int group_size = k;
    if (is_i8)
    {
        TORCH_CHECK(w_scale.has_value() && w_scale->defined(), "sparse_head_argmax: int8 w requires w_scale");
        TORCH_CHECK_DTYPE((*w_scale), kHalf);
        TORCH_CHECK(w_scale->is_contiguous(), "sparse_head_argmax: w_scale must be contiguous");
        int num_groups = 1;
        if (w_scale->dim() == 1)
        {
            TORCH_CHECK(w_scale->size(0) == n_alloc, "sparse_head_argmax: 1D w_scale length mismatch");
        }
        else
        {
            TORCH_CHECK(w_scale->dim() == 2 && w_scale->size(1) == n_alloc,
                        "sparse_head_argmax: w_scale must be (num_groups, n_alloc)");
            num_groups = (int) w_scale->size(0);
        }
        TORCH_CHECK(num_groups >= 1 && (k % num_groups) == 0,
                    "sparse_head_argmax: k must be divisible by w_scale num_groups");
        group_size = k / num_groups;
        w_scale_ptr = w_scale->data_ptr();
    }

    const int tiles = n_alloc / SH_COLS;
    const int device = x.get_device();
    const int num_sms = DevCtx::instance().get_num_sms(device);
    const int max_kb = (m <= 2) ? 2048 : 1024;

    int ksplit = 0;
    const int target_blocks = std::max(num_sms * 2, 1);
    for (int c = 1; c <= SH_MAX_KSPLIT; c <<= 1)
    {
        if (k % (c * SH_WARPS) != 0) continue;
        if (k / c > max_kb) continue;
        if (ksplit == 0) ksplit = c;
        else if (k / (c * SH_WARPS) >= 32) ksplit = c;
        else break;
        if (tiles * ksplit >= target_blocks) break;
    }
    TORCH_CHECK(ksplit > 0, "sparse_head_argmax: unsupported k");

    const size_t scratch_bytes = (size_t) scratch.numel() * (size_t) scratch.element_size();
    const size_t req_bytes = (ksplit == 1)
        ? (size_t) m * tiles * sizeof(ShValIdx)
        : (size_t) ksplit * m * n_alloc * sizeof(float);
    TORCH_CHECK(scratch_bytes >= req_bytes, "sparse_head_argmax: scratch too small");

    const float* bias_ptr = nullptr;
    if (bias.has_value() && bias->defined())
    {
        TORCH_CHECK_DTYPE((*bias), kFloat);
        TORCH_CHECK(bias->size(0) >= n_alloc, "sparse_head_argmax: bias too short");
        bias_ptr = (const float*) bias->data_ptr();
    }

    const void* emb_ptr = nullptr;
    void* out_emb_ptr = nullptr;
    int hidden = 0;
    if (emb_rows.has_value() && emb_rows->defined())
    {
        TORCH_CHECK(out_emb.has_value() && out_emb->defined(), "sparse_head_argmax: out_emb required with emb_rows");
        TORCH_CHECK_DTYPE((*emb_rows), kHalf);
        TORCH_CHECK_DTYPE((*out_emb), kHalf);
        TORCH_CHECK(emb_rows->is_contiguous() && out_emb->is_contiguous(), "sparse_head_argmax: embedding tensors must be contiguous");
        hidden = (int) emb_rows->size(1);
        TORCH_CHECK(emb_rows->size(0) >= n_alloc && out_emb->size(0) >= m && out_emb->size(1) == hidden,
                    "sparse_head_argmax: embedding shapes");
        emb_ptr = emb_rows->data_ptr();
        out_emb_ptr = out_emb->data_ptr();
    }

    const int kb = k / ksplit;
    const size_t smem_bytes = (((size_t) m * kb * sizeof(uint16_t) + 15) & ~size_t(15))
                            + (size_t) SH_WARPS * m * SH_COLS * sizeof(float);

    int n_act = (int) n_active;
    const void* x_p = x.data_ptr();
    const void* w_p = w.data_ptr();
    float* part_ptr = (float*) scratch.data_ptr();
    void* ks1_best_ptr = scratch.data_ptr();
    const int64_t* cols_p = (const int64_t*) cols.data_ptr();
    int64_t* out_ids_p = (int64_t*) out_ids.data_ptr();
    float* out_conf_p = (float*) out_conf.data_ptr();

    // Stage 1: partial matmul (and inline argmax when ksplit == 1)
    {
        const int ks1 = (ksplit == 1) ? 1 : 0;
        char key[48];
        snprintf(key, sizeof(key), "sh_part_%s_m%d_ks%d", is_i8 ? "i8" : "f16", m, ks1);
        auto kp = rtc_get_or_compile(
            device,
            key,
            {"rtc_kernels/heads.cuh"},
            is_i8 ? "sparse_head_partial_i8_rtc" : "sparse_head_partial_fp16_rtc",
            {
                {"KERNEL_KIND", is_i8 ? "3" : "2"},
                {"K_M",         std::to_string(m)},
                {"K_KS1",       ks1 ? "1" : "0"},
            },
            {},
            SH_THREADS, 1, 1,
            0
        );
        if (smem_bytes > 49152) kp->set_max_dynamic_smem(smem_bytes);

        if (is_i8)
        {
            void* args[] = { &x_p, &w_p, &w_scale_ptr, &group_size, &k, &n_alloc, &n_act, &ksplit, &bias_ptr, &part_ptr, &ks1_best_ptr };
            kp->launch(tiles, ksplit, 1, args, stream, (int) smem_bytes);
        }
        else
        {
            void* args[] = { &x_p, &w_p, &k, &n_alloc, &n_act, &ksplit, &bias_ptr, &part_ptr, &ks1_best_ptr };
            kp->launch(tiles, ksplit, 1, args, stream, (int) smem_bytes);
        }
    }

    // Stage 2: reduction + selection + optional embedding gather
    if (ksplit == 1)
    {
        auto ks = rtc_get_or_compile(
            device,
            "sh_select",
            {"rtc_kernels/heads.cuh"},
            "sparse_head_select_rtc",
            {{"KERNEL_KIND", "5"}},
            {},
            SH_THREADS, 1, 1,
            0
        );
        int n_items = tiles;
        void* args[] = { &ks1_best_ptr, &n_items, &cols_p, &out_ids_p, &out_conf_p, &emb_ptr, &out_emb_ptr, &hidden, &pre_scale, &softcap, &post_scale };
        ks->launch(m, 1, 1, args, stream);
    }
    else
    {
        int n_blocks = std::min(64, CEIL_DIVIDE(n_act, SH_THREADS));
        const size_t part_aligned = (req_bytes + 7) & ~size_t(7);
        const size_t tail_bytes = (size_t) m * n_blocks * sizeof(ShValIdx);
        if (n_blocks > 1 && scratch_bytes >= part_aligned + tail_bytes)
        {
            void* block_best = (char*) scratch.data_ptr() + part_aligned;
            auto kr = rtc_get_or_compile(
                device,
                "sh_reduce",
                {"rtc_kernels/heads.cuh"},
                "sparse_head_reduce_rtc",
                {{"KERNEL_KIND", "4"}},
                {},
                SH_THREADS, 1, 1,
                0
            );
            void* args_r[] = { &part_ptr, &ksplit, &m, &n_alloc, &n_act, &bias_ptr, &block_best };
            kr->launch(n_blocks, m, 1, args_r, stream);

            auto ks = rtc_get_or_compile(
                device,
                "sh_select",
                {"rtc_kernels/heads.cuh"},
                "sparse_head_select_rtc",
                {{"KERNEL_KIND", "5"}},
                {},
                SH_THREADS, 1, 1,
                0
            );
            void* args_s[] = { &block_best, &n_blocks, &cols_p, &out_ids_p, &out_conf_p, &emb_ptr, &out_emb_ptr, &hidden, &pre_scale, &softcap, &post_scale };
            ks->launch(m, 1, 1, args_s, stream);
        }
        else
        {
            auto kf = rtc_get_or_compile(
                device,
                "sh_final",
                {"rtc_kernels/heads.cuh"},
                "sparse_head_final_rtc",
                {{"KERNEL_KIND", "6"}},
                {},
                SH_THREADS, 1, 1,
                0
            );
            void* args_f[] = { &part_ptr, &ksplit, &m, &n_alloc, &n_act, &bias_ptr, &cols_p, &out_ids_p, &out_conf_p, &emb_ptr, &out_emb_ptr, &hidden, &pre_scale, &softcap, &post_scale };
            kf->launch(m, 1, 1, args_f, stream);
        }
    }
}
