// Pure-C++ host launcher for fused sampler, speculative rejection verification, bitmask, and draft top-K.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/sampling_fused.cuh.

#include "sampling_fused.cuh"
#include "../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include "../util.h"
#include "../cuda_drv.h"
#include "../rtc_kernel.h"

namespace {

constexpr int FS_THREADS = 256;
constexpr int FS_STATS_MAX_BLOCKS = 32;

std::shared_ptr<RTCKernel> get_fs_kernel(int dev, int kind, int fp16 = -1, int mode = -1, int bx = FS_THREADS)
{
    static const char* const kNames[] = {
        "fs_partial_max_rtc",
        "fs_histogram_rtc",
        "fs_histogram_refine_rtc",
        "fs_select_rtc",
        "fs_partial_argmax_rtc",
        "fs_finalize_rtc",
        "fs_partial_norm_rtc",
        "fs_rejection_decide_rtc",
        "fs_partial_argmax_residual_rtc",
        "fs_finalize_residual_rtc",
        "apply_logit_bitmask_rtc",
        "draft_topk_sample_rtc",
        "fs_partial_stats_rtc",
        "fs_stats_reduce_rtc",
    };

    char key[64];
    snprintf(key, sizeof(key), "fs_k%d_h%d_m%d", kind, fp16, mode);

    std::vector<std::pair<std::string, std::string>> defs;
    defs.emplace_back("KERNEL_KIND", std::to_string(kind));
    if (fp16 >= 0) defs.emplace_back("K_FP16", fp16 ? "1" : "0");
    if (mode >= 0) defs.emplace_back("K_MODE", std::to_string(mode));

    return rtc_get_or_compile(
        dev,
        key,
        {"rtc_kernels/sampling_fused.cuh"},
        kNames[kind],
        defs,
        {},
        bx, 1, 1,
        0
    );
}

}  // namespace

void fused_sampler
(
    const at::Tensor& logits,
    const c10::optional<at::Tensor>& logit_mask,
    const c10::optional<at::Tensor>& logit_bitmask,
    at::Tensor& out,
    at::Tensor& workspace,
    int size,
    float inv_temp,
    float minp_log,
    uint32_t random,
    int mode,
    int filters,
    int top_k,
    float top_p,
    float inv_temp_filter,
    const c10::optional<at::Tensor>& histogram,
    float n_sigma
)
{
    const Exl3DeviceGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(logits, 2);
    TORCH_CHECK(logits.is_contiguous(), "fused_sampler: logits must be contiguous");
    TORCH_CHECK_DTYPE(out, kLong);
    TORCH_CHECK_DTYPE(workspace, kFloat);
    TORCH_CHECK(mode >= 0 && mode <= 3, "fused_sampler: invalid mode");

    if (n_sigma <= 0.0f) filters &= ~FUSED_SAMPLER_F_NSIGMA;
    const bool use_nsigma = (mode >= 2) && ((filters & FUSED_SAMPLER_F_NSIGMA) != 0);

    int bsz = (int) logits.size(0);
    int dim = (int) logits.size(1);
    TORCH_CHECK(size > 0, "fused_sampler: sampling over an empty vocabulary (size bound 0)");
    TORCH_CHECK(size <= dim, "fused_sampler: invalid size bound");
    TORCH_CHECK(out.numel() == bsz, "fused_sampler: out must have bsz elements");

    const void* mask_ptr = nullptr;
    int mask_per_row = 0;
    if (logit_mask.has_value())
    {
        const at::Tensor& mask = logit_mask.value();
        TORCH_CHECK_DTYPE(mask, kHalf);
        TORCH_CHECK_DIM(mask, 2);
        TORCH_CHECK(mask.is_contiguous(), "fused_sampler: mask must be contiguous");
        TORCH_CHECK(mask.size(1) >= size, "fused_sampler: mask narrower than size bound");
        TORCH_CHECK(mask.size(0) == 1 || mask.size(0) == bsz, "fused_sampler: bad mask batch dim");
        TORCH_CHECK(mask.size(0) == 1 || mask.size(1) == dim, "fused_sampler: per-row mask must match logits width");
        mask_ptr = mask.data_ptr();
        mask_per_row = (mask.size(0) == bsz) ? 1 : 0;
    }

    const uint32_t* bits_ptr = nullptr;
    int bits_words = 0;
    if (logit_bitmask.has_value())
    {
        TORCH_CHECK(!mask_ptr, "fused_sampler: logit_mask and logit_bitmask are mutually exclusive");
        const at::Tensor& bits = logit_bitmask.value();
        TORCH_CHECK_DTYPE(bits, kInt);
        TORCH_CHECK_DIM(bits, 2);
        TORCH_CHECK(bits.is_contiguous(), "fused_sampler: bitmask must be contiguous");
        TORCH_CHECK(bits.size(1) * 32 >= size, "fused_sampler: bitmask narrower than size bound");
        TORCH_CHECK(bits.size(0) == 1 || bits.size(0) == bsz, "fused_sampler: bad bitmask batch dim");
        bits_ptr = (const uint32_t*) bits.data_ptr();
        bits_words = (int) bits.size(1);
        mask_per_row = (bits.size(0) == bsz) ? 1 : 0;
    }

    int num_blocks = MIN(CEIL_DIVIDE(size, FS_THREADS * 4), FUSED_SAMPLER_MAX_BLOCKS);
    TORCH_CHECK(workspace.numel() >= bsz * FUSED_SAMPLER_MAX_BLOCKS * 3, "fused_sampler: workspace too small");
    float* ws_max = (float*) workspace.data_ptr();
    void* ws_vi = (void*) (ws_max + bsz * FUSED_SAMPLER_MAX_BLOCKS);

    bool is_half = logits.dtype() == at::kHalf;
    bool is_float = logits.dtype() == at::kFloat;
    TORCH_CHECK(is_half || is_float, "fused_sampler: logits must be half or float");

    uint8_t* hist_ptr = nullptr;
    if (mode == 3)
    {
        TORCH_CHECK(histogram.has_value(), "fused_sampler: mode 3 requires a histogram buffer");
        const at::Tensor& hist = histogram.value();
        TORCH_CHECK_DTYPE(hist, kByte);
        TORCH_CHECK(hist.numel() >= bsz * FUSED_SAMPLER_HIST_STRIDE, "fused_sampler: histogram too small");
        hist_ptr = (uint8_t*) hist.data_ptr();
        TORCH_CHECK(((uintptr_t) hist_ptr) % 8 == 0, "fused_sampler: histogram must be 8-byte aligned");
    }

    if (!bsz) return;
    if (hist_ptr) exl3_gpu_memset_async(hist_ptr, 0, (size_t) bsz * FUSED_SAMPLER_HIST_STRIDE, stream);

    const int dev = logits.get_device();
    const int fp16 = is_half ? 1 : 0;
    const void* logits_p = logits.data_ptr();
    uint64_t* out_p = (uint64_t*) out.data_ptr();

    if (mode >= 2)
    {
        if (use_nsigma)
        {
            int stats_blocks = MIN(num_blocks, FS_STATS_MAX_BLOCKS);
            auto kp = get_fs_kernel(dev, 12, fp16);
            void* args_p[] = { &logits_p, &mask_ptr, &bits_ptr, &ws_vi, &dim, &size, &stats_blocks, &mask_per_row, &bits_words };
            kp->launch(stats_blocks, bsz, 1, args_p, stream);

            auto kr = get_fs_kernel(dev, 13, -1, -1, FS_STATS_MAX_BLOCKS);
            void* args_r[] = { &ws_vi, &ws_max, &stats_blocks, &filters, &minp_log, &n_sigma };
            kr->launch(bsz, 1, 1, args_r, stream);
        }
        else
        {
            auto km = get_fs_kernel(dev, 0, fp16);
            void* args[] = { &logits_p, &mask_ptr, &bits_ptr, &ws_max, &dim, &size, &num_blocks, &mask_per_row, &bits_words };
            km->launch(num_blocks, bsz, 1, args, stream);
        }
    }

    if (mode == 3)
    {
        auto kh = get_fs_kernel(dev, 1, fp16);
        void* args_h[] = {
            &logits_p, &mask_ptr, &bits_ptr, &ws_max, &hist_ptr,
            &dim, &size, &num_blocks, &mask_per_row, &bits_words, &filters, &minp_log, &inv_temp_filter
        };
        kh->launch(num_blocks, bsz, 1, args_h, stream);

        auto ks = get_fs_kernel(dev, 3);
        int phase0 = 0;
        void* args_s0[] = { &hist_ptr, &phase0, &filters, &top_k, &top_p, &minp_log, &inv_temp_filter };
        ks->launch(bsz, 1, 1, args_s0, stream);

        auto kr = get_fs_kernel(dev, 2, fp16);
        void* args_r[] = {
            &logits_p, &mask_ptr, &bits_ptr, &hist_ptr,
            &dim, &size, &num_blocks, &mask_per_row, &bits_words, &filters, &minp_log, &inv_temp_filter
        };
        int phase1 = 1;
        void* args_s1[] = { &hist_ptr, &phase1, &filters, &top_k, &top_p, &minp_log, &inv_temp_filter };

        int rounds = ((filters & FUSED_SAMPLER_F_TOPK) && (filters & FUSED_SAMPLER_F_TOPP)) ? 2 : 1;
        for (int r = 0; r < rounds; ++r)
        {
            kr->launch(num_blocks, bsz, 1, args_r, stream);
            ks->launch(bsz, 1, 1, args_s1, stream);
        }
    }

    {
        auto ka = get_fs_kernel(dev, 4, fp16, mode);
        void* args[] = {
            &logits_p, &mask_ptr, &bits_ptr, &ws_max, &ws_vi, &hist_ptr,
            &dim, &size, &num_blocks, &mask_per_row, &bits_words,
            &inv_temp, &minp_log, &filters, &inv_temp_filter, &random
        };
        ka->launch(num_blocks, bsz, 1, args, stream);
    }

    {
        auto kf = get_fs_kernel(dev, 5, -1, -1, FUSED_SAMPLER_MAX_BLOCKS);
        void* args[] = { &ws_vi, &out_p, &num_blocks };
        kf->launch(bsz, 1, 1, args, stream);
    }
}

void fused_rejection_verify
(
    const at::Tensor& logits,
    const c10::optional<at::Tensor>& logit_mask,
    const c10::optional<at::Tensor>& logit_bitmask,
    const at::Tensor& draft_ids,
    const at::Tensor& draft_cands,
    const at::Tensor& draft_probs,
    at::Tensor& out,
    at::Tensor& workspace,
    at::Tensor& rej_ctrl,
    int size,
    float inv_temp,
    float minp_log,
    uint32_t random,
    int mode,
    int filters,
    int top_k,
    float top_p,
    float inv_temp_filter,
    const c10::optional<at::Tensor>& histogram,
    float n_sigma
)
{
    const Exl3DeviceGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(logits, 2);
    TORCH_CHECK(logits.is_contiguous(), "fused_rejection_verify: logits must be contiguous");
    TORCH_CHECK_DIM(draft_ids, 1);
    TORCH_CHECK_DIM(draft_cands, 2);
    TORCH_CHECK_DIM(draft_probs, 2);
    TORCH_CHECK_DTYPE(draft_ids, kLong);
    TORCH_CHECK_DTYPE(draft_cands, kLong);
    TORCH_CHECK_DTYPE(draft_probs, kFloat);
    TORCH_CHECK(draft_ids.is_contiguous() && draft_cands.is_contiguous() && draft_probs.is_contiguous(),
                "fused_rejection_verify: draft tensors must be contiguous");
    TORCH_CHECK_DTYPE(out, kLong);
    TORCH_CHECK(out.numel() >= 2 && out.is_contiguous(), "fused_rejection_verify: out must have >= 2 contiguous longs");
    TORCH_CHECK_DTYPE(workspace, kFloat);
    TORCH_CHECK_DTYPE(rej_ctrl, kByte);
    TORCH_CHECK(rej_ctrl.numel() >= FUSED_SAMPLER_REJ_CTRL_BYTES, "fused_rejection_verify: rej_ctrl too small");
    TORCH_CHECK(mode >= 1 && mode <= 3, "fused_rejection_verify: mode must be 1, 2, or 3");

    if (n_sigma <= 0.0f) filters &= ~FUSED_SAMPLER_F_NSIGMA;
    const bool use_nsigma = (mode >= 2) && ((filters & FUSED_SAMPLER_F_NSIGMA) != 0);

    int W = (int) logits.size(0);
    int dim = (int) logits.size(1);
    int n_draft = (int) draft_ids.size(0);
    int K = (int) draft_cands.size(1);
    TORCH_CHECK(W >= 1 && n_draft >= 1 && n_draft <= W, "fused_rejection_verify: bad W / n_draft");
    TORCH_CHECK(draft_cands.size(0) == n_draft && draft_probs.sizes() == draft_cands.sizes(),
                "fused_rejection_verify: draft_cands / draft_probs shape mismatch");
    TORCH_CHECK(K >= 1 && K <= FUSED_SAMPLER_MAX_REJ_K, "fused_rejection_verify: K out of range (1..32)");
    TORCH_CHECK(size > 0 && size <= dim, "fused_rejection_verify: invalid size bound");

    const void* mask_ptr = nullptr;
    int mask_per_row = 0;
    if (logit_mask.has_value())
    {
        const at::Tensor& mask = logit_mask.value();
        TORCH_CHECK_DTYPE(mask, kHalf);
        TORCH_CHECK_DIM(mask, 2);
        TORCH_CHECK(mask.is_contiguous(), "fused_rejection_verify: mask must be contiguous");
        TORCH_CHECK(mask.size(1) >= size, "fused_rejection_verify: mask narrower than size bound");
        TORCH_CHECK(mask.size(0) == 1 || mask.size(0) == W, "fused_rejection_verify: bad mask batch dim");
        TORCH_CHECK(mask.size(0) == 1 || mask.size(1) == dim, "fused_rejection_verify: per-row mask must match logits width");
        mask_ptr = mask.data_ptr();
        mask_per_row = (mask.size(0) == W) ? 1 : 0;
    }

    const uint32_t* bits_ptr = nullptr;
    int bits_words = 0;
    if (logit_bitmask.has_value())
    {
        TORCH_CHECK(!mask_ptr, "fused_rejection_verify: logit_mask and logit_bitmask are mutually exclusive");
        const at::Tensor& bits = logit_bitmask.value();
        TORCH_CHECK_DTYPE(bits, kInt);
        TORCH_CHECK_DIM(bits, 2);
        TORCH_CHECK(bits.is_contiguous(), "fused_rejection_verify: bitmask must be contiguous");
        TORCH_CHECK(bits.size(1) * 32 >= size, "fused_rejection_verify: bitmask narrower than size bound");
        TORCH_CHECK(bits.size(0) == 1 || bits.size(0) == W, "fused_rejection_verify: bad bitmask batch dim");
        bits_ptr = (const uint32_t*) bits.data_ptr();
        bits_words = (int) bits.size(1);
        mask_per_row = (bits.size(0) == W) ? 1 : 0;
    }

    int num_blocks = MIN(CEIL_DIVIDE(size, FS_THREADS * 4), FUSED_SAMPLER_MAX_BLOCKS);
    TORCH_CHECK(workspace.numel() >= W * FUSED_SAMPLER_MAX_BLOCKS * 3, "fused_rejection_verify: workspace too small");
    float* ws_max = (float*) workspace.data_ptr();
    float* ws_sum = ws_max + W * FUSED_SAMPLER_MAX_BLOCKS;
    void* ws_vi = (void*) ws_sum;

    bool is_half = logits.dtype() == at::kHalf;
    bool is_float = logits.dtype() == at::kFloat;
    TORCH_CHECK(is_half || is_float, "fused_rejection_verify: logits must be half or float");

    uint8_t* hist_ptr = nullptr;
    if (mode == 3)
    {
        TORCH_CHECK(histogram.has_value(), "fused_rejection_verify: mode 3 requires a histogram buffer");
        const at::Tensor& hist = histogram.value();
        TORCH_CHECK_DTYPE(hist, kByte);
        TORCH_CHECK(hist.numel() >= W * FUSED_SAMPLER_HIST_STRIDE, "fused_rejection_verify: histogram too small");
        hist_ptr = (uint8_t*) hist.data_ptr();
        TORCH_CHECK(((uintptr_t) hist_ptr) % 8 == 0, "fused_rejection_verify: histogram must be 8-byte aligned");
        exl3_gpu_memset_async(hist_ptr, 0, (size_t) W * FUSED_SAMPLER_HIST_STRIDE, stream);
    }

    const int dev = logits.get_device();
    const int fp16 = is_half ? 1 : 0;
    const void* logits_p = logits.data_ptr();
    const int64_t* dids_p = (const int64_t*) draft_ids.data_ptr();
    const int64_t* dcands_p = (const int64_t*) draft_cands.data_ptr();
    const float* dprobs_p = (const float*) draft_probs.data_ptr();
    uint64_t* out_p = (uint64_t*) out.data_ptr();
    void* ctrl_ptr = rej_ctrl.data_ptr();

    // Pass 1: per-row max (or max/mean/var stats for top-n-sigma)
    if (use_nsigma)
    {
        int stats_blocks = MIN(num_blocks, FS_STATS_MAX_BLOCKS);
        auto kp = get_fs_kernel(dev, 12, fp16);
        void* args_p[] = { &logits_p, &mask_ptr, &bits_ptr, &ws_vi, &dim, &size, &stats_blocks, &mask_per_row, &bits_words };
        kp->launch(stats_blocks, W, 1, args_p, stream);

        auto kr = get_fs_kernel(dev, 13, -1, -1, FS_STATS_MAX_BLOCKS);
        void* args_r[] = { &ws_vi, &ws_max, &stats_blocks, &filters, &minp_log, &n_sigma };
        kr->launch(W, 1, 1, args_r, stream);
    }
    else
    {
        auto km = get_fs_kernel(dev, 0, fp16);
        void* args[] = { &logits_p, &mask_ptr, &bits_ptr, &ws_max, &dim, &size, &num_blocks, &mask_per_row, &bits_words };
        km->launch(num_blocks, W, 1, args, stream);
    }

    // Mode 3: histogram cutoff selection
    if (mode == 3)
    {
        auto kh = get_fs_kernel(dev, 1, fp16);
        void* args_h[] = {
            &logits_p, &mask_ptr, &bits_ptr, &ws_max, &hist_ptr,
            &dim, &size, &num_blocks, &mask_per_row, &bits_words, &filters, &minp_log, &inv_temp_filter
        };
        kh->launch(num_blocks, W, 1, args_h, stream);

        auto ks = get_fs_kernel(dev, 3);
        int phase0 = 0;
        void* args_s0[] = { &hist_ptr, &phase0, &filters, &top_k, &top_p, &minp_log, &inv_temp_filter };
        ks->launch(W, 1, 1, args_s0, stream);

        auto kr = get_fs_kernel(dev, 2, fp16);
        void* args_r[] = {
            &logits_p, &mask_ptr, &bits_ptr, &hist_ptr,
            &dim, &size, &num_blocks, &mask_per_row, &bits_words, &filters, &minp_log, &inv_temp_filter
        };
        int phase1 = 1;
        void* args_s1[] = { &hist_ptr, &phase1, &filters, &top_k, &top_p, &minp_log, &inv_temp_filter };

        int rounds = ((filters & FUSED_SAMPLER_F_TOPK) && (filters & FUSED_SAMPLER_F_TOPP)) ? 2 : 1;
        for (int r = 0; r < rounds; ++r)
        {
            kr->launch(num_blocks, W, 1, args_r, stream);
            ks->launch(W, 1, 1, args_s1, stream);
        }
    }

    // Pass 2: normalizer, rejection decision, residual sample
    {
        auto kn = get_fs_kernel(dev, 6, fp16, mode);
        void* args_n[] = {
            &logits_p, &mask_ptr, &bits_ptr, &ws_max, &ws_sum, &hist_ptr,
            &dim, &size, &num_blocks, &mask_per_row, &bits_words,
            &inv_temp, &minp_log, &filters, &inv_temp_filter
        };
        kn->launch(num_blocks, W, 1, args_n, stream);

        auto kd = get_fs_kernel(dev, 7, fp16, mode);
        void* args_d[] = {
            &logits_p, &mask_ptr, &bits_ptr, &ws_max, &ws_sum, &hist_ptr,
            &dids_p, &dcands_p, &dprobs_p, &out_p, &ctrl_ptr,
            &W, &n_draft, &K, &dim, &size, &num_blocks, &mask_per_row, &bits_words,
            &inv_temp, &minp_log, &filters, &inv_temp_filter, &random
        };
        kd->launch(1, 1, 1, args_d, stream);

        auto kr = get_fs_kernel(dev, 8, fp16, mode);
        void* args_r[] = {
            &logits_p, &mask_ptr, &bits_ptr, &ws_vi, &hist_ptr, &ctrl_ptr,
            &dim, &size, &num_blocks, &mask_per_row, &bits_words,
            &inv_temp, &minp_log, &filters, &inv_temp_filter, &random
        };
        kr->launch(num_blocks, 1, 1, args_r, stream);
    }

    {
        auto kf = get_fs_kernel(dev, 9, -1, -1, FUSED_SAMPLER_MAX_BLOCKS);
        void* args[] = { &ws_vi, &ctrl_ptr, &out_p, &num_blocks };
        kf->launch(1, 1, 1, args, stream);
    }
}

void apply_logit_bitmask
(
    const at::Tensor& logits_in,
    at::Tensor& logits_out,
    const at::Tensor& bitmask
)
{
    const Exl3DeviceGuard device_guard(logits_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(logits_in, 2);
    TORCH_CHECK(logits_in.is_contiguous(), "apply_logit_bitmask: logits must be contiguous");
    TORCH_CHECK(logits_out.is_contiguous(), "apply_logit_bitmask: output must be contiguous");
    TORCH_CHECK(logits_out.sizes() == logits_in.sizes(), "apply_logit_bitmask: shape mismatch");
    TORCH_CHECK(logits_out.dtype() == logits_in.dtype(), "apply_logit_bitmask: dtype mismatch");
    TORCH_CHECK_DTYPE(bitmask, kInt);
    TORCH_CHECK_DIM(bitmask, 2);
    TORCH_CHECK(bitmask.is_contiguous(), "apply_logit_bitmask: bitmask must be contiguous");

    int bsz = (int) logits_in.size(0);
    int dim = (int) logits_in.size(1);
    TORCH_CHECK(bitmask.size(0) == 1 || bitmask.size(0) == bsz, "apply_logit_bitmask: bad bitmask batch dim");

    bool is_half = logits_in.dtype() == at::kHalf;
    bool is_float = logits_in.dtype() == at::kFloat;
    TORCH_CHECK(is_half || is_float, "apply_logit_bitmask: logits must be half or float");
    if (!bsz || !dim) return;

    auto k = get_fs_kernel(logits_in.get_device(), 10, is_half ? 1 : 0);
    const void* in_p = logits_in.data_ptr();
    void* out_p = logits_out.data_ptr();
    const uint32_t* bits_p = (const uint32_t*) bitmask.data_ptr();
    int bits_per_row = (bitmask.size(0) == bsz) ? 1 : 0;
    int bits_words = (int) bitmask.size(1);
    void* args[] = { &in_p, &out_p, &bits_p, &dim, &bits_per_row, &bits_words };
    k->launch(MIN(CEIL_DIVIDE(dim, FS_THREADS * 4), FUSED_SAMPLER_MAX_BLOCKS), bsz, 1, args, stream);
}

void draft_topk_sample
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& inv_temp,
    const at::Tensor& minp_log,
    at::Tensor& out_ids,
    at::Tensor& out_conf,
    at::Tensor& out_probs,
    at::Tensor& out_idx,
    uint32_t seed
)
{
    const Exl3DeviceGuard device_guard(unary.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(unary, 3);
    TORCH_CHECK_DIM(cands, 3);
    TORCH_CHECK_DTYPE(unary, kFloat);
    TORCH_CHECK_DTYPE(cands, kLong);
    TORCH_CHECK_DTYPE(inv_temp, kFloat);
    TORCH_CHECK_DTYPE(minp_log, kFloat);
    TORCH_CHECK(unary.is_contiguous() && cands.is_contiguous() && inv_temp.is_contiguous() && minp_log.is_contiguous(),
                "draft_topk_sample: inputs must be contiguous");
    int bsz = (int) unary.size(0);
    int rows = (int) unary.size(1);
    int K = (int) unary.size(2);
    TORCH_CHECK(K >= 1 && K <= FUSED_SAMPLER_MAX_REJ_K, "draft_topk_sample: K out of range (1..32)");
    int total = bsz * rows;
    if (!total) return;

    auto k = get_fs_kernel(unary.get_device(), 11, -1, -1, 32);
    const float* unary_p = (const float*) unary.data_ptr();
    const int64_t* cands_p = (const int64_t*) cands.data_ptr();
    const float* it_p = (const float*) inv_temp.data_ptr();
    const float* mp_p = (const float*) minp_log.data_ptr();
    int64_t* oids_p = (int64_t*) out_ids.data_ptr();
    float* oconf_p = (float*) out_conf.data_ptr();
    float* oprobs_p = (float*) out_probs.data_ptr();
    int64_t* oidx_p = (int64_t*) out_idx.data_ptr();
    void* args[] = { &unary_p, &cands_p, &it_p, &mp_p, &oids_p, &oconf_p, &oprobs_p, &oidx_p, &rows, &K, &total, &seed };
    k->launch(CEIL_DIVIDE(total, 32), 1, 1, args, stream);
}
