// Pure-C++ host launcher for RoPE (with fused Q/K RMSNorm & Llama-4 scaling), l4_scale_q, and mRoPE pos IDs.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/norm_rope.cuh.

#include "rope.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "util.h"
#include "rtc_kernel.h"

namespace {

constexpr int ROPE_MAX_NUM_THREADS = 1024;
constexpr int ROPE_MAX_ROTATE_DIMS = 4;

}  // namespace

void rope_gr
(
    const at::Tensor& q,
    at::Tensor& out_q,
    const c10::optional<at::Tensor>& k,
    c10::optional<at::Tensor>& out_k,
    const at::Tensor& inv_freq,
    uint32_t position,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& position_ids,
    int rope_mode,
    float attn_factor,
    const c10::optional<at::Tensor>& q_norm,
    const c10::optional<at::Tensor>& k_norm,
    float norm_eps,
    float norm_constant_bias,
    float llama_4_scaling_beta,
    int llama_4_scaling_original,
    int rotate_dims,
    int rotate_offset,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE_OPT(k, kHalf);
    TORCH_CHECK_DIM(q, 4);
    TORCH_CHECK_DIM_OPT(k, 4);
    TORCH_CHECK(k.has_value() == out_k.has_value(), "rope: k and out_k must be given together");

    int bsz = (int) q.size(0);
    int seq_len = (int) q.size(1);
    int num_heads_q = (int) q.size(2);
    int q_head_stride = (int) q.stride(2);
    int k_head_stride = k.has_value() ? (int) k.value().stride(2) : 0;
    TORCH_CHECK(q.stride(3) == 1, "rope: q innermost dim must be dense");
    TORCH_CHECK(out_q.dtype() == q.dtype() && out_q.sizes() == q.sizes() && out_q.strides() == q.strides(),
                "rope: out_q must share q's dtype, shape and layout");
    int num_heads_k = 0;
    int head_dim = (int) q.size(3);
    int partial_head_dim = (int) (inv_freq.size(-1) * 2);
    int inv_freq_stride = 0;
    TORCH_CHECK(rotate_dims > 0 && rotate_dims <= ROPE_MAX_ROTATE_DIMS, "rotate_dims out of range");
    TORCH_CHECK(rotate_dims == 1 || head_dim == partial_head_dim * rotate_dims, "rotate_dims is inconsistent with inv_freq and head_dim");
    TORCH_CHECK(rotate_offset >= 0 && rotate_offset + partial_head_dim * rotate_dims <= head_dim,
                "rotate_offset out of range");
    TORCH_CHECK(head_dim % 2 == 0, "rope: head_dim must be even");
    TORCH_CHECK(head_dim <= 2 * ROPE_MAX_NUM_THREADS, "rope: head_dim must be at most 2048");
    TORCH_CHECK(rope_mode == ROPESTYLE_GPTJ || rope_mode == ROPESTYLE_NEOX, "rope: invalid rope_mode");

    const void* q_ptr = q.data_ptr();
    void* out_q_ptr = out_q.data_ptr();
    const void* k_ptr = OPTPTR(k);
    void* out_k_ptr = OPTPTR(out_k);

    if (k.has_value())
    {
        num_heads_k = (int) k.value().size(2);
        TORCH_CHECK(k.value().size(0) == bsz, "k is incorrect shape");
        TORCH_CHECK(k.value().size(1) == seq_len, "k is incorrect shape");
        TORCH_CHECK(k.value().size(3) == head_dim, "k is incorrect shape");
        TORCH_CHECK(k.value().stride(3) == 1, "rope: k innermost dim must be dense");
        TORCH_CHECK(out_k.value().dtype() == k.value().dtype() && out_k.value().sizes() == k.value().sizes() &&
                    out_k.value().strides() == k.value().strides(), "rope: out_k must share k's dtype, shape and layout");
    }

    const void* inv_freq_ptr = inv_freq.data_ptr();
    TORCH_CHECK_DTYPE(inv_freq, kFloat);
    TORCH_CHECK(inv_freq.is_contiguous(), "rope: inv_freq must be contiguous");
    int inv_freq_table = 0;
    if (inv_freq.dim() > 1)
    {
        TORCH_CHECK(inv_freq.dim() >= 2 && inv_freq.dim() <= 3, "inv_freq table must be 2-D or 3-D");
        TORCH_CHECK(bsz <= (inv_freq.dim() == 3 ? inv_freq.size(0) : 1), "rope: inv_freq table has fewer batch rows than q");
        inv_freq_table = 1;
        inv_freq_stride = (int) (inv_freq.size(-1) * inv_freq.size(-2));
    }

    const void* positions_ptr = OPTPTR(positions);
    const void* position_ids_ptr = OPTPTR(position_ids);
    int position_ids_stride = 1;
    TORCH_CHECK_DTYPE_OPT(positions, kInt);
    TORCH_CHECK_DTYPE_OPT(position_ids, kInt);
    TORCH_CHECK((positions_ptr != nullptr) + (position_ids_ptr != nullptr) <= 1, "invalid arguments");

    if (positions_ptr)
    {
        TORCH_CHECK_DIM(positions.value(), 1);
        TORCH_CHECK(positions.value().size(0) == bsz, "positions is incorrect shape");
    }

    if (position_ids_ptr)
    {
        TORCH_CHECK(position_ids.value().is_contiguous(), "position_ids must be contiguous");
        int rd = (int) position_ids.value().dim();
        TORCH_CHECK(rd == 2 || (rd == 3 && position_ids.value().size(-1) == rotate_dims), "position_ids wrong number of dims");
        TORCH_CHECK(position_ids.value().size(0) == bsz, "position_ids is incorrect shape");
        TORCH_CHECK(position_ids.value().size(1) == seq_len, "position_ids is incorrect shape");
        if (rd == 3) position_ids_stride = rotate_dims;
    }

    const void* q_norm_ptr = OPTPTR(q_norm);
    const void* k_norm_ptr = OPTPTR(k_norm);
    bool norm_fp16 = true;
    bool norm_bf16 = false;
    TORCH_CHECK(q_norm.has_value() || !k_norm.has_value(), "rope: k_norm requires q_norm");
    TORCH_CHECK(!q_norm.has_value() || !k.has_value() || k_norm.has_value(), "rope: q_norm with k requires k_norm");
    if (q_norm.has_value())
    {
        TORCH_CHECK(head_dim > 0, "rope: q/k norm over an empty head_dim");
        TORCH_CHECK_DIM(q_norm.value(), 1);
        TORCH_CHECK(q_norm.value().size(0) == head_dim, "q_norm is incorrect size");
        norm_bf16 = q_norm.value().dtype() == at::kBFloat16;
        norm_fp16 = q_norm.value().dtype() == at::kHalf;
        if (k_norm.has_value())
        {
            TORCH_CHECK(k_norm.value().dtype() == q_norm.value().dtype(), "q_norm and k_norm must be same dtype");
            TORCH_CHECK(k_norm.value().dim() == 1 && k_norm.value().size(0) == head_dim, "k_norm is incorrect size");
        }
    }
    TORCH_CHECK(norm_fp16 || norm_bf16, "rope: incorrect norm dtype");

    if (!bsz || !seq_len || !(num_heads_q + num_heads_k) || !head_dim) return;

    int warps = CEIL_DIVIDE(head_dim / 2, 32);
    int thr = warps * 32;
    int parallel_heads = MIN((ROPE_MAX_NUM_THREADS / thr), num_heads_q + num_heads_k);
    int head_groups = CEIL_DIVIDE(num_heads_q + num_heads_k, parallel_heads);
    if (seq_len * bsz >= 32) head_groups = 1;

    char key[64];
    snprintf(key, sizeof(key), "rope_m%d_bf%d_bx%d_by%d", rope_mode, norm_bf16 ? 1 : 0, thr, parallel_heads);
    auto kern = rtc_get_or_compile(
        q.get_device(),
        key,
        {"rtc_kernels/norm_rope.cuh"},
        "rope_rtc",
        {
            {"KERNEL_KIND", "2"},
            {"K_ROPE_MODE", std::to_string(rope_mode)},
            {"K_NORM_BF16", norm_bf16 ? "1" : "0"},
        },
        {},
        thr, parallel_heads, 1,
        0
    );

    int ipos = (int) position;
    void* kernel_args[] =
    {
        &q_ptr, &out_q_ptr, &k_ptr, &out_k_ptr, &inv_freq_ptr, &bsz,
        &seq_len, &num_heads_q, &num_heads_k, &head_dim, &q_head_stride, &k_head_stride,
        &partial_head_dim, &ipos, &positions_ptr, &position_ids_ptr, &attn_factor,
        &q_norm_ptr, &k_norm_ptr, &norm_eps, &norm_constant_bias, &inv_freq_table,
        &inv_freq_stride, &llama_4_scaling_beta, &llama_4_scaling_original,
        &position_ids_stride, &rotate_dims, &rotate_offset
    };
    kern->launch(seq_len, bsz, head_groups, kernel_args, stream);

    if (graph)
    {
        void* kernel_ptr = kern->handle();
        graph->record_param(kernel_ptr, GP_rope_inv_freq, 4);
        graph->record_param(kernel_ptr, GP_rope_position, 13, 4);
        graph->record_param(kernel_ptr, GP_rope_positions, 14);
        graph->record_param(kernel_ptr, GP_rope_position_ids, 15);
        graph->record_param(kernel_ptr, GP_rope_pid_stride, 25, 4);
        graph->record_param(kernel_ptr, GP_end, 0);
    }
}

void rope
(
    const at::Tensor& q,
    at::Tensor& out_q,
    const c10::optional<at::Tensor>& k,
    c10::optional<at::Tensor>& out_k,
    const at::Tensor& inv_freq,
    uint32_t position,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& position_ids,
    int rope_mode,
    float attn_factor,
    const c10::optional<at::Tensor>& q_norm,
    const c10::optional<at::Tensor>& k_norm,
    float norm_eps,
    float norm_constant_bias,
    float llama_4_scaling_beta,
    int llama_4_scaling_original,
    int rotate_dims,
    int rotate_offset
)
{
    rope_gr(q, out_q, k, out_k, inv_freq, position, positions, position_ids, rope_mode,
            attn_factor, q_norm, k_norm, norm_eps, norm_constant_bias, llama_4_scaling_beta,
            llama_4_scaling_original, rotate_dims, rotate_offset, nullptr);
}

int64_t gen_mrope_pos_ids
(
    at::Tensor mrope_pos_ids,
    at::Tensor ids,
    int merge_size,
    const std::vector<std::tuple<int64_t, int64_t>>& spans,
    const std::vector<std::tuple<int64_t, int64_t, int64_t>>& grids
)
{
    TORCH_CHECK(merge_size > 0, "gen_mrope_pos_ids: merge_size must be positive");
    TORCH_CHECK(grids.size() == spans.size(), "gen_mrope_pos_ids: spans and grids must pair up");
    for (size_t j = 0; j < spans.size(); ++j)
    {
        bool empty_span = std::get<1>(spans[j]) <= std::get<0>(spans[j]);
        TORCH_CHECK(empty_span || (std::get<0>(grids[j]) > 0 &&
                                   std::get<1>(grids[j]) / merge_size > 0 &&
                                   std::get<2>(grids[j]) / merge_size > 0),
                    "gen_mrope_pos_ids: empty grid for a non-empty embedding span");
    }

    int max_length = (int) mrope_pos_ids.size(1);
    int in_length = (int) ids.size(0);

    int64_t* in_ids = (int64_t*) ids.data_ptr();
    int64_t* pos_ids = (int64_t*) mrope_pos_ids.data_ptr();

    int64_t* out_t = pos_ids;
    int64_t* out_h = pos_ids + max_length;
    int64_t* out_w = pos_ids + 2 * max_length;

    int64_t base_t = 0;
    int64_t next_base_t = 0;

    for (int i = 0; i < max_length; ++i)
    {
        bool is_emb = false;
        if (i < in_length)
        {
            int64_t id = in_ids[i];

            for (size_t j = 0; j < spans.size(); ++j)
            {
                int64_t span_start = std::get<0>(spans[j]);
                int64_t span_end = std::get<1>(spans[j]);
                if (id >= span_start && id < span_end)
                {
                    is_emb = true;
                    int64_t k = id - span_start;
                    int64_t grid_t = std::get<0>(grids[j]);
                    int64_t grid_h = std::get<1>(grids[j]) / (int64_t) merge_size;
                    int64_t grid_w = std::get<2>(grids[j]) / (int64_t) merge_size;
                    int64_t k_t = base_t + (k / grid_w / grid_h) % grid_t;
                    int64_t k_h = base_t + (k / grid_w) % grid_h;
                    int64_t k_w = base_t + k % grid_w;
                    *out_t++ = k_t;
                    *out_h++ = k_h;
                    *out_w++ = k_w;
                    next_base_t = std::max(next_base_t, k_t + 1);
                    next_base_t = std::max(next_base_t, k_h + 1);
                    next_base_t = std::max(next_base_t, k_w + 1);
                    break;
                }
            }
        }
        if (!is_emb)
        {
            base_t = next_base_t;
            *out_t++ = base_t;
            *out_h++ = base_t;
            *out_w++ = base_t;
            base_t++;
            next_base_t = base_t;
        }
    }

    return next_base_t;
}

void l4_scale_q_gr
(
    at::Tensor& q,
    int bsz,
    int seq_len,
    int row_width,
    int row_stride,
    uint32_t position,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& position_ids,
    float llama_4_scaling_beta,
    int llama_4_scaling_original,
    int position_ids_stride,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK(row_width % 2 == 0 && row_stride % 2 == 0, "l4_scale_q: widths must be even");
    TORCH_CHECK(row_width <= row_stride, "l4_scale_q: row_width exceeds row_stride");
    if (!bsz || !seq_len || !row_width) return;

    auto kern = rtc_get_or_compile(
        q.get_device(),
        "rope_l4_scale_q",
        {"rtc_kernels/norm_rope.cuh"},
        "l4_scale_q_rtc",
        {{"KERNEL_KIND", "3"}},
        {},
        256, 1, 1,
        0
    );

    void* q_ptr = q.data_ptr();
    const void* positions_ptr = OPTPTR(positions);
    const void* position_ids_ptr = OPTPTR(position_ids);
    int ipos = (int) position;

    void* kernel_args[] =
    {
        &q_ptr, &seq_len, &row_width, &row_stride, &ipos, &positions_ptr, &position_ids_ptr,
        &llama_4_scaling_beta, &llama_4_scaling_original, &position_ids_stride
    };
    kern->launch(CEIL_DIVIDE(row_width / 2, 256), bsz * seq_len, 1, kernel_args, stream);

    if (graph)
    {
        void* kernel_ptr = kern->handle();
        graph->record_param(kernel_ptr, GP_rope_position, 4, 4);
        graph->record_param(kernel_ptr, GP_rope_positions, 5);
        graph->record_param(kernel_ptr, GP_rope_position_ids, 6);
        graph->record_param(kernel_ptr, GP_rope_pid_stride, 9, 4);
        graph->record_param(kernel_ptr, GP_end, 0);
    }
}
