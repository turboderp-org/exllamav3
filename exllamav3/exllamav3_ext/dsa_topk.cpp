// Pure-C++ host launcher for DSA lightning-indexer top-k & sequence state.
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/dsa_topk.cuh.

#include "dsa_topk.cuh"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

#include "util.h"
#include "graph.cuh"
#include "rtc_kernel.h"

namespace {

constexpr int DSA_TOPK_THREADS = 1024;
constexpr int DSA_TOPK_SPLIT_G = 32;
constexpr int DSA_TOPK_SPLIT_MIN_T = 32768;
constexpr int DSA_TOPK_SPLIT_MAX_R = 16;
constexpr int DSA_TOPK_SPLIT_MAX_KPAD = 4096;

inline void dsa_cuda_check(cudaError_t err, const char* where)
{
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        TORCH_CHECK(false, where, ": CUDA error: ", cudaGetErrorString(err));
    }
}

// Fixed-size per-device candidate workspace: allocated once at first use (warmup precedes
// graph capture) and never grown, so captured graphs can never hold a dangling pointer.
at::Tensor& dsa_topk_ws(int device)
{
    static std::mutex mtx;
    // Leaked: a static map would free its tensors from a static destructor at exit, after the CUDA
    // allocator has gone (a cudaMallocAsync free at teardown terminates the process)
    static auto* ws = new std::map<int, at::Tensor>();
    std::lock_guard<std::mutex> lock(mtx);
    auto it = ws->find(device);
    if (it == ws->end())
    {
        at::Tensor t = at::empty
        (
            {(int64_t) DSA_TOPK_SPLIT_MAX_R * DSA_TOPK_SPLIT_G * DSA_TOPK_SPLIT_MAX_KPAD * 2 +
             DSA_TOPK_SPLIT_MAX_R * DSA_TOPK_SPLIT_G},
            at::TensorOptions().dtype(at::kInt).device(at::Device(at::kCUDA, device))
        );
        it = ws->emplace(device, std::move(t)).first;
    }
    return it->second;
}

void dsa_topk_launch
(
    const at::Tensor& scores,
    at::Tensor& indices,
    int k,
    bool f32,
    Graph* graph,
    const void* t_ptr_,
    int t_seq,
    int split_t_hint,
    bool dynamic_scores,
    cudaStream_t stream
)
{
    int R = (int) scores.size(0);
    int T = (int) scores.size(1);
    int k_pad = (int) indices.size(1);
    int s_stride = (int) scores.stride(0);
    bool vec = s_stride % 8 == 0 && ((uintptr_t) scores.data_ptr()) % 16 == 0;
    if (dynamic_scores)
        TORCH_CHECK(vec, "dsa_topk: dynamic scores must be 16-byte aligned with 8-element aligned row stride");

    static const bool allow_split = [](){ const char* e = getenv("EXL3_DSA_TOPK_SPLIT"); return !(e && *e == '0'); }();
    int T_split = split_t_hint > 0 ? split_t_hint : T;
    bool split = allow_split && vec && t_seq == 0 &&
        R <= DSA_TOPK_SPLIT_MAX_R && T_split >= DSA_TOPK_SPLIT_MIN_T && k_pad <= DSA_TOPK_SPLIT_MAX_KPAD;
    int f32_i = f32 ? 1 : 0;

    if (split)
    {
        int G = std::min(DSA_TOPK_SPLIT_G, std::max(2, T_split / (8 * std::max(k, 1))));
        at::Tensor& ws = dsa_topk_ws(scores.device().index());
        int* ws_idx_typed = (int*) ws.data_ptr();
        int* ws_cnt_typed = ws_idx_typed + (size_t) DSA_TOPK_SPLIT_MAX_R * DSA_TOPK_SPLIT_G * DSA_TOPK_SPLIT_MAX_KPAD;
        void* ws_idx = (void*) ws_idx_typed;
        void* ws_cnt = (void*) ws_cnt_typed;
        void* ws_scr = (void*) (ws_cnt_typed + (size_t) DSA_TOPK_SPLIT_MAX_R * DSA_TOPK_SPLIT_G);

        char key_s[64], key_m[64];
        snprintf(key_s, sizeof(key_s), "dsa_topk_split_v1_f%d", f32_i);
        snprintf(key_m, sizeof(key_m), "dsa_topk_merge_f%d", f32_i);
        auto kern_s = rtc_get_or_compile(
            scores.get_device(),
            key_s,
            {"rtc_kernels/dsa_topk.cuh"},
            "dsa_topk_split_rtc",
            {
                {"KERNEL_KIND", "1"},
                {"K_VEC", "1"},
                {"K_FP32", std::to_string(f32_i)},
            },
            {},
            DSA_TOPK_THREADS, 1, 1,
            0
        );
        auto kern_m = rtc_get_or_compile(
            scores.get_device(),
            key_m,
            {"rtc_kernels/dsa_topk.cuh"},
            "dsa_topk_merge_rtc",
            {
                {"KERNEL_KIND", "2"},
                {"K_FP32", std::to_string(f32_i)},
            },
            {},
            DSA_TOPK_THREADS, 1, 1,
            0
        );

        const void* scores_ptr = scores.data_ptr();
        int ws_G = 0, ws_slot = -1, idx_offset = 0;
        void* args_s[] =
        {
            &scores_ptr, &ws_idx, &ws_scr, &ws_cnt,
            &T, &s_stride, &k, &k_pad, &t_ptr_,
            &ws_G, &ws_slot, &idx_offset
        };
        kern_s->launch(R, G, 1, args_s, stream);

        void* out_ptr = indices.data_ptr();
        void* null_scr = nullptr;
        void* null_cnt = nullptr;
        int out_stride = k_pad;
        int out_cnt_stride = 1;
        void* args_m[] =
        {
            &ws_idx, &ws_scr, &ws_cnt, &out_ptr,
            &G, &k, &k_pad, &null_scr, &null_cnt, &out_stride, &out_cnt_stride
        };
        kern_m->launch(R, 1, 1, args_m, stream);

        if (graph && (dynamic_scores || !t_ptr_))
        {
            void* kfn = kern_s->handle();
            if (dynamic_scores)
                graph->record_param(kfn, GP_dsa_scores, 0);
            if (!t_ptr_)
                graph->record_param(kfn, GP_dsa_T, 4, 4);
            if (dynamic_scores)
                graph->record_param(kfn, GP_dsa_stride, 5, 4);
            graph->record_param(kfn, GP_end, 0);
        }
        return;
    }

    int vec_i = vec ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "dsa_topk_v%d_f%d", vec_i, f32_i);
    auto kern = rtc_get_or_compile(
        scores.get_device(),
        key,
        {"rtc_kernels/dsa_topk.cuh"},
        "dsa_topk_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_VEC", std::to_string(vec_i)},
            {"K_FP32", std::to_string(f32_i)},
        },
        {},
        DSA_TOPK_THREADS, 1, 1,
        0
    );

    const void* scores_ptr = scores.data_ptr();
    void* out_ptr = indices.data_ptr();
    void* args[] =
    {
        &scores_ptr, &out_ptr, &T, &s_stride, &k, &k_pad, &t_ptr_, &t_seq
    };
    kern->launch(R, 1, 1, args, stream);

    if (graph && (dynamic_scores || !t_ptr_))
    {
        void* kfn = kern->handle();
        if (dynamic_scores)
            graph->record_param(kfn, GP_dsa_scores, 0);
        if (!t_ptr_)
            graph->record_param(kfn, GP_dsa_T, 2, 4);
        if (dynamic_scores)
            graph->record_param(kfn, GP_dsa_stride, 3, 4);
        graph->record_param(kfn, GP_end, 0);
    }
}

}  // namespace

void dsa_topk_prepare_cap(int device, int max_T, int k_pad)
{
    static const bool allow_split = [](){ const char* e = getenv("EXL3_DSA_TOPK_SPLIT"); return !(e && *e == '0'); }();
    if (!allow_split) return;
    if (max_T < DSA_TOPK_SPLIT_MIN_T || k_pad > DSA_TOPK_SPLIT_MAX_KPAD) return;
    (void) dsa_topk_ws(device);
}

void dsa_topk_prepare(const at::Tensor& scores_static, int k_pad)
{
    if (scores_static.dim() != 2) return;
    dsa_topk_prepare_cap(scores_static.device().index(), (int) scores_static.size(1), k_pad);
}

void dsa_topk_gr
(
    const at::Tensor& scores,
    at::Tensor& indices,
    int k,
    Graph* graph,
    const c10::optional<at::Tensor>& t_ptr,
    int t_seq,
    int split_t_hint,
    bool dynamic_scores
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    const bool f32 = scores.scalar_type() == at::kFloat;
    TORCH_CHECK(f32 || scores.scalar_type() == at::kHalf, "dsa_topk: scores must be float16 or float32");
    TORCH_CHECK_DTYPE(indices, kInt);
    TORCH_CHECK(scores.dim() == 2 && indices.dim() == 2, "dsa_topk: 2D tensors expected");
    TORCH_CHECK(scores.stride(1) == 1, "dsa_topk: scores innermost dim must be dense");
    TORCH_CHECK(indices.is_contiguous(), "dsa_topk: indices must be contiguous");
    int R = (int) scores.size(0);
    int T = (int) scores.size(1);
    int k_pad = (int) indices.size(1);
    TORCH_CHECK(indices.size(0) == R && k <= k_pad, "dsa_topk: output shape mismatch");
    TORCH_CHECK(k >= 0, "dsa_topk: negative k");
    TORCH_CHECK(k == 0 || T > 0, "dsa_topk: top-k over an empty score row");
    if (!R || !k_pad) return;
    if (!k)
    {
        dsa_cuda_check(cudaMemsetAsync(indices.data_ptr(), 0xff, (size_t) R * k_pad * sizeof(int), stream), "dsa_topk");
        return;
    }

    const void* t_ptr_ = t_ptr ? t_ptr.value().data_ptr() : nullptr;
    dsa_topk_launch(scores, indices, k, f32, graph, t_ptr_, t_seq, split_t_hint, dynamic_scores, stream);
}

void dsa_topk_tile
(
    const at::Tensor& scores,
    at::Tensor ws_idx,
    at::Tensor ws_scr,
    at::Tensor ws_cnt,
    int64_t slot,
    int64_t k,
    int64_t idx_offset
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const bool f32 = scores.scalar_type() == at::kFloat;
    TORCH_CHECK(f32 || scores.scalar_type() == at::kHalf, "dsa_topk_tile: scores must be float16 or float32");
    TORCH_CHECK_DTYPE(ws_idx, kInt);
    TORCH_CHECK(ws_scr.scalar_type() == scores.scalar_type(), "dsa_topk_tile: ws_scr must have the dtype of the scores");
    TORCH_CHECK_DTYPE(ws_cnt, kInt);
    TORCH_CHECK(scores.dim() == 2 && scores.stride(1) == 1, "dsa_topk_tile: scores must be (R, T) with dense rows");
    TORCH_CHECK(ws_idx.dim() == 3 && ws_idx.is_contiguous() && ws_scr.sizes() == ws_idx.sizes() &&
                ws_scr.is_contiguous() && ws_cnt.dim() == 2 && ws_cnt.is_contiguous(), "dsa_topk_tile: bad workspace");
    int R = (int) scores.size(0);
    int G = (int) ws_idx.size(1);
    int k_pad = (int) ws_idx.size(2);
    TORCH_CHECK(ws_idx.size(0) == R && ws_cnt.size(0) == R && ws_cnt.size(1) == G, "dsa_topk_tile: workspace rows/slots mismatch");
    TORCH_CHECK(slot >= 0 && slot < G && k <= k_pad && G <= DSA_TOPK_SPLIT_G, "dsa_topk_tile: bad slot / k");
    TORCH_CHECK(k >= 0, "dsa_topk_tile: negative k");
    if (!R) return;
    if (!k)
    {
        dsa_cuda_check(
            cudaMemset2DAsync((int*) ws_cnt.data_ptr() + slot, ws_cnt.stride(0) * sizeof(int), 0, sizeof(int), R, stream),
            "dsa_topk_tile"
        );
        return;
    }

    int T = (int) scores.size(1);
    int s_stride = (int) scores.stride(0);
    bool vec = s_stride % 8 == 0 && ((uintptr_t) scores.data_ptr()) % 16 == 0;
    int vec_i = vec ? 1 : 0;
    int f32_i = f32 ? 1 : 0;

    char key[64];
    snprintf(key, sizeof(key), "dsa_topk_split_v%d_f%d", vec_i, f32_i);
    auto kern = rtc_get_or_compile(
        scores.get_device(),
        key,
        {"rtc_kernels/dsa_topk.cuh"},
        "dsa_topk_split_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_VEC", std::to_string(vec_i)},
            {"K_FP32", std::to_string(f32_i)},
        },
        {},
        DSA_TOPK_THREADS, 1, 1,
        0
    );

    const void* scores_ptr = scores.data_ptr();
    void* ws_idx_ptr = ws_idx.data_ptr();
    void* ws_scr_ptr = ws_scr.data_ptr();
    void* ws_cnt_ptr = ws_cnt.data_ptr();
    int k_i = (int) k;
    const void* null_t = nullptr;
    int slot_i = (int) slot;
    int idx_off_i = (int) idx_offset;

    void* args[] =
    {
        &scores_ptr, &ws_idx_ptr, &ws_scr_ptr, &ws_cnt_ptr,
        &T, &s_stride, &k_i, &k_pad, &null_t,
        &G, &slot_i, &idx_off_i
    };
    kern->launch(R, 1, 1, args, stream);
}

void dsa_topk_merge_tiles
(
    const at::Tensor& ws_idx,
    const at::Tensor& ws_scr,
    const at::Tensor& ws_cnt,
    at::Tensor out_idx,
    const c10::optional<at::Tensor>& out_scr,
    const c10::optional<at::Tensor>& out_cnt,
    int64_t k
)
{
    const at::cuda::OptionalCUDAGuard device_guard(ws_idx.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const bool f32 = ws_scr.scalar_type() == at::kFloat;
    TORCH_CHECK_DTYPE(ws_idx, kInt);
    TORCH_CHECK(f32 || ws_scr.scalar_type() == at::kHalf, "dsa_topk_merge_tiles: ws_scr must be float16 or float32");
    TORCH_CHECK_DTYPE(ws_cnt, kInt);
    TORCH_CHECK_DTYPE(out_idx, kInt);
    TORCH_CHECK(ws_idx.dim() == 3 && ws_idx.is_contiguous() && ws_scr.is_contiguous() && ws_cnt.is_contiguous() &&
                out_idx.dim() == 2 && out_idx.stride(1) == 1, "dsa_topk_merge_tiles: bad tensors");
    int R = (int) ws_idx.size(0);
    int G = (int) ws_idx.size(1);
    int k_pad = (int) ws_idx.size(2);
    TORCH_CHECK(out_idx.size(0) == R && out_idx.size(1) == k_pad && k <= k_pad && G <= DSA_TOPK_SPLIT_G,
                "dsa_topk_merge_tiles: shape mismatch");
    TORCH_CHECK(ws_scr.sizes() == ws_idx.sizes() && ws_cnt.dim() == 2 && ws_cnt.size(0) == R && ws_cnt.size(1) == G,
                "dsa_topk_merge_tiles: workspace shape mismatch");
    TORCH_CHECK(k >= 0, "dsa_topk_merge_tiles: negative k");
    TORCH_CHECK(k == 0 || G > 0, "dsa_topk_merge_tiles: top-k over an empty set of tiles");
    void* os = nullptr;
    void* oc = nullptr;
    int oc_stride = 1;
    if (out_scr)
    {
        TORCH_CHECK(out_scr.value().scalar_type() == ws_scr.scalar_type(),
                    "dsa_topk_merge_tiles: out_scr must have the dtype of ws_scr");
        TORCH_CHECK(out_scr.value().sizes() == out_idx.sizes() && out_scr.value().strides() == out_idx.strides(),
                    "dsa_topk_merge_tiles: out_scr must match out_idx");
        os = out_scr.value().data_ptr();
    }
    if (out_cnt)
    {
        TORCH_CHECK_DTYPE(out_cnt.value(), kInt);
        TORCH_CHECK(out_cnt.value().dim() == 1 && out_cnt.value().size(0) == R, "dsa_topk_merge_tiles: bad out_cnt");
        oc = out_cnt.value().data_ptr();
        oc_stride = (int) out_cnt.value().stride(0);
    }
    if (!R) return;
    if (!k)
    {
        if (k_pad)
            dsa_cuda_check(
                cudaMemset2DAsync(out_idx.data_ptr(), out_idx.stride(0) * sizeof(int), 0xff, k_pad * sizeof(int), R, stream),
                "dsa_topk_merge_tiles"
            );
        if (oc)
            dsa_cuda_check(
                cudaMemset2DAsync(oc, oc_stride * sizeof(int), 0, sizeof(int), R, stream),
                "dsa_topk_merge_tiles"
            );
        return;
    }

    int f32_i = f32 ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "dsa_topk_merge_f%d", f32_i);
    auto kern = rtc_get_or_compile(
        ws_idx.get_device(),
        key,
        {"rtc_kernels/dsa_topk.cuh"},
        "dsa_topk_merge_rtc",
        {
            {"KERNEL_KIND", "2"},
            {"K_FP32", std::to_string(f32_i)},
        },
        {},
        DSA_TOPK_THREADS, 1, 1,
        0
    );

    const void* ws_idx_ptr = ws_idx.data_ptr();
    const void* ws_scr_ptr = ws_scr.data_ptr();
    const void* ws_cnt_ptr = ws_cnt.data_ptr();
    void* out_idx_ptr = out_idx.data_ptr();
    int k_i = (int) k;
    int out_stride = (int) out_idx.stride(0);

    void* args[] =
    {
        &ws_idx_ptr, &ws_scr_ptr, &ws_cnt_ptr, &out_idx_ptr,
        &G, &k_i, &k_pad, &os, &oc, &out_stride, &oc_stride
    };
    kern->launch(R, 1, 1, args, stream);
}

void dsa_seq_state_gr
(
    const at::Tensor& cache_seqlens,
    at::Tensor& arr,
    int bsz,
    int q_len,
    Graph* graph,
    int compress_rate
)
{
    const at::cuda::OptionalCUDAGuard device_guard(cache_seqlens.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(cache_seqlens, kInt);
    TORCH_CHECK_DTYPE(arr, kInt);
    TORCH_CHECK(arr.dim() == 2 && arr.size(0) == 2 && arr.size(1) >= bsz && arr.is_contiguous(),
                "dsa_seq_state: bad state array");
    TORCH_CHECK(compress_rate >= 1, "dsa_seq_state: bad compress_rate");

    int threads = ((bsz + 31) / 32) * 32;
    if (threads < 32) threads = 32;

    char key[64];
    snprintf(key, sizeof(key), "dsa_seq_state_t%d", threads);
    auto kern = rtc_get_or_compile(
        cache_seqlens.get_device(),
        key,
        {"rtc_kernels/dsa_topk.cuh"},
        "dsa_seq_state_rtc",
        {{"KERNEL_KIND", "3"}},
        {},
        threads, 1, 1,
        0
    );

    const void* seqlens_ptr = cache_seqlens.data_ptr();
    void* arr_ptr = arr.data_ptr();
    int arr_stride = (int) arr.size(1);

    void* args[] =
    {
        &seqlens_ptr, &arr_ptr, &bsz, &q_len, &arr_stride, &compress_rate
    };
    kern->launch(1, 1, 1, args, stream);

    if (graph)
    {
        void* kfn = kern->handle();
        graph->record_param(kfn, GP_attn_seqlens, 0);
        graph->record_param(kfn, GP_end, 0);
    }
}

void dsa_topk
(
    const at::Tensor& scores,
    at::Tensor indices,
    int64_t k,
    const c10::optional<at::Tensor>& t_ptr,
    int64_t t_seq
)
{
    dsa_topk_gr(scores, indices, (int) k, nullptr, t_ptr, (int) t_seq);
}
