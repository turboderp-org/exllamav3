// Pure-C++ host launcher for runtime LoRA delta (scalar two-launch + CUDA SM80+ fused MMA).
// Device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/lora.cuh.

#include "lora.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include "util.h"
#include "rtc_kernel.h"

namespace {

constexpr int LORA_A_THREADS = 128;
constexpr int LORA_B_THREADS = 256;

#if !defined(USE_ROCM)
struct LoraDevInfo
{
    int major;
    int sm_count;
};

LoraDevInfo get_lora_dev_info(int dev)
{
    static std::mutex mu;
    static std::unordered_map<int, LoraDevInfo> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(dev);
    if (it != cache.end()) return it->second;

    LoraDevInfo info{};
    cudaDeviceGetAttribute(&info.major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&info.sm_count, cudaDevAttrMultiProcessorCount, dev);
    cache[dev] = info;
    return info;
}
#endif

}  // namespace

void lora_a_gr
(
    const at::Tensor& x,
    const at::Tensor& a,
    at::Tensor& t,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(a, kHalf);
    TORCH_CHECK_DTYPE(t, kFloat);
    TORCH_CHECK_DIM(a, 2);
    TORCH_CHECK_DIM(t, 2);
    TORCH_CHECK(x.is_contiguous() && a.is_contiguous() && t.is_contiguous(), "lora_a: tensors must be contiguous");

    int K = (int) x.size(-1);
    int m = (int) (x.numel() / K);
    int R = (int) a.size(0);
    TORCH_CHECK(a.size(1) >= K, "lora_a: A is narrower than x");
    TORCH_CHECK(t.size(0) >= m && t.size(1) == R, "lora_a: t has the wrong shape");
    if (!m) return;

    auto k = rtc_get_or_compile(
        x.get_device(),
        "lora_a",
        {"rtc_kernels/lora.cuh"},
        "lora_a_rtc",
        {{"KERNEL_KIND", "0"}},
        {},
        LORA_A_THREADS, 1, 1,
        0
    );

    const void* x_p = x.data_ptr();
    const void* a_p = a.data_ptr();
    float* t_p = (float*) t.data_ptr();
    int a_stride = (int) a.size(1);
    void* args[] = { &x_p, &a_p, &t_p, &K, &a_stride, &R };
    k->launch(R, m, 1, args, stream);

    if (graph)
    {
        void* kh = k->handle();
        graph->record_param(kh, GP_lora_x, 0);
        graph->record_param(kh, GP_end, 0);
    }
}

void lora_b_gr
(
    const at::Tensor& t,
    const at::Tensor& b,
    at::Tensor& y,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(t, kFloat);
    TORCH_CHECK_DTYPE(b, kHalf);
    TORCH_CHECK_FLOAT_HALF(y);
    TORCH_CHECK_DIM(t, 2);
    TORCH_CHECK_DIM(b, 2);
    TORCH_CHECK(t.is_contiguous() && b.is_contiguous(), "lora_b: t and B must be contiguous");
    TORCH_CHECK(y.dim() >= 2 && y.stride(-1) == 1, "lora_b: y must have unit column stride");
    for (int d = 0; d < y.dim() - 2; ++d)
        TORCH_CHECK(y.size(d) == 1 || y.stride(d) == y.stride(d + 1) * y.size(d + 1), "lora_b: y rows must be uniformly strided");

    int R = (int) b.size(0);
    int N = (int) y.size(-1);
    int m = (int) (y.numel() / N);
    TORCH_CHECK(b.size(1) >= N, "lora_b: B is narrower than y");
    TORCH_CHECK(t.size(0) >= m && t.size(1) == R, "lora_b: t has the wrong shape");
    if (!m) return;

    const bool y_fp32 = (y.dtype() == at::kFloat);
    auto k = rtc_get_or_compile(
        y.get_device(),
        y_fp32 ? "lora_b_f32" : "lora_b_f16",
        {"rtc_kernels/lora.cuh"},
        "lora_b_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_Y_FP32",    y_fp32 ? "1" : "0"},
        },
        {},
        LORA_B_THREADS, 1, 1,
        0
    );

    const float* t_p = (const float*) t.data_ptr();
    const void* b_p = b.data_ptr();
    void* y_p = y.data_ptr();
    int t_stride = (int) t.size(1);
    int b_stride = (int) b.size(1);
    int y_stride = (int) y.stride(-2);
    void* args[] = { &t_p, &b_p, &y_p, &R, &t_stride, &b_stride, &y_stride, &N };
    k->launch(CEIL_DIVIDE(N, LORA_B_THREADS), m, 1, args, stream);

    if (graph)
    {
        void* kh = k->handle();
        graph->record_param(kh, GP_lora_y, 2);
        graph->record_param(kh, GP_end, 0);
    }
}

void lora_fused_gr
(
    const at::Tensor& x,
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& y,
    at::Tensor& t_part,
    at::Tensor& t_h,
    at::Tensor& barrier,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(a, kHalf);
    TORCH_CHECK_DTYPE(b, kHalf);
    TORCH_CHECK_FLOAT_HALF(y);
    TORCH_CHECK_DIM(a, 2);
    TORCH_CHECK_DIM(b, 2);
    TORCH_CHECK(x.is_contiguous() && a.is_contiguous() && b.is_contiguous(), "lora_fused: x, A, B must be contiguous");
    TORCH_CHECK(y.dim() >= 2 && y.stride(-1) == 1, "lora_fused: y must have unit column stride");
    for (int d = 0; d < y.dim() - 2; ++d)
        TORCH_CHECK(y.size(d) == 1 || y.stride(d) == y.stride(d + 1) * y.size(d + 1), "lora_fused: y rows must be uniformly strided");

    int K = (int) x.size(-1);
    int m = (int) (x.numel() / K);
    int R = (int) a.size(0);
    int N = (int) y.size(-1);
    TORCH_CHECK(b.size(0) == R, "lora_fused: A and B ranks differ");
    TORCH_CHECK(a.size(1) >= K, "lora_fused: A is narrower than x");
    TORCH_CHECK(b.size(1) >= N, "lora_fused: B is narrower than y");
    TORCH_CHECK((int) (y.numel() / N) == m, "lora_fused: x and y row counts differ");
    if (!m) return;

#if !defined(USE_ROCM)
    const int dev = x.get_device();
    const LoraDevInfo info = get_lora_dev_info(dev);
    const bool use_fused = (info.major >= 8) && (m > 8 || R > 32);
    if (use_fused)
    {
        cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

        TORCH_CHECK_DTYPE(t_part, kFloat);
        TORCH_CHECK_DTYPE(t_h, kHalf);
        TORCH_CHECK_DTYPE(barrier, kInt);
        TORCH_CHECK(t_part.is_contiguous() && t_h.is_contiguous() && barrier.is_contiguous(), "lora_fused: scratch must be contiguous");

        const int m_tiles = (m <= 16) ? 1 : 2;
        const bool y_fp32 = (y.dtype() == at::kFloat);
        const int BM = m_tiles * 16;
        const int M_blocks = (m + BM - 1) / BM;
        const int R_blocks = (R + 15) >> 4;
        const int N_tiles = (N + 31) >> 5;
        const int T_B = M_blocks * N_tiles;

        TORCH_CHECK(t_h.numel() >= (int64_t) m * R && barrier.numel() >= 2 + (int64_t) M_blocks * R_blocks,
                    "lora_fused: scratch buffer too small");

        char key[48];
        snprintf(key, sizeof(key), "lora_fused_mt%d_f%d", m_tiles, y_fp32 ? 1 : 0);
        auto k = rtc_get_or_compile(
            dev,
            key,
            {"rtc_kernels/lora.cuh"},
            "lora_fused_mma_rtc",
            {
                {"KERNEL_KIND", "2"},
                {"K_M_TILES",   std::to_string(m_tiles)},
                {"K_Y_FP32",    y_fp32 ? "1" : "0"},
            },
            {},
            128, 1, 1,
            0
        );

        const int max_bpsm = k->max_active_blocks_per_sm();
        const int G_cap = std::max(1, info.sm_count * std::min(max_bpsm, 2));

        const int max_sk_k = std::max(1, (K + 127) / 128);
        const int sk_cap = 16;
        const int desired_a = std::min(info.sm_count, M_blocks * R_blocks * std::min(max_sk_k, sk_cap));
        const int G = std::max(1, std::min(G_cap, std::max(T_B, desired_a)));

        const size_t tile_elems = (size_t) M_blocks * R_blocks * BM * 16;
        const int max_sk_buf = std::max(1, (int) (t_part.numel() / std::max<size_t>(1, tile_elems)));
        int S_K = std::max(1, std::min({max_sk_k, sk_cap, max_sk_buf, G / std::max(1, M_blocks * R_blocks)}));
        const int k_chunks = (K + 63) >> 6;
        const int chunks_per_sk = (k_chunks + S_K - 1) / S_K;
        int k_slice = chunks_per_sk << 6;
        S_K = (K + k_slice - 1) / k_slice;

        int a_stride = (int) a.size(1);
        int b_stride = (int) b.size(1);
        int y_stride = (int) y.stride(-2);

        const void* x_p = x.data_ptr();
        const void* a_p = a.data_ptr();
        const void* b_p = b.data_ptr();
        void* y_p = y.data_ptr();
        float* t_part_p = (float*) t_part.data_ptr();
        void* t_h_p = t_h.data_ptr();
        int* barrier_p = (int*) barrier.data_ptr();

        void* args[] = {
            &x_p, &a_p, &b_p, &y_p, &t_part_p, &t_h_p, &barrier_p,
            &m, &K, &a_stride, &R, &b_stride, &y_stride, &N, &S_K, &k_slice
        };
        k->launch(G, 1, 1, args, stream);

        if (graph)
        {
            void* kh = k->handle();
            graph->record_param(kh, GP_lora_x, 0);
            graph->record_param(kh, GP_lora_y, 3);
            graph->record_param(kh, GP_end, 0);
        }
        return;
    }
#endif

    // Scalar two-launch fallback (small m <= 8 && R <= 32, SM < 80, or ROCm)
    at::Tensor t_scalar = t_part.narrow(0, 0, (int64_t) m * R).view({m, R});
    lora_a_gr(x, a, t_scalar, graph);
    lora_b_gr(t_scalar, b, y, graph);
}
