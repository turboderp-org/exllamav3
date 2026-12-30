// Pure-C++ host launcher for dense fp16-accumulator tensor-core GEMM (CUDA sm_80+ only).
// Device kernels are runtime-compiled via NVRTC from rtc_kernels/hgemm_f16acc.cuh.

#include "hgemm.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Functions.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>

#include "util.h"
#include "quant/exl3_devctx.cuh"
#include "rtc_kernel.h"

namespace f16acc
{

constexpr int BM = 128, BN = 128, BK = 64;
constexpr int MIN_ROWS = 384;

// Per-device decision: -1 unknown, 0 off, 1 on
static int g_enabled[MAX_DEVICES];
static bool g_init = false;
static std::mutex g_mutex;

static float probe_ms(int device, bool f16, int blocks, int iters, float* sink, cudaStream_t stream)
{
    int f16_i = f16 ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "hgemm_f16acc_rate_f%d", f16_i);
    auto kern = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/hgemm_f16acc.cuh"},
        "hgemm_f16acc_rate_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_F16", std::to_string(f16_i)},
        },
        {},
        256, 1, 1,
        0
    );

    void* sink_ptr = sink;
    void* args[] = { &iters, &sink_ptr };
    kern->launch(blocks, 1, 1, args, stream);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    for (int r = 0; r < 3; ++r)
        kern->launch(blocks, 1, 1, args, stream);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms;
}

bool enabled(int device)
{
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_init)
    {
        for (int i = 0; i < MAX_DEVICES; ++i) g_enabled[i] = -1;
        g_init = true;
    }
    if (device < 0 || device >= MAX_DEVICES) return false;
    if (g_enabled[device] >= 0) return g_enabled[device] == 1;

    int on = 0;
    const char* env = std::getenv("EXL3_HGEMM_F16ACC");
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (major < 8)
        on = 0;
    else if (env && std::strcmp(env, "0") == 0)
        on = 0;
    else if (env && std::strcmp(env, "1") == 0)
        on = 1;
    else
    {
        const at::cuda::CUDAGuard guard(device);
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
        int sms = 1;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        float* sink = nullptr;
        cudaMalloc(&sink, 256 * sizeof(float));
        float t32 = probe_ms(device, false, sms * 4, 512, sink, stream);
        float t16 = probe_ms(device, true, sms * 4, 512, sink, stream);
        cudaFree(sink);
        cudaGetLastError();
        on = (t32 > 0.0f && t16 > 0.0f && t32 / t16 >= 1.5f) ? 1 : 0;
    }
    g_enabled[device] = on;
    return on == 1;
}

static bool covered_shapes(const at::Tensor& a, const at::Tensor& b, const at::Tensor& c)
{
    if (!a.is_cuda() || a.device() != b.device() || a.device() != c.device()) return false;
    if (a.dtype() != at::kHalf || b.dtype() != at::kHalf) return false;
    if (c.dtype() != at::kHalf && c.dtype() != at::kFloat) return false;
    if (a.dim() != b.dim() || a.dim() != c.dim() || (a.dim() != 2 && a.dim() != 3)) return false;
    if (a.dim() == 3 && (a.size(0) != b.size(0) || a.size(0) != c.size(0))) return false;
    int64_t M = a.size(-2), K = a.size(-1), N = b.size(-1);
    if (b.size(-2) != K || c.size(-2) != M || c.size(-1) != N) return false;
    return K % BK == 0 && N % BN == 0;
}

static bool covered(const at::Tensor& a, const at::Tensor& b, const at::Tensor& c)
{
    if (!covered_shapes(a, b, c)) return false;
    int64_t M = a.size(-2), K = a.size(-1), N = b.size(-1);
    if (K < 1 || N < 1 || M < 1) return false;
    if (M > std::numeric_limits<int>::max() || N > std::numeric_limits<int>::max() ||
        K > std::numeric_limits<int>::max()) return false;
    if ((M + BM - 1) / BM > 65535) return false;
    if (a.stride(-1) != 1 || b.stride(-1) != 1 || c.stride(-1) != 1) return false;
    if (a.stride(-2) != K || b.stride(-2) != N) return false;
    if (c.stride(-2) < N || c.stride(-2) > std::numeric_limits<int>::max() ||
        c.stride(-2) % 2 != 0) return false;
    const uintptr_t output_alignment = c.dtype() == at::kFloat ? 8 : 4;
    if (((uintptr_t) a.data_ptr() & 15) || ((uintptr_t) b.data_ptr() & 15) ||
        ((uintptr_t) c.data_ptr() & (output_alignment - 1))) return false;
    if (a.dim() == 3)
    {
        if (a.size(0) < 1 || a.size(0) > 65535 || a.size(0) != b.size(0) || a.size(0) != c.size(0)) return false;
        if (a.stride(0) % 8 || b.stride(0) % 8 || c.stride(0) % 2) return false;
        if (a.size(0) > 1 && c.stride(0) < (M - 1) * c.stride(-2) + N) return false;
    }
    return at::cuda::getDeviceProperties(a.device().index())->major >= 8;
}

static bool tuned_device(int device)
{
    return at::cuda::getDeviceProperties(device)->major == 12;
}

static bool narrow_tile(const at::Tensor& a, const at::Tensor& b, bool ragged = false)
{
    const int64_t M = a.size(-2), K = a.size(-1), N = b.size(-1);
    const int64_t batch = ragged ? b.size(0) : a.dim() == 3 ? a.size(0) : 1;
    if (N <= 1024 || M < 128) return true;
    if (batch > 1 || N > 4096) return false;
    return M < 512 || K > N || (M >= 1024 && M < 4096);
}

static bool worthwhile(const at::Tensor& a, const at::Tensor& b)
{
    int device = a.device().index();
    if (device < 0 || device >= MAX_DEVICES) return false;
    const auto* props = at::cuda::getDeviceProperties(device);
    int64_t M = a.size(-2), N = b.size(-1), K = a.size(-1);
    int64_t batch = a.dim() == 3 ? a.size(0) : 1;
    if (tuned_device(device) && M >= 64 && M * batch >= MIN_ROWS && N >= 1024 && K >= 512)
    {
        const int tile_n = narrow_tile(a, b) ? 64 : 128;
        int64_t blocks = ((M + BM - 1) / BM) * (N / tile_n) * batch;
        return blocks * 2 >= props->multiProcessorCount;
    }
    if (M < MIN_ROWS) return false;
    int64_t blocks = ((M + BM - 1) / BM) * (N / BN) * batch;
    return blocks >= props->multiProcessorCount;
}

static void launch_config
(
    bool out_f32, int tile_n, bool tuned,
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& c,
    cudaStream_t stream,
    const at::Tensor* tiles = nullptr
)
{
    int device = a.device().index();
    TORCH_CHECK(device >= 0 && device < MAX_DEVICES, "hgemm_f16acc: device index");

    const int pad = tuned ? 0 : 8;
    const int threads = 2 * (tile_n / 32) * 32;
    const int a_stage = BM * (BK + pad);
    const int b_stage = BK * (tile_n + pad);
    const size_t smem_bytes = (size_t) 2 * (size_t) (a_stage + b_stage) * 2ull;

    int out_f32_i = out_f32 ? 1 : 0;
    int tuned_i = tuned ? 1 : 0;
    char key[64];
    snprintf(key, sizeof(key), "hgemm_f16acc_f%d_n%d_t%d", out_f32_i, tile_n, tuned_i);
    auto kern = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/hgemm_f16acc.cuh"},
        "hgemm_f16acc_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_OUT_F32", std::to_string(out_f32_i)},
            {"K_TILE_N", std::to_string(tile_n)},
            {"K_TUNED", std::to_string(tuned_i)},
        },
        {},
        threads, 1, 1,
        (int) smem_bytes
    );

    bool batched = a.dim() == 3;
    int batch = batched ? (int) a.size(0) : 1;
    int M = (int) a.size(-2), K = (int) a.size(-1), N = (int) b.size(-1);
    int ldc = (int) c.stride(-2);
    const void* a_ptr = a.data_ptr();
    const void* b_ptr = b.data_ptr();
    void* c_ptr = c.data_ptr();

    if (tiles)
    {
        int64_t sA = 0, sB = b.stride(0), sC = 0;
        const void* tiles_ptr = tiles->data_ptr();
        void* args[] = { &a_ptr, &b_ptr, &c_ptr, &M, &N, &K, &ldc, &sA, &sB, &sC, &tiles_ptr };
        kern->launch(N / tile_n, (int) tiles->size(0), 1, args, stream);
        return;
    }

    int64_t sA = batched ? a.stride(0) : 0;
    int64_t sB = batched ? b.stride(0) : 0;
    int64_t sC = batched ? c.stride(0) : 0;
    const void* tiles_ptr = nullptr;
    void* args[] = { &a_ptr, &b_ptr, &c_ptr, &M, &N, &K, &ldc, &sA, &sB, &sC, &tiles_ptr };
    kern->launch(N / tile_n, (M + BM - 1) / BM, batch, args, stream);
}

static void launch(bool out_f32, const at::Tensor& a, const at::Tensor& b, const at::Tensor& c,
                   cudaStream_t stream, const at::Tensor* tiles = nullptr)
{
    const auto* props = at::cuda::getDeviceProperties(a.device().index());
    if (props->major == 8 && props->minor == 9)
        launch_config(out_f32, 64, true, a, b, c, stream, tiles);
    else if (!tuned_device(a.device().index()))
        launch_config(out_f32, 128, false, a, b, c, stream, tiles);
    else if (narrow_tile(a, b, tiles != nullptr))
        launch_config(out_f32, 64, true, a, b, c, stream, tiles);
    else
        launch_config(out_f32, 128, true, a, b, c, stream, tiles);
}

static bool covered_ragged(const at::Tensor& a, const at::Tensor& b, const at::Tensor& c)
{
    if (!a.is_cuda() || a.device() != b.device() || a.device() != c.device()) return false;
    if (a.dtype() != at::kHalf || b.dtype() != at::kHalf) return false;
    if (c.dtype() != at::kHalf && c.dtype() != at::kFloat) return false;
    if (a.dim() != 2 || b.dim() != 3 || c.dim() != 2) return false;
    int64_t R = a.size(0), K = a.size(1), N = b.size(2);
    if (b.size(1) != K || c.size(0) != R || c.size(1) != N || K < 1 || N < 1) return false;
    if (K % BK || N % BN) return false;
    if (R > std::numeric_limits<int>::max() || N > std::numeric_limits<int>::max() ||
        K > std::numeric_limits<int>::max()) return false;
    if (!a.is_contiguous() || !b.is_contiguous() || !c.is_contiguous()) return false;
    const uintptr_t output_alignment = c.dtype() == at::kFloat ? 8 : 4;
    if (((uintptr_t) a.data_ptr() & 15) || ((uintptr_t) b.data_ptr() & 15) ||
        ((uintptr_t) c.data_ptr() & (output_alignment - 1))) return false;
    return at::cuda::getDeviceProperties(a.device().index())->major >= 8;
}

}  // namespace f16acc

bool hgemm_f16acc_try(const at::Tensor& a, const at::Tensor& b, at::Tensor& c)
{
    if (!f16acc::covered(a, b, c) || !f16acc::worthwhile(a, b)) return false;
    if (!f16acc::enabled(a.device().index())) return false;
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    f16acc::launch(c.dtype() == at::kFloat, a, b, c, stream);
    return true;
}

void hgemm_f16acc(at::Tensor a, at::Tensor b, at::Tensor c)
{
    if (a.numel() == 0 || b.numel() == 0 || c.numel() == 0)
    {
        TORCH_CHECK(f16acc::covered_shapes(a, b, c), "hgemm_f16acc: unsupported device, dtype or shape (K % 64, N % 128)");
        if (c.numel()) c.zero_();
        return;
    }
    TORCH_CHECK(f16acc::covered(a, b, c), "hgemm_f16acc: unsupported device, shape, strides or alignment (Ampere+, K % 64, N % 128; 16-byte input and vector-aligned output)");
    const at::cuda::OptionalCUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    f16acc::launch(c.dtype() == at::kFloat, a, b, c, stream);
}

void hgemm_ragged(at::Tensor a, at::Tensor b, at::Tensor c, const std::vector<int64_t>& counts)
{
    TORCH_CHECK(a.dim() == 2 && b.dim() == 3 && c.dim() == 2 && (int64_t) counts.size() == b.size(0),
                "hgemm_ragged: a (rows, k), b (entries, k, n), c (rows, n), one row count per entry");
    int64_t total = 0;
    for (int64_t n : counts)
    {
        TORCH_CHECK(n >= 0, "hgemm_ragged: negative row count");
        total += n;
    }
    TORCH_CHECK(total == a.size(0) && total == c.size(0), "hgemm_ragged: the row counts must add up to the rows of a and c");
    if (!total || !c.size(1)) return;

    int64_t num_tiles = 0;
    for (int64_t n : counts) num_tiles += (n + f16acc::BM - 1) / f16acc::BM;
    if (f16acc::covered_ragged(a, b, c) && num_tiles <= 65535 && f16acc::enabled(a.device().index()))
    {
        std::vector<int> table;
        table.reserve((size_t) num_tiles * 4);
        int64_t row = 0;
        for (size_t e = 0; e < counts.size(); ++e)
        {
            for (int64_t r = 0; r < counts[e]; r += f16acc::BM)
            {
                table.push_back((int) (row + r));
                table.push_back((int) std::min<int64_t>(f16acc::BM, counts[e] - r));
                table.push_back((int) e);
                table.push_back(0);
            }
            row += counts[e];
        }
        const at::cuda::OptionalCUDAGuard device_guard(a.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        at::Tensor tiles_host = at::empty({num_tiles, 4}, at::TensorOptions().dtype(at::kInt));
        std::memcpy(tiles_host.data_ptr(), table.data(), table.size() * sizeof(int));
        at::Tensor tiles = tiles_host.to(a.device(), at::kInt, true);
        f16acc::launch(c.dtype() == at::kFloat, a, b, c, stream, &tiles);
        return;
    }

    int64_t row = 0;
    for (size_t e = 0; e < counts.size(); ++e)
    {
        if (counts[e])
            hgemm(a.narrow(0, row, counts[e]), b.select(0, e), c.narrow(0, row, counts[e]));
        row += counts[e];
    }
}

int hgemm_f16acc_status(int device)
{
    return f16acc::enabled(device) ? 1 : 0;
}

void hgemm_recon(at::Tensor a, at::Tensor b, at::Tensor c)
{
    if (hgemm_f16acc_try(a, b, c)) return;
    hgemm(a, b, c);
}
