// Pure-C++ host launcher for EXL3 trellis quantization, decode, and codebook distribution.
// All device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/quantize_tiles.cuh.

#include <Python.h>
#include <cuda_fp16.h>
#include "quantize.cuh"
#include "../gpu_guard.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../util.h"
#include "../cuda_drv.h"
#include "../rtc_kernel.h"
#include "exl3_devctx.cuh"

namespace {

#if defined(USE_ROCM)
constexpr int QT_SHARED_COSTS_MIN_K = 3;
constexpr int QT_OPTIMIZED_COSTS_ONLY = 1;
constexpr int QTF_OPT_THREADS = 1024;
#else
constexpr int QT_SHARED_COSTS_MIN_K = 2;
constexpr int QT_OPTIMIZED_COSTS_ONLY = 0;
constexpr int QTF_OPT_THREADS = 1024;
#endif
constexpr int QTF_HISTORY_WORDS = 2048;

constexpr int qt_optimized_threads(int K, int cb, bool grouped = false)
{
    if (grouped) return K <= 3 ? 1024 : K == 4 ? 512 : 256;
    return K == 5 || K == 6 || (K == 7 && cb != 0) ? 512 : 1024;
}

constexpr int qt_history_stride(int K, int cb, bool grouped)
{
    if (grouped && K <= 4) return (int) sizeof(uint32_t) * qt_optimized_threads(K, cb, true);
    return (65536 >> K) / (K == 1 ? 8 : 1);
}

constexpr int qt_generic_threads(int K, int arch)
{
    return (arch < 1000 && K >= 7) ? (32768 >> K) : 512;
}

constexpr int qt_generic_min_blocks(int K, int nt)
{
    return K == 6 ? 1 : 1024 / nt;
}

int qt_frac_opt_smem(int ka)
{
    if (ka < 1 || ka > 3) return 0;
    const int n = 65536 >> ka;
    return (n + n / 2) * (int) sizeof(half);  // 96 / 48 / 24 KiB for 1.5 / 2.5 / 3.5 bpw
}

#if defined(USE_ROCM)
bool qt_use_gfx1201(const cudaDeviceProp* props)
{
    const char* arch = props->gcnArchName;
    return !std::getenv("EXL3_QT_OPTIMIZED") && props->warpSize == 32 &&
           props->maxThreadsPerBlock >= 1024 && props->sharedMemPerBlock >= 65536 &&
           !std::strncmp(arch, "gfx1201", 7) && (arch[7] == 0 || arch[7] == ':');
}
#else
bool qt_use_grouped_cuda(int device, int L, int shmem)
{
    return !std::getenv("EXL3_QT_OPTIMIZED") && L == 256 && exl3_gpu_cc_major(device) >= 8 &&
           exl3_gpu_max_threads_per_block(device) >= 1024 && exl3_gpu_max_optin_smem(device) >= shmem;
}

bool qt_use_frac_opt(int device, int smem)
{
    const char* env = std::getenv("EXL3_QT_OPTIMIZED");
    if (env && std::atoi(env) == 0) return false;
    return exl3_gpu_cc_major(device) >= 8 && exl3_gpu_max_threads_per_block(device) >= QTF_OPT_THREADS &&
           exl3_gpu_max_optin_smem(device) >= smem;
}
#endif

std::shared_ptr<RTCKernel> get_qt_generic_rtc(int device, int K, int cb, int LT, int nt, int min_blks)
{
    char key[96];
    snprintf(key, sizeof(key), "qt_gen_k%d_cb%d_lt%d_nt%d_mb%d", K, cb, LT, nt, min_blks);
    return rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/quantize_tiles.cuh"},
        "quantize_tiles_generic_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_BITS",      std::to_string(K)},
            {"K_CB",        std::to_string(cb)},
            {"K_LT",        std::to_string(LT)},
            {"K_NT",        std::to_string(nt)},
            {"K_MIN_BLKS",  std::to_string(min_blks)},
        },
        {},
        nt, 1, 1,
        0
    );
}

std::shared_ptr<RTCKernel> get_qt_opt_rtc(int device, int K, int cb, int LT, bool grouped, int nt)
{
    char key[96];
    snprintf(key, sizeof(key), "qt_opt_k%d_cb%d_lt%d_g%d_nt%d", K, cb, LT, grouped ? 1 : 0, nt);
    return rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/quantize_tiles.cuh"},
        "quantize_tiles_opt_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_BITS",      std::to_string(K)},
            {"K_CB",        std::to_string(cb)},
            {"K_LT",        std::to_string(LT)},
            {"K_GROUPED",   grouped ? "1" : "0"},
            {"K_NT",        std::to_string(nt)},
        },
        {},
        nt, 1, 1,
        0
    );
}

std::shared_ptr<RTCKernel> get_qt_frac_generic_rtc(int device, int ka, uint32_t mask)
{
    char key[96], mask_str[32];
    snprintf(key, sizeof(key), "qt_frac_gen_a%d_m%04x", ka, mask);
    snprintf(mask_str, sizeof(mask_str), "0x%xu", mask);
    return rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/quantize_tiles.cuh"},
        "quantize_tiles_frac_generic_rtc",
        {
            {"KERNEL_KIND", "2"},
            {"K_KA",        std::to_string(ka)},
            {"K_MASK",      mask_str},
        },
        {},
        512, 1, 1,
        0
    );
}

std::shared_ptr<RTCKernel> get_qt_frac_opt_rtc(int device, int ka)
{
    char key[64];
    snprintf(key, sizeof(key), "qt_frac_opt_a%d", ka);
    return rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/quantize_tiles.cuh"},
        "quantize_tiles_frac_opt_rtc",
        {
            {"KERNEL_KIND", "3"},
            {"K_KA",        std::to_string(ka)},
        },
        {},
        QTF_OPT_THREADS, 1, 1,
        0
    );
}

const half2* quantize_codebook(int device, int cb, const at::Tensor& input)
{
    struct Entry
    {
        at::Tensor table;
        cudaEvent_t ready = nullptr;
        ~Entry() { if (ready) exl3_gpu_event_destroy(ready); }
    };
    thread_local std::map<std::pair<int, int>, Entry> tables;
    auto& entry = tables[{device, cb}];
    auto stream = at::cuda::getCurrentCUDAStream();
    if (!entry.table.defined())
    {
        entry.table = at::empty({65536}, input.options().dtype(at::kHalf));
        void* ptr = entry.table.data_ptr();
        char key[48];
        snprintf(key, sizeof(key), "qt_codebook_cb%d", cb);
        auto k = rtc_get_or_compile(
            device,
            key,
            {"rtc_kernels/quantize_tiles.cuh"},
            "quantize_codebook_rtc",
            {{"KERNEL_KIND", "4"}, {"K_CB", std::to_string(cb)}},
            {},
            256, 1, 1,
            0
        );
        void* args[] = { &ptr };
        k->launch(256, 1, 1, args, stream.stream(), 0);
        exl3_gpu_event_create(&entry.ready, true);
        exl3_gpu_event_record(entry.ready, stream.stream());
    }
    else exl3_gpu_stream_wait_event(stream.stream(), entry.ready);
    c10::cuda::CUDACachingAllocator::recordStream(entry.table.storage().data_ptr(), stream);
    return reinterpret_cast<const half2*>(entry.table.data_ptr());
}

bool qt_row_length_ok(int L)
{
    return L >= 16 && L <= 4096 && L % 2 == 0;
}

struct QtLaunch
{
    bool optimized;
    std::shared_ptr<RTCKernel> kernel;
    int num_threads;
    int shmem;
    int blocks_per_sm;
    int history_stride;
};

}  // namespace

bool quantize_tiles_use_optimized(int major, int minor, int K, int cb)
{
    if (const char* env = std::getenv("EXL3_QT_OPTIMIZED"))
        return env[0] == '1';
#if defined(USE_ROCM)
    return K == 1 || K == 2 || K == 3 || K == 4 || K == 5 || (K == 7 && cb != 2) || K == 8;
#endif
    if (major == 12) return true;
    if (major == 8 && minor == 9)
        return K == 1 || K == 2 || K == 4 || K == 5 || (K == 7 && cb == 0) || K == 8;
    if (major == 8 && minor == 6)
        return K == 1 || K == 2 || K == 4 || K == 5 || (K == 7 && cb != 2) || K == 8;
    return false;
}

static QtLaunch qt_launch(int device, int K, int cb, int L, int tiles = 0)
{
    const char* opt_env_s = std::getenv("EXL3_QT_OPTIMIZED");
    const int opt_env = opt_env_s ? (opt_env_s[0] == '1' ? 1 : 0) : -1;
#if defined(USE_ROCM)
    const auto* props = at::cuda::getDeviceProperties(device);
    const bool small_k8 = (K == 8 && tiles > 0 && tiles <= props->multiProcessorCount);
#else
    (void) tiles;
    const bool small_k8 = false;
#endif

    static std::mutex cache_mu;
    static std::map<std::tuple<int, int, int, int, bool, int>, QtLaunch> cache;
    const auto key = std::make_tuple(device, K, cb, L, small_k8, opt_env);
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        auto it = cache.find(key);
        if (it != cache.end())
            return it->second;
    }

    const int edges = 65536 >> K;
    bool grouped = false;
#if defined(USE_ROCM)
    const int major = props->major;
    const int minor = props->minor;
    grouped = L == 256 && !small_k8 && qt_use_gfx1201(props);
#else
    const int major = exl3_gpu_cc_major(device);
    const int minor = exl3_gpu_cc_minor(device);
    const int opt_shmem = (K == 1 ? 1 : 2) * edges * (int) sizeof(half) + L * (int) sizeof(half) + 64 + 128;
    grouped = qt_use_grouped_cuda(device, L, opt_shmem);
#endif
    const bool optimized = grouped || quantize_tiles_use_optimized(major, minor, K, cb);
    const int cost_arrays = optimized ? (K == 1 ? 1 : 2) : (K >= QT_SHARED_COSTS_MIN_K ? 2 : 0);
    const int shmem = cost_arrays * edges * (int) sizeof(half)
        + (optimized && QT_OPTIMIZED_COSTS_ONLY ? 0 : L * (int) sizeof(half) + 64 + 128);
#if defined(USE_ROCM)
    TORCH_CHECK(shmem <= (int) props->sharedMemPerBlock,
                "quantize_tiles: K = ", K, " needs ", shmem, " bytes of shared memory, the device has ",
                (int) props->sharedMemPerBlock);
#endif
    const int LT = (L == 256) ? 256 : 0;
    int nt = 0;
    std::shared_ptr<RTCKernel> k;
    if (optimized)
    {
        nt = qt_optimized_threads(K, cb, grouped);
        k = get_qt_opt_rtc(device, K, cb, LT, grouped, nt);
    }
    else
    {
#if defined(USE_ROCM)
        const int arch = 0;
#else
        const int arch = major * 100 + minor * 10;
#endif
        nt = qt_generic_threads(K, arch);
        const int min_blks = qt_generic_min_blocks(K, nt);
        k = get_qt_generic_rtc(device, K, cb, LT, nt, min_blks);
    }
    if (shmem > 0) k->set_max_dynamic_smem((size_t) shmem);
    const int blocks_per_sm = k->max_active_blocks_per_sm(shmem);
    QtLaunch res = {optimized, std::move(k), nt, shmem, blocks_per_sm, qt_history_stride(K, cb, grouped)};
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        cache.emplace(key, res);
    }
    return res;
}

std::tuple<bool, int64_t> quantize_tiles_scratch(int device, int K, bool mcg, bool mul1, int L)
{
    const Exl3DeviceGuard device_guard(device);
    TORCH_CHECK(K >= 1 && K <= 8, "quantize_tiles_scratch: K must be 1..8");
    TORCH_CHECK(L == 256 || (qt_row_length_ok(L) && mul1),
                "quantize_tiles_scratch: tile length must be 256, or an even row length with the mul1 codebook");
    auto launch = qt_launch(device, K, mul1 ? 2 : mcg ? 1 : 0, L);
    const int64_t wave = (int64_t) launch.blocks_per_sm * DevCtx::instance().get_num_sms(device);
    const int stride = qt_history_stride(K, 0, false);
    return {launch.optimized, (wave * launch.history_stride + stride - 1) / stride};
}

void quantize_tiles
(
    at::Tensor input_tiles,
    at::Tensor output_tiles,
    at::Tensor output_indices,
    at::Tensor temp_costs,
    at::Tensor temp_edges,
    int K,
    bool mcg,
    bool mul1
)
{
    const Exl3DeviceGuard device_guard(input_tiles.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(input_tiles, 2);
    const int L = (int) input_tiles.size(1);
    TORCH_CHECK(L == 256 || qt_row_length_ok(L), "quantize_tiles tile length must be 256 or an even row length");
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_indices);
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_tiles);
    TORCH_CHECK_DTYPE(input_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_indices, kShort);
    TORCH_CHECK(K >= 1 && K <= 8, "quantize_tiles K must be in range 1..8");

    const int edges = 65536 >> K;
    const int num_tiles = (int) input_tiles.size(0);

    for (const auto& tensor : {input_tiles, output_tiles, output_indices, temp_costs, temp_edges})
    {
        TORCH_CHECK(tensor.device() == input_tiles.device(), "quantize_tiles tensors must share a device");
        TORCH_CHECK(tensor.is_contiguous(), "quantize_tiles tensors must be contiguous");
    }
    TORCH_CHECK_DTYPE(temp_costs, kHalf);
    int cb = 0;
    if (mcg) cb = 1;
    if (mul1) cb = 2;
    TORCH_CHECK(L == 256 || cb == 2, "quantize_tiles row lengths require the mul1 codebook");

    if (!num_tiles) return;

    TORCH_CHECK(temp_costs.numel() > 0, "quantize_tiles requires nonempty cost scratch");
    const int device = input_tiles.get_device();
    const auto launch = qt_launch(device, K, cb, L, num_tiles);
    const bool optimized = launch.optimized;
    const int shmem = launch.shmem;
    const int blocks_per_sm = launch.blocks_per_sm;
    int64_t scratch_tiles;
    if (optimized)
    {
        TORCH_CHECK(temp_edges.scalar_type() == at::kByte || temp_edges.scalar_type() == at::kShort,
                    "quantize_tiles optimized history must be byte or short storage");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(temp_edges.data_ptr()) % (K == 1 ? 4 : 2) == 0,
                    "quantize_tiles history has insufficient alignment");
        const int history_bytes = L * launch.history_stride;
        scratch_tiles = temp_edges.numel() * temp_edges.element_size() / history_bytes;
    }
    else
    {
        TORCH_CHECK_DIM(temp_costs, 3);
        TORCH_CHECK_SIZE(temp_costs, 1, 2);
        TORCH_CHECK_SIZE(temp_costs, 2, edges);
        TORCH_CHECK_DTYPE(temp_edges, kShort);
        TORCH_CHECK_DIM(temp_edges, 3);
        TORCH_CHECK_SIZE(temp_edges, 1, L);
        TORCH_CHECK_SIZE(temp_edges, 2, edges);
        scratch_tiles = MIN(temp_costs.size(0), temp_edges.size(0));
    }
    const int max_batch_size = (int) MIN(scratch_tiles, (int64_t) blocks_per_sm * DevCtx::instance().get_num_sms(device));
    TORCH_CHECK(max_batch_size > 0, "quantize_tiles scratch must hold at least one tile");
    const half2* lut = optimized && K == 6 ? quantize_codebook(device, cb, input_tiles) : nullptr;

    void* cost_ptr = temp_costs.data_ptr();
    void* edge_ptr = temp_edges.data_ptr();
    const void* lut_ptr = (const void*) lut;
    int tile_len = L;
#if defined(USE_ROCM)
    if (L != 256)
    {
        for (int i = 0; i < num_tiles; i += max_batch_size)
        {
            const int batch = MIN(max_batch_size, num_tiles - i);
            const float* in_ptr = (const float*) input_tiles.data_ptr() + (int64_t) i * L;
            float* out_ptr = (float*) output_tiles.data_ptr() + (int64_t) i * L;
            uint16_t* idx_ptr = (uint16_t*) output_indices.data_ptr() + (int64_t) i * L;
            int n_tiles = batch;
            void* args[] = { &in_ptr, &out_ptr, &idx_ptr, &cost_ptr, &edge_ptr, &lut_ptr, &tile_len, &n_tiles };
            launch.kernel->launch(batch, 1, 1, args, stream, shmem);
        }
        return;
    }
#endif
    int n_tiles = num_tiles;
    const float* in_ptr = (const float*) input_tiles.data_ptr();
    float* out_ptr = (float*) output_tiles.data_ptr();
    uint16_t* idx_ptr = (uint16_t*) output_indices.data_ptr();
    const int grid = MIN(max_batch_size, num_tiles);
    void* args[] = { &in_ptr, &out_ptr, &idx_ptr, &cost_ptr, &edge_ptr, &lut_ptr, &tile_len, &n_tiles };
    launch.kernel->launch(grid, 1, 1, args, stream, shmem);
}

struct QtFracLaunch
{
    std::shared_ptr<RTCKernel> kernel;
    int shmem;
    int blocks_per_sm;
};

static QtFracLaunch qt_frac_launch(int device, int KA, uint32_t mask, bool aligned4)
{
    const char* opt_env_s = std::getenv("EXL3_QT_OPTIMIZED");
    const int opt_env = opt_env_s ? (std::atoi(opt_env_s) == 0 ? 0 : 1) : -1;

    static std::mutex cache_mu;
    static std::map<std::tuple<int, int, uint32_t, bool, int>, QtFracLaunch> cache;
    const auto key = std::make_tuple(device, KA, mask, aligned4, opt_env);
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        auto it = cache.find(key);
        if (it != cache.end())
            return it->second;
    }

    int shmem = 256 * (int) sizeof(half) + 32 * (int) sizeof(int) + 128;
    std::shared_ptr<RTCKernel> kernel;
#if defined(USE_ROCM)
    if (mask == 0xaaaa && aligned4 && qt_use_gfx1201(at::cuda::getDeviceProperties(device)))
    {
        kernel = get_qt_frac_opt_rtc(device, KA);
        shmem = 0;
    }
#else
    if (mask == 0xaaaa && aligned4)
    {
        const int opt_smem = qt_frac_opt_smem(KA);
        if (opt_smem > 0 && qt_use_frac_opt(device, opt_smem))
        {
            kernel = get_qt_frac_opt_rtc(device, KA);
            shmem = opt_smem;
        }
    }
#endif
    if (!kernel)
        kernel = get_qt_frac_generic_rtc(device, KA, mask);

    if (shmem > 0) kernel->set_max_dynamic_smem((size_t) shmem);
    const int blocks_per_sm = MAX(1, kernel->max_active_blocks_per_sm(shmem));
    QtFracLaunch res = {std::move(kernel), shmem, blocks_per_sm};
    {
        std::lock_guard<std::mutex> lock(cache_mu);
        cache.emplace(key, res);
    }
    return res;
}

int64_t quantize_tiles_frac_scratch(int device, int KA)
{
    const Exl3DeviceGuard device_guard(device);
    TORCH_CHECK(KA >= 1 && KA <= 3, "quantize_tiles_frac_scratch: KA must be 1..3");
    const auto launch = qt_frac_launch(device, KA, 0xAAAAu, true);
    const int64_t wave = (int64_t) launch.blocks_per_sm * DevCtx::instance().get_num_sms(device);
    return MAX((int64_t) 128, wave);
}

void quantize_tiles_frac
(
    at::Tensor input_tiles,
    at::Tensor output_tiles,
    at::Tensor output_indices,
    at::Tensor temp_costs,
    at::Tensor temp_edges,
    int KA,
    int64_t MASK
)
{
    const Exl3DeviceGuard device_guard(input_tiles.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DIM(input_tiles, 2);
    const int L = (int) input_tiles.size(1);
    TORCH_CHECK(L == 256, "quantize_tiles_frac: tile length must be 256");
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_indices);
    TORCH_CHECK_SHAPES_FULL(input_tiles, output_tiles);
    TORCH_CHECK_DTYPE(input_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_tiles, kFloat);
    TORCH_CHECK_DTYPE(output_indices, kShort);
    TORCH_CHECK_DTYPE(temp_costs, kHalf);
    TORCH_CHECK_DTYPE(temp_edges, kShort);
    TORCH_CHECK(KA >= 1 && KA <= 3, "quantize_tiles_frac: no instance for KA = ", KA);
    TORCH_CHECK(MASK == 0xAAAA, "quantize_tiles_frac: no instance for MASK = ", MASK);
    const int edges_max = 65536 >> KA;
    TORCH_CHECK_DIM(temp_costs, 3);
    TORCH_CHECK_SIZE(temp_costs, 1, 2);
    TORCH_CHECK_SIZE(temp_costs, 2, edges_max);
    TORCH_CHECK_DIM(temp_edges, 3);
    TORCH_CHECK_SIZE(temp_edges, 1, L);
    TORCH_CHECK(temp_edges.size(2) == QTF_HISTORY_WORDS || temp_edges.size(2) == edges_max,
                "quantize_tiles_frac: incorrect history width");
    for (const auto& tensor : {input_tiles, output_tiles, output_indices, temp_costs, temp_edges})
        TORCH_CHECK(tensor.is_contiguous() && tensor.device() == input_tiles.device(), "quantize_tiles_frac: layout");
    const int num_tiles = (int) input_tiles.size(0);
    if (!num_tiles) return;

    const int device = input_tiles.get_device();
    const bool aligned4 = (reinterpret_cast<uintptr_t>(temp_edges.data_ptr()) % alignof(uint32_t) == 0);
    const auto launch = qt_frac_launch(device, KA, (uint32_t) MASK, aligned4);
    const int max_batch_size = (int) MIN(temp_costs.size(0), temp_edges.size(0));
    TORCH_CHECK(max_batch_size > 0, "quantize_tiles_frac scratch must hold at least one tile");

    void* cost_ptr = temp_costs.data_ptr();
    void* edge_ptr = temp_edges.data_ptr();
    const void* lut_ptr = nullptr;
    int tile_len = L;
    int n_tiles = num_tiles;
    const float* in_ptr = (const float*) input_tiles.data_ptr();
    float* out_ptr = (float*) output_tiles.data_ptr();
    uint16_t* idx_ptr = (uint16_t*) output_indices.data_ptr();
    const int grid = MIN(max_batch_size, num_tiles);
    void* args[] = { &in_ptr, &out_ptr, &idx_ptr, &cost_ptr, &edge_ptr, &lut_ptr, &tile_len, &n_tiles };
    launch.kernel->launch(grid, 1, 1, args, stream, launch.shmem);
}

void decode
(
    at::Tensor input_indices,
    at::Tensor output_tiles,
    bool mcg,
    bool mul1
)
{
    const Exl3DeviceGuard device_guard(input_indices.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(input_indices, 2);
    TORCH_CHECK_SHAPES_FULL(input_indices, output_tiles);
    TORCH_CHECK_DTYPE(input_indices, kShort);
    TORCH_CHECK(output_tiles.dtype() == at::kFloat || output_tiles.dtype() == at::kHalf,
                "decode: output_tiles must be float or half");

    int rows = (int) input_indices.size(0);
    int cols = (int) input_indices.size(1);
    if (!rows || !cols) return;

    const int cb = mcg ? 1 : (mul1 ? 2 : 0);
    const bool fp32 = (output_tiles.dtype() == at::kFloat);
    char key[48];
    snprintf(key, sizeof(key), "qt_decode_cb%d_f%d", cb, fp32 ? 1 : 0);
    auto k = rtc_get_or_compile(
        input_indices.get_device(),
        key,
        {"rtc_kernels/quantize_tiles.cuh"},
        "decode_rtc",
        {{"KERNEL_KIND", "5"}, {"K_CB", std::to_string(cb)}, {"K_FP32", fp32 ? "1" : "0"}},
        {},
        64, 1, 1,
        0
    );

    const void* in_ptr = input_indices.data_ptr();
    void* out_ptr = output_tiles.data_ptr();
    void* args[] = { &in_ptr, &out_ptr, &cols };
    k->launch(CEIL_DIVIDE(cols, 64), rows, 1, args, stream, 0);
}

void test_distribution
(
    at::Tensor& input,
    at::Tensor& dist_output,
    const c10::optional<at::Tensor>& ref_output,
    float min_value,
    float max_value,
    bool mcg,
    bool mul1
)
{
    const Exl3DeviceGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(input, kFloat);
    TORCH_CHECK_DTYPE(dist_output, kFloat);
    TORCH_CHECK_DTYPE_OPT(ref_output, kFloat);

    uint64_t numel = (uint64_t) input.numel();
    float* ref_output_ptr = (float*) OPTPTR(ref_output);
    uint64_t num_bins = (uint64_t) dist_output.numel();
    TORCH_CHECK(num_bins <= 1024, "Too many bins");
    if (ref_output_ptr)
        TORCH_CHECK(num_bins == (uint64_t) ref_output.value().numel());
    TORCH_CHECK(num_bins > 0, "test_distribution: empty histogram (no bins)");
    TORCH_CHECK(numel > 0, "test_distribution: empty input, the distribution is undefined");

    const int cb = mcg ? 1 : (mul1 ? 2 : 0);
    char key[48];
    snprintf(key, sizeof(key), "qt_test_dist_cb%d", cb);
    auto k = rtc_get_or_compile(
        input.get_device(),
        key,
        {"rtc_kernels/quantize_tiles.cuh"},
        "test_distribution_rtc",
        {{"KERNEL_KIND", "6"}, {"K_CB", std::to_string(cb)}},
        {},
        1024, 1, 1,
        0
    );

    const float* in_ptr = (const float*) input.data_ptr();
    float* dist_ptr = (float*) dist_output.data_ptr();
    void* args[] = { &in_ptr, &dist_ptr, &ref_output_ptr, &numel, &num_bins, &min_value, &max_value };
    k->launch(1, 1, 1, args, stream, 0);
}

void ldlq_run
(
    at::Tensor weights,
    at::Tensor Ls,
    at::Tensor weight_q,
    at::Tensor encoded,
    at::Tensor temp_costs,
    at::Tensor temp_edges,
    int K,
    bool half_k,
    bool mcg,
    bool mul1,
    int buf_size_k
)
{
    const Exl3DeviceGuard device_guard(weights.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(weights.dim() == 3 && Ls.dim() == 3 && weight_q.dim() == 3 && encoded.dim() == 4,
                "ldlq_run: expected weights/weight_q (B,k,n), Ls (B,k,k), encoded (B,k/16,n/16,256)");
    for (const auto& t : {weights, Ls, weight_q, encoded, temp_costs, temp_edges})
        TORCH_CHECK(t.is_contiguous() && t.device() == weights.device(), "ldlq_run: contiguous same-device tensors required");
    TORCH_CHECK_DTYPE(weights, kFloat);
    TORCH_CHECK_DTYPE(Ls, kFloat);
    TORCH_CHECK_DTYPE(weight_q, kFloat);
    TORCH_CHECK_DTYPE(encoded, kShort);

    const int B = (int) weights.size(0);
    const int size_k = (int) weights.size(1);
    const int size_n = (int) weights.size(2);
    TORCH_CHECK(Ls.size(0) == B && Ls.size(1) == size_k && Ls.size(2) == size_k, "ldlq_run: Ls shape mismatch");
    TORCH_CHECK(weight_q.sizes() == weights.sizes(), "ldlq_run: weight_q shape mismatch");
    TORCH_CHECK(size_k % 16 == 0 && size_n % 16 == 0 && buf_size_k >= 16 && buf_size_k % 16 == 0 && size_k % buf_size_k == 0,
                "ldlq_run: invalid tile or buffer dimensions");
    const int tiles_k = size_k / 16;
    const int tiles_n = size_n / 16;
    TORCH_CHECK(encoded.size(0) == B && encoded.size(1) == tiles_k && encoded.size(2) == tiles_n && encoded.size(3) == 256,
                "ldlq_run: encoded shape mismatch");
    if (!B || !size_k || !size_n) return;

    const int device = weights.get_device();
    auto pack_k = rtc_get_or_compile(
        device, "qt_ldlq_pack", {"rtc_kernels/quantize_tiles.cuh"}, "ldlq_pack_tiles_rtc",
        {{"KERNEL_KIND", "7"}}, {}, 256, 1, 1, 0
    );
    auto unpack_k = rtc_get_or_compile(
        device, "qt_ldlq_unpack", {"rtc_kernels/quantize_tiles.cuh"}, "ldlq_unpack_tiles_rtc",
        {{"KERNEL_KIND", "8"}}, {}, 256, 1, 1, 0
    );

    py::gil_scoped_release release;

    auto f32_opts = weights.options();
    at::Tensor prod_cache = at::zeros({B, size_k, size_n}, f32_opts);
    at::Tensor err_buf = at::empty({B, buf_size_k, size_n}, f32_opts);
    at::Tensor comp_buf = at::empty({B, 16, size_n}, f32_opts);
    const int num_tiles = B * tiles_n;
    at::Tensor tiles_in = at::empty({num_tiles, 256}, f32_opts);
    at::Tensor tiles_out = at::empty({num_tiles, 256}, f32_opts);
    at::Tensor tiles_idx = at::empty({num_tiles, 256}, weights.options().dtype(at::kShort));

    const float* w_ptr = (const float*) weights.data_ptr();
    float* wq_ptr = (float*) weight_q.data_ptr();
    uint16_t* enc_ptr = (uint16_t*) encoded.data_ptr();
    float* err_ptr = (float*) err_buf.data_ptr();
    float* tin_ptr = (float*) tiles_in.data_ptr();
    const float* tout_ptr = (const float*) tiles_out.data_ptr();
    const uint16_t* tidx_ptr = (const uint16_t*) tiles_idx.data_ptr();

    int64_t w_bstride = (int64_t) size_k * (int64_t) size_n;
    int64_t err_bstride = (int64_t) buf_size_k * (int64_t) size_n;
    const int64_t comp_buf_bstride = (int64_t) 16 * (int64_t) size_n;
    int sn = size_n, tk = tiles_k, tn = tiles_n;

    at::Tensor prod_2d_full = (B == 1) ? prod_cache.squeeze(0) : at::Tensor();
    at::Tensor L_2d_full = (B == 1) ? Ls.squeeze(0) : at::Tensor();
    at::Tensor err_2d_full = (B == 1) ? err_buf.squeeze(0) : at::Tensor();
    at::Tensor comp_2d = (B == 1) ? comp_buf.squeeze(0) : at::Tensor();

    for (int j = size_k; j > 0; j -= buf_size_k)
    {
        const int i = j - buf_size_k;
        for (int bj = buf_size_k; bj > 0; bj -= 16)
        {
            const int bi = bj - 16;
            const int gi = i + bi;
            const int gj = i + bj;

            const float* comp_ptr;
            int64_t comp_bstride;
            int comp_r0;
            if (bj == buf_size_k)
            {
                // First 16-row block in span: no intra-span error yet, read directly from prod_cache[:, gi:gj]
                comp_ptr = (const float*) prod_cache.data_ptr();
                comp_bstride = w_bstride;
                comp_r0 = gi;
            }
            else
            {
                const int span_rem = buf_size_k - bj;
                if (B == 1)
                {
                    at::Tensor prod_s = prod_2d_full.narrow(0, gi, 16);
                    at::Tensor bb_L = L_2d_full.narrow(0, gj, span_rem).narrow(1, gi, 16);
                    at::Tensor bb_err = err_2d_full.narrow(0, bj, span_rem);
                    at::addmm_out(comp_2d, prod_s, bb_L.transpose(0, 1), bb_err, 1.0, 1.0);
                }
                else
                {
                    at::Tensor prod_s = prod_cache.narrow(1, gi, 16);
                    at::Tensor bb_L = Ls.narrow(1, gj, span_rem).narrow(2, gi, 16);
                    at::Tensor bb_err = err_buf.narrow(1, bj, span_rem);
                    at::baddbmm_out(comp_buf, prod_s, bb_L.transpose(1, 2), bb_err, 1.0, 1.0);
                }
                comp_ptr = (const float*) comp_buf.data_ptr();
                comp_bstride = comp_buf_bstride;
                comp_r0 = 0;
            }

            int gi_arg = gi, bi_arg = bi;
            void* pack_args[] = {
                &w_ptr, &comp_ptr, &tin_ptr,
                &sn, &tn, &w_bstride, &comp_bstride, &gi_arg, &comp_r0
            };
            pack_k->launch(num_tiles, 1, 1, pack_args, stream, 0);

            if (half_k)
                quantize_tiles_frac(tiles_in, tiles_out, tiles_idx, temp_costs, temp_edges, K, 0xAAAA);
            else
                quantize_tiles(tiles_in, tiles_out, tiles_idx, temp_costs, temp_edges, K, mcg, mul1);

            void* unpack_args[] = {
                &w_ptr, &tout_ptr, &tidx_ptr, &wq_ptr, &enc_ptr, &err_ptr,
                &sn, &tk, &tn, &w_bstride, &err_bstride, &gi_arg, &bi_arg
            };
            unpack_k->launch(num_tiles, 1, 1, unpack_args, stream, 0);
        }

        // Update prod_cache only for rows [0:i] (rows >= i are already quantized and never read again)
        if (i > 0)
        {
            if (B == 1)
            {
                at::Tensor prod_top = prod_2d_full.narrow(0, 0, i);
                at::Tensor L_top = L_2d_full.narrow(0, i, buf_size_k).narrow(1, 0, i);
                prod_top.addmm_(L_top.transpose(0, 1), err_2d_full, 1.0, 1.0);
            }
            else
            {
                at::Tensor prod_top = prod_cache.narrow(1, 0, i);
                at::Tensor L_top = Ls.narrow(1, i, buf_size_k).narrow(2, 0, i);
                prod_top.baddbmm_(L_top.transpose(1, 2), err_buf, 1.0, 1.0);
            }
        }
    }
}
