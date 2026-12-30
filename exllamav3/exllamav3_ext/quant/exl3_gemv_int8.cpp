#include <cuda_fp16.h>
#include "exl3_gemv_int8.cuh"
#include "coop_autotune.cuh"
#include "../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../cuda_drv.h"
#include "../rtc_kernel.h"
#include "exl3_devctx.cuh"

#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

// Host mirror of launch-geometry constants in rtc_kernels/exl3_gemv_int8.cuh
namespace
{
constexpr int GEMV_INT8_NUM_THREADS     = 256;
constexpr int GEMV_INT8_STAGE_D         = 4;
constexpr int GEMV_INT8_STAGE_MAX_BYTES = 8 * GEMV_INT8_STAGE_D * 16 * 8 * 4;
constexpr int SQ_KSPLIT_CAP             = 64;
constexpr int SQ_MINROWS                = 16;
constexpr int SQ_ROWS_MAX               = 512;
constexpr int SQ_COUNTERS_CAP           = 4096;
constexpr int COOP_BARRIER_OFFSET       = SQ_COUNTERS_CAP + 4 * SQ_KSPLIT_CAP * 4;
constexpr int SQ_WS_RESERVED            = COOP_BARRIER_OFFSET + 4;

constexpr bool gemv_int8_stage_smem(int bits, bool half_k = false)
{
    return half_k || bits == 5 || bits == 7;
}

constexpr int gemv_int8_stage_bytes(int bits, bool half_k = false)
{
    return gemv_int8_stage_smem(bits, half_k)
        ? 8 * GEMV_INT8_STAGE_D * (half_k ? 8 * (2 * bits + 1) : 16 * bits) * 4
        : 0;
}

constexpr int gemv_int8_sq_rows_max(int M, bool residual)
{
    int cap = (80 * 1024) / (32 + 64 * M * (residual ? 2 : 1));
    cap &= ~7;
    return cap < SQ_ROWS_MAX ? cap : SQ_ROWS_MAX;
}
}  // namespace

// Mode 0: disabled; 1: int8 + error-feedback residual pass (~15-16 bit effective activation
// precision, KL at parity with fp16 or better); 2: plain int8 (cheaper, ~0.9% output RMS deviation);
// 3+: force plain int8 ahead of the autotuner at m == 1 (still gated by exl3_gemv_int8_max_k).
static int _exl3_gemv_int8_mode = 0;
bool _exl3_gemv_int8_mode_chk = false;

int exl3_gemv_int8_mode()
{
    if (_exl3_gemv_int8_mode_chk) return _exl3_gemv_int8_mode;
    const char* e = getenv("EXL3_INT8_GEMV");
#if defined(USE_ROCM)
    // Off by default on ROCm: the RDNA fdot2 GEMVs (rocm/quant) are faster at these shapes
    _exl3_gemv_int8_mode = e ? atoi(e) : 0;
#else
    _exl3_gemv_int8_mode = e ? atoi(e) : 2;
#endif
    _exl3_gemv_int8_mode_chk = true;
    return _exl3_gemv_int8_mode;
}

bool exl3_gemv_int8_enabled()
{
    return exl3_gemv_int8_mode() != 0;
}

bool exl3_gemv_int8_is_forced()
{
    return exl3_gemv_int8_mode() >= 3;
}

int exl3_gemv_int8_max_k(int device)
{
    static const int env_max_k = [] { const char* e = getenv("EXL3_INT8_GEMV_MAX_K"); return e ? atoi(e) : 0; }();
    if (env_max_k) return MIN(env_max_k, 8);
    int cc = DevCtx::instance().get_cc(device);
    return (cc == CC_HOPPER || cc == CC_BLACKWELL) ? 6 : 5;
}

struct GemvInt8Workspace
{
    int* ws = nullptr;
    size_t ws_ints = 0;
};

static GemvInt8Workspace gemv_ws[MAX_DEVICES];
static std::map<std::pair<const RTCKernel*, size_t>, int> gemv_occ_cache[MAX_DEVICES];

static const RTCKernel* get_gemv_int8_coop_kernel(int device, int K, bool half_k, bool c_fp32, bool residual)
{
    if (half_k)
    {
        if (K < 1 || K > 3) return nullptr;
    }
    else
    {
        if (K < 1 || K > 8) return nullptr;
    }

    std::string key = "exl3_gemv_int8_coop:k" + std::to_string(K)
                    + ":h" + std::to_string(half_k ? 1 : 0)
                    + ":f" + std::to_string(c_fp32 ? 1 : 0)
                    + ":r" + std::to_string(residual ? 1 : 0);

    std::vector<std::pair<std::string, std::string>> defines = {
        {"BITS", std::to_string(K)},
        {"C_FP32", c_fp32 ? "1" : "0"},
        {"RESIDUAL", residual ? "1" : "0"},
        {"HALF", half_k ? "1" : "0"},
        {"IS_COOP", "1"},
        {"M_ROWS", "1"},
    };
    std::vector<std::string> options;
#if !defined(USE_ROCM)
    options.push_back("--use_fast_math");
#endif

    auto k = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_gemv_int8.cuh"},
        "exl3_gemv_int8_coop_rtc",
        defines,
        options,
        GEMV_INT8_NUM_THREADS, 1, 1,
        0
    );
    return k.get();
}

static const RTCKernel* get_gemv_int8_sq_kernel(int device, int K, bool half_k, int M, bool c_fp32, bool residual)
{
    if (M < 1 || M > 2) return nullptr;
    if (half_k)
    {
        if (K < 1 || K > 3) return nullptr;
    }
    else
    {
        if (K < 1 || K > 6) return nullptr;
    }

    std::string key = "exl3_gemv_int8_sq:k" + std::to_string(K)
                    + ":h" + std::to_string(half_k ? 1 : 0)
                    + ":m" + std::to_string(M)
                    + ":f" + std::to_string(c_fp32 ? 1 : 0)
                    + ":r" + std::to_string(residual ? 1 : 0);

    std::vector<std::pair<std::string, std::string>> defines = {
        {"BITS", std::to_string(K)},
        {"M_ROWS", std::to_string(M)},
        {"C_FP32", c_fp32 ? "1" : "0"},
        {"RESIDUAL", residual ? "1" : "0"},
        {"HALF", half_k ? "1" : "0"},
        {"IS_COOP", "0"},
    };
    std::vector<std::string> options;
#if !defined(USE_ROCM)
    options.push_back("--use_fast_math");
#endif

    auto k = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_gemv_int8.cuh"},
        "exl3_gemv_int8_sq_rtc",
        defines,
        options,
        GEMV_INT8_NUM_THREADS, 1, 1,
        0
    );
    return k.get();
}

static int gemv_int8_occ(int device, const RTCKernel* fn, size_t smem)
{
    auto key = std::make_pair(fn, smem);
    auto it = gemv_occ_cache[device].find(key);
    if (it != gemv_occ_cache[device].end()) return it->second;
    int maxb = fn->max_active_blocks_per_sm((int) smem);
    gemv_occ_cache[device][key] = maxb;
    return maxb;
}

// Fixed-size per-device workspace shared by the sq and coop paths, allocated once and never
// reallocated (baked as a kernel argument into captured CUDA graphs). Zeroed at allocation so
// both sq counters and the coop grid barrier start at zero.
#define GEMV_INT8_WS_INTS (WORKSPACE_SIZE / sizeof(int))    // 16 MB
static int* gemv_int8_get_ws(int device, size_t ws_ints)
{
    if (ws_ints > GEMV_INT8_WS_INTS) return nullptr;
    GemvInt8Workspace& ws = gemv_ws[device];
    if (!ws.ws)
    {
        Exl3DeviceGuard guard(device);
        ws.ws = (int*) exl3_gpu_malloc(GEMV_INT8_WS_INTS * sizeof(int), "exl3_gemv_int8 ws");
        exl3_gpu_memset(ws.ws, 0, GEMV_INT8_WS_INTS * sizeof(int));
        ws.ws_ints = GEMV_INT8_WS_INTS;
    }
    return ws.ws;
}

static bool build_sq_candidate
(
    int size_m, int size_k, int size_n, int K, bool half_k, bool c_fp32, bool residual,
    int device, int num_sms, GemvInt8Candidate* out
)
{
    if (size_m < 1 || size_m > 2) return false;
    const RTCKernel* fn = get_gemv_int8_sq_kernel(device, K, half_k, size_m, c_fp32, residual);
    if (!fn) return false;

    int rows_max = gemv_int8_sq_rows_max(size_m, residual);
    auto decomp = [&] (int grid_, int& ksplit, int& rows_per)
    {
        int rows_total = size_k / 16;
        int nb256 = size_n / 256;
        int kmax = MAX(1, grid_ / nb256);
        int r = CEIL_DIVIDE(rows_total, kmax);
        rows_per = (MAX(r, MIN(2 * r, 32)) + 7) & ~7;
        rows_per = MAX(rows_per, SQ_MINROWS);
        rows_per = MIN(rows_per, rows_max);
        rows_per = MIN(rows_per, (rows_total + 7) & ~7);
        ksplit = CEIL_DIVIDE(rows_total, rows_per);
    };
    auto smem_for = [&] (int rows_per) -> size_t
    {
        size_t stage = (size_t) gemv_int8_stage_bytes(K, half_k);
        return (size_t) rows_per * 16 * 2 + (size_t) rows_per * 16 * 4 * size_m * (residual ? 2 : 1)
               + stage + (size_t) 2 * size_m * 128 * 4;
    };

    fn->set_max_dynamic_smem(smem_for(rows_max));

    int ksplit, rows_per;
    decomp(6 * num_sms, ksplit, rows_per);
    size_t smem_guess = smem_for(rows_per);
    int maxb = gemv_int8_occ(device, fn, smem_guess);
    int grid = MIN(MAX(maxb, 1) * num_sms, 1024);
    decomp(grid, ksplit, rows_per);
    size_t smem = smem_for(rows_per);
    if (ksplit > SQ_KSPLIT_CAP) return false;
    if (size_n / 256 > SQ_COUNTERS_CAP) return false;

    int pstride = size_n * (residual ? 2 : 1);
    int* ws_ptr = gemv_int8_get_ws(device, SQ_WS_RESERVED + (size_t) ksplit * size_m * pstride);
    if (!ws_ptr) return false;

    if (out)
    {
        out->kernel = (void*) fn;
        out->grid = grid;
        out->block_dim = GEMV_INT8_NUM_THREADS;
        out->smem = smem;
        out->ws_ptr = ws_ptr;
        out->tag = 95;
        out->non_coop = true;
        out->lossy = !residual;
        out->is_rtc = true;
    }
    return true;
}

static bool build_coop_candidate
(
    int size_m, int size_k, int size_n, int K, bool half_k, bool c_fp32, bool residual,
    int device, int num_sms, bool verify_coresident, GemvInt8Candidate* out
)
{
    const RTCKernel* fn = get_gemv_int8_coop_kernel(device, K, half_k, c_fp32, residual);
    if (!fn) return false;

    auto smem_for_grid = [&] (int grid_) -> size_t
    {
        int rows_total = size_k / 16;
        int nb256 = size_n / 256;
        int smem_rows_max = residual ? 384 : 768;
        int ksplit = CEIL_DIVIDE(4 * grid_, nb256);
        ksplit = MAX(ksplit, CEIL_DIVIDE(rows_total, smem_rows_max));
        ksplit = MIN(ksplit, rows_total);
        int rows_per = CEIL_DIVIDE(rows_total, ksplit);
        size_t stage = (size_t) gemv_int8_stage_bytes(K, half_k);
        return MAX((size_t) rows_per * 16 * 4 * (residual ? 2 : 1) + stage, (size_t) 8 * 128 * 4);
    };

    fn->set_max_dynamic_smem(768 * 16 * 4 + GEMV_INT8_STAGE_MAX_BYTES);

    size_t smem_guess = smem_for_grid(6 * num_sms);
    int maxb = gemv_int8_occ(device, fn, smem_guess);
    int grid = MIN(MAX(maxb, 1) * num_sms, 1024);
    size_t smem = smem_for_grid(grid);

    if (verify_coresident)
    {
        int maxb_final = fn->max_active_blocks_per_sm((int) smem);
        if (maxb_final <= 0 || grid > maxb_final * num_sms) return false;
    }

    // Coop region: [COOP_BARRIER_OFFSET .. +3] dedicated grid barrier; [SQ_WS_RESERVED ..] accs/qsums/partial_max
    size_t ws_ints = SQ_WS_RESERVED + (size_t) 2 * size_n + 4 * size_m + 1024;
    int* ws_base = gemv_int8_get_ws(device, ws_ints);
    if (!ws_base) return false;

    if (out)
    {
        out->kernel = (void*) fn;
        out->grid = grid;
        out->block_dim = GEMV_INT8_NUM_THREADS;
        out->smem = smem;
        out->ws_ptr = ws_base + COOP_BARRIER_OFFSET;
        out->tag = 96;
        out->non_coop = false;
        out->lossy = !residual;
        out->is_rtc = true;
    }
    return true;
}

bool exl3_gemv_int8
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    cudaStream_t stream,
    Graph* graph
)
{
    if (!suh.has_value() || !A_had.has_value() || !svh.has_value()) return false;

    const int tile_u16 = B.size(2);
    const bool half_k = (tile_u16 % 16) != 0;
    int K = tile_u16 / 16;
    if (half_k && (tile_u16 % 16 != 8 || K > 3)) return false;
    int size_k = A.size(-1);
    int size_n = B.size(1) * 16;
    int size_m = A.numel() / size_k;
    if (size_m != 1) return false;
    if (size_n % 256) return false;
    if (size_k % 128) return false;

    int device = exl3_gpu_current_device();
    if (K < 1 || K + (half_k ? 1 : 0) > exl3_gemv_int8_max_k(device)) return false;
    if (DevCtx::instance().get_smem_max(device) < 80 * 1024) return false;

    int num_sms = DevCtx::instance().get_num_sms(device);
    bool c_fp32 = C.dtype() == at::kFloat;
    bool residual = exl3_gemv_int8_mode() == 1;

    const half* A_ptr = (const half*) A.data_ptr();
    const uint16_t* B_ptr = (const uint16_t*) B.data_ptr();
    void* C_ptr = C.data_ptr();
    const half* suh_ptr = (const half*) suh->data_ptr();
    half* A_had_ptr = (half*) A_had->data_ptr();
    const half* svh_ptr = (const half*) svh->data_ptr();

    auto try_launch = [&] (const GemvInt8Candidate& cand) -> bool
    {
        int* ws_ptr = cand.ws_ptr;
        void* kernelArgs[] =
        {
            (void*) &A_ptr,
            (void*) &B_ptr,
            (void*) &C_ptr,
            (void*) &size_m,
            (void*) &size_k,
            (void*) &size_n,
            (void*) &ws_ptr,
            (void*) &suh_ptr,
            (void*) &A_had_ptr,
            (void*) &svh_ptr
        };
        const RTCKernel* k = static_cast<const RTCKernel*>(cand.kernel);
        k->set_max_dynamic_smem(cand.smem);
        CUresult err = cand.non_coop
            ? k->try_launch(cand.grid, 1, 1, kernelArgs, stream, (int) cand.smem)
            : k->try_launch_cooperative(cand.grid, 1, 1, kernelArgs, stream, (int) cand.smem);
        if (err != CUDA_SUCCESS) return false;
        if (graph)
        {
            void* handle = k->handle();
            graph->record_param(handle, GP_gemm_A, 0);
            graph->record_param(handle, GP_gemm_B_trellis, 1);
            graph->record_param(handle, GP_gemm_C, 2);
            graph->record_param(handle, GP_gemm_B_suh, 7);
            graph->record_param(handle, GP_gemm_A_had, 8);
            graph->record_param(handle, GP_gemm_B_svh, 9);
            graph->record_param(handle, GP_end, 0);
        }
        return true;
    };

    GemvInt8Candidate cand;
    if (build_sq_candidate(size_m, size_k, size_n, K, half_k, c_fp32, residual, device, num_sms, &cand))
    {
        if (try_launch(cand)) return true;
    }
    if (build_coop_candidate(size_m, size_k, size_n, K, half_k, c_fp32, residual, device, num_sms, false, &cand))
    {
        if (try_launch(cand)) return true;
    }
    return false;
}

bool exl3_gemv_int8_get_variant
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    bool mul1,
    bool c_fp32,
    bool has_had,
    bool force_coop,
    bool residual,
    int device,
    GemvInt8Candidate* out
)
{
    if (!mul1 || !has_had) return false;
    if (size_m < 1 || (force_coop ? false : size_m > 2)) return false;
    if (half_k && K > 3) return false;
    if (size_n % 256) return false;
    if (size_k % 128) return false;
    if (K < 1 || K > 8) return false;
    if (DevCtx::instance().get_smem_max(device) < 80 * 1024) return false;

    int num_sms = DevCtx::instance().get_num_sms(device);
    if (!force_coop)
        return build_sq_candidate(size_m, size_k, size_n, K, half_k, c_fp32, residual, device, num_sms, out);
    return build_coop_candidate(size_m, size_k, size_n, K, half_k, c_fp32, residual, device, num_sms, true, out);
}

bool exl3_gemv_int8_get_candidate
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    bool mul1,
    bool c_fp32,
    bool has_had,
    int device,
    GemvInt8Candidate* out
)
{
    if (!mul1 || !has_had || !exl3_gemv_int8_enabled()) return false;
    if (size_m != 1) return false;
    if (half_k && K > 3) return false;
    if (size_n % 256) return false;
    if (size_k % 128) return false;
    if (K < 1 || K + (half_k ? 1 : 0) > exl3_gemv_int8_max_k(device)) return false;
    if (DevCtx::instance().get_smem_max(device) < 80 * 1024) return false;

    int num_sms = DevCtx::instance().get_num_sms(device);
    int mode = exl3_gemv_int8_mode();
    bool residual = (mode == 1);

    if (build_sq_candidate(1, size_k, size_n, K, half_k, c_fp32, residual, device, num_sms, out))
        return true;
    return build_coop_candidate(1, size_k, size_n, K, half_k, c_fp32, residual, device, num_sms, true, out);
}

void exl3_gemv_int8_launch_tuned
(
    void* kernel,
    int grid,
    int block_dim,
    size_t smem,
    int tag,
    bool non_coop,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_m,
    int size_k,
    int size_n,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    (void) block_dim;
    int* ws_base = gemv_int8_get_ws(device, SQ_WS_RESERVED);
    TORCH_CHECK(ws_base, "exl3_gemv_int8_launch_tuned: workspace allocation failed");
    int* ws_ptr = (tag == 96) ? (ws_base + COOP_BARRIER_OFFSET) : ws_base;

    void* kernelArgs[] =
    {
        (void*) &A_ptr,
        (void*) &B_ptr,
        (void*) &C_ptr,
        (void*) &size_m,
        (void*) &size_k,
        (void*) &size_n,
        (void*) &ws_ptr,
        (void*) &suh_ptr,
        (void*) &A_had_ptr,
        (void*) &svh_ptr
    };

    const RTCKernel* k = static_cast<const RTCKernel*>(kernel);
    k->set_max_dynamic_smem(smem);
    if (non_coop)
        k->launch(grid, 1, 1, kernelArgs, stream, (int) smem);
    else
        k->launch_cooperative(grid, 1, 1, kernelArgs, stream, (int) smem);

    if (graph)
    {
        void* handle = k->handle();
        graph->record_param(handle, GP_gemm_A, 0);
        graph->record_param(handle, GP_gemm_B_trellis, 1);
        graph->record_param(handle, GP_gemm_C, 2);
        graph->record_param(handle, GP_gemm_B_suh, 7);
        graph->record_param(handle, GP_gemm_A_had, 8);
        graph->record_param(handle, GP_gemm_B_svh, 9);
        graph->record_param(handle, GP_end, 0);
    }
}
