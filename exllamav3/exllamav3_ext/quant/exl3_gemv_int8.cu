#include <cuda_fp16.h>
#include "exl3_gemv_int8.cuh"
#include "coop_autotune.cuh"
#include "exl3_gemv_int8_kernel.cuh"
#include "comp_units/exl3_gemv_int8_instances.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_dq.cuh"
#include "exl3_devctx.cuh"
#include "hadamard_inner.cuh"
#include <cooperative_groups.h>
#include <cstdlib>
#include <set>
#include <map>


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

// Highest K the int8 path accepts; above it the regular kernel wins. The fp16 pipeline must be
// compute/latency-limited for the reduced per-weight work to matter, and where that ends is
// per-arch. Ampere is DRAM-bound from K = 6 up (3090: int8 -29/-22/-9/-6% at K=2/3/4/5, then
// -11..-26% on wide shapes at K=6); Ada is marginal at K=6 (4090: -0..+7%, residual mode loses)
// and keeps the conservative gate. Hopper's fp16 kernel is per-SM INT-throughput-bound at K = 6
// (H200, issue #242: +26/+57% per call, +16% e2e), and Blackwell measures the same way (5090:
// +7..+19% at K=6 across shapes, fp16 kernel at only ~65-78% of DRAM peak; K=7/8 are flat).
// EXL3_INT8_GEMV_MAX_K overrides the per-arch default for testing on unmeasured parts (kernel
// instances exist up to K = 8; at m == 1, K = 7..8 fall through to the cooperative kernel)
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
static std::map<std::pair<void*, size_t>, int> gemv_occ_cache[MAX_DEVICES];

typedef void (*gemv_int8_coop_fn)
    (const half*, const uint16_t*, void*, int, int, int, int*, const half*, half*, const half*);

static void* select_gemv_int8_kernel(int K, bool half_k, bool c_fp32, bool residual)
{
    if (half_k) switch (K)
    {
        case 1: return exl3_gemv_int8_coop_sel_h1(c_fp32, residual);
        case 2: return exl3_gemv_int8_coop_sel_h2(c_fp32, residual);
        case 3: return exl3_gemv_int8_coop_sel_h3(c_fp32, residual);
        default: return nullptr;
    }
    switch (K)
    {
        case 1: return exl3_gemv_int8_coop_sel_k1(c_fp32, residual);
        case 2: return exl3_gemv_int8_coop_sel_k2(c_fp32, residual);
        case 3: return exl3_gemv_int8_coop_sel_k3(c_fp32, residual);
        case 4: return exl3_gemv_int8_coop_sel_k4(c_fp32, residual);
        case 5: return exl3_gemv_int8_coop_sel_k5(c_fp32, residual);
        case 6: return exl3_gemv_int8_coop_sel_k6(c_fp32, residual);
        case 7: return exl3_gemv_int8_coop_sel_k7(c_fp32, residual);
        case 8: return exl3_gemv_int8_coop_sel_k8(c_fp32, residual);
    }
    return nullptr;
}

static void* select_gemv_int8_sq_kernel(int K, bool half_k, int M, bool c_fp32, bool residual)
{
    if (half_k) switch (K)
    {
        case 1: return exl3_gemv_int8_sq_sel_h1(M, c_fp32, residual);
        case 2: return exl3_gemv_int8_sq_sel_h2(M, c_fp32, residual);
        case 3: return exl3_gemv_int8_sq_sel_h3(M, c_fp32, residual);
        default: return nullptr;
    }
    switch (K)
    {
        case 1: return exl3_gemv_int8_sq_sel_k1(M, c_fp32, residual);
        case 2: return exl3_gemv_int8_sq_sel_k2(M, c_fp32, residual);
        case 3: return exl3_gemv_int8_sq_sel_k3(M, c_fp32, residual);
        case 4: return exl3_gemv_int8_sq_sel_k4(M, c_fp32, residual);
        case 5: return exl3_gemv_int8_sq_sel_k5(M, c_fp32, residual);
        case 6: return exl3_gemv_int8_sq_sel_k6(M, c_fp32, residual);
    }
    return nullptr;
}

// Fixed-size per-device workspace shared by the sq and coop paths, allocated once and never
// reallocated: the pointer is baked as a kernel argument into captured CUDA graphs, so growing the
// buffer would leave every previously captured graph with a dangling workspace pointer (and let a
// reallocation clobber the self-resetting completion counters at the start of the buffer). Zeroed
// at allocation so the counters begin at zero. Callers must reject work that exceeds the fixed size
// (returns nullptr) and fall through to a non-workspace path.
#define GEMV_INT8_WS_INTS (WORKSPACE_SIZE / sizeof(int))    // 16 MB
static int* gemv_int8_get_ws(int device, size_t ws_ints)
{
    if (ws_ints > GEMV_INT8_WS_INTS) return nullptr;
    GemvInt8Workspace& ws = gemv_ws[device];
    if (!ws.ws)
    {
        cuda_check(cudaMalloc(&ws.ws, GEMV_INT8_WS_INTS * sizeof(int)));
        cuda_check(cudaMemset(ws.ws, 0, GEMV_INT8_WS_INTS * sizeof(int)));
        ws.ws_ints = GEMV_INT8_WS_INTS;
    }
    return ws.ws;
}

// m == 1 fast path: per-slice-scale kernel, regular launch. Returns false to fall through to the
// cooperative kernel (and from there to the regular fp16 kernel).
static bool exl3_gemv_int8_sq
(
    const half* A_ptr, const uint16_t* B_ptr, void* C_ptr,
    int size_m, int size_k, int size_n, int K, bool half_k, bool c_fp32, bool residual,
    const half* suh_ptr, half* A_had_ptr, const half* svh_ptr,
    int device, int num_sms, cudaStream_t stream, Graph* graph
)
{
    if (size_m > 2) return false;
    int M = size_m;
    void* fn = select_gemv_int8_sq_kernel(K, half_k, M, c_fp32, residual);
    if (!fn) return false;

    int rows_max = gemv_int8_sq_rows_max(M, residual);

    // Mirror of the kernel's work decomposition (single-wave rule with a half-wave floor)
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
        return (size_t) rows_per * 16 * 2 + (size_t) rows_per * 16 * 4 * M * (residual ? 2 : 1)
               + stage + (size_t) 2 * M * 128 * 4;
    };

    CoopKernelAutotuner::raise_smem_limit(fn, smem_for(rows_max));

    int ksplit, rows_per;
    decomp(6 * num_sms, ksplit, rows_per);
    size_t smem_guess = smem_for(rows_per);
    int maxb;
    auto occ_key = std::make_pair(fn, smem_guess);
    auto occ_it = gemv_occ_cache[device].find(occ_key);
    if (occ_it != gemv_occ_cache[device].end()) maxb = occ_it->second;
    else
    {
        maxb = 1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, fn, NUM_THREADS, smem_guess);
        gemv_occ_cache[device][occ_key] = maxb;
    }
    int grid = MIN(MAX(maxb, 1) * num_sms, 1024);
    decomp(grid, ksplit, rows_per);
    size_t smem = smem_for(rows_per);
    if (ksplit > SQ_KSPLIT_CAP) return false;
    if (size_n / 256 > SQ_COUNTERS_CAP) return false;

    int pstride = size_n * (residual ? 2 : 1);
    int* ws_ptr = gemv_int8_get_ws(device, SQ_WS_RESERVED + (size_t) ksplit * M * pstride);
    if (!ws_ptr) return false;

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

    cudaError_t err = cudaLaunchKernel(fn, dim3(grid), dim3(NUM_THREADS), kernelArgs, smem, stream);
    if (err != cudaSuccess)
    {
        // Nothing was captured: the caller's fallback kernel records its own parameter sites
        cudaGetLastError();
        return false;
    }
    if (graph)
    {
        graph->record_param(fn, GP_gemm_A, 0);
        graph->record_param(fn, GP_gemm_B_trellis, 1);
        graph->record_param(fn, GP_gemm_C, 2);
        graph->record_param(fn, GP_gemm_B_suh, 7);
        graph->record_param(fn, GP_gemm_A_had, 8);
        graph->record_param(fn, GP_gemm_B_svh, 9);
        graph->record_param(fn, GP_end, 0);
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

    // 16 * K uint16 per tile, 16 * K + 8 at the half-integer rates (mul1 only, which this path is anyway)
    const int tile_u16 = B.size(2);
    const bool half_k = (tile_u16 % 16) != 0;
    int K = tile_u16 / 16;
    if (half_k && (tile_u16 % 16 != 8 || K > 3)) return false;
    int size_k = A.size(-1);
    int size_n = B.size(1) * 16;
    int size_m = A.numel() / size_k;
    if (size_n % 256) return false;
    if (size_k % 128) return false;

    int device;
    cudaGetDevice(&device);
    // Half-integer rates take the gate of the integer rate above them
    if (K < 1 || K + (half_k ? 1 : 0) > exl3_gemv_int8_max_k(device)) return false;

    // Both int8 kernels below size their shared memory against a fixed ~80 KB budget baked into
    // gemv_int8_sq_rows_max() and the coop path's 768-row bound, and - critically - the kernels
    // recompute rows_per from those same constants on the device, so the host cannot simply ask
    // for less without desyncing the two. On Turing (64 KB) the cudaFuncSetAttribute would fail
    // and the following cuda_check would abort the process. This path is a decode-time
    // optimization over the regular fp16 tensor-core kernel, which handles the same work, so
    // declining is a performance loss and nothing more.
    if (DevCtx::instance().get_smem_max(device) < 80 * 1024) return false;

    int num_sms = DevCtx::instance().get_num_sms(device);
    bool c_fp32 = C.dtype() == at::kFloat;
    bool residual = exl3_gemv_int8_mode() == 1;

    // Per-slice-scale kernel: m == 1 only (m >= 2 routes to the autotuned fp16 Split-K/Marlin
    // tensor-core kernels, which are both faster and exact fp16 without int8 activation noise).
    if (size_m == 1 && exl3_gemv_int8_sq(
        (const half*) A.data_ptr(), (const uint16_t*) B.data_ptr(), C.data_ptr(),
        size_m, size_k, size_n, K, half_k, c_fp32, residual,
        (const half*) suh->data_ptr(), (half*) A_had->data_ptr(), (const half*) svh->data_ptr(),
        device, num_sms, stream, graph))
        return true;
    if (size_m > 1) return false;

    void* fn = select_gemv_int8_kernel(K, half_k, c_fp32, residual);
    if (!fn) return false;

    // Mirror the kernel's work decomposition for the shared memory size; grid = max co-resident
    // blocks (natural register allocation measures faster than forcing higher occupancy)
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

    CoopKernelAutotuner::raise_smem_limit(fn, 768 * 16 * 4 + GEMV_STAGE_MAX_BYTES);

    size_t smem_guess = smem_for_grid(6 * num_sms);
    int maxb;
    auto occ_key = std::make_pair(fn, smem_guess);
    auto occ_it = gemv_occ_cache[device].find(occ_key);
    if (occ_it != gemv_occ_cache[device].end()) maxb = occ_it->second;
    else
    {
        maxb = 1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, fn, NUM_THREADS, smem_guess);
        gemv_occ_cache[device][occ_key] = maxb;
    }
    int grid = MIN(MAX(maxb, 1) * num_sms, 1024);
    size_t smem = smem_for_grid(grid);

    // Coop region beyond the sq-reserved prefix: [2n accs][4m qsums][grid partial maxes]
    size_t ws_ints = SQ_WS_RESERVED + (size_t) 2 * size_n + 4 * size_m + 1024;
    int* ws_base = gemv_int8_get_ws(device, ws_ints);
    if (!ws_base) return false;
    int* ws_ptr = ws_base + SQ_WS_RESERVED;

    const half* A_ptr = (const half*) A.data_ptr();
    const uint16_t* B_ptr = (const uint16_t*) B.data_ptr();
    void* C_ptr = C.data_ptr();
    const half* suh_ptr = (const half*) suh->data_ptr();
    half* A_had_ptr = (half*) A_had->data_ptr();   // scratch; used through a raw half* like the regular kernel
    const half* svh_ptr = (const half*) svh->data_ptr();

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

    auto add_graph_args = [&](void* kernel_ptr)
    {
        if (graph)
        {
            graph->record_param(kernel_ptr, GP_gemm_A, 0);
            graph->record_param(kernel_ptr, GP_gemm_B_trellis, 1);
            graph->record_param(kernel_ptr, GP_gemm_C, 2);
            graph->record_param(kernel_ptr, GP_gemm_B_suh, 7);
            graph->record_param(kernel_ptr, GP_gemm_A_had, 8);
            graph->record_param(kernel_ptr, GP_gemm_B_svh, 9);
            graph->record_param(kernel_ptr, GP_end, 0);
        }
    };

    cudaError_t err = cudaLaunchCooperativeKernel(fn, grid, NUM_THREADS, kernelArgs, smem, stream);
    if (err != cudaSuccess)
    {
        // e.g. cooperative launch unsupported or co-residency violated: fall back to the regular kernel
        // (which records its own graph parameter sites)
        cudaGetLastError();
        return false;
    }
    add_graph_args((void*) fn);
    return true;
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

    // Prefer per-slice-scale non-coop kernel (sq, tag 95) when eligible
    if (void* fn = select_gemv_int8_sq_kernel(K, half_k, 1, c_fp32, residual))
    {
        int rows_max = gemv_int8_sq_rows_max(1, residual);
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
            return (size_t) rows_per * 16 * 2 + (size_t) rows_per * 16 * 4 * (residual ? 2 : 1)
                   + stage + (size_t) 2 * 128 * 4;
        };

        CoopKernelAutotuner::raise_smem_limit(fn, smem_for(rows_max));

        int ksplit, rows_per;
        decomp(6 * num_sms, ksplit, rows_per);
        size_t smem_guess = smem_for(rows_per);
        int maxb;
        auto occ_key = std::make_pair(fn, smem_guess);
        auto occ_it = gemv_occ_cache[device].find(occ_key);
        if (occ_it != gemv_occ_cache[device].end()) maxb = occ_it->second;
        else
        {
            maxb = 1;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, fn, NUM_THREADS, smem_guess);
            gemv_occ_cache[device][occ_key] = maxb;
        }
        int grid = MIN(MAX(maxb, 1) * num_sms, 1024);
        decomp(grid, ksplit, rows_per);
        size_t smem = smem_for(rows_per);
        if (ksplit <= SQ_KSPLIT_CAP && size_n / 256 <= SQ_COUNTERS_CAP)
        {
            int pstride = size_n * (residual ? 2 : 1);
            int* ws_ptr = gemv_int8_get_ws(device, SQ_WS_RESERVED + (size_t) ksplit * pstride);
            if (ws_ptr)
            {
                if (out)
                {
                    out->kernel = fn;
                    out->grid = grid;
                    out->block_dim = NUM_THREADS;
                    out->smem = smem;
                    out->ws_ptr = ws_ptr;
                    out->tag = 95;
                    out->non_coop = true;
                    out->lossy = !residual;
                }
                return true;
            }
        }
    }

    // Fallback to cooperative int8 kernel (tag 96) when sq cannot cover the shape (e.g. K=7..8)
    void* fn = select_gemv_int8_kernel(K, half_k, c_fp32, residual);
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

    CoopKernelAutotuner::raise_smem_limit(fn, 768 * 16 * 4 + GEMV_STAGE_MAX_BYTES);

    size_t smem_guess = smem_for_grid(6 * num_sms);
    int maxb;
    auto occ_key = std::make_pair(fn, smem_guess);
    auto occ_it = gemv_occ_cache[device].find(occ_key);
    if (occ_it != gemv_occ_cache[device].end()) maxb = occ_it->second;
    else
    {
        maxb = 1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, fn, NUM_THREADS, smem_guess);
        gemv_occ_cache[device][occ_key] = maxb;
    }
    int grid = MIN(MAX(maxb, 1) * num_sms, 1024);
    size_t smem = smem_for_grid(grid);

    // Ensure cooperative co-residency at final smem so tuning cannot fail cudaLaunchCooperativeKernel
    int maxb_final = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb_final, fn, NUM_THREADS, smem);
    if (maxb_final <= 0 || grid > maxb_final * num_sms) return false;

    size_t ws_ints = SQ_WS_RESERVED + (size_t) 2 * size_n + 4 + 1024;
    int* ws_base = gemv_int8_get_ws(device, ws_ints);
    if (!ws_base) return false;

    if (out)
    {
        out->kernel = fn;
        out->grid = grid;
        out->block_dim = NUM_THREADS;
        out->smem = smem;
        out->ws_ptr = ws_base + SQ_WS_RESERVED;
        out->tag = 96;
        out->non_coop = false;
        out->lossy = !residual;
    }
    return true;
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
    int* ws_base = gemv_int8_get_ws(device, SQ_WS_RESERVED);
    TORCH_CHECK(ws_base, "exl3_gemv_int8_launch_tuned: workspace allocation failed");
    int* ws_ptr = (tag == 96) ? (ws_base + SQ_WS_RESERVED) : ws_base;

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

    CoopKernelAutotuner::raise_smem_limit(kernel, smem);
    if (non_coop)
    {
        cuda_check(cudaLaunchKernel(kernel, dim3(grid), dim3(block_dim), kernelArgs, smem, stream));
    }
    else
    {
        cuda_check(EXL3_COOP_LAUNCH(kernel, grid, block_dim, kernelArgs, smem, stream));
    }

    if (graph)
    {
        graph->record_param(kernel, GP_gemm_A, 0);
        graph->record_param(kernel, GP_gemm_B_trellis, 1);
        graph->record_param(kernel, GP_gemm_C, 2);
        graph->record_param(kernel, GP_gemm_B_suh, 7);
        graph->record_param(kernel, GP_gemm_A_had, 8);
        graph->record_param(kernel, GP_gemm_B_svh, 9);
        graph->record_param(kernel, GP_end, 0);
    }
}
