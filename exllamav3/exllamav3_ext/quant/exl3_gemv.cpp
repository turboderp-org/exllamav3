#include <cuda_fp16.h>
#include "exl3_gemv.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../rtc_kernel.h"
#include "exl3_devctx.cuh"
#include "exl3_gemm_contract.cuh"

#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#ifndef EXL3_GEMV_MAX_M
#define EXL3_GEMV_MAX_M 8
#endif

/*
QTIP-style small-m GEMV path, compiled at runtime via NVRTC from rtc_kernels/exl3_gemv.cuh.
Dispatched from exl3_gemm via exl3_gemv_try_launch (when forced) or CoopKernelAutotuner
(via exl3_gemv_get_candidate), or forced through the exl3_gemv entry point. Kernel arguments
and graph parameter offsets are identical to exl3_gemm_kernel.

Env: EXL3_GEMV = 0 disables the path, 1/unset = heuristic (default), 2 = use wherever the hard
constraints allow (testing), 3 = force narrow config, 4 = force wide config.
*/

static int exl3_gemv_env_mode()
{
    const char* env = std::getenv("EXL3_GEMV");
    if (!env) return 1;
    return atoi(env);
}

bool exl3_gemv_is_forced()
{
    return exl3_gemv_env_mode() >= 2;
}

// -1 = default per bits, 0 = force shuffle extraction, 1 = force smem staging (testing)
static int exl3_gemv_env_smem()
{
    const char* env = std::getenv("EXL3_GEMV_SMEM");
    if (!env) return -1;
    return atoi(env);
}

static const RTCKernel* exl3_gemv_get_rtc_kernel
(
    int device,
    int bits,
    bool half_k,
    int cb,
    bool c_fp32,
    int mmode,
    int cfg,
    bool smem,
    bool bound
)
{
    if (half_k)
    {
        if (bits < 1 || bits > 3 || cb != 2) return nullptr;
        bound = true;  // half-integer narrow always uses the 2-block bound
    }
    else
    {
        if (bits < 2 || bits > 4) return nullptr;
        if (bits != 4 && cb == 0) return nullptr;
        if (bits == 4 && smem) return nullptr;
    }
    if (cfg != 0) bound = false;

    const int block_dim = cfg == 0 ? 512 : 256;
    std::string key = "exl3_gemv:b" + std::to_string(bits)
                    + ":h" + std::to_string(half_k ? 1 : 0)
                    + ":cb" + std::to_string(cb)
                    + ":f" + std::to_string(c_fp32 ? 1 : 0)
                    + ":m" + std::to_string(mmode)
                    + ":c" + std::to_string(cfg)
                    + ":s" + std::to_string(smem ? 1 : 0)
                    + ":bnd" + std::to_string(bound ? 1 : 0);

    std::vector<std::pair<std::string, std::string>> defines = {
        {"BITS", std::to_string(bits)},
        {"C_FP32", c_fp32 ? "1" : "0"},
        {"CB", std::to_string(cb)},
        {"MMODE", std::to_string(mmode)},
        {"CFG", std::to_string(cfg)},
        {"SMEM_STAGE", smem ? "1" : "0"},
        {"HALF", half_k ? "1" : "0"},
        {"BOUND", bound ? "1" : "0"},
    };
    std::vector<std::string> options = {"--use_fast_math"};

    auto k = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_gemv.cuh"},
        "exl3_gemv_rtc",
        defines,
        options,
        block_dim, 1, 1,
        0
    );
    return k.get();
}

// -1: not eligible, 0: narrow config, 1: wide config.
template <typename NarrowCoresidentFn>
static int exl3_gemv_cfg
(
    int cc, int size_m, int size_k, int size_n, int K, int cb, int mode,
    NarrowCoresidentFn&& get_narrow_coresident
)
{
    if (mode == 0) return -1;
    if (K < 2 || K > 4) return -1;
    if (K != 4 && cb == 0) return -1;
    if (size_m > EXL3_GEMV_MAX_M) return -1;
    if (size_k % 128 || size_n % 128) return -1;
    if (mode == 2) return size_n <= 8192 ? 0 : 1;
    if (mode == 3) return 0;   // testing: force narrow config
    if (mode == 4) return 1;   // testing: force wide config
    if (cc >= CC_BLACKWELL) return -1;

    if (K == 2) return size_n <= 8192 ? 0 : 1;
    if (K == 3 && cc == CC_ADA) return size_n <= 8192 ? 0 : 1;
    if (size_n / 32 <= get_narrow_coresident()) return 0;
    if (size_k <= 2048 && size_n <= 8192) return 0;
    if (K == 3) return -1;
    if (size_n >= 8192 && size_k <= 4096) return 1;
    if (size_n >= 8192 && size_n <= 10240 && size_k <= 5120 && cc == CC_AMPERE) return 1;
    return -1;
}

static bool exl3_gemv_resolve
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    bool has_su_sv,
    int device,
    bool force,
    bool ignore_heuristic,
    const RTCKernel** out_kernel,
    int* out_block_dim,
    int* out_grid
)
{
    if (!has_su_sv) return false;
    if (half_k)
    {
        if (K < 1 || K > 3 || cb != 2) return false;
    }
    else
    {
        if (K < 2 || K > 4) return false;
        if (K != 4 && cb == 0) return false;
    }
    if (size_m > EXL3_GEMV_MAX_M) return false;
    if (size_k % 128 || size_n % 128) return false;

    int mode = force ? 2 : exl3_gemv_env_mode();
    if (mode == 0) return false;
    int cc = DevCtx::instance().get_cc(device);
    int mmode = size_m == 1 ? 0 : 1;
    int num_sms = DevCtx::instance().get_num_sms(device);
    bool smem = exl3_gemv_env_smem() == 1;

    const RTCKernel* narrow_kernel = nullptr;
    auto get_narrow = [&] () -> const RTCKernel*
    {
        if (!narrow_kernel)
            narrow_kernel = exl3_gemv_get_rtc_kernel(device, K, half_k, cb, c_fp32, mmode, 0, smem, true);
        return narrow_kernel;
    };

    int cfg;
    if (ignore_heuristic)
        cfg = size_n <= 8192 ? 0 : 1;
    else
        cfg = exl3_gemv_cfg(cc, size_m, size_k, size_n, half_k ? K + 1 : K, cb, mode, [&] () -> int {
            const RTCKernel* nk = get_narrow();
            return nk ? nk->max_active_blocks_per_sm() * num_sms : 0;
        });
    if (cfg < 0) return false;

    const RTCKernel* kernel = nullptr;
    if (cfg == 0)
    {
        if (!half_k && size_n / 32 <= num_sms)
        {
            // Grid fits in <= 1 block/SM: unbounded narrow instance definitely fits in one wave
            kernel = exl3_gemv_get_rtc_kernel(device, K, false, cb, c_fp32, mmode, 0, smem, false);
        }
        else
        {
            kernel = get_narrow();
            if (!half_k && kernel && size_n / 32 <= 2 * num_sms)
            {
                // Check if unbounded also fits in one wave (only possible when <= 2 blocks/SM)
                const RTCKernel* unbounded = exl3_gemv_get_rtc_kernel(device, K, false, cb, c_fp32, mmode, 0, smem, false);
                if (unbounded && size_n / 32 <= unbounded->max_active_blocks_per_sm() * num_sms)
                    kernel = unbounded;
            }
        }
    }
    else
    {
        kernel = exl3_gemv_get_rtc_kernel(device, K, half_k, cb, c_fp32, mmode, cfg, smem, false);
    }
    if (!kernel) return false;

    int block_dim = cfg == 0 ? 512 : 256;
    int cols = cfg == 0 ? 32 : 64;

    int max_blocks = kernel->max_active_blocks_per_sm() * num_sms;
    int grid = MIN(size_n / cols, max_blocks);
    if (grid < 1) return false;

    *out_kernel = kernel;
    *out_block_dim = block_dim;
    *out_grid = grid;
    return true;
}

bool exl3_gemv_get_candidate
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    bool has_su_sv,
    int device,
    void** out_kernel,
    int* out_block_dim,
    int* out_grid,
    bool* out_is_rtc
)
{
    const RTCKernel* k = nullptr;
    if (!exl3_gemv_resolve(
        size_m, size_k, size_n, K, half_k, cb, c_fp32, has_su_sv,
        device, false, true, &k, out_block_dim, out_grid))
        return false;
    *out_kernel = (void*) k;
    if (out_is_rtc) *out_is_rtc = true;
    return true;
}

bool exl3_gemv_try_launch
(
    void** kernel_args,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    bool has_su_sv,
    int device,
    cudaStream_t stream,
    void** launched_kernel,
    bool force
)
{
    const RTCKernel* kernel = nullptr;
    int block_dim = 0;
    int grid = 0;
    if (!exl3_gemv_resolve(
        size_m, size_k, size_n, K, half_k, cb, c_fp32, has_su_sv,
        device, force, false, &kernel, &block_dim, &grid))
        return false;

    kernel->launch_cooperative(grid, 1, 1, kernel_args, stream, 0);

    if (launched_kernel) *launched_kernel = kernel->handle();
    return true;
}

void exl3_gemv
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    GemmSpec spec = validate_gemm_contract("exl3_gemv", A, B, C, suh, A_had, svh, mcg, mul1, true);

    if (spec.is_empty()) return;
    if (!spec.size_k)
    {
        cuda_check(cudaMemsetAsync(spec.C_ptr, 0, (size_t) spec.size_m * spec.size_n * C.element_size(), stream));
        return;
    }

    int* locks = DevCtx::instance().get_locks(spec.device);

    void* kernel_args[] =
    {
        (void*)& spec.A_ptr,
        (void*)& spec.B_ptr,
        (void*)& spec.C_ptr,
        (void*)& spec.size_m,
        (void*)& spec.size_k,
        (void*)& spec.size_n,
        (void*)& locks,
        (void*)& spec.suh_ptr,
        (void*)& spec.A_had_ptr,
        (void*)& spec.svh_ptr
    };

    bool ok = exl3_gemv_try_launch
    (
        kernel_args, spec.size_m, spec.size_k, spec.size_n, spec.K, spec.half_k, spec.cb, spec.c_fp32,
        true, spec.device, stream, nullptr, true
    );
    TORCH_CHECK(ok, "exl3_gemv: call is not eligible for the GEMV kernel");

    cuda_check(cudaPeekAtLastError());
}
