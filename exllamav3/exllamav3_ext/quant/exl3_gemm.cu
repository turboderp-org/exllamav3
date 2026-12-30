#include <cuda_fp16.h>
#include "exl3_gemm.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "../util.h"
#include "../util.cuh"
#include "exl3_gemm_kernel.cuh"      // selects the backend's inner and shape table (CUDA MMA / RDNA WMMA)
#include "bits_k.cuh"
#include "exl3_devctx.cuh"
#include "exl3_gemm_contract.cuh"
#include "exl3_gemv.cuh"
#include "exl3_gemv_int8.cuh"
#if !defined(USE_ROCM)
    #include "exl3_gemv_fp32.cuh"
#endif
#include "coop_autotune.cuh"
#if defined(USE_ROCM)
    #include "../rocm/quant/exl3_mgemv_rdna.cuh"
    #include "../rocm/quant/exl3_gemv_multirow_rdna.cuh"
#endif
#include <vector>

int exl3_gemm_tilesize_k_g[] = {EXL3_GEMM_TILESIZE_K};
int exl3_gemm_tilesize_n_g[] = {EXL3_GEMM_TILESIZE_N};
int exl3_gemm_blockdim_g[] = {EXL3_GEMM_BLOCKDIM};

/*
EXL3 matmul, A @ B -> C

- A: row-major A tensor, shape (m, k), dtype float16, contiguous
- B: EXL3-quantized B tensor, shape (k//16, n//16, 16*K), dtype uint16, contiguous
- C: empty row-major C tensor, shape (m, n), dtype float16 or float32, contiguous. Does not need to be zero-initialized
- suh: optional, packed input scales/flips, shape (k//16), dtype float16
- A_had: required if suh given, may be reference to A, temporary storage for input transform, size and dtype as A
- svh: optional, packed output scales/flips, shape (n//16), dtype float16

limitations:
- k % 16 == 0
- n % 128 == 0
*/

uint64_t roundup_pow2(uint64_t x)
{
    if (x == 0) return 1;
    x--;
    x |= x >> 1;
	x |= x >> 2;
	x |= x >> 4;
	x |= x >> 8;
	x |= x >> 16;
	x |= x >> 32;
    return x + 1;
}

static uint64_t device_autotune_id(int device)
{
    static uint64_t cached[MAX_DEVICES] = {};
    static bool per_device = std::getenv("EXL3_AUTOTUNE_PER_DEVICE") != nullptr;
    if (device >= 0 && device < MAX_DEVICES && cached[device] != 0)
        return cached[device];

    uint64_t h = 1469598103934665603ull;
    auto mix = [&] (uint64_t v) { h ^= v; h *= 1099511628211ull; };
    cudaDeviceProp prop {};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess)
    {
        for (const char* p = prop.name; *p; ++p) mix((unsigned char) *p);
        mix((uint64_t) prop.major);
        mix((uint64_t) prop.minor);
        mix((uint64_t) prop.multiProcessorCount);
        mix((uint64_t) prop.l2CacheSize);
    }
    else
        mix((uint64_t) device);
    if (per_device) mix((uint64_t) device);
    if (h == 0) h = 1;
    if (device >= 0 && device < MAX_DEVICES) cached[device] = h;
    return h;
}

uint64_t gemm_autotune_hash
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool c_fp32,
    int device,
    int cc,
    int max_num_sms,
    int cb,
    bool half_k
)
{
    uint64_t h = 1469598103934665603ull;
    auto mix = [&] (uint64_t v)
    {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix((uint64_t) (half_k ? 1 : 0));
    // Past 16 rows, buckets follow the multi-row tile heights (up to 128) so each is tuned separately
    mix((uint64_t) (size_m <= 16 ? roundup_pow2(size_m) : MIN(CEIL_DIVIDE(size_m, 16) * 16, 128)));
    mix((uint64_t) size_k);
    mix((uint64_t) size_n);
    mix((uint64_t) K);
    mix(c_fp32 ? 1ull : 0ull);
    mix(device_autotune_id(device));
    mix((uint64_t) cc);
    mix((uint64_t) max_num_sms);
    mix((uint64_t) cb);
    return h;
}

uint64_t mgemm_autotune_hash
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool c_fp32,
    int device,
    int cc,
    int max_num_sms,
    int cb,
    int bszm_in,
    int bszm_out,
    bool half_k
)
{
    uint64_t h = gemm_autotune_hash(size_m, size_k, size_n, K, c_fp32, device, cc, max_num_sms, cb, half_k);
    auto mix = [&] (uint64_t v)
    {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix((uint64_t) MIN(bszm_in, 24));
    mix((uint64_t) MIN(bszm_out, 24));
    return h;
}

int exl3_gemm_gr
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    int force_shape_idx,
    bool mcg,
    bool mul1,
    int force_num_sms,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    // Optional explicit backend override via EXL3_GEMM_BACKEND (testing / debugging)
    if (force_shape_idx <= 0 && force_num_sms <= 0)
    {
        if (const char* env_backend = std::getenv("EXL3_GEMM_BACKEND"); env_backend && env_backend[0])
            return exl3_gemm_run_backend_gr(env_backend, A, B, C, suh, A_had, svh, mcg, mul1, graph);
    }

    GemmSpec spec = validate_gemm_contract("exl3_gemm", A, B, C, suh, A_had, svh, mcg, mul1, false);
    const bool c_fp32 = spec.c_fp32;
    const half* suh_ptr = spec.suh_ptr;
    half* A_had_ptr = spec.A_had_ptr;
    const half* svh_ptr = spec.svh_ptr;
    const int device = spec.device;

    int num_sms = force_num_sms ? force_num_sms : DevCtx::instance().get_num_sms(device);
#if defined(USE_ROCM)
    // ROCm launches the grid-synchronizing kernels as plain kernels (coop_autotune.cuh), so a forced grid larger
    // than one block per multiprocessor would wait at the device barrier for blocks that never become resident
    if (force_num_sms) num_sms = MIN(num_sms, DevCtx::instance().get_num_sms(device));
#endif
    int cc = DevCtx::instance().get_cc(device);
    int* locks = DevCtx::instance().get_locks(device);
    // Turing allows only 64 KB of dynamic shared memory per block, so the fixed SMEM_MAX
    // request would fail the launch there. Ask for what this device actually permits.
    int smem_max = DevCtx::instance().get_smem_request(device);

    const bool half_k = spec.half_k;
    const int K = spec.K;
    const half* A_ptr = spec.A_ptr;
    const uint16_t* B_ptr = spec.B_ptr;
    void* C_ptr = spec.C_ptr;
    int size_m = spec.size_m;
    int size_k = spec.size_k;
    int size_n = spec.size_n;
    const int cb = spec.cb;

    // No rows or no output columns: nothing to compute. Empty reduction (k = 0): the product is zero
    if (spec.is_empty()) return 0;
    if (!size_k)
    {
        cuda_check(cudaMemsetAsync(C_ptr, 0, (size_t) size_m * size_n * C.element_size(), stream));
        return 0;
    }

#if defined(USE_ROCM)
    // RDNA: m = 1..8 take the multi-row fdot2 GEMV (rocm/quant/exl3_gemv_multirow_rdna.cu), in and out of graph
    // capture, ahead of every other path. Half-integer rates go as the pseudo width EXL3_HALF_BITS(K)
    if (force_shape_idx <= 0 && force_num_sms <= 0 && size_m >= 1 && size_m <= 8
        && (!half_k || exl3_rocm_half_gemv_enabled()))
    {
        if (exl3_gemv_multirow_try_launch
        (
            A_ptr, B_ptr, C_ptr, suh_ptr, (half*) A_had_ptr, svh_ptr,
            size_m, size_k, size_n, half_k ? EXL3_HALF_BITS(K) : K, cb, c_fp32, device, stream, graph
        ))
        {
            cuda_check(cudaPeekAtLastError());
            return 92;
        }
    }

    if (force_shape_idx <= 0 && force_num_sms <= 0 && mul1 && exl3_gemv_int8_enabled())
    {
        if (exl3_gemv_int8(A, B, C, suh, A_had, svh, stream, graph))
            return 0;
    }
#else
    // Explicit env-var force overrides ahead of autotuning (testing / debugging):
    //   EXL3_FP32_GEMV=2 forces the FP32-exact mul1 GEMV at m == 1
    //   EXL3_INT8_GEMV=3 forces the int8-activation mul1 GEMV at m == 1 (still gated by max_k)
    // Under default settings (EXL3_FP32_GEMV=1, EXL3_INT8_GEMV=2), both compete directly inside
    // CoopKernelAutotuner below alongside Split-K, Marlin, and exl3_gemv.
    if (force_shape_idx <= 0 && force_num_sms <= 0 && size_m == 1)
    {
        if (exl3_gemv_fp32_is_forced() &&
            exl3_gemv_fp32_try_launch(A_ptr, B_ptr, C_ptr, suh_ptr, A_had_ptr, svh_ptr,
                                      size_m, size_k, size_n, K, half_k, cb, c_fp32,
                                      device, stream, graph))
        {
            cuda_check(cudaPeekAtLastError());
            return 94;
        }
        if (mul1 && exl3_gemv_int8_is_forced() &&
            exl3_gemv_int8(A, B, C, suh, A_had, svh, stream, graph))
        {
            cuda_check(cudaPeekAtLastError());
            return 95;
        }
    }
#endif

    int block_dim;
    int shape_idx;
    fp_exl3_gemm_kernel kernel;

    void* kernelArgs[] =
    {
        (void*)& A_ptr,
        (void*)& B_ptr,
        (void*)& C_ptr,
        (void*)& size_m,
        (void*)& size_k,
        (void*)& size_n,
        (void*)& locks,
        (void*)& suh_ptr,
        (void*)& A_had_ptr,
        (void*)& svh_ptr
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

    // QTIP-style GEMV path for small m (exl3_gemv_kernel.cuh). On CUDA under default EXL3_GEMV=1,
    // it competes inside CoopKernelAutotuner below alongside Split-K and Marlin; explicit test modes
    // (EXL3_GEMV >= 2) still force it immediately ahead of the autotuner.
    if (force_shape_idx <= 0 && force_num_sms <= 0)
    {
#if defined(USE_ROCM)
        // The RDNA GEMV's eager form records no graph sites; under capture its graph form hosts them
        if (graph)
        {
            if (!half_k && exl3_gemv_graph_try_launch
            (
                A_ptr, B_ptr, C_ptr, suh_ptr, (half*) A_had_ptr, svh_ptr,
                size_m, size_k, size_n, K, cb, c_fp32, device, stream, graph
            ))
            {
                cuda_check(cudaPeekAtLastError());
                return 91;
            }
        }
        else
        {
            void* gemv_kernel = nullptr;
            if (exl3_gemv_try_launch
            (
                kernelArgs, size_m, size_k, size_n, K, half_k, cb, c_fp32,
                suh_ptr && A_had_ptr && svh_ptr,
                device, stream, &gemv_kernel, false
            ))
            {
                add_graph_args(gemv_kernel);
                cuda_check(cudaPeekAtLastError());
                return 90;
            }
        }
#else
        if (exl3_gemv_is_forced())
        {
            void* gemv_kernel = nullptr;
            if (exl3_gemv_try_launch
            (
                kernelArgs, size_m, size_k, size_n, K, half_k, cb, c_fp32,
                suh_ptr && A_had_ptr && svh_ptr,
                device, stream, &gemv_kernel, false
            ))
            {
                add_graph_args(gemv_kernel);
                cuda_check(cudaPeekAtLastError());
                return 90;
            }
        }
#endif
    }

#if defined(USE_ROCM)
    // RDNA: blocks request only the LDS the compatible shapes need rather than the whole workgroup allocation,
    // so several fit per WGP (see the grid bound in the candidate loop below)
    {
        int need = 0;
        for (int s = 1; s <= EXL3_GEMM_NUM_SHAPES; ++s)
            if (exl3_gemm_shape_compat(s, size_m, size_k, size_n, K, half_k))
                need = MAX(need, exl3_gemm_shape_smem(s, K, half_k));
        if (need > 0 && need < smem_max) smem_max = need;
    }
#endif

    bool autotune = force_shape_idx <= 0 && force_num_sms <= 0;
    if (autotune)
    {
        uint64_t autotune_key = gemm_autotune_hash(size_m, size_k, size_n, K, c_fp32, device, cc, num_sms, cb, half_k);
        {
            auto mix_key = [&] (uint64_t v) { autotune_key ^= v; autotune_key *= 1099511628211ull; };
            // Distinguish calls with/without Hadamard factors (Split-K and GEMV require them)
            uint64_t had_mask = (suh_ptr ? 1ull : 0ull) | (A_had_ptr ? 2ull : 0ull) | (svh_ptr ? 4ull : 0ull);
            mix_key(had_mask);
#if !defined(USE_ROCM)
            if (size_m == 1)
            {
                uint64_t int8_k = (mul1 && exl3_gemv_int8_enabled() && (K + (half_k ? 1 : 0) <= exl3_gemv_int8_max_k(device)))
                                ? (uint64_t) exl3_gemv_int8_mode() : 0ull;
                uint64_t fp32_k = (mul1 && !half_k && exl3_gemv_fp32_enabled()) ? 1ull : 0ull;
                mix_key((int8_k << 4) | fp32_k);
            }
#endif
        }
#if defined(USE_ROCM)
        autotune_key ^= 0x52444e4157313031ull;   // RDNA grid rules (below) tune separately
#endif

        auto launch_tuned = [&] (const CoopAutotuneLaunch& cfg)
        {
#if !defined(USE_ROCM)
            if (cfg.tag == 94)
            {
                size_t csmem = cfg.smem >= 0 ? (size_t) cfg.smem : (size_t) smem_max;
                exl3_gemv_fp32_launch_tuned
                (
                    cfg.kernel, cfg.num_sms, cfg.block_dim, csmem,
                    A_ptr, B_ptr, C_ptr, suh_ptr, A_had_ptr, svh_ptr,
                    size_k, size_n, device, stream, graph
                );
                return;
            }
            if (cfg.tag == 95 || cfg.tag == 96)
            {
                size_t csmem = cfg.smem >= 0 ? (size_t) cfg.smem : (size_t) smem_max;
                exl3_gemv_int8_launch_tuned
                (
                    cfg.kernel, cfg.num_sms, cfg.block_dim, csmem, cfg.tag, cfg.non_coop,
                    A_ptr, B_ptr, C_ptr, size_m, size_k, size_n,
                    suh_ptr, A_had_ptr, svh_ptr, device, stream, graph
                );
                return;
            }
#endif
            CoopKernelAutotuner::launch_selected(cfg, kernelArgs, smem_max, stream);
            add_graph_args(cfg.graph_handle());
        };

        CoopAutotuneLaunch tuned;
        if (CoopKernelAutotuner::lookup_locked(autotune_key, &tuned))
        {
            launch_tuned(tuned);
            cuda_check(cudaPeekAtLastError());
            return tuned.tag;
        }
        std::vector<CoopAutotuneCandidate> candidates;
        for (int candidate_shape_idx = 1; candidate_shape_idx <= EXL3_GEMM_NUM_SHAPES; ++candidate_shape_idx)
        {
            if (!exl3_gemm_shape_compat(candidate_shape_idx, size_m, size_k, size_n, K, half_k)) continue;

            fp_exl3_gemm_kernel candidate_kernel = get_gemm_kernel_ptr(K, candidate_shape_idx, c_fp32, cb, half_k);
            if (!candidate_kernel) continue;

            int tilesize_k = exl3_gemm_tilesize_k_g[candidate_shape_idx];
            int tilesize_n = exl3_gemm_tilesize_n_g[candidate_shape_idx];
            int max_slices = MAX(size_k / tilesize_k * size_n / tilesize_n, 1);
#if defined(USE_ROCM)
            // RDNA: the plain launch only needs every block resident (device barrier, EXL3_GRID_SYNC in exl3_gemm_kernel.cuh),
            // so the grid may reach the occupancy limit; multiProcessorCount counts WGPs
            int occ = 1;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, (const void*) candidate_kernel, exl3_gemm_blockdim_g[candidate_shape_idx], smem_max);
            // The occupancy API's per-target resource accounting is not reliable (gfx1150 reports more
            // blocks per WGP than its LDS holds for these kernels), and a plain launch past true
            // co-residency deadlocks the device barrier. Clamp blocks per WGP to 1 (free on gfx1100 and
            // gfx1201, where the API already returns 1 for the regular shapes); EXL3_RDNA_OCC_MAX raises
            // the clamp, 0 trusts the API
            static const int occ_clamp = [] {
                const char* e = std::getenv("EXL3_RDNA_OCC_MAX");
                return e ? atoi(e) : 1;
            }();
            static const bool debug = std::getenv("EXL3_DEBUG_AUTOTUNE") != nullptr;
            int occ_api = occ;
            if (occ_clamp > 0) occ = MIN(MAX(occ, 1), occ_clamp);
            int max_candidate_sms = MAX(MIN(max_slices, num_sms * MAX(occ, 1)), 1);
            if (debug)
                fprintf(stderr, "[exl3_gemm autotune cand] shape=%d block=%d smem=%zu occ_api=%d clamp=%d num_sms=%d -> max_sms=%d\n",
                        candidate_shape_idx, exl3_gemm_blockdim_g[candidate_shape_idx], (size_t) smem_max, occ_api, occ_clamp, num_sms, max_candidate_sms);
#else
            size_t cand_smem = (size_t) exl3_gemm_shape_smem(candidate_shape_idx, K, half_k);
            CoopKernelAutotuner::raise_smem_limit((void*) candidate_kernel, cand_smem);
            int occ = 1;
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, (const void*) candidate_kernel, exl3_gemm_blockdim_g[candidate_shape_idx], cand_smem);
            int max_candidate_sms = MAX(MIN(max_slices, num_sms * MAX(occ, 1)), 1);
#endif

            candidates.push_back
            ({
                (void*) candidate_kernel,
                exl3_gemm_blockdim_g[candidate_shape_idx],
                max_candidate_sms,
                1,
                num_sms,
                candidate_shape_idx,
                size_n / tilesize_n,
#if defined(USE_ROCM)
                -1
#else
                (int) cand_smem
#endif
            });
        }
#if !defined(USE_ROCM)
        {
            void* gemv_kernel = nullptr;
            int gemv_block_dim = 0;
            int gemv_grid = 0;
            bool gemv_is_rtc = false;
            if (exl3_gemv_get_candidate(
                size_m, size_k, size_n, K, half_k, cb, c_fp32,
                suh_ptr && A_had_ptr && svh_ptr, device,
                &gemv_kernel, &gemv_block_dim, &gemv_grid, &gemv_is_rtc))
            {
                candidates.push_back
                ({
                    gemv_kernel,
                    gemv_block_dim,
                    gemv_grid,
                    1,
                    num_sms,
                    90,
                    0,
                    0,
                    false,
                    0,
                    0,
                    true,
                    nullptr,
                    1.0f,
                    gemv_is_rtc
                });
            }
        }
        if (size_m <= 16 && (size_k % 128) == 0 && suh_ptr && svh_ptr)
        {
            int kchunks_total = size_k >> 7;
            // Size the Split-K partial-sum slot bound against the autotune bucket's max M so a
            // ksplit cached at e.g. M=9 never overflows EXL3_SLOT_FLOATS when reused at M=16.
            int m_bucket = (int) roundup_pow2(size_m);
            int max_ks_slot = (int) (EXL3_SLOT_FLOATS / ((size_t) m_bucket * (size_t) size_n));
            int max_ksplit = MAX(1, MIN(MIN(kchunks_total, max_ks_slot), 32));
            for (int sk_idx = 1; sk_idx <= EXL3_SPLITK_NUM_SHAPES; ++sk_idx)
            {
                int tn = exl3_splitk_tilesize_n[sk_idx];
                if (size_n % tn != 0) continue;
                int sk_smem = exl3_splitk_shape_smem(sk_idx, K, half_k);
                if (sk_smem > smem_max) continue;
                fp_exl3_gemm_kernel sk_kernel = get_splitk_kernel_ptr(K, sk_idx, c_fp32, cb, half_k);
                if (!sk_kernel) continue;
                int tiles_n = size_n / tn;
                if (tiles_n > MAX_TILES_C) continue;
                CoopKernelAutotuner::raise_smem_limit((void*) sk_kernel, (size_t) sk_smem);
                candidates.push_back
                ({
                    (void*) sk_kernel,
                    exl3_splitk_blockdim[sk_idx],
                    tiles_n,
                    max_ksplit,
                    num_sms,
                    EXL3_SPLITK_TAG_BASE + sk_idx,
                    tiles_n,
                    sk_smem,
                    true,
                    tiles_n,
                    max_ksplit,
                    false
                });
            }
        }
#endif
        // Keep per-candidate custom kernel_args arrays alive through CoopKernelAutotuner::select(...)
#if !defined(USE_ROCM)
        GemvFp32Candidate fp32_cand;
        void* fp32_args[10];
        if (size_m == 1 && exl3_gemv_fp32_get_candidate(
            size_m, size_k, size_n, K, half_k, cb, c_fp32,
            suh_ptr != nullptr, svh_ptr != nullptr, device, &fp32_cand))
        {
            fp32_args[0] = (void*) &A_ptr;
            fp32_args[1] = (void*) &B_ptr;
            fp32_args[2] = (void*) &C_ptr;
            fp32_args[3] = (void*) &suh_ptr;
            fp32_args[4] = (void*) &A_had_ptr;
            fp32_args[5] = (void*) &svh_ptr;
            fp32_args[6] = (void*) &fp32_cand.ws;
            fp32_args[7] = (void*) &size_k;
            fp32_args[8] = (void*) &size_n;
            fp32_args[9] = (void*) &fp32_cand.ksplit;
            candidates.push_back
            ({
                fp32_cand.kernel,
                fp32_cand.block_dim,
                fp32_cand.grid,
                1,
                num_sms,
                94,
                0,
                (int) fp32_cand.smem,
                true,
                fp32_cand.grid,
                1,
                true,
                fp32_args,
                1.0f,
                fp32_cand.is_rtc
            });
        }

        GemvInt8Candidate int8_cand;
        void* int8_args[10];
        if (size_m == 1 && exl3_gemv_int8_get_candidate(
            size_m, size_k, size_n, K, half_k, mul1, c_fp32,
            suh_ptr && A_had_ptr && svh_ptr, device, &int8_cand))
        {
            int8_args[0] = (void*) &A_ptr;
            int8_args[1] = (void*) &B_ptr;
            int8_args[2] = (void*) &C_ptr;
            int8_args[3] = (void*) &size_m;
            int8_args[4] = (void*) &size_k;
            int8_args[5] = (void*) &size_n;
            int8_args[6] = (void*) &int8_cand.ws_ptr;
            int8_args[7] = (void*) &suh_ptr;
            int8_args[8] = (void*) &A_had_ptr;
            int8_args[9] = (void*) &svh_ptr;
            // Small precision tie-breaker (1%) for lossy plain int8 so exact fp16/fp32 kernels win
            // measurement ties while faster int8 cases (e.g. Ampere) still get picked.
            candidates.push_back
            ({
                int8_cand.kernel,
                int8_cand.block_dim,
                int8_cand.grid,
                1,
                num_sms,
                int8_cand.tag,
                0,
                (int) int8_cand.smem,
                int8_cand.non_coop,
                int8_cand.grid,
                1,
                true,
                int8_args,
                int8_cand.lossy ? 1.01f : 1.0f,
                int8_cand.is_rtc
            });
        }
#endif
        TORCH_CHECK(!candidates.empty(), "exl3_gemm autotune: no compatible kernel shapes");

        CoopKernelAutotuner::register_ro_tensor(B);
        tuned = CoopKernelAutotuner::select
        (
            autotune_key,
            candidates,
            kernelArgs,
            smem_max,
            stream,
            (size_t) size_k * size_n,
            (const void*) B_ptr,
            (size_t) B.nbytes(),
            (const void*) A_ptr,
            (size_t) A.nbytes()
        );
        launch_tuned(tuned);
        cuda_check(cudaPeekAtLastError());
        return tuned.tag;
    }

#if !defined(USE_ROCM)
    if (force_shape_idx > EXL3_SPLITK_TAG_BASE && force_shape_idx <= EXL3_SPLITK_TAG_BASE + EXL3_SPLITK_NUM_SHAPES)
    {
        int sk_idx = force_shape_idx - EXL3_SPLITK_TAG_BASE;
        int tn = exl3_splitk_tilesize_n[sk_idx];
        TORCH_CHECK(size_m <= 16 && (size_k % 128) == 0 && (size_n % tn) == 0 && suh_ptr && svh_ptr,
                    "exl3_gemm: forced Split-K shape ", force_shape_idx, " requires M<=16, K%128==0, N%", tn, "==0, suh & svh");
        int sk_smem = exl3_splitk_shape_smem(sk_idx, K, half_k);
        TORCH_CHECK(sk_smem <= smem_max, "exl3_gemm: forced Split-K shape needs ", sk_smem, " B smem, device provides ", smem_max);
        fp_exl3_gemm_kernel sk_kernel = get_splitk_kernel_ptr(K, sk_idx, c_fp32, cb, half_k);
        TORCH_CHECK(sk_kernel, "exl3_gemm: no Split-K kernel for requested bitrate/codebook");
        int tiles_n = size_n / tn;
        int kchunks_total = size_k >> 7;
        int max_ks_slot = (int) (EXL3_SLOT_FLOATS / ((size_t) size_m * (size_t) size_n));
        int max_ksplit = MAX(1, MIN(MIN(kchunks_total, max_ks_slot), 32));
        int ksplit = force_num_sms > 0 ? MIN(force_num_sms, max_ksplit)
                                       : MAX(1, MIN(CEIL_DIVIDE(2 * num_sms, tiles_n), max_ksplit));
        CoopKernelAutotuner::raise_smem_limit((void*) sk_kernel, (size_t) sk_smem);
        cuda_check(cudaLaunchKernel
        (
            (void*) sk_kernel,
            dim3(tiles_n, 1, ksplit),
            dim3(exl3_splitk_blockdim[sk_idx]),
            kernelArgs,
            (size_t) sk_smem,
            stream
        ));
        add_graph_args((void*) sk_kernel);
        cuda_check(cudaPeekAtLastError());
        return force_shape_idx;
    }
#endif

    kernel = select_exl3_gemm_kernel
    (
        cc, size_m, size_k, size_n, K, c_fp32,
        force_shape_idx, &block_dim, &shape_idx,
        &num_sms, cb, half_k
    );
    if (!kernel) return 0;

    // Launch
    CoopKernelAutotuner::raise_smem_limit((void*) kernel, smem_max);
    EXL3_COOP_LAUNCH
    (
        (void*) kernel,
        num_sms,
        block_dim,
        kernelArgs,
        smem_max,
        stream
    );
    add_graph_args((void*) kernel);

    cuda_check(cudaPeekAtLastError());
    return shape_idx;
}

int exl3_gemm
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    int force_shape_idx,
    bool mcg,
    bool mul1,
    int force_num_sms
)
{
    return exl3_gemm_gr
    (
        A,
        B,
        C,
        suh,
        A_had,
        svh,
        force_shape_idx,
        mcg,
        mul1,
        force_num_sms,
        nullptr
    );
}

std::vector<std::string> exl3_gemm_list_backends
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
    GemmSpec spec = validate_gemm_contract("exl3_gemm_list_backends", A, B, C, suh, A_had, svh, mcg, mul1, false);
    std::vector<std::string> out;
    if (spec.is_empty() || spec.size_k == 0) return out;

    const int smem_max = DevCtx::instance().get_smem_request(spec.device);

    // Regular cooperative GEMM
    for (int s = 1; s <= EXL3_GEMM_NUM_SHAPES; ++s)
    {
        if (exl3_gemm_shape_compat(s, spec.size_m, spec.size_k, spec.size_n, spec.K, spec.half_k) &&
            get_gemm_kernel_ptr(spec.K, s, spec.c_fp32, spec.cb, spec.half_k) != nullptr)
        {
            out.push_back("gemm_regular");
            break;
        }
    }

#if !defined(USE_ROCM)
    // Split-K non-coop GEMM
    if (spec.size_m <= 16 && (spec.size_k % 128) == 0 && spec.suh_ptr && spec.svh_ptr)
    {
        for (int sk_idx = 1; sk_idx <= EXL3_SPLITK_NUM_SHAPES; ++sk_idx)
        {
            int tn = exl3_splitk_tilesize_n[sk_idx];
            if (spec.size_n % tn != 0) continue;
            if (exl3_splitk_shape_smem(sk_idx, spec.K, spec.half_k) > smem_max) continue;
            if (spec.size_n / tn > MAX_TILES_C) continue;
            if (get_splitk_kernel_ptr(spec.K, sk_idx, spec.c_fp32, spec.cb, spec.half_k) != nullptr)
            {
                out.push_back("splitk");
                break;
            }
        }
    }

    // QTIP-style small-m GEMV (RTC)
    if (spec.has_had() && spec.size_m <= 8 && (spec.size_k % 128) == 0 && (spec.size_n % 128) == 0)
    {
        bool k_ok = spec.half_k ? (spec.K >= 1 && spec.K <= 3 && spec.cb == 2)
                                : (spec.K >= 2 && spec.K <= 4 && (spec.K == 4 || spec.cb != 0));
        if (k_ok) out.push_back("gemv");
    }

    // FP32-exact mul1 GEMV
    if (spec.size_m == 1)
    {
        GemvFp32Candidate fp32_cand;
        if (exl3_gemv_fp32_get_candidate(
            spec.size_m, spec.size_k, spec.size_n, spec.K, spec.half_k, spec.cb, spec.c_fp32,
            spec.suh_ptr != nullptr, spec.svh_ptr != nullptr, spec.device, &fp32_cand))
        {
            out.push_back("gemv_fp32");
        }
    }
#endif

    // Fused int8-activation GEMV (RTC, CUDA & ROCm): sq (K <= 6 / half 1..3) and coop (K <= 8 / half 1..3)
    if (spec.cb == 2 && spec.has_had() && (spec.size_n % 256) == 0 && (spec.size_k % 128) == 0 &&
        DevCtx::instance().get_smem_max(spec.device) >= 80 * 1024)
    {
        if (spec.size_m <= 2 && (spec.half_k ? (spec.K >= 1 && spec.K <= 3) : (spec.K >= 1 && spec.K <= 6)))
        {
            out.push_back("gemv_int8_sq");
            out.push_back("gemv_int8_sq_res");
        }
        if (spec.half_k ? (spec.K >= 1 && spec.K <= 3) : (spec.K >= 1 && spec.K <= 8))
        {
            out.push_back("gemv_int8_coop");
            out.push_back("gemv_int8_coop_res");
        }
    }

    return out;
}

int exl3_gemm_run_backend_gr
(
    const std::string& backend,
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const c10::optional<at::Tensor>& suh,
    const c10::optional<at::Tensor>& A_had,
    const c10::optional<at::Tensor>& svh,
    bool mcg,
    bool mul1,
    Graph* graph
)
{
    if (backend == "auto")
        return exl3_gemm_gr(A, B, C, suh, A_had, svh, 0, mcg, mul1, 0, graph);

    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    GemmSpec spec = validate_gemm_contract("exl3_gemm_run_backend", A, B, C, suh, A_had, svh, mcg, mul1, false);
    if (spec.is_empty()) return 0;
    if (!spec.size_k)
    {
        cuda_check(cudaMemsetAsync(spec.C_ptr, 0, (size_t) spec.size_m * spec.size_n * C.element_size(), stream));
        return 0;
    }

    int* locks = DevCtx::instance().get_locks(spec.device);
    void* kernelArgs[] =
    {
        (void*) &spec.A_ptr,
        (void*) &spec.B_ptr,
        (void*) &spec.C_ptr,
        (void*) &spec.size_m,
        (void*) &spec.size_k,
        (void*) &spec.size_n,
        (void*) &locks,
        (void*) &spec.suh_ptr,
        (void*) &spec.A_had_ptr,
        (void*) &spec.svh_ptr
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

    if (backend == "gemm_regular")
    {
        for (int s = 1; s <= EXL3_GEMM_NUM_SHAPES; ++s)
        {
            if (exl3_gemm_shape_compat(s, spec.size_m, spec.size_k, spec.size_n, spec.K, spec.half_k) &&
                get_gemm_kernel_ptr(spec.K, s, spec.c_fp32, spec.cb, spec.half_k) != nullptr)
            {
                return exl3_gemm_gr(A, B, C, suh, A_had, svh, s, mcg, mul1, 0, graph);
            }
        }
        TORCH_CHECK(false, "exl3_gemm_run_backend: gemm_regular is not eligible for this shape");
    }

#if !defined(USE_ROCM)
    if (backend == "splitk")
    {
        int smem_max = DevCtx::instance().get_smem_request(spec.device);
        for (int sk_idx = 1; sk_idx <= EXL3_SPLITK_NUM_SHAPES; ++sk_idx)
        {
            int tn = exl3_splitk_tilesize_n[sk_idx];
            if (spec.size_n % tn != 0) continue;
            if (exl3_splitk_shape_smem(sk_idx, spec.K, spec.half_k) > smem_max) continue;
            if (spec.size_n / tn > MAX_TILES_C) continue;
            if (get_splitk_kernel_ptr(spec.K, sk_idx, spec.c_fp32, spec.cb, spec.half_k) != nullptr)
                return exl3_gemm_gr(A, B, C, suh, A_had, svh, EXL3_SPLITK_TAG_BASE + sk_idx, mcg, mul1, 0, graph);
        }
        TORCH_CHECK(false, "exl3_gemm_run_backend: splitk is not eligible for this shape");
    }

    if (backend == "gemv")
    {
        void* handle = nullptr;
        bool ok = exl3_gemv_try_launch(
            kernelArgs, spec.size_m, spec.size_k, spec.size_n, spec.K, spec.half_k, spec.cb, spec.c_fp32,
            spec.has_had(), spec.device, stream, &handle, true);
        TORCH_CHECK(ok, "exl3_gemm_run_backend: gemv is not eligible for this shape");
        add_graph_args(handle);
        cuda_check(cudaPeekAtLastError());
        return 90;
    }

    if (backend == "gemv_fp32")
    {
        bool ok = exl3_gemv_fp32_try_launch(
            spec.A_ptr, spec.B_ptr, spec.C_ptr, spec.suh_ptr, spec.A_had_ptr, spec.svh_ptr,
            spec.size_m, spec.size_k, spec.size_n, spec.K, spec.half_k, spec.cb, spec.c_fp32,
            spec.device, stream, graph);
        TORCH_CHECK(ok, "exl3_gemm_run_backend: gemv_fp32 is not eligible for this shape");
        cuda_check(cudaPeekAtLastError());
        return 94;
    }
#endif

    if (backend == "gemv_int8_sq" || backend == "gemv_int8_sq_res" ||
        backend == "gemv_int8_coop" || backend == "gemv_int8_coop_res")
    {
        bool force_coop = (backend == "gemv_int8_coop" || backend == "gemv_int8_coop_res");
        bool residual = (backend == "gemv_int8_sq_res" || backend == "gemv_int8_coop_res");
        GemvInt8Candidate cand;
        bool ok = exl3_gemv_int8_get_variant(
            spec.size_m, spec.size_k, spec.size_n, spec.K, spec.half_k, spec.cb == 2,
            spec.c_fp32, spec.has_had(), force_coop, residual, spec.device, &cand);
        TORCH_CHECK(ok, "exl3_gemm_run_backend: ", backend, " is not eligible for this shape");
        exl3_gemv_int8_launch_tuned(
            cand.kernel, cand.grid, cand.block_dim, cand.smem, cand.tag, cand.non_coop,
            spec.A_ptr, spec.B_ptr, spec.C_ptr, spec.size_m, spec.size_k, spec.size_n,
            spec.suh_ptr, spec.A_had_ptr, spec.svh_ptr, spec.device, stream, graph);
        cuda_check(cudaPeekAtLastError());
        return cand.tag;
    }

    TORCH_CHECK(false, "exl3_gemm_run_backend: unknown backend '", backend, "'");
}

int exl3_gemm_run_backend
(
    const std::string& backend,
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
    return exl3_gemm_run_backend_gr(backend, A, B, C, suh, A_had, svh, mcg, mul1, nullptr);
}

int exl3_gemm_test_graph_replay
(
    const std::string& backend,
    const at::Tensor& A0,
    const at::Tensor& B0,
    at::Tensor& C0,
    const c10::optional<at::Tensor>& suh0,
    const c10::optional<at::Tensor>& A_had0,
    const c10::optional<at::Tensor>& svh0,
    const at::Tensor& A1,
    const at::Tensor& B1,
    at::Tensor& C1,
    const c10::optional<at::Tensor>& suh1,
    const c10::optional<at::Tensor>& A_had1,
    const c10::optional<at::Tensor>& svh1,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(A0.device());
    // Warm up outside capture so RTC compilation, autotuning, and workspace init complete first
    int tag = exl3_gemm_run_backend_gr(backend, A0, B0, C0, suh0, A_had0, svh0, mcg, mul1, nullptr);
    cuda_check(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()));

    Graph g;
    g.disabled = false;
    {
        GraphCapture cap(g);
        tag = exl3_gemm_run_backend_gr(backend, A0, B0, C0, suh0, A_had0, svh0, mcg, mul1, &g);
        cap.finish();
    }

    std::vector<PPTR> params;
    params.emplace_back(GP_gemm_A, (void*) A1.data_ptr());
    params.emplace_back(GP_gemm_B_trellis, (void*) B1.data_ptr());
    params.emplace_back(GP_gemm_C, (void*) C1.data_ptr());
    if (suh1.has_value())   params.emplace_back(GP_gemm_B_suh, (void*) suh1->data_ptr());
    if (A_had1.has_value()) params.emplace_back(GP_gemm_A_had, (void*) A_had1->data_ptr());
    if (svh1.has_value())   params.emplace_back(GP_gemm_B_svh, (void*) svh1->data_ptr());
    params.emplace_back(GP_end, nullptr);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    g.launch(params, stream);
    cuda_check(cudaPeekAtLastError());
    return tag;
}

/*
EXL3 batched/multi-matrix matmul.

This is not a conventional batched A @ B. B, suh and svh are CUDA int64
tensors containing device addresses (one address per quantized matrix), rather
than the matrix data themselves. Entry q of each table describes one linear:

    B[q]   -> EXL3 trellis, logically (k / 16, n / 16, 16 * K) uint16
    suh[q] -> packed input scales/flips, logically (k / 16) float16
    svh[q] -> packed output scales/flips, logically (n / 16) float16

A is contiguous float16 [a_batches, m, k], C is contiguous float16 or
float32 [c_batches, m, n], and A_had is float16 scratch with room for every
active matrix. The kernel applies the input Hadamard transform into A_had,
performs the selected EXL3 matmul, then applies the output transform.

The active matrix/output slot j selects q = indices[j] when indices is given,
or q = j otherwise. This supports the following modes:

- Multiple inputs and outputs: A[j] @ B[q] -> C[j].
- One input, multiple outputs: when a_batches == 1, A[0] is broadcast and
  transformed separately for each selected B[q], producing C[j]. This is used
  for e.g. fused gate/up projections and MoE expert fan-out.
- Indexed matrices: indices is a contiguous int64 [*, num_indices] tensor;
  the kernel reads its first num_indices entries as q values. Negative indices
  skip that slot.
- Weighted MoE reduction: weights is a float16 tensor parallel to indices.
  Each transformed result is multiplied by weights[j], then all active C[j]
  are summed into C[0]. C therefore also serves as per-expert scratch; only
  C[0] is the reduced result.
- Expert-range filtering: with min_index >= 0, selections outside
  [min_index, max_index) are removed and retained indices are rebased by
  min_index. This allows B/suh/svh to be local pointer tables for an expert
  shard. At num_tokens == 1 the retained indices (and their weights) are
  compacted; at num_tokens > 1 out-of-range slots are instead masked to -1 in
  place, preserving the per-token slot groups the final reduction depends on
  (and, with bszm_in > 1, the slot -> input-row correspondence).

Without weights, every active C[j] is a separate output. The active slot count
is max(a_batches, c_batches), capped to num_indices when indices is present.

Limitations: k must be divisible by 16 and n by 128. Range filtering supports
at most 128 slots (the kernel's index-compaction capacity).
*/

int exl3_mgemm_gr
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const at::Tensor& suh,
    const at::Tensor& A_had,
    const at::Tensor& svh,
    const c10::optional<at::Tensor>& indices,
    const c10::optional<at::Tensor>& weights,
    float K_,
    int force_shape_idx,
    bool mcg,
    bool mul1,
    int min_index,
    int max_index,
    int force_num_sms,
    Graph* graph,
    int num_tokens,
    const c10::optional<at::Tensor>& size_n_list,
    const c10::optional<at::Tensor>& c_ptrs,
    const c10::optional<at::Tensor>& n_stride_list,
    const c10::optional<at::Tensor>& had_src_list,
    int num_had_src,
    int n_div
)
{
    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    // num_tokens > 1 with expert-range filtering (min_index >= 0) uses position-preserving
    // masking in the kernel (out-of-range slots marked -1 in place) instead of index
    // compaction, so the grouped reduction's fixed per-token slot runs stay intact

    TORCH_CHECK_DTYPE(A, kHalf);
    TORCH_CHECK_DTYPE(B, kLong);
    TORCH_CHECK_DTYPE(suh, kLong);
    TORCH_CHECK_DTYPE(svh, kLong);
    bool c_fp32 = C.dtype() == at::kFloat;
    if (!c_fp32) TORCH_CHECK_DTYPE(C, kHalf);
    TORCH_CHECK_DIM(A, 3);
    TORCH_CHECK_DIM(B, 1);
    TORCH_CHECK_DIM(suh, 1);
    TORCH_CHECK_DIM(svh, 1);
    TORCH_CHECK_DIM(C, 3);

    TORCH_CHECK_SHAPES(A, 1, C, 1, 1);
    if (!had_src_list) TORCH_CHECK_SHAPES(B, 0, suh, 0, 1);   // sliced mode: suh is per source
    TORCH_CHECK_SHAPES(B, 0, svh, 0, 1);

    int bszm_in = A.size(0);
    int bszm_out = C.size(0);

    // Per-matrix output widths/pointers (uniform-width callers pass neither): C then only
    // provides the dtype and the max width (locks/shape sizing); outputs go to c_ptrs
    const int* size_n_list_ptr = nullptr;
    void** c_list_ptr = nullptr;
    if (size_n_list)
    {
        TORCH_CHECK(c_ptrs, "exl3_mgemm: size_n_list requires c_ptrs");
        TORCH_CHECK_DTYPE(size_n_list.value(), kInt);
        TORCH_CHECK_DTYPE(c_ptrs.value(), kLong);
        TORCH_CHECK(num_tokens == 1 && min_index < 0 && !weights,
                    "exl3_mgemm: per-matrix widths incompatible with multi-token/filtering/weights");
        size_n_list_ptr = (const int*) size_n_list.value().data_ptr();
        c_list_ptr = (void**) c_ptrs.value().data_ptr();
        bszm_out = (int) c_ptrs.value().size(0);
    }
    int bszm = MAX(bszm_in, bszm_out);

    // Sliced mode: the entries are equal-width column slices of num_had_src source matrices,
    // scheduled as independent z-groups so unequal matrices (e.g. Q vs K/V) can't leave groups
    // idle. B/svh/c_ptrs entries are pre-offset to the slice's first column, size_n_list holds
    // the slice width, n_stride_list the source's full width (the row stride of B and C), and
    // had_src_list maps each slice to its source: suh and the A_had slabs are per source. The sources
    // may read different inputs: A then holds several, and had_src_list goes on past the slices with
    // the input of each source (not range-checked here: the list lives on the device)
    const int* n_stride_list_ptr = nullptr;
    const int* had_src_list_ptr = nullptr;
    if (had_src_list)
    {
        TORCH_CHECK(size_n_list && c_ptrs && n_stride_list,
                    "exl3_mgemm: sliced mode requires size_n_list, c_ptrs and n_stride_list");
        TORCH_CHECK(!indices && !weights && num_tokens == 1 && min_index < 0,
                    "exl3_mgemm: sliced mode is unfiltered and single-token");
        TORCH_CHECK_DTYPE(had_src_list.value(), kInt);
        TORCH_CHECK_DTYPE(n_stride_list.value(), kInt);
        TORCH_CHECK(had_src_list.value().size(0) >= bszm_out && n_stride_list.value().size(0) >= bszm_out,
                    "exl3_mgemm: had_src_list / n_stride_list must have one entry per slice");
        TORCH_CHECK(bszm_in == 1 || had_src_list.value().size(0) >= bszm_out + num_had_src,
                    "exl3_mgemm: sliced mode with several inputs needs the input of each source after the slices");
        TORCH_CHECK(num_had_src > 0 && suh.size(0) >= num_had_src,
                    "exl3_mgemm: sliced mode needs one suh entry per source");
        n_stride_list_ptr = (const int*) n_stride_list.value().data_ptr();
        had_src_list_ptr = (const int*) had_src_list.value().data_ptr();
    }
    else
    {
        TORCH_CHECK(!n_stride_list, "exl3_mgemm: n_stride_list requires had_src_list");
    }

    // Per-matrix widths below the max: the kernel's column tile has to divide every one of them, which the
    // caller vouches for with n_div, a width that divides them all (the widths live on the device)
    TORCH_CHECK(n_div <= 0 || (size_n_list && n_div % 128 == 0), "exl3_mgemm: n_div goes with size_n_list, in 128-column blocks");
    auto tile_divides = [&] (int shape) { return n_div <= 0 || n_div % exl3_gemm_tilesize_n_g[shape] == 0; };

    // The kernel writes one hadamard-transformed input slab PER MATRIX (A_had + j * m * k), or
    // per source in sliced mode; an undersized scratch is silent OOB corruption (found the hard way)
    int64_t had_slabs = had_src_list ? num_had_src : bszm;
    TORCH_CHECK(A_had.numel() >= had_slabs * A.size(1) * A.size(2),
                "exl3_mgemm: A_had must hold bszm * m * k elements");

    const int64_t* indices_ptr = (const int64_t*) OPTPTR(indices);
    const half* weights_ptr = (const half*) OPTPTR(weights);

    if (indices)
    {
        TORCH_CHECK_DIM(indices.value(), 2);
        int num_indices = indices.value().size(1);
        TORCH_CHECK(num_indices <= bszm_in || num_indices <= bszm_out, "mgemm: too many indices for tensor batch");
        if (bszm_in > num_indices) bszm_in = num_indices;
        if (bszm_out > num_indices) bszm_out = num_indices;
    }

    // Range filtering stages the filtered indices and weights in fixed device arrays of MAX_INDICES entries
    // (exl3_gemm_kernel.cuh), written with no bound check
    TORCH_CHECK(min_index < 0 || MAX(bszm_in, bszm_out) <= MAX_INDICES,
                "exl3_mgemm: expert-range filtering supports at most ", MAX_INDICES, " slots");

    // Slot j reads A[j] unless A is broadcast, and (without output pointers) writes C[j]. With no matrices
    // no slot runs. The weighted reduction then sums each token's slots into C[t]
    if (B.size(0))
    {
        TORCH_CHECK(bszm_in == 1 || bszm_in >= bszm_out || had_src_list,
                    "exl3_mgemm: A must hold one input, or one per slot");
        TORCH_CHECK(c_list_ptr || bszm_out >= bszm_in, "exl3_mgemm: C must hold one output per slot");
    }

    if (weights)
    {
        TORCH_CHECK_DIM(weights.value(), 2);
        TORCH_CHECK(C.size(0) >= num_tokens, "exl3_mgemm: C must hold one reduced row per token");
        // One weight per slot, and the reduction sums each token's run of slots / num_tokens slots
        int slots = MAX(bszm_in, bszm_out);
        TORCH_CHECK(weights.value().numel() >= slots, "exl3_mgemm: weights must hold one weight per slot");
        TORCH_CHECK(num_tokens < 1 || slots % num_tokens == 0, "exl3_mgemm: slots must divide evenly among num_tokens");
    }

    int size_m = A.size(1);
    int size_k = A.size(2);
    int size_n = C.size(2);

    // Device properties
    int device;
    cudaGetDevice(&device);
    int total_sms = DevCtx::instance().get_num_sms(device);
    int smem_max = DevCtx::instance().get_smem_request(device);
    int num_sms = force_num_sms ? force_num_sms : total_sms;
#if defined(USE_ROCM)
    // Plain launch with a device barrier on ROCm (see exl3_gemm_gr): never more blocks than can be resident
    num_sms = MIN(num_sms, total_sms);
#endif
    int cc = DevCtx::instance().get_cc(device);
    int* locks = DevCtx::instance().get_locks(device);

    // Dispatch
    const half* A_ptr = (const half*) A.data_ptr();
    const uintptr_t* B_ptr_ptr = (const uintptr_t*) B.data_ptr();
    void* C_ptr = (void*) C.data_ptr();
    const half* A_had_ptr = (const half*) A_had.data_ptr();
    const uintptr_t* suh_ptr_ptr = (const uintptr_t*) suh.data_ptr();
    const uintptr_t* svh_ptr_ptr = (const uintptr_t*) svh.data_ptr();

    // Select kernel. K_ is the bitrate (integer or half-integer, see bits_k.cuh)
    TORCH_CHECK(!(mcg && mul1), "Specified both mcg and mul1")
    int cb = 0;
    if (mcg) cb = 1;
    if (mul1) cb = 2;
    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    const bool half_k = bk.half;
    TORCH_CHECK(!half_k || mul1, "exl3_mgemm: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK(num_tokens >= 1, "exl3_mgemm: num_tokens must be at least 1");
    // The outputs of an empty reduction would be zero, but with indices, weights and output pointer
    // tables the set of outputs the kernel writes is only known on the device
    TORCH_CHECK(size_k > 0, "exl3_mgemm: empty reduction dimension (k = 0) is not supported");

    // No slots, rows or output columns: nothing to compute
    if (!bszm || !size_m || !size_n) return 0;

    // Empty selection or no matrices (which only negative, skipped indices could address): no products. The
    // weighted sums, one output row per token, are then zero; unweighted outputs are left alone
    if (!MAX(bszm_in, bszm_out) || !B.size(0))
    {
        if (weights)
        {
            cuda_check(cudaMemsetAsync(C_ptr, 0, (size_t) num_tokens * size_m * size_n * C.element_size(), stream));
        }
        return 0;
    }

#if defined(USE_ROCM)
    // RDNA: the plain-launch multi-matrix GEMVs (rocm/quant/exl3_gemv_multirow_rdna.cu, exl3_mgemv_rdna.cu)
    // take m = 1..8 ahead of the cooperative kernel, including sliced mode (Attention QKV, GDN QKVZ).
    if (size_m >= 1 && size_m <= 8 && force_shape_idx <= 0 && force_num_sms <= 0
        && (!half_k || exl3_rocm_half_gemv_enabled()))
    {
        if (exl3_mgemv_multirow_try_launch
        (
            A_ptr, B_ptr_ptr, C_ptr, suh_ptr_ptr, (half*) A_had_ptr, svh_ptr_ptr,
            indices_ptr, weights_ptr,
            size_m, size_k, size_n, half_k ? EXL3_HALF_BITS(K) : K, cb, c_fp32,
            bszm_in, bszm_out, min_index, max_index, num_tokens,
            size_n_list_ptr, c_list_ptr, n_stride_list_ptr, had_src_list_ptr, num_had_src,
            device, stream, graph
        ))
        {
            cuda_check(cudaPeekAtLastError());
            return 93;
        }
    }
    if (size_m == 1 && force_shape_idx <= 0 && force_num_sms <= 0 && !had_src_list && !half_k)
    {
        if (exl3_mgemv_try_launch
        (
            A_ptr, B_ptr_ptr, C_ptr, suh_ptr_ptr, (half*) A_had_ptr, svh_ptr_ptr,
            indices_ptr, weights_ptr,
            size_m, size_k, size_n, K, cb, c_fp32,
            bszm_in, bszm_out, min_index, max_index, num_tokens,
            size_n_list_ptr, c_list_ptr,
            device, stream, graph
        ))
        {
            cuda_check(cudaPeekAtLastError());
            return 0;
        }
    }
#endif

#if !defined(USE_ROCM)
    if (force_shape_idx <= 0 && force_num_sms <= 0 && min_index < 0 && num_tokens == 1 &&
        exl3_mgemm_fp32_try_launch(A_ptr, B_ptr_ptr, C_ptr, suh_ptr_ptr, svh_ptr_ptr,
                                   indices_ptr, weights_ptr, size_n_list_ptr, c_list_ptr,
                                   n_stride_list_ptr, had_src_list_ptr,
                                   size_m, size_k, size_n, bszm_in, bszm_out,
                                   K, half_k, cb, c_fp32, device, stream, graph))
    {
        cuda_check(cudaPeekAtLastError());
        return 0;
    }
#endif

    int shape_idx;
    int block_dim;
    fp_exl3_mgemm_kernel kernel;
    int concurrency;

    void* kernelArgs[] =
    {
        (void*)& A_ptr,
        (void*)& B_ptr_ptr,
        (void*)& C_ptr,
        (void*)& size_m,
        (void*)& size_k,
        (void*)& size_n,
        (void*)& locks,
        (void*)& suh_ptr_ptr,
        (void*)& A_had_ptr,
        (void*)& svh_ptr_ptr,
        (void*)& indices_ptr,
        (void*)& weights_ptr,
        (void*)& bszm_in,
        (void*)& bszm_out,
        (void*)& min_index,
        (void*)& max_index,
        (void*)& num_tokens,
        (void*)& size_n_list_ptr,
        (void*)& c_list_ptr,
        (void*)& n_stride_list_ptr,
        (void*)& had_src_list_ptr,
        (void*)& num_had_src
    };

    auto add_graph_args = [&](void* kernel_ptr)
    {
        if (graph)
        {
            graph->record_param(kernel_ptr, GP_mgemm_A, 0);
            graph->record_param(kernel_ptr, GP_mgemm_C, 2);
            graph->record_param(kernel_ptr, GP_mgemm_indices, 10);
            graph->record_param(kernel_ptr, GP_mgemm_weights, 11);
            graph->record_param(kernel_ptr, GP_end, 0);
        }
    };

    bool autotune = force_shape_idx <= 0 && force_num_sms <= 0;
    if (autotune)
    {
        uint64_t autotune_key = mgemm_autotune_hash
        (
            size_m, size_k, size_n, K, c_fp32, device, cc, total_sms, cb, bszm_in, bszm_out, half_k
        );
        if (had_src_list) autotune_key ^= 0x9e3779b97f4a7c15ull;   // sliced launches tune separately
        if (n_div > 0) autotune_key ^= 0xc2b2ae3d27d4eb4full * (uint64_t) n_div;   // as do restricted tile sets

        CoopAutotuneLaunch tuned;
        if (CoopKernelAutotuner::launch_locked(autotune_key, kernelArgs, smem_max, stream, &tuned))
        {
            add_graph_args((void*) tuned.kernel);
            cuda_check(cudaPeekAtLastError());
            return tuned.tag;
        }
        if (!graph)
        {
            std::vector<CoopAutotuneCandidate> candidates;
            for (int candidate_shape_idx = 1; candidate_shape_idx <= EXL3_GEMM_NUM_SHAPES; ++candidate_shape_idx)
            {
                if (!exl3_gemm_shape_compat(candidate_shape_idx, size_m, size_k, size_n, K, half_k)) continue;
                if (!tile_divides(candidate_shape_idx)) continue;

                fp_exl3_mgemm_kernel candidate_kernel = get_mgemm_kernel_ptr(K, candidate_shape_idx, c_fp32, cb, half_k);
                if (!candidate_kernel) continue;

                int tilesize_k = exl3_gemm_tilesize_k_g[candidate_shape_idx];
                int tilesize_n = exl3_gemm_tilesize_n_g[candidate_shape_idx];
                int max_slices = MAX(size_k / tilesize_k * size_n / tilesize_n, 1);
                int max_candidate_sms = MAX(MIN(max_slices, total_sms), 1);

                candidates.push_back
                ({
                    (void*) candidate_kernel,
                    exl3_gemm_blockdim_g[candidate_shape_idx],
                    max_candidate_sms,
                    bszm,
                    total_sms,
                    candidate_shape_idx,
                    size_n / tilesize_n
                });
            }
            TORCH_CHECK(!candidates.empty(), "exl3_mgemm autotune: no compatible kernel shapes");

            tuned = CoopKernelAutotuner::launch(autotune_key, candidates, kernelArgs, smem_max, stream, (size_t) size_k * size_n * bszm);
            add_graph_args((void*) tuned.kernel);

            // DBGI10(size_m, size_k, size_n, K, bszm_in, bszm_out, tuned.tag, tuned.block_dim, tuned.num_sms, tuned.concurrency);

            cuda_check(cudaPeekAtLastError());
            return tuned.tag;
        }
    }

    // The static choice goes by the max width: when its tile does not divide the narrower ones, the first
    // shape that fits takes its place
    int static_shape_idx = force_shape_idx;
    if (force_shape_idx <= 0 && n_div > 0)
    {
        select_exl3_mgemm_kernel
        (
            cc, size_m, size_k, size_n, K, c_fp32,
            force_shape_idx, nullptr, &static_shape_idx,
            nullptr, cb, bszm_in, bszm_out, half_k
        );
        for (int i = 1; i <= EXL3_GEMM_NUM_SHAPES && !tile_divides(static_shape_idx); ++i)
            if (tile_divides(i) && exl3_gemm_shape_compat(i, size_m, size_k, size_n, K, half_k)
                && get_mgemm_kernel_ptr(K, i, c_fp32, cb, half_k))
                static_shape_idx = i;
    }
    TORCH_CHECK(static_shape_idx <= 0 || tile_divides(static_shape_idx),
                "exl3_mgemm: no kernel shape whose column tile divides n_div = ", n_div);

    kernel = select_exl3_mgemm_kernel
    (
        cc, size_m, size_k, size_n, K, c_fp32,
        static_shape_idx, &block_dim, &shape_idx,
        &num_sms, cb, bszm_in, bszm_out, half_k
    );
    int tilesize_k = exl3_gemm_tilesize_k_g[shape_idx];
    int tilesize_n = exl3_gemm_tilesize_n_g[shape_idx];
    int tiles = MAX(size_k / tilesize_k * size_n / tilesize_n, 1);
    num_sms = tiles;
    if (num_sms * bszm > total_sms) num_sms = MAX(total_sms / bszm, 1);
    if (num_sms <= total_sms && tiles / num_sms > 48) num_sms = MIN(total_sms, num_sms * 2);
    concurrency = MIN(total_sms / num_sms, bszm);

    // DBGI10(size_m, size_k, size_n, K, bszm_in, bszm_out, shape_idx, block_dim, num_sms, concurrency);

    // Launch bigger grid if possible
    dim3 block_grid(num_sms, 1, concurrency);

    // Launch
    CoopKernelAutotuner::raise_smem_limit((void*) kernel, smem_max);

    EXL3_COOP_LAUNCH
    (
        (void*) kernel,
        block_grid,
        block_dim,
        kernelArgs,
        smem_max,
        stream
    );
    add_graph_args((void*) kernel);

    cuda_check(cudaPeekAtLastError());
    return shape_idx;
}

int exl3_mgemm
(
    const at::Tensor& A,
    const at::Tensor& B,
    at::Tensor& C,
    const at::Tensor& suh,
    const at::Tensor& A_had,
    const at::Tensor& svh,
    const c10::optional<at::Tensor>& indices,
    const c10::optional<at::Tensor>& weights,
    float K_,
    int force_shape_idx,
    uint32_t mcg_mult,
    uint32_t mul1_mult,
    int min_index,
    int max_index,
    int force_num_sms,
    int num_tokens,
    const c10::optional<at::Tensor>& size_n_list,
    const c10::optional<at::Tensor>& c_ptrs,
    const c10::optional<at::Tensor>& n_stride_list,
    const c10::optional<at::Tensor>& had_src_list,
    int num_had_src,
    int n_div
)
{
    return exl3_mgemm_gr
    (
        A,
        B,
        C,
        suh,
        A_had,
        svh,
        indices,
        weights,
        K_,
        force_shape_idx,
        mcg_mult,
        mul1_mult,
        min_index,
        max_index,
        force_num_sms,
        nullptr,
        num_tokens,
        size_n_list,
        c_ptrs,
        n_stride_list,
        had_src_list,
        num_had_src,
        n_div
    );
}
