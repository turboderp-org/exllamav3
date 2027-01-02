#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "exl3_gemm.cuh"

#include "../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../cuda_drv.h"
#include "../rtc_kernel.h"
#include "exl3_kernel_map.cuh"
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
    #include "../rocm/quant/exl3_rdna3.cuh"
    #include "../rocm/quant/exl3_mgemv_rdna.cuh"
    #include "../rocm/quant/exl3_gemv_multirow_rdna.cuh"
#endif
#include <cstdio>
#include <cstdlib>
#include <vector>

int exl3_gemm_tilesize_k_g[] = {EXL3_GEMM_TILESIZE_K};
int exl3_gemm_tilesize_n_g[] = {EXL3_GEMM_TILESIZE_N};
int exl3_gemm_blockdim_g[]   = {EXL3_GEMM_BLOCKDIM};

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
    std::string name = exl3_gpu_device_name(device);
    if (!name.empty())
    {
        for (unsigned char ch : name) mix((uint64_t) ch);
        mix((uint64_t) exl3_gpu_cc_major(device));
        mix((uint64_t) exl3_gpu_cc_minor(device));
        mix((uint64_t) exl3_gpu_sm_count(device));
        mix((uint64_t) exl3_gpu_l2_bytes(device));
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
    const Exl3DeviceGuard device_guard(A.device());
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
    if (force_num_sms) num_sms = MIN(num_sms, DevCtx::instance().get_num_sms(device));
#endif
    int cc = DevCtx::instance().get_cc(device);
    int* locks = DevCtx::instance().get_locks(device);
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

    if (spec.is_empty()) return 0;
    if (!size_k)
    {
        exl3_gpu_memset_async(C_ptr, 0, (size_t) size_m * size_n * C.element_size(), stream);
        return 0;
    }

#if defined(USE_ROCM)
    // RDNA3/RDNA4 (gfx11/gfx12): split-K small-m matmul (rocm/quant/exl3_rdna3.cpp, hipRTC) ahead of the
    // RDNA GEMVs and cooperative GEMM, in and out of graph capture. EXL3_RDNA3_GEMM=0 or other arches fall through.
    if (force_shape_idx <= 0 && force_num_sms <= 0 &&
        exl3_rdna3_gemm(A_ptr, B_ptr, C_ptr, size_m, size_k, size_n, K, half_k, cb, c_fp32, suh_ptr, svh_ptr,
                        device, stream, graph))
    {
        return 94;
    }

    if (force_shape_idx <= 0 && force_num_sms <= 0 && size_m >= 1 && size_m <= 8
        && (!half_k || exl3_rocm_half_gemv_enabled()))
    {
        if (exl3_gemv_multirow_try_launch
        (
            A_ptr, B_ptr, C_ptr, suh_ptr, (half*) A_had_ptr, svh_ptr,
            size_m, size_k, size_n, half_k ? EXL3_HALF_BITS(K) : K, cb, c_fp32, device, stream, graph
        ))
        {
            return 92;
        }
    }

    if (force_shape_idx <= 0 && force_num_sms <= 0 && mul1 && exl3_gemv_int8_enabled())
    {
        if (exl3_gemv_int8(A, B, C, suh, A_had, svh, stream, graph))
            return 0;
    }
#else
    if (force_shape_idx <= 0 && force_num_sms <= 0 && size_m == 1)
    {
        if (exl3_gemv_fp32_is_forced() &&
            exl3_gemv_fp32_try_launch(A_ptr, B_ptr, C_ptr, suh_ptr, A_had_ptr, svh_ptr,
                                      size_m, size_k, size_n, K, half_k, cb, c_fp32,
                                      device, stream, graph))
        {
            return 94;
        }
        if (mul1 && exl3_gemv_int8_is_forced() &&
            exl3_gemv_int8(A, B, C, suh, A_had, svh, stream, graph))
        {
            return 95;
        }
    }
#endif

    int block_dim;
    int shape_idx;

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

    if (force_shape_idx <= 0 && force_num_sms <= 0)
    {
#if defined(USE_ROCM)
        if (graph)
        {
            if (!half_k && exl3_gemv_graph_try_launch
            (
                A_ptr, B_ptr, C_ptr, suh_ptr, (half*) A_had_ptr, svh_ptr,
                size_m, size_k, size_n, K, cb, c_fp32, device, stream, graph
            ))
            {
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
                return 90;
            }
        }
#endif
    }

#if defined(USE_ROCM)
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
        autotune_key ^= 0x52444e4157313031ull;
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
            return tuned.tag;
        }
        std::vector<CoopAutotuneCandidate> candidates;
        for (int candidate_shape_idx = 1; candidate_shape_idx <= EXL3_GEMM_NUM_SHAPES; ++candidate_shape_idx)
        {
            if (!exl3_gemm_shape_compat(candidate_shape_idx, size_m, size_k, size_n, K, half_k)) continue;

            const RTCKernel* candidate_kernel = get_gemm_kernel_ptr(device, K, candidate_shape_idx, c_fp32, cb, half_k);
            if (!candidate_kernel) continue;

            int tilesize_k = exl3_gemm_tilesize_k_g[candidate_shape_idx];
            int tilesize_n = exl3_gemm_tilesize_n_g[candidate_shape_idx];
            int max_slices = MAX(size_k / tilesize_k * size_n / tilesize_n, 1);
#if defined(USE_ROCM)
            int occ = candidate_kernel->max_active_blocks_per_sm(smem_max);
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
            CoopKernelAutotuner::raise_smem_limit((void*) candidate_kernel, cand_smem, true);
            int occ = candidate_kernel->max_active_blocks_per_sm((int) cand_smem);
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
                -1,
#else
                (int) cand_smem,
#endif
                false,
                0,
                0,
                false,
                nullptr,
                1.0f,
                true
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
            int m_bucket = (int) roundup_pow2(size_m);
            int max_ks_slot = (int) (EXL3_SLOT_FLOATS / ((size_t) m_bucket * (size_t) size_n));
            int max_ksplit = MAX(1, MIN(MIN(kchunks_total, max_ks_slot), 32));
            for (int sk_idx = 1; sk_idx <= EXL3_SPLITK_NUM_SHAPES; ++sk_idx)
            {
                int tn = exl3_splitk_tilesize_n[sk_idx];
                if (size_n % tn != 0) continue;
                int sk_smem = exl3_splitk_shape_smem(sk_idx, K, half_k);
                if (sk_smem > smem_max) continue;
                const RTCKernel* sk_kernel = get_splitk_kernel_ptr(device, K, sk_idx, c_fp32, cb, half_k);
                if (!sk_kernel) continue;
                int tiles_n = size_n / tn;
                if (tiles_n > MAX_TILES_C) continue;
                CoopKernelAutotuner::raise_smem_limit((void*) sk_kernel, (size_t) sk_smem, true);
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
                    false,
                    nullptr,
                    1.0f,
                    true
                });
            }
        }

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
        const RTCKernel* sk_kernel = get_splitk_kernel_ptr(device, K, sk_idx, c_fp32, cb, half_k);
        TORCH_CHECK(sk_kernel, "exl3_gemm: no Split-K kernel for requested bitrate/codebook");
        int tiles_n = size_n / tn;
        int kchunks_total = size_k >> 7;
        int max_ks_slot = (int) (EXL3_SLOT_FLOATS / ((size_t) size_m * (size_t) size_n));
        int max_ksplit = MAX(1, MIN(MIN(kchunks_total, max_ks_slot), 32));
        int ksplit = force_num_sms > 0 ? MIN(force_num_sms, max_ksplit)
                                       : MAX(1, MIN(CEIL_DIVIDE(2 * num_sms, tiles_n), max_ksplit));
        sk_kernel->set_max_dynamic_smem((size_t) sk_smem);
        sk_kernel->launch(tiles_n, 1, ksplit, kernelArgs, stream, sk_smem);
        add_graph_args(sk_kernel->handle());
        return force_shape_idx;
    }
#endif

    const RTCKernel* kernel = select_exl3_gemm_kernel
    (
        device, cc, size_m, size_k, size_n, K, c_fp32,
        force_shape_idx, &block_dim, &shape_idx,
        &num_sms, cb, half_k
    );
    if (!kernel) return 0;

#if defined(USE_ROCM)
    int launch_smem = smem_max;
#else
    int launch_smem = kernel->shared_bytes;
#endif
    kernel->set_max_dynamic_smem((size_t) launch_smem);
    kernel->launch_cooperative(num_sms, 1, 1, kernelArgs, stream, launch_smem);
    add_graph_args(kernel->handle());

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
    const Exl3DeviceGuard device_guard(A.device());
    GemmSpec spec = validate_gemm_contract("exl3_gemm_list_backends", A, B, C, suh, A_had, svh, mcg, mul1, false);
    std::vector<std::string> out;
    if (spec.is_empty() || spec.size_k == 0) return out;

    const int smem_max = DevCtx::instance().get_smem_request(spec.device);
    const bool rate_ok = exl3_gemm_rate_supported(spec.K, spec.cb, spec.half_k);

    if (rate_ok)
    {
        for (int s = 1; s <= EXL3_GEMM_NUM_SHAPES; ++s)
        {
            if (exl3_gemm_shape_compat(s, spec.size_m, spec.size_k, spec.size_n, spec.K, spec.half_k))
            {
                out.push_back("gemm_regular");
                break;
            }
        }
    }

#if defined(USE_ROCM)
    if (exl3_rdna3_enabled(spec.device) && spec.suh_ptr && spec.svh_ptr &&
        (spec.size_k % 128) == 0 && (spec.size_n % 128) == 0 &&
        (spec.half_k ? (spec.K >= 1 && spec.K <= 3 && spec.cb == 2) : (spec.K >= 1 && spec.K <= 8)))
    {
        out.push_back("rdna3");
    }
#else
    if (rate_ok && spec.size_m <= 16 && (spec.size_k % 128) == 0 && spec.suh_ptr && spec.svh_ptr)
    {
        for (int sk_idx = 1; sk_idx <= EXL3_SPLITK_NUM_SHAPES; ++sk_idx)
        {
            int tn = exl3_splitk_tilesize_n[sk_idx];
            if (spec.size_n % tn != 0) continue;
            if (exl3_splitk_shape_smem(sk_idx, spec.K, spec.half_k) > smem_max) continue;
            if (spec.size_n / tn > MAX_TILES_C) continue;
            out.push_back("splitk");
            break;
        }
    }

    if (spec.has_had() && spec.size_m <= 8 && (spec.size_k % 128) == 0 && (spec.size_n % 128) == 0)
    {
        bool k_ok = spec.half_k ? (spec.K >= 1 && spec.K <= 3 && spec.cb == 2)
                                : (spec.K >= 2 && spec.K <= 4 && (spec.K == 4 || spec.cb != 0));
        if (k_ok) out.push_back("gemv");
    }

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

    const Exl3DeviceGuard device_guard(A.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    GemmSpec spec = validate_gemm_contract("exl3_gemm_run_backend", A, B, C, suh, A_had, svh, mcg, mul1, false);
    if (spec.is_empty()) return 0;
    if (!spec.size_k)
    {
        exl3_gpu_memset_async(spec.C_ptr, 0, (size_t) spec.size_m * spec.size_n * C.element_size(), stream);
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

    const bool rate_ok = exl3_gemm_rate_supported(spec.K, spec.cb, spec.half_k);

    if (backend == "gemm_regular")
    {
        if (rate_ok)
        {
            for (int s = 1; s <= EXL3_GEMM_NUM_SHAPES; ++s)
            {
                if (exl3_gemm_shape_compat(s, spec.size_m, spec.size_k, spec.size_n, spec.K, spec.half_k))
                    return exl3_gemm_gr(A, B, C, suh, A_had, svh, s, mcg, mul1, 0, graph);
            }
        }
        TORCH_CHECK(false, "exl3_gemm_run_backend: gemm_regular is not eligible for this shape");
    }

#if defined(USE_ROCM)
    if (backend == "rdna3")
    {
        bool ok = exl3_rdna3_gemm(
            spec.A_ptr, spec.B_ptr, spec.C_ptr, spec.size_m, spec.size_k, spec.size_n,
            spec.K, spec.half_k, spec.cb, spec.c_fp32, spec.suh_ptr, spec.svh_ptr,
            spec.device, stream, graph);
        TORCH_CHECK(ok, "exl3_gemm_run_backend: rdna3 is not eligible for this shape");
        return 94;
    }
#else
    if (backend == "splitk")
    {
        if (rate_ok)
        {
            int smem_max = DevCtx::instance().get_smem_request(spec.device);
            for (int sk_idx = 1; sk_idx <= EXL3_SPLITK_NUM_SHAPES; ++sk_idx)
            {
                int tn = exl3_splitk_tilesize_n[sk_idx];
                if (spec.size_n % tn != 0) continue;
                if (exl3_splitk_shape_smem(sk_idx, spec.K, spec.half_k) > smem_max) continue;
                if (spec.size_n / tn > MAX_TILES_C) continue;
                return exl3_gemm_gr(A, B, C, suh, A_had, svh, EXL3_SPLITK_TAG_BASE + sk_idx, mcg, mul1, 0, graph);
            }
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
        return 90;
    }

    if (backend == "gemv_fp32")
    {
        bool ok = exl3_gemv_fp32_try_launch(
            spec.A_ptr, spec.B_ptr, spec.C_ptr, spec.suh_ptr, spec.A_had_ptr, spec.svh_ptr,
            spec.size_m, spec.size_k, spec.size_n, spec.K, spec.half_k, spec.cb, spec.c_fp32,
            spec.device, stream, graph);
        TORCH_CHECK(ok, "exl3_gemm_run_backend: gemv_fp32 is not eligible for this shape");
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
    const Exl3DeviceGuard device_guard(A0.device());
    int tag = exl3_gemm_run_backend_gr(backend, A0, B0, C0, suh0, A_had0, svh0, mcg, mul1, nullptr);
    exl3_gpu_stream_sync(at::cuda::getCurrentCUDAStream().stream());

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
    return tag;
}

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
    const Exl3DeviceGuard device_guard(A.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(A, kHalf);
    TORCH_CHECK_DTYPE(A_had, kHalf);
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
    if (!had_src_list) TORCH_CHECK_SHAPES(B, 0, suh, 0, 1);
    TORCH_CHECK_SHAPES(B, 0, svh, 0, 1);

    int bszm_in = A.size(0);
    int bszm_out = C.size(0);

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

    TORCH_CHECK(n_div <= 0 || (size_n_list && n_div % 128 == 0),
                "exl3_mgemm: n_div goes with size_n_list, in 128-column blocks");
    auto tile_divides = [&] (int shape) { return n_div <= 0 || n_div % exl3_gemm_tilesize_n_g[shape] == 0; };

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

    TORCH_CHECK(min_index < 0 || MAX(bszm_in, bszm_out) <= MAX_INDICES,
                "exl3_mgemm: expert-range filtering supports at most ", MAX_INDICES, " slots");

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
        int slots = MAX(bszm_in, bszm_out);
        TORCH_CHECK(weights.value().numel() >= slots, "exl3_mgemm: weights must hold one weight per slot");
        TORCH_CHECK(num_tokens < 1 || slots % num_tokens == 0, "exl3_mgemm: slots must divide evenly among num_tokens");
    }

    int size_m = A.size(1);
    int size_k = A.size(2);
    int size_n = C.size(2);

    int device = exl3_gpu_current_device();
    int total_sms = DevCtx::instance().get_num_sms(device);
    int smem_max = DevCtx::instance().get_smem_request(device);
    int num_sms = force_num_sms ? force_num_sms : total_sms;
#if defined(USE_ROCM)
    num_sms = MIN(num_sms, total_sms);
#endif
    int cc = DevCtx::instance().get_cc(device);
    int* locks = DevCtx::instance().get_locks(device);

    const half* A_ptr = (const half*) A.data_ptr();
    const uintptr_t* B_ptr_ptr = (const uintptr_t*) B.data_ptr();
    void* C_ptr = (void*) C.data_ptr();
    const half* A_had_ptr = (const half*) A_had.data_ptr();
    const uintptr_t* suh_ptr_ptr = (const uintptr_t*) suh.data_ptr();
    const uintptr_t* svh_ptr_ptr = (const uintptr_t*) svh.data_ptr();

    TORCH_CHECK(!(mcg && mul1), "Specified both mcg and mul1")
    int cb = 0;
    if (mcg) cb = 1;
    if (mul1) cb = 2;
    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    const bool half_k = bk.half;
    TORCH_CHECK(!half_k || mul1, "exl3_mgemm: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK(num_tokens >= 1, "exl3_mgemm: num_tokens must be at least 1");
    TORCH_CHECK(size_k > 0, "exl3_mgemm: empty reduction dimension (k = 0) is not supported");

    if (!bszm || !size_m || !size_n) return 0;

    if (!MAX(bszm_in, bszm_out) || !B.size(0))
    {
        if (weights)
            exl3_gpu_memset_async(C_ptr, 0, (size_t) num_tokens * size_m * size_n * C.element_size(), stream);
        return 0;
    }

#if defined(USE_ROCM)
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
        return 0;
    }
#endif

    int shape_idx;
    int block_dim;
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
        if (had_src_list) autotune_key ^= 0x9e3779b97f4a7c15ull;
        if (n_div > 0) autotune_key ^= 0xc2b2ae3d27d4eb4full * (uint64_t) n_div;

        CoopAutotuneLaunch tuned;
        if (CoopKernelAutotuner::launch_locked(autotune_key, kernelArgs, smem_max, stream, &tuned))
        {
            add_graph_args(tuned.graph_handle());
            return tuned.tag;
        }
        if (!graph)
        {
            std::vector<CoopAutotuneCandidate> candidates;
            for (int candidate_shape_idx = 1; candidate_shape_idx <= EXL3_GEMM_NUM_SHAPES; ++candidate_shape_idx)
            {
                if (!exl3_gemm_shape_compat(candidate_shape_idx, size_m, size_k, size_n, K, half_k)) continue;
                if (!tile_divides(candidate_shape_idx)) continue;

                const RTCKernel* candidate_kernel = get_mgemm_kernel_ptr(device, K, candidate_shape_idx, c_fp32, cb, half_k);
                if (!candidate_kernel) continue;

                int tilesize_k = exl3_gemm_tilesize_k_g[candidate_shape_idx];
                int tilesize_n = exl3_gemm_tilesize_n_g[candidate_shape_idx];
                int max_slices = MAX(size_k / tilesize_k * size_n / tilesize_n, 1);
                int max_candidate_sms = MAX(MIN(max_slices, total_sms), 1);

#if !defined(USE_ROCM)
                int cand_smem = candidate_kernel->shared_bytes;
#endif
                candidates.push_back
                ({
                    (void*) candidate_kernel,
                    exl3_gemm_blockdim_g[candidate_shape_idx],
                    max_candidate_sms,
                    bszm,
                    total_sms,
                    candidate_shape_idx,
                    size_n / tilesize_n,
#if defined(USE_ROCM)
                    -1,
#else
                    cand_smem,
#endif
                    false,
                    0,
                    0,
                    false,
                    nullptr,
                    1.0f,
                    true
                });
            }
            TORCH_CHECK(!candidates.empty(), "exl3_mgemm autotune: no compatible kernel shapes");

            tuned = CoopKernelAutotuner::launch(autotune_key, candidates, kernelArgs, smem_max, stream, (size_t) size_k * size_n * bszm);
            add_graph_args(tuned.graph_handle());

            return tuned.tag;
        }
    }

    int static_shape_idx = force_shape_idx;
    if (force_shape_idx <= 0 && n_div > 0)
    {
        select_exl3_mgemm_kernel
        (
            device, cc, size_m, size_k, size_n, K, c_fp32,
            force_shape_idx, nullptr, &static_shape_idx,
            nullptr, cb, bszm_in, bszm_out, half_k
        );
        for (int i = 1; i <= EXL3_GEMM_NUM_SHAPES && !tile_divides(static_shape_idx); ++i)
            if (tile_divides(i) && exl3_gemm_shape_compat(i, size_m, size_k, size_n, K, half_k)
                && exl3_gemm_rate_supported(K, cb, half_k))
                static_shape_idx = i;
    }
    TORCH_CHECK(static_shape_idx <= 0 || tile_divides(static_shape_idx),
                "exl3_mgemm: no kernel shape whose column tile divides n_div = ", n_div);

    const RTCKernel* kernel = select_exl3_mgemm_kernel
    (
        device, cc, size_m, size_k, size_n, K, c_fp32,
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

#if defined(USE_ROCM)
    int launch_smem = smem_max;
#else
    int launch_smem = kernel->shared_bytes;
#endif
    kernel->set_max_dynamic_smem((size_t) launch_smem);
    kernel->launch_cooperative(num_sms, 1, concurrency, kernelArgs, stream, launch_smem);
    add_graph_args(kernel->handle());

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
