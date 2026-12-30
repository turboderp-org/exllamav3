#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include "exl3_gemv_fp32.cuh"
#include "coop_autotune.cuh"
#include "exl3_devctx.cuh"
#include "bits_k.cuh"
#include "../util.h"
#include "../rtc_kernel.h"
#include "../rtc_headers/rtc_moe_fp32_args.cuh"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

static int _exl3_gemv_fp32_mode = -1;

static int exl3_gemv_fp32_mode()
{
    if (_exl3_gemv_fp32_mode < 0)
    {
        const char* e = std::getenv("EXL3_FP32_GEMV");
        _exl3_gemv_fp32_mode = e ? atoi(e) : 1;
    }
    return _exl3_gemv_fp32_mode;
}

bool exl3_gemv_fp32_enabled()
{
    return exl3_gemv_fp32_mode() != 0;
}

bool exl3_gemv_fp32_is_forced()
{
    return exl3_gemv_fp32_mode() >= 2;
}

bool exl3_gemv_fp32_first(int device, int K, int size_k, int size_n)
{
    const int mode = exl3_gemv_fp32_mode();
    if (mode != 1) return mode >= 2;
    const int cc = DevCtx::instance().get_cc(device);
    const int64_t elems = (int64_t) size_k * size_n;
    const int64_t small = (int64_t) 13 << 20;
    const int64_t medium = (int64_t) 38 << 20;
    if (cc == CC_AMPERE) return K >= 4 || elems <= small;
    if (cc == CC_ADA) return K >= 2 || elems <= medium;
    if (cc == CC_BLACKWELL) return K >= 3 || (K == 2 ? size_n <= 8192 : elems <= medium);
    return false;
}

namespace exl3_gemv_fp32_ns {

constexpr int THREADS = 128;
constexpr int D_PIPE = 4;
constexpr int MAX_KC_PER_SLICE = 64;
constexpr int PREF_KC_PER_SLICE = 16;
constexpr int COUNTERS_CAP = 8192;
constexpr size_t WS_WORDS = WORKSPACE_SIZE / sizeof(int);
constexpr size_t PARTIALS_CAP = WS_WORDS - COUNTERS_CAP;

static const RTCKernel* get_rtc_kernel
(
    int device,
    int kind,
    int K,
    int M,
    bool c_fp32,
    bool fuse_conv
)
{
    static const char* entry_names[] = {
        "exl3_gemv_fp32_rtc",
        "exl3_mgemm_fp32_rtc",
        "exl3_moe_coop_fp32_a_rtc",
        "exl3_moe_coop_fp32_b_rtc",
    };
    std::string key = "exl3_gemv_fp32:kind" + std::to_string(kind)
                    + ":k" + std::to_string(K)
                    + ":m" + std::to_string(M)
                    + ":f" + std::to_string(c_fp32 ? 1 : 0)
                    + ":c" + std::to_string(fuse_conv ? 1 : 0);

    std::vector<std::pair<std::string, std::string>> defines = {
        {"KERNEL_KIND", std::to_string(kind)},
        {"BITS", std::to_string(K)},
        {"M_ROWS", std::to_string(M)},
        {"C_FP32", c_fp32 ? "1" : "0"},
        {"FUSE_CONV", fuse_conv ? "1" : "0"},
    };
    std::vector<std::string> options = {"--use_fast_math"};

    auto k = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_gemv_fp32.cuh"},
        entry_names[kind],
        defines,
        options,
        THREADS, 1, 1,
        0
    );
    return k.get();
}

static const RTCKernel* select_gemv_fp32_kernel(int device, int K, int M, bool c_fp32)
{
    if (K < 1 || K > 8) return nullptr;
    if (M < 1 || M > 4) return nullptr;
    if (M > 1 && K < 5) return nullptr;
    return get_rtc_kernel(device, 0, K, M, c_fp32, false);
}

static const RTCKernel* select_mgemm_fp32_kernel(int device, int K, int M, bool c_fp32)
{
    if (K < 1 || K > 8) return nullptr;
    if (M < 1 || M > 4) return nullptr;
    if (M > 1 && K < 5) return nullptr;
    return get_rtc_kernel(device, 1, K, M, c_fp32, false);
}

static const RTCKernel* select_mgemm_fp32_conv1d_kernel(int device, int K, int M)
{
    if (K < 1 || K > 8) return nullptr;
    if (M < 1 || M > 4) return nullptr;
    if (M > 1 && K < 5) return nullptr;
    return get_rtc_kernel(device, 1, K, M, true, true);
}

static const RTCKernel* select_moe_a_fp32_kernel(int device, int K)
{
    if (K < 5 || K > 8) return nullptr;
    return get_rtc_kernel(device, 2, K, 1, true, false);
}

static const RTCKernel* select_moe_b_fp32_kernel(int device, int K)
{
    if (K < 5 || K > 8) return nullptr;
    return get_rtc_kernel(device, 3, K, 1, true, false);
}

static int* fp32_ws[MAX_DEVICES] = {};
static std::map<std::pair<const RTCKernel*, size_t>, int> fp32_occ_cache[MAX_DEVICES];

static int* get_ws(int device)
{
    if (!fp32_ws[device])
    {
        cuda_check(cudaMalloc(&fp32_ws[device], WS_WORDS * sizeof(int)));
        cuda_check(cudaMemset(fp32_ws[device], 0, WS_WORDS * sizeof(int)));
    }
    return fp32_ws[device];
}

static int get_occ_blocks(int device, const RTCKernel* fn, size_t smem)
{
    auto key = std::make_pair(fn, smem);
    auto it = fp32_occ_cache[device].find(key);
    if (it != fp32_occ_cache[device].end()) return it->second;
    int occ = std::max(fn->max_active_blocks_per_sm((int) smem), 1);
    fp32_occ_cache[device][key] = occ;
    return occ;
}

static size_t gemv_fp32_smem(int max_kc, int K, int M = 1)
{
    const size_t sh_extra_bytes = (K <= 4)
        ? (size_t) 256 * sizeof(float)
        : (size_t) 4 * D_PIPE * (2 * 8 * K) * sizeof(uint32_t);
    return (size_t) M * max_kc * 128 * sizeof(float) + sh_extra_bytes;
}

static int pick_ksplit_chunks(int kchunks, int nb128, int target_blocks, size_t max_ks_ws, int M = 1)
{
    const int max_kc_lim = MAX_KC_PER_SLICE / M;
    const int min_ks = CEIL_DIVIDE(kchunks, max_kc_lim);
    int max_ks = std::min(kchunks, (int) std::min(max_ks_ws, (size_t) 32));
    if (max_ks < min_ks) return 0;

    if (nb128 >= target_blocks && min_ks == 1) return 1;

    int ks_want = CEIL_DIVIDE(target_blocks, std::max(nb128, 1));
    ks_want = std::max(min_ks, std::min(ks_want, max_ks));
    int max_kc = CEIL_DIVIDE(kchunks, ks_want);
    int ks = CEIL_DIVIDE(kchunks, max_kc);
    return std::max(min_ks, std::min(ks, max_ks));
}

static int pick_ksplit_wave(int device, const RTCKernel* fn, int kchunks, int nb128, int K, int num_sms, size_t max_ks_ws, int M = 1)
{
    const int max_kc_lim = MAX_KC_PER_SLICE / M;
    const int pref_kc_lim = std::max(1, PREF_KC_PER_SLICE / M);
    const int min_ks = CEIL_DIVIDE(kchunks, max_kc_lim);
    const int max_ks = std::min(kchunks, (int) std::min(max_ks_ws, (size_t) 32));
    if (max_ks < min_ks) return 0;

    const int ks0 = pick_ksplit_chunks(kchunks, nb128, 3 * num_sms, max_ks_ws, M);
    if (ks0 <= 0) return 0;

    const int max_kc0 = CEIL_DIVIDE(kchunks, ks0);
    const int cap0 = get_occ_blocks(device, fn, gemv_fp32_smem(max_kc0, K, M)) * num_sms;
    const int grid0 = nb128 * ks0;

    if (grid0 <= cap0)
    {
        if (max_kc0 > pref_kc_lim)
        {
            const int pref_want = std::min(CEIL_DIVIDE(kchunks, pref_kc_lim), max_ks);
            const int pref_kc = CEIL_DIVIDE(kchunks, pref_want);
            const int pref_ks = std::max(min_ks, std::min(CEIL_DIVIDE(kchunks, pref_kc), max_ks));
            const int cap_p = get_occ_blocks(device, fn, gemv_fp32_smem(pref_kc, K, M)) * num_sms;
            if (pref_ks > ks0 && nb128 * pref_ks <= cap_p)
                return pref_ks;
        }
        return ks0;
    }

    int best_ks = ks0;
    int best_waves = CEIL_DIVIDE(grid0, cap0);
    float best_score = ((float) grid0 / (float) (best_waves * cap0))
                     * ((float) kchunks / (float) (ks0 * max_kc0));

    const int hi_ks = std::min(max_ks, std::max(ks0 * 3, CEIL_DIVIDE(kchunks, pref_kc_lim)));
    int last_ks = ks0;
    for (int cand = ks0 + 1; cand <= hi_ks; ++cand)
    {
        const int mc = CEIL_DIVIDE(kchunks, cand);
        const int ks = CEIL_DIVIDE(kchunks, mc);
        if (ks <= last_ks || ks > max_ks) continue;
        last_ks = ks;

        const int cap = get_occ_blocks(device, fn, gemv_fp32_smem(mc, K, M)) * num_sms;
        const int grid = nb128 * ks;
        const int waves = CEIL_DIVIDE(grid, cap);
        const float eff = (float) grid / (float) (waves * cap);
        const float k_eff = (float) kchunks / (float) (ks * mc);
        const float score = eff * k_eff;

        if ((waves == 1 && best_waves > 1) ||
            ((waves == 1) == (best_waves == 1) && score > best_score + 0.05f))
        {
            best_ks = ks;
            best_waves = waves;
            best_score = score;
        }
    }
    return best_ks;
}

}  // namespace exl3_gemv_fp32_ns

bool exl3_gemv_fp32_get_candidate
(
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    bool has_suh,
    bool has_svh,
    int device,
    GemvFp32Candidate* out
)
{
    using namespace exl3_gemv_fp32_ns;
    if (size_m != 1 || cb != 2 || half_k || K < 1 || K > 8) return false;
    if (!has_suh || !has_svh) return false;
    if ((size_k % 128) != 0 || (size_n % 128) != 0) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const int nb128 = size_n >> 7;
    const int kchunks = size_k >> 7;
    if (nb128 <= 0 || kchunks <= 0 || nb128 > COUNTERS_CAP) return false;

    const RTCKernel* fn = select_gemv_fp32_kernel(device, K, 1, c_fp32);
    if (!fn) return false;

    const int num_sms = DevCtx::instance().get_num_sms(device);
    const size_t max_ks_ws = PARTIALS_CAP / (size_t) size_n;
    const int ksplit = pick_ksplit_wave(device, fn, kchunks, nb128, K, num_sms, max_ks_ws, 1);
    if (ksplit <= 0) return false;

    const int max_kc = CEIL_DIVIDE(kchunks, ksplit);
    const size_t smem = gemv_fp32_smem(max_kc, K, 1);
    fn->set_max_dynamic_smem(smem);

    if (out)
    {
        out->kernel = (void*) fn;
        out->grid = nb128 * ksplit;
        out->block_dim = THREADS;
        out->smem = smem;
        out->ws = get_ws(device);
        out->ksplit = ksplit;
        out->is_rtc = true;
    }
    return true;
}

void exl3_gemv_fp32_launch_tuned
(
    void* kernel,
    int grid,
    int block_dim,
    size_t smem,
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int size_k,
    int size_n,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    using namespace exl3_gemv_fp32_ns;
    (void) block_dim;
    int* ws = get_ws(device);
    int nb128 = size_n >> 7;
    int ksplit = MAX(1, grid / nb128);
    const RTCKernel* k = static_cast<const RTCKernel*>(kernel);
    k->set_max_dynamic_smem(smem);
    void* args[] =
    {
        (void*) &A_ptr,
        (void*) &B_ptr,
        (void*) &C_ptr,
        (void*) &suh_ptr,
        (void*) &A_had_ptr,
        (void*) &svh_ptr,
        (void*) &ws,
        (void*) &size_k,
        (void*) &size_n,
        (void*) &ksplit
    };
    k->launch(grid, 1, 1, args, stream, (int) smem);

    if (graph)
    {
        void* handle = k->handle();
        graph->record_param(handle, GP_gemm_A, 0);
        graph->record_param(handle, GP_gemm_B_trellis, 1);
        graph->record_param(handle, GP_gemm_C, 2);
        graph->record_param(handle, GP_gemm_B_suh, 3);
        graph->record_param(handle, GP_gemm_A_had, 4);
        graph->record_param(handle, GP_gemm_B_svh, 5);
        graph->record_param(handle, GP_end, 0);
    }
}

bool exl3_gemv_fp32_try_launch
(
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    using namespace exl3_gemv_fp32_ns;
    if (size_m < 1 || size_m > 4 || cb != 2 || half_k || K < 1 || K > 8) return false;
    if (size_m > 1 && K < 5) return false;
    if (!suh_ptr || !svh_ptr) return false;
    if ((size_k % 128) != 0 || (size_n % 128) != 0) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const int nb128 = size_n >> 7;
    const int kchunks = size_k >> 7;
    if (nb128 <= 0 || kchunks <= 0 || nb128 > COUNTERS_CAP) return false;

    const RTCKernel* fn = select_gemv_fp32_kernel(device, K, size_m, c_fp32);
    if (!fn) return false;

    const int num_sms = DevCtx::instance().get_num_sms(device);
    const size_t max_ks_ws = PARTIALS_CAP / ((size_t) size_m * size_n);
    const int ksplit = pick_ksplit_wave(device, fn, kchunks, nb128, K, num_sms, max_ks_ws, size_m);
    if (ksplit <= 0) return false;

    const int max_kc = CEIL_DIVIDE(kchunks, ksplit);
    const size_t smem = gemv_fp32_smem(max_kc, K, size_m);
    fn->set_max_dynamic_smem(smem);

    int* ws = get_ws(device);
    int grid = nb128 * ksplit;
    void* args[] =
    {
        (void*) &A_ptr,
        (void*) &B_ptr,
        (void*) &C_ptr,
        (void*) &suh_ptr,
        (void*) &A_had_ptr,
        (void*) &svh_ptr,
        (void*) &ws,
        (void*) &size_k,
        (void*) &size_n,
        (void*) &ksplit
    };
    fn->launch(grid, 1, 1, args, stream, (int) smem);

    if (graph)
    {
        void* handle = fn->handle();
        graph->record_param(handle, GP_gemm_A, 0);
        graph->record_param(handle, GP_gemm_B_trellis, 1);
        graph->record_param(handle, GP_gemm_C, 2);
        graph->record_param(handle, GP_gemm_B_suh, 3);
        graph->record_param(handle, GP_gemm_A_had, 4);
        graph->record_param(handle, GP_gemm_B_svh, 5);
        graph->record_param(handle, GP_end, 0);
    }
    return true;
}

bool exl3_mgemm_fp32_try_launch
(
    const half* A_ptr,
    const uintptr_t* B_ptr_ptr,
    void* C_ptr,
    const uintptr_t* suh_ptr_ptr,
    const uintptr_t* svh_ptr_ptr,
    const int64_t* indices_ptr,
    const half* weights_ptr,
    const int* size_n_list_ptr,
    void** c_list_ptr,
    const int* n_stride_list_ptr,
    const int* had_src_list_ptr,
    int size_m,
    int size_k,
    int size_n,
    int bszm_in,
    int bszm_out,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    using namespace exl3_gemv_fp32_ns;
    if (size_m < 1 || size_m > 4 || bszm_in <= 0 || bszm_out <= 0) return false;
    if (indices_ptr || weights_ptr) return false;
    if (cb != 2 || half_k || K < 1 || K > 8) return false;
    if (size_m > 1 && K < 5) return false;
    if ((size_k % 128) != 0 || (size_n % 128) != 0) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const int chunks_per_slice = size_n >> 7;
    const int total_nb128 = bszm_out * chunks_per_slice;
    const int kchunks = size_k >> 7;
    if (total_nb128 <= 0 || kchunks <= 0 || total_nb128 > COUNTERS_CAP) return false;

    const RTCKernel* fn = select_mgemm_fp32_kernel(device, K, size_m, c_fp32);
    if (!fn) return false;

    const int num_sms = DevCtx::instance().get_num_sms(device);
    const size_t total_n = (size_t) total_nb128 * 128;
    const size_t max_ks_ws = PARTIALS_CAP / ((size_t) size_m * total_n);
    const int ksplit = pick_ksplit_wave(device, fn, kchunks, total_nb128, K, num_sms, max_ks_ws, size_m);
    if (ksplit <= 0) return false;

    const int max_kc = CEIL_DIVIDE(kchunks, ksplit);
    const size_t smem = gemv_fp32_smem(max_kc, K, size_m);
    fn->set_max_dynamic_smem(smem);

    int* ws = get_ws(device);
    int grid = total_nb128 * ksplit;
    const int* null_i = nullptr;
    void* null_v = nullptr;
    const void* null_cv = nullptr;
    int zero_i = 0;
    void* args[] =
    {
        (void*) &A_ptr,
        (void*) &C_ptr,
        (void*) &indices_ptr,
        (void*) &weights_ptr,
        (void*) &B_ptr_ptr,
        (void*) &suh_ptr_ptr,
        (void*) &svh_ptr_ptr,
        (void*) &size_n_list_ptr,
        (void*) &c_list_ptr,
        (void*) &n_stride_list_ptr,
        (void*) &had_src_list_ptr,
        (void*) &ws,
        (void*) &size_k,
        (void*) &size_n,
        (void*) &bszm_out,
        (void*) &ksplit,
        (void*) &bszm_in,
        (void*) &null_i,
        (void*) &null_v,
        (void*) &null_i,
        (void*) &null_cv,
        (void*) &null_cv,
        (void*) &null_v,
        (void*) &zero_i,
        (void*) &zero_i,
        (void*) &zero_i,
        (void*) &zero_i,
        (void*) &zero_i
    };
    fn->launch(grid, 1, 1, args, stream, (int) smem);

    if (graph)
    {
        void* handle = fn->handle();
        graph->record_param(handle, GP_mgemm_A, 0);
        graph->record_param(handle, GP_mgemm_C, 1);
        graph->record_param(handle, GP_mgemm_indices, 2);
        graph->record_param(handle, GP_mgemm_weights, 3);
        graph->record_param(handle, GP_end, 0);
    }
    return true;
}

bool exl3_mgemm_fp32_conv1d_try_launch
(
    const half* A_ptr,
    const uintptr_t* B_ptr_ptr,
    void* C_ptr,
    const uintptr_t* suh_ptr_ptr,
    const uintptr_t* svh_ptr_ptr,
    const int* size_n_list_ptr,
    void** c_list_ptr,
    const int* n_stride_list_ptr,
    const int* had_src_list_ptr,
    const int* conv_col_off_list_ptr,
    void* conv_state_ptr,
    const int* conv_slots_ptr,
    const void* conv_weight_ptr,
    const void* conv_bias_ptr,
    void* conv_out_ptr,
    int conv_dim,
    int conv_state_size,
    int conv_K,
    int conv_bsz,
    bool conv_history,
    int size_m,
    int size_k,
    int size_n,
    int bszm_in,
    int bszm_out,
    int K,
    bool half_k,
    int cb,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    using namespace exl3_gemv_fp32_ns;
    if (size_m < 1 || size_m > 4 || bszm_in <= 0 || bszm_out <= 0) return false;
    if (cb != 2 || half_k || K < 1 || K > 8) return false;
    if (size_m > 1 && K < 5) return false;
    if ((size_k % 128) != 0 || (size_n % 128) != 0) return false;
    if (conv_K <= 0 || conv_K > 16 || conv_state_size < conv_K) return false;
    if (conv_bsz != 1 && conv_bsz != size_m) return false;
    if (!conv_col_off_list_ptr || !conv_state_ptr || !conv_weight_ptr || !conv_out_ptr) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const int chunks_per_slice = size_n >> 7;
    const int total_nb128 = bszm_out * chunks_per_slice;
    const int kchunks = size_k >> 7;
    if (total_nb128 <= 0 || kchunks <= 0 || total_nb128 > COUNTERS_CAP) return false;

    const RTCKernel* fn = select_mgemm_fp32_conv1d_kernel(device, K, size_m);
    if (!fn) return false;

    const int num_sms = DevCtx::instance().get_num_sms(device);
    const size_t total_n = (size_t) total_nb128 * 128;
    const size_t max_ks_ws = PARTIALS_CAP / ((size_t) size_m * total_n);
    const int ksplit = pick_ksplit_wave(device, fn, kchunks, total_nb128, K, num_sms, max_ks_ws, size_m);
    if (ksplit <= 0) return false;

    const int max_kc = CEIL_DIVIDE(kchunks, ksplit);
    const size_t smem = gemv_fp32_smem(max_kc, K, size_m);
    fn->set_max_dynamic_smem(smem);

    int* ws = get_ws(device);
    int grid = total_nb128 * ksplit;
    const int64_t* indices_ptr = nullptr;
    const half* weights_ptr = nullptr;
    int conv_hist_i = conv_history ? 1 : 0;
    void* args[] =
    {
        (void*) &A_ptr,
        (void*) &C_ptr,
        (void*) &indices_ptr,
        (void*) &weights_ptr,
        (void*) &B_ptr_ptr,
        (void*) &suh_ptr_ptr,
        (void*) &svh_ptr_ptr,
        (void*) &size_n_list_ptr,
        (void*) &c_list_ptr,
        (void*) &n_stride_list_ptr,
        (void*) &had_src_list_ptr,
        (void*) &ws,
        (void*) &size_k,
        (void*) &size_n,
        (void*) &bszm_out,
        (void*) &ksplit,
        (void*) &bszm_in,
        (void*) &conv_col_off_list_ptr,
        (void*) &conv_state_ptr,
        (void*) &conv_slots_ptr,
        (void*) &conv_weight_ptr,
        (void*) &conv_bias_ptr,
        (void*) &conv_out_ptr,
        (void*) &conv_dim,
        (void*) &conv_state_size,
        (void*) &conv_K,
        (void*) &conv_bsz,
        (void*) &conv_hist_i
    };
    fn->launch(grid, 1, 1, args, stream, (int) smem);

    if (graph)
    {
        void* handle = fn->handle();
        graph->record_param(handle, GP_mgemm_A, 0);
        graph->record_param(handle, GP_conv1d_state, 18);
        graph->record_param(handle, GP_conv1d_slots, 19);
        graph->record_param(handle, GP_end, 0);
    }
    return true;
}

bool exl3_moe_coop_fp32_try_launch
(
    const MoeCoopParams& p,
    float K_gu,
    float K_d,
    int cb,
    int device,
    cudaStream_t stream
)
{
    using namespace exl3_gemv_fp32_ns;
    if (p.bsz != 1 || p.topk != 1 || cb != 2 || p.sh_out || p.dbg) return false;
    if (!exl3_gemv_fp32_enabled()) return false;
    if (DevCtx::instance().get_cc(device) < CC_AMPERE) return false;

    const BitsK bk_gu = bits_from_K(K_gu);
    const BitsK bk_d  = bits_from_K(K_d);
    if (bk_gu.half || bk_d.half) return false;
    if (bk_gu.bits < 5 || bk_gu.bits > 8 || bk_d.bits < 5 || bk_d.bits > 8) return false;

    const int nproj = p.gated ? 2 : 1;
    const int nb128_i = p.I >> 7;
    const int nb128_ho = p.Ho >> 7;
    const int kchunks_hi = p.Hi >> 7;
    const int rows_i = p.I >> 4;
    if (nb128_i <= 0 || nb128_ho <= 0 || kchunks_hi <= 0 || rows_i <= 0) return false;
    if (nb128_i > COUNTERS_CAP || nb128_ho > COUNTERS_CAP) return false;

    const int num_sms = DevCtx::instance().get_num_sms(device);

    const size_t max_ksa_ws = PARTIALS_CAP / (size_t) (nproj * p.I);
    const int ks_a = pick_ksplit_chunks(kchunks_hi, nb128_i * nproj, 2 * num_sms, max_ksa_ws);
    if (ks_a <= 0) return false;

    const int min_ksb = CEIL_DIVIDE(rows_i, MAX_KC_PER_SLICE * 8);
    const size_t max_ksb_ws = PARTIALS_CAP / (size_t) p.Ho;
    const int max_ksb = std::min(rows_i, (int) std::min(max_ksb_ws, (size_t) 16));
    if (max_ksb < min_ksb) return false;
    int ks_b;
    if (nb128_ho >= num_sms && min_ksb == 1)
    {
        ks_b = 1;
    }
    else
    {
        int want = CEIL_DIVIDE(num_sms, nb128_ho);
        want = std::max(min_ksb, std::min(want, max_ksb));
        int max_rows = CEIL_DIVIDE(rows_i, want);
        ks_b = CEIL_DIVIDE(rows_i, max_rows);
        ks_b = std::max(min_ksb, std::min(ks_b, max_ksb));
    }

    const int max_kc_a = CEIL_DIVIDE(kchunks_hi, ks_a);
    const size_t smem_a = (size_t) max_kc_a * 128 * sizeof(float)
                        + (size_t) 4 * D_PIPE * (2 * 8 * bk_gu.bits) * sizeof(uint32_t);
    const int sh_ah_b = std::max(128, CEIL_DIVIDE(rows_i, ks_b) * 16);
    const size_t smem_b = (size_t) sh_ah_b * sizeof(float)
                        + (size_t) 4 * D_PIPE * (2 * 8 * bk_d.bits) * sizeof(uint32_t);

    const RTCKernel* fn_a = select_moe_a_fp32_kernel(device, bk_gu.bits);
    const RTCKernel* fn_b = select_moe_b_fp32_kernel(device, bk_d.bits);
    if (!fn_a || !fn_b) return false;
    fn_a->set_max_dynamic_smem(smem_a);
    fn_b->set_max_dynamic_smem(smem_b);

    MoeCoopFp32Args pa;
    pa.x          = p.x;
    pa.sel        = (const long long*) p.sel;
    pa.rw         = p.rw;
    pa.g_trellis  = (const long long*) p.g_trellis;
    pa.g_suh      = (const long long*) p.g_suh;
    pa.g_svh      = (const long long*) p.g_svh;
    pa.u_trellis  = (const long long*) p.u_trellis;
    pa.u_suh      = (const long long*) p.u_suh;
    pa.u_svh      = (const long long*) p.u_svh;
    pa.d_trellis  = (const long long*) p.d_trellis;
    pa.d_suh      = (const long long*) p.d_suh;
    pa.d_svh      = (const long long*) p.d_svh;
    pa.g_bias     = (const long long*) p.g_bias;
    pa.u_bias     = (const long long*) p.u_bias;
    pa.d_bias     = (const long long*) p.d_bias;
    pa.act_out    = p.act_out;
    pa.out        = p.out;
    pa.H          = p.H;
    pa.Hi         = p.Hi;
    pa.I          = p.I;
    pa.Ho         = p.Ho;
    pa.H_out      = p.H_out;
    pa.min_expert = p.min_expert;
    pa.max_expert = p.max_expert;
    pa.act        = p.act;
    pa.gated      = p.gated ? 1 : 0;
    pa.act_limit  = p.act_limit;
    pa.act_limit2 = p.act_limit2;

    int* ws = get_ws(device);
    int ks_a_arg = ks_a;
    int ks_b_arg = ks_b;
    void* args_a[] = { (void*) &pa, (void*) &ws, (void*) &ks_a_arg };
    void* args_b[] = { (void*) &pa, (void*) &ws, (void*) &ks_b_arg };

    fn_a->launch(nb128_i * nproj * ks_a, 1, 1, args_a, stream, (int) smem_a);
    fn_b->launch(nb128_ho * ks_b, 1, 1, args_b, stream, (int) smem_b);
    cuda_check(cudaPeekAtLastError());
    return true;
}

#endif  // !USE_ROCM
