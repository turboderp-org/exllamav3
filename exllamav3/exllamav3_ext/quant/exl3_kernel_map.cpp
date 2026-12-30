#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/util/Exception.h>
#include <algorithm>
#include <climits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "../util.h"
#include "../cuda_drv.h"
#include "../rtc_kernel.h"
#include "exl3_kernel_map.cuh"
#include "exl3_devctx.cuh"

int exl3_gemm_tilesize_m[] = {EXL3_GEMM_TILESIZE_M};
int exl3_gemm_tilesize_k[] = {EXL3_GEMM_TILESIZE_K};
int exl3_gemm_tilesize_n[] = {EXL3_GEMM_TILESIZE_N};
int exl3_gemm_blockdim[]   = {EXL3_GEMM_BLOCKDIM};
#if !defined(USE_ROCM)
int exl3_splitk_tilesize_n[] = {EXL3_SPLITK_TILESIZE_N};
int exl3_splitk_blockdim[]   = {EXL3_SPLITK_BLOCKDIM};
#endif

namespace {

struct GemmShapeDesc
{
    int tm;
    int tk;
    int tn;
    int sh_stages;
    int frag_stages;
};

#define EXL3_SHAPE_DESC_ENTRY(S, _) { EXL3_GEMM_SHAPE_##S },

constexpr GemmShapeDesc k_gemm_shapes[EXL3_GEMM_NUM_SHAPES + 1] =
{
    { 0, 0, 0, 0, 0 },
    EXL3_GEMM_FOREACH_SHAPE(EXL3_SHAPE_DESC_ENTRY, 0)
};

#undef EXL3_SHAPE_DESC_ENTRY

const RTCKernel* compile_gemm_or_mgemm_rtc(
    int device, int kernel_kind, int K, int shape_idx, bool c_fp32, int cb, bool half_k)
{
    TORCH_CHECK(shape_idx >= 1 && shape_idx <= EXL3_GEMM_NUM_SHAPES,
                "exl3_gemm: invalid shape_idx ", shape_idx);
    if (half_k)
    {
        TORCH_CHECK(K >= 1 && K <= 3 && cb == 2,
                    "No kernel for half-integer GEMM bitrate (1.5, 2.5, 3.5 bpw with mul1 only)");
    }
    else
    {
        TORCH_CHECK(K >= 1 && K <= 8 && cb >= 0 && cb <= 2,
                    "No kernel for GEMM shape");
    }

    const GemmShapeDesc& s = k_gemm_shapes[shape_idx];
    const int block_dim = EXL3_GEMM_BASE_THREADS * s.tk / 16;
    const int smem = exl3_gemm_smem_bytes_for_shape(shape_idx, K, half_k, kernel_kind == 0);
    const char* fn_name = (kernel_kind == 0) ? "exl3_gemm_rtc" : "exl3_mgemm_rtc";

    char key[128];
    snprintf(key, sizeof(key), "%s_b%d_h%d_fp%d_cb%d_s%d",
             fn_name, K, half_k ? 1 : 0, c_fp32 ? 32 : 16, cb, shape_idx);

    std::vector<std::pair<std::string, std::string>> defs = {
        {"KERNEL_KIND",   std::to_string(kernel_kind)},
        {"K_BITS",        std::to_string(K)},
        {"K_HALF",        half_k ? "1" : "0"},
        {"K_C_FP32",      c_fp32 ? "1" : "0"},
        {"K_CB",          std::to_string(cb)},
        {"K_TM",          std::to_string(s.tm)},
        {"K_TK",          std::to_string(s.tk)},
        {"K_TN",          std::to_string(s.tn)},
        {"K_SH_STAGES",   std::to_string(s.sh_stages)},
        {"K_FRAG_STAGES", std::to_string(s.frag_stages)},
    };

    return rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_gemm.cuh"},
        fn_name,
        defs,
        {},
        block_dim, 1, 1,
        smem
    ).get();
}

#if !defined(USE_ROCM)
const RTCKernel* compile_splitk_rtc(
    int device, int K, int sk_idx, bool c_fp32, int cb, bool half_k)
{
    if (sk_idx < 1 || sk_idx > EXL3_SPLITK_NUM_SHAPES) return nullptr;
    if (!exl3_gemm_rate_supported(K, cb, half_k)) return nullptr;

    const int tn        = exl3_splitk_tilesize_n[sk_idx];
    const int kstep     = 4;
    const int sh_stages = exl3_splitk_stages_for_shape(sk_idx, K);
    const int threads   = exl3_splitk_blockdim[sk_idx];
    const int min_blks  = (sk_idx == 1) ? 4 : (sk_idx == 2 ? 3 : 2);
    const int smem      = exl3_splitk_shape_smem(sk_idx, K, half_k);

    char key[128];
    snprintf(key, sizeof(key), "exl3_gemm_splitk_rtc_b%d_h%d_fp%d_cb%d_sk%d",
             K, half_k ? 1 : 0, c_fp32 ? 32 : 16, cb, sk_idx);

    std::vector<std::pair<std::string, std::string>> defs = {
        {"KERNEL_KIND", "2"},
        {"K_BITS",      std::to_string(K)},
        {"K_HALF",      half_k ? "1" : "0"},
        {"K_C_FP32",    c_fp32 ? "1" : "0"},
        {"K_CB",        std::to_string(cb)},
        {"K_TN",        std::to_string(tn)},
        {"K_KSTEP",     std::to_string(kstep)},
        {"K_SH_STAGES", std::to_string(sh_stages)},
        {"K_THREADS",   std::to_string(threads)},
        {"K_MIN_BLKS",  std::to_string(min_blks)},
    };

    return rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_gemm.cuh"},
        "exl3_gemm_splitk_rtc",
        defs,
        {},
        threads, 1, 1,
        smem
    ).get();
}
#endif

} // namespace

bool exl3_gemm_rate_supported(int K, int cb, bool half_k)
{
    if (half_k) return (K >= 1 && K <= 3 && cb == 2);
    return (K >= 1 && K <= 8 && cb >= 0 && cb <= 2);
}

#if defined(USE_ROCM)

static int occ_blocks_per_cu(int device, int bits, int shape_idx, bool c_fp32)
{
    static int cache[MAX_DEVICES][9][EXL3_GEMM_NUM_SHAPES + 1][2];
    static std::once_flag once;
    std::call_once(once, []
    {
        for (int d = 0; d < MAX_DEVICES; ++d)
            for (int b = 0; b < 9; ++b)
                for (int s = 0; s <= EXL3_GEMM_NUM_SHAPES; ++s)
                    cache[d][b][s][0] = cache[d][b][s][1] = -1;
    });
    int d = (device >= 0 && device < MAX_DEVICES) ? device : 0;
    int& cached = cache[d][bits][shape_idx][c_fp32 ? 1 : 0];
    if (cached >= 0) return cached;

    const RTCKernel* k = get_gemm_kernel_ptr(device, bits, shape_idx, c_fp32, 0, false);
    int smem = exl3_gemm_shape_smem(shape_idx, bits, false);
    int blocks = 0;
    if (k && smem <= SMEM_MAX)
        blocks = k->max_active_blocks_per_sm(smem);
    cached = blocks;
    return cached;
}

int select_gemm_shape(int cc, int size_m, int size_k, int size_n, int K, bool multi, int bszm_in, int bszm_out)
{
    (void) cc;
    long long eff_k = (long long) size_k * bszm_in;
    long long eff_n = (long long) size_n * bszm_out;

    int device = exl3_gpu_current_device();
    int cu_count = MAX(DevCtx::instance().get_num_sms(device), 1);

    int best_shape = 1;
    long long best_score = LLONG_MIN;
    for (int shape = EXL3_GEMM_NUM_SHAPES; shape >= 1; --shape)
    {
        if (!exl3_gemm_shape_compat(shape, size_m, size_k, size_n, K)) continue;
        int blocks_per_cu = occ_blocks_per_cu(device, K, shape, false);
        if (blocks_per_cu <= 0) continue;

        int tn = exl3_gemm_tilesize_n[shape];
        long long slices = MAX((eff_k / 16) * (eff_n / tn), 1LL);
        long long max_resident = (long long) cu_count * blocks_per_cu;
        long long underfill = MAX(max_resident - slices, 0LL);

        long long score = 0;
        score += (long long) tn * 200;
        score += (long long) blocks_per_cu * 10000;
        score += std::min(slices, max_resident) * 10;
        score -= underfill * (multi ? 30 : 10);
        if (K <= 4)      { if (shape == 4) score += 50000; }
        else if (K <= 6) { if (shape == 3) score += 30000; }
        else             { if (shape <= 2) score += 20000; }

        if (score > best_score) { best_score = score; best_shape = shape; }
    }
    return best_shape;
}

#else

int select_gemm_shape(int cc, int size_m, int size_k, int size_n, int K, bool multi, int bszm_in, int bszm_out)
{
    (void) size_m;
    bool mod_256 = (size_n % 256 == 0);
    bool mod_512 = (size_n % 512 == 0);

    size_k *= bszm_in;
    size_n *= bszm_out;

    switch (cc)
    {
        case CC_OLD:
        case CC_AMPERE:
            if (mod_256 && K <= 4)
            {
                if (size_n <= 2048 || size_k <= 2048) return 2;
                return 3;
            }
            if (mod_256 && size_n < 4096) return size_k > 8192 ? 3 : 2;
            if (mod_512 && (size_n * size_k) > (4096 * 4096) && K <= 6) return 4;
            if (mod_256) return 3;
            return 2;

        case CC_ADA:
            if (mod_256 && K <= 3)
            {
                if (size_k <= 2048 && !multi) return 2;
                if (size_n < 4096 && size_k <= 12288) return 2;
                return 3;
            }
            if (size_n <= 16384) return 2;
            if (mod_512 && size_n >= 32768) return 4;
            if (mod_256) return 3;
            return 2;

        case CC_HOPPER:
        case CC_BLACKWELL:
            if ((K == 4 || K == 2) && !multi)
            {
                if (size_k <= 2048) return 1;
            }
            if (K >= 7)
            {
                if (mod_256 && size_n <= 8192) return size_k > 32768 ? 3 : 2;
                if (mod_512 && size_n > 32768) return 4;
                return 2;
            }
            if (mod_256 && size_n <= 4096) return size_k > 8192 && K >= 3 ? 3 : 2;
            if (mod_512 && size_n > 16384) return 4;
            if (mod_256) return 3;
            return 2;
    }
    return 0;
}

#endif

int exl3_gemm_num_kernel_shapes()
{
    return EXL3_GEMM_NUM_SHAPES;
}

int exl3_gemm_shape_smem(int shape_idx, int K, bool half_k)
{
    return exl3_gemm_smem_bytes_for_shape(shape_idx, K, half_k, true);
}

bool exl3_gemm_shape_compat(int shape_idx, int size_m, int size_k, int size_n, int K, bool half_k)
{
    int tilesize_m = exl3_gemm_tilesize_m[shape_idx];
    int tilesize_k = exl3_gemm_tilesize_k[shape_idx];
    int tilesize_n = exl3_gemm_tilesize_n[shape_idx];
    if (size_k % tilesize_k || size_n % tilesize_n) return false;
    if (tilesize_m > 16 && size_m <= tilesize_m / 2) return false;

    int device = exl3_gpu_current_device();
    return exl3_gemm_shape_smem(shape_idx, K, half_k) <= DevCtx::instance().get_smem_request(device);
}

void exl3_gemm_check_smem(int shape_idx, int K, bool half_k, const char* who)
{
    int device = exl3_gpu_current_device();
    int need = exl3_gemm_shape_smem(shape_idx, K, half_k);
    int have = DevCtx::instance().get_smem_request(device);
    TORCH_CHECK(need <= have, who, ": shape ", shape_idx, " at ", K, (half_k ? ".5" : ""),
                " bpw needs ", need, " B of shared memory, device provides ", have);
}

static void exl3_gemm_check_divides(int shape_idx, int size_k, int size_n, const char* who)
{
    int tk = exl3_gemm_tilesize_k[shape_idx], tn = exl3_gemm_tilesize_n[shape_idx];
    TORCH_CHECK(size_k % tk == 0 && size_n % tn == 0, who, ": tile shape ", shape_idx, " (", tk, "x", tn,
                ") does not divide ", size_k, "x", size_n, " -- the kernel would silently drop the remainder");
}

const RTCKernel* select_exl3_gemm_kernel
(
    int device,
    int cc,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool c_fp32,
    int force_shape_idx,
    int* out_block_dim,
    int* out_shape_idx,
    int* num_sms,
    int cb,
    bool half_k
)
{
    int shape_idx = force_shape_idx <= 0
        ? select_gemm_shape(cc, size_m, size_k, size_n, K + (half_k ? 1 : 0), false, 1, 1)
        : force_shape_idx;

    TORCH_CHECK(shape_idx > 0 && shape_idx <= EXL3_GEMM_NUM_SHAPES,
                "exl3_gemm: no compatible kernel (or invalid forced shape index)");
    exl3_gemm_check_divides(shape_idx, size_k, size_n, "exl3_gemm");
    exl3_gemm_check_smem(shape_idx, K, half_k, "exl3_gemm");
    if (out_shape_idx) *out_shape_idx = shape_idx;
    if (out_block_dim) *out_block_dim = exl3_gemm_blockdim[shape_idx];

    if (num_sms)
    {
        int tilesize_k = exl3_gemm_tilesize_k[shape_idx];
        int tilesize_n = exl3_gemm_tilesize_n[shape_idx];
        int max_slices = size_k / tilesize_k * size_n / tilesize_n;
        *num_sms = MAX(MIN(max_slices, *num_sms), 1);
    }

    return get_gemm_kernel_ptr(device, K, shape_idx, c_fp32, cb, half_k);
}

const RTCKernel* select_exl3_mgemm_kernel
(
    int device,
    int cc,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool c_fp32,
    int force_shape_idx,
    int* out_block_dim,
    int* out_shape_idx,
    int* num_sms,
    int cb,
    int bszm_in,
    int bszm_out,
    bool half_k
)
{
    int shape_idx = force_shape_idx <= 0
        ? select_gemm_shape(cc, size_m, size_k, size_n, K + (half_k ? 1 : 0), true, bszm_in, bszm_out)
        : force_shape_idx;
    TORCH_CHECK(shape_idx > 0 && shape_idx <= EXL3_GEMM_NUM_SHAPES,
                "exl3_mgemm: no compatible kernel (or invalid forced shape index)");
    exl3_gemm_check_divides(shape_idx, size_k, size_n, "exl3_mgemm");
    exl3_gemm_check_smem(shape_idx, K, half_k, "exl3_mgemm");
    if (out_shape_idx) *out_shape_idx = shape_idx;
    if (out_block_dim) *out_block_dim = exl3_gemm_blockdim[shape_idx];

    if (num_sms)
    {
        int tilesize_k = exl3_gemm_tilesize_k[shape_idx];
        int tilesize_n = exl3_gemm_tilesize_n[shape_idx];
        int max_slices = size_k / tilesize_k * size_n / tilesize_n / (*num_sms > 128 ? 20 : 24);
        *num_sms = MIN(max_slices, *num_sms);
    }

    return get_mgemm_kernel_ptr(device, K, shape_idx, c_fp32, cb, half_k);
}

const RTCKernel* get_gemm_kernel_ptr(int device, int K, int shape_idx, bool c_fp32, int cb, bool half_k)
{
    return compile_gemm_or_mgemm_rtc(device, 0, K, shape_idx, c_fp32, cb, half_k);
}

const RTCKernel* get_mgemm_kernel_ptr(int device, int K, int shape_idx, bool c_fp32, int cb, bool half_k)
{
    return compile_gemm_or_mgemm_rtc(device, 1, K, shape_idx, c_fp32, cb, half_k);
}

#if !defined(USE_ROCM)
int exl3_splitk_shape_smem(int sk_idx, int K, bool half_k)
{
    return exl3_splitk_smem_bytes_for_shape(sk_idx, K, half_k);
}

const RTCKernel* get_splitk_kernel_ptr(int device, int K, int sk_idx, bool c_fp32, int cb, bool half_k)
{
    return compile_splitk_rtc(device, K, sk_idx, c_fp32, cb, half_k);
}
#endif
