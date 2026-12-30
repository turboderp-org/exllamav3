// =============================================================================
// wmma_gemm.cpp -- Pure-C++ routing and hipRTC dispatch for the WMMA GEMM backend
// =============================================================================
//
// See wmma_gemm.cuh and rtc_kernels/wmma_gemm_rdna.cuh for the backend. Called at the top
// of hgemm_gemmex_impl (hgemm.cpp) after the narrow-N GEMV; returns false to leave the call
// to hipBLAS.
//
// Routed only when all of these hold (anything else falls back, never errors):
//   - EXL3_ROCM_WMMA_GEMM != 0 (default 1); for fp16 output also EXL3_ROCM_WMMA_GEMM_F16 != 0
//   - the device's gcnArchName has a table (gfx1151; gfx1100/gfx1101 via gfx1100's)
//   - the selected table entry's route flag for the output dtype is set, and m >= table->min_m.
//     EXL3_ROCM_WMMA_GEMM=2 skips these two policy checks; EXL3_ROCM_WMMA_GEMM_CFG=<i> pins cfg i.
//   - m >= EXL3_ROCM_WMMA_GEMM_MIN_M (default 9)
//   - C rows packed (c_stride_m == n); A and B are packed by hgemm's own contract
//   - A, B, C base pointers 16-byte aligned, n % 8 == 0 and k % block_k == 0 for the chosen cfg
//   - every matrix is < 2 GB (the kernel forms 32-bit byte offsets)
// =============================================================================

#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../rtc_kernel.h"
#include "wmma_gemm.cuh"
#include "wmma_gemm_table.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#define EXL3_WMMA_MAX_DEVICES 64

static int wmma_env_int(const char* name, int dflt)
{
    const char* e = getenv(name);
    return (e && *e) ? atoi(e) : dflt;
}

// Arch bit of a device (0 = no table), from gcnArchName with any ":feature" suffix removed.
static int wmma_arch_bit(int device)
{
    static int cache[EXL3_WMMA_MAX_DEVICES];
    static bool known[EXL3_WMMA_MAX_DEVICES];
    if (device < 0 || device >= EXL3_WMMA_MAX_DEVICES) return 0;
    if (known[device]) return cache[device];
    const auto* prop = at::cuda::getDeviceProperties(device);
    char arch[64];
    strncpy(arch, prop->gcnArchName, sizeof(arch) - 1);
    arch[sizeof(arch) - 1] = 0;
    char* colon = strchr(arch, ':');
    if (colon) *colon = 0;
    int bit = 0;
    if (!strcmp(arch, "gfx1151")) bit = EXL3_WMMA_ARCH_GFX1151;
    else if (!strcmp(arch, "gfx1100") || !strcmp(arch, "gfx1101")) bit = EXL3_WMMA_ARCH_GFX1100;
    cache[device] = bit;
    known[device] = true;
    return bit;
}

// rocm_wmma_gemm's find_best_config for one layout: exact (M, N, K) hit, else among the
// entries with the closest K, the one with the smallest (dM^2 + dN^2), ties to the larger M.
static int wmma_select(const Exl3WmmaEntry* t, int len, int m, int n, int k)
{
    for (int i = 0; i < len; ++i)
        if (t[i].m == m && t[i].n == n && t[i].k == k) return i;
    int64_t best_kd = std::numeric_limits<int64_t>::max();
    int closest_k = 0;
    for (int i = 0; i < len; ++i)
    {
        int64_t kd = t[i].k > k ? (int64_t) t[i].k - k : (int64_t) k - t[i].k;
        if (kd < best_kd) { best_kd = kd; closest_k = t[i].k; }
    }
    double best_d = std::numeric_limits<double>::max();
    int best = -1;
    for (int i = 0; i < len; ++i)
    {
        if (t[i].k != closest_k) continue;
        double dm = (double) m - t[i].m;
        double dn = (double) n - t[i].n;
        double d = dm * dm + dn * dn;
        if (d < best_d || (d == best_d && best >= 0 && t[i].m > t[best].m)) { best_d = d; best = i; }
    }
    return best;
}

static bool wmma_gemm_try_impl
(
    const void* a_ptr,
    const void* b_ptr,
    void* c_ptr,
    bool output_fp32,
    int size_m,
    int size_k,
    int size_n,
    int64_t c_stride_m,
    int device,
    cudaStream_t stream,
    int* cfg_out
)
{
    // 0: off, 1: on (table route flags decide), 2: on for every eligible call (tests, tuning)
    const int mode = wmma_env_int("EXL3_ROCM_WMMA_GEMM", 1);
    if (mode == 0) return false;
    if (!output_fp32 && wmma_env_int("EXL3_ROCM_WMMA_GEMM_F16", 1) == 0) return false;
    if (size_m < wmma_env_int("EXL3_ROCM_WMMA_GEMM_MIN_M", 9) || size_m < 1) return false;
    if (size_n < 1 || size_k < 1) return false;
    if (c_stride_m != size_n) return false;
    if (size_n % 8) return false;
    if (((uintptr_t) a_ptr | (uintptr_t) b_ptr | (uintptr_t) c_ptr) & 15) return false;
    const int64_t lim = std::numeric_limits<int>::max();
    const int64_t c_elem = output_fp32 ? 4 : 2;
    if ((int64_t) size_m * size_k * 2 >= lim ||
        (int64_t) size_k * size_n * 2 >= lim ||
        (int64_t) size_m * size_n * c_elem >= lim) return false;

    const int bit = wmma_arch_bit(device);
    if (!bit) return false;
    const Exl3WmmaTable* table = nullptr;
    for (const Exl3WmmaTable& t : exl3_wmma_tables)
        if (t.arch_bit == bit) table = &t;
    if (!table) return false;

    const int ei = wmma_select(table->entries, table->count, size_m, size_n, size_k);
    if (ei < 0) return false;
    const Exl3WmmaEntry& entry = table->entries[ei];
    int ci = entry.cfg;
    const int force_cfg = wmma_env_int("EXL3_ROCM_WMMA_GEMM_CFG", -1);
    const int n_cfgs = (int) (sizeof(exl3_wmma_cfgs) / sizeof(exl3_wmma_cfgs[0]));
    if (force_cfg >= 0 && force_cfg < n_cfgs) ci = force_cfg;
    else if (mode != 2)
    {
        if (size_m < table->min_m) return false;
        if (!(entry.route & (output_fp32 ? 1 : 2))) return false;
    }
    const Exl3WmmaCfg& cfg = exl3_wmma_cfgs[ci];
    if (!(cfg.arch_mask & bit)) return false;

    const int block_k = cfg.k_slices * 16;
    if (size_k % block_k) return false;
    const int block_m = cfg.warps_m * cfg.warp_tile_m * 16;
    const int block_n = cfg.warps_n * cfg.warp_tile_n * 16;
    const bool aligned = (size_m % block_m == 0) && (size_n % block_n == 0);

    char key[96];
    snprintf(key, sizeof(key), "wmma_gemm_rdna_c%d_f%d_a%d", ci, output_fp32 ? 1 : 0, aligned ? 1 : 0);
    auto kern = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/wmma_gemm_rdna.cuh"},
        "wmma_gemm_rdna_rtc",
        {
            {"K_OUT_FP32", output_fp32 ? "1" : "0"},
            {"K_WM",       std::to_string(cfg.warps_m)},
            {"K_WN",       std::to_string(cfg.warps_n)},
            {"K_TM",       std::to_string(cfg.warp_tile_m)},
            {"K_TN",       std::to_string(cfg.warp_tile_n)},
            {"K_KS",       std::to_string(cfg.k_slices)},
            {"K_SB",       std::to_string(cfg.single_buffer)},
            {"K_SW",       std::to_string(cfg.swizzle)},
            {"K_BITS",     std::to_string(cfg.bits)},
            {"K_AL",       aligned ? "1" : "0"},
        },
        {},
        32 * cfg.warps_m * cfg.warps_n, 1, 1,
        0
    );

    const int grid_x = ((size_m + block_m - 1) / block_m) * ((size_n + block_n - 1) / block_n);
    void* args[] = { &c_ptr, &a_ptr, &b_ptr, &size_m, &size_n, &size_k };
    kern->launch(grid_x, 1, 1, args, stream);
    *cfg_out = ci;
    return true;
}

bool wmma_gemm_try
(
    const void* a_ptr,
    const void* b_ptr,
    void* c_ptr,
    bool output_fp32,
    int size_m,
    int size_k,
    int size_n,
    int64_t c_stride_m,
    int device,
    cudaStream_t stream
)
{
    int ci = -1;
    bool r = wmma_gemm_try_impl(a_ptr, b_ptr, c_ptr, output_fp32, size_m, size_k, size_n, c_stride_m,
                                device, stream, &ci);
    if (size_m > 8 && wmma_env_int("EXL3_ROCM_WMMA_GEMM_TRACE", 0))
    {
        if (r) fprintf(stderr, "[wmma_gemm] m=%d n=%d k=%d out=%s -> wmma cfg %d\n",
                       size_m, size_n, size_k, output_fp32 ? "fp32" : "fp16", ci);
        else   fprintf(stderr, "[wmma_gemm] m=%d n=%d k=%d out=%s -> hipblas\n",
                       size_m, size_n, size_k, output_fp32 ? "fp32" : "fp16");
    }
    return r;
}
