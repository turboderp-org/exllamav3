// =============================================================================
// Pure-C++ RDNA single-matrix GEMV host dispatch (hipRTC)
// =============================================================================
// Kernels live in rtc_kernels/exl3_gemv_rdna.cuh (backed by rtc_headers/rtc_gemv_rdna_core.cuh).

#include <cuda_fp16.h>
#include "../../quant/exl3_gemv.cuh"

#include "../../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include "../../rtc_kernel.h"
#include "../../util.h"
#include "../../graph.cuh"
#include "exl3_mgemv_rdna.cuh"
#include "exl3_gemv_multirow_rdna.cuh"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

static void exl3_gemv_graph_prewarm(int device);

static int exl3_gemv_env_mode()
{
    const char* env = std::getenv("EXL3_GEMV");
    if (!env) return 1;
    return atoi(env);
}

bool exl3_gemv_splitk_enabled()
{
    const char* env = std::getenv("EXL3_GEMV_SPLITK");
    if (!env) return true;
    return atoi(env) != 0;
}

bool exl3_gemv_fuse_out_enabled()
{
    const char* env = std::getenv("EXL3_GEMV_FUSE_OUT");
    if (!env) return true;
    return atoi(env) != 0;
}

bool exl3_gemv_lds_core()
{
    const char* env = std::getenv("EXL3_GEMV_LDS");
    if (!env) return false;
    return atoi(env) != 0;
}

int exl3_gemv_core_mode()
{
    if (exl3_gemv_lds_core()) return EXL3_GEMV_CORE_LDS;
    const char* env = std::getenv("EXL3_ROCM_GEMV_TILES");
    if (env && atoi(env) == 0) return EXL3_GEMV_CORE_DIRECT;
    return EXL3_GEMV_CORE_TILES;
}

int exl3_gemv_tiles_tpb(int core, int device, int n_tiles, int bszm, int warps)
{
    if (core != EXL3_GEMV_CORE_TILES) return 1;
    const char* env = std::getenv("EXL3_GEMV_TILES_T");
    if (env)
    {
        int v = atoi(env);
        return v >= 2 ? EXL3_GEMV_TILES_TMAX : 1;
    }
    static int mpc[64] = {};
    int sms = 20;
    if (device >= 0 && device < 64)
    {
        if (!mpc[device])
        {
            int v = 0;
            if (hipDeviceGetAttribute(&v, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess || v <= 0)
            {
                (void) hipGetLastError();
                v = 20;
            }
            mpc[device] = v;
        }
        sms = mpc[device];
    }
    const long waves_t2 = (long) (n_tiles / 2) * bszm * warps;
    return waves_t2 >= 1024L * sms / 20 ? 2 : 1;
}

static int exl3_gemv_single_t(int core, int n_tiles, int warps)
{
    if (core != EXL3_GEMV_CORE_TILES) return 1;
    const char* env = std::getenv("EXL3_GEMV_SINGLE_T");
    if (env) return atoi(env) >= 2 ? 2 : 1;
    return n_tiles >= 2 * warps ? 2 : 1;
}

static int exl3_gemv_kslab_count(size_t w_bytes, int k_blocks)
{
    if (k_blocks <= 1) return 1;
    const char* env = std::getenv("EXL3_GEMV_KSLAB_MB");
    size_t trigger_bytes = (size_t) 600 * 1024 * 1024;
    size_t slab_bytes    = (size_t) 512 * 1024 * 1024;
    if (env)
    {
        long mb = atol(env);
        if (mb <= 0L) return 1;
        trigger_bytes = slab_bytes = (size_t) mb * 1024 * 1024;
    }
    if (w_bytes <= trigger_bytes) return 1;
    int n = (int) ((w_bytes + slab_bytes - 1) / slab_bytes);
    if (n < 2) n = 2;
    if (n > k_blocks) n = k_blocks;
    return n;
}

static float* exl3_gemv_kslab_acc_buf(int size_n)
{
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return nullptr;
    static std::mutex mu;
    static float* ptrs[64] = {};
    static int caps[64] = {};
    std::lock_guard<std::mutex> lk(mu);
    if (caps[dev] < size_n)
    {
        if (ptrs[dev]) (void) hipFree(ptrs[dev]);
        float* p = nullptr;
        if (hipMalloc(&p, (size_t) size_n * sizeof(float)) != hipSuccess)
        {
            (void) hipGetLastError();
            ptrs[dev] = nullptr;
            caps[dev] = 0;
            return nullptr;
        }
        ptrs[dev] = p;
        caps[dev] = size_n;
    }
    return ptrs[dev];
}

static bool exl3_gemv_rdna_eligible
(
    int size_m, int size_k, int size_n, int K,
    const half* suh_ptr, const half* A_had_ptr
)
{
    if (size_m != 1) return false;
    if (K < 1 || K > 8) return false;
    if (size_k % 128 || size_n % 128) return false;
    if (suh_ptr && !A_had_ptr) return false;
    return true;
}

static int exl3_gemv_rdna_warps(int n_tiles, int k_blocks)
{
    if (n_tiles <= 32) return 16;
    if (n_tiles <= 96 && k_blocks <= 256) return 8;
    return 4;
}

int exl3_gemv_splitk_warps(int k_tiles, int n_tiles, int bszm)
{
    const char* env = std::getenv("EXL3_GEMV_SPLITK_WARPS");
    if (env)
    {
        int w = atoi(env);
        if (w == 4 || w == 8 || w == 16) return w;
    }
    int blocks = n_tiles * (bszm > 0 ? bszm : 1);
    if (k_tiles <= 128) return 4;
    if (blocks >= 1024) return 4;
    if (blocks < 128 || k_tiles >= 1024) return 16;
    return 8;
}

static void exl3_gemv_rdna_launch
(
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    int size_k,
    int size_n,
    int bits,
    int cb,
    bool c_fp32,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int device,
    cudaStream_t stream
)
{
    const half* gemv_input = A_ptr;

    if (suh_ptr && A_had_ptr)
    {
        int warps_needed = size_k / 128;
        int blocks = (warps_needed + 7) / 8;
        auto kern = rtc_get_or_compile(
            device,
            "exl3_gemv_rdna_had_in",
            {"rtc_kernels/exl3_gemv_rdna.cuh"},
            "exl3_gemv_rdna_had_in_rtc",
            {{"KERNEL_KIND", "0"}},
            {},
            256, 1, 1,
            0
        );
        void* args[] = { &A_ptr, &A_had_ptr, &suh_ptr, &size_k };
        kern->launch(blocks, 1, 1, args, stream);
        gemv_input = A_had_ptr;
    }

    int n_tiles = size_n / 16;
    int k_blocks = size_k / 16;
    bool splitk = exl3_gemv_splitk_enabled() && n_tiles <= EXL3_GEMV_SPLITK_MAX_TILES;
    int lds_core = exl3_gemv_core_mode();

    int warps_per_block = exl3_gemv_rdna_warps(n_tiles, k_blocks);
    int single_t = 1;
    int num_blocks = 0;
    size_t shared_mem_size = 0;

    if (splitk)
    {
        warps_per_block = exl3_gemv_splitk_warps(k_blocks, n_tiles, 1);
        num_blocks = n_tiles;
        shared_mem_size = exl3_gemv_smem_bytes_splitk(lds_core, warps_per_block);
    }
    else
    {
        single_t = exl3_gemv_single_t(lds_core, n_tiles, warps_per_block);
        int n_pairs = (n_tiles + single_t - 1) / single_t;
        num_blocks = (n_pairs + warps_per_block - 1) / warps_per_block;
        shared_mem_size = exl3_gemv_smem_bytes_lds_b(lds_core, warps_per_block);
    }

    int n_kslabs = 1;
    float* kslab_acc = nullptr;
    if (!splitk)
    {
        const size_t w_bytes = ((size_t) size_k * (size_t) size_n * (size_t) bits) >> 3;
        n_kslabs = exl3_gemv_kslab_count(w_bytes, k_blocks);
        if (n_kslabs > 1 && !c_fp32)
        {
            kslab_acc = exl3_gemv_kslab_acc_buf(size_n);
            if (!kslab_acc) n_kslabs = 1;
        }
    }
    const int kb_step = (k_blocks + n_kslabs - 1) / n_kslabs;

    char key[96];
    snprintf(key, sizeof(key), "exl3_gemv_rdna_%s_b%d_f%d_cb%d_w%d",
             splitk ? "sk" : "sw", bits, c_fp32 ? 1 : 0, cb, warps_per_block);
    auto dot_k = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_gemv_rdna.cuh"},
        splitk ? "exl3_gemv_dot_splitk_rtc" : "exl3_gemv_dot_rtc",
        {
            {"KERNEL_KIND", splitk ? "3" : "2"},
            {"K_BITS",      std::to_string(bits)},
            {"K_C_FP32",    c_fp32 ? "1" : "0"},
            {"K_CB",        std::to_string(cb)},
            {"K_WARPS",     std::to_string(warps_per_block)},
        },
        {},
        warps_per_block * 32, 1, 1,
        0
    );
    if (splitk)
    {
        void* dot_args[] = { &gemv_input, &B_ptr, &C_ptr, &size_k, &size_n, &lds_core };
        dot_k->launch(num_blocks, 1, 1, dot_args, stream, (int) shared_mem_size);
    }
    else
    {
        for (int ks = 0; ks < n_kslabs; ++ks)
        {
            int kb_begin = ks * kb_step;
            int kb_end = (kb_begin + kb_step < k_blocks) ? (kb_begin + kb_step) : k_blocks;
            if (kb_begin >= kb_end) break;
            int kslab_flags = (ks > 0 ? 1 : 0) | ((kb_end < k_blocks) ? 2 : 0);
            void* dot_args[] = {
                &gemv_input, &B_ptr, &C_ptr, &size_k, &size_n, &lds_core,
                &single_t, &kb_begin, &kb_end, &kslab_acc, &kslab_flags
            };
            dot_k->launch(num_blocks, 1, 1, dot_args, stream, (int) shared_mem_size);
        }
    }

    if (svh_ptr)
    {
        int warps_needed = size_n / 128;
        int blocks = (warps_needed + 7) / 8;
        auto out_k = rtc_get_or_compile(
            device,
            c_fp32 ? "exl3_gemv_rdna_had_out_f32" : "exl3_gemv_rdna_had_out_f16",
            {"rtc_kernels/exl3_gemv_rdna.cuh"},
            "exl3_gemv_rdna_had_out_rtc",
            {
                {"KERNEL_KIND", "1"},
                {"K_C_FP32",    c_fp32 ? "1" : "0"},
            },
            {},
            256, 1, 1,
            0
        );
        void* out_args[] = { &C_ptr, &svh_ptr, &size_n };
        out_k->launch(blocks, 1, 1, out_args, stream);
    }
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
    (void) has_su_sv;
    exl3_gemv_graph_prewarm(device);
    exl3_gemv_multirow_prewarm(device);

    if (half_k) return false;

    int mode = exl3_gemv_env_mode();
    if (!force && mode == 0) return false;
    if (!force && mode != 2 && !exl3_gemv_rdna_pays(size_k, size_n)) return false;

    const half*     A_ptr     = *(const half* const*)     kernel_args[0];
    const uint16_t* B_ptr     = *(const uint16_t* const*) kernel_args[1];
    void*           C_ptr     = *(void* const*)           kernel_args[2];
    const half*     suh_ptr   = *(const half* const*)     kernel_args[7];
    half*           A_had_ptr = *(half* const*)           kernel_args[8];
    const half*     svh_ptr   = *(const half* const*)     kernel_args[9];

    if (!exl3_gemv_rdna_eligible(size_m, size_k, size_n, K, suh_ptr, A_had_ptr)) return false;

    exl3_gemv_rdna_launch(
        A_ptr, B_ptr, C_ptr, size_k, size_n, K, cb, c_fp32,
        suh_ptr, A_had_ptr, svh_ptr, device, stream);

    if (launched_kernel) *launched_kernel = nullptr;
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
    const Exl3DeviceGuard device_guard(A.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(B, 3);
    TORCH_CHECK_SHAPES(A, -1, B, 0, 16);
    TORCH_CHECK_SHAPES(C, -1, B, 1, 16);
    TORCH_CHECK_DTYPE(A, kHalf);
    TORCH_CHECK_DTYPE(B, kShort);
    bool c_fp32 = C.dtype() == at::kFloat;
    if (!c_fp32) TORCH_CHECK_DTYPE(C, kHalf);
    TORCH_CHECK(!(mcg && mul1), "Specified both mcg and mul1")

    const half* suh_ptr = (const half*) OPTPTR(suh);
    half* A_had_ptr = (half*) OPTPTR(A_had);
    const half* svh_ptr = (const half*) OPTPTR(svh);
    TORCH_CHECK(suh.has_value() && A_had.has_value() && svh.has_value(), "exl3_gemv requires suh, A_had and svh");

    int size_m = 1;
    int dim = A.dim();
    for (int d = 0; d < dim - 1; ++d) size_m *= A.size(d);
    int size_k = A.size(-1);
    int size_n = B.size(1) * 16;
    TORCH_CHECK(C.numel() >= (int64_t) size_m * size_n, "exl3_gemv: C must hold one output row per row of A");
    TORCH_CHECK(B.size(2) % 16 == 0, "exl3_gemv: half-integer bitrates are not supported by the RDNA GEMV kernel "
                "(exl3_gemm runs them on the cooperative GEMM)");
    int K = B.size(2) / 16;

    int cb = 0;
    if (mcg) cb = 1;
    if (mul1) cb = 2;

    if (!size_m || !size_n) return;
    if (!size_k)
    {
        cuda_check(cudaMemsetAsync(C.data_ptr(), 0, (size_t) size_m * size_n * C.element_size(), stream));
        return;
    }

    TORCH_CHECK(exl3_gemv_rdna_eligible(size_m, size_k, size_n, K, suh_ptr, A_had_ptr),
        "exl3_gemv: call is not eligible for the RDNA GEMV kernel "
        "(requires size_m == 1, 1 <= K <= 8, size_k % 128 == 0, size_n % 128 == 0)");

    exl3_gemv_rdna_launch(
        (const half*) A.data_ptr(),
        (const uint16_t*) B.data_ptr(),
        (void*) C.data_ptr(),
        size_k, size_n, K, cb, c_fp32,
        suh_ptr, A_had_ptr, svh_ptr,
        A.get_device(), stream);

    cuda_check(cudaPeekAtLastError());
}

// =============================================================================
// Graph-captured GEMV
// =============================================================================

static bool exl3_gemv_graph_enabled()
{
    const char* env = std::getenv("EXL3_GEMV_GRAPH");
    if (!env) return true;
    return atoi(env) != 0;
}

static Exl3GemvGraphParams* exl3_gemv_graph_param_block(int device, bool allow_alloc)
{
    static std::mutex mtx;
    static Exl3GemvGraphParams* blocks[64] = {};
    if (device < 0 || device >= 64) return nullptr;
    std::lock_guard<std::mutex> lock(mtx);
    if (!blocks[device] && allow_alloc)
    {
        void* p = nullptr;
        if (cudaMalloc(&p, sizeof(Exl3GemvGraphParams)) != cudaSuccess)
        {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (cudaMemset(p, 0, sizeof(Exl3GemvGraphParams)) != cudaSuccess)
        {
            (void) cudaGetLastError();
            cudaFree(p);
            return nullptr;
        }
        blocks[device] = (Exl3GemvGraphParams*) p;
    }
    return blocks[device];
}

static void exl3_gemv_graph_prewarm(int device)
{
    (void) exl3_gemv_graph_param_block(device, true);
}

static void exl3_gemv_graph_record_sites(Graph* graph, void* k)
{
    graph->record_param(k, GP_gemm_A, 0);
    graph->record_param(k, GP_gemm_B_trellis, 1);
    graph->record_param(k, GP_gemm_C, 2);
    graph->record_param(k, GP_gemm_B_suh, 3);
    graph->record_param(k, GP_gemm_A_had, 4);
    graph->record_param(k, GP_gemm_B_svh, 5);
    graph->record_param(k, GP_end, 0);
}

bool exl3_gemv_graph_try_launch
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
    int cb,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    if (size_m != 1) return false;
    if (K < 1 || K > 8) return false;
    if (size_k % 128 || size_n % 128) return false;
    if (!suh_ptr || !A_had_ptr || !svh_ptr) return false;

    int mode = exl3_gemv_env_mode();
    if (mode == 0) return false;
    if (mode != 2 && !exl3_gemv_rdna_pays(size_k, size_n)) return false;
    if (!exl3_gemv_graph_enabled()) return false;

    Exl3GemvGraphParams* pb = exl3_gemv_graph_param_block(device, false);
    if (!pb) return false;

    const bool fuse_out = exl3_gemv_fuse_out_enabled() && size_n / 128 <= EXL3_GEMV_SEG_COUNTERS;
    int fuse_out_i = fuse_out ? 1 : 0;

    {
        int n_tiles = size_n / 16;
        int k_blocks = size_k / 16;
        bool splitk = exl3_gemv_splitk_enabled() && n_tiles <= EXL3_GEMV_SPLITK_MAX_TILES;

        int warps_per_block = exl3_gemv_rdna_warps(n_tiles, k_blocks);
        int num_blocks = (n_tiles + warps_per_block - 1) / warps_per_block;
        if (splitk)
        {
            warps_per_block = exl3_gemv_splitk_warps(k_blocks, n_tiles, 1);
            num_blocks = n_tiles;
        }
        int lds_core = exl3_gemv_core_mode();
        size_t smem = exl3_gemv_smem_bytes_fused(lds_core, warps_per_block, splitk, size_k);

        char key[96];
        snprintf(key, sizeof(key), "exl3_gemv_graph_%s_b%d_f%d_cb%d_w%d",
                 splitk ? "sk" : "sw", K, c_fp32 ? 1 : 0, cb, warps_per_block);
        auto kern = rtc_get_or_compile(
            device,
            key,
            {"rtc_kernels/exl3_gemv_rdna.cuh"},
            splitk ? "exl3_gemv_graph_dot_splitk_rtc" : "exl3_gemv_graph_dot_rtc",
            {
                {"KERNEL_KIND", splitk ? "5" : "4"},
                {"K_BITS",      std::to_string(K)},
                {"K_C_FP32",    c_fp32 ? "1" : "0"},
                {"K_CB",        std::to_string(cb)},
                {"K_WARPS",     std::to_string(warps_per_block)},
            },
            {},
            warps_per_block * 32, 1, 1,
            0
        );
        void* args[] = {
            &A_ptr, &B_ptr, &C_ptr, &suh_ptr, &A_had_ptr, &svh_ptr, &pb,
            &size_k, &size_n, &lds_core, &fuse_out_i
        };
        kern->launch(num_blocks, 1, 1, args, stream, (int) smem);
        if (graph) exl3_gemv_graph_record_sites(graph, kern->handle());
    }

    if (fuse_out) return true;

    {
        int blocks = CEIL_DIVIDE((size_n / 128) * 32, 256);
        auto out_k = rtc_get_or_compile(
            device,
            c_fp32 ? "exl3_gemv_graph_had_out_f32" : "exl3_gemv_graph_had_out_f16",
            {"rtc_kernels/exl3_gemv_rdna.cuh"},
            "exl3_gemv_graph_had_out_rtc",
            {
                {"KERNEL_KIND", "6"},
                {"K_C_FP32",    c_fp32 ? "1" : "0"},
            },
            {},
            256, 1, 1,
            0
        );
        void* out_args[] = { &pb, &size_n };
        out_k->launch(blocks, 1, 1, out_args, stream);
    }

    return true;
}
