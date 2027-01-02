// =============================================================================
// Pure-C++ RDNA multi-row GEMV, fused GDN conv1d, and 4-launch MoE decode (hipRTC)
// =============================================================================
// Kernels live in rtc_kernels/exl3_gemv_multirow_rdna.cuh.

#include <cuda_fp16.h>
#include "../../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include "../../rtc_kernel.h"
#include "../../util.h"
#include "../../graph.cuh"
#include "../../quant/exl3_moe_coop.cuh"
#include "exl3_mgemv_rdna.cuh"
#include "exl3_gemv_multirow_rdna.cuh"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

int exl3_gemv_max_m()
{
    const char* env = std::getenv("EXL3_GEMV_MAX_M");
    if (!env) return 8;
    int v = atoi(env);
    return v < 1 ? 1 : (v > 8 ? 8 : v);
}

static bool exl3_gemv_mr_m1_enabled()
{
    const char* env = std::getenv("EXL3_GEMV_MR_M1");
    if (!env) return true;
    return atoi(env) != 0;
}

static bool exl3_gemv_mr_weighted_enabled()
{
    static const bool on = []
    {
        const char* env = std::getenv("EXL3_ROCM_MR_WEIGHTED");
        return !env || atoi(env) != 0;
    }();
    return on;
}

static inline int exl3_gemv_mr_min_m(int n_tiles)
{
    return (exl3_gemv_mr_m1_enabled() && n_tiles <= EXL3_GEMV_SPLITK_MAX_TILES) ? 1 : 2;
}

bool exl3_rocm_half_gemv_enabled()
{
    const char* env = std::getenv("EXL3_ROCM_HALF_GEMV");
    return !env || atoi(env) != 0;
}

static inline bool exl3_gemv_mr_k_ok(int K, int cb)
{
    if (K >= 1 && K <= 8) return true;
    return K >= EXL3_HALF_BITS(1) && K <= EXL3_HALF_BITS(3) && cb == 2;
}

// ABI-identical to RtcExl3GemvMrParams in rtc_headers/rtc_gemv_rdna_core.cuh.
struct Exl3GemvMrParams
{
    const uint16_t* B;
    void* C;
    half* A_had;
    const half* svh;
    void* Cm;
    const int64_t* indices;
    const half* weights;
    void* conv_state;
    const int* conv_slots;
    int seg_counters[EXL3_MGEMV_SEG_COUNTERS];
    int red_counters[EXL3_MGEMV_RED_COUNTERS];
    int moe_num_groups;
    int moe_active_slots;
    uint64_t moe_active_mask;
    int moe_group_expert[64];
    int moe_group_count[64];
    int moe_group_slots[64][8];
    float fold_gate[64];
    int fold_red_target;
};

static Exl3GemvMrParams* exl3_gemv_mr_param_block_slot(int device, int slot, bool allow_alloc)
{
    static std::mutex mtx;
    static Exl3GemvMrParams* blocks[64][2] = {};
    if (device < 0 || device >= 64 || slot < 0 || slot >= 2) return nullptr;
    std::lock_guard<std::mutex> lock(mtx);
    if (!blocks[device][slot] && allow_alloc)
    {
        void* p = nullptr;
        if (cudaMalloc(&p, sizeof(Exl3GemvMrParams)) != cudaSuccess)
        {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (cudaMemset(p, 0, sizeof(Exl3GemvMrParams)) != cudaSuccess)
        {
            (void) cudaGetLastError();
            cudaFree(p);
            return nullptr;
        }
        blocks[device][slot] = (Exl3GemvMrParams*) p;
    }
    return blocks[device][slot];
}

static Exl3GemvMrParams* exl3_gemv_mr_param_block(int device, bool allow_alloc)
{
    return exl3_gemv_mr_param_block_slot(device, 0, allow_alloc);
}

static Exl3GemvMrParams* exl3_moe_dec_param_block(int device, bool allow_alloc)
{
    return exl3_gemv_mr_param_block_slot(device, 1, allow_alloc);
}

void exl3_gemv_multirow_prewarm(int device)
{
    (void) exl3_gemv_mr_param_block(device, true);
    (void) exl3_moe_dec_param_block(device, true);
}

static constexpr size_t EXL3_GEMV_MR_FUSE_IN_MAX_BYTES = 8 * 1024;

static bool exl3_gemv_mr_fuse_in_enabled()
{
    const char* env = std::getenv("EXL3_GEMV_MR_FUSE_IN");
    return env && atoi(env) != 0;
}

static inline size_t exl3_gemv_mr_smem_bytes(int warps, int M)
{
    return (size_t) warps * M * EXL3_GEMV_TILES_TMAX * 16 * sizeof(float);
}

static inline int exl3_gemv_mr_row_tile(int size_m)
{
    return size_m <= 1 ? 1 : (size_m <= 2 ? 2 : (size_m <= 4 ? 4 : 8));
}

static inline int exl3_gemv_mr_warps(int size_k, int n_tiles, int bszm)
{
    if (n_tiles > EXL3_GEMV_SPLITK_MAX_TILES) return 4;
    return exl3_gemv_splitk_warps(size_k / 16, n_tiles, bszm);
}

static int exl3_rocm_moe_group_mode()
{
    const char* env = std::getenv("EXL3_ROCM_MOE_GROUP");
    if (!env) return -1;
    return atoi(env) != 0 ? 1 : 0;
}

// =============================================================================
// 1. Single-matrix multi-row GEMV
// =============================================================================

bool exl3_gemv_multirow_try_launch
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
    if (size_m < exl3_gemv_mr_min_m(size_n / 16) || size_m > exl3_gemv_max_m()) return false;
    if (!exl3_gemv_mr_k_ok(K, cb)) return false;
    if (size_k % 128 || size_n % 128) return false;
    if (!suh_ptr || !A_had_ptr || !svh_ptr) return false;
    if (size_n / 128 > EXL3_MGEMV_SEG_COUNTERS) return false;
    Exl3GemvMrParams* pb = exl3_gemv_mr_param_block(device, graph == nullptr);
    if (!pb) return false;

    const char* a_lo = (const char*) A_ptr;
    const char* a_hi = a_lo + (size_t) size_m * size_k * sizeof(half);
    const char* c_lo = (const char*) C_ptr;
    const char* c_hi = c_lo + (size_t) size_m * size_n * (c_fp32 ? sizeof(float) : sizeof(half));
    const bool c_over_a = c_lo < a_hi && a_lo < c_hi;
    if (exl3_gemv_mr_fuse_in_enabled() && !c_over_a && m_tile <= 4)
    {
        int n_tiles = size_n / 16;
        int warps = exl3_gemv_mr_warps(size_k, n_tiles, 1, m_tile);
        size_t smem = exl3_gemv_mr_smem_bytes(warps, m_tile) + (size_t) size_m * size_k * sizeof(half);
        if (smem <= EXL3_GEMV_MR_FUSE_IN_MAX_BYTES)
        {
            int core = exl3_gemv_core_mode();
            int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, 1, warps);
            char key[96];
            snprintf(key, sizeof(key), "exl3_gemv_mr_fused_single_b%d_f%d_cb%d_w%d_m%d",
                     K, c_fp32 ? 1 : 0, cb, warps, m_tile);
            auto fused_k = rtc_get_or_compile(
                device,
                key,
                {"rtc_kernels/exl3_gemv_multirow_rdna.cuh"},
                "exl3_gemv_mr_fused_single_rtc",
                {
                    {"KERNEL_KIND", "10"},
                    {"K_BITS",      std::to_string(K)},
                    {"K_C_FP32",    c_fp32 ? "1" : "0"},
                    {"K_CB",        std::to_string(cb)},
                    {"K_WARPS",     std::to_string(warps)},
                    {"K_M",         std::to_string(m_tile)},
                },
                {},
                warps * 32, 1, 1,
                0
            );
            void* args[] = {
                &A_ptr, &B_ptr, &C_ptr, &suh_ptr, &A_had_ptr, &svh_ptr,
                &pb, &size_k, &size_n, &size_m, &core, &tpb
            };
            fused_k->launch(n_tiles / tpb, 1, 1, args, stream, (int) smem);
            if (graph)
            {
                void* k = fused_k->handle();
                graph->record_param(k, GP_gemm_A, 0);
                graph->record_param(k, GP_gemm_B_trellis, 1);
                graph->record_param(k, GP_gemm_C, 2);
                graph->record_param(k, GP_gemm_B_suh, 3);
                graph->record_param(k, GP_gemm_A_had, 4);
                graph->record_param(k, GP_gemm_B_svh, 5);
                graph->record_param(k, GP_end, 0);
            }
            return true;
        }
    }

    // 1. Rotation + patch sites
    {
        int blocks = CEIL_DIVIDE(size_m * (size_k / 128) * 32, 256);
        auto had_k = rtc_get_or_compile(
            device,
            "exl3_gemv_mr_had_in_single",
            {"rtc_kernels/exl3_gemv_multirow_rdna.cuh"},
            "exl3_gemv_mr_had_in_single_rtc",
            {{"KERNEL_KIND", "0"}},
            {},
            256, 1, 1,
            0
        );
        void* args[] = { &A_ptr, &B_ptr, &C_ptr, &suh_ptr, &A_had_ptr, &svh_ptr, &pb, &size_k, &size_m };
        had_k->launch(blocks, 1, 1, args, stream);
        if (graph)
        {
            void* k = had_k->handle();
            graph->record_param(k, GP_gemm_A, 0);
            graph->record_param(k, GP_gemm_B_trellis, 1);
            graph->record_param(k, GP_gemm_C, 2);
            graph->record_param(k, GP_gemm_B_suh, 3);
            graph->record_param(k, GP_gemm_A_had, 4);
            graph->record_param(k, GP_gemm_B_svh, 5);
            graph->record_param(k, GP_end, 0);
        }
    }

    // 2. GEMV, M rows per warp, fused output epilogue
    {
        int n_tiles = size_n / 16;
        int warps = exl3_gemv_mr_warps(size_k, n_tiles, 1);
        int m_tile = exl3_gemv_mr_row_tile(size_m);
        int core = exl3_gemv_core_mode();
        int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, 1, warps);
        size_t smem = exl3_gemv_mr_smem_bytes(warps, m_tile);

        char key[96];
        snprintf(key, sizeof(key), "exl3_gemv_mr_single_b%d_f%d_cb%d_w%d_m%d",
                 K, c_fp32 ? 1 : 0, cb, warps, m_tile);
        auto dot_k = rtc_get_or_compile(
            device,
            key,
            {"rtc_kernels/exl3_gemv_multirow_rdna.cuh"},
            "exl3_gemv_mr_dot_single_rtc",
            {
                {"KERNEL_KIND", "3"},
                {"K_BITS",      std::to_string(K)},
                {"K_C_FP32",    c_fp32 ? "1" : "0"},
                {"K_CB",        std::to_string(cb)},
                {"K_WARPS",     std::to_string(warps)},
                {"K_M",         std::to_string(m_tile)},
            },
            {},
            warps * 32, 1, 1,
            0
        );
        void* args[] = { &pb, &size_k, &size_n, &size_m, &core, &tpb };
        dot_k->launch(n_tiles / tpb, 1, 1, args, stream, (int) smem);
    }
    return true;
}

// =============================================================================
// 2. Multi-matrix multi-row GEMV
// =============================================================================

bool exl3_mgemv_multirow_try_launch
(
    const half* A_ptr,
    const uintptr_t* B_ptr_ptr,
    void* C_ptr,
    const uintptr_t* suh_ptr_ptr,
    half* A_had_ptr,
    const uintptr_t* svh_ptr_ptr,
    const int64_t* indices_ptr,
    const half* weights_ptr,
    int size_m,
    int size_k,
    int size_n,
    int K,
    int cb,
    bool c_fp32,
    int bszm_in,
    int bszm_out,
    int min_index,
    int max_index,
    int num_tokens,
    const int* size_n_list,
    void** c_list,
    const int* n_stride_list,
    const int* had_src_list,
    int num_had_src,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    if (size_m < exl3_gemv_mr_min_m(size_n / 16) || size_m > exl3_gemv_max_m()) return false;
    if (!exl3_gemv_mr_k_ok(K, cb)) return false;
    if (size_k % 128 || size_n % 128) return false;
    const bool weighted = weights_ptr != nullptr;
    if (weighted && (size_m != 1 || !exl3_gemv_mr_weighted_enabled())) return false;
    if (weighted)
    {
        const char* mg = std::getenv("EXL3_MGEMV");
        if (mg && atoi(mg) == 0) return false;
    }
    if (num_tokens < 1 || (num_tokens != 1 && min_index >= 0)) return false;
    if (weighted && size_n_list) return false;
    if (weighted && (!exl3_gemv_fuse_out_enabled() || size_n / 128 > EXL3_MGEMV_RED_COUNTERS)) return false;
    if ((size_n_list != nullptr) != (c_list != nullptr)) return false;
    if (size_n_list && min_index >= 0) return false;
    if ((had_src_list != nullptr) != (n_stride_list != nullptr)) return false;
    if (had_src_list && (!size_n_list || num_had_src <= 0 || indices_ptr || weighted || min_index >= 0)) return false;
    if (!suh_ptr_ptr || !A_had_ptr || !svh_ptr_ptr) return false;
    int bszm = had_src_list ? bszm_out : MAX(bszm_in, bszm_out);
    if (bszm < 1 || bszm > 128) return false;
    if (bszm * (size_n / 128) > EXL3_MGEMV_SEG_COUNTERS) return false;
    Exl3GemvMrParams* pb = exl3_gemv_mr_param_block(device, graph == nullptr);
    if (!pb) return false;

    // 1. Rotation + patch sites
    {
        int n_slabs = had_src_list ? num_had_src : bszm;
        int blocks = CEIL_DIVIDE(n_slabs * size_m * (size_k / 128) * 32, 256);
        auto had_k = rtc_get_or_compile(
            device,
            "exl3_gemv_mr_had_in_multi",
            {"rtc_kernels/exl3_gemv_multirow_rdna.cuh"},
            "exl3_gemv_mr_had_in_multi_rtc",
            {{"KERNEL_KIND", "1"}},
            {},
            256, 1, 1,
            0
        );
        void* args[] = {
            &A_ptr, &C_ptr, &indices_ptr, &weights_ptr, &pb, &suh_ptr_ptr, &A_had_ptr,
            &size_k, &size_m, &bszm_in, &bszm, &min_index, &max_index, &had_src_list, &num_had_src
        };
        had_k->launch(blocks, 1, 1, args, stream);
        if (graph)
        {
            void* k = had_k->handle();
            graph->record_param(k, GP_mgemm_A, 0);
            graph->record_param(k, GP_mgemm_C, 1);
            graph->record_param(k, GP_mgemm_indices, 2);
            graph->record_param(k, GP_mgemm_weights, 3);
            graph->record_param(k, GP_end, 0);
        }
    }

    // 2. GEMV
    {
        int n_tiles = size_n / 16;
        int bszm_rule = (num_tokens > 1 && bszm % num_tokens == 0) ? bszm / num_tokens : bszm;
        int warps = exl3_gemv_mr_warps(size_k, n_tiles, bszm_rule);
        int m_tile = exl3_gemv_mr_row_tile(size_m);
        int core = exl3_gemv_core_mode();
        int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, bszm, warps);
        int weighted_i = weighted ? 1 : 0;
        size_t smem = exl3_gemv_mr_smem_bytes(warps, m_tile);

        char key[96];
        snprintf(key, sizeof(key), "exl3_gemv_mr_multi_b%d_f%d_cb%d_w%d_m%d",
                 K, c_fp32 ? 1 : 0, cb, warps, m_tile);
        auto dot_k = rtc_get_or_compile(
            device,
            key,
            {"rtc_kernels/exl3_gemv_multirow_rdna.cuh"},
            "exl3_gemv_mr_dot_multi_rtc",
            {
                {"KERNEL_KIND", "4"},
                {"K_BITS",      std::to_string(K)},
                {"K_C_FP32",    c_fp32 ? "1" : "0"},
                {"K_CB",        std::to_string(cb)},
                {"K_WARPS",     std::to_string(warps)},
                {"K_M",         std::to_string(m_tile)},
            },
            {},
            warps * 32, 1, 1,
            0
        );
        void* args[] = {
            &pb, &B_ptr_ptr, &svh_ptr_ptr, &A_had_ptr,
            &size_k, &size_n, &size_m, &bszm, &min_index, &max_index,
            &size_n_list, &c_list, &n_stride_list, &had_src_list,
            &core, &tpb, &num_tokens, &weighted_i
        };
        dot_k->launch(n_tiles / tpb, bszm, 1, args, stream, (int) smem);
    }
    return true;
}

// =============================================================================
// 3. Sliced multi-matrix GEMV with fused GDN causal conv1d + SiLU epilogue
// =============================================================================

bool exl3_mgemv_multirow_conv1d_try_launch
(
    const half* A_ptr,
    const uintptr_t* B_ptr_ptr,
    void* C_ptr,
    const uintptr_t* suh_ptr_ptr,
    half* A_had_ptr,
    const uintptr_t* svh_ptr_ptr,
    const int* size_n_list_ptr,
    void** c_list_ptr,
    const int* n_stride_list_ptr,
    const int* had_src_list_ptr,
    int num_had_src,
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
    int cb,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    (void) C_ptr;
    if (size_m < 1 || size_m > 4 || size_m < exl3_gemv_mr_min_m(size_n / 16) || size_m > exl3_gemv_max_m()) return false;
    if (cb != 2 || !exl3_gemv_mr_k_ok(K, cb)) return false;
    if (size_k % 128 || size_n % 128) return false;
    if (conv_K <= 0 || conv_K > 16 || conv_state_size < conv_K) return false;
    if (conv_bsz != 1 && conv_bsz != size_m) return false;
    if (!size_n_list_ptr || !c_list_ptr || !n_stride_list_ptr || !had_src_list_ptr || num_had_src <= 0) return false;
    if (!conv_col_off_list_ptr || !conv_state_ptr || !conv_weight_ptr || !conv_out_ptr) return false;
    if (!suh_ptr_ptr || !A_had_ptr || !svh_ptr_ptr) return false;
    if (bszm_out < 1 || bszm_out > 128) return false;
    if (bszm_out * (size_n / 128) > EXL3_MGEMV_SEG_COUNTERS) return false;
    Exl3GemvMrParams* pb = exl3_gemv_mr_param_block(device, graph == nullptr);
    if (!pb) return false;

    // 1. Sliced input rotation + graph patch sites
    {
        int blocks = CEIL_DIVIDE(num_had_src * size_m * (size_k / 128) * 32, 256);
        auto had_k = rtc_get_or_compile(
            device,
            "exl3_gemv_mr_had_in_conv1d",
            {"rtc_kernels/exl3_gemv_multirow_rdna.cuh"},
            "exl3_gemv_mr_had_in_conv1d_rtc",
            {{"KERNEL_KIND", "2"}},
            {},
            256, 1, 1,
            0
        );
        void* args[] = {
            &A_ptr, &conv_state_ptr, &conv_slots_ptr, &pb, &suh_ptr_ptr, &A_had_ptr,
            &size_k, &size_m, &bszm_in, &bszm_out, &had_src_list_ptr, &num_had_src
        };
        had_k->launch(blocks, 1, 1, args, stream);
        if (graph)
        {
            void* k = had_k->handle();
            graph->record_param(k, GP_mgemm_A, 0);
            graph->record_param(k, GP_conv1d_state, 1);
            graph->record_param(k, GP_conv1d_slots, 2);
            graph->record_param(k, GP_end, 0);
        }
    }

    // 2. Sliced GEMV with fused output Hadamard + GDN conv1d + SiLU epilogue
    {
        int n_tiles = size_n / 16;
        int warps = exl3_gemv_mr_warps(size_k, n_tiles, bszm_out);
        int m_tile = exl3_gemv_mr_row_tile(size_m);
        if (m_tile > 4) m_tile = 4;
        int core = exl3_gemv_core_mode();
        int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, bszm_out, warps);
        int conv_hist_i = conv_history ? 1 : 0;
        size_t smem = exl3_gemv_mr_smem_bytes(warps, m_tile);

        char key[96];
        snprintf(key, sizeof(key), "exl3_gemv_mr_conv1d_b%d_w%d_m%d", K, warps, m_tile);
        auto dot_k = rtc_get_or_compile(
            device,
            key,
            {"rtc_kernels/exl3_gemv_multirow_rdna.cuh"},
            "exl3_gemv_mr_dot_conv1d_rtc",
            {
                {"KERNEL_KIND", "5"},
                {"K_BITS",      std::to_string(K)},
                {"K_WARPS",     std::to_string(warps)},
                {"K_M",         std::to_string(m_tile)},
            },
            {},
            warps * 32, 1, 1,
            0
        );
        void* args[] = {
            &pb, &B_ptr_ptr, &svh_ptr_ptr, &A_had_ptr, &size_k, &size_n, &size_m,
            &size_n_list_ptr, &c_list_ptr, &n_stride_list_ptr, &had_src_list_ptr,
            &conv_col_off_list_ptr, &conv_weight_ptr, &conv_bias_ptr, &conv_out_ptr,
            &conv_dim, &conv_state_size, &conv_K, &conv_bsz, &conv_hist_i, &core, &tpb
        };
        dot_k->launch(n_tiles / tpb, bszm_out, 1, args, stream, (int) smem);
    }
    return true;
}

// =============================================================================
// 4. Routed-MoE decode in four launches: exl3_rocm_moe_decode
// =============================================================================

static void exl3_moe_dec_launch_dot
(
    Exl3GemvMrParams* pb, const uintptr_t* B_list, const uintptr_t* svh_list, const int64_t* sel,
    const half* weights, const half* A_had, void* C, float* out_dst, int out_ld, int size_k, int size_n, int S, int E,
    int num_tokens, int slots, int top_k, int K, int cb, bool c_fp32, int device, cudaStream_t stream
)
{
    int n_tiles = size_n / 16;
    int warps = exl3_gemv_mr_warps(size_k, n_tiles, top_k);
    int core = exl3_gemv_core_mode();
    int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, slots, warps);
    size_t smem = exl3_gemv_mr_smem_bytes(warps, 1);

    char key[96];
    snprintf(key, sizeof(key), "exl3_moe_dec_dot_b%d_f%d_cb%d_w%d", K, c_fp32 ? 1 : 0, cb, warps);
    auto dot_k = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_gemv_multirow_rdna.cuh"},
        "exl3_moe_dec_dot_rtc",
        {
            {"KERNEL_KIND", "8"},
            {"K_BITS",      std::to_string(K)},
            {"K_C_FP32",    c_fp32 ? "1" : "0"},
            {"K_CB",        std::to_string(cb)},
            {"K_WARPS",     std::to_string(warps)},
        },
        {},
        warps * 32, 1, 1,
        0
    );
    void* args[] = {
        &pb, &B_list, &svh_list, &sel, &weights, &A_had, &C, &out_dst, &out_ld,
        &size_k, &size_n, &S, &E, &num_tokens, &core, &tpb
    };
    dot_k->launch(n_tiles / tpb, slots, 1, args, stream, (int) smem);
}

static void exl3_moe_dec_launch_dot_grouped
(
    Exl3GemvMrParams* pb, const uintptr_t* B_list, const uintptr_t* svh_list,
    const uintptr_t* d_bias_list, const half* weights, const half* A_had, void* C,
    float* out_dst, int out_ld, int size_k, int size_n, int S, int E, int n_proj,
    int num_tokens, int slots, int top_k, int K, int cb, bool c_fp32,
    int max_run, int device, cudaStream_t stream
)
{
    int n_tiles = size_n / 16;
    int warps = exl3_gemv_mr_warps(size_k, n_tiles, top_k);
    int tpb = exl3_gemv_tiles_tpb(EXL3_GEMV_CORE_TILES, device, n_tiles, slots, warps);
    size_t smem = exl3_gemv_mr_smem_bytes(warps, max_run);

    char key[96];
    snprintf(key, sizeof(key), "exl3_moe_dec_grp_b%d_f%d_cb%d_w%d", K, c_fp32 ? 1 : 0, cb, warps);
    auto dot_k = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_gemv_multirow_rdna.cuh"},
        "exl3_moe_dec_dot_grouped_rtc",
        {
            {"KERNEL_KIND", "9"},
            {"K_BITS",      std::to_string(K)},
            {"K_C_FP32",    c_fp32 ? "1" : "0"},
            {"K_CB",        std::to_string(cb)},
            {"K_WARPS",     std::to_string(warps)},
        },
        {},
        warps * 32, 1, 1,
        0
    );
    void* args[] = {
        &pb, &B_list, &svh_list, &d_bias_list, &weights, &A_had, &C, &out_dst, &out_ld,
        &size_k, &size_n, &S, &E, &n_proj, &top_k, &num_tokens, &tpb
    };
    dot_k->launch(n_tiles / tpb, slots, 1, args, stream, (int) smem);
}

bool exl3_rocm_moe_decode_fits(int S, int Hi, int I, int Ho, int K_gu, int cb_gu, int K_d, int cb_d, bool gated)
{
    const int n_proj = gated ? 2 : 1;
    return Hi % 128 == 0 && I % 128 == 0 && Ho % 128 == 0
        && S > 0 && S <= 64
        && n_proj * S <= 128 && n_proj * S * (I / 128) <= EXL3_MGEMV_SEG_COUNTERS && Ho / 128 <= EXL3_MGEMV_RED_COUNTERS
        && S * (Ho / 128) <= EXL3_MGEMV_SEG_COUNTERS
        && I / 16 <= EXL3_GEMV_SPLITK_MAX_TILES && Ho / 16 <= EXL3_GEMV_SPLITK_MAX_TILES
        && cb_gu >= 0 && cb_gu <= 2 && cb_d >= 0 && cb_d <= 2
        && exl3_gemv_mr_k_ok(K_gu, cb_gu) && exl3_gemv_mr_k_ok(K_d, cb_d);
}

void exl3_rocm_moe_decode
(
    const at::Tensor& y,
    const at::Tensor& sel,
    const at::Tensor& weights,
    const at::Tensor& gu_trellis,
    const at::Tensor& gu_suh,
    const at::Tensor& gu_svh,
    const at::Tensor& d_trellis,
    const at::Tensor& d_suh,
    const at::Tensor& d_svh,
    const c10::optional<at::Tensor>& g_bias,
    const c10::optional<at::Tensor>& u_bias,
    const c10::optional<at::Tensor>& d_bias,
    at::Tensor& yh,
    at::Tensor& gu,
    at::Tensor& a_had,
    at::Tensor& out,
    at::Tensor& out_dst,
    int64_t K_gu,
    int64_t cb_gu,
    int64_t K_d,
    int64_t cb_d,
    int64_t act,
    bool gated,
    double act_limit,
    double act_limit2,
    int64_t min_expert,
    int64_t max_expert
)
{
    const Exl3DeviceGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK_DTYPE(weights, kHalf);
    TORCH_CHECK_DTYPE(yh, kHalf);
    TORCH_CHECK_DTYPE(gu, kHalf);
    TORCH_CHECK_DTYPE(a_had, kHalf);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK_DTYPE(out_dst, kFloat);
    TORCH_CHECK(y.is_contiguous() && sel.is_contiguous() && weights.is_contiguous(), "moe_decode: inputs must be contiguous");
    TORCH_CHECK(yh.is_contiguous() && gu.is_contiguous() && a_had.is_contiguous() && out.is_contiguous() && out_dst.is_contiguous(), "moe_decode: buffers must be contiguous");

    int bsz = (int) y.size(0);
    int H_in = (int) y.size(-1);
    int Hi = (int) yh.size(-1);
    int top_k = (int) sel.size(-1);
    int S = bsz * top_k;
    int E = (int) d_trellis.size(0);
    int I = (int) gu.size(-1);
    int Ho = (int) out.size(-1);
    int H = (int) out_dst.size(-1);
    int n_proj = gated ? 2 : 1;
    TORCH_CHECK(H_in <= Hi && out_dst.size(0) == bsz && H <= Ho, "moe_decode: out_dst/input shape");
    TORCH_CHECK(sel.numel() == S && weights.numel() == S, "moe_decode: sel/weights shape");
    TORCH_CHECK(gu_trellis.size(0) == n_proj * E && gu_suh.size(0) == n_proj * E && gu_svh.size(0) == n_proj * E, "moe_decode: gate|up table length");
    TORCH_CHECK(Hi % 128 == 0 && I % 128 == 0 && Ho % 128 == 0, "moe_decode: dims must be multiples of 128");
    TORCH_CHECK(yh.numel() >= (int64_t) n_proj * S * Hi && gu.numel() >= (int64_t) n_proj * S * I
                && a_had.numel() >= (int64_t) S * I && out.numel() >= (int64_t) S * Ho, "moe_decode: scratch too small");
    TORCH_CHECK(S > 0 && S <= 64 && n_proj * S <= 128 && n_proj * S * (I / 128) <= EXL3_MGEMV_SEG_COUNTERS
                && Ho / 128 <= EXL3_MGEMV_RED_COUNTERS && S * (Ho / 128) <= EXL3_MGEMV_SEG_COUNTERS,
                "moe_decode: shape exceeds the arrival counters");
    TORCH_CHECK(I / 16 <= EXL3_GEMV_SPLITK_MAX_TILES && Ho / 16 <= EXL3_GEMV_SPLITK_MAX_TILES, "moe_decode: output too wide");
    TORCH_CHECK(cb_gu >= 0 && cb_gu <= 2 && cb_d >= 0 && cb_d <= 2
                && exl3_gemv_mr_k_ok((int) K_gu, (int) cb_gu) && exl3_gemv_mr_k_ok((int) K_d, (int) cb_d), "moe_decode: K/cb");

    int device = y.get_device();
    Exl3GemvMrParams* pb = exl3_moe_dec_param_block(device, true);
    TORCH_CHECK(pb, "moe_decode: parameter block allocation failed");

    const void* y_p = y.data_ptr();
    const int64_t* sel_p = (const int64_t*) sel.data_ptr();
    const half* weights_p = (const half*) weights.data_ptr();
    const uintptr_t* gu_suh_p = (const uintptr_t*) gu_suh.data_ptr();
    const uintptr_t* d_suh_p = (const uintptr_t*) d_suh.data_ptr();
    const uintptr_t* g_bias_p = (gated && g_bias) ? (const uintptr_t*) g_bias->data_ptr() : nullptr;
    const uintptr_t* u_bias_p = u_bias ? (const uintptr_t*) u_bias->data_ptr() : nullptr;
    const uintptr_t* d_bias_p = d_bias ? (const uintptr_t*) d_bias->data_ptr() : nullptr;
    void* yh_p = yh.data_ptr();
    const void* gu_p = gu.data_ptr();
    void* a_had_p = a_had.data_ptr();

    const bool need_grouped = (min_expert >= 0) || (d_bias_p != nullptr);
    const int grp_mode = exl3_rocm_moe_group_mode();
    const bool want_group = (grp_mode == 1) || (grp_mode < 0 && (bsz >= 4 || (bsz >= 2 && S * 4 >= E)));
    const bool use_grouped = need_grouped || (want_group && bsz > 1 && exl3_gemv_core_mode() == EXL3_GEMV_CORE_TILES);
    int max_run = (bsz <= 1) ? 1 : (bsz <= 2 ? 2 : (bsz <= 4 ? 4 : 8));
    int min_exp_i = (int) min_expert;
    int max_exp_i = (int) max_expert;

    // 1. gate|up input rotation (+ fused 1-block group planner when grouped)
    {
        int rot_blocks = CEIL_DIVIDE(n_proj * S * (Hi / 128) * 32, 256);
        int blocks = rot_blocks + (use_grouped ? 1 : 0);
        int build_groups_i = use_grouped ? 1 : 0;
        auto had_gu_k = rtc_get_or_compile(
            device,
            "exl3_moe_dec_had_gu",
            {"rtc_kernels/exl3_gemv_multirow_rdna.cuh"},
            "exl3_moe_dec_had_gu_rtc",
            {{"KERNEL_KIND", "6"}},
            {},
            256, 1, 1,
            0
        );
        void* args[] = {
            &pb, &y_p, &sel_p, &weights_p, &gu_suh_p, &yh_p,
            &H_in, &Hi, &S, &top_k, &E, &n_proj, &rot_blocks, &build_groups_i,
            &min_exp_i, &max_exp_i, &max_run
        };
        had_gu_k->launch(blocks, 1, 1, args, stream);
    }

    // 2. gate|up (or up-only) GEMV
    if (use_grouped)
    {
        exl3_moe_dec_launch_dot_grouped(pb, (const uintptr_t*) gu_trellis.data_ptr(), (const uintptr_t*) gu_svh.data_ptr(),
            nullptr, nullptr, (const half*) yh.data_ptr(), gu.data_ptr(), nullptr, 0, Hi, I, S, E, n_proj,
            1, n_proj * S, top_k, (int) K_gu, (int) cb_gu, false, max_run, device, stream);
    }
    else
    {
        exl3_moe_dec_launch_dot(pb, (const uintptr_t*) gu_trellis.data_ptr(), (const uintptr_t*) gu_svh.data_ptr(),
            sel_p, nullptr, (const half*) yh.data_ptr(), gu.data_ptr(), nullptr, 0, Hi, I, S, E, 1, n_proj * S, top_k,
            (int) K_gu, (int) cb_gu, false, device, stream);
    }

    // 3. activation (+ optional gate/up biases) + down input rotation
    {
        int blocks = CEIL_DIVIDE(S * (I / 128) * 32, 256);
        int act_i = (int) act;
        int gated_i = gated ? 1 : 0;
        float lim1_f = (float) act_limit;
        float lim2_f = (float) act_limit2;
        auto had_act_k = rtc_get_or_compile(
            device,
            "exl3_moe_dec_had_act",
            {"rtc_kernels/exl3_gemv_multirow_rdna.cuh"},
            "exl3_moe_dec_had_act_rtc",
            {{"KERNEL_KIND", "7"}},
            {},
            256, 1, 1,
            0
        );
        void* args[] = {
            &gu_p, &sel_p, &d_suh_p, &g_bias_p, &u_bias_p, &a_had_p,
            &I, &S, &act_i, &gated_i, &lim1_f, &lim2_f, &min_exp_i, &max_exp_i
        };
        had_act_k->launch(blocks, 1, 1, args, stream);
    }

    // 4. down GEMV, weighted, grouped per token -> trimmed out_dst
    if (use_grouped)
    {
        exl3_moe_dec_launch_dot_grouped(pb, (const uintptr_t*) d_trellis.data_ptr(), (const uintptr_t*) d_svh.data_ptr(),
            d_bias_p, weights_p, (const half*) a_had.data_ptr(), out.data_ptr(), (float*) out_dst.data_ptr(), H,
            I, Ho, S, 0, 1, bsz, S, top_k, (int) K_d, (int) cb_d, true, max_run, device, stream);
    }
    else
    {
        exl3_moe_dec_launch_dot(pb, (const uintptr_t*) d_trellis.data_ptr(), (const uintptr_t*) d_svh.data_ptr(),
            sel_p, weights_p, (const half*) a_had.data_ptr(), out.data_ptr(),
            (float*) out_dst.data_ptr(), H, I, Ho, S, 0, bsz,
            S, top_k, (int) K_d, (int) cb_d, true, device, stream);
    }
    cuda_check(cudaPeekAtLastError());
}

// =============================================================================
// Folded shared-expert MoE decode (EXL3_ROCM_MOE_SH_FOLD, hipRTC)
// =============================================================================

static int exl3_moe_fold_tpb(int core, int device, int n_tiles, int slots, int routed_slots, int warps)
{
    if (core != EXL3_GEMV_CORE_TILES) return 1;
    if (std::getenv("EXL3_GEMV_TILES_T"))
        return exl3_gemv_tiles_tpb(core, device, n_tiles, routed_slots, warps);
    if ((n_tiles % 4) == 0)
    {
        static int mpc[64] = {};
        int sms = 20;
        if (device >= 0 && device < 64)
        {
            if (!mpc[device])
            {
                int v = 0;
                if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || v <= 0)
                {
                    (void) cudaGetLastError();
                    v = 20;
                }
                mpc[device] = v;
            }
            sms = mpc[device];
        }
        const long waves_t4 = (long) (n_tiles / 4) * slots * warps;
        if (waves_t4 >= 1024L * sms / 20) return 4;
    }
    return exl3_gemv_tiles_tpb(core, device, n_tiles, routed_slots, warps);
}

static void exl3_moe_dec_launch_fold
(
    Exl3GemvMrParams* pb, const uintptr_t* B_list, const uintptr_t* svh_list, const int64_t* sel,
    const half* weights, const half* A_src, void* C, float* out_dst, int out_ld, int size_k, int size_n, int S, int E,
    int B, int routed_slots, int top_k, int K, int cb, int device, cudaStream_t stream,
    int min_e, int max_e, int fuse, const uintptr_t* suh_list, float act_limit,
    const uintptr_t* sh_B, const uintptr_t* sh_svh, const uintptr_t* sh_suh, half* sh_gu,
    int I_sh, float sh_act_limit, const half* y, const half* gate_w, int Hi, int K_sh, bool fast_dn
)
{
    const int n_tiles = size_n / 16;
    const int warps = exl3_gemv_mr_warps(size_k, n_tiles, top_k);
    int core = exl3_gemv_core_mode();
    const int slots = routed_slots + (fuse == 1 ? 2 * B : B);
    int tpb = exl3_moe_fold_tpb(core, device, n_tiles, slots, routed_slots, warps);
    int mr = (B > 1 && core == EXL3_GEMV_CORE_TILES) ? 2 : 1;
    const int tmax = (tpb == 4) ? 4 : EXL3_GEMV_TILES_TMAX;
    auto smem_of = [&](int m) {
        int a_len = m * size_k > I_sh ? m * size_k : I_sh;
        return (size_t) warps * m * tmax * 16 * sizeof(float) + (size_t) a_len * sizeof(half);
    };
    while (mr > 1 && smem_of(mr) > 65536) mr /= 2;
    size_t smem = smem_of(mr);
    int fast_dn_i = fast_dn ? 1 : 0;
    int c_fp32_i = (fuse == 2) ? 1 : 0;

    char key[128];
    snprintf(key, sizeof(key), "exl3_moe_fold_b%d_sh%d_f%d_cb%d_w%d_mr%d_t%d",
             K, K_sh, fuse, cb, warps, mr, tmax);
    auto k = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_moe_fold_rdna.cuh"},
        "exl3_moe_dec_dot_fold_rtc",
        {
            {"KERNEL_KIND", "0"},
            {"K_BITS",      std::to_string(K)},
            {"K_C_FP32",    std::to_string(c_fp32_i)},
            {"K_CB",        std::to_string(cb)},
            {"K_WARPS",     std::to_string(warps)},
            {"K_FUSE",      std::to_string(fuse)},
            {"K_MR",        std::to_string(mr)},
            {"K_FOLD_TMAX", std::to_string(tmax)},
            {"K_SH_BITS",   std::to_string(K_sh)},
        },
        {},
        warps * 32, 1, 1,
        0
    );
    void* args[] = {
        &pb, &B_list, &svh_list, &sel, &weights, &A_src, &C, &out_dst,
        &out_ld, &size_k, &size_n, &S, &E, &B, &core, &tpb,
        &min_e, &max_e, &suh_list, &top_k, &act_limit,
        &sh_B, &sh_svh, &sh_suh, &sh_gu, &I_sh, &sh_act_limit, &y, &gate_w, &Hi, &fast_dn_i
    };
    k->launch(n_tiles / tpb, slots, 1, args, stream, (int) smem);
}

bool exl3_rocm_moe_decode_fold_fits(int S, int B, int Hi, int I, int Ho, int K_gu, int K_d, int cb,
                                     int I_sh, int K_sh_gu, int K_sh_d, int cb_sh)
{
    int max_dim = Hi > I ? Hi : I;
    if (I_sh > max_dim) max_dim = I_sh;
    const size_t min_smem = (size_t) 16 * 4 * 16 * sizeof(float)
                          + (size_t) max_dim * sizeof(half);
    return Hi % 128 == 0 && I % 128 == 0 && Ho % 128 == 0
        && S >= 1 && B >= 1
        && min_smem <= 65536
        && I / 16 <= EXL3_GEMV_SPLITK_MAX_TILES && Ho / 16 <= EXL3_GEMV_SPLITK_MAX_TILES
        && Ho / 128 <= EXL3_MGEMV_RED_COUNTERS
        && cb >= 0 && cb <= 2 && cb_sh == cb
        && exl3_gemv_mr_k_ok(K_gu, cb) && exl3_gemv_mr_k_ok(K_d, cb)
        && K_sh_gu >= 2 && K_sh_gu <= 8 && K_sh_d >= 2 && K_sh_d <= 8
        && I_sh % 128 == 0 && I_sh > 0 && I_sh <= I
        && (2 * S + 2 * B) * (I / 128) <= EXL3_MGEMV_SEG_COUNTERS
        && (S + B) * (Ho / 128) <= EXL3_MGEMV_SEG_COUNTERS;
}

void exl3_rocm_moe_decode_fold
(
    const at::Tensor& y, const at::Tensor& sel, const at::Tensor& weights,
    const at::Tensor& gu_trellis, const at::Tensor& gu_suh, const at::Tensor& gu_svh,
    const at::Tensor& d_trellis, const at::Tensor& d_suh, const at::Tensor& d_svh,
    at::Tensor& gu, at::Tensor& out, at::Tensor& out_dst,
    int64_t K_gu, int64_t cb, int64_t K_d, double act_limit, int64_t min_expert, int64_t max_expert,
    const at::Tensor& sh_gu_trellis, const at::Tensor& sh_gu_suh, const at::Tensor& sh_gu_svh,
    const at::Tensor& sh_d_trellis, const at::Tensor& sh_d_suh, const at::Tensor& sh_d_svh,
    at::Tensor& sh_gu, int64_t K_sh_gu, int64_t K_sh_d, double sh_act_limit,
    const c10::optional<at::Tensor>& gate_w
)
{
    const Exl3DeviceGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(out_dst, kFloat);
    TORCH_CHECK(out_dst.is_contiguous(), "moe_decode_fold: out_dst must be contiguous");
    const int bsz = (int) y.size(0);
    const int Hi = (int) y.size(-1);
    const int top_k = (int) sel.size(-1);
    const int S = bsz * top_k;
    const int E = (int) d_trellis.size(0);
    const int I = (int) gu.size(-1);
    const int Ho = (int) out.size(-1);
    const int H = (int) out_dst.size(-1);
    const int I_sh = (int) sh_gu.size(-1);
    TORCH_CHECK(out_dst.size(0) == bsz && H <= Ho, "moe_decode_fold: out_dst shape");
    TORCH_CHECK(exl3_rocm_moe_decode_fold_fits(S, bsz, Hi, I, Ho, (int) K_gu, (int) K_d, (int) cb, I_sh,
                (int) K_sh_gu, (int) K_sh_d, (int) cb), "moe_decode_fold: shape outside the op's bounds");
    TORCH_CHECK(gu.numel() >= (int64_t) 2 * S * I && out.numel() >= (int64_t) (S + bsz) * Ho
                && sh_gu.numel() >= (int64_t) 2 * bsz * I_sh, "moe_decode_fold: scratch too small");
    int device = y.get_device();
    Exl3GemvMrParams* pb = exl3_moe_dec_param_block(device, true);
    TORCH_CHECK(pb, "moe_decode_fold: parameter block allocation failed");
    const int64_t* sel_p = (const int64_t*) sel.data_ptr();
    const half* yp = (const half*) y.data_ptr();
    const half* gw = gate_w ? (const half*) gate_w->data_ptr() : nullptr;

    const int n_tiles_gu = I / 16;
    const int warps_gu = exl3_gemv_mr_warps(Hi, n_tiles_gu, top_k);
    const int tpb_gu = exl3_moe_fold_tpb(exl3_gemv_core_mode(), device, n_tiles_gu, 2 * S + 2 * bsz, 2 * S, warps_gu);
    const bool fast_dn = bsz <= 64 && n_tiles_gu / tpb_gu >= bsz;

    exl3_moe_dec_launch_fold(pb, (const uintptr_t*) gu_trellis.data_ptr(), (const uintptr_t*) gu_svh.data_ptr(),
        sel_p, nullptr, yp, gu.data_ptr(), nullptr, 0, Hi, I, S, E, bsz, 2 * S, top_k, (int) K_gu, (int) cb, device, stream,
        (int) min_expert, (int) max_expert, 1, (const uintptr_t*) gu_suh.data_ptr(), 0.0f,
        (const uintptr_t*) sh_gu_trellis.data_ptr(), (const uintptr_t*) sh_gu_svh.data_ptr(),
        (const uintptr_t*) sh_gu_suh.data_ptr(), (half*) sh_gu.data_ptr(), I_sh, (float) sh_act_limit, yp, gw, Hi,
        (int) K_sh_gu, fast_dn);
    exl3_moe_dec_launch_fold(pb, (const uintptr_t*) d_trellis.data_ptr(), (const uintptr_t*) d_svh.data_ptr(),
        sel_p, (const half*) weights.data_ptr(), (const half*) gu.data_ptr(), out.data_ptr(),
        (float*) out_dst.data_ptr(), H, I, Ho, S, 0, bsz,
        S, top_k, (int) K_d, (int) cb, device, stream, (int) min_expert, (int) max_expert, 2,
        (const uintptr_t*) d_suh.data_ptr(), (float) act_limit,
        (const uintptr_t*) sh_d_trellis.data_ptr(), (const uintptr_t*) sh_d_svh.data_ptr(),
        (const uintptr_t*) sh_d_suh.data_ptr(), (half*) sh_gu.data_ptr(), I_sh, (float) sh_act_limit, yp, gw, Hi,
        (int) K_sh_d, fast_dn);
    cuda_check(cudaPeekAtLastError());
}

// =============================================================================
// Two-launch fused-rotation routed MoE decode (EXL3_MOE_DEC_FUSE_IN, hipRTC)
// =============================================================================

static void exl3_moe_dec_launch_fx
(
    Exl3GemvMrParams* pb, const uintptr_t* B_list, const uintptr_t* svh_list, const int64_t* sel,
    const half* weights, const half* A_src, void* C, float* out_dst, int out_ld, int size_k, int size_n, int S, int E,
    int B, int slots, int top_k, int K, int cb, int device, cudaStream_t stream,
    int min_e, int max_e, int fuse, const uintptr_t* suh_list, float act_limit
)
{
    const int n_tiles = size_n / 16;
    const int warps = exl3_gemv_mr_warps(size_k, n_tiles, top_k);
    int core = exl3_gemv_core_mode();
    int tpb = exl3_moe_fold_tpb(core, device, n_tiles, slots, slots, warps);
    int mr = (B > 1 && core == EXL3_GEMV_CORE_TILES) ? 2 : 1;
    const int tmax = (tpb == 4) ? 4 : EXL3_GEMV_TILES_TMAX;
    auto smem_of = [&](int m) {
        return (size_t) warps * m * tmax * 16 * sizeof(float) + (size_t) (m * size_k) * sizeof(half);
    };
    while (mr > 1 && smem_of(mr) > 65536) mr /= 2;
    size_t smem = smem_of(mr);
    int c_fp32_i = (fuse == 2) ? 1 : 0;

    char key[128];
    snprintf(key, sizeof(key), "exl3_moe_fx_b%d_f%d_cb%d_w%d_mr%d_t%d",
             K, fuse, cb, warps, mr, tmax);
    auto k = rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/exl3_moe_fold_rdna.cuh"},
        "exl3_moe_dec_dot_fx_rtc",
        {
            {"KERNEL_KIND", "1"},
            {"K_BITS",      std::to_string(K)},
            {"K_C_FP32",    std::to_string(c_fp32_i)},
            {"K_CB",        std::to_string(cb)},
            {"K_WARPS",     std::to_string(warps)},
            {"K_FUSE",      std::to_string(fuse)},
            {"K_MR",        std::to_string(mr)},
            {"K_FOLD_TMAX", std::to_string(tmax)},
        },
        {},
        warps * 32, 1, 1,
        0
    );
    void* args[] = {
        &pb, &B_list, &svh_list, &sel, &weights, &A_src, &C, &out_dst,
        &out_ld, &size_k, &size_n, &S, &E, &B, &core, &tpb,
        &min_e, &max_e, &suh_list, &top_k, &act_limit
    };
    k->launch(n_tiles / tpb, slots, 1, args, stream, (int) smem);
}

bool exl3_rocm_moe_decode_fx_fits(int S, int Hi, int I, int Ho, int K_gu, int cb_gu, int K_d, int cb_d)
{
    int max_dim = Hi > I ? Hi : I;
    const size_t min_smem = (size_t) 16 * 4 * 16 * sizeof(float)
                          + (size_t) max_dim * sizeof(half);
    return Hi % 128 == 0 && I % 128 == 0 && Ho % 128 == 0
        && S >= 1
        && min_smem <= 65536
        && I / 16 <= EXL3_GEMV_SPLITK_MAX_TILES && Ho / 16 <= EXL3_GEMV_SPLITK_MAX_TILES
        && Ho / 128 <= EXL3_MGEMV_RED_COUNTERS
        && cb_gu >= 0 && cb_gu <= 2 && cb_d >= 0 && cb_d <= 2
        && exl3_gemv_mr_k_ok(K_gu, cb_gu) && exl3_gemv_mr_k_ok(K_d, cb_d)
        && 2 * S * (I / 128) <= EXL3_MGEMV_SEG_COUNTERS
        && S * (Ho / 128) <= EXL3_MGEMV_SEG_COUNTERS;
}

void exl3_rocm_moe_decode_fx
(
    const at::Tensor& y, const at::Tensor& sel, const at::Tensor& weights,
    const at::Tensor& gu_trellis, const at::Tensor& gu_suh, const at::Tensor& gu_svh,
    const at::Tensor& d_trellis, const at::Tensor& d_suh, const at::Tensor& d_svh,
    at::Tensor& gu, at::Tensor& out, at::Tensor& out_dst,
    int64_t K_gu, int64_t cb_gu, int64_t K_d, int64_t cb_d,
    double act_limit, int64_t min_expert, int64_t max_expert
)
{
    const Exl3DeviceGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(out_dst, kFloat);
    TORCH_CHECK(out_dst.is_contiguous(), "moe_decode_fx: out_dst must be contiguous");
    const int bsz = (int) y.size(0);
    const int Hi = (int) y.size(-1);
    const int top_k = (int) sel.size(-1);
    const int S = bsz * top_k;
    const int E = (int) d_trellis.size(0);
    const int I = (int) gu.size(-1);
    const int Ho = (int) out.size(-1);
    const int H = (int) out_dst.size(-1);
    TORCH_CHECK(out_dst.size(0) == bsz && H <= Ho, "moe_decode_fx: out_dst shape");
    TORCH_CHECK(exl3_rocm_moe_decode_fx_fits(S, Hi, I, Ho, (int) K_gu, (int) cb_gu, (int) K_d, (int) cb_d),
                "moe_decode_fx: shape outside the op's bounds");
    TORCH_CHECK(gu.numel() >= (int64_t) 2 * S * I && out.numel() >= (int64_t) S * Ho,
                "moe_decode_fx: scratch too small");
    int device = y.get_device();
    Exl3GemvMrParams* pb = exl3_moe_dec_param_block(device, true);
    TORCH_CHECK(pb, "moe_decode_fx: parameter block allocation failed");
    const int64_t* sel_p = (const int64_t*) sel.data_ptr();

    exl3_moe_dec_launch_fx(pb, (const uintptr_t*) gu_trellis.data_ptr(), (const uintptr_t*) gu_svh.data_ptr(),
        sel_p, nullptr, (const half*) y.data_ptr(), gu.data_ptr(), nullptr, 0, Hi, I, S, E, bsz, 2 * S, top_k,
        (int) K_gu, (int) cb_gu, device, stream, (int) min_expert, (int) max_expert, 1,
        (const uintptr_t*) gu_suh.data_ptr(), 0.0f);
    exl3_moe_dec_launch_fx(pb, (const uintptr_t*) d_trellis.data_ptr(), (const uintptr_t*) d_svh.data_ptr(),
        sel_p, (const half*) weights.data_ptr(), (const half*) gu.data_ptr(), out.data_ptr(),
        (float*) out_dst.data_ptr(), H, I, Ho, S, 0, bsz, S, top_k,
        (int) K_d, (int) cb_d, device, stream, (int) min_expert, (int) max_expert, 2,
        (const uintptr_t*) d_suh.data_ptr(), (float) act_limit);
    cuda_check(cudaPeekAtLastError());
}
