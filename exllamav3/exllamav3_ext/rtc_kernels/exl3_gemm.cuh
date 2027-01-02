// Runtime-compiled (NVRTC & hipRTC) EXL3 GEMM, MGEMM, and Split-K GEMM kernels.
// Zero system headers.
//
// Required compile-time defines (-D):
//   KERNEL_KIND :
//     0 -> exl3_gemm_rtc         (cooperative Stream-K GEMM, CUDA MMA & RDNA WMMA)
//     1 -> exl3_mgemm_rtc        (cooperative multi-matrix / sliced GEMM, CUDA MMA & RDNA WMMA)
//     2 -> exl3_gemm_splitk_rtc  (non-cooperative Split-K GEMM for M <= 16, CUDA only)
//   K_BITS      : 1..8
//   K_HALF      : 0 or 1
//   K_C_FP32    : 0 or 1
//   K_CB        : 0 (3inst), 1 (mcg), 2 (mul1)
//
//   For KERNEL_KIND 0 or 1:
//     K_TM, K_TK, K_TN, K_SH_STAGES, K_FRAG_STAGES
//   For KERNEL_KIND 2:
//     K_TN, K_KSTEP, K_SH_STAGES, K_THREADS, K_MIN_BLKS

#include "rtc_compat.cuh"

#if KERNEL_KIND == 0 || KERNEL_KIND == 1
    #if RTC_ROCM
        #include "rtc_kernels/exl3_gemm_inner_rdna.cuh"
    #else
        #include "rtc_kernels/exl3_gemm_inner_cuda.cuh"
    #endif
#elif KERNEL_KIND == 2
    #include "rtc_kernels/exl3_gemm_splitk.cuh"
#endif

// Partial-sum slot args on CUDA SM > 890 (Hopper/Blackwell)
#if !RTC_ROCM && (RTC_SM > 890)
    #define RTC_EXL3_SLOT_ARGS(base) \
        , (K_TM == 16 && size_m <= RTC_SLOT_ROWS \
           && (size_t) gridDim.x * gridDim.z * (RTC_SLOT_ROWS * K_TN) <= RTC_SLOT_FLOATS) \
              ? (float*) (locks + RTC_SLOT_OFFSET) : nullptr \
        , (base)
#else
    #define RTC_EXL3_SLOT_ARGS(base)
#endif

#define RTC_EXL3_GRID_SYNC() rtc_grid_sync((u32*) (locks + RTC_GRID_BARRIER_OFFSET))

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(RTC_EXL3_GEMM_BASE_THREADS * K_TK / 16)
void exl3_gemm_rtc
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    void* __restrict__ C,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks,
    const rtc_half* __restrict__ suh,
    rtc_half* __restrict__ A_had,
    const rtc_half* __restrict__ svh
)
{
    {
        int total_warps = size_m * size_k / 128;
        int warps_grid = gridDim.x * blockDim.x / 32;
        int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;

        for (; this_warp < total_warps; this_warp += warps_grid)
            rtc_had_hf_r_128_inner<true, false>(
                A + this_warp * 128,
                A_had + this_warp * 128,
                suh + (this_warp * 128) % size_k,
                0.088388347648f
            );

        RTC_EXL3_GRID_SYNC();
        A = A_had;
    }

    int size_m_ = size_m;
    const rtc_half* A_ = A;
    void* C_ = C;

    while (size_m_ > 0)
    {
        exl3_gemm_kernel_inner_rtc
        <K_BITS, (K_HALF != 0), (K_C_FP32 != 0), K_CB, K_TM, K_TK, K_TN, K_SH_STAGES, K_FRAG_STAGES, true>
        (A_, B, C_, RTC_MIN(size_m_, K_TM), size_k, size_n, locks, svh, 0 RTC_EXL3_SLOT_ARGS(0));

        A_ += K_TM * size_k;
        if constexpr (K_C_FP32 != 0) C_ = (void*) (((float*) C_) + K_TM * size_n);
        else                         C_ = (void*) (((rtc_half*) C_) + K_TM * size_n);
        size_m_ -= K_TM;

        if (size_m_ > 0)
            RTC_EXL3_GRID_SYNC();
    }
}

#elif KERNEL_KIND == 1

static __device__ i64 v_indices[128];
static __device__ rtc_half v_weights[128];
static __device__ int bszm_sync;

extern "C" __global__ __launch_bounds__(RTC_EXL3_GEMM_BASE_THREADS * K_TK / 16)
void exl3_mgemm_rtc
(
    const rtc_half* __restrict__ A,
    const u16** __restrict__ B_list,
    void* __restrict__ C,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks,
    const rtc_half** __restrict__ suh_list,
    rtc_half* __restrict__ A_had,
    const rtc_half** __restrict__ svh_list,
    i64* B_indices,
    rtc_half* B_weights,
    const int bszm_in,
    const int bszm_out,
    const int min_index,
    const int max_index,
    const int num_tokens,
    const int* __restrict__ size_n_list,
    void** __restrict__ C_list,
    const int* __restrict__ n_stride_list,
    const int* __restrict__ had_src_list,
    const int num_had_src
)
{
    auto cur_bszm = [&]() -> int {
        return min_index >= 0 ? bszm_sync : RTC_MAX(bszm_in, bszm_out);
    };
    auto cur_indices = [&]() -> const i64* {
        return min_index >= 0 ? (const i64*) v_indices : (const i64*) B_indices;
    };
    auto cur_weights = [&]() -> const rtc_half* {
        return (min_index >= 0 && B_weights) ? (const rtc_half*) v_weights : (const rtc_half*) B_weights;
    };

#if (!RTC_ROCM && (RTC_SM > 890)) || RTC_ROCM
    int* barrier_counters_sense = locks + RTC_BARRIER_LOCKS_OFFSET;
#endif

    if (min_index >= 0)
    {
        int bszm_init = RTC_MAX(bszm_in, bszm_out);
        if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && threadIdx.x == 0)
        {
            if (num_tokens > 1)
            {
                for (int i = 0; i < bszm_init; ++i)
                {
                    int idx = (int) B_indices[i];
                    bool keep = idx >= min_index && idx < max_index;
                    v_indices[i] = keep ? (i64) (idx - min_index) : -1;
                    if (B_weights) v_weights[i] = keep ? B_weights[i] : rtc_f_to_h(0.0f);
                }
                bszm_sync = bszm_init;
            }
            else
            {
                int j = 0;
                for (int i = 0; i < bszm_init; ++i)
                {
                    int idx = (int) B_indices[i];
                    if (idx >= min_index && idx < max_index)
                    {
                        v_indices[j] = (i64) (idx - min_index);
                        if (B_weights) v_weights[j] = B_weights[i];
                        j++;
                    }
                }
                bszm_sync = j;
                for (; j < bszm_init; ++j)
                    v_indices[j] = -1;
            }
        }
        rtc_threadfence();
        RTC_EXL3_GRID_SYNC();
    }

    if (had_src_list)
    {
        int total_warps = size_m * size_k / 128;
        int warps_grid = gridDim.x * gridDim.z * blockDim.x / 32;
        int this_warp = threadIdx.x / 32 + blockDim.x / 32 * (blockIdx.x + gridDim.x * blockIdx.z);
        for (; this_warp < num_had_src * total_warps; this_warp += warps_grid)
        {
            int src = this_warp / total_warps;
            int w = this_warp - src * total_warps;
            const rtc_half* A_src = bszm_in > 1 ? A + had_src_list[bszm_out + src] * size_m * size_k : A;
            rtc_had_hf_r_128_inner<true, false>(
                A_src + w * 128,
                A_had + src * size_m * size_k + w * 128,
                suh_list[src] + (w * 128) % size_k,
                0.088388347648f
            );
        }
        RTC_EXL3_GRID_SYNC();
    }

#if !RTC_ROCM
    // Keep outer loop indices in shared memory on CUDA so they don't add live registers across
    // exl3_gemm_kernel_inner_rtc (avoiding 8-48 B stack spills on 512-thread shapes). On ROCm,
    // RDNA3 shapes can use the full 64 KiB LDS dynamically, so keep loop indices in registers.
    __shared__ int sh_i;
    __shared__ int sh_m_off;
    if (threadIdx.x == 0) sh_i = 0;
    __syncthreads();
    while (sh_i < cur_bszm())
    {
        const int i_cur = sh_i;
#else
    for (int i_cur = 0; i_cur < cur_bszm(); i_cur += (int) gridDim.z)
    {
#endif
        if (!had_src_list)
        {
            int j = i_cur + (int) blockIdx.z;
            const i64* idx_p = cur_indices();
            int mat_index = (j < cur_bszm()) ? (idx_p ? (int) idx_p[j] : j) : -1;
            const u16* B = mat_index >= 0 ? B_list[mat_index] : nullptr;
            if (B)
            {
                int total_warps = size_m * size_k / 128;
                int warps_grid = gridDim.x * blockDim.x / 32;
                int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;

                const rtc_half* suh = suh_list[mat_index];
                const rtc_half* A_ = bszm_in == 1 ? A : A + j * size_m * size_k;
                rtc_half* A_had_ = A_had + j * size_m * size_k;

                for (; this_warp < total_warps; this_warp += warps_grid)
                    rtc_had_hf_r_128_inner<true, false>(
                        A_ + this_warp * 128,
                        A_had_ + this_warp * 128,
                        suh + (this_warp * 128) % size_k,
                        0.088388347648f
                    );
            }
        }

#if !RTC_ROCM
        if (threadIdx.x == 0) sh_m_off = 0;
#endif
#if (!RTC_ROCM && (RTC_SM > 890)) || RTC_ROCM
        rtc_group_barrier(blockIdx.z, gridDim.x, barrier_counters_sense);
#else
        RTC_EXL3_GRID_SYNC();
#endif

#if !RTC_ROCM
        while (sh_m_off < size_m)
        {
            int m_off = sh_m_off;
            int j = sh_i + (int) blockIdx.z;
#else
        for (int m_off = 0; m_off < size_m; m_off += K_TM)
        {
            int j = i_cur + (int) blockIdx.z;
#endif
            const i64* idx_p = cur_indices();
            int mat_index = (j < cur_bszm()) ? (idx_p ? (int) idx_p[j] : j) : -1;
            const u16* B = mat_index >= 0 ? B_list[mat_index] : nullptr;
            if (B)
            {
                int n_j = size_n_list ? size_n_list[mat_index] : size_n;
                int n_stride_j = n_stride_list ? n_stride_list[mat_index] : n_j;
                rtc_half* A_ = A_had + ((had_src_list ? had_src_list[mat_index] : j) * size_m + m_off) * size_k;
                void* C_;
                if (C_list)
                {
                    if constexpr (K_C_FP32 != 0) C_ = (void*) (((float*) C_list[mat_index]) + m_off * n_stride_j);
                    else                         C_ = (void*) (((rtc_half*) C_list[mat_index]) + m_off * n_stride_j);
                }
                else
                {
                    if constexpr (K_C_FP32 != 0) C_ = (void*) (((float*) C) + j * size_m * size_n + m_off * n_stride_j);
                    else                         C_ = (void*) (((rtc_half*) C) + j * size_m * size_n + m_off * n_stride_j);
                }
                int lock_offs = blockIdx.z * size_n / 128;

                exl3_gemm_kernel_inner_rtc
                <K_BITS, (K_HALF != 0), (K_C_FP32 != 0), K_CB, K_TM, K_TK, K_TN, K_SH_STAGES, K_FRAG_STAGES, false>
                (A_, B, C_, RTC_MIN(size_m - m_off, K_TM), size_k, n_j, locks + lock_offs, nullptr, n_stride_j
                 RTC_EXL3_SLOT_ARGS(blockIdx.z * gridDim.x));
            }

#if !RTC_ROCM
            __syncthreads();
            if (threadIdx.x == 0) sh_m_off += K_TM;
#endif
#if (!RTC_ROCM && (RTC_SM > 890)) || RTC_ROCM
            rtc_group_barrier(blockIdx.z, gridDim.x, barrier_counters_sense);
#else
            RTC_EXL3_GRID_SYNC();
#endif
        }

        {
#if !RTC_ROCM
            int j = sh_i + (int) blockIdx.z;
#else
            int j = i_cur + (int) blockIdx.z;
#endif
            const i64* idx_p = cur_indices();
            int mat_index = (j < cur_bszm()) ? (idx_p ? (int) idx_p[j] : j) : -1;
            if (mat_index >= 0 && B_list[mat_index])
            {
                int n_j = size_n_list ? size_n_list[mat_index] : size_n;
                int n_stride_j = n_stride_list ? n_stride_list[mat_index] : n_j;
                int total_warps = size_m * n_j / 128;
                int warps_grid = gridDim.x * blockDim.x / 32;
                int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;

                const rtc_half* svh = svh_list[mat_index];
                const rtc_half* w_p = cur_weights();
                float scale = 0.088388347648f;
                if (w_p) scale *= rtc_h_to_f(w_p[j]);

                void* C_;
                if (C_list) C_ = C_list[mat_index];
                else if constexpr (K_C_FP32 != 0) C_ = (void*) (((float*) C) + j * size_m * size_n);
                else                              C_ = (void*) (((rtc_half*) C) + j * size_m * size_n);

                int cols = n_j / 128;
                for (; this_warp < total_warps; this_warp += warps_grid)
                {
                    int row = this_warp / cols;
                    int col = this_warp - row * cols;
                    int offs = row * n_stride_j + col * 128;
                    if constexpr (K_C_FP32 != 0)
                        rtc_had_ff_r_128_inner<false, true>(
                            ((const float*) C_) + offs,
                            ((float*) C_) + offs,
                            svh + col * 128,
                            scale
                        );
                    else
                        rtc_had_hf_r_128_inner<false, true>(
                            ((const rtc_half*) C_) + offs,
                            ((rtc_half*) C_) + offs,
                            svh + col * 128,
                            scale
                        );
                }
            }
        }
#if !RTC_ROCM
        __syncthreads();
        if (threadIdx.x == 0) sh_i += (int) gridDim.z;
        __syncthreads();
#endif
    }

    if (B_weights)
        RTC_EXL3_GRID_SYNC();

    if (B_weights && blockIdx.z == 0)
    {
        int total_warps = size_m * size_n / 32;
        int warps_grid = gridDim.x * blockDim.x / 32;
        int this_warp = threadIdx.x / 32 + blockDim.x / 32 * blockIdx.x;
        int this_lane = threadIdx.x % 32;
        int stride = cur_bszm() / num_tokens;
        const i64* idx_p = cur_indices();

        for (; this_warp < total_warps; this_warp += warps_grid)
        {
            for (int t = 0; t < num_tokens; ++t)
            {
                int col = this_warp * 32 + this_lane;
                if constexpr (K_C_FP32 != 0)
                {
                    float* C___ = ((float*) C) + t * stride * size_m * size_n + col;
                    float sum = 0.0f;
                    for (int j = 0; j < stride; ++j)
                    {
                        if (!idx_p || idx_p[t * stride + j] >= 0)
                            sum += *C___;
                        C___ += size_m * size_n;
                    }
                    ((float*) C)[t * size_m * size_n + col] = sum;
                }
                else
                {
                    rtc_half* C___ = ((rtc_half*) C) + t * stride * size_m * size_n + col;
                    float sum = 0.0f;
                    for (int j = 0; j < stride; ++j)
                    {
                        if (!idx_p || idx_p[t * stride + j] >= 0)
                            sum += rtc_h_to_f(*C___);
                        C___ += size_m * size_n;
                    }
                    ((rtc_half*) C)[t * size_m * size_n + col] = rtc_f_to_h(sum);
                }
            }
        }
    }
}

#elif KERNEL_KIND == 2 && !RTC_ROCM

extern "C" __global__ __launch_bounds__(K_THREADS, K_MIN_BLKS)
void exl3_gemm_splitk_rtc
(
    const rtc_half* __restrict__ A,
    const u16* __restrict__ B,
    void* __restrict__ C,
    const int size_m,
    const int size_k,
    const int size_n,
    int* __restrict__ locks,
    const rtc_half* __restrict__ suh,
    rtc_half* __restrict__ A_had,
    const rtc_half* __restrict__ svh
)
{
    exl3_gemm_splitk_body<K_BITS, (K_HALF != 0), (K_C_FP32 != 0), K_CB, K_TN, K_KSTEP, K_SH_STAGES, K_THREADS, K_MIN_BLKS>(
        A, B, C, size_m, size_k, size_n, locks, suh, A_had, svh
    );
}

#endif
