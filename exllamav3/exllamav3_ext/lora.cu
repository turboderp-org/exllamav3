#include <cuda_fp16.h>
#include "lora.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include <mutex>
#include <unordered_map>
#include "util.h"
#include "util.cuh"
#include "ptx.cuh"

#define LORA_A_THREADS 128
#define LORA_B_THREADS 256

// ============================================================================
// Scalar two-launch LoRA (small m <= 8 && R <= 32, and SM < 80 / ROCm fallback)
// ============================================================================

// One block per (rank row, token): fp32 dot product over K, half2 loads, block-reduced. A is
// read once per token; at tiny decode shapes (few rows, rank <= 32) the launch, not the
// arithmetic, is the cost

__launch_bounds__(LORA_A_THREADS)
__global__ void lora_a_kernel
(
    const half* __restrict__ x,
    const half* __restrict__ a,
    float* __restrict__ t,
    const int K,
    const int a_stride,
    const int R
)
{
    const half* xr = x + (size_t) blockIdx.y * K;
    const half* ar = a + (size_t) blockIdx.x * a_stride;

    float acc = 0.0f;
    if ((K & 1) == 0 && (a_stride & 1) == 0)
    {
        // Even widths keep every row 4-byte aligned for half2 loads
        const half2* xr2 = (const half2*) xr;
        const half2* ar2 = (const half2*) ar;
        for (int k = threadIdx.x; k < (K >> 1); k += LORA_A_THREADS)
        {
            float2 xv = __half22float2(xr2[k]);
            float2 av = __half22float2(ar2[k]);
            acc += xv.x * av.x + xv.y * av.y;
        }
    }
    else
    {
        for (int k = threadIdx.x; k < K; k += LORA_A_THREADS)
            acc += __half2float(xr[k]) * __half2float(ar[k]);
    }

    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, o);

    __shared__ float warp_sums[LORA_A_THREADS / 32];
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = acc;
    __syncthreads();

    if (threadIdx.x == 0)
    {
        float sum = 0.0f;
        for (int w = 0; w < LORA_A_THREADS / 32; ++w) sum += warp_sums[w];
        t[(size_t) blockIdx.y * R + blockIdx.x] = sum;
    }
}

// One thread per output column: fp32 dot product over the rank, accumulated onto y in place. The
// t row is a broadcast read, b is coalesced across the block

#define KERNEL_DEF(yt, kernel, load, store) \
__launch_bounds__(LORA_B_THREADS) \
__global__ void kernel \
( \
    const float* __restrict__ t, \
    const half* __restrict__ b, \
    yt* __restrict__ y, \
    const int R, \
    const int t_stride, \
    const int b_stride, \
    const int y_stride, \
    const int N \
) \
{ \
    int n = blockIdx.x * LORA_B_THREADS + threadIdx.x; \
    if (n >= N) return; \
    const float* tr = t + (size_t) blockIdx.y * t_stride; \
    const half* bc = b + n; \
    float acc = 0.0f; \
    for (int j = 0; j < R; ++j) \
        acc += tr[j] * __half2float(bc[(size_t) j * b_stride]); \
    yt* yp = y + (size_t) blockIdx.y * y_stride + n; \
    float v = load + acc; \
    *yp = store; \
}

KERNEL_DEF(half,  lora_b_kernel_h, __half2float(*yp), __float2half_rn(v))
KERNEL_DEF(float, lora_b_kernel_f, *yp,               v)

#undef KERNEL_DEF

void lora_a_gr
(
    const at::Tensor& x,
    const at::Tensor& a,
    at::Tensor& t,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(a, kHalf);
    TORCH_CHECK_DTYPE(t, kFloat);
    TORCH_CHECK_DIM(a, 2);
    TORCH_CHECK_DIM(t, 2);
    TORCH_CHECK(x.is_contiguous() && a.is_contiguous() && t.is_contiguous(), "lora_a: tensors must be contiguous");

    int K = (int) x.size(-1);
    int m = (int) (x.numel() / K);
    int R = (int) a.size(0);
    TORCH_CHECK(a.size(1) >= K, "lora_a: A is narrower than x");
    TORCH_CHECK(t.size(0) >= m && t.size(1) == R, "lora_a: t has the wrong shape");
    if (!m) return;

    dim3 grid(R, m);
    lora_a_kernel<<<grid, LORA_A_THREADS, 0, stream>>>
    (
        (const half*) x.data_ptr(),
        (const half*) a.data_ptr(),
        (float*) t.data_ptr(),
        K,
        (int) a.size(1),
        R
    );
    if (graph) graph->record_param((void*) &lora_a_kernel, GP_lora_x, 0);
    if (graph) graph->record_param((void*) &lora_a_kernel, GP_end, 0);
    cuda_check(cudaPeekAtLastError());
}

void lora_b_gr
(
    const at::Tensor& t,
    const at::Tensor& b,
    at::Tensor& y,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(t, kFloat);
    TORCH_CHECK_DTYPE(b, kHalf);
    TORCH_CHECK_FLOAT_HALF(y);
    TORCH_CHECK_DIM(t, 2);
    TORCH_CHECK_DIM(b, 2);
    TORCH_CHECK(t.is_contiguous() && b.is_contiguous(), "lora_b: t and B must be contiguous");
    TORCH_CHECK(y.dim() >= 2 && y.stride(-1) == 1, "lora_b: y must have unit column stride");
    // y may be a column slice of a wider row-major static: rows are y.stride(-2) apart, and the
    // leading dims (those of size > 1; a singleton's stride is irrelevant) must collapse onto it
    for (int d = 0; d < y.dim() - 2; ++d)
        TORCH_CHECK(y.size(d) == 1 || y.stride(d) == y.stride(d + 1) * y.size(d + 1), "lora_b: y rows must be uniformly strided");

    int R = (int) b.size(0);
    int N = (int) y.size(-1);
    int m = (int) (y.numel() / N);
    TORCH_CHECK(b.size(1) >= N, "lora_b: B is narrower than y");
    TORCH_CHECK(t.size(0) >= m && t.size(1) == R, "lora_b: t has the wrong shape");
    if (!m) return;

    dim3 grid(CEIL_DIVIDE(N, LORA_B_THREADS), m);
    int t_stride = (int) t.size(1);
    int b_stride = (int) b.size(1);
    int y_stride = (int) y.stride(-2);

    #define INSTANCE(yt_, yt__, kernel) \
    if (y.dtype() == yt_) \
    { \
        kernel<<<grid, LORA_B_THREADS, 0, stream>>> \
            ((const float*) t.data_ptr(), (const half*) b.data_ptr(), (yt__*) y.data_ptr(), R, t_stride, b_stride, y_stride, N); \
        if (graph) graph->record_param((void*) &kernel, GP_lora_y, 2); \
        if (graph) graph->record_param((void*) &kernel, GP_end, 0); \
    }

    INSTANCE(at::kHalf,  half,  lora_b_kernel_h)
    INSTANCE(at::kFloat, float, lora_b_kernel_f)

    #undef INSTANCE

    cuda_check(cudaPeekAtLastError());
}

// ============================================================================
// Single-launch fused tensor-core LoRA (SM80+, m > 8 || R > 32)
// ============================================================================

#if !defined(USE_ROCM)

namespace lora_mma_ns {

__device__ __forceinline__ uint32_t smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_cg(uint32_t dst, const void* src, int src_bytes)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes));
#else
    (void) dst; (void) src; (void) src_bytes;
#endif
}

__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src, int src_bytes)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes));
#else
    (void) dst; (void) src; (void) src_bytes;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, uint32_t addr)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr)
    );
#else
    (void) r; (void) addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* r, uint32_t addr)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr)
    );
#else
    (void) r; (void) addr;
#endif
}

// XOR swizzles (16-byte chunks) for bank-conflict-free cp.async + ldmatrix
__device__ __forceinline__ int swz4(int row, int cc)  { return (row << 6) + ((cc ^ ((row >> 1) & 3)) << 4); }
__device__ __forceinline__ int swz8(int row, int cc)  { return (row << 7) + ((cc ^ (row & 7)) << 4); }
__device__ __forceinline__ int swz16(int row, int cc) { return (row << 8) + (((cc & 7) ^ (row & 7)) + (cc & 8)) * 16; }

// Sense-reversing inter-block device-scope barrier (tight spin for sub-microsecond wakeup)
__device__ __forceinline__ void grid_barrier_sense(int group_size, int* barrier_cs, int old_sense)
{
    __syncthreads();
    if (threadIdx.x == 0)
    {
        cuda::atomic_ref<int, cuda::thread_scope_device> counter(barrier_cs[0]);
        cuda::atomic_ref<int, cuda::thread_scope_device> sense(barrier_cs[1]);
        int old = counter.fetch_add(1, cuda::memory_order_acq_rel);
        if (old == group_size - 1)
        {
            counter.store(0, cuda::memory_order_relaxed);
            sense.store(1 - old_sense, cuda::memory_order_release);
        }
        else
        {
            while (sense.load(cuda::memory_order_acquire) == old_sense) {}
        }
    }
    __syncthreads();
}

template <int M_TILES>
__device__ __forceinline__ void stage_load_phase1
(
    unsigned char* smem_stage,
    const half* __restrict__ x,
    const half* __restrict__ a,
    int m0, int r0, int k0, int k_end,
    int m, int R, int K, int a_stride,
    bool aligned_x, bool aligned_a,
    int tid
)
{
    constexpr int BM = M_TILES * 16;
    constexpr int STAGE_X_BYTES = BM * 128;

    const int r_loc = tid >> 3;
    const int cc = tid & 7;
    const int k_glob = k0 + (cc << 3);

    // Load A tile: 16 x 64 half
    {
        const int r_glob = r0 + r_loc;
        unsigned char* dst_ptr = smem_stage + STAGE_X_BYTES + swz8(r_loc, cc);
        if (aligned_a)
        {
            const bool valid = (r_glob < R) && (k_glob < k_end);
            const int bytes = valid ? 16 : 0;
            const half* src = valid ? (a + (size_t) r_glob * a_stride + k_glob) : a;
            cp_async16_cg(smem_u32(dst_ptr), src, bytes);
        }
        else
        {
            half tmp[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const int kg = k_glob + i;
                tmp[i] = (r_glob < R && kg < k_end) ? a[(size_t) r_glob * a_stride + kg] : __float2half(0.0f);
            }
            *reinterpret_cast<uint4*>(dst_ptr) = *reinterpret_cast<const uint4*>(tmp);
        }
    }

    // Load X tile: BM x 64 half
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
    {
        const int m_loc = mt * 16 + r_loc;
        const int m_glob = m0 + m_loc;
        unsigned char* dst_ptr = smem_stage + swz8(m_loc, cc);
        if (aligned_x)
        {
            const bool valid = (m_glob < m) && (k_glob < k_end);
            const int bytes = valid ? 16 : 0;
            const half* src = valid ? (x + (size_t) m_glob * K + k_glob) : x;
            cp_async16_ca(smem_u32(dst_ptr), src, bytes);
        }
        else
        {
            half tmp[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const int kg = k_glob + i;
                tmp[i] = (m_glob < m && kg < k_end) ? x[(size_t) m_glob * K + kg] : __float2half(0.0f);
            }
            *reinterpret_cast<uint4*>(dst_ptr) = *reinterpret_cast<const uint4*>(tmp);
        }
    }
}

template <int M_TILES>
__device__ __forceinline__ void compute_phase1_tile
(
    unsigned char* smem,
    const half* __restrict__ x,
    const half* __restrict__ a,
    int m0, int r0, int k_beg, int k_end,
    int m, int R, int K, int a_stride,
    bool aligned_x, bool aligned_a,
    FragC acc[M_TILES][2]
)
{
    constexpr int BM = M_TILES * 16;
    constexpr int STAGE_X_BYTES = BM * 128;
    constexpr int STAGE_BYTES = STAGE_X_BYTES + 2048;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int nb = 0; nb < 2; ++nb)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nb][q] = 0.0f;

    const int n_chunks = (k_end - k_beg + 63) >> 6;
    if (n_chunks <= 0) return;

    const int cc_base = warp << 1;
    const int b_rloc = (lane & 7) + ((lane >> 4) << 3);
    const int b_cc = cc_base + ((lane >> 3) & 1);
    const int b_off = STAGE_X_BYTES + swz8(b_rloc, b_cc);

    const int a_mloc_base = lane & 15;
    const int a_cc = cc_base + (lane >> 4);
    int a_off[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        a_off[mt] = swz8(mt * 16 + a_mloc_base, a_cc);

    stage_load_phase1<M_TILES>(
        smem, x, a, m0, r0, k_beg, k_end, m, R, K, a_stride, aligned_x, aligned_a, tid
    );
    cp_async_fence();

    for (int chunk = 0; chunk < n_chunks; ++chunk)
    {
        const int st = chunk & 1;
        if (chunk + 1 < n_chunks)
        {
            stage_load_phase1<M_TILES>(
                smem + (st ^ 1) * STAGE_BYTES, x, a, m0, r0,
                k_beg + ((chunk + 1) << 6), k_end,
                m, R, K, a_stride, aligned_x, aligned_a, tid
            );
        }
        cp_async_fence();
        cp_async_wait<1>();
        __syncthreads();

        unsigned char* stage_ptr = smem + st * STAGE_BYTES;

        uint32_t fb_raw[4];
        ldmatrix_x4(fb_raw, smem_u32(stage_ptr + b_off));
        FragB fb0, fb1;
        reinterpret_cast<uint32_t*>(&fb0)[0] = fb_raw[0];
        reinterpret_cast<uint32_t*>(&fb0)[1] = fb_raw[1];
        reinterpret_cast<uint32_t*>(&fb1)[0] = fb_raw[2];
        reinterpret_cast<uint32_t*>(&fb1)[1] = fb_raw[3];

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
        {
            FragA fa;
            ldmatrix_x4(reinterpret_cast<uint32_t*>(&fa), smem_u32(stage_ptr + a_off[mt]));
            ptx_mma_m16n8k16(fa, fb0, acc[mt][0]);
            ptx_mma_m16n8k16(fa, fb1, acc[mt][1]);
        }
        __syncthreads();
    }
    cp_async_wait<0>();
}

// Stage 32 x 32 half tile of B (2048 bytes = 128 x 16B = 1 cp.async per thread)
__device__ __forceinline__ void stage_load_b32
(
    unsigned char* smem_b_stage,
    const half* __restrict__ b,
    int r0, int n0, int R, int N, int b_stride,
    bool aligned_b,
    int tid
)
{
    const int r_loc = tid >> 2;
    const int cc = tid & 3;
    const int r_glob = r0 + r_loc;
    const int n_glob = n0 + (cc << 3);
    unsigned char* dst_ptr = smem_b_stage + swz4(r_loc, cc);
    if (aligned_b)
    {
        const bool valid = (r_glob < R) && (n_glob < N);
        const int bytes = valid ? 16 : 0;
        const half* src = valid ? (b + (size_t) r_glob * b_stride + n_glob) : b;
        cp_async16_cg(smem_u32(dst_ptr), src, bytes);
    }
    else
    {
        half tmp[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const int ng = n_glob + i;
            tmp[i] = (r_glob < R && ng < N) ? b[(size_t) r_glob * b_stride + ng] : __float2half(0.0f);
        }
        *reinterpret_cast<uint4*>(dst_ptr) = *reinterpret_cast<const uint4*>(tmp);
    }
}

template <int M_TILES>
__device__ __forceinline__ void compute_phase2_rchunk
(
    unsigned char* smem_t,
    unsigned char* smem_b,
    const half* __restrict__ b,
    int r_chunk, int n_rsteps, int n0,
    int R, int N, int b_stride,
    bool aligned_b,
    FragC acc[M_TILES]
)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_steps32 = (n_rsteps + 31) >> 5;
    if (n_steps32 <= 0) return;

    const int b_off = swz4(lane, warp);
    const int t_mloc_base = lane & 15;

    stage_load_b32(smem_b, b, r_chunk, n0, R, N, b_stride, aligned_b, tid);
    cp_async_fence();

    for (int step = 0; step < n_steps32; ++step)
    {
        const int st = step & 1;
        if (step + 1 < n_steps32)
        {
            stage_load_b32(
                smem_b + (st ^ 1) * 2048, b,
                r_chunk + ((step + 1) << 5), n0, R, N, b_stride, aligned_b, tid
            );
        }
        cp_async_fence();
        cp_async_wait<1>();
        __syncthreads();

        uint32_t fb_raw[4];
        ldmatrix_x4_trans(fb_raw, smem_u32(smem_b + st * 2048 + b_off));
        FragB fb0, fb1;
        reinterpret_cast<uint32_t*>(&fb0)[0] = fb_raw[0];
        reinterpret_cast<uint32_t*>(&fb0)[1] = fb_raw[1];
        reinterpret_cast<uint32_t*>(&fb1)[0] = fb_raw[2];
        reinterpret_cast<uint32_t*>(&fb1)[1] = fb_raw[3];

        const int t_cc0 = (step << 2) + (lane >> 4);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
        {
            FragA fa;
            ldmatrix_x4(reinterpret_cast<uint32_t*>(&fa), smem_u32(smem_t + swz16(mt * 16 + t_mloc_base, t_cc0)));
            ptx_mma_m16n8k16(fa, fb0, acc[mt]);
        }

        if ((step << 5) + 16 < n_rsteps)
        {
            const int t_cc1 = (step << 2) + 2 + (lane >> 4);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
            {
                FragA fa;
                ldmatrix_x4(reinterpret_cast<uint32_t*>(&fa), smem_u32(smem_t + swz16(mt * 16 + t_mloc_base, t_cc1)));
                ptx_mma_m16n8k16(fa, fb1, acc[mt]);
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();
}

// Coalesced 128-bit epilogue via smem_ep (aliases smem_b, leaving smem_t intact across n_blk iterations)
template <int M_TILES, typename yt>
__device__ __forceinline__ void epilogue_add_y_coalesced
(
    unsigned char* smem_ep_raw,
    FragC acc[M_TILES],
    yt* __restrict__ y,
    int m0, int n0, int m, int N, int y_stride,
    bool y_vec_aligned
)
{
    constexpr int BM = M_TILES * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    float* smem_ep = reinterpret_cast<float*>(smem_ep_raw);
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
    {
        const int col_loc = warp * 8 + (t << 1);
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        smem_ep[(r0 << 5) + col_loc + 0] = acc[mt][0];
        smem_ep[(r0 << 5) + col_loc + 1] = acc[mt][1];
        smem_ep[(r1 << 5) + col_loc + 0] = acc[mt][2];
        smem_ep[(r1 << 5) + col_loc + 1] = acc[mt][3];
    }
    __syncthreads();

    if constexpr (std::is_same_v<yt, half>)
    {
        const int total_chunks = BM * 4;
        if (tid < total_chunks)
        {
            const int row_loc = tid >> 2;
            const int cc = tid & 3;
            const int row_glob = m0 + row_loc;
            const int col_glob = n0 + (cc << 3);
            if (row_glob < m && col_glob < N)
            {
                const float* ep = smem_ep + (row_loc << 5) + (cc << 3);
                float4 a0 = *reinterpret_cast<const float4*>(ep);
                float4 a1 = *reinterpret_cast<const float4*>(ep + 4);
                if (y_vec_aligned && col_glob + 7 < N)
                {
                    uint4* yp = reinterpret_cast<uint4*>(y + (size_t) row_glob * y_stride + col_glob);
                    uint4 raw = *yp;
                    half2* h2 = reinterpret_cast<half2*>(&raw);
                    float2 f0 = __half22float2(h2[0]);
                    float2 f1 = __half22float2(h2[1]);
                    float2 f2 = __half22float2(h2[2]);
                    float2 f3 = __half22float2(h2[3]);
                    h2[0] = __floats2half2_rn(f0.x + a0.x, f0.y + a0.y);
                    h2[1] = __floats2half2_rn(f1.x + a0.z, f1.y + a0.w);
                    h2[2] = __floats2half2_rn(f2.x + a1.x, f2.y + a1.y);
                    h2[3] = __floats2half2_rn(f3.x + a1.z, f3.y + a1.w);
                    *yp = raw;
                }
                else
                {
                    half* yp = y + (size_t) row_glob * y_stride + col_glob;
                    float vals[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        if (col_glob + i < N)
                            yp[i] = __float2half_rn(__half2float(yp[i]) + vals[i]);
                    }
                }
            }
        }
    }
    else
    {
        for (int idx = tid; idx < BM * 8; idx += 128)
        {
            const int row_loc = idx >> 3;
            const int cc = idx & 7;
            const int row_glob = m0 + row_loc;
            const int col_glob = n0 + (cc << 2);
            if (row_glob < m && col_glob < N)
            {
                float4 av = *reinterpret_cast<const float4*>(smem_ep + (row_loc << 5) + (cc << 2));
                if (y_vec_aligned && col_glob + 3 < N)
                {
                    float4* yp = reinterpret_cast<float4*>(y + (size_t) row_glob * y_stride + col_glob);
                    float4 ov = *yp;
                    *yp = make_float4(ov.x + av.x, ov.y + av.y, ov.z + av.z, ov.w + av.w);
                }
                else
                {
                    float* yp = y + (size_t) row_glob * y_stride + col_glob;
                    float vals[4] = {av.x, av.y, av.z, av.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        if (col_glob + i < N) yp[i] += vals[i];
                    }
                }
            }
        }
    }
    __syncthreads();
}

} // namespace lora_mma_ns

template <int M_TILES, typename yt>
__launch_bounds__(128, 4)
__global__ void lora_fused_mma_kernel
(
    const half* __restrict__ x,          // param 0 (GP_lora_x)
    const half* __restrict__ a,          // param 1
    const half* __restrict__ b,          // param 2
    yt* __restrict__ y,                  // param 3 (GP_lora_y)
    float* __restrict__ t_part,          // split-K fp32 partials (unused if S_K == 1)
    half* __restrict__ t_h,              // (m, R) fp16 rank intermediate in L2
    int* __restrict__ barrier_cs,        // [counter, sense, done_ctr[0..]], zero-init once
    const int m,
    const int K,
    const int a_stride,
    const int R,
    const int b_stride,
    const int y_stride,
    const int N,
    const int S_K,
    const int k_slice
)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    using namespace lora_mma_ns;
    constexpr int BM = M_TILES * 16;
    __shared__ __align__(128) unsigned char smem[BM * 256 + 4096];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int G = gridDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // 1. Read barrier sense once before any block enters the grid barrier
    __shared__ int cur_sense;
    if (tid == 0)
    {
        cuda::atomic_ref<int, cuda::thread_scope_device> sense_ref(barrier_cs[1]);
        cur_sense = sense_ref.load(cuda::memory_order_relaxed);
    }
    __syncthreads();
    const int cur = cur_sense;

    // 2. Phase 1: Shrink t_h = fp16(x @ A^T) with deterministic last-block split-K reduction
    const int R_blocks = (R + 15) >> 4;
    const int M_blocks = (m + BM - 1) / BM;
    const int T_A = M_blocks * R_blocks * S_K;
    int* done_ctr = barrier_cs + 2;

    const bool aligned_x = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15) == 0);
    const bool aligned_a = ((K & 7) == 0) && ((a_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(a) & 15) == 0);

    for (int task = bid; task < T_A; task += G)
    {
        const int sk = task % S_K;
        const int tmp = task / S_K;
        const int r_blk = tmp % R_blocks;
        const int m_blk = tmp / R_blocks;

        const int r0 = r_blk * 16;
        const int m0 = m_blk * BM;
        const int k_beg = sk * k_slice;
        const int k_end = min(k_beg + k_slice, K);

        FragC acc[M_TILES][2];
        compute_phase1_tile<M_TILES>(
            smem, x, a, m0, r0, k_beg, k_end, m, R, K, a_stride, aligned_x, aligned_a, acc
        );

        float* smem_red = reinterpret_cast<float*>(smem);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
        {
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb)
            {
                const int r_off = nb * 8 + (t << 1);
                const int base0 = ((warp * BM + mt * 16 + g) << 4) + r_off;
                const int base1 = base0 + (8 << 4);
                smem_red[base0 + 0] = acc[mt][nb][0];
                smem_red[base0 + 1] = acc[mt][nb][1];
                smem_red[base1 + 0] = acc[mt][nb][2];
                smem_red[base1 + 1] = acc[mt][nb][3];
            }
        }
        __syncthreads();

        if (S_K == 1)
        {
            #pragma unroll
            for (int idx = tid; idx < BM * 16; idx += 128)
            {
                const int row_loc = idx >> 4;
                const int r_loc = idx & 15;
                if (m0 + row_loc < m && r0 + r_loc < R)
                {
                    float sum = smem_red[0 * BM * 16 + idx]
                              + smem_red[1 * BM * 16 + idx]
                              + smem_red[2 * BM * 16 + idx]
                              + smem_red[3 * BM * 16 + idx];
                    t_h[(size_t) (m0 + row_loc) * R + (r0 + r_loc)] = __float2half_rn(sum);
                }
            }
        }
        else
        {
            // Contiguous layout per tile_id: t_part[(tile_id * S_K + sk) * (BM * 16)]
            // Enables vectorized float4 writes & float4 deterministic reduction across s = 0..S_K-1
            const int tile_id = m_blk * R_blocks + r_blk;
            constexpr int TILE_V4 = (BM * 16) / 4;  // 64 (M_TILES=1) or 128 (M_TILES=2)
            float4* tile_base_v4 = reinterpret_cast<float4*>(t_part + (size_t) tile_id * S_K * (BM * 16));
            float4* dst_part_v4 = tile_base_v4 + (size_t) sk * TILE_V4;

            if (tid < TILE_V4)
            {
                const int idx0 = tid << 2;
                const float4* r0p = reinterpret_cast<const float4*>(smem_red + 0 * BM * 16 + idx0);
                const float4* r1p = reinterpret_cast<const float4*>(smem_red + 1 * BM * 16 + idx0);
                const float4* r2p = reinterpret_cast<const float4*>(smem_red + 2 * BM * 16 + idx0);
                const float4* r3p = reinterpret_cast<const float4*>(smem_red + 3 * BM * 16 + idx0);
                float4 s0 = *r0p, s1 = *r1p, s2 = *r2p, s3 = *r3p;
                dst_part_v4[tid] = make_float4(
                    s0.x + s1.x + s2.x + s3.x,
                    s0.y + s1.y + s2.y + s3.y,
                    s0.z + s1.z + s2.z + s3.z,
                    s0.w + s1.w + s2.w + s3.w
                );
            }
            __syncthreads();

            __shared__ int is_last;
            if (tid == 0)
            {
                cuda::atomic_ref<int, cuda::thread_scope_device> ctr(done_ctr[tile_id]);
                int old = ctr.fetch_add(1, cuda::memory_order_acq_rel);
                is_last = (old == S_K - 1) ? 1 : 0;
                if (is_last) ctr.store(0, cuda::memory_order_relaxed);
            }
            __syncthreads();

            if (is_last && tid < TILE_V4)
            {
                const int idx0 = tid << 2;
                const int row_loc = idx0 >> 4;
                const int r_loc = idx0 & 15;
                if (m0 + row_loc < m && r0 + r_loc < R)
                {
                    float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (int s = 0; s < S_K; ++s)
                    {
                        float4 v = tile_base_v4[(size_t) s * TILE_V4 + tid];
                        total.x += v.x; total.y += v.y; total.z += v.z; total.w += v.w;
                    }
                    half* dst_h = t_h + (size_t) (m0 + row_loc) * R + (r0 + r_loc);
                    if (r0 + r_loc + 3 < R && ((R & 3) == 0))
                    {
                        half2 h01 = __floats2half2_rn(total.x, total.y);
                        half2 h23 = __floats2half2_rn(total.z, total.w);
                        uint2 packed = make_uint2(*reinterpret_cast<uint32_t*>(&h01), *reinterpret_cast<uint32_t*>(&h23));
                        *reinterpret_cast<uint2*>(dst_h) = packed;
                    }
                    else
                    {
                        float vals[4] = {total.x, total.y, total.z, total.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            if (r0 + r_loc + i < R) dst_h[i] = __float2half_rn(vals[i]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // 3. Grid barrier: synchronize all G blocks & flip sense for next launch
    grid_barrier_sense(G, barrier_cs, cur);

    // 4. Phase 2: Expand y += t_h @ B across persistent (m_blk, n_blk) tasks (BN=32)
    const int N_tiles = (N + 31) >> 5;
    const int T_B = M_blocks * N_tiles;
    if (bid >= T_B) return;

    unsigned char* smem_t = smem;
    unsigned char* smem_b = smem + BM * 256;
    const bool aligned_b = ((N & 7) == 0) && ((b_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(b) & 15) == 0);
    const bool aligned_t = ((R & 7) == 0) && ((reinterpret_cast<uintptr_t>(t_h) & 15) == 0);
    const bool y_vec_aligned = std::is_same_v<yt, half>
        ? (((y_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15) == 0))
        : (((y_stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(y) & 15) == 0));

    auto load_t_chunk = [&](int m0, int r_chunk, int n_rsteps)
    {
        const int cc_lim = ((n_rsteps + 15) >> 4) << 1;
        const int total_t_chunks = BM * cc_lim;
        for (int idx = tid; idx < total_t_chunks; idx += 128)
        {
            const int row_loc = idx / cc_lim;
            const int cc = idx - row_loc * cc_lim;
            const int m_glob = m0 + row_loc;
            const int r_glob = r_chunk + (cc << 3);
            unsigned char* dst = smem_t + swz16(row_loc, cc);
            if (aligned_t)
            {
                if (m_glob < m && r_glob < R)
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(t_h + (size_t) m_glob * R + r_glob);
                else
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
            else
            {
                half tmp[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const int rg = r_glob + i;
                    tmp[i] = (m_glob < m && rg < R) ? t_h[(size_t) m_glob * R + rg] : __float2half(0.0f);
                }
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tmp);
            }
        }
        __syncthreads();
    };

    int cached_m0 = -1;
    for (int task = bid; task < T_B; task += G)
    {
        const int n_blk = task % N_tiles;
        const int m_blk = task / N_tiles;
        const int n0 = n_blk * 32;
        const int m0 = m_blk * BM;

        FragC acc[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][q] = 0.0f;

        if (R <= 128)
        {
            if (cached_m0 != m0)
            {
                load_t_chunk(m0, 0, R);
                cached_m0 = m0;
            }
            compute_phase2_rchunk<M_TILES>(
                smem_t, smem_b, b, 0, R, n0, R, N, b_stride, aligned_b, acc
            );
        }
        else
        {
            for (int r_chunk = 0; r_chunk < R; r_chunk += 128)
            {
                const int n_rsteps = min(128, R - r_chunk);
                load_t_chunk(m0, r_chunk, n_rsteps);
                compute_phase2_rchunk<M_TILES>(
                    smem_t, smem_b, b, r_chunk, n_rsteps, n0, R, N, b_stride, aligned_b, acc
                );
            }
        }

        epilogue_add_y_coalesced<M_TILES, yt>(smem_b, acc, y, m0, n0, m, N, y_stride, y_vec_aligned);
    }
#endif
}

struct LoraDevInfo
{
    int major;
    int sm_count;
    int max_bpsm_m1_h;
    int max_bpsm_m2_h;
    int max_bpsm_m1_f;
    int max_bpsm_m2_f;
};

static LoraDevInfo get_lora_dev_info(int dev)
{
    static std::mutex mu;
    static std::unordered_map<int, LoraDevInfo> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(dev);
    if (it != cache.end()) return it->second;

    LoraDevInfo info{};
    cudaDeviceGetAttribute(&info.major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&info.sm_count, cudaDevAttrMultiProcessorCount, dev);
    if (info.major >= 8)
    {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&info.max_bpsm_m1_h, lora_fused_mma_kernel<1, half>, 128, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&info.max_bpsm_m2_h, lora_fused_mma_kernel<2, half>, 128, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&info.max_bpsm_m1_f, lora_fused_mma_kernel<1, float>, 128, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&info.max_bpsm_m2_f, lora_fused_mma_kernel<2, float>, 128, 0);
    }
    cache[dev] = info;
    return info;
}

#endif // !USE_ROCM

void lora_fused_gr
(
    const at::Tensor& x,
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& y,
    at::Tensor& t_part,
    at::Tensor& t_h,
    at::Tensor& barrier,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(a, kHalf);
    TORCH_CHECK_DTYPE(b, kHalf);
    TORCH_CHECK_FLOAT_HALF(y);
    TORCH_CHECK_DIM(a, 2);
    TORCH_CHECK_DIM(b, 2);
    TORCH_CHECK(x.is_contiguous() && a.is_contiguous() && b.is_contiguous(), "lora_fused: x, A, B must be contiguous");
    TORCH_CHECK(y.dim() >= 2 && y.stride(-1) == 1, "lora_fused: y must have unit column stride");
    for (int d = 0; d < y.dim() - 2; ++d)
        TORCH_CHECK(y.size(d) == 1 || y.stride(d) == y.stride(d + 1) * y.size(d + 1), "lora_fused: y rows must be uniformly strided");

    const int K = (int) x.size(-1);
    const int m = (int) (x.numel() / K);
    const int R = (int) a.size(0);
    const int N = (int) y.size(-1);
    TORCH_CHECK(b.size(0) == R, "lora_fused: A and B ranks differ");
    TORCH_CHECK(a.size(1) >= K, "lora_fused: A is narrower than x");
    TORCH_CHECK(b.size(1) >= N, "lora_fused: B is narrower than y");
    TORCH_CHECK((int) (y.numel() / N) == m, "lora_fused: x and y row counts differ");
    if (!m) return;

#if !defined(USE_ROCM)
    const LoraDevInfo info = get_lora_dev_info(x.device().index());
    const bool use_fused = (info.major >= 8) && (m > 8 || R > 32);
    if (use_fused)
    {
        cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

        TORCH_CHECK_DTYPE(t_part, kFloat);
        TORCH_CHECK_DTYPE(t_h, kHalf);
        TORCH_CHECK_DTYPE(barrier, kInt);
        TORCH_CHECK(t_part.is_contiguous() && t_h.is_contiguous() && barrier.is_contiguous(), "lora_fused: scratch must be contiguous");

        const bool use_m1 = (m <= 16);
        const bool is_half = (y.dtype() == at::kHalf);
        const int BM = use_m1 ? 16 : 32;
        const int M_blocks = (m + BM - 1) / BM;
        const int R_blocks = (R + 15) >> 4;
        const int N_tiles = (N + 31) >> 5;
        const int T_B = M_blocks * N_tiles;

        TORCH_CHECK(t_h.numel() >= (int64_t) m * R && barrier.numel() >= 2 + (int64_t) M_blocks * R_blocks,
                    "lora_fused: scratch buffer too small");

        const int max_bpsm = use_m1
            ? (is_half ? info.max_bpsm_m1_h : info.max_bpsm_m1_f)
            : (is_half ? info.max_bpsm_m2_h : info.max_bpsm_m2_f);
        const int G_cap = std::max(1, info.sm_count * std::min(max_bpsm, 2));

        const int max_sk_k = std::max(1, (K + 127) / 128);
        const int sk_cap = 16;
        const int desired_a = std::min(info.sm_count, M_blocks * R_blocks * std::min(max_sk_k, sk_cap));
        const int G = std::max(1, std::min(G_cap, std::max(T_B, desired_a)));

        const size_t tile_elems = (size_t) M_blocks * R_blocks * BM * 16;
        const int max_sk_buf = std::max(1, (int) (t_part.numel() / std::max<size_t>(1, tile_elems)));
        int S_K = std::max(1, std::min({max_sk_k, sk_cap, max_sk_buf, G / std::max(1, M_blocks * R_blocks)}));
        const int k_chunks = (K + 63) >> 6;
        const int chunks_per_sk = (k_chunks + S_K - 1) / S_K;
        const int k_slice = chunks_per_sk << 6;
        S_K = (K + k_slice - 1) / k_slice;

        const int a_stride = (int) a.size(1);
        const int b_stride = (int) b.size(1);
        const int y_stride = (int) y.stride(-2);

        #define LAUNCH_FUSED(MT, YT) \
        do { \
            auto* kptr = &lora_fused_mma_kernel<MT, YT>; \
            lora_fused_mma_kernel<MT, YT><<<G, 128, 0, stream>>> \
            ( \
                (const half*) x.data_ptr(), \
                (const half*) a.data_ptr(), \
                (const half*) b.data_ptr(), \
                (YT*) y.data_ptr(), \
                (float*) t_part.data_ptr(), \
                (half*) t_h.data_ptr(), \
                (int*) barrier.data_ptr(), \
                m, K, a_stride, R, b_stride, y_stride, N, S_K, k_slice \
            ); \
            if (graph) \
            { \
                graph->record_param((void*) kptr, GP_lora_x, 0); \
                graph->record_param((void*) kptr, GP_lora_y, 3); \
                graph->record_param((void*) kptr, GP_end, 0); \
            } \
        } while (0)

        if (use_m1)
        {
            if (is_half) LAUNCH_FUSED(1, half);
            else         LAUNCH_FUSED(1, float);
        }
        else
        {
            if (is_half) LAUNCH_FUSED(2, half);
            else         LAUNCH_FUSED(2, float);
        }

        #undef LAUNCH_FUSED

        cuda_check(cudaPeekAtLastError());
        return;
    }
#endif

    // Scalar two-launch fallback (small m <= 8 && R <= 32, SM < 80, or ROCm)
    at::Tensor t_scalar = t_part.narrow(0, 0, (int64_t) m * R).view({m, R});
    lora_a_gr(x, a, t_scalar, graph);
    lora_b_gr(t_scalar, b, y, graph);
}
