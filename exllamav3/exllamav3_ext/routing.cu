#include <cuda_fp16.h>
#include "routing.cuh"
#include "det_gemm.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "reduction.cuh"
#include "hgemm.cuh"
#if defined(USE_ROCM)
    #include "rocm/routing_gemv_rdna.cuh"
#endif

#define MAX_NUM_EXPERTS 512
#define MAX_K 32

using bfloat16 = __nv_bfloat16;

// Deterministic (FMA-only exp, correctly rounded division): the selection scores must agree
// bit for bit across tensor-parallel ranks of different architectures
__device__ __forceinline__
float sigmoid_stable_hf(float xf)
{
    float ez = exp_det(-fabsf(xf));
    float base = __fdiv_rn(ez, __fadd_rn(1.0f, ez));
    return (xf >= 0.0f) ? 1.0f - base : base;
}

// Score activations for the nogroup top-k kernels. Both are strictly increasing, so sorting
// by the raw logit when there is no selection bias remains valid for either
#define ROUTING_ACT_SIGMOID 0
#define ROUTING_ACT_SQRTSP 1

template <int ACT>
__device__ __forceinline__
float routing_act(float xf)
{
    if constexpr (ACT == ROUTING_ACT_SQRTSP)
    {
        // sqrt(softplus(x)), matching torch F.softplus(beta = 1, threshold = 20)
        return __fsqrt_rn(softplus_det(xf));
    }
    else
        return sigmoid_stable_hf(xf);
}


template <bool HAS_PAYLOAD = true>
__device__ __forceinline__
void warp_reduce_best_f32(float& key, float& payload, int& idx)
{
    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(USE_ROCM)
        // Monotonic unsigned encoding of the float key, hardware max-reduce, then fetch the
        // winner's values from the lowest tied lane
        unsigned int ku = __float_as_uint(key);
        ku = (ku & 0x80000000u) ? ~ku : (ku | 0x80000000u);
        unsigned int m = __reduce_max_sync(0xffffffffu, ku);
        int src = __ffs(__ballot_sync(0xffffffffu, ku == m)) - 1;
        key = __shfl_sync(0xffffffffu, key, src);
        if constexpr (HAS_PAYLOAD)
            payload = __shfl_sync(0xffffffffu, payload, src);
        else
            payload = key;
        idx = __shfl_sync(0xffffffffu, idx, src);
    #elif defined(USE_ROCM)
        // Float max butterfly (5 shuffles) + ballot/ffs to pick the lowest tied lane (6-7 shuffles
        // total instead of 18, bit-identical tie-breaking to the down-reduction tree)
        float m = key;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
        unsigned int holders = __ballot_sync(0xffffffffu, key == m);
        int src = holders ? (__ffs(holders) - 1) : 0;
        key = m;
        if constexpr (HAS_PAYLOAD)
            payload = __shfl_sync(0xffffffffu, payload, src);
        else
            payload = m;
        idx = __shfl_sync(0xffffffffu, idx, src);
    #else
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other_key = __shfl_down_sync(0xffffffffu, key, offset);
            float other_payload = HAS_PAYLOAD ? __shfl_down_sync(0xffffffffu, payload, offset) : other_key;
            int other_idx = __shfl_down_sync(0xffffffffu, idx, offset);
            if (other_key > key)
            {
                key = other_key;
                if constexpr (HAS_PAYLOAD) payload = other_payload;
                idx = other_idx;
            }
        }

        key = __shfl_sync(0xffffffffu, key, 0);
        if constexpr (HAS_PAYLOAD)
            payload = __shfl_sync(0xffffffffu, payload, 0);
        else
            payload = key;
        idx = __shfl_sync(0xffffffffu, idx, 0);
    #endif
}


// Top-K selection by one warp over num_candidates (<= MAXC * 32) keys in shared memory.
// Each lane keeps its strided share of the keys in registers (at most MAXC),
// every round picks the lane-local best, the warp reduces the round's winner and the owning
// lane retires it. Lane k ends up holding the round-k winner (payload, position). Ties: lowest
// position within a lane, lowest lane across the warp. One pass of K rounds replaces the
// per-warp pre-selection plus multi-warp merge stages: each stage cost K block-wide rounds, and
// for K > 16 a stage that keeps K of every 32 candidates could not shrink the field at all
template <int MAXC = MAX_NUM_EXPERTS / 32, bool HAS_PAYLOAD = true>
__device__ __forceinline__
void warp_topk_shared
(
    const float* sh_key,
    const float* sh_payload,
    const int num_candidates,
    const int K,
    float& out_payload,
    int& out_idx
)
{
    int lane_id = threadIdx.x % 32;
    float ck[MAXC];
    #pragma unroll
    for (int j = 0; j < MAXC; ++j)
    {
        int pos = lane_id + 32 * j;
        ck[j] = pos < num_candidates ? sh_key[pos] : -1.0e30f;
    }
    out_payload = 0.0f;
    out_idx = -1;
    for (int k = 0; k < K; ++k)
    {
        float best_key = -1.0e30f;
        int best_j = -1;
        #pragma unroll
        for (int j = 0; j < MAXC; ++j)
            if (ck[j] > best_key) { best_key = ck[j]; best_j = j; }
        int my_pos = best_j >= 0 ? lane_id + 32 * best_j : -1;
        float best_payload = (HAS_PAYLOAD && my_pos >= 0 && sh_payload) ? sh_payload[my_pos] : best_key;
        int best_idx = my_pos;
        warp_reduce_best_f32<HAS_PAYLOAD>(best_key, best_payload, best_idx);
        if (my_pos >= 0 && my_pos == best_idx)
        {
            // Retire the winner (unrolled select: no dynamic register indexing)
            #pragma unroll
            for (int j = 0; j < MAXC; ++j)
                if (j == best_j) ck[j] = -1.0e30f;
        }
        if (lane_id == k)
        {
            out_payload = best_payload;
            out_idx = best_idx;
        }
    }
}


__device__ __forceinline__
void warp_radixsort_posf16(half& key, int& idx, int* src_lane_map)
{
    unsigned int lane_id = threadIdx.x % 32;
    const unsigned int active = 0xffffffffu;

    unsigned int ku = __half_as_ushort(key);

    #pragma unroll
    for (int bit = 0; bit < 15; ++bit)
    {
        unsigned int b = (ku >> bit) & 1;
        unsigned int ones = __ballot_sync(active, b);
        unsigned int zeros = active ^ ones;
        int nzeros = __popc(zeros);

        unsigned int below = (1 << lane_id) - 1;
        int r0 = __popc(zeros & below);
        int r1 = __popc(ones & below);

        int dest = b ? (nzeros + r1) : r0;
        int myrank = __popc(active & below);

        src_lane_map[dest] = lane_id;
        __syncwarp(active);
        int src = src_lane_map[myrank];

        ku = __shfl_sync(active, ku, src);
        idx = __shfl_sync(active, idx, src);
    }
    key = __ushort_as_half(ku);
}


__device__ __forceinline__
void warp_radixsort_posf32_pl(float& key, float& payload, int& idx, int* src_lane_map)
{
    unsigned int lane_id = threadIdx.x % 32;
    const unsigned int active = 0xffffffffu;

    unsigned int ku = __float_as_uint(key);

    #pragma unroll
    for (int bit = 0; bit < 31; ++bit)
    {
        unsigned int b = (ku >> bit) & 1u;
        unsigned int ones = __ballot_sync(active, b);
        unsigned int zeros = active ^ ones;
        int nzeros = __popc(zeros);

        unsigned int below = (1u << lane_id) - 1u;
        int r0 = __popc(zeros & below);
        int r1 = __popc(ones & below);

        int dest = b ? (nzeros + r1) : r0;
        int myrank = __popc(active & below);

        src_lane_map[dest] = lane_id;
        __syncwarp(active);
        int src = src_lane_map[myrank];

        ku = __shfl_sync(active, ku, src);
        payload = __shfl_sync(active, payload, src);
        idx = __shfl_sync(active, idx, src);
    }
    key = __uint_as_float(ku);
}


// Single-token router gemv on a transposed gate copy: scores = x @ gate_t.T. One warp per
// expert; cheaper than a cublas call at this size
#define RGEMV_WARPS 8

__global__ __launch_bounds__(RGEMV_WARPS * 32)
void routing_gemv_kernel
(
    const half* __restrict__ x,         // (k)
    const half* __restrict__ gate_t,    // (E, k)
    half* __restrict__ scores,          // (E)
    const int k,
    const int E
)
{
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * RGEMV_WARPS + warp;
    if (row >= E) return;

    const half2* x2 = (const half2*) x;
    const half2* w2 = (const half2*) (gate_t + (size_t) row * k);

    float sum = 0.0f;
    for (int j = lane; j < k / 2; j += 32)
    {
        float2 xf = __half22float2(x2[j]);
        float2 wf = __half22float2(w2[j]);
        sum = fmaf(xf.x, wf.x, sum);
        sum = fmaf(xf.y, wf.y, sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);

    if (lane == 0)
        scores[row] = __float2half_rn(sum);
}

#if !defined(USE_ROCM)
// High-occupancy fixed-order multi-row router GEMV: scores (R, E) = x (R, k) @ gate_t (E, k)^T.
// 4 warps (128 threads) per expert block => E * ceil(R / RB) blocks = 1024+ warps at E = 256,
// saturating both 82-SM Ampere and 170-SM Blackwell GPUs with 16-byte (uint4 = 8 half) coalesced
// loads. Fixed per-thread FMA chain + warp shuffle + fixed-order warp sum in SMEM guarantees exact
// bit-for-bit identity across all row counts R >= 1 and across all CUDA architectures.
#define RGEMV_ROWS_WARPS 4
#define RGEMV_ROWS_THREADS (RGEMV_ROWS_WARPS * 32)

template <typename OUT_T, int RB, bool VEC16>
__global__ __launch_bounds__(RGEMV_ROWS_THREADS)
void routing_gemv_rows_kernel
(
    const half* __restrict__ x,         // (R, k)
    const half* __restrict__ gate_t,    // (E, k)
    OUT_T* __restrict__ scores,         // (R, E)
    const int k,
    const int E,
    const int R_arg
)
{
    const int row_e = blockIdx.x;
    if (row_e >= E) return;
    const int r0 = blockIdx.y * RB;
    const int R = (RB == 1) ? 1 : min(RB, R_arg - r0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float sum[RB];
    #pragma unroll
    for (int r = 0; r < RB; ++r) sum[r] = 0.0f;

    if constexpr (VEC16)
    {
        const int k8 = k >> 3;
        const uint4* x8 = (const uint4*) (x + (size_t) r0 * k);
        const uint4* w8 = (const uint4*) (gate_t + (size_t) row_e * k);
        for (int j = tid; j < k8; j += RGEMV_ROWS_THREADS)
        {
            uint4 wv = w8[j];
            const half2* wh = (const half2*) &wv;
            float2 wf0 = __half22float2(wh[0]);
            float2 wf1 = __half22float2(wh[1]);
            float2 wf2 = __half22float2(wh[2]);
            float2 wf3 = __half22float2(wh[3]);
            #pragma unroll
            for (int r = 0; r < RB; ++r)
            {
                if (RB == 1 || r < R)
                {
                    uint4 xv = x8[(size_t) r * k8 + j];
                    const half2* xh = (const half2*) &xv;
                    float2 xf0 = __half22float2(xh[0]);
                    float2 xf1 = __half22float2(xh[1]);
                    float2 xf2 = __half22float2(xh[2]);
                    float2 xf3 = __half22float2(xh[3]);
                    sum[r] = fmaf(xf0.x, wf0.x, sum[r]);
                    sum[r] = fmaf(xf0.y, wf0.y, sum[r]);
                    sum[r] = fmaf(xf1.x, wf1.x, sum[r]);
                    sum[r] = fmaf(xf1.y, wf1.y, sum[r]);
                    sum[r] = fmaf(xf2.x, wf2.x, sum[r]);
                    sum[r] = fmaf(xf2.y, wf2.y, sum[r]);
                    sum[r] = fmaf(xf3.x, wf3.x, sum[r]);
                    sum[r] = fmaf(xf3.y, wf3.y, sum[r]);
                }
            }
        }
    }
    else
    {
        const int k2 = k >> 1;
        const half2* x2 = (const half2*) (x + (size_t) r0 * k);
        const half2* w2 = (const half2*) (gate_t + (size_t) row_e * k);
        for (int j = tid; j < k2; j += RGEMV_ROWS_THREADS)
        {
            float2 wf = __half22float2(w2[j]);
            #pragma unroll
            for (int r = 0; r < RB; ++r)
            {
                if (RB == 1 || r < R)
                {
                    float2 xf = __half22float2(x2[(size_t) r * k2 + j]);
                    sum[r] = fmaf(xf.x, wf.x, sum[r]);
                    sum[r] = fmaf(xf.y, wf.y, sum[r]);
                }
            }
        }
    }

    __shared__ float sh_sum[RGEMV_ROWS_WARPS][RB];
    #pragma unroll
    for (int r = 0; r < RB; ++r)
    {
        if (RB == 1 || r < R)
        {
            float s = sum[r];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, offset);
            if (lane == 0) sh_sum[warp][r] = s;
        }
    }
    __syncthreads();

    if (tid < R)
    {
        const int r = tid;
        float s = sh_sum[0][r];
        #pragma unroll
        for (int w = 1; w < RGEMV_ROWS_WARPS; ++w)
            s += sh_sum[w][r];
        const size_t idx = (size_t) (r0 + r) * E + row_e;
        if constexpr (std::is_same_v<OUT_T, float>) scores[idx] = s;
        else                                        scores[idx] = __float2half_rn(s);
    }
}

template <typename OUT_T>
static void launch_routing_gemv_rows
(
    const half* x,
    const half* gate_t,
    OUT_T* scores,
    int k,
    int E,
    int R,
    cudaStream_t stream
)
{
    const bool vec16 = ((k & 7) == 0) && !(((uintptr_t) x | (uintptr_t) gate_t) & 15);
    #define LAUNCH_R(RB_, VEC_) \
        routing_gemv_rows_kernel<OUT_T, RB_, VEC_><<<dim3(E, CEIL_DIVIDE(R, RB_)), RGEMV_ROWS_THREADS, 0, stream>>> \
            (x, gate_t, scores, k, E, R)
    if (vec16)
    {
        if (R == 1)      LAUNCH_R(1, true);
        else if (R == 2) LAUNCH_R(2, true);
        else if (R <= 4) LAUNCH_R(4, true);
        else             LAUNCH_R(8, true);
    }
    else
    {
        if (R == 1)      LAUNCH_R(1, false);
        else if (R == 2) LAUNCH_R(2, false);
        else if (R <= 4) LAUNCH_R(4, false);
        else             LAUNCH_R(8, false);
    }
    #undef LAUNCH_R
}
#endif

void routing_gemv
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    const c10::optional<at::Tensor>& gate_t,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb,
    at::Tensor& scores,
    cudaStream_t stream
)
{
    // Single rows and small decode/spec-dec batches (R <= 8 on CUDA) take the fixed-order FMA GEMV
    // (exact on every architecture, bit-identical to R == 1, and 1 launch instead of 3); larger row
    // counts with the int8 gate available take the deterministic int8 tensor-core projection
    // (routing_gemm.cu), so tensor-parallel ranks of any sm_80+ architecture routing on identical
    // streams select identical experts. Pre-Ampere devices fall back to cuBLAS.
    int k = hidden.size(-1);
    int E = scores.size(-1);

    // Empty hidden dim: the projection is an empty sum
    if (k == 0) { scores.zero_(); return; }

    int64_t R = hidden.numel() / k;
    bool bsz1 = (R == 1);

#if defined(USE_ROCM)
    // RDNA: the m = 1..8 router GEMV (rocm/routing_gemv_rdna.cuh). It reads the weights once per row block, so
    // with the deterministic projection available it only takes the smallest row counts, where it is faster;
    // both are fixed-order and agree across devices
    if (gate_t.has_value() && (!gate_i8.has_value() || hidden.numel() / k <= 3) &&
        routing_gemv_rdna_try(hidden, gate_t.value(), scores, stream)) return;
#else
    if (R <= 8 && gate_t.has_value() &&
        hidden.is_contiguous() && gate_t.value().is_contiguous() && scores.is_contiguous() &&
        !(k & 1) && !(((uintptr_t) hidden.data_ptr() | (uintptr_t) gate_t.value().data_ptr()) & 3))
    {
        launch_routing_gemv_rows<half>(
            (const half*) hidden.data_ptr(),
            (const half*) gate_t.value().data_ptr(),
            (half*) scores.data_ptr(),
            k, E, (int) R, stream);
        return;
    }
#endif

    if (!bsz1 && gate_i8.has_value() && gate_sb.has_value() && routing_gemm_det_fits(hidden, gate_i8.value(), gate_sb.value(), scores))
    {
        routing_gemm_det_(hidden, gate_i8.value(), gate_sb.value(), scores, stream);
    }
    else
    if (bsz1 && gate_t.has_value() && !(k & 1) && !(((uintptr_t) hidden.data_ptr() | (uintptr_t) gate_t.value().data_ptr()) & 3))
    {
        routing_gemv_kernel<<<CEIL_DIVIDE(E, RGEMV_WARPS), RGEMV_WARPS * 32, 0, stream>>>
        (
            (const half*) hidden.data_ptr(),
            (const half*) gate_t.value().data_ptr(),
            (half*) scores.data_ptr(),
            k, E
        );
    }
    else
    {
        hgemm(hidden, gate, scores);
    }
}


template <int ACT>
__launch_bounds__(MAX_NUM_EXPERTS)
__global__ void routing_ds3_nogroup_topk_kernel
(
    const half* __restrict__ scores,
    const half* __restrict__ bias,
    int64_t* __restrict__ topk_indices,
    half* __restrict__ topk_weights,
    const float scaling_factor,
    const int num_experts,
    const int K,
    const int bsz
)
{
    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    bool mask = t < num_experts;

    scores += num_experts * row;
    topk_indices += K * row;
    topk_weights += K * row;

    extern __shared__ unsigned char sh[];
    float* sh_key = reinterpret_cast<float*>(sh);
    float* sh_payload = sh_key + num_experts;

    // Selection key (biased activation, or the raw logit without a bias: the activations are
    // monotonic) and the output payload for every expert
    if (mask)
    {
        float logit = __half2float(scores[t]);
        float act = bias ? routing_act<ACT>(logit) : 0.0f;
        sh_key[t] = bias ? act + __half2float(bias[t]) : logit;
        sh_payload[t] = bias ? act : logit;
    }
    __syncthreads();

    if (warp_id == 0)
    {
        float o;
        int out_idx;
        warp_topk_shared(sh_key, sh_payload, num_experts, K, o, out_idx);
        if (lane_id < K && !bias)
            o = routing_act<ACT>(o);

        float sum = warp_reduce_sum_first_k(o, K) + 1e-20f;
        if (lane_id < K)
        {
            topk_indices[lane_id] = (int64_t) out_idx;
            topk_weights[lane_id] = __float2half_rn(o * scaling_factor / sum);
        }
    }
}


template <int ACT>
__launch_bounds__(MAX_NUM_EXPERTS)
__global__ void routing_ds3_nogroup_kernel
(
    const half* __restrict__ scores,
    const half* __restrict__ bias,
    int64_t* __restrict__ topk_indices,
    half* __restrict__ topk_weights,
    const float scaling_factor,
    const int num_experts,
    const int K,
    const int bsz
)
{
    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    int num_warps = CEIL_DIVIDE(num_experts, 32);
    bool mask = t < num_experts;

    scores += num_experts * row;
    topk_indices += K * row;
    topk_weights += K * row;

    extern __shared__ unsigned char sh[];
    int K_ = K + (K & 1);
    float* sh_v = reinterpret_cast<float*>(sh);
    float* sh_o = reinterpret_cast<float*>(sh_v + K_ * num_warps);
    int* sh_idx = reinterpret_cast<int*>(sh_o + K_ * num_warps);
    int* perm = reinterpret_cast<int*>(sh_idx + K_ * num_warps);
    float* reduce = reinterpret_cast<float*>(perm + 32 * num_warps);

    // Input activation
    int idx = mask ? t : -1;  // output index
    float v = mask ? routing_act<ACT>(__half2float(scores[t])) : 0.0f;  // sort key
    float o = v;  // output weight

    // Add bias and shift sigmoid(logits) to be non-negative before radix sort
    if (bias)
    {
        v += mask ? __half2float(bias[t]) : 1e30;

        float minv = v;
        for (int offset = 32 >> 1; offset > 0; offset >>= 1)
            minv = fminf(minv, __shfl_down_sync(0xffffffff, minv, offset));
        if (lane_id == 0)
            reduce[warp_id] = minv;

        __syncthreads();

        if (warp_id == 0)
        {
            minv = lane_id < num_warps ? reduce[lane_id] : 1e30;
            for (int offset = 32 >> 1; offset > 0; offset >>= 1)
                minv = fminf(minv, __shfl_down_sync(0xffffffff, minv, offset));
            if (lane_id == 0)
                reduce[0] = minv;
        }

        __syncthreads();

        v -= reduce[0];
        if (!mask) v = 0.0f;
    }

    // Sort by v
    warp_radixsort_posf32_pl(v, o, idx, perm + warp_id * 32);

    while (num_warps > 1)
    {
        if (warp_id < num_warps && lane_id >= (32 - K))
        {
            int kpos = (32 - 1) - lane_id;
            sh_v[warp_id * K + kpos] = v;
            sh_o[warp_id * K + kpos] = o;
            sh_idx[warp_id * K + kpos] = idx;
        }
        __syncthreads();

        int num_experts_k = K * num_warps;
        num_warps = CEIL_DIVIDE(num_experts_k, 32);

        if (warp_id < num_warps)
        {
            if (t < num_experts_k && mask)
            {
                v = sh_v[t];
                o = sh_o[t];
                idx = sh_idx[t];
            }
            else
            {
                v = 0.0f;
                o = 0.0f;
                idx = -1;
            }
            warp_radixsort_posf32_pl(v, o, idx, perm + warp_id * 32);
        }
        __syncthreads();
    }

    // Normalize output in warp 0 lanes 32-K .. K, store result
    if (warp_id == 0)
    {
        float sum = warp_reduce_sum_last_k(o, K) + 1e-20;
        o *= scaling_factor / sum;

        if (lane_id >= (32 - K))
        {
            int kpos = (32 - 1) - lane_id;
            topk_indices[kpos] = (int64_t) idx;
            topk_weights[kpos] = __float2half_rn(o);
        }
    }
}


__device__ __forceinline__ float routing_score_f(half v) { return __half2float(v); }
__device__ __forceinline__ float routing_score_f(float v) { return v; }

// S: half or float logits. Selection and softmax run in fp32 either way; with float logits the
// top-k sees the projection at full precision instead of its fp16 rounding
template <typename S>
__launch_bounds__(MAX_NUM_EXPERTS)
__global__ void routing_std_topk_kernel
(
    const S* __restrict__ scores,
    int64_t* __restrict__ topk_indices,
    half* __restrict__ topk_weights,
    const bfloat16* __restrict__ per_expert_scale,
    const half* __restrict__ bias,
    int num_experts,
    int K,
    int bsz
)
{
    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    int num_warps = CEIL_DIVIDE(num_experts, 32);

    scores += num_experts * row;
    topk_indices += K * row;
    topk_weights += K * row;

    extern __shared__ unsigned char sh[];
    float* sh_key = reinterpret_cast<float*>(sh);
    float* max_red = sh_key + num_experts;

    bool mask = t < num_experts;
    float logit = mask ? routing_score_f(scores[t]) : -1.0e30f;
    // Router bias (gpt-oss): biased logits drive both the top-k selection and the softmax
    if (bias && mask)
        logit += __half2float(bias[t]);
    if (mask)
        sh_key[t] = logit;

    // Max logit for a stable softmax
    float max_logit = logit;
    max_logit = warp_reduce_max_f(max_logit);
    max_logit = __shfl_sync(0xffffffffu, max_logit, 0);
    if (num_warps > 1)
    {
        if (lane_id == 0) max_red[warp_id] = max_logit;
        __syncthreads();
        max_logit = lane_id < num_warps ? max_red[lane_id] : -1.0e30f;
        max_logit = warp_reduce_max_f(max_logit);
        max_logit = __shfl_sync(0xffffffffu, max_logit, 0);
    }
    __syncthreads();

    if (warp_id == 0)
    {
        float e;
        int out_idx;
        if (num_experts <= 128)
            warp_topk_shared<4, false>(sh_key, nullptr, num_experts, K, e, out_idx);
        else if (num_experts <= 256)
            warp_topk_shared<8, false>(sh_key, nullptr, num_experts, K, e, out_idx);
        else
            warp_topk_shared<MAX_NUM_EXPERTS / 32, false>(sh_key, nullptr, num_experts, K, e, out_idx);
        e = lane_id < K ? exp_det(e - max_logit) : 0.0f;
        float sum = warp_reduce_sum_first_k(e, K) + 1e-20f;
        e /= sum;

        if (lane_id < K)
        {
            if (per_expert_scale)
                e *= __bfloat162float(per_expert_scale[out_idx]);
            topk_indices[lane_id] = (int64_t) out_idx;
            topk_weights[lane_id] = __float2half_rn(e);
        }
    }
}


__launch_bounds__(MAX_NUM_EXPERTS)
__global__ void routing_std_kernel
(
    const half* __restrict__ scores,
    int64_t* __restrict__ topk_indices,
    half* __restrict__ topk_weights,
    const bfloat16* __restrict__ per_expert_scale,
    int num_experts,
    int K,
    int bsz
)
{
    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    int num_warps = CEIL_DIVIDE(num_experts, 32);

    scores += num_experts * row;
    topk_indices += K * row;
    topk_weights += K * row;

    extern __shared__ unsigned char sh[];
    int K_ = K + (K & 1);
    half* sh_v = reinterpret_cast<half*>(sh);
    int* sh_idx = reinterpret_cast<int*>(sh_v + K_ * num_warps);
    int* perm = reinterpret_cast<int*>(sh_idx + K_ * num_warps);
    half* max_red = sh_v;

    // Get max logit, shift prior to sorting so int order matches float order (same sign). Also
    // stabilizes softmax at output

    half max_logit = t < num_experts ? scores[t] : __ushort_as_half(0xfbff);
    max_logit = warp_reduce_max_h(max_logit);
    max_logit = __shfl_sync(0xffffffffu, max_logit, 0);

    if (num_warps > 1)
    {
        max_red[warp_id] = max_logit;
        __syncthreads();
        max_logit = lane_id < num_warps ? max_red[lane_id] : __ushort_as_half(0xfbff);
        max_logit = warp_reduce_max_h(max_logit);
        max_logit = __shfl_sync(0xffffffffu, max_logit, 0);
        // max_red aliases sh_v: no warp may start writing its top-K into sh_v below until every
        // warp has finished reading the reduction slots
        __syncthreads();
    }

    // Input logit, shifted

    int idx = t < num_experts ? t : -1;  // output index
    half v = t < num_experts ? __hsub(scores[t], max_logit) : __ushort_as_half(0xfbff);

    // Sort by v

    warp_radixsort_posf16(v, idx, perm + warp_id * 32);

    while (num_warps > 1)
    {
        if (warp_id < num_warps && lane_id < K)
        {
            int kpos = lane_id;
            sh_v[warp_id * K + kpos] = v;
            sh_idx[warp_id * K + kpos] = idx;
        }
        __syncthreads();

        int num_experts_k = K * num_warps;
        num_warps = CEIL_DIVIDE(num_experts_k, 32);

        if (warp_id < num_warps)
        {
            if (t < num_experts_k)
            {
                v = sh_v[t];
                idx = sh_idx[t];
            }
            else
            {
                v = __ushort_as_half(0xfbff);
                idx = -1;
            }
            warp_radixsort_posf16(v, idx, perm + warp_id * 32);
        }
        __syncthreads();
    }

    // Normalize output in first K lanes, store result

    if (warp_id == 0)
    {

        float e = exp_det(__half2float(v));
        float sum = warp_reduce_sum_first_k(e, K) + 1e-20;
        e /= sum;

        if (lane_id < K)
        {
            if (per_expert_scale)
                e *= __bfloat162float(per_expert_scale[idx]);
            int kpos = lane_id;
            topk_indices[kpos] = (int64_t) idx;
            topk_weights[kpos] = __float2half_rn(e);
        }
    }
}



// Group-limited DS3 routing (DeepSeek-V3 noaux_tc, Ling 3.x): selection keys are the activated
// logits plus the expert bias; each group of E / n_group experts scores as the sum of its two
// best keys, the topk_group best groups stay eligible and the final top-K runs over them. The
// mixing weights are the activations without the bias, normalized over the selection. Logits
// arrive in fp32: with hundreds of experts the selection margins sit below fp16 resolution, so
// the router projection is kept in fp32 for this path (routing_gemv_f32 for single rows).
// One block per row, one thread per expert; warp w scores groups w, w + warps, ...
template <int ACT>
__launch_bounds__(MAX_NUM_EXPERTS)
__global__ void routing_ds3_group_topk_kernel
(
    const float* __restrict__ scores,
    const float* __restrict__ bias,
    int64_t* __restrict__ topk_indices,
    half* __restrict__ topk_weights,
    const float scaling_factor,
    const int num_experts,
    const int K,
    const int n_group,
    const int topk_group
)
{
    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane_id = t % 32;
    int warp_id = t / 32;
    int num_warps = blockDim.x / 32;
    bool mask = t < num_experts;
    const int group_size = num_experts / n_group;

    scores += num_experts * row;
    topk_indices += K * row;
    topk_weights += K * row;

    extern __shared__ unsigned char sh[];
    float* sh_key = reinterpret_cast<float*>(sh);
    float* sh_payload = sh_key + num_experts;
    float* sh_gscore = sh_payload + num_experts;
    int* sh_gsel = reinterpret_cast<int*>(sh_gscore + n_group);

    if (mask)
    {
        float act = routing_act<ACT>(scores[t]);
        sh_key[t] = bias ? act + bias[t] : act;
        sh_payload[t] = act;
    }
    if (t < n_group) sh_gsel[t] = 0;
    __syncthreads();

    // Group scores: top-2 sum over the group's keys, one warp per group (a group of one expert
    // scores as that expert alone)
    for (int g = warp_id; g < n_group; g += num_warps)
    {
        const float* gk = sh_key + g * group_size;
        float b1 = -1.0e30f, b2 = -1.0e30f;
        for (int j = lane_id; j < group_size; j += 32)
        {
            float v = gk[j];
            if (v > b1) { b2 = b1; b1 = v; }
            else if (v > b2) { b2 = v; }
        }
        // Merge lanes: the warp maximum, then the maximum of what remains
        float m1 = b1;
        for (int offset = 16; offset > 0; offset >>= 1)
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, offset));
        // The lane holding m1 (lowest lane on ties) drops it and offers its second best
        unsigned int holders = __ballot_sync(0xffffffffu, b1 == m1);
        int holder = __ffs(holders) - 1;
        float rest = (lane_id == holder) ? b2 : b1;
        float m2 = rest;
        for (int offset = 16; offset > 0; offset >>= 1)
            m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, offset));
        if (lane_id == 0)
            sh_gscore[g] = m1 + (m2 > -1.0e29f ? m2 : 0.0f);
    }
    __syncthreads();

    // Keep the topk_group best groups (lowest index on ties, like the expert selection)
    if (warp_id == 0)
    {
        for (int k = 0; k < topk_group; ++k)
        {
            float best = -1.0e30f;
            int best_g = -1;
            for (int g = lane_id; g < n_group; g += 32)
            {
                float v = sh_gsel[g] ? -1.0e30f : sh_gscore[g];
                if (v > best) { best = v; best_g = g; }
            }
            float dummy = 0.0f;
            warp_reduce_best_f32(best, dummy, best_g);
            if (lane_id == 0 && best_g >= 0) sh_gsel[best_g] = 1;
            __syncwarp();
        }
    }
    __syncthreads();

    if (mask && !sh_gsel[t / group_size])
        sh_key[t] = -1.0e30f;
    __syncthreads();

    if (warp_id == 0)
    {
        float o;
        int out_idx;
        warp_topk_shared(sh_key, sh_payload, num_experts, K, o, out_idx);
        float sum = warp_reduce_sum_first_k(o, K) + 1e-20f;
        if (lane_id < K)
        {
            topk_indices[lane_id] = (int64_t) out_idx;
            topk_weights[lane_id] = __float2half_rn(o * scaling_factor / sum);
        }
    }
}


// fp32-output variant of the single-row router GEMV (same fixed-order FMA accumulation)
__global__ __launch_bounds__(RGEMV_WARPS * 32)
void routing_gemv_f32_kernel
(
    const half* __restrict__ x,         // (k)
    const half* __restrict__ gate_t,    // (E, k)
    float* __restrict__ scores,         // (E)
    const int k,
    const int E
)
{
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * RGEMV_WARPS + warp;
    if (row >= E) return;

    const half2* x2 = (const half2*) x;
    const half2* w2 = (const half2*) (gate_t + (size_t) row * k);

    float sum = 0.0f;
    for (int j = lane; j < k / 2; j += 32)
    {
        float2 xf = __half22float2(x2[j]);
        float2 wf = __half22float2(w2[j]);
        sum = fmaf(xf.x, wf.x, sum);
        sum = fmaf(xf.y, wf.y, sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);

    if (lane == 0)
        scores[row] = sum;
}


// Multi-row fp32 router projection: scores (R, E) = x (R, k) @ gate_t (E, k)^T. Every (row, expert)
// sum accumulates in the order of routing_gemv_f32_kernel (per-lane strided FMA chain, then the
// shuffle tree), so a row projects to the same bits whatever row count it arrives in, on every
// architecture: prefill, batched decode and single-token decode route identically on identical
// streams, as do tensor-parallel ranks. One warp per RGEMM32_ET experts x RGEMM32_RT rows; the
// operand rows stay in L1 across the tile
#define RGEMM32_ET 4
#define RGEMM32_RT 4
#define RGEMM32_WARPS 4

__global__ __launch_bounds__(RGEMM32_WARPS * 32)
void routing_gemm_f32_kernel
(
    const half* __restrict__ x,         // (R, k)
    const half* __restrict__ gate_t,    // (E, k)
    float* __restrict__ scores,         // (R, E)
    const int k,
    const int E,
    const int R
)
{
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int e0 = (blockIdx.x * RGEMM32_WARPS + warp) * RGEMM32_ET;
    int r0 = blockIdx.y * RGEMM32_RT;
    if (e0 >= E) return;

    // Rows / experts past the end alias the last valid one (computed, never stored)
    const half2* xp[RGEMM32_RT];
    const half2* wp[RGEMM32_ET];
    #pragma unroll
    for (int i = 0; i < RGEMM32_RT; ++i)
        xp[i] = (const half2*) (x + (size_t) min(r0 + i, R - 1) * k);
    #pragma unroll
    for (int j = 0; j < RGEMM32_ET; ++j)
        wp[j] = (const half2*) (gate_t + (size_t) min(e0 + j, E - 1) * k);

    float acc[RGEMM32_RT][RGEMM32_ET];
    #pragma unroll
    for (int i = 0; i < RGEMM32_RT; ++i)
        #pragma unroll
        for (int j = 0; j < RGEMM32_ET; ++j)
            acc[i][j] = 0.0f;

    for (int c = lane; c < k / 2; c += 32)
    {
        float2 xf[RGEMM32_RT];
        float2 wf[RGEMM32_ET];
        #pragma unroll
        for (int i = 0; i < RGEMM32_RT; ++i) xf[i] = __half22float2(xp[i][c]);
        #pragma unroll
        for (int j = 0; j < RGEMM32_ET; ++j) wf[j] = __half22float2(wp[j][c]);
        #pragma unroll
        for (int i = 0; i < RGEMM32_RT; ++i)
        {
            #pragma unroll
            for (int j = 0; j < RGEMM32_ET; ++j)
            {
                acc[i][j] = fmaf(xf[i].x, wf[j].x, acc[i][j]);
                acc[i][j] = fmaf(xf[i].y, wf[j].y, acc[i][j]);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < RGEMM32_RT; ++i)
    {
        #pragma unroll
        for (int j = 0; j < RGEMM32_ET; ++j)
        {
            float sum = acc[i][j];
            for (int offset = 16; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, offset);
            if (lane == 0 && r0 + i < R && e0 + j < E)
                scores[(size_t) (r0 + i) * E + e0 + j] = sum;
        }
    }
}


#if defined(USE_ROCM)
// RDNA few-row (speculative decode) form of the fp32 router projection (CUDA takes routing_gemv_rows_kernel
// at every row count): the GEMV's grid (one warp per expert, RGEMV_WARPS per block) over all
// R <= RGEMV_ROWS_MAX rows at once, so every (row, expert) sum is the GEMV's per-lane FMA chain and shuffle
// tree, bit-identical to routing_gemv_f32_kernel and routing_gemm_f32_kernel. routing_gemm_f32_kernel's
// 16-expert warps leave a 256-expert router at 16 blocks; this one launches E / RGEMV_WARPS
#define RGEMV_ROWS_MAX 8
#define RGEMV_ROWS_RDNA_WARPS 4

template <int RT, int WARPS, bool UNROLL4>
__global__ __launch_bounds__(WARPS * 32)
void routing_gemv_rows_f32_kernel
(
    const half* __restrict__ x,         // (RT, k)
    const half* __restrict__ gate_t,    // (E, k)
    float* __restrict__ scores,         // (RT, E)
    const int k,
    const int E
)
{
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * WARPS + warp;
    if (row >= E) return;

    const half2* w2 = (const half2*) (gate_t + (size_t) row * k);
    const half2* x2 = (const half2*) x;
    const int k2 = k / 2;

    float sum[RT];
    #pragma unroll
    for (int i = 0; i < RT; ++i) sum[i] = 0.0f;

    int j = lane;
    if constexpr (UNROLL4)
    {
        for (; j + 32 * 3 < k2; j += 32 * 4)
        {
            half2 w0 = w2[j];
            half2 w1 = w2[j + 32];
            half2 w2v = w2[j + 64];
            half2 w3 = w2[j + 96];
            float2 wf0 = __half22float2(w0);
            float2 wf1 = __half22float2(w1);
            float2 wf2 = __half22float2(w2v);
            float2 wf3 = __half22float2(w3);
            #pragma unroll
            for (int i = 0; i < RT; ++i)
            {
                const half2* xr = x2 + (size_t) i * k2 + j;
                float2 xf0 = __half22float2(xr[0]);
                float2 xf1 = __half22float2(xr[32]);
                float2 xf2 = __half22float2(xr[64]);
                float2 xf3 = __half22float2(xr[96]);
                float s = sum[i];
                s = fmaf(xf0.x, wf0.x, s); s = fmaf(xf0.y, wf0.y, s);
                s = fmaf(xf1.x, wf1.x, s); s = fmaf(xf1.y, wf1.y, s);
                s = fmaf(xf2.x, wf2.x, s); s = fmaf(xf2.y, wf2.y, s);
                s = fmaf(xf3.x, wf3.x, s); s = fmaf(xf3.y, wf3.y, s);
                sum[i] = s;
            }
        }
    }
    for (; j < k2; j += 32)
    {
        float2 wf = __half22float2(w2[j]);
        #pragma unroll
        for (int i = 0; i < RT; ++i)
        {
            float2 xf = __half22float2(x2[(size_t) i * k2 + j]);
            sum[i] = fmaf(xf.x, wf.x, sum[i]);
            sum[i] = fmaf(xf.y, wf.y, sum[i]);
        }
    }

    #pragma unroll
    for (int i = 0; i < RT; ++i)
    {
        float v = sum[i];
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, offset);
        if (lane == 0)
            scores[(size_t) i * E + row] = v;
    }
}
#endif


// fp32 router projection for any row count (see the kernels above): hidden (R, k) or (k) half,
// gate_t (E, k) half, scores (R, E) or (E) float
static void routing_proj_f32
(
    const at::Tensor& hidden,
    const at::Tensor& gate_t,
    at::Tensor& scores,
    cudaStream_t stream
)
{
    TORCH_CHECK_DTYPE(hidden, kHalf);
    TORCH_CHECK_DTYPE(gate_t, kHalf);
    TORCH_CHECK_DTYPE(scores, kFloat);
    TORCH_CHECK(gate_t.dim() == 2, "routing_proj_f32: gate_t must be (E, k)");
    int k = gate_t.size(1);
    int E = gate_t.size(0);
    TORCH_CHECK(k > 0 || hidden.numel() == 0, "routing_proj_f32: empty hidden dim");
    if (k == 0) { scores.zero_(); return; }
    int64_t R = hidden.numel() / k;
    TORCH_CHECK(hidden.numel() == R * k && scores.numel() == R * E, "routing_proj_f32: shape mismatch");
    TORCH_CHECK(hidden.is_contiguous() && gate_t.is_contiguous() && scores.is_contiguous(),
                "routing_proj_f32: tensors must be contiguous");
    TORCH_CHECK(!(k & 1) && !(((uintptr_t) hidden.data_ptr() | (uintptr_t) gate_t.data_ptr()) & 3),
                "routing_proj_f32: hidden dim must be even and the operands 4-byte aligned");
    if (R == 0) return;
#if !defined(USE_ROCM)
    launch_routing_gemv_rows<float>(
        (const half*) hidden.data_ptr(),
        (const half*) gate_t.data_ptr(),
        (float*) scores.data_ptr(),
        k, E, (int) R, stream);
    cuda_check(cudaPeekAtLastError());
    return;
#else
    static const bool rdna_f32 = []()
    {
        const char* e = std::getenv("EXL3_ROCM_ROUTING_F32");
        return !e || e[0] != '0';
    }();
    if (rdna_f32 && R == 1 && routing_gemv_rdna_try(hidden, gate_t, scores, stream))
    {
        cuda_check(cudaPeekAtLastError());
        return;
    }
    if (R == 1)
    {
        routing_gemv_f32_kernel<<<CEIL_DIVIDE(E, RGEMV_WARPS), RGEMV_WARPS * 32, 0, stream>>>
        (
            (const half*) hidden.data_ptr(),
            (const half*) gate_t.data_ptr(),
            (float*) scores.data_ptr(),
            k, E
        );
    }
    else if (R <= RGEMV_ROWS_MAX)
    {
        #define RGR_ARGS (const half*) hidden.data_ptr(), (const half*) gate_t.data_ptr(), (float*) scores.data_ptr(), k, E
        #define LAUNCH_RGR(W_, U4_) do { \
            dim3 grid(CEIL_DIVIDE(E, W_)); \
            dim3 block((W_) * 32); \
            switch (R) { \
                case 2: routing_gemv_rows_f32_kernel<2, W_, U4_><<<grid, block, 0, stream>>>(RGR_ARGS); break; \
                case 3: routing_gemv_rows_f32_kernel<3, W_, U4_><<<grid, block, 0, stream>>>(RGR_ARGS); break; \
                case 4: routing_gemv_rows_f32_kernel<4, W_, U4_><<<grid, block, 0, stream>>>(RGR_ARGS); break; \
                case 5: routing_gemv_rows_f32_kernel<5, W_, U4_><<<grid, block, 0, stream>>>(RGR_ARGS); break; \
                case 6: routing_gemv_rows_f32_kernel<6, W_, U4_><<<grid, block, 0, stream>>>(RGR_ARGS); break; \
                case 7: routing_gemv_rows_f32_kernel<7, W_, U4_><<<grid, block, 0, stream>>>(RGR_ARGS); break; \
                default: routing_gemv_rows_f32_kernel<8, W_, U4_><<<grid, block, 0, stream>>>(RGR_ARGS); break; \
            } \
        } while (0)
        if (rdna_f32) LAUNCH_RGR(RGEMV_ROWS_RDNA_WARPS, true);
        else          LAUNCH_RGR(RGEMV_WARPS, false);
        #undef LAUNCH_RGR
        #undef RGR_ARGS
    }
    else
    {
        dim3 grid(CEIL_DIVIDE(E, RGEMM32_WARPS * RGEMM32_ET), CEIL_DIVIDE((int) R, RGEMM32_RT));
        routing_gemm_f32_kernel<<<grid, RGEMM32_WARPS * 32, 0, stream>>>
        (
            (const half*) hidden.data_ptr(),
            (const half*) gate_t.data_ptr(),
            (float*) scores.data_ptr(),
            k, E, (int) R
        );
    }
    cuda_check(cudaPeekAtLastError());
#endif
}


/*
Group-limited DS3 routing (n_group > 1) on fp32 logits

scores: router logits, float32, shape (bsz, num_experts), computed by the caller
        (routing_gemv_f32 for single rows, an fp32 matmul otherwise)
bias: selection bias, float32, shape (num_experts) (optional)
topk_indices: int64, shape (bsz, k)
topk_weights: float16, shape (bsz, k)
*/

void routing_ds3_group
(
    const at::Tensor& scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const float scaling_factor,
    const int act_fn,
    const int n_group,
    const int topk_group
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(scores, kFloat);
    TORCH_CHECK_DTYPE_OPT(bias, kFloat);
    TORCH_CHECK_DTYPE(topk_indices, kLong);
    TORCH_CHECK_DTYPE(topk_weights, kHalf);
    TORCH_CHECK_SHAPES(scores, 0, topk_indices, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_weights, 0, 1);
    TORCH_CHECK_SHAPES(topk_indices, 1, topk_weights, 1, 1);
    TORCH_CHECK(scores.is_contiguous() && topk_indices.is_contiguous() && topk_weights.is_contiguous(),
                "routing_ds3_group: tensors must be contiguous");

    int bsz = scores.size(0);
    int num_experts = scores.size(1);
    int K = topk_indices.size(1);

    TORCH_CHECK(num_experts <= MAX_NUM_EXPERTS, "Too many experts");
    TORCH_CHECK(K <= MAX_K, "Too many experts per token");
    TORCH_CHECK(num_experts > 0 && K > 0 && K <= num_experts, "routing_ds3_group: bad K / expert count");
    TORCH_CHECK(n_group > 0 && num_experts % n_group == 0, "routing_ds3_group: n_group must divide the expert count");
    TORCH_CHECK(n_group <= MAX_NUM_EXPERTS, "routing_ds3_group: too many groups");
    TORCH_CHECK(topk_group > 0 && topk_group <= n_group, "routing_ds3_group: topk_group out of range");
    TORCH_CHECK(K <= topk_group * (num_experts / n_group), "routing_ds3_group: K exceeds the eligible experts");
    TORCH_CHECK(!bias.has_value() || bias.value().numel() == num_experts, "routing_ds3_group: bias size");
    if (bsz == 0) return;

    int num_warps = CEIL_DIVIDE(num_experts, 32);
    int num_threads = num_warps * 32;
    size_t shmem = num_experts * 2 * sizeof(float) + n_group * (sizeof(float) + sizeof(int));
    auto kernel = act_fn == ROUTING_ACT_SQRTSP ?
        routing_ds3_group_topk_kernel<ROUTING_ACT_SQRTSP> :
        routing_ds3_group_topk_kernel<ROUTING_ACT_SIGMOID>;
    kernel<<<bsz, num_threads, shmem, stream>>>
    (
        (const float*) scores.data_ptr(),
        (const float*) OPTPTR(bias),
        (int64_t*) topk_indices.data_ptr(),
        (half*) topk_weights.data_ptr(),
        scaling_factor,
        num_experts,
        K,
        n_group,
        topk_group
    );
    cuda_check(cudaPeekAtLastError());
}


/*
Router projection with fp32 output: scores = hidden @ gate_t.T, fixed accumulation order (the
same bits per row for any row count)

hidden: (k) or (R, k) float16; gate_t: (E, k) float16 (transposed gate copy); scores: (E) or (R, E) float32
*/

void routing_gemv_f32
(
    const at::Tensor& hidden,
    const at::Tensor& gate_t,
    at::Tensor scores
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    routing_proj_f32(hidden, gate_t, scores, stream);
}


/*
DS3 routing for n_group == 1, topk_group

hidden: Input hidden states, float16, shape (..., hidden_dim)
gate: Router gate matrix, float16, shape (hidden_dim, num_experts)
scores: Output routing logits buffer, float16, shape (bsz, num_experts)
bias: Pre-topk bias, float16, shape (1, num_experts)
topk_indices: int64, shape (bsz, k)
topk_weights: float16, shape (bsz, k)
routed_scaling_factor: float32
act_fn: score activation, ROUTING_ACT_SIGMOID (DS3/dots) or ROUTING_ACT_SQRTSP (DSv4)
*/

#if defined(USE_ROCM)
    #include "rocm/routing_fused_rdna.cuh"
#endif

void routing_ds3_nogroup
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    at::Tensor scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const float scaling_factor,
    const c10::optional<at::Tensor>& gate_t,
    const int act_fn,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(hidden, kHalf);
    TORCH_CHECK_DTYPE(gate, kHalf);
    TORCH_CHECK_SHAPES_OPT(bias, 0, scores, 1, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_indices, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_weights, 0, 1);
    TORCH_CHECK_SHAPES(hidden, -1, gate, 0, 1);
    TORCH_CHECK_SHAPES(gate, 1, scores, -1, 1);
    TORCH_CHECK_SHAPES(topk_indices, 1, topk_weights, 1, 1);
    TORCH_CHECK_DTYPE(scores, kHalf);
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_DTYPE(topk_indices, kLong);
    TORCH_CHECK_DTYPE(topk_weights, kHalf);

    int bsz = scores.size(0);
    int num_experts = scores.size(1);
    int K = topk_indices.size(1);

    TORCH_CHECK(num_experts <= MAX_NUM_EXPERTS, "Too many experts");
    TORCH_CHECK(K <= MAX_K, "Too many experts per token");
    TORCH_CHECK(K <= num_experts, "K cannot exceed number of experts");
    TORCH_CHECK(num_experts > 0, "routing_ds3_nogroup: top-k over an empty expert set");
    TORCH_CHECK(K > 0, "routing_ds3_nogroup: K = 0 (the weights normalize over an empty selection)");
    TORCH_CHECK(hidden.numel() == (int64_t) bsz * hidden.size(-1), "routing_ds3_nogroup: hidden and scores row counts differ");
    if (bsz == 0) return;

#if defined(USE_ROCM)
    // RDNA: bsz 1 router GEMV + top-k in one launch (rocm/routing_fused_rdna.cuh)
    if (routing_ds3_nogroup_fused_try(hidden, gate_t, scores, bias, topk_indices, topk_weights, scaling_factor, act_fn, stream))
        return;
#endif

    routing_gemv(hidden, gate, gate_t, gate_i8, gate_sb, scores, stream);

    int num_warps = CEIL_DIVIDE(num_experts, 32);
    int num_threads = num_warps * 32;

    // The iterative top-K kernel beats the radix-sort kernel at every measured size
    size_t shmem = num_experts * 2 * sizeof(float);
    auto kernel = act_fn == ROUTING_ACT_SQRTSP ?
        routing_ds3_nogroup_topk_kernel<ROUTING_ACT_SQRTSP> :
        routing_ds3_nogroup_topk_kernel<ROUTING_ACT_SIGMOID>;
    kernel<<<bsz, num_threads, shmem, stream>>>
    (
        (const half*) scores.data_ptr(),
        (const half*) OPTPTR(bias),
        (int64_t*) topk_indices.data_ptr(),
        (half*) topk_weights.data_ptr(),
        scaling_factor,
        num_experts,
        K,
        bsz
    );
    cuda_check(cudaPeekAtLastError());
}


void routing_ds3_nogroup_logits
(
    at::Tensor scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const float scaling_factor,
    const bool use_topk,
    const int act_fn
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_OPT(bias, 0, scores, 1, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_indices, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_weights, 0, 1);
    TORCH_CHECK_SHAPES(topk_indices, 1, topk_weights, 1, 1);
    TORCH_CHECK_DTYPE(scores, kHalf);
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_DTYPE(topk_indices, kLong);
    TORCH_CHECK_DTYPE(topk_weights, kHalf);

    int bsz = scores.size(0);
    int num_experts = scores.size(1);
    int K = topk_indices.size(1);

    TORCH_CHECK(num_experts <= MAX_NUM_EXPERTS, "Too many experts");
    TORCH_CHECK(K <= MAX_K, "Too many experts per token");
    TORCH_CHECK(K <= num_experts, "K cannot exceed number of experts");
    TORCH_CHECK(num_experts > 0, "routing_ds3_nogroup_logits: top-k over an empty expert set");
    TORCH_CHECK(K > 0, "routing_ds3_nogroup_logits: K = 0 (the weights normalize over an empty selection)");

    int num_warps = CEIL_DIVIDE(num_experts, 32);
    int num_threads = num_warps * 32;

    // The radix-sort variant merges K of every 32 candidates per stage, which stops converging
    // past K = 16 (the iterative kernel is the one the model paths use)
    TORCH_CHECK(use_topk || K <= 16, "routing_ds3_nogroup_logits: radix-sort kernel supports K <= 16");
    if (bsz == 0) return;
    if (use_topk)
    {
        size_t shmem = num_experts * 2 * sizeof(float);
        auto kernel = act_fn == ROUTING_ACT_SQRTSP ?
            routing_ds3_nogroup_topk_kernel<ROUTING_ACT_SQRTSP> :
            routing_ds3_nogroup_topk_kernel<ROUTING_ACT_SIGMOID>;
        kernel<<<bsz, num_threads, shmem, stream>>>
        (
            (const half*) scores.data_ptr(),
            (const half*) OPTPTR(bias),
            (int64_t*) topk_indices.data_ptr(),
            (half*) topk_weights.data_ptr(),
            scaling_factor,
            num_experts,
            K,
            bsz
        );
    }
    else
    {
        int K_ = K + (K & 1);
        size_t shmem = num_warps * K_ * (2 * sizeof(float) + sizeof(int))
                     + num_threads * sizeof(int)
                     + num_warps * sizeof(float);
        auto kernel = act_fn == ROUTING_ACT_SQRTSP ?
            routing_ds3_nogroup_kernel<ROUTING_ACT_SQRTSP> :
            routing_ds3_nogroup_kernel<ROUTING_ACT_SIGMOID>;
        kernel<<<bsz, num_threads, shmem, stream>>>
        (
            (const half*) scores.data_ptr(),
            (const half*) OPTPTR(bias),
            (int64_t*) topk_indices.data_ptr(),
            (half*) topk_weights.data_ptr(),
            scaling_factor,
            num_experts,
            K,
            bsz
        );
    }

    cuda_check(cudaPeekAtLastError());
}


/*
Routing weights for externally-selected experts (e.g. DSv4 hash-MoE, where selection is a
frozen token-id -> experts table): scores = hidden @ gate, then weights = normalized
activated scores gathered at `selected`, times scaling_factor. Selection order is preserved.

hidden: Input hidden states, float16, shape (bsz, hidden_dim)
gate: Router gate matrix, float16, shape (hidden_dim, num_experts)
scores: Output routing logits buffer, float16, shape (bsz, num_experts)
selected: Expert indices, int64, shape (bsz, k)
weights: Output, float16, shape (bsz, k)
*/

// Dynamic expert placement (CPU expert split): one pass over the selected-expert ids that
// records hit counts, translates router ids to physical slots inplace (the bsz-1 routing
// statics are read by captured graphs at baked addresses), and emits the worker-side
// selection with GPU-resident picks replaced by the -1 sentinel. Replaces a 4-5 launch
// torch chain per MoE layer per step, which measurably outweighed the placement benefit on
// 40-layer models

__global__ void moe_split_map_kernel
(
    int64_t* __restrict__ sel,           // (n,) router ids in, physical slots out
    const int64_t* __restrict__ map,     // (E,) router id -> physical slot
    float* __restrict__ hist,            // (E,) hit counts (router space), or nullptr to skip
    int64_t* __restrict__ sel_cpu,       // (n,) out: worker slot if CPU-resident else -1
    const int n,
    const int first_cpu_slot
)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t r = sel[i];
    if (hist) atomicAdd(&hist[r], 1.0f);
    int64_t p = map[r];
    sel_cpu[i] = p >= first_cpu_slot ? p - first_cpu_slot : -1;
    sel[i] = p;
}

void moe_split_map
(
    at::Tensor sel,
    const at::Tensor& map,
    const c10::optional<at::Tensor>& hist,
    at::Tensor sel_cpu,
    const int64_t first_cpu_slot
)
{
    const at::cuda::OptionalCUDAGuard device_guard(sel.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK_DTYPE(map, kLong);
    float* hist_ptr = nullptr;
    if (hist.has_value())
    {
        TORCH_CHECK_DTYPE(hist.value(), kFloat);
        hist_ptr = (float*) hist.value().data_ptr();
    }
    TORCH_CHECK_DTYPE(sel_cpu, kLong);
    int n = (int) sel.numel();
    TORCH_CHECK(sel_cpu.numel() >= n, "moe_split_map: sel_cpu too small");
    if (n == 0) return;
    int threads = n < 1024 ? n : 1024;
    int blocks = (n + threads - 1) / threads;
    moe_split_map_kernel<<<blocks, threads, 0, stream>>>
    (
        (int64_t*) sel.data_ptr(),
        (const int64_t*) map.data_ptr(),
        hist_ptr,
        (int64_t*) sel_cpu.data_ptr(),
        n, (int) first_cpu_slot
    );
    cuda_check(cudaPeekAtLastError());
}

// Fused issue for the CPU expert split (decode-size jobs): one launch replaces the map/
// translate kernel, the int32 cast, the zero-pad and the three D2H memcpys of the two-phase
// submit path. The kernel writes the staged inputs straight into the device-mapped pinned
// slot with zero-copy stores, and skips the activation/weight payload entirely (no PCIe
// traffic) when no selected expert is CPU-resident (common case with a hot/cold-swapped
// tail). dev_count[slot] tells the collect kernel whether the worker produced anything. With
// `map`, also translates sel to physical slots in place and bumps the hit histogram (the
// dynamic-placement duties of moe_split_map)
__global__ void moe_split_issue_kernel
(
    int64_t* __restrict__ sel,           // (rows * topk,) router ids; physical slots out (map mode)
    const int64_t* __restrict__ map,     // (E,) or null (static split: ids are physical already)
    float* __restrict__ hist,            // (E,) or null
    const half* __restrict__ y,          // (rows, h_) device, contiguous
    const half* __restrict__ w,          // (rows, topk) device, contiguous
    int32_t* __restrict__ h_sel,         // slot sel, mapped host (rows, topk)
    half* __restrict__ h_x,              // slot x, mapped host (rows, hi)
    half* __restrict__ h_w,              // slot w, mapped host (rows, topk)
    int32_t* __restrict__ dev_count,     // (num_slots,) device
    const int n,                         // rows * topk
    const int rows,
    const int h_,
    const int hi,
    const int first_cpu,
    const int slot_idx
)
{
    __shared__ int s_any;
    const int t = threadIdx.x;
    if (t == 0) s_any = 0;
    __syncthreads();

    int any = 0;
    for (int i = t; i < n; i += blockDim.x)
    {
        int64_t p = sel[i];
        if (map)
        {
            atomicAdd(&hist[p], 1.0f);
            p = map[p];
            sel[i] = p;
        }
        int32_t lc = p >= first_cpu ? (int32_t)(p - first_cpu) : -1;
        h_sel[i] = lc;
        any |= (lc >= 0);
    }
    if (any) atomicOr(&s_any, 1);
    __syncthreads();
    if (t == 0) dev_count[slot_idx] = s_any;
    if (!s_any)
    {
        __threadfence_system();
        return;
    }

    for (int i = t; i < n; i += blockDim.x)
        h_w[i] = w[i];

    // Activations, zero-padded to the quantized input width. Vectorized when both widths
    // are 8-half aligned (they are for every real model dim); PCIe write-combining wants
    // the widest coalesced stores it can get
    if ((h_ & 7) == 0 && (hi & 7) == 0)
    {
        const int h8 = h_ >> 3, hi8 = hi >> 3;
        const int4* y4 = reinterpret_cast<const int4*>(y);
        int4* x4 = reinterpret_cast<int4*>(h_x);
        const int4 z = {0, 0, 0, 0};
        const int total = rows * hi8;
        for (int i = t; i < total; i += blockDim.x)
        {
            const int row = i / hi8;
            const int c = i - row * hi8;
            x4[i] = c < h8 ? y4[row * h8 + c] : z;
        }
    }
    else
    {
        const int total = rows * hi;
        for (int i = t; i < total; i += blockDim.x)
        {
            const int row = i / hi;
            const int c = i - row * hi;
            h_x[i] = c < h_ ? y[row * h_ + c] : __float2half_rn(0.0f);
        }
    }
    __threadfence_system();
}

void moe_split_issue
(
    at::Tensor sel,
    const c10::optional<at::Tensor>& map,
    const c10::optional<at::Tensor>& hist,
    const at::Tensor& y,
    const at::Tensor& w,
    int64_t h_sel_ptr,
    int64_t h_x_ptr,
    int64_t h_w_ptr,
    at::Tensor dev_count,
    const int64_t slot_idx,
    const int64_t hi,
    const int64_t first_cpu
)
{
    const at::cuda::OptionalCUDAGuard device_guard(sel.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK_DTYPE(w, kHalf);
    TORCH_CHECK_DTYPE(dev_count, kInt);
    TORCH_CHECK(y.is_contiguous() && w.is_contiguous() && sel.is_contiguous(),
                "moe_split_issue: inputs must be contiguous");
    TORCH_CHECK(map.has_value() == hist.has_value(), "moe_split_issue: map requires hist");
    TORCH_CHECK_DTYPE_OPT(map, kLong);
    TORCH_CHECK_DTYPE_OPT(hist, kFloat);
    TORCH_CHECK_DIM(y, 2);
    int n = (int) sel.numel();
    int rows = (int) y.size(0);
    int h_ = (int) y.size(1);
    TORCH_CHECK(w.numel() == n && (rows ? n % rows == 0 : n == 0), "moe_split_issue: sel and w must hold rows * topk entries");
    // n = 0 still launches: the slot's dev_count must read 0 so collect skips the stale slot
    moe_split_issue_kernel<<<1, 1024, 0, stream>>>
    (
        (int64_t*) sel.data_ptr(),
        map ? (const int64_t*) map.value().data_ptr() : nullptr,
        hist ? (float*) hist.value().data_ptr() : nullptr,
        (const half*) y.data_ptr(),
        (const half*) w.data_ptr(),
        reinterpret_cast<int32_t*>(h_sel_ptr),
        reinterpret_cast<half*>(h_x_ptr),
        reinterpret_cast<half*>(h_w_ptr),
        (int32_t*) dev_count.data_ptr(),
        n, rows, h_, (int) hi, (int) first_cpu, (int) slot_idx
    );
    cuda_check(cudaPeekAtLastError());
}

// Fused collect for the split path: fold the worker's partial into the routed sum straight
// from the pinned slot (replacing the H2D memcpy, the width trim and the separate add), or
// do nothing at all -- no PCIe reads -- when the issue kernel recorded an empty job. Loads
// go through volatile so no stale line can be served for a slot's previous tenant
__global__ void moe_split_collect_add_vec4_kernel
(
    float4* __restrict__ final_out,      // (rows, h_/4) device, contiguous
    const float4* __restrict__ h_out,    // slot out, mapped host (rows, ho/4)
    const int32_t* __restrict__ dev_count,
    const int total4,                    // rows * (h_ / 4)
    const int h4,
    const int ho4,
    const int slot_idx
)
{
    if (dev_count[slot_idx] == 0) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total4) return;
    const int row = i / h4;
    const int c = i - row * h4;
    const float4* src = h_out + (size_t) row * ho4 + c;
    float4 v;
#if defined(__CUDA_ARCH__)
    asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(src));
#else
    const volatile float* vf = reinterpret_cast<const volatile float*>(src);
    v.x = vf[0]; v.y = vf[1]; v.z = vf[2]; v.w = vf[3];
#endif
    float4 dst = final_out[i];
    dst.x += v.x; dst.y += v.y; dst.z += v.z; dst.w += v.w;
    final_out[i] = dst;
}

__global__ void moe_split_collect_add_kernel
(
    float* __restrict__ final_out,       // (rows, h_) device, contiguous
    const float* __restrict__ h_out,     // slot out, mapped host (rows, ho)
    const int32_t* __restrict__ dev_count,
    const int total,                     // rows * h_
    const int h_,
    const int ho,
    const int slot_idx
)
{
    if (dev_count[slot_idx] == 0) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int row = i / h_;
    const int c = i - row * h_;
    const volatile float* vo = h_out;
    final_out[i] += vo[row * ho + c];
}

void moe_split_collect_add
(
    at::Tensor final_out,
    int64_t h_out_ptr,
    const at::Tensor& dev_count,
    const int64_t slot_idx,
    const int64_t ho
)
{
    const at::cuda::OptionalCUDAGuard device_guard(final_out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(final_out, kFloat);
    TORCH_CHECK_DTYPE(dev_count, kInt);
    TORCH_CHECK(final_out.is_contiguous(), "moe_split_collect_add: output must be contiguous");
    int rows = (int) final_out.size(0);
    int h_ = (int) final_out.size(1);
    int total = rows * h_;
    if (total == 0) return;
    void* out_p = final_out.data_ptr();
    const bool can_vec4 = ((h_ & 3) == 0) && ((ho & 3) == 0) &&
                          (((reinterpret_cast<uintptr_t>(out_p) | static_cast<uintptr_t>(h_out_ptr)) & 15u) == 0);
    if (can_vec4)
    {
        int total4 = total >> 2;
        int threads = total4 < 512 ? total4 : 512;
        int blocks = (total4 + threads - 1) / threads;
        moe_split_collect_add_vec4_kernel<<<blocks, threads, 0, stream>>>
        (
            reinterpret_cast<float4*>(out_p),
            reinterpret_cast<const float4*>(h_out_ptr),
            (const int32_t*) dev_count.data_ptr(),
            total4, h_ >> 2, (int) (ho >> 2), (int) slot_idx
        );
    }
    else
    {
        int threads = total < 1024 ? total : 1024;
        int blocks = (total + threads - 1) / threads;
        moe_split_collect_add_kernel<<<blocks, threads, 0, stream>>>
        (
            (float*) out_p,
            reinterpret_cast<const float*>(h_out_ptr),
            (const int32_t*) dev_count.data_ptr(),
            total, h_, (int) ho, (int) slot_idx
        );
    }
    cuda_check(cudaPeekAtLastError());
}

__global__ void routing_sel_norm_kernel
(
    const half* __restrict__ scores,
    const int64_t* __restrict__ selected,
    half* __restrict__ weights,
    const float scaling_factor,
    const int num_experts,
    const int K,
    const int act_fn
)
{
    int row = blockIdx.x;
    int lane = threadIdx.x;

    float o = 0.0f;
    if (lane < K)
    {
        // Selections come from the router or from a checkpoint table (hash routing); the table
        // is validated at load, the bound here keeps any producer inside the score row (issue #526)
        int e = max(0, min((int) selected[row * K + lane], num_experts - 1));
        float logit = __half2float(scores[row * num_experts + e]);
        o = act_fn == ROUTING_ACT_SQRTSP ?
            routing_act<ROUTING_ACT_SQRTSP>(logit) :
            routing_act<ROUTING_ACT_SIGMOID>(logit);
    }

    float sum = warp_reduce_sum_first_k(o, K) + 1e-20f;
    if (lane < K)
        weights[row * K + lane] = __float2half_rn(o * scaling_factor / sum);
}

void routing_sel_norm
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    at::Tensor scores,
    const at::Tensor& selected,
    at::Tensor weights,
    const float scaling_factor,
    const c10::optional<at::Tensor>& gate_t,
    const int act_fn,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(hidden, kHalf);
    TORCH_CHECK_DTYPE(gate, kHalf);
    TORCH_CHECK_DTYPE(scores, kHalf);
    TORCH_CHECK_DTYPE(selected, kLong);
    TORCH_CHECK_DTYPE(weights, kHalf);
    TORCH_CHECK_SHAPES(hidden, -1, gate, 0, 1);
    TORCH_CHECK_SHAPES(gate, 1, scores, -1, 1);
    TORCH_CHECK_SHAPES(scores, 0, selected, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, weights, 0, 1);
    TORCH_CHECK_SHAPES(selected, 1, weights, 1, 1);

    int bsz = scores.size(0);
    int num_experts = scores.size(1);
    int K = selected.size(1);
    TORCH_CHECK(K <= 32, "routing_sel_norm: K > 32");
    TORCH_CHECK(num_experts > 0, "routing_sel_norm: empty expert set");
    TORCH_CHECK(K > 0, "routing_sel_norm: K = 0 (the weights normalize over an empty selection)");
    TORCH_CHECK(hidden.numel() == (int64_t) bsz * hidden.size(-1), "routing_sel_norm: hidden and scores row counts differ");
    if (bsz == 0) return;

    routing_gemv(hidden, gate, gate_t, gate_i8, gate_sb, scores, stream);

    routing_sel_norm_kernel<<<bsz, 32, 0, stream>>>
    (
        (const half*) scores.data_ptr(),
        (const int64_t*) selected.data_ptr(),
        (half*) weights.data_ptr(),
        scaling_factor,
        num_experts,
        K,
        act_fn
    );
    cuda_check(cudaPeekAtLastError());
}

/*
Standard softmax routing

hidden: Input hidden states, float16, shape (..., hidden_dim)
gate: Router gate matrix, float16, shape (hidden_dim, num_experts)
scores: Output routing logits buffer, float16 or float32, shape (bsz, num_experts). float32 selects the
        fp32 projection (needs gate_t) and a top-k on unrounded logits
topk_indices: int64, shape (bsz, k)
topk_weights: float16, shape (bsz, k)
*/

void routing_std
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    at::Tensor scores,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const c10::optional<at::Tensor>& per_expert_scale,
    const c10::optional<at::Tensor>& gate_t,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(hidden, kHalf);
    TORCH_CHECK_DTYPE(gate, kHalf);
    TORCH_CHECK_SHAPES(scores, 0, topk_indices, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_weights, 0, 1);
    TORCH_CHECK_SHAPES(hidden, -1, gate, 0, 1);
    TORCH_CHECK_SHAPES(gate, 1, scores, -1, 1);
    TORCH_CHECK_SHAPES(topk_indices, 1, topk_weights, 1, 1);
    TORCH_CHECK_SHAPES_OPT(per_expert_scale, 0, scores, 1, 1);
    const bool f32 = scores.scalar_type() == at::kFloat;
    TORCH_CHECK(f32 || scores.scalar_type() == at::kHalf, "routing_std: scores must be float16 or float32");
    TORCH_CHECK_DTYPE(topk_indices, kLong);
    TORCH_CHECK_DTYPE(topk_weights, kHalf);
    TORCH_CHECK_DTYPE_OPT(per_expert_scale, kBFloat16);

    int bsz = scores.size(0);
    int num_experts = scores.size(1);
    int K = topk_indices.size(1);

    TORCH_CHECK(num_experts <= MAX_NUM_EXPERTS, "Too many experts");
    TORCH_CHECK(K <= MAX_K, "Too many experts per token");
    TORCH_CHECK(K <= num_experts, "K cannot exceed number of experts");
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_SHAPES_OPT(bias, 0, scores, 1, 1);
    TORCH_CHECK(num_experts > 0, "routing_std: top-k over an empty expert set");
    TORCH_CHECK(K > 0, "routing_std: K = 0 (the weights normalize over an empty selection)");
    TORCH_CHECK(hidden.numel() == (int64_t) bsz * hidden.size(-1), "routing_std: hidden and scores row counts differ");
    if (bsz == 0) return;

    int num_warps = CEIL_DIVIDE(num_experts, 32);
    int num_threads = num_warps * 32;
    size_t shmem = (num_experts + num_warps) * sizeof(float);

    if (f32)
    {
        // float32 logits: the fixed-order fp32 projection for every row count, and the top-k
        // selects on its full precision (the fp16 rounding of the logits is coarser than the
        // margin between the K-th and the next expert on a share of the rows)
        TORCH_CHECK(gate_t.has_value(), "routing_std: float32 logits need the transposed gate");
        routing_proj_f32(hidden, gate_t.value(), scores, stream);
        routing_std_topk_kernel<float><<<bsz, num_threads, shmem, stream>>>
        (
            (const float*) scores.data_ptr(),
            (int64_t*) topk_indices.data_ptr(),
            (half*) topk_weights.data_ptr(),
            (const bfloat16*) OPTPTR(per_expert_scale),
            (const half*) OPTPTR(bias),
            num_experts,
            K,
            bsz
        );
    }
    else
    {
        routing_gemv(hidden, gate, gate_t, gate_i8, gate_sb, scores, stream);
        routing_std_topk_kernel<half><<<bsz, num_threads, shmem, stream>>>
        (
            (const half*) scores.data_ptr(),
            (int64_t*) topk_indices.data_ptr(),
            (half*) topk_weights.data_ptr(),
            (const bfloat16*) OPTPTR(per_expert_scale),
            (const half*) OPTPTR(bias),
            num_experts,
            K,
            bsz
        );
    }
    cuda_check(cudaPeekAtLastError());
}


void routing_std_logits
(
    at::Tensor scores,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const c10::optional<at::Tensor>& per_expert_scale,
    const bool use_topk,
    const c10::optional<at::Tensor>& bias
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES(scores, 0, topk_indices, 0, 1);
    TORCH_CHECK_SHAPES(scores, 0, topk_weights, 0, 1);
    TORCH_CHECK_SHAPES(topk_indices, 1, topk_weights, 1, 1);
    TORCH_CHECK_SHAPES_OPT(per_expert_scale, 0, scores, 1, 1);
    const bool f32 = scores.scalar_type() == at::kFloat;
    TORCH_CHECK(f32 || scores.scalar_type() == at::kHalf, "routing_std_logits: scores must be float16 or float32");
    TORCH_CHECK_DTYPE(topk_indices, kLong);
    TORCH_CHECK_DTYPE(topk_weights, kHalf);
    TORCH_CHECK_DTYPE_OPT(per_expert_scale, kBFloat16);
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_SHAPES_OPT(bias, 0, scores, 1, 1);

    int bsz = scores.size(0);
    int num_experts = scores.size(1);
    int K = topk_indices.size(1);

    TORCH_CHECK(num_experts <= MAX_NUM_EXPERTS, "Too many experts");
    TORCH_CHECK(K <= MAX_K, "Too many experts per token");
    TORCH_CHECK(K <= num_experts, "K cannot exceed number of experts");
    TORCH_CHECK(num_experts > 0, "routing_std_logits: top-k over an empty expert set");
    TORCH_CHECK(K > 0, "routing_std_logits: K = 0 (the weights normalize over an empty selection)");

    int num_warps = CEIL_DIVIDE(num_experts, 32);
    int num_threads = num_warps * 32;

    TORCH_CHECK(use_topk || K <= 16, "routing_std_logits: radix-sort kernel supports K <= 16");
    TORCH_CHECK(use_topk || (!f32 && !bias.has_value()), "routing_std_logits: radix-sort kernel requires half scores without bias");
    if (bsz == 0) return;
    if (use_topk)
    {
        size_t shmem = (num_experts + num_warps) * sizeof(float);
        if (f32)
        {
            routing_std_topk_kernel<float><<<bsz, num_threads, shmem, stream>>>
            (
                (const float*) scores.data_ptr(),
                (int64_t*) topk_indices.data_ptr(),
                (half*) topk_weights.data_ptr(),
                (const bfloat16*) OPTPTR(per_expert_scale),
                (const half*) OPTPTR(bias),
                num_experts,
                K,
                bsz
            );
        }
        else
        {
            routing_std_topk_kernel<half><<<bsz, num_threads, shmem, stream>>>
            (
                (const half*) scores.data_ptr(),
                (int64_t*) topk_indices.data_ptr(),
                (half*) topk_weights.data_ptr(),
                (const bfloat16*) OPTPTR(per_expert_scale),
                (const half*) OPTPTR(bias),
                num_experts,
                K,
                bsz
            );
        }
    }
    else
    {
        int K_ = K + (K & 1);
        size_t shmem = num_warps * K_ * (sizeof(float) + sizeof(int))
                     + num_threads * sizeof(int)
                     + num_warps * sizeof(float);
        routing_std_kernel<<<bsz, num_threads, shmem, stream>>>
        (
            (const half*) scores.data_ptr(),
            (int64_t*) topk_indices.data_ptr(),
            (half*) topk_weights.data_ptr(),
            (const bfloat16*) OPTPTR(per_expert_scale),
            num_experts,
            K,
            bsz
        );
    }

    cuda_check(cudaPeekAtLastError());
}
