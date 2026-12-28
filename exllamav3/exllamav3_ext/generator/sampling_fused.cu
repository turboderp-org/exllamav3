#include <cuda_fp16.h>
#include "sampling_fused.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include <limits>
#include <curand_kernel.h>
#include "../reduction.cuh"

// Fused terminal sampling step for collapsed sampler stacks. Computes, in one pass over the
// logits, the equivalent of the temperature/min-P/Gumbel pipelines without materializing a
// softmax:
//
//   p_i >= min_p * p_max                    <=>  l_i >= M + ln(min_p),  M = max(l)
//   softmax(l)^(1/T) renormalized           <=>  softmax(l / T)
//   categorical sample from softmax(l / T)  ==   argmax(l_i / T + g_i), g_i ~ Gumbel(0, 1)
//
// Modes:
//   0: greedy argmax (temperature/min-P have no effect on the winner)
//   1: Gumbel sample of softmax(l / T)
//   2: Gumbel sample of softmax(l / T) restricted to { i : l_i >= M + minp_log }, where
//      minp_log = ln(min_p) if min-P precedes temperature in the stack, T * ln(min_p) if it
//      follows it
//
// The Gumbel noise stream matches gumbel_noise_f16/f32/log (Philox keyed on (random, index)),
// so a collapsed stack picks the same token as the uncollapsed reference for the same rand_u32,
// up to float rounding at exact ties. The optional additive logit mask (half, one row or bsz
// rows) replaces the logits + logit_mask add on the Python side; indices at or beyond the mask
// width count as masked out, matching the -inf padding semantics of the eager path.

namespace
{

constexpr float FS_NEG_INF = -std::numeric_limits<float>::infinity();

#define FS_THREADS 256

inline __device__ float fs_gumbel(float x)
{
    x = fminf(x, 0.99999994f);  // Largest float32 < 1.0
    return -__logf(fmaxf(-__logf(fmaxf(x, 1e-20)), 1e-20));
}

inline __device__ float fs_to_float(half x) { return __half2float(x); }
inline __device__ float fs_to_float(float x) { return x; }

// Apply the optional additive half mask or packed bitmask (bit clear = token masked out) to one
// logit. At most one of row_mask/row_bits is non-null.
inline __device__ float fs_mask(float x, const half* row_mask, const uint32_t* row_bits, int i)
{
    if (row_mask)
        x += fs_to_float(row_mask[i]);
    else if (row_bits && !((row_bits[i >> 5] >> (i & 31)) & 1))
        x = FS_NEG_INF;
    return x;
}

// Argmax reduction preferring the lowest index among equal values, so the block/grid split
// cannot change which of two tied logits wins (and greedy mode matches a sequential scan)

inline __device__ void fs_amax_first(ValIdx& a, float val, int idx)
{
    if (val > a.val || (val == a.val && idx < a.idx))
    {
        a.val = val;
        a.idx = idx;
    }
}

inline __device__ float fs_block_reduce_max(float v)
{
    __shared__ float shared[FS_THREADS / 32];

    int lane_id = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    v = warp_reduce_max_f(v);

    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();

    if (warp_id == 0)
    {
        v = lane_id < FS_THREADS / 32 ? shared[lane_id] : FS_NEG_INF;
        v = warp_reduce_max_f(v);
    }
    return v;
}

inline __device__ ValIdx fs_warp_reduce_argmax_first(ValIdx v)
{
    for (int offset = 32 >> 1; offset > 0; offset >>= 1)
    {
        float other_val = __shfl_down_sync(0xffffffff, v.val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, v.idx, offset);
        fs_amax_first(v, other_val, other_idx);
    }
    return v;
}

inline __device__ ValIdx fs_block_reduce_argmax_first(ValIdx v)
{
    __shared__ ValIdx shared[FS_THREADS / 32];

    int lane_id = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    v = fs_warp_reduce_argmax_first(v);

    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();

    if (warp_id == 0)
    {
        v = lane_id < FS_THREADS / 32 ? shared[lane_id] : ValIdx{ FS_NEG_INF, INT_MAX };
        v = fs_warp_reduce_argmax_first(v);
    }
    return v;
}

// Pass 1 (mode 2 only): per-block partial max of the (masked) logits

template <typename T>
__global__ __launch_bounds__(FS_THREADS)
void fs_partial_max_kernel
(
    const T* __restrict__ logits,               // (bsz, dim)
    const half* __restrict__ mask,              // (1 or bsz, >= size) or nullptr
    const uint32_t* __restrict__ bits,          // (1 or bsz, bits_words) or nullptr
    float* __restrict__ ws_max,                 // (bsz, num_blocks)
    const int dim,
    const int size,
    const int num_blocks,
    const bool mask_per_row,
    const int bits_words
)
{
    int row = blockIdx.y;
    const T* row_logits = logits + (size_t) row * dim;
    const half* row_mask = mask ? mask + (mask_per_row ? (size_t) row * dim : 0) : nullptr;
    const uint32_t* row_bits = bits ? bits + (mask_per_row ? (size_t) row * bits_words : 0) : nullptr;

    float m = FS_NEG_INF;
    for (int i = blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_to_float(row_logits[i]);
        x = fs_mask(x, row_mask, row_bits, i);
        m = fmaxf(m, x);
    }
    m = fs_block_reduce_max(m);
    if (threadIdx.x == 0)
        ws_max[row * num_blocks + blockIdx.x] = m;
}

// Mode 3 (top-K/top-P): histogram select. The logits are bucketed by depth below the max in
// filter-temperature units over FS_HIST_RANGE nats (everything deeper has relative probability
// < e^-FS_HIST_RANGE and is clamped into the last bucket). Mass is accumulated as 2^40
// fixed-point exp((l - M) / T_filter) in u64, so atomic accumulation order cannot change the
// result (deterministic) and the summation error (<= 0.5 per element against a >= 2^40 total)
// is far below fp32 cumsum error.
//
// All the truncations keep top segments of the same ordering, so the composite kept set is
// { i : bin(l_i) <= bound } for one lexicographic (bucket, sub-bucket) bound. The select
// runs in rounds: the coarse histogram
// locates the boundary bucket for the binding criterion, a refinement pass re-histograms just
// that bucket into 1024 sub-buckets (FS_HIST_RANGE / 1024^2 = 1/32768 nat, finer than fp16
// ULP at practical logit magnitudes, so exact for fp16 logits), and the next select round
// resolves the exact threshold. Top-K refines first, because top-P's target is p times the
// mass of the top-K-truncated set; the exact target then locates the top-P crossing either
// inside the already-refined bucket or in an earlier bucket, which gets its own refinement
// round. For top-P the crossing sub-bucket is kept, matching the eager rule that the token
// crossing the cumulative sum is included. Its tokens are ties (exact for fp16 logits, within
// a sub-bucket otherwise), of which the sort-order truncation would keep only the
// k = ceil(remaining mass / per-token mass) that the cumulative sum passes through; the bin is
// kept whole but its tokens get ln(k / n) added to the sampling objective, so the bin as a
// whole weighs as much as k of its tokens and the sample picks uniformly among the ties (a
// crossing among many ties then cannot widen the kept set by more than one token's weight). For top-K the tokens tied at the exact cutoff are all
// kept, except that a cutoff inside the clamped tail drops the tail.

#define FS_HIST_RANGE 32.0f
#define FS_MASS_SCALE 1099511627776.0f  // 2^40
#define FS_NB FUSED_SAMPLER_HIST_BUCKETS

// Refinement status in the per-row control block
#define FS_ST_DONE 0        // ctrl->keep_b/keep_s are final
#define FS_ST_REFINE_K 1    // refinement of the top-K boundary bucket pending
#define FS_ST_REFINE_P 2    // refinement of the top-P crossing bucket pending

struct FSCtrl
{
    float m;                // global (masked) max logit
    unsigned int status;
    unsigned int ref_bucket;// coarse bucket to refine / being consumed
    unsigned int k_rem;     // top-K: kept slots remaining within the refined bucket
    unsigned int keep_b;    // kept-set bound: lexicographically (bucket, sub-bucket) <=
    unsigned int keep_s;    //   (keep_b, keep_s), evaluated with the exact binning expression
    unsigned long long target;  // top-P: fixed-point mass target over the kept set
    unsigned int part_b;    // top-P crossing bin kept in part (part_b = FS_NB if none): its
    unsigned int part_s;    //   tokens' sampling objective gets part_bias = ln(k / n) added
    float part_bias;
};

inline __device__ unsigned long long* fs_hist_mass(uint8_t* hist, int row, int level)
{
    return (unsigned long long*) (hist + (size_t) row * FUSED_SAMPLER_HIST_STRIDE + level * FS_NB * 12);
}
inline __device__ unsigned int* fs_hist_count(uint8_t* hist, int row, int level)
{
    return (unsigned int*) (fs_hist_mass(hist, row, level) + FS_NB);
}
inline __device__ FSCtrl* fs_hist_ctrl(uint8_t* hist, int row)
{
    return (FSCtrl*) (hist + (size_t) row * FUSED_SAMPLER_HIST_STRIDE + 2 * FS_NB * 12);
}
// Element bin under the shared binning expression; every kernel (histogram, refinement,
// argmax) uses this same fp32 arithmetic, so the partition is bit-identical everywhere and no
// threshold is ever reconstructed from bucket-edge arithmetic
inline __device__ void fs_bin(float x, float m, float bucket_scale, int& b, int& s)
{
    float db = (m - x) * bucket_scale;
    b = min((int) db, FS_NB - 1);
    s = min(max((int) ((db - (float) b) * (float) FS_NB), 0), FS_NB - 1);
}

// Coarse pass: bin all (masked, min-P-filtered) elements by depth below the max

template <typename T>
__global__ __launch_bounds__(FS_THREADS)
void fs_histogram_kernel
(
    const T* __restrict__ logits,               // (bsz, dim)
    const half* __restrict__ mask,              // (1 or bsz, >= size) or nullptr
    const uint32_t* __restrict__ bits,          // (1 or bsz, bits_words) or nullptr
    const float* __restrict__ ws_max,           // (bsz, num_blocks) partial maxes
    uint8_t* __restrict__ hist,                 // FUSED_SAMPLER_HIST_STRIDE per row, zeroed
    const int dim,
    const int size,
    const int num_blocks,
    const bool mask_per_row,
    const int bits_words,
    const int filters,
    const float minp_log,
    const float inv_temp_filter
)
{
    int row = blockIdx.y;
    const T* row_logits = logits + (size_t) row * dim;
    const half* row_mask = mask ? mask + (mask_per_row ? (size_t) row * dim : 0) : nullptr;
    const uint32_t* row_bits = bits ? bits + (mask_per_row ? (size_t) row * bits_words : 0) : nullptr;

    float m = FS_NEG_INF;
    for (int j = threadIdx.x; j < num_blocks; j += FS_THREADS)
        m = fmaxf(m, ws_max[row * num_blocks + j]);
    m = fs_block_reduce_max(m);
    __shared__ float sh_m;
    if (threadIdx.x == 0)
    {
        sh_m = m;
        if (blockIdx.x == 0)
            fs_hist_ctrl(hist, row)->m = m;
    }

    __shared__ unsigned int sh_cnt[FS_NB];
    __shared__ unsigned long long sh_mass[FS_NB];
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        sh_cnt[b] = 0;
        sh_mass[b] = 0;
    }
    __syncthreads();

    m = sh_m;
    float minp_threshold = (filters & FUSED_SAMPLER_F_MINP) ? m + minp_log : FS_NEG_INF;
    float bucket_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;

    for (int i = blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_to_float(row_logits[i]);
        x = fs_mask(x, row_mask, row_bits, i);
        if (x < minp_threshold || x == FS_NEG_INF) continue;
        int b, s;
        fs_bin(x, m, bucket_scale, b, s);
        float w = __expf((x - m) * inv_temp_filter);
        atomicAdd(&sh_cnt[b], 1u);
        atomicAdd(&sh_mass[b], (unsigned long long) (w * FS_MASS_SCALE + 0.5f));
    }
    __syncthreads();

    unsigned long long* g_mass = fs_hist_mass(hist, row, 0);
    unsigned int* g_cnt = fs_hist_count(hist, row, 0);
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        if (sh_cnt[b]) atomicAdd(&g_cnt[b], sh_cnt[b]);
        if (sh_mass[b]) atomicAdd(&g_mass[b], sh_mass[b]);
    }
}

// Refinement pass: re-bin the elements of ctrl->ref_bucket into 1024 sub-buckets. Elements are
// assigned to coarse buckets with the exact same expression as the coarse pass, so the
// partition is identical.

template <typename T>
__global__ __launch_bounds__(FS_THREADS)
void fs_histogram_refine_kernel
(
    const T* __restrict__ logits,
    const half* __restrict__ mask,
    const uint32_t* __restrict__ bits,
    uint8_t* __restrict__ hist,
    const int dim,
    const int size,
    const int num_blocks,
    const bool mask_per_row,
    const int bits_words,
    const int filters,
    const float minp_log,
    const float inv_temp_filter
)
{
    int row = blockIdx.y;
    FSCtrl* ctrl = fs_hist_ctrl(hist, row);
    if (ctrl->status == FS_ST_DONE) return;
    int ref_bucket = ctrl->ref_bucket;
    float m = ctrl->m;

    const T* row_logits = logits + (size_t) row * dim;
    const half* row_mask = mask ? mask + (mask_per_row ? (size_t) row * dim : 0) : nullptr;
    const uint32_t* row_bits = bits ? bits + (mask_per_row ? (size_t) row * bits_words : 0) : nullptr;

    __shared__ unsigned int sh_cnt[FS_NB];
    __shared__ unsigned long long sh_mass[FS_NB];
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        sh_cnt[b] = 0;
        sh_mass[b] = 0;
    }
    __syncthreads();

    float minp_threshold = (filters & FUSED_SAMPLER_F_MINP) ? m + minp_log : FS_NEG_INF;
    float bucket_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;

    for (int i = blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_to_float(row_logits[i]);
        x = fs_mask(x, row_mask, row_bits, i);
        if (x < minp_threshold || x == FS_NEG_INF) continue;
        int b, s;
        fs_bin(x, m, bucket_scale, b, s);
        if (b != ref_bucket) continue;
        float w = __expf((x - m) * inv_temp_filter);
        atomicAdd(&sh_cnt[s], 1u);
        atomicAdd(&sh_mass[s], (unsigned long long) (w * FS_MASS_SCALE + 0.5f));
    }
    __syncthreads();

    unsigned long long* g_mass = fs_hist_mass(hist, row, 1);
    unsigned int* g_cnt = fs_hist_count(hist, row, 1);
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        if (sh_cnt[b]) atomicAdd(&g_cnt[b], sh_cnt[b]);
        if (sh_mass[b]) atomicAdd(&g_mass[b], sh_mass[b]);
    }
}

// Select rounds. One block per row; phase 0 consumes the coarse histogram, phase 1 consumes a
// refinement (and may schedule the top-P refinement round). Inclusive scans use a sequential
// per-thread slice plus a Hillis-Steele scan of the per-thread totals.

inline __device__ void fs_scan_1024
(
    const unsigned int* __restrict__ g_cnt,
    const unsigned long long* __restrict__ g_mass,
    unsigned int* sh_c,                         // FS_THREADS
    unsigned long long* sh_ms,                  // FS_THREADS
    unsigned int* cum_c,                        // FS_NB
    unsigned long long* cum_m                   // FS_NB
)
{
    constexpr int PER_THREAD = FS_NB / FS_THREADS;
    int t = threadIdx.x;

    unsigned int lc[PER_THREAD];
    unsigned long long lm[PER_THREAD];
    unsigned int csum = 0;
    unsigned long long msum = 0;
    #pragma unroll
    for (int j = 0; j < PER_THREAD; ++j)
    {
        csum += g_cnt[t * PER_THREAD + j];
        msum += g_mass[t * PER_THREAD + j];
        lc[j] = csum;
        lm[j] = msum;
    }
    sh_c[t] = csum;
    sh_ms[t] = msum;
    __syncthreads();
    for (int offset = 1; offset < FS_THREADS; offset <<= 1)
    {
        unsigned int c = t >= offset ? sh_c[t - offset] : 0;
        unsigned long long ms = t >= offset ? sh_ms[t - offset] : 0;
        __syncthreads();
        sh_c[t] += c;
        sh_ms[t] += ms;
        __syncthreads();
    }
    unsigned int c_prefix = t > 0 ? sh_c[t - 1] : 0;
    unsigned long long m_prefix = t > 0 ? sh_ms[t - 1] : 0;
    #pragma unroll
    for (int j = 0; j < PER_THREAD; ++j)
    {
        cum_c[t * PER_THREAD + j] = lc[j] + c_prefix;
        cum_m[t * PER_THREAD + j] = lm[j] + m_prefix;
    }
    __syncthreads();
}

// First cumulative-mass position strictly exceeding target (FS_NB if none): the crossing
// bucket
inline __device__ int fs_find_crossing
(
    const unsigned long long* cum_m,
    unsigned long long target,
    int limit,
    int* sh_res
)
{
    constexpr int PER_THREAD = FS_NB / FS_THREADS;
    int t = threadIdx.x;
    if (t == 0) *sh_res = limit;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < PER_THREAD; ++j)
    {
        int b = t * PER_THREAD + j;
        if (b >= limit) continue;
        unsigned long long prev = b > 0 ? cum_m[b - 1] : 0;
        if (prev <= target && cum_m[b] > target)
            atomicMin(sh_res, b);
    }
    __syncthreads();
    return *sh_res;
}

__global__ __launch_bounds__(FS_THREADS)
void fs_select_kernel
(
    uint8_t* __restrict__ hist,
    const int phase,                            // 0: coarse, 1: consume refinement
    const int filters,
    const int top_k,
    const float top_p,
    const float minp_log,
    const float inv_temp_filter
)
{
    constexpr int PER_THREAD = FS_NB / FS_THREADS;
    int row = blockIdx.x;
    int t = threadIdx.x;
    FSCtrl* ctrl = fs_hist_ctrl(hist, row);
    if (phase == 1 && ctrl->status == FS_ST_DONE) return;

    __shared__ unsigned int sh_c[FS_THREADS];
    __shared__ unsigned long long sh_ms[FS_THREADS];
    __shared__ unsigned int cum_c[FS_NB];
    __shared__ unsigned long long cum_m[FS_NB];
    __shared__ int sh_res;

    // Tighten the kept-set bound (thread 0 only)
    auto bound_min = [&](unsigned int b, unsigned int s)
    {
        if (b < ctrl->keep_b || (b == ctrl->keep_b && s < ctrl->keep_s))
        {
            ctrl->keep_b = b;
            ctrl->keep_s = s;
        }
    };
    // Bound from a dropped crossing bin (b, s): keep everything lexicographically before it
    auto bound_drop_crossing = [&](int b, int s)
    {
        if (s > 0)      bound_min(b, s - 1);
        else if (b > 0) bound_min(b - 1, FS_NB - 1);
        else            bound_min(0, 0);  // the top token is always kept (with its exact ties)
    };
    // Bound from an included top-P crossing bin (b, s) holding n tied tokens of total mass
    // `mass`, with `rem` of the target still to cover at its start: keep the bin, weighted down
    // to the k = ceil(rem / (mass / n)) tokens the sort-order cumulative sum passes through. A
    // target met exactly at the bin's start (rem = 0) needs none of it
    auto bound_include_crossing = [&](int b, int s, unsigned int n, unsigned long long mass,
                                      unsigned long long rem)
    {
        if (rem == 0)
        {
            bound_drop_crossing(b, s);
            return;
        }
        bound_min(b, s);
        double k = ceil((double) rem * (double) n / (double) mass);
        k = fmin(fmax(k, 1.0), (double) n);
        if (k < (double) n)
        {
            ctrl->part_b = b;
            ctrl->part_s = s;
            ctrl->part_bias = (float) log(k / (double) n);
        }
    };

    if (phase == 0)
    {
        if (t == 0)
        {
            ctrl->keep_b = FS_NB - 1;
            ctrl->keep_s = FS_NB - 1;
            ctrl->part_b = FS_NB;
            ctrl->part_s = 0;
            ctrl->part_bias = 0.0f;
        }
        fs_scan_1024(fs_hist_count(hist, row, 0), fs_hist_mass(hist, row, 0), sh_c, sh_ms, cum_c, cum_m);
        unsigned long long total = cum_m[FS_NB - 1];

        // Top-K boundary bucket. A crossing in the last bucket is refined like any other: the
        // refinement separates the bucket's in-range elements, and the clamped tail lands in its
        // last sub-bucket, which the refined select drops
        int b_k = FS_NB;
        if (filters & FUSED_SAMPLER_F_TOPK)
        {
            if (t == 0) sh_res = FS_NB;
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < PER_THREAD; ++j)
            {
                int b = t * PER_THREAD + j;
                unsigned int prev = b > 0 ? cum_c[b - 1] : 0;
                if (prev < (unsigned int) top_k && cum_c[b] >= (unsigned int) top_k)
                    atomicMin(&sh_res, b);
            }
            __syncthreads();
            b_k = sh_res;
        }
        if (b_k < FS_NB)
        {
            // Refine the top-K bucket first; top-P needs the exact truncated mass
            if (t == 0)
            {
                ctrl->ref_bucket = b_k;
                ctrl->k_rem = (unsigned int) top_k - (b_k > 0 ? cum_c[b_k - 1] : 0);
                ctrl->status = FS_ST_REFINE_K;
            }
            return;
        }

        // Top-K absent or non-binding: the top-P target over the full mass is already exact
        if (filters & FUSED_SAMPLER_F_TOPP)
        {
            unsigned long long target = (unsigned long long) ((double) top_p * (double) total);
            int b_p = fs_find_crossing(cum_m, target, FS_NB, &sh_res);
            if (b_p >= FS_NB - 1)
            {
                // Crossing in the clamped tail bucket (or none): drop at most that bucket, whose
                // tokens are not ties and weigh next to nothing
                if (t == 0)
                {
                    if (b_p == FS_NB - 1) bound_drop_crossing(FS_NB - 1, 0);
                    ctrl->status = FS_ST_DONE;
                }
                return;
            }
            if (t == 0)
            {
                ctrl->ref_bucket = b_p;
                ctrl->target = target - (b_p > 0 ? cum_m[b_p - 1] : 0);
                ctrl->status = FS_ST_REFINE_P;
            }
            return;
        }

        if (t == 0) ctrl->status = FS_ST_DONE;
        return;
    }

    // Phase 1: consume a refinement round
    int status = ctrl->status;
    int rb = ctrl->ref_bucket;

    if (status == FS_ST_REFINE_K)
    {
        fs_scan_1024(fs_hist_count(hist, row, 1), fs_hist_mass(hist, row, 1), sh_c, sh_ms, cum_c, cum_m);

        // Exact top-K cutoff: first sub-bucket where the count within the bucket reaches
        // k_rem; ties at the cutoff value share its sub-bucket and are all kept
        unsigned int k_rem = ctrl->k_rem;
        if (t == 0) sh_res = FS_NB - 1;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < PER_THREAD; ++j)
        {
            int b = t * PER_THREAD + j;
            unsigned int prev = b > 0 ? cum_c[b - 1] : 0;
            if (prev < k_rem && cum_c[b] >= k_rem)
                atomicMin(&sh_res, b);
        }
        __syncthreads();
        int s_k = sh_res;

        // A cutoff inside the clamped tail (the last sub-bucket of the last bucket: everything
        // FS_HIST_RANGE nats or more below the max) drops the tail rather than keeping all of it.
        // Those tokens have relative weight below e^-FS_HIST_RANGE at the filter temperature, and
        // ordering them would take another pass, so the kept set then holds fewer than k tokens
        bool drop_tail = rb == FS_NB - 1 && s_k == FS_NB - 1;
        unsigned long long kept_mass_rb = drop_tail ? (s_k > 0 ? cum_m[s_k - 1] : 0) : cum_m[s_k];
        if (t == 0)
        {
            if (drop_tail) bound_drop_crossing(rb, s_k);
            else bound_min(rb, s_k);
        }

        if (!(filters & FUSED_SAMPLER_F_TOPP))
        {
            if (t == 0) ctrl->status = FS_ST_DONE;
            return;
        }

        // Exact top-P target over the top-K-truncated set
        fs_scan_1024(fs_hist_count(hist, row, 0), fs_hist_mass(hist, row, 0), sh_c, sh_ms, cum_c, cum_m);
        unsigned long long below = rb > 0 ? cum_m[rb - 1] : 0;
        unsigned long long z1 = below + kept_mass_rb;
        unsigned long long target = (unsigned long long) ((double) top_p * (double) z1);

        int b_p = fs_find_crossing(cum_m, target, rb + 1, &sh_res);
        if (b_p >= rb)
        {
            // Crossing lands in the already-refined bucket (target < z1 <= cum_m[rb]), so
            // resolve it against the level-1 histogram. Serial search by thread 0: 1024
            // sub-buckets, only runs in this corner case
            if (t == 0)
            {
                unsigned long long sub_target = target - below;
                const unsigned long long* g_mass1 = fs_hist_mass(hist, row, 1);
                const unsigned int* g_cnt1 = fs_hist_count(hist, row, 1);
                unsigned long long prev = 0, acc = 0;
                int s_p = FS_NB;
                for (int s = 0; s < FS_NB; ++s)
                {
                    acc += g_mass1[s];
                    if (prev <= sub_target && acc > sub_target) { s_p = s; break; }
                    prev = acc;
                }
                if (s_p < FS_NB)
                    bound_include_crossing(rb, s_p, g_cnt1[s_p], g_mass1[s_p], sub_target - prev);
                ctrl->status = FS_ST_DONE;
            }
            return;
        }

        // Crossing in an earlier bucket: schedule the top-P refinement round
        if (t == 0)
        {
            ctrl->ref_bucket = b_p;
            ctrl->target = target - (b_p > 0 ? cum_m[b_p - 1] : 0);
            ctrl->status = FS_ST_REFINE_P;
        }
        // Zero the sub-histogram for the next refinement pass
        __syncthreads();
        unsigned long long* g_mass1 = fs_hist_mass(hist, row, 1);
        unsigned int* g_cnt1 = fs_hist_count(hist, row, 1);
        for (int b = t; b < FS_NB; b += FS_THREADS)
        {
            g_mass1[b] = 0;
            g_cnt1[b] = 0;
        }
        return;
    }

    if (status == FS_ST_REFINE_P)
    {
        fs_scan_1024(fs_hist_count(hist, row, 1), fs_hist_mass(hist, row, 1), sh_c, sh_ms, cum_c, cum_m);
        unsigned long long sub_target = ctrl->target;
        int s_p = fs_find_crossing(cum_m, sub_target, FS_NB, &sh_res);
        if (t == 0)
        {
            if (s_p < FS_NB)
            {
                unsigned long long prev_m = s_p > 0 ? cum_m[s_p - 1] : 0;
                unsigned int prev_c = s_p > 0 ? cum_c[s_p - 1] : 0;
                bound_include_crossing(rb, s_p, cum_c[s_p] - prev_c, cum_m[s_p] - prev_m, sub_target - prev_m);
            }
            ctrl->status = FS_ST_DONE;
        }
        return;
    }
}

// Pass 2: per-block partial argmax of the sampling objective. Mode 2 first recovers the global
// max from the pass 1 partials (each block redundantly reduces num_blocks values, which is far
// cheaper than a separate kernel launch); mode 3 reads the threshold selected from the
// histogram instead

template <typename T, int MODE>
__global__ __launch_bounds__(FS_THREADS)
void fs_partial_argmax_kernel
(
    const T* __restrict__ logits,               // (bsz, dim)
    const half* __restrict__ mask,              // (1 or bsz, >= size) or nullptr
    const uint32_t* __restrict__ bits,          // (1 or bsz, bits_words) or nullptr
    const float* __restrict__ ws_max,           // (bsz, num_blocks), mode 2 only
    ValIdx* __restrict__ ws_vi,                 // (bsz, num_blocks)
    const uint8_t* __restrict__ hist,           // mode 3 only (selected kept-set bound)
    const int dim,
    const int size,
    const int num_blocks,
    const bool mask_per_row,
    const int bits_words,
    const float inv_temp,
    const float minp_log,
    const int filters,
    const float inv_temp_filter,
    const uint32_t random
)
{
    int row = blockIdx.y;
    const T* row_logits = logits + (size_t) row * dim;
    const half* row_mask = mask ? mask + (mask_per_row ? (size_t) row * dim : 0) : nullptr;
    const uint32_t* row_bits = bits ? bits + (mask_per_row ? (size_t) row * bits_words : 0) : nullptr;

    float threshold = FS_NEG_INF;
    if constexpr (MODE == 2)
    {
        float m = FS_NEG_INF;
        for (int j = threadIdx.x; j < num_blocks; j += FS_THREADS)
            m = fmaxf(m, ws_max[row * num_blocks + j]);
        m = fs_block_reduce_max(m);
        __shared__ float sh_m;
        if (threadIdx.x == 0) sh_m = m;
        __syncthreads();
        threshold = sh_m + minp_log;
    }

    // Mode 3 keeps elements by their (bucket, sub-bucket) bin, evaluated with the exact
    // expression the histogram passes used, so the kept set matches the select bit-exactly
    float fs3_m = 0.0f, fs3_scale = 0.0f, fs3_pbias = 0.0f;
    unsigned int fs3_kb = 0, fs3_ks = 0, fs3_pb = FS_NB, fs3_ps = 0;
    if constexpr (MODE == 3)
    {
        const FSCtrl* ctrl = fs_hist_ctrl((uint8_t*) hist, row);
        fs3_m = ctrl->m;
        fs3_kb = ctrl->keep_b;
        fs3_ks = ctrl->keep_s;
        fs3_pb = ctrl->part_b;
        fs3_ps = ctrl->part_s;
        fs3_pbias = ctrl->part_bias;
        fs3_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;
        if (filters & FUSED_SAMPLER_F_MINP)
            threshold = fs3_m + minp_log;
    }

    ValIdx best = { FS_NEG_INF, INT_MAX };
    for (int i = blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_to_float(row_logits[i]);
        x = fs_mask(x, row_mask, row_bits, i);

        float v;
        if constexpr (MODE == 0)
        {
            v = x;
        }
        else
        {
            if (MODE >= 2 && x < threshold) continue;
            float bias = 0.0f;
            if (MODE == 3)
            {
                int b = 0, s = 0;
                if (x != fs3_m)
                {
                    if (x == FS_NEG_INF) continue;
                    fs_bin(x, fs3_m, fs3_scale, b, s);
                    if ((unsigned int) b > fs3_kb ||
                        ((unsigned int) b == fs3_kb && (unsigned int) s > fs3_ks)) continue;
                }
                if ((unsigned int) b == fs3_pb && (unsigned int) s == fs3_ps) bias = fs3_pbias;
            }
            // Same noise stream as the gumbel_noise_* kernels: Philox keyed on (random, flat
            // index over the batch), independent per element, so skipped elements don't shift
            // anyone else's noise
            curandStatePhilox4_32_10_t rng;
            curand_init(random, (uint64_t) row * dim + i, 0, &rng);
            v = x * inv_temp + fs_gumbel(curand_uniform(&rng)) + bias;
        }
        fs_amax_first(best, v, i);
    }

    best = fs_block_reduce_argmax_first(best);
    if (threadIdx.x == 0)
        ws_vi[row * num_blocks + blockIdx.x] = best;
}

// Pass 3: reduce the per-block winners to one token index per row

__global__ __launch_bounds__(FUSED_SAMPLER_MAX_BLOCKS)
void fs_finalize_kernel
(
    const ValIdx* __restrict__ ws_vi,           // (bsz, num_blocks)
    uint64_t* __restrict__ out,                 // (bsz, 1)
    const int num_blocks
)
{
    int row = blockIdx.x;

    ValIdx v = threadIdx.x < num_blocks ?
        ws_vi[row * num_blocks + threadIdx.x] :
        ValIdx{ FS_NEG_INF, INT_MAX };

    __shared__ ValIdx shared[FUSED_SAMPLER_MAX_BLOCKS / 32];
    int lane_id = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;
    v = fs_warp_reduce_argmax_first(v);
    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();
    if (warp_id == 0)
    {
        v = lane_id < FUSED_SAMPLER_MAX_BLOCKS / 32 ? shared[lane_id] : ValIdx{ FS_NEG_INF, INT_MAX };
        v = fs_warp_reduce_argmax_first(v);
        if (lane_id == 0)
            out[row] = v.idx == INT_MAX ? 0 : (uint64_t) v.idx;
    }
}

}  // namespace

void fused_sampler
(
    const at::Tensor& logits,                   // (bsz, dim), half or float
    const c10::optional<at::Tensor>& logit_mask,// (1 or bsz, >= size), half, optional
    const c10::optional<at::Tensor>& logit_bitmask,  // (1 or bsz, words), int32 packed bitmask
                                                // (bit clear = masked out), words * 32 >= size,
                                                // optional, mutually exclusive with logit_mask
    at::Tensor& out,                            // (bsz, 1), long
    at::Tensor& workspace,                      // >= bsz * FUSED_SAMPLER_MAX_BLOCKS * 3, float
    int size,                                   // effective vocab bound, <= dim
    float inv_temp,                             // 1 / sampling temperature (modes 1/2/3)
    float minp_log,                             // additive log-space min-P threshold (modes 2/3)
    uint32_t random,
    int mode,                                   // 0: greedy, 1: gumbel, 2: gumbel + min-P,
                                                // 3: gumbel + top-K/top-P (+ min-P)
    int filters,                                // mode 3: FUSED_SAMPLER_F_* bits
    int top_k,                                  // mode 3
    float top_p,                                // mode 3
    float inv_temp_filter,                      // mode 3: 1 / T for filters computed on the
                                                // tempered distribution, 1 otherwise
    const c10::optional<at::Tensor>& histogram  // mode 3: >= bsz * FUSED_SAMPLER_HIST_STRIDE, u8
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(logits, 2);
    TORCH_CHECK(logits.is_contiguous(), "fused_sampler: logits must be contiguous");
    TORCH_CHECK_DTYPE(out, kLong);
    TORCH_CHECK_DTYPE(workspace, kFloat);
    TORCH_CHECK(mode >= 0 && mode <= 3, "fused_sampler: invalid mode");

    int bsz = logits.size(0);
    int dim = logits.size(1);
    TORCH_CHECK(size > 0, "fused_sampler: sampling over an empty vocabulary (size bound 0)");
    TORCH_CHECK(size <= dim, "fused_sampler: invalid size bound");
    TORCH_CHECK(out.numel() == bsz, "fused_sampler: out must have bsz elements");

    const half* mask_ptr = nullptr;
    bool mask_per_row = false;
    if (logit_mask.has_value())
    {
        const at::Tensor& mask = logit_mask.value();
        TORCH_CHECK_DTYPE(mask, kHalf);
        TORCH_CHECK_DIM(mask, 2);
        TORCH_CHECK(mask.is_contiguous(), "fused_sampler: mask must be contiguous");
        TORCH_CHECK(mask.size(1) >= size, "fused_sampler: mask narrower than size bound");
        TORCH_CHECK(mask.size(0) == 1 || mask.size(0) == bsz, "fused_sampler: bad mask batch dim");
        // Row stride for the per-row case is the logits width; require identical widths there
        TORCH_CHECK(mask.size(0) == 1 || mask.size(1) == dim, "fused_sampler: per-row mask must match logits width");
        mask_ptr = (const half*) mask.data_ptr();
        mask_per_row = mask.size(0) == bsz;
    }

    const uint32_t* bits_ptr = nullptr;
    int bits_words = 0;
    if (logit_bitmask.has_value())
    {
        TORCH_CHECK(!mask_ptr, "fused_sampler: logit_mask and logit_bitmask are mutually exclusive");
        const at::Tensor& bits = logit_bitmask.value();
        TORCH_CHECK_DTYPE(bits, kInt);
        TORCH_CHECK_DIM(bits, 2);
        TORCH_CHECK(bits.is_contiguous(), "fused_sampler: bitmask must be contiguous");
        TORCH_CHECK(bits.size(1) * 32 >= size, "fused_sampler: bitmask narrower than size bound");
        TORCH_CHECK(bits.size(0) == 1 || bits.size(0) == bsz, "fused_sampler: bad bitmask batch dim");
        bits_ptr = (const uint32_t*) bits.data_ptr();
        bits_words = (int) bits.size(1);
        mask_per_row = bits.size(0) == bsz;
    }

    int num_blocks = MIN(CEIL_DIVIDE(size, FS_THREADS * 4), FUSED_SAMPLER_MAX_BLOCKS);
    TORCH_CHECK(workspace.numel() >= bsz * FUSED_SAMPLER_MAX_BLOCKS * 3, "fused_sampler: workspace too small");
    // ws_vi is offset by the max-blocks stride (always even) so the 8-byte ValIdx slots stay aligned
    float* ws_max = (float*) workspace.data_ptr();
    ValIdx* ws_vi = (ValIdx*) (ws_max + bsz * FUSED_SAMPLER_MAX_BLOCKS);

    bool is_half = logits.dtype() == at::kHalf;
    bool is_float = logits.dtype() == at::kFloat;
    TORCH_CHECK(is_half || is_float, "fused_sampler: logits must be half or float");

    uint8_t* hist_ptr = nullptr;
    if (mode == 3)
    {
        TORCH_CHECK(histogram.has_value(), "fused_sampler: mode 3 requires a histogram buffer");
        const at::Tensor& hist = histogram.value();
        TORCH_CHECK_DTYPE(hist, kByte);
        TORCH_CHECK(hist.numel() >= bsz * FUSED_SAMPLER_HIST_STRIDE, "fused_sampler: histogram too small");
        hist_ptr = (uint8_t*) hist.data_ptr();
        TORCH_CHECK(((uintptr_t) hist_ptr) % 8 == 0, "fused_sampler: histogram must be 8-byte aligned");
    }

    if (!bsz) return;
    if (hist_ptr) cuda_check(cudaMemsetAsync(hist_ptr, 0, (size_t) bsz * FUSED_SAMPLER_HIST_STRIDE, stream));

    dim3 grid(num_blocks, bsz);

    #define FS_ARGS(T) \
        (const T*) logits.data_ptr(), mask_ptr, bits_ptr, ws_max, ws_vi, hist_ptr, dim, size, num_blocks, \
        mask_per_row, bits_words, inv_temp, minp_log, filters, inv_temp_filter, random

    if (mode >= 2)
    {
        if (is_half)
            fs_partial_max_kernel<half><<<grid, FS_THREADS, 0, stream>>>
                ((const half*) logits.data_ptr(), mask_ptr, bits_ptr, ws_max, dim, size, num_blocks, mask_per_row, bits_words);
        else
            fs_partial_max_kernel<float><<<grid, FS_THREADS, 0, stream>>>
                ((const float*) logits.data_ptr(), mask_ptr, bits_ptr, ws_max, dim, size, num_blocks, mask_per_row, bits_words);
    }

    if (mode == 3)
    {
        #define FS_HIST(T) \
            fs_histogram_kernel<T><<<grid, FS_THREADS, 0, stream>>> \
                ((const T*) logits.data_ptr(), mask_ptr, bits_ptr, ws_max, hist_ptr, dim, size, \
                 num_blocks, mask_per_row, bits_words, filters, minp_log, inv_temp_filter);
        #define FS_REFINE(T) \
            fs_histogram_refine_kernel<T><<<grid, FS_THREADS, 0, stream>>> \
                ((const T*) logits.data_ptr(), mask_ptr, bits_ptr, hist_ptr, dim, size, \
                 num_blocks, mask_per_row, bits_words, filters, minp_log, inv_temp_filter);
        #define FS_SELECT(PHASE) \
            fs_select_kernel<<<bsz, FS_THREADS, 0, stream>>> \
                (hist_ptr, PHASE, filters, top_k, top_p, minp_log, inv_temp_filter);

        if (is_half) FS_HIST(half) else FS_HIST(float)
        FS_SELECT(0)

        // One refinement round resolves a single binding criterion exactly; with both top-K
        // and top-P active, top-P may need a second round after the exact top-K mass is
        // known. Rounds no-op (status check) once the threshold is final.
        int rounds = ((filters & FUSED_SAMPLER_F_TOPK) && (filters & FUSED_SAMPLER_F_TOPP)) ? 2 : 1;
        for (int r = 0; r < rounds; ++r)
        {
            if (is_half) FS_REFINE(half) else FS_REFINE(float)
            FS_SELECT(1)
        }
        #undef FS_HIST
        #undef FS_REFINE
        #undef FS_SELECT
    }

    #define FS_LAUNCH(T, MODE) \
        fs_partial_argmax_kernel<T, MODE><<<grid, FS_THREADS, 0, stream>>>(FS_ARGS(T));
    if (is_half)
    {
        if      (mode == 0) FS_LAUNCH(half, 0)
        else if (mode == 1) FS_LAUNCH(half, 1)
        else if (mode == 2) FS_LAUNCH(half, 2)
        else                FS_LAUNCH(half, 3)
    }
    else
    {
        if      (mode == 0) FS_LAUNCH(float, 0)
        else if (mode == 1) FS_LAUNCH(float, 1)
        else if (mode == 2) FS_LAUNCH(float, 2)
        else                FS_LAUNCH(float, 3)
    }
    #undef FS_LAUNCH
    #undef FS_ARGS

    fs_finalize_kernel<<<bsz, FUSED_SAMPLER_MAX_BLOCKS, 0, stream>>>
    (
        ws_vi,
        (uint64_t*) out.data_ptr(),
        num_blocks
    );

    cuda_check(cudaPeekAtLastError());
}

// ----------------------------------------------------------------------------------------------
// Exact top-K speculative rejection verification (Leviathan / Chen) for SS_Fused modes 1/2/3.
//
// For a single job's verify block of W rows (n_draft = W - 1 batched, or n_draft = 1 with W = 1
// for serial 1-row verification), each draft position r carries its sparse top-K distribution
// (draft_cands[r], draft_probs[r]) with K <= FUSED_SAMPLER_MAX_REJ_K. All W rows compute their
// kept-set bounds (reusing fs_partial_max / fs_histogram / fs_select) and normalizer Z_r in
// parallel; a single-block decision pass tests u_r * q_r(x) < p_r(x) serially to find the first
// rejection rej_row and computes the <= K log-space residual adjustments
//   delta_c = ln(1 - q_c / p_c)  if p_c > q_c  else -inf
// for rej_row. Finally, one single-row Gumbel-Max pass with a 4096-bit shared-memory bloom filter
// over those <= K ids samples the exact residual norm(max(0, p - q)) (or bonus row if all draft
// tokens were accepted) without mutating logits or allocating any V-sized buffer.
// ----------------------------------------------------------------------------------------------

namespace
{

struct FSRejCtrl
{
    int rej_row;
    int k_res;
    int skip_sample;
    float m;
    int res_ids[FUSED_SAMPLER_MAX_REJ_K];
    float res_deltas[FUSED_SAMPLER_MAX_REJ_K];
};

static_assert(sizeof(FSRejCtrl) <= FUSED_SAMPLER_REJ_CTRL_BYTES, "FSRejCtrl exceeds stride");

template <int MODE>
inline __device__ bool fs_eval_kept
(
    float x,
    float threshold,
    float fs3_m,
    float fs3_scale,
    float fs3_pbias,
    unsigned int fs3_kb,
    unsigned int fs3_ks,
    unsigned int fs3_pb,
    unsigned int fs3_ps,
    float& bias_out
)
{
    if (x == FS_NEG_INF) return false;
    if constexpr (MODE >= 2)
        if (x < threshold) return false;
    bias_out = 0.0f;
    if constexpr (MODE == 3)
    {
        int b = 0, s = 0;
        if (x != fs3_m)
        {
            fs_bin(x, fs3_m, fs3_scale, b, s);
            if ((unsigned int) b > fs3_kb ||
                ((unsigned int) b == fs3_kb && (unsigned int) s > fs3_ks)) return false;
        }
        if ((unsigned int) b == fs3_pb && (unsigned int) s == fs3_ps)
            bias_out = fs3_pbias;
    }
    return true;
}

template <typename T, int MODE>
__global__ __launch_bounds__(FS_THREADS)
void fs_partial_norm_kernel
(
    const T* __restrict__ logits,
    const half* __restrict__ mask,
    const uint32_t* __restrict__ bits,
    const float* __restrict__ ws_max,           // (W, num_blocks)
    float* __restrict__ ws_sum,                 // (W, num_blocks)
    const uint8_t* __restrict__ hist,
    const int dim,
    const int size,
    const int num_blocks,
    const bool mask_per_row,
    const int bits_words,
    const float inv_temp,
    const float minp_log,
    const int filters,
    const float inv_temp_filter
)
{
    int row = blockIdx.y;
    const T* row_logits = logits + (size_t) row * dim;
    const half* row_mask = mask ? mask + (mask_per_row ? (size_t) row * dim : 0) : nullptr;
    const uint32_t* row_bits = bits ? bits + (mask_per_row ? (size_t) row * bits_words : 0) : nullptr;

    float m = FS_NEG_INF;
    float threshold = FS_NEG_INF;
    float fs3_m = 0.0f, fs3_scale = 0.0f, fs3_pbias = 0.0f;
    unsigned int fs3_kb = 0, fs3_ks = 0, fs3_pb = FS_NB, fs3_ps = 0;

    if constexpr (MODE == 3)
    {
        const FSCtrl* ctrl = fs_hist_ctrl((uint8_t*) hist, row);
        m = fs3_m = ctrl->m;
        fs3_kb = ctrl->keep_b;
        fs3_ks = ctrl->keep_s;
        fs3_pb = ctrl->part_b;
        fs3_ps = ctrl->part_s;
        fs3_pbias = ctrl->part_bias;
        fs3_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;
        if (filters & FUSED_SAMPLER_F_MINP)
            threshold = fs3_m + minp_log;
    }
    else
    {
        for (int j = threadIdx.x; j < num_blocks; j += FS_THREADS)
            m = fmaxf(m, ws_max[row * num_blocks + j]);
        m = fs_block_reduce_max(m);
        __shared__ float sh_m;
        if (threadIdx.x == 0) sh_m = m;
        __syncthreads();
        m = sh_m;
        if constexpr (MODE == 2)
            threshold = m + minp_log;
    }

    float acc = 0.0f;
    if (m != FS_NEG_INF)
    {
        for (int i = blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
        {
            float x = fs_mask(fs_to_float(row_logits[i]), row_mask, row_bits, i);
            float bias = 0.0f;
            if (fs_eval_kept<MODE>(x, threshold, fs3_m, fs3_scale, fs3_pbias, fs3_kb, fs3_ks, fs3_pb, fs3_ps, bias))
                acc += expf((x - m) * inv_temp + bias);
        }
    }
    acc = block_reduce_sum_f(acc, FS_THREADS);
    if (threadIdx.x == 0)
        ws_sum[row * num_blocks + blockIdx.x] = acc;
}

template <typename T, int MODE>
__global__ __launch_bounds__(FS_THREADS)
void fs_rejection_decide_kernel
(
    const T* __restrict__ logits,
    const half* __restrict__ mask,
    const uint32_t* __restrict__ bits,
    const float* __restrict__ ws_max,           // (W, num_blocks)
    const float* __restrict__ ws_sum,           // (W, num_blocks)
    const uint8_t* __restrict__ hist,
    const int64_t* __restrict__ draft_ids,      // (n_draft,)
    const int64_t* __restrict__ draft_cands,    // (n_draft, K)
    const float* __restrict__ draft_probs,      // (n_draft, K)
    uint64_t* __restrict__ out,                 // (2,)
    FSRejCtrl* __restrict__ ctrl_rej,
    const int W,
    const int n_draft,
    const int K,
    const int dim,
    const int size,
    const int num_blocks,
    const bool mask_per_row,
    const int bits_words,
    const float inv_temp,
    const float minp_log,
    const int filters,
    const float inv_temp_filter,
    const uint32_t random
)
{
    // Single-block decision pass (W <= 64): thread 0 reduces num_blocks <= 128 per row
    if (threadIdx.x != 0) return;

    auto row_params = [&](int r, float& m, float& threshold, double& Z,
                          float& fs3_m, float& fs3_scale, float& fs3_pbias,
                          unsigned int& fs3_kb, unsigned int& fs3_ks,
                          unsigned int& fs3_pb, unsigned int& fs3_ps)
    {
        threshold = FS_NEG_INF;
        fs3_m = 0.0f; fs3_scale = 0.0f; fs3_pbias = 0.0f;
        fs3_kb = 0; fs3_ks = 0; fs3_pb = FS_NB; fs3_ps = 0;
        if constexpr (MODE == 3)
        {
            const FSCtrl* c = fs_hist_ctrl((uint8_t*) hist, r);
            m = fs3_m = c->m;
            fs3_kb = c->keep_b;
            fs3_ks = c->keep_s;
            fs3_pb = c->part_b;
            fs3_ps = c->part_s;
            fs3_pbias = c->part_bias;
            fs3_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;
            if (filters & FUSED_SAMPLER_F_MINP)
                threshold = fs3_m + minp_log;
        }
        else
        {
            m = FS_NEG_INF;
            for (int j = 0; j < num_blocks; ++j)
                m = fmaxf(m, ws_max[r * num_blocks + j]);
            if constexpr (MODE == 2)
                threshold = m + minp_log;
        }
        Z = 0.0;
        for (int j = 0; j < num_blocks; ++j)
            Z += (double) ws_sum[r * num_blocks + j];
    };

    auto eval_prob = [&](int r, int64_t tok, float m, float threshold, double Z,
                         float fs3_m, float fs3_scale, float fs3_pbias,
                         unsigned int fs3_kb, unsigned int fs3_ks,
                         unsigned int fs3_pb, unsigned int fs3_ps) -> double
    {
        if (tok < 0 || tok >= size || m == FS_NEG_INF || Z <= 0.0) return 0.0;
        const T* row_logits = logits + (size_t) r * dim;
        const half* row_mask = mask ? mask + (mask_per_row ? (size_t) r * dim : 0) : nullptr;
        const uint32_t* row_bits = bits ? bits + (mask_per_row ? (size_t) r * bits_words : 0) : nullptr;
        float x = fs_mask(fs_to_float(row_logits[tok]), row_mask, row_bits, (int) tok);
        float bias = 0.0f;
        if (!fs_eval_kept<MODE>(x, threshold, fs3_m, fs3_scale, fs3_pbias, fs3_kb, fs3_ks, fs3_pb, fs3_ps, bias))
            return 0.0;
        return exp((double) ((x - m) * inv_temp + bias)) / Z;
    };

    int rej_row = n_draft;
    float r_m = FS_NEG_INF, r_thresh = FS_NEG_INF;
    double r_Z = 0.0;
    float r_fs3_m = 0.0f, r_fs3_scale = 0.0f, r_fs3_pbias = 0.0f;
    unsigned int r_kb = 0, r_ks = 0, r_pb = FS_NB, r_ps = 0;

    for (int r = 0; r < n_draft; ++r)
    {
        row_params(r, r_m, r_thresh, r_Z, r_fs3_m, r_fs3_scale, r_fs3_pbias, r_kb, r_ks, r_pb, r_ps);
        int64_t tok = draft_ids[r];
        double p_x = eval_prob(r, tok, r_m, r_thresh, r_Z, r_fs3_m, r_fs3_scale, r_fs3_pbias, r_kb, r_ks, r_pb, r_ps);

        double q_x = 0.0;
        const int64_t* c_row = draft_cands + (size_t) r * K;
        const float* q_row = draft_probs + (size_t) r * K;
        for (int c = 0; c < K; ++c)
            if (c_row[c] == tok) q_x += (double) q_row[c];

        curandStatePhilox4_32_10_t rng;
        curand_init(random, (uint64_t) r, 0, &rng);
        double u = (double) curand_uniform(&rng);

        // Exact Leviathan acceptance: accept with prob min(1, p_x / q_x).
        // Handle u == 1.0 cleanly via p_x >= q_x short-circuit.
        bool accept = (q_x > 0.0) && (p_x >= q_x || u * q_x < p_x);
        if (!accept)
        {
            rej_row = r;
            break;
        }
    }

    out[0] = (uint64_t) rej_row;

    // Serial 1-row check (W == n_draft == 1) accepted: return draft_ids[0] directly
    if (rej_row >= W)
    {
        out[1] = (uint64_t) draft_ids[0];
        ctrl_rej->skip_sample = 1;
        ctrl_rej->rej_row = 0;
        ctrl_rej->k_res = 0;
        ctrl_rej->m = FS_NEG_INF;
        return;
    }

    ctrl_rej->skip_sample = 0;
    ctrl_rej->rej_row = rej_row;

    // Bonus row (all n_draft accepted, rej_row == n_draft < W): pure target sample
    if (rej_row == n_draft)
    {
        row_params(rej_row, r_m, r_thresh, r_Z, r_fs3_m, r_fs3_scale, r_fs3_pbias, r_kb, r_ks, r_pb, r_ps);
        ctrl_rej->m = r_m;
        ctrl_rej->k_res = 0;
        return;
    }

    // Rejected at rej_row: build deduplicated <= K log-space residual adjustments
    ctrl_rej->m = r_m;
    const int64_t* c_row = draft_cands + (size_t) rej_row * K;
    const float* q_row = draft_probs + (size_t) rej_row * K;
    int k_res = 0;
    int u_ids[FUSED_SAMPLER_MAX_REJ_K];
    double u_q[FUSED_SAMPLER_MAX_REJ_K];

    for (int c = 0; c < K; ++c)
    {
        int64_t id = c_row[c];
        double qc = (double) q_row[c];
        if (id < 0 || id >= size || qc <= 0.0) continue;
        int found = -1;
        for (int u = 0; u < k_res; ++u)
            if (u_ids[u] == (int) id) { found = u; break; }
        if (found >= 0) u_q[found] += qc;
        else { u_ids[k_res] = (int) id; u_q[k_res] = qc; ++k_res; }
    }

    double min_pq_sum = 0.0;
    for (int u = 0; u < k_res; ++u)
    {
        double p_u = eval_prob(rej_row, (int64_t) u_ids[u], r_m, r_thresh, r_Z,
                               r_fs3_m, r_fs3_scale, r_fs3_pbias, r_kb, r_ks, r_pb, r_ps);
        min_pq_sum += fmin(p_u, u_q[u]);
        ctrl_rej->res_ids[u] = u_ids[u];
        if (p_u > u_q[u])
            ctrl_rej->res_deltas[u] = (float) log(1.0 - u_q[u] / p_u);
        else
            ctrl_rej->res_deltas[u] = FS_NEG_INF;
    }

    // Degenerate numerical guard: if residual mass vanished due to fp rounding, sample pure p
    if (r_Z <= 0.0 || 1.0 - min_pq_sum < 1e-7)
        k_res = 0;
    ctrl_rej->k_res = k_res;
}

template <typename T, int MODE>
__global__ __launch_bounds__(FS_THREADS)
void fs_partial_argmax_residual_kernel
(
    const T* __restrict__ logits,
    const half* __restrict__ mask,
    const uint32_t* __restrict__ bits,
    ValIdx* __restrict__ ws_vi,                 // (num_blocks,)
    const uint8_t* __restrict__ hist,
    const FSRejCtrl* __restrict__ ctrl_rej,
    const int dim,
    const int size,
    const int num_blocks,
    const bool mask_per_row,
    const int bits_words,
    const float inv_temp,
    const float minp_log,
    const int filters,
    const float inv_temp_filter,
    const uint32_t random
)
{
    if (ctrl_rej->skip_sample) return;

    const int row = ctrl_rej->rej_row;
    const int k_res = ctrl_rej->k_res;
    const float m = ctrl_rej->m;

    __shared__ uint32_t bloom[128];
    __shared__ int sh_ids[FUSED_SAMPLER_MAX_REJ_K];
    __shared__ float sh_deltas[FUSED_SAMPLER_MAX_REJ_K];

    if (threadIdx.x < 128) bloom[threadIdx.x] = 0;
    if (threadIdx.x < k_res)
    {
        sh_ids[threadIdx.x] = ctrl_rej->res_ids[threadIdx.x];
        sh_deltas[threadIdx.x] = ctrl_rej->res_deltas[threadIdx.x];
    }
    __syncthreads();
    if (threadIdx.x < k_res)
    {
        int id = sh_ids[threadIdx.x];
        atomicOr(&bloom[(id >> 5) & 127], 1u << (id & 31));
    }
    __syncthreads();

    const T* row_logits = logits + (size_t) row * dim;
    const half* row_mask = mask ? mask + (mask_per_row ? (size_t) row * dim : 0) : nullptr;
    const uint32_t* row_bits = bits ? bits + (mask_per_row ? (size_t) row * bits_words : 0) : nullptr;

    float threshold = FS_NEG_INF;
    float fs3_m = 0.0f, fs3_scale = 0.0f, fs3_pbias = 0.0f;
    unsigned int fs3_kb = 0, fs3_ks = 0, fs3_pb = FS_NB, fs3_ps = 0;

    if constexpr (MODE == 2)
    {
        threshold = m + minp_log;
    }
    else if constexpr (MODE == 3)
    {
        const FSCtrl* ctrl = fs_hist_ctrl((uint8_t*) hist, row);
        fs3_m = ctrl->m;
        fs3_kb = ctrl->keep_b;
        fs3_ks = ctrl->keep_s;
        fs3_pb = ctrl->part_b;
        fs3_ps = ctrl->part_s;
        fs3_pbias = ctrl->part_bias;
        fs3_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;
        if (filters & FUSED_SAMPLER_F_MINP)
            threshold = fs3_m + minp_log;
    }

    const uint32_t g_seed = random ^ 0x9E3779B9u;
    ValIdx best = { FS_NEG_INF, INT_MAX };
    for (int i = blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_mask(fs_to_float(row_logits[i]), row_mask, row_bits, i);
        float bias = 0.0f;
        if (!fs_eval_kept<MODE>(x, threshold, fs3_m, fs3_scale, fs3_pbias, fs3_kb, fs3_ks, fs3_pb, fs3_ps, bias))
            continue;

        float delta = 0.0f;
        if (k_res > 0 && ((bloom[(i >> 5) & 127] >> (i & 31)) & 1u))
        {
            for (int c = 0; c < k_res; ++c)
                if (sh_ids[c] == i) { delta = sh_deltas[c]; break; }
            if (delta == FS_NEG_INF) continue;
        }

        curandStatePhilox4_32_10_t rng;
        curand_init(g_seed, (uint64_t) row * dim + i, 0, &rng);
        float v = (x - m) * inv_temp + fs_gumbel(curand_uniform(&rng)) + bias + delta;
        fs_amax_first(best, v, i);
    }

    best = fs_block_reduce_argmax_first(best);
    if (threadIdx.x == 0)
        ws_vi[blockIdx.x] = best;
}

__global__ __launch_bounds__(FUSED_SAMPLER_MAX_BLOCKS)
void fs_finalize_residual_kernel
(
    const ValIdx* __restrict__ ws_vi,
    const FSRejCtrl* __restrict__ ctrl_rej,
    uint64_t* __restrict__ out,                 // out[1] = sampled replacement/bonus token
    const int num_blocks
)
{
    if (ctrl_rej->skip_sample) return;

    ValIdx v = threadIdx.x < num_blocks ?
        ws_vi[threadIdx.x] :
        ValIdx{ FS_NEG_INF, INT_MAX };

    __shared__ ValIdx shared[FUSED_SAMPLER_MAX_BLOCKS / 32];
    int lane_id = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;
    v = fs_warp_reduce_argmax_first(v);
    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();
    if (warp_id == 0)
    {
        v = lane_id < FUSED_SAMPLER_MAX_BLOCKS / 32 ? shared[lane_id] : ValIdx{ FS_NEG_INF, INT_MAX };
        v = fs_warp_reduce_argmax_first(v);
        if (lane_id == 0)
            out[1] = v.idx == INT_MAX ? 0 : (uint64_t) v.idx;
    }
}

}  // namespace

void fused_rejection_verify
(
    const at::Tensor& logits,                   // (W, dim), half or float
    const c10::optional<at::Tensor>& logit_mask,
    const c10::optional<at::Tensor>& logit_bitmask,
    const at::Tensor& draft_ids,                // (n_draft,), long
    const at::Tensor& draft_cands,              // (n_draft, K), long
    const at::Tensor& draft_probs,              // (n_draft, K), float
    at::Tensor& out,                            // (2,), long
    at::Tensor& workspace,                      // >= W * FUSED_SAMPLER_MAX_BLOCKS * 3, float
    at::Tensor& rej_ctrl,                       // >= FUSED_SAMPLER_REJ_CTRL_BYTES, uint8
    int size,
    float inv_temp,
    float minp_log,
    uint32_t random,
    int mode,                                   // 1, 2, or 3
    int filters,
    int top_k,
    float top_p,
    float inv_temp_filter,
    const c10::optional<at::Tensor>& histogram
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(logits, 2);
    TORCH_CHECK(logits.is_contiguous(), "fused_rejection_verify: logits must be contiguous");
    TORCH_CHECK_DIM(draft_ids, 1);
    TORCH_CHECK_DIM(draft_cands, 2);
    TORCH_CHECK_DIM(draft_probs, 2);
    TORCH_CHECK_DTYPE(draft_ids, kLong);
    TORCH_CHECK_DTYPE(draft_cands, kLong);
    TORCH_CHECK_DTYPE(draft_probs, kFloat);
    TORCH_CHECK(draft_ids.is_contiguous() && draft_cands.is_contiguous() && draft_probs.is_contiguous(),
                "fused_rejection_verify: draft tensors must be contiguous");
    TORCH_CHECK_DTYPE(out, kLong);
    TORCH_CHECK(out.numel() >= 2 && out.is_contiguous(), "fused_rejection_verify: out must have >= 2 contiguous longs");
    TORCH_CHECK_DTYPE(workspace, kFloat);
    TORCH_CHECK_DTYPE(rej_ctrl, kByte);
    TORCH_CHECK(rej_ctrl.numel() >= FUSED_SAMPLER_REJ_CTRL_BYTES, "fused_rejection_verify: rej_ctrl too small");
    TORCH_CHECK(mode >= 1 && mode <= 3, "fused_rejection_verify: mode must be 1, 2, or 3");

    int W = logits.size(0);
    int dim = logits.size(1);
    int n_draft = draft_ids.size(0);
    int K = draft_cands.size(1);
    TORCH_CHECK(W >= 1 && n_draft >= 1 && n_draft <= W, "fused_rejection_verify: bad W / n_draft");
    TORCH_CHECK(draft_cands.size(0) == n_draft && draft_probs.sizes() == draft_cands.sizes(),
                "fused_rejection_verify: draft_cands / draft_probs shape mismatch");
    TORCH_CHECK(K >= 1 && K <= FUSED_SAMPLER_MAX_REJ_K, "fused_rejection_verify: K out of range (1..32)");
    TORCH_CHECK(size > 0 && size <= dim, "fused_rejection_verify: invalid size bound");

    const half* mask_ptr = nullptr;
    bool mask_per_row = false;
    if (logit_mask.has_value())
    {
        const at::Tensor& mask = logit_mask.value();
        TORCH_CHECK_DTYPE(mask, kHalf);
        TORCH_CHECK_DIM(mask, 2);
        TORCH_CHECK(mask.is_contiguous(), "fused_rejection_verify: mask must be contiguous");
        TORCH_CHECK(mask.size(1) >= size, "fused_rejection_verify: mask narrower than size bound");
        TORCH_CHECK(mask.size(0) == 1 || mask.size(0) == W, "fused_rejection_verify: bad mask batch dim");
        TORCH_CHECK(mask.size(0) == 1 || mask.size(1) == dim, "fused_rejection_verify: per-row mask must match logits width");
        mask_ptr = (const half*) mask.data_ptr();
        mask_per_row = mask.size(0) == W;
    }

    const uint32_t* bits_ptr = nullptr;
    int bits_words = 0;
    if (logit_bitmask.has_value())
    {
        TORCH_CHECK(!mask_ptr, "fused_rejection_verify: logit_mask and logit_bitmask are mutually exclusive");
        const at::Tensor& bits = logit_bitmask.value();
        TORCH_CHECK_DTYPE(bits, kInt);
        TORCH_CHECK_DIM(bits, 2);
        TORCH_CHECK(bits.is_contiguous(), "fused_rejection_verify: bitmask must be contiguous");
        TORCH_CHECK(bits.size(1) * 32 >= size, "fused_rejection_verify: bitmask narrower than size bound");
        TORCH_CHECK(bits.size(0) == 1 || bits.size(0) == W, "fused_rejection_verify: bad bitmask batch dim");
        bits_ptr = (const uint32_t*) bits.data_ptr();
        bits_words = (int) bits.size(1);
        mask_per_row = bits.size(0) == W;
    }

    int num_blocks = MIN(CEIL_DIVIDE(size, FS_THREADS * 4), FUSED_SAMPLER_MAX_BLOCKS);
    TORCH_CHECK(workspace.numel() >= W * FUSED_SAMPLER_MAX_BLOCKS * 3, "fused_rejection_verify: workspace too small");
    float* ws_max = (float*) workspace.data_ptr();
    float* ws_sum = ws_max + W * FUSED_SAMPLER_MAX_BLOCKS;
    ValIdx* ws_vi = (ValIdx*) ws_sum;

    bool is_half = logits.dtype() == at::kHalf;
    bool is_float = logits.dtype() == at::kFloat;
    TORCH_CHECK(is_half || is_float, "fused_rejection_verify: logits must be half or float");

    uint8_t* hist_ptr = nullptr;
    if (mode == 3)
    {
        TORCH_CHECK(histogram.has_value(), "fused_rejection_verify: mode 3 requires a histogram buffer");
        const at::Tensor& hist = histogram.value();
        TORCH_CHECK_DTYPE(hist, kByte);
        TORCH_CHECK(hist.numel() >= W * FUSED_SAMPLER_HIST_STRIDE, "fused_rejection_verify: histogram too small");
        hist_ptr = (uint8_t*) hist.data_ptr();
        TORCH_CHECK(((uintptr_t) hist_ptr) % 8 == 0, "fused_rejection_verify: histogram must be 8-byte aligned");
        cuda_check(cudaMemsetAsync(hist_ptr, 0, (size_t) W * FUSED_SAMPLER_HIST_STRIDE, stream));
    }

    FSRejCtrl* ctrl_ptr = (FSRejCtrl*) rej_ctrl.data_ptr();
    dim3 grid(num_blocks, W);

    // Pass 1: per-row max (always needed to stabilize exp((x - m) * inv_temp))
    if (is_half)
        fs_partial_max_kernel<half><<<grid, FS_THREADS, 0, stream>>>
            ((const half*) logits.data_ptr(), mask_ptr, bits_ptr, ws_max, dim, size, num_blocks, mask_per_row, bits_words);
    else
        fs_partial_max_kernel<float><<<grid, FS_THREADS, 0, stream>>>
            ((const float*) logits.data_ptr(), mask_ptr, bits_ptr, ws_max, dim, size, num_blocks, mask_per_row, bits_words);

    // Mode 3: exact histogram cutoff selection (identical to fused_sampler)
    if (mode == 3)
    {
        #define FSR_HIST(T) \
            fs_histogram_kernel<T><<<grid, FS_THREADS, 0, stream>>> \
                ((const T*) logits.data_ptr(), mask_ptr, bits_ptr, ws_max, hist_ptr, dim, size, \
                 num_blocks, mask_per_row, bits_words, filters, minp_log, inv_temp_filter);
        #define FSR_REFINE(T) \
            fs_histogram_refine_kernel<T><<<grid, FS_THREADS, 0, stream>>> \
                ((const T*) logits.data_ptr(), mask_ptr, bits_ptr, hist_ptr, dim, size, \
                 num_blocks, mask_per_row, bits_words, filters, minp_log, inv_temp_filter);
        #define FSR_SELECT(PHASE) \
            fs_select_kernel<<<W, FS_THREADS, 0, stream>>> \
                (hist_ptr, PHASE, filters, top_k, top_p, minp_log, inv_temp_filter);

        if (is_half) FSR_HIST(half) else FSR_HIST(float)
        FSR_SELECT(0)
        int rounds = ((filters & FUSED_SAMPLER_F_TOPK) && (filters & FUSED_SAMPLER_F_TOPP)) ? 2 : 1;
        for (int r = 0; r < rounds; ++r)
        {
            if (is_half) FSR_REFINE(half) else FSR_REFINE(float)
            FSR_SELECT(1)
        }
        #undef FSR_HIST
        #undef FSR_REFINE
        #undef FSR_SELECT
    }

    // Pass 2: normalizer Z_r across all W rows, decision pass, and single-row residual sample
    #define FSR_RUN(T, MODE) \
        fs_partial_norm_kernel<T, MODE><<<grid, FS_THREADS, 0, stream>>>( \
            (const T*) logits.data_ptr(), mask_ptr, bits_ptr, ws_max, ws_sum, hist_ptr, \
            dim, size, num_blocks, mask_per_row, bits_words, inv_temp, minp_log, filters, inv_temp_filter); \
        fs_rejection_decide_kernel<T, MODE><<<1, FS_THREADS, 0, stream>>>( \
            (const T*) logits.data_ptr(), mask_ptr, bits_ptr, ws_max, ws_sum, hist_ptr, \
            (const int64_t*) draft_ids.data_ptr(), (const int64_t*) draft_cands.data_ptr(), \
            (const float*) draft_probs.data_ptr(), (uint64_t*) out.data_ptr(), ctrl_ptr, \
            W, n_draft, K, dim, size, num_blocks, mask_per_row, bits_words, \
            inv_temp, minp_log, filters, inv_temp_filter, random); \
        fs_partial_argmax_residual_kernel<T, MODE><<<num_blocks, FS_THREADS, 0, stream>>>( \
            (const T*) logits.data_ptr(), mask_ptr, bits_ptr, ws_vi, hist_ptr, ctrl_ptr, \
            dim, size, num_blocks, mask_per_row, bits_words, inv_temp, minp_log, filters, inv_temp_filter, random);

    if (is_half)
    {
        if      (mode == 1) { FSR_RUN(half, 1) }
        else if (mode == 2) { FSR_RUN(half, 2) }
        else                { FSR_RUN(half, 3) }
    }
    else
    {
        if      (mode == 1) { FSR_RUN(float, 1) }
        else if (mode == 2) { FSR_RUN(float, 2) }
        else                { FSR_RUN(float, 3) }
    }
    #undef FSR_RUN

    fs_finalize_residual_kernel<<<1, FUSED_SAMPLER_MAX_BLOCKS, 0, stream>>>
    (
        ws_vi,
        ctrl_ptr,
        (uint64_t*) out.data_ptr(),
        num_blocks
    );

    cuda_check(cudaPeekAtLastError());
}

// Masked copy for the eager sampling path: out = bit set ? in : -inf. Replaces the dense
// logits + logit_mask add when the mask arrives as a packed bitmask, without expanding the mask
// on the host or sending a full-width tensor over PCIe. Out-of-place, preserving the raw logits
// for the top-K/probs outputs like the eager add does. Indices at or beyond the bitmask width
// are masked out, matching the -inf padding semantics of the half mask.

namespace
{

inline __device__ void fs_store(half* p, float x) { *p = __float2half(x); }
inline __device__ void fs_store(float* p, float x) { *p = x; }

template <typename T>
__global__ __launch_bounds__(FS_THREADS)
void apply_logit_bitmask_kernel
(
    const T* __restrict__ in,                   // (bsz, dim)
    T* __restrict__ out,                        // (bsz, dim)
    const uint32_t* __restrict__ bits,          // (1 or bsz, bits_words)
    const int dim,
    const bool bits_per_row,
    const int bits_words
)
{
    int row = blockIdx.y;
    const T* row_in = in + (size_t) row * dim;
    T* row_out = out + (size_t) row * dim;
    const uint32_t* row_bits = bits + (bits_per_row ? (size_t) row * bits_words : 0);

    int nbits = bits_words * 32;
    for (int i = blockIdx.x * FS_THREADS + threadIdx.x; i < dim; i += gridDim.x * FS_THREADS)
    {
        bool keep = i < nbits && ((row_bits[i >> 5] >> (i & 31)) & 1);
        fs_store(&row_out[i], keep ? fs_to_float(row_in[i]) : FS_NEG_INF);
    }
}

}  // namespace

void apply_logit_bitmask
(
    const at::Tensor& logits_in,                // (bsz, dim), half or float
    at::Tensor& logits_out,                     // (bsz, dim), same dtype
    const at::Tensor& bitmask                   // (1 or bsz, words), int32 packed bitmask
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(logits_in, 2);
    TORCH_CHECK(logits_in.is_contiguous(), "apply_logit_bitmask: logits must be contiguous");
    TORCH_CHECK(logits_out.is_contiguous(), "apply_logit_bitmask: output must be contiguous");
    TORCH_CHECK(logits_out.sizes() == logits_in.sizes(), "apply_logit_bitmask: shape mismatch");
    TORCH_CHECK(logits_out.dtype() == logits_in.dtype(), "apply_logit_bitmask: dtype mismatch");
    TORCH_CHECK_DTYPE(bitmask, kInt);
    TORCH_CHECK_DIM(bitmask, 2);
    TORCH_CHECK(bitmask.is_contiguous(), "apply_logit_bitmask: bitmask must be contiguous");

    int bsz = logits_in.size(0);
    int dim = logits_in.size(1);
    TORCH_CHECK(bitmask.size(0) == 1 || bitmask.size(0) == bsz, "apply_logit_bitmask: bad bitmask batch dim");

    bool is_half = logits_in.dtype() == at::kHalf;
    bool is_float = logits_in.dtype() == at::kFloat;
    TORCH_CHECK(is_half || is_float, "apply_logit_bitmask: logits must be half or float");
    if (!bsz || !dim) return;

    dim3 grid(MIN(CEIL_DIVIDE(dim, FS_THREADS * 4), FUSED_SAMPLER_MAX_BLOCKS), bsz);
    if (is_half)
        apply_logit_bitmask_kernel<half><<<grid, FS_THREADS, 0, stream>>>
        (
            (const half*) logits_in.data_ptr(), (half*) logits_out.data_ptr(),
            (const uint32_t*) bitmask.data_ptr(), dim,
            bitmask.size(0) == bsz, (int) bitmask.size(1)
        );
    else
        apply_logit_bitmask_kernel<float><<<grid, FS_THREADS, 0, stream>>>
        (
            (const float*) logits_in.data_ptr(), (float*) logits_out.data_ptr(),
            (const uint32_t*) bitmask.data_ptr(), dim,
            bitmask.size(0) == bsz, (int) bitmask.size(1)
        );

    cuda_check(cudaPeekAtLastError());
}

namespace
{

__global__ void draft_topk_sample_kernel
(
    const float* __restrict__ unary,            // (bsz, rows, K)
    const int64_t* __restrict__ cands,          // (bsz, rows, K)
    const float* __restrict__ inv_temp,         // (bsz,)
    const float* __restrict__ minp_log,         // (bsz,)
    int64_t* __restrict__ out_ids,              // (bsz, rows)
    float* __restrict__ out_conf,               // (bsz, rows)
    float* __restrict__ out_probs,              // (bsz, rows, K)
    int64_t* __restrict__ out_idx,              // (bsz, rows)
    const int rows,
    const int K,
    const int total,
    const uint32_t seed
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int b = idx / rows;
    const float* u_row = unary + (size_t) idx * K;
    const int64_t* c_row = cands + (size_t) idx * K;
    float* p_row = out_probs + (size_t) idx * K;

    float u[FUSED_SAMPLER_MAX_REJ_K];
    int best = 0;
    float max_u = u_row[0];
    u[0] = max_u;
    for (int c = 1; c < K; ++c)
    {
        float v = u_row[c];
        u[c] = v;
        if (v > max_u) { max_u = v; best = c; }
    }

    const float it = inv_temp[b];
    if (it > 0.0f)
    {
        const float mp = minp_log[b];
        const float thresh = mp < 0.0f ? (max_u + mp) : FS_NEG_INF;
        float sum_w = 0.0f;
        for (int c = 0; c < K; ++c)
        {
            float w = (u[c] >= thresh) ? expf((u[c] - max_u) * it) : 0.0f;
            p_row[c] = w;
            sum_w += w;
        }
        if (sum_w > 0.0f)
        {
            const float inv_sum = 1.0f / sum_w;
            for (int c = 0; c < K; ++c) p_row[c] *= inv_sum;

            curandStatePhilox4_32_10_t rng;
            curand_init(seed, (uint64_t) idx, 0, &rng);
            float rnd = curand_uniform(&rng);
            float cdf = 0.0f;
            best = K - 1;
            for (int c = 0; c < K; ++c)
            {
                cdf += p_row[c];
                if (rnd <= cdf) { best = c; break; }
            }
            if (p_row[best] == 0.0f)
            {
                for (int c = K - 1; c >= 0; --c)
                    if (p_row[c] > 0.0f) { best = c; break; }
            }
        }
        else
        {
            for (int c = 0; c < K; ++c) p_row[c] = 0.0f;
        }
    }
    else
    {
        for (int c = 0; c < K; ++c) p_row[c] = 0.0f;
    }

    out_ids[idx] = c_row[best];
    out_conf[idx] = u[best];
    out_idx[idx] = best;
}

}  // namespace

void draft_topk_sample
(
    const at::Tensor& unary,
    const at::Tensor& cands,
    const at::Tensor& inv_temp,
    const at::Tensor& minp_log,
    at::Tensor& out_ids,
    at::Tensor& out_conf,
    at::Tensor& out_probs,
    at::Tensor& out_idx,
    uint32_t seed
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unary.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(unary, 3);
    TORCH_CHECK_DIM(cands, 3);
    TORCH_CHECK_DTYPE(unary, kFloat);
    TORCH_CHECK_DTYPE(cands, kLong);
    TORCH_CHECK_DTYPE(inv_temp, kFloat);
    TORCH_CHECK_DTYPE(minp_log, kFloat);
    TORCH_CHECK(unary.is_contiguous() && cands.is_contiguous() && inv_temp.is_contiguous() && minp_log.is_contiguous(),
                "draft_topk_sample: inputs must be contiguous");
    int bsz = unary.size(0);
    int rows = unary.size(1);
    int K = unary.size(2);
    TORCH_CHECK(K >= 1 && K <= FUSED_SAMPLER_MAX_REJ_K, "draft_topk_sample: K out of range (1..32)");
    int total = bsz * rows;
    if (!total) return;

    int blocks = CEIL_DIVIDE(total, 32);
    draft_topk_sample_kernel<<<blocks, 32, 0, stream>>>
    (
        (const float*) unary.data_ptr(),
        (const int64_t*) cands.data_ptr(),
        (const float*) inv_temp.data_ptr(),
        (const float*) minp_log.data_ptr(),
        (int64_t*) out_ids.data_ptr(),
        (float*) out_conf.data_ptr(),
        (float*) out_probs.data_ptr(),
        (int64_t*) out_idx.data_ptr(),
        rows, K, total, seed
    );
    cuda_check(cudaPeekAtLastError());
}
