// Runtime-compiled (NVRTC / hipRTC) fused sampler, rejection verification, bitmask, and draft top-K.
// Replaces generator/sampling_fused.cu device kernels.
//
// Selected via -DKERNEL_KIND=<0..13>:
//   0:  fs_partial_max_rtc             (K_FP16 in {0,1})
//   1:  fs_histogram_rtc               (K_FP16 in {0,1})
//   2:  fs_histogram_refine_rtc        (K_FP16 in {0,1})
//   3:  fs_select_rtc
//   4:  fs_partial_argmax_rtc          (K_FP16 in {0,1}, K_MODE in {0,1,2,3})
//   5:  fs_finalize_rtc
//   6:  fs_partial_norm_rtc            (K_FP16 in {0,1}, K_MODE in {1,2,3})
//   7:  fs_rejection_decide_rtc        (K_FP16 in {0,1}, K_MODE in {1,2,3})
//   8:  fs_partial_argmax_residual_rtc (K_FP16 in {0,1}, K_MODE in {1,2,3})
//   9:  fs_finalize_residual_rtc
//   10: apply_logit_bitmask_rtc        (K_FP16 in {0,1})
//   11: draft_topk_sample_rtc
//   12: fs_partial_stats_rtc           (K_FP16 in {0,1})
//   13: fs_stats_reduce_rtc

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_philox.cuh"

#ifndef KERNEL_KIND
    #error "KERNEL_KIND must be defined"
#endif

static constexpr int FS_THREADS          = 256;
static constexpr int FS_MAX_BLOCKS       = 128;
static constexpr int FS_STATS_MAX_BLOCKS = 32;
static constexpr int FS_NB               = 1024;
static constexpr int FS_HIST_STRIDE      = 2 * FS_NB * 12 + 64;
static constexpr int FS_F_TOPK           = 1;
static constexpr int FS_F_TOPP           = 2;
static constexpr int FS_F_MINP           = 4;
static constexpr int FS_F_NSIGMA         = 8;
static constexpr int FS_MAX_REJ_K        = 32;
static constexpr int FS_REJ_CTRL_SIZE    = 320;
static constexpr int FS_INT_MAX          = 2147483647;

static constexpr float FS_HIST_RANGE  = 32.0f;
static constexpr float FS_MASS_SCALE  = 1099511627776.0f;  // 2^40

static constexpr u32 FS_ST_DONE     = 0u;
static constexpr u32 FS_ST_REFINE_K = 1u;
static constexpr u32 FS_ST_REFINE_P = 2u;

struct FSStats
{
    double mean;
    double m2;
    float m;
    u32 cnt;
};

static_assert(sizeof(FSStats) == 24, "FSStats must be 24 bytes");

struct FSCtrl
{
    float m;
    u32 status;
    u32 ref_bucket;
    u32 k_rem;
    u32 keep_b;
    u32 keep_s;
    u64 target;
    u32 part_b;
    u32 part_s;
    float part_bias;
    float threshold;
};

static_assert(sizeof(FSCtrl) <= 64, "FSCtrl exceeds reserved control bytes");

struct FSRejCtrl
{
    i32 rej_row;
    i32 k_res;
    i32 skip_sample;
    float m;
    float threshold;
    i32 res_ids[FS_MAX_REJ_K];
    float res_deltas[FS_MAX_REJ_K];
};

static_assert(sizeof(FSRejCtrl) <= FS_REJ_CTRL_SIZE, "FSRejCtrl exceeds stride");

RTC_INLINE double rtc_fmin_d(double a, double b) { return a < b ? a : b; }
RTC_INLINE double rtc_fmax_d(double a, double b) { return a > b ? a : b; }
RTC_INLINE double rtc_sqrt_d(double x)
{
#if RTC_ROCM
    return __builtin_sqrt(x);
#else
    return sqrt(x);
#endif
}
RTC_INLINE double rtc_ceil_d(double x)
{
#if RTC_ROCM
    return __builtin_ceil(x);
#else
    return ceil(x);
#endif
}
RTC_INLINE double rtc_log_d(double x)
{
#if RTC_ROCM
    return (double) logf((float) x);
#else
    return log(x);
#endif
}
RTC_INLINE double rtc_exp_d(double x)
{
#if RTC_ROCM
    return (double) expf((float) x);
#else
    return exp(x);
#endif
}

RTC_INLINE float fs_load_logit(const void* logits, u64 idx)
{
#if defined(K_FP16) && K_FP16
    return rtc_h_to_f(((const rtc_half*) logits)[idx]);
#else
    return ((const float*) logits)[idx];
#endif
}

RTC_INLINE float fs_mask(float x, const rtc_half* row_mask, const u32* row_bits, int i)
{
    if (row_mask)
        x += rtc_h_to_f(row_mask[i]);
    else if (row_bits && !((row_bits[i >> 5] >> (i & 31)) & 1u))
        x = -RTC_INF;
    return x;
}

RTC_INLINE void fs_amax_first(RtcValIdx& a, float val, int idx)
{
    if (val > a.val || (val == a.val && idx < a.idx))
    {
        a.val = val;
        a.idx = idx;
    }
}

RTC_INLINE float fs_block_reduce_max(float v)
{
    __shared__ float shared[FS_THREADS / 32];
    int lane_id = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    v = rtc_warp_reduce_max_f(v);
    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();

    if (warp_id == 0)
    {
        v = lane_id < (FS_THREADS / 32) ? shared[lane_id] : -RTC_INF;
        v = rtc_warp_reduce_max_f(v);
    }
    return v;
}

RTC_INLINE RtcValIdx fs_warp_reduce_argmax_first(RtcValIdx v)
{
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        float other_val = rtc_shfl_down(v.val, offset);
        int other_idx = rtc_shfl_down(v.idx, offset);
        fs_amax_first(v, other_val, other_idx);
    }
    return v;
}

RTC_INLINE RtcValIdx fs_block_reduce_argmax_first(RtcValIdx v)
{
    __shared__ RtcValIdx shared[FS_THREADS / 32];
    int lane_id = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    v = fs_warp_reduce_argmax_first(v);
    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();

    if (warp_id == 0)
    {
        v = lane_id < (FS_THREADS / 32) ? shared[lane_id] : RtcValIdx{-RTC_INF, FS_INT_MAX};
        v = fs_warp_reduce_argmax_first(v);
    }
    return v;
}

RTC_INLINE u64* fs_hist_mass(u8* hist, int row, int level)
{
    return (u64*) (hist + (u64) row * FS_HIST_STRIDE + level * FS_NB * 12);
}
RTC_INLINE u32* fs_hist_count(u8* hist, int row, int level)
{
    return (u32*) (fs_hist_mass(hist, row, level) + FS_NB);
}
RTC_INLINE FSCtrl* fs_hist_ctrl(u8* hist, int row)
{
    return (FSCtrl*) (hist + (u64) row * FS_HIST_STRIDE + 2 * FS_NB * 12);
}

RTC_INLINE void fs_bin(float x, float m, float bucket_scale, int& b, int& s)
{
    float db = (m - x) * bucket_scale;
    b = RTC_MIN((int) db, FS_NB - 1);
    int si = (int) ((db - (float) b) * (float) FS_NB);
    s = RTC_MIN(RTC_MAX(si, 0), FS_NB - 1);
}

template <int MODE>
RTC_INLINE bool fs_eval_kept
(
    float x,
    float threshold,
    float fs3_m,
    float fs3_scale,
    float fs3_pbias,
    u32 fs3_kb,
    u32 fs3_ks,
    u32 fs3_pb,
    u32 fs3_ps,
    float& bias_out
)
{
    if (x == -RTC_INF) return false;
    if constexpr (MODE >= 2)
        if (x < threshold) return false;
    bias_out = 0.0f;
    if constexpr (MODE == 3)
    {
        int b = 0, s = 0;
        if (x != fs3_m)
        {
            fs_bin(x, fs3_m, fs3_scale, b, s);
            if ((u32) b > fs3_kb || ((u32) b == fs3_kb && (u32) s > fs3_ks)) return false;
        }
        if ((u32) b == fs3_pb && (u32) s == fs3_ps)
            bias_out = fs3_pbias;
    }
    return true;
}

// ============================================================================================
// KERNEL_KIND 0: fs_partial_max_rtc
// ============================================================================================

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(256)
void fs_partial_max_rtc
(
    const void* __restrict__ logits,
    const rtc_half* __restrict__ mask,
    const u32* __restrict__ bits,
    float* __restrict__ ws_max,
    const int dim,
    const int size,
    const int num_blocks,
    const int mask_per_row,
    const int bits_words
)
{
    int row = blockIdx.y;
    const u64 row_off = (u64) row * dim;
    const rtc_half* row_mask = mask ? mask + (mask_per_row ? (u64) row * dim : 0u) : nullptr;
    const u32* row_bits = bits ? bits + (mask_per_row ? (u64) row * bits_words : 0u) : nullptr;

    float m = -RTC_INF;
    for (int i = (int) blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_load_logit(logits, row_off + i);
        x = fs_mask(x, row_mask, row_bits, i);
        m = rtc_fmaxf(m, x);
    }
    m = fs_block_reduce_max(m);
    if (threadIdx.x == 0)
        ws_max[row * num_blocks + blockIdx.x] = m;
}

// ============================================================================================
// KERNEL_KIND 1: fs_histogram_rtc
// ============================================================================================

#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(256)
void fs_histogram_rtc
(
    const void* __restrict__ logits,
    const rtc_half* __restrict__ mask,
    const u32* __restrict__ bits,
    const float* __restrict__ ws_max,
    u8* __restrict__ hist,
    const int dim,
    const int size,
    const int num_blocks,
    const int mask_per_row,
    const int bits_words,
    const int filters,
    const float minp_log,
    const float inv_temp_filter
)
{
    int row = blockIdx.y;
    const u64 row_off = (u64) row * dim;
    const rtc_half* row_mask = mask ? mask + (mask_per_row ? (u64) row * dim : 0u) : nullptr;
    const u32* row_bits = bits ? bits + (mask_per_row ? (u64) row * bits_words : 0u) : nullptr;

    float m = -RTC_INF;
    float thresh = -RTC_INF;
    if (filters & FS_F_NSIGMA)
    {
        m = ws_max[row * 2 + 0];
        thresh = ws_max[row * 2 + 1];
        if (threadIdx.x == 0 && blockIdx.x == 0)
        {
            FSCtrl* ctrl = fs_hist_ctrl(hist, row);
            ctrl->m = m;
            ctrl->threshold = thresh;
        }
    }
    else
    {
        for (int j = threadIdx.x; j < num_blocks; j += FS_THREADS)
            m = rtc_fmaxf(m, ws_max[row * num_blocks + j]);
        m = fs_block_reduce_max(m);
        __shared__ float sh_m;
        if (threadIdx.x == 0)
        {
            sh_m = m;
            if (blockIdx.x == 0)
            {
                FSCtrl* ctrl = fs_hist_ctrl(hist, row);
                ctrl->m = m;
                ctrl->threshold = (filters & FS_F_MINP) ? (m + minp_log) : -RTC_INF;
            }
        }
        __syncthreads();
        m = sh_m;
        thresh = (filters & FS_F_MINP) ? (m + minp_log) : -RTC_INF;
    }

    __shared__ u32 sh_cnt[FS_NB];
    __shared__ u64 sh_mass[FS_NB];
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        sh_cnt[b] = 0u;
        sh_mass[b] = 0u;
    }
    __syncthreads();

    float bucket_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;

    for (int i = (int) blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_load_logit(logits, row_off + i);
        x = fs_mask(x, row_mask, row_bits, i);
        if (x < thresh || x == -RTC_INF) continue;
        int b, s;
        fs_bin(x, m, bucket_scale, b, s);
        float w = __expf((x - m) * inv_temp_filter);
        rtc_sh_atomic_add_u32(&sh_cnt[b], 1u);
        rtc_sh_atomic_add_u64(&sh_mass[b], (u64) (w * FS_MASS_SCALE + 0.5f));
    }
    __syncthreads();

    u64* g_mass = fs_hist_mass(hist, row, 0);
    u32* g_cnt = fs_hist_count(hist, row, 0);
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        if (sh_cnt[b]) atomicAdd(&g_cnt[b], sh_cnt[b]);
        if (sh_mass[b]) rtc_atomic_add_u64(&g_mass[b], sh_mass[b]);
    }
}

// ============================================================================================
// KERNEL_KIND 2: fs_histogram_refine_rtc
// ============================================================================================

#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(256)
void fs_histogram_refine_rtc
(
    const void* __restrict__ logits,
    const rtc_half* __restrict__ mask,
    const u32* __restrict__ bits,
    u8* __restrict__ hist,
    const int dim,
    const int size,
    const int num_blocks,
    const int mask_per_row,
    const int bits_words,
    const int filters,
    const float minp_log,
    const float inv_temp_filter
)
{
    int row = blockIdx.y;
    FSCtrl* ctrl = fs_hist_ctrl(hist, row);
    if (ctrl->status == FS_ST_DONE) return;
    int ref_bucket = (int) ctrl->ref_bucket;
    float m = ctrl->m;
    float thresh = ctrl->threshold;

    const u64 row_off = (u64) row * dim;
    const rtc_half* row_mask = mask ? mask + (mask_per_row ? (u64) row * dim : 0u) : nullptr;
    const u32* row_bits = bits ? bits + (mask_per_row ? (u64) row * bits_words : 0u) : nullptr;

    __shared__ u32 sh_cnt[FS_NB];
    __shared__ u64 sh_mass[FS_NB];
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        sh_cnt[b] = 0u;
        sh_mass[b] = 0u;
    }
    __syncthreads();

    (void) filters;
    (void) minp_log;
    float bucket_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;

    for (int i = (int) blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_load_logit(logits, row_off + i);
        x = fs_mask(x, row_mask, row_bits, i);
        if (x < thresh || x == -RTC_INF) continue;
        int b, s;
        fs_bin(x, m, bucket_scale, b, s);
        if (b != ref_bucket) continue;
        float w = __expf((x - m) * inv_temp_filter);
        rtc_sh_atomic_add_u32(&sh_cnt[s], 1u);
        rtc_sh_atomic_add_u64(&sh_mass[s], (u64) (w * FS_MASS_SCALE + 0.5f));
    }
    __syncthreads();

    u64* g_mass = fs_hist_mass(hist, row, 1);
    u32* g_cnt = fs_hist_count(hist, row, 1);
    for (int b = threadIdx.x; b < FS_NB; b += FS_THREADS)
    {
        if (sh_cnt[b]) atomicAdd(&g_cnt[b], sh_cnt[b]);
        if (sh_mass[b]) rtc_atomic_add_u64(&g_mass[b], sh_mass[b]);
    }
}

// ============================================================================================
// KERNEL_KIND 3: fs_select_rtc
// ============================================================================================

#elif KERNEL_KIND == 3

RTC_INLINE void fs_scan_1024
(
    const u32* __restrict__ g_cnt,
    const u64* __restrict__ g_mass,
    u32* sh_c,
    u64* sh_ms,
    u32* cum_c,
    u64* cum_m
)
{
    constexpr int PER_THREAD = FS_NB / FS_THREADS;
    int t = threadIdx.x;

    u32 lc[PER_THREAD];
    u64 lm[PER_THREAD];
    u32 csum = 0u;
    u64 msum = 0u;
    RTC_UNROLL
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
        u32 c = t >= offset ? sh_c[t - offset] : 0u;
        u64 ms = t >= offset ? sh_ms[t - offset] : 0u;
        __syncthreads();
        sh_c[t] += c;
        sh_ms[t] += ms;
        __syncthreads();
    }
    u32 c_prefix = t > 0 ? sh_c[t - 1] : 0u;
    u64 m_prefix = t > 0 ? sh_ms[t - 1] : 0u;
    RTC_UNROLL
    for (int j = 0; j < PER_THREAD; ++j)
    {
        cum_c[t * PER_THREAD + j] = lc[j] + c_prefix;
        cum_m[t * PER_THREAD + j] = lm[j] + m_prefix;
    }
    __syncthreads();
}

RTC_INLINE int fs_find_crossing(const u64* cum_m, u64 target, int limit, i32* sh_res)
{
    constexpr int PER_THREAD = FS_NB / FS_THREADS;
    int t = threadIdx.x;
    if (t == 0) *sh_res = limit;
    __syncthreads();
    RTC_UNROLL
    for (int j = 0; j < PER_THREAD; ++j)
    {
        int b = t * PER_THREAD + j;
        if (b >= limit) continue;
        u64 prev = b > 0 ? cum_m[b - 1] : 0u;
        if (prev <= target && cum_m[b] > target)
            rtc_sh_atomic_min_i32(sh_res, b);
    }
    __syncthreads();
    return *sh_res;
}

extern "C" __global__ __launch_bounds__(256)
void fs_select_rtc
(
    u8* __restrict__ hist,
    const int phase,
    const int filters,
    const int top_k,
    const float top_p,
    const float minp_log,
    const float inv_temp_filter
)
{
    (void) minp_log;
    (void) inv_temp_filter;
    constexpr int PER_THREAD = FS_NB / FS_THREADS;
    int row = blockIdx.x;
    int t = threadIdx.x;
    FSCtrl* ctrl = fs_hist_ctrl(hist, row);
    if (phase == 1 && ctrl->status == FS_ST_DONE) return;

    __shared__ u32 sh_c[FS_THREADS];
    __shared__ u64 sh_ms[FS_THREADS];
    __shared__ u32 cum_c[FS_NB];
    __shared__ u64 cum_m[FS_NB];
    __shared__ i32 sh_res;

    auto bound_min = [&](u32 b, u32 s)
    {
        if (b < ctrl->keep_b || (b == ctrl->keep_b && s < ctrl->keep_s))
        {
            ctrl->keep_b = b;
            ctrl->keep_s = s;
        }
    };
    auto bound_drop_crossing = [&](int b, int s)
    {
        if (s > 0)      bound_min((u32) b, (u32) (s - 1));
        else if (b > 0) bound_min((u32) (b - 1), (u32) (FS_NB - 1));
        else            bound_min(0u, 0u);
    };
    auto bound_include_crossing = [&](int b, int s, u32 n, u64 mass, u64 rem)
    {
        if (rem == 0u)
        {
            bound_drop_crossing(b, s);
            return;
        }
        bound_min((u32) b, (u32) s);
        double k = rtc_ceil_d((double) rem * (double) n / (double) mass);
        k = rtc_fmin_d(rtc_fmax_d(k, 1.0), (double) n);
        if (k < (double) n)
        {
            ctrl->part_b = (u32) b;
            ctrl->part_s = (u32) s;
            ctrl->part_bias = (float) rtc_log_d(k / (double) n);
        }
    };

    if (phase == 0)
    {
        if (t == 0)
        {
            ctrl->keep_b = FS_NB - 1;
            ctrl->keep_s = FS_NB - 1;
            ctrl->part_b = FS_NB;
            ctrl->part_s = 0u;
            ctrl->part_bias = 0.0f;
        }
        fs_scan_1024(fs_hist_count(hist, row, 0), fs_hist_mass(hist, row, 0), sh_c, sh_ms, cum_c, cum_m);
        u64 total = cum_m[FS_NB - 1];

        int b_k = FS_NB;
        if (filters & FS_F_TOPK)
        {
            if (t == 0) sh_res = FS_NB;
            __syncthreads();
            RTC_UNROLL
            for (int j = 0; j < PER_THREAD; ++j)
            {
                int b = t * PER_THREAD + j;
                u32 prev = b > 0 ? cum_c[b - 1] : 0u;
                if (prev < (u32) top_k && cum_c[b] >= (u32) top_k)
                    rtc_sh_atomic_min_i32(&sh_res, b);
            }
            __syncthreads();
            b_k = sh_res;
        }
        if (b_k < FS_NB)
        {
            if (t == 0)
            {
                ctrl->ref_bucket = (u32) b_k;
                ctrl->k_rem = (u32) top_k - (b_k > 0 ? cum_c[b_k - 1] : 0u);
                ctrl->status = FS_ST_REFINE_K;
            }
            return;
        }

        if (filters & FS_F_TOPP)
        {
            u64 target = (u64) ((double) top_p * (double) total);
            int b_p = fs_find_crossing(cum_m, target, FS_NB, &sh_res);
            if (b_p >= FS_NB - 1)
            {
                if (t == 0)
                {
                    if (b_p == FS_NB - 1) bound_drop_crossing(FS_NB - 1, 0);
                    ctrl->status = FS_ST_DONE;
                }
                return;
            }
            if (t == 0)
            {
                ctrl->ref_bucket = (u32) b_p;
                ctrl->target = target - (b_p > 0 ? cum_m[b_p - 1] : 0u);
                ctrl->status = FS_ST_REFINE_P;
            }
            return;
        }

        if (t == 0) ctrl->status = FS_ST_DONE;
        return;
    }

    u32 status = ctrl->status;
    int rb = (int) ctrl->ref_bucket;

    if (status == FS_ST_REFINE_K)
    {
        fs_scan_1024(fs_hist_count(hist, row, 1), fs_hist_mass(hist, row, 1), sh_c, sh_ms, cum_c, cum_m);

        u32 k_rem = ctrl->k_rem;
        if (t == 0) sh_res = FS_NB - 1;
        __syncthreads();
        RTC_UNROLL
        for (int j = 0; j < PER_THREAD; ++j)
        {
            int b = t * PER_THREAD + j;
            u32 prev = b > 0 ? cum_c[b - 1] : 0u;
            if (prev < k_rem && cum_c[b] >= k_rem)
                rtc_sh_atomic_min_i32(&sh_res, b);
        }
        __syncthreads();
        int s_k = sh_res;

        bool drop_tail = (rb == FS_NB - 1 && s_k == FS_NB - 1);
        u64 kept_mass_rb = drop_tail ? (s_k > 0 ? cum_m[s_k - 1] : 0u) : cum_m[s_k];
        if (t == 0)
        {
            if (drop_tail) bound_drop_crossing(rb, s_k);
            else bound_min((u32) rb, (u32) s_k);
        }

        if (!(filters & FS_F_TOPP))
        {
            if (t == 0) ctrl->status = FS_ST_DONE;
            return;
        }

        fs_scan_1024(fs_hist_count(hist, row, 0), fs_hist_mass(hist, row, 0), sh_c, sh_ms, cum_c, cum_m);
        u64 below = rb > 0 ? cum_m[rb - 1] : 0u;
        u64 z1 = below + kept_mass_rb;
        u64 target = (u64) ((double) top_p * (double) z1);

        int b_p = fs_find_crossing(cum_m, target, rb + 1, &sh_res);
        if (b_p >= rb)
        {
            if (t == 0)
            {
                u64 sub_target = target - below;
                const u64* g_mass1 = fs_hist_mass(hist, row, 1);
                const u32* g_cnt1 = fs_hist_count(hist, row, 1);
                u64 prev = 0u, acc = 0u;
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

        if (t == 0)
        {
            ctrl->ref_bucket = (u32) b_p;
            ctrl->target = target - (b_p > 0 ? cum_m[b_p - 1] : 0u);
            ctrl->status = FS_ST_REFINE_P;
        }
        __syncthreads();
        u64* g_mass1 = fs_hist_mass(hist, row, 1);
        u32* g_cnt1 = fs_hist_count(hist, row, 1);
        for (int b = t; b < FS_NB; b += FS_THREADS)
        {
            g_mass1[b] = 0u;
            g_cnt1[b] = 0u;
        }
        return;
    }

    if (status == FS_ST_REFINE_P)
    {
        fs_scan_1024(fs_hist_count(hist, row, 1), fs_hist_mass(hist, row, 1), sh_c, sh_ms, cum_c, cum_m);
        u64 sub_target = ctrl->target;
        int s_p = fs_find_crossing(cum_m, sub_target, FS_NB, &sh_res);
        if (t == 0)
        {
            if (s_p < FS_NB)
            {
                u64 prev_m = s_p > 0 ? cum_m[s_p - 1] : 0u;
                u32 prev_c = s_p > 0 ? cum_c[s_p - 1] : 0u;
                bound_include_crossing(rb, s_p, cum_c[s_p] - prev_c, cum_m[s_p] - prev_m, sub_target - prev_m);
            }
            ctrl->status = FS_ST_DONE;
        }
        return;
    }
}

// ============================================================================================
// KERNEL_KIND 4: fs_partial_argmax_rtc
// ============================================================================================

#elif KERNEL_KIND == 4

extern "C" __global__ __launch_bounds__(256)
void fs_partial_argmax_rtc
(
    const void* __restrict__ logits,
    const rtc_half* __restrict__ mask,
    const u32* __restrict__ bits,
    const float* __restrict__ ws_max,
    RtcValIdx* __restrict__ ws_vi,
    const u8* __restrict__ hist,
    const int dim,
    const int size,
    const int num_blocks,
    const int mask_per_row,
    const int bits_words,
    const float inv_temp,
    const float minp_log,
    const int filters,
    const float inv_temp_filter,
    const u32 random
)
{
    constexpr int MODE = K_MODE;
    int row = blockIdx.y;
    const u64 row_off = (u64) row * dim;
    const rtc_half* row_mask = mask ? mask + (mask_per_row ? (u64) row * dim : 0u) : nullptr;
    const u32* row_bits = bits ? bits + (mask_per_row ? (u64) row * bits_words : 0u) : nullptr;

    float threshold = -RTC_INF;
    if constexpr (MODE == 2)
    {
        if (filters & FS_F_NSIGMA)
        {
            threshold = ws_max[row * 2 + 1];
        }
        else
        {
            float m = -RTC_INF;
            for (int j = threadIdx.x; j < num_blocks; j += FS_THREADS)
                m = rtc_fmaxf(m, ws_max[row * num_blocks + j]);
            m = fs_block_reduce_max(m);
            __shared__ float sh_m;
            if (threadIdx.x == 0) sh_m = m;
            __syncthreads();
            threshold = sh_m + minp_log;
        }
    }

    float fs3_m = 0.0f, fs3_scale = 0.0f, fs3_pbias = 0.0f;
    u32 fs3_kb = 0u, fs3_ks = 0u, fs3_pb = FS_NB, fs3_ps = 0u;
    if constexpr (MODE == 3)
    {
        const FSCtrl* ctrl = fs_hist_ctrl((u8*) hist, row);
        fs3_m = ctrl->m;
        fs3_kb = ctrl->keep_b;
        fs3_ks = ctrl->keep_s;
        fs3_pb = ctrl->part_b;
        fs3_ps = ctrl->part_s;
        fs3_pbias = ctrl->part_bias;
        fs3_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;
        threshold = ctrl->threshold;
    }

    RtcValIdx best{-RTC_INF, FS_INT_MAX};
    for (int i = (int) blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_load_logit(logits, row_off + i);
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
            if constexpr (MODE == 3)
            {
                int b = 0, s = 0;
                if (x != fs3_m)
                {
                    if (x == -RTC_INF) continue;
                    fs_bin(x, fs3_m, fs3_scale, b, s);
                    if ((u32) b > fs3_kb || ((u32) b == fs3_kb && (u32) s > fs3_ks)) continue;
                }
                if ((u32) b == fs3_pb && (u32) s == fs3_ps) bias = fs3_pbias;
            }
            v = x * inv_temp + rtc_gumbel(rtc_philox_uniform1((u64) random, row_off + (u64) i)) + bias;
        }
        fs_amax_first(best, v, i);
    }

    best = fs_block_reduce_argmax_first(best);
    if (threadIdx.x == 0)
        ws_vi[row * num_blocks + blockIdx.x] = best;
}

// ============================================================================================
// KERNEL_KIND 5: fs_finalize_rtc
// ============================================================================================

#elif KERNEL_KIND == 5

extern "C" __global__ __launch_bounds__(128)
void fs_finalize_rtc
(
    const RtcValIdx* __restrict__ ws_vi,
    u64* __restrict__ out,
    const int num_blocks
)
{
    int row = blockIdx.x;

    RtcValIdx v = (int) threadIdx.x < num_blocks
        ? ws_vi[row * num_blocks + threadIdx.x]
        : RtcValIdx{-RTC_INF, FS_INT_MAX};

    __shared__ RtcValIdx shared[FS_MAX_BLOCKS / 32];
    int lane_id = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    v = fs_warp_reduce_argmax_first(v);
    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();
    if (warp_id == 0)
    {
        v = lane_id < (FS_MAX_BLOCKS / 32) ? shared[lane_id] : RtcValIdx{-RTC_INF, FS_INT_MAX};
        v = fs_warp_reduce_argmax_first(v);
        if (lane_id == 0)
            out[row] = v.idx == FS_INT_MAX ? 0u : (u64) v.idx;
    }
}

// ============================================================================================
// KERNEL_KIND 6: fs_partial_norm_rtc
// ============================================================================================

#elif KERNEL_KIND == 6

extern "C" __global__ __launch_bounds__(256)
void fs_partial_norm_rtc
(
    const void* __restrict__ logits,
    const rtc_half* __restrict__ mask,
    const u32* __restrict__ bits,
    const float* __restrict__ ws_max,
    float* __restrict__ ws_sum,
    const u8* __restrict__ hist,
    const int dim,
    const int size,
    const int num_blocks,
    const int mask_per_row,
    const int bits_words,
    const float inv_temp,
    const float minp_log,
    const int filters,
    const float inv_temp_filter
)
{
    constexpr int MODE = K_MODE;
    int row = blockIdx.y;
    const u64 row_off = (u64) row * dim;
    const rtc_half* row_mask = mask ? mask + (mask_per_row ? (u64) row * dim : 0u) : nullptr;
    const u32* row_bits = bits ? bits + (mask_per_row ? (u64) row * bits_words : 0u) : nullptr;

    float m = -RTC_INF;
    float threshold = -RTC_INF;
    float fs3_m = 0.0f, fs3_scale = 0.0f, fs3_pbias = 0.0f;
    u32 fs3_kb = 0u, fs3_ks = 0u, fs3_pb = FS_NB, fs3_ps = 0u;

    if constexpr (MODE == 3)
    {
        const FSCtrl* ctrl = fs_hist_ctrl((u8*) hist, row);
        m = fs3_m = ctrl->m;
        fs3_kb = ctrl->keep_b;
        fs3_ks = ctrl->keep_s;
        fs3_pb = ctrl->part_b;
        fs3_ps = ctrl->part_s;
        fs3_pbias = ctrl->part_bias;
        fs3_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;
        threshold = ctrl->threshold;
    }
    else if (MODE == 2 && (filters & FS_F_NSIGMA))
    {
        m = ws_max[row * 2 + 0];
        threshold = ws_max[row * 2 + 1];
    }
    else
    {
        for (int j = threadIdx.x; j < num_blocks; j += FS_THREADS)
            m = rtc_fmaxf(m, ws_max[row * num_blocks + j]);
        m = fs_block_reduce_max(m);
        __shared__ float sh_m;
        if (threadIdx.x == 0) sh_m = m;
        __syncthreads();
        m = sh_m;
        if constexpr (MODE == 2)
            threshold = m + minp_log;
    }

    float acc = 0.0f;
    if (m != -RTC_INF)
    {
        for (int i = (int) blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
        {
            float x = fs_mask(fs_load_logit(logits, row_off + i), row_mask, row_bits, i);
            float bias = 0.0f;
            if (fs_eval_kept<MODE>(x, threshold, fs3_m, fs3_scale, fs3_pbias, fs3_kb, fs3_ks, fs3_pb, fs3_ps, bias))
                acc += expf((x - m) * inv_temp + bias);
        }
    }
    acc = rtc_block_reduce_sum_f(acc, FS_THREADS);
    if (threadIdx.x == 0)
        ws_sum[row * num_blocks + blockIdx.x] = acc;
}

// ============================================================================================
// KERNEL_KIND 7: fs_rejection_decide_rtc
// ============================================================================================

#elif KERNEL_KIND == 7

extern "C" __global__ __launch_bounds__(256)
void fs_rejection_decide_rtc
(
    const void* __restrict__ logits,
    const rtc_half* __restrict__ mask,
    const u32* __restrict__ bits,
    const float* __restrict__ ws_max,
    const float* __restrict__ ws_sum,
    const u8* __restrict__ hist,
    const i64* __restrict__ draft_ids,
    const i64* __restrict__ draft_cands,
    const float* __restrict__ draft_probs,
    u64* __restrict__ out,
    FSRejCtrl* __restrict__ ctrl_rej,
    const int W,
    const int n_draft,
    const int K,
    const int dim,
    const int size,
    const int num_blocks,
    const int mask_per_row,
    const int bits_words,
    const float inv_temp,
    const float minp_log,
    const int filters,
    const float inv_temp_filter,
    const u32 random
)
{
    constexpr int MODE = K_MODE;
    if (threadIdx.x != 0) return;

    auto row_params = [&](int r, float& m, float& threshold, double& Z,
                          float& fs3_m, float& fs3_scale, float& fs3_pbias,
                          u32& fs3_kb, u32& fs3_ks, u32& fs3_pb, u32& fs3_ps)
    {
        threshold = -RTC_INF;
        fs3_m = 0.0f; fs3_scale = 0.0f; fs3_pbias = 0.0f;
        fs3_kb = 0u; fs3_ks = 0u; fs3_pb = FS_NB; fs3_ps = 0u;
        if constexpr (MODE == 3)
        {
            const FSCtrl* c = fs_hist_ctrl((u8*) hist, r);
            m = fs3_m = c->m;
            fs3_kb = c->keep_b;
            fs3_ks = c->keep_s;
            fs3_pb = c->part_b;
            fs3_ps = c->part_s;
            fs3_pbias = c->part_bias;
            fs3_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;
            threshold = c->threshold;
        }
        else if (MODE == 2 && (filters & FS_F_NSIGMA))
        {
            m = ws_max[r * 2 + 0];
            threshold = ws_max[r * 2 + 1];
        }
        else
        {
            m = -RTC_INF;
            for (int j = 0; j < num_blocks; ++j)
                m = rtc_fmaxf(m, ws_max[r * num_blocks + j]);
            if constexpr (MODE == 2)
                threshold = m + minp_log;
        }
        Z = 0.0;
        for (int j = 0; j < num_blocks; ++j)
            Z += (double) ws_sum[r * num_blocks + j];
    };

    auto eval_prob = [&](int r, i64 tok, float m, float threshold, double Z,
                         float fs3_m, float fs3_scale, float fs3_pbias,
                         u32 fs3_kb, u32 fs3_ks, u32 fs3_pb, u32 fs3_ps) -> double
    {
        if (tok < 0 || tok >= size || m == -RTC_INF || Z <= 0.0) return 0.0;
        const rtc_half* row_mask = mask ? mask + (mask_per_row ? (u64) r * dim : 0u) : nullptr;
        const u32* row_bits = bits ? bits + (mask_per_row ? (u64) r * bits_words : 0u) : nullptr;
        float x = fs_mask(fs_load_logit(logits, (u64) r * dim + (u64) tok), row_mask, row_bits, (int) tok);
        float bias = 0.0f;
        if (!fs_eval_kept<MODE>(x, threshold, fs3_m, fs3_scale, fs3_pbias, fs3_kb, fs3_ks, fs3_pb, fs3_ps, bias))
            return 0.0;
        return rtc_exp_d((double) ((x - m) * inv_temp + bias)) / Z;
    };

    int rej_row = n_draft;
    float r_m = -RTC_INF, r_thresh = -RTC_INF;
    double r_Z = 0.0;
    float r_fs3_m = 0.0f, r_fs3_scale = 0.0f, r_fs3_pbias = 0.0f;
    u32 r_kb = 0u, r_ks = 0u, r_pb = FS_NB, r_ps = 0u;

    for (int r = 0; r < n_draft; ++r)
    {
        row_params(r, r_m, r_thresh, r_Z, r_fs3_m, r_fs3_scale, r_fs3_pbias, r_kb, r_ks, r_pb, r_ps);
        i64 tok = draft_ids[r];
        double p_x = eval_prob(r, tok, r_m, r_thresh, r_Z, r_fs3_m, r_fs3_scale, r_fs3_pbias, r_kb, r_ks, r_pb, r_ps);

        double q_x = 0.0;
        const i64* c_row = draft_cands + (u64) r * K;
        const float* q_row = draft_probs + (u64) r * K;
        for (int c = 0; c < K; ++c)
            if (c_row[c] == tok) q_x += (double) q_row[c];

        double u = (double) rtc_philox_uniform1((u64) random, (u64) r);
        bool accept = (q_x > 0.0) && (p_x >= q_x || u * q_x < p_x);
        if (!accept)
        {
            rej_row = r;
            break;
        }
    }

    out[0] = (u64) rej_row;

    if (rej_row >= W)
    {
        out[1] = (u64) draft_ids[0];
        ctrl_rej->skip_sample = 1;
        ctrl_rej->rej_row = 0;
        ctrl_rej->k_res = 0;
        ctrl_rej->m = -RTC_INF;
        return;
    }

    ctrl_rej->skip_sample = 0;
    ctrl_rej->rej_row = rej_row;

    if (rej_row == n_draft)
    {
        row_params(rej_row, r_m, r_thresh, r_Z, r_fs3_m, r_fs3_scale, r_fs3_pbias, r_kb, r_ks, r_pb, r_ps);
        ctrl_rej->m = r_m;
        ctrl_rej->threshold = r_thresh;
        ctrl_rej->k_res = 0;
        return;
    }

    ctrl_rej->m = r_m;
    ctrl_rej->threshold = r_thresh;
    const i64* c_row = draft_cands + (u64) rej_row * K;
    const float* q_row = draft_probs + (u64) rej_row * K;
    int k_res = 0;
    int u_ids[FS_MAX_REJ_K];
    double u_q[FS_MAX_REJ_K];

    for (int c = 0; c < K; ++c)
    {
        i64 id = c_row[c];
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
        double p_u = eval_prob(rej_row, (i64) u_ids[u], r_m, r_thresh, r_Z,
                               r_fs3_m, r_fs3_scale, r_fs3_pbias, r_kb, r_ks, r_pb, r_ps);
        min_pq_sum += rtc_fmin_d(p_u, u_q[u]);
        ctrl_rej->res_ids[u] = u_ids[u];
        if (p_u > u_q[u])
            ctrl_rej->res_deltas[u] = (float) rtc_log_d(1.0 - u_q[u] / p_u);
        else
            ctrl_rej->res_deltas[u] = -RTC_INF;
    }

    if (r_Z <= 0.0 || 1.0 - min_pq_sum < 1e-7)
        k_res = 0;
    ctrl_rej->k_res = k_res;
}

// ============================================================================================
// KERNEL_KIND 8: fs_partial_argmax_residual_rtc
// ============================================================================================

#elif KERNEL_KIND == 8

extern "C" __global__ __launch_bounds__(256)
void fs_partial_argmax_residual_rtc
(
    const void* __restrict__ logits,
    const rtc_half* __restrict__ mask,
    const u32* __restrict__ bits,
    RtcValIdx* __restrict__ ws_vi,
    const u8* __restrict__ hist,
    const FSRejCtrl* __restrict__ ctrl_rej,
    const int dim,
    const int size,
    const int num_blocks,
    const int mask_per_row,
    const int bits_words,
    const float inv_temp,
    const float minp_log,
    const int filters,
    const float inv_temp_filter,
    const u32 random
)
{
    constexpr int MODE = K_MODE;
    if (ctrl_rej->skip_sample) return;

    const int row = ctrl_rej->rej_row;
    const int k_res = ctrl_rej->k_res;
    const float m = ctrl_rej->m;

    __shared__ u32 bloom[128];
    __shared__ i32 sh_ids[FS_MAX_REJ_K];
    __shared__ float sh_deltas[FS_MAX_REJ_K];

    if (threadIdx.x < 128) bloom[threadIdx.x] = 0u;
    if ((int) threadIdx.x < k_res)
    {
        sh_ids[threadIdx.x] = ctrl_rej->res_ids[threadIdx.x];
        sh_deltas[threadIdx.x] = ctrl_rej->res_deltas[threadIdx.x];
    }
    __syncthreads();
    if ((int) threadIdx.x < k_res)
    {
        int id = sh_ids[threadIdx.x];
        atomicOr(&bloom[(id >> 5) & 127], 1u << (id & 31));
    }
    __syncthreads();

    const u64 row_off = (u64) row * dim;
    const rtc_half* row_mask = mask ? mask + (mask_per_row ? (u64) row * dim : 0u) : nullptr;
    const u32* row_bits = bits ? bits + (mask_per_row ? (u64) row * bits_words : 0u) : nullptr;

    float threshold = -RTC_INF;
    float fs3_m = 0.0f, fs3_scale = 0.0f, fs3_pbias = 0.0f;
    u32 fs3_kb = 0u, fs3_ks = 0u, fs3_pb = FS_NB, fs3_ps = 0u;

    if constexpr (MODE == 2)
    {
        threshold = ctrl_rej->threshold;
    }
    else if constexpr (MODE == 3)
    {
        const FSCtrl* ctrl = fs_hist_ctrl((u8*) hist, row);
        fs3_m = ctrl->m;
        fs3_kb = ctrl->keep_b;
        fs3_ks = ctrl->keep_s;
        fs3_pb = ctrl->part_b;
        fs3_ps = ctrl->part_s;
        fs3_pbias = ctrl->part_bias;
        fs3_scale = (float) FS_NB / FS_HIST_RANGE * inv_temp_filter;
        threshold = ctrl->threshold;
    }

    const u32 g_seed = random ^ 0x9E3779B9u;
    RtcValIdx best{-RTC_INF, FS_INT_MAX};
    for (int i = (int) blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += num_blocks * FS_THREADS)
    {
        float x = fs_mask(fs_load_logit(logits, row_off + i), row_mask, row_bits, i);
        float bias = 0.0f;
        if (!fs_eval_kept<MODE>(x, threshold, fs3_m, fs3_scale, fs3_pbias, fs3_kb, fs3_ks, fs3_pb, fs3_ps, bias))
            continue;

        float delta = 0.0f;
        if (k_res > 0 && ((bloom[(i >> 5) & 127] >> (i & 31)) & 1u))
        {
            for (int c = 0; c < k_res; ++c)
                if (sh_ids[c] == i) { delta = sh_deltas[c]; break; }
            if (delta == -RTC_INF) continue;
        }

        float v = (x - m) * inv_temp + rtc_gumbel(rtc_philox_uniform1((u64) g_seed, row_off + (u64) i)) + bias + delta;
        fs_amax_first(best, v, i);
    }

    best = fs_block_reduce_argmax_first(best);
    if (threadIdx.x == 0)
        ws_vi[blockIdx.x] = best;
}

// ============================================================================================
// KERNEL_KIND 9: fs_finalize_residual_rtc
// ============================================================================================

#elif KERNEL_KIND == 9

extern "C" __global__ __launch_bounds__(128)
void fs_finalize_residual_rtc
(
    const RtcValIdx* __restrict__ ws_vi,
    const FSRejCtrl* __restrict__ ctrl_rej,
    u64* __restrict__ out,
    const int num_blocks
)
{
    if (ctrl_rej->skip_sample) return;

    RtcValIdx v = (int) threadIdx.x < num_blocks
        ? ws_vi[threadIdx.x]
        : RtcValIdx{-RTC_INF, FS_INT_MAX};

    __shared__ RtcValIdx shared[FS_MAX_BLOCKS / 32];
    int lane_id = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    v = fs_warp_reduce_argmax_first(v);
    if (lane_id == 0) shared[warp_id] = v;
    __syncthreads();
    if (warp_id == 0)
    {
        v = lane_id < (FS_MAX_BLOCKS / 32) ? shared[lane_id] : RtcValIdx{-RTC_INF, FS_INT_MAX};
        v = fs_warp_reduce_argmax_first(v);
        if (lane_id == 0)
            out[1] = v.idx == FS_INT_MAX ? 0u : (u64) v.idx;
    }
}

// ============================================================================================
// KERNEL_KIND 10: apply_logit_bitmask_rtc
// ============================================================================================

#elif KERNEL_KIND == 10

extern "C" __global__ __launch_bounds__(256)
void apply_logit_bitmask_rtc
(
    const void* __restrict__ in,
    void* __restrict__ out,
    const u32* __restrict__ bits,
    const int dim,
    const int bits_per_row,
    const int bits_words
)
{
    int row = blockIdx.y;
    const u64 row_off = (u64) row * dim;
    const u32* row_bits = bits + (bits_per_row ? (u64) row * bits_words : 0u);

    int nbits = bits_words * 32;
    for (int i = (int) blockIdx.x * FS_THREADS + threadIdx.x; i < dim; i += (int) gridDim.x * FS_THREADS)
    {
        bool keep = i < nbits && ((row_bits[i >> 5] >> (i & 31)) & 1u);
        float val = keep ? fs_load_logit(in, row_off + i) : -RTC_INF;
#if K_FP16
        ((rtc_half*) out)[row_off + i] = rtc_f_to_h(val);
#else
        ((float*) out)[row_off + i] = val;
#endif
    }
}

// ============================================================================================
// KERNEL_KIND 11: draft_topk_sample_rtc
// ============================================================================================

#elif KERNEL_KIND == 11

extern "C" __global__ __launch_bounds__(32)
void draft_topk_sample_rtc
(
    const float* __restrict__ unary,
    const i64* __restrict__ cands,
    const float* __restrict__ inv_temp,
    const float* __restrict__ minp_log,
    i64* __restrict__ out_ids,
    float* __restrict__ out_conf,
    float* __restrict__ out_probs,
    i64* __restrict__ out_idx,
    const int rows,
    const int K,
    const int total,
    const u32 seed
)
{
    int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= total) return;

    int b = idx / rows;
    const float* u_row = unary + (u64) idx * K;
    const i64* c_row = cands + (u64) idx * K;
    float* p_row = out_probs + (u64) idx * K;

    float u[FS_MAX_REJ_K];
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
        const float thresh = mp < 0.0f ? (max_u + mp) : -RTC_INF;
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

            float rnd = rtc_philox_uniform1((u64) seed, (u64) idx);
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
    // Of the best candidate, drawn or not: a block cut by the score of the token drawn would favor high scores
    out_conf[idx] = max_u;
    out_idx[idx] = best;
}

// ============================================================================================
// KERNEL_KIND 12..13: Top-n-sigma parallel stats (Chan's algorithm in double)
// ============================================================================================

#elif KERNEL_KIND == 12 || KERNEL_KIND == 13

RTC_INLINE double fs_shfl_down_d(double v, int offset)
{
    union { double d; u32 u[2]; } x;
    x.d = v;
    x.u[0] = rtc_shfl_down(x.u[0], offset);
    x.u[1] = rtc_shfl_down(x.u[1], offset);
    return x.d;
}

RTC_INLINE FSStats fs_stats_combine(FSStats a, FSStats b)
{
    if (b.cnt == 0u) return a;
    if (a.cnt == 0u) return b;
    u32 n = a.cnt + b.cnt;
    double d = b.mean - a.mean;
    double nb_n = (double) b.cnt / (double) n;
    FSStats out;
    out.m = rtc_fmaxf(a.m, b.m);
    out.cnt = n;
    out.mean = a.mean + d * nb_n;
    out.m2 = a.m2 + b.m2 + d * d * (double) a.cnt * nb_n;
    return out;
}

RTC_INLINE FSStats fs_warp_reduce_stats(FSStats v)
{
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        FSStats o;
        o.mean = fs_shfl_down_d(v.mean, offset);
        o.m2   = fs_shfl_down_d(v.m2, offset);
        o.m    = rtc_shfl_down(v.m, offset);
        o.cnt  = rtc_shfl_down(v.cnt, offset);
        v = fs_stats_combine(v, o);
    }
    return v;
}

#if KERNEL_KIND == 12

extern "C" __global__ __launch_bounds__(256)
void fs_partial_stats_rtc
(
    const void* __restrict__ logits,
    const rtc_half* __restrict__ mask,
    const u32* __restrict__ bits,
    FSStats* __restrict__ ws_stats,
    const int dim,
    const int size,
    const int stats_blocks,
    const int mask_per_row,
    const int bits_words
)
{
    int row = blockIdx.y;
    const u64 row_off = (u64) row * dim;
    const rtc_half* row_mask = mask ? mask + (mask_per_row ? (u64) row * dim : 0u) : nullptr;
    const u32* row_bits = bits ? bits + (mask_per_row ? (u64) row * bits_words : 0u) : nullptr;

    float m = -RTC_INF;
    u32 cnt = 0u;
    double x0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;

    for (int i = (int) blockIdx.x * FS_THREADS + threadIdx.x; i < size; i += stats_blocks * FS_THREADS)
    {
        float x = fs_load_logit(logits, row_off + i);
        x = fs_mask(x, row_mask, row_bits, i);
        if ((__float_as_uint(x) & 0x7f800000u) != 0x7f800000u)
        {
            if (cnt == 0u)
            {
                x0 = (double) x;
                m = x;
                cnt = 1u;
            }
            else
            {
                m = rtc_fmaxf(m, x);
                double d = (double) x - x0;
                s1 += d;
                s2 += d * d;
                cnt += 1u;
            }
        }
    }

    FSStats st;
    st.m = m;
    st.cnt = cnt;
    if (cnt > 0u)
    {
        double inv_n = 1.0 / (double) cnt;
        st.mean = x0 + s1 * inv_n;
        double m2 = s2 - s1 * s1 * inv_n;
        st.m2 = m2 > 0.0 ? m2 : 0.0;
    }
    else
    {
        st.mean = 0.0;
        st.m2 = 0.0;
    }

    __shared__ FSStats shared[FS_THREADS / 32];
    int lane_id = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    st = fs_warp_reduce_stats(st);
    if (lane_id == 0) shared[warp_id] = st;
    __syncthreads();

    if (warp_id == 0)
    {
        st = lane_id < (FS_THREADS / 32) ? shared[lane_id] : FSStats{0.0, 0.0, -RTC_INF, 0u};
        st = fs_warp_reduce_stats(st);
        if (lane_id == 0)
            ws_stats[row * FS_STATS_MAX_BLOCKS + blockIdx.x] = st;
    }
}

#else // KERNEL_KIND == 13

extern "C" __global__ __launch_bounds__(32)
void fs_stats_reduce_rtc
(
    const FSStats* __restrict__ ws_stats,
    float* __restrict__ ws_max,
    const int stats_blocks,
    const int filters,
    const float minp_log,
    const float n_sigma
)
{
    int row = (int) blockIdx.x;
    int lane = (int) threadIdx.x;

    FSStats st = lane < stats_blocks
        ? ws_stats[row * FS_STATS_MAX_BLOCKS + lane]
        : FSStats{0.0, 0.0, -RTC_INF, 0u};

    st = fs_warp_reduce_stats(st);
    if (lane == 0)
    {
        float thresh = -RTC_INF;
        if (st.cnt > 0u)
        {
            double var = st.m2 / (double) st.cnt;
            thresh = (float) ((double) st.m - (double) n_sigma * rtc_sqrt_d(var));
        }
        if ((filters & FS_F_MINP) && st.m != -RTC_INF)
            thresh = rtc_fmaxf(thresh, st.m + minp_log);
        ws_max[row * 2 + 0] = st.m;
        ws_max[row * 2 + 1] = thresh;
    }
}

#endif

#else
    #error "Invalid KERNEL_KIND"
#endif
