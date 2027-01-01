// Runtime-compiled (NVRTC / hipRTC) generator cache, penalty, and basic/gumbel sampling kernels.
// Replaces generator/{cache,dry,rep_pen,gumbel,sampling_basic,sampling_extra}.cu.
//
// Selected via -DKERNEL_KIND=<0..14>:
//   0:  cache_rotate_rtc              (K_ELEM_BYTES in {1, 2, 4, 8, 16})
//   1:  dspark_write_rows_rtc
//   2:  paged_kv_update_vec8_rtc
//   3:  dry_penalty_rtc               (K_FP16 in {0, 1})
//   4:  apply_rep_pens_rtc            (K_FP16 in {0, 1})
//   5:  apply_pres_freq_pens_rtc      (K_FP16 in {0, 1})
//   6:  gumbel_noise_f16_rtc
//   7:  gumbel_noise_f32_rtc
//   8:  gumbel_noise_log_rtc
//   9:  argmax_sample_rtc
//   10: gumbel_sample_rtc
//   11: adaptivep_gumbel_noise_f32_rtc
//   12: top_n_sigma_rtc               (K_FP16 in {0, 1})
//   13: paged_kv_compact_rtc
//   14: curand_tape_uniforms_rtc

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_philox.cuh"

#ifndef KERNEL_KIND
    #error "KERNEL_KIND must be defined"
#endif

// ============================================================================================
// KERNEL_KIND 0..2: Generator cache utilities (cache_rotate, dspark_write_rows, paged_kv_update)
// ============================================================================================

#if KERNEL_KIND == 0

static constexpr int CR_THREADS = 512;

template <typename T>
RTC_INLINE void cache_rotate_body
(
    u8* __restrict__ cache,
    const i32* __restrict__ order,
    u8* __restrict__ temp,
    const u64 page_size,
    const u64 rotate_len
)
{
    constexpr u64 W = sizeof(T);
    u64 block_size = RTC_CEIL_DIV(RTC_CEIL_DIV(page_size, (u64) gridDim.x), W) * W;
    u64 block_beg = (u64) blockIdx.x * block_size;
    u64 block_end = RTC_MIN(block_beg + block_size, page_size);
    if (block_end <= block_beg) return;
    block_size = block_end - block_beg;

    for (u64 i = 0; i < rotate_len; ++i)
    {
        i64 a = (i64) order[2 * i];
        i64 b = (i64) order[2 * i + 1];
        u8* dst = (a >= 0 ? cache + page_size * (u64) a : temp) + block_beg;
        u8* src = (b >= 0 ? cache + page_size * (u64) b : temp) + block_beg;
        for (u64 offset = (u64) threadIdx.x * W; offset < block_size; offset += (u64) CR_THREADS * W)
            *((T*) (dst + offset)) = *((const T*) (src + offset));
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(512)
void cache_rotate_rtc
(
    u8* __restrict__ cache,
    const i32* __restrict__ order,
    u8* __restrict__ temp,
    const u64 page_size,
    const u64 rotate_len
)
{
#if K_ELEM_BYTES == 16
    cache_rotate_body<uint4>(cache, order, temp, page_size, rotate_len);
#elif K_ELEM_BYTES == 8
    cache_rotate_body<uint2>(cache, order, temp, page_size, rotate_len);
#elif K_ELEM_BYTES == 4
    cache_rotate_body<u32>(cache, order, temp, page_size, rotate_len);
#elif K_ELEM_BYTES == 2
    cache_rotate_body<u16>(cache, order, temp, page_size, rotate_len);
#else
    cache_rotate_body<u8>(cache, order, temp, page_size, rotate_len);
#endif
}

#elif KERNEL_KIND == 1

static constexpr int GEN_PAGE_SIZE = 256;

extern "C" __global__ __launch_bounds__(256)
void dspark_write_rows_rtc
(
    const rtc_half* __restrict__ rows,
    rtc_half* __restrict__ kv,
    const i32* __restrict__ block_table,
    const i32* __restrict__ seqlens,
    const int s,
    const int w,
    const int npr
)
{
    int b = blockIdx.y;
    i64 i = (i64) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (i64) s * w) return;
    int r = (int) (i / w);
    int c = (int) (i % w);
    int pos = seqlens[b] + r;
    int page = block_table[b * npr + pos / GEN_PAGE_SIZE];
    kv[((i64) page * GEN_PAGE_SIZE + pos % GEN_PAGE_SIZE) * w + c] =
        rows[((i64) b * s + r) * w + c];
}

#elif KERNEL_KIND == 2

static constexpr int GEN_PAGE_SIZE = 256;

extern "C" __global__ __launch_bounds__(256)
void paged_kv_update_vec8_rtc
(
    const rtc_half* __restrict__ k,
    const rtc_half* __restrict__ v,
    rtc_half* __restrict__ k_cache,
    rtc_half* __restrict__ v_cache,
    const i32* __restrict__ block_table,
    const i32* __restrict__ cache_seqlens,
    int B,
    int S,
    int H,
    int D,
    int max_blocks_per_seq,
    i64 total_vecs
)
{
    (void) B;
    const i64 vecs_per_row = (i64) D >> 3;
    const i64 stride = (i64) blockDim.x * (i64) gridDim.x;

    for (i64 linear = (i64) blockIdx.x * blockDim.x + threadIdx.x; linear < total_vecs; linear += stride)
    {
        const i64 vec_id = linear % vecs_per_row;
        const i64 tmp0 = linear / vecs_per_row;
        const i64 h = tmp0 % H;
        const i64 tmp1 = tmp0 / H;
        const i64 s = tmp1 % S;
        const i64 b = tmp1 / S;

        const i64 logical_pos = (i64) cache_seqlens[b] + s;
        const i64 logical_block = logical_pos >> 8;
        const i64 page_offset = logical_pos & (GEN_PAGE_SIZE - 1);
        const i64 phys_block = (i64) block_table[b * max_blocks_per_seq + logical_block];

        const i64 src_elem = (((b * S + s) * H + h) * D) + (vec_id << 3);
        const i64 dst_elem = (((phys_block * GEN_PAGE_SIZE + page_offset) * H + h) * D) + (vec_id << 3);

        *((uint4*) (k_cache + dst_elem)) = *((const uint4*) (k + src_elem));
        *((uint4*) (v_cache + dst_elem)) = *((const uint4*) (v + src_elem));
    }
}

// ============================================================================================
// KERNEL_KIND 3: dry_penalty_rtc
// ============================================================================================

#elif KERNEL_KIND == 3

static constexpr int DRY_THREADS = 1024;

// Exact integer exponentiation in double when pow(double, double) is unavailable on hipRTC;
// on CUDA uses native pow(double, double) for bit-exact libdevice parity.
RTC_INLINE double rtc_pow_di(double base, int e)
{
#if RTC_ROCM
    double res = 1.0;
    double b = base;
    int p = e;
    while (p > 0)
    {
        if (p & 1) res *= b;
        b *= b;
        p >>= 1;
    }
    return res;
#else
    return pow(base, (double) e);
#endif
}

extern "C" __global__ __launch_bounds__(1024)
void dry_penalty_rtc
(
    const void* __restrict__ in_logits,
    float* __restrict__ out_logits,
    const i64* __restrict__ past_ids,
    const int past_len,
    const u8* __restrict__ breakers,
    i32* __restrict__ workspace,
    i32* __restrict__ counters,
    const int dim,
    const float multiplier,
    const float base,
    const int allowed_length,
    const int range,
    const int max_exponent,
    const int match_cap
)
{
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int m = range > 0 ? RTC_MIN(past_len, range) : past_len;
    const i64* window = past_ids + (u64) row * past_len + (past_len - m);
    #define DRY_R(j) (window[m - 1 - (j)])
    i32* lmax = workspace + (u64) row * dim;

    __shared__ i32 s_rep_limit;
    __shared__ int s_last;

    if (m > allowed_length)
    {
        if (tid == 0) s_rep_limit = m;
        __syncthreads();
        if (breakers)
        {
            i32 local = m;
            for (int j = tid; j < m; j += DRY_THREADS)
            {
                i64 t = DRY_R(j);
                if (t >= 0 && t < dim && breakers[t]) { local = j; break; }
            }
            if (local < m) rtc_sh_atomic_min_i32(&s_rep_limit, local);
        }
        __syncthreads();
        const int rep_limit = s_rep_limit;

        if (rep_limit >= allowed_length)
        {
            int cap = max_exponent > 0 ? allowed_length + max_exponent : match_cap;
            cap = RTC_MIN(cap, rep_limit);
            const int stride = (int) gridDim.x * DRY_THREADS;
            for (int k = 1 + (int) blockIdx.x * DRY_THREADS + tid; k < m; k += stride)
            {
                int len = 0;
                const int lim = RTC_MIN(cap, m - k);
                while (len < lim && DRY_R(len) == DRY_R(len + k)) ++len;
                if (len >= allowed_length)
                {
                    i64 follower = DRY_R(k - 1);
                    if (follower >= 0 && follower < dim)
                        rtc_atomic_max_i32(lmax + follower, len);
                }
            }
        }
    }

    rtc_threadfence();
    __syncthreads();
    if (tid == 0)
    {
        i32 prev = rtc_atomic_add_acq_rel_i32(counters + row, 1);
        s_last = (prev + 1 == (i32) gridDim.x - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    rtc_threadfence();

    const u64 row_off = (u64) row * dim;
    for (int v = tid; v < dim; v += DRY_THREADS)
    {
        int len = lmax[v];
        float x;
#if K_FP16
        x = rtc_h_to_f(((const rtc_half*) in_logits)[row_off + v]);
#else
        x = ((const float*) in_logits)[row_off + v];
#endif
        if (len >= allowed_length && !(breakers && breakers[v]))
        {
            int e = len - allowed_length;
            if (max_exponent > 0) e = RTC_MIN(e, max_exponent);
            double pen = (double) multiplier * rtc_pow_di((double) base, e);
            x -= (float) pen;
        }
        out_logits[row_off + v] = x;
    }
    #undef DRY_R
}

// ============================================================================================
// KERNEL_KIND 4 & 5: Repetition, presence, and frequency penalties
// ============================================================================================

#elif KERNEL_KIND == 4 || KERNEL_KIND == 5

static constexpr int RP_VOCAB_SPAN = 4096;
static constexpr int RP_THREADS    = 1024;

RTC_INLINE float rtc_sh_atomic_max_f(float* addr, float val)
{
    u32 bits = (u32) rtc_float_as_int(val);
    u32 old = (val >= 0.0f)
        ? rtc_sh_atomic_max_u32((u32*) addr, bits)
        : rtc_sh_atomic_min_u32((u32*) addr, bits);
    return rtc_int_as_float((i32) old);
}

RTC_INLINE float rp_clamp01(float x)
{
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

#if KERNEL_KIND == 4

extern "C" __global__ __launch_bounds__(1024)
void apply_rep_pens_rtc
(
    const void* __restrict__ in_logits,
    float* __restrict__ out_logits,
    const u64* __restrict__ past_ids,
    const int past_len,
    const int vocab_size,
    const float rep_p,
    const int sustain_range,
    const int decay_range
)
{
    int range_min = (int) blockIdx.x * RP_VOCAB_SPAN;
    int range_max = RTC_MIN(range_min + RP_VOCAB_SPAN, vocab_size);

    __shared__ float factors[RP_VOCAB_SPAN];
    for (int i = threadIdx.x; i < RP_VOCAB_SPAN; i += RP_THREADS)
        factors[i] = 0.0f;
    __syncthreads();

    for (int i = threadIdx.x; i < past_len; i += RP_THREADS)
    {
        if (i < past_len - sustain_range - decay_range)
            continue;

        int tid = (int) past_ids[i];
        if (tid < range_min || tid >= range_max)
            continue;

        int dist = past_len - i;
        if (dist <= sustain_range)
            factors[tid - range_min] = 1.0f;
        else
        {
            float factor = decay_range > 0 ? 1.0f - ((float) dist - (float) sustain_range) / (float) decay_range : 1.0f;
            factor = rp_clamp01(factor);
            rtc_sh_atomic_max_f(factors + tid - range_min, factor);
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < RP_VOCAB_SPAN; i += RP_THREADS)
    {
        if (i + range_min >= vocab_size)
            break;

        float v;
#if K_FP16
        v = rtc_h_to_f(((const rtc_half*) in_logits)[i + range_min]);
#else
        v = ((const float*) in_logits)[i + range_min];
#endif

        float w = v > 0.0f ? (v / rep_p) : (v * rep_p);
        float f = factors[i] + 1e-30f;
        float f1 = (1.0f - f) + 1e-30f;
        out_logits[i + range_min] = v * f1 + w * f;
    }
}

#else // KERNEL_KIND == 5

extern "C" __global__ __launch_bounds__(1024)
void apply_pres_freq_pens_rtc
(
    const void* __restrict__ in_logits,
    float* __restrict__ out_logits,
    const u64* __restrict__ past_ids,
    const int past_len,
    const int vocab_size,
    const float pres_p,
    const float freq_p,
    const int sustain_range,
    const int decay_range
)
{
    int range_min = (int) blockIdx.x * RP_VOCAB_SPAN;
    int range_max = RTC_MIN(range_min + RP_VOCAB_SPAN, vocab_size);

    __shared__ float frequency[RP_VOCAB_SPAN];
    __shared__ float presence[RP_VOCAB_SPAN];
    for (int i = threadIdx.x; i < RP_VOCAB_SPAN; i += RP_THREADS)
    {
        frequency[i] = 0.0f;
        presence[i] = 0.0f;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < past_len; i += RP_THREADS)
    {
        if (i < past_len - sustain_range - decay_range)
            continue;

        int tid = (int) past_ids[i];
        if (tid < range_min || tid >= range_max)
            continue;

        float distf = (float) (past_len - i);
        float factor = decay_range > 0 ? 1.0f - (distf - (float) sustain_range) / (float) decay_range : 1.0f;
        factor = rp_clamp01(factor);
        rtc_sh_atomic_add_f32(frequency + tid - range_min, factor * freq_p);
        rtc_sh_atomic_max_f(presence + tid - range_min, factor);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < RP_VOCAB_SPAN; i += RP_THREADS)
    {
        if (i + range_min >= vocab_size)
            break;

        float v;
#if K_FP16
        v = rtc_h_to_f(((const rtc_half*) in_logits)[i + range_min]);
#else
        v = ((const float*) in_logits)[i + range_min];
#endif

        v -= frequency[i];
        v -= presence[i] * pres_p;
        out_logits[i + range_min] = v;
    }
}

#endif

// ============================================================================================
// KERNEL_KIND 6..8: Gumbel noise (f16, f32, log)
// ============================================================================================

#elif KERNEL_KIND == 6

extern "C" __global__ __launch_bounds__(1024)
void gumbel_noise_f16_rtc
(
    const rtc_half* __restrict__ in_logits,
    rtc_half* __restrict__ logits,
    const int size,
    const u32 random
)
{
    int idx = ((int) threadIdx.x + 1024 * (int) blockIdx.x) * 2;
    if (idx >= size) return;

    if (idx + 1 >= size)
    {
        float x = rtc_h_to_f(in_logits[idx]) + rtc_gumbel(rtc_philox_uniform1((u64) random, (u64) idx));
        logits[idx] = rtc_f_to_h(x);
        return;
    }
    float2 xf = rtc_h2_to_f2(*((const rtc_half2*) (in_logits + idx)));
    float rf0 = rtc_philox_uniform1((u64) random, (u64) idx);
    float rf1 = rtc_philox_uniform1((u64) random, (u64) (idx + 1));
    xf.x += rtc_gumbel(rf0);
    xf.y += rtc_gumbel(rf1);
    *((rtc_half2*) (logits + idx)) = rtc_f2_to_h2(xf.x, xf.y);
}

#elif KERNEL_KIND == 7

extern "C" __global__ __launch_bounds__(1024)
void gumbel_noise_f32_rtc
(
    const float* __restrict__ in_logits,
    float* __restrict__ logits,
    const int size,
    const u32 random
)
{
    int idx = (int) threadIdx.x + 1024 * (int) blockIdx.x;
    if (idx >= size) return;
    logits[idx] = in_logits[idx] + rtc_gumbel(rtc_philox_uniform1((u64) random, (u64) idx));
}

#elif KERNEL_KIND == 8

extern "C" __global__ __launch_bounds__(1024)
void gumbel_noise_log_rtc
(
    const float* __restrict__ probs,
    float* __restrict__ logits,
    const int size,
    const u32 random
)
{
    int idx = (int) threadIdx.x + 1024 * (int) blockIdx.x;
    if (idx >= size) return;
    logits[idx] = __logf(probs[idx]) + rtc_gumbel(rtc_philox_uniform1((u64) random, (u64) idx));
}

// ============================================================================================
// KERNEL_KIND 9 & 10: Basic sampling (argmax_sample, gumbel_sample)
// ============================================================================================

#elif KERNEL_KIND == 9 || KERNEL_KIND == 10

static constexpr int SB_THREADS = 1024;

RTC_INLINE RtcValIdx sb_argmax2f(int idx, float x0, float x1)
{
    RtcValIdx vi;
    if (x0 >= x1) { vi.val = x0; vi.idx = idx; }
    else          { vi.val = x1; vi.idx = idx + 1; }
    return rtc_block_reduce_argmax(vi, SB_THREADS);
}

RTC_INLINE bool sb_read2f
(
    const rtc_half* logits_ptr,
    int idx,
    float& x0,
    float& x1,
    int num_logits,
    int max_logit
)
{
    if (idx >= num_logits)
    {
        x0 = -RTC_INF;
        x1 = -RTC_INF;
        return false;
    }
    rtc_half h0, h1;
    if (idx + 1 < num_logits && !(((u64) (logits_ptr + idx)) & 3u))
    {
        float2 f = rtc_h2_to_f2(*((const rtc_half2*) (logits_ptr + idx)));
        x0 = (idx < max_logit) ? f.x : -RTC_INF;
        x1 = (idx + 1 < max_logit) ? f.y : -RTC_INF;
        return true;
    }
    h0 = logits_ptr[idx];
    h1 = (idx + 1 < num_logits) ? logits_ptr[idx + 1] : rtc_f_to_h(0.0f);
    x0 = (idx < max_logit) ? rtc_h_to_f(h0) : -RTC_INF;
    x1 = (idx + 1 < max_logit) ? rtc_h_to_f(h1) : -RTC_INF;
    return true;
}

#if KERNEL_KIND == 9

extern "C" __global__ __launch_bounds__(1024)
void argmax_sample_rtc
(
    const rtc_half* __restrict__ logits,
    u64* __restrict__ ids,
    const int num_logits,
    const int max_logit
)
{
    const rtc_half* logits_ptr = logits + (u64) num_logits * blockIdx.x;
    u64* ids_ptr = ids + blockIdx.x;

    RtcValIdx maxvi{-RTC_INF, 0};
    int idx = (int) threadIdx.x * 2;
    int blocks = RTC_CEIL_DIV(max_logit, SB_THREADS * 2);
    for (int block = 0; block < blocks; ++block, idx += SB_THREADS * 2)
    {
        float x0, x1;
        sb_read2f(logits_ptr, idx, x0, x1, num_logits, max_logit);
        RtcValIdx vi = sb_argmax2f(idx, x0, x1);
        if (threadIdx.x == 0 && vi.val > maxvi.val)
            maxvi = vi;
    }
    if (threadIdx.x == 0)
        *ids_ptr = (u64) maxvi.idx;
}

#else // KERNEL_KIND == 10

extern "C" __global__ __launch_bounds__(1024)
void gumbel_sample_rtc
(
    const rtc_half* __restrict__ logits,
    u64* __restrict__ ids,
    const int num_logits,
    const int max_logit,
    const u32 random
)
{
    const rtc_half* logits_ptr = logits + (u64) num_logits * blockIdx.x;
    u64* ids_ptr = ids + blockIdx.x;

    RtcPhiloxState state;
    rtc_philox_init((u64) random, (u64) blockIdx.x * SB_THREADS + threadIdx.x, &state);

    RtcValIdx maxvi{-RTC_INF, 0};
    int idx = (int) threadIdx.x * 2;
    int blocks = RTC_CEIL_DIV(max_logit, SB_THREADS * 2);
    for (int block = 0; block < blocks; ++block, idx += SB_THREADS * 2)
    {
        float x0, x1;
        if (sb_read2f(logits_ptr, idx, x0, x1, num_logits, max_logit))
        {
            float rf0 = rtc_philox_uniform(&state);
            float rf1 = rtc_philox_uniform(&state);
            x0 += rtc_gumbel(rf0);
            x1 += rtc_gumbel(rf1);
        }
        RtcValIdx vi = sb_argmax2f(idx, x0, x1);
        if (threadIdx.x == 0 && vi.val > maxvi.val)
            maxvi = vi;
    }
    if (threadIdx.x == 0)
        *ids_ptr = (u64) maxvi.idx;
}

#endif

// ============================================================================================
// KERNEL_KIND 11: adaptivep_gumbel_noise_f32_rtc
// ============================================================================================

#elif KERNEL_KIND == 11

extern "C" __global__ __launch_bounds__(1024)
void adaptivep_gumbel_noise_f32_rtc
(
    const float* __restrict__ probs_in,
    float* __restrict__ logits,
    const int size,
    const u32 random,
    const float adapted_target,
    const float inv_width,
    const float peak_logit_value,
    const float sharpness
)
{
    int idx = (int) threadIdx.x + 1024 * (int) blockIdx.x;
    if (idx >= size) return;

    float x = probs_in[idx];
    if (x < 1e-8f)
    {
        x = -RTC_INF;
    }
    else
    {
        float adapted_prob = rtc_fabsf(x - adapted_target) * inv_width;
        x = peak_logit_value - sharpness * adapted_prob * adapted_prob / (adapted_prob + 1.0f);
        x += rtc_gumbel(rtc_philox_uniform1((u64) random, (u64) idx));
    }
    logits[idx] = x;
}

// ============================================================================================
// KERNEL_KIND 12: top_n_sigma_rtc (1 block of 1024 threads per row, Chan parallel variance)
// ============================================================================================

#elif KERNEL_KIND == 12

struct TnsStats
{
    double mean;
    double m2;
    float m;
    u32 cnt;
};

RTC_INLINE double tns_sqrt_d(double x)
{
#if RTC_ROCM
    return __builtin_sqrt(x);
#else
    return sqrt(x);
#endif
}

RTC_INLINE double tns_shfl_down_d(double v, int offset)
{
    union { double d; u32 u[2]; } x;
    x.d = v;
    x.u[0] = rtc_shfl_down(x.u[0], offset);
    x.u[1] = rtc_shfl_down(x.u[1], offset);
    return x.d;
}

RTC_INLINE TnsStats tns_combine(TnsStats a, TnsStats b)
{
    if (b.cnt == 0u) return a;
    if (a.cnt == 0u) return b;
    u32 n = a.cnt + b.cnt;
    double d = b.mean - a.mean;
    double nb_n = (double) b.cnt / (double) n;
    TnsStats out;
    out.m = rtc_fmaxf(a.m, b.m);
    out.cnt = n;
    out.mean = a.mean + d * nb_n;
    out.m2 = a.m2 + b.m2 + d * d * (double) a.cnt * nb_n;
    return out;
}

RTC_INLINE TnsStats tns_warp_reduce(TnsStats v)
{
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        TnsStats o;
        o.mean = tns_shfl_down_d(v.mean, offset);
        o.m2   = tns_shfl_down_d(v.m2, offset);
        o.m    = rtc_shfl_down(v.m, offset);
        o.cnt  = rtc_shfl_down(v.cnt, offset);
        v = tns_combine(v, o);
    }
    return v;
}

RTC_INLINE float tns_load(const void* in, u64 idx)
{
#if defined(K_FP16) && K_FP16
    return rtc_h_to_f(((const rtc_half*) in)[idx]);
#else
    return ((const float*) in)[idx];
#endif
}

extern "C" __global__ __launch_bounds__(1024)
void top_n_sigma_rtc
(
    const void* __restrict__ in,
    float* __restrict__ out,
    const int dim,
    const float n_sigma
)
{
    constexpr int THREADS = 1024;
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const u64 row_off = (u64) row * (u64) dim;

    float m = -RTC_INF;
    u32 cnt = 0u;
    double x0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;

    for (int i = tid; i < dim; i += THREADS)
    {
        float x = tns_load(in, row_off + (u64) i);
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

    TnsStats st;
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

    __shared__ TnsStats sh_st[THREADS / 32];
    __shared__ float sh_thresh;
    int lane = tid & 31;
    int warp = tid >> 5;

    st = tns_warp_reduce(st);
    if (lane == 0) sh_st[warp] = st;
    __syncthreads();

    if (warp == 0)
    {
        st = sh_st[lane];
        st = tns_warp_reduce(st);
        if (lane == 0)
        {
            if (st.cnt > 0u)
            {
                double var = st.m2 / (double) st.cnt;
                sh_thresh = (float) ((double) st.m - (double) n_sigma * tns_sqrt_d(var));
            }
            else
            {
                sh_thresh = -RTC_INF;
            }
        }
    }
    __syncthreads();

    const float thresh = sh_thresh;
    for (int i = tid; i < dim; i += THREADS)
    {
        float x = tns_load(in, row_off + (u64) i);
        out[row_off + (u64) i] = (x < thresh) ? -RTC_INF : x;
    }
}

// ============================================================================================
// KERNEL_KIND 13: paged_kv_compact_rtc (in-place compaction of accepted tree KV rows)
// ============================================================================================

#elif KERNEL_KIND == 13

// Compact accepted tree KV rows in-place into [base_pos .. base_pos + L - 1].
// Caller invariant: src_indices must satisfy src_indices[k] >= k (strictly increasing
// tree preorder), so the forward k = 0..L-1 loop never overwrites an unread source row.
extern "C" __global__ __launch_bounds__(256)
void paged_kv_compact_rtc
(
    u32* __restrict__ k_cache,
    u32* __restrict__ v_cache,
    const i32* __restrict__ block_table,
    const i32* __restrict__ src_indices,
    const i64 base_pos,
    const int L,
    const int page_size,
    const i64 row_u32,
    const int bt_len
)
{
    i64 col = (i64) blockIdx.x * (i64) blockDim.x + (i64) threadIdx.x;
    if (col >= row_u32) return;

    for (int k = 0; k < L; ++k)
    {
        int src_off = src_indices[k];
        if (src_off <= k) continue;

        i64 src_pos = base_pos + src_off;
        i64 dst_pos = base_pos + k;

        int src_pg_idx = (int) (src_pos / page_size);
        int src_pg_off = (int) (src_pos % page_size);
        int dst_pg_idx = (int) (dst_pos / page_size);
        int dst_pg_off = (int) (dst_pos % page_size);

        if (src_pg_idx < 0 || src_pg_idx >= bt_len || dst_pg_idx < 0 || dst_pg_idx >= bt_len) continue;
        i64 src_phys = (i64) block_table[src_pg_idx] * page_size + src_pg_off;
        i64 dst_phys = (i64) block_table[dst_pg_idx] * page_size + dst_pg_off;

        k_cache[dst_phys * row_u32 + col] = k_cache[src_phys * row_u32 + col];
        if (v_cache != nullptr)
            v_cache[dst_phys * row_u32 + col] = v_cache[src_phys * row_u32 + col];
    }
}

// ============================================================================================
// KERNEL_KIND 14: curand_tape_uniforms_rtc (matches Philox stream of sampling_fused / gumbel)
// ============================================================================================

#elif KERNEL_KIND == 14

extern "C" __global__ __launch_bounds__(1024)
void curand_tape_uniforms_rtc
(
    const i64* __restrict__ rand_u32,
    const i64* __restrict__ token_ids,
    float* __restrict__ out,
    const int P,
    const int K
)
{
    int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    int total = P * K;
    if (idx >= total) return;
    int p = idx / K;
    u32 seed = (u32) rand_u32[p];
    u64 tok = (u64) token_ids[idx];
    float u = rtc_fminf(rtc_philox_uniform1((u64) seed, tok), 0.99999994f);
    out[idx] = rtc_fmaxf(u, 1e-20f);
}

#else
    #error "Invalid KERNEL_KIND"
#endif
