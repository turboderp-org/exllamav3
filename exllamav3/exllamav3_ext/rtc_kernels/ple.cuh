// Self-contained NVRTC / hipRTC kernels for PLE (Per-Layer Embeddings / Engram):
//   KERNEL_KIND == 0: ple_gate_rtc
//   KERNEL_KIND == 1: ple_decode_fused_rtc (K_W_BF16, K_HAS_CONV)

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#define PLE_THREADS 256

// Sigmoid of the signed square root of a scaled gate
RTC_INLINE float ple_gate_sigmoid(float g)
{
    float a = rtc_sqrtf(rtc_fmaxf(rtc_fabsf(g), 1e-6f));
    float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
    return rtc_fdiv(1.0f, 1.0f + __expf(-ss));
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: ple_gate_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(PLE_THREADS)
void ple_gate_rtc
(
    const float* __restrict__ gate,
    const rtc_half* __restrict__ value,
    float* __restrict__ out,
    const u64 numel,             // B * S * H * D
    const int h_streams,
    const int dim,
    const float gate_scale
)
{
    u64 idx = (u64) blockIdx.x * PLE_THREADS + (u64) threadIdx.x;
    if (idx >= numel / 4ull) return;
    u64 e = idx * 4ull;
    u64 rh = e / (u64) dim;
    u64 d = e - rh * (u64) dim;
    u64 r = rh / (u64) h_streams;

    float s = ple_gate_sigmoid(gate[rh] * gate_scale);

    rtc_half4 v4 = *(const rtc_half4*) (value + r * (u64) dim + d);
    float2 v01 = rtc_h2_to_f2(v4.x);
    float2 v23 = rtc_h2_to_f2(v4.y);
    float4 o4;
    o4.x = s * v01.x;
    o4.y = s * v01.y;
    o4.z = s * v23.x;
    o4.w = s * v23.y;
    *(float4*) (out + e) = o4;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: ple_decode_fused_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

#ifndef K_W_BF16
#define K_W_BF16 0
#endif
#ifndef K_HAS_CONV
#define K_HAS_CONV 0
#endif
#define K_NUM_SUMS (K_HAS_CONV ? 4 : 3)

RTC_INLINE float ple_clamp_fp16(float x)
{
    return rtc_fmaxf(-65504.0f, rtc_fminf(x, 65504.0f));
}

template <bool CLAMP>
RTC_INLINE void ple_read_half4(float4& f4, const rtc_half4* addr)
{
    rtc_half4 h4 = *addr;
    float2 v01 = rtc_h2_to_f2(h4.x);
    float2 v23 = rtc_h2_to_f2(h4.y);
    f4.x = v01.x;
    f4.y = v01.y;
    f4.z = v23.x;
    f4.w = v23.y;
    if constexpr (CLAMP)
    {
        f4.x = ple_clamp_fp16(f4.x);
        f4.y = ple_clamp_fp16(f4.y);
        f4.z = ple_clamp_fp16(f4.z);
        f4.w = ple_clamp_fp16(f4.w);
    }
}

RTC_INLINE void ple_read_weight4(float4& f4, const void* base, int col)
{
#if K_W_BF16
    uint2 raw = ((const uint2*) base)[col];
    f4.x = rtc_bf16_to_f((u16) (raw.x & 0xffffu));
    f4.y = rtc_bf16_to_f((u16) (raw.x >> 16));
    f4.z = rtc_bf16_to_f((u16) (raw.y & 0xffffu));
    f4.w = rtc_bf16_to_f((u16) (raw.y >> 16));
#else
    ple_read_half4<false>(f4, ((const rtc_half4*) base) + col);
#endif
}

RTC_INLINE float ple_read_weight_scalar(const void* base, u64 idx)
{
#if K_W_BF16
    return rtc_bf16_to_f(((const u16*) base)[idx]);
#else
    return rtc_h_to_f(((const rtc_half*) base)[idx]);
#endif
}

// Sum each value over the block. The totals end up in thread 0
template <int N>
RTC_INLINE void ple_block_sum(float (&sums)[N], float (&s_sums)[N][32], int tid)
{
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int num_warps = PLE_THREADS >> 5;

    RTC_UNROLL
    for (int off = 16; off > 0; off >>= 1)
        RTC_UNROLL
        for (int i = 0; i < N; ++i) sums[i] += rtc_shfl_xor(sums[i], off);
    if (lane_id == 0)
        RTC_UNROLL
        for (int i = 0; i < N; ++i) s_sums[i][warp_id] = sums[i];
    __syncthreads();

    if (warp_id == 0)
    {
        RTC_UNROLL
        for (int i = 0; i < N; ++i) sums[i] = lane_id < num_warps ? s_sums[i][lane_id] : 0.0f;
        RTC_UNROLL
        for (int off = 16; off > 0; off >>= 1)
            RTC_UNROLL
            for (int i = 0; i < N; ++i) sums[i] += rtc_shfl_xor(sums[i], off);
    }
}

extern "C" __global__ __launch_bounds__(PLE_THREADS)
void ple_decode_fused_rtc
(
    float* __restrict__ streams,              // (S, H, D) fp32, updated in place
    const rtc_half* __restrict__ key,         // (S, H, D) fp16
    const rtc_half* __restrict__ value,       // (S, D) fp16
    const void* __restrict__ norm_key_w,      // (H, D) fp16 or bf16
    const void* __restrict__ norm_query_w,    // (H, D) fp16 or bf16
    const void* __restrict__ norm_conv_w,     // (H, D) fp16 or bf16, or null
    const rtc_half* __restrict__ conv_w,      // (H * D, conv_k) fp16 or null
    rtc_half* __restrict__ conv_state,        // (H * D, state_stride) fp16 or null, updated in place
    const int S,
    const int H,
    const int D,
    const int conv_k,
    const int conv_dil,
    const int state_stride,
    const float rms_eps,
    const float norm_bias,
    const float gate_scale,
    const float keep_scale
)
{
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int columns = D >> 2;
    const u64 h_off = (u64) h * (u64) D;
    const u64 hc = (u64) H * (u64) D;

    const void* wk_ptr = (const u16*) norm_key_w + h_off;
    const void* wq_ptr = (const u16*) norm_query_w + h_off;

    __shared__ float s_sums[K_NUM_SUMS][32];
    __shared__ float s_params[2];

    for (int t = 0; t < S; ++t)
    {
        const u64 s_off = (u64) t * hc + h_off;
        const u64 v_off = (u64) t * (u64) D;
        const rtc_half4* key_h4 = (const rtc_half4*) (key + s_off);
        const float4* q_f4 = (const float4*) (streams + s_off);
        const rtc_half4* val_h4 = (const rtc_half4*) (value + v_off);

        float sum_k2 = 0.0f;
        float sum_q2 = 0.0f;
        float sum_dot = 0.0f;
        float sum_v2 = 0.0f;

        for (int col = tid; col < columns; col += PLE_THREADS)
        {
            float4 k4, q4, wk4, wq4;
            ple_read_half4<true>(k4, key_h4 + col);
            q4 = q_f4[col];
            ple_read_weight4(wk4, wk_ptr, col);
            ple_read_weight4(wq4, wq_ptr, col);

            sum_k2 = fmaf(k4.x, k4.x, sum_k2);
            sum_k2 = fmaf(k4.y, k4.y, sum_k2);
            sum_k2 = fmaf(k4.z, k4.z, sum_k2);
            sum_k2 = fmaf(k4.w, k4.w, sum_k2);

            sum_q2 = fmaf(q4.x, q4.x, sum_q2);
            sum_q2 = fmaf(q4.y, q4.y, sum_q2);
            sum_q2 = fmaf(q4.z, q4.z, sum_q2);
            sum_q2 = fmaf(q4.w, q4.w, sum_q2);

            sum_dot = fmaf(k4.x * (wk4.x + norm_bias), q4.x * (wq4.x + norm_bias), sum_dot);
            sum_dot = fmaf(k4.y * (wk4.y + norm_bias), q4.y * (wq4.y + norm_bias), sum_dot);
            sum_dot = fmaf(k4.z * (wk4.z + norm_bias), q4.z * (wq4.z + norm_bias), sum_dot);
            sum_dot = fmaf(k4.w * (wk4.w + norm_bias), q4.w * (wq4.w + norm_bias), sum_dot);

#if K_HAS_CONV
            float4 v4;
            ple_read_half4<false>(v4, val_h4 + col);
            sum_v2 = fmaf(v4.x, v4.x, sum_v2);
            sum_v2 = fmaf(v4.y, v4.y, sum_v2);
            sum_v2 = fmaf(v4.z, v4.z, sum_v2);
            sum_v2 = fmaf(v4.w, v4.w, sum_v2);
#endif
        }

        float sums[K_NUM_SUMS] =
        {
            sum_k2, sum_q2, sum_dot,
#if K_HAS_CONV
            sum_v2,
#endif
        };
        ple_block_sum(sums, s_sums, tid);
        if (tid == 0)
        {
            float rmf_k = rsqrtf(sums[0] / (float) D + rms_eps);
            float rmf_q = rsqrtf(sums[1] / (float) D + rms_eps);
            float gate = sums[2] * (rmf_k * rmf_q);
            float s = ple_gate_sigmoid(gate * gate_scale);
            s_params[0] = s;
#if K_HAS_CONV
            s_params[1] = rsqrtf((s * s * sums[3]) / (float) D + rms_eps);
#endif
        }
        __syncthreads();

        const float s = s_params[0];

#if K_HAS_CONV
        const float rmf_g = s_params[1];
        const int win = (conv_k - 1) * conv_dil;
        const rtc_half* val_t = value + v_off;
        float* streams_t = streams + (u64) t * hc;
        for (int d = tid; d < D; d += PLE_THREADS)
        {
            const u64 c = h_off + (u64) d;
            float v_f = rtc_h_to_f(val_t[d]);
            float g_f = s * v_f;
            float wc = ple_read_weight_scalar(norm_conv_w, c) + norm_bias;
            rtc_half normed_h = rtc_f_to_h((g_f * wc) * rmf_g);

            const rtc_half* cw = conv_w + c * (u64) conv_k;
            float acc = 0.0f;
            if (conv_state && win > 0)
            {
                rtc_half* row = conv_state + c * (u64) state_stride;
                for (int k = 0; k < conv_k - 1; ++k)
                    acc = fmaf(rtc_h_to_f(row[k * conv_dil]), rtc_h_to_f(cw[k]), acc);
                for (int j = 0; j < win - 1; ++j)
                    row[j] = row[j + 1];
                row[win - 1] = normed_h;
            }
            acc = fmaf(rtc_h_to_f(normed_h), rtc_h_to_f(cw[conv_k - 1]), acc);
            float conv_out = acc * rtc_fdiv(1.0f, 1.0f + __expf(-acc));
            streams_t[c] += (g_f + conv_out) * keep_scale;
        }
#else
        const float sk = s * keep_scale;
        float4* s_f4 = (float4*) (streams + s_off);
        for (int col = tid; col < columns; col += PLE_THREADS)
        {
            float4 v4, q4;
            ple_read_half4<false>(v4, val_h4 + col);
            q4 = s_f4[col];
            q4.x = fmaf(sk, v4.x, q4.x);
            q4.y = fmaf(sk, v4.y, q4.y);
            q4.z = fmaf(sk, v4.z, q4.z);
            q4.w = fmaf(sk, v4.w, q4.w);
            s_f4[col] = q4;
        }
#endif
        if (t + 1 < S) __syncthreads();
    }
}

#endif
