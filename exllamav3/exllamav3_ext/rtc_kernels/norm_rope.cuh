// NVRTC / hipRTC RMSNorm, Gated RMSNorm, RoPE (with fused Q/K norm & L4 scaling), and L4 Q-scale kernels
// (ported from norm.cu and rope.cu). Zero system headers.
//
// Compile-time macros:
//   KERNEL_KIND:
//     0 = rms_norm_rtc        (K_RES_MODE: 0/1/2, K_TX_FP32, K_TY_FP32, K_TW_BF16, K_TR_FP16)
//     1 = gated_rms_norm_rtc  (K_TY_FP32, K_TW_BF16, K_TG_FP32, K_THREADS: 32/1024)
//     2 = rope_rtc            (K_ROPE_MODE: 1=GPTJ/2=NEOX, K_NORM_BF16)
//     3 = l4_scale_q_rtc      ()

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif
#ifndef K_RES_MODE
#define K_RES_MODE 0
#endif
#ifndef K_TX_FP32
#define K_TX_FP32 0
#endif
#ifndef K_TY_FP32
#define K_TY_FP32 0
#endif
#ifndef K_TW_BF16
#define K_TW_BF16 0
#endif
#ifndef K_TR_FP16
#define K_TR_FP16 1
#endif
#ifndef K_TG_FP32
#define K_TG_FP32 0
#endif
#ifndef K_THREADS
#define K_THREADS 1024
#endif
#ifndef K_ROPE_MODE
#define K_ROPE_MODE 2
#endif
#ifndef K_NORM_BF16
#define K_NORM_BF16 0
#endif

// ---- Vectorized load/store helpers for RMSNorm ---------------------------------------------

template <bool clamp>
RTC_INLINE void rtc_read_half4(float4& f4, const rtc_half4* addr)
{
    rtc_half4 h4 = *addr;
    f4.x = rtc_h2_lo_f(h4.x);
    f4.y = rtc_h2_hi_f(h4.x);
    f4.z = rtc_h2_lo_f(h4.y);
    f4.w = rtc_h2_hi_f(h4.y);
    if constexpr (clamp)
    {
        f4.x = rtc_fmaxf(-65504.0f, rtc_fminf(65504.0f, f4.x));
        f4.y = rtc_fmaxf(-65504.0f, rtc_fminf(65504.0f, f4.y));
        f4.z = rtc_fmaxf(-65504.0f, rtc_fminf(65504.0f, f4.z));
        f4.w = rtc_fmaxf(-65504.0f, rtc_fminf(65504.0f, f4.w));
    }
}

RTC_INLINE void rtc_read_bf16_4(float4& f4, const uint2* addr)
{
    uint2 v = *addr;
    f4.x = rtc_bf16_to_f((u16) (v.x & 0xffffu));
    f4.y = rtc_bf16_to_f((u16) (v.x >> 16));
    f4.z = rtc_bf16_to_f((u16) (v.y & 0xffffu));
    f4.w = rtc_bf16_to_f((u16) (v.y >> 16));
}

RTC_INLINE void rtc_write_half4(const float4& f4, rtc_half4* addr)
{
    rtc_half4 h4;
    h4.x = rtc_f2_to_h2(f4.x, f4.y);
    h4.y = rtc_f2_to_h2(f4.z, f4.w);
    *addr = h4;
}

RTC_INLINE float rtc_sum_sq4(float lsum, const float4& f4)
{
    lsum = fmaf(f4.x, f4.x, lsum);
    lsum = fmaf(f4.y, f4.y, lsum);
    lsum = fmaf(f4.z, f4.z, lsum);
    lsum = fmaf(f4.w, f4.w, lsum);
    return lsum;
}

RTC_INLINE void rtc_apply4(float4& x4, const float4& w4, const float rmf)
{
    x4.x = rtc_fmul_rn(rtc_fmul_rn(x4.x, w4.x), rmf);
    x4.y = rtc_fmul_rn(rtc_fmul_rn(x4.y, w4.y), rmf);
    x4.z = rtc_fmul_rn(rtc_fmul_rn(x4.z, w4.z), rmf);
    x4.w = rtc_fmul_rn(rtc_fmul_rn(x4.w, w4.w), rmf);
}

RTC_INLINE void rtc_apply4_nw(float4& x4, const float rmf)
{
    x4.x = rtc_fmul_rn(x4.x, rmf);
    x4.y = rtc_fmul_rn(x4.y, rmf);
    x4.z = rtc_fmul_rn(x4.z, rmf);
    x4.w = rtc_fmul_rn(x4.w, rmf);
}

RTC_INLINE float rtc_reduce_dyn(float sum, int warp_id, int lane_id)
{
    __shared__ float sums[32];
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += rtc_shfl_xor(sum, offset);
    int num_warps = blockDim.x >> 5;
    if (num_warps == 1) return sum;
    if (lane_id == 0) sums[warp_id] = sum;
    __syncthreads();
    sum = lane_id < num_warps ? sums[lane_id] : 0.0f;
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += rtc_shfl_xor(sum, offset);
    return sum;
}

// ============================================================================================
// KERNEL_KIND 0: rms_norm_rtc
// ============================================================================================

#if KERNEL_KIND == 0

template <int res_mode, bool input_fp32, bool output_fp32, bool weight_bf16, bool residual_fp16>
RTC_INLINE void rms_norm_body
(
    const void* __restrict__ x_raw,
    const void* __restrict__ w_raw,
    void* __restrict__ y_raw,
    void* __restrict__ r_raw,
    const float epsilon,
    const int rows,
    const int dim,
    const float constant_bias,
    const float constant_scale,
    const int w_groups
)
{
    int t = threadIdx.x;
    int warp_id = t >> 5;
    int lane_id = t & 31;
    int row = blockIdx.x;
    const u64 row_off = (u64) row * (u64) dim;

    const u8* w_base = (const u8*) w_raw;
    if (w_base && w_groups > 1)
        w_base += (u64) (row % w_groups) * (u64) dim * 2u;  // half or bf16 -> 2 bytes/elem

    int columns = dim >> 2;
    bool single = columns <= (int) blockDim.x;

    auto read_in = [&] (float4& f4, int column)
    {
        if constexpr (input_fp32)
            f4 = ((const float4*) ((const float*) x_raw + row_off))[column];
        else
            rtc_read_half4<true>(f4, ((const rtc_half4*) ((const rtc_half*) x_raw + row_off)) + column);
    };

    auto add_resid_in = [&] (float4& x4, int column)
    {
        float4 r4;
        if constexpr (residual_fp16)
            rtc_read_half4<false>(r4, ((const rtc_half4*) ((const rtc_half*) r_raw + row_off)) + column);
        else
            r4 = ((const float4*) ((const float*) r_raw + row_off))[column];
        x4.x += r4.x;
        x4.y += r4.y;
        x4.z += r4.z;
        x4.w += r4.w;
        if constexpr (residual_fp16)
        {
            rtc_half4 h4;
            h4.x = rtc_f2_to_h2(x4.x, x4.y);
            h4.y = rtc_f2_to_h2(x4.z, x4.w);
            ((rtc_half4*) ((rtc_half*) r_raw + row_off))[column] = h4;
            x4.x = rtc_h2_lo_f(h4.x);
            x4.y = rtc_h2_hi_f(h4.x);
            x4.z = rtc_h2_lo_f(h4.y);
            x4.w = rtc_h2_hi_f(h4.y);
        }
        else
        {
            ((float4*) ((float*) r_raw + row_off))[column] = x4;
        }
    };

    auto apply_out = [&] (float4& x4, int column, float rmf)
    {
        if (w_base)
        {
            float4 w4;
            if constexpr (weight_bf16) rtc_read_bf16_4(w4, ((const uint2*) w_base) + column);
            else                       rtc_read_half4<false>(w4, ((const rtc_half4*) w_base) + column);
            if (constant_bias != 0.0f)
            {
                w4.x += constant_bias;
                w4.y += constant_bias;
                w4.z += constant_bias;
                w4.w += constant_bias;
            }
            rtc_apply4(x4, w4, rmf);
        }
        else
        {
            rtc_apply4_nw(x4, rmf);
        }

        if constexpr (res_mode == 1)  // RES_POST
        {
            float4 r4;
            if constexpr (output_fp32)
                r4 = ((const float4*) ((const float*) y_raw + row_off))[column];
            else
                rtc_read_half4<false>(r4, ((const rtc_half4*) ((const rtc_half*) y_raw + row_off)) + column);
            x4.x += r4.x;
            x4.y += r4.y;
            x4.z += r4.z;
            x4.w += r4.w;
        }

        if constexpr (output_fp32)
            ((float4*) ((float*) y_raw + row_off))[column] = x4;
        else
            rtc_write_half4(x4, ((rtc_half4*) ((rtc_half*) y_raw + row_off)) + column);
    };

    if (single)
    {
        float4 x4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sum = 0.0f;
        if (t < columns)
        {
            read_in(x4, t);
            if constexpr (res_mode == 2) add_resid_in(x4, t);
            sum = rtc_sum_sq4(sum, x4);
        }
        sum = rtc_reduce_dyn(sum, warp_id, lane_id);
        float rmf = rsqrtf(sum / (float) dim + epsilon) * constant_scale;
        if (t < columns)
            apply_out(x4, t, rmf);
    }
    else if (columns <= 2 * (int) blockDim.x)
    {
        float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 x1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sum = 0.0f;
        int c0 = t;
        int c1 = t + (int) blockDim.x;
        read_in(x0, c0);
        if constexpr (res_mode == 2) add_resid_in(x0, c0);
        sum = rtc_sum_sq4(sum, x0);
        if (c1 < columns)
        {
            read_in(x1, c1);
            if constexpr (res_mode == 2) add_resid_in(x1, c1);
            sum = rtc_sum_sq4(sum, x1);
        }
        sum = rtc_reduce_dyn(sum, warp_id, lane_id);
        float rmf = rsqrtf(sum / (float) dim + epsilon) * constant_scale;
        apply_out(x0, c0, rmf);
        if (c1 < columns)
            apply_out(x1, c1, rmf);
    }
    else if (columns <= 4 * (int) blockDim.x)
    {
        float4 xs[4];
        float sum = 0.0f;
        RTC_UNROLL
        for (int k = 0; k < 4; ++k)
        {
            int col = t + k * (int) blockDim.x;
            if (col < columns)
            {
                read_in(xs[k], col);
                if constexpr (res_mode == 2) add_resid_in(xs[k], col);
                sum = rtc_sum_sq4(sum, xs[k]);
            }
        }
        sum = rtc_reduce_dyn(sum, warp_id, lane_id);
        float rmf = rsqrtf(sum / (float) dim + epsilon) * constant_scale;
        RTC_UNROLL
        for (int k = 0; k < 4; ++k)
        {
            int col = t + k * (int) blockDim.x;
            if (col < columns)
                apply_out(xs[k], col, rmf);
        }
    }
    else
    {
        float sum = 0.0f;
        for (int column = t; column < columns; column += (int) blockDim.x)
        {
            float4 x4;
            read_in(x4, column);
            if constexpr (res_mode == 2) add_resid_in(x4, column);
            sum = rtc_sum_sq4(sum, x4);
        }
        sum = rtc_reduce_dyn(sum, warp_id, lane_id);
        float rmf = rsqrtf(sum / (float) dim + epsilon) * constant_scale;

        for (int column = t; column < columns; column += (int) blockDim.x)
        {
            float4 x4;
            if constexpr (res_mode == 2)
            {
                if constexpr (residual_fp16)
                    rtc_read_half4<false>(x4, ((const rtc_half4*) ((const rtc_half*) r_raw + row_off)) + column);
                else
                    x4 = ((const float4*) ((const float*) r_raw + row_off))[column];
            }
            else
            {
                read_in(x4, column);
            }
            apply_out(x4, column, rmf);
        }
    }
}

extern "C" __global__ __launch_bounds__(1024)
void rms_norm_rtc
(
    const void* __restrict__ x,
    const void* __restrict__ w,
    void* __restrict__ y,
    void* __restrict__ r,
    const float epsilon,
    const int rows,
    const int dim,
    const float constant_bias,
    const float constant_scale,
    const int w_groups
)
{
    rms_norm_body<K_RES_MODE, (K_TX_FP32 != 0), (K_TY_FP32 != 0), (K_TW_BF16 != 0), (K_TR_FP16 != 0)>(
        x, w, y, r, epsilon, rows, dim, constant_bias, constant_scale, w_groups);
}

// ============================================================================================
// KERNEL_KIND 1: gated_rms_norm_rtc
// ============================================================================================

#elif KERNEL_KIND == 1

RTC_INLINE float rtc_gate_act_f(float v, int gate_act)
{
    float recip = rtc_fdiv(1.0f, 1.0f + __expf(-v));
    return gate_act == 1 ? recip : (v * recip);
}

template <int num_threads, bool output_fp32, bool weight_bf16, bool gate_fp32>
RTC_INLINE void gated_rms_norm_body
(
    const u16* __restrict__ x,
    const void* __restrict__ w,
    void* __restrict__ y,
    const void* __restrict__ g,
    const float epsilon,
    const int rows,
    const int dim,
    const float constant_bias,
    const int w_groups,
    const int gate_first,
    const int gate_act
)
{
    int t = threadIdx.x;
    int warp_id = t >> 5;
    int lane_id = t & 31;
    int row = blockIdx.x;
    const u64 row_off = (u64) row * (u64) dim;
    int columns = dim >> 2;
    const u64 w_off = (u64) (row % w_groups) * (u64) dim;

    float sum = 0.0f;
    for (int column = t; column < columns; column += num_threads)
    {
        float4 x4;
        rtc_read_bf16_4(x4, ((const uint2*) (x + row_off)) + column);
        if (gate_first)
        {
            float4 g4;
            if constexpr (gate_fp32) g4 = ((const float4*) ((const float*) g + row_off))[column];
            else                     rtc_read_bf16_4(g4, ((const uint2*) ((const u16*) g + row_off)) + column);
            x4.x *= rtc_gate_act_f(g4.x, gate_act);
            x4.y *= rtc_gate_act_f(g4.y, gate_act);
            x4.z *= rtc_gate_act_f(g4.z, gate_act);
            x4.w *= rtc_gate_act_f(g4.w, gate_act);
        }
        sum = rtc_sum_sq4(sum, x4);
    }
    sum = rtc_reduce_dyn(sum, warp_id, lane_id);

    float rmf = rsqrtf(sum / (float) dim + epsilon);

    for (int column = t; column < columns; column += num_threads)
    {
        float4 x4, w4, g4;
        rtc_read_bf16_4(x4, ((const uint2*) (x + row_off)) + column);
        if constexpr (weight_bf16) rtc_read_bf16_4(w4, ((const uint2*) ((const u16*) w + w_off)) + column);
        else                       w4 = ((const float4*) ((const float*) w + w_off))[column];
        if constexpr (gate_fp32)   g4 = ((const float4*) ((const float*) g + row_off))[column];
        else                       rtc_read_bf16_4(g4, ((const uint2*) ((const u16*) g + row_off)) + column);

        if (constant_bias != 0.0f)
        {
            w4.x += constant_bias;
            w4.y += constant_bias;
            w4.z += constant_bias;
            w4.w += constant_bias;
        }

        if (gate_first)
        {
            x4.x *= rtc_gate_act_f(g4.x, gate_act);
            x4.y *= rtc_gate_act_f(g4.y, gate_act);
            x4.z *= rtc_gate_act_f(g4.z, gate_act);
            x4.w *= rtc_gate_act_f(g4.w, gate_act);
            rtc_apply4(x4, w4, rmf);
        }
        else
        {
            rtc_apply4(x4, w4, rmf);
            x4.x *= rtc_gate_act_f(g4.x, gate_act);
            x4.y *= rtc_gate_act_f(g4.y, gate_act);
            x4.z *= rtc_gate_act_f(g4.z, gate_act);
            x4.w *= rtc_gate_act_f(g4.w, gate_act);
        }

        if constexpr (output_fp32)
            ((float4*) ((float*) y + row_off))[column] = x4;
        else
            rtc_write_half4(x4, ((rtc_half4*) ((rtc_half*) y + row_off)) + column);
    }
}

extern "C" __global__ __launch_bounds__(K_THREADS)
void gated_rms_norm_rtc
(
    const u16* __restrict__ x,
    const void* __restrict__ w,
    void* __restrict__ y,
    const void* __restrict__ g,
    const float epsilon,
    const int rows,
    const int dim,
    const float constant_bias,
    const int w_groups,
    const int gate_first,
    const int gate_act
)
{
    gated_rms_norm_body<K_THREADS, (K_TY_FP32 != 0), (K_TW_BF16 != 0), (K_TG_FP32 != 0)>(
        x, w, y, g, epsilon, rows, dim, constant_bias, w_groups, gate_first, gate_act);
}

// ============================================================================================
// KERNEL_KIND 2: rope_rtc (exact parameter layout matches GP_rope_* graph patch indices!)
// ============================================================================================

#elif KERNEL_KIND == 2

#define RTC_ROPE_MAX_THREADS 1024
#define RTC_ROPE_MAX_DIMS 4
#define RTC_ROPESTYLE_GPTJ 1
#define RTC_ROPESTYLE_NEOX 2

template <int rope_mode, bool norm_bf16>
RTC_INLINE void rope_body
(
    const rtc_half* __restrict__ q,
    rtc_half* __restrict__ out_q,
    const rtc_half* __restrict__ k,
    rtc_half* __restrict__ out_k,
    const float* __restrict__ inv_freq,
    const int bsz,
    const int seq_len,
    const int num_heads_q,
    const int num_heads_k,
    const int head_dim,
    const int q_head_stride,
    const int k_head_stride,
    const int partial_head_dim,
    const int position,
    const u32* __restrict__ positions,
    const u32* __restrict__ position_ids,
    float attn_factor,
    const void* __restrict__ q_norm,
    const void* __restrict__ k_norm,
    const float norm_eps,
    const float norm_constant_bias,
    const int inv_freq_table,
    const int inv_freq_stride,
    const float llama_4_scaling_beta,
    const int llama_4_scaling_original,
    int position_ids_stride,
    int rotate_dims,
    int rotate_offset
)
{
    int batch = blockIdx.y;
    int token_pos = blockIdx.x;
    int t = threadIdx.x;
    int t_head = threadIdx.y;

    auto get_pos = [&] (int rdim) -> int
    {
        int pos = token_pos + position;
        if (positions)
            pos = token_pos + (int) positions[batch];
        else if (position_ids)
        {
            int idx = (batch * seq_len + token_pos) * position_ids_stride;
            if (position_ids_stride > 1) idx += rdim;
            pos = (int) position_ids[idx];
        }
        return pos;
    };

    auto get_sincos = [&] (int rdim, float& s, float& c)
    {
        int pos = get_pos(rdim);
        if (!inv_freq_table)
        {
            float fr = inv_freq[t];
            float pf = (float) pos;
            rtc_sincos_accurate(fr * pf, &s, &c);
            s *= attn_factor;
            c *= attn_factor;
        }
        else
        {
            float fr = inv_freq[batch * inv_freq_stride + pos * (partial_head_dim / 2) + t];
            rtc_sincos_accurate(fr, &s, &c);
            s *= attn_factor;
            c *= attn_factor;
        }
    };

    float l4_scaling = 1.0f;
    if (llama_4_scaling_beta > 0.0f)
        l4_scaling = 1.0f + llama_4_scaling_beta * __logf(1.0f + (float) (get_pos(0) / llama_4_scaling_original));

    float sin_cache[RTC_ROPE_MAX_DIMS];
    float cos_cache[RTC_ROPE_MAX_DIMS];
    if (t < partial_head_dim / 2)
    {
        for (int rdim = 0; rdim < rotate_dims; ++rdim)
            get_sincos(rdim, sin_cache[rdim], cos_cache[rdim]);
    }

    __shared__ rtc_half norm_head[RTC_ROPE_MAX_THREADS * 2];
    __shared__ float sums[RTC_ROPE_MAX_THREADS / 32];

    int head_dim_pad = (head_dim + 63) / 64 * 64;

    const int num_heads = num_heads_q + num_heads_k;
    const int head_base = (int) blockIdx.z * (int) blockDim.y;
    const int head_step = (int) gridDim.z * (int) blockDim.y;
    const int head_rounds = head_base < num_heads ? (num_heads - head_base + head_step - 1) / head_step : 0;

    for (int round = 0; round < head_rounds; ++round)
    {
        const int head_idx = head_base + round * head_step + t_head;
        const bool active = head_idx < num_heads;

        const rtc_half* g_head_in_ptr = nullptr;
        rtc_half* g_head_out_ptr = nullptr;
        const void* norm_weight = nullptr;
        if (head_idx < num_heads_q)
        {
            u64 off = (u64) ((batch * seq_len + token_pos) * num_heads_q + head_idx) * (u64) q_head_stride;
            g_head_in_ptr = q + off;
            g_head_out_ptr = out_q + off;
            norm_weight = q_norm;
        }
        else if (active)
        {
            u64 off = (u64) ((batch * seq_len + token_pos) * num_heads_k + head_idx - num_heads_q) * (u64) k_head_stride;
            g_head_in_ptr = k + off;
            g_head_out_ptr = out_k + off;
            norm_weight = k_norm;
        }

        rtc_half* sh_head = norm_head + t_head * head_dim_pad;

        // load_head
        if (active)
        {
            if (t < head_dim / 2)
                ((rtc_half2*) sh_head)[t] = ((const rtc_half2*) g_head_in_ptr)[t];
            else
                ((rtc_half2*) sh_head)[t] = rtc_h2_from_u32(0u);
        }
        __syncthreads();

        // apply_norm
        if (q_norm)
        {
            rtc_half2* tptr = (rtc_half2*) (sh_head + t * 2);
            int lane_id = t & 31;
            int warp_id = t >> 5;
            int warps = (int) blockDim.x >> 5;

            float v1 = 0.0f, v2 = 0.0f, sum = 0.0f;
            if (active)
            {
                rtc_half2 v = *tptr;
                v1 = rtc_h2_lo_f(v);
                v2 = rtc_h2_hi_f(v);
                sum = v1 * v1 + v2 * v2;
                sum = rtc_warp_reduce_sum_f(sum);
                if (lane_id == 0) sums[warps * t_head + warp_id] = sum;
            }
            __syncthreads();

            if (active)
            {
                sum = sums[warps * t_head];
                for (int i = 1; i < warps; ++i) sum += sums[warps * t_head + i];
            }

            float rmf = rsqrtf(sum / (float) head_dim + norm_eps);
            v1 *= rmf;
            v2 *= rmf;

            if (active && t * 2 < head_dim)
            {
                rtc_half2 v;
                if constexpr (norm_bf16)
                {
                    u32 wb = ((const u32*) norm_weight)[t];
                    float wx = rtc_bf16_to_f((u16) (wb & 0xffffu)) + norm_constant_bias;
                    float wy = rtc_bf16_to_f((u16) (wb >> 16))     + norm_constant_bias;
                    v = rtc_f2_to_h2(v1 * wx, v2 * wy);
                }
                else
                {
                    rtc_half2 bias2 = rtc_f2_to_h2(norm_constant_bias, norm_constant_bias);
                    rtc_half2 w = rtc_h2_add(((const rtc_half2*) norm_weight)[t], bias2);
                    v = rtc_h2_mul(w, rtc_f2_to_h2(v1, v2));
                }
                *tptr = v;
            }
            __syncthreads();
        }

        // apply_rope
        for (int rdim = 0; rdim < rotate_dims; ++rdim)
        {
            int offset = rotate_offset + partial_head_dim * rdim;
            if (active && t < partial_head_dim / 2)
            {
                float s = sin_cache[rdim];
                float c = cos_cache[rdim];
                if constexpr (rope_mode == RTC_ROPESTYLE_NEOX)
                {
                    float v1 = rtc_h_to_f(sh_head[offset + t]);
                    float v2 = rtc_h_to_f(sh_head[offset + t + partial_head_dim / 2]);
                    sh_head[offset + t]                        = rtc_f_to_h(v1 * c - v2 * s);
                    sh_head[offset + t + partial_head_dim / 2] = rtc_f_to_h(v2 * c + v1 * s);
                }
                else if constexpr (rope_mode == RTC_ROPESTYLE_GPTJ)
                {
                    rtc_half2* tptr = (rtc_half2*) (sh_head + offset + t * 2);
                    rtc_half2 v = *tptr;
                    float v1 = rtc_h2_lo_f(v);
                    float v2 = rtc_h2_hi_f(v);
                    *tptr = rtc_f2_to_h2(v1 * c - v2 * s, v2 * c + v1 * s);
                }
            }
        }
        __syncthreads();

        // apply_l4_scaling
        if (l4_scaling != 1.0f)
        {
            float sc = head_idx < num_heads_q ? l4_scaling : 1.0f;
            if (active && t < head_dim / 2)
            {
                rtc_half2* tptr = ((rtc_half2*) sh_head) + t;
                rtc_half2 v = *tptr;
                *tptr = rtc_f2_to_h2(rtc_h2_lo_f(v) * sc, rtc_h2_hi_f(v) * sc);
            }
            __syncthreads();
        }

        // store_head
        if (active && t < head_dim / 2)
            ((rtc_half2*) g_head_out_ptr)[t] = ((const rtc_half2*) sh_head)[t];
        __syncthreads();
    }
}

extern "C" __global__
void rope_rtc
(
    const rtc_half* __restrict__ q,
    rtc_half* __restrict__ out_q,
    const rtc_half* __restrict__ k,
    rtc_half* __restrict__ out_k,
    const float* __restrict__ inv_freq,
    const int bsz,
    const int seq_len,
    const int num_heads_q,
    const int num_heads_k,
    const int head_dim,
    const int q_head_stride,
    const int k_head_stride,
    const int partial_head_dim,
    const int position,
    const u32* __restrict__ positions,
    const u32* __restrict__ position_ids,
    float attn_factor,
    const void* __restrict__ q_norm,
    const void* __restrict__ k_norm,
    const float norm_eps,
    const float norm_constant_bias,
    const int inv_freq_table,
    const int inv_freq_stride,
    const float llama_4_scaling_beta,
    const int llama_4_scaling_original,
    int position_ids_stride,
    int rotate_dims,
    int rotate_offset
)
{
    rope_body<K_ROPE_MODE, (K_NORM_BF16 != 0)>(
        q, out_q, k, out_k, inv_freq, bsz, seq_len, num_heads_q, num_heads_k,
        head_dim, q_head_stride, k_head_stride, partial_head_dim, position,
        positions, position_ids, attn_factor, q_norm, k_norm, norm_eps,
        norm_constant_bias, inv_freq_table, inv_freq_stride,
        llama_4_scaling_beta, llama_4_scaling_original,
        position_ids_stride, rotate_dims, rotate_offset);
}

// ============================================================================================
// KERNEL_KIND 3: l4_scale_q_rtc (exact parameter layout matches GP_rope_* graph patch indices!)
// ============================================================================================

#elif KERNEL_KIND == 3

extern "C" __global__ __launch_bounds__(256)
void l4_scale_q_rtc
(
    rtc_half* __restrict__ q,
    const int seq_len,
    const int row_width,
    const int row_stride,
    const int position,
    const u32* __restrict__ positions,
    const u32* __restrict__ position_ids,
    const float llama_4_scaling_beta,
    const int llama_4_scaling_original,
    const int position_ids_stride
)
{
    int row = blockIdx.y;
    int batch = row / seq_len;
    int token_pos = row % seq_len;
    int pos = token_pos + position;
    if (positions)
        pos = token_pos + (int) positions[batch];
    else if (position_ids)
        pos = (int) position_ids[(batch * seq_len + token_pos) * position_ids_stride];

    float scaling = 1.0f + llama_4_scaling_beta * __logf(1.0f + (float) (pos / llama_4_scaling_original));
    scaling = rtc_h_to_f(rtc_f_to_h(scaling));

    int t = blockIdx.x * 256 + threadIdx.x;
    if (t >= row_width / 2) return;
    rtc_half2* ptr = (rtc_half2*) (q + (i64) row * row_stride) + t;
    rtc_half2 v = *ptr;
    *ptr = rtc_f2_to_h2(rtc_h2_lo_f(v) * scaling, rtc_h2_hi_f(v) * scaling);
}

#endif
