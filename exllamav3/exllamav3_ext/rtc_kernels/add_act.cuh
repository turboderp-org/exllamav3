// NVRTC / hipRTC elementwise add, copy2d, MoE bias add, and gated activation kernels
// (ported from add.cu, activation.cu, activation_kernels.cuh). Zero system headers.
//
// Compile-time macros:
//   KERNEL_KIND:
//     0  = add_rtc                    (K_TX, K_TY, K_TZ: 0=f16, 1=f32)
//     1  = copy2d_rtc                 (K_FP32)
//     2  = moe_bias_add_rtc           ()
//     3  = moe_bias_add_weighted_rtc  ()
//     4  = act_mul_rtc                (K_ACT: 0..5, K_FP32)
//     5  = softcap_swiglu_rtc         (K_FP32)
//     6  = xielu_rtc                  ()
//     7  = add_sigmoid_gate_rtc       ()
//     8  = mul_sigmoid_rtc            ()
//     9  = mul_sigmoid_broadcast_rtc  ()
//     10 = mul_softplus_broadcast_rtc ()
//     11 = add_sigmoid_proj_rtc       ()
//     12 = deinterleave_qg_rtc        ()

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif
#ifndef K_TX
#define K_TX 0
#endif
#ifndef K_TY
#define K_TY 0
#endif
#ifndef K_TZ
#define K_TZ 0
#endif
#ifndef K_FP32
#define K_FP32 0
#endif
#ifndef K_ACT
#define K_ACT 0
#endif

#define RTC_EL_ACT_SILU          0
#define RTC_EL_ACT_GELU          1
#define RTC_EL_ACT_RELU2         2
#define RTC_EL_ACT_SILU_OAI      3
#define RTC_EL_ACT_RELU          4
#define RTC_EL_ACT_CLAMPED_RELU2 5

RTC_INLINE float rtc_clamp_fp16_f(float v)
{
    return rtc_fmaxf(-65504.0f, rtc_fminf(65504.0f, v));
}

RTC_INLINE rtc_half2 rtc_f2_to_h2_clamped(float x, float y)
{
    return rtc_f2_to_h2(rtc_clamp_fp16_f(x), rtc_clamp_fp16_f(y));
}

RTC_INLINE float rtc_silu_f(float x)
{
    return x * rtc_fdiv(1.0f, 1.0f + __expf(-x));
}

RTC_INLINE float rtc_sigmoid_f(float x)
{
    return 1.0f / (1.0f + __expf(-x));
}

RTC_INLINE float rtc_gelu_f(float x)
{
    constexpr float c = 0.797884560803f;
    float tanh_arg = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + rtc_tanh_approx(tanh_arg));
}

RTC_INLINE float rtc_relu2_f(float x)
{
    float r = rtc_fmaxf(0.0f, x);
    return r * r;
}

RTC_INLINE float rtc_oai_swiglu_f(float g, float u, const float limit)
{
    if (limit != 0.0f)
    {
        g = rtc_fminf(g, limit);
        u = rtc_fminf(rtc_fmaxf(u, -limit), limit);
    }
    float glu = g * rtc_sigmoid_f(1.702f * g);
    return (u + 1.0f) * glu;
}

RTC_INLINE float rtc_softcap_swiglu_f(float g, float u, const float limit_g, const float limit_u)
{
    float gc = limit_g * tanhf(g / limit_g);
    float uc = limit_u * tanhf(u / limit_u);
    return gc * rtc_sigmoid_f(g) * uc;
}

RTC_INLINE float rtc_clamped_relu2_f(float x, const float c)
{
    if (x <= 0.0f) return 0.0f;
    float r = c * tanhf(x / c);
    return r * r;
}

// ============================================================================================
// KERNEL_KIND 0: add_rtc
// ============================================================================================

#if KERNEL_KIND == 0

template <bool X_FP32, bool Y_FP32, bool Z_FP32>
RTC_INLINE void add_body
(
    const void* __restrict__ x,
    const void* __restrict__ y,
    void* __restrict__ z,
    const u64 numel_x,
    const u64 numel_y
)
{
    u64 idx = (u64) blockIdx.x * 1024u + (u64) threadIdx.x;
    if (idx >= numel_x) return;
    u64 yidx = idx % numel_y;

    if constexpr (!X_FP32 && !Y_FP32)
    {
        rtc_half s = rtc_h_add(((const rtc_half*) x)[idx], ((const rtc_half*) y)[yidx]);
        if constexpr (Z_FP32) ((float*) z)[idx] = rtc_h_to_f(s);
        else                  ((rtc_half*) z)[idx] = s;
    }
    else
    {
        float a = X_FP32 ? ((const float*) x)[idx]  : rtc_h_to_f(((const rtc_half*) x)[idx]);
        float b = Y_FP32 ? ((const float*) y)[yidx] : rtc_h_to_f(((const rtc_half*) y)[yidx]);
        float s = a + b;
        if constexpr (Z_FP32) ((float*) z)[idx] = s;
        else                  ((rtc_half*) z)[idx] = rtc_f_to_h(s);
    }
}

extern "C" __global__ __launch_bounds__(1024)
void add_rtc
(
    const void* __restrict__ x,
    const void* __restrict__ y,
    void* __restrict__ z,
    const u64 numel_x,
    const u64 numel_y
)
{
    add_body<(K_TX != 0), (K_TY != 0), (K_TZ != 0)>(x, y, z, numel_x, numel_y);
}

// ============================================================================================
// KERNEL_KIND 1: copy2d_rtc
// ============================================================================================

#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(256)
void copy2d_rtc
(
    const void* __restrict__ src,
    void* __restrict__ dst,
    const int src_stride,
    const int dst_stride,
    const int width
)
{
    int col = blockIdx.x * 256 + threadIdx.x;
    int row = blockIdx.y;
    if (col >= width) return;
#if K_FP32
    ((float*) dst)[(i64) row * dst_stride + col] = ((const float*) src)[(i64) row * src_stride + col];
#else
    ((rtc_half*) dst)[(i64) row * dst_stride + col] = ((const rtc_half*) src)[(i64) row * src_stride + col];
#endif
}

// ============================================================================================
// KERNEL_KIND 2 & 3: moe_bias_add_rtc / moe_bias_add_weighted_rtc
// ============================================================================================

#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(256)
void moe_bias_add_rtc
(
    rtc_half* __restrict__ interm,
    const u64* __restrict__ bias_ptrs,
    const i64* __restrict__ sel,
    const int stride,
    const int width,
    const int min_expert,
    const int max_expert,
    const int packed
)
{
    int col = blockIdx.x * 256 + threadIdx.x;
    int k = blockIdx.y;
    if (col >= width) return;
    i64 e = sel[k];
    int row = k;
    if (min_expert >= 0)
    {
        if (e < min_expert || e >= max_expert) return;
        e -= min_expert;
        if (packed)
        {
            row = 0;
            for (int i = 0; i < k; ++i)
            {
                i64 ei = sel[i];
                if (ei >= min_expert && ei < max_expert) row++;
            }
        }
    }
    const rtc_half* b = (const rtc_half*) bias_ptrs[e];
    i64 i = (i64) row * stride + col;
    interm[i] = rtc_h_add(interm[i], b[col]);
}

#elif KERNEL_KIND == 3

extern "C" __global__ __launch_bounds__(256)
void moe_bias_add_weighted_rtc
(
    float* __restrict__ out,
    const u64* __restrict__ bias_ptrs,
    const i64* __restrict__ sel,
    const rtc_half* __restrict__ weights,
    const int num_sel,
    const int width,
    const int min_expert,
    const int max_expert,
    const int out_stride
)
{
    int col = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (col >= width) return;
    const i64* sel_t = sel + (i64) t * num_sel;
    const rtc_half* weights_t = weights + (i64) t * num_sel;
    float* out_t = out + (i64) t * out_stride;
    float acc = out_t[col];
    for (int k = 0; k < num_sel; ++k)
    {
        i64 e = sel_t[k];
        if (min_expert >= 0)
        {
            if (e < min_expert || e >= max_expert) continue;
            e -= min_expert;
        }
        const rtc_half* b = (const rtc_half*) bias_ptrs[e];
        acc += rtc_h_to_f(weights_t[k]) * rtc_h_to_f(b[col]);
    }
    out_t[col] = acc;
}

// ============================================================================================
// KERNEL_KIND 4: act_mul_rtc
// ============================================================================================

#elif KERNEL_KIND == 4

template <int ACT, bool FP32>
RTC_INLINE void act_mul_body
(
    const void* __restrict__ x,
    const void* __restrict__ y,
    rtc_half* __restrict__ z,
    const float act_limit,
    const u64 numel
)
{
    u64 idx = (u64) blockIdx.x * 256u + (u64) threadIdx.x;
    if (idx >= (numel >> 1)) return;

    float2 xf, yf;
    if constexpr (FP32)
    {
        xf = ((const float2*) x)[idx];
        yf = ((const float2*) y)[idx];
    }
    else
    {
        xf = rtc_h2_to_f2(((const rtc_half2*) x)[idx]);
        yf = rtc_h2_to_f2(((const rtc_half2*) y)[idx]);
    }

    if constexpr (ACT == RTC_EL_ACT_SILU_OAI)
    {
        xf.x = rtc_oai_swiglu_f(xf.x, yf.x, act_limit);
        xf.y = rtc_oai_swiglu_f(xf.y, yf.y, act_limit);
        ((rtc_half2*) z)[idx] = FP32 ? rtc_f2_to_h2_clamped(xf.x, xf.y) : rtc_f2_to_h2(xf.x, xf.y);
        return;
    }

    if constexpr (ACT == RTC_EL_ACT_CLAMPED_RELU2)
    {
        xf.x = rtc_clamped_relu2_f(xf.x, act_limit);
        xf.y = rtc_clamped_relu2_f(xf.y, act_limit);
        ((rtc_half2*) z)[idx] = FP32 ? rtc_f2_to_h2_clamped(xf.x, xf.y) : rtc_f2_to_h2(xf.x, xf.y);
        return;
    }

    if constexpr (ACT == RTC_EL_ACT_SILU)
    {
        xf.x = rtc_silu_f(xf.x);
        xf.y = rtc_silu_f(xf.y);
    }
    else if constexpr (ACT == RTC_EL_ACT_GELU)
    {
        xf.x = rtc_gelu_f(xf.x);
        xf.y = rtc_gelu_f(xf.y);
    }
    else if constexpr (ACT == RTC_EL_ACT_RELU2)
    {
        xf.x = rtc_relu2_f(xf.x);
        xf.y = rtc_relu2_f(xf.y);
    }
    else if constexpr (ACT == RTC_EL_ACT_RELU)
    {
        xf.x = rtc_fmaxf(0.0f, xf.x);
        xf.y = rtc_fmaxf(0.0f, xf.y);
    }

    if (act_limit != 0.0f)
    {
        yf.x = rtc_fminf(rtc_fmaxf(yf.x, -act_limit), act_limit);
        yf.y = rtc_fminf(rtc_fmaxf(yf.y, -act_limit), act_limit);
        xf.x = rtc_fminf(xf.x, act_limit);
        xf.y = rtc_fminf(xf.y, act_limit);
    }

    xf.x *= yf.x;
    xf.y *= yf.y;
    ((rtc_half2*) z)[idx] = FP32 ? rtc_f2_to_h2_clamped(xf.x, xf.y) : rtc_f2_to_h2(xf.x, xf.y);
}

extern "C" __global__ __launch_bounds__(256)
void act_mul_rtc
(
    const void* __restrict__ x,
    const void* __restrict__ y,
    rtc_half* __restrict__ z,
    const float act_limit,
    const u64 numel
)
{
    act_mul_body<K_ACT, (K_FP32 != 0)>(x, y, z, act_limit, numel);
}

// ============================================================================================
// KERNEL_KIND 5: softcap_swiglu_rtc
// ============================================================================================

#elif KERNEL_KIND == 5

extern "C" __global__ __launch_bounds__(256)
void softcap_swiglu_rtc
(
    const void* __restrict__ x,
    const void* __restrict__ y,
    rtc_half* __restrict__ z,
    const float limit_g,
    const float limit_u,
    const u64 numel
)
{
    u64 idx = (u64) blockIdx.x * 256u + (u64) threadIdx.x;
    if (idx >= (numel >> 1)) return;
#if K_FP32
    float2 xf = ((const float2*) x)[idx];
    float2 yf = ((const float2*) y)[idx];
    xf.x = rtc_softcap_swiglu_f(xf.x, yf.x, limit_g, limit_u);
    xf.y = rtc_softcap_swiglu_f(xf.y, yf.y, limit_g, limit_u);
    ((rtc_half2*) z)[idx] = rtc_f2_to_h2_clamped(xf.x, xf.y);
#else
    float2 xf = rtc_h2_to_f2(((const rtc_half2*) x)[idx]);
    float2 yf = rtc_h2_to_f2(((const rtc_half2*) y)[idx]);
    xf.x = rtc_softcap_swiglu_f(xf.x, yf.x, limit_g, limit_u);
    xf.y = rtc_softcap_swiglu_f(xf.y, yf.y, limit_g, limit_u);
    ((rtc_half2*) z)[idx] = rtc_f2_to_h2(xf.x, xf.y);
#endif
}

// ============================================================================================
// KERNEL_KIND 6: xielu_rtc
// ============================================================================================

#elif KERNEL_KIND == 6

RTC_INLINE float rtc_xielu_f(float x, float alpha_p, float alpha_n)
{
    constexpr float eps = -9.9838e-07f;
    constexpr float beta = 0.5f;
    return x > 0.0f
        ? alpha_p * x * x + beta * x
        : (expm1f(rtc_fminf(x, eps)) - x) * alpha_n + beta * x;
}

extern "C" __global__ __launch_bounds__(256)
void xielu_rtc
(
    const float* __restrict__ x,
    rtc_half* __restrict__ y,
    const u64 numel,
    float alpha_p,
    float alpha_n
)
{
    u64 idx = (u64) blockIdx.x * 256u + (u64) threadIdx.x;
    if (idx >= (numel >> 1)) return;
    float2 x2 = ((const float2*) x)[idx];
    x2.x = rtc_xielu_f(x2.x, alpha_p, alpha_n);
    x2.y = rtc_xielu_f(x2.y, alpha_p, alpha_n);
    ((rtc_half2*) y)[idx] = rtc_f2_to_h2_clamped(x2.x, x2.y);
}

// ============================================================================================
// KERNEL_KIND 7..12: sigmoid/softplus gates & deinterleave_qg
// ============================================================================================

#elif KERNEL_KIND == 7

extern "C" __global__ __launch_bounds__(256)
void add_sigmoid_gate_rtc
(
    const float* __restrict__ px,
    const float* __restrict__ py,
    float* __restrict__ pz,
    const u64 numel,
    const u64 dim
)
{
    u64 idx = (u64) blockIdx.x * 256u + (u64) threadIdx.x;
    if (idx >= numel) return;
    u64 gidx = idx / dim;
    pz[idx] += px[idx] * rtc_sigmoid_f(py[gidx]);
}

#elif KERNEL_KIND == 8

extern "C" __global__ __launch_bounds__(256)
void mul_sigmoid_rtc
(
    rtc_half* __restrict__ x,
    const rtc_half* __restrict__ y,
    const u64 numel
)
{
    u64 idx = (u64) blockIdx.x * 256u + (u64) threadIdx.x;
    if (idx >= (numel >> 1)) return;
    float2 xf = rtc_h2_to_f2(((const rtc_half2*) x)[idx]);
    float2 yf = rtc_h2_to_f2(((const rtc_half2*) y)[idx]);
    ((rtc_half2*) x)[idx] = rtc_f2_to_h2(xf.x * rtc_sigmoid_f(yf.x), xf.y * rtc_sigmoid_f(yf.y));
}

#elif KERNEL_KIND == 9

extern "C" __global__ __launch_bounds__(256)
void mul_sigmoid_broadcast_rtc
(
    rtc_half* __restrict__ x,
    const rtc_half* __restrict__ y,
    const u64 numel,
    const u64 dim
)
{
    u64 idx = (u64) blockIdx.x * 256u + (u64) threadIdx.x;
    if (idx >= (numel >> 1)) return;
    u64 y_idx = (idx * 2u) / dim;
    float g = rtc_sigmoid_f(rtc_h_to_f(y[y_idx]));
    float2 xf = rtc_h2_to_f2(((const rtc_half2*) x)[idx]);
    ((rtc_half2*) x)[idx] = rtc_f2_to_h2(xf.x * g, xf.y * g);
}

#elif KERNEL_KIND == 10

extern "C" __global__ __launch_bounds__(256)
void mul_softplus_broadcast_rtc
(
    rtc_half* __restrict__ x,
    const rtc_half* __restrict__ y,
    const u64 numel,
    const u64 dim
)
{
    u64 idx = (u64) blockIdx.x * 256u + (u64) threadIdx.x;
    if (idx >= (numel >> 1)) return;
    u64 y_idx = (idx * 2u) / dim;
    float yv = rtc_h_to_f(y[y_idx]);
    float g = rtc_fmaxf(yv, 0.0f) + log1pf(__expf(-rtc_fabsf(yv)));
    float2 xf = rtc_h2_to_f2(((const rtc_half2*) x)[idx]);
    ((rtc_half2*) x)[idx] = rtc_f2_to_h2(xf.x * g, xf.y * g);
}

#elif KERNEL_KIND == 11

extern "C" __global__ __launch_bounds__(1024)
void add_sigmoid_proj_rtc
(
    const float* __restrict__ px,
    const rtc_half* __restrict__ py,
    float* __restrict__ pz,
    const rtc_half* __restrict__ pw,
    const u64 bsz,
    const u64 dim
)
{
    u64 b = (u64) blockIdx.x;
    int t = threadIdx.x;
    const float* pxb = px + dim * b;
    const rtc_half* pyb = py + dim * b;
    float* pzb = pz + dim * b;

    float yw = 0.0f;
    for (u64 idx = (u64) t; idx < dim; idx += 1024u)
        yw += rtc_h_to_f(pw[idx]) * rtc_h_to_f(pyb[idx]);
    yw = rtc_block_reduce_sum_broadcast_f(yw, 1024);
    float syw = rtc_sigmoid_f(yw);

    if (syw < 1e-8f) return;

    for (u64 idx = (u64) t; idx < dim; idx += 1024u)
        pzb[idx] += pxb[idx] * syw;
}

#elif KERNEL_KIND == 12

extern "C" __global__ __launch_bounds__(256)
void deinterleave_qg_rtc
(
    const uint4* __restrict__ qg,
    uint4* __restrict__ q,
    uint4* __restrict__ g,
    const int hd8,
    const u64 n8
)
{
    u64 i = (u64) blockIdx.x * 256u + (u64) threadIdx.x;
    if (i >= n8) return;
    u64 d = i % (u64) hd8;
    u64 h = i / (u64) hd8;
    u64 src = h * 2u * (u64) hd8 + d;
    q[i] = qg[src];
    g[i] = qg[src + (u64) hd8];
}

#endif
