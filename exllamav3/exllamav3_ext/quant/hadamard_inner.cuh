#pragma once
#include "../compat.cuh"

#define ACT_SILU 0
#define ACT_GELU 1
// Non-gated relu2 (NemotronH): the g input is unused (its GEMM is skipped by the caller); the
// gate lane is set to relu(u) so the gate multiply below yields relu(u) * u = relu^2(u) exactly
#define ACT_RELU2_NOGATE 2
// Inkling2 softcapped swiglu: softcap(g, act_limit) * sigmoid(g) * softcap(u, act_limit2) with
// softcap(x, c) = c * tanh(x / c); the limits are the softcaps, not clamps
#define ACT_SOFTCAP 5
// NemoChonk non-gated clamped relu2: relu(act_limit * tanh(u / act_limit))^2
#define ACT_CLAMPED_RELU2_NOGATE 6

// Hadamard transform 128-element vector across one warp, with optional pre and post scales

__device__ inline half hreduce(half2 x)
{
    return __hadd(__low2half(x), __high2half(x));
}

__device__ inline void shuffle_had_f4x32(float& h0, float& h1, float& h2, float& h3, const int lane_id)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
    {
        const float sign = (lane_id & i) ? -1.0f : 1.0f;
        h0 = fmaf(h0, sign, __shfl_xor_sync(0xffffffffu, h0, i));
        h1 = fmaf(h1, sign, __shfl_xor_sync(0xffffffffu, h1, i));
        h2 = fmaf(h2, sign, __shfl_xor_sync(0xffffffffu, h2, i));
        h3 = fmaf(h3, sign, __shfl_xor_sync(0xffffffffu, h3, i));
    }
}

__device__ inline void shuffle_had_f2x32(float& v, float& w, const int lane_id)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
    {
        const float sign = (lane_id & i) ? -1.0f : 1.0f;
        v = fmaf(v, sign, __shfl_xor_sync(0xffffffffu, v, i));
        w = fmaf(w, sign, __shfl_xor_sync(0xffffffffu, w, i));
    }
}

__device__ inline float shuffle_had_fx32(float v, const int lane_id)
{
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
    {
        const float sign = (lane_id & i) ? -1.0f : 1.0f;
        v = fmaf(v, sign, __shfl_xor_sync(0xffffffffu, v, i));
    }
    return v;
}

#if !defined(USE_ROCM) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
__device__ __forceinline__ uint32_t had_pack_h2(float a, float b)
{
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float4 had_mma_m16n8k16_zero(uint2 a_ps, uint32_t b0, uint32_t b1)
{
    float4 d;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
        : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
        : "r"(a_ps.x), "r"(a_ps.x), "r"(a_ps.x), "r"(a_ps.y),
          "r"(b0), "r"(b1),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
    return d;
}

__device__ __forceinline__ float4 had_mma_m16n8k16_ab_zero(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    float4 d;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
        : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
    return d;
}

// Zero-shuffle warp Tensor Core Sylvester H_128 (2 independent H_128 blocks per 256-elem warp tile).
// Stage 1 applies H_16/4 (mag = 0.25f, exact power-of-2 -> orthonormal, no fp16 overflow);
// Stage 2 applies H_8 (mag = 1.0f) into fp32 accumulators (total factor = 0.25 * H_128).
template <bool First>
__device__ __forceinline__ uint2 had_sylvester_mma_ps_128(int lane)
{
    constexpr float mag = First ? 0.25f : 1.0f;
    constexpr unsigned keep = First ? 0u : 4u;
    const unsigned m = unsigned(lane) >> 2;
    const unsigned k = (unsigned(lane) & 3u) << 1;
    const unsigned neg = (__popc(m & k & ~keep) & 1u) * 0x80008000u;
    unsigned p = had_pack_h2(mag, mag) ^ neg ^ ((m & 1u) << 31);
    unsigned s = p ^ 0x80008000u;
    if constexpr (keep != 0u)
    {
        if ((m ^ k) & keep) p = s = 0u;
    }
    return make_uint2(p, s);
}

__device__ __forceinline__ uint4 had_mul_u4_h2(uint4 v, uint4 sc)
{
    __half2 a0 = __hmul2(*reinterpret_cast<const __half2*>(&v.x), *reinterpret_cast<const __half2*>(&sc.x));
    __half2 a1 = __hmul2(*reinterpret_cast<const __half2*>(&v.y), *reinterpret_cast<const __half2*>(&sc.y));
    __half2 a2 = __hmul2(*reinterpret_cast<const __half2*>(&v.z), *reinterpret_cast<const __half2*>(&sc.z));
    __half2 a3 = __hmul2(*reinterpret_cast<const __half2*>(&v.w), *reinterpret_cast<const __half2*>(&sc.w));
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&a0),
        *reinterpret_cast<const uint32_t*>(&a1),
        *reinterpret_cast<const uint32_t*>(&a2),
        *reinterpret_cast<const uint32_t*>(&a3));
}

__device__ __forceinline__ uint4 had_mma_128_tile(uint4 raw, uint2 h0_ps, uint2 h1_ps, float mma_scale)
{
    const float4 u = had_mma_m16n8k16_zero(h0_ps, raw.x, raw.y);
    const float4 w = had_mma_m16n8k16_zero(h0_ps, raw.z, raw.w);
    const float4 a = had_mma_m16n8k16_zero(h1_ps, had_pack_h2(u.x, u.y), had_pack_h2(w.x, w.y));
    const float4 b = had_mma_m16n8k16_zero(h1_ps, had_pack_h2(u.z, u.w), had_pack_h2(w.z, w.w));
    return make_uint4(
        had_pack_h2(a.x * mma_scale, a.y * mma_scale),
        had_pack_h2(b.x * mma_scale, b.y * mma_scale),
        had_pack_h2(a.z * mma_scale, a.w * mma_scale),
        had_pack_h2(b.z * mma_scale, b.w * mma_scale));
}

__device__ __forceinline__ uint4 had_mma_128_tile_amax(
    uint4 raw, uint2 h0_ps, uint2 h1_ps, float mma_scale, float& amax, bool valid)
{
    const float4 u = had_mma_m16n8k16_zero(h0_ps, raw.x, raw.y);
    const float4 w = had_mma_m16n8k16_zero(h0_ps, raw.z, raw.w);
    const float4 a = had_mma_m16n8k16_zero(h1_ps, had_pack_h2(u.x, u.y), had_pack_h2(w.x, w.y));
    const float4 b = had_mma_m16n8k16_zero(h1_ps, had_pack_h2(u.z, u.w), had_pack_h2(w.z, w.w));
    const float a0 = a.x * mma_scale;
    const float a1 = a.y * mma_scale;
    const float a2 = a.z * mma_scale;
    const float a3 = a.w * mma_scale;
    const float b0 = b.x * mma_scale;
    const float b1 = b.y * mma_scale;
    const float b2 = b.z * mma_scale;
    const float b3 = b.w * mma_scale;
    if (valid)
    {
        const float m0 = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
        const float m1 = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
        amax = fmaxf(amax, fmaxf(m0, m1));
    }
    return make_uint4(
        had_pack_h2(a0, a1),
        had_pack_h2(b0, b1),
        had_pack_h2(a2, a3),
        had_pack_h2(b2, b3));
}
#endif

__device__ inline half2 shuffle_had_h2x32(half2 v, int lane_id)
{
    for (int i = 1; i < 32; i <<= 1)
    {
        half2 pv = __shfl_xor_sync(0xffffffff, v, i);
        uint32_t* vi = reinterpret_cast<uint32_t*>(&v);
        int32_t sfm = -static_cast<int16_t>(lane_id & i) >> 31;
        *vi ^= (sfm & 0x80008000);
        v = __hadd2(v, pv);
    }
    return v;
}

// Half vector, half scales

template <bool pre_scale, bool post_scale>
inline __device__
void had_hf_r_128_inner
(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const float r_scale
)
{
    int t = threadIdx.x & 31;

    // Load
    half4 v = ((half4*) input_ptr)[t];

    // Pre scale
    if constexpr (pre_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }

    // 4 element had
    float v0 = __half2float(__low2half(v.x));
    float v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y));
    float v3 = __half2float(__high2half(v.y));
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    // 32 element had, warp shuffle
    shuffle_had_f4x32(h0, h1, h2, h3, t);
    v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);

    // Post scale
    if constexpr (post_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }

    // Store
    ((half4*) output_ptr)[t] = v;
}

// Float vector, half scales

template <bool pre_scale, bool post_scale>
inline __device__
void had_ff_r_128_inner
(
    const float* __restrict__ input_ptr,
    float* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const float r_scale
)
{
    int t = threadIdx.x & 31;

    // Load
    float4 v = ((float4*) input_ptr)[t];

    // Pre scale
    if constexpr (pre_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        v.x *= __low2float(scales.x);
        v.y *= __high2float(scales.x);
        v.z *= __low2float(scales.y);
        v.w *= __high2float(scales.y);
    }

    // 4 element had
    float v0 = v.x;
    float v1 = v.y;
    float v2 = v.z;
    float v3 = v.w;
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;

    // 32 element had, warp shuffle
    shuffle_had_f4x32(v.x, v.y, v.z, v.w, t);
    v.x *= r_scale;
    v.y *= r_scale;
    v.z *= r_scale;
    v.w *= r_scale;

    // Post scale
    if constexpr (post_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        v.x *= __low2float(scales.x);
        v.y *= __high2float(scales.x);
        v.z *= __low2float(scales.y);
        v.w *= __high2float(scales.y);
    }

    // Store
    ((float4*) output_ptr)[t] = v;
}

// Float vector, half scales, half output

template <bool pre_scale, bool post_scale>
inline __device__
void had_fh_r_128_inner
(
    const float* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const float r_scale
)
{
    int t = threadIdx.x & 31;

    // Load
    float4 v = ((float4*) input_ptr)[t];

    // Pre scale
    if constexpr (pre_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        v.x *= __low2float(scales.x);
        v.y *= __high2float(scales.x);
        v.z *= __low2float(scales.y);
        v.w *= __high2float(scales.y);
    }

    // 4 element had
    float v0 = v.x;
    float v1 = v.y;
    float v2 = v.z;
    float v3 = v.w;
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;

    // 32 element had, warp shuffle
    shuffle_had_f4x32(v.x, v.y, v.z, v.w, t);
    v.x *= r_scale;
    v.y *= r_scale;
    v.z *= r_scale;
    v.w *= r_scale;

    half4 o;
    o.x = __floats2half2_rn(v.x, v.y);
    o.y = __floats2half2_rn(v.z, v.w);

    // Post scale
    if constexpr (post_scale)
    {
        int i = blockIdx.y * 32 + t;
        half4 scales = ((half4*) scale)[i];
        o.x = __hmul2(o.x, scales.x);
        o.y = __hmul2(o.y, scales.y);
    }

    // Store
    ((half4*) output_ptr)[t] = o;
}

// Fused op: o <- in_had(silu(out_had(g)) * out_had(u))

inline __device__
void had_hf_r_128_guad_inner
(
    const half* __restrict__ input_ptr_g,
    const half* __restrict__ input_ptr_u,
    half* __restrict__ output_ptr,
    const half* __restrict__ post_scale_g,
    const half* __restrict__ post_scale_u,
    const half* __restrict__ pre_scale_d,
    const float r_scale,
    const float act_limit,
    const float act_limit2,
    const int act_function
)
{
    int t = threadIdx.x & 31;

    auto had = [&](half4& v)
    {
        // 4 element had
        float v0 = __half2float(__low2half(v.x));
        float v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y));
        float v3 = __half2float(__high2half(v.y));
        float s0 = v0 + v1;
        float d0 = v0 - v1;
        float s1 = v2 + v3;
        float d1 = v2 - v3;
        float h0 = s0 + s1;
        float h1 = d0 + d1;
        float h2 = s0 - s1;
        float h3 = d0 - d1;

        // 32 element had, warp shuffle
        shuffle_had_f4x32(h0, h1, h2, h3, t);
        v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
        v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);

        return v;
    };

    auto _silu = [&](const half2& x)
    {
        half2 one = __float2half2_rn(1.0f);
        half2 neg_x = __hneg2(x);
        half2 e = h2exp(neg_x);
        half2 sum = __hadd2(one, e);
        half2 r = h2rcp(sum);
        half2 result = __hmul2(x, r);
        return result;
    };

    auto _gelu = [&](const half2& x)
    {
        float2 xf = __half22float2(x);
        const float c = 0.797884560803f;  // sqrt(2/Pi)
        xf.x = 0.5f * xf.x * (1.0f + tanh_opt(c * (xf.x + 0.044715f * xf.x * xf.x * xf.x)));
        xf.y = 0.5f * xf.y * (1.0f + tanh_opt(c * (xf.y + 0.044715f * xf.y * xf.y * xf.y)));
        return __float22half2_rn(xf);
    };

    // Load. In non-gated mode the g buffer holds no data (its GEMM is skipped); the gate lane
    // is synthesized from u in the activation switch below
    half4 vg = {};
    half4 vu = ((half4*) input_ptr_u)[t];

    // Hadamard
    vu = had(vu);

    // Post scale
    int i = blockIdx.y * 32 + t;
    half4 scales_u = ((half4*) post_scale_u)[i];
    vu.x = __hmul2(vu.x, scales_u.x);
    vu.y = __hmul2(vu.y, scales_u.y);

    if (act_function != ACT_RELU2_NOGATE && act_function != ACT_CLAMPED_RELU2_NOGATE)
    {
        vg = ((half4*) input_ptr_g)[t];
        vg = had(vg);
        half4 scales_g = ((half4*) post_scale_g)[i];
        vg.x = __hmul2(vg.x, scales_g.x);
        vg.y = __hmul2(vg.y, scales_g.y);
    }

    // Activation
    switch (act_function)
    {
        case ACT_SILU:
            vg.x = _silu(vg.x);
            vg.y = _silu(vg.y);
            break;

        case ACT_GELU:
            vg.x = _gelu(vg.x);
            vg.y = _gelu(vg.y);
            break;

        case ACT_RELU2_NOGATE:
            vg.x = __hmax2(vu.x, __float2half2_rn(0.0f));
            vg.y = __hmax2(vu.y, __float2half2_rn(0.0f));
            break;

        case ACT_CLAMPED_RELU2_NOGATE:
        {
            auto cr = [&](const half2& x)
            {
                float2 f = __half22float2(x);
                f.x = f.x > 0.0f ? act_limit * tanhf(f.x / act_limit) : 0.0f;
                f.y = f.y > 0.0f ? act_limit * tanhf(f.y / act_limit) : 0.0f;
                return __float22half2_rn(f);
            };
            vg.x = vu.x = cr(vu.x);
            vg.y = vu.y = cr(vu.y);
            break;
        }

        case ACT_SOFTCAP:
        {
            // Gate lane <- softcap(g) * sigmoid(g), up lane <- softcap(u), in fp32
            auto gate = [&](const half2& x)
            {
                float2 f = __half22float2(x);
                f.x = act_limit * tanhf(f.x / act_limit) / (1.0f + __expf(-f.x));
                f.y = act_limit * tanhf(f.y / act_limit) / (1.0f + __expf(-f.y));
                return __float22half2_rn(f);
            };
            auto up = [&](const half2& x)
            {
                float2 f = __half22float2(x);
                f.x = act_limit2 * tanhf(f.x / act_limit2);
                f.y = act_limit2 * tanhf(f.y / act_limit2);
                return __float22half2_rn(f);
            };
            vg.x = gate(vg.x);
            vg.y = gate(vg.y);
            vu.x = up(vu.x);
            vu.y = up(vu.y);
            break;
        }

        default:
            break;
    }

    // Optional activation limits
    if (act_limit != 0.0f && act_function != ACT_SOFTCAP && act_function != ACT_CLAMPED_RELU2_NOGATE)
    {
        vu.x = __hmax2(vu.x, __float2half2_rn(-act_limit));
        vu.y = __hmax2(vu.y, __float2half2_rn(-act_limit));
        vu.x = __hmin2(vu.x, __float2half2_rn(act_limit));
        vu.y = __hmin2(vu.y, __float2half2_rn(act_limit));
        vg.x = __hmin2(vg.x, __float2half2_rn(act_limit));
        vg.y = __hmin2(vg.y, __float2half2_rn(act_limit));
    }

    // Gate
    vg.x = __hmul2(vg.x, vu.x);
    vg.y = __hmul2(vg.y, vu.y);

    // Pre scale (d)
    half4 scales_d = ((half4*) pre_scale_d)[i];
    vg.x = __hmul2(vg.x, scales_d.x);
    vg.y = __hmul2(vg.y, scales_d.y);

    // Hadamard
    vg = had(vg);

    // Store
    ((half4*) output_ptr)[t] = vg;
}

// Fused op: o += float(out_had(i)), atomic (ATOMIC) or o = float(out_had(i)), plain store

template <bool ATOMIC>
inline __device__
void had_hf_r_128_d_inner
(
    const half* __restrict__ input_ptr,
    float* __restrict__ output_ptr,
    const half* __restrict__ post_scale,
    const float r_scale
)
{
    int t = threadIdx.x & 31;

    // Load
    half4 v = ((half4*) input_ptr)[t];

    // 4 element had
    float v0 = __half2float(__low2half(v.x));
    float v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y));
    float v3 = __half2float(__high2half(v.y));
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    // 32 element had, warp shuffle
    shuffle_had_f4x32(h0, h1, h2, h3, t);
    h0 *= r_scale;
    h1 *= r_scale;
    h2 *= r_scale;
    h3 *= r_scale;

    // Post scale
    int i = blockIdx.y * 32 + t;
    half4 scales = ((half4*) post_scale)[i];
    h0 *= __low2float(scales.x);
    h1 *= __high2float(scales.x);
    h2 *= __low2float(scales.y);
    h3 *= __high2float(scales.y);

    // Reshuffle in shmem for coalesced store with atomicAdd
    extern __shared__ float temp_shared[];
    int warp_id = threadIdx.x / 32;
    float* sh = temp_shared + warp_id * 128;
    sh[t * 4 + 0] = h0;
    sh[t * 4 + 1] = h1;
    sh[t * 4 + 2] = h2;
    sh[t * 4 + 3] = h3;
    __syncwarp();
    if constexpr (ATOMIC)
    {
        atomicAdd(output_ptr +  0 + t, sh[ 0 + t]);
        atomicAdd(output_ptr + 32 + t, sh[32 + t]);
        atomicAdd(output_ptr + 64 + t, sh[64 + t]);
        atomicAdd(output_ptr + 96 + t, sh[96 + t]);
    }
    else
    {
        output_ptr[ 0 + t] = sh[ 0 + t];
        output_ptr[32 + t] = sh[32 + t];
        output_ptr[64 + t] = sh[64 + t];
        output_ptr[96 + t] = sh[96 + t];
    }
}
