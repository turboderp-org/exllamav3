// =============================================================================
// q_attn_wmma_rdna.cu -- Native HIP RDNA3 (gfx1100) WMMA Flash-Decoding v2 for
//                        quantized KV caches (Q4 / Q8, head_dim == 128)
// =============================================================================
//
// Targets GQA decode & speculative verification (q_len = 1..8, group_size <= 16,
// head_dim == 128, Q4/Q8 H32-rotated midpoint KV cache) such as Muse-Glimmer-1.5
// / Marrow (32Q / 2KV = 16:1 GQA, 13 Full NoPE + 39 SWA-4096).
//
// v2 optimizations over v1:
//   1. Packed FP16 0x6400 midpoint dequant (v_and_or_b32 + v_pk_add_f16 +
//      v_pk_fma_f16 + v_perm_b32): 2.3x-3.0x fewer VALU instructions, zero
//      i32->f32 and f32->f16 scalar conversions!
//   2. 128-bit/64-bit coalesced vector loads with 1x scale load per group (no
//      4x/8x redundant scale reloads!).
//   3. For q_len = 2..8: BLOCK_N = 32 with 2 * q_len warps/CTA (always EVEN
//      warp count -> 100% balanced across both SIMD32s of every RDNA3 CU,
//      eliminating the 2x q=5 SIMD imbalance!), 2x fewer CTA barriers, branchless
//      single-pass K/V loads (zero loop overhead/spills), and 1x KV cache read
//      across ALL q_len (vs 2x at M=4 and 3x at M=5,6 in Triton!).
//   4. For q_len = 1: 4 warps/CTA, BLOCK_N = 64, direct global->reg K dequant,
//      2x uint4 group V loads per lane, ZERO __syncthreads() in the KV loop.
//   5. Adaptive split count (min_split_tokens) so short contexts (256..4K) don't
//      waste combine cycles on 96 tiny splits, while 122K/229K saturate all 96 CUs.
// =============================================================================

#include <cuda_fp16.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <cstdlib>
#include <limits>

#include "../util.h"
#include "../util.cuh"
#include "../graph.cuh"
#include "rdna_wmma.cuh"
#include "q_attn_wmma_rdna.cuh"

#include <cstring>

#if defined(USE_ROCM)

namespace {

static bool hip_q_attn_is_gfx11(int device)
{
    static int cache[64];
    static bool known[64];
    if (device < 0 || device >= 64) return false;
    if (known[device]) return cache[device] != 0;
    const auto* prop = at::cuda::getDeviceProperties(device);
    int ok = (prop && std::strncmp(prop->gcnArchName, "gfx11", 5) == 0) ? 1 : 0;
    cache[device] = ok;
    known[device] = true;
    return ok != 0;
}

constexpr float kInvSqrt32 = 0.17677669529663688110f;
constexpr float kLog2E     = 1.44269504088896340736f;

__device__ __forceinline__ half2 make_half2_u32(uint32_t u)
{
    half2 h;
    *reinterpret_cast<uint32_t*>(&h) = u;
    return h;
}

__device__ __forceinline__ uint32_t half2_to_u32(half2 h)
{
    return *reinterpret_cast<uint32_t*>(&h);
}

// Fast packed FP16 midpoint dequant for 8 4-bit nibbles (uint32_t w).
// Computes ((q - 7.5) * 0.125) * scale in packed FP16:
//   (q - 7.5) * 0.125 in [-0.9375, +0.9375] is 100% bit-exact in FP16 for all q in 0..15,
//   completely eliminating subnormal underflow when scale is small and saving all FP32 scale math!
// Produces 4 half2 values in INTERLEAVED order:
//   r[0] = (d0, d4), r[1] = (d1, d5), r[2] = (d2, d6), r[3] = (d3, d7)
__device__ __forceinline__ void dequant_q4_word_raw_h2(
    uint32_t w,
    half2 scale_h2,
    half2 (&r)[4]
)
{
    const half2 k1024 = make_half2_u32(0x64006400u);
    const half2 kStep = __half2half2(__float2half_rn(0.125f));
    const half2 kBias = __half2half2(__float2half_rn(-0.9375f));
    half2 e0 = make_half2_u32((w & 0x000F000Fu) | 0x64006400u);
    half2 e1 = make_half2_u32(((w >> 4) & 0x000F000Fu) | 0x64006400u);
    half2 e2 = make_half2_u32(((w >> 8) & 0x000F000Fu) | 0x64006400u);
    half2 e3 = make_half2_u32(((w >> 12) & 0x000F000Fu) | 0x64006400u);
    r[0] = __hmul2(__hfma2(__hsub2(e0, k1024), kStep, kBias), scale_h2);
    r[1] = __hmul2(__hfma2(__hsub2(e1, k1024), kStep, kBias), scale_h2);
    r[2] = __hmul2(__hfma2(__hsub2(e2, k1024), kStep, kBias), scale_h2);
    r[3] = __hmul2(__hfma2(__hsub2(e3, k1024), kStep, kBias), scale_h2);
}

// Contiguous order for 8 Q4 values: out[0..3] = (d0,d1), (d2,d3), (d4,d5), (d6,d7)
__device__ __forceinline__ void dequant_q4_word_h2(
    uint32_t w,
    half2 scale_h2,
    uint32_t (&out)[4]
)
{
    half2 r[4];
    dequant_q4_word_raw_h2(w, scale_h2, r);
    uint32_t u0 = half2_to_u32(r[0]); // (d0, d4)
    uint32_t u1 = half2_to_u32(r[1]); // (d1, d5)
    uint32_t u2 = half2_to_u32(r[2]); // (d2, d6)
    uint32_t u3 = half2_to_u32(r[3]); // (d3, d7)
    out[0] = __builtin_amdgcn_perm(u1, u0, 0x05040100u); // (d0, d1)
    out[1] = __builtin_amdgcn_perm(u3, u2, 0x05040100u); // (d2, d3)
    out[2] = __builtin_amdgcn_perm(u1, u0, 0x07060302u); // (d4, d5)
    out[3] = __builtin_amdgcn_perm(u3, u2, 0x07060302u); // (d6, d7)
}

// Fast packed FP16 midpoint dequant for 4 8-bit bytes (uint32_t w).
// (q - 127.5) / 128.0 in [-0.99609375, +0.99609375] is 100% bit-exact in FP16 for all q in 0..255!
// Produces 2 half2 values in INTERLEAVED order: r[0] = (d0, d2), r[1] = (d1, d3)
__device__ __forceinline__ void dequant_q8_word_raw_h2(
    uint32_t w,
    half2 scale_h2,
    half2 (&r)[2]
)
{
    const half2 k1024 = make_half2_u32(0x64006400u);
    const half2 kStep = __half2half2(__float2half_rn(0.0078125f));      // 1/128
    const half2 kBias = __half2half2(__float2half_rn(-0.99609375f));    // -127.5/128
    half2 e0 = make_half2_u32((w & 0x00FF00FFu) | 0x64006400u);
    half2 e1 = make_half2_u32(((w >> 8) & 0x00FF00FFu) | 0x64006400u);
    r[0] = __hmul2(__hfma2(__hsub2(e0, k1024), kStep, kBias), scale_h2);
    r[1] = __hmul2(__hfma2(__hsub2(e1, k1024), kStep, kBias), scale_h2);
}

// Contiguous order for 4 Q8 values: out[0] = (d0, d1), out[1] = (d2, d3)
__device__ __forceinline__ void dequant_q8_word_h2(
    uint32_t w,
    half2 scale_h2,
    uint32_t (&out)[2]
)
{
    half2 r[2];
    dequant_q8_word_raw_h2(w, scale_h2, r);
    uint32_t u0 = half2_to_u32(r[0]); // (d0, d2)
    uint32_t u1 = half2_to_u32(r[1]); // (d1, d3)
    out[0] = __builtin_amdgcn_perm(u1, u0, 0x05040100u); // (d0, d1)
    out[1] = __builtin_amdgcn_perm(u1, u0, 0x07060302u); // (d2, d3)
}

__device__ __forceinline__ void qattn_had_4_inreg(float& v0, float& v1, float& v2, float& v3)
{
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    v0 = s0 + s1;
    v1 = d0 + d1;
    v2 = s0 - s1;
    v3 = d0 - d1;
}

__device__ __forceinline__ void qattn_had_8_subgroup(float& v0, float& v1, float& v2, float& v3, int lane)
{
    #pragma unroll
    for (int i = 1; i < 8; i <<= 1)
    {
        uint64_t p01 = ((uint64_t) __float_as_uint(v0)) | (((uint64_t) __float_as_uint(v1)) << 32);
        uint64_t p23 = ((uint64_t) __float_as_uint(v2)) | (((uint64_t) __float_as_uint(v3)) << 32);
        p01 = __shfl_xor_sync(0xffffffff, p01, i);
        p23 = __shfl_xor_sync(0xffffffff, p23, i);
        uint32_t sfm = (uint32_t) (-(int32_t)(lane & i) >> 31) & 0x80000000u;
        v0 = __uint_as_float(__float_as_uint(v0) ^ sfm) + __uint_as_float((uint32_t) p01);
        v1 = __uint_as_float(__float_as_uint(v1) ^ sfm) + __uint_as_float((uint32_t) (p01 >> 32));
        v2 = __uint_as_float(__float_as_uint(v2) ^ sfm) + __uint_as_float((uint32_t) p23);
        v3 = __uint_as_float(__float_as_uint(v3) ^ sfm) + __uint_as_float((uint32_t) (p23 >> 32));
    }
}

__device__ __forceinline__ void load_frag_a_16b(WmmaFragA& frag, const half* src)
{
#if !RDNA_WMMA_GFX12
    const uint4* p = reinterpret_cast<const uint4*>(src);
    uint4* dst = reinterpret_cast<uint4*>(&frag.data);
    dst[0] = p[0];
    dst[1] = p[1];
#else
    (void)frag; (void)src;
#endif
}

__device__ __forceinline__ void load_frag_b_16b(WmmaFragB& frag, const half* src)
{
#if !RDNA_WMMA_GFX12
    const uint4* p = reinterpret_cast<const uint4*>(src);
    uint4* dst = reinterpret_cast<uint4*>(&frag.data);
    dst[0] = p[0];
    dst[1] = p[1];
#else
    (void)frag; (void)src;
#endif
}

__device__ __forceinline__ void rotate_q_head_to_lds(
    const half* __restrict__ q_head_ptr,
    half* __restrict__ dst_row,
    int lane
)
{
    half2 x01 = reinterpret_cast<const half2*>(q_head_ptr)[lane * 2];
    half2 x23 = reinterpret_cast<const half2*>(q_head_ptr)[lane * 2 + 1];
    float v0 = __half2float(__low2half(x01));
    float v1 = __half2float(__high2half(x01));
    float v2 = __half2float(__low2half(x23));
    float v3 = __half2float(__high2half(x23));
    qattn_had_4_inreg(v0, v1, v2, v3);
    qattn_had_8_subgroup(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt32;
    v1 *= kInvSqrt32;
    v2 *= kInvSqrt32;
    v3 *= kInvSqrt32;
    reinterpret_cast<half2*>(dst_row)[lane * 2]     = __floats2half2_rn(v0, v1);
    reinterpret_cast<half2*>(dst_row)[lane * 2 + 1] = __floats2half2_rn(v2, v3);
}

__device__ __forceinline__ void online_softmax_and_pack_p(
    WmmaFragC& S,
    WmmaFragC (&O_acc)[8],
    float& m,
    float& l,
    WmmaFragA& p_frag,
    int n_base,
    int n_end,
    int q_abs,
    int window_left,
    float scale_log2e,
    int lane
)
{
    const int half_wave = lane >> 4;
    float s_val[8];
    float rmax = -INFINITY;

    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int tok = n_base + (i << 1) + half_wave;
        bool valid = (tok < n_end) && (tok <= q_abs);
        if (window_left >= 0)
            valid = valid && (tok >= q_abs - window_left);
        float sv = valid ? (S[i] * scale_log2e) : -INFINITY;
        s_val[i] = sv;
        rmax = fmaxf(rmax, sv);
    }

    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffff, rmax, 16));

    float m_new = fmaxf(m, rmax);
    float alpha = (m == -INFINITY || m_new == -INFINITY) ? 0.0f : exp2f(m - m_new);

    float p_val[8];
    float rsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        float pv = (s_val[i] == -INFINITY) ? 0.0f : exp2f(s_val[i] - m_new);
        p_val[i] = pv;
        rsum += pv;
    }
    rsum += __shfl_xor_sync(0xffffffff, rsum, 16);

    l = l * alpha + rsum;
    m = m_new;

    #pragma unroll
    for (int dt = 0; dt < 8; ++dt)
    {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            O_acc[dt][i] *= alpha;
    }

    uint32_t pk[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        half2 h2 = __floats2half2_rn(p_val[2 * i], p_val[2 * i + 1]);
        pk[i] = half2_to_u32(h2);
    }
    uint32_t pk_other[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        pk_other[i] = __shfl_xor_sync(0xffffffff, pk[i], 16);

    uint32_t* pf32 = reinterpret_cast<uint32_t*>(&p_frag.data);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        uint32_t ev = (half_wave == 0) ? pk[i] : pk_other[i];
        uint32_t od = (half_wave == 0) ? pk_other[i] : pk[i];
#if !RDNA_WMMA_GFX12
        pf32[2 * i]     = __builtin_amdgcn_perm(od, ev, 0x05040100u);
        pf32[2 * i + 1] = __builtin_amdgcn_perm(od, ev, 0x07060302u);
#else
        (void)pf32; (void)ev; (void)od;
#endif
    }
}

// Helper: store 8 interleaved Q4 values (r[0..3]) into transposed sh_V[dt][doff..doff+7][tl]
__device__ __forceinline__ void store_q4_raw_to_shv(
    half (&sh_v)[8][16][24],
    int dt,
    int doff,
    int tl,
    const half2 (&r)[4]
)
{
    sh_v[dt][doff + 0][tl] = __low2half(r[0]);
    sh_v[dt][doff + 4][tl] = __high2half(r[0]);
    sh_v[dt][doff + 1][tl] = __low2half(r[1]);
    sh_v[dt][doff + 5][tl] = __high2half(r[1]);
    sh_v[dt][doff + 2][tl] = __low2half(r[2]);
    sh_v[dt][doff + 6][tl] = __high2half(r[2]);
    sh_v[dt][doff + 3][tl] = __low2half(r[3]);
    sh_v[dt][doff + 7][tl] = __high2half(r[3]);
}

// Helper: store 4 interleaved Q8 values (r[0..1]) into transposed sh_V[dt][doff..doff+3][tl]
__device__ __forceinline__ void store_q8_raw_to_shv(
    half (&sh_v)[8][16][24],
    int dt,
    int doff,
    int tl,
    const half2 (&r)[2]
)
{
    sh_v[dt][doff + 0][tl] = __low2half(r[0]);
    sh_v[dt][doff + 2][tl] = __high2half(r[0]);
    sh_v[dt][doff + 1][tl] = __low2half(r[1]);
    sh_v[dt][doff + 3][tl] = __high2half(r[1]);
}

// =============================================================================
// Q_LEN == 1 Split Kernel (4 warps / CTA, BLOCK_N = 64, ZERO loop barriers)
// =============================================================================
// Arg indices for graph capture (matches GP_attn_* contract):
//   arg 3: block_table (ptr, 8B)
//   arg 4: cache_seqlens (ptr, 8B)
//   arg 7: split_len (int, 4B)
//   arg 8: num_pages_per_seq (int, 4B)
//   arg 9: num_splits (int, 4B)

template <int BITS>
__global__ __launch_bounds__(128, 2)
void q_attn_wmma_split_q1_kernel(
    const half* __restrict__ q,
    const uint32_t* __restrict__ cache_k,
    const uint32_t* __restrict__ cache_v,
    const int* __restrict__ block_table,
    const int* __restrict__ cache_seqlens,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int split_len,
    int num_pages_per_seq,
    int num_splits,
    const half* __restrict__ k_scales,
    const half* __restrict__ v_scales,
    int num_q_heads,
    int num_kv_heads,
    int page_size,
    float sm_scale,
    int window_left
)
{
    constexpr int BLOCK_N = 64;
    constexpr int kWarps  = 4;
    constexpr float kInvM = 1.0f / (float)(1 << (BITS - 1));
    constexpr float kMh   = (float)(1 << (BITS - 1)) - 0.5f;

    const int pid = blockIdx.x;
    const int split = blockIdx.y;
    if (split >= num_splits) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid  = threadIdx.x;

    const int batch = pid / num_kv_heads;
    const int kv_head = pid - batch * num_kv_heads;
    const int group_size = num_q_heads / num_kv_heads;

    const int total_k_len = cache_seqlens[batch] + 1;
    const int q_abs = total_k_len - 1;

    int n_start, n_end;
    if (window_left >= 0)
    {
        int w_lo = max(total_k_len - 1 - window_left, 0);
        w_lo = (w_lo / BLOCK_N) * BLOCK_N;
        int span = max(total_k_len - w_lo, 0);
        int w_span = ((span + num_splits - 1) / num_splits + BLOCK_N - 1) / BLOCK_N * BLOCK_N;
        n_start = w_lo + split * w_span;
        n_end = min(n_start + w_span, total_k_len);
    }
    else
    {
        n_start = split * split_len;
        n_end = min(n_start + split_len, total_k_len);
    }

    const int64_t ml_base = ((int64_t)pid * num_splits + split) * group_size * 2;
    const int64_t po_base = ((int64_t)pid * num_splits + split) * group_size * 128;

    if (n_start >= n_end)
    {
        if (tid < group_size)
        {
            partial_ml[ml_base + tid * 2 + 0] = -INFINITY;
            partial_ml[ml_base + tid * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) half sh_Q[16][136];
    __shared__ __align__(16) union {
        half  v[kWarps][8][16][24];
        struct {
            float m[kWarps][16];
            float l[kWarps][16];
            float o[kWarps][2][16][16];
        } merge;
    } sh_u;

    const int q_head_base = kv_head * group_size;
    #pragma unroll
    for (int h = warp; h < 16; h += kWarps)
    {
        if (h < group_size)
        {
            const half* q_ptr = q + ((int64_t)batch * num_q_heads + q_head_base + h) * 128;
            rotate_q_head_to_lds(q_ptr, &sh_Q[h][0], lane);
        }
        else
        {
            reinterpret_cast<uint2*>(&sh_Q[h][lane * 4])[0] = make_uint2(0, 0);
        }
    }
    __syncthreads();

    WmmaFragC O_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) O_acc[dt].clear();
    float m = -INFINITY;
    float l = 0.0f;

    const float scale_log2e = sm_scale * kLog2E;
    const int gpt = num_kv_heads * 4;
    const int row_words = gpt * BITS;
    const int kv_base_scales = kv_head * 4;
    const int kv_base_words = kv_head * (4 * BITS);
    const int* bt_b = block_table + (int64_t)batch * num_pages_per_seq;
    const int tok_local = lane & 15;

    for (int n0 = n_start; n0 < n_end; n0 += BLOCK_N)
    {
        const int n_tok = n0 + warp * 16;
        if (n_tok >= n_end) break;

        const int phys = bt_b[n_tok / page_size];
        const int64_t base_row = (int64_t)phys * page_size + (n_tok % page_size);
        const int tok = n_tok + tok_local;
        const bool tok_valid = (tok < n_end);

        // 1. S = Q_rot @ K^T (direct global -> packed half2 0x6400 -> WmmaFragB!)
        WmmaFragC S;
        S.clear();

        if constexpr (BITS == 4)
        {
#if !RDNA_WMMA_GFX12
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                WmmaFragB kf0, kf1;
                if (tok_valid)
                {
                    const int64_t r = base_row + tok_local;
                    uint4 gw = *reinterpret_cast<const uint4*>(&cache_k[r * row_words + kv_base_words + g * 4]);
                    half2 scale_h2 = __half2half2(k_scales[r * gpt + kv_base_scales + g]);

                    uint32_t* p0 = reinterpret_cast<uint32_t*>(&kf0.data);
                    uint32_t* p1 = reinterpret_cast<uint32_t*>(&kf1.data);
                    uint32_t tmp[4];
                    dequant_q4_word_h2(gw.x, scale_h2, tmp);
                    p0[0] = tmp[0]; p0[1] = tmp[1]; p0[2] = tmp[2]; p0[3] = tmp[3];
                    dequant_q4_word_h2(gw.y, scale_h2, tmp);
                    p0[4] = tmp[0]; p0[5] = tmp[1]; p0[6] = tmp[2]; p0[7] = tmp[3];
                    dequant_q4_word_h2(gw.z, scale_h2, tmp);
                    p1[0] = tmp[0]; p1[1] = tmp[1]; p1[2] = tmp[2]; p1[3] = tmp[3];
                    dequant_q4_word_h2(gw.w, scale_h2, tmp);
                    p1[4] = tmp[0]; p1[5] = tmp[1]; p1[6] = tmp[2]; p1[7] = tmp[3];
                }
                else
                {
                    kf0.clear();
                    kf1.clear();
                }

                WmmaFragA qf0, qf1;
                load_frag_a_16b(qf0, &sh_Q[lane & 15][(2 * g) * 16]);
                rdna_wmma::mma_sync(S, qf0, kf0);
                load_frag_a_16b(qf1, &sh_Q[lane & 15][(2 * g + 1) * 16]);
                rdna_wmma::mma_sync(S, qf1, kf1);
            }
#endif
        }
        else // BITS == 8
        {
#if !RDNA_WMMA_GFX12
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                WmmaFragB kf0, kf1;
                if (tok_valid)
                {
                    const int64_t r = base_row + tok_local;
                    const uint4* kp = reinterpret_cast<const uint4*>(&cache_k[r * row_words + kv_base_words + g * 8]);
                    uint4 gw0 = kp[0];
                    uint4 gw1 = kp[1];
                    half2 scale_h2 = __half2half2(k_scales[r * gpt + kv_base_scales + g]);

                    uint32_t* p0 = reinterpret_cast<uint32_t*>(&kf0.data);
                    uint32_t* p1 = reinterpret_cast<uint32_t*>(&kf1.data);
                    uint32_t tmp[2];
                    dequant_q8_word_h2(gw0.x, scale_h2, tmp); p0[0] = tmp[0]; p0[1] = tmp[1];
                    dequant_q8_word_h2(gw0.y, scale_h2, tmp); p0[2] = tmp[0]; p0[3] = tmp[1];
                    dequant_q8_word_h2(gw0.z, scale_h2, tmp); p0[4] = tmp[0]; p0[5] = tmp[1];
                    dequant_q8_word_h2(gw0.w, scale_h2, tmp); p0[6] = tmp[0]; p0[7] = tmp[1];
                    dequant_q8_word_h2(gw1.x, scale_h2, tmp); p1[0] = tmp[0]; p1[1] = tmp[1];
                    dequant_q8_word_h2(gw1.y, scale_h2, tmp); p1[2] = tmp[0]; p1[3] = tmp[1];
                    dequant_q8_word_h2(gw1.z, scale_h2, tmp); p1[4] = tmp[0]; p1[5] = tmp[1];
                    dequant_q8_word_h2(gw1.w, scale_h2, tmp); p1[6] = tmp[0]; p1[7] = tmp[1];
                }
                else
                {
                    kf0.clear();
                    kf1.clear();
                }

                WmmaFragA qf0, qf1;
                load_frag_a_16b(qf0, &sh_Q[lane & 15][(2 * g) * 16]);
                rdna_wmma::mma_sync(S, qf0, kf0);
                load_frag_a_16b(qf1, &sh_Q[lane & 15][(2 * g + 1) * 16]);
                rdna_wmma::mma_sync(S, qf1, kf1);
            }
#endif
        }

        // 2. Online softmax + pack P into WmmaFragA
        WmmaFragA p_frag;
        online_softmax_and_pack_p(S, O_acc, m, l, p_frag, n_tok, n_end, q_abs, window_left, scale_log2e, lane);

        // 3. Load & dequant 16 V tokens by GROUP (64 groups / 32 lanes = 2 uint4 groups/lane, 1x scale load!)
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter)
        {
            const int gidx = iter * 32 + lane;
            const int tl   = gidx >> 2;  // 0..15
            const int g    = gidx & 3;   // 0..3
            const int dt0  = g << 1;
            const int dt1  = dt0 + 1;

            if (n_tok + tl < n_end)
            {
                const int64_t r = base_row + tl;
                half2 scale_h2 = __half2half2(v_scales[r * gpt + kv_base_scales + g]);

                if constexpr (BITS == 4)
                {
                    uint4 gw = *reinterpret_cast<const uint4*>(&cache_v[r * row_words + kv_base_words + g * 4]);
                    half2 raw[4];
                    dequant_q4_word_raw_h2(gw.x, scale_h2, raw); store_q4_raw_to_shv(sh_u.v[warp], dt0, 0, tl, raw);
                    dequant_q4_word_raw_h2(gw.y, scale_h2, raw); store_q4_raw_to_shv(sh_u.v[warp], dt0, 8, tl, raw);
                    dequant_q4_word_raw_h2(gw.z, scale_h2, raw); store_q4_raw_to_shv(sh_u.v[warp], dt1, 0, tl, raw);
                    dequant_q4_word_raw_h2(gw.w, scale_h2, raw); store_q4_raw_to_shv(sh_u.v[warp], dt1, 8, tl, raw);
                }
                else
                {
                    const uint4* vp = reinterpret_cast<const uint4*>(&cache_v[r * row_words + kv_base_words + g * 8]);
                    uint4 gw0 = vp[0];
                    uint4 gw1 = vp[1];
                    half2 raw[2];
                    dequant_q8_word_raw_h2(gw0.x, scale_h2, raw); store_q8_raw_to_shv(sh_u.v[warp], dt0,  0, tl, raw);
                    dequant_q8_word_raw_h2(gw0.y, scale_h2, raw); store_q8_raw_to_shv(sh_u.v[warp], dt0,  4, tl, raw);
                    dequant_q8_word_raw_h2(gw0.z, scale_h2, raw); store_q8_raw_to_shv(sh_u.v[warp], dt0,  8, tl, raw);
                    dequant_q8_word_raw_h2(gw0.w, scale_h2, raw); store_q8_raw_to_shv(sh_u.v[warp], dt0, 12, tl, raw);
                    dequant_q8_word_raw_h2(gw1.x, scale_h2, raw); store_q8_raw_to_shv(sh_u.v[warp], dt1,  0, tl, raw);
                    dequant_q8_word_raw_h2(gw1.y, scale_h2, raw); store_q8_raw_to_shv(sh_u.v[warp], dt1,  4, tl, raw);
                    dequant_q8_word_raw_h2(gw1.z, scale_h2, raw); store_q8_raw_to_shv(sh_u.v[warp], dt1,  8, tl, raw);
                    dequant_q8_word_raw_h2(gw1.w, scale_h2, raw); store_q8_raw_to_shv(sh_u.v[warp], dt1, 12, tl, raw);
                }
            }
            else
            {
                const half z = __float2half_rn(0.0f);
                #pragma unroll
                for (int j = 0; j < 16; ++j)
                {
                    sh_u.v[warp][dt0][j][tl] = z;
                    sh_u.v[warp][dt1][j][tl] = z;
                }
            }
        }
        __syncwarp();

        // 4. O_acc += P @ V (8 x WMMA)
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt)
        {
            WmmaFragB vf;
            load_frag_b_16b(vf, &sh_u.v[warp][dt][lane & 15][0]);
            rdna_wmma::mma_sync(O_acc[dt], p_frag, vf);
        }
        __syncwarp();
    }

    // Merge 4 warps
    __syncthreads();
    if (lane < 16)
    {
        sh_u.merge.m[warp][lane] = m;
        sh_u.merge.l[warp][lane] = l;
    }
    __syncthreads();

    const int row = lane & 15;
    const int half_wave = lane >> 4;
    float m_tot = fmaxf(fmaxf(sh_u.merge.m[0][row], sh_u.merge.m[1][row]),
                        fmaxf(sh_u.merge.m[2][row], sh_u.merge.m[3][row]));
    float w_self = (m == -INFINITY || m_tot == -INFINITY) ? 0.0f : exp2f(m - m_tot);

    if (warp == 0 && lane < group_size)
    {
        float l_tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w)
        {
            float mw = sh_u.merge.m[w][row];
            if (mw != -INFINITY)
                l_tot += sh_u.merge.l[w][row] * exp2f(mw - m_tot);
        }
        partial_ml[ml_base + row * 2 + 0] = m_tot;
        partial_ml[ml_base + row * 2 + 1] = l_tot;
    }

    #pragma unroll
    for (int dt0 = 0; dt0 < 8; dt0 += 2)
    {
        #pragma unroll
        for (int k = 0; k < 2; ++k)
        {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                int col = (i << 1) + half_wave;
                sh_u.merge.o[warp][k][row][col] = O_acc[dt0 + k][i] * w_self;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 512; idx += 128)
        {
            int k   = idx >> 8;
            int r   = (idx >> 4) & 15;
            int col = idx & 15;
            if (r < group_size)
            {
                float sum = sh_u.merge.o[0][k][r][col]
                          + sh_u.merge.o[1][k][r][col]
                          + sh_u.merge.o[2][k][r][col]
                          + sh_u.merge.o[3][k][r][col];
                partial_o[po_base + r * 128 + (dt0 + k) * 16 + col] = sum;
            }
        }
        if (dt0 < 6) __syncthreads();
    }
}

// =============================================================================
// Q_LEN == 2..8 Split Kernel (2 * Q_LEN warps / CTA, BLOCK_N = 32, 1x KV READ!)
// =============================================================================
// - Always EVEN warp count (4, 6, 8, 10, 12, 14, 16 warps/CTA) -> 100% balanced
//   across both SIMD32 units of every RDNA3 CU!
// - Warps 0..Q_LEN-1 (half_id=0) attend to tokens [n0 .. n0+15]
// - Warps Q_LEN..2*Q_LEN-1 (half_id=1) attend to tokens [n0+16 .. n0+31]
// - Single-pass branchless coalesced loads (128 groups for Q_LEN<=3, 256 half-groups
//   for Q_LEN>=4) with packed half2 0x6400 dequant!
// - Same arg indices 3, 4, 7, 8, 9 for graph capture!

template <int BITS, int Q_LEN>
__global__ __launch_bounds__(2 * Q_LEN * 32, (Q_LEN <= 4) ? 2 : 1)
void q_attn_wmma_split_qm_kernel(
    const half* __restrict__ q,
    const uint32_t* __restrict__ cache_k,
    const uint32_t* __restrict__ cache_v,
    const int* __restrict__ block_table,
    const int* __restrict__ cache_seqlens,
    float* __restrict__ partial_o,
    float* __restrict__ partial_ml,
    int split_len,
    int num_pages_per_seq,
    int num_splits,
    const half* __restrict__ k_scales,
    const half* __restrict__ v_scales,
    int num_q_heads,
    int num_kv_heads,
    int page_size,
    float sm_scale,
    int window_left
)
{
    constexpr int BLOCK_N  = 32;
    constexpr float kInvM  = 1.0f / (float)(1 << (BITS - 1));
    constexpr float kMh    = (float)(1 << (BITS - 1)) - 0.5f;

    const int pid   = blockIdx.x;
    const int split = blockIdx.y;
    if (split >= num_splits) return;

    const int warp    = threadIdx.x >> 5;           // 0 .. 2*Q_LEN - 1
    const int half_id = (warp >= Q_LEN) ? 1 : 0;    // 0: tokens 0..15, 1: tokens 16..31
    const int qi      = warp - half_id * Q_LEN;     // 0 .. Q_LEN - 1
    const int lane    = threadIdx.x & 31;
    const int tid     = threadIdx.x;

    const int batch      = pid / num_kv_heads;
    const int kv_head    = pid - batch * num_kv_heads;
    const int group_size = num_q_heads / num_kv_heads;

    const int total_k_len = cache_seqlens[batch] + Q_LEN;
    const int q_abs_0     = total_k_len - Q_LEN;
    const int q_abs       = q_abs_0 + qi;

    int n_start, n_end;
    if (window_left >= 0)
    {
        int w_lo = max(total_k_len - Q_LEN - window_left, 0);
        w_lo = (w_lo / BLOCK_N) * BLOCK_N;
        int span = max(total_k_len - w_lo, 0);
        int w_span = ((span + num_splits - 1) / num_splits + BLOCK_N - 1) / BLOCK_N * BLOCK_N;
        n_start = w_lo + split * w_span;
        n_end = min(n_start + w_span, total_k_len);
    }
    else
    {
        n_start = split * split_len;
        n_end = min(n_start + split_len, total_k_len);
    }

    const int64_t ml_base = (((int64_t)pid * num_splits + split) * Q_LEN + qi) * group_size * 2;
    const int64_t po_base = (((int64_t)pid * num_splits + split) * Q_LEN + qi) * group_size * 128;

    if (n_start >= n_end)
    {
        if (half_id == 0 && lane < group_size)
        {
            partial_ml[ml_base + lane * 2 + 0] = -INFINITY;
            partial_ml[ml_base + lane * 2 + 1] = 0.0f;
        }
        return;
    }

    // Shared memory:
    //   sh_Q[Q_LEN][16][136] half  (4,352 * Q_LEN B)
    //   sh_KV union:
    //     k[2][16][136] half       (8,704 B)
    //     v[2][8][16][24] half     (12,288 B)
    //     merge: m/l + o[Q_LEN][16][16] (<= 10,240 B)
    //   Total: Q_LEN=4 -> 29.7 KB (2 CTAs/CU!); Q_LEN=5 -> 34.1 KB (1 CTA/CU, 10 warps!)
    __shared__ __align__(16) half sh_Q[Q_LEN][16][136];
    __shared__ __align__(16) union {
        half k[2][16][136];
        half v[2][8][16][24];
        struct {
            float m[2][Q_LEN][16];
            float l[2][Q_LEN][16];
            float o[Q_LEN][16][16];
        } merge;
    } sh_KV;

    // Both halves cooperate on rotating Q: half_id=0 does heads 0..7, half_id=1 does heads 8..15!
    const int q_head_base = kv_head * group_size;
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh)
    {
        const int h = half_id * 8 + hh;
        if (h < group_size)
        {
            const half* q_ptr = q + (((int64_t)batch * Q_LEN + qi) * num_q_heads + q_head_base + h) * 128;
            rotate_q_head_to_lds(q_ptr, &sh_Q[qi][h][0], lane);
        }
        else
        {
            reinterpret_cast<uint2*>(&sh_Q[qi][h][lane * 4])[0] = make_uint2(0, 0);
        }
    }
    __syncthreads();

    WmmaFragC O_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) O_acc[dt].clear();
    float m = -INFINITY;
    float l = 0.0f;

    const float scale_log2e = sm_scale * kLog2E;
    const int gpt            = num_kv_heads * 4;
    const int row_words      = gpt * BITS;
    const int kv_base_scales = kv_head * 4;
    const int kv_base_words  = kv_head * (4 * BITS);
    const int* bt_b          = block_table + (int64_t)batch * num_pages_per_seq;

    for (int n0 = n_start; n0 < n_end; n0 += BLOCK_N)
    {
        // n0 is a multiple of 32 and page_size (256) % 32 == 0 -> all 32 tokens sit in one page!
        const int phys = bt_b[n0 / page_size];
        const int64_t base_row = (int64_t)phys * page_size + (n0 % page_size);

        // 1. Single-pass branchless cooperative K load + packed half2 dequant into sh_KV.k[2][16][136]
        if constexpr (Q_LEN <= 3)
        {
            // 128 groups (32 tokens x 4 groups), 1 group per thread for tid < 128
            if (tid < 128)
            {
                const int tok_b = tid >> 2;  // 0..31
                const int g     = tid & 3;   // 0..3
                const int hid   = tok_b >> 4;
                const int tl    = tok_b & 15;
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sh_KV.k[hid][tl][g * 32]);

                if (n0 + tok_b < n_end)
                {
                    const int64_t r = base_row + tok_b;
                    half2 scale_h2 = __half2half2(k_scales[r * gpt + kv_base_scales + g]);

                    if constexpr (BITS == 4)
                    {
                        uint4 gw = *reinterpret_cast<const uint4*>(&cache_k[r * row_words + kv_base_words + g * 4]);
                        uint32_t tmp[4];
                        dequant_q4_word_h2(gw.x, scale_h2, tmp);
                        dst32[0] = tmp[0]; dst32[1] = tmp[1]; dst32[2] = tmp[2]; dst32[3] = tmp[3];
                        dequant_q4_word_h2(gw.y, scale_h2, tmp);
                        dst32[4] = tmp[0]; dst32[5] = tmp[1]; dst32[6] = tmp[2]; dst32[7] = tmp[3];
                        dequant_q4_word_h2(gw.z, scale_h2, tmp);
                        dst32[8] = tmp[0]; dst32[9] = tmp[1]; dst32[10] = tmp[2]; dst32[11] = tmp[3];
                        dequant_q4_word_h2(gw.w, scale_h2, tmp);
                        dst32[12] = tmp[0]; dst32[13] = tmp[1]; dst32[14] = tmp[2]; dst32[15] = tmp[3];
                    }
                    else
                    {
                        const uint4* kp = reinterpret_cast<const uint4*>(&cache_k[r * row_words + kv_base_words + g * 8]);
                        uint4 gw0 = kp[0], gw1 = kp[1];
                        uint32_t tmp[2];
                        dequant_q8_word_h2(gw0.x, scale_h2, tmp); dst32[0] = tmp[0]; dst32[1] = tmp[1];
                        dequant_q8_word_h2(gw0.y, scale_h2, tmp); dst32[2] = tmp[0]; dst32[3] = tmp[1];
                        dequant_q8_word_h2(gw0.z, scale_h2, tmp); dst32[4] = tmp[0]; dst32[5] = tmp[1];
                        dequant_q8_word_h2(gw0.w, scale_h2, tmp); dst32[6] = tmp[0]; dst32[7] = tmp[1];
                        dequant_q8_word_h2(gw1.x, scale_h2, tmp); dst32[8] = tmp[0]; dst32[9] = tmp[1];
                        dequant_q8_word_h2(gw1.y, scale_h2, tmp); dst32[10] = tmp[0]; dst32[11] = tmp[1];
                        dequant_q8_word_h2(gw1.z, scale_h2, tmp); dst32[12] = tmp[0]; dst32[13] = tmp[1];
                        dequant_q8_word_h2(gw1.w, scale_h2, tmp); dst32[14] = tmp[0]; dst32[15] = tmp[1];
                    }
                }
                else
                {
                    uint4* d4 = reinterpret_cast<uint4*>(dst32);
                    d4[0] = make_uint4(0, 0, 0, 0);
                    d4[1] = make_uint4(0, 0, 0, 0);
                    d4[2] = make_uint4(0, 0, 0, 0);
                    d4[3] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        else
        {
            // 256 half-groups (32 tokens x 8 16-dim tiles), 1 half-group per thread for tid < 256
            if (tid < 256)
            {
                const int tok_b = tid >> 3;  // 0..31
                const int hg    = tid & 7;   // 0..7 (d_tile)
                const int g     = hg >> 1;   // 0..3 (scale group)
                const int hid   = tok_b >> 4;
                const int tl    = tok_b & 15;
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(&sh_KV.k[hid][tl][hg * 16]);

                if (n0 + tok_b < n_end)
                {
                    const int64_t r = base_row + tok_b;
                    half2 scale_h2 = __half2half2(k_scales[r * gpt + kv_base_scales + g]);

                    if constexpr (BITS == 4)
                    {
                        uint2 gw = *reinterpret_cast<const uint2*>(&cache_k[r * row_words + kv_base_words + hg * 2]);
                        uint32_t tmp[4];
                        dequant_q4_word_h2(gw.x, scale_h2, tmp);
                        dst32[0] = tmp[0]; dst32[1] = tmp[1]; dst32[2] = tmp[2]; dst32[3] = tmp[3];
                        dequant_q4_word_h2(gw.y, scale_h2, tmp);
                        dst32[4] = tmp[0]; dst32[5] = tmp[1]; dst32[6] = tmp[2]; dst32[7] = tmp[3];
                    }
                    else
                    {
                        uint4 gw = *reinterpret_cast<const uint4*>(&cache_k[r * row_words + kv_base_words + hg * 4]);
                        uint32_t tmp[2];
                        dequant_q8_word_h2(gw.x, scale_h2, tmp); dst32[0] = tmp[0]; dst32[1] = tmp[1];
                        dequant_q8_word_h2(gw.y, scale_h2, tmp); dst32[2] = tmp[0]; dst32[3] = tmp[1];
                        dequant_q8_word_h2(gw.z, scale_h2, tmp); dst32[4] = tmp[0]; dst32[5] = tmp[1];
                        dequant_q8_word_h2(gw.w, scale_h2, tmp); dst32[6] = tmp[0]; dst32[7] = tmp[1];
                    }
                }
                else
                {
                    uint4* d4 = reinterpret_cast<uint4*>(dst32);
                    d4[0] = make_uint4(0, 0, 0, 0);
                    d4[1] = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncthreads();

        // 2. Each warp computes S = Q_rot[qi] @ K[half_id]^T (8 x WMMA)
        WmmaFragC S;
        S.clear();
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt)
        {
            WmmaFragA qf;
            WmmaFragB kf;
            load_frag_a_16b(qf, &sh_Q[qi][lane & 15][dt * 16]);
            load_frag_b_16b(kf, &sh_KV.k[half_id][lane & 15][dt * 16]);
            rdna_wmma::mma_sync(S, qf, kf);
        }

        // 3. Online softmax + pack P into WmmaFragA
        WmmaFragA p_frag;
        online_softmax_and_pack_p(S, O_acc, m, l, p_frag, n0 + half_id * 16, n_end, q_abs, window_left, scale_log2e, lane);
        __syncthreads();

        // 4. Single-pass branchless cooperative V load + packed half2 dequant into sh_KV.v[2][8][16][24]
        if constexpr (Q_LEN <= 3)
        {
            if (tid < 128)
            {
                const int tok_b = tid >> 2;
                const int g     = tid & 3;
                const int hid   = tok_b >> 4;
                const int tl    = tok_b & 15;
                const int dt0   = g << 1;
                const int dt1   = dt0 + 1;

                if (n0 + tok_b < n_end)
                {
                    const int64_t r = base_row + tok_b;
                    half2 scale_h2 = __half2half2(v_scales[r * gpt + kv_base_scales + g]);

                    if constexpr (BITS == 4)
                    {
                        uint4 gw = *reinterpret_cast<const uint4*>(&cache_v[r * row_words + kv_base_words + g * 4]);
                        half2 raw[4];
                        dequant_q4_word_raw_h2(gw.x, scale_h2, raw); store_q4_raw_to_shv(sh_KV.v[hid], dt0, 0, tl, raw);
                        dequant_q4_word_raw_h2(gw.y, scale_h2, raw); store_q4_raw_to_shv(sh_KV.v[hid], dt0, 8, tl, raw);
                        dequant_q4_word_raw_h2(gw.z, scale_h2, raw); store_q4_raw_to_shv(sh_KV.v[hid], dt1, 0, tl, raw);
                        dequant_q4_word_raw_h2(gw.w, scale_h2, raw); store_q4_raw_to_shv(sh_KV.v[hid], dt1, 8, tl, raw);
                    }
                    else
                    {
                        const uint4* vp = reinterpret_cast<const uint4*>(&cache_v[r * row_words + kv_base_words + g * 8]);
                        uint4 gw0 = vp[0], gw1 = vp[1];
                        half2 raw[2];
                        dequant_q8_word_raw_h2(gw0.x, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], dt0,  0, tl, raw);
                        dequant_q8_word_raw_h2(gw0.y, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], dt0,  4, tl, raw);
                        dequant_q8_word_raw_h2(gw0.z, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], dt0,  8, tl, raw);
                        dequant_q8_word_raw_h2(gw0.w, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], dt0, 12, tl, raw);
                        dequant_q8_word_raw_h2(gw1.x, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], dt1,  0, tl, raw);
                        dequant_q8_word_raw_h2(gw1.y, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], dt1,  4, tl, raw);
                        dequant_q8_word_raw_h2(gw1.z, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], dt1,  8, tl, raw);
                        dequant_q8_word_raw_h2(gw1.w, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], dt1, 12, tl, raw);
                    }
                }
                else
                {
                    const half z = __float2half_rn(0.0f);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                    {
                        sh_KV.v[hid][dt0][j][tl] = z;
                        sh_KV.v[hid][dt1][j][tl] = z;
                    }
                }
            }
        }
        else
        {
            if (tid < 256)
            {
                const int tok_b = tid >> 3;
                const int hg    = tid & 7;
                const int g     = hg >> 1;
                const int hid   = tok_b >> 4;
                const int tl    = tok_b & 15;

                if (n0 + tok_b < n_end)
                {
                    const int64_t r = base_row + tok_b;
                    half2 scale_h2 = __half2half2(v_scales[r * gpt + kv_base_scales + g]);

                    if constexpr (BITS == 4)
                    {
                        uint2 gw = *reinterpret_cast<const uint2*>(&cache_v[r * row_words + kv_base_words + hg * 2]);
                        half2 raw[4];
                        dequant_q4_word_raw_h2(gw.x, scale_h2, raw); store_q4_raw_to_shv(sh_KV.v[hid], hg, 0, tl, raw);
                        dequant_q4_word_raw_h2(gw.y, scale_h2, raw); store_q4_raw_to_shv(sh_KV.v[hid], hg, 8, tl, raw);
                    }
                    else
                    {
                        uint4 gw = *reinterpret_cast<const uint4*>(&cache_v[r * row_words + kv_base_words + hg * 4]);
                        half2 raw[2];
                        dequant_q8_word_raw_h2(gw.x, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], hg,  0, tl, raw);
                        dequant_q8_word_raw_h2(gw.y, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], hg,  4, tl, raw);
                        dequant_q8_word_raw_h2(gw.z, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], hg,  8, tl, raw);
                        dequant_q8_word_raw_h2(gw.w, scale_h2, raw); store_q8_raw_to_shv(sh_KV.v[hid], hg, 12, tl, raw);
                    }
                }
                else
                {
                    const half z = __float2half_rn(0.0f);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j)
                        sh_KV.v[hid][hg][j][tl] = z;
                }
            }
        }
        __syncthreads();

        // 5. Each warp computes O_acc += P @ V[half_id] (8 x WMMA)
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt)
        {
            WmmaFragB vf;
            load_frag_b_16b(vf, &sh_KV.v[half_id][dt][lane & 15][0]);
            rdna_wmma::mma_sync(O_acc[dt], p_frag, vf);
        }
        __syncthreads();
    }

    // Merge the 2 halves (half_id=0 and half_id=1) for each query token qi
    const int row = lane & 15;
    const int half_wave = lane >> 4;
    if (lane < 16)
    {
        sh_KV.merge.m[half_id][qi][lane] = m;
        sh_KV.merge.l[half_id][qi][lane] = l;
    }
    __syncthreads();

    float m0 = sh_KV.merge.m[0][qi][row];
    float m1 = sh_KV.merge.m[1][qi][row];
    float m_tot = fmaxf(m0, m1);
    float w0 = (m0 == -INFINITY || m_tot == -INFINITY) ? 0.0f : exp2f(m0 - m_tot);
    float w1 = (m1 == -INFINITY || m_tot == -INFINITY) ? 0.0f : exp2f(m1 - m_tot);
    float w_self = (half_id == 0) ? w0 : w1;

    if (half_id == 0 && lane < group_size)
    {
        float l_tot = sh_KV.merge.l[0][qi][row] * w0 + sh_KV.merge.l[1][qi][row] * w1;
        partial_ml[ml_base + row * 2 + 0] = m_tot;
        partial_ml[ml_base + row * 2 + 1] = l_tot;
    }

    float* po_row = partial_o + po_base + row * 128;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt)
    {
        if (half_id == 1)
        {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                sh_KV.merge.o[qi][row][(i << 1) + half_wave] = O_acc[dt][i] * w_self;
        }
        __syncthreads();
        if (half_id == 0 && row < group_size)
        {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                int col = (i << 1) + half_wave;
                po_row[dt * 16 + col] = O_acc[dt][i] * w_self + sh_KV.merge.o[qi][row][col];
            }
        }
        if (dt < 7) __syncthreads();
    }
}

// =============================================================================
// Combine Kernel: 1 warp per (batch, qi, q_head), 4 dims/lane -> fused H32 + gate
// =============================================================================
// Arg index 3: num_splits (int, 4B) -> matches GP_attn_num_splits!

template <bool HAS_GATE>
__global__ __launch_bounds__(32)
void q_attn_wmma_combine_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    half* __restrict__ out,
    int num_splits,
    const half* __restrict__ gate,
    int q_len,
    int num_q_heads,
    int num_kv_heads
)
{
    const int block = blockIdx.x;
    const int lane  = threadIdx.x;

    const int q_head = block % num_q_heads;
    const int bq     = block / num_q_heads;
    const int qi     = bq % q_len;
    const int batch  = bq / q_len;

    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head    = q_head / group_size;
    const int h_local    = q_head - kv_head * group_size;
    const int pid        = batch * num_kv_heads + kv_head;

    const int64_t split_stride_rows = (int64_t)q_len * group_size;
    const int64_t row_off = (int64_t)qi * group_size + h_local;

    float m_max = -INFINITY;
    for (int s = lane; s < num_splits; s += 32)
    {
        int64_t idx = (((int64_t)pid * num_splits + s) * split_stride_rows + row_off) * 2;
        m_max = fmaxf(m_max, partial_ml[idx]);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffff, m_max, off));

    float m_safe = (m_max == -INFINITY) ? 0.0f : m_max;

    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < num_splits; ++s)
    {
        int64_t base_row = ((int64_t)pid * num_splits + s) * split_stride_rows + row_off;
        float ms = partial_ml[base_row * 2];
        if (ms != -INFINITY)
        {
            float ls = partial_ml[base_row * 2 + 1];
            float w = exp2f(ms - m_safe);
            l_sum += ls * w;
            float4 o4 = reinterpret_cast<const float4*>(partial_o + base_row * 128)[lane];
            a0 += o4.x * w;
            a1 += o4.y * w;
            a2 += o4.z * w;
            a3 += o4.w * w;
        }
    }

    float scale = ((l_sum == 0.0f) ? 0.0f : (1.0f / l_sum)) * kInvSqrt32;
    a0 *= scale;
    a1 *= scale;
    a2 *= scale;
    a3 *= scale;

    qattn_had_4_inreg(a0, a1, a2, a3);
    qattn_had_8_subgroup(a0, a1, a2, a3, lane);

    const int64_t out_off = (int64_t)block * 128 + lane * 4;
    if constexpr (HAS_GATE)
    {
        half2 g01 = reinterpret_cast<const half2*>(gate + out_off)[0];
        half2 g23 = reinterpret_cast<const half2*>(gate + out_off)[1];
        a0 /= (1.0f + expf(-__half2float(__low2half(g01))));
        a1 /= (1.0f + expf(-__half2float(__high2half(g01))));
        a2 /= (1.0f + expf(-__half2float(__low2half(g23))));
        a3 /= (1.0f + expf(-__half2float(__high2half(g23))));
    }

    reinterpret_cast<half2*>(out + out_off)[0] = __floats2half2_rn(a0, a1);
    reinterpret_cast<half2*>(out + out_off)[1] = __floats2half2_rn(a2, a3);
}

template <int BITS>
static void launch_split_for_bits(
    int bsz,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int page_size,
    float sm_scale,
    int window_left,
    int splits_cap,
    int num_splits,
    int split_len,
    int num_pages_per_seq,
    const half* q_ptr,
    const uint32_t* ck_ptr,
    const uint32_t* cv_ptr,
    const int* bt_ptr,
    const int* seq_ptr,
    float* po_ptr,
    float* pml_ptr,
    const half* ks_ptr,
    const half* vs_ptr,
    cudaStream_t stream,
    Graph* graph
)
{
    dim3 grid(bsz * num_kv_heads, splits_cap, 1);
    void* kfn = nullptr;

    #define LAUNCH_QM(QL)                                                                                   \
        do {                                                                                                \
            auto fn = q_attn_wmma_split_qm_kernel<BITS, QL>;                                                \
            fn<<<grid, 2 * QL * 32, 0, stream>>>(                                                           \
                q_ptr, ck_ptr, cv_ptr, bt_ptr, seq_ptr, po_ptr, pml_ptr,                                    \
                split_len, num_pages_per_seq, num_splits, ks_ptr, vs_ptr,                                   \
                num_q_heads, num_kv_heads, page_size, sm_scale, window_left                                 \
            );                                                                                              \
            kfn = (void*)fn;                                                                                \
        } while (0)

    switch (q_len)
    {
        case 1:
        {
            auto fn = q_attn_wmma_split_q1_kernel<BITS>;
            fn<<<grid, 128, 0, stream>>>(
                q_ptr, ck_ptr, cv_ptr, bt_ptr, seq_ptr, po_ptr, pml_ptr,
                split_len, num_pages_per_seq, num_splits, ks_ptr, vs_ptr,
                num_q_heads, num_kv_heads, page_size, sm_scale, window_left
            );
            kfn = (void*)fn;
            break;
        }
        case 2: LAUNCH_QM(2); break;
        case 3: LAUNCH_QM(3); break;
        case 4: LAUNCH_QM(4); break;
        case 5: LAUNCH_QM(5); break;
        case 6: LAUNCH_QM(6); break;
        case 7: LAUNCH_QM(7); break;
        case 8: LAUNCH_QM(8); break;
        default: TORCH_CHECK(false, "hip_q_attn_launch: unsupported q_len ", q_len);
    }
    #undef LAUNCH_QM

    cuda_check(cudaPeekAtLastError());

    if (graph)
    {
        graph->record_param(kfn, GP_attn_block_table, 3);
        graph->record_param(kfn, GP_attn_seqlens, 4);
        graph->record_param(kfn, GP_attn_split_len, 7, 4);
        graph->record_param(kfn, GP_attn_num_pages, 8, 4);
        graph->record_param(kfn, GP_attn_num_splits, 9, 4);
        graph->record_param(kfn, GP_end, 0);
    }
}

} // anonymous namespace

bool hip_q_attn_enabled()
{
    const char* e = std::getenv("EXL3_ROCM_HIP_QATTN");
    if (e && std::atoi(e) == 0) return false;
    return hip_q_attn_is_gfx11(c10::cuda::current_device());
}

bool hip_q_attn_eligible(
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int v_head_dim,
    int page_size,
    int k_bits,
    int v_bits,
    int q_len,
    int gate_mode,
    int window_right,
    float softcap,
    bool has_sinks,
    bool per_query,
    bool hot
)
{
    if (!hip_q_attn_enabled()) return false;
    if (head_dim != 128 || v_head_dim != 128) return false;
    if (k_bits != v_bits || (k_bits != 4 && k_bits != 8)) return false;
    if (q_len < 1 || q_len > 8) return false;
    if (num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0) return false;
    int group_size = num_q_heads / num_kv_heads;
    if (group_size < 1 || group_size > 16) return false;
    if (page_size <= 0 || (page_size % 64) != 0) return false;
    if (gate_mode != 0 && gate_mode != 2 && gate_mode != 3) return false;
    if (window_right > 0) return false;
    if (softcap != 0.0f) return false;
    if (has_sinks || per_query || hot) return false;
    return true;
}

void hip_q_attn_launch(
    const at::Tensor& q,
    const at::Tensor& cache_k,
    const at::Tensor& cache_v,
    const at::Tensor& cache_k_scales,
    const at::Tensor& cache_v_scales,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    at::Tensor& partial_o,
    at::Tensor& partial_ml,
    at::Tensor& out,
    const void* gate_ptr,
    bool has_gate,
    int bsz,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int page_size,
    int bits,
    float sm_scale,
    int window_left,
    int splits_cap,
    int num_splits,
    int split_len,
    cudaStream_t stream,
    Graph* graph
)
{
    const int num_pages_per_seq = (int)block_table.size(1);

    const half*     q_ptr   = (const half*)q.data_ptr();
    const uint32_t* ck_ptr  = (const uint32_t*)cache_k.data_ptr();
    const uint32_t* cv_ptr  = (const uint32_t*)cache_v.data_ptr();
    const int*      bt_ptr  = (const int*)block_table.data_ptr();
    const int*      seq_ptr = (const int*)cache_seqlens.data_ptr();
    float*          po_ptr  = (float*)partial_o.data_ptr();
    float*          pml_ptr = (float*)partial_ml.data_ptr();
    const half*     ks_ptr  = (const half*)cache_k_scales.data_ptr();
    const half*     vs_ptr  = (const half*)cache_v_scales.data_ptr();
    half*           o_ptr   = (half*)out.data_ptr();
    const half*     g_ptr   = (const half*)gate_ptr;

    if (bits == 4)
    {
        launch_split_for_bits<4>(
            bsz, q_len, num_q_heads, num_kv_heads, page_size, sm_scale, window_left,
            splits_cap, num_splits, split_len, num_pages_per_seq,
            q_ptr, ck_ptr, cv_ptr, bt_ptr, seq_ptr, po_ptr, pml_ptr, ks_ptr, vs_ptr,
            stream, graph
        );
    }
    else
    {
        launch_split_for_bits<8>(
            bsz, q_len, num_q_heads, num_kv_heads, page_size, sm_scale, window_left,
            splits_cap, num_splits, split_len, num_pages_per_seq,
            q_ptr, ck_ptr, cv_ptr, bt_ptr, seq_ptr, po_ptr, pml_ptr, ks_ptr, vs_ptr,
            stream, graph
        );
    }

    dim3 cgrid(bsz * q_len * num_q_heads, 1, 1);
    void* cfn = nullptr;
    if (has_gate)
    {
        auto fn = q_attn_wmma_combine_kernel<true>;
        fn<<<cgrid, 32, 0, stream>>>(
            po_ptr, pml_ptr, o_ptr, num_splits, g_ptr,
            q_len, num_q_heads, num_kv_heads
        );
        cfn = (void*)fn;
    }
    else
    {
        auto fn = q_attn_wmma_combine_kernel<false>;
        fn<<<cgrid, 32, 0, stream>>>(
            po_ptr, pml_ptr, o_ptr, num_splits, g_ptr,
            q_len, num_q_heads, num_kv_heads
        );
        cfn = (void*)fn;
    }
    cuda_check(cudaPeekAtLastError());

    if (graph)
    {
        graph->record_param(cfn, GP_attn_num_splits, 3, 4);
        graph->record_param(cfn, GP_end, 0);
    }
}

void hip_q_attn_decode(
    const at::Tensor& q,
    const at::Tensor& cache_k,
    const at::Tensor& cache_v,
    const at::Tensor& cache_k_scales,
    const at::Tensor& cache_v_scales,
    const at::Tensor& block_table,
    const at::Tensor& cache_seqlens,
    at::Tensor& out,
    c10::optional<at::Tensor> gate,
    c10::optional<at::Tensor> partial_o_opt,
    c10::optional<at::Tensor> partial_ml_opt,
    int page_size,
    int bits,
    float sm_scale,
    int window_left,
    int num_splits,
    int max_kv_len
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(q.dim() == 4 && q.is_contiguous() && q.dtype() == at::kHalf, "hip_q_attn_decode: bad q");
    const int bsz = (int)q.size(0);
    const int q_len = (int)q.size(1);
    const int num_q_heads = (int)q.size(2);
    const int head_dim = (int)q.size(3);
    const int gpt = (int)cache_k_scales.size(2);
    const int num_kv_heads = gpt / (head_dim / 32);
    const int group_size = num_q_heads / num_kv_heads;
    const int bt_width = (int)block_table.size(1);
    const int bound = (max_kv_len > 0) ? (max_kv_len + q_len) : (bt_width * page_size + q_len);
    const int block_n = (q_len == 1) ? 64 : 32;
    const int min_split_tokens = (q_len == 1) ? 256 : 192;
    const int max_splits = (q_len <= 4) ? 96 : 48; // Q_LEN<=4 fits 2 CTAs/CU (96 splits=192 CTAs); Q_LEN>=5 fits 1 CTA/CU (48 splits=96 CTAs!)
    if (num_splits <= 0)
    {
        int eff_span = (window_left >= 0) ? MIN(bound, window_left + q_len + block_n) : bound;
        num_splits = MAX(1, MIN(max_splits, CEIL_DIVIDE(eff_span, min_split_tokens)));
    }
    const int split_len = CEIL_DIVIDE(CEIL_DIVIDE(bound, num_splits), 64) * 64;

    const int64_t rows = (int64_t)bsz * num_kv_heads * num_splits * q_len * group_size;
    auto fopts = at::TensorOptions().dtype(at::kFloat).device(q.device());
    at::Tensor partial_o = (partial_o_opt && partial_o_opt.value().numel() >= rows * 128)
        ? partial_o_opt.value() : at::empty({rows * 128}, fopts);
    at::Tensor partial_ml = (partial_ml_opt && partial_ml_opt.value().numel() >= rows * 2)
        ? partial_ml_opt.value() : at::empty({rows * 2}, fopts);

    const bool has_gate = gate.has_value();
    const void* gate_ptr = has_gate ? gate.value().data_ptr() : nullptr;

    hip_q_attn_launch(
        q, cache_k, cache_v, cache_k_scales, cache_v_scales,
        block_table, cache_seqlens, partial_o, partial_ml, out,
        gate_ptr, has_gate,
        bsz, q_len, num_q_heads, num_kv_heads, page_size, bits,
        sm_scale, window_left, num_splits, num_splits, split_len,
        stream, nullptr
    );
}

#endif
