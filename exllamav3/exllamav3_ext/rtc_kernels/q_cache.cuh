// NVRTC / hipRTC KV cache quantization & DeepSeek-V4 pool quantization kernels
// (ported from cache/q_cache.cu, cache/q_cache_kernels.cuh, cache/lmq.cuh, dsv4_pool_quant.cu).
// Zero system headers.
//
// Compile-time macros:
//   KERNEL_KIND:
//     0 = quant_cache_cont_rtc         (K_BITS, K_COMPAND)
//     1 = dequant_cache_cont_rtc       (K_BITS, K_COMPAND)
//     2 = quant_cache_paged_rtc        (K_BITS, V_BITS, K_COMPAND, K_WARPS)
//     3 = dequant_cache_paged_rtc      (K_BITS, V_BITS, K_COMPAND, K_WARPS)
//     4 = dsv4_pool_quant_scatter_rtc  (K_BITS, K_WARPS)

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif
#ifndef K_BITS
#define K_BITS 4
#endif
#ifndef V_BITS
#define V_BITS 4
#endif
#ifndef K_COMPAND
#define K_COMPAND 0
#endif
#ifndef K_WARPS
#define K_WARPS 8
#endif

#define CQ_MAX_WARPS 8
#define CQ_ITER_PER_TB 32
#define CQ_PAGE_SIZE 256

// ---- Cubic compander (matches cache/lmq.cuh) -----------------------------------------------

template <int BITS>
struct RtcLMCubic
{
    static constexpr int   N       = 1 << BITS;
    static constexpr int   HALF_N  = 1 << (BITS - 1);
    static constexpr int   MAX_IDX = N - 1;
    static constexpr float INV_N   = 1.0f / N;

    float a, b, inv_b, p3_cub;

    RTC_INLINE RtcLMCubic(float a_)
        : a(a_), b(1.0f - a_), inv_b(1.0f / (1.0f - a_))
    {
        float p3 = a * inv_b * (1.0f / 3.0f);
        p3_cub = p3 * p3 * p3;
    }

    RTC_INLINE float decode(int idx) const
    {
        float t  = fmaf(2.0f * (float) idx + 1.0f, INV_N, -1.0f);
        float t2 = t * t;
        return t * fmaf(t2, b, a);
    }

    RTC_INLINE int encode(float x) const
    {
        float q_half = x * inv_b * 0.5f;
        float delta  = fmaf(q_half, q_half, p3_cub);
        float s      = rtc_sqrtf(delta);
        float t      = rtc_cbrtf(q_half + s) + rtc_cbrtf(q_half - s);
        int idx = rtc_float2int_rd(fmaf(t, (float) HALF_N, (float) HALF_N));
        return idx < 0 ? 0 : (idx > MAX_IDX ? MAX_IDX : idx);
    }
};

// ---- H32 factored as H4 (in-register) x H8 (8-lane subgroup shuffle) -----------------------

RTC_INLINE void rtc_had_4_inreg(float& v0, float& v1, float& v2, float& v3)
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

RTC_INLINE void rtc_had_8_subgroup(float& v0, float& v1, float& v2, float& v3, int lane)
{
    RTC_UNROLL
    for (int i = 1; i < 8; i <<= 1)
    {
        u64 p01 = ((u64) (u32) rtc_float_as_int(v0)) | (((u64) (u32) rtc_float_as_int(v1)) << 32);
        u64 p23 = ((u64) (u32) rtc_float_as_int(v2)) | (((u64) (u32) rtc_float_as_int(v3)) << 32);
        p01 = rtc_shfl_xor(p01, i);
        p23 = rtc_shfl_xor(p23, i);
        u32 sfm = (u32) (-(i32)(lane & i) >> 31) & 0x80000000u;
        v0 = rtc_int_as_float((i32) ((u32) rtc_float_as_int(v0) ^ sfm)) + rtc_int_as_float((i32) (u32) p01);
        v1 = rtc_int_as_float((i32) ((u32) rtc_float_as_int(v1) ^ sfm)) + rtc_int_as_float((i32) (u32) (p01 >> 32));
        v2 = rtc_int_as_float((i32) ((u32) rtc_float_as_int(v2) ^ sfm)) + rtc_int_as_float((i32) (u32) p23);
        v3 = rtc_int_as_float((i32) ((u32) rtc_float_as_int(v3) ^ sfm)) + rtc_int_as_float((i32) (u32) (p23 >> 32));
    }
}

// ---- Quantize 4 groups of 32 (one warp) ----------------------------------------------------

template <int num_bits, bool use_compand>
RTC_INLINE void rtc_quant_block_x4
(
    const rtc_half* __restrict__ in,
    u32* __restrict__ out,
    rtc_half* __restrict__ out_scales,
    u32* __restrict__ sh_pack,
    int active_groups,
    float compand_a
)
{
    constexpr int m = 1 << (num_bits - 1);
    constexpr float mf = (float) m;
    constexpr int qmax = (1 << num_bits) - 1;

    const int lane = threadIdx.x & 31;
    const int sg = lane >> 3;
    const int sl = lane & 7;
    const bool active = sg < active_groups;

    if (lane < 4 * num_bits)
        sh_pack[lane] = 0;
    rtc_syncwarp();

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (active)
    {
        rtc_half2 x01 = ((const rtc_half2*) in)[lane * 2];
        rtc_half2 x23 = ((const rtc_half2*) in)[lane * 2 + 1];
        v0 = rtc_h2_lo_f(x01);
        v1 = rtc_h2_hi_f(x01);
        v2 = rtc_h2_lo_f(x23);
        v3 = rtc_h2_hi_f(x23);
    }
    rtc_had_4_inreg(v0, v1, v2, v3);
    rtc_had_8_subgroup(v0, v1, v2, v3, lane);
    constexpr float r32 = 0.17677669529663688110f;
    v0 *= r32; v1 *= r32; v2 *= r32; v3 *= r32;

    float s = rtc_fmaxf(rtc_fmaxf(rtc_fabsf(v0), rtc_fabsf(v1)),
                        rtc_fmaxf(rtc_fabsf(v2), rtc_fabsf(v3))) + 1e-10f;
    RTC_UNROLL
    for (int i = 1; i < 8; i <<= 1)
        s = rtc_fmaxf(s, rtc_shfl_xor(s, i));
    float inv_s = 1.0f / s;

    u32 q0, q1, q2, q3;
    if constexpr (use_compand)
    {
        RtcLMCubic<num_bits> lm(compand_a);
        q0 = (u32) lm.encode(v0 * inv_s);
        q1 = (u32) lm.encode(v1 * inv_s);
        q2 = (u32) lm.encode(v2 * inv_s);
        q3 = (u32) lm.encode(v3 * inv_s);
    }
    else
    {
        auto quant1 = [&] (float v) -> u32
        {
            int q = rtc_float2int_rd(fmaf(v * inv_s, mf, mf));
            return (u32) (q < 0 ? 0 : (q > qmax ? qmax : q));
        };
        q0 = quant1(v0); q1 = quant1(v1); q2 = quant1(v2); q3 = quant1(v3);
    }

    if (active)
    {
        auto pack_plane = [&] (int w, int word_base, u32 p0, u32 p1, u32 p2, u32 p3)
        {
            u32 field = p0 | (p1 << w) | (p2 << (2 * w)) | (p3 << (3 * w));
            int off = sl * 4 * w;
            atomicOr(&sh_pack[sg * num_bits + word_base + (off >> 5)], field << (off & 31));
        };
        int rem = num_bits;
        int wb = 0;
        if constexpr (num_bits & 8) { rem -= 8; pack_plane(8, wb, (q0 >> rem) & 255u, (q1 >> rem) & 255u, (q2 >> rem) & 255u, (q3 >> rem) & 255u); wb += 8; }
        if constexpr (num_bits & 4) { rem -= 4; pack_plane(4, wb, (q0 >> rem) & 15u,  (q1 >> rem) & 15u,  (q2 >> rem) & 15u,  (q3 >> rem) & 15u);  wb += 4; }
        if constexpr (num_bits & 2) { rem -= 2; pack_plane(2, wb, (q0 >> rem) & 3u,   (q1 >> rem) & 3u,   (q2 >> rem) & 3u,   (q3 >> rem) & 3u);   wb += 2; }
        if constexpr (num_bits & 1) {           pack_plane(1, wb, q0 & 1u,            q1 & 1u,            q2 & 1u,            q3 & 1u);                     }
    }
    rtc_syncwarp();

    if (lane < 4 * num_bits && (lane / num_bits) < active_groups)
        out[lane] = sh_pack[lane];
    float sw = rtc_shfl(s, (lane * 8) & 31);
    if (lane < active_groups)
        out_scales[lane] = rtc_f_to_h(sw);
}

// ---- Dequantize 4 groups of 32 (one warp) --------------------------------------------------

template <int num_bits, bool use_compand>
RTC_INLINE void rtc_dequant_block_x4
(
    const u32* __restrict__ in,
    const rtc_half* __restrict__ in_scales,
    rtc_half* __restrict__ out,
    int active_groups,
    float compand_a
)
{
    constexpr int m = 1 << (num_bits - 1);
    constexpr float inv_mf = 1.0f / (float) (1 << (num_bits - 1));

    const int lane = threadIdx.x & 31;
    const int sg = lane >> 3;
    const int sl = lane & 7;
    const bool active = sg < active_groups;

    const u32* gw = in + sg * num_bits;
    u32 q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    {
        auto unpack_plane = [&] (int w, int word_base)
        {
            int off = sl * 4 * w;
            u32 word = active ? (gw[word_base + (off >> 5)] >> (off & 31)) : 0u;
            u32 mask = (1u << w) - 1u;
            q0 = (q0 << w) | (word & mask);
            q1 = (q1 << w) | ((word >> w) & mask);
            q2 = (q2 << w) | ((word >> (2 * w)) & mask);
            q3 = (q3 << w) | ((word >> (3 * w)) & mask);
        };
        int wb = 0;
        if constexpr (num_bits & 8) { unpack_plane(8, wb); wb += 8; }
        if constexpr (num_bits & 4) { unpack_plane(4, wb); wb += 4; }
        if constexpr (num_bits & 2) { unpack_plane(2, wb); wb += 2; }
        if constexpr (num_bits & 1) { unpack_plane(1, wb);          }
    }

    float s = active ? rtc_h_to_f(in_scales[sg]) : 0.0f;
    constexpr float r32 = 0.17677669529663688110f;
    s = rtc_fmul_rn(s, r32);

    float v0, v1, v2, v3;
    if constexpr (use_compand)
    {
        RtcLMCubic<num_bits> lm(compand_a);
        v0 = rtc_fmul_rn(lm.decode((int) q0), s);
        v1 = rtc_fmul_rn(lm.decode((int) q1), s);
        v2 = rtc_fmul_rn(lm.decode((int) q2), s);
        v3 = rtc_fmul_rn(lm.decode((int) q3), s);
    }
    else
    {
        constexpr float mh = (float) m - 0.5f;
        float sm = rtc_fmul_rn(s, inv_mf);
        v0 = rtc_fmul_rn((float) (int) q0 - mh, sm);
        v1 = rtc_fmul_rn((float) (int) q1 - mh, sm);
        v2 = rtc_fmul_rn((float) (int) q2 - mh, sm);
        v3 = rtc_fmul_rn((float) (int) q3 - mh, sm);
    }

    rtc_had_4_inreg(v0, v1, v2, v3);
    rtc_had_8_subgroup(v0, v1, v2, v3, lane);

    if (active)
    {
        rtc_half2 o01 = rtc_f2_to_h2(v0, v1);
        rtc_half2 o23 = rtc_f2_to_h2(v2, v3);
        ((rtc_half2*) out)[lane * 2] = o01;
        ((rtc_half2*) out)[lane * 2 + 1] = o23;
    }
}

// ============================================================================================
// Entry points
// ============================================================================================

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(CQ_MAX_WARPS * 32)
void quant_cache_cont_rtc
(
    const rtc_half* __restrict__ in,
    u32* __restrict__ out,
    rtc_half* __restrict__ out_scales,
    const int num_groups,
    const float compand_a
)
{
    __shared__ u32 sh_pack[CQ_MAX_WARPS][32];
    int warp = threadIdx.x >> 5;
    int g0 = (blockIdx.x * CQ_MAX_WARPS + warp) * 4;
    if (g0 >= num_groups) return;
    int active = RTC_MIN(4, num_groups - g0);
    rtc_quant_block_x4<K_BITS, (K_COMPAND != 0)>(
        in + (u64) g0 * 32, out + (u64) g0 * K_BITS, out_scales + g0, sh_pack[warp], active, compand_a);
}

#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(CQ_MAX_WARPS * 32)
void dequant_cache_cont_rtc
(
    const u32* __restrict__ in,
    const rtc_half* __restrict__ in_scales,
    rtc_half* __restrict__ out,
    const int num_groups,
    const float compand_a
)
{
    int warp = threadIdx.x >> 5;
    int g0 = (blockIdx.x * CQ_MAX_WARPS + warp) * 4;
    if (g0 >= num_groups) return;
    int active = RTC_MIN(4, num_groups - g0);
    rtc_dequant_block_x4<K_BITS, (K_COMPAND != 0)>(
        in + (u64) g0 * K_BITS, in_scales + g0, out + (u64) g0 * 32, active, compand_a);
}

#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(K_WARPS * 32)
void quant_cache_paged_rtc
(
    const rtc_half* __restrict__ k_in,
    u32* __restrict__ k_out,
    rtc_half* __restrict__ k_out_scales,
    const rtc_half* __restrict__ v_in,
    u32* __restrict__ v_out,
    rtc_half* __restrict__ v_out_scales,
    const u32* __restrict__ cache_seqlens,
    const u32* __restrict__ block_table,
    const int blocks_per_seq,
    const int groups_per_token,
    const float compand_a,
    const int in_contiguous
)
{
    __shared__ u32 sh_pack[K_WARPS][32];
    int batch_idx = blockIdx.z;
    int token_idx = (int) blockIdx.y + (int) cache_seqlens[batch_idx];
    int page_idx = token_idx / CQ_PAGE_SIZE;
    int token_pos = (int) block_table[blocks_per_seq * batch_idx + page_idx] * CQ_PAGE_SIZE + (token_idx % CQ_PAGE_SIZE);
    int in_pos = in_contiguous ? (batch_idx * (int) gridDim.y + (int) blockIdx.y) : token_pos;

    int warp = threadIdx.x >> 5;
    int g0 = (blockIdx.x * K_WARPS + warp) * 4;
    if (g0 >= groups_per_token) return;
    int active = RTC_MIN(4, groups_per_token - g0);
    u64 base = (u64) token_pos * (u64) groups_per_token + (u64) g0;
    u64 in_base = (u64) in_pos * (u64) groups_per_token + (u64) g0;

    rtc_quant_block_x4<K_BITS, (K_COMPAND != 0)>(
        k_in + in_base * 32, k_out + base * K_BITS, k_out_scales + base, sh_pack[warp], active, compand_a);
    rtc_syncwarp();
    rtc_quant_block_x4<V_BITS, (K_COMPAND != 0)>(
        v_in + in_base * 32, v_out + base * V_BITS, v_out_scales + base, sh_pack[warp], active, compand_a);
}

#elif KERNEL_KIND == 3

extern "C" __global__ __launch_bounds__(K_WARPS * 32)
void dequant_cache_paged_rtc
(
    const u32* __restrict__ k_in,
    const rtc_half* __restrict__ k_in_scales,
    rtc_half* __restrict__ k_out,
    const u32* __restrict__ v_in,
    const rtc_half* __restrict__ v_in_scales,
    rtc_half* __restrict__ v_out,
    const u32* __restrict__ cache_seqlens,
    const u32* __restrict__ block_table,
    const int pages_per_seq,
    const int groups_per_token,
    const int chunks_per_token,
    const int sliding_window,
    const float compand_a,
    const int compact_out,
    const int bonus_len
)
{
    int batch_idx = blockIdx.y;
    int chunk_id = K_WARPS * (blockIdx.x * CQ_ITER_PER_TB) + (threadIdx.x >> 5);
    int d_chunks = K_WARPS;
    int max_token_idx = (int) cache_seqlens[batch_idx] + bonus_len;
    const u32* b_block_table = block_table + batch_idx * pages_per_seq;

    if (sliding_window > 0)
    {
        int nb_chunk_id = K_WARPS * ((blockIdx.x + 1) * CQ_ITER_PER_TB);
        int last_token_idx = (nb_chunk_id - 1) / chunks_per_token;
        if (last_token_idx < max_token_idx - sliding_window)
            return;
    }

    #pragma unroll 4
    for (int iter = 0; iter < CQ_ITER_PER_TB; ++iter)
    {
        int token_idx = chunk_id / chunks_per_token;
        if (token_idx >= max_token_idx) break;
        int g0 = (chunk_id - token_idx * chunks_per_token) * 4;
        int active = RTC_MIN(4, groups_per_token - g0);
        int page_idx = token_idx / CQ_PAGE_SIZE;
        int mapped_page = (int) b_block_table[page_idx];
        int token_pos = mapped_page * CQ_PAGE_SIZE + (token_idx % CQ_PAGE_SIZE);
        u64 base = (u64) token_pos * (u64) groups_per_token + (u64) g0;
        int out_pos = compact_out
            ? (batch_idx * pages_per_seq + page_idx) * CQ_PAGE_SIZE + (token_idx % CQ_PAGE_SIZE)
            : token_pos;
        u64 base_out = (u64) out_pos * (u64) groups_per_token + (u64) g0;

        rtc_dequant_block_x4<K_BITS, (K_COMPAND != 0)>(
            k_in + base * K_BITS, k_in_scales + base, k_out + base_out * 32, active, compand_a);
        rtc_dequant_block_x4<V_BITS, (K_COMPAND != 0)>(
            v_in + base * V_BITS, v_in_scales + base, v_out + base_out * 32, active, compand_a);

        chunk_id += d_chunks;
    }
}

#elif KERNEL_KIND == 4

extern "C" __global__ __launch_bounds__(K_WARPS * 32)
void dsv4_pool_quant_scatter_rtc
(
    const rtc_half* __restrict__ stage,
    u32* __restrict__ pool_q,
    rtc_half* __restrict__ pool_s,
    rtc_half* __restrict__ pool_r,
    const int* __restrict__ pool_bt,
    const int bt_stride,
    const int epp,
    const int* __restrict__ pos_ptr,
    const int pos_base,
    const int m,
    const int seq,
    const int hd,
    const int D_c,
    const int stage_stride
)
{
    __shared__ u32 sh_pack[K_WARPS][32];
    const int job = blockIdx.y;
    const int w = blockIdx.x;
    const int pos0 = pos_ptr ? pos_ptr[job] : pos_base;
    const int ec0 = pos0 / m;
    const int nw = (pos0 + seq) / m - ec0;
    if (w >= nw) return;

    const rtc_half* row = stage + (u64) job * (u64) stage_stride + (u64) w * (u64) hd;
    const int e = ec0 + w;
    const u64 drow = (u64) pool_bt[job * bt_stride + e / epp] * (u64) epp + (u64) (e % epp);
    const int G = D_c / 32;
    const int D_r = hd - D_c;

    const int warp = threadIdx.x >> 5;
    const int g0 = warp * 4;
    if (g0 < G)
    {
        int active = RTC_MIN(4, G - g0);
        rtc_quant_block_x4<K_BITS, false>(
            row + g0 * 32,
            pool_q + drow * (u64) (G * K_BITS) + (u64) g0 * K_BITS,
            pool_s + drow * (u64) G + g0,
            sh_pack[warp],
            active,
            0.0f
        );
    }
    for (int c = threadIdx.x; c < D_r; c += K_WARPS * 32)
        pool_r[drow * (u64) D_r + c] = row[D_c + c];
}

#endif
