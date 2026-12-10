#include <cuda_fp16.h>
#include <atomic>
#include <cstring>
#include <type_traits>
#include "quantize.cuh"
#include "hadamard.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include "../util.h"
#include "../util.cuh"
#include "hadamard_inner.cuh"

#if !defined(USE_ROCM)
static bool had_device_supports_mma(int dev)
{
    static std::atomic<int> cached[64];
    if (dev < 0 || dev >= 64) return false;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0)
    {
        auto* prop = at::cuda::getDeviceProperties(dev);
        v = (prop && prop->major >= 8) ? 1 : -1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0;
}

template <bool pre_scale, bool post_scale, bool even_blocks, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_hf_r_128_mma_kernel
(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    const uint4* __restrict__ scale_u4,
    const int64_t num_vecs,
    const int blocks,
    const float mma_scale
)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane);
    const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane);

    constexpr int kILP = (Warps > 1) ? 2 : 1;
    const int64_t base_tile = (int64_t) blockIdx.x * (Warps * kILP) + warp * kILP;
    const int64_t total_tiles = (num_vecs + 1) >> 1;
    const int64_t full_tiles = num_vecs >> 1;

    if constexpr (kILP == 2)
    {
        if (base_tile + 1 < full_tiles)
        {
            const int64_t o0 = base_tile * 32 + lane;
            const int64_t o1 = o0 + 32;
            uint4 r0 = x[o0];
            uint4 r1 = x[o1];
            uint4 s0, s1;
            if constexpr (pre_scale || post_scale)
            {
                if constexpr (even_blocks)
                {
                    const int half_blocks = blocks >> 1;
                    const int c0 = (int) (base_tile % half_blocks);
                    const int c1 = (c0 + 1 < half_blocks) ? (c0 + 1) : 0;
                    s0 = scale_u4[(size_t) c0 * 32 + lane];
                    s1 = scale_u4[(size_t) c1 * 32 + lane];
                }
                else
                {
                    const int sub = lane >> 4;
                    const int sl = lane & 15;
                    const int b0 = (int) ((base_tile * 2 + sub) % blocks);
                    const int b1 = (int) (((base_tile + 1) * 2 + sub) % blocks);
                    s0 = scale_u4[(size_t) b0 * 16 + sl];
                    s1 = scale_u4[(size_t) b1 * 16 + sl];
                }
            }
            if constexpr (pre_scale)
            {
                r0 = had_mul_u4_h2(r0, s0);
                r1 = had_mul_u4_h2(r1, s1);
            }
            uint4 y0 = had_mma_128_tile(r0, h0_ps, h1_ps, mma_scale);
            uint4 y1 = had_mma_128_tile(r1, h0_ps, h1_ps, mma_scale);
            if constexpr (post_scale)
            {
                y0 = had_mul_u4_h2(y0, s0);
                y1 = had_mul_u4_h2(y1, s1);
            }
            out[o0] = y0;
            out[o1] = y1;
            return;
        }
    }

    #pragma unroll
    for (int t = 0; t < kILP; ++t)
    {
        const int64_t tile = base_tile + t;
        if (tile >= total_tiles) break;
        const int sub = lane >> 4;
        const int64_t vec_idx = tile * 2 + sub;
        const bool valid = vec_idx < num_vecs;
        const int64_t off = tile * 32 + lane;
        uint4 raw = valid ? x[off] : make_uint4(0u, 0u, 0u, 0u);
        uint4 sc;
        if constexpr (pre_scale || post_scale)
        {
            if (valid)
            {
                if constexpr (even_blocks)
                {
                    const int c = (int) (tile % (blocks >> 1));
                    sc = scale_u4[(size_t) c * 32 + lane];
                }
                else
                {
                    const int b = (int) (vec_idx % blocks);
                    sc = scale_u4[(size_t) b * 16 + (lane & 15)];
                }
            }
            else
            {
                sc = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if constexpr (pre_scale)
            raw = had_mul_u4_h2(raw, sc);
        uint4 res = had_mma_128_tile(raw, h0_ps, h1_ps, mma_scale);
        if constexpr (post_scale)
            res = had_mul_u4_h2(res, sc);
        if (valid)
            out[off] = res;
    }
#endif
}

template <bool pre_scale, bool post_scale, bool even_blocks, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_hf_r_128_dual_mma_kernel
(
    const uint4* __restrict__ x1,
    uint4* __restrict__ out1,
    const uint4* __restrict__ scale1_u4,
    const uint4* __restrict__ x2,
    uint4* __restrict__ out2,
    const uint4* __restrict__ scale2_u4,
    const int64_t num_vecs,
    const int blocks,
    const float mma_scale
)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t tile = (int64_t) blockIdx.x * Warps + warp;
    const int64_t total_tiles = (num_vecs + 1) >> 1;
    if (tile >= total_tiles) return;

    const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane);
    const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane);
    const int sub = lane >> 4;
    const int64_t vec_idx = tile * 2 + sub;
    const bool valid = vec_idx < num_vecs;
    const int64_t off = tile * 32 + lane;

    uint4 r1 = valid ? x1[off] : make_uint4(0u, 0u, 0u, 0u);
    uint4 r2 = valid ? x2[off] : make_uint4(0u, 0u, 0u, 0u);
    uint4 s1, s2;
    if constexpr (pre_scale || post_scale)
    {
        if (valid)
        {
            size_t soff;
            if constexpr (even_blocks)
                soff = (size_t) (tile % (blocks >> 1)) * 32 + lane;
            else
                soff = (size_t) (vec_idx % blocks) * 16 + (lane & 15);
            s1 = scale1_u4[soff];
            s2 = scale2_u4[soff];
        }
        else
        {
            s1 = make_uint4(0u, 0u, 0u, 0u);
            s2 = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if constexpr (pre_scale)
    {
        r1 = had_mul_u4_h2(r1, s1);
        r2 = had_mul_u4_h2(r2, s2);
    }
    uint4 y1 = had_mma_128_tile(r1, h0_ps, h1_ps, mma_scale);
    uint4 y2 = had_mma_128_tile(r2, h0_ps, h1_ps, mma_scale);
    if constexpr (post_scale)
    {
        y1 = had_mul_u4_h2(y1, s1);
        y2 = had_mul_u4_h2(y2, s2);
    }
    if (valid)
    {
        out1[off] = y1;
        out2[off] = y2;
    }
#endif
}

template <bool pre_scale, bool post_scale, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_hf_r_128_batch_mma_kernel
(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    const uint4* __restrict__ table_u4,
    const int64_t* __restrict__ ids,
    const int64_t num_vecs,
    const int blocks,
    const int rows_per_expert,
    const float mma_scale
)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane);
    const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane);

    constexpr int kILP = (Warps > 1) ? 2 : 1;
    const int64_t base_tile = (int64_t) blockIdx.x * (Warps * kILP) + warp * kILP;
    const int64_t total_tiles = (num_vecs + 1) >> 1;
    const int sub = lane >> 4;
    const int sl = lane & 15;

    #pragma unroll
    for (int t = 0; t < kILP; ++t)
    {
        const int64_t tile = base_tile + t;
        if (tile >= total_tiles) break;
        const int64_t vec_idx = tile * 2 + sub;
        const bool valid = vec_idx < num_vecs;
        const int64_t off = tile * 32 + lane;
        uint4 raw = valid ? x[off] : make_uint4(0u, 0u, 0u, 0u);
        uint4 sc;
        if (valid)
        {
            const int64_t row = vec_idx / blocks;
            const int col_blk = (int) (vec_idx - row * blocks);
            const int64_t eid = ids[row / rows_per_expert];
            sc = table_u4[(size_t) (eid * blocks + col_blk) * 16 + sl];
        }
        else
        {
            sc = make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (pre_scale)
            raw = had_mul_u4_h2(raw, sc);
        uint4 res = had_mma_128_tile(raw, h0_ps, h1_ps, mma_scale);
        if constexpr (post_scale)
            res = had_mul_u4_h2(res, sc);
        if (valid)
            out[off] = res;
    }
#endif
}
#else
// RDNA3 (gfx11) / RDNA4 (gfx12) wave32 16x16x16 WMMA Hadamard kernels.
// Reshapes 2x128 elements (256 halves) as 16x16 (rows 0..7 = block 0, rows 8..15 = block 1):
//   Stage 1: 1 WMMA applies H_16 / 4 along columns into FP32 accumulators.
//   Stage 2: 3 DPP/shfl_xor stages (d = 1, 2, 4) apply H_8 along rows 0..7 and 8..15 in full FP32.
static bool had_device_supports_rdna_wmma(int dev)
{
    static std::atomic<int> cached[64];
    if (dev < 0 || dev >= 64) return false;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0)
    {
        auto* prop = at::cuda::getDeviceProperties(dev);
        bool ok = prop && (std::strncmp(prop->gcnArchName, "gfx11", 5) == 0 ||
                           std::strncmp(prop->gcnArchName, "gfx12", 5) == 0);
        v = ok ? 1 : -1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0;
}

#if defined(__GFX11__) || defined(__GFX12__)
typedef _Float16 had_rdna_half8_t  __attribute__((ext_vector_type(8)));
typedef _Float16 had_rdna_half16_t __attribute__((ext_vector_type(16)));
typedef float    had_rdna_float8_t __attribute__((ext_vector_type(8)));

#if defined(__GFX12__)
using had_rdna_frag_t = had_rdna_half8_t;
#else
using had_rdna_frag_t = had_rdna_half16_t;
#endif

__device__ __forceinline__ uint32_t had_rdna_pack_h2(float a, float b)
{
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 had_rdna_mul_u4_h2(uint4 v, uint4 sc)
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

__device__ __forceinline__ had_rdna_frag_t had_rdna_make_h16_b(int lane)
{
    const unsigned col = unsigned(lane) & 15u;
    had_rdna_frag_t b;
#if defined(__GFX12__)
    const unsigned k0 = (unsigned(lane) & 16u) >> 1;
    #pragma unroll
    for (unsigned k = 0; k < 8u; ++k)
        b[k] = (__popc(col & (k0 + k)) & 1u) ? (_Float16)(-0.25f) : (_Float16)(0.25f);
#else
    #pragma unroll
    for (unsigned k = 0; k < 16u; ++k)
        b[k] = (__popc(col & k) & 1u) ? (_Float16)(-0.25f) : (_Float16)(0.25f);
#endif
    return b;
}

template <bool TrackAmax>
__device__ __forceinline__ uint4 had_rdna_wmma_128_finish(
    had_rdna_float8_t c, float mma_scale, int lane, float& amax, bool valid)
{
    #pragma unroll
    for (int d = 1; d < 8; d <<= 1)
    {
        const float sign = (lane & d) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            c[i] = fmaf(c[i], sign, __shfl_xor_sync(0xffffffffu, c[i], d));
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) c[i] *= mma_scale;

    if constexpr (TrackAmax)
    {
        if (valid)
        {
            const float m0 = fmaxf(fmaxf(fabsf(c[0]), fabsf(c[1])), fmaxf(fabsf(c[2]), fabsf(c[3])));
            const float m1 = fmaxf(fmaxf(fabsf(c[4]), fabsf(c[5])), fmaxf(fabsf(c[6]), fabsf(c[7])));
            amax = fmaxf(amax, fmaxf(m0, m1));
        }
    }

    const uint32_t p0 = had_rdna_pack_h2(c[0], c[1]);
    const uint32_t p1 = had_rdna_pack_h2(c[2], c[3]);
    const uint32_t p2 = had_rdna_pack_h2(c[4], c[5]);
    const uint32_t p3 = had_rdna_pack_h2(c[6], c[7]);
#if defined(__GFX12__)
    return make_uint4(p0, p1, p2, p3);
#else
    const bool hi = (lane >= 16);
    const uint32_t keep0 = hi ? p2 : p0;
    const uint32_t keep1 = hi ? p3 : p1;
    const uint32_t send0 = hi ? p0 : p2;
    const uint32_t send1 = hi ? p1 : p3;
    const uint32_t peer0 = __shfl_xor_sync(0xffffffffu, send0, 16);
    const uint32_t peer1 = __shfl_xor_sync(0xffffffffu, send1, 16);
    const uint32_t ev0 = hi ? peer0 : keep0;
    const uint32_t ev1 = hi ? peer1 : keep1;
    const uint32_t od0 = hi ? keep0 : peer0;
    const uint32_t od1 = hi ? keep1 : peer1;
    return make_uint4(
        __byte_perm(ev0, od0, 0x5410u),
        __byte_perm(ev0, od0, 0x7632u),
        __byte_perm(ev1, od1, 0x5410u),
        __byte_perm(ev1, od1, 0x7632u));
#endif
}

template <bool TrackAmax>
__device__ __forceinline__ uint4 had_rdna_wmma_128_step(
    uint4 raw0, uint4 raw1, had_rdna_frag_t h16_b, float mma_scale, int lane, float& amax, bool valid)
{
    had_rdna_float8_t c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(__GFX12__)
    had_rdna_half8_t a;
    *reinterpret_cast<uint4*>(&a) = raw0;
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(h16_b, a, c);
#else
    had_rdna_half16_t a;
    uint4* ap = reinterpret_cast<uint4*>(&a);
    ap[0] = raw0;
    ap[1] = raw1;
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h16_b, a, c);
#endif
    return had_rdna_wmma_128_finish<TrackAmax>(c, mma_scale, lane, amax, valid);
}
#endif

template <bool pre_scale, bool post_scale, bool even_blocks, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_hf_r_128_rdna_wmma_kernel
(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    const uint4* __restrict__ scale_u4,
    const int64_t num_vecs,
    const int blocks,
    const float mma_scale
)
{
#if defined(__GFX11__) || defined(__GFX12__)
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const had_rdna_frag_t h16_b = had_rdna_make_h16_b(lane);

    constexpr int kILP = (Warps > 1) ? 2 : 1;
    const int64_t base_tile = (int64_t) blockIdx.x * (Warps * kILP) + warp * kILP;
    const int64_t total_tiles = (num_vecs + 1) >> 1;
    const int row16 = lane & 15;
    const int row8 = lane & 7;
    const int sub = (lane >> 3) & 1;
    const int col_half = lane >> 4;
    const int u4_lane = row16 * 2 + col_half;
    float dummy_amax = 0.0f;

    #pragma unroll
    for (int t = 0; t < kILP; ++t)
    {
        const int64_t tile = base_tile + t;
        if (tile >= total_tiles) break;
        const int64_t vec_idx = tile * 2 + sub;
        const bool valid = vec_idx < num_vecs;
        const int64_t tile_base = tile * 32;

        uint4 raw0, raw1;
#if defined(__GFX12__)
        raw0 = valid ? x[tile_base + u4_lane] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = make_uint4(0u, 0u, 0u, 0u);
#else
        raw0 = valid ? x[tile_base + row16 * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = valid ? x[tile_base + row16 * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
#endif
        int b_col = 0;
        if constexpr (pre_scale || post_scale)
        {
            if (valid)
            {
                if constexpr (even_blocks)
                    b_col = (int) ((tile % (blocks >> 1)) * 2 + sub);
                else
                    b_col = (int) (vec_idx % blocks);
            }
        }
        if constexpr (pre_scale)
        {
            if (valid)
            {
#if defined(__GFX12__)
                raw0 = had_rdna_mul_u4_h2(raw0, scale_u4[(size_t) b_col * 16 + row8 * 2 + col_half]);
#else
                raw0 = had_rdna_mul_u4_h2(raw0, scale_u4[(size_t) b_col * 16 + row8 * 2 + 0]);
                raw1 = had_rdna_mul_u4_h2(raw1, scale_u4[(size_t) b_col * 16 + row8 * 2 + 1]);
#endif
            }
        }
        uint4 res = had_rdna_wmma_128_step<false>(raw0, raw1, h16_b, mma_scale, lane, dummy_amax, valid);
        if constexpr (post_scale)
        {
            if (valid)
                res = had_rdna_mul_u4_h2(res, scale_u4[(size_t) b_col * 16 + row8 * 2 + col_half]);
        }
        if (valid)
            out[tile_base + u4_lane] = res;
    }
#endif
}

template <bool pre_scale, bool post_scale, bool even_blocks, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_hf_r_128_dual_rdna_wmma_kernel
(
    const uint4* __restrict__ x1,
    uint4* __restrict__ out1,
    const uint4* __restrict__ scale1_u4,
    const uint4* __restrict__ x2,
    uint4* __restrict__ out2,
    const uint4* __restrict__ scale2_u4,
    const int64_t num_vecs,
    const int blocks,
    const float mma_scale
)
{
#if defined(__GFX11__) || defined(__GFX12__)
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t tile = (int64_t) blockIdx.x * Warps + warp;
    const int64_t total_tiles = (num_vecs + 1) >> 1;
    if (tile >= total_tiles) return;

    const had_rdna_frag_t h16_b = had_rdna_make_h16_b(lane);
    const int row16 = lane & 15;
    const int row8 = lane & 7;
    const int sub = (lane >> 3) & 1;
    const int col_half = lane >> 4;
    const int u4_lane = row16 * 2 + col_half;
    const int64_t vec_idx = tile * 2 + sub;
    const bool valid = vec_idx < num_vecs;
    const int64_t tile_base = tile * 32;
    float dummy_amax = 0.0f;

    uint4 r10, r11, r20, r21;
#if defined(__GFX12__)
    r10 = valid ? x1[tile_base + u4_lane] : make_uint4(0u, 0u, 0u, 0u);
    r20 = valid ? x2[tile_base + u4_lane] : make_uint4(0u, 0u, 0u, 0u);
    r11 = r21 = make_uint4(0u, 0u, 0u, 0u);
#else
    r10 = valid ? x1[tile_base + row16 * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
    r11 = valid ? x1[tile_base + row16 * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
    r20 = valid ? x2[tile_base + row16 * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
    r21 = valid ? x2[tile_base + row16 * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
#endif
    int b_col = 0;
    if constexpr (pre_scale || post_scale)
    {
        if (valid)
        {
            if constexpr (even_blocks)
                b_col = (int) ((tile % (blocks >> 1)) * 2 + sub);
            else
                b_col = (int) (vec_idx % blocks);
        }
    }
    if constexpr (pre_scale)
    {
        if (valid)
        {
#if defined(__GFX12__)
            r10 = had_rdna_mul_u4_h2(r10, scale1_u4[(size_t) b_col * 16 + row8 * 2 + col_half]);
            r20 = had_rdna_mul_u4_h2(r20, scale2_u4[(size_t) b_col * 16 + row8 * 2 + col_half]);
#else
            r10 = had_rdna_mul_u4_h2(r10, scale1_u4[(size_t) b_col * 16 + row8 * 2 + 0]);
            r11 = had_rdna_mul_u4_h2(r11, scale1_u4[(size_t) b_col * 16 + row8 * 2 + 1]);
            r20 = had_rdna_mul_u4_h2(r20, scale2_u4[(size_t) b_col * 16 + row8 * 2 + 0]);
            r21 = had_rdna_mul_u4_h2(r21, scale2_u4[(size_t) b_col * 16 + row8 * 2 + 1]);
#endif
        }
    }
    uint4 y1 = had_rdna_wmma_128_step<false>(r10, r11, h16_b, mma_scale, lane, dummy_amax, valid);
    uint4 y2 = had_rdna_wmma_128_step<false>(r20, r21, h16_b, mma_scale, lane, dummy_amax, valid);
    if constexpr (post_scale)
    {
        if (valid)
        {
            y1 = had_rdna_mul_u4_h2(y1, scale1_u4[(size_t) b_col * 16 + row8 * 2 + col_half]);
            y2 = had_rdna_mul_u4_h2(y2, scale2_u4[(size_t) b_col * 16 + row8 * 2 + col_half]);
        }
    }
    if (valid)
    {
        out1[tile_base + u4_lane] = y1;
        out2[tile_base + u4_lane] = y2;
    }
#endif
}

template <bool pre_scale, bool post_scale, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_hf_r_128_batch_rdna_wmma_kernel
(
    const uint4* __restrict__ x,
    uint4* __restrict__ out,
    const uint4* __restrict__ table_u4,
    const int64_t* __restrict__ ids,
    const int64_t num_vecs,
    const int blocks,
    const int rows_per_expert,
    const float mma_scale
)
{
#if defined(__GFX11__) || defined(__GFX12__)
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const had_rdna_frag_t h16_b = had_rdna_make_h16_b(lane);

    constexpr int kILP = (Warps > 1) ? 2 : 1;
    const int64_t base_tile = (int64_t) blockIdx.x * (Warps * kILP) + warp * kILP;
    const int64_t total_tiles = (num_vecs + 1) >> 1;
    const int row16 = lane & 15;
    const int row8 = lane & 7;
    const int sub = (lane >> 3) & 1;
    const int col_half = lane >> 4;
    const int u4_lane = row16 * 2 + col_half;
    float dummy_amax = 0.0f;

    #pragma unroll
    for (int t = 0; t < kILP; ++t)
    {
        const int64_t tile = base_tile + t;
        if (tile >= total_tiles) break;
        const int64_t vec_idx = tile * 2 + sub;
        const bool valid = vec_idx < num_vecs;
        const int64_t tile_base = tile * 32;

        uint4 raw0, raw1;
#if defined(__GFX12__)
        raw0 = valid ? x[tile_base + u4_lane] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = make_uint4(0u, 0u, 0u, 0u);
#else
        raw0 = valid ? x[tile_base + row16 * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = valid ? x[tile_base + row16 * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
#endif
        size_t sc_blk = 0;
        if (valid)
        {
            const int64_t row = vec_idx / blocks;
            const int col_blk = (int) (vec_idx - row * blocks);
            const int64_t eid = ids[row / rows_per_expert];
            sc_blk = (size_t) (eid * blocks + col_blk) * 16;
        }
        if constexpr (pre_scale)
        {
            if (valid)
            {
#if defined(__GFX12__)
                raw0 = had_rdna_mul_u4_h2(raw0, table_u4[sc_blk + row8 * 2 + col_half]);
#else
                raw0 = had_rdna_mul_u4_h2(raw0, table_u4[sc_blk + row8 * 2 + 0]);
                raw1 = had_rdna_mul_u4_h2(raw1, table_u4[sc_blk + row8 * 2 + 1]);
#endif
            }
        }
        uint4 res = had_rdna_wmma_128_step<false>(raw0, raw1, h16_b, mma_scale, lane, dummy_amax, valid);
        if constexpr (post_scale)
        {
            if (valid)
                res = had_rdna_mul_u4_h2(res, table_u4[sc_blk + row8 * 2 + col_half]);
        }
        if (valid)
            out[tile_base + u4_lane] = res;
    }
#endif
}
#endif

// Multi-warp SIMT kernels (used for fp32, sm_75 fallback, unaligned pointers, and ROCm)

template <bool pre_scale, bool post_scale>
__device__ __forceinline__ void had_hf_r_128_vec
(
    const half* __restrict__ in_vec,
    half* __restrict__ out_vec,
    const half* __restrict__ scale_vec,
    const float r_scale,
    const int t
)
{
    half4 v = ((const half4*) in_vec)[t];
    if constexpr (pre_scale)
    {
        half4 scales = ((const half4*) scale_vec)[t];
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }
    float v0 = __half2float(__low2half(v.x));
    float v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y));
    float v3 = __half2float(__high2half(v.y));
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, t);
    v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
    if constexpr (post_scale)
    {
        half4 scales = ((const half4*) scale_vec)[t];
        v.x = __hmul2(v.x, scales.x);
        v.y = __hmul2(v.y, scales.y);
    }
    ((half4*) out_vec)[t] = v;
}

template <bool pre_scale, bool post_scale>
__device__ __forceinline__ void had_ff_r_128_vec
(
    const float* __restrict__ in_vec,
    float* __restrict__ out_vec,
    const half* __restrict__ scale_vec,
    const float r_scale,
    const int t
)
{
    float4 v = ((const float4*) in_vec)[t];
    if constexpr (pre_scale)
    {
        half4 scales = ((const half4*) scale_vec)[t];
        v.x *= __low2float(scales.x);
        v.y *= __high2float(scales.x);
        v.z *= __low2float(scales.y);
        v.w *= __high2float(scales.y);
    }
    float s0 = v.x + v.y, d0 = v.x - v.y;
    float s1 = v.z + v.w, d1 = v.z - v.w;
    v.x = s0 + s1; v.y = d0 + d1;
    v.z = s0 - s1; v.w = d0 - d1;
    shuffle_had_f4x32(v.x, v.y, v.z, v.w, t);
    v.x *= r_scale; v.y *= r_scale; v.z *= r_scale; v.w *= r_scale;
    if constexpr (post_scale)
    {
        half4 scales = ((const half4*) scale_vec)[t];
        v.x *= __low2float(scales.x);
        v.y *= __high2float(scales.x);
        v.z *= __low2float(scales.y);
        v.w *= __high2float(scales.y);
    }
    ((float4*) out_vec)[t] = v;
}

template <bool pre_scale, bool post_scale, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_hf_r_128_kernel
(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const int64_t num_vecs,
    const int blocks,
    const float r_scale
)
{
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t vec = (int64_t) blockIdx.x * Warps + warp;
    if (vec >= num_vecs) return;
    const size_t off = (size_t) vec * 128;
    const half* sc = (pre_scale || post_scale) ? (scale + (size_t) (vec % blocks) * 128) : nullptr;
    had_hf_r_128_vec<pre_scale, post_scale>(input_ptr + off, output_ptr + off, sc, r_scale, lane);
}

template <bool pre_scale, bool post_scale, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_ff_r_128_kernel
(
    const float* __restrict__ input_ptr,
    float* __restrict__ output_ptr,
    const half* __restrict__ scale,
    const int64_t num_vecs,
    const int blocks,
    const float r_scale
)
{
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t vec = (int64_t) blockIdx.x * Warps + warp;
    if (vec >= num_vecs) return;
    const size_t off = (size_t) vec * 128;
    const half* sc = (pre_scale || post_scale) ? (scale + (size_t) (vec % blocks) * 128) : nullptr;
    had_ff_r_128_vec<pre_scale, post_scale>(input_ptr + off, output_ptr + off, sc, r_scale, lane);
}

template <bool pre_scale, bool post_scale, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_hf_r_128_dual_kernel
(
    const half* __restrict__ input1_ptr,
    half* __restrict__ output1_ptr,
    const half* __restrict__ scale_1,
    const half* __restrict__ input2_ptr,
    half* __restrict__ output2_ptr,
    const half* __restrict__ scale_2,
    const int64_t num_vecs,
    const int blocks,
    const float r_scale
)
{
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t vec = (int64_t) blockIdx.x * Warps + warp;
    if (vec >= num_vecs) return;
    const size_t off = (size_t) vec * 128;
    const size_t soff = (pre_scale || post_scale) ? ((size_t) (vec % blocks) * 128) : 0;
    had_hf_r_128_vec<pre_scale, post_scale>(input1_ptr + off, output1_ptr + off, scale_1 ? scale_1 + soff : nullptr, r_scale, lane);
    had_hf_r_128_vec<pre_scale, post_scale>(input2_ptr + off, output2_ptr + off, scale_2 ? scale_2 + soff : nullptr, r_scale, lane);
}

template <bool pre_scale, bool post_scale, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_ff_r_128_dual_kernel
(
    const float* __restrict__ input1_ptr,
    float* __restrict__ output1_ptr,
    const half* __restrict__ scale_1,
    const float* __restrict__ input2_ptr,
    float* __restrict__ output2_ptr,
    const half* __restrict__ scale_2,
    const int64_t num_vecs,
    const int blocks,
    const float r_scale
)
{
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t vec = (int64_t) blockIdx.x * Warps + warp;
    if (vec >= num_vecs) return;
    const size_t off = (size_t) vec * 128;
    const size_t soff = (pre_scale || post_scale) ? ((size_t) (vec % blocks) * 128) : 0;
    had_ff_r_128_vec<pre_scale, post_scale>(input1_ptr + off, output1_ptr + off, scale_1 ? scale_1 + soff : nullptr, r_scale, lane);
    had_ff_r_128_vec<pre_scale, post_scale>(input2_ptr + off, output2_ptr + off, scale_2 ? scale_2 + soff : nullptr, r_scale, lane);
}

// Batched-expert variant: the rows are B blocks of rows_per_expert rows, and the scale vector
// of a row comes from a [E, cols] table selected by ids[row / rows_per_expert] (the slab
// layout of moe_batch_recon.py)
template <bool pre_scale, bool post_scale, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_hf_r_128_batch_kernel
(
    const half* __restrict__ input_ptr,
    half* __restrict__ output_ptr,
    const half* __restrict__ table,
    const int64_t* __restrict__ ids,
    const int64_t num_vecs,
    const int blocks,
    const int rows_per_expert,
    const float r_scale
)
{
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t vec = (int64_t) blockIdx.x * Warps + warp;
    if (vec >= num_vecs) return;
    const int64_t row = vec / blocks;
    const int col_blk = (int) (vec - row * blocks);
    const half* sc = table + (size_t) (ids[row / rows_per_expert] * blocks + col_blk) * 128;
    const size_t off = (size_t) vec * 128;
    had_hf_r_128_vec<pre_scale, post_scale>(input_ptr + off, output_ptr + off, sc, r_scale, lane);
}

template <bool pre_scale, bool post_scale, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_ff_r_128_batch_kernel
(
    const float* __restrict__ input_ptr,
    float* __restrict__ output_ptr,
    const half* __restrict__ table,
    const int64_t* __restrict__ ids,
    const int64_t num_vecs,
    const int blocks,
    const int rows_per_expert,
    const float r_scale
)
{
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t vec = (int64_t) blockIdx.x * Warps + warp;
    if (vec >= num_vecs) return;
    const int64_t row = vec / blocks;
    const int col_blk = (int) (vec - row * blocks);
    const half* sc = table + (size_t) (ids[row / rows_per_expert] * blocks + col_blk) * 128;
    const size_t off = (size_t) vec * 128;
    had_ff_r_128_vec<pre_scale, post_scale>(input_ptr + off, output_ptr + off, sc, r_scale, lane);
}

/*
Compute y = (x.view(-1, 128) @ had_128).view(x.shape)
Works inplace if y == x
x and y must be same dtype, either float16 or float32
*/
void had_r_128
(
    const at::Tensor& input,
    const at::Tensor& output,
    const c10::optional<at::Tensor>& pre_scale,
    const c10::optional<at::Tensor>& post_scale,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_DIV(input, 1, 128);
    int rows = input.size(0);
    int cols = input.size(1);

    int blocks = cols / 128;
    float r_scale = scale * 0.088388347648f; // scale / sqrt(128)
    int64_t num_vecs = (int64_t) rows * blocks;

    if (input.dtype() == at::kHalf)
    {
        TORCH_CHECK_DTYPE(output, kHalf);
        if (!rows || !blocks) return;
        const bool has_pre = pre_scale.has_value();
        const bool has_post = !has_pre && post_scale.has_value();
        const half* sc_ptr = has_pre ? (const half*) OPTPTR(pre_scale)
                           : (has_post ? (const half*) OPTPTR(post_scale) : nullptr);
#if !defined(USE_ROCM)
        const bool aligned16 = (((uintptr_t) input.data_ptr() | (uintptr_t) output.data_ptr() | (uintptr_t) sc_ptr) & 15u) == 0u;
        if (aligned16 && had_device_supports_mma(input.get_device()))
        {
            const int64_t total_tiles = (num_vecs + 1) >> 1;
            const bool even_blocks = (blocks & 1) == 0;
            const float mma_scale = r_scale * 4.0f;
            auto launch_mma = [&](auto pre_tag, auto post_tag)
            {
                constexpr bool Pre = decltype(pre_tag)::value;
                constexpr bool Post = decltype(post_tag)::value;
                if (total_tiles >= 64)
                {
                    int grid = (int) ((total_tiles + 15) >> 4);
                    if (even_blocks)
                        had_hf_r_128_mma_kernel<Pre, Post, true, 8><<<grid, 256, 0, stream>>>
                        ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) sc_ptr, num_vecs, blocks, mma_scale);
                    else
                        had_hf_r_128_mma_kernel<Pre, Post, false, 8><<<grid, 256, 0, stream>>>
                        ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) sc_ptr, num_vecs, blocks, mma_scale);
                }
                else
                {
                    int grid = (int) total_tiles;
                    if (even_blocks)
                        had_hf_r_128_mma_kernel<Pre, Post, true, 1><<<grid, 32, 0, stream>>>
                        ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) sc_ptr, num_vecs, blocks, mma_scale);
                    else
                        had_hf_r_128_mma_kernel<Pre, Post, false, 1><<<grid, 32, 0, stream>>>
                        ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) sc_ptr, num_vecs, blocks, mma_scale);
                }
            };
            if (has_pre)       launch_mma(std::true_type{}, std::false_type{});
            else if (has_post) launch_mma(std::false_type{}, std::true_type{});
            else               launch_mma(std::false_type{}, std::false_type{});
            cuda_check(cudaPeekAtLastError());
            return;
        }
#else
        const bool aligned16 = (((uintptr_t) input.data_ptr() | (uintptr_t) output.data_ptr() | (uintptr_t) sc_ptr) & 15u) == 0u;
        if (aligned16 && had_device_supports_rdna_wmma(input.get_device()))
        {
            const int64_t total_tiles = (num_vecs + 1) >> 1;
            const bool even_blocks = (blocks & 1) == 0;
            const float mma_scale = r_scale * 4.0f;
            auto launch_wmma = [&](auto pre_tag, auto post_tag)
            {
                constexpr bool Pre = decltype(pre_tag)::value;
                constexpr bool Post = decltype(post_tag)::value;
                if (total_tiles >= 64)
                {
                    int grid = (int) ((total_tiles + 15) >> 4);
                    if (even_blocks)
                        had_hf_r_128_rdna_wmma_kernel<Pre, Post, true, 8><<<grid, 256, 0, stream>>>
                        ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) sc_ptr, num_vecs, blocks, mma_scale);
                    else
                        had_hf_r_128_rdna_wmma_kernel<Pre, Post, false, 8><<<grid, 256, 0, stream>>>
                        ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) sc_ptr, num_vecs, blocks, mma_scale);
                }
                else
                {
                    int grid = (int) total_tiles;
                    if (even_blocks)
                        had_hf_r_128_rdna_wmma_kernel<Pre, Post, true, 1><<<grid, 32, 0, stream>>>
                        ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) sc_ptr, num_vecs, blocks, mma_scale);
                    else
                        had_hf_r_128_rdna_wmma_kernel<Pre, Post, false, 1><<<grid, 32, 0, stream>>>
                        ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) sc_ptr, num_vecs, blocks, mma_scale);
                }
            };
            if (has_pre)       launch_wmma(std::true_type{}, std::false_type{});
            else if (has_post) launch_wmma(std::false_type{}, std::true_type{});
            else               launch_wmma(std::false_type{}, std::false_type{});
            cuda_check(cudaPeekAtLastError());
            return;
        }
#endif
        auto launch_simt = [&](auto pre_tag, auto post_tag)
        {
            constexpr bool Pre = decltype(pre_tag)::value;
            constexpr bool Post = decltype(post_tag)::value;
            if (num_vecs >= 64)
                had_hf_r_128_kernel<Pre, Post, 8><<<(int) ((num_vecs + 7) >> 3), 256, 0, stream>>>
                ((const half*) input.data_ptr(), (half*) output.data_ptr(), sc_ptr, num_vecs, blocks, r_scale);
            else
                had_hf_r_128_kernel<Pre, Post, 1><<<(int) num_vecs, 32, 0, stream>>>
                ((const half*) input.data_ptr(), (half*) output.data_ptr(), sc_ptr, num_vecs, blocks, r_scale);
        };
        if (has_pre)       launch_simt(std::true_type{}, std::false_type{});
        else if (has_post) launch_simt(std::false_type{}, std::true_type{});
        else               launch_simt(std::false_type{}, std::false_type{});
        cuda_check(cudaPeekAtLastError());
    }

    else if (input.dtype() == at::kFloat)
    {
        TORCH_CHECK_DTYPE(output, kFloat);
        if (!rows || !blocks) return;
        const bool has_pre = pre_scale.has_value();
        const bool has_post = !has_pre && post_scale.has_value();
        const half* sc_ptr = has_pre ? (const half*) OPTPTR(pre_scale)
                           : (has_post ? (const half*) OPTPTR(post_scale) : nullptr);
        auto launch_f32 = [&](auto pre_tag, auto post_tag)
        {
            constexpr bool Pre = decltype(pre_tag)::value;
            constexpr bool Post = decltype(post_tag)::value;
            if (num_vecs >= 64)
                had_ff_r_128_kernel<Pre, Post, 8><<<(int) ((num_vecs + 7) >> 3), 256, 0, stream>>>
                ((const float*) input.data_ptr(), (float*) output.data_ptr(), sc_ptr, num_vecs, blocks, r_scale);
            else
                had_ff_r_128_kernel<Pre, Post, 1><<<(int) num_vecs, 32, 0, stream>>>
                ((const float*) input.data_ptr(), (float*) output.data_ptr(), sc_ptr, num_vecs, blocks, r_scale);
        };
        if (has_pre)       launch_f32(std::true_type{}, std::false_type{});
        else if (has_post) launch_f32(std::false_type{}, std::true_type{});
        else               launch_f32(std::false_type{}, std::false_type{});
        cuda_check(cudaPeekAtLastError());
    }

    else TORCH_CHECK(false, "unsupported datatype");
}

void had_r_128_dual
(
    const at::Tensor& input1,
    const at::Tensor& output1,
    const c10::optional<at::Tensor>& pre_scale1,
    const c10::optional<at::Tensor>& post_scale1,
    const at::Tensor& input2,
    const at::Tensor& output2,
    const c10::optional<at::Tensor>& pre_scale2,
    const c10::optional<at::Tensor>& post_scale2,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input1.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_FULL(input1, output1);
    TORCH_CHECK_SHAPES_FULL(input1, input2);
    TORCH_CHECK_SHAPES_FULL(output1, output2);
    TORCH_CHECK_DIM(input1, 2);
    TORCH_CHECK_DIV(input1, 1, 128);
    int rows = input1.size(0);
    int cols = input1.size(1);

    TORCH_CHECK(
        pre_scale1.has_value() == pre_scale2.has_value() &&
        post_scale1.has_value() == post_scale2.has_value(),
        "Cannot mix scaling modes in dual had"
    )

    int blocks = cols / 128;
    float r_scale = scale * 0.088388347648f; // scale / sqrt(128)
    int64_t num_vecs = (int64_t) rows * blocks;

    if (input1.dtype() == at::kHalf)
    {
        TORCH_CHECK_DTYPE(output1, kHalf);
        if (!rows || !blocks) return;
        const bool has_pre = pre_scale1.has_value();
        const bool has_post = !has_pre && post_scale1.has_value();
        const half* sc1 = has_pre ? (const half*) OPTPTR(pre_scale1)
                        : (has_post ? (const half*) OPTPTR(post_scale1) : nullptr);
        const half* sc2 = has_pre ? (const half*) OPTPTR(pre_scale2)
                        : (has_post ? (const half*) OPTPTR(post_scale2) : nullptr);
#if !defined(USE_ROCM)
        const bool aligned16 = (
            ((uintptr_t) input1.data_ptr() | (uintptr_t) output1.data_ptr() |
             (uintptr_t) input2.data_ptr() | (uintptr_t) output2.data_ptr() |
             (uintptr_t) sc1 | (uintptr_t) sc2) & 15u
        ) == 0u;
        if (aligned16 && had_device_supports_mma(input1.get_device()))
        {
            const int64_t total_tiles = (num_vecs + 1) >> 1;
            const bool even_blocks = (blocks & 1) == 0;
            const float mma_scale = r_scale * 4.0f;
            auto launch_mma = [&](auto pre_tag, auto post_tag)
            {
                constexpr bool Pre = decltype(pre_tag)::value;
                constexpr bool Post = decltype(post_tag)::value;
                if (total_tiles >= 64)
                {
                    int grid = (int) ((total_tiles + 7) >> 3);
                    if (even_blocks)
                        had_hf_r_128_dual_mma_kernel<Pre, Post, true, 8><<<grid, 256, 0, stream>>>
                        ((const uint4*) input1.data_ptr(), (uint4*) output1.data_ptr(), (const uint4*) sc1,
                         (const uint4*) input2.data_ptr(), (uint4*) output2.data_ptr(), (const uint4*) sc2,
                         num_vecs, blocks, mma_scale);
                    else
                        had_hf_r_128_dual_mma_kernel<Pre, Post, false, 8><<<grid, 256, 0, stream>>>
                        ((const uint4*) input1.data_ptr(), (uint4*) output1.data_ptr(), (const uint4*) sc1,
                         (const uint4*) input2.data_ptr(), (uint4*) output2.data_ptr(), (const uint4*) sc2,
                         num_vecs, blocks, mma_scale);
                }
                else
                {
                    int grid = (int) total_tiles;
                    if (even_blocks)
                        had_hf_r_128_dual_mma_kernel<Pre, Post, true, 1><<<grid, 32, 0, stream>>>
                        ((const uint4*) input1.data_ptr(), (uint4*) output1.data_ptr(), (const uint4*) sc1,
                         (const uint4*) input2.data_ptr(), (uint4*) output2.data_ptr(), (const uint4*) sc2,
                         num_vecs, blocks, mma_scale);
                    else
                        had_hf_r_128_dual_mma_kernel<Pre, Post, false, 1><<<grid, 32, 0, stream>>>
                        ((const uint4*) input1.data_ptr(), (uint4*) output1.data_ptr(), (const uint4*) sc1,
                         (const uint4*) input2.data_ptr(), (uint4*) output2.data_ptr(), (const uint4*) sc2,
                         num_vecs, blocks, mma_scale);
                }
            };
            if (has_pre)       launch_mma(std::true_type{}, std::false_type{});
            else if (has_post) launch_mma(std::false_type{}, std::true_type{});
            else               launch_mma(std::false_type{}, std::false_type{});
            cuda_check(cudaPeekAtLastError());
            return;
        }
#else
        const bool aligned16 = (
            ((uintptr_t) input1.data_ptr() | (uintptr_t) output1.data_ptr() |
             (uintptr_t) input2.data_ptr() | (uintptr_t) output2.data_ptr() |
             (uintptr_t) sc1 | (uintptr_t) sc2) & 15u
        ) == 0u;
        if (aligned16 && had_device_supports_rdna_wmma(input1.get_device()))
        {
            const int64_t total_tiles = (num_vecs + 1) >> 1;
            const bool even_blocks = (blocks & 1) == 0;
            const float mma_scale = r_scale * 4.0f;
            auto launch_wmma = [&](auto pre_tag, auto post_tag)
            {
                constexpr bool Pre = decltype(pre_tag)::value;
                constexpr bool Post = decltype(post_tag)::value;
                if (total_tiles >= 64)
                {
                    int grid = (int) ((total_tiles + 7) >> 3);
                    if (even_blocks)
                        had_hf_r_128_dual_rdna_wmma_kernel<Pre, Post, true, 8><<<grid, 256, 0, stream>>>
                        ((const uint4*) input1.data_ptr(), (uint4*) output1.data_ptr(), (const uint4*) sc1,
                         (const uint4*) input2.data_ptr(), (uint4*) output2.data_ptr(), (const uint4*) sc2,
                         num_vecs, blocks, mma_scale);
                    else
                        had_hf_r_128_dual_rdna_wmma_kernel<Pre, Post, false, 8><<<grid, 256, 0, stream>>>
                        ((const uint4*) input1.data_ptr(), (uint4*) output1.data_ptr(), (const uint4*) sc1,
                         (const uint4*) input2.data_ptr(), (uint4*) output2.data_ptr(), (const uint4*) sc2,
                         num_vecs, blocks, mma_scale);
                }
                else
                {
                    int grid = (int) total_tiles;
                    if (even_blocks)
                        had_hf_r_128_dual_rdna_wmma_kernel<Pre, Post, true, 1><<<grid, 32, 0, stream>>>
                        ((const uint4*) input1.data_ptr(), (uint4*) output1.data_ptr(), (const uint4*) sc1,
                         (const uint4*) input2.data_ptr(), (uint4*) output2.data_ptr(), (const uint4*) sc2,
                         num_vecs, blocks, mma_scale);
                    else
                        had_hf_r_128_dual_rdna_wmma_kernel<Pre, Post, false, 1><<<grid, 32, 0, stream>>>
                        ((const uint4*) input1.data_ptr(), (uint4*) output1.data_ptr(), (const uint4*) sc1,
                         (const uint4*) input2.data_ptr(), (uint4*) output2.data_ptr(), (const uint4*) sc2,
                         num_vecs, blocks, mma_scale);
                }
            };
            if (has_pre)       launch_wmma(std::true_type{}, std::false_type{});
            else if (has_post) launch_wmma(std::false_type{}, std::true_type{});
            else               launch_wmma(std::false_type{}, std::false_type{});
            cuda_check(cudaPeekAtLastError());
            return;
        }
#endif
        auto launch_simt = [&](auto pre_tag, auto post_tag)
        {
            constexpr bool Pre = decltype(pre_tag)::value;
            constexpr bool Post = decltype(post_tag)::value;
            if (num_vecs >= 64)
                had_hf_r_128_dual_kernel<Pre, Post, 8><<<(int) ((num_vecs + 7) >> 3), 256, 0, stream>>>
                ((const half*) input1.data_ptr(), (half*) output1.data_ptr(), sc1,
                 (const half*) input2.data_ptr(), (half*) output2.data_ptr(), sc2, num_vecs, blocks, r_scale);
            else
                had_hf_r_128_dual_kernel<Pre, Post, 1><<<(int) num_vecs, 32, 0, stream>>>
                ((const half*) input1.data_ptr(), (half*) output1.data_ptr(), sc1,
                 (const half*) input2.data_ptr(), (half*) output2.data_ptr(), sc2, num_vecs, blocks, r_scale);
        };
        if (has_pre)       launch_simt(std::true_type{}, std::false_type{});
        else if (has_post) launch_simt(std::false_type{}, std::true_type{});
        else               launch_simt(std::false_type{}, std::false_type{});
        cuda_check(cudaPeekAtLastError());
    }

    else if (input1.dtype() == at::kFloat)
    {
        TORCH_CHECK_DTYPE(output1, kFloat);
        if (!rows || !blocks) return;
        const bool has_pre = pre_scale1.has_value();
        const bool has_post = !has_pre && post_scale1.has_value();
        const half* sc1 = has_pre ? (const half*) OPTPTR(pre_scale1)
                        : (has_post ? (const half*) OPTPTR(post_scale1) : nullptr);
        const half* sc2 = has_pre ? (const half*) OPTPTR(pre_scale2)
                        : (has_post ? (const half*) OPTPTR(post_scale2) : nullptr);
        auto launch_f32 = [&](auto pre_tag, auto post_tag)
        {
            constexpr bool Pre = decltype(pre_tag)::value;
            constexpr bool Post = decltype(post_tag)::value;
            if (num_vecs >= 64)
                had_ff_r_128_dual_kernel<Pre, Post, 8><<<(int) ((num_vecs + 7) >> 3), 256, 0, stream>>>
                ((const float*) input1.data_ptr(), (float*) output1.data_ptr(), sc1,
                 (const float*) input2.data_ptr(), (float*) output2.data_ptr(), sc2, num_vecs, blocks, r_scale);
            else
                had_ff_r_128_dual_kernel<Pre, Post, 1><<<(int) num_vecs, 32, 0, stream>>>
                ((const float*) input1.data_ptr(), (float*) output1.data_ptr(), sc1,
                 (const float*) input2.data_ptr(), (float*) output2.data_ptr(), sc2, num_vecs, blocks, r_scale);
        };
        if (has_pre)       launch_f32(std::true_type{}, std::false_type{});
        else if (has_post) launch_f32(std::false_type{}, std::true_type{});
        else               launch_f32(std::false_type{}, std::false_type{});
        cuda_check(cudaPeekAtLastError());
    }

    else TORCH_CHECK(false, "unsupported datatype");
}


/*
had_r_128 over a [B * rows_per_expert, cols] slab with per-expert pre/post scale vectors: the
scale of row r is table[ids[r / rows_per_expert]], tables are [E, cols] half. Works in place.
*/
void had_r_128_batch
(
    const at::Tensor& input,
    const at::Tensor& output,
    const c10::optional<at::Tensor>& pre_table,
    const c10::optional<at::Tensor>& post_table,
    const at::Tensor& ids,
    int rows_per_expert,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_DIV(input, 1, 128);
    TORCH_CHECK_DTYPE(ids, kLong);
    TORCH_CHECK(ids.is_contiguous(), "ids must be contiguous");
    TORCH_CHECK(rows_per_expert > 0, "rows_per_expert must be positive");
    TORCH_CHECK(pre_table.has_value() != post_table.has_value(), "exactly one of pre_table / post_table");
    int rows = input.size(0);
    int cols = input.size(1);
    TORCH_CHECK(rows % rows_per_expert == 0, "rows must be a multiple of rows_per_expert");
    TORCH_CHECK(ids.numel() >= rows / rows_per_expert, "ids too short for the slab");
    const at::Tensor& table = pre_table.has_value() ? pre_table.value() : post_table.value();
    TORCH_CHECK_DTYPE(table, kHalf);
    TORCH_CHECK_DIM(table, 2);
    TORCH_CHECK(table.is_contiguous() && table.size(1) == cols, "scale table must be contiguous [E, cols]");

    int blocks = cols / 128;
    float r_scale = scale * 0.088388347648f;
    int64_t num_vecs = (int64_t) rows * blocks;
    bool pre = pre_table.has_value();

    if (input.dtype() == at::kHalf)
    {
        TORCH_CHECK_DTYPE(output, kHalf);
        if (!rows || !blocks) return;
#if !defined(USE_ROCM)
        const bool aligned16 = (
            ((uintptr_t) input.data_ptr() | (uintptr_t) output.data_ptr() | (uintptr_t) table.data_ptr()) & 15u
        ) == 0u;
        if (aligned16 && had_device_supports_mma(input.get_device()))
        {
            const int64_t total_tiles = (num_vecs + 1) >> 1;
            const float mma_scale = r_scale * 4.0f;
            auto launch_mma = [&](auto pre_tag, auto post_tag)
            {
                constexpr bool Pre = decltype(pre_tag)::value;
                constexpr bool Post = decltype(post_tag)::value;
                if (total_tiles >= 64)
                    had_hf_r_128_batch_mma_kernel<Pre, Post, 8><<<(int) ((total_tiles + 15) >> 4), 256, 0, stream>>>
                    ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) table.data_ptr(),
                     (const int64_t*) ids.data_ptr(), num_vecs, blocks, rows_per_expert, mma_scale);
                else
                    had_hf_r_128_batch_mma_kernel<Pre, Post, 1><<<(int) total_tiles, 32, 0, stream>>>
                    ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) table.data_ptr(),
                     (const int64_t*) ids.data_ptr(), num_vecs, blocks, rows_per_expert, mma_scale);
            };
            if (pre) launch_mma(std::true_type{}, std::false_type{});
            else     launch_mma(std::false_type{}, std::true_type{});
            cuda_check(cudaPeekAtLastError());
            return;
        }
#else
        const bool aligned16 = (
            ((uintptr_t) input.data_ptr() | (uintptr_t) output.data_ptr() | (uintptr_t) table.data_ptr()) & 15u
        ) == 0u;
        if (aligned16 && had_device_supports_rdna_wmma(input.get_device()))
        {
            const int64_t total_tiles = (num_vecs + 1) >> 1;
            const float mma_scale = r_scale * 4.0f;
            auto launch_wmma = [&](auto pre_tag, auto post_tag)
            {
                constexpr bool Pre = decltype(pre_tag)::value;
                constexpr bool Post = decltype(post_tag)::value;
                if (total_tiles >= 64)
                    had_hf_r_128_batch_rdna_wmma_kernel<Pre, Post, 8><<<(int) ((total_tiles + 15) >> 4), 256, 0, stream>>>
                    ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) table.data_ptr(),
                     (const int64_t*) ids.data_ptr(), num_vecs, blocks, rows_per_expert, mma_scale);
                else
                    had_hf_r_128_batch_rdna_wmma_kernel<Pre, Post, 1><<<(int) total_tiles, 32, 0, stream>>>
                    ((const uint4*) input.data_ptr(), (uint4*) output.data_ptr(), (const uint4*) table.data_ptr(),
                     (const int64_t*) ids.data_ptr(), num_vecs, blocks, rows_per_expert, mma_scale);
            };
            if (pre) launch_wmma(std::true_type{}, std::false_type{});
            else     launch_wmma(std::false_type{}, std::true_type{});
            cuda_check(cudaPeekAtLastError());
            return;
        }
#endif
        auto launch_simt = [&](auto pre_tag, auto post_tag)
        {
            constexpr bool Pre = decltype(pre_tag)::value;
            constexpr bool Post = decltype(post_tag)::value;
            if (num_vecs >= 64)
                had_hf_r_128_batch_kernel<Pre, Post, 8><<<(int) ((num_vecs + 7) >> 3), 256, 0, stream>>>
                ((const half*) input.data_ptr(), (half*) output.data_ptr(), (const half*) table.data_ptr(),
                 (const int64_t*) ids.data_ptr(), num_vecs, blocks, rows_per_expert, r_scale);
            else
                had_hf_r_128_batch_kernel<Pre, Post, 1><<<(int) num_vecs, 32, 0, stream>>>
                ((const half*) input.data_ptr(), (half*) output.data_ptr(), (const half*) table.data_ptr(),
                 (const int64_t*) ids.data_ptr(), num_vecs, blocks, rows_per_expert, r_scale);
        };
        if (pre) launch_simt(std::true_type{}, std::false_type{});
        else     launch_simt(std::false_type{}, std::true_type{});
    }
    else if (input.dtype() == at::kFloat)
    {
        TORCH_CHECK_DTYPE(output, kFloat);
        if (!rows || !blocks) return;
        auto launch_f32 = [&](auto pre_tag, auto post_tag)
        {
            constexpr bool Pre = decltype(pre_tag)::value;
            constexpr bool Post = decltype(post_tag)::value;
            if (num_vecs >= 64)
                had_ff_r_128_batch_kernel<Pre, Post, 8><<<(int) ((num_vecs + 7) >> 3), 256, 0, stream>>>
                ((const float*) input.data_ptr(), (float*) output.data_ptr(), (const half*) table.data_ptr(),
                 (const int64_t*) ids.data_ptr(), num_vecs, blocks, rows_per_expert, r_scale);
            else
                had_ff_r_128_batch_kernel<Pre, Post, 1><<<(int) num_vecs, 32, 0, stream>>>
                ((const float*) input.data_ptr(), (float*) output.data_ptr(), (const half*) table.data_ptr(),
                 (const int64_t*) ids.data_ptr(), num_vecs, blocks, rows_per_expert, r_scale);
        };
        if (pre) launch_f32(std::true_type{}, std::false_type{});
        else     launch_f32(std::false_type{}, std::true_type{});
    }
    else TORCH_CHECK(false, "unsupported datatype");
    cuda_check(cudaPeekAtLastError());
}

#if !defined(USE_ROCM)
template <bool pre_scale>
__global__ __launch_bounds__(256)
void had_r_128_quant_int8_smem_mma_kernel
(
    const uint4* __restrict__ input_ptr,
    int8_t* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const uint4* __restrict__ scale_ptr,
    const int cols,
    const float mma_scale
)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    extern __shared__ half s_row[];
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int blocks = cols >> 7;
    const int num_tiles = (blocks + 1) >> 1;

    const uint2 h0_ps = had_sylvester_mma_ps_128<true>(lane);
    const uint2 h1_ps = had_sylvester_mma_ps_128<false>(lane);

    const uint4* x_row = input_ptr + (size_t) row * (cols >> 3);
    uint4* s_u4 = (uint4*) s_row;
    int8_t* xq_row = output_ptr + (size_t) row * cols;

    float local_amax = 0.0f;
    for (int tile = warp; tile < num_tiles; tile += 8)
    {
        const int blk = tile * 2 + (lane >> 4);
        const bool valid = blk < blocks;
        const int u4_off = tile * 32 + lane;
        uint4 raw = valid ? x_row[u4_off] : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (pre_scale)
        {
            if (valid)
                raw = had_mul_u4_h2(raw, scale_ptr[u4_off]);
        }
        uint4 out = had_mma_128_tile_amax(raw, h0_ps, h1_ps, mma_scale, local_amax, valid);
        if (valid)
            s_u4[u4_off] = out;
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, d));
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (t == 0)
    {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    const int vecs8 = cols >> 3;
    auto pack4 = [&](const __half2 h01, const __half2 h23) -> uint32_t
    {
        int q0 = __float2int_rn(__half2float(__low2half(h01))  * inv_scale);
        int q1 = __float2int_rn(__half2float(__high2half(h01)) * inv_scale);
        int q2 = __float2int_rn(__half2float(__low2half(h23))  * inv_scale);
        int q3 = __float2int_rn(__half2float(__high2half(h23)) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        uint32_t p01 = __byte_perm((uint32_t) q0, (uint32_t) q1, 0x0040u);
        uint32_t p23 = __byte_perm((uint32_t) q2, (uint32_t) q3, 0x0040u);
        return __byte_perm(p01, p23, 0x5410u);
    };
    for (int i = t; i < vecs8; i += 256)
    {
        uint4 v = s_u4[i];
        uint2 packed;
        packed.x = pack4(*reinterpret_cast<const __half2*>(&v.x), *reinterpret_cast<const __half2*>(&v.y));
        packed.y = pack4(*reinterpret_cast<const __half2*>(&v.z), *reinterpret_cast<const __half2*>(&v.w));
        ((uint2*) xq_row)[i] = packed;
    }
#endif
}
#else
template <bool pre_scale>
__global__ __launch_bounds__(256)
void had_r_128_quant_int8_smem_rdna_wmma_kernel
(
    const uint4* __restrict__ input_ptr,
    int8_t* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const uint4* __restrict__ scale_ptr,
    const int cols,
    const float mma_scale
)
{
#if defined(__GFX11__) || defined(__GFX12__)
    extern __shared__ half s_row[];
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int blocks = cols >> 7;
    const int num_tiles = (blocks + 1) >> 1;

    const had_rdna_frag_t h16_b = had_rdna_make_h16_b(lane);
    const int row16 = lane & 15;
    const int sub = (lane >> 3) & 1;
    const int col_half = lane >> 4;
    const int u4_lane = row16 * 2 + col_half;

    const uint4* x_row = input_ptr + (size_t) row * (cols >> 3);
    uint4* s_u4 = (uint4*) s_row;
    int8_t* xq_row = output_ptr + (size_t) row * cols;

    float local_amax = 0.0f;
    for (int tile = warp; tile < num_tiles; tile += 8)
    {
        const int blk = tile * 2 + sub;
        const bool valid = blk < blocks;
        const int tile_base = tile * 32;
        uint4 raw0, raw1;
#if defined(__GFX12__)
        raw0 = valid ? x_row[tile_base + u4_lane] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (pre_scale)
        {
            if (valid)
                raw0 = had_rdna_mul_u4_h2(raw0, scale_ptr[tile_base + u4_lane]);
        }
#else
        raw0 = valid ? x_row[tile_base + row16 * 2 + 0] : make_uint4(0u, 0u, 0u, 0u);
        raw1 = valid ? x_row[tile_base + row16 * 2 + 1] : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (pre_scale)
        {
            if (valid)
            {
                raw0 = had_rdna_mul_u4_h2(raw0, scale_ptr[tile_base + row16 * 2 + 0]);
                raw1 = had_rdna_mul_u4_h2(raw1, scale_ptr[tile_base + row16 * 2 + 1]);
            }
        }
#endif
        uint4 out = had_rdna_wmma_128_step<true>(raw0, raw1, h16_b, mma_scale, lane, local_amax, valid);
        if (valid)
            s_u4[tile_base + u4_lane] = out;
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, d));
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (t == 0)
    {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    const int vecs8 = cols >> 3;
    auto pack4 = [&](const __half2 h01, const __half2 h23) -> uint32_t
    {
        int q0 = __float2int_rn(__half2float(__low2half(h01))  * inv_scale);
        int q1 = __float2int_rn(__half2float(__high2half(h01)) * inv_scale);
        int q2 = __float2int_rn(__half2float(__low2half(h23))  * inv_scale);
        int q3 = __float2int_rn(__half2float(__high2half(h23)) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        uint32_t p01 = __byte_perm((uint32_t) q0, (uint32_t) q1, 0x0040u);
        uint32_t p23 = __byte_perm((uint32_t) q2, (uint32_t) q3, 0x0040u);
        return __byte_perm(p01, p23, 0x5410u);
    };
    for (int i = t; i < vecs8; i += 256)
    {
        uint4 v = s_u4[i];
        uint2 packed;
        packed.x = pack4(*reinterpret_cast<const __half2*>(&v.x), *reinterpret_cast<const __half2*>(&v.y));
        packed.y = pack4(*reinterpret_cast<const __half2*>(&v.z), *reinterpret_cast<const __half2*>(&v.w));
        ((uint2*) xq_row)[i] = packed;
    }
#endif
}
#endif

template <bool pre_scale>
__global__ __launch_bounds__(256)
void had_r_128_quant_int8_smem_kernel
(
    const half* __restrict__ input_ptr,
    int8_t* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const half* __restrict__ scale_ptr,
    const int cols,
    const float r_scale
)
{
    extern __shared__ half s_row[];
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int blocks = cols >> 7;

    const half* x_row = input_ptr + (size_t) row * cols;
    int8_t* xq_row = output_ptr + (size_t) row * cols;

    float local_amax = 0.0f;
    for (int ch = warp; ch < blocks; ch += 8)
    {
        half4 v = ((const half4*) (x_row + ch * 128))[lane];
        if constexpr (pre_scale)
        {
            half4 sc = ((const half4*) (scale_ptr + ch * 128))[lane];
            v.x = __hmul2(v.x, sc.x);
            v.y = __hmul2(v.y, sc.y);
        }
        float v0 = __half2float(__low2half(v.x));
        float v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y));
        float v3 = __half2float(__high2half(v.y));
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1;
        float h2 = s0 - s1, h3 = d0 - d1;
        shuffle_had_f4x32(h0, h1, h2, h3, lane);
        h0 *= r_scale; h1 *= r_scale; h2 *= r_scale; h3 *= r_scale;
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))));
        half4 out_h;
        out_h.x = __floats2half2_rn(h0, h1);
        out_h.y = __floats2half2_rn(h2, h3);
        ((half4*) (s_row + ch * 128))[lane] = out_h;
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, d));
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (t == 0)
    {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    float inv_scale = s_inv_scale;
    int vecs = cols >> 2;
    for (int i = t; i < vecs; i += 256)
    {
        half4 v = ((const half4*) s_row)[i];
        int q0 = __float2int_rn(__half2float(__low2half(v.x))  * inv_scale);
        int q1 = __float2int_rn(__half2float(__high2half(v.x)) * inv_scale);
        int q2 = __float2int_rn(__half2float(__low2half(v.y))  * inv_scale);
        int q3 = __float2int_rn(__half2float(__high2half(v.y)) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        uint32_t p01 = __byte_perm((uint32_t) q0, (uint32_t) q1, 0x0040u);
        uint32_t p23 = __byte_perm((uint32_t) q2, (uint32_t) q3, 0x0040u);
        ((uint32_t*) xq_row)[i] = __byte_perm(p01, p23, 0x5410u);
    }
}

__global__ __launch_bounds__(256)
void quant_rows_int8_kernel
(
    const half* __restrict__ input_ptr,
    int8_t* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const int cols
)
{
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;
    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int vecs = cols >> 2;

    const half* x_row = input_ptr + (size_t) row * cols;
    int8_t* xq_row = output_ptr + (size_t) row * cols;

    float local_amax = 0.0f;
    for (int i = t; i < vecs; i += 256)
    {
        half4 v = ((const half4*) x_row)[i];
        float v0 = fabsf(__half2float(__low2half(v.x)));
        float v1 = fabsf(__half2float(__high2half(v.x)));
        float v2 = fabsf(__half2float(__low2half(v.y)));
        float v3 = fabsf(__half2float(__high2half(v.y)));
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, d));
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();
    if (t == 0)
    {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();
    float inv_scale = s_inv_scale;
    for (int i = t; i < vecs; i += 256)
    {
        half4 v = ((const half4*) x_row)[i];
        int q0 = __float2int_rn(__half2float(__low2half(v.x))  * inv_scale);
        int q1 = __float2int_rn(__half2float(__high2half(v.x)) * inv_scale);
        int q2 = __float2int_rn(__half2float(__low2half(v.y))  * inv_scale);
        int q3 = __float2int_rn(__half2float(__high2half(v.y)) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        uint32_t p01 = __byte_perm((uint32_t) q0, (uint32_t) q1, 0x0040u);
        uint32_t p23 = __byte_perm((uint32_t) q2, (uint32_t) q3, 0x0040u);
        ((uint32_t*) xq_row)[i] = __byte_perm(p01, p23, 0x5410u);
    }
}

void had_r_128_quant_int8
(
    const at::Tensor& input,
    const at::Tensor& output,
    const at::Tensor& row_scales,
    const c10::optional<at::Tensor>& pre_scale,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DTYPE(input, kHalf);
    TORCH_CHECK_DTYPE(output, kChar);
    TORCH_CHECK_DTYPE(row_scales, kFloat);
    TORCH_CHECK(input.is_contiguous() && output.is_contiguous() && row_scales.is_contiguous(),
                "had_r_128_quant_int8: tensors must be contiguous");
    TORCH_CHECK(row_scales.numel() == input.size(0), "had_r_128_quant_int8: row_scales size mismatch");
    TORCH_CHECK_DIV(input, 1, 128);

    int rows = (int) input.size(0);
    int cols = (int) input.size(1);
    if (!rows || !cols) return;

    float r_scale = scale * 0.088388347648f;
    if (cols <= 24576)
    {
        size_t smem = (size_t) cols * sizeof(half);
        const half* sc = pre_scale.has_value() ? (const half*) OPTPTR(pre_scale) : nullptr;
#if !defined(USE_ROCM)
        const bool aligned = ((((uintptr_t) input.data_ptr() | (uintptr_t) sc) & 15u) == 0u) &&
                             (((uintptr_t) output.data_ptr() & 7u) == 0u);
        if (aligned && had_device_supports_mma(input.get_device()))
        {
            const float mma_scale = r_scale * 4.0f;
            if (pre_scale.has_value())
            {
                had_r_128_quant_int8_smem_mma_kernel<true><<<rows, 256, smem, stream>>>
                (
                    (const uint4*) input.data_ptr(),
                    (int8_t*) output.data_ptr(),
                    (float*) row_scales.data_ptr(),
                    (const uint4*) sc,
                    cols,
                    mma_scale
                );
            }
            else
            {
                had_r_128_quant_int8_smem_mma_kernel<false><<<rows, 256, smem, stream>>>
                (
                    (const uint4*) input.data_ptr(),
                    (int8_t*) output.data_ptr(),
                    (float*) row_scales.data_ptr(),
                    nullptr,
                    cols,
                    mma_scale
                );
            }
            cuda_check(cudaPeekAtLastError());
            return;
        }
#else
        const bool aligned = ((((uintptr_t) input.data_ptr() | (uintptr_t) sc) & 15u) == 0u) &&
                             (((uintptr_t) output.data_ptr() & 7u) == 0u);
        if (aligned && had_device_supports_rdna_wmma(input.get_device()))
        {
            const float mma_scale = r_scale * 4.0f;
            if (pre_scale.has_value())
            {
                had_r_128_quant_int8_smem_rdna_wmma_kernel<true><<<rows, 256, smem, stream>>>
                (
                    (const uint4*) input.data_ptr(),
                    (int8_t*) output.data_ptr(),
                    (float*) row_scales.data_ptr(),
                    (const uint4*) sc,
                    cols,
                    mma_scale
                );
            }
            else
            {
                had_r_128_quant_int8_smem_rdna_wmma_kernel<false><<<rows, 256, smem, stream>>>
                (
                    (const uint4*) input.data_ptr(),
                    (int8_t*) output.data_ptr(),
                    (float*) row_scales.data_ptr(),
                    nullptr,
                    cols,
                    mma_scale
                );
            }
            cuda_check(cudaPeekAtLastError());
            return;
        }
#endif
        if (pre_scale.has_value())
        {
            had_r_128_quant_int8_smem_kernel<true><<<rows, 256, smem, stream>>>
            (
                (const half*) input.data_ptr(),
                (int8_t*) output.data_ptr(),
                (float*) row_scales.data_ptr(),
                sc,
                cols,
                r_scale
            );
        }
        else
        {
            had_r_128_quant_int8_smem_kernel<false><<<rows, 256, smem, stream>>>
            (
                (const half*) input.data_ptr(),
                (int8_t*) output.data_ptr(),
                (float*) row_scales.data_ptr(),
                nullptr,
                cols,
                r_scale
            );
        }
    }
    else
    {
        at::Tensor tmp = at::empty_like(input);
        had_r_128(input, tmp, pre_scale, c10::nullopt, scale);
        quant_rows_int8_kernel<<<rows, 256, 0, stream>>>
        (
            (const half*) tmp.data_ptr(),
            (int8_t*) output.data_ptr(),
            (float*) row_scales.data_ptr(),
            cols
        );
    }
    cuda_check(cudaPeekAtLastError());
}

template <int act_type>
__device__ __forceinline__ float eval_gated_act(float g, float u, float act_limit)
{
    float a;
    if constexpr (act_type == 0)       // silu
    {
        a = g / (1.0f + __expf(-g));
    }
    else if constexpr (act_type == 1)  // gelu (tanh approx, matching activation_kernels.cuh)
    {
        constexpr float c = 0.797884560803f;
        float t = c * (g + 0.044715f * g * g * g);
        // tanh_opt
        float e = __expf(-2.0f * fabsf(t));
        float th = copysignf((1.0f - e) / (1.0f + e), t);
        a = 0.5f * g * (1.0f + th);
    }
    else                               // relu2
    {
        float r = fmaxf(0.0f, g);
        a = r * r;
    }
    if (act_limit != 0.0f)
    {
        u = fminf(fmaxf(u, -act_limit), act_limit);
        a = fminf(a, act_limit);
    }
    return a * u;
}

template <int act_type, bool input_fp32, bool pre_scale>
__global__ __launch_bounds__(256)
void act_mul_had_r_128_quant_int8_smem_kernel
(
    const void* __restrict__ g_ptr,
    const void* __restrict__ u_ptr,
    int8_t* __restrict__ output_ptr,
    float* __restrict__ row_scales,
    const half* __restrict__ scale_ptr,
    const int cols,
    const float act_limit,
    const float r_scale
)
{
    extern __shared__ half s_row[];
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    int row = blockIdx.x;
    int t = threadIdx.x;
    int lane = t & 31;
    int warp = t >> 5;
    int blocks = cols >> 7;

    int8_t* xq_row = output_ptr + (size_t) row * cols;

    float local_amax = 0.0f;
    for (int ch = warp; ch < blocks; ch += 8)
    {
        float v0, v1, v2, v3;
        if constexpr (input_fp32)
        {
            const float* gr = ((const float*) g_ptr) + (size_t) row * cols + ch * 128;
            const float* ur = ((const float*) u_ptr) + (size_t) row * cols + ch * 128;
            float4 gv = ((const float4*) gr)[lane];
            float4 uv = ((const float4*) ur)[lane];
            v0 = eval_gated_act<act_type>(gv.x, uv.x, act_limit);
            v1 = eval_gated_act<act_type>(gv.y, uv.y, act_limit);
            v2 = eval_gated_act<act_type>(gv.z, uv.z, act_limit);
            v3 = eval_gated_act<act_type>(gv.w, uv.w, act_limit);
        }
        else
        {
            const half* gr = ((const half*) g_ptr) + (size_t) row * cols + ch * 128;
            const half* ur = ((const half*) u_ptr) + (size_t) row * cols + ch * 128;
            half4 gv = ((const half4*) gr)[lane];
            half4 uv = ((const half4*) ur)[lane];
            v0 = eval_gated_act<act_type>(__half2float(__low2half(gv.x)),  __half2float(__low2half(uv.x)),  act_limit);
            v1 = eval_gated_act<act_type>(__half2float(__high2half(gv.x)), __half2float(__high2half(uv.x)), act_limit);
            v2 = eval_gated_act<act_type>(__half2float(__low2half(gv.y)),  __half2float(__low2half(uv.y)),  act_limit);
            v3 = eval_gated_act<act_type>(__half2float(__high2half(gv.y)), __half2float(__high2half(uv.y)), act_limit);
        }
        if constexpr (pre_scale)
        {
            half4 sc = ((const half4*) (scale_ptr + ch * 128))[lane];
            v0 *= __half2float(__low2half(sc.x));
            v1 *= __half2float(__high2half(sc.x));
            v2 *= __half2float(__low2half(sc.y));
            v3 *= __half2float(__high2half(sc.y));
        }

        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1;
        float h2 = s0 - s1, h3 = d0 - d1;
        shuffle_had_f4x32(h0, h1, h2, h3, lane);
        h0 *= r_scale; h1 *= r_scale; h2 *= r_scale; h3 *= r_scale;
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3))));
        half4 out_h;
        out_h.x = __floats2half2_rn(h0, h1);
        out_h.y = __floats2half2_rn(h2, h3);
        ((half4*) (s_row + ch * 128))[lane] = out_h;
    }

    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, d));
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (t == 0)
    {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        row_scales[row] = am * (1.0f / 127.0f);
        s_inv_scale = (am > 0.0f) ? (127.0f / am) : 0.0f;
    }
    __syncthreads();

    float inv_scale = s_inv_scale;
    int vecs = cols >> 2;
    for (int i = t; i < vecs; i += 256)
    {
        half4 v = ((const half4*) s_row)[i];
        int q0 = __float2int_rn(__half2float(__low2half(v.x))  * inv_scale);
        int q1 = __float2int_rn(__half2float(__high2half(v.x)) * inv_scale);
        int q2 = __float2int_rn(__half2float(__low2half(v.y))  * inv_scale);
        int q3 = __float2int_rn(__half2float(__high2half(v.y)) * inv_scale);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        uint32_t p01 = __byte_perm((uint32_t) q0, (uint32_t) q1, 0x0040u);
        uint32_t p23 = __byte_perm((uint32_t) q2, (uint32_t) q3, 0x0040u);
        ((uint32_t*) xq_row)[i] = __byte_perm(p01, p23, 0x5410u);
    }
}

// Fallback pass 1 when cols > max SMEM: fused act_mul + had_r_128 -> tmp half buffer
template <int act_type, bool input_fp32, bool pre_scale>
__global__ __launch_bounds__(32)
void act_mul_had_r_128_tmp_kernel
(
    const void* __restrict__ g_ptr,
    const void* __restrict__ u_ptr,
    half* __restrict__ out_ptr,
    const half* __restrict__ scale_ptr,
    const float act_limit,
    const float r_scale
)
{
    int lane = threadIdx.x & 31;
    size_t off = (size_t) gridDim.y * 128 * blockIdx.x + blockIdx.y * 128;
    float v0, v1, v2, v3;
    if constexpr (input_fp32)
    {
        float4 gv = ((const float4*) (((const float*) g_ptr) + off))[lane];
        float4 uv = ((const float4*) (((const float*) u_ptr) + off))[lane];
        v0 = eval_gated_act<act_type>(gv.x, uv.x, act_limit);
        v1 = eval_gated_act<act_type>(gv.y, uv.y, act_limit);
        v2 = eval_gated_act<act_type>(gv.z, uv.z, act_limit);
        v3 = eval_gated_act<act_type>(gv.w, uv.w, act_limit);
    }
    else
    {
        half4 gv = ((const half4*) (((const half*) g_ptr) + off))[lane];
        half4 uv = ((const half4*) (((const half*) u_ptr) + off))[lane];
        v0 = eval_gated_act<act_type>(__half2float(__low2half(gv.x)),  __half2float(__low2half(uv.x)),  act_limit);
        v1 = eval_gated_act<act_type>(__half2float(__high2half(gv.x)), __half2float(__high2half(uv.x)), act_limit);
        v2 = eval_gated_act<act_type>(__half2float(__low2half(gv.y)),  __half2float(__low2half(uv.y)),  act_limit);
        v3 = eval_gated_act<act_type>(__half2float(__high2half(gv.y)), __half2float(__high2half(uv.y)), act_limit);
    }
    if constexpr (pre_scale)
    {
        half4 sc = ((const half4*) (scale_ptr + blockIdx.y * 128))[lane];
        v0 *= __half2float(__low2half(sc.x));
        v1 *= __half2float(__high2half(sc.x));
        v2 *= __half2float(__low2half(sc.y));
        v3 *= __half2float(__high2half(sc.y));
    }
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, lane);
    half4 out_h;
    out_h.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    out_h.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
    ((half4*) (out_ptr + off))[lane] = out_h;
}

void act_mul_had_r_128_quant_int8
(
    const at::Tensor& g,
    const at::Tensor& u,
    const at::Tensor& output,
    const at::Tensor& row_scales,
    const c10::optional<at::Tensor>& pre_scale,
    const int act_type,
    const float act_limit,
    const float scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(g.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(g, 2);
    TORCH_CHECK_SHAPES_FULL(g, u);
    TORCH_CHECK_SHAPES_FULL(g, output);
    TORCH_CHECK(g.dtype() == u.dtype(), "act_mul_had_r_128_quant_int8: g and u must have same dtype");
    bool input_fp32 = g.dtype() == at::kFloat;
    TORCH_CHECK(input_fp32 || g.dtype() == at::kHalf, "act_mul_had_r_128_quant_int8: g/u must be half or float");
    TORCH_CHECK_DTYPE(output, kChar);
    TORCH_CHECK_DTYPE(row_scales, kFloat);
    TORCH_CHECK(g.is_contiguous() && u.is_contiguous() && output.is_contiguous() && row_scales.is_contiguous(),
                "act_mul_had_r_128_quant_int8: tensors must be contiguous");
    TORCH_CHECK(row_scales.numel() == g.size(0), "act_mul_had_r_128_quant_int8: row_scales size mismatch");
    TORCH_CHECK_DIV(g, 1, 128);
    TORCH_CHECK(act_type >= 0 && act_type <= 2, "act_mul_had_r_128_quant_int8: act_type must be 0 (silu), 1 (gelu), or 2 (relu2)");

    int rows = (int) g.size(0);
    int cols = (int) g.size(1);
    if (!rows || !cols) return;

    float r_scale = scale * 0.088388347648f;
    bool has_pre = pre_scale.has_value();
    const half* pre_ptr = has_pre ? (const half*) OPTPTR(pre_scale) : nullptr;
    size_t smem = (size_t) cols * sizeof(half);

    // Single-pass SMEM up to 48 KB (cols <= 24576), extended to 96 KB (cols <= 49152) where supported.
    // Reserve 64 B for static shared memory (s_amax[8] + s_inv_scale) so RDNA's 64 KB LDS cap is never exceeded.
    int max_smem = 49152;
    if (smem > 49152 && smem <= 98304)
    {
        int dev = g.get_device();
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (optin >= (int) smem + 64) max_smem = optin - 64;
    }

    auto dispatch_smem = [&](auto fn)
    {
        if (smem > 49152)
            cudaFuncSetAttribute((const void*) fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        fn<<<rows, 256, smem, stream>>>
        (
            g.data_ptr(), u.data_ptr(), (int8_t*) output.data_ptr(),
            (float*) row_scales.data_ptr(), pre_ptr, cols, act_limit, r_scale
        );
    };

    if ((int) smem <= max_smem)
    {
        #define DISPATCH_ACT(AT) \
            if (input_fp32) { \
                if (has_pre) dispatch_smem(act_mul_had_r_128_quant_int8_smem_kernel<AT, true, true>); \
                else         dispatch_smem(act_mul_had_r_128_quant_int8_smem_kernel<AT, true, false>); \
            } else { \
                if (has_pre) dispatch_smem(act_mul_had_r_128_quant_int8_smem_kernel<AT, false, true>); \
                else         dispatch_smem(act_mul_had_r_128_quant_int8_smem_kernel<AT, false, false>); \
            }
        if (act_type == 0)      { DISPATCH_ACT(0) }
        else if (act_type == 1) { DISPATCH_ACT(1) }
        else                    { DISPATCH_ACT(2) }
        #undef DISPATCH_ACT
    }
    else
    {
        at::Tensor tmp = at::empty({rows, cols}, g.options().dtype(at::kHalf));
        dim3 grid(rows, cols / 128);
        #define DISPATCH_TMP(AT) \
            if (input_fp32) { \
                if (has_pre) act_mul_had_r_128_tmp_kernel<AT, true, true><<<grid, 32, 0, stream>>>(g.data_ptr(), u.data_ptr(), (half*) tmp.data_ptr(), pre_ptr, act_limit, r_scale); \
                else         act_mul_had_r_128_tmp_kernel<AT, true, false><<<grid, 32, 0, stream>>>(g.data_ptr(), u.data_ptr(), (half*) tmp.data_ptr(), nullptr, act_limit, r_scale); \
            } else { \
                if (has_pre) act_mul_had_r_128_tmp_kernel<AT, false, true><<<grid, 32, 0, stream>>>(g.data_ptr(), u.data_ptr(), (half*) tmp.data_ptr(), pre_ptr, act_limit, r_scale); \
                else         act_mul_had_r_128_tmp_kernel<AT, false, false><<<grid, 32, 0, stream>>>(g.data_ptr(), u.data_ptr(), (half*) tmp.data_ptr(), nullptr, act_limit, r_scale); \
            }
        if (act_type == 0)      { DISPATCH_TMP(0) }
        else if (act_type == 1) { DISPATCH_TMP(1) }
        else                    { DISPATCH_TMP(2) }
        #undef DISPATCH_TMP
        quant_rows_int8_kernel<<<rows, 256, 0, stream>>>
        (
            (const half*) tmp.data_ptr(),
            (int8_t*) output.data_ptr(),
            (float*) row_scales.data_ptr(),
            cols
        );
    }
    cuda_check(cudaPeekAtLastError());
}

template <bool out_fp32, bool post_scale, int Warps>
__global__ __launch_bounds__(Warps * 32)
void had_r_128_dequant_int32_kernel
(
    const int32_t* __restrict__ input_ptr,
    void* __restrict__ output_ptr,
    const float* __restrict__ row_scales,
    const half* __restrict__ scale_ptr,
    const int64_t num_vecs,
    const int blocks,
    const int64_t in_stride,
    const int64_t out_stride,
    const float w_scale_r
)
{
    const int warp = (Warps == 1) ? 0 : (threadIdx.x >> 5);
    const int t = threadIdx.x & 31;
    const int64_t vec = (int64_t) blockIdx.x * Warps + warp;
    if (vec >= num_vecs) return;
    const int row = (int) (vec / blocks);
    const int col_blk = (int) (vec - (int64_t) row * blocks);

    int4 vi = ((const int4*) (input_ptr + (size_t) row * in_stride + col_blk * 128))[t];
    float v0 = (float) vi.x;
    float v1 = (float) vi.y;
    float v2 = (float) vi.z;
    float v3 = (float) vi.w;
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, t);

    float sc = row_scales[row] * w_scale_r;
    h0 *= sc; h1 *= sc; h2 *= sc; h3 *= sc;

    if constexpr (out_fp32)
    {
        if constexpr (post_scale)
        {
            half4 ps = ((const half4*) (scale_ptr + col_blk * 128))[t];
            h0 *= __half2float(__low2half(ps.x));
            h1 *= __half2float(__high2half(ps.x));
            h2 *= __half2float(__low2half(ps.y));
            h3 *= __half2float(__high2half(ps.y));
        }
        float* out_row = ((float*) output_ptr) + (size_t) row * out_stride + col_blk * 128;
        ((float4*) out_row)[t] = make_float4(h0, h1, h2, h3);
    }
    else
    {
        half4 out_h;
        out_h.x = __floats2half2_rn(h0, h1);
        out_h.y = __floats2half2_rn(h2, h3);
        if constexpr (post_scale)
        {
            half4 ps = ((const half4*) (scale_ptr + col_blk * 128))[t];
            out_h.x = __hmul2(out_h.x, ps.x);
            out_h.y = __hmul2(out_h.y, ps.y);
        }
        half* out_row = ((half*) output_ptr) + (size_t) row * out_stride + col_blk * 128;
        ((half4*) out_row)[t] = out_h;
    }
}

void had_r_128_dequant_int32
(
    const at::Tensor& input,
    const at::Tensor& output,
    const at::Tensor& row_scales,
    const c10::optional<at::Tensor>& post_scale,
    const float w_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DIM(input, 2);
    TORCH_CHECK_SHAPES_FULL(input, output);
    TORCH_CHECK_DTYPE(input, kInt);
    TORCH_CHECK_DTYPE(row_scales, kFloat);
    TORCH_CHECK(input.stride(1) == 1 && output.stride(1) == 1,
                "had_r_128_dequant_int32: last dim must be contiguous");
    TORCH_CHECK(row_scales.is_contiguous() && row_scales.numel() == input.size(0),
                "had_r_128_dequant_int32: row_scales size mismatch");
    TORCH_CHECK_DIV(input, 1, 128);

    int rows = (int) input.size(0);
    int cols = (int) input.size(1);
    if (!rows || !cols) return;

    int blocks = cols / 128;
    int64_t num_vecs = (int64_t) rows * blocks;
    float w_scale_r = w_scale * 0.088388347648f;
    bool has_post = post_scale.has_value();
    const half* ps_ptr = has_post ? (const half*) OPTPTR(post_scale) : nullptr;
    int64_t in_stride = input.stride(0);
    int64_t out_stride = output.stride(0);

    auto launch_dq = [&](auto out_f32_tag, auto post_tag)
    {
        constexpr bool OutF32 = decltype(out_f32_tag)::value;
        constexpr bool Post = decltype(post_tag)::value;
        if (num_vecs >= 64)
            had_r_128_dequant_int32_kernel<OutF32, Post, 8><<<(int) ((num_vecs + 7) >> 3), 256, 0, stream>>>
            ((const int32_t*) input.data_ptr(), output.data_ptr(), (const float*) row_scales.data_ptr(),
             ps_ptr, num_vecs, blocks, in_stride, out_stride, w_scale_r);
        else
            had_r_128_dequant_int32_kernel<OutF32, Post, 1><<<(int) num_vecs, 32, 0, stream>>>
            ((const int32_t*) input.data_ptr(), output.data_ptr(), (const float*) row_scales.data_ptr(),
             ps_ptr, num_vecs, blocks, in_stride, out_stride, w_scale_r);
    };

    if (output.dtype() == at::kHalf)
    {
        if (has_post) launch_dq(std::false_type{}, std::true_type{});
        else          launch_dq(std::false_type{}, std::false_type{});
    }
    else if (output.dtype() == at::kFloat)
    {
        if (has_post) launch_dq(std::true_type{}, std::true_type{});
        else          launch_dq(std::true_type{}, std::false_type{});
    }
    else TORCH_CHECK(false, "had_r_128_dequant_int32: unsupported output dtype");
    cuda_check(cudaPeekAtLastError());
}
