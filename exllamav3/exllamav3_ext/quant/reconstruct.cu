#include <cuda_fp16.h>
#include "reconstruct.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_dq.cuh"
#include "bits_k.cuh"
#include "hadamard_inner.cuh"

template <int K, int cb, bool HALF = false>
__device__ __forceinline__
void reconstruct_tile
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    int packed_blocks_n,
    int packed_n_offset
)
{
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);  // in uint16s

    int t = threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    int k = blockIdx.y;
    int n = blockIdx.x * 8;
    int tiles_n = gridDim.x;
    int out_blocks_n = tiles_n * 8;

    // Load packed 16*128 tile
    __shared__ uint32_t s_packed[8][packed_size / 2];
    g_packed += (k * packed_blocks_n + packed_n_offset + n) * packed_size;
    if (t < packed_size)
        ((int4*) s_packed)[t] = ((int4*) g_packed)[t];
    __syncthreads();

    // Dequant
    register FragB frag[2];
    dq_dispatch<K, cb, HALF>(s_packed[warp_id], lane_id << 3, frag[0], frag[1]);

    // Shuffle from tensor core layout to row major tile
//    __shared__ half tile[16 * 8 * 16];
    __shared__ half2 tile[16][8][8];

    half2 n0 = __shfl_down_sync(0xFFFFFFFF, frag[0][0], 4, 32);
    half2 n1 = __shfl_down_sync(0xFFFFFFFF, frag[0][1], 4, 32);
    half2 n2 = __shfl_down_sync(0xFFFFFFFF, frag[1][0], 4, 32);
    half2 n3 = __shfl_down_sync(0xFFFFFFFF, frag[1][1], 4, 32);

    if (!(lane_id & 4))
    {
        half2 m0 = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
        half2 m1 = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
        half2 m2 = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
        half2 m3 = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
        half2 m4 = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
        half2 m5 = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
        half2 m6 = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
        half2 m7 = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
        int r0 = (lane_id & 3) << 1;
        int r1 = r0 + 1;
        int r2 = r0 + 8;
        int r3 = r0 + 9;
        int c0 = lane_id >> 3;
        int c1 = c0 + 4;
        tile[r0][warp_id][c0] = m0;
        tile[r1][warp_id][c0] = m1;
        tile[r2][warp_id][c0] = m2;
        tile[r3][warp_id][c0] = m3;
        tile[r0][warp_id][c1] = m4;
        tile[r1][warp_id][c1] = m5;
        tile[r2][warp_id][c1] = m6;
        tile[r3][warp_id][c1] = m7;
    }
    __syncthreads();

    // Store unpacked tile
    int r = t >> 4;
    int c = t & 15;
    int4* tile_int4 = (reinterpret_cast<int4*> (tile));
    int4* out_int4 = ((int4*) g_unpacked) + (k * 16 + r) * 2 * out_blocks_n + n * 2 + c;
    *out_int4 = tile_int4[t];
}

template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(256)
void reconstruct_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    int packed_blocks_n,
    int packed_n_offset
)
{
    reconstruct_tile<K, cb, HALF>(g_unpacked, g_packed, packed_blocks_n, packed_n_offset);
}

// Batched variant: blockIdx.z selects the matrix from a pointer table, outputs are consecutive
// [k, n] slabs out_stride halfs apart. Whole matrices only.
template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(256)
void reconstruct_batch_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* const* __restrict__ packed_ptrs,
    int packed_blocks_n,
    size_t out_stride
)
{
    int b = blockIdx.z;
    reconstruct_tile<K, cb, HALF>(g_unpacked + (size_t) b * out_stride, packed_ptrs[b], packed_blocks_n, 0);
}

// Index cb * 8 + K - 1 for integer K; 24 + K - 1 for the half-integer rates 1.5 / 2.5 / 3.5 (mul1 only)
#define __(i, cb) reconstruct_batch_kernel<i, cb>
constexpr auto reconstruct_batch_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2),
    reconstruct_batch_kernel<1, 2, true>, reconstruct_batch_kernel<2, 2, true>, reconstruct_batch_kernel<3, 2, true>
};
#undef __

// Index cb * 8 + K - 1 for integer K; 24 + K - 1 for the half-integer rates 1.5 / 2.5 / 3.5 (mul1 only)
#define __(i, cb) reconstruct_kernel<i, cb>
constexpr auto reconstruct_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2),
    reconstruct_kernel<1, 2, true>, reconstruct_kernel<2, 2, true>, reconstruct_kernel<3, 2, true>
};
#undef __

/*
Reconstruct encoded+packed tensor
*/
void reconstruct_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    // The kernel-instance tables hold 24 entries: K in 1..8 x {plain, mcg, mul1}.
    // K is derived from the checkpoint (trellis.shape[-1] // 16), so an untrusted
    // model file can drive cbi outside the table and launch whatever pointer lies
    // there. Bound both the input and the computed index.
    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_SHAPES(unpacked, 0, packed, 0, 16);
    TORCH_CHECK_SIZE(packed, 2, 16 * K + (bk.half ? 8 : 0));
    TORCH_CHECK_DTYPE(unpacked, kHalf);

    int rows = packed.size(0);
    int packed_cols = packed.size(1);

    TORCH_CHECK(unpacked.size(1) % 128 == 0, "unpacked N dimension must be divisible by 128");
    TORCH_CHECK(n_offset % 128 == 0, "n_offset must be divisible by 128");
    TORCH_CHECK(n_offset >= 0, "n_offset must be non-negative");
    TORCH_CHECK(n_offset + unpacked.size(1) <= packed.size(1) * 16, "reconstruct slice exceeds packed tensor bounds");

    if (unpacked.numel() == 0)
        return;

    int cols = unpacked.size(1) / 16;
    int packed_n_offset = n_offset / 16;

    dim3 blockDim(256);
    dim3 gridDim(cols / 8, rows);

    int cbi = K - 1;
    if (bk.half) cbi += 24;
    else if (mcg) cbi += 8;
    else if (mul1) cbi += 16;
    TORCH_CHECK(cbi >= 0 && cbi < (int) reconstruct_kernel_instances.size(),
                "kernel index out of range: ", cbi);

    auto reconstruct_fn = reconstruct_kernel_instances[cbi];
    reconstruct_fn<<<gridDim, blockDim, 0, stream>>>
    (
        (half*) unpacked.data_ptr(),
        (const uint16_t*) packed.data_ptr(),
        packed_cols,
        packed_n_offset
    );
    cuda_check(cudaPeekAtLastError());
}


// Fused reconstruct + both-side Hadamard: emits W = diag(suh) . H128 . W_hat . H128 . diag(svh)
// (per 128x128 tile, 1/sqrt(128) per side), i.e. the ORIGINAL-basis weights, so the hgemm
// prefill path can run on the raw input with no standalone input/output had_r_128 launches.
//
// 128x128 tile lives in shared memory with an XOR swizzle on the half4 chunk index
// (chunk ^= (row >> 2) & 31) making all phases bank-conflict-free except the 16-lane dequant
// scatter; both transforms reuse the natural-order Sylvester butterfly (symmetric, so
// column-then-row order is H W H).
#define RH_THREADS 256

template <int K, int cb, bool HALF = false, bool TRANS = false>
__device__ __forceinline__
void reconstruct_had_tile
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset
)
{
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);
    constexpr float r_scale = 0.08838834764831845f;

    int t = threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    int kb = blockIdx.y;
    int nb = blockIdx.x;
    int n = nb * 8;
    int row_len = gridDim.x * 128;

#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Tensor Core 2D Sylvester H128 = (H8 x H16) W (H8 x H16) / 128:
    //   1. Dequant produces each 16x16 sub-tile directly in m16n8k16 B-fragment layout.
    //   2. Stage 1 (left H16/4) and Stage 2 (right H16/4) run in registers via 4 MMAs with zero shuffles.
    //   3. Stage 3 (left H8/4) runs in registers across the 8 vertical sub-tiles held by each warp.
    //   4. Single bank-conflict-free SMEM exchange (reusing s_packed's 32 KB buffer) feeds Stage 4
    //      (right H8/2 via 3 HFMA2 warp shuffles) + suh/svh scaling + coalesced 16-byte global stores.
    static_assert(RH_THREADS == 256, "MMA reconstruct_had_tile requires 8 warps");
    union SharedBuf
    {
        uint32_t packed[8][8][packed_size / 2];
        uint4 tile_u4[128 * 16];
    };
    __shared__ SharedBuf smem;

    constexpr unsigned j_int4 = packed_size / 8;
    for (unsigned u = (unsigned) t; u < 64u * j_int4; u += RH_THREADS)
    {
        unsigned j = u / (8u * j_int4);
        unsigned r = u % (8u * j_int4);
        const uint16_t* gp = g_packed +
            ((size_t) ((kb * 8 + (int) j) * packed_blocks_n + packed_n_offset + n)) * packed_size;
        ((int4*) smem.packed[j])[r] = ((const int4*) gp)[r];
    }
    __syncthreads();

    const DqLaneMeta<K, HALF> dq_meta(lane_id);
    const uint2 h16_ps = had_sylvester_mma_ps_128<true>(lane_id);
    const int wn = warp_id;

    half2 reg[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        register FragB frag[2];
        dq_dispatch_pre<K, cb, HALF>(smem.packed[j][wn], dq_meta, frag[0], frag[1]);

        const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag[0][0]);
        const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag[0][1]);
        const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag[1][0]);
        const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag[1][1]);

        // Stage 1: U = (H_16 / 4) * W_{j, wn}
        const float4 u0 = had_mma_m16n8k16_zero(h16_ps, b00, b01);
        const float4 u1 = had_mma_m16n8k16_zero(h16_ps, b10, b11);

        // D-fragment layout matches A-fragment layout directly (zero shuffles)
        const uint32_t a0 = had_pack_h2(u0.x, u0.y);
        const uint32_t a1 = had_pack_h2(u0.z, u0.w);
        const uint32_t a2 = had_pack_h2(u1.x, u1.y);
        const uint32_t a3 = had_pack_h2(u1.z, u1.w);

        // Stage 2: M = U * (H_16 / 4); H_16 is symmetric so B_left = {p, p}, B_right = {p, s}
        const float4 v0 = had_mma_m16n8k16_ab_zero(a0, a1, a2, a3, h16_ps.x, h16_ps.x);
        const float4 v1 = had_mma_m16n8k16_ab_zero(a0, a1, a2, a3, h16_ps.x, h16_ps.y);

        reg[j][0] = __floats2half2_rn(v0.x, v0.y);
        reg[j][1] = __floats2half2_rn(v0.z, v0.w);
        reg[j][2] = __floats2half2_rn(v1.x, v1.y);
        reg[j][3] = __floats2half2_rn(v1.z, v1.w);
    }
    __syncthreads();

    // Stage 3: in-register Sylvester H_8 / 4 across j = 0..7, store swizzled to smem.tile_u4
    const int group = lane_id >> 2;
    const int tid = lane_id & 3;
    const half2 quarter2 = __float2half2_rn(0.25f);
    half2* stile_h2 = reinterpret_cast<half2*>(smem.tile_u4);

    #pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        half2 t0 = __hadd2(reg[0][k], reg[1][k]), t1 = __hsub2(reg[0][k], reg[1][k]);
        half2 t2 = __hadd2(reg[2][k], reg[3][k]), t3 = __hsub2(reg[2][k], reg[3][k]);
        half2 t4 = __hadd2(reg[4][k], reg[5][k]), t5 = __hsub2(reg[4][k], reg[5][k]);
        half2 t6 = __hadd2(reg[6][k], reg[7][k]), t7 = __hsub2(reg[6][k], reg[7][k]);

        half2 u0 = __hadd2(t0, t2), u2 = __hsub2(t0, t2);
        half2 u1 = __hadd2(t1, t3), u3 = __hsub2(t1, t3);
        half2 u4 = __hadd2(t4, t6), u6 = __hsub2(t4, t6);
        half2 u5 = __hadd2(t5, t7), u7 = __hsub2(t5, t7);

        const int q_swz = (wn * 2 + (k >> 1)) ^ group;
        const int col_h2 = q_swz * 4 + tid;
        const int r_base = ((k & 1) << 3) + group;

        stile_h2[(0 * 16 + r_base) * 64 + col_h2] = __hmul2(__hadd2(u0, u4), quarter2);
        stile_h2[(4 * 16 + r_base) * 64 + col_h2] = __hmul2(__hsub2(u0, u4), quarter2);
        stile_h2[(1 * 16 + r_base) * 64 + col_h2] = __hmul2(__hadd2(u1, u5), quarter2);
        stile_h2[(5 * 16 + r_base) * 64 + col_h2] = __hmul2(__hsub2(u1, u5), quarter2);
        stile_h2[(2 * 16 + r_base) * 64 + col_h2] = __hmul2(__hadd2(u2, u6), quarter2);
        stile_h2[(6 * 16 + r_base) * 64 + col_h2] = __hmul2(__hsub2(u2, u6), quarter2);
        stile_h2[(3 * 16 + r_base) * 64 + col_h2] = __hmul2(__hadd2(u3, u7), quarter2);
        stile_h2[(7 * 16 + r_base) * 64 + col_h2] = __hmul2(__hsub2(u3, u7), quarter2);
    }
    __syncthreads();

    // Stage 4: Sylvester H_8 / 2 across wn = q >> 1 (3 HFMA2 warp shuffles) + suh/svh + 16B coalesced store
    const int row_half = lane_id >> 4;
    const int q = lane_id & 15;
    const half2 sgn2 = (lane_id & 2) ? __float2half2_rn(-1.0f) : __float2half2_rn(1.0f);
    const half2 sgn4 = (lane_id & 4) ? __float2half2_rn(-1.0f) : __float2half2_rn(1.0f);
    const half2 sgn8 = (lane_id & 8) ? __float2half2_rn(-1.0f) : __float2half2_rn(1.0f);
    const half2 half2_val = __float2half2_rn(0.5f);
    const uint4 sv_u4 = ((const uint4*) (svh + nb * 128))[q];
    const half2 sv0 = *reinterpret_cast<const half2*>(&sv_u4.x);
    const half2 sv1 = *reinterpret_cast<const half2*>(&sv_u4.y);
    const half2 sv2 = *reinterpret_cast<const half2*>(&sv_u4.z);
    const half2 sv3 = *reinterpret_cast<const half2*>(&sv_u4.w);

    #pragma unroll
    for (int rr = 0; rr < 8; ++rr)
    {
        const int R = warp_id * 16 + rr * 2 + row_half;
        const uint4 raw = smem.tile_u4[R * 16 + (q ^ (R & 7))];
        half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
        half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
        half2 h2 = *reinterpret_cast<const half2*>(&raw.z);
        half2 h3 = *reinterpret_cast<const half2*>(&raw.w);

        h0 = __hfma2(h0, sgn2, __shfl_xor_sync(0xffffffffu, h0, 2));
        h1 = __hfma2(h1, sgn2, __shfl_xor_sync(0xffffffffu, h1, 2));
        h2 = __hfma2(h2, sgn2, __shfl_xor_sync(0xffffffffu, h2, 2));
        h3 = __hfma2(h3, sgn2, __shfl_xor_sync(0xffffffffu, h3, 2));

        h0 = __hfma2(h0, sgn4, __shfl_xor_sync(0xffffffffu, h0, 4));
        h1 = __hfma2(h1, sgn4, __shfl_xor_sync(0xffffffffu, h1, 4));
        h2 = __hfma2(h2, sgn4, __shfl_xor_sync(0xffffffffu, h2, 4));
        h3 = __hfma2(h3, sgn4, __shfl_xor_sync(0xffffffffu, h3, 4));

        h0 = __hfma2(h0, sgn8, __shfl_xor_sync(0xffffffffu, h0, 8));
        h1 = __hfma2(h1, sgn8, __shfl_xor_sync(0xffffffffu, h1, 8));
        h2 = __hfma2(h2, sgn8, __shfl_xor_sync(0xffffffffu, h2, 8));
        h3 = __hfma2(h3, sgn8, __shfl_xor_sync(0xffffffffu, h3, 8));

        const half2 su2 = __hmul2(__half2half2(suh[kb * 128 + R]), half2_val);
        const half2 o0 = __hmul2(__hmul2(h0, su2), sv0);
        const half2 o1 = __hmul2(__hmul2(h1, su2), sv1);
        const half2 o2 = __hmul2(__hmul2(h2, su2), sv2);
        const half2 o3 = __hmul2(__hmul2(h3, su2), sv3);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&o0);
        out.y = *reinterpret_cast<const uint32_t*>(&o1);
        out.z = *reinterpret_cast<const uint32_t*>(&o2);
        out.w = *reinterpret_cast<const uint32_t*>(&o3);
        if constexpr (TRANS)
        {
            __syncwarp();
            smem.tile_u4[R * 16 + (q ^ (R >> 3))] = out;
        }
        else
        {
            ((uint4*) (g_unpacked + (size_t) (kb * 128 + R) * row_len + nb * 128))[q] = out;
        }
    }
    if constexpr (TRANS)
    {
        __syncthreads();
        const size_t k_len = (size_t) gridDim.y * 128;
        const int q_col = warp_id * 2 + row_half;
        const int rb = q;
        const int col_swz = q_col ^ rb;
        const uint4 v0 = smem.tile_u4[(rb * 8 + 0) * 16 + col_swz];
        const uint4 v1 = smem.tile_u4[(rb * 8 + 1) * 16 + col_swz];
        const uint4 v2 = smem.tile_u4[(rb * 8 + 2) * 16 + col_swz];
        const uint4 v3 = smem.tile_u4[(rb * 8 + 3) * 16 + col_swz];
        const uint4 v4 = smem.tile_u4[(rb * 8 + 4) * 16 + col_swz];
        const uint4 v5 = smem.tile_u4[(rb * 8 + 5) * 16 + col_swz];
        const uint4 v6 = smem.tile_u4[(rb * 8 + 6) * 16 + col_swz];
        const uint4 v7 = smem.tile_u4[(rb * 8 + 7) * 16 + col_swz];
        const size_t row_base = (size_t) (nb * 128 + q_col * 8) * k_len + (size_t) kb * 128;
        auto store_pair = [&] (int pair_idx, uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
                               uint32_t u4, uint32_t u5, uint32_t u6, uint32_t u7)
        {
            uint4 ev = make_uint4(
                __byte_perm(u0, u1, 0x5410u), __byte_perm(u2, u3, 0x5410u),
                __byte_perm(u4, u5, 0x5410u), __byte_perm(u6, u7, 0x5410u));
            uint4 od = make_uint4(
                __byte_perm(u0, u1, 0x7632u), __byte_perm(u2, u3, 0x7632u),
                __byte_perm(u4, u5, 0x7632u), __byte_perm(u6, u7, 0x7632u));
            ((uint4*) (g_unpacked + row_base + (size_t) (pair_idx * 2 + 0) * k_len))[rb] = ev;
            ((uint4*) (g_unpacked + row_base + (size_t) (pair_idx * 2 + 1) * k_len))[rb] = od;
        };
        store_pair(0, v0.x, v1.x, v2.x, v3.x, v4.x, v5.x, v6.x, v7.x);
        store_pair(1, v0.y, v1.y, v2.y, v3.y, v4.y, v5.y, v6.y, v7.y);
        store_pair(2, v0.z, v1.z, v2.z, v3.z, v4.z, v5.z, v6.z, v7.z);
        store_pair(3, v0.w, v1.w, v2.w, v3.w, v4.w, v5.w, v6.w, v7.w);
    }
#elif defined(USE_ROCM) && (defined(__GFX11__) || defined(__GFX12__))
    // RDNA3 (gfx11) / RDNA4 (gfx12) wave32 16x16x16 WMMA 2D Sylvester H128:
    //   1. Dequant FragB writes W^T directly into a wave-private 512 B LDS staging buffer (zero shuffles).
    //   2. Stage 1 (left H16/4) + Stage 2 (right H16/4) run via 2 WMMAs per 16x16 sub-tile.
    //   3. Stage 3 (left H8/4) runs in registers across j = 0..7, then writes swizzled uint4s into 32 KB LDS.
    //   4. Stage 4 (right H8/2) runs 3 HFMA2 DPP/shfl_xor stages (d = 2, 4, 8) + suh/svh + 16 B global store.
    static_assert(RH_THREADS == 256, "WMMA reconstruct_had_tile requires 8 waves");
    typedef _Float16 rh_half8_t  __attribute__((ext_vector_type(8)));
    typedef _Float16 rh_half16_t __attribute__((ext_vector_type(16)));
    typedef float    rh_float8_t __attribute__((ext_vector_type(8)));
#if defined(__GFX12__)
    using rh_frag_t = rh_half8_t;
#else
    using rh_frag_t = rh_half16_t;
#endif
    auto rh_pack_h2 = [](float a, float b) -> uint32_t
    {
        __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    };

    union SharedBuf
    {
        struct
        {
            uint32_t packed[8][8][packed_size / 2];
            half2 stage[8][16][8];
        } p1;
        uint4 tile_u4[128 * 16];
    };
    __shared__ SharedBuf smem;

    constexpr unsigned j_int4 = packed_size / 8;
    for (unsigned u = (unsigned) t; u < 64u * j_int4; u += RH_THREADS)
    {
        unsigned j = u / (8u * j_int4);
        unsigned r = u % (8u * j_int4);
        const uint16_t* gp = g_packed +
            ((size_t) ((kb * 8 + (int) j) * packed_blocks_n + packed_n_offset + n)) * packed_size;
        ((int4*) smem.p1.packed[j])[r] = ((const int4*) gp)[r];
    }
    __syncthreads();

    // Symmetric H_16 / 4 constant fragment (reused as A for Stage 1 and B for Stage 2)
    rh_frag_t h16;
    {
        const unsigned idx = unsigned(lane_id) & 15u;
#if defined(__GFX12__)
        const unsigned k0 = (unsigned(lane_id) & 16u) >> 1;
        #pragma unroll
        for (unsigned k = 0; k < 8u; ++k)
            h16[k] = (__popc(idx & (k0 + k)) & 1u) ? (_Float16)(-0.25f) : (_Float16)(0.25f);
#else
        #pragma unroll
        for (unsigned k = 0; k < 16u; ++k)
            h16[k] = (__popc(idx & k) & 1u) ? (_Float16)(-0.25f) : (_Float16)(0.25f);
#endif
    }

    const DqLaneMeta<K, HALF> dq_meta(lane_id);
    const int wn = warp_id;
    const int dc = lane_id >> 2;
    const int dg = lane_id & 3;
    const int lane16 = lane_id & 15;
    const int half_wave = lane_id >> 4;
    const bool hi_wave = (lane_id >= 16);

    half2 reg[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        register FragB frag[2];
        dq_dispatch_pre<K, cb, HALF>(smem.p1.packed[j][wn], dq_meta, frag[0], frag[1]);

        // FragB is already column-major (consecutive rows per column): write W^T to wave-private LDS
        smem.p1.stage[wn][dc    ][dg    ] = frag[0][0];
        smem.p1.stage[wn][dc    ][dg + 4] = frag[0][1];
        smem.p1.stage[wn][dc + 8][dg    ] = frag[1][0];
        smem.p1.stage[wn][dc + 8][dg + 4] = frag[1][1];
        __syncwarp();

        // Load B = W (column lane16 of W)
        rh_frag_t wb;
        const uint4* sp = reinterpret_cast<const uint4*>(smem.p1.stage[wn][lane16]);
#if defined(__GFX12__)
        *reinterpret_cast<uint4*>(&wb) = sp[half_wave];
        rh_float8_t u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wb, h16, u);
        rh_half8_t au;
        #pragma unroll
        for (int i = 0; i < 8; ++i) au[i] = (_Float16) u[i];
        rh_float8_t v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(h16, au, v);
#else
        uint4* wbp = reinterpret_cast<uint4*>(&wb);
        wbp[0] = sp[0];
        wbp[1] = sp[1];
        rh_float8_t u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(wb, h16, u);

        // Repack Stage-1 C (even cols in L<16, odd in L>=16) -> full 16-half A for Stage 2
        const uint32_t up0 = rh_pack_h2(u[0], u[1]);
        const uint32_t up1 = rh_pack_h2(u[2], u[3]);
        const uint32_t up2 = rh_pack_h2(u[4], u[5]);
        const uint32_t up3 = rh_pack_h2(u[6], u[7]);
        const uint32_t uq0 = __shfl_xor_sync(0xffffffffu, up0, 16);
        const uint32_t uq1 = __shfl_xor_sync(0xffffffffu, up1, 16);
        const uint32_t uq2 = __shfl_xor_sync(0xffffffffu, up2, 16);
        const uint32_t uq3 = __shfl_xor_sync(0xffffffffu, up3, 16);
        const uint32_t ev0 = hi_wave ? uq0 : up0, od0 = hi_wave ? up0 : uq0;
        const uint32_t ev1 = hi_wave ? uq1 : up1, od1 = hi_wave ? up1 : uq1;
        const uint32_t ev2 = hi_wave ? uq2 : up2, od2 = hi_wave ? up2 : uq2;
        const uint32_t ev3 = hi_wave ? uq3 : up3, od3 = hi_wave ? up3 : uq3;
        rh_half16_t au;
        uint32_t* aup = reinterpret_cast<uint32_t*>(&au);
        aup[0] = __byte_perm(ev0, od0, 0x5410u);
        aup[1] = __byte_perm(ev0, od0, 0x7632u);
        aup[2] = __byte_perm(ev1, od1, 0x5410u);
        aup[3] = __byte_perm(ev1, od1, 0x7632u);
        aup[4] = __byte_perm(ev2, od2, 0x5410u);
        aup[5] = __byte_perm(ev2, od2, 0x7632u);
        aup[6] = __byte_perm(ev3, od3, 0x5410u);
        aup[7] = __byte_perm(ev3, od3, 0x7632u);

        rh_float8_t v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h16, au, v);
#endif
        reg[j][0] = __floats2half2_rn(v[0], v[1]);
        reg[j][1] = __floats2half2_rn(v[2], v[3]);
        reg[j][2] = __floats2half2_rn(v[4], v[5]);
        reg[j][3] = __floats2half2_rn(v[6], v[7]);
    }
    __syncthreads();

    // Stage 3: in-register Sylvester H_8 / 4 across j = 0..7
    const half2 quarter2 = __float2half2_rn(0.25f);
    #pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        half2 t0 = __hadd2(reg[0][k], reg[1][k]), t1 = __hsub2(reg[0][k], reg[1][k]);
        half2 t2 = __hadd2(reg[2][k], reg[3][k]), t3 = __hsub2(reg[2][k], reg[3][k]);
        half2 t4 = __hadd2(reg[4][k], reg[5][k]), t5 = __hsub2(reg[4][k], reg[5][k]);
        half2 t6 = __hadd2(reg[6][k], reg[7][k]), t7 = __hsub2(reg[6][k], reg[7][k]);

        half2 u0 = __hadd2(t0, t2), u2 = __hsub2(t0, t2);
        half2 u1 = __hadd2(t1, t3), u3 = __hsub2(t1, t3);
        half2 u4 = __hadd2(t4, t6), u6 = __hsub2(t4, t6);
        half2 u5 = __hadd2(t5, t7), u7 = __hsub2(t5, t7);

        reg[0][k] = __hmul2(__hadd2(u0, u4), quarter2);
        reg[4][k] = __hmul2(__hsub2(u0, u4), quarter2);
        reg[1][k] = __hmul2(__hadd2(u1, u5), quarter2);
        reg[5][k] = __hmul2(__hsub2(u1, u5), quarter2);
        reg[2][k] = __hmul2(__hadd2(u2, u6), quarter2);
        reg[6][k] = __hmul2(__hsub2(u2, u6), quarter2);
        reg[3][k] = __hmul2(__hadd2(u3, u7), quarter2);
        reg[7][k] = __hmul2(__hsub2(u3, u7), quarter2);
    }

    // Store Stage-3 outputs as swizzled uint4 rows into smem.tile_u4
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&reg[j][0]);
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&reg[j][1]);
        const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&reg[j][2]);
        const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&reg[j][3]);
#if defined(__GFX12__)
        const uint4 out_u4 = make_uint4(p0, p1, p2, p3);
#else
        const uint32_t keep0 = hi_wave ? p2 : p0;
        const uint32_t keep1 = hi_wave ? p3 : p1;
        const uint32_t send0 = hi_wave ? p0 : p2;
        const uint32_t send1 = hi_wave ? p1 : p3;
        const uint32_t peer0 = __shfl_xor_sync(0xffffffffu, send0, 16);
        const uint32_t peer1 = __shfl_xor_sync(0xffffffffu, send1, 16);
        const uint32_t ev0 = hi_wave ? peer0 : keep0;
        const uint32_t ev1 = hi_wave ? peer1 : keep1;
        const uint32_t od0 = hi_wave ? keep0 : peer0;
        const uint32_t od1 = hi_wave ? keep1 : peer1;
        const uint4 out_u4 = make_uint4(
            __byte_perm(ev0, od0, 0x5410u),
            __byte_perm(ev0, od0, 0x7632u),
            __byte_perm(ev1, od1, 0x5410u),
            __byte_perm(ev1, od1, 0x7632u));
#endif
        const int R = j * 16 + lane16;
        smem.tile_u4[R * 16 + ((wn * 2 + half_wave) ^ (R & 7))] = out_u4;
    }
    __syncthreads();

    // Stage 4: Sylvester H_8 / 2 across wn = q >> 1 (3 HFMA2 DPP/shfl_xor stages) + suh/svh + 16B store
    const int row_half = half_wave;
    const int q = lane16;
    const half2 sgn2 = (lane_id & 2) ? __float2half2_rn(-1.0f) : __float2half2_rn(1.0f);
    const half2 sgn4 = (lane_id & 4) ? __float2half2_rn(-1.0f) : __float2half2_rn(1.0f);
    const half2 sgn8 = (lane_id & 8) ? __float2half2_rn(-1.0f) : __float2half2_rn(1.0f);
    const half2 half2_val = __float2half2_rn(0.5f);
    const uint4 sv_u4 = ((const uint4*) (svh + nb * 128))[q];
    const half2 sv0 = *reinterpret_cast<const half2*>(&sv_u4.x);
    const half2 sv1 = *reinterpret_cast<const half2*>(&sv_u4.y);
    const half2 sv2 = *reinterpret_cast<const half2*>(&sv_u4.z);
    const half2 sv3 = *reinterpret_cast<const half2*>(&sv_u4.w);

    #pragma unroll
    for (int rr = 0; rr < 8; ++rr)
    {
        const int R = warp_id * 16 + rr * 2 + row_half;
        const uint4 raw = smem.tile_u4[R * 16 + (q ^ (R & 7))];
        half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
        half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
        half2 h2 = *reinterpret_cast<const half2*>(&raw.z);
        half2 h3 = *reinterpret_cast<const half2*>(&raw.w);

        h0 = __hfma2(h0, sgn2, __shfl_xor_sync(0xffffffffu, h0, 2));
        h1 = __hfma2(h1, sgn2, __shfl_xor_sync(0xffffffffu, h1, 2));
        h2 = __hfma2(h2, sgn2, __shfl_xor_sync(0xffffffffu, h2, 2));
        h3 = __hfma2(h3, sgn2, __shfl_xor_sync(0xffffffffu, h3, 2));

        h0 = __hfma2(h0, sgn4, __shfl_xor_sync(0xffffffffu, h0, 4));
        h1 = __hfma2(h1, sgn4, __shfl_xor_sync(0xffffffffu, h1, 4));
        h2 = __hfma2(h2, sgn4, __shfl_xor_sync(0xffffffffu, h2, 4));
        h3 = __hfma2(h3, sgn4, __shfl_xor_sync(0xffffffffu, h3, 4));

        h0 = __hfma2(h0, sgn8, __shfl_xor_sync(0xffffffffu, h0, 8));
        h1 = __hfma2(h1, sgn8, __shfl_xor_sync(0xffffffffu, h1, 8));
        h2 = __hfma2(h2, sgn8, __shfl_xor_sync(0xffffffffu, h2, 8));
        h3 = __hfma2(h3, sgn8, __shfl_xor_sync(0xffffffffu, h3, 8));

        const half2 su2 = __hmul2(__half2half2(suh[kb * 128 + R]), half2_val);
        const half2 o0 = __hmul2(__hmul2(h0, su2), sv0);
        const half2 o1 = __hmul2(__hmul2(h1, su2), sv1);
        const half2 o2 = __hmul2(__hmul2(h2, su2), sv2);
        const half2 o3 = __hmul2(__hmul2(h3, su2), sv3);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&o0);
        out.y = *reinterpret_cast<const uint32_t*>(&o1);
        out.z = *reinterpret_cast<const uint32_t*>(&o2);
        out.w = *reinterpret_cast<const uint32_t*>(&o3);
        if constexpr (TRANS)
        {
            __syncwarp();
            smem.tile_u4[R * 16 + (q ^ (R >> 3))] = out;
        }
        else
        {
            ((uint4*) (g_unpacked + (size_t) (kb * 128 + R) * row_len + nb * 128))[q] = out;
        }
    }
    if constexpr (TRANS)
    {
        __syncthreads();
        const size_t k_len = (size_t) gridDim.y * 128;
        const int q_col = warp_id * 2 + row_half;
        const int rb = q;
        const int col_swz = q_col ^ rb;
        const uint4 v0 = smem.tile_u4[(rb * 8 + 0) * 16 + col_swz];
        const uint4 v1 = smem.tile_u4[(rb * 8 + 1) * 16 + col_swz];
        const uint4 v2 = smem.tile_u4[(rb * 8 + 2) * 16 + col_swz];
        const uint4 v3 = smem.tile_u4[(rb * 8 + 3) * 16 + col_swz];
        const uint4 v4 = smem.tile_u4[(rb * 8 + 4) * 16 + col_swz];
        const uint4 v5 = smem.tile_u4[(rb * 8 + 5) * 16 + col_swz];
        const uint4 v6 = smem.tile_u4[(rb * 8 + 6) * 16 + col_swz];
        const uint4 v7 = smem.tile_u4[(rb * 8 + 7) * 16 + col_swz];
        const size_t row_base = (size_t) (nb * 128 + q_col * 8) * k_len + (size_t) kb * 128;
        auto store_pair = [&] (int pair_idx, uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
                               uint32_t u4, uint32_t u5, uint32_t u6, uint32_t u7)
        {
            uint4 ev = make_uint4(
                __byte_perm(u0, u1, 0x5410u), __byte_perm(u2, u3, 0x5410u),
                __byte_perm(u4, u5, 0x5410u), __byte_perm(u6, u7, 0x5410u));
            uint4 od = make_uint4(
                __byte_perm(u0, u1, 0x7632u), __byte_perm(u2, u3, 0x7632u),
                __byte_perm(u4, u5, 0x7632u), __byte_perm(u6, u7, 0x7632u));
            ((uint4*) (g_unpacked + row_base + (size_t) (pair_idx * 2 + 0) * k_len))[rb] = ev;
            ((uint4*) (g_unpacked + row_base + (size_t) (pair_idx * 2 + 1) * k_len))[rb] = od;
        };
        store_pair(0, v0.x, v1.x, v2.x, v3.x, v4.x, v5.x, v6.x, v7.x);
        store_pair(1, v0.y, v1.y, v2.y, v3.y, v4.y, v5.y, v6.y, v7.y);
        store_pair(2, v0.z, v1.z, v2.z, v3.z, v4.z, v5.z, v6.z, v7.z);
        store_pair(3, v0.w, v1.w, v2.w, v3.w, v4.w, v5.w, v6.w, v7.w);
    }
#else
    __shared__ uint32_t s_packed[8][8][packed_size / 2];
    __shared__ half2 stile[128 * 64];

    auto tix = [&] (int R, int q, int p)
    {
        return R * 64 + (q ^ ((R >> 2) & 31)) * 2 + p;
    };

    constexpr unsigned j_int4 = packed_size / 8;
    for (unsigned u = (unsigned) t; u < 64u * j_int4; u += RH_THREADS)
    {
        unsigned j = u / (8u * j_int4);
        unsigned r = u % (8u * j_int4);
        const uint16_t* gp = g_packed +
            ((size_t) ((kb * 8 + (int) j) * packed_blocks_n + packed_n_offset + n)) * packed_size;
        ((int4*) s_packed[j])[r] = ((const int4*) gp)[r];
    }
    __syncthreads();

    const DqLaneMeta<K, HALF> dq_meta(lane_id);
    const int r0_base = (lane_id & 3) << 1;
    const int c0 = lane_id >> 3;
    const int wn = warp_id & 7;
    const int q0 = (wn * 8 + c0) >> 1, p0 = c0 & 1;
    const int q1 = (wn * 8 + c0 + 4) >> 1, p1 = c0 & 1;

    for (int jj = 0; jj < 8 * 8 / (RH_THREADS / 32); ++jj)
    {
        int j = (warp_id >> 3) * (8 / (RH_THREADS / 256)) + jj;
        register FragB frag[2];
        dq_dispatch_pre<K, cb, HALF>(s_packed[j][wn], dq_meta, frag[0], frag[1]);

        half2 n0 = __shfl_down_sync(0xFFFFFFFF, frag[0][0], 4, 32);
        half2 n1 = __shfl_down_sync(0xFFFFFFFF, frag[0][1], 4, 32);
        half2 n2 = __shfl_down_sync(0xFFFFFFFF, frag[1][0], 4, 32);
        half2 n3 = __shfl_down_sync(0xFFFFFFFF, frag[1][1], 4, 32);

        if (!(lane_id & 4))
        {
            half2 m0 = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
            half2 m1 = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
            half2 m2 = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
            half2 m3 = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
            half2 m4 = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
            half2 m5 = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
            half2 m6 = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
            half2 m7 = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
            int r0 = (j << 4) + r0_base;
            int r1 = r0 + 1;
            int r2 = r0 + 8;
            int r3 = r0 + 9;
            stile[tix(r0, q0, p0)] = m0;
            stile[tix(r1, q0, p0)] = m1;
            stile[tix(r2, q0, p0)] = m2;
            stile[tix(r3, q0, p0)] = m3;
            stile[tix(r0, q1, p1)] = m4;
            stile[tix(r1, q1, p1)] = m5;
            stile[tix(r2, q1, p1)] = m6;
            stile[tix(r3, q1, p1)] = m7;
        }
    }
    __syncthreads();

    const half2 rs2 = __float2half2_rn(r_scale);
    constexpr int CHUNKS_PW = 32 / (RH_THREADS / 32);
    #pragma unroll
    for (int qq = 0; qq < CHUNKS_PW; ++qq)
    {
        int q = warp_id * CHUNKS_PW + qq;
        int qs = q ^ lane_id;
        // a[i]/b[i]: 4 columns x row (4 * lane + i), all four rows share swizzle == lane
        half2 a[4], b[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            half4 v = *((const half4*) (stile + (lane_id * 4 + i) * 64 + qs * 2));
            a[i] = v.x;
            b[i] = v.y;
        }
        // butterfly over the 4 rows, two columns at a time, fp16 with pre-applied scale
        #pragma unroll
        for (int x = 0; x < 2; ++x)
        {
            half2* v = x == 0 ? a : b;
            half2 s0 = __hadd2(v[0], v[1]), d0 = __hsub2(v[0], v[1]);
            half2 s1 = __hadd2(v[2], v[3]), d1 = __hsub2(v[2], v[3]);
            v[0] = __hmul2(__hadd2(s0, s1), rs2);
            v[1] = __hmul2(__hadd2(d0, d1), rs2);
            v[2] = __hmul2(__hsub2(s0, s1), rs2);
            v[3] = __hmul2(__hsub2(d0, d1), rs2);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = shuffle_had_h2x32(v[i], lane_id);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            half4 v;
            v.x = a[i];
            v.y = b[i];
            *((half4*) (stile + (lane_id * 4 + i) * 64 + qs * 2)) = v;
        }
    }
    __syncthreads();

    // Row transform fused with the store: after the lane butterfly, lane l holds the
    // FINAL columns 4l..4l+3 of row R. Apply the sign scales in registers and write the
    // coalesced 256-byte row directly.
    constexpr int ROWS_PW = 128 / (RH_THREADS / 32);
    const half4 sv4 = ((const half4*) svh)[nb * 32 + lane_id];
    #pragma unroll
    for (int rr = 0; rr < ROWS_PW; ++rr)
    {
        int R = warp_id * ROWS_PW + rr;
        int base = R * 64 + (lane_id ^ ((R >> 2) & 31)) * 2;
        half2 v01 = stile[base];
        half2 v23 = stile[base + 1];
        float v0 = __low2float(v01), v1 = __high2float(v01);
        float v2 = __low2float(v23), v3 = __high2float(v23);
        float s0 = v0 + v1, d0 = v0 - v1;
        float s1 = v2 + v3, d1 = v2 - v3;
        half2 h01 = __hmul2(__floats2half2_rn(s0 + s1, d0 + d1), rs2);
        half2 h23 = __hmul2(__floats2half2_rn(s0 - s1, d0 - d1), rs2);
        h01 = shuffle_had_h2x32(h01, lane_id);
        h23 = shuffle_had_h2x32(h23, lane_id);
        half2 su2 = __half2half2(suh[kb * 128 + R]);
        half4 v;
        v.x = __hmul2(__hmul2(h01, su2), sv4.x);
        v.y = __hmul2(__hmul2(h23, su2), sv4.y);
#if defined(USE_ROCM)
        if constexpr (TRANS)
        {
            stile[base] = v.x;
            stile[base + 1] = v.y;
        }
        else
#endif
        {
            *((half4*) (g_unpacked + (size_t) (kb * 128 + R) * row_len + nb * 128 + lane_id * 4)) = v;
        }
    }
#if defined(USE_ROCM)
    if constexpr (TRANS)
    {
        __syncthreads();
        const size_t k_len = (size_t) gridDim.y * 128;
        #pragma unroll
        for (int qq = 0; qq < CHUNKS_PW; ++qq)
        {
            int q = warp_id * CHUNKS_PW + qq;
            int qs = q ^ lane_id;
            half4 r0 = *((const half4*) (stile + (lane_id * 4 + 0) * 64 + qs * 2));
            half4 r1 = *((const half4*) (stile + (lane_id * 4 + 1) * 64 + qs * 2));
            half4 r2 = *((const half4*) (stile + (lane_id * 4 + 2) * 64 + qs * 2));
            half4 r3 = *((const half4*) (stile + (lane_id * 4 + 3) * 64 + qs * 2));
            half4 c0 = { __halves2half2(__low2half(r0.x), __low2half(r1.x)), __halves2half2(__low2half(r2.x), __low2half(r3.x)) };
            half4 c1 = { __halves2half2(__high2half(r0.x), __high2half(r1.x)), __halves2half2(__high2half(r2.x), __high2half(r3.x)) };
            half4 c2 = { __halves2half2(__low2half(r0.y), __low2half(r1.y)), __halves2half2(__low2half(r2.y), __low2half(r3.y)) };
            half4 c3 = { __halves2half2(__high2half(r0.y), __high2half(r1.y)), __halves2half2(__high2half(r2.y), __high2half(r3.y)) };
            size_t col_base = (size_t) (nb * 128 + q * 4) * k_len + (size_t) kb * 128 + lane_id * 4;
            *((half4*) (g_unpacked + col_base + (size_t) 0 * k_len)) = c0;
            *((half4*) (g_unpacked + col_base + (size_t) 1 * k_len)) = c1;
            *((half4*) (g_unpacked + col_base + (size_t) 2 * k_len)) = c2;
            *((half4*) (g_unpacked + col_base + (size_t) 3 * k_len)) = c3;
        }
    }
#endif
#endif
}


template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(RH_THREADS)
void reconstruct_had_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset
)
{
    reconstruct_had_tile<K, cb, HALF, false>(g_unpacked, g_packed, suh, svh, packed_blocks_n, packed_n_offset);
}

#if defined(USE_ROCM)
template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(RH_THREADS)
void reconstruct_had_kernel_t
(
    half* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    const half* __restrict__ suh,
    const half* __restrict__ svh,
    int packed_blocks_n,
    int packed_n_offset
)
{
    reconstruct_had_tile<K, cb, HALF, true>(g_unpacked, g_packed, suh, svh, packed_blocks_n, packed_n_offset);
}
#endif

// Batched variant: blockIdx.z selects the matrix from per-matrix pointer tables, the outputs
// are consecutive [k, n] slabs out_stride halfs apart. Whole matrices only (no n slicing).
template <int K, int cb, bool HALF = false>
__global__ __launch_bounds__(RH_THREADS)
void reconstruct_had_batch_kernel
(
    half* __restrict__ g_unpacked,
    const uint16_t* const* __restrict__ packed_ptrs,
    const half* const* __restrict__ suh_ptrs,
    const half* const* __restrict__ svh_ptrs,
    int packed_blocks_n,
    size_t out_stride
)
{
    int b = blockIdx.z;
    reconstruct_had_tile<K, cb, HALF>
    (
        g_unpacked + (size_t) b * out_stride,
        packed_ptrs[b],
        suh_ptrs[b],
        svh_ptrs[b],
        packed_blocks_n,
        0
    );
}

// Index cb * 8 + K - 1 for integer K; 24 + K - 1 for the half-integer rates 1.5 / 2.5 / 3.5 (mul1 only)
#define __(i, cb) reconstruct_had_batch_kernel<i, cb>
constexpr auto reconstruct_had_batch_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2),
    reconstruct_had_batch_kernel<1, 2, true>, reconstruct_had_batch_kernel<2, 2, true>, reconstruct_had_batch_kernel<3, 2, true>
};
#undef __

// Index cb * 8 + K - 1 for integer K; 24 + K - 1 for the half-integer rates 1.5 / 2.5 / 3.5 (mul1 only)
#define __(i, cb) reconstruct_had_kernel<i, cb>
constexpr auto reconstruct_had_kernel_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2),
    reconstruct_had_kernel<1, 2, true>, reconstruct_had_kernel<2, 2, true>, reconstruct_had_kernel<3, 2, true>
};
#undef __

/*
Reconstruct in the original (unrotated) basis: fused suh/H/W_hat/H/svh. Both dims must be
multiples of 128. n_offset slices along n; svh must be pre-offset by the caller.
*/
void reconstruct_had_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    at::Tensor suh,
    at::Tensor svh,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    // The kernel-instance tables hold 24 entries: K in 1..8 x {plain, mcg, mul1}.
    // K is derived from the checkpoint (trellis.shape[-1] // 16), so an untrusted
    // model file can drive cbi outside the table and launch whatever pointer lies
    // there. Bound both the input and the computed index.
    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_SHAPES(unpacked, 0, packed, 0, 16);
    TORCH_CHECK_SIZE(packed, 2, 16 * K + (bk.half ? 8 : 0));
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DTYPE(suh, kHalf);
    TORCH_CHECK_DTYPE(svh, kHalf);

    TORCH_CHECK(unpacked.size(0) % 128 == 0, "reconstruct_had: K dimension must be divisible by 128");
    TORCH_CHECK(unpacked.size(1) % 128 == 0, "reconstruct_had: N dimension must be divisible by 128");
    TORCH_CHECK(n_offset % 128 == 0, "n_offset must be divisible by 128");
    TORCH_CHECK(n_offset >= 0, "n_offset must be non-negative");
    TORCH_CHECK(n_offset + unpacked.size(1) <= packed.size(1) * 16, "reconstruct slice exceeds packed tensor bounds");
    TORCH_CHECK(suh.numel() >= unpacked.size(0), "reconstruct_had: suh size");
    TORCH_CHECK(svh.numel() >= unpacked.size(1), "reconstruct_had: svh size");

    if (unpacked.numel() == 0)
        return;

    dim3 gridDim(unpacked.size(1) / 128, unpacked.size(0) / 128);

    int cbi = K - 1;
    if (bk.half) cbi += 24;
    else if (mcg) cbi += 8;
    else if (mul1) cbi += 16;
    TORCH_CHECK(cbi >= 0 && cbi < (int) reconstruct_had_kernel_instances.size(),
                "kernel index out of range: ", cbi);

    auto reconstruct_had_fn = reconstruct_had_kernel_instances[cbi];
    reconstruct_had_fn<<<gridDim, RH_THREADS, 0, stream>>>
    (
        (half*) unpacked.data_ptr(),
        (const uint16_t*) packed.data_ptr(),
        (const half*) suh.data_ptr(),
        (const half*) svh.data_ptr(),
        packed.size(1),
        (int) (n_offset / 16)
    );
    cuda_check(cudaPeekAtLastError());
}

#if defined(USE_ROCM)
#define __(i, cb) reconstruct_had_kernel_t<i, cb>
constexpr auto reconstruct_had_kernel_t_instances = std::array
{
    __(1, 0), __(2, 0), __(3, 0), __(4, 0), __(5, 0), __(6, 0), __(7, 0), __(8, 0),
    __(1, 1), __(2, 1), __(3, 1), __(4, 1), __(5, 1), __(6, 1), __(7, 1), __(8, 1),
    __(1, 2), __(2, 2), __(3, 2), __(4, 2), __(5, 2), __(6, 2), __(7, 2), __(8, 2),
    reconstruct_had_kernel_t<1, 2, true>, reconstruct_had_kernel_t<2, 2, true>, reconstruct_had_kernel_t<3, 2, true>
};
#undef __

void reconstruct_had_slice_t
(
    at::Tensor unpacked,
    at::Tensor packed,
    at::Tensor suh,
    at::Tensor svh,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_SHAPES(unpacked, 1, packed, 0, 16);
    TORCH_CHECK_SIZE(packed, 2, 16 * K + (bk.half ? 8 : 0));
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DTYPE(suh, kHalf);
    TORCH_CHECK_DTYPE(svh, kHalf);

    TORCH_CHECK(unpacked.size(1) % 128 == 0, "reconstruct_had_t: K dimension must be divisible by 128");
    TORCH_CHECK(unpacked.size(0) % 128 == 0, "reconstruct_had_t: N dimension must be divisible by 128");
    TORCH_CHECK(n_offset % 128 == 0, "n_offset must be divisible by 128");
    TORCH_CHECK(n_offset >= 0, "n_offset must be non-negative");
    TORCH_CHECK(n_offset + unpacked.size(0) <= packed.size(1) * 16, "reconstruct_t slice exceeds packed tensor bounds");
    TORCH_CHECK(suh.numel() >= unpacked.size(1), "reconstruct_had_t: suh size");
    TORCH_CHECK(svh.numel() >= unpacked.size(0), "reconstruct_had_t: svh size");

    if (unpacked.numel() == 0)
        return;

    dim3 gridDim(unpacked.size(0) / 128, unpacked.size(1) / 128);

    int cbi = K - 1;
    if (bk.half) cbi += 24;
    else if (mcg) cbi += 8;
    else if (mul1) cbi += 16;
    TORCH_CHECK(cbi >= 0 && cbi < (int) reconstruct_had_kernel_t_instances.size(),
                "kernel index out of range: ", cbi);

    auto reconstruct_had_fn = reconstruct_had_kernel_t_instances[cbi];
    reconstruct_had_fn<<<gridDim, RH_THREADS, 0, stream>>>
    (
        (half*) unpacked.data_ptr(),
        (const uint16_t*) packed.data_ptr(),
        (const half*) suh.data_ptr(),
        (const half*) svh.data_ptr(),
        packed.size(1),
        (int) (n_offset / 16)
    );
    cuda_check(cudaPeekAtLastError());
}
#endif

void reconstruct
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K_,
    bool mcg,
    bool mul1
)
{
    TORCH_CHECK_SHAPES(unpacked, 1, packed, 1, 16);
    reconstruct_slice(unpacked, packed, K_, mcg, mul1, 0);
}


/*
Batched reconstruct_had over B whole matrices of one shape: unpacked is [B, k, n] fp16
(contiguous), packed_ptrs / suh_ptrs / svh_ptrs are int64 device tensors of B addresses of
[k/16, n/16, 16K] trellis tensors and their k-length suh / n-length svh vectors. One launch
dequantizes all B matrices into the original basis (see reconstruct_had_slice).
*/
void reconstruct_had_batch
(
    at::Tensor unpacked,
    at::Tensor packed_ptrs,
    at::Tensor suh_ptrs,
    at::Tensor svh_ptrs,
    float K_,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DIM(unpacked, 3);
    TORCH_CHECK(unpacked.is_contiguous(), "reconstruct_had_batch: unpacked must be contiguous");
    TORCH_CHECK_DTYPE(packed_ptrs, kLong);
    TORCH_CHECK_DTYPE(suh_ptrs, kLong);
    TORCH_CHECK_DTYPE(svh_ptrs, kLong);
    TORCH_CHECK(packed_ptrs.device() == unpacked.device(), "reconstruct_had_batch: pointer tables must be on the output device");
    TORCH_CHECK(packed_ptrs.is_contiguous() && suh_ptrs.is_contiguous() && svh_ptrs.is_contiguous(),
                "reconstruct_had_batch: pointer tables must be contiguous");

    int batch = unpacked.size(0);
    int k = unpacked.size(1);
    int n = unpacked.size(2);
    TORCH_CHECK(packed_ptrs.numel() >= batch && suh_ptrs.numel() >= batch && svh_ptrs.numel() >= batch,
                "reconstruct_had_batch: pointer table too short");
    TORCH_CHECK(k % 128 == 0, "reconstruct_had_batch: K dimension must be divisible by 128");
    TORCH_CHECK(n % 128 == 0, "reconstruct_had_batch: N dimension must be divisible by 128");
    if (!batch || !unpacked.numel())
        return;

    dim3 blockDim(RH_THREADS);
    dim3 gridDim(n / 128, k / 128, batch);

    int cbi = K - 1;
    if (bk.half) cbi += 24;
    else if (mcg) cbi += 8;
    else if (mul1) cbi += 16;
    TORCH_CHECK(cbi >= 0 && cbi < (int) reconstruct_had_batch_kernel_instances.size(),
                "kernel index out of range: ", cbi);

    auto reconstruct_had_batch_fn = reconstruct_had_batch_kernel_instances[cbi];
    reconstruct_had_batch_fn<<<gridDim, blockDim, 0, stream>>>
    (
        (half*) unpacked.data_ptr(),
        (const uint16_t* const*) packed_ptrs.data_ptr(),
        (const half* const*) suh_ptrs.data_ptr(),
        (const half* const*) svh_ptrs.data_ptr(),
        n / 16,
        (size_t) k * n
    );
    cuda_check(cudaPeekAtLastError());
}


/*
Batched reconstruct over B whole matrices of one shape: unpacked is [B, k, n] fp16 (contiguous),
packed_ptrs an int64 device tensor of B addresses of [k/16, n/16, 16K] trellis tensors. One
launch dequantizes all B matrices (rotated basis, as reconstruct).
*/
void reconstruct_batch
(
    at::Tensor unpacked,
    at::Tensor packed_ptrs,
    float K_,
    bool mcg,
    bool mul1
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DIM(unpacked, 3);
    TORCH_CHECK(unpacked.is_contiguous(), "reconstruct_batch: unpacked must be contiguous");
    TORCH_CHECK_DTYPE(packed_ptrs, kLong);
    TORCH_CHECK(packed_ptrs.device() == unpacked.device(), "reconstruct_batch: pointer table must be on the output device");
    TORCH_CHECK(packed_ptrs.is_contiguous(), "reconstruct_batch: pointer table must be contiguous");

    int batch = unpacked.size(0);
    int k = unpacked.size(1);
    int n = unpacked.size(2);
    TORCH_CHECK(packed_ptrs.numel() >= batch, "reconstruct_batch: pointer table too short");
    TORCH_CHECK(k % 16 == 0, "reconstruct_batch: K dimension must be divisible by 16");
    TORCH_CHECK(n % 128 == 0, "reconstruct_batch: N dimension must be divisible by 128");
    if (!batch || !unpacked.numel())
        return;

    dim3 blockDim(256);
    dim3 gridDim(n / 128, k / 16, batch);

    int cbi = K - 1;
    if (bk.half) cbi += 24;
    else if (mcg) cbi += 8;
    else if (mul1) cbi += 16;
    TORCH_CHECK(cbi >= 0 && cbi < (int) reconstruct_batch_kernel_instances.size(),
                "kernel index out of range: ", cbi);

    auto reconstruct_batch_fn = reconstruct_batch_kernel_instances[cbi];
    reconstruct_batch_fn<<<gridDim, blockDim, 0, stream>>>
    (
        (half*) unpacked.data_ptr(),
        (const uint16_t* const*) packed_ptrs.data_ptr(),
        n / 16,
        (size_t) k * n
    );
    cuda_check(cudaPeekAtLastError());
}

// Global weight scale for mul1 reconstruct_int8_slice:
// exact codebook is (byte_sum - 510.2683) * K_INV with K_INV = 1774 / 262144.
// q = (byte_sum - 509) >> 2 maps [0, 1020] -> [-128, 127] with bin center 4*q + 510.5, zero clipping.
static constexpr float RECON_INT8_SCALE_MUL1 = 4.0f * (1774.0f / 262144.0f);

__device__ __forceinline__ uint32_t mul1_to_i8_byte(uint32_t w)
{
#if defined(USE_ROCM)
    uint32_t prod;
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
    // Full-rate 16x32 multiply on RDNA (replaces quarter-rate v_mul_lo_u32)
    constexpr uint32_t k_hi = 0x83DC0000u;
    constexpr uint32_t c_lo = 0xD12Du;
    uint32_t r;
    asm ("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(r) : "v"(w), "s"(k_hi));
    asm ("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(prod) : "v"(w), "s"(c_lo), "v"(r));
#else
    prod = w * 0x83DCD12Du;
#endif
    int s = (int) __builtin_amdgcn_sad_u8(prod, 0u, 0u) - 509;
    return (uint32_t) (s >> 2);
#else
    uint32_t prod = w * 0x83DCD12Du;
    int s;
    asm ("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(s) : "r"(prod), "r"(0x01010101u), "r"(-509));
    return (uint32_t) (s >> 2);
#endif
}

// Reconstruct a 128 (K) x 32 (N) mul1 block directly into transposed [N_slice, K] int8 (row-major).
// Each of 8 warps loads and decodes 2 adjacent 16x16 n-tiles for one k-tile j = warp_id,
// packs 4 contiguous k-bytes via a 1-lane shuffle, stages into bank-conflict-free s_out[32][36],
// and all 256 threads issue one coalesced 16-byte int4 store (full 128-byte cache lines per row).
template <int K, bool HALF = false>
__global__ __launch_bounds__(256)
void reconstruct_int8_kernel
(
    int8_t* __restrict__ g_unpacked,
    const uint16_t* __restrict__ g_packed,
    int packed_blocks_n,
    int packed_n_offset,
    int size_k
)
{
    constexpr int packed_size = 16 * K + (HALF ? 8 : 0);
    constexpr int row_int4 = 2 * (packed_size / 8);  // <= 32 for all K <= 8

    int t = threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    int kb = blockIdx.y;
    int nb = blockIdx.x;

    __shared__ uint32_t s_packed[8][2][packed_size / 2];
    __shared__ uint32_t s_out[32][36];  // 32 rows x 128 B (padded to 144 B -> zero bank conflicts, 16B aligned)

    // Each warp loads its own k-tile (2 adjacent n-tiles, contiguous in memory)
    const uint16_t* gp = g_packed +
        ((size_t) (kb * 8 + warp_id) * packed_blocks_n + packed_n_offset + nb * 2) * packed_size;
    if (lane_id < row_int4)
        ((int4*) s_packed[warp_id])[lane_id] = ((const int4*) gp)[lane_id];
    __syncwarp();

    const DqLaneMeta<K, HALF> dq_meta(lane_id);
    const int col0 = lane_id >> 2;
    const int k_u32_0 = warp_id * 4 + ((lane_id & 2) >> 1);
    const int k_u32_1 = k_u32_0 + 2;

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni)
    {
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        dq_extract_w8_pre<K, HALF>(s_packed[warp_id][ni], dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
        uint32_t p01 = __byte_perm(mul1_to_i8_byte(w0), mul1_to_i8_byte(w1), 0x0040u);
        uint32_t p23 = __byte_perm(mul1_to_i8_byte(w2), mul1_to_i8_byte(w3), 0x0040u);
        uint32_t p45 = __byte_perm(mul1_to_i8_byte(w4), mul1_to_i8_byte(w5), 0x0040u);
        uint32_t p67 = __byte_perm(mul1_to_i8_byte(w6), mul1_to_i8_byte(w7), 0x0040u);

        uint32_t q01 = __shfl_down_sync(0xFFFFFFFFu, p01, 1, 32);
        uint32_t q23 = __shfl_down_sync(0xFFFFFFFFu, p23, 1, 32);
        uint32_t q45 = __shfl_down_sync(0xFFFFFFFFu, p45, 1, 32);
        uint32_t q67 = __shfl_down_sync(0xFFFFFFFFu, p67, 1, 32);

        if (!(lane_id & 1))
        {
            int row_n0 = ni * 16 + col0;
            int row_n1 = row_n0 + 8;
            s_out[row_n0][k_u32_0] = __byte_perm(p01, q01, 0x5410u);
            s_out[row_n0][k_u32_1] = __byte_perm(p23, q23, 0x5410u);
            s_out[row_n1][k_u32_0] = __byte_perm(p45, q45, 0x5410u);
            s_out[row_n1][k_u32_1] = __byte_perm(p67, q67, 0x5410u);
        }
    }
    __syncthreads();

    int row_n = t >> 3;
    int vec_k = t & 7;
    int4 val = ((const int4*) s_out[row_n])[vec_k];
    int4* dst = ((int4*) g_unpacked) + (size_t) (nb * 32 + row_n) * (size_k >> 4) + (kb * 8 + vec_k);
    *dst = val;
}

constexpr auto reconstruct_int8_kernel_instances = std::array
{
    reconstruct_int8_kernel<1>, reconstruct_int8_kernel<2>, reconstruct_int8_kernel<3>, reconstruct_int8_kernel<4>,
    reconstruct_int8_kernel<5>, reconstruct_int8_kernel<6>, reconstruct_int8_kernel<7>, reconstruct_int8_kernel<8>,
    reconstruct_int8_kernel<1, true>, reconstruct_int8_kernel<2, true>, reconstruct_int8_kernel<3, true>
};

float reconstruct_int8_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset
)
{
    const at::cuda::OptionalCUDAGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(mul1 && !mcg, "reconstruct_int8_slice: requires the mul1 codebook");
    TORCH_CHECK_DTYPE(unpacked, kChar);
    TORCH_CHECK_DIM(unpacked, 2);
    TORCH_CHECK(unpacked.is_contiguous(), "reconstruct_int8_slice: unpacked must be contiguous [N_slice, K]");
    TORCH_CHECK_SHAPES(unpacked, 1, packed, 0, 16);
    TORCH_CHECK_SIZE(packed, 2, 16 * K + (bk.half ? 8 : 0));

    int size_n = (int) unpacked.size(0);
    int size_k = (int) unpacked.size(1);
    int packed_cols = (int) packed.size(1);

    TORCH_CHECK(size_k % 128 == 0, "reconstruct_int8_slice: K must be divisible by 128");
    TORCH_CHECK(size_n % 32 == 0, "reconstruct_int8_slice: N_slice must be divisible by 32");
    TORCH_CHECK(n_offset % 32 == 0, "reconstruct_int8_slice: n_offset must be divisible by 32");
    TORCH_CHECK(n_offset >= 0, "reconstruct_int8_slice: n_offset must be non-negative");
    TORCH_CHECK(n_offset + size_n <= packed.size(1) * 16, "reconstruct_int8_slice: slice exceeds packed bounds");

    if (unpacked.numel() == 0)
        return RECON_INT8_SCALE_MUL1;

    int packed_n_offset = (int) (n_offset / 16);
    dim3 blockDim(256);
    dim3 gridDim(size_n / 32, size_k / 128);

    int cbi = bk.half ? (8 + K - 1) : (K - 1);
    TORCH_CHECK(cbi >= 0 && cbi < (int) reconstruct_int8_kernel_instances.size(),
                "kernel index out of range: ", cbi);

    auto fn = reconstruct_int8_kernel_instances[cbi];
    fn<<<gridDim, blockDim, 0, stream>>>
    (
        (int8_t*) unpacked.data_ptr(),
        (const uint16_t*) packed.data_ptr(),
        packed_cols,
        packed_n_offset,
        size_k
    );
    cuda_check(cudaPeekAtLastError());
    return RECON_INT8_SCALE_MUL1;
}
