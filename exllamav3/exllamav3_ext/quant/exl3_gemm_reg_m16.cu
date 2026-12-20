#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include <cstdlib>
#include "exl3_gemm_reg_m16.cuh"
#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_devctx.cuh"
#include "codebook.cuh"
#include "hadamard_inner.cuh"

namespace {

static int _reg_m16_mode = -1;

static int reg_m16_mode()
{
    if (_reg_m16_mode < 0)
    {
        const char* e = std::getenv("EXL3_REG_M16");
        _reg_m16_mode = e ? atoi(e) : 1;
    }
    return _reg_m16_mode;
}

// Fixed 16 MB per-device partial-sum workspace (never reallocated so CUDA graph pointers stay valid)
static float* reg_m16_ws[MAX_DEVICES] = {};
static constexpr size_t REG_M16_WS_FLOATS = WORKSPACE_SIZE / sizeof(float); // 4M floats = 16 MB

static float* get_reg_m16_ws(int device, size_t need_floats)
{
    if (need_floats > REG_M16_WS_FLOATS) return nullptr;
    if (!reg_m16_ws[device])
    {
        cuda_check(cudaMalloc(&reg_m16_ws[device], REG_M16_WS_FLOATS * sizeof(float)));
    }
    return reg_m16_ws[device];
}

// Pure-register 128-element Hadamard transform (ZERO shared memory, ZERO blockIdx.y dependency!)
__device__ __forceinline__ void reg_had128_f4(float4& v, int lane)
{
    float s0 = v.x + v.y, d0 = v.x - v.y;
    float s1 = v.z + v.w, d1 = v.z - v.w;
    v.x = s0 + s1;
    v.y = d0 + d1;
    v.z = s0 - s1;
    v.w = d0 - d1;
    shuffle_had_f4x32(v.x, v.y, v.z, v.w, lane);
    v.x *= 0.088388347648f;
    v.y *= 0.088388347648f;
    v.z *= 0.088388347648f;
    v.w *= 0.088388347648f;
}

__device__ __forceinline__ float4 load_h4_f4(const half* p)
{
    const half2* p2 = (const half2*) p;
    float2 a = __half22float2(p2[0]);
    float2 b = __half22float2(p2[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void store_f4_h4(half* p, const float4& v)
{
    half2* p2 = (half2*) p;
    p2[0] = __floats2half2_rn(v.x, v.y);
    p2[1] = __floats2half2_rn(v.z, v.w);
}

// 2-word dequant for bits=4 (TWORDS=32, mul1: cb=2): zero warp shuffles when reading from SMEM
__device__ __forceinline__ void dq8_4bits_ab(uint32_t a, uint32_t b, FragB& frag0, FragB& frag1)
{
    uint32_t s, w0, w1, w2, w3, w4, w5, w6, w7;
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    BFE16_IMM(w6, b, 4);
    BFE16_IMM(w5, b, 8);
    BFE16_IMM(w4, b, 12);
    BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    BFE16_IMM(w1, s, 4);
    BFE16_IMM(w0, s, 8);
    frag0[0] = decode_3inst_2<2>(w0, w1);
    frag0[1] = decode_3inst_2<2>(w2, w3);
    frag1[0] = decode_3inst_2<2>(w4, w5);
    frag1[1] = decode_3inst_2<2>(w6, w7);
}

// Register-staged warp-shuffle dequant for bits=4, mul1 (cb=2)
__device__ __forceinline__ void dq8_4bits_reg(uint32_t b_word, int lane_id, FragB& frag0, FragB& frag1)
{
    uint32_t a = __shfl_sync(0xffffffffu, b_word, (lane_id + 31) & 31);
    dq8_4bits_ab(a, b_word, frag0, frag1);
}

// 2-word dequant for bits=3 (TWORDS=24, mul1: cb=2): zero warp shuffles when reading from SMEM
__device__ __forceinline__ void dq8_3bits_ab(uint32_t a, uint32_t b, int s0, FragB& frag0, FragB& frag1)
{
    uint32_t hi = a >> s0;
    uint32_t t7 = __funnelshift_r(b, a, s0);
    uint32_t t3;
    FSHF_IMM(t3, t7, hi, 12);
    uint32_t w7 = t7 & 0xffffu;
    uint32_t w6, w5, w4, w3, w2, w1, w0;
    BFE16_IMM(w6, t7, 3);
    BFE16_IMM(w5, t7, 6);
    BFE16_IMM(w4, t7, 9);
    w3 = t3 & 0xffffu;
    BFE16_IMM(w2, t3, 3);
    BFE16_IMM(w1, t3, 6);
    BFE16_IMM(w0, t3, 9);
    frag0[0] = decode_3inst_2<2>(w0, w1);
    frag0[1] = decode_3inst_2<2>(w2, w3);
    frag1[0] = decode_3inst_2<2>(w4, w5);
    frag1[1] = decode_3inst_2<2>(w6, w7);
}

// Register-staged warp-shuffle dequant for bits=3, mul1 (cb=2): ZERO shared memory for B, no 64-bit fshift
__device__ __forceinline__ void dq8_3bits_reg(uint32_t b_word, int src_a, int src_b, int s0, FragB& frag0, FragB& frag1)
{
    uint32_t a = __shfl_sync(0xffffffffu, b_word, src_a);
    uint32_t b = __shfl_sync(0xffffffffu, b_word, src_b);
    dq8_3bits_ab(a, b, s0, frag0, frag1);
}

// 2-word dequant for bits=2.5 (KA=2, half_k=true, TWORDS=20, mul1):
// All 34 bits [e3-24 .. e7-1] always lie in 2 consecutive uint32 words (a=w_msb, b=w_lsb).
__device__ __forceinline__ void dq8_25bits_ab(
    uint32_t a, uint32_t b, int s0,
    FragB& frag0, FragB& frag1)
{
    uint32_t hi = a >> s0;
    uint32_t t7 = __funnelshift_r(b, a, s0);
    uint32_t t3;
    FSHF_IMM(t3, t7, hi, 10);
    uint32_t w7 = t7 & 0xffffu, w6, w5, w4;
    BFE16_IMM(w6, t7, 3);
    BFE16_IMM(w5, t7, 5);
    BFE16_IMM(w4, t7, 8);
    uint32_t w3 = t3 & 0xffffu, w2, w1, w0;
    BFE16_IMM(w2, t3, 3);
    BFE16_IMM(w1, t3, 5);
    BFE16_IMM(w0, t3, 8);
    frag0[0] = decode_3inst_2<2>(w0, w1);
    frag0[1] = decode_3inst_2<2>(w2, w3);
    frag1[0] = decode_3inst_2<2>(w4, w5);
    frag1[1] = decode_3inst_2<2>(w6, w7);
}

// Register-staged warp-shuffle dequant for bits=2.5 (KA=2, half_k=true, TWORDS=20 <= 32, mul1)
__device__ __forceinline__ void dq8_25bits_reg(
    uint32_t b_word, int lo7, int hi7, int s7, int lo3, int hi3, int s3,
    FragB& frag0, FragB& frag1)
{
    uint32_t a = __shfl_sync(0xffffffffu, b_word, lo3);
    uint32_t b = __shfl_sync(0xffffffffu, b_word, hi7);
    dq8_25bits_ab(a, b, s7, frag0, frag1);
}

// Register-staged warp-shuffle dequant for bits=3.5 (KA=3, half_k=true, TWORDS=28 <= 32, mul1)
__device__ __forceinline__ void dq8_35bits_reg(
    uint32_t b_word, int lo7, int hi7, int s7, int lo3, int hi3, int s3,
    FragB& frag0, FragB& frag1)
{
    uint32_t a7 = __shfl_sync(0xffffffffu, b_word, lo7);
    uint32_t b7 = __shfl_sync(0xffffffffu, b_word, hi7);
    uint32_t t7 = __funnelshift_r(b7, a7, s7);
    uint32_t w7 = t7 & 0xffffu, w6, w5, w4;
    BFE16_IMM(w6, t7, 4);
    BFE16_IMM(w5, t7, 7);
    BFE16_IMM(w4, t7, 11);

    uint32_t a3 = __shfl_sync(0xffffffffu, b_word, lo3);
    uint32_t b3 = __shfl_sync(0xffffffffu, b_word, hi3);
    uint32_t t3 = __funnelshift_r(b3, a3, s3);
    uint32_t w3 = t3 & 0xffffu, w2, w1, w0;
    BFE16_IMM(w2, t3, 4);
    BFE16_IMM(w1, t3, 7);
    BFE16_IMM(w0, t3, 11);

    frag0[0] = decode_3inst_2<2>(w0, w1);
    frag0[1] = decode_3inst_2<2>(w2, w3);
    frag1[0] = decode_3inst_2<2>(w4, w5);
    frag1[1] = decode_3inst_2<2>(w6, w7);
}

// Register-staged warp-shuffle dequant for bits=6 (TWORDS=48, mul1: 2 regs/lane, zero SMEM for B)
__device__ __forceinline__ uint32_t shfl48(uint32_t b0, uint32_t b1, int idx)
{
    uint32_t lo = __shfl_sync(0xffffffffu, b0, idx & 31);
    uint32_t hi = __shfl_sync(0xffffffffu, b1, idx & 15);
    return (idx < 32) ? lo : hi;
}

__device__ __forceinline__ void dq8_6bits_reg(
    uint32_t b0, uint32_t b1, int i0, int i1, int i2, int is_even,
    FragB& frag0, FragB& frag1)
{
    uint32_t u0 = shfl48(b0, b1, i0);
    uint32_t u1 = shfl48(b0, b1, i1);
    uint32_t u2 = shfl48(b0, b1, i2);
    uint32_t t_lo = is_even ? __funnelshift_r(u2, u1, 16) : u1;
    uint32_t t_hi = is_even ? __funnelshift_r(u1, u0, 16) : u0;
    uint32_t s1;
    FSHF_IMM(s1, t_lo, t_hi, 18);
    uint32_t w7 = t_lo & 0xffffu, w6, w5, w4, w3, w2, w1, w0;
    BFE16_IMM(w6, t_lo, 6);
    BFE16_IMM(w5, t_lo, 12);
    w4 = s1 & 0xffffu;
    BFE16_IMM(w3, s1, 6);
    BFE16_IMM(w2, s1, 12);
    BFE16_IMM(w1, t_hi, 4);
    BFE16_IMM(w0, t_hi, 10);
    frag0[0] = decode_3inst_2<2>(w0, w1);
    frag0[1] = decode_3inst_2<2>(w2, w3);
    frag1[0] = decode_3inst_2<2>(w4, w5);
    frag1[1] = decode_3inst_2<2>(w6, w7);
}

__global__ void reg_m16_had_in_kernel
(
    const half* __restrict__ A,
    half* __restrict__ A_had,
    const half* __restrict__ suh,
    int size_m,
    int size_k
)
{
    int blocks_k = size_k >> 7;
    int total_warps = size_m * blocks_k;
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= total_warps) return;
    int m = w / blocks_k;
    int k0 = (w % blocks_k) << 7;
    int lane = threadIdx.x & 31;
    int off = m * size_k + k0 + (lane << 2);
    float4 v = load_h4_f4(A + off);
    float4 sc = load_h4_f4(suh + k0 + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
    reg_had128_f4(v, lane);
    store_f4_h4(A_had + off, v);
}

template <int bits, int WARPS, int WNT, int MIN_CTA, bool half_k = false>
__global__ __launch_bounds__(WARPS * 32, MIN_CTA)
void reg_m16_gemm_kernel
(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    float* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = half_k ? (4 * (2 * bits + 1)) : (8 * bits);
    constexpr int TILESIZE_N = WARPS * WNT * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = KSTEP * 2; // 8 int4s per row
    constexpr int A_SWIZ_MASK = A_COLS - 1;

    __shared__ half sh_a[2][16 * (KSTEP * 16)]; // 4 KB SMEM -> high occupancy

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    int src_a = 0, src_b = 0, s0 = 0;
    int lo7 = 0, hi7 = 0, s7 = 0, lo3 = 0, hi3 = 0, s3 = 0;
    if constexpr (!half_k && bits == 3)
    {
        const int t_offset = lane_id << 3;
        const int b1 = (t_offset + 257) * 3;
        const int b0 = b1 - 16;
        const int b2 = b1 + 21;
        src_a = (b0 >> 5) >= 24 ? (b0 >> 5) - 24 : (b0 >> 5);
        src_b = ((b2 - 1) >> 5) >= 24 ? ((b2 - 1) >> 5) - 24 : ((b2 - 1) >> 5);
        s0 = (-b2) & 31;
    }
    else if constexpr (half_k && bits == 2)
    {
        const int e7 = ((lane_id << 2) + 4) * 5 + 640;
        const int e3 = e7 - 10;
        int l7 = (e7 - 24) >> 5, h7 = (e7 - 1) >> 5;
        lo7 = l7 >= 20 ? l7 - 20 : l7;
        hi7 = h7 >= 20 ? h7 - 20 : h7;
        s7 = (-e7) & 31;
        int l3 = (e3 - 24) >> 5, h3 = (e3 - 1) >> 5;
        lo3 = l3 >= 20 ? l3 - 20 : l3;
        hi3 = h3 >= 20 ? h3 - 20 : h3;
        s3 = (-e3) & 31;
    }
    else if constexpr (half_k && bits == 3)
    {
        const int e7 = ((lane_id << 2) + 4) * 7 + 896;
        const int e3 = e7 - 14;
        int l7 = (e7 - 27) >> 5, h7 = (e7 - 1) >> 5;
        lo7 = l7 >= 28 ? l7 - 28 : l7;
        hi7 = h7 >= 28 ? h7 - 28 : h7;
        s7 = (-e7) & 31;
        int l3 = (e3 - 27) >> 5, h3 = (e3 - 1) >> 5;
        lo3 = l3 >= 28 ? l3 - 28 : l3;
        hi3 = h3 >= 28 ? h3 - 28 : h3;
        s3 = (-e3) & 31;
    }

    const int ntiles_full = size_n >> 4;
    const size_t b_k_stride = (size_t) ntiles_full * TWORDS;
    const int warp_nt0 = tile_n * (WARPS * WNT) + warp_id * WNT;
    const uint32_t* bp_base = B32 + (size_t) warp_nt0 * TWORDS + lane_id;

    auto load_a_chunk = [&] (int k_tile0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        constexpr int n_int4 = 16 * A_COLS;
        int rem_k = (k_end - k_tile0) << 4;
        for (int idx = tid; idx < n_int4; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & A_SWIZ_MASK;
            int c_swiz = c ^ (m & A_SWIZ_MASK);
            if (m < size_m && (c << 3) < rem_k)
            {
                cp_async(dst + m * A_COLS + c_swiz, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            }
            else
            {
                dst[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
            }
        }
        cp_async_fence();
    };

    auto ld_b_tile = [&] (int k_tile, uint32_t (&reg)[WNT])
    {
        const uint32_t* p = bp_base + (size_t) k_tile * b_k_stride;
        #pragma unroll
        for (int w = 0; w < WNT; ++w)
        {
            if constexpr (TWORDS < 32) reg[w] = (lane_id < TWORDS) ? __ldcs(p + w * TWORDS) : 0u;
            else                       reg[w] = __ldcs(p + w * TWORDS);
        }
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    load_a_chunk(k_beg, 0);
    uint32_t b_cur[WNT], b_nxt[WNT];
    ld_b_tile(k_beg, b_cur);

    int abuf = 0;
    int chunks_done = 0;
    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        int next_kc = kc + KSTEP;
        if (next_kc < k_end) load_a_chunk(next_kc, abuf ^ 1);
        else cp_async_fence();
        cp_async_wait<1>();
        __syncthreads();

        const int4* cur_a4 = (const int4*) sh_a[abuf];
        int sub_end = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);

        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub_end) break;
            int k_cur = kc + s;
            if (k_cur + 1 < k_end) ld_b_tile(k_cur + 1, b_nxt);

            int c = (s << 1) + ld_c0;
            int c_swiz = c ^ (ld_r & A_SWIZ_MASK);
            FragA fa;
            ldsm4(fa, cur_a4 + ld_r * A_COLS + c_swiz);

            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                FragB fb0, fb1;
                if constexpr (half_k && bits == 2)       dq8_25bits_reg(b_cur[w], lo7, hi7, s7, lo3, hi3, s3, fb0, fb1);
                else if constexpr (half_k && bits == 3)  dq8_35bits_reg(b_cur[w], lo7, hi7, s7, lo3, hi3, s3, fb0, fb1);
                else if constexpr (!half_k && bits == 3) dq8_3bits_reg(b_cur[w], src_a, src_b, s0, fb0, fb1);
                else                                     dq8_4bits_reg(b_cur[w], lane_id, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
            #pragma unroll
            for (int w = 0; w < WNT; ++w) b_cur[w] = b_nxt[w];
        }
        __syncthreads();
        abuf ^= 1;
        chunks_done++;
        if ((chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    float* pbase = partials + (size_t) ks_id * size_m * size_n;
    if (r0 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][0];
            dst[1] = frag_c[n][1];
        }
    }
    if (r1 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][2];
            dst[1] = frag_c[n][3];
        }
    }
}

// cp.async.cg SMEM-staged 2.5 bpw (TWORDS=20, 16B coalesced DMA, zero warp shuffles, multi-stage pipeline)
template <int WARPS, int WNT, int STAGES, int MIN_BLKS>
__global__ __launch_bounds__(WARPS * 32, MIN_BLKS)
void reg_m16_gemm_25bpw_smem_kernel
(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    float* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = 20;
    constexpr int KSTEP = 4;
    constexpr int NT_BLK = WARPS * WNT;
    constexpr int TILESIZE_N = NT_BLK * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int A_COLS = KSTEP * 2;
    constexpr int A_SWIZ_MASK = A_COLS - 1;
    constexpr int B_ROW_INT4 = NT_BLK * 5;

    __shared__ __align__(16) half sh_a[STAGES][16 * (KSTEP * 16)];
    __shared__ __align__(16) uint32_t sh_b[STAGES][KSTEP][NT_BLK * TWORDS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const int e7 = ((lane_id << 2) + 4) * 5 + 640;
    const int e3 = e7 - 10;
    int l3 = (e3 - 24) >> 5, h7 = (e7 - 1) >> 5;
    const int src_a = l3 >= 20 ? l3 - 20 : l3;
    const int src_b = h7 >= 20 ? h7 - 20 : h7;
    const int s0 = (-e7) & 31;

    const size_t b_k_stride_int4 = (size_t) (size_n >> 4) * 5;
    const int4* B_int4 = (const int4*) B32 + (size_t) tile_n * NT_BLK * 5;

    auto load_chunk = [&] (int k_tile0, int stage)
    {
        int4* dst_a = (int4*) sh_a[stage];
        constexpr int n_a_int4 = 16 * A_COLS;
        int rem_k = (k_end - k_tile0) << 4;
        #pragma unroll
        for (int idx = tid; idx < n_a_int4; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & A_SWIZ_MASK;
            int c_swiz = c ^ (m & A_SWIZ_MASK);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst_a + m * A_COLS + c_swiz, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst_a[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
        }
        int4* dst_b = (int4*) sh_b[stage];
        constexpr int n_b_int4 = KSTEP * B_ROW_INT4;
        int rem_kt = k_end - k_tile0;
        #pragma unroll
        for (int idx = tid; idx < n_b_int4; idx += WARPS * 32)
        {
            int s = idx / B_ROW_INT4;
            int j = idx - s * B_ROW_INT4;
            if (s < rem_kt)
                cp_async(dst_b + s * B_ROW_INT4 + j, B_int4 + (size_t) (k_tile0 + s) * b_k_stride_int4 + j);
        }
        cp_async_fence();
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
    {
        int kt = k_beg + st * KSTEP;
        if (kt < k_end) load_chunk(kt, st);
        else cp_async_fence();
    }

    int stage_r = 0;
    int stage_w = STAGES - 1;
    int chunks_done = 0;
    const int warp_b_off = warp_id * WNT * TWORDS;

    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        int next_kc = kc + (STAGES - 1) * KSTEP;
        if (next_kc < k_end) load_chunk(next_kc, stage_w);
        else cp_async_fence();

        cp_async_wait<STAGES - 1>();
        __syncthreads();

        const int4* cur_a4 = (const int4*) sh_a[stage_r];
        int sub_end = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);

        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub_end) break;
            int c = (s << 1) + ld_c0;
            int c_swiz = c ^ (ld_r & A_SWIZ_MASK);
            FragA fa;
            ldsm4(fa, cur_a4 + ld_r * A_COLS + c_swiz);

            const uint32_t* sb = sh_b[stage_r][s] + warp_b_off;
            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                uint32_t a = sb[w * TWORDS + src_a];
                uint32_t b = sb[w * TWORDS + src_b];
                FragB fb0, fb1;
                dq8_25bits_ab(a, b, s0, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
        }
        __syncthreads();
        stage_r = (stage_r + 1 == STAGES) ? 0 : stage_r + 1;
        stage_w = (stage_w + 1 == STAGES) ? 0 : stage_w + 1;
        chunks_done++;
        if ((chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    float* pbase = partials + (size_t) ks_id * size_m * size_n;
    if (r0 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][0];
            dst[1] = frag_c[n][1];
        }
    }
    if (r1 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][2];
            dst[1] = frag_c[n][3];
        }
    }
}

// cp.async.cg multi-stage SMEM 3.0 bpw kernel (TWORDS=24, 96B/tile = 6 int4s, zero warp shuffles)
template <int WARPS, int WNT, int STAGES, int MIN_BLKS>
__global__ __launch_bounds__(WARPS * 32, MIN_BLKS)
void reg_m16_gemm_30bpw_smem_kernel
(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    float* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = 24;
    constexpr int KSTEP = 4;
    constexpr int NT_BLK = WARPS * WNT;
    constexpr int TILESIZE_N = NT_BLK * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int A_COLS = KSTEP * 2;
    constexpr int A_SWIZ_MASK = A_COLS - 1;
    constexpr int B_ROW_INT4 = NT_BLK * 6;

    __shared__ __align__(16) half sh_a[STAGES][16 * (KSTEP * 16)];
    __shared__ __align__(16) uint32_t sh_b[STAGES][KSTEP][NT_BLK * TWORDS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    int bit_end = ((lane_id << 3) + 8) * 3 + 768;
    const int s0 = (-bit_end) & 31;
    int wa = (bit_end - 37) >> 5;
    int wb = (bit_end - 1) >> 5;
    const int src_a = wa >= 24 ? wa - 24 : wa;
    const int src_b = wb >= 24 ? wb - 24 : wb;

    const size_t b_k_stride_int4 = (size_t) (size_n >> 4) * 6;
    const int4* B_int4 = (const int4*) B32 + (size_t) tile_n * NT_BLK * 6;

    auto load_chunk = [&] (int k_tile0, int stage)
    {
        int4* dst_a = (int4*) sh_a[stage];
        constexpr int n_a_int4 = 16 * A_COLS;
        int rem_k = (k_end - k_tile0) << 4;
        #pragma unroll
        for (int idx = tid; idx < n_a_int4; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & A_SWIZ_MASK;
            int c_swiz = c ^ (m & A_SWIZ_MASK);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst_a + m * A_COLS + c_swiz, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst_a[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
        }
        int4* dst_b = (int4*) sh_b[stage];
        constexpr int n_b_int4 = KSTEP * B_ROW_INT4;
        int rem_kt = k_end - k_tile0;
        #pragma unroll
        for (int idx = tid; idx < n_b_int4; idx += WARPS * 32)
        {
            int s = idx / B_ROW_INT4;
            int j = idx - s * B_ROW_INT4;
            if (s < rem_kt)
                cp_async(dst_b + s * B_ROW_INT4 + j, B_int4 + (size_t) (k_tile0 + s) * b_k_stride_int4 + j);
        }
        cp_async_fence();
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
    {
        int kt = k_beg + st * KSTEP;
        if (kt < k_end) load_chunk(kt, st);
        else cp_async_fence();
    }

    int stage_r = 0;
    int stage_w = STAGES - 1;
    int chunks_done = 0;
    const int warp_b_off = warp_id * WNT * TWORDS;

    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        int next_kc = kc + (STAGES - 1) * KSTEP;
        if (next_kc < k_end) load_chunk(next_kc, stage_w);
        else cp_async_fence();

        cp_async_wait<STAGES - 1>();
        __syncthreads();

        const int4* cur_a4 = (const int4*) sh_a[stage_r];
        int sub_end = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);

        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub_end) break;
            int c = (s << 1) + ld_c0;
            int c_swiz = c ^ (ld_r & A_SWIZ_MASK);
            FragA fa;
            ldsm4(fa, cur_a4 + ld_r * A_COLS + c_swiz);

            const uint32_t* sb = sh_b[stage_r][s] + warp_b_off;
            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                uint32_t a = sb[w * TWORDS + src_a];
                uint32_t b = sb[w * TWORDS + src_b];
                FragB fb0, fb1;
                dq8_3bits_ab(a, b, s0, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
        }
        __syncthreads();
        stage_r = (stage_r + 1 == STAGES) ? 0 : stage_r + 1;
        stage_w = (stage_w + 1 == STAGES) ? 0 : stage_w + 1;
        chunks_done++;
        if ((chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    float* pbase = partials + (size_t) ks_id * size_m * size_n;
    if (r0 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][0];
            dst[1] = frag_c[n][1];
        }
    }
    if (r1 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][2];
            dst[1] = frag_c[n][3];
        }
    }
}

// 4-bit ks=1 direct-epilogue kernel (W4T2, TILESIZE_N=128) for wide N (e.g. 4bpw lm_head):
// cp.async.cg 3-stage SMEM pipeline (128B/tile = 8 int4s, zero warp shuffles, ~93% GDDR7 BW on sm_120)
// + fused Hadamard-128 + svh right into the GEMM epilogue -> ZERO partials, ZERO reduce launch!
template <bool c_fp32>
__global__ __launch_bounds__(128, 2)
void reg_m16_gemm_4bit_direct_kernel
(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    void* __restrict__ C,
    const half* __restrict__ svh,
    int size_m,
    int size_k,
    int size_n
)
{
    constexpr int TWORDS = 32;
    constexpr int WARPS = 4;
    constexpr int WNT = 2;
    constexpr int NTILES = 8;
    constexpr int TILESIZE_N = 128;
    constexpr int FRAGS_N = 4;
    constexpr int K_CHUNK = 4;
    constexpr int STAGES = 3;
    constexpr int A_COLS = K_CHUNK * 2;
    constexpr int B_ROW_INT4 = NTILES * (TWORDS / 4); // 64 int4s = 1024 B per k_tile
    __shared__ int4 sh_a[STAGES][16 * A_COLS];        // 6 KB
    __shared__ int4 sh_b[STAGES][K_CHUNK * B_ROW_INT4]; // 12 KB

    const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
    const int tile_n = blockIdx.x, n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;
    const int total_k_tiles = size_k >> 4;

    const size_t b_k_stride_int4 = (size_t) (size_n >> 4) * (TWORDS / 4);
    const int4* B_int4 = reinterpret_cast<const int4*>(B32) + (size_t) (tile_n * NTILES) * (TWORDS / 4);

    auto issue_stage = [&](int k_tile0, int stage) {
        int4* dst_a = sh_a[stage];
        int rem_k = (total_k_tiles - k_tile0) << 4;
        #pragma unroll
        for (int idx = tid; idx < 16 * A_COLS; idx += 128) {
            int m = idx / A_COLS, c = idx - m * A_COLS, cs = c ^ (m & 7);
            if (m < size_m && (c << 3) < rem_k) cp_async(dst_a + m * A_COLS + cs, (const int4*)(A + (size_t) m * size_k + (k_tile0 << 4)) + c);
            else dst_a[m * A_COLS + cs] = make_int4(0, 0, 0, 0);
        }
        int4* dst_b = sh_b[stage];
        int sub = total_k_tiles - k_tile0; if (sub > K_CHUNK) sub = K_CHUNK;
        #pragma unroll
        for (int idx = tid; idx < K_CHUNK * B_ROW_INT4; idx += 128) {
            int s = idx / B_ROW_INT4, j = idx - s * B_ROW_INT4;
            if (s < sub) cp_async(dst_b + idx, B_int4 + (size_t)(k_tile0 + s) * b_k_stride_int4 + j);
        }
        cp_async_fence();
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3), ld_c0 = lane_id >> 4;
    const int prev_lane = (lane_id + 31) & 31;
    FragC frag_c[FRAGS_N] = {}; FragC_h frag_c_h[FRAGS_N] = {};
    auto fold_h = [&]() {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n) {
            float2 f0 = __half22float2(frag_c_h[n][0]), f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y; frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    int k_fetch = 0;
    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (k_fetch < total_k_tiles) { issue_stage(k_fetch, st); k_fetch += K_CHUNK; }
        else cp_async_fence();
    }
    int stage_r = 0, stage_w = STAGES - 1, chunks = 0;
    for (int kc = 0; kc < total_k_tiles; kc += K_CHUNK) {
        if (k_fetch < total_k_tiles) { issue_stage(k_fetch, stage_w); k_fetch += K_CHUNK; }
        else cp_async_fence();
        cp_async_wait<STAGES - 1>();
        __syncthreads();
        const int4* ca = sh_a[stage_r];
        const uint32_t* cb = reinterpret_cast<const uint32_t*>(sh_b[stage_r]);
        int sub = total_k_tiles - kc; if (sub > K_CHUNK) sub = K_CHUNK;
        #pragma unroll
        for (int s = 0; s < K_CHUNK; ++s) {
            if (s >= sub) break;
            FragA fa; ldsm4(fa, ca + ld_r * A_COLS + (((s << 1) + ld_c0) ^ (ld_r & 7)));
            const uint32_t* tb = cb + (s * NTILES + warp_id * WNT) * TWORDS;
            #pragma unroll
            for (int w = 0; w < WNT; ++w) {
                const uint32_t* tw = tb + w * TWORDS;
                uint32_t b = tw[lane_id];
                uint32_t a = tw[prev_lane];
                FragB fb0, fb1;
                dq8_4bits_ab(a, b, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
        }
        __syncthreads();
        stage_r = (stage_r + 1 == STAGES) ? 0 : stage_r + 1;
        stage_w = (stage_w + 1 == STAGES) ? 0 : stage_w + 1;
        if ((++chunks & 3) == 0) fold_h();
    }
    fold_h();

    float* sh_f = reinterpret_cast<float*>(sh_b);
    const int r0 = lane_id >> 2, c0 = (lane_id & 3) << 1;
    const int lc = n0 + (lane_id << 2);
    float4 sc = load_h4_f4(svh + lc);
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n) {
            float* dst = sh_f + r0 * 128 + warp_id * 32 + n * 8 + c0;
            dst[0] = (pass == 0) ? frag_c[n][0] : frag_c[n][2];
            dst[1] = (pass == 0) ? frag_c[n][1] : frag_c[n][3];
        }
        __syncthreads();
        #pragma unroll
        for (int r = warp_id; r < 8; r += WARPS) {
            int m = pass * 8 + r;
            if (m < size_m) {
                float4 v = *(const float4*)(sh_f + r * 128 + (lane_id << 2));
                reg_had128_f4(v, lane_id);
                v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
                if constexpr (c_fp32)
                    *(float4*) (((float*) C) + (size_t) m * size_n + lc) = v;
                else
                    store_f4_h4(((half*) C) + (size_t) m * size_n + lc, v);
            }
        }
    }
}

// 6-bit ks=1 direct-epilogue kernel (W4T2, TILESIZE_N=128) for wide N (e.g. lm_head):
// Fuses Hadamard-128 + svh right into the GEMM epilogue using sh_a -> ZERO partials, ZERO reduce launch!
template <bool c_fp32>
__global__ __launch_bounds__(128, 2)
void reg_m16_gemm_6bit_direct_kernel
(
    const half* __restrict__ A,
    const uint32_t* __restrict__ B32,
    void* __restrict__ C,
    const half* __restrict__ svh,
    int size_m,
    int size_k,
    int size_n
)
{
    constexpr int TWORDS = 48;
    constexpr int WARPS = 4;
    constexpr int WNT = 2;
    constexpr int TILESIZE_N = 128;
    constexpr int FRAGS_N = 4;
    __shared__ half sh_a[2][16 * 64]; // 4 KB

    const int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
    const int tile_n = blockIdx.x, n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;
    const int total_k_tiles = size_k >> 4;

    const int is_even = ((lane_id & 1) == 0);
    const int kk = lane_id >> 1;
    const int i0 = is_even ? ((3 * kk + 47) % 48) : ((3 * kk + 49) % 48);
    const int i1 = (i0 + 1 == 48) ? 0 : (i0 + 1);
    const int i2 = (i1 + 1 == 48) ? 0 : (i1 + 1);

    const size_t b_k_stride = (size_t) (size_n >> 4) * TWORDS;
    const uint32_t* bp_base = B32 + (size_t) (tile_n * 8 + warp_id * 2) * TWORDS + lane_id;

    auto load_a = [&](int k0, int buf) {
        int4* dst = (int4*) sh_a[buf];
        int rem_k = (total_k_tiles - k0) << 4;
        for (int idx = tid; idx < 128; idx += 128) {
            int m = idx >> 3, c = idx & 7, cs = c ^ (m & 7);
            if (m < size_m && (c << 3) < rem_k) cp_async(dst + m * 8 + cs, (const int4*)(A + m * size_k + (k0 << 4)) + c);
            else dst[m * 8 + cs] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };
    auto ld_b = [&](int kt, uint32_t (&r0)[WNT], uint32_t (&r1)[WNT]) {
        const uint32_t* p = bp_base + (size_t) kt * b_k_stride;
        #pragma unroll
        for (int w = 0; w < WNT; ++w) {
            r0[w] = __ldcs(p + w * TWORDS);
            r1[w] = (lane_id < 16) ? __ldcs(p + w * TWORDS + 32) : 0u;
        }
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3), ld_c0 = lane_id >> 4;
    FragC frag_c[FRAGS_N] = {}; FragC_h frag_c_h[FRAGS_N] = {};
    auto fold_h = [&]() {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n) {
            float2 f0 = __half22float2(frag_c_h[n][0]), f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y; frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    load_a(0, 0);
    uint32_t b0_c[WNT], b1_c[WNT], b0_n[WNT], b1_n[WNT];
    ld_b(0, b0_c, b1_c);
    int abuf = 0, chunks = 0;
    for (int kc = 0; kc < total_k_tiles; kc += 4) {
        if (kc + 4 < total_k_tiles) load_a(kc + 4, abuf ^ 1); else cp_async_fence();
        cp_async_wait<1>(); __syncthreads();
        const int4* ca = (const int4*) sh_a[abuf];
        int sub = (kc + 4 < total_k_tiles) ? 4 : (total_k_tiles - kc);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s >= sub) break;
            if (kc + s + 1 < total_k_tiles) ld_b(kc + s + 1, b0_n, b1_n);
            FragA fa; ldsm4(fa, ca + ld_r * 8 + (((s << 1) + ld_c0) ^ (ld_r & 7)));
            #pragma unroll
            for (int w = 0; w < WNT; ++w) {
                FragB fb0, fb1;
                dq8_6bits_reg(b0_c[w], b1_c[w], i0, i1, i2, is_even, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
            #pragma unroll
            for (int w = 0; w < WNT; ++w) { b0_c[w] = b0_n[w]; b1_c[w] = b1_n[w]; }
        }
        __syncthreads(); abuf ^= 1;
        if ((++chunks & 3) == 0) fold_h();
    }
    fold_h();

    float* sh_f = (float*) sh_a;
    const int r0 = lane_id >> 2, c0 = (lane_id & 3) << 1;
    const int lc = n0 + (lane_id << 2);
    float4 sc = load_h4_f4(svh + lc);
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n) {
            float* dst = sh_f + r0 * 128 + warp_id * 32 + n * 8 + c0;
            dst[0] = (pass == 0) ? frag_c[n][0] : frag_c[n][2];
            dst[1] = (pass == 0) ? frag_c[n][1] : frag_c[n][3];
        }
        __syncthreads();
        #pragma unroll
        for (int r = warp_id; r < 8; r += WARPS) {
            int m = pass * 8 + r;
            if (m < size_m) {
                float4 v = *(const float4*)(sh_f + r * 128 + (lane_id << 2));
                reg_had128_f4(v, lane_id);
                v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
                if constexpr (c_fp32)
                    *(float4*) (((float*) C) + (size_t) m * size_n + lc) = v;
                else
                    store_f4_h4(((half*) C) + (size_t) m * size_n + lc, v);
            }
        }
    }
}

template <bool c_fp32>
__global__ void reg_m16_reduce_had_out_kernel
(
    const float* __restrict__ partials,
    void* __restrict__ C,
    const half* __restrict__ svh,
    int size_m,
    int size_n,
    int ksplit
)
{
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int nb128 = size_n >> 7;
    if (w >= size_m * nb128) return;
    int m = w / nb128;
    int col = (w % nb128) << 7;
    int lane = threadIdx.x & 31;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int ks = 0; ks < ksplit; ++ks)
    {
        const float4 v = *(const float4*) (partials + ((size_t) ks * size_m + m) * size_n + col + (lane << 2));
        acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
    }

    float4 v = make_float4(acc0, acc1, acc2, acc3);
    reg_had128_f4(v, lane);
    float4 sc = load_h4_f4(svh + col + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
    if constexpr (c_fp32)
        *(float4*) (((float*) C) + m * size_n + col + (lane << 2)) = v;
    else
        store_f4_h4(((half*) C) + m * size_n + col + (lane << 2), v);
}

// Pick ksplit near target_blocks / total_nb, preferring an exact divisor of (total_k_tiles / 4)
// so every K-split runs an exact multiple of KSTEP=4 with balanced wave work.
static int pick_ksplit(int total_nb, int total_k_tiles, int target_blocks, int max_ks_ws, int max_ks_cap)
{
    int max_ks_k = MAX(1, total_k_tiles / 16);
    int max_ks = MIN(max_ks_cap, MIN(max_ks_ws, max_ks_k));
    if (max_ks < 1 || max_ks_ws < 1) return 0;
    int raw = MAX(1, MIN(max_ks, (target_blocks + total_nb / 2) / total_nb));
    int k_chunks = total_k_tiles >> 2;
    if (k_chunks > 0)
    {
        if ((k_chunks % raw) == 0) return raw;
        for (int delta = 1; delta <= 2; ++delta)
        {
            if (raw - delta >= 1 && (k_chunks % (raw - delta)) == 0) return raw - delta;
            if (raw + delta <= max_ks && (k_chunks % (raw + delta)) == 0) return raw + delta;
        }
    }
    return raw;
}

} // namespace

bool exl3_gemm_reg_m16_enabled()
{
    return reg_m16_mode() != 0;
}

bool exl3_gemm_reg_m16_try_launch
(
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int size_m,
    int size_k,
    int size_n,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    int device,
    int cc,
    int num_sms,
    cudaStream_t stream,
    Graph* graph
)
{
    if (!exl3_gemm_reg_m16_enabled()) return false;
    if (cc < CC_AMPERE) return false;
    if (cb != 2) return false;
    if (size_m < 3 || size_m > 16) return false;
    if (!suh_ptr || !A_had_ptr || !svh_ptr) return false;
    if ((size_k & 127) != 0 || (size_n & 127) != 0) return false;

    // Fast path for 4-bit / 6-bit wide N (e.g. lm_head): ks=1 with direct in-epilogue Hadamard-128 (zero partials!)
    if (!half_k && (K == 4 || K == 6) && size_n >= 32768)
    {
        int in_warps = size_m * (size_k >> 7);
        reg_m16_had_in_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(A_ptr, A_had_ptr, suh_ptr, size_m, size_k);
        if (graph)
        {
            void* fn = (void*) reg_m16_had_in_kernel;
            graph->record_param(fn, GP_gemm_A, 0);
            graph->record_param(fn, GP_gemm_A_had, 1);
            graph->record_param(fn, GP_gemm_B_suh, 2);
            graph->record_param(fn, GP_end, 0);
        }
        int nb128 = size_n >> 7;
        void* gemm_fn = nullptr;
        if (K == 4)
        {
            if (c_fp32)
            {
                reg_m16_gemm_4bit_direct_kernel<true><<<nb128, 128, 0, stream>>>(
                    A_had_ptr, (const uint32_t*) B_ptr, C_ptr, svh_ptr, size_m, size_k, size_n
                );
                gemm_fn = (void*) reg_m16_gemm_4bit_direct_kernel<true>;
            }
            else
            {
                reg_m16_gemm_4bit_direct_kernel<false><<<nb128, 128, 0, stream>>>(
                    A_had_ptr, (const uint32_t*) B_ptr, C_ptr, svh_ptr, size_m, size_k, size_n
                );
                gemm_fn = (void*) reg_m16_gemm_4bit_direct_kernel<false>;
            }
        }
        else if (c_fp32)
        {
            reg_m16_gemm_6bit_direct_kernel<true><<<nb128, 128, 0, stream>>>(
                A_had_ptr, (const uint32_t*) B_ptr, C_ptr, svh_ptr, size_m, size_k, size_n
            );
            gemm_fn = (void*) reg_m16_gemm_6bit_direct_kernel<true>;
        }
        else
        {
            reg_m16_gemm_6bit_direct_kernel<false><<<nb128, 128, 0, stream>>>(
                A_had_ptr, (const uint32_t*) B_ptr, C_ptr, svh_ptr, size_m, size_k, size_n
            );
            gemm_fn = (void*) reg_m16_gemm_6bit_direct_kernel<false>;
        }
        if (graph)
        {
            graph->record_param(gemm_fn, GP_gemm_A_had, 0);
            graph->record_param(gemm_fn, GP_gemm_B_trellis, 1);
            graph->record_param(gemm_fn, GP_gemm_C, 2);
            graph->record_param(gemm_fn, GP_gemm_B_svh, 3);
            graph->record_param(gemm_fn, GP_end, 0);
        }
        return true;
    }

    const bool supported_rate = (!half_k && (K == 3 || K == 4)) || (half_k && (K == 2 || K == 3));
    if (!supported_rate) return false;

    // Pick wave-tuned (WARPS, WNT) tile config:
    // - Wide N (>= 20480, e.g. gate_up) -> W4T4 (TILESIZE_N=256)
    // - Medium/small N -> W2T4 (TILESIZE_N=128) for both K=4 and K=3
    const bool is_25bpw_smem = (half_k && K == 2 && (((uintptr_t) B_ptr & 15) == 0));
    const bool is_30bpw_smem = (!half_k && K == 3 && (((uintptr_t) B_ptr & 15) == 0));
    const bool is_smem = is_25bpw_smem || is_30bpw_smem;
    const bool use_w4t4 = (size_n >= 20480 && (size_n & 255) == 0);
    const bool use_w4t2 = false;
    const int tilesize_n = use_w4t4 ? 256 : 128;
    const int warps = (use_w4t4 || is_smem) ? 4 : 2;
    const int nb = size_n / tilesize_n;
    const int total_k_tiles = size_k >> 4;

    const int target_blocks = is_25bpw_smem
        ? (use_w4t4 ? (6 * num_sms) : (total_k_tiles >= 768 ? (12 * num_sms) : (8 * num_sms)))
        : (is_30bpw_smem
            ? (use_w4t4 ? (6 * num_sms) : (total_k_tiles >= 1600 ? (16 * num_sms) : (8 * num_sms)))
            : (use_w4t4 ? ((38 * num_sms) / 10) : (total_k_tiles >= 768 ? ((75 * num_sms) / 10) : (5 * num_sms))));
    int max_ks_ws = (int) (REG_M16_WS_FLOATS / ((size_t) size_m * size_n));
    int ksplit = pick_ksplit(nb, total_k_tiles, target_blocks, max_ks_ws, 16);
    if (ksplit < 1) return false;

    float* partials = get_reg_m16_ws(device, (size_t) ksplit * size_m * size_n);
    if (!partials) return false;

    // 1. Input Hadamard
    int in_warps = size_m * (size_k >> 7);
    reg_m16_had_in_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(A_ptr, A_had_ptr, suh_ptr, size_m, size_k);
    if (graph)
    {
        void* fn = (void*) reg_m16_had_in_kernel;
        graph->record_param(fn, GP_gemm_A, 0);
        graph->record_param(fn, GP_gemm_A_had, 1);
        graph->record_param(fn, GP_gemm_B_suh, 2);
        graph->record_param(fn, GP_end, 0);
    }

    // 2. Register-staged / SMEM-staged GEMM
    const uint32_t* B32 = (const uint32_t*) B_ptr;
    dim3 grid(nb, ksplit);
    int threads = warps * 32;
    void* gemm_fn = nullptr;
    if (K == 4)
    {
        if (use_w4t4)
        {
            reg_m16_gemm_kernel<4, 4, 4, 2><<<grid, threads, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
            gemm_fn = (void*) reg_m16_gemm_kernel<4, 4, 4, 2>;
        }
        else
        {
            reg_m16_gemm_kernel<4, 2, 4, 4><<<grid, threads, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
            gemm_fn = (void*) reg_m16_gemm_kernel<4, 2, 4, 4>;
        }
    }
    else if (half_k && K == 2)
    {
        if (is_25bpw_smem)
        {
            if (use_w4t4)
            {
                reg_m16_gemm_25bpw_smem_kernel<4, 4, 2, 4><<<grid, 128, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
                gemm_fn = (void*) reg_m16_gemm_25bpw_smem_kernel<4, 4, 2, 4>;
            }
            else if (total_k_tiles >= 768)
            {
                reg_m16_gemm_25bpw_smem_kernel<4, 2, 4, 6><<<grid, 128, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
                gemm_fn = (void*) reg_m16_gemm_25bpw_smem_kernel<4, 2, 4, 6>;
            }
            else
            {
                reg_m16_gemm_25bpw_smem_kernel<4, 2, 3, 8><<<grid, 128, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
                gemm_fn = (void*) reg_m16_gemm_25bpw_smem_kernel<4, 2, 3, 8>;
            }
        }
        else if (use_w4t4)
        {
            reg_m16_gemm_kernel<2, 4, 4, 2, true><<<grid, threads, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
            gemm_fn = (void*) reg_m16_gemm_kernel<2, 4, 4, 2, true>;
        }
        else
        {
            reg_m16_gemm_kernel<2, 2, 4, 4, true><<<grid, threads, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
            gemm_fn = (void*) reg_m16_gemm_kernel<2, 2, 4, 4, true>;
        }
    }
    else if (half_k && K == 3)
    {
        if (use_w4t4)
        {
            reg_m16_gemm_kernel<3, 4, 4, 2, true><<<grid, threads, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
            gemm_fn = (void*) reg_m16_gemm_kernel<3, 4, 4, 2, true>;
        }
        else
        {
            reg_m16_gemm_kernel<3, 2, 4, 4, true><<<grid, threads, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
            gemm_fn = (void*) reg_m16_gemm_kernel<3, 2, 4, 4, true>;
        }
    }
    else // K == 3, !half_k
    {
        if (is_30bpw_smem)
        {
            if (use_w4t4)
            {
                reg_m16_gemm_30bpw_smem_kernel<4, 4, 2, 4><<<grid, 128, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
                gemm_fn = (void*) reg_m16_gemm_30bpw_smem_kernel<4, 4, 2, 4>;
            }
            else
            {
                reg_m16_gemm_30bpw_smem_kernel<4, 2, 3, 6><<<grid, 128, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
                gemm_fn = (void*) reg_m16_gemm_30bpw_smem_kernel<4, 2, 3, 6>;
            }
        }
        else if (use_w4t4)
        {
            reg_m16_gemm_kernel<3, 4, 4, 2><<<grid, threads, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
            gemm_fn = (void*) reg_m16_gemm_kernel<3, 4, 4, 2>;
        }
        else if (use_w4t2)
        {
            reg_m16_gemm_kernel<3, 4, 2, 4><<<grid, threads, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
            gemm_fn = (void*) reg_m16_gemm_kernel<3, 4, 2, 4>;
        }
        else
        {
            reg_m16_gemm_kernel<3, 2, 4, 4><<<grid, threads, 0, stream>>>(A_had_ptr, B32, partials, size_m, size_k, size_n, ksplit);
            gemm_fn = (void*) reg_m16_gemm_kernel<3, 2, 4, 4>;
        }
    }
    if (graph)
    {
        graph->record_param(gemm_fn, GP_gemm_A_had, 0);
        graph->record_param(gemm_fn, GP_gemm_B_trellis, 1);
        graph->record_param(gemm_fn, GP_end, 0);
    }

    // 3. Reduce partials + output Hadamard 128 + svh
    int out_warps = size_m * (size_n >> 7);
    void* red_fn = nullptr;
    if (c_fp32)
    {
        reg_m16_reduce_had_out_kernel<true><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, C_ptr, svh_ptr, size_m, size_n, ksplit);
        red_fn = (void*) reg_m16_reduce_had_out_kernel<true>;
    }
    else
    {
        reg_m16_reduce_had_out_kernel<false><<<(out_warps + 7) / 8, 256, 0, stream>>>(partials, C_ptr, svh_ptr, size_m, size_n, ksplit);
        red_fn = (void*) reg_m16_reduce_had_out_kernel<false>;
    }
    if (graph)
    {
        graph->record_param(red_fn, GP_gemm_C, 1);
        graph->record_param(red_fn, GP_gemm_B_svh, 2);
        graph->record_param(red_fn, GP_end, 0);
    }

    return true;
}

// =================================================================================================
// Multi-matrix (exl3_mgemm) register-staged warp-shuffle M<=16 kernels (gate+up, q+g, k+v, etc.)
// =================================================================================================
namespace {

__global__ void reg_m16_mgemm_had_in_kernel
(
    const half* __restrict__ A,
    half* __restrict__ A_had,
    const half** __restrict__ suh_list,
    int size_m,
    int size_k
)
{
    int j = blockIdx.y;
    const half* suh = suh_list[j];
    half* dst_had = A_had + (size_t) j * size_m * size_k;
    int blocks_k = size_k >> 7;
    int total_warps = size_m * blocks_k;
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= total_warps) return;
    int m = w / blocks_k;
    int k0 = (w % blocks_k) << 7;
    int lane = threadIdx.x & 31;
    float4 v = load_h4_f4(A + m * size_k + k0 + (lane << 2));
    float4 sc = load_h4_f4(suh + k0 + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
    reg_had128_f4(v, lane);
    store_f4_h4(dst_had + m * size_k + k0 + (lane << 2), v);
}

template <int bits, int WARPS, int WNT, int MIN_CTA, bool half_k = false>
__global__ __launch_bounds__(WARPS * 32, MIN_CTA)
void reg_m16_mgemm_kernel
(
    const half* __restrict__ A_had,
    const uint16_t** __restrict__ B_list,
    float* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = half_k ? (4 * (2 * bits + 1)) : (8 * bits);
    constexpr int TILESIZE_N = WARPS * WNT * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = KSTEP * 2;
    constexpr int A_SWIZ_MASK = A_COLS - 1;

    __shared__ half sh_a[2][16 * (KSTEP * 16)];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int mat_j = blockIdx.z;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const half* A = A_had + (size_t) mat_j * size_m * size_k;
    const uint32_t* B32 = (const uint32_t*) B_list[mat_j];

    int src_a = 0, src_b = 0, s0 = 0;
    int lo7 = 0, hi7 = 0, s7 = 0, lo3 = 0, hi3 = 0, s3 = 0;
    if constexpr (!half_k && bits == 3)
    {
        const int t_offset = lane_id << 3;
        const int b1 = (t_offset + 257) * 3;
        const int b0 = b1 - 16;
        const int b2 = b1 + 21;
        src_a = (b0 >> 5) >= 24 ? (b0 >> 5) - 24 : (b0 >> 5);
        src_b = ((b2 - 1) >> 5) >= 24 ? ((b2 - 1) >> 5) - 24 : ((b2 - 1) >> 5);
        s0 = (-b2) & 31;
    }
    else if constexpr (half_k && bits == 2)
    {
        const int e7 = ((lane_id << 2) + 4) * 5 + 640;
        const int e3 = e7 - 10;
        int l7 = (e7 - 24) >> 5, h7 = (e7 - 1) >> 5;
        lo7 = l7 >= 20 ? l7 - 20 : l7;
        hi7 = h7 >= 20 ? h7 - 20 : h7;
        s7 = (-e7) & 31;
        int l3 = (e3 - 24) >> 5, h3 = (e3 - 1) >> 5;
        lo3 = l3 >= 20 ? l3 - 20 : l3;
        hi3 = h3 >= 20 ? h3 - 20 : h3;
        s3 = (-e3) & 31;
    }
    else if constexpr (half_k && bits == 3)
    {
        const int e7 = ((lane_id << 2) + 4) * 7 + 896;
        const int e3 = e7 - 14;
        int l7 = (e7 - 27) >> 5, h7 = (e7 - 1) >> 5;
        lo7 = l7 >= 28 ? l7 - 28 : l7;
        hi7 = h7 >= 28 ? h7 - 28 : h7;
        s7 = (-e7) & 31;
        int l3 = (e3 - 27) >> 5, h3 = (e3 - 1) >> 5;
        lo3 = l3 >= 28 ? l3 - 28 : l3;
        hi3 = h3 >= 28 ? h3 - 28 : h3;
        s3 = (-e3) & 31;
    }

    const int ntiles_full = size_n >> 4;
    const size_t b_k_stride = (size_t) ntiles_full * TWORDS;
    const int warp_nt0 = tile_n * (WARPS * WNT) + warp_id * WNT;
    const uint32_t* bp_base = B32 + (size_t) warp_nt0 * TWORDS + lane_id;

    auto load_a_chunk = [&] (int k_tile0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        constexpr int n_int4 = 16 * A_COLS;
        int rem_k = (k_end - k_tile0) << 4;
        for (int idx = tid; idx < n_int4; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & A_SWIZ_MASK;
            int c_swiz = c ^ (m & A_SWIZ_MASK);
            if (m < size_m && (c << 3) < rem_k)
            {
                cp_async(dst + m * A_COLS + c_swiz, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            }
            else
            {
                dst[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
            }
        }
        cp_async_fence();
    };

    auto ld_b_tile = [&] (int k_tile, uint32_t (&reg)[WNT])
    {
        const uint32_t* p = bp_base + (size_t) k_tile * b_k_stride;
        #pragma unroll
        for (int w = 0; w < WNT; ++w)
        {
            if constexpr (TWORDS < 32) reg[w] = (lane_id < TWORDS) ? __ldcs(p + w * TWORDS) : 0u;
            else                       reg[w] = __ldcs(p + w * TWORDS);
        }
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    load_a_chunk(k_beg, 0);
    uint32_t b_cur[WNT], b_nxt[WNT];
    ld_b_tile(k_beg, b_cur);

    int abuf = 0;
    int chunks_done = 0;
    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        int next_kc = kc + KSTEP;
        if (next_kc < k_end) load_a_chunk(next_kc, abuf ^ 1);
        else cp_async_fence();
        cp_async_wait<1>();
        __syncthreads();

        const int4* cur_a4 = (const int4*) sh_a[abuf];
        int sub_end = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);

        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub_end) break;
            int k_cur = kc + s;
            if (k_cur + 1 < k_end) ld_b_tile(k_cur + 1, b_nxt);

            int c = (s << 1) + ld_c0;
            int c_swiz = c ^ (ld_r & A_SWIZ_MASK);
            FragA fa;
            ldsm4(fa, cur_a4 + ld_r * A_COLS + c_swiz);

            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                FragB fb0, fb1;
                if constexpr (half_k && bits == 2)       dq8_25bits_reg(b_cur[w], lo7, hi7, s7, lo3, hi3, s3, fb0, fb1);
                else if constexpr (half_k && bits == 3)  dq8_35bits_reg(b_cur[w], lo7, hi7, s7, lo3, hi3, s3, fb0, fb1);
                else if constexpr (!half_k && bits == 3) dq8_3bits_reg(b_cur[w], src_a, src_b, s0, fb0, fb1);
                else                                     dq8_4bits_reg(b_cur[w], lane_id, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
            #pragma unroll
            for (int w = 0; w < WNT; ++w) b_cur[w] = b_nxt[w];
        }
        __syncthreads();
        abuf ^= 1;
        chunks_done++;
        if ((chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    float* pbase = partials + ((size_t) mat_j * ksplit + ks_id) * size_m * size_n;
    if (r0 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][0];
            dst[1] = frag_c[n][1];
        }
    }
    if (r1 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][2];
            dst[1] = frag_c[n][3];
        }
    }
}

template <bool c_fp32>
__global__ void reg_m16_mgemm_reduce_had_out_kernel
(
    const float* __restrict__ partials,
    void* __restrict__ C,
    const half** __restrict__ svh_list,
    int size_m,
    int size_n,
    int ksplit
)
{
    int mat_j = blockIdx.y;
    const half* svh = svh_list[mat_j];
    const float* p_mat = partials + (size_t) mat_j * ksplit * size_m * size_n;

    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int nb128 = size_n >> 7;
    if (w >= size_m * nb128) return;
    int m = w / nb128;
    int col = (w % nb128) << 7;
    int lane = threadIdx.x & 31;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int ks = 0; ks < ksplit; ++ks)
    {
        const float4 v = *(const float4*) (p_mat + ((size_t) ks * size_m + m) * size_n + col + (lane << 2));
        acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
    }

    float4 v = make_float4(acc0, acc1, acc2, acc3);
    reg_had128_f4(v, lane);
    float4 sc = load_h4_f4(svh + col + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
    if constexpr (c_fp32)
        *(float4*) (((float*) C) + ((size_t) mat_j * size_m + m) * size_n + col + (lane << 2)) = v;
    else
        store_f4_h4(((half*) C) + ((size_t) mat_j * size_m + m) * size_n + col + (lane << 2), v);
}

// =================================================================================================
// Fused GatedMLP (gate+up -> Hadamard -> SiLU*up -> down_suh -> Hadamard -> down) M<=16 pipeline!
// =================================================================================================

__global__ void reg_m16_mlp_had_in_gu_kernel
(
    const half* __restrict__ x,
    half* __restrict__ guh,
    const half* __restrict__ suh_g,
    const half* __restrict__ suh_u,
    int size_m,
    int hidden_size
)
{
    int blocks_k = hidden_size >> 7;
    int total_warps = size_m * blocks_k;
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= total_warps) return;
    int m = w / blocks_k;
    int k0 = (w % blocks_k) << 7;
    int lane = threadIdx.x & 31;
    int off = m * hidden_size + k0 + (lane << 2);

    // Read x ONCE for both gate and up!
    float4 xv = load_h4_f4(x + off);
    float4 sg = load_h4_f4(suh_g + k0 + (lane << 2));
    float4 su = load_h4_f4(suh_u + k0 + (lane << 2));

    float4 vg = make_float4(xv.x * sg.x, xv.y * sg.y, xv.z * sg.z, xv.w * sg.w);
    reg_had128_f4(vg, lane);
    store_f4_h4(guh + off, vg);

    float4 vu = make_float4(xv.x * su.x, xv.y * su.y, xv.z * su.z, xv.w * su.w);
    reg_had128_f4(vu, lane);
    store_f4_h4(guh + (size_t) size_m * hidden_size + off, vu);
}

template <int bits, int WARPS, int WNT, int MIN_CTA, bool half_k = false>
__global__ __launch_bounds__(WARPS * 32, MIN_CTA)
void reg_m16_mlp_gemm_gu_kernel
(
    const half* __restrict__ guh,
    const uint32_t* __restrict__ B_gate,
    const uint32_t* __restrict__ B_up,
    float* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = half_k ? (4 * (2 * bits + 1)) : (8 * bits);
    constexpr int TILESIZE_N = WARPS * WNT * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = KSTEP * 2;
    constexpr int A_SWIZ_MASK = A_COLS - 1;

    __shared__ half sh_a[2][16 * (KSTEP * 16)];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int mat_j = blockIdx.z; // 0 = gate, 1 = up
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const half* A = guh + (size_t) mat_j * size_m * size_k;
    const uint32_t* B32 = (mat_j == 0) ? B_gate : B_up;

    int src_a = 0, src_b = 0, s0 = 0;
    int lo7 = 0, hi7 = 0, s7 = 0, lo3 = 0, hi3 = 0, s3 = 0;
    if constexpr (!half_k && bits == 3)
    {
        const int t_offset = lane_id << 3;
        const int b1 = (t_offset + 257) * 3;
        const int b0 = b1 - 16;
        const int b2 = b1 + 21;
        src_a = (b0 >> 5) >= 24 ? (b0 >> 5) - 24 : (b0 >> 5);
        src_b = ((b2 - 1) >> 5) >= 24 ? ((b2 - 1) >> 5) - 24 : ((b2 - 1) >> 5);
        s0 = (-b2) & 31;
    }
    else if constexpr (half_k && bits == 2)
    {
        const int e7 = ((lane_id << 2) + 4) * 5 + 640;
        const int e3 = e7 - 10;
        int l7 = (e7 - 24) >> 5, h7 = (e7 - 1) >> 5;
        lo7 = l7 >= 20 ? l7 - 20 : l7;
        hi7 = h7 >= 20 ? h7 - 20 : h7;
        s7 = (-e7) & 31;
        int l3 = (e3 - 24) >> 5, h3 = (e3 - 1) >> 5;
        lo3 = l3 >= 20 ? l3 - 20 : l3;
        hi3 = h3 >= 20 ? h3 - 20 : h3;
        s3 = (-e3) & 31;
    }
    else if constexpr (half_k && bits == 3)
    {
        const int e7 = ((lane_id << 2) + 4) * 7 + 896;
        const int e3 = e7 - 14;
        int l7 = (e7 - 27) >> 5, h7 = (e7 - 1) >> 5;
        lo7 = l7 >= 28 ? l7 - 28 : l7;
        hi7 = h7 >= 28 ? h7 - 28 : h7;
        s7 = (-e7) & 31;
        int l3 = (e3 - 27) >> 5, h3 = (e3 - 1) >> 5;
        lo3 = l3 >= 28 ? l3 - 28 : l3;
        hi3 = h3 >= 28 ? h3 - 28 : h3;
        s3 = (-e3) & 31;
    }

    const int ntiles_full = size_n >> 4;
    const size_t b_k_stride = (size_t) ntiles_full * TWORDS;
    const int warp_nt0 = tile_n * (WARPS * WNT) + warp_id * WNT;
    const uint32_t* bp_base = B32 + (size_t) warp_nt0 * TWORDS + lane_id;

    auto load_a_chunk = [&] (int k_tile0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        constexpr int n_int4 = 16 * A_COLS;
        int rem_k = (k_end - k_tile0) << 4;
        for (int idx = tid; idx < n_int4; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & A_SWIZ_MASK;
            int c_swiz = c ^ (m & A_SWIZ_MASK);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst + m * A_COLS + c_swiz, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };

    auto ld_b_tile = [&] (int k_tile, uint32_t (&reg)[WNT])
    {
        const uint32_t* p = bp_base + (size_t) k_tile * b_k_stride;
        #pragma unroll
        for (int w = 0; w < WNT; ++w)
        {
            if constexpr (TWORDS < 32) reg[w] = (lane_id < TWORDS) ? __ldcs(p + w * TWORDS) : 0u;
            else                       reg[w] = __ldcs(p + w * TWORDS);
        }
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    load_a_chunk(k_beg, 0);
    uint32_t b_cur[WNT], b_nxt[WNT];
    ld_b_tile(k_beg, b_cur);

    int abuf = 0;
    int chunks_done = 0;
    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        int next_kc = kc + KSTEP;
        if (next_kc < k_end) load_a_chunk(next_kc, abuf ^ 1);
        else cp_async_fence();
        cp_async_wait<1>();
        __syncthreads();

        const int4* cur_a4 = (const int4*) sh_a[abuf];
        int sub_end = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);

        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub_end) break;
            int k_cur = kc + s;
            if (k_cur + 1 < k_end) ld_b_tile(k_cur + 1, b_nxt);

            int c = (s << 1) + ld_c0;
            int c_swiz = c ^ (ld_r & A_SWIZ_MASK);
            FragA fa;
            ldsm4(fa, cur_a4 + ld_r * A_COLS + c_swiz);

            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                FragB fb0, fb1;
                if constexpr (half_k && bits == 2)       dq8_25bits_reg(b_cur[w], lo7, hi7, s7, lo3, hi3, s3, fb0, fb1);
                else if constexpr (half_k && bits == 3)  dq8_35bits_reg(b_cur[w], lo7, hi7, s7, lo3, hi3, s3, fb0, fb1);
                else if constexpr (!half_k && bits == 3) dq8_3bits_reg(b_cur[w], src_a, src_b, s0, fb0, fb1);
                else                                     dq8_4bits_reg(b_cur[w], lane_id, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
            #pragma unroll
            for (int w = 0; w < WNT; ++w) b_cur[w] = b_nxt[w];
        }
        __syncthreads();
        abuf ^= 1;
        chunks_done++;
        if ((chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    float* pbase = partials + ((size_t) mat_j * ksplit + ks_id) * size_m * size_n;
    if (r0 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][0];
            dst[1] = frag_c[n][1];
        }
    }
    if (r1 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][2];
            dst[1] = frag_c[n][3];
        }
    }
}

// cp.async.cg SMEM-staged 2.5 bpw fused gate+up GEMM (W4T4, S2, zero shuffles)
template <int WARPS, int WNT, int STAGES, int MIN_BLKS>
__global__ __launch_bounds__(WARPS * 32, MIN_BLKS)
void reg_m16_mlp_gemm_gu_25bpw_smem_kernel
(
    const half* __restrict__ guh,
    const uint32_t* __restrict__ B_gate,
    const uint32_t* __restrict__ B_up,
    float* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = 20;
    constexpr int KSTEP = 4;
    constexpr int NT_BLK = WARPS * WNT;
    constexpr int TILESIZE_N = NT_BLK * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int A_COLS = KSTEP * 2;
    constexpr int A_SWIZ_MASK = A_COLS - 1;
    constexpr int B_ROW_INT4 = NT_BLK * 5;

    __shared__ __align__(16) half sh_a[STAGES][16 * (KSTEP * 16)];
    __shared__ __align__(16) uint32_t sh_b[STAGES][KSTEP][NT_BLK * TWORDS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int mat_j = blockIdx.z; // 0 = gate, 1 = up
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const half* A = guh + (size_t) mat_j * size_m * size_k;
    const uint32_t* B32 = (mat_j == 0) ? B_gate : B_up;

    const int e7 = ((lane_id << 2) + 4) * 5 + 640;
    const int e3 = e7 - 10;
    int l3 = (e3 - 24) >> 5, h7 = (e7 - 1) >> 5;
    const int src_a = l3 >= 20 ? l3 - 20 : l3;
    const int src_b = h7 >= 20 ? h7 - 20 : h7;
    const int s0 = (-e7) & 31;

    const size_t b_k_stride_int4 = (size_t) (size_n >> 4) * 5;
    const int4* B_int4 = (const int4*) B32 + (size_t) tile_n * NT_BLK * 5;

    auto load_chunk = [&] (int k_tile0, int stage)
    {
        int4* dst_a = (int4*) sh_a[stage];
        constexpr int n_a_int4 = 16 * A_COLS;
        int rem_k = (k_end - k_tile0) << 4;
        #pragma unroll
        for (int idx = tid; idx < n_a_int4; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & A_SWIZ_MASK;
            int c_swiz = c ^ (m & A_SWIZ_MASK);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst_a + m * A_COLS + c_swiz, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst_a[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
        }
        int4* dst_b = (int4*) sh_b[stage];
        constexpr int n_b_int4 = KSTEP * B_ROW_INT4;
        int rem_kt = k_end - k_tile0;
        #pragma unroll
        for (int idx = tid; idx < n_b_int4; idx += WARPS * 32)
        {
            int s = idx / B_ROW_INT4;
            int j = idx - s * B_ROW_INT4;
            if (s < rem_kt)
                cp_async(dst_b + s * B_ROW_INT4 + j, B_int4 + (size_t) (k_tile0 + s) * b_k_stride_int4 + j);
        }
        cp_async_fence();
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
    {
        int kt = k_beg + st * KSTEP;
        if (kt < k_end) load_chunk(kt, st);
        else cp_async_fence();
    }

    int stage_r = 0;
    int stage_w = STAGES - 1;
    int chunks_done = 0;
    const int warp_b_off = warp_id * WNT * TWORDS;

    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        int next_kc = kc + (STAGES - 1) * KSTEP;
        if (next_kc < k_end) load_chunk(next_kc, stage_w);
        else cp_async_fence();

        cp_async_wait<STAGES - 1>();
        __syncthreads();

        const int4* cur_a4 = (const int4*) sh_a[stage_r];
        int sub_end = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);

        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub_end) break;
            int c = (s << 1) + ld_c0;
            int c_swiz = c ^ (ld_r & A_SWIZ_MASK);
            FragA fa;
            ldsm4(fa, cur_a4 + ld_r * A_COLS + c_swiz);

            const uint32_t* sb = sh_b[stage_r][s] + warp_b_off;
            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                uint32_t a = sb[w * TWORDS + src_a];
                uint32_t b = sb[w * TWORDS + src_b];
                FragB fb0, fb1;
                dq8_25bits_ab(a, b, s0, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
        }
        __syncthreads();
        stage_r = (stage_r + 1 == STAGES) ? 0 : stage_r + 1;
        stage_w = (stage_w + 1 == STAGES) ? 0 : stage_w + 1;
        chunks_done++;
        if ((chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    float* pbase = partials + ((size_t) mat_j * ksplit + ks_id) * size_m * size_n;
    if (r0 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][0];
            dst[1] = frag_c[n][1];
        }
    }
    if (r1 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][2];
            dst[1] = frag_c[n][3];
        }
    }
}

// cp.async.cg SMEM-staged 3.0 bpw fused gate+up GEMM (W4T4, S2, zero shuffles)
template <int WARPS, int WNT, int STAGES, int MIN_BLKS>
__global__ __launch_bounds__(WARPS * 32, MIN_BLKS)
void reg_m16_mlp_gemm_gu_30bpw_smem_kernel
(
    const half* __restrict__ guh,
    const uint32_t* __restrict__ B_gate,
    const uint32_t* __restrict__ B_up,
    float* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = 24;
    constexpr int KSTEP = 4;
    constexpr int NT_BLK = WARPS * WNT;
    constexpr int TILESIZE_N = NT_BLK * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int A_COLS = KSTEP * 2;
    constexpr int A_SWIZ_MASK = A_COLS - 1;
    constexpr int B_ROW_INT4 = NT_BLK * 6;

    __shared__ __align__(16) half sh_a[STAGES][16 * (KSTEP * 16)];
    __shared__ __align__(16) uint32_t sh_b[STAGES][KSTEP][NT_BLK * TWORDS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int mat_j = blockIdx.z; // 0 = gate, 1 = up
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const half* A = guh + (size_t) mat_j * size_m * size_k;
    const uint32_t* B32 = (mat_j == 0) ? B_gate : B_up;

    int bit_end = ((lane_id << 3) + 8) * 3 + 768;
    const int s0 = (-bit_end) & 31;
    int wa = (bit_end - 37) >> 5;
    int wb = (bit_end - 1) >> 5;
    const int src_a = wa >= 24 ? wa - 24 : wa;
    const int src_b = wb >= 24 ? wb - 24 : wb;

    const size_t b_k_stride_int4 = (size_t) (size_n >> 4) * 6;
    const int4* B_int4 = (const int4*) B32 + (size_t) tile_n * NT_BLK * 6;

    auto load_chunk = [&] (int k_tile0, int stage)
    {
        int4* dst_a = (int4*) sh_a[stage];
        constexpr int n_a_int4 = 16 * A_COLS;
        int rem_k = (k_end - k_tile0) << 4;
        #pragma unroll
        for (int idx = tid; idx < n_a_int4; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & A_SWIZ_MASK;
            int c_swiz = c ^ (m & A_SWIZ_MASK);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst_a + m * A_COLS + c_swiz, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst_a[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
        }
        int4* dst_b = (int4*) sh_b[stage];
        constexpr int n_b_int4 = KSTEP * B_ROW_INT4;
        int rem_kt = k_end - k_tile0;
        #pragma unroll
        for (int idx = tid; idx < n_b_int4; idx += WARPS * 32)
        {
            int s = idx / B_ROW_INT4;
            int j = idx - s * B_ROW_INT4;
            if (s < rem_kt)
                cp_async(dst_b + s * B_ROW_INT4 + j, B_int4 + (size_t) (k_tile0 + s) * b_k_stride_int4 + j);
        }
        cp_async_fence();
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
    {
        int kt = k_beg + st * KSTEP;
        if (kt < k_end) load_chunk(kt, st);
        else cp_async_fence();
    }

    int stage_r = 0;
    int stage_w = STAGES - 1;
    int chunks_done = 0;
    const int warp_b_off = warp_id * WNT * TWORDS;

    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        int next_kc = kc + (STAGES - 1) * KSTEP;
        if (next_kc < k_end) load_chunk(next_kc, stage_w);
        else cp_async_fence();

        cp_async_wait<STAGES - 1>();
        __syncthreads();

        const int4* cur_a4 = (const int4*) sh_a[stage_r];
        int sub_end = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);

        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub_end) break;
            int c = (s << 1) + ld_c0;
            int c_swiz = c ^ (ld_r & A_SWIZ_MASK);
            FragA fa;
            ldsm4(fa, cur_a4 + ld_r * A_COLS + c_swiz);

            const uint32_t* sb = sh_b[stage_r][s] + warp_b_off;
            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                uint32_t a = sb[w * TWORDS + src_a];
                uint32_t b = sb[w * TWORDS + src_b];
                FragB fb0, fb1;
                dq8_3bits_ab(a, b, s0, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
        }
        __syncthreads();
        stage_r = (stage_r + 1 == STAGES) ? 0 : stage_r + 1;
        stage_w = (stage_w + 1 == STAGES) ? 0 : stage_w + 1;
        chunks_done++;
        if ((chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    float* pbase = partials + ((size_t) mat_j * ksplit + ks_id) * size_m * size_n;
    if (r0 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][0];
            dst[1] = frag_c[n][1];
        }
    }
    if (r1 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][2];
            dst[1] = frag_c[n][3];
        }
    }
}

// FUSED: reduce(gate) -> had128 -> svh_g  +  reduce(up) -> had128 -> svh_u  ->  silu(g)*u  ->  suh_down -> had128 -> down_xh!
// Eliminates g2, u2, a DRAM writes/reads AND 3 kernel launches per layer!
__global__ void reg_m16_mlp_bridge_silu_kernel
(
    const float* __restrict__ partials,
    const half* __restrict__ svh_g,
    const half* __restrict__ svh_u,
    const half* __restrict__ suh_d,
    half* __restrict__ down_xh,
    int size_m,
    int interm_size,
    int ksplit
)
{
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int nb128 = interm_size >> 7;
    if (w >= size_m * nb128) return;
    int m = w / nb128;
    int col = (w % nb128) << 7;
    int lane = threadIdx.x & 31;
    int lane_col = col + (lane << 2);

    const float* pg = partials;
    const float* pu = partials + (size_t) ksplit * size_m * interm_size;

    float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 u = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ks = 0; ks < ksplit; ++ks)
    {
        size_t off = ((size_t) ks * size_m + m) * interm_size + lane_col;
        float4 vg = *(const float4*) (pg + off);
        float4 vu = *(const float4*) (pu + off);
        g.x += vg.x; g.y += vg.y; g.z += vg.z; g.w += vg.w;
        u.x += vu.x; u.y += vu.y; u.z += vu.z; u.w += vu.w;
    }

    reg_had128_f4(g, lane);
    float4 sg = load_h4_f4(svh_g + lane_col);
    g.x *= sg.x; g.y *= sg.y; g.z *= sg.z; g.w *= sg.w;

    reg_had128_f4(u, lane);
    float4 su = load_h4_f4(svh_u + lane_col);
    u.x *= su.x; u.y *= su.y; u.z *= su.z; u.w *= su.w;

    // SiLU(g) * u (round to fp16 matching unfused silu_mul->fp16 path? FP32 is even cleaner & higher precision!)
    float4 a;
    a.x = (g.x / (1.0f + __expf(-g.x))) * u.x;
    a.y = (g.y / (1.0f + __expf(-g.y))) * u.y;
    a.z = (g.z / (1.0f + __expf(-g.z))) * u.z;
    a.w = (g.w / (1.0f + __expf(-g.w))) * u.w;

    // Immediately apply down->suh and input Hadamard 128 into down_xh!
    float4 sd = load_h4_f4(suh_d + lane_col);
    a.x *= sd.x; a.y *= sd.y; a.z *= sd.z; a.w *= sd.w;
    reg_had128_f4(a, lane);
    store_f4_h4(down_xh + m * interm_size + lane_col, a);
}

} // namespace

bool exl3_mlp_reg_m16_try_launch
(
    const half* x_ptr,
    const uint16_t* B_gate,
    const half* suh_gate,
    const half* svh_gate,
    const uint16_t* B_up,
    const half* suh_up,
    const half* svh_up,
    const uint16_t* B_down,
    const half* suh_down,
    const half* svh_down,
    half* guh_ptr,
    half* down_xh_ptr,
    void* d_ptr,
    int size_m,
    int hidden_size,
    int interm_size,
    int K_gate,
    bool half_gate,
    int K_up,
    bool half_up,
    int K_down,
    bool half_down,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    if (!exl3_gemm_reg_m16_enabled()) return false;
    int cc = DevCtx::instance().get_cc(device);
    if (cc < CC_AMPERE) return false;
    if (size_m < 3 || size_m > 16) return false;
    auto rate_ok = [](int K, bool hk) { return (!hk && (K == 3 || K == 4)) || (hk && (K == 2 || K == 3)); };
    if (K_gate != K_up || half_gate != half_up || !rate_ok(K_gate, half_gate) || !rate_ok(K_down, half_down)) return false;
    if ((hidden_size & 127) != 0 || (interm_size & 255) != 0) return false;

    int num_sms = DevCtx::instance().get_num_sms(device);

    // Stage A: gate+up fused W4T4 (TILESIZE_N = 256)
    const bool gu_25_smem = (half_gate && K_gate == 2 && (((uintptr_t) B_gate & 15) == 0) && (((uintptr_t) B_up & 15) == 0));
    const bool gu_30_smem = (!half_gate && K_gate == 3 && (((uintptr_t) B_gate & 15) == 0) && (((uintptr_t) B_up & 15) == 0));
    const int nb_gu = interm_size / 256;
    const int total_nb_gu = nb_gu * 2;
    int max_ks_gu_ws = (int) (REG_M16_WS_FLOATS / ((size_t) 2 * size_m * interm_size));
    int target_gu = (gu_25_smem || gu_30_smem) ? (6 * num_sms) : ((38 * num_sms) / 10);
    int ks_gu = pick_ksplit(total_nb_gu, hidden_size >> 4, target_gu, max_ks_gu_ws, 16);
    if (ks_gu < 1) return false;

    // Stage B: down (TILESIZE_N = 128)
    const bool down_25_smem = (half_down && K_down == 2 && (((uintptr_t) B_down & 15) == 0));
    const bool down_30_smem = (!half_down && K_down == 3 && (((uintptr_t) B_down & 15) == 0));
    const int nb_d = hidden_size / 128;
    const int total_k_d = interm_size >> 4;
    int max_ks_d_ws = (int) (REG_M16_WS_FLOATS / ((size_t) size_m * hidden_size));
    int target_d = down_25_smem
        ? ((total_k_d >= 768) ? (12 * num_sms) : (8 * num_sms))
        : (down_30_smem
            ? (8 * num_sms)
            : ((total_k_d >= 768) ? ((75 * num_sms) / 10) : (5 * num_sms)));
    int ks_d = pick_ksplit(nb_d, total_k_d, target_d, max_ks_d_ws, 16);
    if (ks_d < 1) return false;

    size_t need_ws = MAX((size_t) 2 * ks_gu * size_m * interm_size, (size_t) ks_d * size_m * hidden_size);
    float* partials = get_reg_m16_ws(device, need_ws);
    if (!partials) return false;

    // 1. Input Hadamard for gate & up together (reads x once!)
    int in_warps = size_m * (hidden_size >> 7);
    reg_m16_mlp_had_in_gu_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
        x_ptr, guh_ptr, suh_gate, suh_up, size_m, hidden_size
    );
    if (graph)
    {
        void* fn = (void*) reg_m16_mlp_had_in_gu_kernel;
        graph->record_param(fn, GP_gemm_A, 0);
        graph->record_param(fn, GP_end, 0);
    }

    // 2. Fused gate+up W4T4 GEMM
    dim3 grid_gu(nb_gu, ks_gu, 2);
    if (gu_25_smem)
        reg_m16_mlp_gemm_gu_25bpw_smem_kernel<4, 4, 2, 4><<<grid_gu, 128, 0, stream>>>(
            guh_ptr, (const uint32_t*) B_gate, (const uint32_t*) B_up, partials, size_m, hidden_size, interm_size, ks_gu
        );
    else if (gu_30_smem)
        reg_m16_mlp_gemm_gu_30bpw_smem_kernel<4, 4, 2, 4><<<grid_gu, 128, 0, stream>>>(
            guh_ptr, (const uint32_t*) B_gate, (const uint32_t*) B_up, partials, size_m, hidden_size, interm_size, ks_gu
        );
    else if (half_gate && K_gate == 2)
        reg_m16_mlp_gemm_gu_kernel<2, 4, 4, 2, true><<<grid_gu, 128, 0, stream>>>(
            guh_ptr, (const uint32_t*) B_gate, (const uint32_t*) B_up, partials, size_m, hidden_size, interm_size, ks_gu
        );
    else if (half_gate && K_gate == 3)
        reg_m16_mlp_gemm_gu_kernel<3, 4, 4, 2, true><<<grid_gu, 128, 0, stream>>>(
            guh_ptr, (const uint32_t*) B_gate, (const uint32_t*) B_up, partials, size_m, hidden_size, interm_size, ks_gu
        );
    else if (K_gate == 4)
        reg_m16_mlp_gemm_gu_kernel<4, 4, 4, 2, false><<<grid_gu, 128, 0, stream>>>(
            guh_ptr, (const uint32_t*) B_gate, (const uint32_t*) B_up, partials, size_m, hidden_size, interm_size, ks_gu
        );
    else
        reg_m16_mlp_gemm_gu_kernel<3, 4, 4, 2, false><<<grid_gu, 128, 0, stream>>>(
            guh_ptr, (const uint32_t*) B_gate, (const uint32_t*) B_up, partials, size_m, hidden_size, interm_size, ks_gu
        );

    // 3. Fused bridge: reduce_had(gate) + reduce_had(up) + silu_mul + down_suh + had_in(down) -> down_xh!
    int mid_warps = size_m * (interm_size >> 7);
    reg_m16_mlp_bridge_silu_kernel<<<(mid_warps + 7) / 8, 256, 0, stream>>>(
        partials, svh_gate, svh_up, suh_down, down_xh_ptr, size_m, interm_size, ks_gu
    );

    // 4. Down GEMM directly on down_xh
    dim3 grid_d(nb_d, ks_d);
    if (down_25_smem)
    {
        if (total_k_d >= 768)
            reg_m16_gemm_25bpw_smem_kernel<4, 2, 4, 6><<<grid_d, 128, 0, stream>>>(
                down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d
            );
        else
            reg_m16_gemm_25bpw_smem_kernel<4, 2, 3, 8><<<grid_d, 128, 0, stream>>>(
                down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d
            );
    }
    else if (down_30_smem)
    {
        reg_m16_gemm_30bpw_smem_kernel<4, 2, 3, 6><<<grid_d, 128, 0, stream>>>(
            down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d
        );
    }
    else if (half_down && K_down == 2)
        reg_m16_gemm_kernel<2, 2, 4, 4, true><<<grid_d, 64, 0, stream>>>(
            down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d
        );
    else if (half_down && K_down == 3)
        reg_m16_gemm_kernel<3, 2, 4, 4, true><<<grid_d, 64, 0, stream>>>(
            down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d
        );
    else if (K_down == 4)
        reg_m16_gemm_kernel<4, 2, 4, 4, false><<<grid_d, 64, 0, stream>>>(
            down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d
        );
    else
        reg_m16_gemm_kernel<3, 2, 4, 4, false><<<grid_d, 64, 0, stream>>>(
            down_xh_ptr, (const uint32_t*) B_down, partials, size_m, interm_size, hidden_size, ks_d
        );

    // 5. Reduce partials + output Hadamard 128 -> d!
    int out_warps = size_m * (hidden_size >> 7);
    void* red_fn = nullptr;
    if (c_fp32)
    {
        reg_m16_reduce_had_out_kernel<true><<<(out_warps + 7) / 8, 256, 0, stream>>>(
            partials, d_ptr, svh_down, size_m, hidden_size, ks_d
        );
        red_fn = (void*) reg_m16_reduce_had_out_kernel<true>;
    }
    else
    {
        reg_m16_reduce_had_out_kernel<false><<<(out_warps + 7) / 8, 256, 0, stream>>>(
            partials, d_ptr, svh_down, size_m, hidden_size, ks_d
        );
        red_fn = (void*) reg_m16_reduce_had_out_kernel<false>;
    }
    if (graph)
    {
        graph->record_param(red_fn, GP_gemm_C, 1);
        graph->record_param(red_fn, GP_end, 0);
    }

    return true;
}

namespace {

__global__ void reg_m16_mgemm_had_in_sliced_kernel
(
    const half* __restrict__ A,
    half* __restrict__ A_had,
    const half** __restrict__ suh_list,
    int size_m,
    int size_k,
    int num_had_src
)
{
    int blocks_k = size_k >> 7;
    int total_warps = size_m * blocks_k;
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= total_warps) return;
    int m = w / blocks_k;
    int k0 = (w % blocks_k) << 7;
    int lane = threadIdx.x & 31;
    int off = m * size_k + k0 + (lane << 2);
    size_t slab_stride = (size_t) size_m * size_k;
    float4 xv = load_h4_f4(A + off);
    for (int j = 0; j < num_had_src; ++j)
    {
        float4 sc = load_h4_f4(suh_list[j] + k0 + (lane << 2));
        float4 v = make_float4(xv.x * sc.x, xv.y * sc.y, xv.z * sc.z, xv.w * sc.w);
        reg_had128_f4(v, lane);
        store_f4_h4(A_had + (size_t) j * slab_stride + off, v);
    }
}

template <int bits, int WARPS, int WNT, int MIN_CTA, bool half_k = false>
__global__ __launch_bounds__(WARPS * 32, MIN_CTA)
void reg_m16_mgemm_sliced_kernel
(
    const half* __restrict__ A_had,
    const uint16_t** __restrict__ B_list,
    const int* __restrict__ n_stride_list,
    const int* __restrict__ had_src_list,
    float* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = half_k ? (4 * (2 * bits + 1)) : (8 * bits);
    constexpr int TILESIZE_N = WARPS * WNT * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int KSTEP = 4;
    constexpr int A_COLS = KSTEP * 2;
    constexpr int A_SWIZ_MASK = A_COLS - 1;

    __shared__ half sh_a[2][16 * (KSTEP * 16)];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int slice_j = blockIdx.z;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const int src = had_src_list[slice_j];
    const half* A = A_had + (size_t) src * size_m * size_k;
    const uint32_t* B32 = (const uint32_t*) B_list[slice_j];
    const int stride_n = n_stride_list[slice_j];

    int src_a = 0, src_b = 0, s0 = 0;
    int lo7 = 0, hi7 = 0, s7 = 0, lo3 = 0, hi3 = 0, s3 = 0;
    if constexpr (!half_k && bits == 3)
    {
        const int t_offset = lane_id << 3;
        const int b1 = (t_offset + 257) * 3;
        const int b0 = b1 - 16;
        const int b2 = b1 + 21;
        src_a = (b0 >> 5) >= 24 ? (b0 >> 5) - 24 : (b0 >> 5);
        src_b = ((b2 - 1) >> 5) >= 24 ? ((b2 - 1) >> 5) - 24 : ((b2 - 1) >> 5);
        s0 = (-b2) & 31;
    }
    else if constexpr (half_k && bits == 2)
    {
        const int e7 = ((lane_id << 2) + 4) * 5 + 640;
        const int e3 = e7 - 10;
        int l7 = (e7 - 24) >> 5, h7 = (e7 - 1) >> 5;
        lo7 = l7 >= 20 ? l7 - 20 : l7;
        hi7 = h7 >= 20 ? h7 - 20 : h7;
        s7 = (-e7) & 31;
        int l3 = (e3 - 24) >> 5, h3 = (e3 - 1) >> 5;
        lo3 = l3 >= 20 ? l3 - 20 : l3;
        hi3 = h3 >= 20 ? h3 - 20 : h3;
        s3 = (-e3) & 31;
    }
    else if constexpr (half_k && bits == 3)
    {
        const int e7 = ((lane_id << 2) + 4) * 7 + 896;
        const int e3 = e7 - 14;
        int l7 = (e7 - 27) >> 5, h7 = (e7 - 1) >> 5;
        lo7 = l7 >= 28 ? l7 - 28 : l7;
        hi7 = h7 >= 28 ? h7 - 28 : h7;
        s7 = (-e7) & 31;
        int l3 = (e3 - 27) >> 5, h3 = (e3 - 1) >> 5;
        lo3 = l3 >= 28 ? l3 - 28 : l3;
        hi3 = h3 >= 28 ? h3 - 28 : h3;
        s3 = (-e3) & 31;
    }

    const size_t b_k_stride = (size_t) (stride_n >> 4) * TWORDS;
    const int warp_nt0 = tile_n * (WARPS * WNT) + warp_id * WNT;
    const uint32_t* bp_base = B32 + (size_t) warp_nt0 * TWORDS + lane_id;

    auto load_a_chunk = [&] (int k_tile0, int buf)
    {
        int4* dst = (int4*) sh_a[buf];
        constexpr int n_int4 = 16 * A_COLS;
        int rem_k = (k_end - k_tile0) << 4;
        for (int idx = tid; idx < n_int4; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & A_SWIZ_MASK;
            int c_swiz = c ^ (m & A_SWIZ_MASK);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst + m * A_COLS + c_swiz, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };

    auto ld_b_tile = [&] (int k_tile, uint32_t (&reg)[WNT])
    {
        const uint32_t* p = bp_base + (size_t) k_tile * b_k_stride;
        #pragma unroll
        for (int w = 0; w < WNT; ++w)
        {
            if constexpr (TWORDS < 32) reg[w] = (lane_id < TWORDS) ? __ldcs(p + w * TWORDS) : 0u;
            else                       reg[w] = __ldcs(p + w * TWORDS);
        }
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    load_a_chunk(k_beg, 0);
    uint32_t b_cur[WNT], b_nxt[WNT];
    ld_b_tile(k_beg, b_cur);

    int abuf = 0;
    int chunks_done = 0;
    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        int next_kc = kc + KSTEP;
        if (next_kc < k_end) load_a_chunk(next_kc, abuf ^ 1);
        else cp_async_fence();
        cp_async_wait<1>();
        __syncthreads();

        const int4* cur_a4 = (const int4*) sh_a[abuf];
        int sub_end = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);

        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub_end) break;
            int k_cur = kc + s;
            if (k_cur + 1 < k_end) ld_b_tile(k_cur + 1, b_nxt);

            int c = (s << 1) + ld_c0;
            int c_swiz = c ^ (ld_r & A_SWIZ_MASK);
            FragA fa;
            ldsm4(fa, cur_a4 + ld_r * A_COLS + c_swiz);

            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                FragB fb0, fb1;
                if constexpr (half_k && bits == 2)       dq8_25bits_reg(b_cur[w], lo7, hi7, s7, lo3, hi3, s3, fb0, fb1);
                else if constexpr (half_k && bits == 3)  dq8_35bits_reg(b_cur[w], lo7, hi7, s7, lo3, hi3, s3, fb0, fb1);
                else if constexpr (!half_k && bits == 3) dq8_3bits_reg(b_cur[w], src_a, src_b, s0, fb0, fb1);
                else                                     dq8_4bits_reg(b_cur[w], lane_id, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
            #pragma unroll
            for (int w = 0; w < WNT; ++w) b_cur[w] = b_nxt[w];
        }
        __syncthreads();
        abuf ^= 1;
        chunks_done++;
        if ((chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    float* pbase = partials + ((size_t) slice_j * ksplit + ks_id) * size_m * size_n;
    if (r0 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][0];
            dst[1] = frag_c[n][1];
        }
    }
    if (r1 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][2];
            dst[1] = frag_c[n][3];
        }
    }
}

// cp.async.cg SMEM-staged 2.5 bpw sliced mgemm (QKV, W4T2, S4, zero shuffles)
template <int WARPS, int WNT, int STAGES, int MIN_BLKS>
__global__ __launch_bounds__(WARPS * 32, MIN_BLKS)
void reg_m16_mgemm_sliced_25bpw_smem_kernel
(
    const half* __restrict__ A_had,
    const uint16_t** __restrict__ B_list,
    const int* __restrict__ n_stride_list,
    const int* __restrict__ had_src_list,
    float* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = 20;
    constexpr int KSTEP = 4;
    constexpr int NT_BLK = WARPS * WNT;
    constexpr int TILESIZE_N = NT_BLK * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int A_COLS = KSTEP * 2;
    constexpr int A_SWIZ_MASK = A_COLS - 1;
    constexpr int B_ROW_INT4 = NT_BLK * 5;

    __shared__ __align__(16) half sh_a[STAGES][16 * (KSTEP * 16)];
    __shared__ __align__(16) uint32_t sh_b[STAGES][KSTEP][NT_BLK * TWORDS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int slice_j = blockIdx.z;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const int src = had_src_list[slice_j];
    const half* A = A_had + (size_t) src * size_m * size_k;
    const uint32_t* B32 = (const uint32_t*) B_list[slice_j];
    const int stride_n = n_stride_list[slice_j];

    const int e7 = ((lane_id << 2) + 4) * 5 + 640;
    const int e3 = e7 - 10;
    int l3 = (e3 - 24) >> 5, h7 = (e7 - 1) >> 5;
    const int src_a = l3 >= 20 ? l3 - 20 : l3;
    const int src_b = h7 >= 20 ? h7 - 20 : h7;
    const int s0 = (-e7) & 31;

    const size_t b_k_stride_int4 = (size_t) (stride_n >> 4) * 5;
    const int4* B_int4 = (const int4*) B32 + (size_t) tile_n * NT_BLK * 5;

    auto load_chunk = [&] (int k_tile0, int stage)
    {
        int4* dst_a = (int4*) sh_a[stage];
        constexpr int n_a_int4 = 16 * A_COLS;
        int rem_k = (k_end - k_tile0) << 4;
        #pragma unroll
        for (int idx = tid; idx < n_a_int4; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & A_SWIZ_MASK;
            int c_swiz = c ^ (m & A_SWIZ_MASK);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst_a + m * A_COLS + c_swiz, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst_a[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
        }
        int4* dst_b = (int4*) sh_b[stage];
        constexpr int n_b_int4 = KSTEP * B_ROW_INT4;
        int rem_kt = k_end - k_tile0;
        #pragma unroll
        for (int idx = tid; idx < n_b_int4; idx += WARPS * 32)
        {
            int s = idx / B_ROW_INT4;
            int j = idx - s * B_ROW_INT4;
            if (s < rem_kt)
                cp_async(dst_b + s * B_ROW_INT4 + j, B_int4 + (size_t) (k_tile0 + s) * b_k_stride_int4 + j);
        }
        cp_async_fence();
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
    {
        int kt = k_beg + st * KSTEP;
        if (kt < k_end) load_chunk(kt, st);
        else cp_async_fence();
    }

    int stage_r = 0;
    int stage_w = STAGES - 1;
    int chunks_done = 0;
    const int warp_b_off = warp_id * WNT * TWORDS;

    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        int next_kc = kc + (STAGES - 1) * KSTEP;
        if (next_kc < k_end) load_chunk(next_kc, stage_w);
        else cp_async_fence();

        cp_async_wait<STAGES - 1>();
        __syncthreads();

        const int4* cur_a4 = (const int4*) sh_a[stage_r];
        int sub_end = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);

        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub_end) break;
            int c = (s << 1) + ld_c0;
            int c_swiz = c ^ (ld_r & A_SWIZ_MASK);
            FragA fa;
            ldsm4(fa, cur_a4 + ld_r * A_COLS + c_swiz);

            const uint32_t* sb = sh_b[stage_r][s] + warp_b_off;
            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                uint32_t a = sb[w * TWORDS + src_a];
                uint32_t b = sb[w * TWORDS + src_b];
                FragB fb0, fb1;
                dq8_25bits_ab(a, b, s0, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
        }
        __syncthreads();
        stage_r = (stage_r + 1 == STAGES) ? 0 : stage_r + 1;
        stage_w = (stage_w + 1 == STAGES) ? 0 : stage_w + 1;
        chunks_done++;
        if ((chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    float* pbase = partials + ((size_t) slice_j * ksplit + ks_id) * size_m * size_n;
    if (r0 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][0];
            dst[1] = frag_c[n][1];
        }
    }
    if (r1 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][2];
            dst[1] = frag_c[n][3];
        }
    }
}

// cp.async.cg SMEM-staged 3.0 bpw sliced mgemm (QKV, W4T2, S3, zero shuffles)
template <int WARPS, int WNT, int STAGES, int MIN_BLKS>
__global__ __launch_bounds__(WARPS * 32, MIN_BLKS)
void reg_m16_mgemm_sliced_30bpw_smem_kernel
(
    const half* __restrict__ A_had,
    const uint16_t** __restrict__ B_list,
    const int* __restrict__ n_stride_list,
    const int* __restrict__ had_src_list,
    float* __restrict__ partials,
    int size_m,
    int size_k,
    int size_n,
    int ksplit
)
{
    constexpr int TWORDS = 24;
    constexpr int KSTEP = 4;
    constexpr int NT_BLK = WARPS * WNT;
    constexpr int TILESIZE_N = NT_BLK * 16;
    constexpr int FRAGS_N = WNT * 2;
    constexpr int A_COLS = KSTEP * 2;
    constexpr int A_SWIZ_MASK = A_COLS - 1;
    constexpr int B_ROW_INT4 = NT_BLK * 6;

    __shared__ __align__(16) half sh_a[STAGES][16 * (KSTEP * 16)];
    __shared__ __align__(16) uint32_t sh_b[STAGES][KSTEP][NT_BLK * TWORDS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int tile_n = blockIdx.x;
    const int ks_id = blockIdx.y;
    const int slice_j = blockIdx.z;
    const int n0 = tile_n * TILESIZE_N;
    if (n0 >= size_n) return;

    const int total_k_tiles = size_k >> 4;
    const int k_beg = (total_k_tiles * ks_id) / ksplit;
    const int k_end = (total_k_tiles * (ks_id + 1)) / ksplit;
    if (k_beg >= k_end) return;

    const int src = had_src_list[slice_j];
    const half* A = A_had + (size_t) src * size_m * size_k;
    const uint32_t* B32 = (const uint32_t*) B_list[slice_j];
    const int stride_n = n_stride_list[slice_j];

    int bit_end = ((lane_id << 3) + 8) * 3 + 768;
    const int s0 = (-bit_end) & 31;
    int wa = (bit_end - 37) >> 5;
    int wb = (bit_end - 1) >> 5;
    const int src_a = wa >= 24 ? wa - 24 : wa;
    const int src_b = wb >= 24 ? wb - 24 : wb;

    const size_t b_k_stride_int4 = (size_t) (stride_n >> 4) * 6;
    const int4* B_int4 = (const int4*) B32 + (size_t) tile_n * NT_BLK * 6;

    auto load_chunk = [&] (int k_tile0, int stage)
    {
        int4* dst_a = (int4*) sh_a[stage];
        constexpr int n_a_int4 = 16 * A_COLS;
        int rem_k = (k_end - k_tile0) << 4;
        #pragma unroll
        for (int idx = tid; idx < n_a_int4; idx += WARPS * 32)
        {
            int m = idx >> 3;
            int c = idx & A_SWIZ_MASK;
            int c_swiz = c ^ (m & A_SWIZ_MASK);
            if (m < size_m && (c << 3) < rem_k)
                cp_async(dst_a + m * A_COLS + c_swiz, (const int4*) (A + m * size_k + (k_tile0 << 4)) + c);
            else
                dst_a[m * A_COLS + c_swiz] = make_int4(0, 0, 0, 0);
        }
        int4* dst_b = (int4*) sh_b[stage];
        constexpr int n_b_int4 = KSTEP * B_ROW_INT4;
        int rem_kt = k_end - k_tile0;
        #pragma unroll
        for (int idx = tid; idx < n_b_int4; idx += WARPS * 32)
        {
            int s = idx / B_ROW_INT4;
            int j = idx - s * B_ROW_INT4;
            if (s < rem_kt)
                cp_async(dst_b + s * B_ROW_INT4 + j, B_int4 + (size_t) (k_tile0 + s) * b_k_stride_int4 + j);
        }
        cp_async_fence();
    };

    const int ld_r = (lane_id & 7) + (((lane_id >> 3) & 1) << 3);
    const int ld_c0 = (lane_id >> 4);

    FragC frag_c[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c[n] = {};
    FragC_h frag_c_h[FRAGS_N];
    #pragma unroll
    for (int n = 0; n < FRAGS_N; ++n) frag_c_h[n] = {};

    auto fold_h = [&] ()
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float2 f0 = __half22float2(frag_c_h[n][0]);
            float2 f1 = __half22float2(frag_c_h[n][1]);
            frag_c[n][0] += f0.x; frag_c[n][1] += f0.y;
            frag_c[n][2] += f1.x; frag_c[n][3] += f1.y;
            frag_c_h[n] = {};
        }
    };

    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
    {
        int kt = k_beg + st * KSTEP;
        if (kt < k_end) load_chunk(kt, st);
        else cp_async_fence();
    }

    int stage_r = 0;
    int stage_w = STAGES - 1;
    int chunks_done = 0;
    const int warp_b_off = warp_id * WNT * TWORDS;

    for (int kc = k_beg; kc < k_end; kc += KSTEP)
    {
        int next_kc = kc + (STAGES - 1) * KSTEP;
        if (next_kc < k_end) load_chunk(next_kc, stage_w);
        else cp_async_fence();

        cp_async_wait<STAGES - 1>();
        __syncthreads();

        const int4* cur_a4 = (const int4*) sh_a[stage_r];
        int sub_end = (kc + KSTEP < k_end) ? KSTEP : (k_end - kc);

        #pragma unroll
        for (int s = 0; s < KSTEP; ++s)
        {
            if (s >= sub_end) break;
            int c = (s << 1) + ld_c0;
            int c_swiz = c ^ (ld_r & A_SWIZ_MASK);
            FragA fa;
            ldsm4(fa, cur_a4 + ld_r * A_COLS + c_swiz);

            const uint32_t* sb = sh_b[stage_r][s] + warp_b_off;
            #pragma unroll
            for (int w = 0; w < WNT; ++w)
            {
                uint32_t a = sb[w * TWORDS + src_a];
                uint32_t b = sb[w * TWORDS + src_b];
                FragB fb0, fb1;
                dq8_3bits_ab(a, b, s0, fb0, fb1);
                ptx_mma_m16n8k16(fa, fb0, frag_c_h[2 * w]);
                ptx_mma_m16n8k16(fa, fb1, frag_c_h[2 * w + 1]);
            }
        }
        __syncthreads();
        stage_r = (stage_r + 1 == STAGES) ? 0 : stage_r + 1;
        stage_w = (stage_w + 1 == STAGES) ? 0 : stage_w + 1;
        chunks_done++;
        if ((chunks_done & 3) == 0) fold_h();
    }
    fold_h();

    const int r0 = lane_id >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane_id & 3) << 1;
    const int n_warp_off = n0 + warp_id * WNT * 16;
    float* pbase = partials + ((size_t) slice_j * ksplit + ks_id) * size_m * size_n;
    if (r0 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r0 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][0];
            dst[1] = frag_c[n][1];
        }
    }
    if (r1 < size_m)
    {
        #pragma unroll
        for (int n = 0; n < FRAGS_N; ++n)
        {
            float* dst = pbase + r1 * size_n + n_warp_off + n * 8 + c0;
            dst[0] = frag_c[n][2];
            dst[1] = frag_c[n][3];
        }
    }
}

template <bool c_fp32>
__global__ void reg_m16_mgemm_sliced_reduce_had_out_kernel
(
    const float* __restrict__ partials,
    const uintptr_t* __restrict__ c_list,
    const int* __restrict__ n_stride_list,
    const half** __restrict__ svh_list,
    int size_m,
    int size_n,
    int bszm_out,
    int ksplit
)
{
    int nb128 = size_n >> 7;
    int per_slice = size_m * nb128;
    int total_warps = bszm_out * per_slice;
    int w = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (w >= total_warps) return;
    int slice_j = w / per_slice;
    int rem = w - slice_j * per_slice;
    int m = rem / nb128;
    int col = (rem % nb128) << 7;
    int lane = threadIdx.x & 31;

    const float* p_slice = partials + (size_t) slice_j * ksplit * size_m * size_n;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int ks = 0; ks < ksplit; ++ks)
    {
        float4 p = *(const float4*) (p_slice + ((size_t) ks * size_m + m) * size_n + col + (lane << 2));
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
    }

    reg_had128_f4(v, lane);
    float4 sc = load_h4_f4(svh_list[slice_j] + col + (lane << 2));
    v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;

    int stride_n = n_stride_list[slice_j];
    if constexpr (c_fp32)
        *(float4*) (((float*) c_list[slice_j]) + m * stride_n + col + (lane << 2)) = v;
    else
        store_f4_h4(((half*) c_list[slice_j]) + m * stride_n + col + (lane << 2), v);
}

} // namespace

bool exl3_mgemm_reg_m16_try_launch
(
    const half* A_ptr,
    const uint16_t** B_ptr_ptr,
    void* C_ptr,
    const half** suh_ptr_ptr,
    half* A_had_ptr,
    const half** svh_ptr_ptr,
    int size_m,
    int size_k,
    int size_n,
    int bszm_in,
    int bszm_out,
    int K,
    bool half_k,
    int cb,
    bool c_fp32,
    const int* size_n_list_ptr,
    const uintptr_t* c_list_ptr,
    const int* n_stride_list_ptr,
    const int* had_src_list_ptr,
    int num_had_src,
    int n_div,
    int device,
    int cc,
    int num_sms,
    cudaStream_t stream,
    Graph* graph
)
{
    if (!exl3_gemm_reg_m16_enabled()) return false;
    if (cc < CC_AMPERE) return false;
    const bool rate_ok = (!half_k && (K == 3 || K == 4)) || (half_k && (K == 2 || K == 3));
    if (cb != 2 || !rate_ok) return false;
    if (bszm_in != 1 || size_m < 3 || size_m > 16) return false;
    if (!A_had_ptr || !B_ptr_ptr || !suh_ptr_ptr || !svh_ptr_ptr) return false;
    if ((size_k & 127) != 0 || (size_n & 127) != 0) return false;

    const bool sliced = (had_src_list_ptr != nullptr);
    if (sliced)
    {
        if (!c_list_ptr || !n_stride_list_ptr || !size_n_list_ptr) return false;
        if (n_div != 0) return false; // uniform slice width == size_n
        if (num_had_src < 1 || num_had_src > 8 || bszm_out < 2 || bszm_out > 64) return false;

        const int nb = size_n / 128;
        const int total_nb = nb * bszm_out;
        const int total_k_tiles = size_k >> 4;
        const bool is_25_smem = (half_k && K == 2);
        const bool is_30_smem = (!half_k && K == 3);
        int max_ks_ws = (int) (REG_M16_WS_FLOATS / ((size_t) bszm_out * size_m * size_n));
        int target_sl = is_25_smem ? (12 * num_sms) : (is_30_smem ? (8 * num_sms) : ((66 * num_sms) / 10));
        int ksplit = pick_ksplit(total_nb, total_k_tiles, target_sl, max_ks_ws, 16);
        if (ksplit < 1) return false;

        float* partials = get_reg_m16_ws(device, (size_t) bszm_out * ksplit * size_m * size_n);
        if (!partials) return false;

        // 1. Read A once, compute input Hadamard for all num_had_src sources
        int in_warps = size_m * (size_k >> 7);
        reg_m16_mgemm_had_in_sliced_kernel<<<(in_warps + 7) / 8, 256, 0, stream>>>(
            A_ptr, A_had_ptr, suh_ptr_ptr, size_m, size_k, num_had_src
        );
        if (graph)
        {
            void* fn = (void*) reg_m16_mgemm_had_in_sliced_kernel;
            graph->record_param(fn, GP_mgemm_A, 0);
            graph->record_param(fn, GP_end, 0);
        }

        // 2. Sliced GEMM across all slices (Q+G+K+V in 1 launch!)
        dim3 grid(nb, ksplit, bszm_out);
        if (is_25_smem)
            reg_m16_mgemm_sliced_25bpw_smem_kernel<4, 2, 4, 6><<<grid, 128, 0, stream>>>(
                A_had_ptr, B_ptr_ptr, n_stride_list_ptr, had_src_list_ptr, partials, size_m, size_k, size_n, ksplit
            );
        else if (is_30_smem)
            reg_m16_mgemm_sliced_30bpw_smem_kernel<4, 2, 3, 6><<<grid, 128, 0, stream>>>(
                A_had_ptr, B_ptr_ptr, n_stride_list_ptr, had_src_list_ptr, partials, size_m, size_k, size_n, ksplit
            );
        else if (half_k && K == 3)
            reg_m16_mgemm_sliced_kernel<3, 2, 4, 4, true><<<grid, 64, 0, stream>>>(
                A_had_ptr, B_ptr_ptr, n_stride_list_ptr, had_src_list_ptr, partials, size_m, size_k, size_n, ksplit
            );
        else if (K == 4)
            reg_m16_mgemm_sliced_kernel<4, 2, 4, 4, false><<<grid, 64, 0, stream>>>(
                A_had_ptr, B_ptr_ptr, n_stride_list_ptr, had_src_list_ptr, partials, size_m, size_k, size_n, ksplit
            );
        else
            reg_m16_mgemm_sliced_kernel<3, 2, 4, 4, false><<<grid, 64, 0, stream>>>(
                A_had_ptr, B_ptr_ptr, n_stride_list_ptr, had_src_list_ptr, partials, size_m, size_k, size_n, ksplit
            );

        // 3. Reduce partials + output Hadamard 128 + svh -> per-slice c_list outputs
        int out_warps = bszm_out * size_m * (size_n >> 7);
        if (c_fp32)
            reg_m16_mgemm_sliced_reduce_had_out_kernel<true><<<(out_warps + 7) / 8, 256, 0, stream>>>(
                partials, c_list_ptr, n_stride_list_ptr, svh_ptr_ptr, size_m, size_n, bszm_out, ksplit
            );
        else
            reg_m16_mgemm_sliced_reduce_had_out_kernel<false><<<(out_warps + 7) / 8, 256, 0, stream>>>(
                partials, c_list_ptr, n_stride_list_ptr, svh_ptr_ptr, size_m, size_n, bszm_out, ksplit
            );
        return true;
    }

    if (size_n_list_ptr || c_list_ptr || n_stride_list_ptr) return false;
    if (bszm_out < 2 || bszm_out > 4) return false;

    const int total_n = size_n * bszm_out;
    const bool use_w4t4 = (total_n >= 20480 && (size_n & 255) == 0);
    const int tilesize_n = use_w4t4 ? 256 : 128;
    const int warps = use_w4t4 ? 4 : 2;
    const int nb = size_n / tilesize_n;
    const int total_nb = nb * bszm_out;
    const int total_k_tiles = size_k >> 4;

    const int target_blocks = use_w4t4 ? ((38 * num_sms) / 10) : (5 * num_sms);
    int max_ks_ws = (int) (REG_M16_WS_FLOATS / ((size_t) bszm_out * size_m * size_n));
    int ksplit = pick_ksplit(total_nb, total_k_tiles, target_blocks, max_ks_ws, 16);
    if (ksplit < 1) return false;

    float* partials = get_reg_m16_ws(device, (size_t) bszm_out * ksplit * size_m * size_n);
    if (!partials) return false;

    // 1. Input Hadamard for all bszm_out matrices in one launch
    int in_warps = size_m * (size_k >> 7);
    reg_m16_mgemm_had_in_kernel<<<dim3((in_warps + 7) / 8, bszm_out), 256, 0, stream>>>(
        A_ptr, A_had_ptr, suh_ptr_ptr, size_m, size_k
    );
    if (graph)
    {
        void* fn = (void*) reg_m16_mgemm_had_in_kernel;
        graph->record_param(fn, GP_mgemm_A, 0);
        graph->record_param(fn, GP_end, 0);
    }

    // 2. Register-staged warp-shuffle multi-matrix GEMM
    dim3 grid(nb, ksplit, bszm_out);
    int threads = warps * 32;
    if (half_k && K == 2)
    {
        if (use_w4t4)
            reg_m16_mgemm_kernel<2, 4, 4, 2, true><<<grid, threads, 0, stream>>>(A_had_ptr, B_ptr_ptr, partials, size_m, size_k, size_n, ksplit);
        else
            reg_m16_mgemm_kernel<2, 2, 4, 4, true><<<grid, threads, 0, stream>>>(A_had_ptr, B_ptr_ptr, partials, size_m, size_k, size_n, ksplit);
    }
    else if (half_k && K == 3)
    {
        if (use_w4t4)
            reg_m16_mgemm_kernel<3, 4, 4, 2, true><<<grid, threads, 0, stream>>>(A_had_ptr, B_ptr_ptr, partials, size_m, size_k, size_n, ksplit);
        else
            reg_m16_mgemm_kernel<3, 2, 4, 4, true><<<grid, threads, 0, stream>>>(A_had_ptr, B_ptr_ptr, partials, size_m, size_k, size_n, ksplit);
    }
    else if (K == 4)
    {
        if (use_w4t4)
            reg_m16_mgemm_kernel<4, 4, 4, 2, false><<<grid, threads, 0, stream>>>(A_had_ptr, B_ptr_ptr, partials, size_m, size_k, size_n, ksplit);
        else
            reg_m16_mgemm_kernel<4, 2, 4, 4, false><<<grid, threads, 0, stream>>>(A_had_ptr, B_ptr_ptr, partials, size_m, size_k, size_n, ksplit);
    }
    else
    {
        if (use_w4t4)
            reg_m16_mgemm_kernel<3, 4, 4, 2, false><<<grid, threads, 0, stream>>>(A_had_ptr, B_ptr_ptr, partials, size_m, size_k, size_n, ksplit);
        else
            reg_m16_mgemm_kernel<3, 2, 4, 4, false><<<grid, threads, 0, stream>>>(A_had_ptr, B_ptr_ptr, partials, size_m, size_k, size_n, ksplit);
    }

    // 3. Reduce partials + output Hadamard 128 + svh for all bszm_out matrices
    int out_warps = size_m * (size_n >> 7);
    void* red_fn = nullptr;
    if (c_fp32)
    {
        reg_m16_mgemm_reduce_had_out_kernel<true><<<dim3((out_warps + 7) / 8, bszm_out), 256, 0, stream>>>(
            partials, C_ptr, svh_ptr_ptr, size_m, size_n, ksplit
        );
        red_fn = (void*) reg_m16_mgemm_reduce_had_out_kernel<true>;
    }
    else
    {
        reg_m16_mgemm_reduce_had_out_kernel<false><<<dim3((out_warps + 7) / 8, bszm_out), 256, 0, stream>>>(
            partials, C_ptr, svh_ptr_ptr, size_m, size_n, ksplit
        );
        red_fn = (void*) reg_m16_mgemm_reduce_had_out_kernel<false>;
    }
    if (graph)
    {
        graph->record_param(red_fn, GP_mgemm_C, 1);
        graph->record_param(red_fn, GP_end, 0);
    }

    return true;
}

#endif
