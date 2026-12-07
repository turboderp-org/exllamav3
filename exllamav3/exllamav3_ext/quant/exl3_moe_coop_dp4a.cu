#include <cuda_fp16.h>
#include <cstdlib>
#include <algorithm>
#include <map>

#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_devctx.cuh"
#include "exl3_dq.cuh"
#include "hadamard_inner.cuh"
#include "bits_k.cuh"
#include "exl3_moe_coop_dp4a.cuh"

// Reuse helper functions from exl3_moe_coop_kernel.cuh (SlotInfo, act_gate, had128, read_run,
// arrive_last, write_empty_row_chunk, rotate_chunk, token_active_slots, load_*/store_*).
#include "exl3_moe_coop_kernel.cuh"

static int _exl3_moe_dp4a_mode = -1;

bool exl3_moe_coop_dp4a_enabled()
{
    if (_exl3_moe_dp4a_mode < 0)
    {
        const char* e = std::getenv("EXL3_MOE_DP4A");
        _exl3_moe_dp4a_mode = e ? atoi(e) : 1;
    }
    return _exl3_moe_dp4a_mode != 0;
}

namespace exl3_moe_coop_dp4a_ns {

using namespace exl3_moe_coop_ns;

constexpr int DP4A_WARPS = 8;
constexpr int DP4A_THREADS = DP4A_WARPS * 32;  // 256
constexpr int DP4A_MAX_STAGE_F32 = 8192;       // max floats staged in sh_A (32 KB)

// Exact mul1 (cb == 2) constants matching codebook.cuh:
//   w = k_inv * (1024 + byte_sum) + k_bias
//     = k_inv * (byte_sum - 510) + (k_bias + 1534 * k_inv)
// IEEE-754 FP32 bit-hack: 0x4B000000u = 2^23 = 8388608.0f (ULP = 1.0f).
// Adding byte_sum in [0, 1020] via dp4a_uu produces exact float(8388608 + byte_sum) with ZERO I2F!
// Subtracting 8389118.0f (8388608 + 510) on the 32-wide FP32 pipe yields exact float(byte_sum - 510).
constexpr uint32_t MUL1_M  = 0x83DCD12Du;
constexpr uint32_t MAGIC_U = 0x4B000000u;
constexpr float    MAGIC_F = 8389118.0f;
constexpr float    K_INV   = 0.00676727294921875f;  // __ushort_as_half(0x1eee)
constexpr float    K_RESID = -0.0018157958984375f;  // __ushort_as_half(0xc931) + 1534.0f * K_INV

template <bool WIDE> constexpr int dp4a_wn()    { return WIDE ? 2 : 1; }
template <bool WIDE> constexpr int dp4a_wk()    { return DP4A_WARPS / dp4a_wn<WIDE>(); }
template <bool WIDE> constexpr int dp4a_tcols() { return dp4a_wn<WIDE>() * 64; }
template <bool WIDE> constexpr int dp4a_gpc()   { return 128 / dp4a_tcols<WIDE>(); }

template <int K, bool HALF>
constexpr int dp4a_twords() { return HALF ? 4 * (2 * K + 1) : 8 * K; }

template <int K, bool HALF>
constexpr int dp4a_smem_stage_bytes() { return HALF ? DP4A_WARPS * 4 * dp4a_twords<K, HALF>() * 4 : 0; }

template <bool BSZ1>
constexpr int dp4a_smem_red_bytes() { return DP4A_WARPS * (BSZ1 ? 1 : ROWS) * 64 * 4; }

constexpr int dp4a_smem_part_bytes() { return DP4A_WARPS * 128 * 4; }  // 4 KB

template <int K, bool HALF, bool BSZ1>
constexpr int dp4a_smem_a_bytes(int Hi)
{
    int a_bytes = (BSZ1 && Hi <= DP4A_MAX_STAGE_F32) ? Hi * 4 : (BSZ1 ? Hi * 2 : 0);
    return a_bytes + dp4a_smem_red_bytes<BSZ1>() + dp4a_smem_stage_bytes<K, HALF>();
}

template <int K, bool HALF, bool BSZ1>
constexpr int dp4a_smem_b_bytes(int I)
{
    int a_bytes = (BSZ1 && I <= DP4A_MAX_STAGE_F32) ? I * 4 : 0;
    return a_bytes + dp4a_smem_red_bytes<BSZ1>() + dp4a_smem_stage_bytes<K, HALF>() + dp4a_smem_part_bytes();
}

__device__ __forceinline__ uint32_t dp4a_uu(uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float mul1_w_fp32(uint32_t w)
{
    uint32_t fb = dp4a_uu(w * MUL1_M, 0x01010101u, MAGIC_U);
    return __uint_as_float(fb) - MAGIC_F;
}

// Rotate one 128-chunk directly into float SMEM (avoids half round-trip and eliminates F2F in inner loop)
__device__ __forceinline__ void rotate_chunk_f32(const MoeCoopParams& p, int row, const half* suh, int c, float* dst, int lane)
{
    const int col = c * 128 + lane * 4;
    const half* xr = p.x + (size_t) row * p.x_stride;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (col + 3 < p.H)
        load_h4(xr + col, v0, v1, v2, v3);
    else
    {
        if (col + 0 < p.H) v0 = __half2float(xr[col + 0]);
        if (col + 1 < p.H) v1 = __half2float(xr[col + 1]);
        if (col + 2 < p.H) v2 = __half2float(xr[col + 2]);
    }
    scale_h4(suh + col, v0, v1, v2, v3);
    had128(v0, v1, v2, v3, lane);
    *((float4*) (dst + col)) = make_float4(v0, v1, v2, v3);
}

// ---------------------------------------------------------------------------------------------------------
// Compile-time immediate 8-window extractors for 4-tile-per-warp integer K = 1, 2, 3, 4

template <int SHIFT>
__device__ __forceinline__ void ext8_k1_imm(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7)
{
    uint32_t v;
    if constexpr (SHIFT == 0) v = b;
    else v = __funnelshift_r(b, a, SHIFT);
    w7 = v & 0xffffu;
    BFE16_IMM(w6, v, 1);
    BFE16_IMM(w5, v, 2);
    BFE16_IMM(w4, v, 3);
    BFE16_IMM(w3, v, 4);
    BFE16_IMM(w2, v, 5);
    BFE16_IMM(w1, v, 6);
    BFE16_IMM(w0, v, 7);
}

template <int SHIFT16>
__device__ __forceinline__ void ext8_k2_imm(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7)
{
    uint32_t v;
    if constexpr (SHIFT16) FSHF_IMM(v, b, a, 16);
    else v = b;
    w7 = v & 0xffffu;
    BFE16_IMM(w6, v, 2);
    BFE16_IMM(w5, v, 4);
    BFE16_IMM(w4, v, 6);
    BFE16_IMM(w3, v, 8);
    BFE16_IMM(w2, v, 10);
    BFE16_IMM(w1, v, 12);
    BFE16_IMM(w0, v, 14);
}

template <int S2>
__device__ __forceinline__ void ext8_k3_imm(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7)
{
    uint32_t t_hi, t_lo;
    if constexpr (S2 == 0) t_hi = b;
    else t_hi = __funnelshift_r(b, a, S2);
    if constexpr (S2 + 12 >= 32) t_lo = a >> (S2 + 12 - 32);
    else t_lo = __funnelshift_r(b, a, S2 + 12);
    w7 = t_hi & 0xffffu;
    BFE16_IMM(w6, t_hi, 3);
    BFE16_IMM(w5, t_hi, 6);
    BFE16_IMM(w4, t_hi, 9);
    w3 = t_lo & 0xffffu;
    BFE16_IMM(w2, t_lo, 3);
    BFE16_IMM(w1, t_lo, 6);
    BFE16_IMM(w0, t_lo, 9);
}

__device__ __forceinline__ void ext8_k4_imm(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7)
{
    uint32_t s;
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    BFE16_IMM(w6, b, 4);
    BFE16_IMM(w5, b, 8);
    BFE16_IMM(w4, b, 12);
    BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    BFE16_IMM(w1, s, 4);
    BFE16_IMM(w0, s, 8);
}

template <int KA>
__device__ __forceinline__ void ext8_half_smem(
    const uint32_t* ptr, int t0,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7)
{
    constexpr int bits2 = 2 * KA + 1;
    constexpr int words = 4 * bits2;
    constexpr int gspan = 18 + 3 * KA;
    const int e7 = ((t0 >> 1) + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;
    {
        int hi = (e7 - 1) >> 5;
        int lo = (e7 - gspan) >> 5;
        int s  = (hi + 1) * 32 - e7;
        uint32_t a = ptr[lo >= words ? lo - words : lo];
        uint32_t b = ptr[hi >= words ? hi - words : hi];
        w7 = fshift(b, a, s);
        w6 = w7 >> (KA + 1);
        w5 = w6 >> KA;
        w4 = w5 >> (KA + 1);
    }
    {
        int hi = (e3 - 1) >> 5;
        int lo = (e3 - gspan) >> 5;
        int s  = (hi + 1) * 32 - e3;
        uint32_t a = ptr[lo >= words ? lo - words : lo];
        uint32_t b = ptr[hi >= words ? hi - words : hi];
        w3 = fshift(b, a, s);
        w2 = w3 >> (KA + 1);
        w1 = w2 >> KA;
        w0 = w1 >> (KA + 1);
    }
    w7 &= 0xffffu; w6 &= 0xffffu; w5 &= 0xffffu; w4 &= 0xffffu;
    w3 &= 0xffffu; w2 &= 0xffffu; w1 &= 0xffffu; w0 &= 0xffffu;
}

// Warp-level sum of A elements in [ks0*16, ks1*16) for exact K_RESID bias correction (outside inner loop!)
__device__ __forceinline__ float warp_sum_a_f32(const float* A, int ks0, int ks1, int lane)
{
    float s = 0.0f;
    for (int i = (ks0 << 4) + lane; i < (ks1 << 4); i += 32)
        s += A[i];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

__device__ __forceinline__ float warp_sum_a_f16(const half* A, int ks0, int ks1, int lane)
{
    float s = 0.0f;
    for (int i = (ks0 << 4) + lane; i < (ks1 << 4); i += 32)
        s += __half2float(A[i]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

// Generic 4-tile-per-warp weight-streaming driver: calls on_run(f0..f7, k_off, r) for every run r=0..3
template <int K, bool HALF, typename Fn>
__device__ __forceinline__ void stream_4tiles(
    const uint32_t* __restrict__ bp,
    size_t slice_stride,
    int ks0, int ks1,
    int lane,
    uint32_t* __restrict__ stage,
    Fn&& on_run)
{
    constexpr int TWORDS = dp4a_twords<K, HALF>();
    constexpr int GWORDS = 4 * TWORDS;
    const int prev_lane = (lane & 24) | ((lane + 7) & 7);

    auto emit = [&] (uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                     uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
                     int k_off, int r)
    {
        on_run(mul1_w_fp32(w0), mul1_w_fp32(w1), mul1_w_fp32(w2), mul1_w_fp32(w3),
               mul1_w_fp32(w4), mul1_w_fp32(w5), mul1_w_fp32(w6), mul1_w_fp32(w7),
               k_off, r);
    };

    if constexpr (HALF)
    {
        constexpr int LOADS = CEIL_DIVIDE(GWORDS, 32);
        const uint32_t* bpl = bp + lane;
        const int t_base = (lane & 7) << 5;
        const uint32_t* tile_ptr = stage + (lane >> 3) * TWORDS;

        auto ld_half = [&] (int i, uint32_t (&buf)[LOADS])
        {
            #pragma unroll
            for (int l = 0; l < LOADS; ++l)
                buf[l] = (l * 32 + lane < GWORDS) ? __ldcs(bpl + (size_t) i * slice_stride + l * 32) : 0u;
        };

        uint32_t pf0[LOADS] = {}, pf1[LOADS] = {};
        if (ks0 < ks1) ld_half(0, pf0);
        if (ks0 + 1 < ks1) ld_half(1, pf1);

        for (int ks = ks0; ks < ks1; ++ks)
        {
            uint32_t pf2[LOADS] = {};
            if (ks + 2 < ks1) ld_half(ks - ks0 + 2, pf2);
            __syncwarp();
            #pragma unroll
            for (int l = 0; l < LOADS; ++l)
                if (l * 32 + lane < GWORDS)
                    stage[l * 32 + lane] = pf0[l];
            __syncwarp();

            const int k_off = ks << 4;
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            #pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                ext8_half_smem<K>(tile_ptr, t_base + (r << 3), w0, w1, w2, w3, w4, w5, w6, w7);
                emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, r);
            }
            #pragma unroll
            for (int l = 0; l < LOADS; ++l) { pf0[l] = pf1[l]; pf1[l] = pf2[l]; }
        }
    }
    else if constexpr (K == 1)
    {
        const uint32_t* bp1 = bp + lane;
        uint32_t r0 = ks0 < ks1 ? __ldcs(bp1) : 0u;
        uint32_t r1 = (ks0 + 1) < ks1 ? __ldcs(bp1 + slice_stride) : 0u;
        for (int ks = ks0; ks < ks1; ++ks)
        {
            uint32_t r2 = (ks + 2) < ks1 ? __ldcs(bp1 + (size_t)(ks - ks0 + 2) * slice_stride) : 0u;
            uint32_t prev = __shfl_sync(0xffffffffu, r0, prev_lane);
            const int k_off = ks << 4;
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            ext8_k1_imm<24>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 0);
            ext8_k1_imm<16>(prev, r0, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 1);
            ext8_k1_imm<8> (prev, r0, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 2);
            ext8_k1_imm<0> (prev, r0, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 3);
            r0 = r1; r1 = r2;
        }
    }
    else if constexpr (K == 2)
    {
        const uint2* bp2 = (const uint2*) bp + lane;
        const size_t stride2 = slice_stride >> 1;
        uint2 r0 = ks0 < ks1 ? __ldcs(bp2) : make_uint2(0u, 0u);
        uint2 r1 = (ks0 + 1) < ks1 ? __ldcs(bp2 + stride2) : make_uint2(0u, 0u);
        for (int ks = ks0; ks < ks1; ++ks)
        {
            uint2 r2 = (ks + 2) < ks1 ? __ldcs(bp2 + (size_t)(ks - ks0 + 2) * stride2) : make_uint2(0u, 0u);
            uint32_t prev = __shfl_sync(0xffffffffu, r0.y, prev_lane);
            const int k_off = ks << 4;
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            ext8_k2_imm<1>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 0);
            ext8_k2_imm<0>(r0.x, r0.x, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 1);
            ext8_k2_imm<1>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 2);
            ext8_k2_imm<0>(r0.y, r0.y, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 3);
            r0 = r1; r1 = r2;
        }
    }
    else if constexpr (K == 3)
    {
        auto ld3 = [&] (int i, uint32_t& a, uint32_t& b, uint32_t& c)
        {
            const uint32_t* p = bp + (size_t) i * slice_stride + 3 * lane;
            a = __ldcs(p);
            b = __ldcs(p + 1);
            c = __ldcs(p + 2);
        };
        uint32_t a0 = 0, b0 = 0, c0 = 0, a1 = 0, b1 = 0, c1 = 0;
        if (ks0 < ks1) ld3(0, a0, b0, c0);
        if (ks0 + 1 < ks1) ld3(1, a1, b1, c1);
        for (int ks = ks0; ks < ks1; ++ks)
        {
            uint32_t a2 = 0, b2 = 0, c2_ = 0;
            if (ks + 2 < ks1) ld3(ks - ks0 + 2, a2, b2, c2_);
            uint32_t prev = __shfl_sync(0xffffffffu, c0, prev_lane);
            const int k_off = ks << 4;
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            ext8_k3_imm<8> (prev, a0, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 0);
            ext8_k3_imm<16>(a0,   b0, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 1);
            ext8_k3_imm<24>(b0,   c0, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 2);
            ext8_k3_imm<0> (b0,   c0, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 3);
            a0 = a1; b0 = b1; c0 = c1; a1 = a2; b1 = b2; c1 = c2_;
        }
    }
    else if constexpr (K == 4)
    {
        const uint4* bp4 = (const uint4*) bp + lane;
        const size_t stride4 = slice_stride >> 2;
        uint4 r0 = ks0 < ks1 ? __ldcs(bp4) : make_uint4(0u, 0u, 0u, 0u);
        uint4 r1 = (ks0 + 1) < ks1 ? __ldcs(bp4 + stride4) : make_uint4(0u, 0u, 0u, 0u);
        for (int ks = ks0; ks < ks1; ++ks)
        {
            uint4 r2 = (ks + 2) < ks1 ? __ldcs(bp4 + (size_t)(ks - ks0 + 2) * stride4) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t prev = __shfl_sync(0xffffffffu, r0.w, prev_lane);
            const int k_off = ks << 4;
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            ext8_k4_imm(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 0);
            ext8_k4_imm(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 1);
            ext8_k4_imm(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 2);
            ext8_k4_imm(r0.z, r0.w, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 3);
            r0 = r1; r1 = r2;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Core 4-tile-per-warp GEMV tile
//   BSZ1 == true:  single row in float SMEM (when A_f32 != null) or half global; 2 accumulator regs!
//   BSZ1 == false: nrows == 1 fast path (2 accumulator regs, zero spill!), else nrows > 1 accumulates
//                  directly through sh_red (zero register inflation!).

template <int K, bool HALF, bool WIDE, bool BSZ1>
__device__ __forceinline__ void dp4a_gemv_tile
(
    const uint32_t* __restrict__ B32,
    const float* __restrict__ A_f32,     // non-null when BSZ1 and staged as float in sh_A
    const half* __restrict__ A_f16,      // used when A_f32 == null
    size_t a_stride,                     // 0 when reading single-slot sh_A, else Hi or I
    const int* __restrict__ rows,
    int nrows,
    void* __restrict__ C,
    size_t c_stride,
    bool c_f32,
    int k_begin,
    int k_end,
    int ntiles,
    int group,
    float* __restrict__ sh_red,
    uint32_t* __restrict__ sh_stage
)
{
    constexpr int WN = dp4a_wn<WIDE>();
    constexpr int WKK = dp4a_wk<WIDE>();
    constexpr int TCOLS = dp4a_tcols<WIDE>();
    constexpr int TWORDS = dp4a_twords<K, HALF>();
    constexpr int GWORDS = 4 * TWORDS;
    constexpr int RCAP = BSZ1 ? 1 : ROWS;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = warp % WN;
    const int wk = warp / WN;

    const int kslices = k_end - k_begin;
    const int chunk = CEIL_DIVIDE(kslices, WKK);
    const int ks0 = k_begin + wk * chunk;
    const int ks1 = min(k_end, ks0 + chunk);
    const size_t slice_stride = (size_t) ntiles * TWORDS;

    const int tile_base = (group * WN + wn) * 4;
    const uint32_t* bp = B32 + (size_t) ks0 * slice_stride + (size_t) tile_base * TWORDS;
    uint32_t* stage = HALF ? (sh_stage + warp * GWORDS) : nullptr;
    const int col0 = wn * 64 + (lane >> 3) * 16 + (lane & 7);

    if constexpr (BSZ1)
    {
        float fa0 = 0.0f, fa1 = 0.0f;
        float sa;
        if (A_f32)
        {
            sa = warp_sum_a_f32(A_f32, ks0, ks1, lane);
            stream_4tiles<K, HALF>(bp, slice_stride, ks0, ks1, lane, stage,
                [&] (float f0, float f1, float f2, float f3,
                     float f4, float f5, float f6, float f7, int k_off, int run_r)
                {
                    const float2* af2 = (const float2*) (A_f32 + k_off);
                    float2 p01 = af2[run_r];
                    float2 p89 = af2[run_r + 4];
                    fa0 = fmaf(p01.x, f0, fa0); fa0 = fmaf(p01.y, f1, fa0);
                    fa0 = fmaf(p89.x, f2, fa0); fa0 = fmaf(p89.y, f3, fa0);
                    fa1 = fmaf(p01.x, f4, fa1); fa1 = fmaf(p01.y, f5, fa1);
                    fa1 = fmaf(p89.x, f6, fa1); fa1 = fmaf(p89.y, f7, fa1);
                });
        }
        else
        {
            sa = warp_sum_a_f16(A_f16, ks0, ks1, lane);
            stream_4tiles<K, HALF>(bp, slice_stride, ks0, ks1, lane, stage,
                [&] (float f0, float f1, float f2, float f3,
                     float f4, float f5, float f6, float f7, int k_off, int run_r)
                {
                    const half2* ah2 = (const half2*) (A_f16 + k_off);
                    half2 p01 = ah2[run_r];
                    half2 p89 = ah2[run_r + 4];
                    float a0 = __low2float(p01), a1 = __high2float(p01);
                    float a2 = __low2float(p89), a3 = __high2float(p89);
                    fa0 = fmaf(a0, f0, fa0); fa0 = fmaf(a1, f1, fa0);
                    fa0 = fmaf(a2, f2, fa0); fa0 = fmaf(a3, f3, fa0);
                    fa1 = fmaf(a0, f4, fa1); fa1 = fmaf(a1, f5, fa1);
                    fa1 = fmaf(a2, f6, fa1); fa1 = fmaf(a3, f7, fa1);
                });
        }
        float* red = sh_red + wk * TCOLS;
        red[col0 + 0] = fmaf(K_INV, fa0, K_RESID * sa);
        red[col0 + 8] = fmaf(K_INV, fa1, K_RESID * sa);
    }
    else
    {
        if (nrows == 1)
        {
            const half* a0_ptr = A_f16 + (size_t) rows[0] * a_stride;
            float sa = warp_sum_a_f16(a0_ptr, ks0, ks1, lane);
            float fa0 = 0.0f, fa1 = 0.0f;
            stream_4tiles<K, HALF>(bp, slice_stride, ks0, ks1, lane, stage,
                [&] (float f0, float f1, float f2, float f3,
                     float f4, float f5, float f6, float f7, int k_off, int run_r)
                {
                    const half2* ah2 = (const half2*) (a0_ptr + k_off);
                    half2 p01 = ah2[run_r];
                    half2 p89 = ah2[run_r + 4];
                    float a0 = __low2float(p01), a1 = __high2float(p01);
                    float a2 = __low2float(p89), a3 = __high2float(p89);
                    fa0 = fmaf(a0, f0, fa0); fa0 = fmaf(a1, f1, fa0);
                    fa0 = fmaf(a2, f2, fa0); fa0 = fmaf(a3, f3, fa0);
                    fa1 = fmaf(a0, f4, fa1); fa1 = fmaf(a1, f5, fa1);
                    fa1 = fmaf(a2, f6, fa1); fa1 = fmaf(a3, f7, fa1);
                });
            float* red = sh_red + (wk * RCAP) * TCOLS;
            red[col0 + 0] = fmaf(K_INV, fa0, K_RESID * sa);
            red[col0 + 8] = fmaf(K_INV, fa1, K_RESID * sa);
        }
        else if (nrows == 2)
        {
            const half* a0_ptr = A_f16 + (size_t) rows[0] * a_stride;
            const half* a1_ptr = A_f16 + (size_t) rows[1] * a_stride;
            float fa0_0 = 0.0f, fa1_0 = 0.0f;
            float fa0_1 = 0.0f, fa1_1 = 0.0f;
            stream_4tiles<K, HALF>(bp, slice_stride, ks0, ks1, lane, stage,
                [&] (float f0, float f1, float f2, float f3,
                     float f4, float f5, float f6, float f7, int k_off, int run_r)
                {
                    const half2* ah2_0 = (const half2*) (a0_ptr + k_off);
                    half2 p01 = ah2_0[run_r];
                    half2 p89 = ah2_0[run_r + 4];
                    float a0 = __low2float(p01), a1 = __high2float(p01);
                    float a2 = __low2float(p89), a3 = __high2float(p89);
                    fa0_0 = fmaf(a0, f0, fa0_0); fa0_0 = fmaf(a1, f1, fa0_0);
                    fa0_0 = fmaf(a2, f2, fa0_0); fa0_0 = fmaf(a3, f3, fa0_0);
                    fa1_0 = fmaf(a0, f4, fa1_0); fa1_0 = fmaf(a1, f5, fa1_0);
                    fa1_0 = fmaf(a2, f6, fa1_0); fa1_0 = fmaf(a3, f7, fa1_0);

                    const half2* ah2_1 = (const half2*) (a1_ptr + k_off);
                    half2 q01 = ah2_1[run_r];
                    half2 q89 = ah2_1[run_r + 4];
                    float b0 = __low2float(q01), b1 = __high2float(q01);
                    float b2 = __low2float(q89), b3 = __high2float(q89);
                    fa0_1 = fmaf(b0, f0, fa0_1); fa0_1 = fmaf(b1, f1, fa0_1);
                    fa0_1 = fmaf(b2, f2, fa0_1); fa0_1 = fmaf(b3, f3, fa0_1);
                    fa1_1 = fmaf(b0, f4, fa1_1); fa1_1 = fmaf(b1, f5, fa1_1);
                    fa1_1 = fmaf(b2, f6, fa1_1); fa1_1 = fmaf(b3, f7, fa1_1);
                });
            float sa0 = warp_sum_a_f16(a0_ptr, ks0, ks1, lane);
            float sa1 = warp_sum_a_f16(a1_ptr, ks0, ks1, lane);
            float* red0 = sh_red + (wk * RCAP + 0) * TCOLS;
            red0[col0 + 0] = fmaf(K_INV, fa0_0, K_RESID * sa0);
            red0[col0 + 8] = fmaf(K_INV, fa1_0, K_RESID * sa0);
            float* red1 = sh_red + (wk * RCAP + 1) * TCOLS;
            red1[col0 + 0] = fmaf(K_INV, fa0_1, K_RESID * sa1);
            red1[col0 + 8] = fmaf(K_INV, fa1_1, K_RESID * sa1);
        }
        else if (nrows <= 4)
        {
            // Common 3..4 collision in speculative decoding: accumulate in registers (zero SMEM RMW).
            const half* a0_ptr = A_f16 + (size_t) rows[0] * a_stride;
            const half* a1_ptr = A_f16 + (size_t) rows[1] * a_stride;
            const half* a2_ptr = A_f16 + (size_t) rows[2] * a_stride;
            const half* a3_ptr = (nrows == 4) ? (A_f16 + (size_t) rows[3] * a_stride) : a2_ptr;
            float fa0_0 = 0.0f, fa1_0 = 0.0f;
            float fa0_1 = 0.0f, fa1_1 = 0.0f;
            float fa0_2 = 0.0f, fa1_2 = 0.0f;
            float fa0_3 = 0.0f, fa1_3 = 0.0f;
            stream_4tiles<K, HALF>(bp, slice_stride, ks0, ks1, lane, stage,
                [&] (float f0, float f1, float f2, float f3,
                     float f4, float f5, float f6, float f7, int k_off, int run_r)
                {
                    #define ACC_ROW(PTR_, F0_, F1_) \
                        do { \
                            const half2* ah2_ = (const half2*) ((PTR_) + k_off); \
                            half2 p01_ = ah2_[run_r]; \
                            half2 p89_ = ah2_[run_r + 4]; \
                            float a0_ = __low2float(p01_), a1_ = __high2float(p01_); \
                            float a2_ = __low2float(p89_), a3_ = __high2float(p89_); \
                            F0_ = fmaf(a0_, f0, F0_); F0_ = fmaf(a1_, f1, F0_); \
                            F0_ = fmaf(a2_, f2, F0_); F0_ = fmaf(a3_, f3, F0_); \
                            F1_ = fmaf(a0_, f4, F1_); F1_ = fmaf(a1_, f5, F1_); \
                            F1_ = fmaf(a2_, f6, F1_); F1_ = fmaf(a3_, f7, F1_); \
                        } while (0)
                    ACC_ROW(a0_ptr, fa0_0, fa1_0);
                    ACC_ROW(a1_ptr, fa0_1, fa1_1);
                    ACC_ROW(a2_ptr, fa0_2, fa1_2);
                    if (nrows == 4) ACC_ROW(a3_ptr, fa0_3, fa1_3);
                    #undef ACC_ROW
                });
            float sa0 = warp_sum_a_f16(a0_ptr, ks0, ks1, lane);
            float sa1 = warp_sum_a_f16(a1_ptr, ks0, ks1, lane);
            float sa2 = warp_sum_a_f16(a2_ptr, ks0, ks1, lane);
            float* red0 = sh_red + (wk * RCAP + 0) * TCOLS;
            red0[col0 + 0] = fmaf(K_INV, fa0_0, K_RESID * sa0);
            red0[col0 + 8] = fmaf(K_INV, fa1_0, K_RESID * sa0);
            float* red1 = sh_red + (wk * RCAP + 1) * TCOLS;
            red1[col0 + 0] = fmaf(K_INV, fa0_1, K_RESID * sa1);
            red1[col0 + 8] = fmaf(K_INV, fa1_1, K_RESID * sa1);
            float* red2 = sh_red + (wk * RCAP + 2) * TCOLS;
            red2[col0 + 0] = fmaf(K_INV, fa0_2, K_RESID * sa2);
            red2[col0 + 8] = fmaf(K_INV, fa1_2, K_RESID * sa2);
            if (nrows == 4)
            {
                float sa3 = warp_sum_a_f16(a3_ptr, ks0, ks1, lane);
                float* red3 = sh_red + (wk * RCAP + 3) * TCOLS;
                red3[col0 + 0] = fmaf(K_INV, fa0_3, K_RESID * sa3);
                red3[col0 + 8] = fmaf(K_INV, fa1_3, K_RESID * sa3);
            }
        }
        else
        {
            // Rare 3..ROWS collision on one expert: accumulate in sh_red to keep registers low.
            for (int r = 0; r < nrows; ++r)
            {
                float* red = sh_red + (wk * RCAP + r) * TCOLS;
                red[col0 + 0] = 0.0f;
                red[col0 + 8] = 0.0f;
            }
            stream_4tiles<K, HALF>(bp, slice_stride, ks0, ks1, lane, stage,
                [&] (float f0, float f1, float f2, float f3,
                     float f4, float f5, float f6, float f7, int k_off, int run_r)
                {
                    for (int r = 0; r < nrows; ++r)
                    {
                        const half2* ah2 = (const half2*) (A_f16 + (size_t) rows[r] * a_stride + k_off);
                        half2 p01 = ah2[run_r];
                        half2 p89 = ah2[run_r + 4];
                        float a0 = __low2float(p01), a1 = __high2float(p01);
                        float a2 = __low2float(p89), a3 = __high2float(p89);
                        float* red = sh_red + (wk * RCAP + r) * TCOLS;
                        float v0 = red[col0 + 0];
                        float v1 = red[col0 + 8];
                        v0 = fmaf(a0, f0, v0); v0 = fmaf(a1, f1, v0);
                        v0 = fmaf(a2, f2, v0); v0 = fmaf(a3, f3, v0);
                        v1 = fmaf(a0, f4, v1); v1 = fmaf(a1, f5, v1);
                        v1 = fmaf(a2, f6, v1); v1 = fmaf(a3, f7, v1);
                        red[col0 + 0] = v0;
                        red[col0 + 8] = v1;
                    }
                });
            for (int r = 0; r < nrows; ++r)
            {
                const half* ar_ptr = A_f16 + (size_t) rows[r] * a_stride;
                float sa = warp_sum_a_f16(ar_ptr, ks0, ks1, lane);
                float* red = sh_red + (wk * RCAP + r) * TCOLS;
                red[col0 + 0] = fmaf(K_INV, red[col0 + 0], K_RESID * sa);
                red[col0 + 8] = fmaf(K_INV, red[col0 + 8], K_RESID * sa);
            }
        }
    }
    __syncthreads();

    for (int o = threadIdx.x; o < TCOLS * nrows; o += DP4A_THREADS)
    {
        const int r = o / TCOLS;
        const int c = o % TCOLS;
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < WKK; ++j)
            sum += sh_red[(j * RCAP + r) * TCOLS + c];
        const size_t idx = (size_t) rows[r] * c_stride + group * TCOLS + c;
        if (c_f32) ((float*) C)[idx] = sum;
        else       ((half*)  C)[idx] = __float2half_rn(sum);
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------------------
// Kernel A: gate/up GEMV + chunk epilogue (drop-in compatible with exl3_moe_coop_a_kernel)

template <int K, bool HALF, bool WIDE, bool BSZ1>
__global__ __launch_bounds__(DP4A_THREADS)
void exl3_moe_coop_dp4a_a_kernel(const MoeCoopParams p)
{
    constexpr int TCOLS = dp4a_tcols<WIDE>();
    constexpr int GPC = dp4a_gpc<WIDE>();
    extern __shared__ uint32_t smem_dyn[];
    uint32_t* sm = smem_dyn;
    const bool stage_f32 = BSZ1 && (p.Hi <= DP4A_MAX_STAGE_F32);
    float* sh_A_f32 = stage_f32 ? (float*) sm : nullptr;
    half*  sh_A_f16 = (BSZ1 && !stage_f32) ? (half*) sm : nullptr;
    if constexpr (BSZ1) sm += stage_f32 ? p.Hi : (p.Hi / 2);
    float* sh_red = (float*) sm;
    sm += dp4a_smem_red_bytes<BSZ1>() / 4;
    uint32_t* sh_stage = HALF ? sm : nullptr;

    __shared__ int sh_flag;
    __shared__ int sh_res[4];
    __shared__ int sh_rows[ROWS];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nproj = p.gated ? 2 : 1;
    const int ng = p.I / TCOLS;

    for (int i = blockIdx.x * DP4A_THREADS + threadIdx.x; i < p.ctr_b_len; i += gridDim.x * DP4A_THREADS)
        p.ctr_b[i] = 0;

    const int item = blockIdx.x;
    const bool is_gate = p.gated && (item % nproj) == 0;
    const int rem = item / nproj;
    const int ks = rem % p.ksplit_a;
    const int rem2 = rem / p.ksplit_a;
    const int run_idx = rem2 / ng;
    const int group = rem2 % ng;
    int nrows = 0;
    if (!read_run(p, run_idx, sh_rows, nrows, sh_res))
    {
        if (!p.a_global && run_idx < p.bsz * p.topk && !is_gate && ks == 0 && run_idx % p.topk == 0)
        {
            const int row = run_idx / p.topk;
            if (token_active_slots(p, row) == 0)
                for (int oc = group + warp * ng; oc < p.Ho / 128; oc += ng * DP4A_WARPS)
                    write_empty_row_chunk(p, row, oc, lane);
        }
        return;
    }
    const int local = slot_info(p, sh_rows[0]).local;
    const int kslices_all = p.Hi / 16;
    const int k_begin = kslices_all * ks / p.ksplit_a;
    const int k_end = kslices_all * (ks + 1) / p.ksplit_a;

    const half* suh = (const half*) (is_gate ? p.g_suh : p.u_suh)[local];
    const float* A_f32 = nullptr;
    const half*  A_f16 = nullptr;
    size_t a_stride = 0;
    if constexpr (BSZ1)
    {
        const SlotInfo si = slot_info(p, sh_rows[0]);
        if (stage_f32)
        {
            for (int c = warp; c < p.Hi / 128; c += DP4A_WARPS)
                rotate_chunk_f32(p, si.row, suh, c, sh_A_f32, lane);
            __syncthreads();
            A_f32 = sh_A_f32;
        }
        else
        {
            for (int c = warp; c < p.Hi / 128; c += DP4A_WARPS)
                rotate_chunk(p, si.row, suh, c, sh_A_f16, lane);
            __syncthreads();
            A_f16 = sh_A_f16;
        }
    }
    else
    {
        A_f16 = is_gate ? p.had_g : p.had_u;
        a_stride = (size_t) p.Hi;
    }

    {
        const uint32_t* B32 = (const uint32_t*) (is_gate ? p.g_trellis : p.u_trellis)[local];
        const size_t part = (size_t) ks * (p.bsz * p.topk) * p.I * (p.gu_f32 ? 4 : 2);
        void* C = (void*) (((char*) (is_gate ? p.gu_g : p.gu_u)) + part);
        dp4a_gemv_tile<K, HALF, WIDE, BSZ1>(B32, A_f32, A_f16, a_stride, sh_rows, nrows, C, p.I, p.gu_f32,
                                            k_begin, k_end, p.I / 16, group, sh_red, sh_stage);
    }

    const int chunk = group / GPC;
    for (int r = 0; r < nrows; ++r)
    {
        const int s = sh_rows[r];
        if (!arrive_last(p.ctr_a + (size_t) s * (p.I / 128) + chunk, GPC * nproj * p.ksplit_a, &sh_flag)) continue;
        if (p.dbg & 1) continue;
        if (warp == 0)
        {
            const int col = chunk * 128 + lane * 4;
            const size_t off = (size_t) s * p.I + col;
            const size_t pstride = (size_t) (p.bsz * p.topk) * p.I;

            auto load_sum = [&] (const void* buf, float& v0, float& v1, float& v2, float& v3)
            {
                v0 = v1 = v2 = v3 = 0.0f;
                for (int q = 0; q < p.ksplit_a; ++q)
                {
                    float t0, t1, t2, t3;
                    if (p.gu_f32) load_f4_cg(((const float*) buf) + q * pstride + off, t0, t1, t2, t3);
                    else          load_h4_cg(((const half*) buf) + q * pstride + off, t0, t1, t2, t3);
                    v0 += t0; v1 += t1; v2 += t2; v3 += t3;
                }
            };
            float u0, u1, u2, u3;
            load_sum(p.gu_u, u0, u1, u2, u3);
            had128(u0, u1, u2, u3, lane);
            scale_h4(((const half*) p.u_svh[local]) + col, u0, u1, u2, u3);
            if (p.u_bias) add_h4(((const half*) p.u_bias[local]) + col, u0, u1, u2, u3);

            float g0 = u0, g1 = u1, g2 = u2, g3 = u3;
            if (p.gated)
            {
                load_sum(p.gu_g, g0, g1, g2, g3);
                had128(g0, g1, g2, g3, lane);
                scale_h4(((const half*) p.g_svh[local]) + col, g0, g1, g2, g3);
                if (p.g_bias) add_h4(((const half*) p.g_bias[local]) + col, g0, g1, g2, g3);
            }

            float a0 = act_gate(p.act, p.gated, g0, u0, p.act_limit, p.act_limit2);
            float a1 = act_gate(p.act, p.gated, g1, u1, p.act_limit, p.act_limit2);
            float a2 = act_gate(p.act, p.gated, g2, u2, p.act_limit, p.act_limit2);
            float a3 = act_gate(p.act, p.gated, g3, u3, p.act_limit, p.act_limit2);

            scale_h4(((const half*) p.d_suh[local]) + col, a0, a1, a2, a3);
            had128(a0, a1, a2, a3, lane);
            store_h4(p.act_out + off, a0, a1, a2, a3);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------------------
// Kernel B: down GEMV + token-chunk reduction & shared-expert merge

template <int K, bool HALF, bool WIDE, bool BSZ1>
__global__ __launch_bounds__(DP4A_THREADS)
void exl3_moe_coop_dp4a_b_kernel(const MoeCoopParams p)
{
    constexpr int TCOLS = dp4a_tcols<WIDE>();
    constexpr int GPC = dp4a_gpc<WIDE>();
    extern __shared__ uint32_t smem_dyn[];
    uint32_t* sm = smem_dyn;
    const bool stage_f32 = BSZ1 && (p.I <= DP4A_MAX_STAGE_F32);
    float* sh_A_f32 = stage_f32 ? (float*) sm : nullptr;
    if (stage_f32) sm += p.I;
    float* sh_red = (float*) sm;
    sm += dp4a_smem_red_bytes<BSZ1>() / 4;
    uint32_t* sh_stage = HALF ? sm : nullptr;
    if constexpr (HALF) sm += dp4a_smem_stage_bytes<K, HALF>() / 4;
    float* sh_part = (float*) sm;

    __shared__ int sh_flag;
    __shared__ int sh_n_active;
    __shared__ float sh_gate;
    __shared__ int sh_res[4];
    __shared__ int sh_rows[ROWS];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = p.Ho / TCOLS;

    for (int i = blockIdx.x * DP4A_THREADS + threadIdx.x; i < p.ctr_a_len; i += gridDim.x * DP4A_THREADS)
        p.ctr_a[i] = 0;

    const int item = blockIdx.x;
    const int ks = item % p.ksplit_b;
    const int rem = item / p.ksplit_b;
    const int run_idx = rem / ng;
    const int group = rem % ng;
    int nrows = 0;
    if (!read_run(p, run_idx, sh_rows, nrows, sh_res)) return;
    const int local = slot_info(p, sh_rows[0]).local;
    const int kslices_all = p.I / 16;
    const int k_begin = kslices_all * ks / p.ksplit_b;
    const int k_end = kslices_all * (ks + 1) / p.ksplit_b;

    const float* A_f32 = nullptr;
    const half*  A_f16 = nullptr;
    size_t a_stride = 0;
    if constexpr (BSZ1)
    {
        const half* src = p.act_out + (size_t) sh_rows[0] * p.I;
        if (stage_f32)
        {
            // Stage half -> float once in SMEM so the inner loop has zero F2F conversions
            const uint2* src2 = (const uint2*) src;
            float4* dst4 = (float4*) sh_A_f32;
            const int n4 = p.I >> 2;
            for (int i = threadIdx.x; i < n4; i += DP4A_THREADS)
            {
                float v0, v1, v2, v3;
                unpack_h4(src2[i], v0, v1, v2, v3);
                dst4[i] = make_float4(v0, v1, v2, v3);
            }
            __syncthreads();
            A_f32 = sh_A_f32;
        }
        else
        {
            A_f16 = src;
        }
    }
    else
    {
        A_f16 = p.act_out;
        a_stride = (size_t) p.I;
    }

    {
        const uint32_t* B32 = (const uint32_t*) p.d_trellis[local];
        float* C = p.d_out + (size_t) ks * (p.bsz * p.topk) * p.Ho;
        dp4a_gemv_tile<K, HALF, WIDE, BSZ1>(B32, A_f32, A_f16, a_stride, sh_rows, nrows, C, p.Ho, true,
                                            k_begin, k_end, p.Ho / 16, group, sh_red, sh_stage);
    }

    const int chunk = group / GPC;
    for (int r = 0; r < nrows; ++r)
    {
        const int s = sh_rows[r];
        const int row = s / p.topk;

        if (threadIdx.x == 0)
        {
            int n = 0;
            for (int k = 0; k < p.topk; ++k)
                n += slot_info(p, row * p.topk + k).active ? 1 : 0;
            sh_n_active = n;
        }
        __syncthreads();
        if (!arrive_last(p.ctr_b + (size_t) row * (p.Ho / 128) + chunk, sh_n_active * GPC * p.ksplit_b, &sh_flag)) continue;
        if (p.dbg & 2) continue;

        const int col = chunk * 128 + lane * 4;

        if (p.sh_gate_w)
        {
            const half* xr = p.x + (size_t) row * p.x_stride;
            float dot = 0.0f;
            for (int i = threadIdx.x * 2; i < p.H; i += DP4A_THREADS * 2)
            {
                half2 xv = *((const half2*) (xr + i));
                half2 wv = *((const half2*) (p.sh_gate_w + i));
                dot += __low2float(xv) * __low2float(wv) + __high2float(xv) * __high2float(wv);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                dot += __shfl_xor_sync(0xffffffffu, dot, o);
            if (lane == 0) sh_part[warp] = dot;
            __syncthreads();
            if (threadIdx.x == 0)
            {
                float tt = 0.0f;
                for (int w = 0; w < DP4A_WARPS; ++w) tt += sh_part[w];
                sh_gate = 1.0f / (1.0f + __expf(-tt));
            }
            __syncthreads();
        }

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int k = warp; k < p.topk; k += DP4A_WARPS)
        {
            const int sk = row * p.topk + k;
            const SlotInfo sj = slot_info(p, sk);
            if (!sj.active) continue;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            for (int q = 0; q < p.ksplit_b; ++q)
            {
                float t0, t1, t2, t3;
                load_f4_cg(p.d_out + ((size_t) q * (p.bsz * p.topk) + sk) * p.Ho + col, t0, t1, t2, t3);
                v0 += t0; v1 += t1; v2 += t2; v3 += t3;
            }
            had128(v0, v1, v2, v3, lane);
            scale_h4(((const half*) p.d_svh[sj.local]) + col, v0, v1, v2, v3);
            if (p.d_bias) add_h4(((const half*) p.d_bias[sj.local]) + col, v0, v1, v2, v3);
            o0 += sj.w * v0;
            o1 += sj.w * v1;
            o2 += sj.w * v2;
            o3 += sj.w * v3;
        }
        float* part = sh_part + warp * 128 + lane * 4;
        part[0] = o0; part[1] = o1; part[2] = o2; part[3] = o3;
        __syncthreads();
        if (warp == 0)
        {
            o0 = 0.0f; o1 = 0.0f; o2 = 0.0f; o3 = 0.0f;
            #pragma unroll
            for (int w = 0; w < DP4A_WARPS; ++w)
            {
                const float* q = sh_part + w * 128 + lane * 4;
                o0 += q[0]; o1 += q[1]; o2 += q[2]; o3 += q[3];
            }
            if (p.sh_out)
            {
                const float gv = p.sh_gate_w ? sh_gate : 1.0f;
                const float* sh = p.sh_out + (size_t) row * p.H + col;
                if (col + 0 < p.H) o0 += gv * sh[0];
                if (col + 1 < p.H) o1 += gv * sh[1];
                if (col + 2 < p.H) o2 += gv * sh[2];
                if (col + 3 < p.H) o3 += gv * sh[3];
            }
            float* dst = p.out + (size_t) row * p.out_stride + col;
            if (col + 3 < p.H_out)
                *((float4*) dst) = make_float4(o0, o1, o2, o3);
            else
            {
                if (col + 0 < p.H_out) dst[0] = o0;
                if (col + 1 < p.H_out) dst[1] = o1;
                if (col + 2 < p.H_out) dst[2] = o2;
            }
        }
        __syncthreads();
    }
}

static bool pick_dp4a_wide(int base_128, bool bsz1, int device, int wide_override)
{
    if (wide_override >= 0) return wide_override != 0;
    if (!bsz1) return false;
    int cc = DevCtx::instance().get_cc(device);
    int sms = DevCtx::instance().get_num_sms(device);
    return (cc < CC_ADA) && (base_128 >= 2 * sms);
}

}  // namespace exl3_moe_coop_dp4a_ns

MoeCoopDp4aKernel exl3_moe_coop_dp4a_select_a(float K_gu, int cb, int Hi, int I, int slots, bool bsz1, int device, int wide_override)
{
    using namespace exl3_moe_coop_dp4a_ns;
    if (!exl3_moe_coop_dp4a_enabled() || cb != 2) return { nullptr, 0, 0, 0 };
    const BitsK bk = bits_from_K(K_gu);
    if (bk.half) { if (bk.bits < 1 || bk.bits > 3) return { nullptr, 0, 0, 0 }; }
    else         { if (bk.bits < 1 || bk.bits > 4) return { nullptr, 0, 0, 0 }; }

    const bool wide = pick_dp4a_wide(slots * 2 * (I / 128), bsz1, device, wide_override);
    const int tcols = wide ? 128 : 64;

    #define DISPATCH_A(K_, H_) \
        do { \
            if (bsz1) { \
                int smem = dp4a_smem_a_bytes<K_, H_, true>(Hi); \
                if (smem > 98 * 1024) return { nullptr, 0, 0, 0 }; \
                void* fn = wide ? (void*) exl3_moe_coop_dp4a_a_kernel<K_, H_, true, true> \
                                : (void*) exl3_moe_coop_dp4a_a_kernel<K_, H_, false, true>; \
                return { fn, smem, tcols, DP4A_THREADS }; \
            } else { \
                int smem = dp4a_smem_a_bytes<K_, H_, false>(Hi); \
                if (smem > 98 * 1024) return { nullptr, 0, 0, 0 }; \
                void* fn = wide ? (void*) exl3_moe_coop_dp4a_a_kernel<K_, H_, true, false> \
                                : (void*) exl3_moe_coop_dp4a_a_kernel<K_, H_, false, false>; \
                return { fn, smem, tcols, DP4A_THREADS }; \
            } \
        } while (0)

    if (bk.half)
    {
        switch (bk.bits)
        {
            case 1: DISPATCH_A(1, true);
            case 2: DISPATCH_A(2, true);
            case 3: DISPATCH_A(3, true);
        }
    }
    else
    {
        switch (bk.bits)
        {
            case 1: DISPATCH_A(1, false);
            case 2: DISPATCH_A(2, false);
            case 3: DISPATCH_A(3, false);
            case 4: DISPATCH_A(4, false);
        }
    }
    #undef DISPATCH_A
    return { nullptr, 0, 0, 0 };
}

MoeCoopDp4aKernel exl3_moe_coop_dp4a_select_b(float K_d, int cb, int I, int Ho, int slots, bool bsz1, int device, int wide_override)
{
    using namespace exl3_moe_coop_dp4a_ns;
    if (!exl3_moe_coop_dp4a_enabled() || cb != 2) return { nullptr, 0, 0, 0 };
    const BitsK bk = bits_from_K(K_d);
    if (bk.half) { if (bk.bits < 1 || bk.bits > 3) return { nullptr, 0, 0, 0 }; }
    else         { if (bk.bits < 1 || bk.bits > 4) return { nullptr, 0, 0, 0 }; }

    const bool wide = pick_dp4a_wide(slots * (Ho / 128), bsz1, device, wide_override);
    const int tcols = wide ? 128 : 64;

    #define DISPATCH_B(K_, H_) \
        do { \
            if (bsz1) { \
                int smem = dp4a_smem_b_bytes<K_, H_, true>(I); \
                if (smem > 98 * 1024) return { nullptr, 0, 0, 0 }; \
                void* fn = wide ? (void*) exl3_moe_coop_dp4a_b_kernel<K_, H_, true, true> \
                                : (void*) exl3_moe_coop_dp4a_b_kernel<K_, H_, false, true>; \
                return { fn, smem, tcols, DP4A_THREADS }; \
            } else { \
                int smem = dp4a_smem_b_bytes<K_, H_, false>(I); \
                if (smem > 98 * 1024) return { nullptr, 0, 0, 0 }; \
                void* fn = wide ? (void*) exl3_moe_coop_dp4a_b_kernel<K_, H_, true, false> \
                                : (void*) exl3_moe_coop_dp4a_b_kernel<K_, H_, false, false>; \
                return { fn, smem, tcols, DP4A_THREADS }; \
            } \
        } while (0)

    if (bk.half)
    {
        switch (bk.bits)
        {
            case 1: DISPATCH_B(1, true);
            case 2: DISPATCH_B(2, true);
            case 3: DISPATCH_B(3, true);
        }
    }
    else
    {
        switch (bk.bits)
        {
            case 1: DISPATCH_B(1, false);
            case 2: DISPATCH_B(2, false);
            case 3: DISPATCH_B(3, false);
            case 4: DISPATCH_B(4, false);
        }
    }
    #undef DISPATCH_B
    return { nullptr, 0, 0, 0 };
}
