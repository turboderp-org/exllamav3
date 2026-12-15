#pragma once

// Shared-memory, register-cached alternating MUL1 fractional quantizer for CUDA (sm_80+).
// Adapted from the gfx1201 specialization (rocm/quant/quantize_tiles_frac_rdna.cuh):
// each of 1,024 threads decodes 32 half2 codebook pairs once per tile and keeps the active
// wide + narrow cost frontiers in dynamic shared memory (24 / 48 / 96 KiB for 3.5 / 2.5 / 1.5 bpw),
// double-buffered so every step needs only a single __syncthreads() and zero pending-cost registers.
// Winning branches pack into one coalesced uint32_t per thread and step (4 KiB = QTF_HISTORY_WORDS).
#include "comp_units/quantize_tiles_instances.cuh"
#include "quantize_tiles_kernel.cuh"

template <int KIN, int KOUT, int V, bool TRACE>
__device__ __forceinline__ uint32_t qt_frac_opt_transition(
    half2 x, const half* __restrict__ costs, half* __restrict__ next, const half2 (&values)[32])
{
    constexpr int NT = QTF_OPT_THREADS;
    constexpr int edges = 65536 >> KOUT;
    constexpr int branches = 1 << KOUT;
    constexpr int groups = edges / (2 * V * NT);
    static_assert(groups * V * branches == 32 && 2 * V <= (1 << KIN));
    static_assert(groups * V * 2 * KOUT <= 32);

    uint32_t history = 0;
    #pragma unroll
    for (int g = 0; g < groups; ++g)
    {
        int edge = (g * NT + threadIdx.x) * 2 * V;
        uint32_t lo[V], hi[V];
        half2 best[V];
        #pragma unroll
        for (int j = 0; j < V; ++j)
        {
            lo[j] = hi[j] = 0x7c000000u;
            best[j] = half2_uint32(0x7c007c00u).as_half2;
        }
        #pragma unroll
        for (int b = 0; b < branches; ++b)
        {
            half2 old = __half2half2(costs[(b * edges + edge) >> KIN]);
            #pragma unroll
            for (int j = 0; j < V; ++j)
            {
                half2 d = __hsub2(values[(b * groups + g) * V + j], x);
                half2 e = __hfma2(d, d, old);
                if constexpr (TRACE)
                {
                    // Nonnegative fp16 costs sort as unsigned bits; ties break to the lowest branch.
                    uint32_t c = half2_uint32(e).as_uint32;
                    lo[j] = min(lo[j], (c << 16) | b);
                    hi[j] = min(hi[j], (c & 0xffff0000u) | b);
                }
                else
                {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                    best[j] = __hmin2(best[j], e);
#else
                    uint32_t c = half2_uint32(e).as_uint32;
                    lo[j] = min(lo[j], c << 16);
                    hi[j] = min(hi[j], c & 0xffff0000u);
#endif
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < V; ++j)
        {
            uint32_t pair;
            if constexpr (TRACE)
            {
                int shift = 2 * (g * V + j) * KOUT;
                history |= ((lo[j] & (branches - 1)) | ((hi[j] & (branches - 1)) << KOUT)) << shift;
                pair = (lo[j] >> 16) | (hi[j] & 0xffff0000u);
            }
            else
            {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                pair = half2_uint32(best[j]).as_uint32;
#else
                pair = (lo[j] >> 16) | (hi[j] & 0xffff0000u);
#endif
            }
            reinterpret_cast<uint32_t*>(next + edge)[j] = pair;
        }
    }
    return history;
}

template <int K, int V>
__device__ __forceinline__ uint32_t qt_frac_opt_window(const uint32_t* __restrict__ history, int i, uint32_t edge)
{
    constexpr int NT = QTF_OPT_THREADS;
    int kout = K + 1 - (i & 1);
    int thread = (edge / (2 * V)) % NT;
    int slot = (edge / (2 * V * NT)) * (2 * V) + (edge % (2 * V));
    uint32_t b = (history[i * NT + thread] >> (slot * kout)) & ((1u << kout) - 1);
    return (b << (16 - kout)) | edge;
}

template <int K>
__global__ __launch_bounds__(QTF_OPT_THREADS, 1)
void quantize_tiles_frac_opt_kernel(
    const float* __restrict__ in, float* __restrict__ out, uint16_t* __restrict__ ids,
    half*, uint16_t* __restrict__ hist, const half2*, const int)
{
    constexpr int NT = QTF_OPT_THREADS;
    static_assert(K >= 1 && K <= 3);
    constexpr int V = K == 1 ? 1 : 2;
    constexpr int N = 65536 >> K;
    extern __shared__ uint32_t shared[];
    half* wide = reinterpret_cast<half*>(shared);
    half* narrow = wide + N;
    const int t = threadIdx.x;
    const int base = blockIdx.x * 256;
    uint32_t* history = reinterpret_cast<uint32_t*>(hist) + (size_t) base * NT;

    half2 values[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j)
    {
        uint32_t s = 2 * (((j / V) * NT + t) * V + (j % V));
        values[j] = decode_3inst_2<2>(s, s + 1);
    }

    for (int pass = 0; pass < 2; ++pass)
    {
        const int start = pass ? (int) shared[0] : 0;
        if (pass) __syncthreads();
        #pragma unroll
        for (int i = t; i < N / 2; i += NT)
        {
            uint32_t a = !pass || start == i * 2 ? 0 : 0x7c00;
            uint32_t b = !pass || start == i * 2 + 1 ? 0 : 0x7c00;
            shared[i] = a | (b << 16);
        }
        __syncthreads();

        #pragma unroll 2
        for (int i = 0; i < 256; ++i)
        {
            const int r = i ^ (pass ? 0 : 128);
            half2 x = __half2half2(__float2half_rn(in[base + r]));
            if (pass || i >= 128)
                history[r * NT + t] = (i & 1)
                    ? qt_frac_opt_transition<K + 1, K, V, true>(x, narrow, wide, values)
                    : qt_frac_opt_transition<K, K + 1, V, true>(x, wide, narrow, values);
            else if (i & 1)
                qt_frac_opt_transition<K + 1, K, V, false>(x, narrow, wide, values);
            else
                qt_frac_opt_transition<K, K + 1, V, false>(x, wide, narrow, values);
            __syncthreads();
        }

        if (!pass)
        {
            uint32_t best = 0x7c00ffffu;
            for (int e = t; e < N; e += NT)
            {
                unsigned v = e & 1023;
                unsigned rank = ((__brev(v >> 5) >> 27) << 10) | ((__brev(v & 31) >> 27) << 5) | (e >> 10);
                best = min(best, ((uint32_t) __half_as_ushort(wide[e]) << 16) | rank);
            }
            best = qt_warp_min(best);
            __syncthreads();
            if ((t & 31) == 0) shared[t >> 5] = best;
            __syncthreads();
            if (t < 32)
            {
                best = qt_warp_min(shared[t]);
                if (t == 0)
                {
                    unsigned rank = best & 65535;
                    unsigned v = ((__brev(rank >> 10) >> 27) << 5) | (__brev((rank >> 5) & 31) >> 27);
                    uint32_t edge = best >= 0x7c000000u ? 0 : (((rank & 31) << 10) | v);
                    #pragma unroll 1
                    for (int i = 127; i >= 0; --i)
                        edge = qt_frac_opt_window<K, V>(history, i, edge) >> (K + (i & 1));
                    shared[0] = edge;
                }
            }
        }
        else if (t == 0)
        {
            uint32_t edge = start;
            #pragma unroll 1
            for (int i = 255; i >= 0; --i)
            {
                uint32_t code = qt_frac_opt_window<K, V>(history, i, edge);
                shared[i] = code;
                edge = code >> (K + (i & 1));
            }
        }
        __syncthreads();
    }
    if (t < 256)
    {
        uint32_t code = shared[t];
        ids[base + t] = (uint16_t) code;
        out[base + t] = __half2float(decode_3inst<2>(code));
    }
}
