#pragma once

// Grouped predecessor-reusing dense integer trellis solver for CUDA (sm_80+).
// Adapted from the gfx1201 specialization (rocm/quant/quantize_tiles_rdna.cuh):
// - V adjacent state pairs share one predecessor SMEM load per branch (2x-4x fewer SMEM loads).
// - First half of the rolled pass uses __hmin2 cost-only updates (no branch tracking).
// - K = 1..4 pack each thread's decisions into a single 32-bit word per step (2x-4x smaller history).
// - K = 1..8 register-cache decoded codebook values across all 512 steps (including K = 1 and K = 6).

__host__ __device__ constexpr int qt_grouped_pairs(int K)
{
    if (K == 1) return 1;
    return K == 2 || K == 6 ? 2 : 4;
}

template <int K, int NT>
__device__ __forceinline__ int qt_branch_grouped(const uint8_t* __restrict__ history, int ri, int edge)
{
    constexpr int width = 2 * qt_grouped_pairs(K);
    int thread = (edge / width) % NT;
    int slot = edge / (width * NT) * width + edge % width;
    const uint8_t* ptr = history + 4 * (ri * NT + thread);
    uint32_t word;
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0)
        word = *reinterpret_cast<const uint32_t*>(ptr);
    else
    {
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
        word = (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
    }
    return (word >> (slot * K)) & ((1 << K) - 1);
}

template <int K, int cb, int NT, typename Solve>
__device__ __forceinline__ void qt_solve_grouped
(
    const float* __restrict__ input,
    half* __restrict__ costs,
    uint8_t* __restrict__ history,
    const half2* __restrict__ lut,
    Solve& solve
)
{
    constexpr int edges = 65536 >> K;
    constexpr int V = qt_grouped_pairs(K);
    constexpr int lanes = edges >= 2 * NT * V ? 1 : (2 * NT * V / edges);
    constexpr int groups = edges * lanes / (2 * NT * V);
    constexpr int choices = (1 << K) / lanes;
    static_assert(2 * V <= (1 << K) && groups * 2 * NT * V == edges * lanes);
    static_assert(lanes <= 32 && choices * lanes == (1 << K));

    // Match the default CUDA kernel's NaN/inf sentinel behavior.
    constexpr bool first_wins = K <= 3 || K == 6;
    constexpr uint32_t initial = first_wins ? 0x7c000000u : K <= 5 ? 0x7c00ffffu : 0xffffffffu;
    const int thread = threadIdx.x;
    const int lane = thread % lanes;
    const bool hist_aligned4 = (reinterpret_cast<uintptr_t>(history) & 3u) == 0;
    auto first_edge = [&](int g) { return 2 * V * ((g * NT + thread) / lanes); };

    half2 values[groups][choices][V];
    #pragma unroll
    for (int g = 0; g < groups; ++g)
        #pragma unroll
        for (int c = 0; c < choices; ++c)
            #pragma unroll
            for (int j = 0; j < V; ++j)
            {
                int state = (c * lanes + lane) * edges + first_edge(g) + 2 * j;
                if constexpr (K == 6) values[g][c][j] = __ldg(lut + state / 2);
                else values[g][c][j] = decode_3inst_2<cb>(state, state + 1);
            }

    enum Stage { cost_only, fixed_start, trace };
    auto advance = [&](Stage mode, int begin, int end, int roll, int pre_state)
    {
        const bool track_branch = mode != cost_only;
        #pragma unroll 1
        for (int i = begin; i < end; ++i)
        {
            const int ri = i ^ roll;
            const half2 w = __half2half2(__float2half_rn(__ldg(input + ri)));
            constexpr int stride = K == 1 ? 0 : edges;
            const half* old = costs + (i & 1) * stride;
            half* next = costs + ((i + 1) & 1) * stride;
            const bool write_history = pre_state >= 0 || ri < 128;
            uint32_t pending[groups], word = 0;
            #pragma unroll
            for (int g = 0; g < groups; ++g)
            {
                const int out = first_edge(g);
                uint32_t lo[V], hi[V];
                half2 best[V];
                #pragma unroll
                for (int j = 0; j < V; ++j)
                {
                    lo[j] = hi[j] = initial;
                    best[j] = half2_uint32(0x7c007c00u).as_half2;
                }
                #pragma unroll
                for (int c = 0; c < choices; ++c)
                {
                    const int branch = c * lanes + lane;
                    const int pred = (branch * edges + out) >> K;
                    half2 base = __half2half2(old[pred]);
                    #pragma unroll
                    for (int j = 0; j < V; ++j)
                    {
                        half2 d = __hsub2(values[g][c][j], w);
                        half2 cost;
                        if (mode == fixed_start)
                            cost = pred == pre_state ? __hmul2(d, d) : __half2half2(H_INF);
                        else
                            cost = __hfma2(d, d, base);
                        if (track_branch)
                        {
                            uint32_t key = half2_uint32(cost).as_uint32;
                            lo[j] = min(lo[j], (key << 16) | branch);
                            hi[j] = min(hi[j], (key & 0xffff0000u) | branch);
                        }
                        else
                        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            best[j] = __hmin2(best[j], cost);
#else
                            uint32_t key = half2_uint32(cost).as_uint32;
                            lo[j] = min(lo[j], key << 16);
                            hi[j] = min(hi[j], key & 0xffff0000u);
#endif
                        }
                    }
                }
                #pragma unroll
                for (int j = 0; j < V; ++j)
                {
                    #pragma unroll
                    for (int d = lanes / 2; d; d >>= 1)
                    {
                        lo[j] = min(lo[j], __shfl_xor_sync(0xffffffff, lo[j], d));
                        hi[j] = min(hi[j], __shfl_xor_sync(0xffffffff, hi[j], d));
                    }
                    uint32_t pair;
                    if (track_branch)
                        pair = (lo[j] >> 16) | (hi[j] & 0xffff0000u);
                    else
                    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        pair = half2_uint32(best[j]).as_uint32;
#else
                        pair = (lo[j] >> 16) | (hi[j] & 0xffff0000u);
#endif
                    }
                    if constexpr (K <= 4)
                    {
                        static_assert(lanes == 1 && 2 * V * groups * K <= 32);
                        constexpr int mask = (1 << K) - 1;
                        word |= ((lo[j] & mask) | ((hi[j] & mask) << K)) << (2 * (g * V + j) * K);
                        if constexpr (K == 1) pending[g] = pair;
                        else reinterpret_cast<uint32_t*>(next + out)[j] = pair;
                    }
                    else if (lane == j % lanes)
                    {
                        reinterpret_cast<uint32_t*>(next + out)[j] = pair;
                        if (write_history)
                            reinterpret_cast<uint16_t*>(history + ri * edges + out)[j] =
                                (lo[j] & 255) | ((hi[j] & 255) << 8);
                    }
                }
            }
            if (K <= 4 && track_branch)
            {
                uint8_t* dst = history + 4 * (ri * NT + thread);
                if (hist_aligned4)
                    *reinterpret_cast<uint32_t*>(dst) = word;
                else
                {
                    uint16_t* d16 = reinterpret_cast<uint16_t*>(dst);
                    d16[0] = (uint16_t) word;
                    d16[1] = (uint16_t) (word >> 16);
                }
            }
            if constexpr (K == 1)
            {
                __syncthreads();
                #pragma unroll
                for (int g = 0; g < groups; ++g)
                    reinterpret_cast<uint32_t*>(next)[g * NT + thread] = pending[g];
            }
            __syncthreads();
        }
    };

    auto forward = [&](int roll, int pre_state)
    {
        if (pre_state >= 0) __syncthreads();
        for (int e = thread; e < edges; e += NT)
            costs[e] = __ushort_as_half(pre_state < 0 || pre_state == e ? 0 : 0x7c00);
        __syncthreads();

        int begin = 0;
        if (lanes == 1 && roll)
        {
            advance(cost_only, 0, 128, 128, -1);
            begin = 128;
        }
        if (!first_wins && pre_state >= 0)
        {
            advance(fixed_start, 0, 1, 0, pre_state);
            begin = 1;
        }
        advance(trace, begin, 256, roll, pre_state);
    };
    solve(forward);
}
