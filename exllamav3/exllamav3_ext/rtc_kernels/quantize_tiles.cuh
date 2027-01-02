// Runtime-compiled (NVRTC / hipRTC) EXL3 trellis quantizer & conversion kernels.
//
// Compile-time defines:
//   KERNEL_KIND:
//     0 = quantize_tiles_generic_rtc       (K_BITS, K_CB, K_LT, K_NT, K_MIN_BLKS)
//     1 = quantize_tiles_opt_rtc           (K_BITS, K_CB, K_LT, K_GROUPED, K_NT)
//     2 = quantize_tiles_frac_generic_rtc  (K_KA, K_MASK)
//     3 = quantize_tiles_frac_opt_rtc      (K_KA)
//     4 = quantize_codebook_rtc            (K_CB)
//     5 = decode_rtc                       (K_FP32, K_CB)
//     6 = test_distribution_rtc            (K_CB)

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_codebook.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#if RTC_ROCM
    #define QT_SHARED_COSTS_MIN_K 3
    #define QT_OPTIMIZED_COSTS_ONLY 1
#else
    #define QT_SHARED_COSTS_MIN_K 2
    #define QT_OPTIMIZED_COSTS_ONLY 0
#endif

#define QT_H_INF_U16 0x7c00u
#define QT_H_INF_U32 0x7c007c00u
#define QTF_HISTORY_WORDS 2048

namespace rtc_qt_ns {

RTC_INLINE rtc_half  h_inf()  { return rtc_h_from_u16(QT_H_INF_U16); }
RTC_INLINE rtc_half2 h2_inf() { return rtc_h2_from_u32(QT_H_INF_U32); }

RTC_INLINE u32 min_u32(u32 a, u32 b) { return a < b ? a : b; }

__device__ constexpr int qt_grouped_pairs(int K)
{
    if (K == 1) return 1;
    return (K == 2 || K == 6) ? 2 : 4;
}

__device__ constexpr int qt_history_stride(int K, int NT, bool grouped)
{
    if (grouped && K <= 4) return 4 * NT;
    return (65536 >> K) / (K == 1 ? 8 : 1);
}

__device__ constexpr int qt_frac_branch_bits(int kout) { return kout == 3 ? 4 : kout; }

RTC_INLINE u32 load_u32_unaligned(const u8* ptr)
{
    if (((u64) ptr & 3u) == 0u)
        return *reinterpret_cast<const u32*>(ptr);
    const u16* p16 = reinterpret_cast<const u16*>(ptr);
    return (u32) p16[0] | ((u32) p16[1] << 16);
}

RTC_INLINE void store_u32_unaligned(u8* ptr, u32 word)
{
    if (((u64) ptr & 3u) == 0u)
        *reinterpret_cast<u32*>(ptr) = word;
    else
    {
        u16* p16 = reinterpret_cast<u16*>(ptr);
        p16[0] = (u16) word;
        p16[1] = (u16) (word >> 16);
    }
}

template <int K, int NT>
RTC_INLINE int qt_branch_grouped(const u8* __restrict__ history, int ri, int edge)
{
    constexpr int width = 2 * qt_grouped_pairs(K);
    int thread = (edge / width) % NT;
    int slot = edge / (width * NT) * width + edge % width;
    u32 word = load_u32_unaligned(history + 4 * (ri * NT + thread));
    return (int) ((word >> (slot * K)) & ((1u << K) - 1u));
}

template <int K, int cb, int NT, typename Solve>
RTC_INLINE void qt_solve_grouped(
    const float* __restrict__ & input,
    rtc_half* __restrict__ costs,
    u8* __restrict__ history,
    const rtc_half2* __restrict__ lut,
    Solve& solve)
{
    constexpr int edges = 65536 >> K;
    constexpr int V = qt_grouped_pairs(K);
    constexpr int lanes = edges >= 2 * NT * V ? 1 : (2 * NT * V / edges);
    constexpr int groups = edges * lanes / (2 * NT * V);
    constexpr int choices = (1 << K) / lanes;
    static_assert(2 * V <= (1 << K) && groups * 2 * NT * V == edges * lanes, "qt_solve_grouped layout");
    static_assert(lanes <= 32 && choices * lanes == (1 << K), "qt_solve_grouped lanes");

#if RTC_ROCM
    constexpr bool first_wins = K <= 3 || K == 6 || (K == 7 && cb == 2);
#else
    constexpr bool first_wins = K <= 3 || K == 6;
#endif
    constexpr u32 initial = first_wins ? 0x7c000000u : (K <= 5 ? 0x7c00ffffu : 0xffffffffu);
    const int thread = threadIdx.x;
    const int lane = thread % lanes;
    const bool hist_aligned4 = ((u64) history & 3u) == 0u;
    auto first_edge = [&](int g) { return 2 * V * ((g * NT + thread) / lanes); };

    rtc_half2 values[groups][choices][V];
    RTC_UNROLL
    for (int g = 0; g < groups; ++g)
        RTC_UNROLL
        for (int c = 0; c < choices; ++c)
            RTC_UNROLL
            for (int j = 0; j < V; ++j)
            {
                int state = (c * lanes + lane) * edges + first_edge(g) + 2 * j;
                if constexpr (K == 6) values[g][c][j] = rtc_ldg_h2(lut + state / 2);
                else values[g][c][j] = rtc_decode_3inst_2<cb>((u32) state, (u32) (state + 1));
            }

    enum Stage { cost_only, fixed_start, trace };
    auto advance = [&](Stage mode, int begin, int end, int roll, int pre_state)
    {
        const bool track_branch = mode != cost_only;
        #pragma unroll 1
        for (int i = begin; i < end; ++i)
        {
            const int ri = i ^ roll;
            const rtc_half2 w = rtc_h2_splat(rtc_f_to_h(rtc_ldg_f32(input + ri)));
            constexpr int stride = K == 1 ? 0 : edges;
            const rtc_half* old = costs + (i & 1) * stride;
            rtc_half* next = costs + ((i + 1) & 1) * stride;
            const bool write_history = pre_state >= 0 || ri < 128;
            u32 pending[groups], word = 0u;
            RTC_UNROLL
            for (int g = 0; g < groups; ++g)
            {
                const int out = first_edge(g);
                u32 lo[V], hi[V];
                rtc_half2 best[V];
                RTC_UNROLL
                for (int j = 0; j < V; ++j)
                {
                    lo[j] = hi[j] = initial;
                    best[j] = h2_inf();
                }
                RTC_UNROLL
                for (int c = 0; c < choices; ++c)
                {
                    const int branch = c * lanes + lane;
                    const int pred = (branch * edges + out) >> K;
                    rtc_half2 base = rtc_h2_splat(old[pred]);
                    RTC_UNROLL
                    for (int j = 0; j < V; ++j)
                    {
                        rtc_half2 d = rtc_h2_sub(values[g][c][j], w);
                        rtc_half2 cost;
                        if (mode == fixed_start)
                            cost = pred == pre_state ? rtc_h2_mul(d, d) : h2_inf();
                        else
                            cost = rtc_h2_fma(d, d, base);
                        if (track_branch)
                        {
                            u32 key = cost.raw;
                            lo[j] = min_u32(lo[j], (key << 16) | (u32) branch);
                            hi[j] = min_u32(hi[j], (key & 0xffff0000u) | (u32) branch);
                        }
                        else
                        {
                            best[j] = rtc_h2_min(best[j], cost);
                        }
                    }
                }
                RTC_UNROLL
                for (int j = 0; j < V; ++j)
                {
                    RTC_UNROLL
                    for (int d = lanes / 2; d > 0; d >>= 1)
                    {
                        lo[j] = min_u32(lo[j], rtc_shfl_xor(lo[j], d));
                        hi[j] = min_u32(hi[j], rtc_shfl_xor(hi[j], d));
                    }
                    u32 pair = track_branch ? ((lo[j] >> 16) | (hi[j] & 0xffff0000u)) : best[j].raw;
                    if constexpr (K <= 4)
                    {
                        static_assert(lanes == 1 && 2 * V * groups * K <= 32, "K <= 4 word pack");
                        constexpr u32 mask = (1u << K) - 1u;
                        word |= ((lo[j] & mask) | ((hi[j] & mask) << K)) << (2 * (g * V + j) * K);
                        if constexpr (K == 1) pending[g] = pair;
                        else reinterpret_cast<u32*>(next + out)[j] = pair;
                    }
                    else if (lane == j % lanes)
                    {
                        reinterpret_cast<u32*>(next + out)[j] = pair;
                        if (write_history)
                            reinterpret_cast<u16*>(history + ri * edges + out)[j] =
                                (u16) ((lo[j] & 255u) | ((hi[j] & 255u) << 8));
                    }
                }
            }
            if (K <= 4 && track_branch)
            {
                u8* dst = history + 4 * (ri * NT + thread);
                if (hist_aligned4) *reinterpret_cast<u32*>(dst) = word;
                else store_u32_unaligned(dst, word);
            }
            if constexpr (K == 1)
            {
                __syncthreads();
                RTC_UNROLL
                for (int g = 0; g < groups; ++g)
                    reinterpret_cast<u32*>(next)[g * NT + thread] = pending[g];
            }
            __syncthreads();
        }
    };

    auto forward = [&](int roll, int pre_state)
    {
        if (pre_state >= 0) __syncthreads();
        for (int e = thread; e < edges; e += NT)
            costs[e] = rtc_h_from_u16((pre_state < 0 || pre_state == e) ? (u16) 0u : (u16) QT_H_INF_U16);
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

template <int KIN, int KOUT>
RTC_INLINE void qt_frac_step(
    const rtc_half w,
    const rtc_half* __restrict__ costs_in,
    rtc_half* __restrict__ costs_out,
    u8* __restrict__ hist_row,
    const bool first,
    const int pre_state,
    const bool write_hist,
    const int thread)
{
    constexpr int QTF_NT = 512;
    constexpr int Kr = 16 - KOUT;
    constexpr int max_q = 1 << KOUT;
    constexpr int edges_out = 65536 >> KOUT;
    constexpr int bits = qt_frac_branch_bits(KOUT);
    constexpr int pairs_per_byte = 4 / bits;
    static_assert(KOUT <= 4 && edges_out * bits <= 16 * QTF_HISTORY_WORDS, "qt_frac_step hist");
    static_assert(edges_out % (2 * QTF_NT * pairs_per_byte) == 0, "qt_frac_step div");
    u32 packed = 0u;
    const rtc_half2 w2 = rtc_h2_splat(w);
    const rtc_half2 inf2 = h2_inf();

    #pragma unroll
    for (int out_edge_idx = 2 * thread; out_edge_idx < edges_out; out_edge_idx += 2 * QTF_NT)
    {
        int in_edge_idx = out_edge_idx >> KIN;
        u32 product0 = (u32) out_edge_idx * 0x83DCD12Du;
        u32 product1 = product0 + 0x83DCD12Du;
        rtc_half2 decoded2 = rtc_decode_mul1_product_2(product0, product1);
        rtc_half2 dh2 = rtc_h2_sub(decoded2, w2);
        rtc_half2 min_err2;
        if (first)
        {
            min_err2 = rtc_h2_mul(dh2, dh2);
            if (pre_state >= 0 && in_edge_idx != pre_state) min_err2 = inf2;
        }
        else
            min_err2 = rtc_h2_fma(dh2, dh2, rtc_h2_splat(costs_in[in_edge_idx]));
        int branch0 = 0;
        int branch1 = 0;

        RTC_UNROLL
        for (int k = 1; k < max_q; ++k)
        {
            const int state0 = (k << Kr) | out_edge_idx;
            in_edge_idx = state0 >> KIN;
            constexpr u32 product_step = 0x83DCD12Du << Kr;
            product0 += product_step;
            product1 += product_step;
            decoded2 = rtc_decode_mul1_product_2(product0, product1);
            dh2 = rtc_h2_sub(decoded2, w2);
            rtc_half2 err2;
            if (first)
            {
                err2 = rtc_h2_mul(dh2, dh2);
                if (pre_state >= 0 && in_edge_idx != pre_state) err2 = inf2;
            }
            else
                err2 = rtc_h2_fma(dh2, dh2, rtc_h2_splat(costs_in[in_edge_idx]));
            if (rtc_h_lt(rtc_h2_lo(err2), rtc_h2_lo(min_err2)))
            {
                min_err2 = rtc_h2_pack(rtc_h2_lo(err2), rtc_h2_hi(min_err2));
                branch0 = k;
            }
            if (rtc_h_lt(rtc_h2_hi(err2), rtc_h2_hi(min_err2)))
            {
                min_err2 = rtc_h2_pack(rtc_h2_lo(min_err2), rtc_h2_hi(err2));
                branch1 = k;
            }
        }

        reinterpret_cast<rtc_half2*>(costs_out)[out_edge_idx >> 1] = min_err2;
        const int bit = (out_edge_idx / (2 * QTF_NT)) * 2 * bits;
        packed |= (u32) (branch0 | (branch1 << bits)) << (bit % 8);
        if (bit % 8 == 8 - 2 * bits)
        {
            if (write_hist) hist_row[(bit / 8) * QTF_NT + thread] = (u8) packed;
            packed = 0u;
        }
    }
}

template <int KIN, int KOUT, int V, bool INPLACE, bool TRACE>
RTC_INLINE u32 qt_frac_opt_transition(
    rtc_half2 x, const rtc_half* __restrict__ costs, rtc_half* __restrict__ next, const rtc_half2 (&values)[32])
{
    constexpr int NT = 1024;
    constexpr int edges = 65536 >> KOUT;
    constexpr int branches = 1 << KOUT;
    constexpr int groups = edges / (2 * V * NT);
    static_assert(groups * V * branches == 32 && 2 * V <= (1 << KIN), "qt_frac_opt_transition layout");
    static_assert(groups * V * 2 * KOUT <= 32, "qt_frac_opt_transition pack");

    u32 history = 0u;
    u32 pending[INPLACE ? (groups * V) : 1];
    RTC_UNROLL
    for (int g = 0; g < groups; ++g)
    {
        int edge = (g * NT + threadIdx.x) * 2 * V;
        u32 lo[V], hi[V];
        rtc_half2 best[V];
        RTC_UNROLL
        for (int j = 0; j < V; ++j)
        {
            lo[j] = hi[j] = 0x7c000000u;
            best[j] = h2_inf();
        }
        RTC_UNROLL
        for (int b = 0; b < branches; ++b)
        {
            rtc_half2 old = rtc_h2_splat(costs[(b * edges + edge) >> KIN]);
            RTC_UNROLL
            for (int j = 0; j < V; ++j)
            {
                rtc_half2 d = rtc_h2_sub(values[(b * groups + g) * V + j], x);
                rtc_half2 e = rtc_h2_fma(d, d, old);
                if constexpr (TRACE)
                {
                    u32 c = e.raw;
                    lo[j] = min_u32(lo[j], (c << 16) | (u32) b);
                    hi[j] = min_u32(hi[j], (c & 0xffff0000u) | (u32) b);
                }
                else
                {
                    best[j] = rtc_h2_min(best[j], e);
                }
            }
        }
        RTC_UNROLL
        for (int j = 0; j < V; ++j)
        {
            u32 pair;
            if constexpr (TRACE)
            {
                int shift = 2 * (g * V + j) * KOUT;
                history |= ((lo[j] & (u32) (branches - 1)) | ((hi[j] & (u32) (branches - 1)) << KOUT)) << shift;
                pair = (lo[j] >> 16) | (hi[j] & 0xffff0000u);
            }
            else
            {
                pair = best[j].raw;
            }
            if constexpr (INPLACE) pending[g * V + j] = pair;
            else reinterpret_cast<u32*>(next + edge)[j] = pair;
        }
    }
    if constexpr (INPLACE)
    {
        __syncthreads();
        RTC_UNROLL
        for (int g = 0; g < groups; ++g)
            RTC_UNROLL
            for (int j = 0; j < V; ++j)
                reinterpret_cast<u32*>(next)[(g * NT + threadIdx.x) * V + j] = pending[g * V + j];
    }
    return history;
}

template <int K, int V>
RTC_INLINE u32 qt_frac_opt_window(const u32* __restrict__ history, int i, u32 edge)
{
    constexpr int NT = 1024;
    int kout = K + 1 - (i & 1);
    int thread = (int) ((edge / (2 * V)) % NT);
    int slot = (int) ((edge / (2 * V * NT)) * (2 * V) + (edge % (2 * V)));
    u32 b = (history[i * NT + thread] >> (slot * kout)) & ((1u << kout) - 1u);
    return (b << (16 - kout)) | edge;
}

}  // namespace rtc_qt_ns

// =============================================================================================
// Entry points
// =============================================================================================

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(K_NT, K_MIN_BLKS)
void quantize_tiles_generic_rtc(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    u16* __restrict__ output_indices_ptr,
    rtc_half* __restrict__ temp_costs_ptr,
    u16* __restrict__ temp_edges_ptr,
    const rtc_half2* __restrict__ lut,
    const int tile_len,
    const int num_tiles)
{
    using namespace rtc_qt_ns;
    constexpr int K = K_BITS;
    constexpr int cb = K_CB;
    constexpr int LT = K_LT;
    constexpr int NT = K_NT;
    constexpr int NW = NT / 32;
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;
    static_assert(LT % 2 == 0, "LT must be even");
    const int L = LT ? LT : tile_len;
    (void) lut;

    extern __shared__ u8 shbuf[];
    u8* sh = shbuf;

    const int slot = blockIdx.x;
    const int thread = threadIdx.x;
    u16* temp_edges = temp_edges_ptr + (u64) L * edges * slot;

    rtc_half* sh_input_tile = (rtc_half*) sh; sh += L * sizeof(rtc_half);
    sh += 32 * sizeof(rtc_half);
    int* sh_idx = (int*) sh; sh += 32 * sizeof(int);

    rtc_half* sh_temp_costs = (rtc_half*) sh;
    rtc_half* temp_costs = K >= QT_SHARED_COSTS_MIN_K ? sh_temp_costs : temp_costs_ptr + (u64) 2 * edges * slot;
    rtc_half* temp_costs_inc = temp_costs + edges;

    auto ring = [&](int i, int roll)
    {
        int ri = i + roll;
        if (ri >= L) ri -= L;
        return ri;
    };

    auto forward = [&](int roll, int pre_state)
    {
        int ri = ring(0, roll);
        rtc_half* t = temp_costs;
        temp_costs = temp_costs_inc;
        temp_costs_inc = t;

        for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT)
        {
            const rtc_half2 w2 = rtc_h2_splat(sh_input_tile[ri]);
            int in_edge_idx = out_edge_idx >> K;
            u32 product0 = 0u, product1 = 0u;
            rtc_half2 decoded2;
            if constexpr (cb == 1)
            {
                product0 = (u32) out_edge_idx * 0xCBAC1FEDu;
                product1 = product0 + 0xCBAC1FEDu;
                decoded2 = rtc_decode_mcg_product_2(product0, product1);
            }
            else if constexpr (cb == 2)
            {
                product0 = (u32) out_edge_idx * 0x83DCD12Du;
                product1 = product0 + 0x83DCD12Du;
                decoded2 = rtc_decode_mul1_product_2(product0, product1);
            }
            else
            {
                decoded2 = rtc_decode_3inst_2<cb>((u32) out_edge_idx, (u32) (out_edge_idx + 1));
            }
            rtc_half2 dh2 = rtc_h2_sub(decoded2, w2);
            rtc_half2 min_err2 = rtc_h2_mul(dh2, dh2);
            if (pre_state >= 0 && in_edge_idx != pre_state) min_err2 = h2_inf();
            int min_in_edge0 = in_edge_idx;
            int min_in_edge1 = in_edge_idx;

            RTC_UNROLL
            for (int k = 1; k < max_q; ++k)
            {
                const int state0 = (k << Kr) | out_edge_idx;
                in_edge_idx = state0 >> K;
                if constexpr (cb == 1)
                {
                    constexpr u32 product_step = 0xCBAC1FEDu << Kr;
                    product0 += product_step;
                    product1 += product_step;
                    decoded2 = rtc_decode_mcg_product_2(product0, product1);
                }
                else if constexpr (cb == 2)
                {
                    constexpr u32 product_step = 0x83DCD12Du << Kr;
                    product0 += product_step;
                    product1 += product_step;
                    decoded2 = rtc_decode_mul1_product_2(product0, product1);
                }
                else
                {
                    decoded2 = rtc_decode_3inst_2<cb>((u32) state0, (u32) (state0 + 1));
                }
                dh2 = rtc_h2_sub(decoded2, w2);
                rtc_half2 err2 = rtc_h2_mul(dh2, dh2);
                if (pre_state >= 0 && in_edge_idx != pre_state) err2 = h2_inf();
                if (rtc_h_lt(rtc_h2_lo(err2), rtc_h2_lo(min_err2)))
                {
                    min_err2 = rtc_h2_pack(rtc_h2_lo(err2), rtc_h2_hi(min_err2));
                    min_in_edge0 = in_edge_idx;
                }
                if (rtc_h_lt(rtc_h2_hi(err2), rtc_h2_hi(min_err2)))
                {
                    min_err2 = rtc_h2_pack(rtc_h2_lo(min_err2), rtc_h2_hi(err2));
                    min_in_edge1 = in_edge_idx;
                }
            }

            reinterpret_cast<rtc_half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
            if (pre_state >= 0 || ri < L / 2)
            {
                temp_edges[edges * ri + out_edge_idx] = (u16) min_in_edge0;
                temp_edges[edges * ri + out_edge_idx + 1] = (u16) min_in_edge1;
            }
        }
        __syncthreads();

        for (int i = 1; i < L; ++i)
        {
            ri = ring(i, roll);
            t = temp_costs;
            temp_costs = temp_costs_inc;
            temp_costs_inc = t;

            for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT)
            {
                const rtc_half2 w2 = rtc_h2_splat(sh_input_tile[ri]);
                int in_edge_idx = out_edge_idx >> K;
                u32 product0 = 0u, product1 = 0u;
                rtc_half2 decoded2;
                if constexpr (cb == 1)
                {
                    product0 = (u32) out_edge_idx * 0xCBAC1FEDu;
                    product1 = product0 + 0xCBAC1FEDu;
                    decoded2 = rtc_decode_mcg_product_2(product0, product1);
                }
                else if constexpr (cb == 2)
                {
                    product0 = (u32) out_edge_idx * 0x83DCD12Du;
                    product1 = product0 + 0x83DCD12Du;
                    decoded2 = rtc_decode_mul1_product_2(product0, product1);
                }
                else
                {
                    decoded2 = rtc_decode_3inst_2<cb>((u32) out_edge_idx, (u32) (out_edge_idx + 1));
                }
                rtc_half2 dh2 = rtc_h2_sub(decoded2, w2);
                rtc_half2 min_err2 = rtc_h2_fma(dh2, dh2, rtc_h2_splat(temp_costs_inc[in_edge_idx]));
                int min_in_edge0 = in_edge_idx;
                int min_in_edge1 = in_edge_idx;

                RTC_UNROLL
                for (int k = 1; k < max_q; ++k)
                {
                    const int state0 = (k << Kr) | out_edge_idx;
                    in_edge_idx = state0 >> K;
                    if constexpr (cb == 1)
                    {
                        constexpr u32 product_step = 0xCBAC1FEDu << Kr;
                        product0 += product_step;
                        product1 += product_step;
                        decoded2 = rtc_decode_mcg_product_2(product0, product1);
                    }
                    else if constexpr (cb == 2)
                    {
                        constexpr u32 product_step = 0x83DCD12Du << Kr;
                        product0 += product_step;
                        product1 += product_step;
                        decoded2 = rtc_decode_mul1_product_2(product0, product1);
                    }
                    else
                    {
                        decoded2 = rtc_decode_3inst_2<cb>((u32) state0, (u32) (state0 + 1));
                    }
                    dh2 = rtc_h2_sub(decoded2, w2);
                    rtc_half2 err2 = rtc_h2_fma(dh2, dh2, rtc_h2_splat(temp_costs_inc[in_edge_idx]));
                    if (rtc_h_lt(rtc_h2_lo(err2), rtc_h2_lo(min_err2)))
                    {
                        min_err2 = rtc_h2_pack(rtc_h2_lo(err2), rtc_h2_hi(min_err2));
                        min_in_edge0 = in_edge_idx;
                    }
                    if (rtc_h_lt(rtc_h2_hi(err2), rtc_h2_hi(min_err2)))
                    {
                        min_err2 = rtc_h2_pack(rtc_h2_lo(min_err2), rtc_h2_hi(err2));
                        min_in_edge1 = in_edge_idx;
                    }
                }

                reinterpret_cast<rtc_half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
                if (pre_state >= 0 || ri < L / 2)
                {
                    temp_edges[edges * ri + out_edge_idx] = (u16) min_in_edge0;
                    temp_edges[edges * ri + out_edge_idx + 1] = (u16) min_in_edge1;
                }
            }
            __syncthreads();
        }
    };

    auto argmin_cost = [&]()
    {
        u32 best = 0x7c00ffffu;
        for (int e = thread; e < edges; e += NT)
        {
            u32 v = (u32) (e & 1023);
            u32 rank = ((rtc_brev(v >> 5) >> 27) << 10) | ((rtc_brev(v & 31u) >> 27) << 5) | (u32) (e >> 10);
            u32 key = ((u32) temp_costs[e].raw << 16) | rank;
            best = min_u32(best, key);
        }
        best = rtc_reduce_min_u32(best);
        if ((thread & 31) == 0)
            ((u32*) sh_idx)[thread >> 5] = best;
        __syncthreads();
        if (thread < 32)
        {
            best = thread < NW ? ((u32*) sh_idx)[thread] : 0x7c00ffffu;
            best = rtc_reduce_min_u32(best);
        }
        u32 rank = best & 65535u;
        u32 v = ((rtc_brev(rank >> 10) >> 27) << 5) | (rtc_brev((rank >> 5) & 31u) >> 27);
        return best >= 0x7c000000u ? 0 : (int) (((rank & 31u) << 10) | v);
    };

    auto backward = [&](int roll, bool write, int edge, int tile_idx)
    {
        if (thread == 0)
        {
            float* output_tile = write ? (output_tiles_ptr + (u64) L * tile_idx) : nullptr;
            u16* output_indices = write ? (output_indices_ptr + (u64) L * tile_idx) : nullptr;
            for (int i = L - 1; i >= 0; --i)
            {
                const int ri = ring(i, roll);
                const int prev_edge = (int) temp_edges[edges * ri + edge];
                const int encoded = (prev_edge << K) | edge;
                edge = prev_edge;
                if (write)
                {
                    output_indices[ri] = (u16) encoded;
                    output_tile[ri] = rtc_h_to_f(rtc_decode_3inst<cb>((u32) encoded));
                }
                else if (ri == 0) break;
            }
        }
        if (thread == 0) sh_idx[0] = edge;
        __syncthreads();
        return sh_idx[0];
    };

#if RTC_ROCM && (K_LT == 0)
    const int tile_idx = (int) blockIdx.x;
    if (tile_idx < num_tiles)
#else
    #pragma unroll 1
    for (int tile_idx = (int) blockIdx.x; tile_idx < num_tiles; tile_idx += (int) gridDim.x)
#endif
    {
        const float* input_tile = input_tiles_ptr + (u64) L * tile_idx;
        for (int i = thread; i < L; i += NT) sh_input_tile[i] = rtc_f_to_h(input_tile[i]);
        __syncthreads();
        forward(L / 2, -1);
        int end_state = backward(L / 2, false, argmin_cost(), tile_idx);
        forward(0, end_state);
        backward(0, true, end_state, tile_idx);
    }
}

#elif KERNEL_KIND == 1

template <int K, int cb, int LT, bool GROUPED, int NT>
RTC_INLINE void qt_opt_body(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    u16* __restrict__ output_indices_ptr,
    rtc_half* __restrict__ temp_costs_ptr,
    u16* __restrict__ temp_edges_ptr,
    const rtc_half2* __restrict__ lut,
    const int tile_len,
    const int num_tiles)
{
    using namespace rtc_qt_ns;
    constexpr int NW = NT / 32;
    constexpr int Kr = 16 - K;
    constexpr int max_q = 1 << K;
    constexpr int edges = 65536 >> K;
    static_assert(K >= 1 && K <= 8 && LT % 2 == 0, "opt params");
    (void) temp_costs_ptr;

    const int L = LT ? LT : tile_len;
    const int history_bytes = L * qt_history_stride(K, NT, GROUPED);
    const int slot = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = nullptr;
    float* output_tile = nullptr;
    u16* output_indices = nullptr;
    u8* temp_edges = reinterpret_cast<u8*>(temp_edges_ptr) + (u64) history_bytes * slot;

    extern __shared__ u8 shbuf[];
#if QT_OPTIMIZED_COSTS_ONLY
    rtc_half* temp_costs = reinterpret_cast<rtc_half*>(shbuf);
    int* sh_idx = reinterpret_cast<int*>(temp_costs);
    auto in_w = [&](int idx) { return rtc_f_to_h(rtc_ldg_f32(input_tile + idx)); };
#else
    rtc_half* sh_input_tile = reinterpret_cast<rtc_half*>(shbuf);
    int* sh_idx = reinterpret_cast<int*>(shbuf + L * sizeof(rtc_half) + 64);
    rtc_half* temp_costs = reinterpret_cast<rtc_half*>(shbuf + L * sizeof(rtc_half) + 64 + 128);
    auto in_w = [&](int idx) { return sh_input_tile[idx]; };
#endif
    rtc_half* temp_costs_inc = temp_costs + (K == 1 ? 0 : edges);

    auto ring = [&](int i, int roll)
    {
        int ri = i + roll;
        if (ri >= L) ri -= L;
        return ri;
    };

    auto argmin_cost = [&]()
    {
        u32 best = 0x7c00ffffu;
        for (int e = thread; e < edges; e += NT)
        {
            u32 v = (u32) (e & 1023);
            u32 rank = ((rtc_brev(v >> 5) >> 27) << 10) | ((rtc_brev(v & 31u) >> 27) << 5) | (u32) (e >> 10);
            u32 key = ((u32) temp_costs[e].raw << 16) | rank;
            best = min_u32(best, key);
        }
        best = rtc_reduce_min_u32(best);
#if QT_OPTIMIZED_COSTS_ONLY
        __syncthreads();
#endif
        if ((thread & 31) == 0)
            ((u32*) sh_idx)[thread >> 5] = best;
        __syncthreads();
        if (thread < 32)
        {
            best = thread < NW ? ((u32*) sh_idx)[thread] : 0x7c00ffffu;
            best = rtc_reduce_min_u32(best);
        }
        u32 rank = best & 65535u;
        u32 v = ((rtc_brev(rank >> 10) >> 27) << 5) | (rtc_brev((rank >> 5) & 31u) >> 27);
        return best >= 0x7c000000u ? 0 : (int) (((rank & 31u) << 10) | v);
    };

    auto backward = [&](int roll, bool write, int edge)
    {
        if (thread == 0)
        {
            for (int i = L - 1; i >= 0; --i)
            {
                const int ri = ring(i, roll);
                int branch;
                if constexpr (GROUPED && K <= 4)
                    branch = qt_branch_grouped<K, NT>(temp_edges, ri, edge);
                else if constexpr (K == 1)
                {
                    const u32* bits = reinterpret_cast<const u32*>(temp_edges);
                    int offset = ri * (edges / 32) + (edge / 64) * 2 + (edge & 1);
                    branch = (int) ((bits[offset] >> ((edge / 2) & 31)) & 1u);
                }
                else
                    branch = temp_edges[edges * ri + edge];
                const int prev_edge = ((branch & (max_q - 1)) << (16 - 2 * K)) | (edge >> K);
                const int encoded = (prev_edge << K) | edge;
                edge = prev_edge;
                if (write)
                {
                    output_indices[ri] = (u16) encoded;
                    output_tile[ri] = rtc_h_to_f(rtc_decode_3inst<cb>((u32) encoded));
                }
                else if (ri == 0) break;
            }
        }
        if (thread == 0) sh_idx[0] = edge;
        __syncthreads();
        return sh_idx[0];
    };

    auto solve = [&](auto& forward)
    {
#if RTC_ROCM && (K_LT == 0)
        const int tile_idx = (int) blockIdx.x;
        if (tile_idx < num_tiles)
#else
        #pragma unroll 1
        for (int tile_idx = (int) blockIdx.x; tile_idx < num_tiles; tile_idx += (int) gridDim.x)
#endif
        {
            input_tile = input_tiles_ptr + (u64) L * tile_idx;
            output_tile = output_tiles_ptr + (u64) L * tile_idx;
            output_indices = output_indices_ptr + (u64) L * tile_idx;
#if !QT_OPTIMIZED_COSTS_ONLY
            if constexpr (!GROUPED)
            {
                for (int i = thread; i < L; i += NT)
                    sh_input_tile[i] = rtc_f_to_h(input_tile[i]);
                __syncthreads();
            }
#endif
            forward(L / 2, -1);
            int end_state = backward(L / 2, false, argmin_cost());
            forward(0, end_state);
            backward(0, true, end_state);
        }
    };

    if constexpr (GROUPED)
    {
        static_assert(LT == 256, "grouped requires LT == 256");
        qt_solve_grouped<K, cb, NT>(input_tile, temp_costs, temp_edges, lut, solve);
    }
    else if constexpr (K == 1)
    {
        constexpr int G = 1;
        constexpr int NP = edges * G / (2 * NT);
        constexpr int NC = max_q / G;
        const int GL = thread % G;
        rtc_half2 next_cost[NP];
        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                int ri = ring(i, roll);
                rtc_half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;
                rtc_half2 w = rtc_h2_splat(in_w(ri));

                RTC_UNROLL
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread / G + j * (NT / G));
                    rtc_half2 best = h2_inf();
                    int b0 = 0x7fffffff, b1 = 0x7fffffff;

                    RTC_UNROLL
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = ((c * G + GL) << Kr) | out;
                        int pred = state >> K;
                        rtc_half2 d = rtc_h2_sub(rtc_decode_3inst_2<cb>((u32) state, (u32) (state + 1)), w);
                        rtc_half2 err;
                        if (i == 0)
                        {
                            err = rtc_h2_mul(d, d);
                            if (pre_state >= 0 && pred != pre_state) err = h2_inf();
                        }
                        else
                            err = rtc_h2_fma(d, d, rtc_h2_splat(temp_costs_inc[pred]));
                        if (c == 0 || rtc_h_lt(rtc_h2_lo(err), rtc_h2_lo(best)))
                        {
                            best = rtc_h2_pack(rtc_h2_lo(err), rtc_h2_hi(best));
                            b0 = pred;
                        }
                        if (c == 0 || rtc_h_lt(rtc_h2_hi(err), rtc_h2_hi(best)))
                        {
                            best = rtc_h2_pack(rtc_h2_lo(best), rtc_h2_hi(err));
                            b1 = pred;
                        }
                    }

                    if (GL == 0)
                    {
                        next_cost[j] = best;
                        if (pre_state >= 0 || ri < L / 2)
                        {
                            RTC_UNROLL
                            for (int bit = 0; bit < K; ++bit)
                            {
                                u32 a = rtc_ballot(((b0 >> (16 - 2 * K + bit)) & 1) != 0);
                                u32 b = rtc_ballot(((b1 >> (16 - 2 * K + bit)) & 1) != 0);
                                if ((thread & 31) == 0)
                                {
                                    int offset = (ri * K + bit) * (edges / 32) + (out / 64) * 2;
                                    reinterpret_cast<u32*>(temp_edges)[offset] = a;
                                    reinterpret_cast<u32*>(temp_edges)[offset + 1] = b;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                RTC_UNROLL
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread / G + j * (NT / G));
                    if (GL == 0) reinterpret_cast<rtc_half2*>(temp_costs)[out / 2] = next_cost[j];
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
    else if constexpr (K <= 3)
    {
        constexpr int G = 1;
        constexpr int NP = edges * G / (2 * NT);
        constexpr int NC = max_q / G;
        const int GL = thread % G;
        rtc_half2 values[NP][NC];
        RTC_UNROLL
        for (int j = 0; j < NP; ++j)
        {
            int out = 2 * (thread / G + j * (NT / G));
            RTC_UNROLL
            for (int c = 0; c < NC; ++c)
            {
                int state = ((c * G + GL) << Kr) | out;
                values[j][c] = rtc_decode_3inst_2<cb>((u32) state, (u32) (state + 1));
            }
        }
        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                int ri = ring(i, roll);
                rtc_half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;
                rtc_half2 w = rtc_h2_splat(in_w(ri));
                RTC_UNROLL
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread / G + j * (NT / G));
                    rtc_half2 best = h2_inf();
                    int b0 = 0x7fffffff, b1 = 0x7fffffff;
                    RTC_UNROLL
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = ((c * G + GL) << Kr) | out;
                        int pred = state >> K;
                        rtc_half2 d = rtc_h2_sub(values[j][c], w);
                        rtc_half2 err;
                        if (i == 0)
                        {
                            err = rtc_h2_mul(d, d);
                            if (pre_state >= 0 && pred != pre_state) err = h2_inf();
                        }
                        else
                            err = rtc_h2_fma(d, d, rtc_h2_splat(temp_costs_inc[pred]));
                        if (c == 0 || rtc_h_lt(rtc_h2_lo(err), rtc_h2_lo(best)))
                        {
                            best = rtc_h2_pack(rtc_h2_lo(err), rtc_h2_hi(best));
                            b0 = pred;
                        }
                        if (c == 0 || rtc_h_lt(rtc_h2_hi(err), rtc_h2_hi(best)))
                        {
                            best = rtc_h2_pack(rtc_h2_lo(best), rtc_h2_hi(err));
                            b1 = pred;
                        }
                    }

                    if (GL == 0)
                    {
                        reinterpret_cast<rtc_half2*>(temp_costs)[out / 2] = best;
                        if (pre_state >= 0 || ri < L / 2)
                        {
                            ((u16*) temp_edges)[(edges * ri + out) / 2] = (u16) (
                                ((b0 >> (16 - 2 * K)) & 255) | (((b1 >> (16 - 2 * K)) & 255) << 8));
                        }
                    }
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
    else if constexpr (K <= 5)
    {
        constexpr int G = 1;
        constexpr int NP = edges * G / (2 * NT);
        constexpr int NC = max_q / G;
        const int GL = thread % G;
        rtc_half2 values[NP][NC];
        RTC_UNROLL
        for (int j = 0; j < NP; ++j)
        {
            int out = 2 * (thread / G + j * (NT / G));
            RTC_UNROLL
            for (int c = 0; c < NC; ++c)
            {
                int state = ((c * G + GL) << Kr) | out;
                values[j][c] = rtc_decode_3inst_2<cb>((u32) state, (u32) (state + 1));
            }
        }
        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                int ri = ring(i, roll);
                rtc_half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;
                rtc_half2 w = rtc_h2_splat(in_w(ri));
                RTC_UNROLL
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * (thread / G + j * (NT / G));
                    u32 best0 = 0x7c00ffffu, best1 = 0x7c00ffffu;
                    RTC_UNROLL
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = ((c * G + GL) << Kr) | out;
                        int pred = state >> K;
                        rtc_half2 d = rtc_h2_sub(values[j][c], w);
                        rtc_half2 err;
                        if (i == 0)
                        {
                            err = rtc_h2_mul(d, d);
                            if (pre_state >= 0 && pred != pre_state) err = h2_inf();
                        }
                        else
                            err = rtc_h2_fma(d, d, rtc_h2_splat(temp_costs_inc[pred]));

                        best0 = min_u32(best0, ((u32) rtc_h2_lo(err).raw << 16) | (u32) pred);
                        best1 = min_u32(best1, ((u32) rtc_h2_hi(err).raw << 16) | (u32) pred);
                    }

                    rtc_half2 best = rtc_h2_pack(rtc_h_from_u16((u16) (best0 >> 16)), rtc_h_from_u16((u16) (best1 >> 16)));
                    int b0 = (int) (best0 & 65535u), b1 = (int) (best1 & 65535u);
                    if (GL == 0)
                    {
                        reinterpret_cast<rtc_half2*>(temp_costs)[out / 2] = best;
                        if (pre_state >= 0 || ri < L / 2)
                        {
                            ((u16*) temp_edges)[(edges * ri + out) / 2] = (u16) (
                                ((b0 >> (16 - 2 * K)) & 255) | (((b1 >> (16 - 2 * K)) & 255) << 8));
                        }
                    }
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
    else if constexpr (K == 6)
    {
        auto forward = [&](int roll, int pre_state)
        {
            int ri = ring(0, roll);
            rtc_half* t = temp_costs;
            temp_costs = temp_costs_inc;
            temp_costs_inc = t;

            for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT)
            {
                const rtc_half2 w2 = rtc_h2_splat(in_w(ri));
                int in_edge_idx = out_edge_idx >> K;
                rtc_half2 decoded2 = rtc_ldg_h2(lut + (out_edge_idx >> 1));
                rtc_half2 dh2 = rtc_h2_sub(decoded2, w2);
                rtc_half2 min_err2 = rtc_h2_mul(dh2, dh2);
                if (pre_state >= 0 && in_edge_idx != pre_state) min_err2 = h2_inf();
                u32 best0 = ((u32) rtc_h2_lo(min_err2).raw << 16) | (u32) in_edge_idx;
                u32 best1 = ((u32) rtc_h2_hi(min_err2).raw << 16) | (u32) in_edge_idx;

                RTC_UNROLL
                for (int k = 1; k < max_q; ++k)
                {
                    const int state0 = (k << Kr) | out_edge_idx;
                    in_edge_idx = state0 >> K;
                    decoded2 = rtc_ldg_h2(lut + (state0 >> 1));
                    dh2 = rtc_h2_sub(decoded2, w2);
                    rtc_half2 err2 = rtc_h2_mul(dh2, dh2);
                    if (pre_state >= 0 && in_edge_idx != pre_state) err2 = h2_inf();
                    best0 = min_u32(best0, ((u32) rtc_h2_lo(err2).raw << 16) | (u32) in_edge_idx);
                    best1 = min_u32(best1, ((u32) rtc_h2_hi(err2).raw << 16) | (u32) in_edge_idx);
                }

                min_err2 = rtc_h2_pack(rtc_h_from_u16((u16) (best0 >> 16)), rtc_h_from_u16((u16) (best1 >> 16)));
                int min_in_edge0 = (int) (best0 & 65535u);
                int min_in_edge1 = (int) (best1 & 65535u);
                reinterpret_cast<rtc_half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
                if (pre_state >= 0 || ri < L / 2)
                {
                    ((u16*) temp_edges)[(edges * ri + out_edge_idx) / 2] = (u16) (
                        ((min_in_edge0 >> (16 - 2 * K)) & 255) |
                        (((min_in_edge1 >> (16 - 2 * K)) & 255) << 8));
                }
            }
            __syncthreads();

            for (int i = 1; i < L; ++i)
            {
                ri = ring(i, roll);
                t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;

                for (int out_edge_idx = 2 * thread; out_edge_idx < edges; out_edge_idx += 2 * NT)
                {
                    const rtc_half2 w2 = rtc_h2_splat(in_w(ri));
                    int in_edge_idx = out_edge_idx >> K;
                    rtc_half2 decoded2 = rtc_ldg_h2(lut + (out_edge_idx >> 1));
                    rtc_half2 dh2 = rtc_h2_sub(decoded2, w2);
                    rtc_half2 min_err2 = rtc_h2_fma(dh2, dh2, rtc_h2_splat(temp_costs_inc[in_edge_idx]));
                    u32 best0 = ((u32) rtc_h2_lo(min_err2).raw << 16) | (u32) in_edge_idx;
                    u32 best1 = ((u32) rtc_h2_hi(min_err2).raw << 16) | (u32) in_edge_idx;

                    RTC_UNROLL
                    for (int k = 1; k < max_q; ++k)
                    {
                        const int state0 = (k << Kr) | out_edge_idx;
                        in_edge_idx = state0 >> K;
                        decoded2 = rtc_ldg_h2(lut + (state0 >> 1));
                        dh2 = rtc_h2_sub(decoded2, w2);
                        rtc_half2 err2 = rtc_h2_fma(dh2, dh2, rtc_h2_splat(temp_costs_inc[in_edge_idx]));
                        best0 = min_u32(best0, ((u32) rtc_h2_lo(err2).raw << 16) | (u32) in_edge_idx);
                        best1 = min_u32(best1, ((u32) rtc_h2_hi(err2).raw << 16) | (u32) in_edge_idx);
                    }

                    min_err2 = rtc_h2_pack(rtc_h_from_u16((u16) (best0 >> 16)), rtc_h_from_u16((u16) (best1 >> 16)));
                    int min_in_edge0 = (int) (best0 & 65535u);
                    int min_in_edge1 = (int) (best1 & 65535u);
                    reinterpret_cast<rtc_half2*>(temp_costs)[out_edge_idx >> 1] = min_err2;
                    if (pre_state >= 0 || ri < L / 2)
                    {
                        ((u16*) temp_edges)[(edges * ri + out_edge_idx) / 2] = (u16) (
                            ((min_in_edge0 >> (16 - 2 * K)) & 255) |
                            (((min_in_edge1 >> (16 - 2 * K)) & 255) << 8));
                    }
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
    else
    {
        constexpr int G = 32;
        constexpr int NP = edges * G / (2 * NT);
        constexpr int NC = max_q / G;
        const int GL = thread & 31;
        rtc_half2 values[NP][NC];
        RTC_UNROLL
        for (int j = 0; j < NP; ++j)
        {
            int out = 2 * ((thread >> 5) * NP + j);
            RTC_UNROLL
            for (int c = 0; c < NC; ++c)
            {
                int state = ((c * G + GL) << Kr) | out;
                values[j][c] = rtc_decode_3inst_2<cb>((u32) state, (u32) (state + 1));
            }
        }
        auto forward = [&](int roll, int pre_state)
        {
            for (int i = 0; i < L; ++i)
            {
                int ri = ring(i, roll);
                rtc_half* t = temp_costs;
                temp_costs = temp_costs_inc;
                temp_costs_inc = t;
                rtc_half2 w = rtc_h2_splat(in_w(ri));
                u32 owned0[(NP + 31) / 32], owned1[(NP + 31) / 32];
                RTC_UNROLL
                for (int j = 0; j < NP; ++j)
                {
                    int out = 2 * ((thread >> 5) * NP + j);
                    u32 best0 = 0x7c00ffffu, best1 = 0x7c00ffffu;
                    RTC_UNROLL
                    for (int c = 0; c < NC; ++c)
                    {
                        int state = ((c * G + GL) << Kr) | out;
                        int pred = state >> K;
                        rtc_half2 d = rtc_h2_sub(values[j][c], w);
                        rtc_half2 err;
                        if (i == 0)
                        {
                            err = rtc_h2_mul(d, d);
                            if (pre_state >= 0 && pred != pre_state) err = h2_inf();
                        }
                        else
                            err = rtc_h2_fma(d, d, rtc_h2_splat(temp_costs_inc[pred]));

                        u32 k0 = ((u32) rtc_h2_lo(err).raw << 16) | (u32) pred;
                        u32 k1 = ((u32) rtc_h2_hi(err).raw << 16) | (u32) pred;
                        best0 = c == 0 ? k0 : min_u32(best0, k0);
                        best1 = c == 0 ? k1 : min_u32(best1, k1);
                    }

                    best0 = rtc_reduce_min_u32(best0);
                    best1 = rtc_reduce_min_u32(best1);
                    if (GL == (j & 31))
                    {
                        owned0[j / 32] = best0;
                        owned1[j / 32] = best1;
                    }
                }
                RTC_UNROLL
                for (int z = 0; z < (NP + 31) / 32; ++z)
                {
                    int j = z * 32 + GL;
                    if (j < NP)
                    {
                        int out = 2 * ((thread >> 5) * NP + j);
                        u32 v0 = owned0[z], v1 = owned1[z];
                        temp_costs[out] = rtc_h_from_u16((u16) (v0 >> 16));
                        temp_costs[out + 1] = rtc_h_from_u16((u16) (v1 >> 16));
                        if (pre_state >= 0 || ri < L / 2)
                            ((u16*) temp_edges)[(edges * ri + out) / 2] = (u16) (
                                (((v0 & 65535u) >> (16 - 2 * K)) & 255u) |
                                ((((v1 & 65535u) >> (16 - 2 * K)) & 255u) << 8));
                    }
                }
                __syncthreads();
            }
        };
        solve(forward);
    }
}

extern "C" __global__ __launch_bounds__(K_NT, 1)
void quantize_tiles_opt_rtc(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    u16* __restrict__ output_indices_ptr,
    rtc_half* __restrict__ temp_costs_ptr,
    u16* __restrict__ temp_edges_ptr,
    const rtc_half2* __restrict__ lut,
    const int tile_len,
    const int num_tiles)
{
    qt_opt_body<K_BITS, K_CB, K_LT, (K_GROUPED != 0), K_NT>(
        input_tiles_ptr, output_tiles_ptr, output_indices_ptr,
        temp_costs_ptr, temp_edges_ptr, lut, tile_len, num_tiles);
}

#elif KERNEL_KIND == 2

#if !RTC_ROCM && (RTC_SM >= 1000)
#define QTF_MIN_BLKS ((K_KA == 1) ? 3 : 2)
#else
#define QTF_MIN_BLKS 2
#endif

extern "C" __global__ __launch_bounds__(512, QTF_MIN_BLKS)
void quantize_tiles_frac_generic_rtc(
    const float* __restrict__ input_tiles_ptr,
    float* __restrict__ output_tiles_ptr,
    u16* __restrict__ output_indices_ptr,
    rtc_half* __restrict__ temp_costs_ptr,
    u16* __restrict__ temp_edges_ptr,
    const rtc_half2* __restrict__ lut,
    const int tile_len,
    const int num_tiles)
{
    using namespace rtc_qt_ns;
    constexpr int KA = K_KA;
    constexpr u32 MASK = K_MASK;
    constexpr int L = 256;
    constexpr int NT = 512;
    constexpr int NW = NT / 32;
    constexpr int KB = KA + 1;
    constexpr int edges_max = 65536 >> KA;
    constexpr int edges_last = 65536 >> (KA + (MASK & 1u));
    (void) lut;
    (void) tile_len;

    extern __shared__ u8 shbuf[];
    u8* sh = shbuf;
    const int slot = blockIdx.x;
    const int thread = threadIdx.x;
    const float* input_tile = nullptr;
    float* output_tile = nullptr;
    u16* output_indices = nullptr;
    constexpr int row_bytes = QTF_HISTORY_WORDS * (int) sizeof(u16);
    u8* history = reinterpret_cast<u8*>(temp_edges_ptr) + (u64) L * row_bytes * slot;

    rtc_half* sh_input_tile = (rtc_half*) sh; sh += L * sizeof(rtc_half);
    int* sh_idx = (int*) sh;

    rtc_half* temp_costs = temp_costs_ptr + (u64) 2 * edges_max * slot;
    rtc_half* temp_costs_inc = temp_costs + edges_max;

    auto ring = [&](int i, int roll)
    {
        int ri = i + roll;
        if (ri >= L) ri -= L;
        return ri;
    };

    auto forward = [&](int roll, int pre_state)
    {
        for (int i = 0; i < L; ++i)
        {
            const int ri = ring(i, roll);
            rtc_half* t = temp_costs;
            temp_costs = temp_costs_inc;
            temp_costs_inc = t;
            const bool first = i == 0;
            const bool write_hist = pre_state >= 0 || ri < L / 2;
            u8* hist_row = history + (u64) row_bytes * ri;
            const rtc_half w = sh_input_tile[ri];
            const int din = (int) ((MASK >> (ri & 15)) & 1u);
            const int dout = (int) ((MASK >> ((ri + 1) & 15)) & 1u);
            switch (din * 2 + dout)
            {
                case 0: qt_frac_step<KA, KA>(w, temp_costs_inc, temp_costs, hist_row, first, pre_state, write_hist, thread); break;
                case 1: qt_frac_step<KA, KB>(w, temp_costs_inc, temp_costs, hist_row, first, pre_state, write_hist, thread); break;
                case 2: qt_frac_step<KB, KA>(w, temp_costs_inc, temp_costs, hist_row, first, pre_state, write_hist, thread); break;
                default: qt_frac_step<KB, KB>(w, temp_costs_inc, temp_costs, hist_row, first, pre_state, write_hist, thread); break;
            }
            __syncthreads();
        }
    };

    auto argmin_cost = [&]()
    {
        u32 best = 0x7c00ffffu;
        for (int e = thread; e < edges_last; e += NT)
        {
            u32 v = (u32) (e & 1023);
            u32 rank = ((rtc_brev(v >> 5) >> 27) << 10) | ((rtc_brev(v & 31u) >> 27) << 5) | (u32) (e >> 10);
            u32 key = ((u32) temp_costs[e].raw << 16) | rank;
            best = min_u32(best, key);
        }
        best = rtc_reduce_min_u32(best);
        if ((thread & 31) == 0)
            ((u32*) sh_idx)[thread >> 5] = best;
        __syncthreads();
        if (thread < 32)
        {
            best = thread < NW ? ((u32*) sh_idx)[thread] : 0x7c00ffffu;
            best = rtc_reduce_min_u32(best);
        }
        u32 rank = best & 65535u;
        u32 v = ((rtc_brev(rank >> 10) >> 27) << 5) | (rtc_brev((rank >> 5) & 31u) >> 27);
        return best >= 0x7c000000u ? 0 : (int) (((rank & 31u) << 10) | v);
    };

    auto backward = [&](int roll, bool write, int edge)
    {
        if (thread == 0)
        {
            for (int i = L - 1; i >= 0; --i)
            {
                const int ri = ring(i, roll);
                const int kin = KA + (int) ((MASK >> (ri & 15)) & 1u);
                const int kout = KA + (int) ((MASK >> ((ri + 1) & 15)) & 1u);
                const int bits = qt_frac_branch_bits(kout);
                const int lane = (edge / 2) % NT;
                const int bit = (2 * (edge / (2 * NT)) + (edge & 1)) * bits;
                const int packed = history[ri * row_bytes + (bit / 8) * NT + lane];
                const int branch = (packed >> (bit % 8)) & ((1 << kout) - 1);
                const int encoded = (branch << (16 - kout)) | edge;
                edge = encoded >> kin;
                if (write)
                {
                    output_indices[ri] = (u16) encoded;
                    output_tile[ri] = rtc_h_to_f(rtc_decode_3inst<2>((u32) encoded));
                }
                else if (ri == 0) break;
            }
        }
        if (thread == 0) sh_idx[0] = edge;
        __syncthreads();
        return sh_idx[0];
    };

    for (int tile_idx = (int) blockIdx.x; tile_idx < num_tiles; tile_idx += (int) gridDim.x)
    {
        input_tile = input_tiles_ptr + (u64) L * tile_idx;
        output_tile = output_tiles_ptr + (u64) L * tile_idx;
        output_indices = output_indices_ptr + (u64) L * tile_idx;
        for (int i = thread; i < L; i += NT) sh_input_tile[i] = rtc_f_to_h(input_tile[i]);
        __syncthreads();
        forward(L / 2, -1);
        int end_state = backward(L / 2, false, argmin_cost());
        forward(0, end_state);
        backward(0, true, end_state);
    }
}

#elif KERNEL_KIND == 3

extern "C" __global__ __launch_bounds__(1024, 1)
void quantize_tiles_frac_opt_rtc(
    const float* __restrict__ in,
    float* __restrict__ out,
    u16* __restrict__ ids,
    rtc_half* temp_costs,
    u16* __restrict__ hist,
    const rtc_half2* lut,
    const int tile_len,
    const int num_tiles)
{
    using namespace rtc_qt_ns;
    constexpr int K = K_KA;
    constexpr int NT = 1024;
    static_assert(K >= 1 && K <= 3, "K_KA must be 1..3");
    constexpr int V = K == 1 ? 1 : 2;
    constexpr int N = 65536 >> K;
    (void) temp_costs;
    (void) lut;
    (void) tile_len;

#if RTC_ROCM
    constexpr bool INPLACE = (K == 1);
    __shared__ u32 shared[N / 2 + (INPLACE ? 0 : N / 4)];
    rtc_half* wide = reinterpret_cast<rtc_half*>(shared);
    rtc_half* narrow = wide + (INPLACE ? 0 : N);
#else
    constexpr bool INPLACE = false;
    extern __shared__ u32 shared[];
    rtc_half* wide = reinterpret_cast<rtc_half*>(shared);
    rtc_half* narrow = wide + N;
#endif
    const int t = threadIdx.x;
    u32* history = reinterpret_cast<u32*>(hist) + (u64) (blockIdx.x * 256) * NT;

    rtc_half2 values[32];
    RTC_UNROLL
    for (int j = 0; j < 32; ++j)
    {
        u32 s = (u32) (2 * (((j / V) * NT + t) * V + (j % V)));
        values[j] = rtc_decode_3inst_2<2>(s, s + 1u);
    }

    for (int tile_idx = (int) blockIdx.x; tile_idx < num_tiles; tile_idx += (int) gridDim.x)
    {
        const u64 base = (u64) tile_idx * 256;
        for (int pass = 0; pass < 2; ++pass)
        {
            const int start = pass ? (int) shared[0] : 0;
            if (pass) __syncthreads();
            RTC_UNROLL
            for (int i = t; i < N / 2; i += NT)
            {
                u32 a = (!pass || start == i * 2) ? 0u : 0x7c00u;
                u32 b = (!pass || start == i * 2 + 1) ? 0u : 0x7c00u;
                shared[i] = a | (b << 16);
            }
            __syncthreads();

            if (!pass)
            {
                #pragma unroll 1
                for (int i = 0; i < 128; i += 2)
                {
                    const int r0 = i ^ 128;
                    rtc_half2 x0 = rtc_h2_splat(rtc_f_to_h(rtc_ldg_f32(in + base + r0)));
                    qt_frac_opt_transition<K, K + 1, V, INPLACE, false>(x0, wide, narrow, values);
                    __syncthreads();

                    const int r1 = (i + 1) ^ 128;
                    rtc_half2 x1 = rtc_h2_splat(rtc_f_to_h(rtc_ldg_f32(in + base + r1)));
                    qt_frac_opt_transition<K + 1, K, V, INPLACE, false>(x1, narrow, wide, values);
                    __syncthreads();
                }
                #pragma unroll 1
                for (int i = 128; i < 256; i += 2)
                {
                    const int r0 = i ^ 128;
                    rtc_half2 x0 = rtc_h2_splat(rtc_f_to_h(rtc_ldg_f32(in + base + r0)));
                    history[r0 * NT + t] = qt_frac_opt_transition<K, K + 1, V, INPLACE, true>(x0, wide, narrow, values);
                    __syncthreads();

                    const int r1 = (i + 1) ^ 128;
                    rtc_half2 x1 = rtc_h2_splat(rtc_f_to_h(rtc_ldg_f32(in + base + r1)));
                    history[r1 * NT + t] = qt_frac_opt_transition<K + 1, K, V, INPLACE, true>(x1, narrow, wide, values);
                    __syncthreads();
                }
            }
            else
            {
                #pragma unroll 1
                for (int i = 0; i < 256; i += 2)
                {
                    rtc_half2 x0 = rtc_h2_splat(rtc_f_to_h(rtc_ldg_f32(in + base + i)));
                    history[i * NT + t] = qt_frac_opt_transition<K, K + 1, V, INPLACE, true>(x0, wide, narrow, values);
                    __syncthreads();

                    rtc_half2 x1 = rtc_h2_splat(rtc_f_to_h(rtc_ldg_f32(in + base + i + 1)));
                    history[(i + 1) * NT + t] = qt_frac_opt_transition<K + 1, K, V, INPLACE, true>(x1, narrow, wide, values);
                    __syncthreads();
                }
            }

            if (!pass)
            {
                u32 best = 0x7c00ffffu;
                for (int e = t; e < N; e += NT)
                {
                    u32 v = (u32) (e & 1023);
                    u32 rank = ((rtc_brev(v >> 5) >> 27) << 10) | ((rtc_brev(v & 31u) >> 27) << 5) | (u32) (e >> 10);
                    best = min_u32(best, ((u32) wide[e].raw << 16) | rank);
                }
                best = rtc_reduce_min_u32(best);
                __syncthreads();
                if ((t & 31) == 0) shared[t >> 5] = best;
                __syncthreads();
                if (t < 32)
                {
                    best = rtc_reduce_min_u32(shared[t]);
                    if (t == 0)
                    {
                        u32 rank = best & 65535u;
                        u32 v = ((rtc_brev(rank >> 10) >> 27) << 5) | (rtc_brev((rank >> 5) & 31u) >> 27);
                        u32 edge = best >= 0x7c000000u ? 0u : (((rank & 31u) << 10) | v);
                        #pragma unroll 1
                        for (int i = 127; i >= 0; --i)
                            edge = qt_frac_opt_window<K, V>(history, i, edge) >> (K + (i & 1));
                        shared[0] = edge;
                    }
                }
            }
            else if (t == 0)
            {
                u32 edge = (u32) start;
                #pragma unroll 1
                for (int i = 255; i >= 0; --i)
                {
                    u32 code = qt_frac_opt_window<K, V>(history, i, edge);
                    shared[i] = code;
                    edge = code >> (K + (i & 1));
                }
            }
            __syncthreads();
        }
        if (t < 256)
        {
            u32 code = shared[t];
            ids[base + t] = (u16) code;
            out[base + t] = rtc_h_to_f(rtc_decode_3inst<2>(code));
        }
        __syncthreads();
    }
}

#elif KERNEL_KIND == 4

extern "C" __global__ __launch_bounds__(256)
void quantize_codebook_rtc(rtc_half* __restrict__ table)
{
    int state = blockIdx.x * blockDim.x + threadIdx.x;
    table[state] = rtc_decode_3inst<K_CB>((u32) state);
}

#elif KERNEL_KIND == 5

extern "C" __global__ __launch_bounds__(64)
void decode_rtc(
    const u16* __restrict__ input_tiles_ptr,
    void* __restrict__ output_tiles_ptr,
    int cols)
{
    int col = threadIdx.x + blockIdx.x * 64;
    if (col >= cols) return;
    int row = blockIdx.y;
    int idx = row * cols + col;
    u32 enc = (u32) input_tiles_ptr[idx];
    rtc_half w = rtc_decode_3inst<K_CB>(enc);
    if constexpr (K_FP32 != 0)
        ((float*) output_tiles_ptr)[idx] = rtc_h_to_f(w);
    else
        ((rtc_half*) output_tiles_ptr)[idx] = w;
}

#elif KERNEL_KIND == 6

extern "C" __global__ __launch_bounds__(1024)
void test_distribution_rtc(
    const float* __restrict__ input_ptr,
    float* __restrict__ dist_output_ptr,
    float* __restrict__ ref_output_ptr,
    u64 numel,
    u64 num_bins,
    float min_value,
    float max_value)
{
    constexpr int NT = 1024;
    constexpr int MAX_BINS = 1024;
    __shared__ int histogram[MAX_BINS];

    auto reset_histogram = [&]()
    {
        for (int i = threadIdx.x; i < (int) num_bins; i += NT)
            histogram[i] = 0;
        __syncthreads();
    };
    auto write_histogram = [&](float* output_ptr, u64 sc)
    {
        float scf = (float) sc;
        for (int i = threadIdx.x; i < (int) num_bins; i += NT)
            output_ptr[i] = ((float) histogram[i]) / scf;
        __syncthreads();
    };
    auto count = [&](float val)
    {
        val -= min_value;
        val /= (max_value - min_value);
        val *= (float) num_bins;
        int idx = (int) val;
        if (idx < 0) idx = 0;
        if (idx > (int) num_bins - 1) idx = (int) num_bins - 1;
        atomicAdd(&histogram[idx], 1);
    };

    if (ref_output_ptr)
    {
        reset_histogram();
        for (u64 i = threadIdx.x; i < 65536u; i += NT)
            count(rtc_h_to_f(rtc_decode_3inst<K_CB>((u32) (i & 0xffffu))));
        __syncthreads();
        write_histogram(ref_output_ptr, 65536u);
    }

    reset_histogram();
    for (u64 i = threadIdx.x; i < numel; i += NT)
        count(input_ptr[i]);
    __syncthreads();
    write_histogram(dist_output_ptr, numel);
}

#elif KERNEL_KIND == 7

// Fused LDLQ tile gather + add compensation + tensor-core 16x16 permute:
// reads weights[b, gi:gi+16, :] + comp[b, comp_r0:comp_r0+16, :] and writes tiles_in[B * tiles_n, 256]
extern "C" __global__ __launch_bounds__(256)
void ldlq_pack_tiles_rtc(
    const float* __restrict__ weights,
    const float* __restrict__ comp,
    float* __restrict__ tiles_in,
    const int size_n,
    const int tiles_n,
    const i64 w_bstride,
    const i64 comp_bstride,
    const int gi,
    const int comp_r0)
{
    const int tile = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    const int b = tile / tiles_n;
    const int tn = tile - b * tiles_n;
    const int l = t >> 3;
    const int e = t & 7;
    const int r = (l & 3) * 2 + (e & 1) + ((e & 2) ? 8 : 0);
    const int c = (l >> 2) + ((e & 4) ? 8 : 0);
    const u64 col = (u64) tn * 16u + (u64) c;
    const u64 w_idx = (u64) b * (u64) w_bstride + (u64) (gi + r) * (u64) size_n + col;
    const u64 c_idx = (u64) b * (u64) comp_bstride + (u64) (comp_r0 + r) * (u64) size_n + col;
    tiles_in[(u64) tile * 256u + (u64) t] = weights[w_idx] + comp[c_idx];
}

#elif KERNEL_KIND == 8

// Fused LDLQ tile inverse permute + scatter weight_q + copy encoded + compute err_buf = weights - weight_q
extern "C" __global__ __launch_bounds__(256)
void ldlq_unpack_tiles_rtc(
    const float* __restrict__ weights,
    const float* __restrict__ tiles_out,
    const u16* __restrict__ tiles_idx,
    float* __restrict__ weight_q,
    u16* __restrict__ encoded,
    float* __restrict__ err_buf,
    const int size_n,
    const int tiles_k,
    const int tiles_n,
    const i64 w_bstride,
    const i64 err_bstride,
    const int gi,
    const int bi)
{
    const int tile = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    const int b = tile / tiles_n;
    const int tn = tile - b * tiles_n;
    const int l = t >> 3;
    const int e = t & 7;
    const int r = (l & 3) * 2 + (e & 1) + ((e & 2) ? 8 : 0);
    const int c = (l >> 2) + ((e & 4) ? 8 : 0);
    const u64 col = (u64) tn * 16u + (u64) c;
    const u64 w_idx = (u64) b * (u64) w_bstride + (u64) (gi + r) * (u64) size_n + col;
    const u64 e_idx = (u64) b * (u64) err_bstride + (u64) (bi + r) * (u64) size_n + col;
    const u64 t_idx = (u64) tile * 256u + (u64) t;
    const float qv = tiles_out[t_idx];
    weight_q[w_idx] = qv;
    err_buf[e_idx] = weights[w_idx] - qv;
    const int tk = gi >> 4;
    const u64 enc_idx = (((u64) b * (u64) tiles_k + (u64) tk) * (u64) tiles_n + (u64) tn) * 256u + (u64) t;
    encoded[enc_idx] = tiles_idx[t_idx];
}

#endif
