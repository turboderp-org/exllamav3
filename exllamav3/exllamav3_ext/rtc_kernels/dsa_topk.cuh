// Self-contained NVRTC / hipRTC kernels for DSA lightning-indexer top-k & sequence state:
//   KERNEL_KIND == 0: dsa_topk_rtc       (K_VEC, K_FP32)   [Graph slots: 0=scores, 2=T, 3=s_stride]
//   KERNEL_KIND == 1: dsa_topk_split_rtc (K_VEC, K_FP32)   [Graph slots: 0=scores, 4=T, 5=s_stride]
//   KERNEL_KIND == 2: dsa_topk_merge_rtc (K_FP32)
//   KERNEL_KIND == 3: dsa_seq_state_rtc                    [Graph slot:  0=seqlens]

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#define DSA_TOPK_THREADS 1024
#define DSA_TOPK_SPLIT_G 32
#define DSA_INT_MAX 2147483647

#if KERNEL_KIND <= 2

RTC_INLINE u16 topk_key_u16(const u16 u)
{
    return (u & 0x8000u) ? (u16) (~u) : (u16) (u | 0x8000u);
}

RTC_INLINE void topk_find_bucket(const int* hist, int target, int lane, int* res)
{
    int g0 = 255 - 8 * lane;
    int gs = 0;
    RTC_UNROLL
    for (int j = 0; j < 8; ++j) gs += hist[g0 - j];
    int incl = gs;
    RTC_UNROLL
    for (int o = 1; o < 32; o <<= 1)
    {
        int n = rtc_shfl_up(incl, o);
        if (lane >= o) incl += n;
    }
    int excl = incl - gs;
    bool cross = excl < target && incl >= target;
    u32 bal = rtc_ballot(cross);
    if (!bal)
    {
        if (lane == 31) { res[0] = -1; res[1] = incl; }
        return;
    }
    if (lane == rtc_ffs(bal) - 1)
    {
        int acc = excl;
        int b = g0;
        RTC_UNROLL
        for (int j = 0; j < 8; ++j)
        {
            b = g0 - j;
            if (acc + hist[b] >= target) break;
            acc += hist[b];
        }
        res[0] = b;
        res[1] = acc;
    }
}

template <typename S> struct TopkScore;

template <> struct TopkScore<rtc_half>
{
    using key_t = u16;
    static constexpr int PASSES = 2;
    static constexpr key_t KEY_NEG_INF = 0x03ffu;
    static RTC_INLINE key_t key(const rtc_half h) { return topk_key_u16(h.raw); }
    static RTC_INLINE void load8(const rtc_half* row, const int i8, key_t* ks)
    {
        uint4 v = ((const uint4*) row)[i8];
        u32 w[4] = { v.x, v.y, v.z, v.w };
        RTC_UNROLL
        for (int j = 0; j < 4; ++j)
        {
            ks[2 * j] = topk_key_u16((u16) w[j]);
            ks[2 * j + 1] = topk_key_u16((u16) (w[j] >> 16));
        }
    }
};

template <> struct TopkScore<float>
{
    using key_t = u32;
    static constexpr int PASSES = 4;
    static constexpr key_t KEY_NEG_INF = 0x007fffffu;
    static RTC_INLINE key_t key_u(const u32 u)
    {
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }
    static RTC_INLINE key_t key(const float f) { return key_u((u32) rtc_float_as_int(f)); }
    static RTC_INLINE void load8(const float* row, const int i8, key_t* ks)
    {
        RTC_UNROLL
        for (int h = 0; h < 2; ++h)
        {
            uint4 v = ((const uint4*) row)[2 * i8 + h];
            ks[4 * h] = key_u(v.x);
            ks[4 * h + 1] = key_u(v.y);
            ks[4 * h + 2] = key_u(v.z);
            ks[4 * h + 3] = key_u(v.w);
        }
    }
};

template <bool VEC, typename S>
RTC_INLINE void topk_radix_select
(
    const S* row_s,
    const int T,
    const int k,
    int* hist,
    int* sh_res,
    typename TopkScore<S>::key_t& thresh,
    int& n_eq_take
)
{
    using TS = TopkScore<S>;
    using key_t = typename TS::key_t;
    constexpr key_t KEY_NEG_INF = TS::KEY_NEG_INF;
    const int t = (int) threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    const int T8 = VEC ? T >> 3 : 0;

    key_t prefix = 0;
    int need = k;
    thresh = KEY_NEG_INF;
    n_eq_take = 0;

    #pragma unroll 1
    for (int p = 0; p < TS::PASSES; ++p)
    {
        const int shift = 8 * (TS::PASSES - 1 - p);
        if (t < 256) hist[t] = 0;
        __syncthreads();
        for (int i = t; i < T8; i += DSA_TOPK_THREADS)
        {
            key_t ks[8];
            TS::load8(row_s, i, ks);
            RTC_UNROLL
            for (int j = 0; j < 8; ++j)
            {
                const key_t hi = p == 0 ? (key_t) 0 : (key_t) (ks[j] >> (shift + 8));
                if (ks[j] > KEY_NEG_INF && hi == prefix)
                    rtc_sh_atomic_add_i32(&hist[(ks[j] >> shift) & 0xffu], 1);
            }
        }
        for (int i = T8 * 8 + t; i < T; i += DSA_TOPK_THREADS)
        {
            const key_t key = TS::key(row_s[i]);
            const key_t hi = p == 0 ? (key_t) 0 : (key_t) (key >> (shift + 8));
            if (key > KEY_NEG_INF && hi == prefix)
                rtc_sh_atomic_add_i32(&hist[(key >> shift) & 0xffu], 1);
        }
        __syncthreads();
        if (warp == 0)
            topk_find_bucket(hist, need, lane, sh_res);
        __syncthreads();
        const int b = sh_res[0];
        if (p == 0 && b < 0)
            return;
        need -= sh_res[1];
        prefix = (key_t) ((prefix << 8) | (key_t) RTC_MAX(b, 0));
    }
    thresh = prefix;
    n_eq_take = need;
}

template <bool VEC, typename S>
RTC_INLINE u32 topk_slot_mask
(
    const S* row_s,
    const int i8,
    const int T,
    const int pass,
    const typename TopkScore<S>::key_t thresh
)
{
    using TS = TopkScore<S>;
    using key_t = typename TS::key_t;
    constexpr key_t KEY_NEG_INF = TS::KEY_NEG_INF;
    const int T8 = VEC ? T >> 3 : 0;
    const int n_slots = (T + 7) >> 3;
    u32 m = 0u;
    if (VEC && i8 < T8)
    {
        key_t ks[8];
        TS::load8(row_s, i8, ks);
        RTC_UNROLL
        for (int j = 0; j < 8; ++j)
        {
            bool px = pass == 0 ? (ks[j] > thresh) : (ks[j] == thresh);
            if (px && ks[j] > KEY_NEG_INF) m |= 1u << j;
        }
    }
    else if (i8 >= T8 && i8 < n_slots)
    {
        RTC_UNROLL
        for (int j = 0; j < 8; ++j)
        {
            int idx = i8 * 8 + j;
            if (idx >= T) break;
            key_t kx = TS::key(row_s[idx]);
            bool px = pass == 0 ? (kx > thresh) : (kx == thresh);
            if (px && kx > KEY_NEG_INF) m |= 1u << j;
        }
    }
    return m;
}

#ifndef K_FP32
#define K_FP32 0
#endif

#if K_FP32
using DsaScoreT = float;
#else
using DsaScoreT = rtc_half;
#endif

#endif // KERNEL_KIND <= 2

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: dsa_topk_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

#ifndef K_VEC
#define K_VEC 1
#endif

extern "C" __global__ __launch_bounds__(DSA_TOPK_THREADS)
void dsa_topk_rtc
(
    const DsaScoreT* __restrict__ scores, // slot 0: GP_dsa_scores
    int* __restrict__ out,
    int T,                                // slot 2: GP_dsa_T
    const int s_stride,                   // slot 3: GP_dsa_stride
    const int k,
    const int k_pad,
    const int* __restrict__ t_ptr,
    const int t_seq
)
{
    if (t_ptr) T = t_seq > 0 ? t_ptr[(int) blockIdx.x / t_seq] : *t_ptr;

    const DsaScoreT* row_s = scores + (u64) blockIdx.x * (u64) s_stride;
    int* row_o = out + (u64) blockIdx.x * (u64) k_pad;
    int t = (int) threadIdx.x;
    int lane = t % 32;
    int warp = t / 32;
    constexpr int NUM_WARPS = DSA_TOPK_THREADS / 32;

    __shared__ int hist[256];
    __shared__ int warp_cnt[NUM_WARPS];
    __shared__ int warp_off[NUM_WARPS];
    __shared__ int sh_res[2];
    __shared__ int sh_tile_total;

    typename TopkScore<DsaScoreT>::key_t thresh;
    int n_eq_take;
    topk_radix_select<K_VEC != 0, DsaScoreT>(row_s, T, k, hist, sh_res, thresh, n_eq_take);

    const int n_slots = (T + 7) >> 3;
    const int n_tiles = (n_slots + DSA_TOPK_THREADS - 1) / DSA_TOPK_THREADS;
    int base = 0;

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass)
    {
        const int eq_start = base;
        const int cap_end = pass == 0 ? DSA_INT_MAX : eq_start + n_eq_take;
        for (int t0 = 0; t0 < n_tiles && base < cap_end; ++t0)
        {
            int i8 = t0 * DSA_TOPK_THREADS + t;
            u32 m = topk_slot_mask<K_VEC != 0, DsaScoreT>(row_s, i8, T, pass, thresh);
            int c = rtc_popc(m);
            int incl = c;
            RTC_UNROLL
            for (int o = 1; o < 32; o <<= 1)
            {
                int n = rtc_shfl_up(incl, o);
                if (lane >= o) incl += n;
            }
            if (lane == 31) warp_cnt[warp] = incl;
            __syncthreads();
            if (warp == 0)
            {
                int wc = lane < NUM_WARPS ? warp_cnt[lane] : 0;
                int wincl = wc;
                RTC_UNROLL
                for (int o = 1; o < 32; o <<= 1)
                {
                    int n = rtc_shfl_up(wincl, o);
                    if (lane >= o) wincl += n;
                }
                if (lane < NUM_WARPS) warp_off[lane] = wincl - wc;
                if (lane == 31) sh_tile_total = wincl;
            }
            __syncthreads();
            int obase = base + warp_off[warp] + (incl - c);
            int ibase = i8 * 8;
            while (m)
            {
                int j = rtc_ffs(m) - 1;
                m &= m - 1u;
                if (obase < cap_end)
                    row_o[obase] = ibase + j;
                ++obase;
            }
            base += sh_tile_total;
        }
        if (pass == 1)
            base = RTC_MIN(base, cap_end);
    }
    int emitted = base;

    for (int j = emitted + t; j < k_pad; j += DSA_TOPK_THREADS)
        row_o[j] = -1;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: dsa_topk_split_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

#ifndef K_VEC
#define K_VEC 1
#endif

extern "C" __global__ __launch_bounds__(DSA_TOPK_THREADS)
void dsa_topk_split_rtc
(
    const DsaScoreT* __restrict__ scores, // slot 0: GP_dsa_scores
    int* __restrict__ ws_idx,
    DsaScoreT* __restrict__ ws_scr,
    int* __restrict__ ws_cnt,
    int T,                                // slot 4: GP_dsa_T
    const int s_stride,                   // slot 5: GP_dsa_stride
    const int k,
    const int k_pad,
    const int* __restrict__ t_ptr,
    const int ws_G,
    const int ws_slot,
    const int idx_offset
)
{
    if (t_ptr) T = *t_ptr;

    const bool tile = ws_slot >= 0;
    const int g = tile ? ws_slot : (int) blockIdx.y;
    const int G = tile ? ws_G : (int) gridDim.y;
    const int span = tile ? T : (((T + G - 1) / G + 7) & ~7);
    const int beg = tile ? 0 : g * span;
    const int Tl = RTC_MIN(beg + span, T) - beg;
    int* row_ws = ws_idx + ((u64) blockIdx.x * (u64) G + (u64) g) * (u64) k_pad;
    DsaScoreT* row_scr = ws_scr + ((u64) blockIdx.x * (u64) G + (u64) g) * (u64) k_pad;
    int* cnt_out = ws_cnt + (u64) blockIdx.x * (u64) G + (u64) g;

    int t = (int) threadIdx.x;
    if (Tl <= 0)
    {
        if (t == 0) *cnt_out = 0;
        return;
    }

    const DsaScoreT* row_s = scores + (u64) blockIdx.x * (u64) s_stride + (u64) beg;
    int lane = t % 32;
    int warp = t / 32;
    constexpr int NUM_WARPS = DSA_TOPK_THREADS / 32;

    __shared__ int hist[256];
    __shared__ int warp_cnt[NUM_WARPS];
    __shared__ int warp_off[NUM_WARPS];
    __shared__ int sh_res[2];
    __shared__ int sh_tile_total;

    typename TopkScore<DsaScoreT>::key_t thresh;
    int n_eq_take;
    topk_radix_select<K_VEC != 0, DsaScoreT>(row_s, Tl, k, hist, sh_res, thresh, n_eq_take);

    const int n_slots = (Tl + 7) >> 3;
    const int n_tiles = (n_slots + DSA_TOPK_THREADS - 1) / DSA_TOPK_THREADS;
    int base = 0;

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass)
    {
        const int eq_start = base;
        const int cap_end = pass == 0 ? DSA_INT_MAX : eq_start + n_eq_take;
        for (int t0 = 0; t0 < n_tiles && base < cap_end; ++t0)
        {
            int i8 = t0 * DSA_TOPK_THREADS + t;
            u32 m = topk_slot_mask<K_VEC != 0, DsaScoreT>(row_s, i8, Tl, pass, thresh);
            int c = rtc_popc(m);
            int incl = c;
            RTC_UNROLL
            for (int o = 1; o < 32; o <<= 1)
            {
                int n = rtc_shfl_up(incl, o);
                if (lane >= o) incl += n;
            }
            if (lane == 31) warp_cnt[warp] = incl;
            __syncthreads();
            if (warp == 0)
            {
                int wc = lane < NUM_WARPS ? warp_cnt[lane] : 0;
                int wincl = wc;
                RTC_UNROLL
                for (int o = 1; o < 32; o <<= 1)
                {
                    int n = rtc_shfl_up(wincl, o);
                    if (lane >= o) wincl += n;
                }
                if (lane < NUM_WARPS) warp_off[lane] = wincl - wc;
                if (lane == 31) sh_tile_total = wincl;
            }
            __syncthreads();
            int obase = base + warp_off[warp] + (incl - c);
            int ibase = i8 * 8;
            while (m)
            {
                int j = rtc_ffs(m) - 1;
                m &= m - 1u;
                if (obase < cap_end)
                {
                    row_ws[obase] = idx_offset + beg + ibase + j;
                    row_scr[obase] = row_s[ibase + j];
                }
                ++obase;
            }
            base += sh_tile_total;
        }
        if (pass == 1)
            base = RTC_MIN(base, cap_end);
    }
    if (t == 0)
        *cnt_out = base;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 2: dsa_topk_merge_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(DSA_TOPK_THREADS)
void dsa_topk_merge_rtc
(
    const int* __restrict__ ws_idx,
    const DsaScoreT* __restrict__ ws_scr,
    const int* __restrict__ ws_cnt,
    int* __restrict__ out,
    const int G,
    const int k,
    const int k_pad,
    DsaScoreT* __restrict__ out_scr,
    int* __restrict__ out_cnt,
    const int out_stride,
    const int out_cnt_stride
)
{
    using TS = TopkScore<DsaScoreT>;
    using key_t = typename TS::key_t;

    const int* row_ws = ws_idx + (u64) blockIdx.x * (u64) G * (u64) k_pad;
    const DsaScoreT* row_scr = ws_scr + (u64) blockIdx.x * (u64) G * (u64) k_pad;
    const int* row_cnt = ws_cnt + (u64) blockIdx.x * (u64) G;
    int* row_o = out + (u64) blockIdx.x * (u64) out_stride;
    DsaScoreT* row_os = out_scr ? out_scr + (u64) blockIdx.x * (u64) out_stride : nullptr;
    int t = (int) threadIdx.x;
    int lane = t % 32;
    int warp = t / 32;
    constexpr int NUM_WARPS = DSA_TOPK_THREADS / 32;

    __shared__ int hist[256];
    __shared__ int cnt_sh[DSA_TOPK_SPLIT_G];
    __shared__ int warp_cnt[NUM_WARPS];
    __shared__ int warp_off[NUM_WARPS];
    __shared__ int sh_res[2];
    __shared__ int sh_tile_total;

    if (t < G) cnt_sh[t] = row_cnt[t];
    __syncthreads();

    int total = 0;
    for (int g = 0; g < G; ++g) total += cnt_sh[g];

    if (total >= k)
    {
        key_t prefix = 0;
        int need = k;
        #pragma unroll 1
        for (int p = 0; p < TS::PASSES; ++p)
        {
            const int shift = 8 * (TS::PASSES - 1 - p);
            if (t < 256) hist[t] = 0;
            __syncthreads();
            for (int g = 0; g < G; ++g)
            {
                int cg = cnt_sh[g];
                for (int i = t; i < cg; i += DSA_TOPK_THREADS)
                {
                    const key_t key = TS::key(row_scr[g * k_pad + i]);
                    const key_t hi = p == 0 ? (key_t) 0 : (key_t) (key >> (shift + 8));
                    if (hi == prefix) rtc_sh_atomic_add_i32(&hist[(key >> shift) & 0xffu], 1);
                }
            }
            __syncthreads();
            if (warp == 0)
                topk_find_bucket(hist, need, lane, sh_res);
            __syncthreads();
            need -= sh_res[1];
            prefix = (key_t) ((prefix << 8) | (key_t) RTC_MAX(sh_res[0], 0));
        }
        const key_t thresh = prefix;
        const int n_eq_take = need;

        int base = 0;
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass)
        {
            const int eq_start = base;
            const int cap_end = pass == 0 ? DSA_INT_MAX : eq_start + n_eq_take;
            for (int g = 0; g < G && base < cap_end; ++g)
            {
                int cg = cnt_sh[g];
                for (int c0 = 0; c0 < cg && base < cap_end; c0 += DSA_TOPK_THREADS)
                {
                    int i = c0 + t;
                    int gidx = -1;
                    DsaScoreT gscr = DsaScoreT{};
                    bool sel = false;
                    if (i < cg)
                    {
                        gidx = row_ws[g * k_pad + i];
                        gscr = row_scr[g * k_pad + i];
                        key_t key = TS::key(gscr);
                        sel = pass == 0 ? (key > thresh) : (key == thresh);
                    }
                    int c = sel ? 1 : 0;
                    int incl = c;
                    RTC_UNROLL
                    for (int o = 1; o < 32; o <<= 1)
                    {
                        int n = rtc_shfl_up(incl, o);
                        if (lane >= o) incl += n;
                    }
                    if (lane == 31) warp_cnt[warp] = incl;
                    __syncthreads();
                    if (warp == 0)
                    {
                        int wc = lane < NUM_WARPS ? warp_cnt[lane] : 0;
                        int wincl = wc;
                        RTC_UNROLL
                        for (int o = 1; o < 32; o <<= 1)
                        {
                            int n = rtc_shfl_up(wincl, o);
                            if (lane >= o) wincl += n;
                        }
                        if (lane < NUM_WARPS) warp_off[lane] = wincl - wc;
                        if (lane == 31) sh_tile_total = wincl;
                    }
                    __syncthreads();
                    if (sel)
                    {
                        int obase = base + warp_off[warp] + (incl - c);
                        if (obase < cap_end)
                        {
                            row_o[obase] = gidx;
                            if (row_os) row_os[obase] = gscr;
                        }
                    }
                    base += sh_tile_total;
                }
            }
            if (pass == 1)
                base = RTC_MIN(base, cap_end);
        }
        for (int j = base + t; j < k_pad; j += DSA_TOPK_THREADS)
            row_o[j] = -1;
        if (out_cnt && t == 0) out_cnt[(u64) blockIdx.x * (u64) out_cnt_stride] = base;
    }
    else
    {
        int base = 0;
        for (int g = 0; g < G; ++g)
        {
            int cg = cnt_sh[g];
            for (int i = t; i < cg; i += DSA_TOPK_THREADS)
            {
                row_o[base + i] = row_ws[g * k_pad + i];
                if (row_os) row_os[base + i] = row_scr[g * k_pad + i];
            }
            base += cg;
        }
        for (int j = base + t; j < k_pad; j += DSA_TOPK_THREADS)
            row_o[j] = -1;
        if (out_cnt && t == 0) out_cnt[(u64) blockIdx.x * (u64) out_cnt_stride] = base;
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 3: dsa_seq_state_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 3

extern "C" __global__ void dsa_seq_state_rtc
(
    const int* __restrict__ seqlens,      // slot 0: GP_attn_seqlens
    int* __restrict__ arr,
    const int bsz,
    const int q_len,
    const int arr_stride,
    const int compress_rate
)
{
    int b = (int) threadIdx.x;
    if (b >= bsz) return;
    int sl = seqlens[b];
    arr[b] = sl;
    arr[arr_stride + b] = (sl + q_len) / compress_rate;
}

#endif
