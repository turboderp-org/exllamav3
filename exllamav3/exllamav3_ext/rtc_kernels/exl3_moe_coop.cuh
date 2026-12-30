// Runtime-compiled (NVRTC / hipRTC) fused decode-shaped MoE kernels (bsz 1..MAX_BSZN).
//
// Compile-time defines:
//   KERNEL_KIND:
//     0 = exl3_moe_coop_empty_rtc     (32 threads, no extra defines)
//     1 = exl3_moe_coop_rot_rtc       (512 threads, no extra defines)
//     2 = exl3_moe_coop_a_rtc         (K_BITS, K_CB, K_WIDE, K_HALF)
//     3 = exl3_moe_coop_b_rtc         (K_BITS, K_CB, K_WIDE, K_HALF)
//     4 = exl3_moe_coop_dp4a_a_rtc    (K_BITS, K_HALF, K_WIDE, K_BSZ1; CUDA only)
//     5 = exl3_moe_coop_dp4a_b_rtc    (K_BITS, K_HALF, K_WIDE, K_BSZ1; CUDA only)

#include "rtc_compat.cuh"
#include "rtc_moe_coop_params.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

namespace rtc_moe_coop_ns {

constexpr int WK = 16;                          // rot kernel & narrow k-split (warps per block)
constexpr int WNT = MOE_COOP_WNT;               // narrow adjacent n-tiles per warp
constexpr int PF = 4;                           // narrow prefetch ring depth
constexpr int FOLD = 4;                         // narrow fp16 -> fp32 fold cadence
constexpr int THREADS = WK * 32;
constexpr int COLS = WNT * 16;                  // narrow columns per warp
constexpr int ROWS = 8;                         // slots of one expert per block (MMA rows)

template <bool WIDE> __device__ constexpr int tile_warps()   { return WIDE ? 8 : WK; }
template <bool WIDE> __device__ constexpr int tile_threads() { return tile_warps<WIDE>() * 32; }
#if !RTC_ROCM && (RTC_SM == 860)
template <bool WIDE> __device__ constexpr int tile_min_blocks() { return WIDE ? 3 : 2; }
#else
template <bool WIDE> __device__ constexpr int tile_min_blocks() { return 1; }
#endif
template <bool WIDE> __device__ constexpr int tile_wnt()     { return WIDE ? 4 : WNT; }
template <bool WIDE> __device__ constexpr int tile_wcols()   { return tile_wnt<WIDE>() * 16; }
template <bool WIDE> __device__ constexpr int tile_wn()      { return WIDE ? 2 : 1; }
template <bool WIDE> __device__ constexpr int tile_wk()      { return tile_warps<WIDE>() / tile_wn<WIDE>(); }
template <bool WIDE> __device__ constexpr int tile_cols()    { return tile_wn<WIDE>() * tile_wcols<WIDE>(); }
template <bool WIDE> __device__ constexpr int tile_pf()      { return WIDE ? 2 : PF; }
template <bool WIDE> __device__ constexpr int tile_fold()    { return WIDE ? 2 : FOLD; }
template <bool WIDE> __device__ constexpr int tile_gpc()     { return tile_cols<WIDE>() >= 128 ? 1 : 128 / tile_cols<WIDE>(); }
template <bool WIDE> __device__ constexpr int tile_cpb()     { return tile_cols<WIDE>() >= 128 ? tile_cols<WIDE>() / 128 : 1; }

constexpr int MAX_SLOTS = 256;                  // MAX_BSZN * top_k bound (top_k <= 32)
constexpr float R_SCALE = 0.088388347648f;      // 1/sqrt(128)
__device__ constexpr int smem_red_bytes() { return WK * ROWS * COLS * 4; }   // 16384 B

static_assert(THREADS == MOE_COOP_THREADS, "block size mismatch");

template <int bits, bool WIDE = false>
__device__ constexpr bool tile_reg()
{
    if constexpr (WIDE) return bits == 2 || bits == 4;
#if !RTC_ROCM && (RTC_SM == 860)
    return bits == 2 || bits == 4;
#else
    return bits == 2 || bits == 3 || bits == 4;
#endif
}

// ---------------------------------------------------------------------------------------------
// Elementwise helpers

RTC_INLINE float coop_fminf(float a, float b)
{
#if RTC_ROCM
    return __builtin_fminf(a, b);
#else
    return fminf(a, b);
#endif
}

RTC_INLINE float act_silu(float x)
{
    float e = __expf(-x);
    return x * rtc_fdiv(1.0f, 1.0f + e);
}

RTC_INLINE float act_gelu(float x)
{
    const float c = 0.797884560803f;  // sqrt(2/Pi)
    float t = c * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + rtc_tanh_approx(t));
}

RTC_INLINE float act_relu2(float x)
{
    x = rtc_fmaxf(0.0f, x);
    return x * x;
}

RTC_INLINE float act_oai_swiglu(float g, float u, float limit)
{
    if (limit != 0.0f)
    {
        g = coop_fminf(g, limit);
        u = coop_fminf(rtc_fmaxf(u, -limit), limit);
    }
    float glu = g * (1.0f / (1.0f + __expf(-1.702f * g)));
    return (u + 1.0f) * glu;
}

RTC_INLINE float act_softcap_swiglu(float g, float u, float limit_g, float limit_u)
{
    float gc = limit_g * tanhf(g / limit_g);
    float uc = limit_u * tanhf(u / limit_u);
    return gc * (1.0f / (1.0f + __expf(-g))) * uc;
}

RTC_INLINE float act_gate(int act, bool gated, float g, float u, float limit, float limit2)
{
    if (act == MOE_COOP_ACT_SILU_OAI) return act_oai_swiglu(g, u, limit);
    if (act == MOE_COOP_ACT_SOFTCAP) return act_softcap_swiglu(g, u, limit, limit2);
    if (act == MOE_COOP_ACT_CLAMPED_RELU2)
    {
        if (u <= 0.0f) return 0.0f;
        float r = limit * tanhf(u / limit);
        return r * r;
    }
    float x;
    if (!gated) x = rtc_fmaxf(0.0f, u);
    else if (act == MOE_COOP_ACT_SILU) x = act_silu(g);
    else if (act == MOE_COOP_ACT_GELU) x = act_gelu(g);
    else x = act_relu2(g);
    if (limit != 0.0f)
    {
        u = coop_fminf(rtc_fmaxf(u, -limit), limit);
        x = coop_fminf(x, limit);
    }
    return x * u;
}

RTC_INLINE void had128(float& v0, float& v1, float& v2, float& v3, int lane)
{
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;
    rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane);
    v0 = h0 * R_SCALE;
    v1 = h1 * R_SCALE;
    v2 = h2 * R_SCALE;
    v3 = h3 * R_SCALE;
}

RTC_INLINE void unpack_h4(uint2 u, float& v0, float& v1, float& v2, float& v3)
{
    rtc_half2 a = rtc_h2_from_u32(u.x);
    rtc_half2 b = rtc_h2_from_u32(u.y);
    v0 = rtc_h2_lo_f(a);
    v1 = rtc_h2_hi_f(a);
    v2 = rtc_h2_lo_f(b);
    v3 = rtc_h2_hi_f(b);
}

RTC_INLINE void load_h4(const rtc_half* p, float& v0, float& v1, float& v2, float& v3)
{
    unpack_h4(*((const uint2*) p), v0, v1, v2, v3);
}

RTC_INLINE void load_h4_cg(const rtc_half* p, float& v0, float& v1, float& v2, float& v3)
{
    unpack_h4(rtc_ldcg_u2((const uint2*) p), v0, v1, v2, v3);
}

RTC_INLINE void load_f4_cg(const float* p, float& v0, float& v1, float& v2, float& v3)
{
    float4 f = rtc_ldcg_f4((const float4*) p);
    v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
}

RTC_INLINE void store_h4(rtc_half* p, float v0, float v1, float v2, float v3)
{
    rtc_half2 a = rtc_f2_to_h2(v0, v1);
    rtc_half2 b = rtc_f2_to_h2(v2, v3);
    uint2 u;
    u.x = a.raw;
    u.y = b.raw;
    *((uint2*) p) = u;
}

RTC_INLINE void scale_h4(const rtc_half* p, float& v0, float& v1, float& v2, float& v3)
{
    float s0, s1, s2, s3;
    load_h4(p, s0, s1, s2, s3);
    v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
}

RTC_INLINE void add_h4(const rtc_half* p, float& v0, float& v1, float& v2, float& v3)
{
    float s0, s1, s2, s3;
    load_h4(p, s0, s1, s2, s3);
    v0 += s0; v1 += s1; v2 += s2; v3 += s3;
}

struct SlotInfo
{
    int row;
    int local;
    float w;
    bool active;
};

RTC_INLINE SlotInfo slot_info(const MoeCoopParams& p, int s)
{
    SlotInfo si;
    si.row = s / p.topk;
    i64 e = p.sel[s];
    si.w = rtc_h_to_f(p.rw[s]);
    bool ok = si.w != 0.0f;
    if (p.min_expert >= 0)
    {
        ok = ok && e >= p.min_expert && e < p.max_expert;
        e -= p.min_expert;
    }
    si.local = ok ? (int) e : 0;
    si.active = ok;
    return si;
}

// ---------------------------------------------------------------------------------------------
// Slot grouping (bsz > 1)

RTC_INLINE void build_runs(
    const MoeCoopParams& p, i16* sh_order, i16* sh_local, int* sh_scan, int* sh_res)
{
    const int slots = p.bsz * p.topk;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    int* run_start = p.runs + 2;
    int* order = p.runs + 2 + p.slots_max + 1;

    if (t < slots)
    {
        const SlotInfo si = slot_info(p, t);
        sh_local[t] = si.active ? (i16) si.local : (i16) -1;
    }
    if (t == 0) sh_res[0] = 0;
    __syncthreads();

    const int my_e = t < slots ? sh_local[t] : -1;
    if (my_e >= 0)
    {
        const int key = (my_e << 8) | t;
        int rank = 0;
        for (int u = 0; u < slots; ++u)
        {
            const int eu = sh_local[u];
            rank += (eu >= 0 && ((eu << 8) | u) < key) ? 1 : 0;
        }
        sh_order[rank] = (i16) t;
        rtc_atomic_max_i32(sh_res, rank + 1);
    }
    __syncthreads();
    const int n_active = sh_res[0];

    int is_start = 0;
    if (t < n_active)
    {
        const int e_t = sh_local[sh_order[t]];
        int first = 0;
        for (int u = 0; u < slots; ++u)
        {
            const int eu = sh_local[u];
            first += (eu >= 0 && eu < e_t) ? 1 : 0;
        }
        is_start = (t == 0 || sh_local[sh_order[t - 1]] != e_t || (t - first) % ROWS == 0) ? 1 : 0;
        order[t] = sh_order[t];
    }
    int v = is_start;
    RTC_UNROLL
    for (int o = 1; o < 32; o <<= 1)
    {
        int n = rtc_shfl_up(v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) sh_scan[warp] = v;
    __syncthreads();
    int base = 0, total_runs = 0;
    for (int w = 0; w < WK; ++w)
    {
        if (w < warp) base += sh_scan[w];
        total_runs += sh_scan[w];
    }
    const int run_id = base + v - is_start;
    if (is_start) run_start[run_id] = t;
    if (t == 0)
    {
        run_start[total_runs] = n_active;
        p.runs[0] = total_runs;
    }
}

RTC_INLINE bool read_run(const MoeCoopParams& p, int run_idx, int* rows, int& nrows)
{
    if (!p.a_global)
    {
        if (run_idx >= p.bsz * p.topk) return false;
        const SlotInfo si = slot_info(p, run_idx);
        if (!si.active) return false;
        if (threadIdx.x == 0) rows[0] = run_idx;
        nrows = 1;
        __syncthreads();
        return true;
    }
    const int n_runs = p.runs[0];
    if (run_idx >= n_runs) return false;
    const int start = p.runs[2 + run_idx];
    const int end = p.runs[2 + run_idx + 1];
    nrows = end - start;
    if (threadIdx.x < nrows) rows[threadIdx.x] = p.runs[2 + p.slots_max + 1 + start + threadIdx.x];
    __syncthreads();
    return true;
}

RTC_INLINE bool arrive_last(int* counter, int expected, int* sh_flag)
{
    rtc_threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        *sh_flag = (rtc_atomic_add_i32(counter, 1) == expected - 1);
    __syncthreads();
    bool last = *sh_flag;
    if (last) rtc_threadfence();
    return last;
}

RTC_INLINE bool token_is_empty(const MoeCoopParams& p, int row)
{
    for (int k = 0; k < p.topk; ++k)
        if (slot_info(p, row * p.topk + k).active) return false;
    return true;
}

RTC_INLINE void write_empty_row_chunk(const MoeCoopParams& p, int row, int chunk, int lane)
{
    const int col = chunk * 128 + lane * 4;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (p.sh_out)
    {
        float gv = 1.0f;
        if (p.sh_gate_w)
        {
            const rtc_half* xr = p.x + (u64) row * p.x_stride;
            float dot = 0.0f;
            for (int i = lane * 2; i < p.H; i += 64)
            {
                rtc_half2 xv = *((const rtc_half2*) (xr + i));
                rtc_half2 wv = *((const rtc_half2*) (p.sh_gate_w + i));
                dot += rtc_h2_lo_f(xv) * rtc_h2_lo_f(wv) + rtc_h2_hi_f(xv) * rtc_h2_hi_f(wv);
            }
            RTC_UNROLL
            for (int o = 16; o > 0; o >>= 1)
                dot += rtc_shfl_xor(dot, o);
            gv = 1.0f / (1.0f + __expf(-dot));
        }
        const float* sh = p.sh_out + (u64) row * p.H + col;
        if (col + 0 < p.H) o0 = gv * sh[0];
        if (col + 1 < p.H) o1 = gv * sh[1];
        if (col + 2 < p.H) o2 = gv * sh[2];
        if (col + 3 < p.H) o3 = gv * sh[3];
    }
    float* dst = p.out + (u64) row * p.out_stride + col;
    if (col + 3 < p.H_out)
        *((float4*) dst) = make_float4(o0, o1, o2, o3);
    else
    {
        if (col + 0 < p.H_out) dst[0] = o0;
        if (col + 1 < p.H_out) dst[1] = o1;
        if (col + 2 < p.H_out) dst[2] = o2;
    }
}

RTC_INLINE void write_empty_rows_grid(const MoeCoopParams& p, int warps_per_block, int warp, int lane)
{
    if (p.dbg & 2) return;
    const int nchunks = p.Ho / 128;
    const int total_warps = gridDim.x * warps_per_block;
    const int wid = blockIdx.x * warps_per_block + warp;
    for (int idx = wid; idx < p.bsz * nchunks; idx += total_warps)
    {
        const int row = idx / nchunks;
        const int oc = idx % nchunks;
        if (token_is_empty(p, row))
            write_empty_row_chunk(p, row, oc, lane);
    }
}

RTC_INLINE void rotate_chunk(const MoeCoopParams& p, int row, const rtc_half* suh, int c, rtc_half* dst, int lane)
{
    const int col = c * 128 + lane * 4;
    const rtc_half* xr = p.x + (u64) row * p.x_stride;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (col + 3 < p.H)
        load_h4(xr + col, v0, v1, v2, v3);
    else
    {
        if (col + 0 < p.H) v0 = rtc_h_to_f(xr[col + 0]);
        if (col + 1 < p.H) v1 = rtc_h_to_f(xr[col + 1]);
        if (col + 2 < p.H) v2 = rtc_h_to_f(xr[col + 2]);
    }
    scale_h4(suh + col, v0, v1, v2, v3);
    had128(v0, v1, v2, v3, lane);
    store_h4(dst + col, v0, v1, v2, v3);
}

// ---------------------------------------------------------------------------------------------
// MMA GEMV tile (kinds 2 & 3)

#if (KERNEL_KIND == 2) || (KERNEL_KIND == 3)

template <int bits, int cb, bool WIDE, bool HALF = false>
RTC_INLINE void gemv_tile(
    const u32* __restrict__ B32,
    const rtc_half2* __restrict__ A2,
    u64 a_stride2,
    const int* __restrict__ rows,
    int nrows,
    void* __restrict__ C,
    u64 c_stride,
    bool c_f32,
    int k_begin,
    int k_end,
    int ntiles,
    int group,
    float* __restrict__ sh_red)
{
    constexpr bool REG = HALF ? false : tile_reg<bits, WIDE>();
    constexpr int TWORDS = HALF ? 4 * (2 * bits + 1) : 8 * bits;
    constexpr int WARPS = tile_warps<WIDE>();
    constexpr int NTHR = tile_threads<WIDE>();
    constexpr int WNT_ = tile_wnt<WIDE>();
    constexpr int WCOLS = tile_wcols<WIDE>();
    constexpr int WN = tile_wn<WIDE>();
    constexpr int WKK = tile_wk<WIDE>();
    constexpr int TCOLS = tile_cols<WIDE>();
    constexpr int PF_ = tile_pf<WIDE>();
    constexpr int FOLD_ = tile_fold<WIDE>();
    constexpr int GWORDS = WNT_ * TWORDS;
    constexpr int LOADS = REG ? (bits == 2 ? WNT_ / 2 : WNT_) : RTC_CEIL_DIV(GWORDS, 32);
    constexpr int LSTRIDE = (REG && bits == 3) ? 24 : 32;
    static_assert(WKK * ROWS * TCOLS * 4 == smem_red_bytes(), "sh_red size mismatch");
    static_assert(REG || 2 * WARPS * GWORDS * 4 <= smem_red_bytes(), "double-buffered sh_stage exceeds sh_red");

#if !RTC_ROCM && (RTC_SM >= 800)
    constexpr bool RAW_MUL1 = (cb == 2);
#else
    constexpr bool RAW_MUL1 = false;
#endif
    constexpr int DQ_CB = RAW_MUL1 ? 102 : cb;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = warp % WN;
    const int wk = warp / WN;

    const int kslices = k_end - k_begin;
    const int chunk = RTC_CEIL_DIV(kslices, WKK);
    const int ks0 = k_begin + wk * chunk;
    const int myn = RTC_MAX(0, RTC_MIN(chunk, k_end - ks0));
    const u64 slice_stride = (u64) ntiles * TWORDS;

    const int r0 = lane >> 2;
    const bool r0_ok = r0 < nrows;
    const u64 a_row0 = r0_ok ? (u64) rows[r0] * a_stride2 : 0;
    const rtc_half2 hzero = rtc_h2_from_u32(0u);

    const RtcDqLaneMeta<bits, HALF> dq_meta(lane);
    int x_src_a = 0, x_src_b = 0, x_s2 = 0;
    if constexpr (bits == 2)
    {
        int i1 = lane >> 1;
        x_src_b = i1;
        x_src_a = (i1 + 15) & 15;
    }
    if constexpr (bits == 3 && REG)
    {
        int t_offset = lane << 3;
        int b1 = (t_offset + 257) * 3;
        int b2 = b1 + 21;
        int i0 = (b1 - 16) / 32;
        int i2 = (b2 - 1) / 32;
        x_s2 = (i2 + 1) * 32 - b2;
        x_src_a = i0 % 24;
        x_src_b = i2 % 24;
    }

    const u32* bp = B32 + (u64) ks0 * slice_stride + (group * WN + wn) * GWORDS + lane;
    u32* stage0 = ((u32*) sh_red) + warp * (2 * GWORDS);

    auto ld_b = [&](int i, int l) -> u32
    {
        if constexpr (REG && bits == 3)
            return lane < 24 ? rtc_ldcs_u32(bp + (u64) i * slice_stride + l * LSTRIDE) : 0u;
        else if constexpr (!REG && (GWORDS % 32 != 0))
            return (l * 32 + lane < GWORDS) ? rtc_ldcs_u32(bp + (u64) i * slice_stride + l * LSTRIDE) : 0u;
        else
            return rtc_ldcs_u32(bp + (u64) i * slice_stride + l * LSTRIDE);
    };

    u32 pf[PF_][LOADS];
    RTC_UNROLL
    for (int d = 0; d < PF_; ++d)
        if (d < myn)
            RTC_UNROLL
            for (int l = 0; l < LOADS; ++l)
                pf[d][l] = ld_b(d, l);

    RtcFragC_h ch[RAW_MUL1 ? 1 : WNT_][2] = {};
    float2 acc0[WNT_][2] = {};
    float sa = 0.0f;

    for (int ib = 0; ib < myn; ib += PF_)
    {
        RTC_UNROLL
        for (int d = 0; d < PF_; ++d)
        {
            const int i = ib + d;
            if (i >= myn) break;

            u32 bw[LOADS];
            RTC_UNROLL
            for (int l = 0; l < LOADS; ++l)
                bw[l] = pf[d][l];

            if (i + PF_ < myn)
            {
                RTC_UNROLL
                for (int l = 0; l < LOADS; ++l)
                    pf[d][l] = ld_b(i + PF_, l);
            }

            u32* stage = stage0 + (d & 1) * GWORDS;
            if constexpr (!REG)
            {
                RTC_UNROLL
                for (int l = 0; l < LOADS; ++l)
                    if (GWORDS % 32 == 0 || l * 32 + lane < GWORDS)
                        stage[l * 32 + lane] = bw[l];
                rtc_syncwarp();
            }

            const u64 a_col = (u64) (ks0 + i) * 8 + (lane & 3);
            const rtc_half2 ah0 = r0_ok ? A2[a_row0 + a_col] : hzero;
            const rtc_half2 ah2 = r0_ok ? A2[a_row0 + a_col + 4] : hzero;
            RtcFragB a01, a23;
            if constexpr (!RAW_MUL1)
            {
                a01[0] = ah0; a01[1] = hzero;
                a23[0] = ah2; a23[1] = hzero;
            }
            else
            {
                float2 f01 = rtc_h2_to_f2(ah0);
                float2 f23 = rtc_h2_to_f2(ah2);
                sa += (f01.x + f01.y) + (f23.x + f23.y);
            }
            const u32 au0 = ah0.raw;
            const u32 au2 = ah2.raw;

            RTC_UNROLL
            for (int t = 0; t < WNT_; ++t)
            {
                RtcFragB f0, f1;
                if constexpr (!REG)
                {
                    rtc_dq_dispatch_pre<bits, DQ_CB, HALF>(stage + t * TWORDS, dq_meta, f0, f1);
                }
                else if constexpr (bits == 4)
                {
                    u32 aw = rtc_shfl(bw[t], (lane + 31) & 31);
                    rtc_dq8_regs_4bits<DQ_CB>(aw, bw[t], f0, f1);
                }
                else if constexpr (bits == 2)
                {
                    const u32 w = bw[t >> 1];
                    const int base = (t & 1) << 4;
                    u32 bwv = rtc_shfl(w, base + x_src_b);
                    u32 awv = rtc_shfl(w, base + x_src_a);
                    rtc_dq8_regs_2bits<DQ_CB>(awv, bwv, lane << 3, f0, f1);
                }
                else  // bits == 3
                {
                    u32 awv = rtc_shfl(bw[t], x_src_a);
                    u32 bwv = rtc_shfl(bw[t], x_src_b);
                    rtc_dq8_regs_3bits<DQ_CB>(awv, bwv, x_s2, f0, f1);
                }

                if constexpr (RAW_MUL1)
                {
#if !RTC_ROCM && (RTC_SM >= 800)
                    rtc_mma_ab_f32_r8(au0, au2, f0, acc0[t][0]);
                    rtc_mma_ab_f32_r8(au0, au2, f1, acc0[t][1]);
#endif
                }
                else
                {
                    rtc_mma_ab_h(a01, a23, f0, ch[t][0]);
                    rtc_mma_ab_h(a01, a23, f1, ch[t][1]);
                }
            }

            if constexpr (!RAW_MUL1)
            {
                if ((d + 1) % FOLD_ == 0 || i + 1 == myn)
                {
                    RTC_UNROLL
                    for (int t = 0; t < WNT_; ++t)
                        RTC_UNROLL
                        for (int f = 0; f < 2; ++f)
                        {
                            acc0[t][f].x += rtc_h2_lo_f(ch[t][f][0]);
                            acc0[t][f].y += rtc_h2_hi_f(ch[t][f][0]);
                            ch[t][f][0] = hzero;
                        }
                }
            }
        }
    }

    if constexpr (RAW_MUL1)
    {
        sa += rtc_shfl_xor(sa, 1);
        sa += rtc_shfl_xor(sa, 2);
        const float bias_term = -10.3828125f * sa;
        constexpr float k_inv = 0.00676727294921875f;
        RTC_UNROLL
        for (int t = 0; t < WNT_; ++t)
            RTC_UNROLL
            for (int f = 0; f < 2; ++f)
            {
                acc0[t][f].x = fmaf(k_inv, acc0[t][f].x, bias_term);
                acc0[t][f].y = fmaf(k_inv, acc0[t][f].y, bias_term);
            }
    }

    if constexpr (!REG) __syncthreads();

    if (r0_ok)
    {
        const int c0 = 2 * (lane & 3);
        float* red = sh_red + (wk * ROWS + r0) * TCOLS + wn * WCOLS;
        RTC_UNROLL
        for (int t = 0; t < WNT_; ++t)
            RTC_UNROLL
            for (int f = 0; f < 2; ++f)
            {
                const int col = t * 16 + f * 8 + c0;
                red[col + 0] = acc0[t][f].x;
                red[col + 1] = acc0[t][f].y;
            }
    }
    __syncthreads();

    for (int o = threadIdx.x; o < TCOLS * nrows; o += NTHR)
    {
        const int r = o / TCOLS;
        const int c = o % TCOLS;
        float sum = 0.0f;
        RTC_UNROLL
        for (int j = 0; j < WKK; ++j)
            sum += sh_red[(j * ROWS + r) * TCOLS + c];
        const u64 idx = (u64) rows[r] * c_stride + group * TCOLS + c;
        if (c_f32) ((float*) C)[idx] = sum;
        else       ((rtc_half*) C)[idx] = rtc_f_to_h(sum);
    }
    __syncthreads();
}

#endif  // KERNEL_KIND == 2 || KERNEL_KIND == 3

// ---------------------------------------------------------------------------------------------
// DP4A FP32-exact mul1 GEMV tile (kinds 4 & 5, CUDA only)

#if !RTC_ROCM && ((KERNEL_KIND == 4) || (KERNEL_KIND == 5))

constexpr int DP4A_WARPS = 8;
constexpr int DP4A_THREADS = DP4A_WARPS * 32;  // 256
constexpr int DP4A_MAX_STAGE_F32 = 8192;       // 32 KB

constexpr u32   MUL1_M  = 0x83DCD12Du;
constexpr u32   MAGIC_U = 0x4B000000u;
constexpr float MAGIC_F = 8389118.0f;
constexpr float K_INV   = 0.00676727294921875f;
constexpr float K_RESID = -0.0018157958984375f;

template <bool WIDE> __device__ constexpr int dp4a_wn()    { return WIDE ? 2 : 1; }
template <bool WIDE> __device__ constexpr int dp4a_wk()    { return DP4A_WARPS / dp4a_wn<WIDE>(); }
template <bool WIDE> __device__ constexpr int dp4a_tcols() { return dp4a_wn<WIDE>() * 64; }
template <bool WIDE> __device__ constexpr int dp4a_gpc()   { return 128 / dp4a_tcols<WIDE>(); }
template <int K, bool HALF> __device__ constexpr int dp4a_twords() { return HALF ? 4 * (2 * K + 1) : 8 * K; }
template <int K, bool HALF> __device__ constexpr int dp4a_smem_stage_bytes() { return HALF ? DP4A_WARPS * 4 * dp4a_twords<K, HALF>() * 4 : 0; }
template <bool BSZ1> __device__ constexpr int dp4a_smem_red_bytes() { return DP4A_WARPS * (BSZ1 ? 1 : ROWS) * 64 * 4; }

RTC_INLINE float mul1_w_fp32(u32 w)
{
    u32 fb = rtc_dp4a_uu(w * MUL1_M, 0x01010101u, MAGIC_U);
    return __uint_as_float(fb) - MAGIC_F;
}

RTC_INLINE void rotate_chunk_f32(const MoeCoopParams& p, int row, const rtc_half* suh, int c, float* dst, int lane)
{
    const int col = c * 128 + lane * 4;
    const rtc_half* xr = p.x + (u64) row * p.x_stride;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (col + 3 < p.H)
        load_h4(xr + col, v0, v1, v2, v3);
    else
    {
        if (col + 0 < p.H) v0 = rtc_h_to_f(xr[col + 0]);
        if (col + 1 < p.H) v1 = rtc_h_to_f(xr[col + 1]);
        if (col + 2 < p.H) v2 = rtc_h_to_f(xr[col + 2]);
    }
    scale_h4(suh + col, v0, v1, v2, v3);
    had128(v0, v1, v2, v3, lane);
    *((float4*) (dst + col)) = make_float4(v0, v1, v2, v3);
}

template <int SHIFT>
RTC_INLINE void ext8_k1_imm(
    u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7)
{
    u32 v;
    if constexpr (SHIFT == 0) v = b;
    else v = rtc_funnelshift_r(b, a, SHIFT);
    w7 = v & 0xffffu;
    RTC_BFE16_IMM(w6, v, 1);
    RTC_BFE16_IMM(w5, v, 2);
    RTC_BFE16_IMM(w4, v, 3);
    RTC_BFE16_IMM(w3, v, 4);
    RTC_BFE16_IMM(w2, v, 5);
    RTC_BFE16_IMM(w1, v, 6);
    RTC_BFE16_IMM(w0, v, 7);
}

template <int SHIFT16>
RTC_INLINE void ext8_k2_imm(
    u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7)
{
    u32 v;
    if constexpr (SHIFT16) RTC_FSHF_IMM(v, b, a, 16);
    else v = b;
    w7 = v & 0xffffu;
    RTC_BFE16_IMM(w6, v, 2);
    RTC_BFE16_IMM(w5, v, 4);
    RTC_BFE16_IMM(w4, v, 6);
    RTC_BFE16_IMM(w3, v, 8);
    RTC_BFE16_IMM(w2, v, 10);
    RTC_BFE16_IMM(w1, v, 12);
    RTC_BFE16_IMM(w0, v, 14);
}

template <int S2>
RTC_INLINE void ext8_k3_imm(
    u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7)
{
    u32 t_hi, t_lo;
    if constexpr (S2 == 0) t_hi = b;
    else t_hi = rtc_funnelshift_r(b, a, S2);
    if constexpr (S2 + 12 >= 32) t_lo = a >> (S2 + 12 - 32);
    else t_lo = rtc_funnelshift_r(b, a, S2 + 12);
    w7 = t_hi & 0xffffu;
    RTC_BFE16_IMM(w6, t_hi, 3);
    RTC_BFE16_IMM(w5, t_hi, 6);
    RTC_BFE16_IMM(w4, t_hi, 9);
    w3 = t_lo & 0xffffu;
    RTC_BFE16_IMM(w2, t_lo, 3);
    RTC_BFE16_IMM(w1, t_lo, 6);
    RTC_BFE16_IMM(w0, t_lo, 9);
}

RTC_INLINE void ext8_k4_imm(
    u32 a, u32 b,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7)
{
    u32 s;
    RTC_FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffffu;
    RTC_BFE16_IMM(w6, b, 4);
    RTC_BFE16_IMM(w5, b, 8);
    RTC_BFE16_IMM(w4, b, 12);
    RTC_BFE16_IMM(w3, b, 16);
    w2 = s & 0xffffu;
    RTC_BFE16_IMM(w1, s, 4);
    RTC_BFE16_IMM(w0, s, 8);
}

template <int KA>
RTC_INLINE void ext8_half_smem(
    const u32* ptr, int t0,
    u32& w0, u32& w1, u32& w2, u32& w3,
    u32& w4, u32& w5, u32& w6, u32& w7)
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
        u32 a = ptr[lo >= words ? lo - words : lo];
        u32 b = ptr[hi >= words ? hi - words : hi];
        w7 = rtc_fshift(b, a, s);
        w6 = w7 >> (KA + 1);
        w5 = w6 >> KA;
        w4 = w5 >> (KA + 1);
    }
    {
        int hi = (e3 - 1) >> 5;
        int lo = (e3 - gspan) >> 5;
        int s  = (hi + 1) * 32 - e3;
        u32 a = ptr[lo >= words ? lo - words : lo];
        u32 b = ptr[hi >= words ? hi - words : hi];
        w3 = rtc_fshift(b, a, s);
        w2 = w3 >> (KA + 1);
        w1 = w2 >> KA;
        w0 = w1 >> (KA + 1);
    }
    w7 &= 0xffffu; w6 &= 0xffffu; w5 &= 0xffffu; w4 &= 0xffffu;
    w3 &= 0xffffu; w2 &= 0xffffu; w1 &= 0xffffu; w0 &= 0xffffu;
}

RTC_INLINE float warp_sum_a_f32(const float* A, int ks0, int ks1, int lane)
{
    float s = 0.0f;
    for (int i = (ks0 << 4) + lane; i < (ks1 << 4); i += 32)
        s += A[i];
    RTC_UNROLL
    for (int o = 16; o > 0; o >>= 1)
        s += rtc_shfl_xor(s, o);
    return s;
}

RTC_INLINE float warp_sum_a_f16(const rtc_half* A, int ks0, int ks1, int lane)
{
    float s = 0.0f;
    for (int i = (ks0 << 4) + lane; i < (ks1 << 4); i += 32)
        s += rtc_h_to_f(A[i]);
    RTC_UNROLL
    for (int o = 16; o > 0; o >>= 1)
        s += rtc_shfl_xor(s, o);
    return s;
}

template <int K, bool HALF, typename Fn>
RTC_INLINE void stream_4tiles(
    const u32* __restrict__ bp,
    u64 slice_stride,
    int ks0, int ks1,
    int lane,
    u32* __restrict__ stage,
    Fn&& on_run)
{
    constexpr int TWORDS = dp4a_twords<K, HALF>();
    constexpr int GWORDS = 4 * TWORDS;
    const int prev_lane = (lane & 24) | ((lane + 7) & 7);

    auto emit = [&](u32 w0, u32 w1, u32 w2, u32 w3,
                    u32 w4, u32 w5, u32 w6, u32 w7,
                    int k_off, int r)
    {
        on_run(mul1_w_fp32(w0), mul1_w_fp32(w1), mul1_w_fp32(w2), mul1_w_fp32(w3),
               mul1_w_fp32(w4), mul1_w_fp32(w5), mul1_w_fp32(w6), mul1_w_fp32(w7),
               k_off, r);
    };

    if constexpr (HALF)
    {
        constexpr int LOADS = RTC_CEIL_DIV(GWORDS, 32);
        const u32* bpl = bp + lane;
        const int t_base = (lane & 7) << 5;
        const u32* tile_ptr = stage + (lane >> 3) * TWORDS;

        auto ld_half = [&](int i, u32 (&buf)[LOADS])
        {
            RTC_UNROLL
            for (int l = 0; l < LOADS; ++l)
                buf[l] = (l * 32 + lane < GWORDS) ? rtc_ldcs_u32(bpl + (u64) i * slice_stride + l * 32) : 0u;
        };

        u32 pf0[LOADS] = {}, pf1[LOADS] = {};
        if (ks0 < ks1) ld_half(0, pf0);
        if (ks0 + 1 < ks1) ld_half(1, pf1);

        for (int ks = ks0; ks < ks1; ++ks)
        {
            u32 pf2[LOADS] = {};
            if (ks + 2 < ks1) ld_half(ks - ks0 + 2, pf2);
            rtc_syncwarp();
            RTC_UNROLL
            for (int l = 0; l < LOADS; ++l)
                if (l * 32 + lane < GWORDS)
                    stage[l * 32 + lane] = pf0[l];
            rtc_syncwarp();

            const int k_off = ks << 4;
            u32 w0, w1, w2, w3, w4, w5, w6, w7;
            RTC_UNROLL
            for (int r = 0; r < 4; ++r)
            {
                ext8_half_smem<K>(tile_ptr, t_base + (r << 3), w0, w1, w2, w3, w4, w5, w6, w7);
                emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, r);
            }
            RTC_UNROLL
            for (int l = 0; l < LOADS; ++l) { pf0[l] = pf1[l]; pf1[l] = pf2[l]; }
        }
    }
    else if constexpr (K == 1)
    {
        const u32* bp1 = bp + lane;
        u32 r0 = ks0 < ks1 ? rtc_ldcs_u32(bp1) : 0u;
        u32 r1 = (ks0 + 1) < ks1 ? rtc_ldcs_u32(bp1 + slice_stride) : 0u;
        for (int ks = ks0; ks < ks1; ++ks)
        {
            u32 r2 = (ks + 2) < ks1 ? rtc_ldcs_u32(bp1 + (u64) (ks - ks0 + 2) * slice_stride) : 0u;
            u32 prev = rtc_shfl(r0, prev_lane);
            const int k_off = ks << 4;
            u32 w0, w1, w2, w3, w4, w5, w6, w7;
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
        const u64 stride2 = slice_stride >> 1;
        uint2 r0 = ks0 < ks1 ? rtc_ldcs_u2(bp2) : make_uint2(0u, 0u);
        uint2 r1 = (ks0 + 1) < ks1 ? rtc_ldcs_u2(bp2 + stride2) : make_uint2(0u, 0u);
        for (int ks = ks0; ks < ks1; ++ks)
        {
            uint2 r2 = (ks + 2) < ks1 ? rtc_ldcs_u2(bp2 + (u64) (ks - ks0 + 2) * stride2) : make_uint2(0u, 0u);
            u32 prev = rtc_shfl(r0.y, prev_lane);
            const int k_off = ks << 4;
            u32 w0, w1, w2, w3, w4, w5, w6, w7;
            ext8_k2_imm<1>(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 0);
            ext8_k2_imm<0>(r0.x, r0.x, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 1);
            ext8_k2_imm<1>(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 2);
            ext8_k2_imm<0>(r0.y, r0.y, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 3);
            r0 = r1; r1 = r2;
        }
    }
    else if constexpr (K == 3)
    {
        auto ld3 = [&](int i, u32& a, u32& b, u32& c)
        {
            const u32* p = bp + (u64) i * slice_stride + 3 * lane;
            a = rtc_ldcs_u32(p);
            b = rtc_ldcs_u32(p + 1);
            c = rtc_ldcs_u32(p + 2);
        };
        u32 a0 = 0, b0 = 0, c0 = 0, a1 = 0, b1 = 0, c1 = 0;
        if (ks0 < ks1) ld3(0, a0, b0, c0);
        if (ks0 + 1 < ks1) ld3(1, a1, b1, c1);
        for (int ks = ks0; ks < ks1; ++ks)
        {
            u32 a2 = 0, b2 = 0, c2_ = 0;
            if (ks + 2 < ks1) ld3(ks - ks0 + 2, a2, b2, c2_);
            u32 prev = rtc_shfl(c0, prev_lane);
            const int k_off = ks << 4;
            u32 w0, w1, w2, w3, w4, w5, w6, w7;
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
        const u64 stride4 = slice_stride >> 2;
        uint4 r0 = ks0 < ks1 ? rtc_ldcs_u4(bp4) : make_uint4(0u, 0u, 0u, 0u);
        uint4 r1 = (ks0 + 1) < ks1 ? rtc_ldcs_u4(bp4 + stride4) : make_uint4(0u, 0u, 0u, 0u);
        for (int ks = ks0; ks < ks1; ++ks)
        {
            uint4 r2 = (ks + 2) < ks1 ? rtc_ldcs_u4(bp4 + (u64) (ks - ks0 + 2) * stride4) : make_uint4(0u, 0u, 0u, 0u);
            u32 prev = rtc_shfl(r0.w, prev_lane);
            const int k_off = ks << 4;
            u32 w0, w1, w2, w3, w4, w5, w6, w7;
            ext8_k4_imm(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 0);
            ext8_k4_imm(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 1);
            ext8_k4_imm(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 2);
            ext8_k4_imm(r0.z, r0.w, w0, w1, w2, w3, w4, w5, w6, w7); emit(w0, w1, w2, w3, w4, w5, w6, w7, k_off, 3);
            r0 = r1; r1 = r2;
        }
    }
}

template <int K, bool HALF, bool WIDE, bool BSZ1>
RTC_INLINE void dp4a_gemv_tile(
    const u32* __restrict__ B32,
    const float* __restrict__ A_f32,
    const rtc_half* __restrict__ A_f16,
    u64 a_stride,
    const int* __restrict__ rows,
    int nrows,
    void* __restrict__ C,
    u64 c_stride,
    bool c_f32,
    int k_begin,
    int k_end,
    int ntiles,
    int group,
    float* __restrict__ sh_red,
    u32* __restrict__ sh_stage)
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
    const int chunk = RTC_CEIL_DIV(kslices, WKK);
    const int ks0 = k_begin + wk * chunk;
    const int ks1 = RTC_MIN(k_end, ks0 + chunk);
    const u64 slice_stride = (u64) ntiles * TWORDS;

    const int tile_base = (group * WN + wn) * 4;
    const u32* bp = B32 + (u64) ks0 * slice_stride + (u64) tile_base * TWORDS;
    u32* stage = HALF ? (sh_stage + warp * GWORDS) : nullptr;
    const int col0 = wn * 64 + (lane >> 3) * 16 + (lane & 7);

    if constexpr (BSZ1)
    {
        float fa0 = 0.0f, fa1 = 0.0f;
        float sa;
        if (A_f32)
        {
            sa = warp_sum_a_f32(A_f32, ks0, ks1, lane);
            stream_4tiles<K, HALF>(bp, slice_stride, ks0, ks1, lane, stage,
                [&](float f0, float f1, float f2, float f3,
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
                [&](float f0, float f1, float f2, float f3,
                    float f4, float f5, float f6, float f7, int k_off, int run_r)
                {
                    const rtc_half2* ah2 = (const rtc_half2*) (A_f16 + k_off);
                    rtc_half2 p01 = ah2[run_r];
                    rtc_half2 p89 = ah2[run_r + 4];
                    float a0 = rtc_h2_lo_f(p01), a1 = rtc_h2_hi_f(p01);
                    float a2 = rtc_h2_lo_f(p89), a3 = rtc_h2_hi_f(p89);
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
            const rtc_half* a0_ptr = A_f16 + (u64) rows[0] * a_stride;
            float sa = warp_sum_a_f16(a0_ptr, ks0, ks1, lane);
            float fa0 = 0.0f, fa1 = 0.0f;
            stream_4tiles<K, HALF>(bp, slice_stride, ks0, ks1, lane, stage,
                [&](float f0, float f1, float f2, float f3,
                    float f4, float f5, float f6, float f7, int k_off, int run_r)
                {
                    const rtc_half2* ah2 = (const rtc_half2*) (a0_ptr + k_off);
                    rtc_half2 p01 = ah2[run_r];
                    rtc_half2 p89 = ah2[run_r + 4];
                    float a0 = rtc_h2_lo_f(p01), a1 = rtc_h2_hi_f(p01);
                    float a2 = rtc_h2_lo_f(p89), a3 = rtc_h2_hi_f(p89);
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
            const rtc_half* a0_ptr = A_f16 + (u64) rows[0] * a_stride;
            const rtc_half* a1_ptr = A_f16 + (u64) rows[1] * a_stride;
            float fa0_0 = 0.0f, fa1_0 = 0.0f;
            float fa0_1 = 0.0f, fa1_1 = 0.0f;
            stream_4tiles<K, HALF>(bp, slice_stride, ks0, ks1, lane, stage,
                [&](float f0, float f1, float f2, float f3,
                    float f4, float f5, float f6, float f7, int k_off, int run_r)
                {
                    const rtc_half2* ah2_0 = (const rtc_half2*) (a0_ptr + k_off);
                    rtc_half2 p01 = ah2_0[run_r];
                    rtc_half2 p89 = ah2_0[run_r + 4];
                    float a0 = rtc_h2_lo_f(p01), a1 = rtc_h2_hi_f(p01);
                    float a2 = rtc_h2_lo_f(p89), a3 = rtc_h2_hi_f(p89);
                    fa0_0 = fmaf(a0, f0, fa0_0); fa0_0 = fmaf(a1, f1, fa0_0);
                    fa0_0 = fmaf(a2, f2, fa0_0); fa0_0 = fmaf(a3, f3, fa0_0);
                    fa1_0 = fmaf(a0, f4, fa1_0); fa1_0 = fmaf(a1, f5, fa1_0);
                    fa1_0 = fmaf(a2, f6, fa1_0); fa1_0 = fmaf(a3, f7, fa1_0);

                    const rtc_half2* ah2_1 = (const rtc_half2*) (a1_ptr + k_off);
                    rtc_half2 q01 = ah2_1[run_r];
                    rtc_half2 q89 = ah2_1[run_r + 4];
                    float b0 = rtc_h2_lo_f(q01), b1 = rtc_h2_hi_f(q01);
                    float b2 = rtc_h2_lo_f(q89), b3 = rtc_h2_hi_f(q89);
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
            const rtc_half* a0_ptr = A_f16 + (u64) rows[0] * a_stride;
            const rtc_half* a1_ptr = A_f16 + (u64) rows[1] * a_stride;
            const rtc_half* a2_ptr = A_f16 + (u64) rows[2] * a_stride;
            const rtc_half* a3_ptr = (nrows == 4) ? (A_f16 + (u64) rows[3] * a_stride) : a2_ptr;
            float fa0_0 = 0.0f, fa1_0 = 0.0f;
            float fa0_1 = 0.0f, fa1_1 = 0.0f;
            float fa0_2 = 0.0f, fa1_2 = 0.0f;
            float fa0_3 = 0.0f, fa1_3 = 0.0f;
            stream_4tiles<K, HALF>(bp, slice_stride, ks0, ks1, lane, stage,
                [&](float f0, float f1, float f2, float f3,
                    float f4, float f5, float f6, float f7, int k_off, int run_r)
                {
                    #define ACC_ROW(PTR_, F0_, F1_) \
                        do { \
                            const rtc_half2* ah2_ = (const rtc_half2*) ((PTR_) + k_off); \
                            rtc_half2 p01_ = ah2_[run_r]; \
                            rtc_half2 p89_ = ah2_[run_r + 4]; \
                            float a0_ = rtc_h2_lo_f(p01_), a1_ = rtc_h2_hi_f(p01_); \
                            float a2_ = rtc_h2_lo_f(p89_), a3_ = rtc_h2_hi_f(p89_); \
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
            for (int r = 0; r < nrows; ++r)
            {
                float* red = sh_red + (wk * RCAP + r) * TCOLS;
                red[col0 + 0] = 0.0f;
                red[col0 + 8] = 0.0f;
            }
            stream_4tiles<K, HALF>(bp, slice_stride, ks0, ks1, lane, stage,
                [&](float f0, float f1, float f2, float f3,
                    float f4, float f5, float f6, float f7, int k_off, int run_r)
                {
                    for (int r = 0; r < nrows; ++r)
                    {
                        const rtc_half2* ah2 = (const rtc_half2*) (A_f16 + (u64) rows[r] * a_stride + k_off);
                        rtc_half2 p01 = ah2[run_r];
                        rtc_half2 p89 = ah2[run_r + 4];
                        float a0 = rtc_h2_lo_f(p01), a1 = rtc_h2_hi_f(p01);
                        float a2 = rtc_h2_lo_f(p89), a3 = rtc_h2_hi_f(p89);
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
                const rtc_half* ar_ptr = A_f16 + (u64) rows[r] * a_stride;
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
        RTC_UNROLL
        for (int j = 0; j < WKK; ++j)
            sum += sh_red[(j * RCAP + r) * TCOLS + c];
        const u64 idx = (u64) rows[r] * c_stride + group * TCOLS + c;
        if (c_f32) ((float*) C)[idx] = sum;
        else       ((rtc_half*) C)[idx] = rtc_f_to_h(sum);
    }
    __syncthreads();
}

#endif  // !RTC_ROCM && (KERNEL_KIND == 4 || KERNEL_KIND == 5)

}  // namespace rtc_moe_coop_ns

// =============================================================================================
// Entry points
// =============================================================================================

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(32)
void exl3_moe_coop_empty_rtc(const MoeCoopParams p)
{
    rtc_moe_coop_ns::write_empty_row_chunk(p, blockIdx.x, blockIdx.y, threadIdx.x);
}

#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(MOE_COOP_THREADS)
void exl3_moe_coop_rot_rtc(const MoeCoopParams p)
{
    using namespace rtc_moe_coop_ns;
    __shared__ i16 sh_order[MAX_SLOTS];
    __shared__ i16 sh_local[MAX_SLOTS];
    __shared__ int sh_scan[WK];
    __shared__ int sh_res[4];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nproj = p.gated ? 2 : 1;
    const int chunks = p.Hi / 128;
    const int slots = p.bsz * p.topk;
    if (blockIdx.x == 0) build_runs(p, sh_order, sh_local, sh_scan, sh_res);
    const int item = blockIdx.x * (THREADS / 32) + warp;
    if (item >= slots * chunks * nproj) return;
    const int s = item / (chunks * nproj);
    const int rem = item % (chunks * nproj);
    const int c = rem / nproj;
    const bool is_gate = p.gated && (rem % nproj) == 0;
    const SlotInfo si = slot_info(p, s);
    if (!si.active) return;
    const rtc_half* suh = (const rtc_half*) (is_gate ? p.g_suh : p.u_suh)[si.local];
    rtc_half* dst = (is_gate ? p.had_g : p.had_u) + (u64) s * p.Hi;
    rotate_chunk(p, si.row, suh, c, dst, lane);
}

#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(
    rtc_moe_coop_ns::tile_threads<(K_WIDE != 0)>(),
    rtc_moe_coop_ns::tile_min_blocks<(K_WIDE != 0)>())
void exl3_moe_coop_a_rtc(const MoeCoopParams p)
{
    using namespace rtc_moe_coop_ns;
    constexpr int bits = K_BITS;
    constexpr int cb = K_CB;
    constexpr bool WIDE = (K_WIDE != 0);
    constexpr bool HALF = (K_HALF != 0);
    constexpr int WARPS = tile_warps<WIDE>();
    constexpr int NTHR = tile_threads<WIDE>();
    constexpr int TCOLS = tile_cols<WIDE>();
    constexpr int GPC = tile_gpc<WIDE>();
    static_assert(tile_cpb<WIDE>() == 1, "expected 1 chunk per block");

    extern __shared__ u32 smem_dyn[];
    rtc_half* sh_A = p.a_global ? nullptr : (rtc_half*) smem_dyn;
    float* sh_red = (float*) (smem_dyn + (p.a_global ? 0 : p.Hi / 2));
    __shared__ int sh_last[ROWS];
    __shared__ int sh_rows[ROWS];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nproj = p.gated ? 2 : 1;
    const int ng = p.I / TCOLS;

    for (int i = blockIdx.x * NTHR + threadIdx.x; i < p.ctr_b_len; i += gridDim.x * NTHR)
        p.ctr_b[i] = 0;

    const int item = blockIdx.x;
    const bool is_gate = p.gated && (item % nproj) == 0;
    const int rem = item / nproj;
    const int ks = rem % p.ksplit_a;
    const int rem2 = rem / p.ksplit_a;
    const int run_idx = rem2 / ng;
    const int group = rem2 % ng;
    int nrows = 0;
    if (!read_run(p, run_idx, sh_rows, nrows)) return;
    const int local = slot_info(p, sh_rows[0]).local;
    const int kslices_all = p.Hi / 16;
    const int k_begin = kslices_all * ks / p.ksplit_a;
    const int k_end = kslices_all * (ks + 1) / p.ksplit_a;

    const rtc_half* suh = (const rtc_half*) (is_gate ? p.g_suh : p.u_suh)[local];
    const rtc_half2* A2;
    u64 a_stride2;
    if (p.a_global)
    {
        A2 = (const rtc_half2*) (is_gate ? p.had_g : p.had_u);
        a_stride2 = (u64) p.Hi / 2;
    }
    else
    {
        const SlotInfo si = slot_info(p, sh_rows[0]);
        for (int c = warp; c < p.Hi / 128; c += WARPS)
            rotate_chunk(p, si.row, suh, c, sh_A, lane);
        __syncthreads();
        A2 = (const rtc_half2*) sh_A;
        a_stride2 = 0;
    }

    {
        const u32* B32 = (const u32*) (is_gate ? p.g_trellis : p.u_trellis)[local];
        const u64 part = (u64) ks * (p.bsz * p.topk) * p.I * (p.gu_f32 ? 4 : 2);
        void* C = (void*) (((char*) (is_gate ? p.gu_g : p.gu_u)) + part);
        gemv_tile<bits, cb, WIDE, HALF>(B32, A2, a_stride2, sh_rows, nrows, C, p.I, p.gu_f32, k_begin, k_end, p.I / 16, group, sh_red);
    }

    const int chunk = group / GPC;
    rtc_threadfence();
    __syncthreads();
    if (threadIdx.x < nrows)
    {
        const int s = sh_rows[threadIdx.x];
        const int expected = GPC * nproj * p.ksplit_a;
        sh_last[threadIdx.x] = (rtc_atomic_add_i32(p.ctr_a + (u64) s * (p.I / 128) + chunk, 1) == expected - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!(p.dbg & 1) && warp < nrows && sh_last[warp])
    {
        rtc_threadfence();
        const int s = sh_rows[warp];
        const int col = chunk * 128 + lane * 4;
        const u64 off = (u64) s * p.I + col;
        const u64 pstride = (u64) (p.bsz * p.topk) * p.I;

        auto load_sum = [&](const void* buf, float& v0, float& v1, float& v2, float& v3)
        {
            v0 = v1 = v2 = v3 = 0.0f;
            for (int q = 0; q < p.ksplit_a; ++q)
            {
                float t0, t1, t2, t3;
                if (p.gu_f32) load_f4_cg(((const float*) buf) + q * pstride + off, t0, t1, t2, t3);
                else          load_h4_cg(((const rtc_half*) buf) + q * pstride + off, t0, t1, t2, t3);
                v0 += t0; v1 += t1; v2 += t2; v3 += t3;
            }
        };
        float u0, u1, u2, u3;
        load_sum(p.gu_u, u0, u1, u2, u3);
        had128(u0, u1, u2, u3, lane);
        scale_h4(((const rtc_half*) p.u_svh[local]) + col, u0, u1, u2, u3);
        if (p.u_bias) add_h4(((const rtc_half*) p.u_bias[local]) + col, u0, u1, u2, u3);

        float g0 = u0, g1 = u1, g2 = u2, g3 = u3;
        if (p.gated)
        {
            load_sum(p.gu_g, g0, g1, g2, g3);
            had128(g0, g1, g2, g3, lane);
            scale_h4(((const rtc_half*) p.g_svh[local]) + col, g0, g1, g2, g3);
            if (p.g_bias) add_h4(((const rtc_half*) p.g_bias[local]) + col, g0, g1, g2, g3);
        }

        float a0 = act_gate(p.act, p.gated, g0, u0, p.act_limit, p.act_limit2);
        float a1 = act_gate(p.act, p.gated, g1, u1, p.act_limit, p.act_limit2);
        float a2 = act_gate(p.act, p.gated, g2, u2, p.act_limit, p.act_limit2);
        float a3 = act_gate(p.act, p.gated, g3, u3, p.act_limit, p.act_limit2);

        scale_h4(((const rtc_half*) p.d_suh[local]) + col, a0, a1, a2, a3);
        had128(a0, a1, a2, a3, lane);
        store_h4(p.act_out + off, a0, a1, a2, a3);
    }
}

#elif KERNEL_KIND == 3

extern "C" __global__ __launch_bounds__(
    rtc_moe_coop_ns::tile_threads<(K_WIDE != 0)>(),
    rtc_moe_coop_ns::tile_min_blocks<(K_WIDE != 0)>())
void exl3_moe_coop_b_rtc(const MoeCoopParams p)
{
    using namespace rtc_moe_coop_ns;
    constexpr int bits = K_BITS;
    constexpr int cb = K_CB;
    constexpr bool WIDE = (K_WIDE != 0);
    constexpr bool HALF = (K_HALF != 0);
    constexpr int WARPS = tile_warps<WIDE>();
    constexpr int NTHR = tile_threads<WIDE>();
    constexpr int TCOLS = tile_cols<WIDE>();
    constexpr int GPC = tile_gpc<WIDE>();
    static_assert(tile_cpb<WIDE>() == 1, "expected 1 chunk per block");
    static_assert(WARPS * 128 * 4 <= smem_red_bytes(), "sh_part exceeds sh_red");

    extern __shared__ u32 smem_dyn[];
    float* sh_red = (float*) smem_dyn;
    float* sh_part = (float*) smem_dyn;
    __shared__ int sh_last[ROWS];
    __shared__ float sh_gate;
    __shared__ int sh_rows[ROWS];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = p.Ho / TCOLS;

    for (int i = blockIdx.x * NTHR + threadIdx.x; i < p.ctr_a_len; i += gridDim.x * NTHR)
        p.ctr_a[i] = 0;

    write_empty_rows_grid(p, WARPS, warp, lane);

    const int item = blockIdx.x;
    const int ks = item % p.ksplit_b;
    const int rem = item / p.ksplit_b;
    const int run_idx = rem / ng;
    const int group = rem % ng;
    int nrows = 0;
    if (!read_run(p, run_idx, sh_rows, nrows)) return;
    const int local = slot_info(p, sh_rows[0]).local;
    const int kslices_all = p.I / 16;
    const int k_begin = kslices_all * ks / p.ksplit_b;
    const int k_end = kslices_all * (ks + 1) / p.ksplit_b;

    {
        const u32* B32 = (const u32*) p.d_trellis[local];
        float* C = p.d_out + (u64) ks * (p.bsz * p.topk) * p.Ho;
        gemv_tile<bits, cb, WIDE, HALF>(B32, (const rtc_half2*) p.act_out, (u64) p.I / 2, sh_rows, nrows, C, p.Ho, true,
                                        k_begin, k_end, p.Ho / 16, group, sh_red);
    }

    const int chunk = group / GPC;
    rtc_threadfence();
    __syncthreads();
    if (threadIdx.x < nrows)
    {
        const int s = sh_rows[threadIdx.x];
        const int row = s / p.topk;
        int n = 0;
        for (int k = 0; k < p.topk; ++k)
            n += slot_info(p, row * p.topk + k).active ? 1 : 0;
        sh_last[threadIdx.x] = (rtc_atomic_add_i32(p.ctr_b + (u64) row * (p.Ho / 128) + chunk, 1) == n * GPC * p.ksplit_b - 1) ? 1 : 0;
    }
    __syncthreads();
    int any_last = 0;
    for (int r = 0; r < nrows; ++r) any_last |= sh_last[r];
    if (!any_last || (p.dbg & 2)) return;
    rtc_threadfence();

    const int col = chunk * 128 + lane * 4;
    for (int r = 0; r < nrows; ++r)
    {
        if (!sh_last[r]) continue;
        const int row = sh_rows[r] / p.topk;

        if (p.sh_gate_w)
        {
            const rtc_half* xr = p.x + (u64) row * p.x_stride;
            float dot = 0.0f;
            for (int i = threadIdx.x * 2; i < p.H; i += NTHR * 2)
            {
                rtc_half2 xv = *((const rtc_half2*) (xr + i));
                rtc_half2 wv = *((const rtc_half2*) (p.sh_gate_w + i));
                dot += rtc_h2_lo_f(xv) * rtc_h2_lo_f(wv) + rtc_h2_hi_f(xv) * rtc_h2_hi_f(wv);
            }
            RTC_UNROLL
            for (int o = 16; o > 0; o >>= 1)
                dot += rtc_shfl_xor(dot, o);
            if (lane == 0) sh_part[warp] = dot;
            __syncthreads();
            if (threadIdx.x == 0)
            {
                float tt = 0.0f;
                for (int w = 0; w < WARPS; ++w) tt += sh_part[w];
                sh_gate = 1.0f / (1.0f + __expf(-tt));
            }
            __syncthreads();
        }

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int k = warp; k < p.topk; k += WARPS)
        {
            const int sk = row * p.topk + k;
            const SlotInfo sj = slot_info(p, sk);
            if (!sj.active) continue;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            for (int q = 0; q < p.ksplit_b; ++q)
            {
                float t0, t1, t2, t3;
                load_f4_cg(p.d_out + ((u64) q * (p.bsz * p.topk) + sk) * p.Ho + col, t0, t1, t2, t3);
                v0 += t0; v1 += t1; v2 += t2; v3 += t3;
            }
            had128(v0, v1, v2, v3, lane);
            scale_h4(((const rtc_half*) p.d_svh[sj.local]) + col, v0, v1, v2, v3);
            if (p.d_bias) add_h4(((const rtc_half*) p.d_bias[sj.local]) + col, v0, v1, v2, v3);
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
            RTC_UNROLL
            for (int w = 0; w < WARPS; ++w)
            {
                const float* q = sh_part + w * 128 + lane * 4;
                o0 += q[0]; o1 += q[1]; o2 += q[2]; o3 += q[3];
            }

            if (p.sh_out)
            {
                const float gv = p.sh_gate_w ? sh_gate : 1.0f;
                const float* sh = p.sh_out + (u64) row * p.H + col;
                if (col + 0 < p.H) o0 += gv * sh[0];
                if (col + 1 < p.H) o1 += gv * sh[1];
                if (col + 2 < p.H) o2 += gv * sh[2];
                if (col + 3 < p.H) o3 += gv * sh[3];
            }

            float* dst = p.out + (u64) row * p.out_stride + col;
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

#elif !RTC_ROCM && (KERNEL_KIND == 4)

extern "C" __global__ __launch_bounds__(rtc_moe_coop_ns::DP4A_THREADS)
void exl3_moe_coop_dp4a_a_rtc(const MoeCoopParams p)
{
    using namespace rtc_moe_coop_ns;
    constexpr int K = K_BITS;
    constexpr bool HALF = (K_HALF != 0);
    constexpr bool WIDE = (K_WIDE != 0);
    constexpr bool BSZ1 = (K_BSZ1 != 0);
    constexpr int TCOLS = dp4a_tcols<WIDE>();
    constexpr int GPC = dp4a_gpc<WIDE>();

    extern __shared__ u32 smem_dyn[];
    u32* sm = smem_dyn;
    const bool stage_f32 = BSZ1 && (p.Hi <= DP4A_MAX_STAGE_F32);
    float* sh_A_f32 = stage_f32 ? (float*) sm : nullptr;
    rtc_half* sh_A_f16 = (BSZ1 && !stage_f32) ? (rtc_half*) sm : nullptr;
    if constexpr (BSZ1) sm += stage_f32 ? p.Hi : (p.Hi / 2);
    float* sh_red = (float*) sm;
    sm += dp4a_smem_red_bytes<BSZ1>() / 4;
    u32* sh_stage = HALF ? sm : nullptr;

    __shared__ int sh_flag;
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
    if (!read_run(p, run_idx, sh_rows, nrows)) return;
    const int local = slot_info(p, sh_rows[0]).local;
    const int kslices_all = p.Hi / 16;
    const int k_begin = kslices_all * ks / p.ksplit_a;
    const int k_end = kslices_all * (ks + 1) / p.ksplit_a;

    const rtc_half* suh = (const rtc_half*) (is_gate ? p.g_suh : p.u_suh)[local];
    const float* A_f32 = nullptr;
    const rtc_half* A_f16 = nullptr;
    u64 a_stride = 0;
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
        a_stride = (u64) p.Hi;
    }

    {
        const u32* B32 = (const u32*) (is_gate ? p.g_trellis : p.u_trellis)[local];
        const u64 part = (u64) ks * (p.bsz * p.topk) * p.I * (p.gu_f32 ? 4 : 2);
        void* C = (void*) (((char*) (is_gate ? p.gu_g : p.gu_u)) + part);
        dp4a_gemv_tile<K, HALF, WIDE, BSZ1>(B32, A_f32, A_f16, a_stride, sh_rows, nrows, C, p.I, p.gu_f32,
                                            k_begin, k_end, p.I / 16, group, sh_red, sh_stage);
    }

    const int chunk = group / GPC;
    for (int r = 0; r < nrows; ++r)
    {
        const int s = sh_rows[r];
        if (!arrive_last(p.ctr_a + (u64) s * (p.I / 128) + chunk, GPC * nproj * p.ksplit_a, &sh_flag)) continue;
        if (p.dbg & 1) continue;
        if (warp == 0)
        {
            const int col = chunk * 128 + lane * 4;
            const u64 off = (u64) s * p.I + col;
            const u64 pstride = (u64) (p.bsz * p.topk) * p.I;

            auto load_sum = [&](const void* buf, float& v0, float& v1, float& v2, float& v3)
            {
                v0 = v1 = v2 = v3 = 0.0f;
                for (int q = 0; q < p.ksplit_a; ++q)
                {
                    float t0, t1, t2, t3;
                    if (p.gu_f32) load_f4_cg(((const float*) buf) + q * pstride + off, t0, t1, t2, t3);
                    else          load_h4_cg(((const rtc_half*) buf) + q * pstride + off, t0, t1, t2, t3);
                    v0 += t0; v1 += t1; v2 += t2; v3 += t3;
                }
            };
            float u0, u1, u2, u3;
            load_sum(p.gu_u, u0, u1, u2, u3);
            had128(u0, u1, u2, u3, lane);
            scale_h4(((const rtc_half*) p.u_svh[local]) + col, u0, u1, u2, u3);
            if (p.u_bias) add_h4(((const rtc_half*) p.u_bias[local]) + col, u0, u1, u2, u3);

            float g0 = u0, g1 = u1, g2 = u2, g3 = u3;
            if (p.gated)
            {
                load_sum(p.gu_g, g0, g1, g2, g3);
                had128(g0, g1, g2, g3, lane);
                scale_h4(((const rtc_half*) p.g_svh[local]) + col, g0, g1, g2, g3);
                if (p.g_bias) add_h4(((const rtc_half*) p.g_bias[local]) + col, g0, g1, g2, g3);
            }

            float a0 = act_gate(p.act, p.gated, g0, u0, p.act_limit, p.act_limit2);
            float a1 = act_gate(p.act, p.gated, g1, u1, p.act_limit, p.act_limit2);
            float a2 = act_gate(p.act, p.gated, g2, u2, p.act_limit, p.act_limit2);
            float a3 = act_gate(p.act, p.gated, g3, u3, p.act_limit, p.act_limit2);

            scale_h4(((const rtc_half*) p.d_suh[local]) + col, a0, a1, a2, a3);
            had128(a0, a1, a2, a3, lane);
            store_h4(p.act_out + off, a0, a1, a2, a3);
        }
        __syncthreads();
    }
}

#elif !RTC_ROCM && (KERNEL_KIND == 5)

extern "C" __global__ __launch_bounds__(rtc_moe_coop_ns::DP4A_THREADS)
void exl3_moe_coop_dp4a_b_rtc(const MoeCoopParams p)
{
    using namespace rtc_moe_coop_ns;
    constexpr int K = K_BITS;
    constexpr bool HALF = (K_HALF != 0);
    constexpr bool WIDE = (K_WIDE != 0);
    constexpr bool BSZ1 = (K_BSZ1 != 0);
    constexpr int TCOLS = dp4a_tcols<WIDE>();
    constexpr int GPC = dp4a_gpc<WIDE>();

    extern __shared__ u32 smem_dyn[];
    u32* sm = smem_dyn;
    const bool stage_f32 = BSZ1 && (p.I <= DP4A_MAX_STAGE_F32);
    float* sh_A_f32 = stage_f32 ? (float*) sm : nullptr;
    if (stage_f32) sm += p.I;
    float* sh_red = (float*) sm;
    sm += dp4a_smem_red_bytes<BSZ1>() / 4;
    u32* sh_stage = HALF ? sm : nullptr;
    if constexpr (HALF) sm += dp4a_smem_stage_bytes<K, HALF>() / 4;
    float* sh_part = (float*) sm;

    __shared__ int sh_flag;
    __shared__ int sh_n_active;
    __shared__ float sh_gate;
    __shared__ int sh_rows[ROWS];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = p.Ho / TCOLS;

    for (int i = blockIdx.x * DP4A_THREADS + threadIdx.x; i < p.ctr_a_len; i += gridDim.x * DP4A_THREADS)
        p.ctr_a[i] = 0;

    write_empty_rows_grid(p, DP4A_WARPS, warp, lane);

    const int item = blockIdx.x;
    const int ks = item % p.ksplit_b;
    const int rem = item / p.ksplit_b;
    const int run_idx = rem / ng;
    const int group = rem % ng;
    int nrows = 0;
    if (!read_run(p, run_idx, sh_rows, nrows)) return;
    const int local = slot_info(p, sh_rows[0]).local;
    const int kslices_all = p.I / 16;
    const int k_begin = kslices_all * ks / p.ksplit_b;
    const int k_end = kslices_all * (ks + 1) / p.ksplit_b;

    const float* A_f32 = nullptr;
    const rtc_half* A_f16 = nullptr;
    u64 a_stride = 0;
    if constexpr (BSZ1)
    {
        const rtc_half* src = p.act_out + (u64) sh_rows[0] * p.I;
        if (stage_f32)
        {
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
        a_stride = (u64) p.I;
    }

    {
        const u32* B32 = (const u32*) p.d_trellis[local];
        float* C = p.d_out + (u64) ks * (p.bsz * p.topk) * p.Ho;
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
        if (!arrive_last(p.ctr_b + (u64) row * (p.Ho / 128) + chunk, sh_n_active * GPC * p.ksplit_b, &sh_flag)) continue;
        if (p.dbg & 2) continue;

        const int col = chunk * 128 + lane * 4;

        if (p.sh_gate_w)
        {
            const rtc_half* xr = p.x + (u64) row * p.x_stride;
            float dot = 0.0f;
            for (int i = threadIdx.x * 2; i < p.H; i += DP4A_THREADS * 2)
            {
                rtc_half2 xv = *((const rtc_half2*) (xr + i));
                rtc_half2 wv = *((const rtc_half2*) (p.sh_gate_w + i));
                dot += rtc_h2_lo_f(xv) * rtc_h2_lo_f(wv) + rtc_h2_hi_f(xv) * rtc_h2_hi_f(wv);
            }
            RTC_UNROLL
            for (int o = 16; o > 0; o >>= 1)
                dot += rtc_shfl_xor(dot, o);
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
                load_f4_cg(p.d_out + ((u64) q * (p.bsz * p.topk) + sk) * p.Ho + col, t0, t1, t2, t3);
                v0 += t0; v1 += t1; v2 += t2; v3 += t3;
            }
            had128(v0, v1, v2, v3, lane);
            scale_h4(((const rtc_half*) p.d_svh[sj.local]) + col, v0, v1, v2, v3);
            if (p.d_bias) add_h4(((const rtc_half*) p.d_bias[sj.local]) + col, v0, v1, v2, v3);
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
            RTC_UNROLL
            for (int w = 0; w < DP4A_WARPS; ++w)
            {
                const float* q = sh_part + w * 128 + lane * 4;
                o0 += q[0]; o1 += q[1]; o2 += q[2]; o3 += q[3];
            }
            if (p.sh_out)
            {
                const float gv = p.sh_gate_w ? sh_gate : 1.0f;
                const float* sh = p.sh_out + (u64) row * p.H + col;
                if (col + 0 < p.H) o0 += gv * sh[0];
                if (col + 1 < p.H) o1 += gv * sh[1];
                if (col + 2 < p.H) o2 += gv * sh[2];
                if (col + 3 < p.H) o3 += gv * sh[3];
            }
            float* dst = p.out + (u64) row * p.out_stride + col;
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

#endif
