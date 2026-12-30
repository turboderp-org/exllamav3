// Self-contained NVRTC / hipRTC kernels for block attention residuals, message gates,
// head_clip, and row_proj (Inkling2 family):
//   KERNEL_KIND == 0: attn_res_mix_rtc         (K_NORM)
//   KERNEL_KIND == 1: attn_res_gate_down_rtc
//   KERNEL_KIND == 2: attn_res_gate_blend_rtc  (dynamic smem = rank * sizeof(float))
//   KERNEL_KIND == 3: attn_res_gate_norm_rtc
//   KERNEL_KIND == 4: attn_res_gate_finish_rtc (K_NORM)
//   KERNEL_KIND == 5: attn_res_apply_rtc
//   KERNEL_KIND == 6: head_clip_rtc            (K_FP16, K_BANK) [Graph slot: 2=positions]
//   KERNEL_KIND == 7: row_proj_rtc             (K_FP16)         [Graph slot: 0=x]

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#define AR_THREADS 1024
#define AR_MIX_THREADS 256
#define AR_MAX_SRC 8
#define AR_MIX_PER 16
#define ARG_THREADS 256
#define ARG_SPLIT 4
#define ARG_COLS (ARG_THREADS / ARG_SPLIT)
#define ARG_FIN_PER 4
#define HC_THREADS 128
#define HC_MAX_DIM 128
#define RP_THREADS 256
#define RP_PER 128
#define RP_N_PER_BLOCK (RP_THREADS / RP_PER)

RTC_INLINE float ar_block_sum(float v, float* sh)
{
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset /= 2)
        v += rtc_shfl_xor(v, offset);
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const int warps = (int) blockDim.x / 32;
    if (warps == 1) return v;
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    v = lane < warps ? sh[lane] : 0.0f;
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset /= 2)
        v += rtc_shfl_xor(v, offset);
    return v;
}

#define AR_WARP_PUT(v, sh)                                                                          \
{                                                                                                   \
    float a_ = (v);                                                                                 \
    RTC_UNROLL                                                                                      \
    for (int o_ = 16; o_ > 0; o_ /= 2) a_ += rtc_shfl_xor(a_, o_);                                  \
    if (lane == 0) (sh)[warp] = a_;                                                                 \
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: attn_res_mix_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

#ifndef K_NORM
#define K_NORM 0
#endif

struct AttnResMixSrc
{
    int n;
    int slot[AR_MAX_SRC];
};
static_assert(sizeof(AttnResMixSrc) == 36, "AttnResMixSrc layout");

extern "C" __global__ __launch_bounds__(AR_MIX_THREADS)
void attn_res_mix_rtc
(
    const float* __restrict__ x,            // (rows, slots, dim)
    const float* __restrict__ q0,           // (n_q0, dim)
    const float* __restrict__ q1,           // second set: (n_q1, dim)
    const float* __restrict__ nw,           // NORM: (n_w, dim)
    void* __restrict__ out0,                // (n_q0, rows, dim): half with NORM, else float
    void* __restrict__ out1,                // second set: (n_q1, rows, dim), float
    float* __restrict__ rms0,               // (n_q0, rows) or null
    float* __restrict__ rms1,               // second set: (n_q1, rows) or null
    const AttnResMixSrc src0,
    const AttnResMixSrc src1,
    const int rows,
    const int slots,
    const int dim,
    const int n_q0,
    const int n_w,
    const float mix_eps,
    const float norm_eps
)
{
    static_assert(AR_MIX_THREADS / 32 >= AR_MAX_SRC, "a warp per source finishes the block sums");
    __shared__ float sh[2 * AR_MAX_SRC][AR_MIX_THREADS / 32];
    __shared__ float cs[AR_MAX_SRC];
    const int t = (int) threadIdx.x;
    const int warp = t / 32, lane = t % 32, warps = AR_MIX_THREADS / 32;
    const int row = (int) blockIdx.x;
    const bool second = (int) blockIdx.y >= n_q0;
    const int r = second ? (int) blockIdx.y - n_q0 : (int) blockIdx.y;
    const int n = second ? src1.n : src0.n;
    const float* xr = x + (u64) row * (u64) slots * (u64) dim;
    const float* qr = (second ? q1 : q0) + (u64) r * (u64) dim;

    const float* xs[AR_MAX_SRC];
    RTC_UNROLL
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        const int jj = j < n ? j : 0;
        xs[j] = xr + (u64) (second ? src1.slot[jj] : src0.slot[jj]) * (u64) dim;
    }

    float ss[AR_MAX_SRC];
    float dq[AR_MAX_SRC];
    RTC_UNROLL
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        ss[j] = 0.0f;
        dq[j] = 0.0f;
    }
    for (int d = t; d < dim; d += AR_MIX_THREADS)
    {
        const float qv = qr[d];
        RTC_UNROLL
        for (int j = 0; j < AR_MAX_SRC; ++j)
        {
            if (j < n)
            {
                const float v = xs[j][d];
                ss[j] = fmaf(v, v, ss[j]);
                dq[j] = fmaf(v, qv, dq[j]);
            }
        }
    }
    RTC_UNROLL
    for (int j = 0; j < AR_MAX_SRC; ++j)
    {
        if (j < n)
        {
            AR_WARP_PUT(ss[j], sh[j])
            AR_WARP_PUT(dq[j], sh[AR_MAX_SRC + j])
        }
    }
    __syncthreads();

    if (warp < n)
    {
        float a = lane < warps ? sh[warp][lane] : 0.0f;
        float b = lane < warps ? sh[AR_MAX_SRC + warp][lane] : 0.0f;
        RTC_UNROLL
        for (int o = 16; o > 0; o /= 2)
        {
            a += rtc_shfl_xor(a, o);
            b += rtc_shfl_xor(b, o);
        }
        if (lane == 0)
        {
            sh[warp][0] = a;
            sh[AR_MAX_SRC + warp][0] = b;
        }
    }
    __syncthreads();

    if (warp == 0)
    {
        float c[AR_MAX_SRC];
        const float sm_scale = rsqrtf((float) dim);
        float top = -RTC_INF;
        RTC_UNROLL
        for (int j = 0; j < AR_MAX_SRC; ++j)
        {
            ss[j] = j < n ? rsqrtf(sh[j][0] / (float) dim + mix_eps) : 0.0f;
            c[j] = j < n ? sh[AR_MAX_SRC + j][0] * ss[j] * sm_scale : -RTC_INF;
            top = rtc_fmaxf(top, c[j]);
        }
        float sum = 0.0f;
        RTC_UNROLL
        for (int j = 0; j < AR_MAX_SRC; ++j)
        {
            c[j] = j < n ? __expf(c[j] - top) : 0.0f;
            sum += c[j];
        }
        if (lane == 0)
        {
            RTC_UNROLL
            for (int j = 0; j < AR_MAX_SRC; ++j)
                cs[j] = j < n ? c[j] / sum * ss[j] : 0.0f;
        }
    }
    __syncthreads();
    float c[AR_MAX_SRC];
    RTC_UNROLL
    for (int j = 0; j < AR_MAX_SRC; ++j) c[j] = cs[j];

    #define AR_MIXED(mv, d)                                                                         \
    {                                                                                               \
        mv = 0.0f;                                                                                  \
        RTC_UNROLL                                                                                  \
        for (int j = 0; j < AR_MAX_SRC; ++j)                                                        \
            if (j < n) mv = fmaf(c[j], xs[j][d], mv);                                               \
    }

    const u64 o_base = ((u64) r * (u64) rows + (u64) row) * (u64) dim;
#if K_NORM
    rtc_half* o = (rtc_half*) out0 + o_base;
    const float* w = nw + (u64) (r < n_w ? r : n_w - 1) * (u64) dim;
    if (dim <= AR_MIX_PER * AR_MIX_THREADS)
    {
        float mvs[AR_MIX_PER];
        float f = 0.0f;
        RTC_UNROLL
        for (int i = 0; i < AR_MIX_PER; ++i)
        {
            const int d = t + i * AR_MIX_THREADS;
            mvs[i] = 0.0f;
            if (d < dim)
            {
                AR_MIXED(mvs[i], d)
                f = fmaf(mvs[i], mvs[i], f);
            }
        }
        f = rsqrtf(ar_block_sum(f, sh[0]) / (float) dim + norm_eps);
        RTC_UNROLL
        for (int i = 0; i < AR_MIX_PER; ++i)
        {
            const int d = t + i * AR_MIX_THREADS;
            if (d < dim) o[d] = rtc_f_to_h(mvs[i] * f * w[d]);
        }
    }
    else
    {
        float f = 0.0f;
        for (int d = t; d < dim; d += AR_MIX_THREADS)
        {
            float mv;
            AR_MIXED(mv, d)
            f = fmaf(mv, mv, f);
        }
        f = rsqrtf(ar_block_sum(f, sh[0]) / (float) dim + norm_eps);
        for (int d = t; d < dim; d += AR_MIX_THREADS)
        {
            float mv;
            AR_MIXED(mv, d)
            o[d] = rtc_f_to_h(mv * f * w[d]);
        }
    }
#else
    float* o = (float*) (second ? out1 : out0) + o_base;
    float* rms = second ? rms1 : rms0;
    float f = 0.0f;
    for (int d = t; d < dim; d += AR_MIX_THREADS)
    {
        float mv;
        AR_MIXED(mv, d)
        o[d] = mv;
        f = fmaf(mv, mv, f);
    }
    if (rms)
    {
        f = ar_block_sum(f, sh[0]);
        if (t == 0) rms[(u64) r * (u64) rows + (u64) row] = rsqrtf(f / (float) dim + norm_eps);
    }
#endif
    #undef AR_MIXED
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: attn_res_gate_down_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(ARG_THREADS)
void attn_res_gate_down_rtc
(
    const float* __restrict__ a,            // (n_a, rows, dim)
    const float* __restrict__ m,            // (gates, rows, dim)
    const float* __restrict__ down,         // (gates, rank, 2 * dim)
    const float* __restrict__ rms_a,        // (n_a, rows) or null
    const float* __restrict__ rms_m,        // (gates, rows) or null
    float* __restrict__ dvec,               // (gates, rows, rank)
    const int rows,
    const int dim,
    const int rank,
    const int n_a,
    const float gate_eps
)
{
    __shared__ float sh[4][ARG_THREADS / 32];
    const int t = (int) threadIdx.x;
    const int warp = t / 32, lane = t % 32, warps = ARG_THREADS / 32;
    const int row = (int) blockIdx.x;
    const int g = (int) blockIdx.y;
    const int k = (int) blockIdx.z;
    const int ga = g < n_a ? g : n_a - 1;
    const float* ar = a + ((u64) ga * (u64) rows + (u64) row) * (u64) dim;
    const float* mr = m + ((u64) g * (u64) rows + (u64) row) * (u64) dim;
    const float* dk = down + ((u64) g * (u64) rank + (u64) k) * 2ull * (u64) dim;
    const bool own_rms = rms_a == nullptr;

    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int d = t; d < dim; d += ARG_THREADS)
    {
        const float av = ar[d], mv = mr[d];
        v[0] = fmaf(dk[d], av, v[0]);
        v[1] = fmaf(dk[dim + d], mv, v[1]);
        if (own_rms)
        {
            v[2] = fmaf(av, av, v[2]);
            v[3] = fmaf(mv, mv, v[3]);
        }
    }
    const int nv = own_rms ? 4 : 2;
    RTC_UNROLL
    for (int i = 0; i < 4; ++i)
        if (i < nv) AR_WARP_PUT(v[i], sh[i])
    __syncthreads();
    if (warp != 0) return;
    RTC_UNROLL
    for (int i = 0; i < 4; ++i)
    {
        if (i < nv)
        {
            v[i] = lane < warps ? sh[i][lane] : 0.0f;
            RTC_UNROLL
            for (int o = 16; o > 0; o /= 2) v[i] += rtc_shfl_xor(v[i], o);
        }
    }
    if (lane != 0) return;
    const float ra = own_rms ? rsqrtf(v[2] / (float) dim + gate_eps) : rms_a[(u64) ga * (u64) rows + (u64) row];
    const float rm = own_rms ? rsqrtf(v[3] / (float) dim + gate_eps) : rms_m[(u64) g * (u64) rows + (u64) row];
    dvec[((u64) g * (u64) rows + (u64) row) * (u64) rank + (u64) k] = v[0] * ra + v[1] * rm;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 2: attn_res_gate_blend_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(ARG_THREADS)
void attn_res_gate_blend_rtc
(
    const float* __restrict__ a,            // (n_a, rows, dim)
    const float* __restrict__ m,            // (gates, rows, dim)
    const float* __restrict__ dvec,         // (gates, rows, rank)
    const float* __restrict__ forget,       // (gates, rank, dim)
    const float* __restrict__ gain,         // (gates, rank, dim)
    float* __restrict__ out,                // (gates, rows, dim)
    const int rows,
    const int dim,
    const int rank,
    const int n_a
)
{
    __shared__ float part[2][ARG_SPLIT][ARG_COLS];
    extern __shared__ float dv[];           // [rank]
    const int t = (int) threadIdx.x;
    const int col = t % ARG_COLS, range = t / ARG_COLS;
    const int row = (int) blockIdx.x;
    const int g = (int) blockIdx.y;
    const int d = (int) blockIdx.z * ARG_COLS + col;

    const float* dr = dvec + ((u64) g * (u64) rows + (u64) row) * (u64) rank;
    for (int j = t; j < rank; j += ARG_THREADS) dv[j] = dr[j];
    __syncthreads();

    const int per = RTC_CEIL_DIV(rank, ARG_SPLIT);
    const int j0 = range * per;
    const int j1 = j0 + per < rank ? j0 + per : rank;
    float f = 0.0f, gn = 0.0f;
    if (d < dim)
    {
        const float* fg = forget + (u64) g * (u64) rank * (u64) dim + (u64) d;
        const float* gg = gain + (u64) g * (u64) rank * (u64) dim + (u64) d;
        #pragma unroll 4
        for (int j = j0; j < j1; ++j)
        {
            f = fmaf(fg[(u64) j * (u64) dim], dv[j], f);
            gn = fmaf(gg[(u64) j * (u64) dim], dv[j], gn);
        }
    }
    part[0][range][col] = f;
    part[1][range][col] = gn;
    __syncthreads();
    if (range != 0 || d >= dim) return;
    RTC_UNROLL
    for (int i = 1; i < ARG_SPLIT; ++i)
    {
        f += part[0][i][col];
        gn += part[1][i][col];
    }
    const u64 ia = ((u64) (g < n_a ? g : n_a - 1) * (u64) rows + (u64) row) * (u64) dim + (u64) d;
    const u64 im = ((u64) g * (u64) rows + (u64) row) * (u64) dim + (u64) d;
    out[im] = (1.0f - tanhf(f)) * a[ia] + tanhf(gn) * m[im];
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 3: attn_res_gate_norm_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 3

extern "C" __global__ __launch_bounds__(AR_THREADS)
void attn_res_gate_norm_rtc
(
    const float* __restrict__ x,            // (gates, rows, dim)
    const float* __restrict__ nw,           // (n_w, dim)
    rtc_half* __restrict__ out,             // (gates, rows, dim)
    const int rows,
    const int dim,
    const int n_w,
    const float norm_eps
)
{
    __shared__ float sh[AR_THREADS / 32];
    const int t = (int) threadIdx.x;
    const int row = (int) blockIdx.x;
    const int g = (int) blockIdx.y;
    const float* xr = x + ((u64) g * (u64) rows + (u64) row) * (u64) dim;
    float ssn = 0.0f;
    for (int d = t; d < dim; d += AR_THREADS)
        ssn = fmaf(xr[d], xr[d], ssn);
    const float fn = rsqrtf(ar_block_sum(ssn, sh) / (float) dim + norm_eps);
    const float* w = nw + (u64) (g < n_w ? g : n_w - 1) * (u64) dim;
    rtc_half* o = out + ((u64) g * (u64) rows + (u64) row) * (u64) dim;
    for (int d = t; d < dim; d += AR_THREADS)
        o[d] = rtc_f_to_h(xr[d] * fn * w[d]);
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 4: attn_res_gate_finish_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 4

#ifndef K_NORM
#define K_NORM 0
#endif

extern "C" __global__ __launch_bounds__(AR_THREADS)
void attn_res_gate_finish_rtc
(
    const float* __restrict__ a,            // (rows, dim)
    const float* __restrict__ m,            // (rows, dim)
    const float* __restrict__ f,            // (rows, dim)
    const float* __restrict__ g,            // (rows, dim)
    const float* __restrict__ nw,           // (dim), NORM
    void* __restrict__ out,                 // (rows, dim) fp16 with NORM, else fp32
    const int dim,
    const float norm_eps
)
{
    __shared__ float sh[AR_THREADS / 32];
    const int t = (int) threadIdx.x;
    const u64 base = (u64) blockIdx.x * (u64) dim;
    float v[ARG_FIN_PER];
    float ssn = 0.0f;
    RTC_UNROLL
    for (int i = 0; i < ARG_FIN_PER; ++i)
    {
        const int d = t + i * AR_THREADS;
        v[i] = 0.0f;
        if (d < dim)
        {
            v[i] = (1.0f - tanhf(f[base + (u64) d])) * a[base + (u64) d] + tanhf(g[base + (u64) d]) * m[base + (u64) d];
            ssn = fmaf(v[i], v[i], ssn);
        }
    }
#if K_NORM
    const float fn = rsqrtf(ar_block_sum(ssn, sh) / (float) dim + norm_eps);
    rtc_half* o = (rtc_half*) out + base;
    RTC_UNROLL
    for (int i = 0; i < ARG_FIN_PER; ++i)
    {
        const int d = t + i * AR_THREADS;
        if (d < dim) o[d] = rtc_f_to_h(v[i] * fn * nw[d]);
    }
#else
    float* o = (float*) out + base;
    RTC_UNROLL
    for (int i = 0; i < ARG_FIN_PER; ++i)
    {
        const int d = t + i * AR_THREADS;
        if (d < dim) o[d] = v[i];
    }
#endif
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 5: attn_res_apply_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 5

extern "C" __global__ __launch_bounds__(ARG_THREADS)
void attn_res_apply_rtc
(
    const float* __restrict__ y,            // (rows, dim)
    float* __restrict__ stack,              // (rows, slots, dim)
    const int slots,
    const int dim,
    const int push_slot
)
{
    const int d = (int) blockIdx.x * ARG_THREADS + (int) threadIdx.x;
    if (d >= dim) return;
    const int row = (int) blockIdx.y;
    float* sr = stack + (u64) row * (u64) slots * (u64) dim;
    const float v = y[(u64) row * (u64) dim + (u64) d];
    if (push_slot >= 0)
    {
        sr[(u64) push_slot * (u64) dim + (u64) d] = sr[d];
        sr[d] = v;
    }
    else
        sr[d] += v;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 6: head_clip_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 6

#ifndef K_FP16
#define K_FP16 1
#endif
#ifndef K_BANK
#define K_BANK 0
#endif

RTC_INLINE float hc_load(const void* x, u64 idx)
{
#if K_FP16
    return rtc_h_to_f(((const rtc_half*) x)[idx]);
#else
    return ((const float*) x)[idx];
#endif
}

extern "C" __global__ __launch_bounds__(HC_THREADS)
void head_clip_rtc
(
    const void* __restrict__ x,             // (rows, heads, dim)
    const float* __restrict__ scale,        // (heads, dim) or null
    const i64* __restrict__ positions,      // slot 2: GP_head_clip_positions
    const float* __restrict__ bank,         // BANK: (dim, extent)
    rtc_half* __restrict__ out,             // (rows, heads, dim) or (rows, heads, extent)
    const int heads,
    const int dim,
    const int extent,
    const float threshold,
    const float log_alpha,
    const float log_floor
)
{
    __shared__ float sh[HC_THREADS / 32];
#if K_BANK
    __shared__ float st[HC_MAX_DIM];
#endif
    const int t = (int) threadIdx.x;
    const int vec = (int) blockIdx.x;
    const int row = vec / heads, head = vec % heads;
    const u64 x_base = (u64) vec * (u64) dim;
    const float* sv = scale ? scale + (u64) head * (u64) dim : nullptr;

    float ss = 0.0f;
    for (int d = t; d < dim; d += HC_THREADS)
    {
        float v = hc_load(x, x_base + (u64) d) * (sv ? sv[d] : 1.0f);
        ss = fmaf(v, v, ss);
    }
    const float norm = rtc_sqrtf(ar_block_sum(ss, sh));
    float f = rtc_fminf(threshold / (norm + 1e-6f), 1.0f);
    if (positions)
        f *= 1.0f + log_alpha * logf(rtc_fmaxf((float) (positions[row] + 1) / log_floor, 1.0f));

#if K_BANK
    for (int d = t; d < dim; d += HC_THREADS)
        st[d] = hc_load(x, x_base + (u64) d) * (sv ? sv[d] : 1.0f) * f;
    __syncthreads();
    rtc_half* o = out + (u64) vec * (u64) extent;
    for (int e = t; e < extent; e += HC_THREADS)
    {
        float acc = 0.0f;
        for (int d = 0; d < dim; ++d) acc = fmaf(st[d], bank[(u64) d * (u64) extent + (u64) e], acc);
        o[e] = rtc_f_to_h(acc);
    }
#else
    rtc_half* o = out + (u64) vec * (u64) dim;
    for (int d = t; d < dim; d += HC_THREADS)
        o[d] = rtc_f_to_h(hc_load(x, x_base + (u64) d) * (sv ? sv[d] : 1.0f) * f);
#endif
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 7: row_proj_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 7

#ifndef K_FP16
#define K_FP16 1
#endif

RTC_INLINE float rp_load(const void* x, u64 idx)
{
#if K_FP16
    return rtc_h_to_f(((const rtc_half*) x)[idx]);
#else
    return ((const float*) x)[idx];
#endif
}

extern "C" __global__ __launch_bounds__(RP_THREADS)
void row_proj_rtc
(
    const void* __restrict__ x,             // slot 0: GP_row_proj_x
    const float* __restrict__ w,            // (n, dim)
    const float* __restrict__ bias,         // (n) or null
    float* __restrict__ out,                // (rows, n)
    const int dim,
    const int n
)
{
    __shared__ float sh[RP_N_PER_BLOCK][RP_PER / 32];
    const int f = (int) threadIdx.x / RP_PER, tf = (int) threadIdx.x % RP_PER;
    const int warp = tf / 32, lane = tf % 32, warps = RP_PER / 32;
    const int row = (int) blockIdx.x;
    const int j = (int) blockIdx.y * RP_N_PER_BLOCK + f;
    float acc = 0.0f;
    if (j < n)
    {
        const u64 x_base = (u64) row * (u64) dim;
        const float* wj = w + (u64) j * (u64) dim;
        #pragma unroll 4
        for (int i = tf; i < dim; i += RP_PER)
            acc = fmaf(wj[i], rp_load(x, x_base + (u64) i), acc);
    }
    AR_WARP_PUT(acc, sh[f])
    __syncthreads();
    if (warp != 0 || j >= n) return;
    acc = lane < warps ? sh[f][lane] : 0.0f;
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset /= 2) acc += rtc_shfl_xor(acc, offset);
    if (lane == 0) out[(u64) row * (u64) n + (u64) j] = acc + (bias ? bias[j] : 0.0f);
}

#endif
