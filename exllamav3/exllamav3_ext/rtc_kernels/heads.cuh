// Runtime-compiled (NVRTC / hipRTC) draft-head and embedding-dequant kernels.
// Replaces markov_head.cu, sparse_head.cu, and ngram.cu device kernels.
//
// Selected via -DKERNEL_KIND=<0..7>:
//   0: markov_head_z_rtc
//   1: markov_head_y_rtc
//   2: sparse_head_partial_fp16_rtc  (K_M in {1..4}, K_KS1 in {0,1})
//   3: sparse_head_partial_i8_rtc    (K_M in {1..4}, K_KS1 in {0,1})
//   4: sparse_head_reduce_rtc
//   5: sparse_head_select_rtc
//   6: sparse_head_final_rtc
//   7: ngram_dequant_rtc

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
    #error "KERNEL_KIND must be defined"
#endif

// ============================================================================================
// KERNEL_KIND 0 & 1: Markov head (Inkling2 recurrent correction head)
// ============================================================================================

#if KERNEL_KIND == 0

static constexpr int MH_THREADS = 256;
static constexpr int MH_Z_PER   = 64;
static constexpr int MH_Z_N     = MH_THREADS / MH_Z_PER;

extern "C" __global__ __launch_bounds__(256)
void markov_head_z_rtc
(
    const float* __restrict__ state,        // (rows, rank)
    const i64* __restrict__ prev_ids,       // (rows)
    const float* __restrict__ terms,        // (rows, 3 * rank)
    const rtc_half* __restrict__ w1,        // (vocab, rank)
    const float* __restrict__ w_step,       // (3 * rank, 2 * rank)
    float* __restrict__ z,                  // (rows, 3 * rank)
    const int rank
)
{
    __shared__ float sh[MH_Z_N][MH_Z_PER / 32];
    const int f = threadIdx.x / MH_Z_PER;
    const int tf = threadIdx.x % MH_Z_PER;
    const int warp = tf / 32;
    const int lane = tf % 32;
    const int warps = MH_Z_PER / 32;
    const int row = blockIdx.x;
    const int j = blockIdx.y * MH_Z_N + f;
    const int n = 3 * rank;
    float acc = 0.0f;
    if (j < n)
    {
        const float* sr = state + (u64) row * rank;
        const rtc_half* er = w1 + (u64) prev_ids[row] * rank;
        const float* wj = w_step + (u64) j * 2 * rank;
        #pragma unroll 4
        for (int i = tf; i < rank; i += MH_Z_PER)
        {
            acc = fmaf(wj[i], sr[i], acc);
            acc = fmaf(wj[rank + i], rtc_h_to_f(er[i]), acc);
        }
    }
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += rtc_shfl_xor(acc, offset);
    if (lane == 0) sh[f][warp] = acc;
    __syncthreads();
    if (warp != 0 || j >= n) return;
    acc = lane < warps ? sh[f][lane] : 0.0f;
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += rtc_shfl_xor(acc, offset);
    if (lane == 0) z[(u64) row * n + j] = acc + terms[(u64) row * n + j];
}

#elif KERNEL_KIND == 1

static constexpr int MH_THREADS = 256;
static constexpr int MH_Y_N     = MH_THREADS / 32;

extern "C" __global__ __launch_bounds__(256)
void markov_head_y_rtc
(
    float* __restrict__ state,              // (rows, rank)
    const float* __restrict__ z,            // (rows, 3 * rank): gate, cand, out
    const float* __restrict__ hidden,       // (rows, dim)
    const float* __restrict__ w_out,        // (dim, rank)
    const float* __restrict__ b_out,        // (dim)
    rtc_half* __restrict__ y,               // (rows, y_stride), y_stride >= dim
    const int rank,
    const int dim,
    const int y_stride
)
{
    extern __shared__ float th[];           // [rank]: tanh(out)
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = blockIdx.x;
    const float* zr = z + (u64) row * 3 * rank;

    for (int i = t; i < rank; i += MH_THREADS) th[i] = tanhf(zr[2 * rank + i]);
    if (blockIdx.y == 0)
    {
        float* sr = state + (u64) row * rank;
        for (int i = t; i < rank; i += MH_THREADS)
        {
            const float g = 1.0f / (1.0f + __expf(-zr[i]));
            sr[i] = g * sr[i] + (1.0f - g) * tanhf(zr[rank + i]);
        }
    }
    __syncthreads();

    const int j = blockIdx.y * MH_Y_N + warp;
    if (j >= dim) return;
    const float* wj = w_out + (u64) j * rank;
    float acc = 0.0f;
    #pragma unroll 4
    for (int i = lane; i < rank; i += 32)
        acc = fmaf(wj[i], th[i], acc);
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += rtc_shfl_xor(acc, offset);
    if (lane == 0)
        y[(u64) row * y_stride + j] = rtc_f_to_h(hidden[(u64) row * dim + j] + acc + b_out[j]);
}

// ============================================================================================
// KERNEL_KIND 2..6: Sparse draft head (partial fp16/i8, reduce, select, final)
// ============================================================================================

#elif KERNEL_KIND >= 2 && KERNEL_KIND <= 6

static constexpr int SH_THREADS = 256;
static constexpr int SH_WARPS   = 8;
static constexpr int SH_COLS    = 128;

#if KERNEL_KIND == 2 || KERNEL_KIND == 3

template <int M, bool KS1>
RTC_INLINE void sh_epilogue
(
    float (&acc)[M][8],
    float* __restrict__ red,
    const int warp,
    const int lane,
    const int ks,
    const int n_alloc,
    const int n_active,
    const float* __restrict__ bias,
    float* __restrict__ part,
    RtcValIdx* __restrict__ block_best
)
{
    const int half_lane = lane & 15;
    const int half_id = lane >> 4;
    const int col_tile = blockIdx.x * SH_COLS;

    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        RTC_UNROLL
        for (int c = 0; c < 8; ++c)
            acc[r][c] += rtc_shfl_xor(acc[r][c], 16);
    }

    if (half_id == 0)
    {
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            float* dst = red + (warp * M + r) * SH_COLS + half_lane * 8;
            *(float4*) dst       = float4{acc[r][0], acc[r][1], acc[r][2], acc[r][3]};
            *(float4*) (dst + 4) = float4{acc[r][4], acc[r][5], acc[r][6], acc[r][7]};
        }
    }
    __syncthreads();

    if constexpr (!KS1)
    {
        if (threadIdx.x < SH_COLS)
        {
            const int c = threadIdx.x;
            RTC_UNROLL
            for (int r = 0; r < M; ++r)
            {
                float v = 0.0f;
                RTC_UNROLL
                for (int s = 0; s < SH_WARPS; ++s)
                    v += red[(s * M + r) * SH_COLS + c];
                part[((u64) ks * M + r) * n_alloc + col_tile + c] = v;
            }
        }
    }
    else
    {
        __shared__ RtcValIdx wbest[4];
        const int tid = threadIdx.x;
        const int col = col_tile + tid;
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            if (tid < SH_COLS)
            {
                float v = -RTC_INF;
                int idx = 0;
                if (col < n_active)
                {
                    v = 0.0f;
                    RTC_UNROLL
                    for (int s = 0; s < SH_WARPS; ++s)
                        v += red[(s * M + r) * SH_COLS + tid];
                    if (bias) v += bias[col];
                    idx = col;
                }
                RtcValIdx best{v, idx};
                best = rtc_warp_reduce_argmax(best);
                if ((tid & 31) == 0) wbest[tid >> 5] = best;
            }
            __syncthreads();
            if (tid == 0)
            {
                RtcValIdx best = wbest[0];
                RTC_UNROLL
                for (int w = 1; w < 4; ++w)
                    if (wbest[w].val > best.val) best = wbest[w];
                block_best[(u64) r * gridDim.x + blockIdx.x] = best;
            }
            if constexpr (M > 1) __syncthreads();
        }
    }
}

#endif

#if KERNEL_KIND == 2

template <int M>
RTC_INLINE void sh_accum_u4
(
    float (&acc)[M][8],
    const rtc_half* __restrict__ xs,
    const uint4& wv,
    int kb,
    int row_i
)
{
    const float2 f0 = rtc_h2_to_f2(rtc_h2_from_u32(wv.x));
    const float2 f1 = rtc_h2_to_f2(rtc_h2_from_u32(wv.y));
    const float2 f2 = rtc_h2_to_f2(rtc_h2_from_u32(wv.z));
    const float2 f3 = rtc_h2_to_f2(rtc_h2_from_u32(wv.w));
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        const float xv = rtc_h_to_f(xs[r * kb + row_i]);
        acc[r][0] = fmaf(xv, f0.x, acc[r][0]);
        acc[r][1] = fmaf(xv, f0.y, acc[r][1]);
        acc[r][2] = fmaf(xv, f1.x, acc[r][2]);
        acc[r][3] = fmaf(xv, f1.y, acc[r][3]);
        acc[r][4] = fmaf(xv, f2.x, acc[r][4]);
        acc[r][5] = fmaf(xv, f2.y, acc[r][5]);
        acc[r][6] = fmaf(xv, f3.x, acc[r][6]);
        acc[r][7] = fmaf(xv, f3.y, acc[r][7]);
    }
}

extern "C" __global__ __launch_bounds__(256)
void sparse_head_partial_fp16_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ w,
    const int k,
    const int n_alloc,
    const int n_active,
    const int ksplit,
    const float* __restrict__ bias,
    float* __restrict__ part,
    RtcValIdx* __restrict__ block_best
)
{
    constexpr int M = K_M;
    constexpr bool KS1 = (K_KS1 != 0);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int half_lane = lane & 15;
    const int half_id = lane >> 4;
    const int col_tile = blockIdx.x * SH_COLS;
    const int col_off = half_lane * 8;
    const int ks = KS1 ? 0 : (int) blockIdx.y;
    const int kb = KS1 ? k : (k / ksplit);
    const int kbase = ks * kb;
    const int kw = kb / SH_WARPS;
    const int i0 = warp * kw;

    extern __shared__ uint4 smem_raw[];
    char* smem_bytes = (char*) smem_raw;
    rtc_half* xs = (rtc_half*) smem_bytes;
    const u64 xs_bytes = (((u64) M * kb * sizeof(rtc_half) + 15u) & ~((u64) 15u));
    float* red = (float*) (smem_bytes + xs_bytes);

    for (int idx = threadIdx.x; idx < M * kb; idx += SH_THREADS)
    {
        const int r = idx / kb;
        const int i = idx - r * kb;
        xs[idx] = x[(u64) r * k + kbase + i];
    }
    __syncthreads();

    float acc[M][8];
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
        RTC_UNROLL
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    const uint4* wp = (const uint4*) (w + (u64) kbase * n_alloc + col_tile + col_off);
    const u64 wstride = (u64) n_alloc >> 3;

    constexpr int UP = (M <= 2) ? 4 : 2;
    int i = i0;
    for (; i + 2 * UP <= i0 + kw; i += 2 * UP)
    {
        uint4 wv[UP];
        RTC_UNROLL
        for (int u = 0; u < UP; ++u)
            wv[u] = wp[(u64) (i + 2 * u + half_id) * wstride];
        RTC_UNROLL
        for (int u = 0; u < UP; ++u)
            sh_accum_u4<M>(acc, xs, wv[u], kb, i + 2 * u + half_id);
    }
    for (; i + 2 <= i0 + kw; i += 2)
    {
        uint4 wv = wp[(u64) (i + half_id) * wstride];
        sh_accum_u4<M>(acc, xs, wv, kb, i + half_id);
    }
    if (i < i0 + kw && half_id == 0)
    {
        uint4 wv = wp[(u64) i * wstride];
        sh_accum_u4<M>(acc, xs, wv, kb, i);
    }

    sh_epilogue<M, KS1>(acc, red, warp, lane, ks, n_alloc, n_active, bias, part, block_best);
}

#elif KERNEL_KIND == 3

template <int M>
RTC_INLINE void sh_accum_u2
(
    float (&gacc)[M][8],
    const rtc_half* __restrict__ xs,
    const uint2& wv,
    int kb,
    int row_i
)
{
    const u32 ux = wv.x, uy = wv.y;
    const float w0 = (float) (i8) (ux);
    const float w1 = (float) (i8) (ux >> 8);
    const float w2 = (float) (i8) (ux >> 16);
    const float w3 = (float) (i8) (ux >> 24);
    const float w4 = (float) (i8) (uy);
    const float w5 = (float) (i8) (uy >> 8);
    const float w6 = (float) (i8) (uy >> 16);
    const float w7 = (float) (i8) (uy >> 24);
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        const float xv = rtc_h_to_f(xs[r * kb + row_i]);
        gacc[r][0] = fmaf(xv, w0, gacc[r][0]);
        gacc[r][1] = fmaf(xv, w1, gacc[r][1]);
        gacc[r][2] = fmaf(xv, w2, gacc[r][2]);
        gacc[r][3] = fmaf(xv, w3, gacc[r][3]);
        gacc[r][4] = fmaf(xv, w4, gacc[r][4]);
        gacc[r][5] = fmaf(xv, w5, gacc[r][5]);
        gacc[r][6] = fmaf(xv, w6, gacc[r][6]);
        gacc[r][7] = fmaf(xv, w7, gacc[r][7]);
    }
}

extern "C" __global__ __launch_bounds__(256)
void sparse_head_partial_i8_rtc
(
    const rtc_half* __restrict__ x,
    const i8* __restrict__ w,
    const rtc_half* __restrict__ w_scale,
    const int group_size,
    const int k,
    const int n_alloc,
    const int n_active,
    const int ksplit,
    const float* __restrict__ bias,
    float* __restrict__ part,
    RtcValIdx* __restrict__ block_best
)
{
    constexpr int M = K_M;
    constexpr bool KS1 = (K_KS1 != 0);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int half_lane = lane & 15;
    const int half_id = lane >> 4;
    const int col_tile = blockIdx.x * SH_COLS;
    const int col_off = half_lane * 8;
    const int ks = KS1 ? 0 : (int) blockIdx.y;
    const int kb = KS1 ? k : (k / ksplit);
    const int kbase = ks * kb;
    const int kw = kb / SH_WARPS;
    const int i0 = warp * kw;

    extern __shared__ uint4 smem_raw[];
    char* smem_bytes = (char*) smem_raw;
    rtc_half* xs = (rtc_half*) smem_bytes;
    const u64 xs_bytes = (((u64) M * kb * sizeof(rtc_half) + 15u) & ~((u64) 15u));
    float* red = (float*) (smem_bytes + xs_bytes);

    for (int idx = threadIdx.x; idx < M * kb; idx += SH_THREADS)
    {
        const int r = idx / kb;
        const int i = idx - r * kb;
        xs[idx] = x[(u64) r * k + kbase + i];
    }
    __syncthreads();

    float acc[M][8];
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
        RTC_UNROLL
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    const uint2* wp = (const uint2*) (w + (u64) kbase * n_alloc + col_tile + col_off);
    const u64 wstride = (u64) n_alloc >> 3;

    constexpr int UP = (M <= 2) ? 4 : 2;
    for (int g_start = i0; g_start < i0 + kw; )
    {
        const int g_idx = (kbase + g_start) / group_size;
        int g_end = (g_idx + 1) * group_size - kbase;
        if (g_end > i0 + kw) g_end = i0 + kw;

        float gacc[M][8];
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
            RTC_UNROLL
            for (int c = 0; c < 8; ++c) gacc[r][c] = 0.0f;

        int i = g_start;
        for (; i + 2 * UP <= g_end; i += 2 * UP)
        {
            uint2 wv[UP];
            RTC_UNROLL
            for (int u = 0; u < UP; ++u)
                wv[u] = wp[(u64) (i + 2 * u + half_id) * wstride];
            RTC_UNROLL
            for (int u = 0; u < UP; ++u)
                sh_accum_u2<M>(gacc, xs, wv[u], kb, i + 2 * u + half_id);
        }
        for (; i + 2 <= g_end; i += 2)
        {
            uint2 wv = wp[(u64) (i + half_id) * wstride];
            sh_accum_u2<M>(gacc, xs, wv, kb, i + half_id);
        }
        if (i < g_end && half_id == 0)
        {
            uint2 wv = wp[(u64) i * wstride];
            sh_accum_u2<M>(gacc, xs, wv, kb, i);
        }

        const uint4 sv = *(const uint4*) (w_scale + (u64) g_idx * n_alloc + col_tile + col_off);
        const float2 sf0 = rtc_h2_to_f2(rtc_h2_from_u32(sv.x));
        const float2 sf1 = rtc_h2_to_f2(rtc_h2_from_u32(sv.y));
        const float2 sf2 = rtc_h2_to_f2(rtc_h2_from_u32(sv.z));
        const float2 sf3 = rtc_h2_to_f2(rtc_h2_from_u32(sv.w));
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            acc[r][0] = fmaf(gacc[r][0], sf0.x, acc[r][0]);
            acc[r][1] = fmaf(gacc[r][1], sf0.y, acc[r][1]);
            acc[r][2] = fmaf(gacc[r][2], sf1.x, acc[r][2]);
            acc[r][3] = fmaf(gacc[r][3], sf1.y, acc[r][3]);
            acc[r][4] = fmaf(gacc[r][4], sf2.x, acc[r][4]);
            acc[r][5] = fmaf(gacc[r][5], sf2.y, acc[r][5]);
            acc[r][6] = fmaf(gacc[r][6], sf3.x, acc[r][6]);
            acc[r][7] = fmaf(gacc[r][7], sf3.y, acc[r][7]);
        }

        g_start = g_end;
    }

    sh_epilogue<M, KS1>(acc, red, warp, lane, ks, n_alloc, n_active, bias, part, block_best);
}

#elif KERNEL_KIND == 4

extern "C" __global__ __launch_bounds__(256)
void sparse_head_reduce_rtc
(
    const float* __restrict__ part,
    const int ksplit,
    const int m,
    const int n_alloc,
    const int n_active,
    const float* __restrict__ bias,
    RtcValIdx* __restrict__ block_best
)
{
    const int b = blockIdx.x;
    const int r = blockIdx.y;
    const int stride = gridDim.x * SH_THREADS;

    RtcValIdx best{-RTC_INF, 0};
    for (int c = b * SH_THREADS + threadIdx.x; c < n_active; c += stride)
    {
        float v = 0.0f;
        for (int ks = 0; ks < ksplit; ++ks)
            v += part[((u64) ks * m + r) * n_alloc + c];
        if (bias) v += bias[c];
        if (v > best.val) { best.val = v; best.idx = c; }
    }

    best = rtc_warp_reduce_argmax(best);
    __shared__ RtcValIdx warp_best[SH_WARPS];
    if ((threadIdx.x & 31) == 0) warp_best[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        best = warp_best[0];
        RTC_UNROLL
        for (int s = 1; s < SH_WARPS; ++s)
            if (warp_best[s].val > best.val) best = warp_best[s];
        block_best[(u64) r * gridDim.x + b] = best;
    }
}

#elif KERNEL_KIND == 5 || KERNEL_KIND == 6

RTC_INLINE void sh_copy_emb
(
    const rtc_half* __restrict__ emb_rows,
    rtc_half* __restrict__ out_emb,
    const int s_idx,
    const int r,
    const int hidden
)
{
    const rtc_half* src = emb_rows + (u64) s_idx * hidden;
    rtc_half* dst = out_emb + (u64) r * hidden;
    if ((hidden & 7) == 0 && (((u64) src | (u64) dst) & 15u) == 0u)
    {
        const uint4* src4 = (const uint4*) src;
        uint4* dst4 = (uint4*) dst;
        const int h8 = hidden >> 3;
        for (int h = threadIdx.x; h < h8; h += SH_THREADS)
            dst4[h] = src4[h];
    }
    else
    {
        for (int h = threadIdx.x; h < hidden; h += SH_THREADS)
            dst[h] = src[h];
    }
}

#if KERNEL_KIND == 5

extern "C" __global__ __launch_bounds__(256)
void sparse_head_select_rtc
(
    const RtcValIdx* __restrict__ block_best,
    const int n_items,
    const i64* __restrict__ cols,
    i64* __restrict__ out_ids,
    float* __restrict__ out_conf,
    const rtc_half* __restrict__ emb_rows,
    rtc_half* __restrict__ out_emb,
    const int hidden,
    const float pre_scale,
    const float softcap,
    const float post_scale
)
{
    const int r = blockIdx.x;
    const RtcValIdx* row_in = block_best + (u64) r * n_items;

    RtcValIdx best{-RTC_INF, 0};
    for (int i = threadIdx.x; i < n_items; i += SH_THREADS)
    {
        RtcValIdx v = row_in[i];
        if (v.val > best.val) best = v;
    }

    best = rtc_warp_reduce_argmax(best);
    __shared__ RtcValIdx warp_best[SH_WARPS];
    __shared__ int s_idx;
    if ((threadIdx.x & 31) == 0) warp_best[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        best = warp_best[0];
        RTC_UNROLL
        for (int s = 1; s < SH_WARPS; ++s)
            if (warp_best[s].val > best.val) best = warp_best[s];
        s_idx = best.idx;
        float conf = best.val * pre_scale;
        if (softcap != 0.0f) conf = tanhf(conf / softcap) * softcap;
        out_conf[r] = conf * post_scale;
        out_ids[r] = cols[best.idx];
    }
    __syncthreads();
    if (emb_rows)
        sh_copy_emb(emb_rows, out_emb, s_idx, r, hidden);
}

#else // KERNEL_KIND == 6

extern "C" __global__ __launch_bounds__(256)
void sparse_head_final_rtc
(
    const float* __restrict__ part,
    const int ksplit,
    const int m,
    const int n_alloc,
    const int n_active,
    const float* __restrict__ bias,
    const i64* __restrict__ cols,
    i64* __restrict__ out_ids,
    float* __restrict__ out_conf,
    const rtc_half* __restrict__ emb_rows,
    rtc_half* __restrict__ out_emb,
    const int hidden,
    const float pre_scale,
    const float softcap,
    const float post_scale
)
{
    const int r = blockIdx.x;
    RtcValIdx best{-RTC_INF, 0};
    for (int c = threadIdx.x; c < n_active; c += SH_THREADS)
    {
        float v = 0.0f;
        for (int ks = 0; ks < ksplit; ++ks)
            v += part[((u64) ks * m + r) * n_alloc + c];
        if (bias) v += bias[c];
        if (v > best.val) { best.val = v; best.idx = c; }
    }
    best = rtc_warp_reduce_argmax(best);
    __shared__ RtcValIdx warp_best[SH_WARPS];
    __shared__ int s_idx;
    if ((threadIdx.x & 31) == 0) warp_best[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        best = warp_best[0];
        RTC_UNROLL
        for (int s = 1; s < SH_WARPS; ++s)
            if (warp_best[s].val > best.val) best = warp_best[s];
        s_idx = best.idx;
        float conf = best.val * pre_scale;
        if (softcap != 0.0f) conf = tanhf(conf / softcap) * softcap;
        out_conf[r] = conf * post_scale;
        out_ids[r] = cols[best.idx];
    }
    __syncthreads();
    if (emb_rows)
        sh_copy_emb(emb_rows, out_emb, s_idx, r, hidden);
}

#endif
#endif

// ============================================================================================
// KERNEL_KIND 7: ngram_dequant_rtc (tail-biting ring trellis decode + WHT / bias)
// ============================================================================================

#elif KERNEL_KIND == 7

static constexpr u32 NG_MUL1 = 0x83DCD12Du;

extern "C" __global__ __launch_bounds__(256)
void ngram_dequant_rtc
(
    const i16* __restrict__ packed,         // (U, 1 + dim * K / 16)
    const i32* __restrict__ heads,          // (U) row of aux per ring, or null
    const rtc_half* __restrict__ aux,       // (num_heads, dim) bias or signs; may be null
    void* __restrict__ out,                 // (U, dim), half or float
    const int K,
    const int words,                        // 1 + dim * K / 16
    const int num_heads,
    const int rotate,
    const int f32
)
{
    const int r = blockIdx.x;
    const int i = threadIdx.x;
    const int dim = blockDim.x;

    extern __shared__ float sf[];
    u16* sw = (u16*) (sf + dim);
    if (i < words) sw[i] = (u16) packed[(u64) r * words + i];
    __syncthreads();

    float scale = rtc_h_to_f(rtc_h_from_u16(sw[0]));

    u32 state = 0u;
    #pragma unroll 4
    for (int m = 0; m < 16; ++m)
    {
        int pos = i - m / K;
        if (pos < 0) pos += dim;
        int sb = pos * K + m % K;
        u32 bit = ((u32) sw[1 + (sb >> 4)] >> (sb & 15)) & 1u;
        state |= bit << m;
    }

    u32 prod = state * NG_MUL1;
    float h = 1024.0f + (float) ((prod & 0xffu) + ((prod >> 8) & 0xffu) +
                                 ((prod >> 16) & 0xffu) + ((prod >> 24) & 0xffu));
    float k_inv  = rtc_h_to_f(rtc_h_from_u16(0x1eeeu));
    float k_bias = rtc_h_to_f(rtc_h_from_u16(0xc931u));
    float v = rtc_h_to_f(rtc_f_to_h(h * k_inv + k_bias)) * scale;

    float a = 0.0f;
    if (aux)
    {
        int head = heads ? heads[r] : (r % num_heads);
        head = RTC_MAX(0, RTC_MIN(head, num_heads - 1));
        a = rtc_h_to_f(aux[(u64) head * dim + i]);
    }

    if (rotate)
    {
        sf[i] = v;
        __syncthreads();
        for (int s = 1; s < dim; s <<= 1)
        {
            float lo = sf[i & ~s];
            float hi = sf[i | s];
            __syncthreads();
            sf[i] = (i & s) ? (lo - hi) : (lo + hi);
            __syncthreads();
        }
        v = sf[i] * (1.0f / rtc_sqrtf((float) dim));
        if (aux) v *= a;
    }
    else
    {
        v += a;
    }

    if (f32)
        ((float*) out)[(u64) r * dim + i] = v;
    else
        ((rtc_half*) out)[(u64) r * dim + i] = rtc_f_to_h(v);
}

#else
    #error "Invalid KERNEL_KIND"
#endif
