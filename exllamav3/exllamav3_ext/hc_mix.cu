#include <cuda_fp16.h>
#include <cstdlib>
#include <mutex>
#include "hc_mix.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "graph.cuh"
#if defined(USE_ROCM)
#include "rocm/rdna_wmma.cuh"
#endif

/*

Fused mHC HyperConnection mix() kernel

mix(streams (R, H, D) fp32) -> post (R, H), comb (R, H, H), collapsed (R, D):

  flat = rmsnorm_unweighted(streams.flatten)          (row of H * D values)
  mixv = flat @ fn.T                                  (M = 2H + H^2 outputs)
  pre  = sigmoid(mixv[0:H]  * s0 + base[0:H]) + eps
  post = 2 sigmoid(mixv[H:2H] * s1 + base[H:2H])
  comb = sinkhorn(softmax(mixv[2H:] * s2 + base[2H:]))   (iters alternating row/col norms)
  collapsed = sum_h pre[h] * streams[h]

A site without a comb matrix (fn with 2H rows, hc_mix_nocomb) skips the sinkhorn and adds post_eps to post.

Two launches, no grid-wide sync, deterministic (fixed reduction order, no atomics):
  K1 partials: grid (chunksA, R); each block reduces its column chunk to M + 1 partials.
  K2 finalize: grid (chunksC, R); EVERY block re-reduces the tiny partial matrix and
    derives rmr + pre redundantly (removes the cross-block dependency), then streams its
    chunk of collapsed; the chunk-0 block also runs the sinkhorn on H^2 lanes of warp 0
    (row sums: shfl_xor 1|2, col sums: shfl_xor 4|8 for H = 4) and writes post/comb.

*/

// Partials blocks are small: at R = 1 the grid is the only parallelism, so favor many
// blocks (row_len / (4 * 64) chunks) over wide ones; the M + 1 block reduce also shrinks
#define NUM_THREADS 256
#define NUM_THREADS_A 64

#include "hc_lanes.cuh"
#include "hc_fuse.cuh"

__device__ __forceinline__ float sigmoidf_(float x)
{
    return 1.0f / (1.0f + __expf(-x));
}

template <int H, int M_, typename FN_T>
__global__ __launch_bounds__(NUM_THREADS_A)
void hc_mix_partials_kernel
(
    const float* __restrict__ streams,   // (R, H * D)
    const FN_T* __restrict__ fn,         // (M, H * D) float, or half (opt-in, halves traffic)
    float* __restrict__ partials,        // (R, chunksA, M + 1)
    const int row_len,
    const int chunk_cols                 // multiple of 4 * NUM_THREADS_A
)
{
    constexpr int M = M_;
    const int r = blockIdx.y;
    const int c0 = blockIdx.x * chunk_cols;
    const int c1 = min(c0 + chunk_cols, row_len);

    const float4* s4 = (const float4*) (streams + (size_t) r * row_len);
    const int row_len4 = row_len / 4;

    float acc[M + 1];
    #pragma unroll
    for (int k = 0; k <= M; ++k) acc[k] = 0.0f;

    for (int c = c0 / 4 + threadIdx.x; c < c1 / 4; c += NUM_THREADS_A)
    {
        float4 s = s4[c];
        acc[M] = fmaf(s.x, s.x, acc[M]);
        acc[M] = fmaf(s.y, s.y, acc[M]);
        acc[M] = fmaf(s.z, s.z, acc[M]);
        acc[M] = fmaf(s.w, s.w, acc[M]);
        #pragma unroll
        for (int j = 0; j < M; ++j)
        {
            float4 w;
            if constexpr (std::is_same_v<FN_T, half>)
            {
                // Single vectorized 8-byte load (two half2 loads would double the LDGs)
                int2 pk = ((const int2*) fn)[(size_t) j * row_len4 + c];
                float2 lo = __half22float2(*(const half2*) &pk.x);
                float2 hi = __half22float2(*(const half2*) &pk.y);
                w = make_float4(lo.x, lo.y, hi.x, hi.y);
            }
            else
                w = ((const float4*) fn)[(size_t) j * row_len4 + c];
            float d = fmaf(s.x, w.x, fmaf(s.y, w.y, fmaf(s.z, w.z, s.w * w.w)));
            acc[j] += d;
        }
    }

    // Block reduce M + 1 lanes' accumulators
    __shared__ float red[NUM_THREADS_A / 32][M + 1];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    #pragma unroll
    for (int k = 0; k <= M; ++k)
    {
        float v = hc_warp_sum_lane0(acc[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();

    if (warp == 0)
    {
        float* out = partials + ((size_t) r * gridDim.x + blockIdx.x) * (M + 1);
        for (int k = lane; k <= M; k += 32)
        {
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_THREADS_A / 32; ++w)
                v += red[w][k];
            out[k] = v;
        }
    }
}

// Row-tiled partials kernel for prefill row counts (R > 32): each block processes HC_TILED_BM rows
// across all M fn rows, staging a 32-float4 slice of streams in shared memory so streams is read
// once from HBM and fn is reused HC_TILED_BM times across rows. Each warp owns M / NW fn rows
// exclusively (no cross-warp epilogue reduction); fixed lane order + explicit __fmaf_rn / __fadd_rn
// keeps partials bit-identical across CUDA and ROCm architectures.
#define HC_TILED_BM 8

template <int H, int M_, typename FN_T>
__global__ __launch_bounds__(M_ == 4 ? 128 : 256)
void hc_mix_partials_tiled_kernel
(
    const float* __restrict__ streams,   // (R, H * D)
    const FN_T* __restrict__ fn,         // (M, H * D) float or half
    float* __restrict__ partials,        // (R, chunksA, M + 1)
    const int R,
    const int row_len,
    const int chunk_cols
)
{
    constexpr int M = M_;
    constexpr int NW = (M == 4) ? 4 : 8;
    constexpr int JW = M / NW;
    constexpr int NT = NW * 32;
    constexpr int BM = HC_TILED_BM;

    __shared__ float4 sm_s[BM][32];

    const int r0 = blockIdx.y * BM;
    const int c0 = blockIdx.x * chunk_cols;
    const int c1 = min(c0 + chunk_cols, row_len);
    const int c0_4 = c0 / 4, c1_4 = c1 / 4;
    const int row_len4 = row_len / 4;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j0 = warp * JW;

    float acc[BM][JW];
    #pragma unroll
    for (int rb = 0; rb < BM; ++rb)
        #pragma unroll
        for (int jj = 0; jj < JW; ++jj)
            acc[rb][jj] = 0.0f;
    float ss[BM];
    #pragma unroll
    for (int rb = 0; rb < BM; ++rb) ss[rb] = 0.0f;

    for (int base = c0_4; base < c1_4; base += 32)
    {
        #pragma unroll
        for (int u = 0; u < (BM * 32) / NT; ++u)
        {
            const int idx = tid + u * NT;
            const int rb = idx >> 5;
            const int cl = idx & 31;
            const int gr = r0 + rb;
            const int c = base + cl;
            float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gr < R && c < c1_4)
                sv = ((const float4*) (streams + (size_t) gr * row_len))[c];
            sm_s[rb][cl] = sv;
        }
        __syncthreads();

        const int c = base + lane;
        if (c < c1_4)
        {
            float4 wv[JW];
            #pragma unroll
            for (int jj = 0; jj < JW; ++jj)
            {
                const int j = j0 + jj;
                if constexpr (std::is_same_v<FN_T, half>)
                {
                    int2 pk = ((const int2*) fn)[(size_t) j * row_len4 + c];
                    float2 lo = __half22float2(*(const half2*) &pk.x);
                    float2 hi = __half22float2(*(const half2*) &pk.y);
                    wv[jj] = make_float4(lo.x, lo.y, hi.x, hi.y);
                }
                else
                    wv[jj] = ((const float4*) fn)[(size_t) j * row_len4 + c];
            }
            #pragma unroll
            for (int rb = 0; rb < BM; ++rb)
            {
                const float4 s = sm_s[rb][lane];
                if (warp == 0)
                {
                    ss[rb] = __fmaf_rn(s.x, s.x, ss[rb]);
                    ss[rb] = __fmaf_rn(s.y, s.y, ss[rb]);
                    ss[rb] = __fmaf_rn(s.z, s.z, ss[rb]);
                    ss[rb] = __fmaf_rn(s.w, s.w, ss[rb]);
                }
                #pragma unroll
                for (int jj = 0; jj < JW; ++jj)
                {
                    float d = __fmaf_rn(s.x, wv[jj].x, __fmaf_rn(s.y, wv[jj].y, __fmaf_rn(s.z, wv[jj].z, __fmul_rn(s.w, wv[jj].w))));
                    acc[rb][jj] = __fadd_rn(acc[rb][jj], d);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rb = 0; rb < BM; ++rb)
    {
        const int gr = r0 + rb;
        if (gr >= R) break;
        float* out = partials + ((size_t) gr * gridDim.x + blockIdx.x) * (M + 1);
        #pragma unroll
        for (int jj = 0; jj < JW; ++jj)
        {
            float v = acc[rb][jj];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
            if (lane == 0) out[j0 + jj] = v;
        }
        if (warp == 0)
        {
            float v = ss[rb];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
            if (lane == 0) out[M] = v;
        }
    }
}

// NORM (decode rows): one block per row covers all D columns and runs the following RMSNorm on the collapsed
// row (hc_fuse.cuh)
template <int H, int M_, bool HEAD, bool HALF_OUT, bool NORM = false>
__global__ __launch_bounds__(NUM_THREADS)
void hc_mix_finalize_kernel
(
    const float* __restrict__ streams,   // (R, H * D)
    const float* __restrict__ partials,  // (R, chunksA, M + 1)
    const float* __restrict__ base,      // (M)
    const float* __restrict__ scale,     // (3)
    float* __restrict__ post,            // (R, H)
    float* __restrict__ comb,            // (R, H, H)
    void* __restrict__ collapsed,        // (R, D) float or half
    const int D,
    const int chunksA,
    const int chunk_cols_c,              // multiple of 4
    const float rms_eps,
    const float hc_eps,
    const int sinkhorn_iters,
    const float* __restrict__ pre_in,    // (R, H) carried pre weights (carry 1), may be null
    float* __restrict__ pre_out,         // (R, H) this site's own pre weights, written when non-null
    const int carry,                     // collapse with 0: own pre, 1: pre_in, 2: stream 0 (first carried site)
    const float post_eps,
    const bool transpose_comb,           // true: comb stored as M (hc_apply applies M^T @ x); false: stored as M^T (applies M @ x)
    const HcNormArgs norm = {}
)
{
    constexpr int M = M_;
    constexpr bool COMB = M_ == 2 * H + H * H;
    const int r = blockIdx.y;
    const int row_len = H * D;

    // Re-reduce this row's partials (tiny, L2-resident). Every block does this to avoid
    // cross-block dependencies. Warp-split over the chunk axis: the serial loop sits
    // at the head of the kernel's critical path, so with many partials chunks (small
    // NUM_THREADS_A blocks) a single-thread-per-quantity loop is too long
    __shared__ float mix_s[M + 1];
    __shared__ float pre_s[H];
    __shared__ float red_s[NUM_THREADS / 32][M + 1];
    {
        const int lane = threadIdx.x % 32;
        const int warp = threadIdx.x / 32;
        if (lane <= M)
        {
            const float* p = partials + (size_t) r * chunksA * (M + 1) + lane;
            float v = 0.0f;
            for (int i = warp; i < chunksA; i += NUM_THREADS / 32)
                v += p[(size_t) i * (M + 1)];
            red_s[warp][lane] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x <= M)
    {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_THREADS / 32; ++w)
            v += red_s[w][threadIdx.x];
        mix_s[threadIdx.x] = v;
    }
    __syncthreads();
    float rmr = rsqrtf(mix_s[M] / (float) row_len + rms_eps);
    if (threadIdx.x < H)
        pre_s[threadIdx.x] = sigmoidf_(fmaf(mix_s[threadIdx.x] * rmr, scale[0], base[threadIdx.x])) + hc_eps;
    __syncthreads();
    // Carried pre weights (mHC with carry_pre): a site collapses with the previous site's pre weights and
    // hands its own on through pre_out
    if (pre_out && blockIdx.x == 0 && threadIdx.x < H)
        pre_out[(size_t) r * H + threadIdx.x] = pre_s[threadIdx.x];

    // Sinkhorn + post/comb writes: chunk-0 block only, one lane per comb element. Runs in
    // a dedicated warp, concurrent with the other warps' phase C: the ~20-iteration
    // normalization is a serial shfl/div latency chain that only needs the M + 1 reduced
    // scalars, so at small R it sets the kernel's critical path; don't stack phase C
    // work in front of it.
    //
    // Lane l = i * H + j; row sums reduce over j (xor 1..H/2), col sums over i (xor H..).
    const bool sink_warp = !HEAD && blockIdx.x == 0 && threadIdx.x < 32;
    if (sink_warp)
    {
        if (threadIdx.x < H)
            post[(size_t) r * H + threadIdx.x] =
                2.0f * sigmoidf_(fmaf(mix_s[H + threadIdx.x] * rmr, scale[1], base[H + threadIdx.x])) + post_eps;

        if (COMB && threadIdx.x < H * H)
        {
            const unsigned mask = (H * H == 32) ? 0xffffffffu : ((1u << (H * H)) - 1u);
            float v = fmaf(mix_s[2 * H + threadIdx.x] * rmr, scale[2], base[2 * H + threadIdx.x]);

            if (hc_eps == 0.0f)
            {
                // Log-space Sinkhorn (exact match to SenseNova Loop MHCRouter, avoids underflow)
                for (int it = 0; it < sinkhorn_iters; ++it)
                {
                    float mr = hc_xor_max<1, H>(v, mask);
                    float sr = hc_xor_sum<1, H>(__expf(v - mr), mask);
                    v -= mr + __logf(sr);
                    float mc = hc_xor_max<H, H * H>(v, mask);
                    float sc = hc_xor_sum<H, H * H>(__expf(v - mc), mask);
                    v -= mc + __logf(sc);
                }
                v = __expf(v);
            }
            else
            {
                // softmax over rows
                float m = hc_xor_max<1, H>(v, mask);
                v = __expf(v - m);
                float s = hc_xor_sum<1, H>(v, mask);
                v = __fdividef(v, s) + hc_eps;

                // column normalize, then (iters - 1) x (row, column)
                float cs = hc_xor_sum<H, H * H>(v, mask);
                v = __fdividef(v, cs + hc_eps);
                for (int it = 0; it < sinkhorn_iters - 1; ++it)
                {
                    float rs = hc_xor_sum<1, H>(v, mask);
                    v = __fdividef(v, rs + hc_eps);
                    cs = hc_xor_sum<H, H * H>(v, mask);
                    v = __fdividef(v, cs + hc_eps);
                }
            }
            const int out_idx = transpose_comb ? threadIdx.x : ((threadIdx.x % H) * H + (threadIdx.x / H));
            comb[(size_t) r * H * H + out_idx] = v;
        }
        // the folded norm needs every thread of the block for its reductions
        if constexpr (!NORM)
            return;
    }

    // Phase C: collapsed chunk, weighted sum over the H stream rows. In the sinkhorn
    // block the first warp is excluded, so the remaining threads re-cover its lanes
    float pre_r[H];
    #pragma unroll
    for (int h = 0; h < H; ++h)
        pre_r[h] = carry == 0 ? pre_s[h] : carry == 1 ? pre_in[(size_t) r * H + h] : (h == 0 ? 1.0f : 0.0f);

    const bool shrunk = !HEAD && blockIdx.x == 0;
    const int tid = shrunk ? threadIdx.x - 32 : threadIdx.x;
    const int nth = shrunk ? NUM_THREADS - 32 : NUM_THREADS;
    const int c0 = blockIdx.x * chunk_cols_c;
    const int c1 = min(c0 + chunk_cols_c, D);
    const float4* s4 = (const float4*) (streams + (size_t) r * row_len);
    const int D4 = D / 4;
    if constexpr (NORM)
    {
        static_assert(HALF_OUT && !HEAD, "hc_mix_finalize_kernel: the folded norm is for the half-output mix");
        hc_finalize_norm_row<H>(s4, pre_r, sink_warp, tid, nth, D, (half*) collapsed + (size_t) r * D, norm, r);
        return;
    }
    for (int c = c0 / 4 + tid; c < c1 / 4; c += nth)
    {
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int h = 0; h < H; ++h)
        {
            float4 s = s4[(size_t) h * D4 + c];
            o.x = fmaf(pre_r[h], s.x, o.x);
            o.y = fmaf(pre_r[h], s.y, o.y);
            o.z = fmaf(pre_r[h], s.z, o.z);
            o.w = fmaf(pre_r[h], s.w, o.w);
        }
        if (HALF_OUT)
        {
            half2* out2 = (half2*) ((half*) collapsed + (size_t) r * D);
            out2[c * 2] = __floats2half2_rn(o.x, o.y);
            out2[c * 2 + 1] = __floats2half2_rn(o.z, o.w);
        }
        else
            ((float4*) ((float*) collapsed + (size_t) r * D))[c] = o;
    }
}


/*

GatedResidual (Qwen4Exp, the low-rank elementwise cousin of mHC) fused mix, decode form:

  mix(streams (R, H, D) fp32) -> post (R, H), mixed (R, D):
    normed[h] = rmsnorm(streams[h]) * w[h]           (per-STREAM norm, weighted, w incl +1)
    dots      = cat(down, inject) @ normed.flatten   (M = LR + H outputs, LR = low rank ~320)
    t         = silu(dots[:LR] / H)
    post      = 2 sigmoid(dots[LR:] / H)
    g[h, d]   = sigmoid(up[h * D + d, :] @ t)        (per-CHANNEL gate through the low rank)
    mixed[d]  = mean_h g[h, d] * normed[h, d]

  Same two-launch, no-grid-sync, deterministic shape as hc_mix, restructured for the wide low
  rank (LR >> mHC's M = 24, so per-thread accumulator arrays don't fit):
    K1 gr_dots: one block per (fn row | sum-of-squares), computing per-STREAM partial dots
      against the UNNORMALIZED streams -- by linearity the per-stream rms scale applies in K2.
      The norm weight is per (h, d), so it belongs on the stream side of the dot: the kernel
      takes the pre-weighted stream copy that the previous site's hc_apply emitted (wstreams,
      the per-element factor applied while those values were in registers anyway) and falls
      back to multiplying the raw streams by w in the inner loop when no such copy exists
      (the first site after the stream expansion, a device boundary, a PLE layer in between).
      Either way the fn table is the plain fp16 projection, shared with the tiled prefill path.
    K2 gr_finalize: every block re-derives rmr / t redundantly from the K1 output (the mHC
      finalize pattern), then streams its chunk of mixed, evaluating the per-channel up-gate
      inline -- upT is laid out (LR, H * D) so the serial rank loop reads coalesced and stays
      L2-resident at decode R. NOT for large R (the untiled up/down reads defeat the L2);
      the python side runs a plain half-GEMM path for prefill.

  apply_ is hc_apply with no comb: x[h] += post[h] * y, optionally also writing the next
  site's weighted copy xw[h] = x[h] * w_next[h] for its K1.

*/

#define GR_THREADS_A 128

template <int H, bool WEIGHTED>
__global__ __launch_bounds__(GR_THREADS_A)
void gr_dots_kernel
(
    const float* __restrict__ streams,   // (R, H, D) raw (sum of squares)
    const float* __restrict__ wstreams,  // (R, H, D) streams * w, or null (WEIGHTED = false)
    const half* __restrict__ fn,         // (M, H * D) half projection
    const half* __restrict__ wn,         // (H * D) half norm weight, applied here when not WEIGHTED
    float* __restrict__ dots,            // (R, M + 1, H): per-stream dots, row M = sum sq
    const int M,
    const int D
)
{
    const int r = blockIdx.y;
    const int j = blockIdx.x;            // fn row, or M for the sum-of-squares row
    const int D4 = D / 4;
    const float4* s4 = (const float4*) (streams + (size_t) r * H * D);
    const float4* d4 = (const float4*) ((WEIGHTED ? wstreams : streams) + (size_t) r * H * D);

    __shared__ float red[H][GR_THREADS_A / 32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;

    #pragma unroll
    for (int h = 0; h < H; ++h)
    {
        float a = 0.0f;
        if (j < M)
        {
            // 16-byte fn loads (8 halves) against two 16-byte stream quads
            const int4* f8 = (const int4*) (fn + ((size_t) j * H + h) * D);
            const int4* w8 = (const int4*) (wn + (size_t) h * D);
            for (int c = threadIdx.x; c < D4 / 2; c += GR_THREADS_A)
            {
                float4 s0 = d4[(size_t) h * D4 + 2 * c];
                float4 s1 = d4[(size_t) h * D4 + 2 * c + 1];
                if constexpr (!WEIGHTED)
                {
                    int4 wk = w8[c];
                    half4 v0 = *(half4*) &wk.x;
                    half4 v1 = *(half4*) &wk.z;
                    s0.x = __fmul_rn(s0.x, LOW_TO_FLOAT(v0.x)); s0.y = __fmul_rn(s0.y, HIGH_TO_FLOAT(v0.x));
                    s0.z = __fmul_rn(s0.z, LOW_TO_FLOAT(v0.y)); s0.w = __fmul_rn(s0.w, HIGH_TO_FLOAT(v0.y));
                    s1.x = __fmul_rn(s1.x, LOW_TO_FLOAT(v1.x)); s1.y = __fmul_rn(s1.y, HIGH_TO_FLOAT(v1.x));
                    s1.z = __fmul_rn(s1.z, LOW_TO_FLOAT(v1.y)); s1.w = __fmul_rn(s1.w, HIGH_TO_FLOAT(v1.y));
                }
                int4 pk = f8[c];
                half4 w0 = *(half4*) &pk.x;
                half4 w1 = *(half4*) &pk.z;
                a = fmaf(s0.x, LOW_TO_FLOAT(w0.x), a);
                a = fmaf(s0.y, HIGH_TO_FLOAT(w0.x), a);
                a = fmaf(s0.z, LOW_TO_FLOAT(w0.y), a);
                a = fmaf(s0.w, HIGH_TO_FLOAT(w0.y), a);
                a = fmaf(s1.x, LOW_TO_FLOAT(w1.x), a);
                a = fmaf(s1.y, HIGH_TO_FLOAT(w1.x), a);
                a = fmaf(s1.z, LOW_TO_FLOAT(w1.y), a);
                a = fmaf(s1.w, HIGH_TO_FLOAT(w1.y), a);
            }
        }
        else
        {
            for (int c = threadIdx.x; c < D4; c += GR_THREADS_A)
            {
                float4 s = s4[(size_t) h * D4 + c];
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, offset);
        if (lane == 0) red[h][warp] = a;
    }
    __syncthreads();
    if (threadIdx.x < H)
    {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < GR_THREADS_A / 32; ++w)
            v += red[threadIdx.x][w];
        dots[((size_t) r * (M + 1) + j) * H + threadIdx.x] = v;
    }
}

template <int H, bool HALF_OUT>
__global__ __launch_bounds__(NUM_THREADS)
void gr_finalize_kernel
(
    const float* __restrict__ streams,   // (R, H, D)
    const float* __restrict__ dots,      // (R, M + 1, H) from gr_dots
    const half* __restrict__ upt,        // (H, D / 4, LR, 4) half: up repacked lane-contiguous
    const half* __restrict__ w,          // (H * D) half norm weight (incl +1)
    float* __restrict__ post,            // (R, H) or nullptr (final-mixer form)
    void* __restrict__ mixed,            // (R, D) half or float
    const int D,
    const int LR,                        // low rank; M = LR + (post ? H : 0)
    const int chunk_cols,                // multiple of 4
    const float rms_eps
)
{
    const int r = blockIdx.y;
    const int M = LR + (post ? H : 0);
    const float* dr = dots + (size_t) r * (M + 1) * H;

    // Redundant per-block head derivation (no cross-block dependency): rmr from the sumsq
    // row, then the silu'd low-rank activations into shared memory
    __shared__ float rmr_s[H];
    extern __shared__ float t_s[];
    if (threadIdx.x < H)
        rmr_s[threadIdx.x] = rsqrtf(dr[(size_t) M * H + threadIdx.x] / (float) D + rms_eps);
    __syncthreads();
    const float inv_h = 1.0f / (float) H;
    for (int i = threadIdx.x; i < LR; i += NUM_THREADS)
    {
        float v = 0.0f;
        #pragma unroll
        for (int h = 0; h < H; ++h)
            v = fmaf(rmr_s[h], dr[(size_t) i * H + h], v);
        v *= inv_h;
        t_s[i] = v * sigmoidf_(v);
    }
    if (post && blockIdx.x == 0 && threadIdx.x < H)
    {
        float v = 0.0f;
        #pragma unroll
        for (int h = 0; h < H; ++h)
            v = fmaf(rmr_s[h], dr[(size_t) (LR + threadIdx.x) * H + h], v);
        post[(size_t) r * H + threadIdx.x] = 2.0f * sigmoidf_(v * inv_h);
    }
    __syncthreads();

    // Streamed mixed chunk: one WARP per column quad, the LR-long up-gate dots split across
    // the lanes (lane l covers ranks l, l+32, ...) and shfl-reduced -- at decode R the total
    // column count is small (R * D / 4), so per-thread columns would leave the GPU nearly
    // idle with each thread serializing the rank loop
    const int c0 = blockIdx.x * chunk_cols;
    const int c1 = min(c0 + chunk_cols, D);
    const int D4 = D / 4;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const float4* s4 = (const float4*) (streams + (size_t) r * H * D);
    for (int c = c0 / 4 + warp; c < c1 / 4; c += NUM_THREADS / 32)
    {
        float4 g[H];
        #pragma unroll
        for (int h = 0; h < H; ++h) g[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = lane; i < LR; i += 32)
        {
            float ti = t_s[i];
            #pragma unroll
            for (int h = 0; h < H; ++h)
            {
                // upx layout (H, D / 4, LR, 4): consecutive lanes (consecutive i) read
                // consecutive 8-byte quads, so the rank loop is fully coalesced
                half4 u = *(const half4*) (upt + ((((size_t) h * (D / 4) + c) * LR + i) * 4));
                g[h].x = fmaf(ti, LOW_TO_FLOAT(u.x), g[h].x);
                g[h].y = fmaf(ti, HIGH_TO_FLOAT(u.x), g[h].y);
                g[h].z = fmaf(ti, LOW_TO_FLOAT(u.y), g[h].z);
                g[h].w = fmaf(ti, HIGH_TO_FLOAT(u.y), g[h].w);
            }
        }
        #pragma unroll
        for (int h = 0; h < H; ++h)
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                g[h].x += __shfl_xor_sync(0xffffffffu, g[h].x, offset);
                g[h].y += __shfl_xor_sync(0xffffffffu, g[h].y, offset);
                g[h].z += __shfl_xor_sync(0xffffffffu, g[h].z, offset);
                g[h].w += __shfl_xor_sync(0xffffffffu, g[h].w, offset);
            }
        if (lane != 0) continue;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int h = 0; h < H; ++h)
        {
            float4 s = s4[(size_t) h * D4 + c];
            half4 wq = *(const half4*) (w + (size_t) h * D + 4 * c);
            float coef = rmr_s[h] * inv_h;
            o.x = fmaf(sigmoidf_(g[h].x) * coef * LOW_TO_FLOAT(wq.x),  s.x, o.x);
            o.y = fmaf(sigmoidf_(g[h].y) * coef * HIGH_TO_FLOAT(wq.x), s.y, o.y);
            o.z = fmaf(sigmoidf_(g[h].z) * coef * LOW_TO_FLOAT(wq.y),  s.z, o.z);
            o.w = fmaf(sigmoidf_(g[h].w) * coef * HIGH_TO_FLOAT(wq.y), s.w, o.w);
        }
        if (HALF_OUT)
        {
            half2* out2 = (half2*) ((half*) mixed + (size_t) r * D);
            out2[c * 2] = __floats2half2_rn(o.x, o.y);
            out2[c * 2 + 1] = __floats2half2_rn(o.z, o.w);
        }
        else
            ((float4*) ((float*) mixed + (size_t) r * D))[c] = o;
    }
}



// ---------------------------------------------------------------------------------------------
// Decode mix, high-occupancy streaming version:
//   - gr_dots_decode_kernel: 1 block per (fn row j, stream h) (+ H blocks for sum-of-squares),
//     64 threads (2 warps) streaming 5 x 16-byte cs loads in flight (~20 regs -> high occupancy
//     on high-SM GPUs; replaces the old 163-block / 120-reg gr_dots_kernel2). Works for any
//     D % 8 == 0 and R <= 8 with compile-time RB (1/2/4/8) so registers never spill.
//   - gr_finalize_decode_kernel: 1 block per column quad c (grid = D / 4), 128 threads = 4 warps
//     (1 warp per stream h -> ~36 regs vs 144+ before), issuing its first 5 x 16-byte cs loads
//     of upt BEFORE computing rmr_s / t_s in shared memory to hide the head latency behind HBM,
//     with float4 dots loads and float2 t_s loads (no bank conflicts).
//   - Optional folded hc_apply (FOLD_APPLY, R <= GR_DECODE_MAX_R): gr_dots reads pre-update
//     streams + (y_prev, post_prev) read-only in registers (zero race), and gr_finalize's unique
//     quad owner (lane 0 of warp h) writes the updated stream back in place, eliminating the
//     separate hc_apply launch and the weighted-copy xw buffer. For R >= 2, gr_dots_decode_tiled_kernel
//     tiles JB = 4 fn rows per block so streams, y_prev, wn and the folded apply/weight math are
//     amortized 4x across fn rows.
#define GR_DECODE_THREADS_A 64      // 2 warps per (j, h) dot (R == 1)
#define GR_DECODE_TILED_THREADS_A 128 // 4 warps per (j0..j0+JB-1, h) tile (R >= 2)
#define GR_DECODE_TILED_JB 4        // fn rows per block for R >= 2 (4x less stream/y_prev L2 traffic)
#define GR_DECODE_UNROLL 5          // 5 x int4 loads in flight per thread (covers D=2560 & LR=320 in 1 pass)
#define GR_DECODE_MAX_R 8

__device__ __forceinline__ int4 gr_ld_cs_i4(const int4* p)
{
#if defined(USE_ROCM)
    return *p;
#else
    int4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#endif
}

template <int H, int BLOCK_T, int UNROLL, int RB, bool WEIGHTED, bool FOLD_APPLY, typename Y_T>
__global__ __launch_bounds__(BLOCK_T)
void gr_dots_decode_kernel
(
    const float* __restrict__ streams,   // (R, H, D)
    const float* __restrict__ wstreams,  // (R, H, D) or null
    const half* __restrict__ fn,         // (M, H, D)
    const half* __restrict__ wn,         // (H, D)
    const Y_T* __restrict__ y_prev,      // (R, D) or null (FOLD_APPLY)
    const float* __restrict__ post_prev, // (R, H) or null (FOLD_APPLY)
    float* __restrict__ dots,            // (R, M + 1, H)
    const int M,
    const int D,
    const int R_arg
)
{
    const int R = (RB == 1) ? 1 : R_arg;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D8 = D / 8;
    constexpr int NWARPS = BLOCK_T / 32;
    __shared__ float red[NWARPS][RB];

    if (bid < M * H)
    {
        const int j = bid / H;
        const int h = bid - j * H;
        const int4* f8 = (const int4*) (fn + ((size_t) j * H + h) * D);
        const int4* w8 = (const int4*) (wn + (size_t) h * D);
        const float* dsrc = WEIGHTED ? wstreams : streams;
        const int stride = BLOCK_T * UNROLL;

        float acc[RB];
        #pragma unroll
        for (int q = 0; q < RB; ++q) acc[q] = 0.0f;

        float ph_r[RB];
        if constexpr (FOLD_APPLY)
        {
            #pragma unroll
            for (int q = 0; q < RB; ++q)
            {
                const int r = (RB == 1) ? 0 : min(q, R - 1);
                ph_r[q] = __ldg(post_prev + (size_t) r * H + h);
            }
        }

        for (int c0 = 0; c0 < D8; c0 += stride)
        {
            int4 pk[UNROLL];
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u)
            {
                const int c = c0 + u * BLOCK_T + tid;
                pk[u] = (c < D8) ? gr_ld_cs_i4(f8 + c) : make_int4(0, 0, 0, 0);
            }
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u)
            {
                const int c = c0 + u * BLOCK_T + tid;
                if (c >= D8) break;
                int4 wk;
                if constexpr (!WEIGHTED) wk = w8[c];
                const half2* fw = (const half2*) &pk[u];
                float2 w0 = __half22float2(fw[0]), w1 = __half22float2(fw[1]);
                float2 w2 = __half22float2(fw[2]), w3 = __half22float2(fw[3]);
                float2 v0, v1, v2, v3;
                if constexpr (!WEIGHTED)
                {
                    const half2* nw = (const half2*) &wk;
                    v0 = __half22float2(nw[0]); v1 = __half22float2(nw[1]);
                    v2 = __half22float2(nw[2]); v3 = __half22float2(nw[3]);
                }
                #pragma unroll
                for (int q = 0; q < RB; ++q)
                {
                    if constexpr (RB > 1)
                    {
                        if (q >= R) continue;
                    }
                    const int r = (RB == 1) ? 0 : q;
                    const float4* s4 = (const float4*) (dsrc + ((size_t) r * H + h) * D);
                    float4 s0 = s4[2 * c];
                    float4 s1 = s4[2 * c + 1];
                    if constexpr (FOLD_APPLY)
                    {
                        const float ph = ph_r[q];
                        float4 y0, y1;
                        if constexpr (std::is_same_v<Y_T, half>)
                        {
                            int4 yk = ((const int4*) (y_prev + (size_t) r * D))[c];
                            const half2* y2 = (const half2*) &yk;
                            float2 ya = __half22float2(y2[0]), yb = __half22float2(y2[1]);
                            float2 yc = __half22float2(y2[2]), yd = __half22float2(y2[3]);
                            y0 = make_float4(ya.x, ya.y, yb.x, yb.y);
                            y1 = make_float4(yc.x, yc.y, yd.x, yd.y);
                        }
                        else
                        {
                            const float4* y4 = (const float4*) (y_prev + (size_t) r * D);
                            y0 = y4[2 * c];
                            y1 = y4[2 * c + 1];
                        }
                        s0.x = fmaf(ph, y0.x, s0.x); s0.y = fmaf(ph, y0.y, s0.y);
                        s0.z = fmaf(ph, y0.z, s0.z); s0.w = fmaf(ph, y0.w, s0.w);
                        s1.x = fmaf(ph, y1.x, s1.x); s1.y = fmaf(ph, y1.y, s1.y);
                        s1.z = fmaf(ph, y1.z, s1.z); s1.w = fmaf(ph, y1.w, s1.w);
                    }
                    if constexpr (!WEIGHTED)
                    {
                        s0.x = __fmul_rn(s0.x, v0.x); s0.y = __fmul_rn(s0.y, v0.y);
                        s0.z = __fmul_rn(s0.z, v1.x); s0.w = __fmul_rn(s0.w, v1.y);
                        s1.x = __fmul_rn(s1.x, v2.x); s1.y = __fmul_rn(s1.y, v2.y);
                        s1.z = __fmul_rn(s1.z, v3.x); s1.w = __fmul_rn(s1.w, v3.y);
                    }
                    float a = acc[q];
                    a = fmaf(s0.x, w0.x, a); a = fmaf(s0.y, w0.y, a);
                    a = fmaf(s0.z, w1.x, a); a = fmaf(s0.w, w1.y, a);
                    a = fmaf(s1.x, w2.x, a); a = fmaf(s1.y, w2.y, a);
                    a = fmaf(s1.z, w3.x, a); a = fmaf(s1.w, w3.y, a);
                    acc[q] = a;
                }
            }
        }

        #pragma unroll
        for (int q = 0; q < RB; ++q)
        {
            if constexpr (RB > 1)
            {
                if (q >= R) continue;
            }
            float a = acc[q];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_down_sync(0xffffffffu, a, off);
            if (lane == 0) red[warp][q] = a;
        }
        __syncthreads();
        if (tid < R)
        {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) sum += red[w][tid];
            dots[((size_t) tid * (M + 1) + j) * H + h] = sum;
        }
    }
    else
    {
        const int h = bid - M * H;
        for (int r = 0; r < R; ++r)
        {
            const float4* s4 = (const float4*) (streams + ((size_t) r * H + h) * D);
            const float ph = FOLD_APPLY ? __ldg(post_prev + (size_t) r * H + h) : 0.0f;
            float a = 0.0f;
            for (int c = tid; c < D / 4; c += BLOCK_T)
            {
                float4 s = s4[c];
                if constexpr (FOLD_APPLY)
                {
                    float4 yv;
                    if constexpr (std::is_same_v<Y_T, half>)
                    {
                        const half2* y2 = (const half2*) (y_prev + (size_t) r * D + c * 4);
                        float2 ya = __half22float2(y2[0]), yb = __half22float2(y2[1]);
                        yv = make_float4(ya.x, ya.y, yb.x, yb.y);
                    }
                    else
                        yv = ((const float4*) (y_prev + (size_t) r * D))[c];
                    s.x = fmaf(ph, yv.x, s.x); s.y = fmaf(ph, yv.y, s.y);
                    s.z = fmaf(ph, yv.z, s.z); s.w = fmaf(ph, yv.w, s.w);
                }
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_down_sync(0xffffffffu, a, off);
            if (lane == 0) red[warp][0] = a;
            __syncthreads();
            if (tid == 0)
            {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < NWARPS; ++w) sum += red[w][0];
                dots[((size_t) r * (M + 1) + M) * H + h] = sum;
            }
            if (r + 1 < R) __syncthreads();
        }
    }
}

// Multi-row fn tile (JB rows per block) for R >= 2: issues JB streaming int4 loads of fn per
// column step, then loads each row's stream (+ optional y_prev/wn) once and dots it against all
// JB rows of fn. Cuts L2 traffic for streams/y_prev and folded hc_apply ALU by JB-fold.
template <int H, int BLOCK_T, int JB, int RB, bool WEIGHTED, bool FOLD_APPLY, typename Y_T>
__global__ __launch_bounds__(BLOCK_T)
void gr_dots_decode_tiled_kernel
(
    const float* __restrict__ streams,   // (R, H, D)
    const float* __restrict__ wstreams,  // (R, H, D) or null
    const half* __restrict__ fn,         // (M, H, D)
    const half* __restrict__ wn,         // (H, D)
    const Y_T* __restrict__ y_prev,      // (R, D) or null (FOLD_APPLY)
    const float* __restrict__ post_prev, // (R, H) or null (FOLD_APPLY)
    float* __restrict__ dots,            // (R, M + 1, H)
    const int M,
    const int D,
    const int R_arg
)
{
    static_assert(JB * RB <= BLOCK_T, "JB * RB must fit in BLOCK_T for final reduction");
    const int R = (RB == 1) ? 1 : R_arg;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D8 = D / 8;
    const int n_jb = (M + JB - 1) / JB;
    constexpr int NWARPS = BLOCK_T / 32;
    __shared__ float red[NWARPS][JB * RB];

    if (bid < n_jb * H)
    {
        const int jb_idx = bid / H;
        const int h = bid - jb_idx * H;
        const int j0 = jb_idx * JB;
        const int4* f8_0 = (const int4*) (fn + ((size_t) j0 * H + h) * D);
        const int f8_stride = H * D8;
        const int4* w8 = (const int4*) (wn + (size_t) h * D);
        const float4* s4_0 = (const float4*) ((WEIGHTED ? wstreams : streams) + (size_t) h * D);
        const int s4_stride = H * (D / 4);
        const int y_stride = std::is_same_v<Y_T, half> ? D8 : (D / 4);

        float acc[JB][RB];
        #pragma unroll
        for (int jb = 0; jb < JB; ++jb)
            #pragma unroll
            for (int q = 0; q < RB; ++q)
                acc[jb][q] = 0.0f;

        for (int c = tid; c < D8; c += BLOCK_T)
        {
            int4 pk[JB];
            #pragma unroll
            for (int jb = 0; jb < JB; ++jb)
            {
                pk[jb] = (j0 + jb < M) ? gr_ld_cs_i4(f8_0 + (size_t) jb * f8_stride + c)
                                       : make_int4(0, 0, 0, 0);
            }
            float2 v0, v1, v2, v3;
            if constexpr (!WEIGHTED)
            {
                int4 wk = w8[c];
                const half2* nw = (const half2*) &wk;
                v0 = __half22float2(nw[0]); v1 = __half22float2(nw[1]);
                v2 = __half22float2(nw[2]); v3 = __half22float2(nw[3]);
            }

            #pragma unroll
            for (int q = 0; q < RB; ++q)
            {
                if constexpr (RB > 1)
                {
                    if (q >= R) break;
                }
                const int r = (RB == 1) ? 0 : q;
                const float4* s4 = s4_0 + (size_t) r * s4_stride;
                float4 s0 = s4[2 * c];
                float4 s1 = s4[2 * c + 1];
                if constexpr (FOLD_APPLY)
                {
                    const float ph = __ldg(post_prev + (size_t) r * H + h);
                    float4 y0, y1;
                    if constexpr (std::is_same_v<Y_T, half>)
                    {
                        int4 yk = ((const int4*) y_prev)[(size_t) r * y_stride + c];
                        const half2* y2 = (const half2*) &yk;
                        float2 ya = __half22float2(y2[0]), yb = __half22float2(y2[1]);
                        float2 yc = __half22float2(y2[2]), yd = __half22float2(y2[3]);
                        y0 = make_float4(ya.x, ya.y, yb.x, yb.y);
                        y1 = make_float4(yc.x, yc.y, yd.x, yd.y);
                    }
                    else
                    {
                        const float4* y4 = (const float4*) y_prev + (size_t) r * y_stride;
                        y0 = y4[2 * c];
                        y1 = y4[2 * c + 1];
                    }
                    s0.x = fmaf(ph, y0.x, s0.x); s0.y = fmaf(ph, y0.y, s0.y);
                    s0.z = fmaf(ph, y0.z, s0.z); s0.w = fmaf(ph, y0.w, s0.w);
                    s1.x = fmaf(ph, y1.x, s1.x); s1.y = fmaf(ph, y1.y, s1.y);
                    s1.z = fmaf(ph, y1.z, s1.z); s1.w = fmaf(ph, y1.w, s1.w);
                }
                if constexpr (!WEIGHTED)
                {
                    s0.x = __fmul_rn(s0.x, v0.x); s0.y = __fmul_rn(s0.y, v0.y);
                    s0.z = __fmul_rn(s0.z, v1.x); s0.w = __fmul_rn(s0.w, v1.y);
                    s1.x = __fmul_rn(s1.x, v2.x); s1.y = __fmul_rn(s1.y, v2.y);
                    s1.z = __fmul_rn(s1.z, v3.x); s1.w = __fmul_rn(s1.w, v3.y);
                }
                #pragma unroll
                for (int jb = 0; jb < JB; ++jb)
                {
                    const half2* fw = (const half2*) &pk[jb];
                    float2 w0 = __half22float2(fw[0]), w1 = __half22float2(fw[1]);
                    float2 w2 = __half22float2(fw[2]), w3 = __half22float2(fw[3]);
                    float a = acc[jb][q];
                    a = fmaf(s0.x, w0.x, a); a = fmaf(s0.y, w0.y, a);
                    a = fmaf(s0.z, w1.x, a); a = fmaf(s0.w, w1.y, a);
                    a = fmaf(s1.x, w2.x, a); a = fmaf(s1.y, w2.y, a);
                    a = fmaf(s1.z, w3.x, a); a = fmaf(s1.w, w3.y, a);
                    acc[jb][q] = a;
                }
            }
        }

        #pragma unroll
        for (int jb = 0; jb < JB; ++jb)
        {
            #pragma unroll
            for (int q = 0; q < RB; ++q)
            {
                if constexpr (RB > 1)
                {
                    if (q >= R) break;
                }
                float a = acc[jb][q];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    a += __shfl_down_sync(0xffffffffu, a, off);
                if (lane == 0) red[warp][jb * RB + q] = a;
            }
        }
        __syncthreads();
        if (tid < JB * RB)
        {
            const int jb = tid / RB;
            const int q = tid - jb * RB;
            const int j = j0 + jb;
            if (j < M && q < R)
            {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < NWARPS; ++w) sum += red[w][tid];
                dots[((size_t) q * (M + 1) + j) * H + h] = sum;
            }
        }
    }
    else
    {
        const int h = bid - n_jb * H;
        for (int r = 0; r < R; ++r)
        {
            const float4* s4 = (const float4*) (streams + ((size_t) r * H + h) * D);
            const float ph = FOLD_APPLY ? __ldg(post_prev + (size_t) r * H + h) : 0.0f;
            float a = 0.0f;
            for (int c = tid; c < D / 4; c += BLOCK_T)
            {
                float4 s = s4[c];
                if constexpr (FOLD_APPLY)
                {
                    float4 yv;
                    if constexpr (std::is_same_v<Y_T, half>)
                    {
                        const half2* y2 = (const half2*) (y_prev + (size_t) r * D + c * 4);
                        float2 ya = __half22float2(y2[0]), yb = __half22float2(y2[1]);
                        yv = make_float4(ya.x, ya.y, yb.x, yb.y);
                    }
                    else
                        yv = ((const float4*) (y_prev + (size_t) r * D))[c];
                    s.x = fmaf(ph, yv.x, s.x); s.y = fmaf(ph, yv.y, s.y);
                    s.z = fmaf(ph, yv.z, s.z); s.w = fmaf(ph, yv.w, s.w);
                }
                a = fmaf(s.x, s.x, fmaf(s.y, s.y, fmaf(s.z, s.z, fmaf(s.w, s.w, a))));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_down_sync(0xffffffffu, a, off);
            if (lane == 0) red[warp][0] = a;
            __syncthreads();
            if (tid == 0)
            {
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < NWARPS; ++w) sum += red[w][0];
                dots[((size_t) r * (M + 1) + M) * H + h] = sum;
            }
            if (r + 1 < R) __syncthreads();
        }
    }
}

template <int H, int UNROLL, int RB, bool HALF_OUT, bool FOLD_APPLY, typename Y_T>
__global__ __launch_bounds__(H * 32)
void gr_finalize_decode_kernel
(
    float* __restrict__ streams,         // (R, H, D), updated in place when FOLD_APPLY
    const Y_T* __restrict__ y_prev,      // (R, D) or null (FOLD_APPLY)
    const float* __restrict__ post_prev, // (R, H) or null (FOLD_APPLY)
    const float* __restrict__ dots,      // (R, M + 1, H)
    const half* __restrict__ upt,        // (H, D / 4, LR, 4)
    const half* __restrict__ w,          // (H * D)
    float* __restrict__ post,            // (R, H) or null
    void* __restrict__ mixed,            // (R, D) half or float
    const int D,
    const int LR,
    const int R_arg,
    const float rms_eps
)
{
    const int R = (RB == 1) ? 1 : R_arg;
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const int h = tid >> 5;
    const int lane = tid & 31;
    const int D4 = D / 4;
    const int lr2 = LR / 2;

    // Issue the first UNROLL streaming loads of upt BEFORE computing rmr_s / t_s in smem
    const int4* u_base = (const int4*) (upt + (((size_t) h * D4 + c) * LR) * 4);
    int4 pk[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u)
    {
        const int k = u * 32 + lane;
        pk[u] = (k < lr2) ? gr_ld_cs_i4(u_base + k) : make_int4(0, 0, 0, 0);
    }

    const int M = LR + (post ? H : 0);
    extern __shared__ float t_s[];       // (R, LR) then rmr (R, H)
    float* rmr_s = t_s + (size_t) R * LR;

    if (tid < R * H)
    {
        const int r = tid / H, hh = tid - r * H;
        rmr_s[tid] = rsqrtf(dots[((size_t) r * (M + 1) + M) * H + hh] / (float) D + rms_eps);
    }
    __syncthreads();

    const float inv_h = 1.0f / (float) H;
    const float4* dots4 = (const float4*) dots;
    for (int idx = tid; idx < R * LR; idx += H * 32)
    {
        const int r = idx / LR, i = idx - r * LR;
        float4 d4 = dots4[(size_t) r * (M + 1) + i];
        const float* rm = rmr_s + r * H;
        float v = fmaf(rm[0], d4.x, fmaf(rm[1], d4.y, fmaf(rm[2], d4.z, rm[3] * d4.w))) * inv_h;
        t_s[idx] = v * sigmoidf_(v);
    }
    if (post && c == 0 && tid < R * H)
    {
        const int r = tid / H, hh = tid - r * H;
        float4 d4 = dots4[(size_t) r * (M + 1) + LR + hh];
        const float* rm = rmr_s + r * H;
        float v = fmaf(rm[0], d4.x, fmaf(rm[1], d4.y, fmaf(rm[2], d4.z, rm[3] * d4.w))) * inv_h;
        post[tid] = 2.0f * sigmoidf_(v);
    }
    __syncthreads();

    float4 g[RB];
    #pragma unroll
    for (int q = 0; q < RB; ++q) g[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int stride = 32 * UNROLL;
    for (int k0 = 0; k0 < lr2; k0 += stride)
    {
        if (k0 > 0)
        {
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u)
            {
                const int k = k0 + u * 32 + lane;
                pk[u] = (k < lr2) ? gr_ld_cs_i4(u_base + k) : make_int4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u)
        {
            const int k = k0 + u * 32 + lane;
            if (k >= lr2) break;
            const half2* u2 = (const half2*) &pk[u];
            float2 a0 = __half22float2(u2[0]), a1 = __half22float2(u2[1]);
            float2 b0 = __half22float2(u2[2]), b1 = __half22float2(u2[3]);
            #pragma unroll
            for (int q = 0; q < RB; ++q)
            {
                if constexpr (RB > 1)
                {
                    if (q >= R) continue;
                }
                const int r = (RB == 1) ? 0 : q;
                float2 t01 = ((const float2*) (t_s + (size_t) r * LR))[k];
                g[q].x = fmaf(t01.x, a0.x, fmaf(t01.y, b0.x, g[q].x));
                g[q].y = fmaf(t01.x, a0.y, fmaf(t01.y, b0.y, g[q].y));
                g[q].z = fmaf(t01.x, a1.x, fmaf(t01.y, b1.x, g[q].z));
                g[q].w = fmaf(t01.x, a1.y, fmaf(t01.y, b1.y, g[q].w));
            }
        }
    }

    __shared__ float4 sh_o[RB][H];
    const half2* wq = (const half2*) (w + (size_t) h * D + 4 * c);
    float2 w0, w1;
    if (lane == 0) { w0 = __half22float2(wq[0]); w1 = __half22float2(wq[1]); }

    #pragma unroll
    for (int q = 0; q < RB; ++q)
    {
        if constexpr (RB > 1)
        {
            if (q >= R) continue;
        }
        const int r = (RB == 1) ? 0 : q;
        float gx = g[q].x, gy = g[q].y, gz = g[q].z, gw = g[q].w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            gx += __shfl_down_sync(0xffffffffu, gx, off);
            gy += __shfl_down_sync(0xffffffffu, gy, off);
            gz += __shfl_down_sync(0xffffffffu, gz, off);
            gw += __shfl_down_sync(0xffffffffu, gw, off);
        }
        if (lane == 0)
        {
            float4* s4 = (float4*) (streams + ((size_t) r * H + h) * D);
            float4 sv = s4[c];
            if constexpr (FOLD_APPLY)
            {
                const float ph = __ldg(post_prev + (size_t) r * H + h);
                float4 yv;
                if constexpr (std::is_same_v<Y_T, half>)
                {
                    const half2* y2 = (const half2*) (y_prev + (size_t) r * D + c * 4);
                    float2 ya = __half22float2(y2[0]), yb = __half22float2(y2[1]);
                    yv = make_float4(ya.x, ya.y, yb.x, yb.y);
                }
                else
                    yv = ((const float4*) (y_prev + (size_t) r * D))[c];
                sv.x = fmaf(ph, yv.x, sv.x);
                sv.y = fmaf(ph, yv.y, sv.y);
                sv.z = fmaf(ph, yv.z, sv.z);
                sv.w = fmaf(ph, yv.w, sv.w);
                s4[c] = sv;
            }
            const float coef = rmr_s[r * H + h] * inv_h;
            sh_o[q][h] = make_float4(
                sigmoidf_(gx) * coef * w0.x * sv.x,
                sigmoidf_(gy) * coef * w0.y * sv.y,
                sigmoidf_(gz) * coef * w1.x * sv.z,
                sigmoidf_(gw) * coef * w1.y * sv.w
            );
        }
    }
    __syncthreads();
    if (tid < R)
    {
        const int r = tid;
        float4 o = sh_o[r][0];
        #pragma unroll
        for (int hh = 1; hh < H; ++hh)
        {
            o.x += sh_o[r][hh].x; o.y += sh_o[r][hh].y;
            o.z += sh_o[r][hh].z; o.w += sh_o[r][hh].w;
        }
        if constexpr (HALF_OUT)
        {
            half2* out2 = (half2*) ((half*) mixed + (size_t) r * D);
            out2[c * 2] = __floats2half2_rn(o.x, o.y);
            out2[c * 2 + 1] = __floats2half2_rn(o.z, o.w);
        }
        else
            ((float4*) ((float*) mixed + (size_t) r * D))[c] = o;
    }
}

// Tensor-Core / WMMA decode path for R in [min_r, GR_DECODE_MAX_R] (CUDA sm_80+ and ROCm RDNA4 gfx12+):
//   1. gr_norm_decode_kernel: optional in-place folded hc_apply, exact fp32 per-stream RMS norm,
//      and fp16 normed_h = streams * rmr * w (fits in L2: 128 KB at R=8, D=2048).
//   2. gr_dots_decode_mma_kernel / gr_dots_decode_wmma_kernel: fp16 MMA/WMMA over fn (100% coalesced
//      streaming loads) with deterministic fixed-order warp reduction into dots (R, M + 1, H).
//   3. gr_finalize_decode_mma_kernel / gr_finalize_decode_wmma_kernel: fp16 MMA/WMMA over upt (100%
//      coalesced streaming loads, transposed into bank-free smem), sigmoid(g) * normed_h, mean across H.

constexpr int GR_MAX_DEVICES = 32;

static inline int gr_decode_mma_min_r(int device)
{
    static int mode = -1;
    if (mode < 0)
    {
        const char* e = std::getenv("EXL3_GR_DECODE_MMA");
        if (!e || !e[0]) mode = 1;
        else if (e[0] == '0') mode = 0;
        else
        {
            int v = std::atoi(e);
            mode = (v >= 2 && v <= GR_DECODE_MAX_R) ? v : 1;
        }
    }
    if (mode == 0) return GR_DECODE_MAX_R + 1;
    static int min_r[GR_MAX_DEVICES];
#if defined(USE_ROCM)
    static bool can_wmma[GR_MAX_DEVICES];
#endif
    static bool cc_known[GR_MAX_DEVICES];
    if (device < 0 || device >= GR_MAX_DEVICES) return GR_DECODE_MAX_R + 1;
    if (!cc_known[device])
    {
        const auto* prop = at::cuda::getDeviceProperties(device);
        int major = prop->major;
#if defined(USE_ROCM)
        // Require wave32 RDNA3+ (gfx11+); enable by default at R >= 2 on RDNA4 (gfx12+)
        const bool ok = (prop->warpSize == 32 && major >= 11);
        can_wmma[device] = ok;
        min_r[device] = (ok && major >= 12) ? 2 : (GR_DECODE_MAX_R + 1);
#else
        min_r[device] = (major >= 10) ? 3 : ((major >= 8) ? 2 : (GR_DECODE_MAX_R + 1));
#endif
        cc_known[device] = true;
    }
#if defined(USE_ROCM)
    if (!can_wmma[device]) return GR_DECODE_MAX_R + 1;
#endif
    if (mode >= 2) return mode;
    return min_r[device];
}

static half* gr_get_norm_buf(int device, size_t need_elems)
{
    static std::mutex mu;
    static half* ptrs[GR_MAX_DEVICES] = {};
    static size_t caps[GR_MAX_DEVICES] = {};
    std::lock_guard<std::mutex> lk(mu);
    if (caps[device] < need_elems)
    {
        if (ptrs[device]) (void) cudaFree(ptrs[device]);
        size_t alloc_elems = std::max(need_elems, (size_t) (8 * 4 * 4096));
        cuda_check(cudaMalloc(&ptrs[device], alloc_elems * sizeof(half)));
        caps[device] = alloc_elems;
    }
    return ptrs[device];
}

template <int H, bool WEIGHTED, bool FOLD_APPLY, typename Y_T>
__global__ __launch_bounds__(256)
void gr_norm_decode_kernel
(
    float* __restrict__ streams,         // (R, H, D), updated in place when FOLD_APPLY
    const float* __restrict__ wstreams,  // (R, H, D) or null (WEIGHTED)
    const half* __restrict__ w,          // (H, D)
    const Y_T* __restrict__ y_prev,      // (R, D) or null (FOLD_APPLY)
    const float* __restrict__ post_prev, // (R, H) or null (FOLD_APPLY)
    half* __restrict__ normed_h,         // (R, H, D)
    const int D,
    const float rms_eps
)
{
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int D4 = D >> 2;

    float4* s4 = (float4*) (streams + ((size_t) r * H + h) * D);
    const float ph = FOLD_APPLY ? __ldg(post_prev + (size_t) r * H + h) : 0.0f;

    float4 reg_s[4];
    float sq = 0.0f;
    int idx = 0;
    for (int c = tid; c < D4; c += 256, ++idx)
    {
        float4 sv = s4[c];
        if constexpr (FOLD_APPLY)
        {
            float4 yv;
            if constexpr (std::is_same_v<Y_T, half>)
            {
                const half2* y2 = (const half2*) (y_prev + (size_t) r * D + c * 4);
                float2 ya = __half22float2(y2[0]), yb = __half22float2(y2[1]);
                yv = make_float4(ya.x, ya.y, yb.x, yb.y);
            }
            else
                yv = ((const float4*) (y_prev + (size_t) r * D))[c];
            sv.x = fmaf(ph, yv.x, sv.x);
            sv.y = fmaf(ph, yv.y, sv.y);
            sv.z = fmaf(ph, yv.z, sv.z);
            sv.w = fmaf(ph, yv.w, sv.w);
            s4[c] = sv;
        }
        sq = fmaf(sv.x, sv.x, fmaf(sv.y, sv.y, fmaf(sv.z, sv.z, fmaf(sv.w, sv.w, sq))));
        if (idx < 4) reg_s[idx] = sv;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_down_sync(0xffffffffu, sq, off);
    __shared__ float sh_sq[8];
    if (lane == 0) sh_sq[warp] = sq;
    __syncthreads();
    if (tid == 0)
    {
        float sum = sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3]
                  + sh_sq[4] + sh_sq[5] + sh_sq[6] + sh_sq[7];
        sh_sq[0] = rsqrtf(sum / (float) D + rms_eps);
    }
    __syncthreads();
    const float rmr = sh_sq[0];

    const uint2* w4 = (const uint2*) (w + (size_t) h * D);
    const float4* ws4 = WEIGHTED ? (const float4*) (wstreams + ((size_t) r * H + h) * D) : nullptr;
    uint2* out4 = (uint2*) (normed_h + ((size_t) r * H + h) * D);

    idx = 0;
    for (int c = tid; c < D4; c += 256, ++idx)
    {
        float4 v;
        if constexpr (WEIGHTED)
        {
            float4 ws = ws4[c];
            v = make_float4(ws.x * rmr, ws.y * rmr, ws.z * rmr, ws.w * rmr);
        }
        else
        {
            float4 sv = (idx < 4) ? reg_s[idx] : s4[c];
            uint2 wk = w4[c];
            const half2* w2 = (const half2*) &wk;
            float2 wa = __half22float2(w2[0]), wb = __half22float2(w2[1]);
            v = make_float4(
                __fmul_rn(sv.x, wa.x) * rmr,
                __fmul_rn(sv.y, wa.y) * rmr,
                __fmul_rn(sv.z, wb.x) * rmr,
                __fmul_rn(sv.w, wb.y) * rmr
            );
        }
        half2 h0 = __floats2half2_rn(v.x, v.y);
        half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(&h0);
        pk.y = *reinterpret_cast<const uint32_t*>(&h1);
        out4[c] = pk;
    }
}

#if !defined(USE_ROCM)

template <int H, int NWARPS>
__global__ __launch_bounds__(NWARPS * 32)
void gr_dots_decode_mma_kernel
(
    const half* __restrict__ normed_h,   // (R, H, D)
    const half* __restrict__ fn,         // (M, H, D)
    float* __restrict__ dots,            // (R, M + 1, H)
    const int M,
    const int D,
    const int R
)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int bid = blockIdx.x;
    const int jb_idx = bid / H;
    const int h = bid - jb_idx * H;
    const int j0 = jb_idx * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;             // 0..7
    const int t = lane & 3;              // 0..3
    const int grp = lane >> 3;           // 0..3
    const int l8 = lane & 7;             // 0..7

    const int D8 = D >> 3;
    const size_t fn_row_stride8 = (size_t) H * D8;
    const int4* fn_base8 = (const int4*) (fn + ((size_t) j0 * H + h) * D);
    const half* nh_base = normed_h + (size_t) h * D;
    const size_t nh_row_stride = (size_t) H * D;

    // 72 halves = 144 bytes per row (16B aligned for int4 stores, +4-bank stride avoids conflicts)
    __shared__ __align__(16) half sh_b[NWARPS][8][72];

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

    const int k_stride = NWARPS * 64;
    const int r0 = grp;
    const int r1 = grp + 4;
    const bool valid0 = (j0 + r0) < M;
    const bool valid1 = (j0 + r1) < M;
    const int4* f0_ptr = fn_base8 + (size_t) r0 * fn_row_stride8;
    const int4* f1_ptr = fn_base8 + (size_t) r1 * fn_row_stride8;

    int d0 = warp * 64;
    int4 v0, v1;
    if (d0 < D)
    {
        const int col8 = (d0 >> 3) + l8;
        v0 = valid0 ? gr_ld_cs_i4(f0_ptr + col8) : make_int4(0, 0, 0, 0);
        v1 = valid1 ? gr_ld_cs_i4(f1_ptr + col8) : make_int4(0, 0, 0, 0);
    }

    for (; d0 < D; d0 += k_stride)
    {
        ((int4*) sh_b[warp][r0])[l8] = v0;
        ((int4*) sh_b[warp][r1])[l8] = v1;
        __syncwarp();

        const int d_next = d0 + k_stride;
        if (d_next < D)
        {
            const int col8 = (d_next >> 3) + l8;
            v0 = valid0 ? gr_ld_cs_i4(f0_ptr + col8) : make_int4(0, 0, 0, 0);
            v1 = valid1 ? gr_ld_cs_i4(f1_ptr + col8) : make_int4(0, 0, 0, 0);
        }

        const half* nh_row = (g < R) ? (nh_base + (size_t) g * nh_row_stride + d0) : nullptr;
        const half* sb_row = sh_b[warp][g];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            const uint32_t a0 = nh_row ? ((const uint32_t*) (nh_row + ks * 16))[t] : 0u;
            const uint32_t a2 = nh_row ? ((const uint32_t*) (nh_row + ks * 16 + 8))[t] : 0u;
            const uint32_t b0 = ((const uint32_t*) (sb_row + ks * 16))[t];
            const uint32_t b1 = ((const uint32_t*) (sb_row + ks * 16 + 8))[t];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1)
            );
        }
        __syncwarp();
    }

    __syncthreads();
    // Reuse sh_b as reduction buffer: [NWARPS][8 rows][8 cols] floats = 2048B for NWARPS=8
    float (*sh_red)[8][8] = reinterpret_cast<float (*)[8][8]>(sh_b);
    sh_red[warp][g][2 * t]     = c0;
    sh_red[warp][g][2 * t + 1] = c1;
    __syncthreads();

    if (tid < 64)
    {
        const int r = tid >> 3;
        const int jo = tid & 7;
        const int j = j0 + jo;
        if (r < R && j < M)
        {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) sum += sh_red[w][r][jo];
            dots[((size_t) r * (M + 1) + j) * H + h] = sum;
        }
    }
#endif
}

template <int H, bool HALF_OUT>
__global__ __launch_bounds__(H * 64)
void gr_finalize_decode_mma_kernel
(
    const half* __restrict__ normed_h,   // (R, H, D)
    const float* __restrict__ dots,      // (R, M + 1, H)
    const half* __restrict__ upt,        // (H, D / 4, LR, 4)
    float* __restrict__ post,            // (R, H) or null
    void* __restrict__ mixed,            // (R, D) half or float
    const int D,
    const int LR,
    const int R
)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // 2 warps per stream h (8 warps = 256 threads): each block processes 16 columns (4 quads),
    // halving redundant dots/SiLU work and doubling warps/block to hide DRAM latency.
    const int block_c0 = blockIdx.x * 4; // four adjacent quads = 16 output columns
    const int tid = threadIdx.x;
    const int warp = tid >> 5;           // 0..2*H-1
    const int h = warp >> 1;             // 0..H-1
    const int tile = warp & 1;           // 0 or 1 (8 cols each)
    const int c0 = block_c0 + tile * 2;  // first quad of this warp's 8 cols
    const int lane = tid & 31;
    const int g = lane >> 2;             // 0..7
    const int t = lane & 3;              // 0..3
    const int q_sel = lane >> 4;         // 0 or 1 (quad c0 vs c0+1)
    const int kp = lane & 15;            // 0..15 (k pair within 32-step)
    const int D4 = D >> 2;
    const int M = LR + (post ? H : 0);

    // Issue first two 256B cs loads of upt (k0 = 0, 32) before building t_sh so DRAM latency
    // overlaps with dots reduction + SiLU.
    const int4* u_quad = (const int4*) (upt + (((size_t) h * D4 + c0 + q_sel) * LR) * 4);
    const int lr2 = LR >> 1;
    int4 u_pk0 = (kp < lr2) ? gr_ld_cs_i4(u_quad + kp) : make_int4(0, 0, 0, 0);
    int4 u_pk1 = (16 + kp < lr2) ? gr_ld_cs_i4(u_quad + 16 + kp) : make_int4(0, 0, 0, 0);

    // Pad t_sh row stride by +8 halves (+4 uint32 banks) so g = 0..7 reads hit 32 distinct banks.
    const int lr_stride = LR + 8;
    extern __shared__ half t_sh[];       // (R, lr_stride) half
    const float inv_h = 1.0f / (float) H;
    const float4* dots4 = (const float4*) dots;
    for (int idx = tid; idx < R * LR; idx += H * 64)
    {
        const int r = idx / LR, i = idx - r * LR;
        float4 d4 = dots4[(size_t) r * (M + 1) + i];
        float v = (d4.x + d4.y + d4.z + d4.w) * inv_h;
        t_sh[(size_t) r * lr_stride + i] = __float2half_rn(v * sigmoidf_(v));
    }
    if (post && block_c0 == 0 && tid < R * H)
    {
        const int r = tid / H, hh = tid - r * H;
        float4 d4 = dots4[(size_t) r * (M + 1) + LR + hh];
        float v = (d4.x + d4.y + d4.z + d4.w) * inv_h;
        post[tid] = 2.0f * sigmoidf_(v);
    }
    __syncthreads();

    // Double-buffered per-warp transposed B staging: 8 cols x 20 uint32_t.
    // Stride 20 gives 4*20 = 80 == 16 (mod 32) -> zero bank conflicts on BOTH 16-lane half-warp
    // writes (q_sel 0 vs 1 hit banks 0..15 vs 16..31) AND 8-col MMA reads (g=0..7 hit all 32 banks).
    __shared__ uint32_t sh_u[2][H * 2][8][20];
    float c_0 = 0.0f, c_1 = 0.0f, c_2 = 0.0f, c_3 = 0.0f;

    int buf = 0;
    for (int k0 = 0; k0 < LR; k0 += 32, buf ^= 1)
    {
        const uint32_t p0 = __byte_perm(u_pk0.x, u_pk0.z, 0x5410u);
        const uint32_t p1 = __byte_perm(u_pk0.x, u_pk0.z, 0x7632u);
        const uint32_t p2 = __byte_perm(u_pk0.y, u_pk0.w, 0x5410u);
        const uint32_t p3 = __byte_perm(u_pk0.y, u_pk0.w, 0x7632u);
        const int col_base = q_sel * 4;
        sh_u[buf][warp][col_base + 0][kp] = p0;
        sh_u[buf][warp][col_base + 1][kp] = p1;
        sh_u[buf][warp][col_base + 2][kp] = p2;
        sh_u[buf][warp][col_base + 3][kp] = p3;
        __syncwarp();

        int4 u_pk2 = make_int4(0, 0, 0, 0);
        const int k_pf = k0 + 64;
        if (k_pf < LR)
        {
            const int kp_g = (k_pf >> 1) + kp;
            if (kp_g < lr2) u_pk2 = gr_ld_cs_i4(u_quad + kp_g);
        }

        const half* ts_row = (g < R) ? (t_sh + (size_t) g * lr_stride + k0) : nullptr;
        {
            const uint32_t a0 = ts_row ? ((const uint32_t*) ts_row)[t] : 0u;
            const uint32_t a2 = ts_row ? ((const uint32_t*) (ts_row + 8))[t] : 0u;
            const uint32_t b0 = sh_u[buf][warp][g][t];
            const uint32_t b1 = sh_u[buf][warp][g][4 + t];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c_0), "+f"(c_1), "+f"(c_2), "+f"(c_3)
                : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1)
            );
        }
        if (k0 + 16 < LR)
        {
            const uint32_t a0 = ts_row ? ((const uint32_t*) (ts_row + 16))[t] : 0u;
            const uint32_t a2 = ts_row ? ((const uint32_t*) (ts_row + 24))[t] : 0u;
            const uint32_t b0 = sh_u[buf][warp][g][8 + t];
            const uint32_t b1 = sh_u[buf][warp][g][12 + t];
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                : "+f"(c_0), "+f"(c_1), "+f"(c_2), "+f"(c_3)
                : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1)
            );
        }
        u_pk0 = u_pk1;
        u_pk1 = u_pk2;
    }

    __shared__ float sh_o[H][8][16];
    if (g < R)
    {
        const half2 nh2 = ((const half2*) (normed_h + ((size_t) g * H + h) * D + c0 * 4))[t];
        const float2 nh = __half22float2(nh2);
        sh_o[h][g][tile * 8 + 2 * t]     = sigmoidf_(c_0) * nh.x;
        sh_o[h][g][tile * 8 + 2 * t + 1] = sigmoidf_(c_1) * nh.y;
    }
    __syncthreads();

    if (tid < R * 16)
    {
        const int r = tid >> 4;
        const int col = tid & 15;
        const float out_v = (sh_o[0][r][col] + sh_o[1][r][col] + sh_o[2][r][col] + sh_o[3][r][col]) * inv_h;
        if constexpr (HALF_OUT)
            ((half*) mixed)[(size_t) r * D + block_c0 * 4 + col] = __float2half_rn(out_v);
        else
            ((float*) mixed)[(size_t) r * D + block_c0 * 4 + col] = out_v;
    }
#endif
}

#else // defined(USE_ROCM)

__device__ __forceinline__ int4 gr_ld_nt_i4(const int4* p)
{
    int32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const int32x4_t*>(p));
    return make_int4(v[0], v[1], v[2], v[3]);
}

// RDNA3/RDNA4 WMMA decode dots kernel: 16 fn rows per block, NWARPS warps split-K across D.
// Each warp loads 16 rows x 64 halves (8 lanes x 16B = 128B full-cacheline coalesced, 4 loads
// in flight per thread) into a bank-free padded LDS tile, runs four 16x16x16 fp16->fp32 WMMA
// instructions against L2-resident normed_h, and reduces across warps in fixed order into dots.
template <int H, int NWARPS>
__global__ __launch_bounds__(NWARPS * 32)
void gr_dots_decode_wmma_kernel
(
    const half* __restrict__ normed_h,   // (R, H, D)
    const half* __restrict__ fn,         // (M, H, D)
    float* __restrict__ dots,            // (R, M + 1, H)
    const int M,
    const int D,
    const int R
)
{
    const int bid = blockIdx.x;
    const int jb_idx = bid / H;
    const int h = bid - jb_idx * H;
    const int j0 = jb_idx * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 3;           // 0..3 (four 4-row quarters -> 16 fn rows)
    const int l8 = lane & 7;             // 0..7 (8 x int4 = 64 halves = 128B coalesced)
    const int row_a = lane & 15;         // 0..15 (A row = r, B col = j offset)
#if RDNA_WMMA_GFX12
    const int kh = (lane & 16) >> 1;     // 0 or 8
#endif

    const int D8 = D >> 3;
    const size_t fn_row_stride8 = (size_t) H * D8;
    const int4* fn_base8 = (const int4*) (fn + ((size_t) j0 * H + h) * D);
    const half* nh_base = normed_h + (size_t) h * D;
    const size_t nh_row_stride = (size_t) H * D;

    // 72 halves = 144B (36 uint32 = +4 bank stride, 0 bank conflicts). Total: 9216B for NWARPS=4.
    __shared__ __align__(16) half sh_b[NWARPS][16][72];

    WmmaFragC fragC;
    fragC.clear();

    const int k_stride = NWARPS * 64;
    const int r0 = grp;
    const int r1 = grp + 4;
    const int r2 = grp + 8;
    const int r3 = grp + 12;
    const bool valid0 = (j0 + r0) < M;
    const bool valid1 = (j0 + r1) < M;
    const bool valid2 = (j0 + r2) < M;
    const bool valid3 = (j0 + r3) < M;
    const int4* f0_ptr = fn_base8 + (size_t) r0 * fn_row_stride8;
    const int4* f1_ptr = fn_base8 + (size_t) r1 * fn_row_stride8;
    const int4* f2_ptr = fn_base8 + (size_t) r2 * fn_row_stride8;
    const int4* f3_ptr = fn_base8 + (size_t) r3 * fn_row_stride8;

    int d0 = warp * 64;
    int4 v0 = make_int4(0, 0, 0, 0);
    int4 v1 = make_int4(0, 0, 0, 0);
    int4 v2 = make_int4(0, 0, 0, 0);
    int4 v3 = make_int4(0, 0, 0, 0);
    if (d0 < D)
    {
        const int col8 = (d0 >> 3) + l8;
        v0 = valid0 ? gr_ld_nt_i4(f0_ptr + col8) : make_int4(0, 0, 0, 0);
        v1 = valid1 ? gr_ld_nt_i4(f1_ptr + col8) : make_int4(0, 0, 0, 0);
        v2 = valid2 ? gr_ld_nt_i4(f2_ptr + col8) : make_int4(0, 0, 0, 0);
        v3 = valid3 ? gr_ld_nt_i4(f3_ptr + col8) : make_int4(0, 0, 0, 0);
    }

    const half* nh_row = (row_a < R) ? (nh_base + (size_t) row_a * nh_row_stride) : nullptr;
    const half* sb_row = sh_b[warp][row_a];

    for (; d0 < D; d0 += k_stride)
    {
        ((int4*) sh_b[warp][r0])[l8] = v0;
        ((int4*) sh_b[warp][r1])[l8] = v1;
        ((int4*) sh_b[warp][r2])[l8] = v2;
        ((int4*) sh_b[warp][r3])[l8] = v3;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

        const int d_next = d0 + k_stride;
        if (d_next < D)
        {
            const int col8 = (d_next >> 3) + l8;
            v0 = valid0 ? gr_ld_nt_i4(f0_ptr + col8) : make_int4(0, 0, 0, 0);
            v1 = valid1 ? gr_ld_nt_i4(f1_ptr + col8) : make_int4(0, 0, 0, 0);
            v2 = valid2 ? gr_ld_nt_i4(f2_ptr + col8) : make_int4(0, 0, 0, 0);
            v3 = valid3 ? gr_ld_nt_i4(f3_ptr + col8) : make_int4(0, 0, 0, 0);
        }

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            const int ko = ks * 16;
            WmmaFragA fragA;
            WmmaFragB fragB;
#if RDNA_WMMA_GFX12
            if (nh_row)
                fragA.data = *((const half8_t*) (nh_row + d0 + ko + kh));
            else
                fragA.clear();
            fragB.data = *((const half8_t*) (sb_row + ko + kh));
#else
            if (nh_row)
                fragA.data = *((const half16_t*) (nh_row + d0 + ko));
            else
                fragA.clear();
            fragB.data = *((const half16_t*) (sb_row + ko));
#endif
            rdna_wmma::mma_sync(fragC, fragA, fragB);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }

    __syncthreads();
    // Reuse sh_b as reduction buffer: [NWARPS][8 rows][16 cols] floats (fits inside sh_b)
    float (*sh_red)[8][16] = reinterpret_cast<float (*)[8][16]>(sh_b);
    if (row_a < R)
    {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            sh_red[warp][row_a][rdna_wmma::frag_c_col(lane, i)] = fragC[i];
    }
    __syncthreads();

    if (tid < R * 16)
    {
        const int r = tid >> 4;
        const int jo = tid & 15;
        const int j = j0 + jo;
        if (j < M)
        {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) sum += sh_red[w][r][jo];
            dots[((size_t) r * (M + 1) + j) * H + h] = sum;
        }
    }
}

// RDNA3/RDNA4 WMMA decode finalize kernel: SPLIT_K warps per stream h (each block computes 16
// output cols = 4 quads across all R <= 8 rows using 16x16x16 WMMA with 2-stage prefetch).
template <int H, bool HALF_OUT, int SPLIT_K = 1>
__global__ __launch_bounds__(H * SPLIT_K * 32)
void gr_finalize_decode_wmma_kernel
(
    const half* __restrict__ normed_h,   // (R, H, D)
    const float* __restrict__ dots,      // (R, M + 1, H)
    const half* __restrict__ upt,        // (H, D / 4, LR, 4)
    float* __restrict__ post,            // (R, H) or null
    void* __restrict__ mixed,            // (R, D) half or float
    const int D,
    const int LR,
    const int R
)
{
    constexpr int TOTAL_WARPS = H * SPLIT_K;
    const int c0 = blockIdx.x * 4;                  // 4 quads = 16 output cols
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int h = (SPLIT_K == 1) ? warp : (warp / SPLIT_K);
    const int sk = (SPLIT_K == 1) ? 0 : (warp - h * SPLIT_K);
    const int lane = tid & 31;
    const int q_sel = lane >> 4;                    // 0 or 1 (pair of quads)
    const int kp = lane & 15;                       // 0..15 (16 k-pairs = 32 k-steps)
    const int row_a = lane & 15;                    // 0..15
#if RDNA_WMMA_GFX12
    const int kh = (lane & 16) >> 1;                // 0 or 8
#endif
    const int D4 = D >> 2;
    const int lr2 = LR >> 1;
    const int M = LR + (post ? H : 0);
    const int k_stride = SPLIT_K * 32;

    // 2-stage software prefetch (4 x int4 = 64B per thread = 2KB per warp in flight) before dots/SiLU
    const int4* u_qa = (const int4*) (upt + (((size_t) h * D4 + c0 + q_sel) * LR) * 4);
    const int4* u_qb = (const int4*) (upt + (((size_t) h * D4 + c0 + 2 + q_sel) * LR) * 4);
    const int k_init0 = sk * 32;
    const int k_init1 = k_init0 + k_stride;
    const int kp0 = (k_init0 >> 1) + kp;
    const int kp1 = (k_init1 >> 1) + kp;
    int4 pk_a0 = (k_init0 < LR && kp0 < lr2) ? gr_ld_nt_i4(u_qa + kp0) : make_int4(0, 0, 0, 0);
    int4 pk_b0 = (k_init0 < LR && kp0 < lr2) ? gr_ld_nt_i4(u_qb + kp0) : make_int4(0, 0, 0, 0);
    int4 pk_a1 = (k_init1 < LR && kp1 < lr2) ? gr_ld_nt_i4(u_qa + kp1) : make_int4(0, 0, 0, 0);
    int4 pk_b1 = (k_init1 < LR && kp1 < lr2) ? gr_ld_nt_i4(u_qb + kp1) : make_int4(0, 0, 0, 0);

    const int lr_stride = LR + 8;                   // multiple of 8 halves = 16B aligned
    extern __shared__ __align__(16) half t_sh[];    // (R, lr_stride) half
    const float inv_h = 1.0f / (float) H;
    const float4* dots4 = (const float4*) dots;
    for (int idx = tid; idx < R * LR; idx += TOTAL_WARPS * 32)
    {
        const int r = idx / LR, i = idx - r * LR;
        float4 d4 = dots4[(size_t) r * (M + 1) + i];
        float v = (d4.x + d4.y + d4.z + d4.w) * inv_h;
        t_sh[(size_t) r * lr_stride + i] = __float2half_rn(v * sigmoidf_(v));
    }
    if (post && c0 == 0 && tid < R * H)
    {
        const int r = tid / H, hh = tid - r * H;
        float4 d4 = dots4[(size_t) r * (M + 1) + LR + hh];
        float v = (d4.x + d4.y + d4.z + d4.w) * inv_h;
        post[tid] = 2.0f * sigmoidf_(v);
    }
    __syncthreads();

    // Single-buffered per-warp transposed upt staging (5120B for SPLIT_K=1, 10240B for SPLIT_K=2)
    // Reused as sh_o / sh_red after the k0 loop -> zero extra LDS!
    __shared__ __align__(16) uint32_t sh_u[TOTAL_WARPS][16][20];
    WmmaFragC fragC;
    fragC.clear();

    const half* ts_row = (row_a < R) ? (t_sh + (size_t) row_a * lr_stride) : nullptr;
    const half* su_row = (const half*) sh_u[warp][row_a];

    for (int k0 = k_init0; k0 < LR; k0 += k_stride)
    {
        // Transpose quad pair A (cols 0..7) and quad pair B (cols 8..15) into sh_u
        {
            const half2* h2 = (const half2*) &pk_a0;
            const int cb = q_sel * 4;
            ((half2*) sh_u[warp][cb + 0])[kp] = __halves2half2(h2[0].x, h2[2].x);
            ((half2*) sh_u[warp][cb + 1])[kp] = __halves2half2(h2[0].y, h2[2].y);
            ((half2*) sh_u[warp][cb + 2])[kp] = __halves2half2(h2[1].x, h2[3].x);
            ((half2*) sh_u[warp][cb + 3])[kp] = __halves2half2(h2[1].y, h2[3].y);
        }
        {
            const half2* h2 = (const half2*) &pk_b0;
            const int cb = 8 + q_sel * 4;
            ((half2*) sh_u[warp][cb + 0])[kp] = __halves2half2(h2[0].x, h2[2].x);
            ((half2*) sh_u[warp][cb + 1])[kp] = __halves2half2(h2[0].y, h2[2].y);
            ((half2*) sh_u[warp][cb + 2])[kp] = __halves2half2(h2[1].x, h2[3].x);
            ((half2*) sh_u[warp][cb + 3])[kp] = __halves2half2(h2[1].y, h2[3].y);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

        // Issue prefetch for k0 + 2 * k_stride while pk_a1/pk_b1 are still in flight
        int4 pk_a2 = make_int4(0, 0, 0, 0);
        int4 pk_b2 = make_int4(0, 0, 0, 0);
        const int k_next2 = k0 + 2 * k_stride;
        if (k_next2 < LR)
        {
            const int kp_g = (k_next2 >> 1) + kp;
            pk_a2 = (kp_g < lr2) ? gr_ld_nt_i4(u_qa + kp_g) : make_int4(0, 0, 0, 0);
            pk_b2 = (kp_g < lr2) ? gr_ld_nt_i4(u_qb + kp_g) : make_int4(0, 0, 0, 0);
        }

        // WMMA step 0 (k0..k0+15)
        {
            WmmaFragA fragA;
            WmmaFragB fragB;
#if RDNA_WMMA_GFX12
            if (ts_row) fragA.data = *((const half8_t*) (ts_row + k0 + kh));
            else        fragA.clear();
            fragB.data = *((const half8_t*) (su_row + kh));
#else
            if (ts_row) fragA.data = *((const half16_t*) (ts_row + k0));
            else        fragA.clear();
            fragB.data = *((const half16_t*) (su_row));
#endif
            rdna_wmma::mma_sync(fragC, fragA, fragB);
        }
        // WMMA step 1 (k0+16..k0+31)
        if (k0 + 16 < LR)
        {
            WmmaFragA fragA;
            WmmaFragB fragB;
#if RDNA_WMMA_GFX12
            if (ts_row) fragA.data = *((const half8_t*) (ts_row + k0 + 16 + kh));
            else        fragA.clear();
            fragB.data = *((const half8_t*) (su_row + 16 + kh));
#else
            if (ts_row) fragA.data = *((const half16_t*) (ts_row + k0 + 16));
            else        fragA.clear();
            fragB.data = *((const half16_t*) (su_row + 16));
#endif
            rdna_wmma::mma_sync(fragC, fragA, fragB);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

        pk_a0 = pk_a1;
        pk_b0 = pk_b1;
        pk_a1 = pk_a2;
        pk_b1 = pk_b2;
    }

    __syncthreads();
    // sh_red[H][SPLIT_K][8][16] = 4 * SPLIT_K * 512B (4096B for SPLIT_K=2, fits in sh_u=10240B)
    float (*sh_red)[SPLIT_K][8][16] = reinterpret_cast<float (*)[SPLIT_K][8][16]>(sh_u);
    if (row_a < R)
    {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            sh_red[h][sk][row_a][rdna_wmma::frag_c_col(lane, i)] = fragC[i];
    }
    __syncthreads();

    if (tid < R * 16)
    {
        const int r = tid >> 4;
        const int col = tid & 15;
        float out_v = 0.0f;
        #pragma unroll
        for (int hh = 0; hh < H; ++hh)
        {
            float acc = 0.0f;
            #pragma unroll
            for (int s = 0; s < SPLIT_K; ++s) acc += sh_red[hh][s][r][col];
            const float nf = __half2float(normed_h[((size_t) r * H + hh) * D + c0 * 4 + col]);
            out_v = fmaf(sigmoidf_(acc), nf, out_v);
        }
        out_v *= inv_h;
        if constexpr (HALF_OUT)
            ((half*) mixed)[(size_t) r * D + c0 * 4 + col] = __float2half_rn(out_v);
        else
            ((float*) mixed)[(size_t) r * D + c0 * 4 + col] = out_v;
    }
}

#endif // !defined(USE_ROCM)

// Residual update for one sublayer site: x[h, d] <- post[h] * y[d] + sum_h' comb[h', h] *
// x[h', d]. Without comb (GatedResidual): x[h, d] <- post[h] * y[d] + x[h, d]. Pure per-column
// mix of the H stream rows, so it runs in place: each thread loads all H values of its columns
// into registers before writing any back. With xw (GatedResidual decode): also writes the next
// site's weighted stream copy xw[h, d] = x[h, d] * wn[h, d] for its gr_dots, while the values
// are in registers.

template <int H, typename Y_T, bool HAS_COMB, bool XW>
__global__ __launch_bounds__(NUM_THREADS)
void hc_apply_kernel
(
    float* __restrict__ x,               // (R, H, D), updated in place
    const Y_T* __restrict__ y,           // (R, D) float or half
    const float* __restrict__ post,      // (R, H)
    const float* __restrict__ comb,      // (R, H, H), or null
    const half* __restrict__ wn,         // (H, D) next site's norm weight, or null
    float* __restrict__ xw,              // (R, H, D) weighted copy out, or null
    const int D,
    const int chunk_cols                 // multiple of 4
)
{
    const int r = blockIdx.y;
    const int c0 = blockIdx.x * chunk_cols;
    const int c1 = min(c0 + chunk_cols, D);
    const int D4 = D / 4;

    float post_r[H];
    float comb_r[H][H];
    #pragma unroll
    for (int h = 0; h < H; ++h)
    {
        post_r[h] = __ldg(post + (size_t) r * H + h);
        if (HAS_COMB)
        {
            #pragma unroll
            for (int g = 0; g < H; ++g)
                comb_r[h][g] = __ldg(comb + ((size_t) r * H + h) * H + g);
        }
    }

    float4* x4 = (float4*) (x + (size_t) r * H * D);
    float4* xw4 = XW ? (float4*) (xw + (size_t) r * H * D) : nullptr;
    for (int c = c0 / 4 + threadIdx.x; c < c1 / 4; c += NUM_THREADS)
    {
        float4 xv[H];
        #pragma unroll
        for (int h = 0; h < H; ++h)
            xv[h] = x4[(size_t) h * D4 + c];

        float4 yv;
        if constexpr (std::is_same_v<Y_T, half>)
        {
            half2 y01 = ((const half2*) (y + (size_t) r * D))[c * 2];
            half2 y23 = ((const half2*) (y + (size_t) r * D))[c * 2 + 1];
            float2 lo = __half22float2(y01);
            float2 hi = __half22float2(y23);
            yv = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        else
            yv = ((const float4*) (y + (size_t) r * D))[c];

        #pragma unroll
        for (int h = 0; h < H; ++h)
        {
            float4 o;
            o.x = post_r[h] * yv.x;
            o.y = post_r[h] * yv.y;
            o.z = post_r[h] * yv.z;
            o.w = post_r[h] * yv.w;
            if (HAS_COMB)
            {
                #pragma unroll
                for (int g = 0; g < H; ++g)
                {
                    o.x = fmaf(comb_r[g][h], xv[g].x, o.x);
                    o.y = fmaf(comb_r[g][h], xv[g].y, o.y);
                    o.z = fmaf(comb_r[g][h], xv[g].z, o.z);
                    o.w = fmaf(comb_r[g][h], xv[g].w, o.w);
                }
            }
            else
            {
                o.x += xv[h].x;
                o.y += xv[h].y;
                o.z += xv[h].z;
                o.w += xv[h].w;
            }
            x4[(size_t) h * D4 + c] = o;
            if constexpr (XW)
            {
                const half2* w2 = (const half2*) (wn + (size_t) h * D + c * 4);
                float2 w01 = __half22float2(w2[0]), w23 = __half22float2(w2[1]);
                xw4[(size_t) h * D4 + c] = make_float4(__fmul_rn(o.x, w01.x), __fmul_rn(o.y, w01.y),
                                                       __fmul_rn(o.z, w23.x), __fmul_rn(o.w, w23.y));
            }
        }
    }
}

// Shared launch logic. mode: fn rows M = 2H + H^2 (mix), 2H (mix without a comb matrix) or H (head)

template <int H>
static void hc_mix_launch_h
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    float rms_eps,
    float hc_eps,
    int sinkhorn_iters,
    at::Tensor& partials,
    at::Tensor* post,
    at::Tensor* comb,
    at::Tensor& collapsed,
    cudaStream_t stream,
    bool head,
    bool nocomb,
    bool fn_half,
    bool half_out,
    int R,
    int D,
    int row_len,
    int n_chunks_a,
    int chunk_cols,
    int n_chunks_c,
    int chunk_cols_c,
    const HcPendingApply* pend,
    const HcNormArgs* nrm,
    const float* pre_in,
    float* pre_out,
    int carry,
    float post_eps,
    bool transpose_comb
)
{
    constexpr int M_COMB = 2 * H + H * H;
    constexpr int M_NOCOMB = 2 * H;
    dim3 grid_a(n_chunks_a, R);
    dim3 grid_c(n_chunks_c, R);
    #define ARGS_A(FN_T) \
        (const float*) streams.data_ptr(), (const FN_T*) fn.data_ptr(), \
        (float*) partials.data_ptr(), row_len, chunk_cols
    #define ARGS_C(POST, COMB) \
        (const float*) streams.data_ptr(), (const float*) partials.data_ptr(), \
        (const float*) base.data_ptr(), (const float*) scale.data_ptr(), \
        POST, COMB, collapsed.data_ptr(), \
        D, n_chunks_a, chunk_cols_c, rms_eps, hc_eps, sinkhorn_iters, pre_in, pre_out, carry, post_eps, transpose_comb
    auto launch_partials = [&](auto m_tag)
    {
        constexpr int M_ = decltype(m_tag)::value;
        if (R > 32)
        {
            dim3 grid_at(n_chunks_a, (R + HC_TILED_BM - 1) / HC_TILED_BM);
            constexpr int nt = (M_ == 4) ? 128 : 256;
            if (fn_half) hc_mix_partials_tiled_kernel<H, M_, half><<<grid_at, nt, 0, stream>>>(
                (const float*) streams.data_ptr(), (const half*) fn.data_ptr(), (float*) partials.data_ptr(), R, row_len, chunk_cols);
            else         hc_mix_partials_tiled_kernel<H, M_, float><<<grid_at, nt, 0, stream>>>(
                (const float*) streams.data_ptr(), (const float*) fn.data_ptr(), (float*) partials.data_ptr(), R, row_len, chunk_cols);
        }
        else
        {
            if (fn_half) hc_mix_partials_kernel<H, M_, half><<<grid_a, NUM_THREADS_A, 0, stream>>>(ARGS_A(half));
            else         hc_mix_partials_kernel<H, M_, float><<<grid_a, NUM_THREADS_A, 0, stream>>>(ARGS_A(float));
        }
    };
    if (pend || nrm)
    {
        // The pending apply runs inside the partials kernel when each stream is a whole number of
        // partials chunks (always at decode row counts); otherwise as its own launch first
        const bool fusable = pend && (D % chunk_cols) == 0 && n_chunks_a % H == 0;
        if (pend && !fusable)
        {
            int chunks_p = std::min(32, std::max(1, 256 / R));
            int chunk_cols_p = ((D / chunks_p + 4 * NUM_THREADS - 1) / (4 * NUM_THREADS)) * (4 * NUM_THREADS);
            dim3 grid_p((D + chunk_cols_p - 1) / chunk_cols_p, R);
            #define ARGS_P(Y_T) \
                (float*) streams.data_ptr(), (const Y_T*) pend->y, pend->post, pend->comb, nullptr, nullptr, D, chunk_cols_p
            if (pend->y_half) hc_apply_kernel<H, half, true, false><<<grid_p, NUM_THREADS, 0, stream>>>(ARGS_P(half));
            else              hc_apply_kernel<H, float, true, false><<<grid_p, NUM_THREADS, 0, stream>>>(ARGS_P(float));
            #undef ARGS_P
            cuda_check(cudaPeekAtLastError());
        }
        if (fusable)
        {
            dim3 grid_f(n_chunks_a / H, R);
            #define ARGS_F(FN_T, Y_T) \
                (float*) streams.data_ptr(), (const Y_T*) pend->y, pend->post, pend->comb, \
                (const FN_T*) fn.data_ptr(), (float*) partials.data_ptr(), row_len, chunk_cols, n_chunks_a
            #define LAUNCH_F(FN_T, Y_T) \
                hc_apply_partials_kernel<H, M_COMB, FN_T, Y_T><<<grid_f, H * NUM_THREADS_A, 0, stream>>>(ARGS_F(FN_T, Y_T));
            if (fn_half) { if (pend->y_half) { LAUNCH_F(half, half) } else { LAUNCH_F(half, float) } }
            else         { if (pend->y_half) { LAUNCH_F(float, half) } else { LAUNCH_F(float, float) } }
            #undef LAUNCH_F
            #undef ARGS_F
        }
        else
        {
            launch_partials(std::integral_constant<int, M_COMB>{});
        }
        cuda_check(cudaPeekAtLastError());
        float* post_p = (float*) post->data_ptr();
        float* comb_p = (float*) comb->data_ptr();
        if (nrm)
        {
            // One block per row covering all D columns
            const int chunk_cols_c_n = ((D + 3) / 4) * 4;
            hc_mix_finalize_kernel<H, M_COMB, false, true, true><<<dim3(1, R), NUM_THREADS, 0, stream>>>
            (
                (const float*) streams.data_ptr(), (const float*) partials.data_ptr(),
                (const float*) base.data_ptr(), (const float*) scale.data_ptr(),
                post_p, comb_p, collapsed.data_ptr(),
                D, n_chunks_a, chunk_cols_c_n, rms_eps, hc_eps, sinkhorn_iters, pre_in, pre_out, carry, post_eps,
                transpose_comb, *nrm
            );
        }
        else
            hc_mix_finalize_kernel<H, M_COMB, false, true><<<grid_c, NUM_THREADS, 0, stream>>>(ARGS_C(post_p, comb_p));
        cuda_check(cudaPeekAtLastError());
        return;
    }
    if (nocomb)
    {
        launch_partials(std::integral_constant<int, M_NOCOMB>{});
        cuda_check(cudaPeekAtLastError());
        float* post_p = (float*) post->data_ptr();
        if (half_out)
            hc_mix_finalize_kernel<H, M_NOCOMB, false, true><<<grid_c, NUM_THREADS, 0, stream>>>(ARGS_C(post_p, nullptr));
        else
            hc_mix_finalize_kernel<H, M_NOCOMB, false, false><<<grid_c, NUM_THREADS, 0, stream>>>(ARGS_C(post_p, nullptr));
    }
    else if (!head)
    {
        launch_partials(std::integral_constant<int, M_COMB>{});
        cuda_check(cudaPeekAtLastError());
        float* post_p = (float*) post->data_ptr();
        float* comb_p = (float*) comb->data_ptr();
        if (half_out)
            hc_mix_finalize_kernel<H, M_COMB, false, true><<<grid_c, NUM_THREADS, 0, stream>>>(ARGS_C(post_p, comb_p));
        else
            hc_mix_finalize_kernel<H, M_COMB, false, false><<<grid_c, NUM_THREADS, 0, stream>>>(ARGS_C(post_p, comb_p));
    }
    else
    {
        if constexpr (H == 4)
        {
            launch_partials(std::integral_constant<int, 4>{});
            cuda_check(cudaPeekAtLastError());
            if (half_out)
                hc_mix_finalize_kernel<4, 4, true, true><<<grid_c, NUM_THREADS, 0, stream>>>(ARGS_C(nullptr, nullptr));
            else
                hc_mix_finalize_kernel<4, 4, true, false><<<grid_c, NUM_THREADS, 0, stream>>>(ARGS_C(nullptr, nullptr));
        }
        else
        {
            TORCH_CHECK(false, "hc_head: H = 4 only");
        }
    }
    #undef ARGS_A
    #undef ARGS_C
    cuda_check(cudaPeekAtLastError());
}

static void hc_mix_launch
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    float rms_eps,
    float hc_eps,
    int sinkhorn_iters,
    at::Tensor& partials,
    at::Tensor* post,
    at::Tensor* comb,
    at::Tensor& collapsed,
    Graph* graph,
    const HcPendingApply* pend = nullptr,      // fold a preceding hc_apply on these streams into the partials
    const HcNormArgs* nrm = nullptr,           // fold the following RMSNorm into the finalize
    const float* pre_in = nullptr,             // carried pre weights (see hc_mix_carry)
    float* pre_out = nullptr,
    int carry = 0,
    float post_eps = 0.0f,
    bool transpose_comb = true
)
{
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK(streams.is_contiguous() && fn.is_contiguous(), "hc_mix: contiguous inputs required");
    int R = streams.size(0);
    int H = streams.size(1);
    int D = streams.size(2);
    int row_len = H * D;
    int M = fn.size(0);
    bool head = M == H;
    bool nocomb = M == 2 * H;
    TORCH_CHECK(H == 2 || H == 4, "hc_mix: H = 2 or 4 only");
    TORCH_CHECK(head || nocomb || M == 2 * H + H * H, "hc_mix: fn rows must be H, 2H or 2H + H^2");
    TORCH_CHECK(!nocomb || (!pend && !nrm && !carry), "hc_mix: no folds or carried weights without a comb matrix");
    TORCH_CHECK(fn.size(1) == row_len && D % 4 == 0, "hc_mix: dims");
    bool fn_half = fn.dtype() == at::kHalf;
    if (!fn_half) TORCH_CHECK_DTYPE(fn, kFloat);
    TORCH_CHECK_DTYPE(base, kFloat);
    TORCH_CHECK_DTYPE(scale, kFloat);
    TORCH_CHECK(D > 0, "hc_mix: norm over an empty stream dimension");
    TORCH_CHECK(partials.size(1) > 0, "hc_mix: partials workspace too small");

    bool half_out = collapsed.dtype() == at::kHalf;
    if (pend || nrm) TORCH_CHECK(!head && half_out, "hc_mix: folds are for the half-output mix");
    if (nrm) TORCH_CHECK(D / 4 <= 1024, "hc_mix: folded norm needs D <= 4096");
    if (!R) return;

    int n_chunks_a = partials.size(1);
    int chunk_cols = ((row_len / n_chunks_a + 4 * NUM_THREADS_A - 1) / (4 * NUM_THREADS_A)) * (4 * NUM_THREADS_A);
    n_chunks_a = (row_len + chunk_cols - 1) / chunk_cols;
    TORCH_CHECK(n_chunks_a <= partials.size(1), "hc_mix: partials workspace too small");

    int chunks_c = std::min(32, std::max(1, 256 / R));
    int chunk_cols_c = ((D / chunks_c + 4 * NUM_THREADS - 1) / (4 * NUM_THREADS)) * (4 * NUM_THREADS);
    int n_chunks_c = (D + chunk_cols_c - 1) / chunk_cols_c;

    if (H == 2)
    {
        hc_mix_launch_h<2>(
            streams, fn, base, scale, rms_eps, hc_eps, sinkhorn_iters, partials, post, comb, collapsed,
            stream, head, nocomb, fn_half, half_out, R, D, row_len, n_chunks_a, chunk_cols, n_chunks_c, chunk_cols_c,
            pend, nrm, pre_in, pre_out, carry, post_eps, transpose_comb);
    }
    else
    {
        hc_mix_launch_h<4>(
            streams, fn, base, scale, rms_eps, hc_eps, sinkhorn_iters, partials, post, comb, collapsed,
            stream, head, nocomb, fn_half, half_out, R, D, row_len, n_chunks_a, chunk_cols, n_chunks_c, chunk_cols_c,
            pend, nrm, pre_in, pre_out, carry, post_eps, transpose_comb);
    }
}

int hc_mix_num_chunks(int R, int row_len)
{
    if (row_len <= 0) return 0;
    int chunks_a = std::min(128, std::max(1, 512 / std::max(R, 1)));
    int chunk_cols = ((row_len / chunks_a + 4 * NUM_THREADS_A - 1) / (4 * NUM_THREADS_A)) * (4 * NUM_THREADS_A);
    return (row_len + chunk_cols - 1) / chunk_cols;
}

void hc_mix
(
    const at::Tensor& streams,           // (R, H, D) float
    const at::Tensor& fn,                // (2H + H^2, H * D) float
    const at::Tensor& base,              // (2H + H^2) float
    const at::Tensor& scale,             // (3) float
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,                 // (R, chunks, M + 1) float workspace
    at::Tensor post,                     // (R, H) float out
    at::Tensor comb,                     // (R, H, H) float out
    at::Tensor collapsed,                // (R, D) float or half out
    bool transpose_comb
)
{
    hc_mix_launch
    (
        streams,
        fn,
        base,
        scale,
        (float) rms_eps,
        (float) hc_eps,
        (int) sinkhorn_iters,
        partials,
        &post,
        &comb,
        collapsed,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        0,
        0.0f,
        transpose_comb
    );
}

// hc_mix for a site without a comb matrix: every stream takes post[h] * y in the residual update, and
// post = 2 sigmoid(.) + post_eps
void hc_mix_nocomb
(
    const at::Tensor& streams,           // (R, H, D) float
    const at::Tensor& fn,                // (2H, H * D) float or half
    const at::Tensor& base,              // (2H) float
    const at::Tensor& scale,             // (2) float
    double rms_eps,
    double hc_eps,
    double post_eps,
    at::Tensor partials,                 // (R, chunks, 2H + 1) float workspace
    at::Tensor post,                     // (R, H) float out
    at::Tensor collapsed                 // (R, D) float or half out
)
{
    TORCH_CHECK(streams.dim() == 3 && fn.size(0) == 2 * streams.size(1), "hc_mix_nocomb: fn must have 2H rows");
    TORCH_CHECK(base.numel() == fn.size(0) && scale.numel() >= 2, "hc_mix_nocomb: base and scale shapes");
    TORCH_CHECK(partials.dim() == 3 && partials.size(0) == streams.size(0) && partials.size(2) == fn.size(0) + 1,
                "hc_mix_nocomb: partials shape");
    TORCH_CHECK_DTYPE(post, kFloat);
    TORCH_CHECK(post.is_contiguous() && post.numel() == streams.size(0) * streams.size(1), "hc_mix_nocomb: post shape");
    TORCH_CHECK(collapsed.is_contiguous() && collapsed.numel() == streams.size(0) * streams.size(2),
                "hc_mix_nocomb: collapsed shape");
    hc_mix_launch
    (
        streams,
        fn,
        base,
        scale,
        (float) rms_eps,
        (float) hc_eps,
        0,
        partials,
        &post,
        nullptr,
        collapsed,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        0,
        (float) post_eps
    );
}

// hc_mix for a site with carried pre weights (mHC carry_pre, DeepSeek-V4.1): the collapse uses pre_in, the
// previous site's pre weights, or stream 0 when there is none (the first site), and this site's own pre
// weights are written to pre_out for the next site
void hc_mix_carry
(
    const at::Tensor& streams,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor collapsed,
    const c10::optional<at::Tensor>& pre_in,   // (R, H) float, or none
    at::Tensor pre_out                         // (R, H) float out
)
{
    const int R = streams.size(0);
    const int H = streams.size(1);
    TORCH_CHECK_DTYPE(pre_out, kFloat);
    TORCH_CHECK(pre_out.is_contiguous() && pre_out.numel() == (int64_t) R * H, "hc_mix_carry: pre_out shape");
    const float* pre_in_p = nullptr;
    if (pre_in.has_value())
    {
        TORCH_CHECK_DTYPE(pre_in.value(), kFloat);
        TORCH_CHECK(pre_in->is_contiguous() && pre_in->numel() == (int64_t) R * H, "hc_mix_carry: pre_in shape");
        pre_in_p = (const float*) pre_in->data_ptr();
    }
    hc_mix_launch
    (
        streams, fn, base, scale, (float) rms_eps, (float) hc_eps, (int) sinkhorn_iters,
        partials, &post, &comb, collapsed, nullptr, nullptr, nullptr,
        pre_in_p, (float*) pre_out.data_ptr(), pre_in_p ? 1 : 2
    );
}

// hc_mix with the launch-count folds (hc_fuse.cuh): y / post_a / comb_a describe a pending hc_apply
// on these streams (all or none), run inside the partials kernel; norm_y receives the RMSNorm of the collapsed
// output, run inside the finalize (norm_w may be none for an unweighted norm). collapsed is always written
void hc_mix_fused
(
    at::Tensor x,                        // (R, H, D) float, updated in place by the pending apply
    const c10::optional<at::Tensor>& y,
    const c10::optional<at::Tensor>& post_a,
    const c10::optional<at::Tensor>& comb_a,
    const at::Tensor& fn,
    const at::Tensor& base,
    const at::Tensor& scale,
    double rms_eps,
    double hc_eps,
    int64_t sinkhorn_iters,
    at::Tensor partials,
    at::Tensor post,
    at::Tensor comb,
    at::Tensor collapsed,
    const c10::optional<at::Tensor>& norm_w,
    const c10::optional<at::Tensor>& norm_y,
    double norm_eps,
    double norm_bias,
    double norm_scale,
    bool transpose_comb
)
{
    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK(x.dim() == 3 && (x.size(1) == 2 || x.size(1) == 4) && x.is_contiguous(),
                "hc_mix_fused: x must be (R, 2|4, D) contiguous");
    const int R = x.size(0);
    const int H = x.size(1);
    const int D = x.size(2);

    HcPendingApply pend {};
    const HcPendingApply* pend_p = nullptr;
    if (y.has_value())
    {
        TORCH_CHECK(post_a.has_value() && comb_a.has_value(), "hc_mix_fused: a pending apply needs y, post and comb");
        TORCH_CHECK_DTYPE(post_a.value(), kFloat);
        TORCH_CHECK_DTYPE(comb_a.value(), kFloat);
        TORCH_CHECK(y->is_contiguous() && post_a->is_contiguous() && comb_a->is_contiguous(), "hc_mix_fused: contiguous inputs required");
        TORCH_CHECK(y->size(0) == R && y->size(-1) == D && y->numel() == (int64_t) R * D &&
                    post_a->size(0) == R && post_a->numel() == (int64_t) R * H &&
                    comb_a->size(0) == R && comb_a->numel() == (int64_t) R * H * H, "hc_mix_fused: shapes");
        const bool y_half = y->dtype() == at::kHalf;
        if (!y_half) TORCH_CHECK_DTYPE(y.value(), kFloat);
        pend = { y->data_ptr(), y_half, (const float*) post_a->data_ptr(), (const float*) comb_a->data_ptr() };
        pend_p = &pend;
    }

    HcNormArgs nrm {};
    const HcNormArgs* nrm_p = nullptr;
    if (norm_y.has_value())
    {
        TORCH_CHECK_DTYPE(norm_y.value(), kHalf);
        TORCH_CHECK(norm_y->is_contiguous() && norm_y->numel() == (int64_t) R * D, "hc_mix_fused: norm_y shape");
        bool w_bf16 = false;
        const void* w = nullptr;
        if (norm_w.has_value())
        {
            TORCH_CHECK(norm_w->numel() == D && norm_w->is_contiguous(), "hc_mix_fused: norm weight shape");
            w_bf16 = norm_w->dtype() == at::kBFloat16;
            if (!w_bf16) TORCH_CHECK_DTYPE(norm_w.value(), kHalf);
            w = norm_w->data_ptr();
        }
        nrm = { w, w_bf16, (half*) norm_y->data_ptr(), (float) norm_eps, (float) norm_bias, (float) norm_scale };
        nrm_p = &nrm;
    }

    hc_mix_launch(x, fn, base, scale, (float) rms_eps, (float) hc_eps, (int) sinkhorn_iters,
                  partials, &post, &comb, collapsed, nullptr, pend_p, nrm_p, nullptr, nullptr, 0, 0.0f, transpose_comb);
}

void hc_head
(
    const at::Tensor& streams,           // (R, H, D) float
    const at::Tensor& fn,                // (H, H * D) float
    const at::Tensor& base,              // (H) float
    const at::Tensor& scale,             // (1) float
    double rms_eps,
    double hc_eps,
    at::Tensor partials,                 // (R, chunks, H + 1) float workspace
    at::Tensor collapsed                 // (R, D) float or half out
)
{
    hc_mix_launch
    (
        streams,
        fn,
        base,
        scale,
        (float) rms_eps,
        (float) hc_eps,
        0,
        partials,
        nullptr,
        nullptr,
        collapsed,
        nullptr
    );
}

void hc_apply
(
    at::Tensor x,                        // (R, H, D) float, updated IN PLACE
    const at::Tensor& y,                 // (R, D) float or half
    const at::Tensor& post,              // (R, H) float
    const c10::optional<at::Tensor>& comb,  // (R, H, H) float, or none (x[h] += post[h] * y)
    const c10::optional<at::Tensor>& wn,    // (H * D) half: next site's norm weight, with xw
    c10::optional<at::Tensor> xw         // (R, H, D) float out: updated x * wn, or none
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK_DTYPE(post, kFloat);
    TORCH_CHECK_FLOAT_HALF(y);
    TORCH_CHECK_DIM(x, 3);
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && post.is_contiguous(), "hc_apply: contiguous inputs required");
    int R = x.size(0);
    int H = x.size(1);
    int D = x.size(2);
    TORCH_CHECK(H == 2 || H == 4, "hc_apply: H = 2 or 4 only");
    TORCH_CHECK(D % 4 == 0, "hc_apply: dims");
    TORCH_CHECK(y.size(0) == R && y.size(-1) == D && y.numel() == (int64_t) R * D, "hc_apply: y shape");
    TORCH_CHECK(post.size(0) == R && post.numel() == (int64_t) R * H, "hc_apply: gate shapes");
    const float* comb_p = nullptr;
    if (comb)
    {
        TORCH_CHECK_DTYPE(comb.value(), kFloat);
        TORCH_CHECK(comb.value().is_contiguous() && comb.value().size(0) == R && comb.value().numel() == (int64_t) R * H * H,
                    "hc_apply: comb shape");
        comb_p = (const float*) comb.value().data_ptr();
    }
    const half* wn_p = nullptr;
    float* xw_p = nullptr;
    if (xw)
    {
        TORCH_CHECK(wn, "hc_apply: xw needs wn");
        TORCH_CHECK_DTYPE(wn.value(), kHalf);
        TORCH_CHECK_DTYPE(xw.value(), kFloat);
        TORCH_CHECK(wn.value().is_contiguous() && wn.value().numel() == H * D, "hc_apply: wn shape");
        TORCH_CHECK(xw.value().is_contiguous() && xw.value().sizes() == x.sizes(), "hc_apply: xw shape");
        wn_p = (const half*) wn.value().data_ptr();
        xw_p = (float*) xw.value().data_ptr();
    }
    TORCH_CHECK(!(comb_p && xw_p), "hc_apply: xw is for the comb-less (GatedResidual) form");
    if (!R || !D) return;

    int chunks_c = std::min(32, std::max(1, 256 / R));
    int chunk_cols = ((D / chunks_c + 4 * NUM_THREADS - 1)
                      / (4 * NUM_THREADS)) * (4 * NUM_THREADS);
    int n_chunks = (D + chunk_cols - 1) / chunk_cols;

    dim3 grid(n_chunks, R);
    #define ARGS(Y_T) \
        (float*) x.data_ptr(), (const Y_T*) y.data_ptr(), \
        (const float*) post.data_ptr(), comb_p, wn_p, xw_p, D, chunk_cols
    #define LAUNCH(H_, Y_T) \
        if (comb_p)      hc_apply_kernel<H_, Y_T, true, false><<<grid, NUM_THREADS, 0, stream>>>(ARGS(Y_T)); \
        else if (xw_p)   hc_apply_kernel<H_, Y_T, false, true><<<grid, NUM_THREADS, 0, stream>>>(ARGS(Y_T)); \
        else           { hc_apply_kernel<H_, Y_T, false, false><<<grid, NUM_THREADS, 0, stream>>>(ARGS(Y_T)); }
    if (H == 2)
    {
        if (y.dtype() == at::kHalf) { LAUNCH(2, half) }
        else                        { LAUNCH(2, float) }
    }
    else
    {
        if (y.dtype() == at::kHalf) { LAUNCH(4, half) }
        else                        { LAUNCH(4, float) }
    }
    #undef LAUNCH
    #undef ARGS
    cuda_check(cudaPeekAtLastError());
}

#if defined(USE_ROCM)
    #include "rocm/gr_dots_rdna.cuh"
#endif

void gr_mix
(
    at::Tensor streams,                  // (R, H, D) float (updated in place when y_prev/post_prev given)
    const c10::optional<at::Tensor>& wstreams,   // (R, H, D) float: streams * w (from hc_apply), or none
    const at::Tensor& fn,                // (M, H * D) half: cat(down, inject)
    const at::Tensor& upt,               // (H, D / 4, LR, 4) half: up repacked lane-contiguous
    const at::Tensor& w,                 // (H * D) half norm weight (incl +1)
    double rms_eps,
    at::Tensor dots,                     // (R, M + 1, H) float workspace
    c10::optional<at::Tensor> post,      // (R, H) float out, or none (final-mixer form)
    at::Tensor mixed,                    // (R, D) half or float out
    const c10::optional<at::Tensor>& y_prev,     // (R, D) float or half: deferred hc_apply y, or none
    const c10::optional<at::Tensor>& post_prev   // (R, H) float: deferred hc_apply post, or none
)
{
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK_DTYPE(fn, kHalf);
    TORCH_CHECK_DTYPE(upt, kHalf);
    TORCH_CHECK_DTYPE(w, kHalf);
    TORCH_CHECK_DTYPE(dots, kFloat);
    TORCH_CHECK(streams.is_contiguous() && fn.is_contiguous() && upt.is_contiguous() &&
                w.is_contiguous() && dots.is_contiguous(), "gr_mix: contiguous inputs required");
    int R = streams.size(0);
    int H = streams.size(1);
    int D = streams.size(2);
    int M = fn.size(0);
    TORCH_CHECK(upt.dim() == 4 && upt.size(0) == H && upt.size(1) == D / 4 && upt.size(3) == 4,
                "gr_mix: upt must be the (H, D / 4, LR, 4) repacked layout");
    int LR = upt.size(2);
    TORCH_CHECK(H == 4, "gr_mix: H = 4 only");
    TORCH_CHECK(D % 8 == 0, "gr_mix: dims");
    TORCH_CHECK(M == LR + (post ? H : 0), "gr_mix: fn rows must be LR (+ H with post)");
    TORCH_CHECK(fn.size(1) == H * D && w.numel() == H * D, "gr_mix: dims");
    TORCH_CHECK(dots.size(0) == R && dots.size(1) == M + 1 && dots.size(2) == H, "gr_mix: dots shape");
    TORCH_CHECK(y_prev.has_value() == post_prev.has_value(), "gr_mix: y_prev and post_prev must be passed together");
    TORCH_CHECK(!(wstreams && y_prev), "gr_mix: wstreams cannot be combined with folded y_prev");
    const float* ws_p = nullptr;
    if (wstreams)
    {
        TORCH_CHECK_DTYPE(wstreams.value(), kFloat);
        TORCH_CHECK(wstreams.value().is_contiguous() && wstreams.value().sizes() == streams.sizes(), "gr_mix: wstreams shape");
        ws_p = (const float*) wstreams.value().data_ptr();
    }
    const void* yp_p = nullptr;
    const float* pp_p = nullptr;
    bool yp_half = false;
    if (y_prev)
    {
        TORCH_CHECK_FLOAT_HALF(y_prev.value());
        TORCH_CHECK_DTYPE(post_prev.value(), kFloat);
        TORCH_CHECK(y_prev->is_contiguous() && post_prev->is_contiguous(), "gr_mix: contiguous y_prev/post_prev required");
        TORCH_CHECK(y_prev->size(0) == R && y_prev->size(-1) == D && y_prev->numel() == (int64_t) R * D, "gr_mix: y_prev shape");
        TORCH_CHECK(post_prev->size(0) == R && post_prev->numel() == (int64_t) R * H, "gr_mix: post_prev shape");
        TORCH_CHECK(!post || post->data_ptr() != post_prev->data_ptr(), "gr_mix: post and post_prev must not alias");
        TORCH_CHECK(mixed.data_ptr() != y_prev->data_ptr(), "gr_mix: mixed and y_prev must not alias");
        yp_p = y_prev->data_ptr();
        pp_p = (const float*) post_prev->data_ptr();
        yp_half = y_prev->dtype() == at::kHalf;
    }
    TORCH_CHECK(D > 0, "gr_mix: norm over an empty stream dimension");
    if (!R) return;
    const half* w_p = (const half*) w.data_ptr();

    const size_t smem_dec = (size_t) (R * LR + R * 4) * sizeof(float);
    const bool fast = R <= GR_DECODE_MAX_R && LR > 0 && (LR % 2 == 0) && smem_dec <= 48 * 1024;
    const bool fold_fast = fast && yp_p != nullptr;
    if (yp_p != nullptr && !fold_fast)
    {
        // Flush deferred apply on paths that don't fuse it (ROCm, R > GR_DECODE_MAX_R, LR == 0, odd LR, >48 KB smem)
        hc_apply(streams, y_prev.value(), post_prev.value(), c10::nullopt, c10::nullopt, c10::nullopt);
        yp_p = nullptr;
        pp_p = nullptr;
    }

    if (fast)
    {
        float* s_p = (float*) streams.data_ptr();
        const half* fn_p = (const half*) fn.data_ptr();
        const half* up_p = (const half*) upt.data_ptr();
        float* dots_p = (float*) dots.data_ptr();
        float* post_p = post ? (float*) post.value().data_ptr() : nullptr;
        void* mix_p = mixed.data_ptr();
        const bool hout = mixed.dtype() == at::kHalf;

        const size_t smem_mma = (size_t) R * (LR + 8) * sizeof(half);
        if (R >= gr_decode_mma_min_r(streams.device().index()) && (D % 64 == 0) && (LR % 16 == 0) && smem_mma <= 32 * 1024)
        {
            half* norm_p = gr_get_norm_buf(streams.device().index(), (size_t) R * 4 * D);
            dim3 grid_n(4, R);
            if (fold_fast)
            {
                if (yp_half)
                    gr_norm_decode_kernel<4, false, true, half><<<grid_n, 256, 0, stream>>>
                        (s_p, nullptr, w_p, (const half*) yp_p, pp_p, norm_p, D, (float) rms_eps);
                else
                    gr_norm_decode_kernel<4, false, true, float><<<grid_n, 256, 0, stream>>>
                        (s_p, nullptr, w_p, (const float*) yp_p, pp_p, norm_p, D, (float) rms_eps);
            }
            else if (ws_p)
            {
                gr_norm_decode_kernel<4, true, false, float><<<grid_n, 256, 0, stream>>>
                    (s_p, ws_p, w_p, nullptr, nullptr, norm_p, D, (float) rms_eps);
            }
            else
            {
                gr_norm_decode_kernel<4, false, false, float><<<grid_n, 256, 0, stream>>>
                    (s_p, nullptr, w_p, nullptr, nullptr, norm_p, D, (float) rms_eps);
            }
            cuda_check(cudaPeekAtLastError());

#if !defined(USE_ROCM)
            const int grid_dm = ((M + 7) / 8) * 4;
            gr_dots_decode_mma_kernel<4, 8><<<grid_dm, 256, 0, stream>>>
                (norm_p, fn_p, dots_p, M, D, R);
            cuda_check(cudaPeekAtLastError());

            const int grid_fm = D / 16;
            if (hout)
                gr_finalize_decode_mma_kernel<4, true><<<grid_fm, 256, smem_mma, stream>>>
                    (norm_p, dots_p, up_p, post_p, mix_p, D, LR, R);
            else
                gr_finalize_decode_mma_kernel<4, false><<<grid_fm, 256, smem_mma, stream>>>
                    (norm_p, dots_p, up_p, post_p, mix_p, D, LR, R);
#else
            const int grid_dm = ((M + 15) / 16) * 4;
            gr_dots_decode_wmma_kernel<4, 8><<<grid_dm, 256, 0, stream>>>
                (norm_p, fn_p, dots_p, M, D, R);
            cuda_check(cudaPeekAtLastError());

            const int grid_fm = D / 16;
            if (hout)
                gr_finalize_decode_wmma_kernel<4, true, 2><<<grid_fm, 256, smem_mma, stream>>>
                    (norm_p, dots_p, up_p, post_p, mix_p, D, LR, R);
            else
                gr_finalize_decode_wmma_kernel<4, false, 2><<<grid_fm, 256, smem_mma, stream>>>
                    (norm_p, dots_p, up_p, post_p, mix_p, D, LR, R);
#endif
            cuda_check(cudaPeekAtLastError());
            return;
        }

        const int grid_a = M * 4 + 4;
        const int grid_a_tiled = ((M + GR_DECODE_TILED_JB - 1) / GR_DECODE_TILED_JB) * 4 + 4;
        const int grid_c = D / 4;

        if (fold_fast)
        {
#if defined(USE_ROCM)
            // On ROCm, JB=4 tiled dots cuts redundant stream/y_prev/wn loads and fold ALU by 4x even at R=1
            // with bit-identical per-row accumulation order (0.0 max diff vs gr_dots_decode_kernel)
            #define GR_LAUNCH_DOTS_1_FOLD(Y_T) \
                gr_dots_decode_tiled_kernel<4, GR_DECODE_THREADS_A, GR_DECODE_TILED_JB, 1, false, true, Y_T><<<grid_a_tiled, GR_DECODE_THREADS_A, 0, stream>>> \
                    (s_p, nullptr, fn_p, w_p, (const Y_T*) yp_p, pp_p, dots_p, M, D, R)
#else
            #define GR_LAUNCH_DOTS_1_FOLD(Y_T) \
                gr_dots_decode_kernel<4, GR_DECODE_THREADS_A, GR_DECODE_UNROLL, 1, false, true, Y_T><<<grid_a, GR_DECODE_THREADS_A, 0, stream>>> \
                    (s_p, nullptr, fn_p, w_p, (const Y_T*) yp_p, pp_p, dots_p, M, D, R)
#endif
            #define LAUNCH_FOLD_1(Y_T) \
                GR_LAUNCH_DOTS_1_FOLD(Y_T); \
                cuda_check(cudaPeekAtLastError()); \
                if (hout) gr_finalize_decode_kernel<4, GR_DECODE_UNROLL, 1, true, true, Y_T><<<grid_c, 128, smem_dec, stream>>> \
                    (s_p, (const Y_T*) yp_p, pp_p, dots_p, up_p, w_p, post_p, mix_p, D, LR, R, (float) rms_eps); \
                else      gr_finalize_decode_kernel<4, GR_DECODE_UNROLL, 1, false, true, Y_T><<<grid_c, 128, smem_dec, stream>>> \
                    (s_p, (const Y_T*) yp_p, pp_p, dots_p, up_p, w_p, post_p, mix_p, D, LR, R, (float) rms_eps);

            #define LAUNCH_FOLD_TILED(RB_, Y_T) \
                gr_dots_decode_tiled_kernel<4, GR_DECODE_TILED_THREADS_A, GR_DECODE_TILED_JB, RB_, false, true, Y_T><<<grid_a_tiled, GR_DECODE_TILED_THREADS_A, 0, stream>>> \
                    (s_p, nullptr, fn_p, w_p, (const Y_T*) yp_p, pp_p, dots_p, M, D, R); \
                cuda_check(cudaPeekAtLastError()); \
                if (hout) gr_finalize_decode_kernel<4, GR_DECODE_UNROLL, RB_, true, true, Y_T><<<grid_c, 128, smem_dec, stream>>> \
                    (s_p, (const Y_T*) yp_p, pp_p, dots_p, up_p, w_p, post_p, mix_p, D, LR, R, (float) rms_eps); \
                else      gr_finalize_decode_kernel<4, GR_DECODE_UNROLL, RB_, false, true, Y_T><<<grid_c, 128, smem_dec, stream>>> \
                    (s_p, (const Y_T*) yp_p, pp_p, dots_p, up_p, w_p, post_p, mix_p, D, LR, R, (float) rms_eps);

            if (R == 1)      { if (yp_half) { LAUNCH_FOLD_1(half) }          else { LAUNCH_FOLD_1(float) } }
            else if (R == 2) { if (yp_half) { LAUNCH_FOLD_TILED(2, half) }   else { LAUNCH_FOLD_TILED(2, float) } }
            else if (R <= 4) { if (yp_half) { LAUNCH_FOLD_TILED(4, half) }   else { LAUNCH_FOLD_TILED(4, float) } }
            else             { if (yp_half) { LAUNCH_FOLD_TILED(8, half) }   else { LAUNCH_FOLD_TILED(8, float) } }
            #undef GR_LAUNCH_DOTS_1_FOLD
            #undef LAUNCH_FOLD_1
            #undef LAUNCH_FOLD_TILED
        }
        else
        {
#if defined(USE_ROCM)
            #define GR_LAUNCH_DOTS_1_DEC() \
                if (ws_p) gr_dots_decode_tiled_kernel<4, GR_DECODE_THREADS_A, GR_DECODE_TILED_JB, 1, true, false, float><<<grid_a_tiled, GR_DECODE_THREADS_A, 0, stream>>> \
                    (s_p, ws_p, fn_p, w_p, nullptr, nullptr, dots_p, M, D, R); \
                else      gr_dots_decode_tiled_kernel<4, GR_DECODE_THREADS_A, GR_DECODE_TILED_JB, 1, false, false, float><<<grid_a_tiled, GR_DECODE_THREADS_A, 0, stream>>> \
                    (s_p, nullptr, fn_p, w_p, nullptr, nullptr, dots_p, M, D, R)
#else
            #define GR_LAUNCH_DOTS_1_DEC() \
                if (ws_p) gr_dots_decode_kernel<4, GR_DECODE_THREADS_A, GR_DECODE_UNROLL, 1, true, false, float><<<grid_a, GR_DECODE_THREADS_A, 0, stream>>> \
                    (s_p, ws_p, fn_p, w_p, nullptr, nullptr, dots_p, M, D, R); \
                else      gr_dots_decode_kernel<4, GR_DECODE_THREADS_A, GR_DECODE_UNROLL, 1, false, false, float><<<grid_a, GR_DECODE_THREADS_A, 0, stream>>> \
                    (s_p, nullptr, fn_p, w_p, nullptr, nullptr, dots_p, M, D, R)
#endif
            #define LAUNCH_DEC_1() \
                GR_LAUNCH_DOTS_1_DEC(); \
                cuda_check(cudaPeekAtLastError()); \
                if (hout) gr_finalize_decode_kernel<4, GR_DECODE_UNROLL, 1, true, false, float><<<grid_c, 128, smem_dec, stream>>> \
                    (s_p, nullptr, nullptr, dots_p, up_p, w_p, post_p, mix_p, D, LR, R, (float) rms_eps); \
                else      gr_finalize_decode_kernel<4, GR_DECODE_UNROLL, 1, false, false, float><<<grid_c, 128, smem_dec, stream>>> \
                    (s_p, nullptr, nullptr, dots_p, up_p, w_p, post_p, mix_p, D, LR, R, (float) rms_eps);

            #define LAUNCH_DEC_TILED(RB_) \
                if (ws_p) gr_dots_decode_tiled_kernel<4, GR_DECODE_TILED_THREADS_A, GR_DECODE_TILED_JB, RB_, true, false, float><<<grid_a_tiled, GR_DECODE_TILED_THREADS_A, 0, stream>>> \
                    (s_p, ws_p, fn_p, w_p, nullptr, nullptr, dots_p, M, D, R); \
                else      gr_dots_decode_tiled_kernel<4, GR_DECODE_TILED_THREADS_A, GR_DECODE_TILED_JB, RB_, false, false, float><<<grid_a_tiled, GR_DECODE_TILED_THREADS_A, 0, stream>>> \
                    (s_p, nullptr, fn_p, w_p, nullptr, nullptr, dots_p, M, D, R); \
                cuda_check(cudaPeekAtLastError()); \
                if (hout) gr_finalize_decode_kernel<4, GR_DECODE_UNROLL, RB_, true, false, float><<<grid_c, 128, smem_dec, stream>>> \
                    (s_p, nullptr, nullptr, dots_p, up_p, w_p, post_p, mix_p, D, LR, R, (float) rms_eps); \
                else      gr_finalize_decode_kernel<4, GR_DECODE_UNROLL, RB_, false, false, float><<<grid_c, 128, smem_dec, stream>>> \
                    (s_p, nullptr, nullptr, dots_p, up_p, w_p, post_p, mix_p, D, LR, R, (float) rms_eps);

            if (R == 1)      { LAUNCH_DEC_1() }
            else if (R == 2) { LAUNCH_DEC_TILED(2) }
            else if (R <= 4) { LAUNCH_DEC_TILED(4) }
            else             { LAUNCH_DEC_TILED(8) }
            #undef GR_LAUNCH_DOTS_1_DEC
            #undef LAUNCH_DEC_1
            #undef LAUNCH_DEC_TILED
        }
        cuda_check(cudaPeekAtLastError());
        return;
    }

    dim3 grid_a(M + 1, R);
    #define DOTS_ARGS (const float*) streams.data_ptr(), ws_p, (const half*) fn.data_ptr(), w_p, (float*) dots.data_ptr(), M, D
#if defined(USE_ROCM)
    if (gr_dots_rows_try((const float*) streams.data_ptr(), ws_p, (const half*) fn.data_ptr(), w_p, (float*) dots.data_ptr(), M, D, R, stream)) {}
    else
#endif
    if (ws_p) gr_dots_kernel<4, true><<<grid_a, GR_THREADS_A, 0, stream>>>(DOTS_ARGS);
    else    { gr_dots_kernel<4, false><<<grid_a, GR_THREADS_A, 0, stream>>>(DOTS_ARGS); }
    #undef DOTS_ARGS
    cuda_check(cudaPeekAtLastError());

    // Phase C is warp-per-column-quad: chunk at warp granularity (4 * NUM_THREADS / 32
    // columns) so small R still fills the device
    const int gran = 4 * (NUM_THREADS / 32);
    int chunks_c = std::max(1, std::min((D + gran - 1) / gran, 512 / R));
    int chunk_cols = ((D / chunks_c + gran - 1) / gran) * gran;
    int n_chunks = (D + chunk_cols - 1) / chunk_cols;
    dim3 grid_c(n_chunks, R);
    int smem = LR * sizeof(float);
    float* post_p = post ? (float*) post.value().data_ptr() : nullptr;
    #define ARGS \
        (const float*) streams.data_ptr(), (const float*) dots.data_ptr(), \
        (const half*) upt.data_ptr(), (const half*) w.data_ptr(), \
        post_p, mixed.data_ptr(), D, LR, chunk_cols, (float) rms_eps
    if (mixed.dtype() == at::kHalf)
        gr_finalize_kernel<4, true><<<grid_c, NUM_THREADS, smem, stream>>>(ARGS);
    else
        gr_finalize_kernel<4, false><<<grid_c, NUM_THREADS, smem, stream>>>(ARGS);
    #undef ARGS
    cuda_check(cudaPeekAtLastError());
}

// ----------------------------------------------------------------------------
// Direct-upx FP16 Tensor-Core GatedResidual mix for sm_80+ (R = 9..256)
// Eliminates Triton 8-block SM underutilization and per-call upx_h transpose.
// ----------------------------------------------------------------------------

#if !defined(USE_ROCM)

template <bool HAS_APPLY, bool Y_F32>
__global__ void __launch_bounds__(256)
gr_mix_norm_apply_kernel(
    float* __restrict__ s3,
    const void* __restrict__ y_prev,
    const float* __restrict__ post_prev,
    const half* __restrict__ w_h,
    half* __restrict__ xw_out,
    const int R,
    const int H,
    const int D,
    const float eps
)
{
    const int bid = blockIdx.x;
    const int r = bid / H;
    const int h = bid - r * H;
    if (r >= R) return;

    const int tid = threadIdx.x;
    const int n_vec = D >> 2;
    float* s_row = s3 + (int64_t)bid * D;
    const half* w_row = w_h + (int64_t)h * D;
    half* xw_row = xw_out + (int64_t)bid * D;
    const float p_prev = HAS_APPLY ? post_prev[bid] : 0.0f;

    float4 reg[4];
    float ss = 0.0f;
    const bool fits_reg = (n_vec <= 1024);

    if (fits_reg) {
        int iter = 0;
        for (int v = tid; v < n_vec; v += 256, ++iter) {
            float4 sv = *reinterpret_cast<const float4*>(s_row + (v << 2));
            if constexpr (HAS_APPLY) {
                float4 yv;
                if constexpr (Y_F32) {
                    yv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(y_prev) + (int64_t)r * D + (v << 2));
                } else {
                    const half* yp = reinterpret_cast<const half*>(y_prev) + (int64_t)r * D + (v << 2);
                    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(yp));
                    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(yp + 2));
                    yv = make_float4(f01.x, f01.y, f23.x, f23.y);
                }
                sv.x += p_prev * yv.x;
                sv.y += p_prev * yv.y;
                sv.z += p_prev * yv.z;
                sv.w += p_prev * yv.w;
                *reinterpret_cast<float4*>(s_row + (v << 2)) = sv;
            }
            reg[iter] = sv;
            ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
        }
    } else {
        for (int v = tid; v < n_vec; v += 256) {
            float4 sv = *reinterpret_cast<const float4*>(s_row + (v << 2));
            if constexpr (HAS_APPLY) {
                float4 yv;
                if constexpr (Y_F32) {
                    yv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(y_prev) + (int64_t)r * D + (v << 2));
                } else {
                    const half* yp = reinterpret_cast<const half*>(y_prev) + (int64_t)r * D + (v << 2);
                    float2 f01 = __half22float2(*reinterpret_cast<const half2*>(yp));
                    float2 f23 = __half22float2(*reinterpret_cast<const half2*>(yp + 2));
                    yv = make_float4(f01.x, f01.y, f23.x, f23.y);
                }
                sv.x += p_prev * yv.x;
                sv.y += p_prev * yv.y;
                sv.z += p_prev * yv.z;
                sv.w += p_prev * yv.w;
                *reinterpret_cast<float4*>(s_row + (v << 2)) = sv;
            }
            ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
        }
    }

    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    __shared__ float smem_ss[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem_ss[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = smem_ss[0] + smem_ss[1] + smem_ss[2] + smem_ss[3]
                  + smem_ss[4] + smem_ss[5] + smem_ss[6] + smem_ss[7];
        smem_ss[0] = rsqrtf(tot / (float)D + eps) / (float)H;
    }
    __syncthreads();
    const float scale = smem_ss[0];

    if (fits_reg) {
        int iter = 0;
        for (int v = tid; v < n_vec; v += 256, ++iter) {
            float4 sv = reg[iter];
            const half* wp = w_row + (v << 2);
            float2 w01 = __half22float2(*reinterpret_cast<const half2*>(wp));
            float2 w23 = __half22float2(*reinterpret_cast<const half2*>(wp + 2));
            half* dst = xw_row + (v << 2);
            *reinterpret_cast<half2*>(dst)     = __floats2half2_rn(sv.x * scale * w01.x, sv.y * scale * w01.y);
            *reinterpret_cast<half2*>(dst + 2) = __floats2half2_rn(sv.z * scale * w23.x, sv.w * scale * w23.y);
        }
    } else {
        for (int v = tid; v < n_vec; v += 256) {
            float4 sv = *reinterpret_cast<const float4*>(s_row + (v << 2));
            const half* wp = w_row + (v << 2);
            float2 w01 = __half22float2(*reinterpret_cast<const half2*>(wp));
            float2 w23 = __half22float2(*reinterpret_cast<const half2*>(wp + 2));
            half* dst = xw_row + (v << 2);
            *reinterpret_cast<half2*>(dst)     = __floats2half2_rn(sv.x * scale * w01.x, sv.y * scale * w01.y);
            *reinterpret_cast<half2*>(dst + 2) = __floats2half2_rn(sv.z * scale * w23.x, sv.w * scale * w23.y);
        }
    }
}

__global__ void __launch_bounds__(256)
gr_mix_silu_post_kernel(
    const half* __restrict__ dm,
    half* __restrict__ t_out,
    float* __restrict__ post_out,
    const int R,
    const int M,
    const int RANK,
    const int H
)
{
    const int r = blockIdx.x;
    if (r >= R) return;
    const half* dm_row = dm + (int64_t)r * M;
    half* t_row = t_out + (int64_t)r * RANK;
    for (int k = threadIdx.x; k < RANK; k += blockDim.x) {
        float v = __half2float(dm_row[k]);
        t_row[k] = __float2half(v / (1.0f + __expf(-v)));
    }
    if (post_out != nullptr && threadIdx.x < H) {
        float v = __half2float(dm_row[RANK + threadIdx.x]);
        post_out[r * H + threadIdx.x] = 2.0f / (1.0f + __expf(-v));
    }
}

__device__ __forceinline__ void gr_mma_m16n8k16_f16(
    float d[4], const uint32_t a[4], const uint32_t b[2]
)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
#endif
}

__global__ void __launch_bounds__(128)
gr_mix_gate_upx_kernel(
    const half* __restrict__ t_in,
    const half* __restrict__ upx_h,
    const half* __restrict__ xw_in,
    half* __restrict__ mixed_out,
    const int R,
    const int H,
    const int D,
    const int RANK
)
{
    extern __shared__ half smem_raw[];
    half* smem_A = smem_raw;
    half* smem_B = smem_raw + 16 * RANK;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_g = lane_id & 3;

    const int r_base = blockIdx.y * 16;
    const int d_warp = blockIdx.x * 32 + warp_id * 8;
    const int dg0 = d_warp >> 2;
    const int n_dg = D >> 2;

    const int total_v8 = (16 * RANK) >> 3;
    for (int idx = tid; idx < total_v8; idx += 128) {
        int elem = idx << 3;
        int lr = elem / RANK;
        int lk = elem - lr * RANK;
        int gr = r_base + lr;
        uint4 v = (gr < R) ? *reinterpret_cast<const uint4*>(t_in + (int64_t)gr * RANK + lk) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(smem_A + elem) = v;
    }
    __syncthreads();

    float out0 = 0.0f, out1 = 0.0f, out2 = 0.0f, out3 = 0.0f;
    const int gr0 = r_base + group_id;
    const int gr1 = gr0 + 8;
    const int gd0 = d_warp + 2 * tid_in_g;

    const int sub_dg = lane_id >> 4;
    const int dk = lane_id & 15;
    half* my_B = smem_B + warp_id * 128;

    for (int h = 0; h < H; ++h) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const half* upx_dg = upx_h + (((int64_t)h * n_dg + (dg0 + sub_dg)) * RANK) * 4;

        for (int k0 = 0; k0 < RANK; k0 += 16) {
            uint64_t raw = *reinterpret_cast<const uint64_t*>(upx_dg + (int64_t)(k0 + dk) * 4);
            const half* hp = reinterpret_cast<const half*>(&raw);
            int n_base = sub_dg * 4;
            my_B[(n_base + 0) * 16 + dk] = hp[0];
            my_B[(n_base + 1) * 16 + dk] = hp[1];
            my_B[(n_base + 2) * 16 + dk] = hp[2];
            my_B[(n_base + 3) * 16 + dk] = hp[3];
            __syncwarp();

            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(smem_A + group_id * RANK + k0 + 2 * tid_in_g);
            a[1] = *reinterpret_cast<const uint32_t*>(smem_A + (group_id + 8) * RANK + k0 + 2 * tid_in_g);
            a[2] = *reinterpret_cast<const uint32_t*>(smem_A + group_id * RANK + k0 + 2 * tid_in_g + 8);
            a[3] = *reinterpret_cast<const uint32_t*>(smem_A + (group_id + 8) * RANK + k0 + 2 * tid_in_g + 8);

            uint32_t b[2];
            b[0] = *reinterpret_cast<const uint32_t*>(my_B + group_id * 16 + 2 * tid_in_g);
            b[1] = *reinterpret_cast<const uint32_t*>(my_B + group_id * 16 + 2 * tid_in_g + 8);

            gr_mma_m16n8k16_f16(acc, a, b);
            __syncwarp();
        }

        if (gr0 < R) {
            float2 x01 = __half22float2(*reinterpret_cast<const half2*>(xw_in + ((int64_t)gr0 * H + h) * D + gd0));
            out0 += (1.0f / (1.0f + __expf(-acc[0]))) * x01.x;
            out1 += (1.0f / (1.0f + __expf(-acc[1]))) * x01.y;
        }
        if (gr1 < R) {
            float2 x23 = __half22float2(*reinterpret_cast<const half2*>(xw_in + ((int64_t)gr1 * H + h) * D + gd0));
            out2 += (1.0f / (1.0f + __expf(-acc[2]))) * x23.x;
            out3 += (1.0f / (1.0f + __expf(-acc[3]))) * x23.y;
        }
    }

    if (gr0 < R) {
        *reinterpret_cast<half2*>(mixed_out + (int64_t)gr0 * D + gd0) = __floats2half2_rn(out0, out1);
    }
    if (gr1 < R) {
        *reinterpret_cast<half2*>(mixed_out + (int64_t)gr1 * D + gd0) = __floats2half2_rn(out2, out3);
    }
}

void gr_mix_norm_apply(
    at::Tensor s3,
    const c10::optional<at::Tensor>& y_prev,
    const c10::optional<at::Tensor>& post_prev,
    const at::Tensor& w_h,
    at::Tensor xw_out,
    double eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(s3.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    int R = (int)s3.size(0);
    int H = (int)s3.size(1);
    int D = (int)s3.size(2);
    int blocks = R * H;
    if (blocks == 0) return;
    TORCH_CHECK((D & 3) == 0, "gr_mix_norm_apply: D must be a multiple of 4");
    bool has_apply = y_prev.has_value() && y_prev->defined();
    TORCH_CHECK(has_apply == (post_prev.has_value() && post_prev->defined()), "gr_mix_norm_apply: y_prev/post_prev mismatch");
    const half* wp = (const half*)w_h.data_ptr();
    half* xwp = (half*)xw_out.data_ptr();
    if (!has_apply) {
        gr_mix_norm_apply_kernel<false, false><<<blocks, 256, 0, stream>>>(
            (float*)s3.data_ptr(), nullptr, nullptr, wp, xwp, R, H, D, (float)eps);
    } else if (y_prev->dtype() == at::kFloat) {
        gr_mix_norm_apply_kernel<true, true><<<blocks, 256, 0, stream>>>(
            (float*)s3.data_ptr(), y_prev->data_ptr(), (const float*)post_prev->data_ptr(),
            wp, xwp, R, H, D, (float)eps);
    } else {
        gr_mix_norm_apply_kernel<true, false><<<blocks, 256, 0, stream>>>(
            (float*)s3.data_ptr(), y_prev->data_ptr(), (const float*)post_prev->data_ptr(),
            wp, xwp, R, H, D, (float)eps);
    }
    cuda_check(cudaPeekAtLastError());
}

void gr_mix_silu_post(
    const at::Tensor& dm,
    at::Tensor t_out,
    c10::optional<at::Tensor> post_out,
    int64_t H
)
{
    const at::cuda::OptionalCUDAGuard device_guard(dm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    int R = (int)dm.size(0);
    int M = (int)dm.size(1);
    int RANK = (int)t_out.size(1);
    if (R == 0) return;
    float* pp = (post_out.has_value() && post_out->defined()) ? (float*)post_out->data_ptr() : nullptr;
    gr_mix_silu_post_kernel<<<R, 256, 0, stream>>>(
        (const half*)dm.data_ptr(), (half*)t_out.data_ptr(), pp, R, M, RANK, (int)H);
    cuda_check(cudaPeekAtLastError());
}

void gr_mix_gate_upx(
    const at::Tensor& t_in,
    const at::Tensor& upx_h,
    const at::Tensor& xw_in,
    at::Tensor mixed_out
)
{
    const at::cuda::OptionalCUDAGuard device_guard(t_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    int R = (int)t_in.size(0);
    int RANK = (int)t_in.size(1);
    int H = (int)upx_h.size(0);
    int D = (int)mixed_out.size(1);
    if (R == 0) return;
    TORCH_CHECK((D & 31) == 0 && (RANK & 15) == 0, "gr_mix_gate_upx: D%32==0 and RANK%16==0 required");
    dim3 grid(D / 32, (R + 15) / 16);
    size_t smem_bytes = (size_t)(16 * RANK + 512) * sizeof(half);
    gr_mix_gate_upx_kernel<<<grid, 128, smem_bytes, stream>>>(
        (const half*)t_in.data_ptr(), (const half*)upx_h.data_ptr(),
        (const half*)xw_in.data_ptr(), (half*)mixed_out.data_ptr(),
        R, H, D, RANK);
    cuda_check(cudaPeekAtLastError());
}

#else

void gr_mix_norm_apply(at::Tensor, const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&, const at::Tensor&, at::Tensor, double) {
    TORCH_CHECK(false, "gr_mix_norm_apply is CUDA-only");
}
void gr_mix_silu_post(const at::Tensor&, at::Tensor, c10::optional<at::Tensor>, int64_t) {
    TORCH_CHECK(false, "gr_mix_silu_post is CUDA-only");
}
void gr_mix_gate_upx(const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor) {
    TORCH_CHECK(false, "gr_mix_gate_upx is CUDA-only");
}

#endif
