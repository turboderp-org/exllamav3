#include <cuda_fp16.h>
#include "routing.cuh"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "det_gemm.cuh"

/*

Deterministic router projection: scores (R, E) half = hidden (R, K) half @ gate^T with the int8
Ozaki-style scheme of det_gemm.cuh, so every tensor-parallel rank of any sm_80+ architecture
that routes on identical streams produces identical logits and top-k selections (the int8
kernels need cp.async and mma.m16n8k32, both sm_80+; pre-Ampere devices take the cuBLAS
path, which is device-dependent but uniform within a fleet of one arch). cuBLAS picks
split-K kernels for this skinny shape (E of 64..512, K of thousands) with a device-dependent
split factor, and fp16 tensor cores accumulate differently per architecture.

Two launches: quant_a_kernel quantizes the activations per (row, 128-wide K chunk); the GEMM
runs a 128 x 64 block tile with 16 warps (4 x 4, 32 x 16 warp tiles, ~120 registers so all 16
warps fit an SM), a 2-stage cp.async ring of 128-wide chunks (97 KB), exact int32 sums per chunk
flushed to fp32 with the chunk scale, and a deterministic split-K (slice count from the shape
only) whose fp32 partials are summed in slice order by a third launch. The weights come
pre-quantized per row over all of K ((2, E, K) int8 hi/lo + (E) fp32 scales, built lazily on
the Python side). Rows >= R, columns >= E and K past the end are zero-filled; K % 16 == 0.

Decode-class calls (R <= 64) use per-device static workspaces (small buffers, no per-call
allocation on the host-bound decode path); larger calls allocate per call.

*/

#define RG_BM 128
#define RG_BN 64
#define RG_THREADS 512
// One stage on ROCm: its copies are synchronous (rocm/det_gemm_rocm.cuh), so a second stage would overlap
// nothing, and two do not fit RDNA's 64 KB of LDS per workgroup
#if defined(USE_ROCM)
    #define RG_STAGES 1
#else
    #define RG_STAGES 2
#endif
#define RG_KCH 128
#define RG_A_BYTES (2 * RG_BM * RG_KCH)
#define RG_B_BYTES (2 * RG_BN * RG_KCH)
#define RG_S_BYTES (RG_BM * 4)
#define RG_STAGE_BYTES (RG_A_BYTES + RG_B_BYTES + RG_S_BYTES)
#define RG_SMEM (RG_STAGES * RG_STAGE_BYTES)
#define RG_STATIC_ROWS 64

// A (R, K) half -> hi/lo (R, K) int8, sa (R, KC) fp32. One thread per 16 k of one row; the 8
// threads of a 128-chunk share the max by shuffle
__global__ __launch_bounds__(256)
void quant_a_kernel(const half* __restrict__ a, signed char* __restrict__ ahi, signed char* __restrict__ alo,
                    float* __restrict__ sa, const int R, const int K, const int KC)
{
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int eighth = idx & 7, chunk = (idx >> 3) % KC, row = (idx >> 3) / KC;
    if (row >= R) return;
    const int k = chunk * RG_KCH + eighth * 16;
    float v[16];
    #pragma unroll
    for (int q = 0; q < 2; ++q)
    {
        int4 raw = make_int4(0, 0, 0, 0);
        if (k + q * 8 < K) raw = *(const int4*) (a + (size_t) row * K + k + q * 8);
        const half2* h2 = (const half2*) &raw;
        #pragma unroll
        for (int u = 0; u < 4; ++u) { float2 f = __half22float2(h2[u]); v[q * 8 + u * 2] = f.x; v[q * 8 + u * 2 + 1] = f.y; }
    }
    float m = 0.0f;
    #pragma unroll
    for (int q = 0; q < 16; ++q) m = fmaxf(m, fabsf(v[q]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    const float scale = m > 0.0f ? m : 1.0f;
    int4 hi4, lo4;
    det_quant16(v, __fdiv_rn(DET_QMAX, scale), hi4, lo4);
    if (k < K)
    {
        *(int4*) (ahi + (size_t) row * K + k) = hi4;
        *(int4*) (alo + (size_t) row * K + k) = lo4;
    }
    if (eighth == 0) sa[(size_t) row * KC + chunk] = __fdiv_rn(scale, DET_QMAX);
}

__global__ __launch_bounds__(RG_THREADS)
void routing_gemm_i8_kernel
(
    const signed char* __restrict__ ahi, const signed char* __restrict__ alo, const float* __restrict__ sa,   // (R, K), (R, K), (R, KC)
    const signed char* __restrict__ bhi, const signed char* __restrict__ blo, const float* __restrict__ sb,   // (E, K), (E, K), (E)
    half* __restrict__ c, float* __restrict__ part,                                                           // (R, E) half, or (S, R, E) fp32 partials
    const int R, const int E, const int K, const int KC, const int kslice
)
{
    extern __shared__ __align__(128) unsigned char dsm[];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int wm = warp / 4, wn = warp % 4;
    const int g = lane / 4, tg = lane % 4;
    const int r0 = blockIdx.y * RG_BM, e0 = blockIdx.x * RG_BN;
    const int k_beg = blockIdx.z * kslice, k_end = min(k_beg + kslice, K);
    const int n_chunks = (k_end - k_beg + RG_KCH - 1) / RG_KCH;

    auto st_ahi = [&](int st) { return dsm + st * RG_STAGE_BYTES; };
    auto st_alo = [&](int st) { return dsm + st * RG_STAGE_BYTES + RG_BM * RG_KCH; };
    auto st_bhi = [&](int st) { return dsm + st * RG_STAGE_BYTES + RG_A_BYTES; };
    auto st_blo = [&](int st) { return dsm + st * RG_STAGE_BYTES + RG_A_BYTES + RG_BN * RG_KCH; };
    auto st_sa  = [&](int st) { return (float*) (dsm + st * RG_STAGE_BYTES + RG_A_BYTES + RG_B_BYTES); };

    auto issue = [&](int chunk, int st)
    {
        const int k0 = k_beg + chunk * RG_KCH;
        #pragma unroll
        for (int q = 0; q < 2; ++q)
        {
            const int i = t + q * RG_THREADS, row = i / 8, cc = i % 8;
            const int gr = r0 + row, k = k0 + cc * 16;
            const int bytes = (gr < R) ? max(0, min(16, k_end - k)) : 0;
            const size_t off = bytes ? (size_t) gr * K + k : 0;
            det_cp_async16(det_smem_u32(st_ahi(st) + det_swz8(row, cc)), ahi + off, bytes);
            det_cp_async16(det_smem_u32(st_alo(st) + det_swz8(row, cc)), alo + off, bytes);
        }
        {
            const int row = t / 8, cc = t % 8;
            const int ge = e0 + row, k = k0 + cc * 16;
            const int bytes = (ge < E) ? max(0, min(16, k_end - k)) : 0;
            const size_t off = bytes ? (size_t) ge * K + k : 0;
            det_cp_async16(det_smem_u32(st_bhi(st) + det_swz8(row, cc)), bhi + off, bytes);
            det_cp_async16(det_smem_u32(st_blo(st) + det_swz8(row, cc)), blo + off, bytes);
        }
        if (t < RG_BM / 4)
        {
            float v4[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u)
            {
                const int gr = r0 + t * 4 + u;
                v4[u] = (gr < R) ? sa[(size_t) gr * KC + (k0 / RG_KCH)] : 0.0f;
            }
            *(float4*) (st_sa(st) + t * 4) = make_float4(v4[0], v4[1], v4[2], v4[3]);
        }
    };

#if defined(USE_ROCM)
    DetWmmaTile<2, 1> wt;
    wt.clear();
#else
    float facc[2][2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) facc[i][j][q] = 0.0f;
#endif

    issue(0, 0); det_cp_async_commit();
    for (int chunk = 0; chunk < n_chunks; ++chunk)
    {
        det_cp_async_wait<0>();
        __syncthreads();
        if (RG_STAGES > 1 && chunk + 1 < n_chunks) issue(chunk + 1, (chunk + 1) % RG_STAGES);
        det_cp_async_commit();
        const int st = chunk % RG_STAGES;
        const unsigned a_hi = det_smem_u32(st_ahi(st)), a_lo = det_smem_u32(st_alo(st));
        const unsigned b_hi = det_smem_u32(st_bhi(st)), b_lo = det_smem_u32(st_blo(st));
        const float* sa_st = st_sa(st);

#if defined(USE_ROCM)
        wt.chunk<128, RG_KCH>(a_hi, a_lo, wm * 32, b_hi, b_lo, wn * 16, sa_st, lane);
#else
        int acc_hh[2][2][4], acc_x[2][2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q) { acc_hh[i][j][q] = 0; acc_x[i][j][q] = 0; }

        #pragma unroll
        for (int ks = 0; ks < RG_KCH; ks += 32)
        {
            unsigned ah[2][4], al[2][4], bh[2][2], bl[2][2], r4[4];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
            {
                det_load_a(ah[i], a_hi, wm * 32 + i * 16, ks / 16, lane);
                det_load_a(al[i], a_lo, wm * 32 + i * 16, ks / 16, lane);
            }
            det_load_b2(r4, b_hi, wn * 16, ks / 16, lane);
            bh[0][0] = r4[0]; bh[0][1] = r4[1]; bh[1][0] = r4[2]; bh[1][1] = r4[3];
            det_load_b2(r4, b_lo, wn * 16, ks / 16, lane);
            bl[0][0] = r4[0]; bl[0][1] = r4[1]; bl[1][0] = r4[2]; bl[1][1] = r4[3];
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    det_mma3(acc_hh[i][j], acc_x[i][j], ah[i], al[i], bh[j], bl[j]);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const float s0 = sa_st[wm * 32 + i * 16 + g], s1 = sa_st[wm * 32 + i * 16 + g + 8];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    facc[i][j][q] = det_flush(acc_hh[i][j][q], acc_x[i][j][q], q >= 2 ? s1 : s0, facc[i][j][q]);
        }
#endif
        // Single buffer: the next chunk can only land once everyone is done with this one
        if (RG_STAGES == 1 && chunk + 1 < n_chunks)
        {
            __syncthreads();
            issue(chunk + 1, 0);
        }
    }
    det_cp_async_wait<0>();
    __syncthreads();
    float (*cs_)[RG_BN + 4] = (float (*)[RG_BN + 4]) dsm;
#if defined(USE_ROCM)
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int v = 0; v < 8; ++v)
            cs_[wm * 32 + i * 16 + det_wmma_row(v, lane)][wn * 16 + (lane & 15)] = wt.acc[i][0][v];
#else
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                cs_[wm * 32 + i * 16 + g + (q >= 2 ? 8 : 0)][wn * 16 + j * 8 + tg * 2 + (q & 1)] = facc[i][j][q];
#endif
    __syncthreads();
    if (part) part += (size_t) blockIdx.z * R * E;
    #pragma unroll
    for (int q = 0; q < (RG_BM * RG_BN) / RG_THREADS; ++q)
    {
        const int i = (t + q * RG_THREADS) / RG_BN, j = (t + q * RG_THREADS) % RG_BN;
        if (r0 + i < R && e0 + j < E)
        {
            float v = __fmul_rn(cs_[i][j], sb[e0 + j]);
            if (part) part[(size_t) (r0 + i) * E + e0 + j] = v;
            else c[(size_t) (r0 + i) * E + e0 + j] = __float2half_rn(v);
        }
    }
}

__global__ __launch_bounds__(256)
void routing_gemm_reduce_kernel(const float* __restrict__ part, half* __restrict__ c, const int n, const int S)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = 0.0f;
    for (int s = 0; s < S; ++s) v = __fadd_rn(v, part[(size_t) s * n + i]);
    c[i] = __float2half_rn(v);
}

// Split-K slices: a function of the shape only
static int rg_slices(int R, int E, int KC)
{
    const int tiles = CEIL_DIVIDE(E, RG_BN) * CEIL_DIVIDE(R, RG_BM);
    int S = 1;
    while (tiles * S < 256 && S < 8 && S * 2 <= KC) S *= 2;
    return S;
}

// Per-device static workspaces for decode-class row counts. Leaked: a static array would free its tensors from
// a static destructor at exit, after the CUDA allocator has gone (a cudaMallocAsync free at teardown terminates
// the process)
struct RGWorkspace { at::Tensor ahi, alo, sa, part; int K = 0, E = 0; };
static RGWorkspace* const g_rg_ws = new RGWorkspace[32];

bool routing_gemm_det_fits(const at::Tensor& hidden, const at::Tensor& gate_i8, const at::Tensor& gate_sb, const at::Tensor& scores)
{
    if (hidden.dtype() != at::kHalf || gate_i8.dtype() != at::kChar || gate_sb.dtype() != at::kFloat || scores.dtype() != at::kHalf) return false;
    if (!hidden.is_contiguous() || !gate_i8.is_contiguous() || !gate_sb.is_contiguous() || !scores.is_contiguous()) return false;
    // int4 activation loads and 16-byte cp.async weight copies
    if (((uintptr_t) hidden.data_ptr() | (uintptr_t) gate_i8.data_ptr()) & 15) return false;
    const int K = hidden.size(-1);
    // The deterministic int8 kernels need cp.async and mma.m16n8k32 s8 (both sm_80+) and
    // 97 KB of dynamic smem, over the pre-Ampere ceiling; cuBLAS serves the other arches
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor,
                           hidden.get_device());
    if (cc_major < 8) return false;
    return K % 16 == 0 && gate_i8.dim() == 3 && gate_i8.size(0) == 2 && gate_i8.size(2) == K && gate_sb.numel() == gate_i8.size(1);
}

void routing_gemm_det_(const at::Tensor& hidden, const at::Tensor& gate_i8, const at::Tensor& gate_sb, at::Tensor& scores, cudaStream_t stream)
{
    const int K = hidden.size(-1);
    int R = 1;
    for (int i = 0; i < hidden.dim() - 1; ++i) R *= (int) hidden.size(i);
    const int E = gate_i8.size(1);
    const int KC = CEIL_DIVIDE(K, RG_KCH);
    TORCH_CHECK(scores.numel() == (int64_t) R * E, "routing_gemm_det: scores shape");
    if (R == 0 || E == 0) return;
    if (K == 0) { scores.zero_(); return; }     // empty sum
    const int S = rg_slices(R, E, KC);
    const int kslice = CEIL_DIVIDE(KC, S) * RG_KCH;
    const int S_eff = CEIL_DIVIDE(K, kslice);

    int dev = 0;
    cudaGetDevice(&dev);
    at::Tensor ahi, alo, sa, part;
    if (R <= RG_STATIC_ROWS)
    {
        RGWorkspace& ws = g_rg_ws[dev];
        if (ws.K != K || ws.E != E || !ws.ahi.defined() || ws.ahi.device() != hidden.device())
        {
            const int KCs = CEIL_DIVIDE(K, RG_KCH);
            const int Smax = rg_slices(1, E, KCs);                 // the smallest R gives the most slices
            auto opt = hidden.options();
            ws.ahi = at::empty({RG_STATIC_ROWS, K}, opt.dtype(at::kChar));
            ws.alo = at::empty({RG_STATIC_ROWS, K}, opt.dtype(at::kChar));
            ws.sa = at::empty({RG_STATIC_ROWS, KCs}, opt.dtype(at::kFloat));
            ws.part = at::empty({Smax, RG_STATIC_ROWS, E}, opt.dtype(at::kFloat));
            ws.K = K; ws.E = E;
        }
        ahi = ws.ahi; alo = ws.alo; sa = ws.sa; part = ws.part;
    }
    else
    {
        auto opt = hidden.options();
        ahi = at::empty({R, K}, opt.dtype(at::kChar));
        alo = at::empty({R, K}, opt.dtype(at::kChar));
        sa = at::empty({R, KC}, opt.dtype(at::kFloat));
        if (S_eff > 1) part = at::empty({S_eff, R, E}, opt.dtype(at::kFloat));
    }
    TORCH_CHECK(S_eff == 1 || part.numel() >= (int64_t) S_eff * R * E, "routing_gemm_det: partials workspace");

    quant_a_kernel<<<CEIL_DIVIDE(R * KC * 8, 256), 256, 0, stream>>>((const half*) hidden.data_ptr(), (signed char*) ahi.data_ptr(),
        (signed char*) alo.data_ptr(), (float*) sa.data_ptr(), R, K, KC);
    cuda_check(cudaPeekAtLastError());

    static bool attr[32] = {};
    if (!attr[dev]) { cudaFuncSetAttribute(routing_gemm_i8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, RG_SMEM); attr[dev] = true; }
    dim3 grid(CEIL_DIVIDE(E, RG_BN), CEIL_DIVIDE(R, RG_BM), S_eff);
    const signed char* bhi = (const signed char*) gate_i8.data_ptr();
    const signed char* blo = bhi + (size_t) E * K;
    half* c = (half*) scores.data_ptr();
    float* part_p = S_eff > 1 ? (float*) part.data_ptr() : nullptr;
    routing_gemm_i8_kernel<<<grid, RG_THREADS, RG_SMEM, stream>>>(
        (const signed char*) ahi.data_ptr(), (const signed char*) alo.data_ptr(), (const float*) sa.data_ptr(),
        bhi, blo, (const float*) gate_sb.data_ptr(), c, part_p, R, E, K, KC, kslice);
    cuda_check(cudaPeekAtLastError());
    if (S_eff > 1)
    {
        const int n = R * E;
        routing_gemm_reduce_kernel<<<CEIL_DIVIDE(n, 256), 256, 0, stream>>>(part_p, c, n, S_eff);
        cuda_check(cudaPeekAtLastError());
    }
}

void routing_gemm_det
(
    const at::Tensor& hidden,           // (R, K) or (..., K) half
    const at::Tensor& gate_i8,          // (2, E, K) int8: hi, lo slices
    const at::Tensor& gate_sb,          // (E) fp32 row scales
    at::Tensor scores                   // (R, E) half
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(routing_gemm_det_fits(hidden, gate_i8, gate_sb, scores), "routing_gemm_det: half activations, (2, E, K) int8 gate, fp32 scales, contiguous and 16-byte aligned, K % 16 == 0");
    routing_gemm_det_(hidden, gate_i8, gate_sb, scores, stream);
}

// Weight pre-quantization: gate_t (E, K) half -> (2, E, K) int8 hi/lo, (E) fp32 scales
__global__ __launch_bounds__(256)
void quant_gate_kernel(const half* __restrict__ w, signed char* __restrict__ hi, signed char* __restrict__ lo, float* __restrict__ sb, const int E, const int K)
{
    const int row = blockIdx.x;
    float m = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) m = fmaxf(m, fabsf(__half2float(w[(size_t) row * K + k])));
    __shared__ float red[8];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    m = red[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
    const float scale = m > 0.0f ? m : 1.0f;
    const float inv = __fdiv_rn(DET_QMAX, scale);
    for (int k = threadIdx.x; k < K; k += 256)
    {
        signed char h, l;
        det_quant_split(__half2float(w[(size_t) row * K + k]), inv, h, l);
        hi[(size_t) row * K + k] = h;
        lo[(size_t) row * K + k] = l;
    }
    if (threadIdx.x == 0) sb[row] = __fdiv_rn(scale, DET_QMAX);
}

// Vectorized 8-half (16B load, 8B store) path for K % 8 == 0, 1 block per row (K > 256)
__global__ __launch_bounds__(256)
void quant_gate_vec_kernel(const half* __restrict__ w, signed char* __restrict__ hi, signed char* __restrict__ lo, float* __restrict__ sb, const int E, const int K)
{
    const int row = blockIdx.x;
    const int K8 = K >> 3;
    const int4* w8 = (const int4*) (w + (size_t) row * K);
    uint2* hi8 = (uint2*) (hi + (size_t) row * K);
    uint2* lo8 = (uint2*) (lo + (size_t) row * K);
    float m = 0.0f;
    for (int c = threadIdx.x; c < K8; c += 256)
    {
        int4 pk = w8[c];
        const half2* h2 = (const half2*) &pk;
        #pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            float2 v = __half22float2(h2[q]);
            m = fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
    }
    __shared__ float red[8];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    m = red[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
    const float scale = m > 0.0f ? m : 1.0f;
    const float inv = __fdiv_rn(DET_QMAX, scale);
    for (int c = threadIdx.x; c < K8; c += 256)
    {
        int4 pk = w8[c];
        const half2* h2 = (const half2*) &pk;
        unsigned ph[2], pl[2];
        #pragma unroll
        for (int ww = 0; ww < 2; ++ww)
        {
            float2 a = __half22float2(h2[ww * 2]);
            float2 b = __half22float2(h2[ww * 2 + 1]);
            const float vals[4] = { a.x, a.y, b.x, b.y };
            unsigned h = 0, l = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                signed char hv, lv;
                det_quant_split(vals[i], inv, hv, lv);
                h |= ((unsigned) (unsigned char) hv) << (8 * i);
                l |= ((unsigned) (unsigned char) lv) << (8 * i);
            }
            ph[ww] = h; pl[ww] = l;
        }
        hi8[c] = make_uint2(ph[0], ph[1]);
        lo8[c] = make_uint2(pl[0], pl[1]);
    }
    if (threadIdx.x == 0) sb[row] = __fdiv_rn(scale, DET_QMAX);
}

// Vectorized 1-warp-per-row path (8 rows per 256-thread block) for small K (K % 8 == 0, K <= 512)
__global__ __launch_bounds__(256)
void quant_gate_warp_vec_kernel(const half* __restrict__ w, signed char* __restrict__ hi, signed char* __restrict__ lo, float* __restrict__ sb, const int E, const int K)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= E) return;
    const int K8 = K >> 3;
    const int4* w8 = (const int4*) (w + (size_t) row * K);
    uint2* hi8 = (uint2*) (hi + (size_t) row * K);
    uint2* lo8 = (uint2*) (lo + (size_t) row * K);
    float m = 0.0f;
    for (int c = lane; c < K8; c += 32)
    {
        int4 pk = w8[c];
        const half2* h2 = (const half2*) &pk;
        #pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            float2 v = __half22float2(h2[q]);
            m = fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float scale = m > 0.0f ? m : 1.0f;
    const float inv = __fdiv_rn(DET_QMAX, scale);
    for (int c = lane; c < K8; c += 32)
    {
        int4 pk = w8[c];
        const half2* h2 = (const half2*) &pk;
        unsigned ph[2], pl[2];
        #pragma unroll
        for (int ww = 0; ww < 2; ++ww)
        {
            float2 a = __half22float2(h2[ww * 2]);
            float2 b = __half22float2(h2[ww * 2 + 1]);
            const float vals[4] = { a.x, a.y, b.x, b.y };
            unsigned h = 0, l = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                signed char hv, lv;
                det_quant_split(vals[i], inv, hv, lv);
                h |= ((unsigned) (unsigned char) hv) << (8 * i);
                l |= ((unsigned) (unsigned char) lv) << (8 * i);
            }
            ph[ww] = h; pl[ww] = l;
        }
        hi8[c] = make_uint2(ph[0], ph[1]);
        lo8[c] = make_uint2(pl[0], pl[1]);
    }
    if (lane == 0) sb[row] = __fdiv_rn(scale, DET_QMAX);
}

void det_quant_weight
(
    const at::Tensor& w,                // (N, K) half, contiguous
    at::Tensor w_i8,                    // (2, N, K) int8 out
    at::Tensor w_s                      // (N) fp32 out
)
{
    const at::cuda::OptionalCUDAGuard device_guard(w.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(w, kHalf);
    TORCH_CHECK(w.dim() == 2 && w.is_contiguous() && w_i8.is_contiguous() && w_s.is_contiguous(), "det_quant_weight: layout");
    const int N = w.size(0), K = w.size(1);
    TORCH_CHECK(w_i8.size(0) == 2 && w_i8.size(1) == N && w_i8.size(2) == K && w_s.numel() == N, "det_quant_weight: shapes");
    // K = 0 quantizes empty rows: the scale takes the all-zero-row convention (it multiplies nothing)
    if (N == 0) return;
    const half* w_p = (const half*) w.data_ptr();
    signed char* hi = (signed char*) w_i8.data_ptr();
    signed char* lo = hi + (size_t) N * K;
    float* s_p = (float*) w_s.data_ptr();
    const bool vec_ok = K > 0 && (K & 7) == 0 && (((uintptr_t) w_p & 15) == 0) && (((uintptr_t) hi & 7) == 0) && (((uintptr_t) lo & 7) == 0);
    if (vec_ok && K <= 512)
        quant_gate_warp_vec_kernel<<<CEIL_DIVIDE(N, 8), 256, 0, stream>>>(w_p, hi, lo, s_p, N, K);
    else if (vec_ok)
        quant_gate_vec_kernel<<<N, 256, 0, stream>>>(w_p, hi, lo, s_p, N, K);
    else
        quant_gate_kernel<<<N, 256, 0, stream>>>(w_p, hi, lo, s_p, N, K);
    cuda_check(cudaPeekAtLastError());
}

// Fused transpose + det_quant_weight for GatedResidual upx_h (H, D/4, LR, 4) half ->
// (2, H * D, LR) int8 hi/lo + (H * D) fp32 scales, bit-identical to permute(0, 1, 3, 2) + det_quant_weight.
// 1 warp per (h, c) quad (4 output rows), 8 warps per block.
__global__ __launch_bounds__(256)
void det_quant_upx_kernel
(
    const half* __restrict__ upx,       // (N_quads, LR, 4) half
    signed char* __restrict__ hi,       // (N_quads * 4, LR) int8
    signed char* __restrict__ lo,       // (N_quads * 4, LR) int8
    float* __restrict__ sb,             // (N_quads * 4) fp32
    const int N_quads,
    const int LR
)
{
    __shared__ signed char sh_hi[8][4][32];
    __shared__ signed char sh_lo[8][4][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int quad = blockIdx.x * 8 + warp;
    if (quad >= N_quads) return;

    const int2* src = (const int2*) (upx + (size_t) quad * LR * 4);
    float m[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int k = lane; k < LR; k += 32)
    {
        int2 pk = src[k];
        float2 a = __half22float2(*(const half2*) &pk.x);
        float2 b = __half22float2(*(const half2*) &pk.y);
        m[0] = fmaxf(m[0], fabsf(a.x));
        m[1] = fmaxf(m[1], fabsf(a.y));
        m[2] = fmaxf(m[2], fabsf(b.x));
        m[3] = fmaxf(m[3], fabsf(b.y));
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q)
    {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m[q] = fmaxf(m[q], __shfl_xor_sync(0xffffffffu, m[q], o));
    }
    float inv[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q)
    {
        const float scale = m[q] > 0.0f ? m[q] : 1.0f;
        inv[q] = __fdiv_rn(DET_QMAX, scale);
        if (lane == q) sb[(size_t) quad * 4 + q] = __fdiv_rn(scale, DET_QMAX);
    }

    const int oq = lane >> 3, ob = lane & 7;
    signed char* hi_q = hi + (size_t) (quad * 4 + oq) * LR;
    signed char* lo_q = lo + (size_t) (quad * 4 + oq) * LR;
    for (int k0 = 0; k0 < LR; k0 += 32)
    {
        const int k = k0 + lane;
        if (k < LR)
        {
            int2 pk = src[k];
            float2 a = __half22float2(*(const half2*) &pk.x);
            float2 b = __half22float2(*(const half2*) &pk.y);
            const float vals[4] = { a.x, a.y, b.x, b.y };
            #pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                signed char hv, lv;
                det_quant_split(vals[q], inv[q], hv, lv);
                sh_hi[warp][q][lane] = hv;
                sh_lo[warp][q][lane] = lv;
            }
        }
        __syncwarp();
        if (k0 + 32 <= LR && (LR & 3) == 0)
        {
            *(unsigned*) (hi_q + k0 + ob * 4) = *(const unsigned*) &sh_hi[warp][oq][ob * 4];
            *(unsigned*) (lo_q + k0 + ob * 4) = *(const unsigned*) &sh_lo[warp][oq][ob * 4];
        }
        else
        {
            for (int i = 0; i < 4; ++i)
            {
                const int kk = k0 + ob * 4 + i;
                if (kk < LR)
                {
                    hi_q[kk] = sh_hi[warp][oq][ob * 4 + i];
                    lo_q[kk] = sh_lo[warp][oq][ob * 4 + i];
                }
            }
        }
        __syncwarp();
    }
}

void det_quant_upx
(
    const at::Tensor& upx,              // (H, D/4, LR, 4) half, contiguous
    at::Tensor w_i8,                    // (2, H * D, LR) int8 out
    at::Tensor w_s                      // (H * D) fp32 out
)
{
    const at::cuda::OptionalCUDAGuard device_guard(upx.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(upx, kHalf);
    TORCH_CHECK_DTYPE(w_i8, kChar);
    TORCH_CHECK_DTYPE(w_s, kFloat);
    TORCH_CHECK(upx.dim() == 4 && upx.size(3) == 4 && upx.is_contiguous() && w_i8.is_contiguous() && w_s.is_contiguous(),
                "det_quant_upx: layout");
    const int N_quads = upx.size(0) * upx.size(1);
    const int N = N_quads * 4;
    const int LR = upx.size(2);
    TORCH_CHECK(w_i8.size(0) == 2 && w_i8.size(1) == N && w_i8.size(2) == LR && w_s.numel() == N,
                "det_quant_upx: shapes");
    if (N == 0) return;
    signed char* hi = (signed char*) w_i8.data_ptr();
    det_quant_upx_kernel<<<CEIL_DIVIDE(N_quads, 8), 256, 0, stream>>>(
        (const half*) upx.data_ptr(), hi, hi + (size_t) N * LR, (float*) w_s.data_ptr(), N_quads, LR);
    cuda_check(cudaPeekAtLastError());
}

// Test hook: exp_det / log_det / softplus_det over a tensor (elementwise, fp32)
__global__ void det_math_kernel(const float* __restrict__ x, float* __restrict__ y, const int n)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    y[i] = exp_det(x[i]); y[n + i] = log_det(fabsf(x[i]) + 1e-30f); y[2 * n + i] = softplus_det(x[i]);
}
void det_math_test(const at::Tensor& x, at::Tensor y)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int n = x.numel();
    TORCH_CHECK(y.numel() == 3 * n, "det_math_test: y must hold 3 x n");
    if (n == 0) return;
    det_math_kernel<<<CEIL_DIVIDE(n, 256), 256, 0, stream>>>((const float*) x.data_ptr(), (float*) y.data_ptr(), n);
    cuda_check(cudaPeekAtLastError());
}
