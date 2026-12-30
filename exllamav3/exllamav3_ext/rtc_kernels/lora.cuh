// Runtime-compiled (NVRTC / hipRTC) LoRA kernels (scalar two-launch + CUDA SM80+ fused MMA).
// Replaces lora.cu device kernels.
//
// Selected via -DKERNEL_KIND=<0..2>:
//   0: lora_a_rtc             (Graph slot 0 = GP_lora_x)
//   1: lora_b_rtc             (K_Y_FP32 in {0,1}; Graph slot 2 = GP_lora_y)
//   2: lora_fused_mma_rtc     (!RTC_ROCM, RTC_SM >= 800; K_M_TILES in {1,2}, K_Y_FP32 in {0,1};
//                              Graph slots 0 = GP_lora_x, 3 = GP_lora_y)

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
    #error "KERNEL_KIND must be defined"
#endif

// ============================================================================================
// KERNEL_KIND 0: lora_a_rtc (scalar shrink: t = x @ A^T)
// ============================================================================================

#if KERNEL_KIND == 0

static constexpr int LORA_A_THREADS = 128;

extern "C" __global__ __launch_bounds__(128)
void lora_a_rtc
(
    const rtc_half* __restrict__ x,      // slot 0 (GP_lora_x)
    const rtc_half* __restrict__ a,
    float* __restrict__ t,
    const int K,
    const int a_stride,
    const int R
)
{
    const rtc_half* xr = x + (u64) blockIdx.y * K;
    const rtc_half* ar = a + (u64) blockIdx.x * a_stride;

    float acc = 0.0f;
    if ((K & 1) == 0 && (a_stride & 1) == 0)
    {
        const rtc_half2* xr2 = (const rtc_half2*) xr;
        const rtc_half2* ar2 = (const rtc_half2*) ar;
        for (int k = threadIdx.x; k < (K >> 1); k += LORA_A_THREADS)
        {
            float2 xv = rtc_h2_to_f2(xr2[k]);
            float2 av = rtc_h2_to_f2(ar2[k]);
            acc += xv.x * av.x + xv.y * av.y;
        }
    }
    else
    {
        for (int k = threadIdx.x; k < K; k += LORA_A_THREADS)
            acc += rtc_h_to_f(xr[k]) * rtc_h_to_f(ar[k]);
    }

    RTC_UNROLL
    for (int o = 16; o > 0; o >>= 1)
        acc += rtc_shfl_down(acc, o);

    __shared__ float warp_sums[LORA_A_THREADS / 32];
    if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = acc;
    __syncthreads();

    if (threadIdx.x == 0)
    {
        float sum = 0.0f;
        RTC_UNROLL
        for (int w = 0; w < LORA_A_THREADS / 32; ++w) sum += warp_sums[w];
        t[(u64) blockIdx.y * R + blockIdx.x] = sum;
    }
}

// ============================================================================================
// KERNEL_KIND 1: lora_b_rtc (scalar expand: y += t @ B)
// ============================================================================================

#elif KERNEL_KIND == 1

static constexpr int LORA_B_THREADS = 256;

extern "C" __global__ __launch_bounds__(256)
void lora_b_rtc
(
    const float* __restrict__ t,
    const rtc_half* __restrict__ b,
    void* __restrict__ y,                // slot 2 (GP_lora_y)
    const int R,
    const int t_stride,
    const int b_stride,
    const int y_stride,
    const int N
)
{
    int n = blockIdx.x * LORA_B_THREADS + threadIdx.x;
    if (n >= N) return;
    const float* tr = t + (u64) blockIdx.y * t_stride;
    const rtc_half* bc = b + n;
    float acc = 0.0f;
    for (int j = 0; j < R; ++j)
        acc += tr[j] * rtc_h_to_f(bc[(u64) j * b_stride]);
#if K_Y_FP32
    float* yp = (float*) y + (u64) blockIdx.y * y_stride + n;
    *yp = (*yp) + acc;
#else
    rtc_half* yp = (rtc_half*) y + (u64) blockIdx.y * y_stride + n;
    *yp = rtc_f_to_h(rtc_h_to_f(*yp) + acc);
#endif
}

// ============================================================================================
// KERNEL_KIND 2: lora_fused_mma_rtc (CUDA SM80+ single-launch fused tensor-core LoRA)
// ============================================================================================

#elif KERNEL_KIND == 2

#if !RTC_ROCM

namespace lora_mma_ns {

RTC_INLINE u32 smem_u32(const void* p)
{
    return (u32) __cvta_generic_to_shared(p);
}

RTC_INLINE void cp_async16_cg(u32 dst, const void* src, int src_bytes)
{
#if RTC_SM >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes));
#else
    (void) dst; (void) src; (void) src_bytes;
#endif
}

RTC_INLINE void cp_async16_ca(u32 dst, const void* src, int src_bytes)
{
#if RTC_SM >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes));
#else
    (void) dst; (void) src; (void) src_bytes;
#endif
}

RTC_INLINE void ldmatrix_x4(u32* r, u32 addr)
{
#if RTC_SM >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr)
    );
#else
    (void) r; (void) addr;
#endif
}

RTC_INLINE void ldmatrix_x4_trans(u32* r, u32 addr)
{
#if RTC_SM >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr)
    );
#else
    (void) r; (void) addr;
#endif
}

// XOR swizzles (16-byte chunks) for bank-conflict-free cp.async + ldmatrix
RTC_INLINE int swz4(int row, int cc)  { return (row << 6) + ((cc ^ ((row >> 1) & 3)) << 4); }
RTC_INLINE int swz8(int row, int cc)  { return (row << 7) + ((cc ^ (row & 7)) << 4); }
RTC_INLINE int swz16(int row, int cc) { return (row << 8) + (((cc & 7) ^ (row & 7)) + (cc & 8)) * 16; }

// Sense-reversing inter-block device-scope barrier (tight spin for sub-microsecond wakeup)
RTC_INLINE void grid_barrier_sense(int group_size, i32* barrier_cs, int old_sense)
{
    __syncthreads();
    if (threadIdx.x == 0)
    {
        i32 old = rtc_atomic_add_acq_rel_i32(&barrier_cs[0], 1);
        if (old == group_size - 1)
        {
            rtc_st_relaxed_i32(&barrier_cs[0], 0);
            rtc_st_release_i32(&barrier_cs[1], 1 - old_sense);
        }
        else
        {
            while (rtc_ld_acquire_i32(&barrier_cs[1]) == old_sense) {}
        }
    }
    __syncthreads();
}

template <int M_TILES>
RTC_INLINE void stage_load_phase1
(
    u8* smem_stage,
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ a,
    int m0, int r0, int k0, int k_end,
    int m, int R, int K, int a_stride,
    bool aligned_x, bool aligned_a,
    int tid
)
{
    constexpr int BM = M_TILES * 16;
    constexpr int STAGE_X_BYTES = BM * 128;

    const int r_loc = tid >> 3;
    const int cc = tid & 7;
    const int k_glob = k0 + (cc << 3);

    // Load A tile: 16 x 64 half
    {
        const int r_glob = r0 + r_loc;
        u8* dst_ptr = smem_stage + STAGE_X_BYTES + swz8(r_loc, cc);
        if (aligned_a)
        {
            const bool valid = (r_glob < R) && (k_glob < k_end);
            const int bytes = valid ? 16 : 0;
            const rtc_half* src = valid ? (a + (u64) r_glob * a_stride + k_glob) : a;
            cp_async16_cg(smem_u32(dst_ptr), src, bytes);
        }
        else
        {
            rtc_half tmp[8];
            RTC_UNROLL
            for (int i = 0; i < 8; ++i)
            {
                const int kg = k_glob + i;
                tmp[i] = (r_glob < R && kg < k_end) ? a[(u64) r_glob * a_stride + kg] : rtc_f_to_h(0.0f);
            }
            *(uint4*) dst_ptr = *(const uint4*) tmp;
        }
    }

    // Load X tile: BM x 64 half
    RTC_UNROLL
    for (int mt = 0; mt < M_TILES; ++mt)
    {
        const int m_loc = mt * 16 + r_loc;
        const int m_glob = m0 + m_loc;
        u8* dst_ptr = smem_stage + swz8(m_loc, cc);
        if (aligned_x)
        {
            const bool valid = (m_glob < m) && (k_glob < k_end);
            const int bytes = valid ? 16 : 0;
            const rtc_half* src = valid ? (x + (u64) m_glob * K + k_glob) : x;
            cp_async16_ca(smem_u32(dst_ptr), src, bytes);
        }
        else
        {
            rtc_half tmp[8];
            RTC_UNROLL
            for (int i = 0; i < 8; ++i)
            {
                const int kg = k_glob + i;
                tmp[i] = (m_glob < m && kg < k_end) ? x[(u64) m_glob * K + kg] : rtc_f_to_h(0.0f);
            }
            *(uint4*) dst_ptr = *(const uint4*) tmp;
        }
    }
}

template <int M_TILES>
RTC_INLINE void compute_phase1_tile
(
    u8* smem,
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ a,
    int m0, int r0, int k_beg, int k_end,
    int m, int R, int K, int a_stride,
    bool aligned_x, bool aligned_a,
    float (&acc)[M_TILES][2][4]
)
{
    constexpr int BM = M_TILES * 16;
    constexpr int STAGE_X_BYTES = BM * 128;
    constexpr int STAGE_BYTES = STAGE_X_BYTES + 2048;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    RTC_UNROLL
    for (int mt = 0; mt < M_TILES; ++mt)
        RTC_UNROLL
        for (int nb = 0; nb < 2; ++nb)
            RTC_UNROLL
            for (int q = 0; q < 4; ++q) acc[mt][nb][q] = 0.0f;

    const int n_chunks = (k_end - k_beg + 63) >> 6;
    if (n_chunks <= 0) return;

    const int cc_base = warp << 1;
    const int b_rloc = (lane & 7) + ((lane >> 4) << 3);
    const int b_cc = cc_base + ((lane >> 3) & 1);
    const int b_off = STAGE_X_BYTES + swz8(b_rloc, b_cc);

    const int a_mloc_base = lane & 15;
    const int a_cc = cc_base + (lane >> 4);
    int a_off[M_TILES];
    RTC_UNROLL
    for (int mt = 0; mt < M_TILES; ++mt)
        a_off[mt] = swz8(mt * 16 + a_mloc_base, a_cc);

    stage_load_phase1<M_TILES>(
        smem, x, a, m0, r0, k_beg, k_end, m, R, K, a_stride, aligned_x, aligned_a, tid
    );
    rtc_cp_async_commit();

    for (int chunk = 0; chunk < n_chunks; ++chunk)
    {
        const int st = chunk & 1;
        if (chunk + 1 < n_chunks)
        {
            stage_load_phase1<M_TILES>(
                smem + (st ^ 1) * STAGE_BYTES, x, a, m0, r0,
                k_beg + ((chunk + 1) << 6), k_end,
                m, R, K, a_stride, aligned_x, aligned_a, tid
            );
        }
        rtc_cp_async_commit();
        rtc_cp_async_wait<1>();
        __syncthreads();

        u8* stage_ptr = smem + st * STAGE_BYTES;

        u32 fb_raw[4];
        ldmatrix_x4(fb_raw, smem_u32(stage_ptr + b_off));
        u32 fb0[2] = { fb_raw[0], fb_raw[1] };
        u32 fb1[2] = { fb_raw[2], fb_raw[3] };

        RTC_UNROLL
        for (int mt = 0; mt < M_TILES; ++mt)
        {
            u32 fa[4];
            ldmatrix_x4(fa, smem_u32(stage_ptr + a_off[mt]));
            rtc_mma_m16n8k16_f32(acc[mt][0], fa, fb0);
            rtc_mma_m16n8k16_f32(acc[mt][1], fa, fb1);
        }
        __syncthreads();
    }
    rtc_cp_async_wait<0>();
}

RTC_INLINE void stage_load_b32
(
    u8* smem_b_stage,
    const rtc_half* __restrict__ b,
    int r0, int n0, int R, int N, int b_stride,
    bool aligned_b,
    int tid
)
{
    const int r_loc = tid >> 2;
    const int cc = tid & 3;
    const int r_glob = r0 + r_loc;
    const int n_glob = n0 + (cc << 3);
    u8* dst_ptr = smem_b_stage + swz4(r_loc, cc);
    if (aligned_b)
    {
        const bool valid = (r_glob < R) && (n_glob < N);
        const int bytes = valid ? 16 : 0;
        const rtc_half* src = valid ? (b + (u64) r_glob * b_stride + n_glob) : b;
        cp_async16_cg(smem_u32(dst_ptr), src, bytes);
    }
    else
    {
        rtc_half tmp[8];
        RTC_UNROLL
        for (int i = 0; i < 8; ++i)
        {
            const int ng = n_glob + i;
            tmp[i] = (r_glob < R && ng < N) ? b[(u64) r_glob * b_stride + ng] : rtc_f_to_h(0.0f);
        }
        *(uint4*) dst_ptr = *(const uint4*) tmp;
    }
}

template <int M_TILES>
RTC_INLINE void compute_phase2_rchunk
(
    u8* smem_t,
    u8* smem_b,
    const rtc_half* __restrict__ b,
    int r_chunk, int n_rsteps, int n0,
    int R, int N, int b_stride,
    bool aligned_b,
    float (&acc)[M_TILES][4]
)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_steps32 = (n_rsteps + 31) >> 5;
    if (n_steps32 <= 0) return;

    const int b_off = swz4(lane, warp);
    const int t_mloc_base = lane & 15;

    stage_load_b32(smem_b, b, r_chunk, n0, R, N, b_stride, aligned_b, tid);
    rtc_cp_async_commit();

    for (int step = 0; step < n_steps32; ++step)
    {
        const int st = step & 1;
        if (step + 1 < n_steps32)
        {
            stage_load_b32(
                smem_b + (st ^ 1) * 2048, b,
                r_chunk + ((step + 1) << 5), n0, R, N, b_stride, aligned_b, tid
            );
        }
        rtc_cp_async_commit();
        rtc_cp_async_wait<1>();
        __syncthreads();

        u32 fb_raw[4];
        ldmatrix_x4_trans(fb_raw, smem_u32(smem_b + st * 2048 + b_off));
        u32 fb0[2] = { fb_raw[0], fb_raw[1] };
        u32 fb1[2] = { fb_raw[2], fb_raw[3] };

        const int t_cc0 = (step << 2) + (lane >> 4);
        RTC_UNROLL
        for (int mt = 0; mt < M_TILES; ++mt)
        {
            u32 fa[4];
            ldmatrix_x4(fa, smem_u32(smem_t + swz16(mt * 16 + t_mloc_base, t_cc0)));
            rtc_mma_m16n8k16_f32(acc[mt], fa, fb0);
        }

        if ((step << 5) + 16 < n_rsteps)
        {
            const int t_cc1 = (step << 2) + 2 + (lane >> 4);
            RTC_UNROLL
            for (int mt = 0; mt < M_TILES; ++mt)
            {
                u32 fa[4];
                ldmatrix_x4(fa, smem_u32(smem_t + swz16(mt * 16 + t_mloc_base, t_cc1)));
                rtc_mma_m16n8k16_f32(acc[mt], fa, fb1);
            }
        }
        __syncthreads();
    }
    rtc_cp_async_wait<0>();
}

template <int M_TILES, bool Y_FP32>
RTC_INLINE void epilogue_add_y_coalesced
(
    u8* smem_ep_raw,
    float (&acc)[M_TILES][4],
    void* __restrict__ y_raw,
    int m0, int n0, int m, int N, int y_stride,
    bool y_vec_aligned
)
{
    constexpr int BM = M_TILES * 16;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    float* smem_ep = (float*) smem_ep_raw;
    RTC_UNROLL
    for (int mt = 0; mt < M_TILES; ++mt)
    {
        const int col_loc = warp * 8 + (t << 1);
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        smem_ep[(r0 << 5) + col_loc + 0] = acc[mt][0];
        smem_ep[(r0 << 5) + col_loc + 1] = acc[mt][1];
        smem_ep[(r1 << 5) + col_loc + 0] = acc[mt][2];
        smem_ep[(r1 << 5) + col_loc + 1] = acc[mt][3];
    }
    __syncthreads();

    if constexpr (!Y_FP32)
    {
        rtc_half* y = (rtc_half*) y_raw;
        const int total_chunks = BM * 4;
        if (tid < total_chunks)
        {
            const int row_loc = tid >> 2;
            const int cc = tid & 3;
            const int row_glob = m0 + row_loc;
            const int col_glob = n0 + (cc << 3);
            if (row_glob < m && col_glob < N)
            {
                const float* ep = smem_ep + (row_loc << 5) + (cc << 3);
                float4 a0 = *(const float4*) ep;
                float4 a1 = *(const float4*) (ep + 4);
                if (y_vec_aligned && col_glob + 7 < N)
                {
                    uint4* yp = (uint4*) (y + (u64) row_glob * y_stride + col_glob);
                    uint4 raw = *yp;
                    float2 f0 = rtc_h2_to_f2(rtc_h2_from_u32(raw.x));
                    float2 f1 = rtc_h2_to_f2(rtc_h2_from_u32(raw.y));
                    float2 f2 = rtc_h2_to_f2(rtc_h2_from_u32(raw.z));
                    float2 f3 = rtc_h2_to_f2(rtc_h2_from_u32(raw.w));
                    raw.x = rtc_u32_from_h2(rtc_f2_to_h2(f0.x + a0.x, f0.y + a0.y));
                    raw.y = rtc_u32_from_h2(rtc_f2_to_h2(f1.x + a0.z, f1.y + a0.w));
                    raw.z = rtc_u32_from_h2(rtc_f2_to_h2(f2.x + a1.x, f2.y + a1.y));
                    raw.w = rtc_u32_from_h2(rtc_f2_to_h2(f3.x + a1.z, f3.y + a1.w));
                    *yp = raw;
                }
                else
                {
                    rtc_half* yp = y + (u64) row_glob * y_stride + col_glob;
                    float vals[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    RTC_UNROLL
                    for (int i = 0; i < 8; ++i)
                    {
                        if (col_glob + i < N)
                            yp[i] = rtc_f_to_h(rtc_h_to_f(yp[i]) + vals[i]);
                    }
                }
            }
        }
    }
    else
    {
        float* y = (float*) y_raw;
        for (int idx = tid; idx < BM * 8; idx += 128)
        {
            const int row_loc = idx >> 3;
            const int cc = idx & 7;
            const int row_glob = m0 + row_loc;
            const int col_glob = n0 + (cc << 2);
            if (row_glob < m && col_glob < N)
            {
                float4 av = *(const float4*) (smem_ep + (row_loc << 5) + (cc << 2));
                if (y_vec_aligned && col_glob + 3 < N)
                {
                    float4* yp = (float4*) (y + (u64) row_glob * y_stride + col_glob);
                    float4 ov = *yp;
                    *yp = float4{ov.x + av.x, ov.y + av.y, ov.z + av.z, ov.w + av.w};
                }
                else
                {
                    float* yp = y + (u64) row_glob * y_stride + col_glob;
                    float vals[4] = {av.x, av.y, av.z, av.w};
                    RTC_UNROLL
                    for (int i = 0; i < 4; ++i)
                    {
                        if (col_glob + i < N) yp[i] += vals[i];
                    }
                }
            }
        }
    }
    __syncthreads();
}

} // namespace lora_mma_ns

extern "C" __global__ __launch_bounds__(128, 4)
void lora_fused_mma_rtc
(
    const rtc_half* __restrict__ x,      // slot 0 (GP_lora_x)
    const rtc_half* __restrict__ a,      // slot 1
    const rtc_half* __restrict__ b,      // slot 2
    void* __restrict__ y,                // slot 3 (GP_lora_y)
    float* __restrict__ t_part,          // split-K fp32 partials
    rtc_half* __restrict__ t_h,          // (m, R) fp16 rank intermediate
    i32* __restrict__ barrier_cs,        // [counter, sense, done_ctr[0..]]
    const int m,
    const int K,
    const int a_stride,
    const int R,
    const int b_stride,
    const int y_stride,
    const int N,
    const int S_K,
    const int k_slice
)
{
#if RTC_SM >= 800
    using namespace lora_mma_ns;
    constexpr int M_TILES = K_M_TILES;
    constexpr bool Y_FP32 = (K_Y_FP32 != 0);
    constexpr int BM = M_TILES * 16;
    __shared__ __align__(128) u8 smem[BM * 256 + 4096];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int G = gridDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // 1. Read barrier sense once before any block enters the grid barrier
    __shared__ i32 cur_sense;
    if (tid == 0) cur_sense = rtc_ld_relaxed_i32(&barrier_cs[1]);
    __syncthreads();
    const int cur = cur_sense;

    // 2. Phase 1: Shrink t_h = fp16(x @ A^T) with deterministic last-block split-K reduction
    const int R_blocks = (R + 15) >> 4;
    const int M_blocks = (m + BM - 1) / BM;
    const int T_A = M_blocks * R_blocks * S_K;
    i32* done_ctr = barrier_cs + 2;

    const bool aligned_x = ((K & 7) == 0) && (((u64) x & 15u) == 0u);
    const bool aligned_a = ((K & 7) == 0) && ((a_stride & 7) == 0) && (((u64) a & 15u) == 0u);

    for (int task = bid; task < T_A; task += G)
    {
        const int sk = task % S_K;
        const int tmp = task / S_K;
        const int r_blk = tmp % R_blocks;
        const int m_blk = tmp / R_blocks;

        const int r0 = r_blk * 16;
        const int m0 = m_blk * BM;
        const int k_beg = sk * k_slice;
        const int k_end = RTC_MIN(k_beg + k_slice, K);

        float acc[M_TILES][2][4];
        compute_phase1_tile<M_TILES>(
            smem, x, a, m0, r0, k_beg, k_end, m, R, K, a_stride, aligned_x, aligned_a, acc
        );

        float* smem_red = (float*) smem;
        RTC_UNROLL
        for (int mt = 0; mt < M_TILES; ++mt)
        {
            RTC_UNROLL
            for (int nb = 0; nb < 2; ++nb)
            {
                const int r_off = nb * 8 + (t << 1);
                const int base0 = ((warp * BM + mt * 16 + g) << 4) + r_off;
                const int base1 = base0 + (8 << 4);
                smem_red[base0 + 0] = acc[mt][nb][0];
                smem_red[base0 + 1] = acc[mt][nb][1];
                smem_red[base1 + 0] = acc[mt][nb][2];
                smem_red[base1 + 1] = acc[mt][nb][3];
            }
        }
        __syncthreads();

        if (S_K == 1)
        {
            RTC_UNROLL
            for (int idx = tid; idx < BM * 16; idx += 128)
            {
                const int row_loc = idx >> 4;
                const int r_loc = idx & 15;
                if (m0 + row_loc < m && r0 + r_loc < R)
                {
                    float sum = smem_red[0 * BM * 16 + idx]
                              + smem_red[1 * BM * 16 + idx]
                              + smem_red[2 * BM * 16 + idx]
                              + smem_red[3 * BM * 16 + idx];
                    t_h[(u64) (m0 + row_loc) * R + (r0 + r_loc)] = rtc_f_to_h(sum);
                }
            }
        }
        else
        {
            const int tile_id = m_blk * R_blocks + r_blk;
            constexpr int TILE_V4 = (BM * 16) / 4;
            float4* tile_base_v4 = (float4*) (t_part + (u64) tile_id * S_K * (BM * 16));
            float4* dst_part_v4 = tile_base_v4 + (u64) sk * TILE_V4;

            if (tid < TILE_V4)
            {
                const int idx0 = tid << 2;
                float4 s0 = *(const float4*) (smem_red + 0 * BM * 16 + idx0);
                float4 s1 = *(const float4*) (smem_red + 1 * BM * 16 + idx0);
                float4 s2 = *(const float4*) (smem_red + 2 * BM * 16 + idx0);
                float4 s3 = *(const float4*) (smem_red + 3 * BM * 16 + idx0);
                dst_part_v4[tid] = float4{
                    s0.x + s1.x + s2.x + s3.x,
                    s0.y + s1.y + s2.y + s3.y,
                    s0.z + s1.z + s2.z + s3.z,
                    s0.w + s1.w + s2.w + s3.w
                };
            }
            __syncthreads();

            __shared__ int is_last;
            if (tid == 0)
            {
                i32 old = rtc_atomic_add_acq_rel_i32(&done_ctr[tile_id], 1);
                is_last = (old == S_K - 1) ? 1 : 0;
                if (is_last) rtc_st_relaxed_i32(&done_ctr[tile_id], 0);
            }
            __syncthreads();

            if (is_last && tid < TILE_V4)
            {
                const int idx0 = tid << 2;
                const int row_loc = idx0 >> 4;
                const int r_loc = idx0 & 15;
                if (m0 + row_loc < m && r0 + r_loc < R)
                {
                    float4 total = float4{0.0f, 0.0f, 0.0f, 0.0f};
                    for (int s = 0; s < S_K; ++s)
                    {
                        float4 v = tile_base_v4[(u64) s * TILE_V4 + tid];
                        total.x += v.x; total.y += v.y; total.z += v.z; total.w += v.w;
                    }
                    rtc_half* dst_h = t_h + (u64) (m0 + row_loc) * R + (r0 + r_loc);
                    if (r0 + r_loc + 3 < R && ((R & 3) == 0))
                    {
                        u32 h01 = rtc_u32_from_h2(rtc_f2_to_h2(total.x, total.y));
                        u32 h23 = rtc_u32_from_h2(rtc_f2_to_h2(total.z, total.w));
                        *(uint2*) dst_h = uint2{h01, h23};
                    }
                    else
                    {
                        float vals[4] = {total.x, total.y, total.z, total.w};
                        RTC_UNROLL
                        for (int i = 0; i < 4; ++i)
                            if (r0 + r_loc + i < R) dst_h[i] = rtc_f_to_h(vals[i]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // 3. Grid barrier: synchronize all G blocks & flip sense for next launch
    grid_barrier_sense(G, barrier_cs, cur);

    // 4. Phase 2: Expand y += t_h @ B across persistent (m_blk, n_blk) tasks (BN=32)
    const int N_tiles = (N + 31) >> 5;
    const int T_B = M_blocks * N_tiles;
    if (bid >= T_B) return;

    u8* smem_t = smem;
    u8* smem_b = smem + BM * 256;
    const bool aligned_b = ((N & 7) == 0) && ((b_stride & 7) == 0) && (((u64) b & 15u) == 0u);
    const bool aligned_t = ((R & 7) == 0) && (((u64) t_h & 15u) == 0u);
    const bool y_vec_aligned = (!Y_FP32)
        ? (((y_stride & 7) == 0) && (((u64) y & 15u) == 0u))
        : (((y_stride & 3) == 0) && (((u64) y & 15u) == 0u));

    auto load_t_chunk = [&](int m0, int r_chunk, int n_rsteps)
    {
        const int cc_lim = ((n_rsteps + 15) >> 4) << 1;
        const int total_t_chunks = BM * cc_lim;
        for (int idx = tid; idx < total_t_chunks; idx += 128)
        {
            const int row_loc = idx / cc_lim;
            const int cc = idx - row_loc * cc_lim;
            const int m_glob = m0 + row_loc;
            const int r_glob = r_chunk + (cc << 3);
            u8* dst = smem_t + swz16(row_loc, cc);
            if (aligned_t)
            {
                if (m_glob < m && r_glob < R)
                    *(uint4*) dst = *(const uint4*) (t_h + (u64) m_glob * R + r_glob);
                else
                    *(uint4*) dst = uint4{0u, 0u, 0u, 0u};
            }
            else
            {
                rtc_half tmp[8];
                RTC_UNROLL
                for (int i = 0; i < 8; ++i)
                {
                    const int rg = r_glob + i;
                    tmp[i] = (m_glob < m && rg < R) ? t_h[(u64) m_glob * R + rg] : rtc_f_to_h(0.0f);
                }
                *(uint4*) dst = *(const uint4*) tmp;
            }
        }
        __syncthreads();
    };

    int cached_m0 = -1;
    for (int task = bid; task < T_B; task += G)
    {
        const int n_blk = task % N_tiles;
        const int m_blk = task / N_tiles;
        const int n0 = n_blk * 32;
        const int m0 = m_blk * BM;

        float acc[M_TILES][4];
        RTC_UNROLL
        for (int mt = 0; mt < M_TILES; ++mt)
            RTC_UNROLL
            for (int q = 0; q < 4; ++q) acc[mt][q] = 0.0f;

        if (R <= 128)
        {
            if (cached_m0 != m0)
            {
                load_t_chunk(m0, 0, R);
                cached_m0 = m0;
            }
            compute_phase2_rchunk<M_TILES>(
                smem_t, smem_b, b, 0, R, n0, R, N, b_stride, aligned_b, acc
            );
        }
        else
        {
            for (int r_chunk = 0; r_chunk < R; r_chunk += 128)
            {
                const int n_rsteps = RTC_MIN(128, R - r_chunk);
                load_t_chunk(m0, r_chunk, n_rsteps);
                compute_phase2_rchunk<M_TILES>(
                    smem_t, smem_b, b, r_chunk, n_rsteps, n0, R, N, b_stride, aligned_b, acc
                );
            }
        }

        epilogue_add_y_coalesced<M_TILES, Y_FP32>(smem_b, acc, y, m0, n0, m, N, y_stride, y_vec_aligned);
    }
#endif
}

#endif // !RTC_ROCM

#else
    #error "Invalid KERNEL_KIND"
#endif
