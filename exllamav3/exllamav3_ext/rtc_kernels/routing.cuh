// Self-contained NVRTC / hipRTC kernels for MoE routing, router projections, & CPU-split handoff:
//   KERNEL_KIND ==  0: routing_gemv_rtc
//   KERNEL_KIND ==  1: routing_gemv_rows_rtc          (K_OUT_F32, K_RB, K_VEC16)
//   KERNEL_KIND ==  2: routing_ds3_nogroup_topk_rtc   (K_ACT)
//   KERNEL_KIND ==  3: routing_ds3_nogroup_rtc        (K_ACT)
//   KERNEL_KIND ==  4: routing_std_topk_rtc           (K_FP32)
//   KERNEL_KIND ==  5: routing_std_rtc
//   KERNEL_KIND ==  6: routing_ds3_group_topk_rtc     (K_ACT, K_LOGIT_BIAS)
//   KERNEL_KIND ==  7: routing_gemv_f32_rtc
//   KERNEL_KIND ==  8: routing_gemm_f32_rtc
//   KERNEL_KIND ==  9: routing_gemv_rows_f32_rdna_rtc (K_RT)
//   KERNEL_KIND == 10: routing_gemv_rdna_rtc          (K_M)
//   KERNEL_KIND == 11: routing_gemv_rdna_w16_rtc      (K_U)
//   KERNEL_KIND == 12: routing_ds3_nogroup_fused_rdna_rtc (K_ACT, K_U)
//   KERNEL_KIND == 13: moe_split_map_rtc
//   KERNEL_KIND == 14: moe_split_issue_rtc
//   KERNEL_KIND == 15: moe_split_collect_add_vec4_rtc
//   KERNEL_KIND == 16: moe_split_collect_add_rtc
//   KERNEL_KIND == 17: routing_sel_norm_rtc

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_det_gemm.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#define MAX_NUM_EXPERTS 512
#define MAX_K 32
#define ROUTING_ACT_SIGMOID 0
#define ROUTING_ACT_SQRTSP 1
#define RGEMV_WARPS 8
#define RGEMV_ROWS_WARPS 4
#define RGEMV_ROWS_THREADS (RGEMV_ROWS_WARPS * 32)
#define RGEMM32_ET 4
#define RGEMM32_RT 4
#define RGEMM32_WARPS 4
#define RG_RDNA_WARPS 2
#define RG_RDNA_U 16
#define RGW_WARPS 4

// ---- Shared deterministic routing helpers --------------------------------------------------

RTC_INLINE float sigmoid_stable_hf(float xf)
{
    float ez = rtc_exp_det(-rtc_fabsf(xf));
    float base = rtc_det_fdiv_rn(ez, rtc_det_fadd_rn(1.0f, ez));
    return (xf >= 0.0f) ? 1.0f - base : base;
}

template <int ACT>
RTC_INLINE float routing_act(float xf)
{
    if constexpr (ACT == ROUTING_ACT_SQRTSP)
        return rtc_det_fsqrt_rn(rtc_softplus_det(xf));
    else
        return sigmoid_stable_hf(xf);
}

template <bool HAS_PAYLOAD = true>
RTC_INLINE void warp_reduce_best_f32(float& key, float& payload, int& idx)
{
#if !RTC_ROCM && (RTC_SM >= 800)
    u32 ku = (u32) rtc_float_as_int(key);
    ku = (ku & 0x80000000u) ? ~ku : (ku | 0x80000000u);
    u32 m = rtc_reduce_max_u32(ku);
    int src = rtc_ffs(rtc_ballot(ku == m)) - 1;
    key = rtc_shfl(key, src);
    if constexpr (HAS_PAYLOAD)
        payload = rtc_shfl(payload, src);
    else
        payload = key;
    idx = rtc_shfl(idx, src);
#elif RTC_ROCM
    // Float max XOR butterfly (5 shuffles) + ballot/ffs to pick the lowest tied lane (6-7 shuffles
    // total instead of 18, bit-identical tie-breaking to the down-reduction tree)
    float m = key;
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        m = rtc_fmaxf(m, rtc_shfl_xor(m, offset));
    u32 holders = rtc_ballot(key == m);
    int src = holders ? (rtc_ffs(holders) - 1) : 0;
    key = m;
    if constexpr (HAS_PAYLOAD)
        payload = rtc_shfl(payload, src);
    else
        payload = m;
    idx = rtc_shfl(idx, src);
#else
    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        float other_key = rtc_shfl_down(key, offset);
        float other_payload = HAS_PAYLOAD ? rtc_shfl_down(payload, offset) : other_key;
        int other_idx = rtc_shfl_down(idx, offset);
        if (other_key > key)
        {
            key = other_key;
            if constexpr (HAS_PAYLOAD) payload = other_payload;
            idx = other_idx;
        }
    }
    key = rtc_shfl(key, 0);
    if constexpr (HAS_PAYLOAD)
        payload = rtc_shfl(payload, 0);
    else
        payload = key;
    idx = rtc_shfl(idx, 0);
#endif
}

template <int MAXC = MAX_NUM_EXPERTS / 32, bool HAS_PAYLOAD = true>
RTC_INLINE void warp_topk_shared
(
    const float* sh_key,
    const float* sh_payload,
    const int num_candidates,
    const int K,
    float& out_payload,
    int& out_idx
)
{
    int lane_id = (int) threadIdx.x & 31;
    float ck[MAXC];
    RTC_UNROLL
    for (int j = 0; j < MAXC; ++j)
    {
        int pos = lane_id + 32 * j;
        ck[j] = pos < num_candidates ? sh_key[pos] : -1.0e30f;
    }
    out_payload = 0.0f;
    out_idx = -1;
    for (int k = 0; k < K; ++k)
    {
        float best_key = -1.0e30f;
        int best_j = -1;
        RTC_UNROLL
        for (int j = 0; j < MAXC; ++j)
            if (ck[j] > best_key) { best_key = ck[j]; best_j = j; }
        int my_pos = best_j >= 0 ? lane_id + 32 * best_j : -1;
        float best_payload = (HAS_PAYLOAD && my_pos >= 0 && sh_payload) ? sh_payload[my_pos] : best_key;
        int best_idx = my_pos;
        warp_reduce_best_f32<HAS_PAYLOAD>(best_key, best_payload, best_idx);
        if (my_pos >= 0 && my_pos == best_idx)
        {
            RTC_UNROLL
            for (int j = 0; j < MAXC; ++j)
                if (j == best_j) ck[j] = -1.0e30f;
        }
        if (lane_id == k)
        {
            out_payload = best_payload;
            out_idx = best_idx;
        }
    }
}

RTC_INLINE void warp_radixsort_posf16(rtc_half& key, int& idx, int* src_lane_map)
{
    u32 lane_id = (u32) threadIdx.x & 31u;
    u32 ku = (u32) key.raw;

    RTC_UNROLL
    for (int bit = 0; bit < 15; ++bit)
    {
        u32 b = (ku >> bit) & 1u;
        u32 ones = rtc_ballot(b != 0u);
        u32 zeros = 0xffffffffu ^ ones;
        int nzeros = rtc_popc(zeros);

        u32 below = (1u << lane_id) - 1u;
        int r0 = rtc_popc(zeros & below);
        int r1 = rtc_popc(ones & below);

        int dest = b ? (nzeros + r1) : r0;
        int myrank = (int) lane_id;

        src_lane_map[dest] = (int) lane_id;
        rtc_syncwarp();
        int src = src_lane_map[myrank];

        ku = rtc_shfl(ku, src);
        idx = rtc_shfl(idx, src);
    }
    key = rtc_h_from_u16((u16) ku);
}

RTC_INLINE void warp_radixsort_posf32_pl(float& key, float& payload, int& idx, int* src_lane_map)
{
    u32 lane_id = (u32) threadIdx.x & 31u;
    u32 ku = (u32) rtc_float_as_int(key);

    RTC_UNROLL
    for (int bit = 0; bit < 31; ++bit)
    {
        u32 b = (ku >> bit) & 1u;
        u32 ones = rtc_ballot(b != 0u);
        u32 zeros = 0xffffffffu ^ ones;
        int nzeros = rtc_popc(zeros);

        u32 below = (1u << lane_id) - 1u;
        int r0 = rtc_popc(zeros & below);
        int r1 = rtc_popc(ones & below);

        int dest = b ? (nzeros + r1) : r0;
        int myrank = (int) lane_id;

        src_lane_map[dest] = (int) lane_id;
        rtc_syncwarp();
        int src = src_lane_map[myrank];

        ku = rtc_shfl(ku, src);
        payload = rtc_shfl(payload, src);
        idx = rtc_shfl(idx, src);
    }
    key = rtc_int_as_float((i32) ku);
}

#if KERNEL_KIND == 11 || KERNEL_KIND == 12
template <int U>
RTC_INLINE float routing_gemv_rdna_w16_row
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ gate_t,
    const int k,
    const int row,
    const bool valid,
    u32* rg_sh
)
{
    const int k2 = k / 2;
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    u32* xs = rg_sh;
    u32* wt = rg_sh + k2 + warp * U * 128;

    for (int i = (int) threadIdx.x; i < k2 / 4; i += RGW_WARPS * 32)
        ((uint4*) xs)[i] = ((const uint4*) x)[i];
    __syncthreads();
    if (!valid) return 0.0f;

    const uint4* w4 = (const uint4*) (gate_t + (u64) row * (u64) k);
    const rtc_half2* xs2 = (const rtc_half2*) xs;
    const rtc_half2* wt2 = (const rtc_half2*) wt;
    const int nb = k2 / 128;
    float sum = 0.0f;

    int b0 = 0;
    for (; b0 + U <= nb; b0 += U)
    {
        uint4 v[U];
        RTC_UNROLL
        for (int u = 0; u < U; ++u) v[u] = w4[(b0 + u) * 32 + lane];
        RTC_UNROLL
        for (int u = 0; u < U; ++u) ((uint4*) (wt + u * 128))[lane] = v[u];
        rtc_syncwarp();
        RTC_UNROLL
        for (int u = 0; u < U; ++u)
        {
            RTC_UNROLL
            for (int q = 0; q < 4; ++q)
            {
                float2 wf = rtc_h2_to_f2(wt2[u * 128 + q * 32 + lane]);
                float2 xf = rtc_h2_to_f2(xs2[(b0 + u) * 128 + q * 32 + lane]);
                sum = fmaf(xf.x, wf.x, sum);
                sum = fmaf(xf.y, wf.y, sum);
            }
        }
        rtc_syncwarp();
    }
    for (; b0 < nb; ++b0)
    {
        ((uint4*) wt)[lane] = w4[b0 * 32 + lane];
        rtc_syncwarp();
        RTC_UNROLL
        for (int q = 0; q < 4; ++q)
        {
            float2 wf = rtc_h2_to_f2(wt2[q * 32 + lane]);
            float2 xf = rtc_h2_to_f2(xs2[b0 * 128 + q * 32 + lane]);
            sum = fmaf(xf.x, wf.x, sum);
            sum = fmaf(xf.y, wf.y, sum);
        }
        rtc_syncwarp();
    }
    const rtc_half2* w2 = (const rtc_half2*) (gate_t + (u64) row * (u64) k);
    for (int j = nb * 128 + lane; j < k2; j += 32)
    {
        float2 wf = rtc_h2_to_f2(w2[j]);
        float2 xf = rtc_h2_to_f2(xs2[j]);
        sum = fmaf(xf.x, wf.x, sum);
        sum = fmaf(xf.y, wf.y, sum);
    }

    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += rtc_shfl_down(sum, offset);
    return sum;
}
#endif

#if RTC_ROCM && (KERNEL_KIND == 7 || KERNEL_KIND == 9 || KERNEL_KIND == 10)
#ifndef K_COLS
#define K_COLS 0      // k / 64 if routing_rows_ahead takes this k
#endif

// Products of a few rows with one row of the transposed gate, all loads of the gate row under way before the first is needed
template <int M, int COLS, typename T>      // rows of x; half2 columns to a lane
RTC_INLINE void routing_rows_ahead(const rtc_half* x, const rtc_half* gate_t, T* scores, const int E, const int m, const int row, const int lane)
{
    constexpr int STEP = 4;
    const rtc_half2* x2 = (const rtc_half2*) x;
    const rtc_half2* w2 = (const rtc_half2*) (gate_t + (u64) row * COLS * 64);
    rtc_half2 xv[2][STEP][M];
    rtc_half2 w[COLS];
    const auto load_x = [&](rtc_half2 (&v)[STEP][M], int j0)
    {
        RTC_UNROLL
        for (int j = 0; j < STEP; ++j)
            RTC_UNROLL
            for (int r = 0; r < M; ++r) v[j][r] = x2[(RTC_MIN(r, m - 1) * COLS + j0 + j) * 32 + lane];
    };
    load_x(xv[0], 0);
    RTC_UNROLL
    for (int j = 0; j < COLS; ++j) w[j] = w2[j * 32 + lane];

    float sum[M] = {};
    RTC_UNROLL
    for (int j0 = 0; j0 < COLS; j0 += STEP)
    {
        const int at = j0 / STEP & 1;
        if (j0 + STEP < COLS) load_x(xv[at ^ 1], j0 + STEP);
        RTC_UNROLL
        for (int j = 0; j < STEP; ++j)
        {
            const float2 wf = rtc_h2_to_f2(w[j0 + j]);
            RTC_UNROLL
            for (int r = 0; r < M; ++r)
            {
                const float2 xf = rtc_h2_to_f2(xv[at][j][r]);
                sum[r] = fmaf(xf.x, wf.x, sum[r]);
                sum[r] = fmaf(xf.y, wf.y, sum[r]);
            }
        }
        // The loads after this step wait for its sums: the compiler otherwise puts all sums last, and x does not fit
        RTC_UNROLL
        for (int r = 0; r < M; ++r) asm volatile("" : "+v"(sum[r]));
    }
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        float v = sum[r];
        RTC_UNROLL
        for (int offset = 16; offset > 0; offset >>= 1) v += rtc_shfl_xor(v, offset);
        if (lane != 0 || r >= m) continue;
        if constexpr (sizeof(T) == 4) scores[r * E + row] = v;
        else scores[r * E + row] = rtc_det_f_to_h(v);
    }
}
#endif

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: routing_gemv_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(RGEMV_WARPS * 32)
void routing_gemv_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ gate_t,
    rtc_half* __restrict__ scores,
    const int k,
    const int E
)
{
    int warp = (int) threadIdx.x / 32;
    int lane = (int) threadIdx.x % 32;
    int row = (int) blockIdx.x * RGEMV_WARPS + warp;
    if (row >= E) return;

    const rtc_half2* x2 = (const rtc_half2*) x;
    const rtc_half2* w2 = (const rtc_half2*) (gate_t + (u64) row * (u64) k);

    float sum = 0.0f;
    for (int j = lane; j < k / 2; j += 32)
    {
        float2 xf = rtc_h2_to_f2(x2[j]);
        float2 wf = rtc_h2_to_f2(w2[j]);
        sum = fmaf(xf.x, wf.x, sum);
        sum = fmaf(xf.y, wf.y, sum);
    }

    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += rtc_shfl_down(sum, offset);

    if (lane == 0)
        scores[row] = rtc_det_f_to_h(sum);
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: routing_gemv_rows_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

#ifndef K_OUT_F32
#define K_OUT_F32 0
#endif
#ifndef K_RB
#define K_RB 1
#endif
#ifndef K_VEC16
#define K_VEC16 1
#endif

extern "C" __global__ __launch_bounds__(RGEMV_ROWS_THREADS)
void routing_gemv_rows_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ gate_t,
    void* __restrict__ scores,
    const int k,
    const int E,
    const int R_arg
)
{
    const int row_e = (int) blockIdx.x;
    if (row_e >= E) return;
    const int r0 = (int) blockIdx.y * K_RB;
    const int R = (K_RB == 1) ? 1 : RTC_MIN(K_RB, R_arg - r0);
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float sum[K_RB];
    RTC_UNROLL
    for (int r = 0; r < K_RB; ++r) sum[r] = 0.0f;

#if K_VEC16
    const int k8 = k >> 3;
    const uint4* x8 = (const uint4*) (x + (u64) r0 * (u64) k);
    const uint4* w8 = (const uint4*) (gate_t + (u64) row_e * (u64) k);
    for (int j = tid; j < k8; j += RGEMV_ROWS_THREADS)
    {
        uint4 wv = w8[j];
        const rtc_half2* wh = (const rtc_half2*) &wv;
        float2 wf0 = rtc_h2_to_f2(wh[0]);
        float2 wf1 = rtc_h2_to_f2(wh[1]);
        float2 wf2 = rtc_h2_to_f2(wh[2]);
        float2 wf3 = rtc_h2_to_f2(wh[3]);
        RTC_UNROLL
        for (int r = 0; r < K_RB; ++r)
        {
            if (K_RB == 1 || r < R)
            {
                uint4 xv = x8[(u64) r * (u64) k8 + (u64) j];
                const rtc_half2* xh = (const rtc_half2*) &xv;
                float2 xf0 = rtc_h2_to_f2(xh[0]);
                float2 xf1 = rtc_h2_to_f2(xh[1]);
                float2 xf2 = rtc_h2_to_f2(xh[2]);
                float2 xf3 = rtc_h2_to_f2(xh[3]);
                sum[r] = fmaf(xf0.x, wf0.x, sum[r]);
                sum[r] = fmaf(xf0.y, wf0.y, sum[r]);
                sum[r] = fmaf(xf1.x, wf1.x, sum[r]);
                sum[r] = fmaf(xf1.y, wf1.y, sum[r]);
                sum[r] = fmaf(xf2.x, wf2.x, sum[r]);
                sum[r] = fmaf(xf2.y, wf2.y, sum[r]);
                sum[r] = fmaf(xf3.x, wf3.x, sum[r]);
                sum[r] = fmaf(xf3.y, wf3.y, sum[r]);
            }
        }
    }
#else
    const int k2 = k >> 1;
    const rtc_half2* x2 = (const rtc_half2*) (x + (u64) r0 * (u64) k);
    const rtc_half2* w2 = (const rtc_half2*) (gate_t + (u64) row_e * (u64) k);
    for (int j = tid; j < k2; j += RGEMV_ROWS_THREADS)
    {
        float2 wf = rtc_h2_to_f2(w2[j]);
        RTC_UNROLL
        for (int r = 0; r < K_RB; ++r)
        {
            if (K_RB == 1 || r < R)
            {
                float2 xf = rtc_h2_to_f2(x2[(u64) r * (u64) k2 + (u64) j]);
                sum[r] = fmaf(xf.x, wf.x, sum[r]);
                sum[r] = fmaf(xf.y, wf.y, sum[r]);
            }
        }
    }
#endif

    __shared__ float sh_sum[RGEMV_ROWS_WARPS][K_RB];
    RTC_UNROLL
    for (int r = 0; r < K_RB; ++r)
    {
        if (K_RB == 1 || r < R)
        {
            float s = sum[r];
            RTC_UNROLL
            for (int offset = 16; offset > 0; offset >>= 1)
                s += rtc_shfl_down(s, offset);
            if (lane == 0) sh_sum[warp][r] = s;
        }
    }
    __syncthreads();

    if (tid < R)
    {
        const int r = tid;
        float s = sh_sum[0][r];
        RTC_UNROLL
        for (int w = 1; w < RGEMV_ROWS_WARPS; ++w)
            s += sh_sum[w][r];
        const u64 idx = (u64) (r0 + r) * (u64) E + (u64) row_e;
#if K_OUT_F32
        ((float*) scores)[idx] = s;
#else
        ((rtc_half*) scores)[idx] = rtc_det_f_to_h(s);
#endif
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 2: routing_ds3_nogroup_topk_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 2

#ifndef K_ACT
#define K_ACT 0
#endif

extern "C" __global__ __launch_bounds__(MAX_NUM_EXPERTS)
void routing_ds3_nogroup_topk_rtc
(
    const rtc_half* __restrict__ scores,
    const rtc_half* __restrict__ bias,
    i64* __restrict__ topk_indices,
    rtc_half* __restrict__ topk_weights,
    const float scaling_factor,
    const int num_experts,
    const int K,
    const int bsz
)
{
    (void) bsz;
    int row = (int) blockIdx.x;
    int t = (int) threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    bool mask = t < num_experts;

    scores += (u64) num_experts * (u64) row;
    topk_indices += (u64) K * (u64) row;
    topk_weights += (u64) K * (u64) row;

    extern __shared__ u8 sh[];
    float* sh_key = (float*) sh;
    float* sh_payload = sh_key + num_experts;

    if (mask)
    {
        float logit = rtc_h_to_f(scores[t]);
        float act = bias ? routing_act<K_ACT>(logit) : 0.0f;
        sh_key[t] = bias ? act + rtc_h_to_f(bias[t]) : logit;
        sh_payload[t] = bias ? act : logit;
    }
    __syncthreads();

    if (warp_id == 0)
    {
        float o;
        int out_idx;
        warp_topk_shared(sh_key, sh_payload, num_experts, K, o, out_idx);
        if (lane_id < K && !bias)
            o = routing_act<K_ACT>(o);

        float sum = rtc_warp_reduce_sum_first_k(o, K) + 1e-20f;
        if (lane_id < K)
        {
            topk_indices[lane_id] = (i64) out_idx;
            topk_weights[lane_id] = rtc_det_f_to_h(o * scaling_factor / sum);
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 3: routing_ds3_nogroup_rtc (radix-sort variant)
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 3

#ifndef K_ACT
#define K_ACT 0
#endif

extern "C" __global__ __launch_bounds__(MAX_NUM_EXPERTS)
void routing_ds3_nogroup_rtc
(
    const rtc_half* __restrict__ scores,
    const rtc_half* __restrict__ bias,
    i64* __restrict__ topk_indices,
    rtc_half* __restrict__ topk_weights,
    const float scaling_factor,
    const int num_experts,
    const int K,
    const int bsz
)
{
    (void) bsz;
    int row = (int) blockIdx.x;
    int t = (int) threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    int num_warps = RTC_CEIL_DIV(num_experts, 32);
    bool mask = t < num_experts;

    scores += (u64) num_experts * (u64) row;
    topk_indices += (u64) K * (u64) row;
    topk_weights += (u64) K * (u64) row;

    extern __shared__ u8 sh[];
    int K_ = K + (K & 1);
    float* sh_v = (float*) sh;
    float* sh_o = sh_v + K_ * num_warps;
    int* sh_idx = (int*) (sh_o + K_ * num_warps);
    int* perm = sh_idx + K_ * num_warps;
    float* reduce = (float*) (perm + 32 * num_warps);

    int idx = mask ? t : -1;
    float v = mask ? routing_act<K_ACT>(rtc_h_to_f(scores[t])) : 0.0f;
    float o = v;

    if (bias)
    {
        v += mask ? rtc_h_to_f(bias[t]) : 1e30f;

        float minv = v;
        RTC_UNROLL
        for (int offset = 16; offset > 0; offset >>= 1)
            minv = rtc_fminf(minv, rtc_shfl_down(minv, offset));
        if (lane_id == 0)
            reduce[warp_id] = minv;
        __syncthreads();

        if (warp_id == 0)
        {
            minv = lane_id < num_warps ? reduce[lane_id] : 1e30f;
            RTC_UNROLL
            for (int offset = 16; offset > 0; offset >>= 1)
                minv = rtc_fminf(minv, rtc_shfl_down(minv, offset));
            if (lane_id == 0)
                reduce[0] = minv;
        }
        __syncthreads();

        v -= reduce[0];
        if (!mask) v = 0.0f;
    }

    warp_radixsort_posf32_pl(v, o, idx, perm + warp_id * 32);

    while (num_warps > 1)
    {
        if (warp_id < num_warps && lane_id >= (32 - K))
        {
            int kpos = (32 - 1) - lane_id;
            sh_v[warp_id * K + kpos] = v;
            sh_o[warp_id * K + kpos] = o;
            sh_idx[warp_id * K + kpos] = idx;
        }
        __syncthreads();

        int num_experts_k = K * num_warps;
        num_warps = RTC_CEIL_DIV(num_experts_k, 32);

        if (warp_id < num_warps)
        {
            if (t < num_experts_k && mask)
            {
                v = sh_v[t];
                o = sh_o[t];
                idx = sh_idx[t];
            }
            else
            {
                v = 0.0f;
                o = 0.0f;
                idx = -1;
            }
            warp_radixsort_posf32_pl(v, o, idx, perm + warp_id * 32);
        }
        __syncthreads();
    }

    if (warp_id == 0)
    {
        float sum = rtc_warp_reduce_sum_last_k(o, K) + 1e-20f;
        o *= scaling_factor / sum;

        if (lane_id >= (32 - K))
        {
            int kpos = (32 - 1) - lane_id;
            topk_indices[kpos] = (i64) idx;
            topk_weights[kpos] = rtc_det_f_to_h(o);
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 4: routing_std_topk_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 4

#ifndef K_FP32
#define K_FP32 0
#endif

extern "C" __global__ __launch_bounds__(MAX_NUM_EXPERTS)
void routing_std_topk_rtc
(
    const void* __restrict__ scores_ptr,
    i64* __restrict__ topk_indices,
    rtc_half* __restrict__ topk_weights,
    const u16* __restrict__ per_expert_scale,
    const rtc_half* __restrict__ bias,
    int num_experts,
    int K,
    int bsz
)
{
    (void) bsz;
    int row = (int) blockIdx.x;
    int t = (int) threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    int num_warps = RTC_CEIL_DIV(num_experts, 32);

    u64 s_off = (u64) num_experts * (u64) row;
    topk_indices += (u64) K * (u64) row;
    topk_weights += (u64) K * (u64) row;

    extern __shared__ u8 sh[];
    float* sh_key = (float*) sh;
    float* max_red = sh_key + num_experts;

    bool mask = t < num_experts;
#if K_FP32
    float logit = mask ? ((const float*) scores_ptr)[s_off + (u64) t] : -1.0e30f;
#else
    float logit = mask ? rtc_h_to_f(((const rtc_half*) scores_ptr)[s_off + (u64) t]) : -1.0e30f;
#endif
    if (bias && mask)
        logit += rtc_h_to_f(bias[t]);
    if (mask)
        sh_key[t] = logit;

    float max_logit = rtc_warp_reduce_max_f(logit);
    max_logit = rtc_shfl(max_logit, 0);
    if (num_warps > 1)
    {
        if (lane_id == 0) max_red[warp_id] = max_logit;
        __syncthreads();
        max_logit = lane_id < num_warps ? max_red[lane_id] : -1.0e30f;
        max_logit = rtc_warp_reduce_max_f(max_logit);
        max_logit = rtc_shfl(max_logit, 0);
    }
    __syncthreads();

    if (warp_id == 0)
    {
        float e;
        int out_idx;
        if (num_experts <= 128)
            warp_topk_shared<4, false>(sh_key, nullptr, num_experts, K, e, out_idx);
        else if (num_experts <= 256)
            warp_topk_shared<8, false>(sh_key, nullptr, num_experts, K, e, out_idx);
        else
            warp_topk_shared<MAX_NUM_EXPERTS / 32, false>(sh_key, nullptr, num_experts, K, e, out_idx);
        e = lane_id < K ? rtc_exp_det(e - max_logit) : 0.0f;
        float sum = rtc_warp_reduce_sum_first_k(e, K) + 1e-20f;
        e /= sum;

        if (lane_id < K)
        {
            if (per_expert_scale)
                e *= rtc_bf16_to_f(per_expert_scale[out_idx]);
            topk_indices[lane_id] = (i64) out_idx;
            topk_weights[lane_id] = rtc_det_f_to_h(e);
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 5: routing_std_rtc (radix-sort variant)
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 5

extern "C" __global__ __launch_bounds__(MAX_NUM_EXPERTS)
void routing_std_rtc
(
    const rtc_half* __restrict__ scores,
    i64* __restrict__ topk_indices,
    rtc_half* __restrict__ topk_weights,
    const u16* __restrict__ per_expert_scale,
    int num_experts,
    int K,
    int bsz
)
{
    (void) bsz;
    int row = (int) blockIdx.x;
    int t = (int) threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    int num_warps = RTC_CEIL_DIV(num_experts, 32);

    scores += (u64) num_experts * (u64) row;
    topk_indices += (u64) K * (u64) row;
    topk_weights += (u64) K * (u64) row;

    extern __shared__ u8 sh[];
    int K_ = K + (K & 1);
    rtc_half* sh_v = (rtc_half*) sh;
    int* sh_idx = (int*) (sh_v + K_ * num_warps);
    int* perm = sh_idx + K_ * num_warps;
    rtc_half* max_red = sh_v;

    const rtc_half neg_max = rtc_h_from_u16(0xfbffu);
    rtc_half max_logit = t < num_experts ? scores[t] : neg_max;
    max_logit = rtc_warp_reduce_max_h(max_logit);
    max_logit = rtc_h_from_u16((u16) rtc_shfl((u32) max_logit.raw, 0));

    if (num_warps > 1)
    {
        max_red[warp_id] = max_logit;
        __syncthreads();
        max_logit = lane_id < num_warps ? max_red[lane_id] : neg_max;
        max_logit = rtc_warp_reduce_max_h(max_logit);
        max_logit = rtc_h_from_u16((u16) rtc_shfl((u32) max_logit.raw, 0));
        __syncthreads();
    }

    int idx = t < num_experts ? t : -1;
    rtc_half v = t < num_experts ? rtc_h_sub(scores[t], max_logit) : neg_max;

    warp_radixsort_posf16(v, idx, perm + warp_id * 32);

    while (num_warps > 1)
    {
        if (warp_id < num_warps && lane_id < K)
        {
            sh_v[warp_id * K + lane_id] = v;
            sh_idx[warp_id * K + lane_id] = idx;
        }
        __syncthreads();

        int num_experts_k = K * num_warps;
        num_warps = RTC_CEIL_DIV(num_experts_k, 32);

        if (warp_id < num_warps)
        {
            if (t < num_experts_k)
            {
                v = sh_v[t];
                idx = sh_idx[t];
            }
            else
            {
                v = neg_max;
                idx = -1;
            }
            warp_radixsort_posf16(v, idx, perm + warp_id * 32);
        }
        __syncthreads();
    }

    if (warp_id == 0)
    {
        float e = rtc_exp_det(rtc_h_to_f(v));
        float sum = rtc_warp_reduce_sum_first_k(e, K) + 1e-20f;
        e /= sum;

        if (lane_id < K)
        {
            if (per_expert_scale)
                e *= rtc_bf16_to_f(per_expert_scale[idx]);
            topk_indices[lane_id] = (i64) idx;
            topk_weights[lane_id] = rtc_det_f_to_h(e);
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 6: routing_ds3_group_topk_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 6

#ifndef K_ACT
#define K_ACT 0
#endif
#ifndef K_LOGIT_BIAS
#define K_LOGIT_BIAS 0
#endif

extern "C" __global__ __launch_bounds__(MAX_NUM_EXPERTS)
void routing_ds3_group_topk_rtc
(
    const float* __restrict__ scores,
    const float* __restrict__ bias,
    i64* __restrict__ topk_indices,
    rtc_half* __restrict__ topk_weights,
    const float scaling_factor,
    const int num_experts,
    const int K,
    const int n_group,
    const int topk_group
)
{
    int row = (int) blockIdx.x;
    int t = (int) threadIdx.x;
    int lane_id = t & 31;
    int warp_id = t >> 5;
    int num_warps = (int) blockDim.x / 32;
    bool mask = t < num_experts;
    const int group_size = num_experts / n_group;

    scores += (u64) num_experts * (u64) row;
    topk_indices += (u64) K * (u64) row;
    topk_weights += (u64) K * (u64) row;

    extern __shared__ u8 sh[];
    float* sh_key = (float*) sh;
    float* sh_payload = sh_key + num_experts;
    float* sh_gscore = sh_payload + num_experts;
    int* sh_gsel = (int*) (sh_gscore + n_group);

    if (mask)
    {
        float logit = scores[t];
        float act = routing_act<K_ACT>(logit);
        float key = K_LOGIT_BIAS ? logit : act;
        sh_key[t] = bias ? key + bias[t] : key;
        sh_payload[t] = act;
    }
    if (t < n_group) sh_gsel[t] = 0;
    __syncthreads();

    for (int g = warp_id; g < n_group; g += num_warps)
    {
        const float* gk = sh_key + g * group_size;
        float b1 = -1.0e30f, b2 = -1.0e30f;
        for (int j = lane_id; j < group_size; j += 32)
        {
            float v = gk[j];
            if (v > b1) { b2 = b1; b1 = v; }
            else if (v > b2) { b2 = v; }
        }
        float m1 = b1;
        RTC_UNROLL
        for (int offset = 16; offset > 0; offset >>= 1)
            m1 = rtc_fmaxf(m1, rtc_shfl_xor(m1, offset));
        u32 holders = rtc_ballot(b1 == m1);
        int holder = rtc_ffs(holders) - 1;
        float rest = (lane_id == holder) ? b2 : b1;
        float m2 = rest;
        RTC_UNROLL
        for (int offset = 16; offset > 0; offset >>= 1)
            m2 = rtc_fmaxf(m2, rtc_shfl_xor(m2, offset));
        if (lane_id == 0)
            sh_gscore[g] = m1 + (m2 > -1.0e29f ? m2 : 0.0f);
    }
    __syncthreads();

    if (warp_id == 0)
    {
        for (int k = 0; k < topk_group; ++k)
        {
            float best = -1.0e30f;
            int best_g = -1;
            for (int g = lane_id; g < n_group; g += 32)
            {
                float v = sh_gsel[g] ? -1.0e30f : sh_gscore[g];
                if (v > best) { best = v; best_g = g; }
            }
            float dummy = 0.0f;
            warp_reduce_best_f32(best, dummy, best_g);
            if (lane_id == 0 && best_g >= 0) sh_gsel[best_g] = 1;
            rtc_syncwarp();
        }
    }
    __syncthreads();

    if (mask && !sh_gsel[t / group_size])
        sh_key[t] = -1.0e30f;
    __syncthreads();

    if (warp_id == 0)
    {
        float o;
        int out_idx;
        warp_topk_shared(sh_key, sh_payload, num_experts, K, o, out_idx);
        float sum = rtc_warp_reduce_sum_first_k(o, K) + 1e-20f;
        if (lane_id < K)
        {
            topk_indices[lane_id] = (i64) out_idx;
            topk_weights[lane_id] = rtc_det_f_to_h(o * scaling_factor / sum);
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 7: routing_gemv_f32_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 7

extern "C" __global__ __launch_bounds__(RGEMV_WARPS * 32)
void routing_gemv_f32_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ gate_t,
    float* __restrict__ scores,
    const int k,
    const int E
)
{
    int warp = (int) threadIdx.x / 32;
    int lane = (int) threadIdx.x % 32;
    int row = (int) blockIdx.x * RGEMV_WARPS + warp;
    if (row >= E) return;
#if RTC_ROCM
    if constexpr (K_COLS > 0) { routing_rows_ahead<1, K_COLS>(x, gate_t, scores, E, 1, row, lane); return; }
#endif

    const rtc_half2* x2 = (const rtc_half2*) x;
    const rtc_half2* w2 = (const rtc_half2*) (gate_t + (u64) row * (u64) k);

    float sum = 0.0f;
    for (int j = lane; j < k / 2; j += 32)
    {
        float2 xf = rtc_h2_to_f2(x2[j]);
        float2 wf = rtc_h2_to_f2(w2[j]);
        sum = fmaf(xf.x, wf.x, sum);
        sum = fmaf(xf.y, wf.y, sum);
    }

    RTC_UNROLL
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += rtc_shfl_down(sum, offset);

    if (lane == 0)
        scores[row] = sum;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 8: routing_gemm_f32_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 8

extern "C" __global__ __launch_bounds__(RGEMM32_WARPS * 32)
void routing_gemm_f32_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ gate_t,
    float* __restrict__ scores,
    const int k,
    const int E,
    const int R
)
{
    int warp = (int) threadIdx.x / 32;
    int lane = (int) threadIdx.x % 32;
    int e0 = ((int) blockIdx.x * RGEMM32_WARPS + warp) * RGEMM32_ET;
    int r0 = (int) blockIdx.y * RGEMM32_RT;
    if (e0 >= E) return;

    const rtc_half2* xp[RGEMM32_RT];
    const rtc_half2* wp[RGEMM32_ET];
    RTC_UNROLL
    for (int i = 0; i < RGEMM32_RT; ++i)
        xp[i] = (const rtc_half2*) (x + (u64) RTC_MIN(r0 + i, R - 1) * (u64) k);
    RTC_UNROLL
    for (int j = 0; j < RGEMM32_ET; ++j)
        wp[j] = (const rtc_half2*) (gate_t + (u64) RTC_MIN(e0 + j, E - 1) * (u64) k);

    float acc[RGEMM32_RT][RGEMM32_ET];
    RTC_UNROLL
    for (int i = 0; i < RGEMM32_RT; ++i)
        RTC_UNROLL
        for (int j = 0; j < RGEMM32_ET; ++j)
            acc[i][j] = 0.0f;

    for (int c = lane; c < k / 2; c += 32)
    {
        float2 xf[RGEMM32_RT];
        float2 wf[RGEMM32_ET];
        RTC_UNROLL
        for (int i = 0; i < RGEMM32_RT; ++i) xf[i] = rtc_h2_to_f2(xp[i][c]);
        RTC_UNROLL
        for (int j = 0; j < RGEMM32_ET; ++j) wf[j] = rtc_h2_to_f2(wp[j][c]);
        RTC_UNROLL
        for (int i = 0; i < RGEMM32_RT; ++i)
        {
            RTC_UNROLL
            for (int j = 0; j < RGEMM32_ET; ++j)
            {
                acc[i][j] = fmaf(xf[i].x, wf[j].x, acc[i][j]);
                acc[i][j] = fmaf(xf[i].y, wf[j].y, acc[i][j]);
            }
        }
    }

    RTC_UNROLL
    for (int i = 0; i < RGEMM32_RT; ++i)
    {
        RTC_UNROLL
        for (int j = 0; j < RGEMM32_ET; ++j)
        {
            float sum = acc[i][j];
            RTC_UNROLL
            for (int offset = 16; offset > 0; offset >>= 1)
                sum += rtc_shfl_down(sum, offset);
            if (lane == 0 && r0 + i < R && e0 + j < E)
                scores[(u64) (r0 + i) * (u64) E + (u64) (e0 + j)] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 9: routing_gemv_rows_f32_rdna_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 9

#ifndef K_RT
#define K_RT 2
#endif

extern "C" __global__ __launch_bounds__(RGEMV_WARPS * 32)
void routing_gemv_rows_f32_rdna_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ gate_t,
    float* __restrict__ scores,
    const int k,
    const int E
)
{
    int warp = (int) threadIdx.x / 32;
    int lane = (int) threadIdx.x % 32;
    int row = (int) blockIdx.x * RGEMV_WARPS + warp;
    if (row >= E) return;
#if RTC_ROCM
    if constexpr (K_COLS > 0) { routing_rows_ahead<K_RT, K_COLS>(x, gate_t, scores, E, K_RT, row, lane); return; }
#endif

    const rtc_half2* w2 = (const rtc_half2*) (gate_t + (u64) row * (u64) k);
    const rtc_half2* x2 = (const rtc_half2*) x;
    const int k2 = k / 2;

    float sum[K_RT];
    RTC_UNROLL
    for (int i = 0; i < K_RT; ++i) sum[i] = 0.0f;

    for (int j = lane; j < k2; j += 32)
    {
        float2 wf = rtc_h2_to_f2(w2[j]);
        RTC_UNROLL
        for (int i = 0; i < K_RT; ++i)
        {
            float2 xf = rtc_h2_to_f2(x2[(u64) i * (u64) k2 + (u64) j]);
            sum[i] = fmaf(xf.x, wf.x, sum[i]);
            sum[i] = fmaf(xf.y, wf.y, sum[i]);
        }
    }

    RTC_UNROLL
    for (int i = 0; i < K_RT; ++i)
    {
        float v = sum[i];
        RTC_UNROLL
        for (int offset = 16; offset > 0; offset >>= 1)
            v += rtc_shfl_down(v, offset);
        if (lane == 0)
            scores[(u64) i * (u64) E + (u64) row] = v;
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 10: routing_gemv_rdna_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 10

#ifndef K_M
#define K_M 1
#endif

extern "C" __global__ __launch_bounds__(RG_RDNA_WARPS * 32)
void routing_gemv_rdna_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ gate_t,
    rtc_half* __restrict__ scores,
    const int k,
    const int E,
    const int m
)
{
    int warp = (int) threadIdx.x / 32;
    int lane = (int) threadIdx.x % 32;
    int row = (int) blockIdx.x * RG_RDNA_WARPS + warp;
    if (row >= E) return;
#if RTC_ROCM
    if constexpr (K_COLS > 0) { routing_rows_ahead<K_M, K_COLS>(x, gate_t, scores, E, m, row, lane); return; }
#endif

    const int k2 = k / 2;
    const rtc_half2* x2 = (const rtc_half2*) x;
    const rtc_half2* w2 = (const rtc_half2*) (gate_t + (u64) row * (u64) k);

    float sum[K_M];
    RTC_UNROLL
    for (int r = 0; r < K_M; ++r) sum[r] = 0.0f;

    int j0 = lane;
    for (; j0 + 32 * (RG_RDNA_U - 1) < k2; j0 += 32 * RG_RDNA_U)
    {
        rtc_half2 w[RG_RDNA_U];
        RTC_UNROLL
        for (int u = 0; u < RG_RDNA_U; ++u) w[u] = w2[j0 + 32 * u];
        RTC_UNROLL
        for (int u = 0; u < RG_RDNA_U; ++u)
        {
            float2 wf = rtc_h2_to_f2(w[u]);
            RTC_UNROLL
            for (int r = 0; r < K_M; ++r)
            {
                if (r >= m) break;
                float2 xf = rtc_h2_to_f2(x2[(u64) r * (u64) k2 + (u64) (j0 + 32 * u)]);
                sum[r] = fmaf(xf.x, wf.x, sum[r]);
                sum[r] = fmaf(xf.y, wf.y, sum[r]);
            }
        }
    }
    for (int j = j0; j < k2; j += 32)
    {
        float2 wf = rtc_h2_to_f2(w2[j]);
        RTC_UNROLL
        for (int r = 0; r < K_M; ++r)
        {
            if (r >= m) break;
            float2 xf = rtc_h2_to_f2(x2[(u64) r * (u64) k2 + (u64) j]);
            sum[r] = fmaf(xf.x, wf.x, sum[r]);
            sum[r] = fmaf(xf.y, wf.y, sum[r]);
        }
    }

    RTC_UNROLL
    for (int r = 0; r < K_M; ++r)
    {
        if (r >= m) break;
        float s = sum[r];
        RTC_UNROLL
        for (int offset = 16; offset > 0; offset >>= 1)
            s += rtc_shfl_down(s, offset);
        if (lane == 0)
            scores[(u64) r * (u64) E + (u64) row] = rtc_det_f_to_h(s);
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 11: routing_gemv_rdna_w16_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 11

#ifndef K_U
#define K_U 8
#endif

extern "C" __global__ __launch_bounds__(RGW_WARPS * 32)
void routing_gemv_rdna_w16_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ gate_t,
    rtc_half* __restrict__ scores,
    const int k,
    const int E
)
{
    extern __shared__ u32 rg_sh[];
    const int row = (int) blockIdx.x * RGW_WARPS + (int) threadIdx.x / 32;
    float sum = routing_gemv_rdna_w16_row<K_U>(x, gate_t, k, row, row < E, rg_sh);
    if (row < E && ((int) threadIdx.x % 32) == 0)
        scores[row] = rtc_det_f_to_h(sum);
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 12: routing_ds3_nogroup_fused_rdna_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 12

#ifndef K_ACT
#define K_ACT 0
#endif
#ifndef K_U
#define K_U 8
#endif

extern "C" __global__ __launch_bounds__(RGW_WARPS * 32)
void routing_ds3_nogroup_fused_rdna_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ gate_t,
    rtc_half* __restrict__ scores,
    const rtc_half* __restrict__ bias,
    i64* __restrict__ topk_indices,
    rtc_half* __restrict__ topk_weights,
    i32* __restrict__ counter,
    const float scaling_factor,
    const int k,
    const int num_experts,
    const int K
)
{
    extern __shared__ u32 rg_sh[];
    __shared__ int sh_last;
    const int t = (int) threadIdx.x;
    const int lane_id = t & 31;
    const int warp_id = t >> 5;
    const int row = (int) blockIdx.x * RGW_WARPS + warp_id;

    float sum = routing_gemv_rdna_w16_row<K_U>(x, gate_t, k, row, row < num_experts, rg_sh);
    if (row < num_experts && lane_id == 0)
        scores[row] = rtc_det_f_to_h(sum);

    rtc_threadfence();
    __syncthreads();
    if (t == 0)
    {
        i32 old = rtc_atomic_add_i32(counter, 1);
        sh_last = (old == (i32) gridDim.x - 1);
    }
    __syncthreads();
    if (!sh_last) return;
    rtc_threadfence();
    if (t == 0) *counter = 0;

    float* sh_key = (float*) rg_sh;
    float* sh_payload = sh_key + num_experts;
    __syncthreads();
    for (int e = t; e < num_experts; e += RGW_WARPS * 32)
    {
        float logit = rtc_h_to_f(scores[e]);
        float act = bias ? routing_act<K_ACT>(logit) : 0.0f;
        sh_key[e] = bias ? act + rtc_h_to_f(bias[e]) : logit;
        sh_payload[e] = bias ? act : logit;
    }
    __syncthreads();

    if (warp_id == 0)
    {
        float o;
        int out_idx;
        warp_topk_shared(sh_key, sh_payload, num_experts, K, o, out_idx);
        if (lane_id < K && !bias)
            o = routing_act<K_ACT>(o);

        float s = rtc_warp_reduce_sum_first_k(o, K) + 1e-20f;
        if (lane_id < K)
        {
            topk_indices[lane_id] = (i64) out_idx;
            topk_weights[lane_id] = rtc_det_f_to_h(o * scaling_factor / s);
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 13: moe_split_map_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 13

extern "C" __global__ __launch_bounds__(256)
void moe_split_map_rtc
(
    i64* __restrict__ sel,
    const i64* __restrict__ map,
    float* __restrict__ hist,
    i64* __restrict__ sel_cpu,
    const int n,
    const int first_cpu_slot
)
{
    int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= n) return;
    i64 r = sel[i];
    if (hist) rtc_atomic_add_f32(&hist[r], 1.0f);
    i64 p = map[r];
    sel_cpu[i] = p >= (i64) first_cpu_slot ? p - (i64) first_cpu_slot : -1;
    sel[i] = p;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 14: moe_split_issue_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 14

extern "C" __global__ __launch_bounds__(1024)
void moe_split_issue_rtc
(
    i64* __restrict__ sel,
    const i64* __restrict__ map,
    float* __restrict__ hist,
    const rtc_half* __restrict__ y,
    const rtc_half* __restrict__ w,
    i32* __restrict__ h_sel,
    rtc_half* __restrict__ h_x,
    rtc_half* __restrict__ h_w,
    i32* __restrict__ dev_count,
    const int n,
    const int rows,
    const int h_,
    const int hi,
    const int first_cpu,
    const int slot_idx
)
{
    __shared__ i32 s_any;
    const int t = (int) threadIdx.x;
    if (t == 0) s_any = 0;
    __syncthreads();

    int any = 0;
    for (int i = t; i < n; i += 1024)
    {
        i64 p = sel[i];
        if (map)
        {
            rtc_atomic_add_f32(&hist[p], 1.0f);
            p = map[p];
            sel[i] = p;
        }
        i32 lc = p >= (i64) first_cpu ? (i32) (p - (i64) first_cpu) : -1;
        h_sel[i] = lc;
        any |= (lc >= 0);
    }
    if (any) rtc_sh_atomic_or_i32(&s_any, 1);
    __syncthreads();
    if (t == 0) dev_count[slot_idx] = s_any;
    if (!s_any)
    {
        rtc_threadfence_system();
        return;
    }

    for (int i = t; i < n; i += 1024)
        h_w[i] = w[i];

    if ((h_ & 7) == 0 && (hi & 7) == 0)
    {
        const int h8 = h_ >> 3, hi8 = hi >> 3;
        const int4* y4 = (const int4*) y;
        int4* x4 = (int4*) h_x;
        const int4 z = make_int4(0, 0, 0, 0);
        const int total = rows * hi8;
        for (int i = t; i < total; i += 1024)
        {
            const int row = i / hi8;
            const int c = i - row * hi8;
            x4[i] = c < h8 ? y4[row * h8 + c] : z;
        }
    }
    else
    {
        const int total = rows * hi;
        for (int i = t; i < total; i += 1024)
        {
            const int row = i / hi;
            const int c = i - row * hi;
            h_x[i] = c < h_ ? y[row * h_ + c] : rtc_h_from_u16(0u);
        }
    }
    rtc_threadfence_system();
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 15: moe_split_collect_add_vec4_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 15

extern "C" __global__ __launch_bounds__(256)
void moe_split_collect_add_vec4_rtc
(
    float4* __restrict__ final_out,
    const float4* __restrict__ h_out,
    const i32* __restrict__ dev_count,
    const int total4,
    const int h4,
    const int ho4,
    const int slot_idx,
    const int num_workers,
    const u64 worker_stride4,
    const int accumulate
)
{
    if (dev_count && dev_count[slot_idx] == 0) return;
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= total4) return;
    const int row = i / h4;
    const int c = i - row * h4;
    const u64 elem_off = (u64) row * (u64) ho4 + (u64) c;
    float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int w = 0; w < num_workers; ++w)
    {
        const float4* src = h_out + (u64) w * worker_stride4 + elem_off;
        float4 v;
#if !RTC_ROCM
        asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(src));
#else
        const volatile float* vf = (const volatile float*) src;
        v.x = vf[0]; v.y = vf[1]; v.z = vf[2]; v.w = vf[3];
#endif
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (accumulate)
    {
        float4 dst = final_out[i];
        dst.x += acc.x; dst.y += acc.y; dst.z += acc.z; dst.w += acc.w;
        final_out[i] = dst;
    }
    else
    {
        final_out[i] = acc;
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 16: moe_split_collect_add_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 16

extern "C" __global__ __launch_bounds__(256)
void moe_split_collect_add_rtc
(
    float* __restrict__ final_out,
    const float* __restrict__ h_out,
    const i32* __restrict__ dev_count,
    const int total,
    const int h_,
    const int ho,
    const int slot_idx,
    const int num_workers,
    const u64 worker_stride_f,
    const int accumulate
)
{
    if (dev_count && dev_count[slot_idx] == 0) return;
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= total) return;
    const int row = i / h_;
    const int c = i - row * h_;
    const u64 elem_off = (u64) row * (u64) ho + (u64) c;
    float acc = 0.0f;
    for (int w = 0; w < num_workers; ++w)
    {
        const volatile float* vo = h_out + (u64) w * worker_stride_f;
        acc += vo[elem_off];
    }
    if (accumulate) final_out[i] += acc;
    else final_out[i] = acc;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 17: routing_sel_norm_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 17

extern "C" __global__ __launch_bounds__(32)
void routing_sel_norm_rtc
(
    const rtc_half* __restrict__ scores,
    const i64* __restrict__ selected,
    rtc_half* __restrict__ weights,
    const float scaling_factor,
    const int num_experts,
    const int K,
    const int act_fn
)
{
    int row = (int) blockIdx.x;
    int lane = (int) threadIdx.x;

    float o = 0.0f;
    if (lane < K)
    {
        int e = RTC_MAX(0, RTC_MIN((int) selected[row * K + lane], num_experts - 1));
        float logit = rtc_h_to_f(scores[row * num_experts + e]);
        o = act_fn == ROUTING_ACT_SQRTSP ?
            routing_act<ROUTING_ACT_SQRTSP>(logit) :
            routing_act<ROUTING_ACT_SIGMOID>(logit);
    }

    float sum = rtc_warp_reduce_sum_first_k(o, K) + 1e-20f;
    if (lane < K)
        weights[row * K + lane] = rtc_det_f_to_h(o * scaling_factor / sum);
}

#endif
