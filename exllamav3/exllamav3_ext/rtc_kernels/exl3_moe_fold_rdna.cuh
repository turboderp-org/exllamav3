// Runtime-compiled ROCm RDNA folded & fused-rotation MoE decode kernels
// (EXL3_ROCM_MOE_SH_FOLD & EXL3_MOE_DEC_FUSE_IN).
//
// Compile-time defines:
//   KERNEL_KIND == 0: exl3_moe_dec_dot_fold_rtc (EXL3_ROCM_MOE_SH_FOLD)
//     K_BITS, K_C_FP32, K_CB, K_WARPS, K_FUSE (1=gu, 2=down), K_MR (1 or 2),
//     K_FOLD_TMAX (2 or 4), K_SH_BITS (2..8)
//   KERNEL_KIND == 1: exl3_moe_dec_dot_fx_rtc   (EXL3_MOE_DEC_FUSE_IN)
//     K_BITS, K_C_FP32, K_CB, K_WARPS, K_FUSE (1=gu, 2=down)

#include "rtc_gemv_rdna_core.cuh"

#ifndef KERNEL_KIND
    #define KERNEL_KIND 0
#endif

#if RTC_ROCM

namespace exl3_moe_fold_rtc_ns {

struct MoeFoldSkip
{
    const i64* sel;
    int min_e;
    int max_e;
};

RTC_INLINE int moe_local(i64 e, int min_e, int max_e)
{
    if (min_e < 0) return (int) e;
    return (e >= min_e && e < max_e) ? (int) (e - min_e) : -1;
}

template <int bits, int cb, int M>
RTC_INLINE void dot_tile_direct_mr
(
    const rtc_half* __restrict__ A,
    const int lda,
    const u16* __restrict__ B,
    const int n_tiles,
    const int tile_n,
    const int lane,
    const int kb_begin,
    const int kb_end,
    float* out,
    const int rows_valid = M
)
{
    constexpr int tile_elements = RtcExl3Width<bits>::tile_u16;
    const int r0 = (lane & 3) * 2;
    const RtcDqLaneMeta<RtcExl3Width<bits>::ka, RtcExl3Width<bits>::half> dq_meta(lane);
    const int row_last = rows_valid - 1;
    int a_row[M];
    RTC_UNROLL
    for (int r = 0; r < M; ++r) a_row[r] = (r < row_last ? r : row_last) * lda;

    float accA[M], accB[M];
    RTC_UNROLL
    for (int r = 0; r < M; ++r) { accA[r] = 0.0f; accB[r] = 0.0f; }

    for (int k_tile = kb_begin; k_tile < kb_end; ++k_tile)
    {
        const u32* b_ptr = (const u32*) (B + (k_tile * n_tiles + tile_n) * tile_elements);
        RtcFragB frag0, frag1;
        rtc_dq_dispatch_pre<RtcExl3Width<bits>::ka, cb, RtcExl3Width<bits>::half>(b_ptr, dq_meta, frag0, frag1);
        RTC_UNROLL
        for (int r = 0; r < M; ++r)
        {
            const rtc_half2* a2 = (const rtc_half2*) (A + a_row[r] + k_tile * 16);
            rtc_half2 a01 = a2[r0 >> 1];
            rtc_half2 a89 = a2[(r0 + 8) >> 1];
            accA[r] = rtc_exl3_fdot2(a01, frag0[0], accA[r]);
            accA[r] = rtc_exl3_fdot2(a89, frag0[1], accA[r]);
            accB[r] = rtc_exl3_fdot2(a01, frag1[0], accB[r]);
            accB[r] = rtc_exl3_fdot2(a89, frag1[1], accB[r]);
        }
    }
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        accA[r] += rtc_shfl_down(accA[r], 2);
        accA[r] += rtc_shfl_down(accA[r], 1);
        accB[r] += rtc_shfl_down(accB[r], 2);
        accB[r] += rtc_shfl_down(accB[r], 1);
        float vA = rtc_shfl(accA[r], (lane & 7) * 4);
        float vB = rtc_shfl(accB[r], (lane & 7) * 4);
        out[r] = (lane & 8) ? vB : vA;
    }
}

template <bool c_fp32, int M, int STRIDE = M>
RTC_INLINE void fused_epilogue_mr_batch
(
    const float* acc,
    const int tpb,
    void* Cb,
    const i64 row_off,
    const int ldc,
    const int rows_valid,
    const int tile_n,
    const int lane,
    const rtc_half* __restrict__ svh,
    int* seg_counter
)
{
    if (lane < 16)
    {
        for (int t = 0; t < tpb; ++t)
        {
            RTC_UNROLL
            for (int r = 0; r < M; ++r)
            {
                if (r >= rows_valid) break;
                const i64 out_idx = row_off + (i64) r * ldc + (tile_n + t) * 16 + lane;
                if constexpr (c_fp32)
                    ((float*) Cb)[out_idx] = acc[t * STRIDE + r];
                else
                    ((rtc_half*) Cb)[out_idx] = rtc_f_to_h(acc[t * STRIDE + r]);
            }
        }
    }

    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, tpb);
    old = rtc_shfl(old, 0);
    if (old != 8 - tpb) return;

    __threadfence();
    if (lane == 0) *seg_counter = 0;
    const int seg = tile_n / 8;
    const float r_scale = 0.088388347648f;
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        if (r >= rows_valid) break;
        const i64 seg_off = row_off + (i64) r * ldc + (i64) seg * 128;
        if constexpr (c_fp32)
            rtc_exl3_gemv_had_out_128_f(((float*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
        else
            rtc_exl3_gemv_had_out_128_h(((rtc_half*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
    }
}

template <bool WITH_SHARED = true>
RTC_INLINE void moe_fold_reduce
(
    float* C, const int size_n, const int seg, const int lane, const int S, const int num_tokens,
    const MoeFoldSkip skip, float* out_dst = nullptr, const int out_ld = 0
)
{
    const int top_k = S / num_tokens;
    const int col0 = seg * 128 + lane;
    constexpr int KMAX = 16;
    for (int t = 0; t < num_tokens; ++t)
    {
        const float* C_ = C + (i64) t * top_k * size_n + col0;
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (skip.sel && top_k <= KMAX)
        {
            const i64* sel_t = skip.sel + t * top_k;
            bool loc[KMAX];
            float v[KMAX][4];
            RTC_UNROLL
            for (int jj = 0; jj < KMAX; ++jj)
            {
                loc[jj] = jj < top_k && moe_local(sel_t[jj], skip.min_e, skip.max_e) >= 0;
                if (loc[jj])
                    RTC_UNROLL
                    for (int c = 0; c < 4; ++c) v[jj][c] = C_[(i64) jj * size_n + c * 32];
            }
            RTC_UNROLL
            for (int jj = 0; jj < KMAX; ++jj)
                if (loc[jj])
                    RTC_UNROLL
                    for (int c = 0; c < 4; ++c) sum[c] += v[jj][c];
        }
        else
        {
            for (int jj = 0; jj < top_k; ++jj)
            {
                RTC_UNROLL
                for (int c = 0; c < 4; ++c) sum[c] += C_[c * 32];
                C_ += size_n;
            }
        }
        if constexpr (WITH_SHARED)
        {
            const float* Cs = C + (i64) (S + t) * size_n + col0;
            RTC_UNROLL
            for (int c = 0; c < 4; ++c) sum[c] += Cs[c * 32];
        }
        if (out_dst)
        {
            RTC_UNROLL
            for (int c = 0; c < 4; ++c)
            {
                const int col = col0 + c * 32;
                if (col < out_ld)
                    out_dst[(i64) t * out_ld + col] = sum[c];
            }
        }
        else
        {
            RTC_UNROLL
            for (int c = 0; c < 4; ++c) C[(i64) t * size_n + col0 + c * 32] = sum[c];
        }
    }
}

template <int STRIDE = 1, bool WITH_SHARED = true>
RTC_INLINE void moe_fold_epilogue_batch
(
    const float* acc, const int tpb, float* C, const i64 row_off, const int size_n, const int tile_n, const int lane,
    const rtc_half* __restrict__ svh, const float scale, int* seg_counter, int* red_counter,
    const int red_target, const int num_tokens, const int S, const MoeFoldSkip skip,
    float* out_dst = nullptr, const int out_ld = 0
)
{
    if (lane < 16)
        for (int t = 0; t < tpb; ++t)
            C[row_off + (tile_n + t) * 16 + lane] = acc[t * STRIDE];
    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, tpb);
    old = rtc_shfl(old, 0);
    if (old != 8 - tpb) return;
    __threadfence();
    if (lane == 0) *seg_counter = 0;
    const int seg = tile_n / 8;
    rtc_exl3_gemv_had_out_128_f(C + row_off + (i64) seg * 128, svh + seg * 128, scale, lane);
    __threadfence();
    if (lane == 0) old = atomicAdd(red_counter, 1);
    old = rtc_shfl(old, 0);
    if (old != red_target - 1) return;
    __threadfence();
    if (lane == 0) *red_counter = 0;
    moe_fold_reduce<WITH_SHARED>(C, size_n, seg, lane, S, num_tokens, skip, out_dst, out_ld);
}

template <bool WITH_SHARED = true>
RTC_INLINE void moe_fold_zero_epilogue_batch
(
    float* C, const i64 row_off, const int size_n, const int tile_n, const int tpb, const int lane,
    int* seg_counter, int* red_counter, const int red_target, const int num_tokens,
    float* out_dst = nullptr, const int out_ld = 0
)
{
    const MoeFoldSkip none = {nullptr, 0, 0};
    if (lane < 16)
        for (int t = 0; t < tpb; ++t)
            C[row_off + (tile_n + t) * 16 + lane] = 0.0f;
    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, tpb);
    old = rtc_shfl(old, 0);
    if (old != 8 - tpb) return;
    __threadfence();
    if (lane == 0) *seg_counter = 0;
    __threadfence();
    if (lane == 0) old = atomicAdd(red_counter, 1);
    old = rtc_shfl(old, 0);
    if (old != red_target - 1) return;
    __threadfence();
    if (lane == 0) *red_counter = 0;
    moe_fold_reduce<WITH_SHARED>(C, size_n, tile_n / 8, lane, WITH_SHARED ? (red_target - num_tokens) : red_target, num_tokens, none, out_dst, out_ld);
}

template <int bits, int cb, int WARPS_PER_BLOCK, int M, bool A_LDS>
RTC_INLINE void dot_tile_splitk_t4
(
    const rtc_half* __restrict__ A, const int lda,
    const u16* __restrict__ B, const int size_k, const int n_tiles, const int tile_n0,
    const int warp_id, const int lane, float* sh_red, float* out, const int rows_valid = M
)
{
    constexpr int T = 4;
    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int kb0 = rtc_exl3_uni(warp_id) * chunk;
    const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;

    float acc[T * M];
    RTC_UNROLL
    for (int i = 0; i < T * M; ++i) acc[i] = 0.0f;
    if (kb0 < kb1)
    {
        rtc_exl3_gemv_dot_tile_tiles<bits, cb, M, A_LDS, rtc_exl3_tiles_u_splitk<bits, M, T>(), T>(
            A, lda, B, n_tiles, tile_n0, lane, kb0, kb1, acc, rows_valid);
    }

    if (lane < 16)
    {
        RTC_UNROLL
        for (int i = 0; i < T * M; ++i)
            sh_red[(warp_id * T * M + i) * 16 + lane] = acc[i];
    }
    __syncthreads();

    if (warp_id == 0 && lane < 16)
    {
        RTC_UNROLL
        for (int i = 0; i < T * M; ++i)
        {
            float total = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < WARPS_PER_BLOCK; ++w)
                total += sh_red[(w * T * M + i) * 16 + lane];
            out[i] = total;
        }
    }
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M, bool A_LDS, int T, bool WITH_SHARED = true>
RTC_INLINE void mr_body_fold
(
    const rtc_half* __restrict__ A,
    const int lda,
    const u16* __restrict__ B,
    const int size_k,
    const int n_tiles_j,
    const int tile_n,
    void* Cb,
    const i64 row_off,
    const int ldc,
    const int rows_valid,
    const rtc_half* __restrict__ svh,
    int* seg_counters,
    const int warp_id,
    const int lane,
    const int core,
    const int tpb,
    const float w_scale = 0.0f,
    int* red_counters = nullptr,
    const int red_target = 0,
    const int size_n = 0,
    const int num_tokens = 1,
    float* out_dst = nullptr,
    const int out_ld = 0,
    const bool fold = false,
    const int fold_S = 0,
    const MoeFoldSkip fold_skip = {nullptr, 0, 0}
)
{
    extern __shared__ char shared_mem[];
    float* sh_red = (float*) shared_mem;

    float acc[T * M];
    if constexpr (T == 4)
    {
        dot_tile_splitk_t4<bits, cb, WARPS_PER_BLOCK, M, A_LDS>(
            A, lda, B, size_k, n_tiles_j, tile_n, warp_id, lane, sh_red, acc, rows_valid);
    }
    else
    {
        rtc_exl3_gemv_dot_tile_splitk_t<bits, cb, WARPS_PER_BLOCK, M, A_LDS, T>(
            core, tpb, A, lda, B, size_k, n_tiles_j, tile_n, warp_id, lane, sh_red, acc,
            [&](int tn, int k0, int k1, float* o)
            {
                dot_tile_direct_mr<bits, cb, M>(A, lda, B, n_tiles_j, tn, lane, k0, k1, o, rows_valid);
            },
            rows_valid
        );
    }
    if (warp_id != 0) return;
    if constexpr (M == 1)
    {
        if (red_counters)
        {
            if (fold)
            {
                moe_fold_epilogue_batch<1, WITH_SHARED>(
                    acc, tpb, (float*) Cb, row_off, size_n, tile_n, lane, svh, w_scale,
                    seg_counters + tile_n / 8, red_counters + tile_n / 8,
                    red_target, num_tokens, fold_S, fold_skip, out_dst, out_ld);
            }
            else
            {
                rtc_exl3_gemv_fused_epilogue_batch<c_fp32>(
                    acc, tpb, Cb, row_off, size_n, tile_n, lane, svh, w_scale,
                    seg_counters + tile_n / 8, red_counters + tile_n / 8,
                    red_target, num_tokens, out_dst, out_ld);
            }
            return;
        }
    }
    fused_epilogue_mr_batch<c_fp32, M, M>(
        acc, tpb, Cb, row_off, ldc, rows_valid, tile_n, lane, svh,
        seg_counters + tile_n / 8);
}

RTC_INLINE rtc_half4 moe_act_128
(
    const rtc_half* __restrict__ gu,
    const i64 off,
    const i64 up_off,
    const float act_limit,
    const int lane
)
{
    rtc_half4 g = ((const rtc_half4*) (gu + off))[lane];
    rtc_half4 u = ((const rtc_half4*) (gu + up_off + off))[lane];

    auto silu_mul = [&](rtc_half2 gx, rtc_half2 uy) -> rtc_half2
    {
        float2 gf = rtc_h2_to_f2(gx);
        float2 uf = rtc_h2_to_f2(uy);
        float x0 = gf.x * (1.0f / (1.0f + __expf(-gf.x)));
        float x1 = gf.y * (1.0f / (1.0f + __expf(-gf.y)));
        float y0 = uf.x;
        float y1 = uf.y;
        if (act_limit != 0.0f)
        {
            y0 = rtc_fminf(rtc_fmaxf(y0, -act_limit), act_limit);
            y1 = rtc_fminf(rtc_fmaxf(y1, -act_limit), act_limit);
            x0 = rtc_fminf(x0, act_limit);
            x1 = rtc_fminf(x1, act_limit);
        }
        return rtc_f2_to_h2(x0 * y0, x1 * y1);
    };

    rtc_half4 a;
    a.x = silu_mul(g.x, u.x);
    a.y = silu_mul(g.y, u.y);
    return a;
}

RTC_INLINE void moe_had_in_128_v
(
    rtc_half4 v,
    rtc_half* output_ptr,
    const rtc_half* __restrict__ scale,
    const int lane
)
{
    rtc_half4 scales = ((const rtc_half4*) scale)[lane];
    v.x = rtc_exl3_pin_h2(rtc_h2_mul(v.x, scales.x));
    v.y = rtc_exl3_pin_h2(rtc_h2_mul(v.y, scales.y));

    float v0 = rtc_h2_lo_f(v.x);
    float v1 = rtc_h2_hi_f(v.x);
    float v2 = rtc_h2_lo_f(v.y);
    float v3 = rtc_h2_hi_f(v.y);
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    rtc_shuffle_had_f4x32(h0, h1, h2, h3, lane);
    const float r_scale = 0.088388347648f;
    v.x = rtc_f2_to_h2(h0 * r_scale, h1 * r_scale);
    v.y = rtc_f2_to_h2(h2 * r_scale, h3 * r_scale);
    ((rtc_half4*) output_ptr)[lane] = v;
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int FUSE, int M, int T, bool WITH_SHARED = true>
RTC_INLINE void moe_fold_group_dot
(
    RtcExl3GemvMrParams* __restrict__ pb,
    const rtc_half* __restrict__ sh_a,
    const u16* __restrict__ B,
    const rtc_half* __restrict__ svh,
    const rtc_half* __restrict__ weights,
    void* __restrict__ C,
    float* __restrict__ out_dst,
    const int out_ld,
    const int* gs,
    const int cnt,
    const int row_base,
    const int size_k,
    const int size_n,
    const int tile_n,
    const int core,
    const int tpb,
    const int warp_id,
    const int lane,
    const int red_target,
    const int B_tok,
    const int S,
    const MoeFoldSkip skip
)
{
    extern __shared__ char shared_mem[];
    float* sh_red = (float*) shared_mem;
    const int n_tiles = size_n / 16;
    const int n_segs = size_n / 128;
    float acc[T * M];
    if constexpr (T == 4)
    {
        dot_tile_splitk_t4<bits, cb, WARPS_PER_BLOCK, M, true>(
            sh_a, size_k, B, size_k, n_tiles, tile_n, warp_id, lane, sh_red, acc, cnt);
    }
    else
    {
        rtc_exl3_gemv_dot_tile_splitk_t<bits, cb, WARPS_PER_BLOCK, M, true, T>(
            core, tpb, sh_a, size_k, B, size_k, n_tiles, tile_n, warp_id, lane, sh_red, acc,
            [&](int tn, int k0, int k1, float* o)
            {
                dot_tile_direct_mr<bits, cb, M>(sh_a, size_k, B, n_tiles, tn, lane, k0, k1, o, cnt);
            },
            cnt
        );
    }
    if (warp_id != 0) return;
    RTC_UNROLL
    for (int r = 0; r < M; ++r)
    {
        if (r >= cnt) break;
        const int jr = row_base + gs[r];
        const i64 row_off = (i64) jr * size_n;
        if constexpr (FUSE == 2)
        {
            moe_fold_epilogue_batch<M, WITH_SHARED>(
                acc + r, tpb, (float*) C, row_off, size_n, tile_n, lane, svh,
                0.088388347648f * rtc_h_to_f(weights[jr]),
                pb->seg_counters + jr * n_segs + tile_n / 8, pb->red_counters + tile_n / 8,
                red_target, B_tok, S, skip, out_dst, out_ld);
        }
        else
        {
            fused_epilogue_mr_batch<c_fp32, 1, M>(
                acc + r, tpb, C, row_off, size_n, 1, tile_n, lane, svh,
                pb->seg_counters + jr * n_segs + tile_n / 8);
        }
    }
}

}  // namespace exl3_moe_fold_rtc_ns

// =============================================================================
// KERNEL_KIND 0: exl3_moe_dec_dot_fold_rtc (EXL3_ROCM_MOE_SH_FOLD)
// =============================================================================
#if KERNEL_KIND == 0

#ifndef K_BITS
    #define K_BITS 4
#endif
#ifndef K_C_FP32
    #define K_C_FP32 0
#endif
#ifndef K_CB
    #define K_CB 2
#endif
#ifndef K_WARPS
    #define K_WARPS 8
#endif
#ifndef K_FUSE
    #define K_FUSE 1
#endif
#ifndef K_MR
    #define K_MR 1
#endif
#ifndef K_FOLD_TMAX
    #define K_FOLD_TMAX 2
#endif
#ifndef K_SH_BITS
    #define K_SH_BITS 4
#endif

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_moe_dec_dot_fold_rtc
(
    RtcExl3GemvMrParams* __restrict__ pb,
    const u64* __restrict__ B_list,
    const u64* __restrict__ svh_list,
    const i64* __restrict__ sel,
    const rtc_half* __restrict__ weights,
    const rtc_half* __restrict__ A_src,
    void* __restrict__ C,
    float* __restrict__ out_dst,
    const int out_ld,
    const int size_k,
    const int size_n,
    const int S,
    const int E,
    const int num_tokens,
    const int core,
    const int tpb,
    const int min_e,
    const int max_e,
    const u64* __restrict__ suh_list,
    const int top_k,
    const float act_limit,
    const u64* __restrict__ sh_B,
    const u64* __restrict__ sh_svh,
    const u64* __restrict__ sh_suh,
    rtc_half* __restrict__ sh_gu,
    const int I_sh,
    const float sh_act_limit,
    const rtc_half* __restrict__ y,
    const rtc_half* __restrict__ gate_w,
    const int Hi,
    const int fast_dn_i
)
{
    using namespace exl3_moe_fold_rtc_ns;
    constexpr int bits = K_BITS;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int cb = K_CB;
    constexpr int WARPS_PER_BLOCK = K_WARPS;
    constexpr int FUSE = K_FUSE;
    constexpr int MR = K_MR;
    constexpr int FOLD_TMAX = K_FOLD_TMAX;
    constexpr int SH_BITS = K_SH_BITS;
    const bool fast_dn = (fast_dn_i != 0);

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;
    const int n_segs = size_n / 128;
    const int B = num_tokens;
    const int routed_slots = FUSE == 1 ? 2 * S : S;
    const int red_target = (FUSE == 2 && fast_dn) ? pb->fold_red_target : S + B;
    const MoeFoldSkip skip = {fast_dn ? sel : nullptr, min_e, max_e};

    auto shared_gate = [&](const int t) -> float
    {
        float acc = 0.0f;
        for (int h = lane; h < Hi; h += 32)
            acc += rtc_h_to_f(y[(i64) t * Hi + h]) * rtc_h_to_f(gate_w[h]);
        for (int o = 16; o > 0; o >>= 1) acc += rtc_shfl_xor(acc, o);
        return 1.0f / (1.0f + __expf(-acc));
    };

    if constexpr (FUSE == 1)
    {
        if (fast_dn && blockIdx.y == 0)
        {
            if (warp_id == 0 && gate_w && (int) blockIdx.x < B)
            {
                const float g = shared_gate(blockIdx.x);
                if (lane == 0) pb->fold_gate[blockIdx.x] = g;
            }
            if (warp_id == 1 && blockIdx.x == 0)
            {
                int n = 0;
                for (int i = lane; i < S; i += 32) n += moe_local(sel[i], min_e, max_e) >= 0 ? 1 : 0;
                for (int o = 16; o > 0; o >>= 1) n += rtc_shfl_xor(n, o);
                if (lane == 0) pb->fold_red_target = n + B;
            }
        }
    }

    extern __shared__ char shared_mem[];
    rtc_half* sh_a = (rtc_half*) (shared_mem + WARPS_PER_BLOCK * MR * FOLD_TMAX * 16 * sizeof(float));

    auto rotate = [&](const int k, auto seg_fn)
    {
        const int num_k_tiles = k / 16;
        const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        if ((chunk & 7) == 0)
        {
            const int kb0 = rtc_exl3_uni(warp_id) * chunk;
            const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;
            if (kb0 < kb1)
                for (int seg = kb0 / 8; seg < (kb1 + 7) / 8; ++seg) seg_fn(seg);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        }
        else
        {
            const int num_segs = k / 128;
            for (int seg = warp_id; seg < num_segs; seg += WARPS_PER_BLOCK) seg_fn(seg);
            __syncthreads();
        }
    };

    if (j < routed_slots)
    {
        const int n_tiles = size_n / 16;
        const int js = j < S ? j : j - S;
        const int e_loc = moe_local(sel[js], min_e, max_e);
        const i64 row_off = (i64) j * size_n;
        if (e_loc < 0)
        {
            if (fast_dn) return;
            if constexpr (FUSE == 2)
                if (warp_id == 0)
                    moe_fold_zero_epilogue_batch(
                        (float*) C, row_off, size_n, tile_n, tpb, lane,
                        pb->seg_counters + j * n_segs + tile_n / 8,
                        pb->red_counters + tile_n / 8, red_target, B, out_dst, out_ld);
            return;
        }
        const int mat = e_loc + (j < S ? 0 : E);
        const rtc_half* suh = (const rtc_half*) suh_list[mat];
        if constexpr (MR > 1)
        {
            int gs[MR];
            int cnt = 0;
            int before = 0;
            for (int c0 = 0; c0 < S; c0 += 32)
            {
                const int i = c0 + lane;
                const bool m = i < S && moe_local(sel[i], min_e, max_e) == e_loc;
                u32 bm = (u32) rtc_ballot(m);
                const int lo = js - c0;
                const u32 below = lo <= 0 ? 0u : (lo >= 32 ? 0xffffffffu : ((1u << lo) - 1u));
                before += rtc_popc(bm & below);
                bm &= ~below;
                while (bm && cnt < MR)
                {
                    const int idx = c0 + rtc_ffs(bm) - 1;
                    RTC_UNROLL
                    for (int r = 0; r < MR; ++r) if (r == cnt) gs[r] = idx;
                    ++cnt;
                    bm &= bm - 1;
                }
            }
            if (before % MR != 0) return;
            if (cnt > 1)
            {
                const int row_base = j - js;
                RTC_UNROLL
                for (int r = 0; r < MR; ++r)
                {
                    if (r >= cnt) break;
                    const int jr = row_base + gs[r];
                    rtc_half* dst = sh_a + r * size_k;
                    if constexpr (FUSE == 1)
                        rotate(size_k, [&](int seg) {
                            rtc_exl3_gemv_had_in_128(A_src + (i64) (gs[r] / top_k) * size_k + seg * 128,
                                                     dst + seg * 128, suh + seg * 128, lane);
                        });
                    else
                        rotate(size_k, [&](int seg) {
                            rtc_half4 a = moe_act_128(A_src, (i64) jr * size_k + seg * 128,
                                                      (i64) S * size_k, act_limit, lane);
                            moe_had_in_128_v(a, dst + seg * 128, suh + seg * 128, lane);
                        });
                }
                const u16* Bm = (const u16*) B_list[mat];
                const rtc_half* svh = (const rtc_half*) svh_list[mat];
                moe_fold_group_dot<bits, c_fp32, cb, WARPS_PER_BLOCK, FUSE, MR, FOLD_TMAX>(
                    pb, sh_a, Bm, svh, weights, C, out_dst, out_ld, gs, cnt, row_base, size_k, size_n, tile_n,
                    core, tpb, warp_id, lane, red_target, B, S, skip);
                return;
            }
        }
        if constexpr (FUSE == 1)
            rotate(size_k, [&](int seg) {
                rtc_exl3_gemv_had_in_128(A_src + (i64) (js / top_k) * size_k + seg * 128,
                                         sh_a + seg * 128, suh + seg * 128, lane);
            });
        else
            rotate(size_k, [&](int seg) {
                rtc_half4 a = moe_act_128(A_src, (i64) j * size_k + seg * 128,
                                          (i64) S * size_k, act_limit, lane);
                moe_had_in_128_v(a, sh_a + seg * 128, suh + seg * 128, lane);
            });
        if constexpr (FUSE == 2)
        {
            const float w_scale = 0.088388347648f * rtc_h_to_f(weights[j]);
            mr_body_fold<bits, c_fp32, cb, WARPS_PER_BLOCK, 1, true, FOLD_TMAX>(
                sh_a, size_k, (const u16*) B_list[mat], size_k, n_tiles, tile_n,
                C, row_off, size_n, 1, (const rtc_half*) svh_list[mat],
                pb->seg_counters + j * n_segs, warp_id, lane, core, tpb,
                w_scale, pb->red_counters, red_target, size_n, B, out_dst, out_ld, true, S, skip);
        }
        else
        {
            mr_body_fold<bits, c_fp32, cb, WARPS_PER_BLOCK, 1, true, FOLD_TMAX>(
                sh_a, size_k, (const u16*) B_list[mat], size_k, n_tiles, tile_n,
                C, row_off, size_n, 1, (const rtc_half*) svh_list[mat],
                pb->seg_counters + j * n_segs, warp_id, lane, core, tpb);
        }
        return;
    }

    // Shared expert slots
    if constexpr (FUSE == 1)
    {
        const int js2 = j - routed_slots;
        const int w = js2 / B;
        const int t = js2 - w * B;
        const int n_tiles_sh = I_sh / 16;
        if (tile_n >= n_tiles_sh) return;
        const rtc_half* suh = (const rtc_half*) sh_suh[w];
        rotate(size_k, [&](int seg) {
            rtc_exl3_gemv_had_in_128(A_src + (i64) t * size_k + seg * 128, sh_a + seg * 128, suh + seg * 128, lane);
        });
        mr_body_fold<SH_BITS, false, cb, WARPS_PER_BLOCK, 1, true, FOLD_TMAX>(
            sh_a, size_k, (const u16*) sh_B[w], size_k, n_tiles_sh, tile_n,
            sh_gu, (i64) js2 * I_sh, I_sh, 1, (const rtc_half*) sh_svh[w],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb);
    }
    else
    {
        const int t = j - routed_slots;
        const int n_tiles = size_n / 16;
        const rtc_half* suh = (const rtc_half*) sh_suh[0];
        rotate(I_sh, [&](int seg) {
            rtc_half4 a = moe_act_128(sh_gu, (i64) t * I_sh + seg * 128, (i64) B * I_sh, sh_act_limit, lane);
            moe_had_in_128_v(a, sh_a + seg * 128, suh + seg * 128, lane);
        });
        float g = 1.0f;
        if (gate_w) g = fast_dn ? pb->fold_gate[t] : shared_gate(t);
        mr_body_fold<SH_BITS, c_fp32, cb, WARPS_PER_BLOCK, 1, true, FOLD_TMAX>(
            sh_a, I_sh, (const u16*) sh_B[0], I_sh, n_tiles, tile_n,
            C, (i64) j * size_n, size_n, 1, (const rtc_half*) sh_svh[0],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb,
            0.088388347648f * g, pb->red_counters, red_target, size_n, B, out_dst, out_ld, true, S, skip);
    }
}

// =============================================================================
// KERNEL_KIND 1: exl3_moe_dec_dot_fx_rtc (EXL3_MOE_DEC_FUSE_IN, routed-only 2-launch)
// =============================================================================
#elif KERNEL_KIND == 1

#ifndef K_BITS
    #define K_BITS 4
#endif
#ifndef K_C_FP32
    #define K_C_FP32 0
#endif
#ifndef K_CB
    #define K_CB 2
#endif
#ifndef K_WARPS
    #define K_WARPS 8
#endif
#ifndef K_FUSE
    #define K_FUSE 1
#endif
#ifndef K_MR
    #define K_MR 1
#endif
#ifndef K_FOLD_TMAX
    #define K_FOLD_TMAX 2
#endif

extern "C" __global__
__launch_bounds__(K_WARPS * 32)
__attribute__((amdgpu_flat_work_group_size(K_WARPS * 32, K_WARPS * 32)))
void exl3_moe_dec_dot_fx_rtc
(
    RtcExl3GemvMrParams* __restrict__ pb,
    const u64* __restrict__ B_list,
    const u64* __restrict__ svh_list,
    const i64* __restrict__ sel,
    const rtc_half* __restrict__ weights,
    const rtc_half* __restrict__ A_src,
    void* __restrict__ C,
    float* __restrict__ out_dst,
    const int out_ld,
    const int size_k,
    const int size_n,
    const int S,
    const int E,
    const int num_tokens,
    const int core,
    const int tpb,
    const int min_e,
    const int max_e,
    const u64* __restrict__ suh_list,
    const int top_k,
    const float act_limit
)
{
    using namespace exl3_moe_fold_rtc_ns;
    constexpr int bits = K_BITS;
    constexpr bool c_fp32 = (K_C_FP32 != 0);
    constexpr int cb = K_CB;
    constexpr int WARPS_PER_BLOCK = K_WARPS;
    constexpr int FUSE = K_FUSE;
    constexpr int MR = K_MR;
    constexpr int FOLD_TMAX = K_FOLD_TMAX;

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;
    const int n_segs = size_n / 128;
    const int B = num_tokens;
    const int n_tiles = size_n / 16;
    const int js = j < S ? j : j - S;
    const int e_loc = moe_local(sel[js], min_e, max_e);
    const i64 row_off = (i64) j * size_n;
    const MoeFoldSkip skip = {nullptr, min_e, max_e};

    if (e_loc < 0)
    {
        if constexpr (FUSE == 2)
            if (warp_id == 0)
                moe_fold_zero_epilogue_batch<false>(
                    (float*) C, row_off, size_n, tile_n, tpb, lane,
                    pb->seg_counters + j * n_segs + tile_n / 8,
                    pb->red_counters + tile_n / 8, S, B, out_dst, out_ld);
        return;
    }

    extern __shared__ char shared_mem[];
    rtc_half* sh_a = (rtc_half*) (shared_mem + WARPS_PER_BLOCK * MR * FOLD_TMAX * 16 * sizeof(float));

    auto rotate = [&](const int k, auto seg_fn)
    {
        const int num_k_tiles = k / 16;
        const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        if ((chunk & 7) == 0)
        {
            const int kb0 = rtc_exl3_uni(warp_id) * chunk;
            const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;
            if (kb0 < kb1)
                for (int seg = kb0 / 8; seg < (kb1 + 7) / 8; ++seg) seg_fn(seg);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        }
        else
        {
            const int num_segs = k / 128;
            for (int seg = warp_id; seg < num_segs; seg += WARPS_PER_BLOCK) seg_fn(seg);
            __syncthreads();
        }
    };

    const int mat = e_loc + (j < S ? 0 : E);
    const rtc_half* suh = (const rtc_half*) suh_list[mat];
    if constexpr (MR > 1)
    {
        int gs[MR];
        int cnt = 0;
        int before = 0;
        for (int c0 = 0; c0 < S; c0 += 32)
        {
            const int i = c0 + lane;
            const bool m = i < S && moe_local(sel[i], min_e, max_e) == e_loc;
            u32 bm = (u32) rtc_ballot(m);
            const int lo = js - c0;
            const u32 below = lo <= 0 ? 0u : (lo >= 32 ? 0xffffffffu : ((1u << lo) - 1u));
            before += rtc_popc(bm & below);
            bm &= ~below;
            while (bm && cnt < MR)
            {
                const int idx = c0 + rtc_ffs(bm) - 1;
                RTC_UNROLL
                for (int r = 0; r < MR; ++r) if (r == cnt) gs[r] = idx;
                ++cnt;
                bm &= bm - 1;
            }
        }
        if (before % MR != 0) return;
        if (cnt > 1)
        {
            const int row_base = j - js;
            RTC_UNROLL
            for (int r = 0; r < MR; ++r)
            {
                if (r >= cnt) break;
                const int jr = row_base + gs[r];
                rtc_half* dst = sh_a + r * size_k;
                if constexpr (FUSE == 1)
                    rotate(size_k, [&](int seg) {
                        rtc_exl3_gemv_had_in_128(A_src + (i64) (gs[r] / top_k) * size_k + seg * 128,
                                                 dst + seg * 128, suh + seg * 128, lane);
                    });
                else
                    rotate(size_k, [&](int seg) {
                        rtc_half4 a = moe_act_128(A_src, (i64) jr * size_k + seg * 128,
                                                  (i64) S * size_k, act_limit, lane);
                        moe_had_in_128_v(a, dst + seg * 128, suh + seg * 128, lane);
                    });
            }
            const u16* Bm = (const u16*) B_list[mat];
            const rtc_half* svh = (const rtc_half*) svh_list[mat];
            moe_fold_group_dot<bits, c_fp32, cb, WARPS_PER_BLOCK, FUSE, MR, FOLD_TMAX, false>(
                pb, sh_a, Bm, svh, weights, C, out_dst, out_ld, gs, cnt, row_base, size_k, size_n, tile_n,
                core, tpb, warp_id, lane, S, B, S, skip);
            return;
        }
    }
    if constexpr (FUSE == 1)
        rotate(size_k, [&](int seg) {
            rtc_exl3_gemv_had_in_128(A_src + (i64) (js / top_k) * size_k + seg * 128,
                                     sh_a + seg * 128, suh + seg * 128, lane);
        });
    else
        rotate(size_k, [&](int seg) {
            rtc_half4 a = moe_act_128(A_src, (i64) j * size_k + seg * 128,
                                      (i64) S * size_k, act_limit, lane);
            moe_had_in_128_v(a, sh_a + seg * 128, suh + seg * 128, lane);
        });
    if constexpr (FUSE == 2)
    {
        const float w_scale = 0.088388347648f * rtc_h_to_f(weights[j]);
        mr_body_fold<bits, c_fp32, cb, WARPS_PER_BLOCK, 1, true, FOLD_TMAX, false>(
            sh_a, size_k, (const u16*) B_list[mat], size_k, n_tiles, tile_n,
            C, row_off, size_n, 1, (const rtc_half*) svh_list[mat],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb,
            w_scale, pb->red_counters, S, size_n, B, out_dst, out_ld, true, S, skip);
    }
    else
    {
        mr_body_fold<bits, c_fp32, cb, WARPS_PER_BLOCK, 1, true, FOLD_TMAX, false>(
            sh_a, size_k, (const u16*) B_list[mat], size_k, n_tiles, tile_n,
            C, row_off, size_n, 1, (const rtc_half*) svh_list[mat],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb);
    }
}

#endif  // KERNEL_KIND

#endif  // RTC_ROCM
