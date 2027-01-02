// Self-contained NVRTC / hipRTC kernels for GatedDeltaNet / Mamba2 / KDA / GatedDeltaProduct / CausalConv1d:
//   KERNEL_KIND == 0:  gated_delta_net_fused_op_rtc        (K_MAX_HEAD_DIM)
//   KERNEL_KIND == 1:  gated_delta_net_fused_op_2_rtc      (K_ALOG_BF16)
//   KERNEL_KIND == 2:  mamba2_dt_op_rtc
//   KERNEL_KIND == 3:  cuda_recurrent_gated_delta_rule_rtc (K_MAX_HEAD_DIM, K_MODE, K_V_SPLIT, K_MAMBA2, K_STATE_HALF)
//   KERNEL_KIND == 4:  cuda_recurrent_gated_delta_rule_128_rtc (K_MODE, K_V_SPLIT, K_CHANNELWISE, K_STATE_HALF)
//   KERNEL_KIND == 5:  scan_replay_rtc                     (K_MAX_HEAD_DIM, K_V_SPLIT, K_MAMBA2, K_STATE_HALF)
//   KERNEL_KIND == 6:  scan_replay_128_rtc                 (K_V_SPLIT, K_CHANNELWISE, K_STATE_HALF)
//   KERNEL_KIND == 7:  mamba2_fused_op_rtc
//   KERNEL_KIND == 8:  conv1d_update_rtc                   (K_CONV, K_ACT, K_HISTORY, K_INCREMENTAL, K_TX, K_TS, K_TW, K_TO, K_TOKEN_MAJOR, K_DYN)
//   KERNEL_KIND == 9:  conv1d_settle_runs_rtc              (K_CONV, K_TX, K_TO, K_DYN, K_STACK)
//   KERNEL_KIND == 10: gated_delta_net_fused_op_3_rtc      (K_ALOG_BF16)
//   KERNEL_KIND == 11: gdn_ba_gemv_rtc
//   KERNEL_KIND == 12: gdn_ba_gemv_rows_rtc                (K_ROWS)
//   KERNEL_KIND == 13: gdn_ba_gate_gemv_rtc                (K_ALOG_BF16)
//   KERNEL_KIND == 14: gdn_ba_gate_gemv_rows_rtc           (K_ROWS, K_ALOG_BF16)
//   KERNEL_KIND == 15: gdn_lowrank_gemv_f_rtc
//   KERNEL_KIND == 16: kda_gate_op_rtc                     (K_ALOG_BF16)
//   KERNEL_KIND == 17: batched_conv_rewind_rtc
//   KERNEL_KIND == 18: gdp_ba_gate_op_rtc                  (K_DT_BF16, K_ALOG_BF16)
//   KERNEL_KIND == 19: gdp_pack_qkv_rtc
//   KERNEL_KIND == 20: gdp_expand_conv_rtc                 (K_VEC8)
//   KERNEL_KIND == 21: gdp_expand_qkv_rtc                  (K_VEC8)
//   KERNEL_KIND == 22: gdp_extract_last_step_rtc

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#define SUBK 4
#define CONV1D_MAX_K 16
#define CONV1D_NUM_THREADS 256
#define CONV1D_RUN 32
#define BA_GEMV_WARPS 8
#define LR_GEMV_WARPS 8
#define REPLAY_MAX_JOBS 48
#define REWIND_MAX_JOBS 64
#define REWIND_CONV_THREADS 256

#define SCAN_INPLACE 0
#define SCAN_SPEC 1
#define SCAN_REPLAY 2

// Round-toward-zero float -> bf16 (matches __float2bfloat16_rz)
RTC_INLINE u16 rtc_f_to_bf16_rz(float f)
{
    u32 u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16) ((u >> 16) | 0x0040u);
    return (u16) (u >> 16);
}

RTC_INLINE float gdn_sigmoid_fast_exp(float x)
{
    return 1.0f / (1.0f + __expf(-x));
}

RTC_INLINE float gdn_softplus(float x)
{
    if (x > 20.0f) return x;
    return log1pf(__expf(x));
}

template <int IS_BF16>
RTC_INLINE float gdn_load_f_or_bf16(const void* p, u64 idx)
{
    if constexpr (IS_BF16 != 0)
        return rtc_bf16_to_f(((const u16*) p)[idx]);
    else
        return ((const float*) p)[idx];
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: gated_delta_net_fused_op_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

#ifndef K_MAX_HEAD_DIM
#define K_MAX_HEAD_DIM 128
#endif

extern "C" __global__ __launch_bounds__(K_MAX_HEAD_DIM)
void gated_delta_net_fused_op_rtc
(
    const float* __restrict__ in_qkvz,
    const float* __restrict__ in_ba,
    const u16* __restrict__ dt_bias,
    const u16* __restrict__ a_log,
    u16* __restrict__ out_qkv,
    u16* __restrict__ out_z,
    u16* __restrict__ out_beta,
    float* __restrict__ out_g,
    const u64 B,
    const u64 S,
    const u64 Nk,
    const u64 Ng,
    const u64 Hk,
    const u64 Hv,
    const float beta_scale
)
{
    const u64 Nv   = Nk * Ng;
    const u64 Fseg = 2 * Hk + 2 * Ng * Hv;
    const u64 Fba  = 2 * Ng;
    const u64 Nlin = B * S * Nk;
    const u64 Fout = 2 * Nk * Hk + Nv * Hv;

    const u64 t = (u64) threadIdx.x;

    for (u64 linear = (u64) blockIdx.x; linear < Nlin; linear += (u64) gridDim.x)
    {
        const u64 kh = linear % Nk;
        const u64 s  = (linear / Nk) % S;
        const u64 b  = (linear / Nk) / S;

        const u64 base_qkvz = (((b * S) + s) * Nk + kh) * Fseg;
        const u64 base_ba   = (((b * S) + s) * Nk + kh) * Fba;

        const u64 q_feat0 = kh * Hk;
        if (t < Hk)
        {
            const float vq = in_qkvz[base_qkvz + t];
            const u64 f = q_feat0 + t;
            const u64 out_off = ((b * Fout) + f) * S + s;
            out_qkv[out_off] = rtc_f_to_bf16(vq);
        }

        const u64 k_in0 = Hk;
        const u64 k_feat0 = Nk * Hk + kh * Hk;
        if (t < Hk)
        {
            const float vk = in_qkvz[base_qkvz + k_in0 + t];
            const u64 f = k_feat0 + t;
            const u64 out_off = ((b * Fout) + f) * S + s;
            out_qkv[out_off] = rtc_f_to_bf16(vk);
        }

        const u64 v_in0 = 2 * Hk;
        const u64 z_in0 = 2 * Hk + Ng * Hv;
        const u64 v_feat_base = 2 * Nk * Hk;

        if (t < Hv)
        {
            for (u64 g = 0; g < Ng; ++g)
            {
                const u64 vhead = kh * Ng + g;
                const float vv = in_qkvz[base_qkvz + v_in0 + g * Hv + t];
                const u64 f = v_feat_base + vhead * Hv + t;
                const u64 out_v_off = ((b * Fout) + f) * S + s;
                out_qkv[out_v_off] = rtc_f_to_bf16(vv);

                const float vz = in_qkvz[base_qkvz + z_in0 + g * Hv + t];
                const u64 out_z_off = ((((b * S) + s) * Nv) + vhead) * Hv + t;
                out_z[out_z_off] = rtc_f_to_bf16(vz);
            }
        }

        if (t < Ng)
        {
            const u64 vhead = kh * Ng + t;
            const u64 out_va_off = ((b * S) + s) * Nv + vhead;

            const float bv = in_ba[base_ba + t];
            out_beta[out_va_off] = rtc_f_to_bf16(gdn_sigmoid_fast_exp(bv) * beta_scale);

            const float av = in_ba[base_ba + Ng + t];
            const float bi = rtc_bf16_to_f(dt_bias[out_va_off % Nv]);
            const float al = rtc_bf16_to_f(a_log[out_va_off % Nv]);
            out_g[out_va_off] = -gdn_softplus(av + bi) * __expf(al);
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: gated_delta_net_fused_op_2_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

#ifndef K_ALOG_BF16
#define K_ALOG_BF16 0
#endif

extern "C" __global__
void gated_delta_net_fused_op_2_rtc
(
    const float* __restrict__ in_b,
    const float* __restrict__ in_a,
    const u16* __restrict__ in_dt_bias,
    const void* __restrict__ in_a_log,
    u16* __restrict__ out_beta,
    float* __restrict__ out_g,
    const int B,
    const int S,
    const int H,
    const int rows_per_block,
    const float beta_scale
)
{
    const int t = (int) threadIdx.x % H;
    const int row = (int) blockIdx.x * rows_per_block + (int) threadIdx.x / H;
    if (row >= B * S) return;

    const u64 off = (u64) row * (u64) H + (u64) t;
    const float beta = gdn_sigmoid_fast_exp(in_b[off]) * beta_scale;
    const float dt_bias = rtc_bf16_to_f(in_dt_bias[t]);
    const float al = gdn_load_f_or_bf16<K_ALOG_BF16>(in_a_log, (u64) t);
    const float g = -gdn_softplus(in_a[off] + dt_bias) * __expf(al);

    out_beta[off] = rtc_f_to_bf16(beta);
    out_g[off] = g;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 2: mamba2_dt_op_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 2

extern "C" __global__
void mamba2_dt_op_rtc
(
    const float* __restrict__ in_dt,
    const float* __restrict__ in_dt_bias,
    const float* __restrict__ in_a_log,
    u16* __restrict__ out_dt,
    float* __restrict__ out_g,
    const int rows,
    const int H,
    const int rows_per_block,
    const float dt_min,
    const float dt_max
)
{
    const int t = (int) threadIdx.x % H;
    const int row = (int) blockIdx.x * rows_per_block + (int) threadIdx.x / H;
    if (row >= rows) return;

    const u64 off = (u64) row * (u64) H + (u64) t;
    float dtv = gdn_softplus(in_dt[off] + in_dt_bias[t]);
    dtv = rtc_fminf(rtc_fmaxf(dtv, dt_min), dt_max);
    out_g[off] = -__expf(in_a_log[t]) * dtv;
    out_dt[off] = rtc_f_to_bf16(dtv);
}

// ---------------------------------------------------------------------------
// Shared scan machinery for KERNEL_KIND 3, 4, 5, 6
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 3 || KERNEL_KIND == 4 || KERNEL_KIND == 5 || KERNEL_KIND == 6

struct RtcScanReplayJob
{
    u64 qkv;
    u64 g;
    u64 beta;
    u64 base;
    u64 scratch;
    u64 D;
    i32 prefix;
    i32 tstride;
};

struct RtcScanReplayJobBatch
{
    RtcScanReplayJob jobs[REPLAY_MAX_JOBS];
    i32 num_jobs;
};

static_assert(sizeof(RtcScanReplayJob) == 56, "RtcScanReplayJob ABI mismatch");
static_assert(sizeof(RtcScanReplayJobBatch) == 2696, "RtcScanReplayJobBatch ABI mismatch");

template <int STATE_HALF>
RTC_INLINE float state_ld(const void* base, u64 idx)
{
    if constexpr (STATE_HALF != 0)
        return rtc_h_to_f(((const rtc_half*) base)[idx]);
    else
        return ((const float*) base)[idx];
}

template <int STATE_HALF>
RTC_INLINE void state_st(void* base, u64 idx, float v)
{
    if constexpr (STATE_HALF != 0)
        ((rtc_half*) base)[idx] = rtc_f_to_h(v);
    else
        ((float*) base)[idx] = v;
}

struct ScanOperands
{
    const u16* qkv;
    const float* g;
    const u16* beta;
    void* read_state;
    void* final_state;
    u16* out;
    const float* D;
    int steps;
    int tstride;
};

template <int MODE, int STATE_HALF>
RTC_INLINE bool resolve_scan_operands
(
    ScanOperands& op,
    const u16* __restrict__ mixed_qkv,
    const float* __restrict__ g,
    const u16* __restrict__ beta,
    void* __restrict__ recurrent_state,
    u16* __restrict__ core_attn_out,
    const int seqlen,
    const u64 qkv_row,
    const u64 g_row,
    const u64 beta_row,
    const u64 out_row,
    const int* __restrict__ slots,
    const int* __restrict__ slots_in,
    const u64 slot_size,
    const float* __restrict__ D,
    const RtcScanReplayJobBatch* __restrict__ jobs
)
{
    const int bi = (int) blockIdx.x;
    if constexpr (MODE == SCAN_REPLAY)
    {
        if (bi >= jobs->num_jobs) return false;
        const RtcScanReplayJob& j = jobs->jobs[bi];
        op.qkv = (const u16*) j.qkv;
        op.g = (const float*) j.g;
        op.beta = (const u16*) j.beta;
        op.read_state = (void*) j.base;
        op.final_state = (void*) j.scratch;
        op.out = nullptr;
        op.D = (const float*) j.D;
        op.steps = j.prefix;
        op.tstride = j.tstride;
        return true;
    }
    op.qkv = mixed_qkv + (u64) bi * (u64) seqlen * qkv_row;
    op.g = g + (u64) bi * (u64) seqlen * g_row;
    op.beta = beta + (u64) bi * (u64) seqlen * beta_row;
    const int state_slot = slots ? slots[bi] : bi;
    constexpr u64 elem_bytes = (STATE_HALF != 0) ? 2ull : 4ull;
    op.final_state = (u8*) recurrent_state + (u64) state_slot * slot_size * elem_bytes;
    op.read_state = (MODE == SCAN_SPEC)
        ? (void*) ((u8*) recurrent_state + (u64) slots_in[bi] * slot_size * elem_bytes)
        : op.final_state;
    op.out = core_attn_out + (u64) bi * (u64) seqlen * out_row;
    op.D = D;
    op.steps = seqlen;
    op.tstride = 1;
    return true;
}

#if KERNEL_KIND == 3 || KERNEL_KIND == 5

template <int MAX_HEAD_DIM, int V_SPLIT, bool MAMBA2, int STATE_HALF>
RTC_INLINE void scan_body
(
    ScanOperands op,
    const int num_k_heads,
    const int num_v_heads,
    const int k_head_dim,
    const int v_head_dim,
    const float scale
)
{
    const int group = num_v_heads / num_k_heads;
    const u16* mixed_qkv = op.qkv;
    const float* g = op.g;
    const u16* beta = op.beta;
    u16* core_attn_out = op.out;
    const float* D = op.D;

    const int t = (int) threadIdx.x;
    const int bt = (int) threadIdx.y;
    const int bts = k_head_dim / SUBK;
    const int lane = t % 32;
    const int warp = t / 32;
    const int head = (int) blockIdx.y;
    const int k_head = head / group;
    const int v_chunk = (int) blockIdx.z;
    const int v_chunk_dim = v_head_dim / V_SPLIT;
    const int v_start = v_chunk * v_chunk_dim;

    __shared__ float sh_red[2][MAX_HEAD_DIM / 32];
    __shared__ float sh_k[MAX_HEAD_DIM];
    __shared__ float sh_q[MAX_HEAD_DIM];
    __shared__ float sh_dot1[SUBK][MAX_HEAD_DIM];
    __shared__ float sh_dot2[SUBK][MAX_HEAD_DIM];

    constexpr int MAX_BTS = MAX_HEAD_DIM / SUBK;
    float st[MAX_BTS];
    const u64 st_offset = (u64) head * (u64) (k_head_dim * v_head_dim)
                        + (u64) (v_start + t + bt * bts * v_head_dim);
    if (t < v_chunk_dim)
    {
        RTC_UNROLL
        for (int e = 0; e < MAX_BTS; ++e)
            if (e < bts) st[e] = state_ld<STATE_HALF>(op.read_state, st_offset + (u64) e * (u64) v_head_dim);
    }

    for (int s = 0; s < op.steps; ++s)
    {
        const u16* gl_q;
        const u16* gl_k;
        const u16* gl_v;
        if constexpr (MAMBA2)
        {
            gl_v = mixed_qkv + head * v_head_dim + v_start;
            gl_k = mixed_qkv + num_v_heads * v_head_dim + k_head * k_head_dim;
            gl_q = mixed_qkv + num_v_heads * v_head_dim + num_k_heads * k_head_dim + k_head * k_head_dim;
        }
        else
        {
            gl_q = mixed_qkv + k_head * k_head_dim;
            gl_k = mixed_qkv + (num_k_heads + k_head) * k_head_dim;
            gl_v = mixed_qkv + (2 * num_k_heads * k_head_dim) + head * v_head_dim + v_start;
        }

        float q = 0.0f, k = 0.0f;
        if (t < k_head_dim && bt == 0)
        {
            q = rtc_bf16_to_f(gl_q[t]);
            k = rtc_bf16_to_f(gl_k[t]);

            if constexpr (MAMBA2)
            {
                sh_k[t] = k;
                sh_q[t] = q;
            }
            else
            {
                float sumq = q * q;
                float sumk = k * k;
                RTC_UNROLL
                for (int offset = 16; offset > 0; offset /= 2)
                {
                    sumq += rtc_shfl_xor(sumq, offset);
                    sumk += rtc_shfl_xor(sumk, offset);
                }
                if (lane == 0)
                {
                    sh_red[0][warp] = sumq;
                    sh_red[1][warp] = sumk;
                }
            }
        }

        if constexpr (!MAMBA2)
        {
            __syncthreads();

            if (t < k_head_dim && bt == 0)
            {
                float sumq = lane < k_head_dim / 32 ? sh_red[0][lane] : 0.0f;
                float sumk = lane < k_head_dim / 32 ? sh_red[1][lane] : 0.0f;
                RTC_UNROLL
                for (int offset = 16; offset > 0; offset /= 2)
                {
                    sumq += rtc_shfl_xor(sumq, offset);
                    sumk += rtc_shfl_xor(sumk, offset);
                }

                q = q * rsqrtf(sumq + 1e-6f);
                k = k * rsqrtf(sumk + 1e-6f);
                sh_k[t] = k;
                sh_q[t] = q;
            }
        }

        __syncthreads();

        if constexpr (!MAMBA2)
        {
            if (t < v_chunk_dim)
            {
                float sum = 0.0f;
                float* sh_k_rd = sh_k + bt * bts;
                RTC_UNROLL
                for (int e = 0; e < MAX_BTS; ++e)
                    if (e < bts) sum = sum + sh_k_rd[e] * st[e];
                sh_dot1[bt][t] = sum;
            }
            __syncthreads();
        }

        if (t < v_chunk_dim)
        {
            const float g_h = __expf(g[head]);
            const float beta_h = rtc_bf16_to_f(beta[head]);

            float v = rtc_bf16_to_f(gl_v[t]);
            if constexpr (!MAMBA2)
            {
                float dot1 = 0.0f;
                RTC_UNROLL
                for (int si = 0; si < SUBK; ++si) dot1 += sh_dot1[si][t];
                v -= dot1 * g_h;
            }

            float v_out = 0.0f;
            float* sh_k_rd = sh_k + bt * bts;
            float* sh_q_rd = sh_q + bt * bts;

            RTC_UNROLL
            for (int e = 0; e < MAX_BTS; ++e)
            {
                if (e < bts)
                {
                    float state = st[e];
                    state = state * g_h + sh_k_rd[e] * v * beta_h;
                    st[e] = state;
                    v_out = v_out + sh_q_rd[e] * state;
                }
            }
            sh_dot2[bt][t] = v_out;
        }
        __syncthreads();

        if (t < v_chunk_dim && bt == 0 && core_attn_out)
        {
            u16* out = core_attn_out + head * v_head_dim + v_start;
            float v_out = 0.0f;
            RTC_UNROLL
            for (int si = 0; si < SUBK; ++si) v_out += sh_dot2[si][t];

            if constexpr (MAMBA2)
                out[t] = rtc_f_to_bf16_rz(v_out + D[head] * rtc_bf16_to_f(gl_v[t]));
            else
                out[t] = rtc_f_to_bf16_rz(v_out * scale);
        }

        mixed_qkv += (u64) op.tstride * (u64) (2 * k_head_dim * num_k_heads + v_head_dim * num_v_heads);
        g         += (u64) op.tstride * (u64) num_v_heads;
        beta      += (u64) op.tstride * (u64) num_v_heads;
        if (core_attn_out) core_attn_out += num_v_heads * v_head_dim;
    }

    if (t < v_chunk_dim && op.steps > 0)
    {
        RTC_UNROLL
        for (int e = 0; e < MAX_BTS; ++e)
            if (e < bts) state_st<STATE_HALF>(op.final_state, st_offset + (u64) e * (u64) v_head_dim, st[e]);
    }
}

#ifndef K_MAX_HEAD_DIM
#define K_MAX_HEAD_DIM 128
#endif
#ifndef K_V_SPLIT
#define K_V_SPLIT 1
#endif
#ifndef K_MAMBA2
#define K_MAMBA2 0
#endif
#ifndef K_STATE_HALF
#define K_STATE_HALF 0
#endif

#if KERNEL_KIND == 3

#ifndef K_MODE
#define K_MODE 0
#endif

extern "C" __global__ __launch_bounds__(K_MAX_HEAD_DIM * SUBK)
void cuda_recurrent_gated_delta_rule_rtc
(
    const u16* __restrict__ mixed_qkv,
    const float* __restrict__ g,
    const u16* __restrict__ beta,
    void* __restrict__ recurrent_state,
    u16* __restrict__ core_attn_out,
    const int bsz,
    const int seqlen,
    const int num_k_heads,
    const int num_v_heads,
    const int k_head_dim,
    const int v_head_dim,
    const float scale,
    const int* __restrict__ slots,
    const int history_stride,
    const float* __restrict__ D,
    const int* __restrict__ slots_in
)
{
    (void) bsz;
    const int group = num_v_heads / num_k_heads;
    const u64 state_size = (u64) group * (u64) num_k_heads * (u64) k_head_dim * (u64) v_head_dim;
    ScanOperands op;
    resolve_scan_operands<K_MODE, K_STATE_HALF>(
        op, mixed_qkv, g, beta, recurrent_state, core_attn_out, seqlen,
        (u64) (2 * k_head_dim * num_k_heads + v_head_dim * num_v_heads),
        (u64) num_v_heads, (u64) num_v_heads,
        (u64) (num_v_heads * v_head_dim),
        slots, slots_in, (u64) history_stride * state_size, D, nullptr);
    scan_body<K_MAX_HEAD_DIM, K_V_SPLIT, (K_MAMBA2 != 0), K_STATE_HALF>(
        op, num_k_heads, num_v_heads, k_head_dim, v_head_dim, scale);
}

#else // KERNEL_KIND == 5

extern "C" __global__ __launch_bounds__(K_MAX_HEAD_DIM * SUBK)
void scan_replay_rtc
(
    const RtcScanReplayJobBatch batch,
    const int num_k_heads,
    const int num_v_heads,
    const int k_head_dim,
    const int v_head_dim,
    const float scale
)
{
    ScanOperands op;
    if (!resolve_scan_operands<SCAN_REPLAY, K_STATE_HALF>(
            op, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0,
            nullptr, nullptr, 0, nullptr, &batch)) return;
    scan_body<K_MAX_HEAD_DIM, K_V_SPLIT, (K_MAMBA2 != 0), K_STATE_HALF>(
        op, num_k_heads, num_v_heads, k_head_dim, v_head_dim, scale);
}

#endif

#else // KERNEL_KIND == 4 || KERNEL_KIND == 6

template <int V_SPLIT, bool CHANNELWISE, int STATE_HALF>
RTC_INLINE void scan_body_128
(
    ScanOperands op,
    const int num_k_heads,
    const int num_v_heads,
    const float scale
)
{
    constexpr int HEAD_DIM = 128;
    constexpr int V_CHUNK_DIM = HEAD_DIM / V_SPLIT;
    constexpr int BTS = HEAD_DIM / SUBK;
    constexpr u64 HEAD_STATE_SIZE = HEAD_DIM * HEAD_DIM;

    const int group = num_v_heads / num_k_heads;
    const u16* mixed_qkv = op.qkv;
    const float* g = op.g;
    const u16* beta = op.beta;
    u16* core_attn_out = op.out;

    const int t = (int) threadIdx.x;
    const int bt = (int) threadIdx.y;
    const int lane = t % 32;
    const int warp = t / 32;
    const int head = (int) blockIdx.y;
    const int k_head = head / group;
    const int v_chunk = (int) blockIdx.z;
    const int v_start = v_chunk * V_CHUNK_DIM;

    __shared__ float sh_red[2][HEAD_DIM / 32];
    __shared__ float sh_k[HEAD_DIM];
    __shared__ float sh_q[HEAD_DIM];
    __shared__ float sh_dot1[SUBK][V_CHUNK_DIM];
    __shared__ float sh_dot2[SUBK][V_CHUNK_DIM];
    __shared__ float sh_g[CHANNELWISE ? HEAD_DIM : 1];

    float st[BTS];
    const u64 st_offset = (u64) head * HEAD_STATE_SIZE + (u64) (v_start + t + bt * BTS * HEAD_DIM);
    if (t < V_CHUNK_DIM)
    {
        RTC_UNROLL
        for (int e = 0; e < BTS; ++e)
            st[e] = state_ld<STATE_HALF>(op.read_state, st_offset + (u64) e * (u64) HEAD_DIM);
    }

    for (int s = 0; s < op.steps; ++s)
    {
        const u16* gl_q = mixed_qkv + k_head * HEAD_DIM;
        const u16* gl_k = mixed_qkv + (num_k_heads + k_head) * HEAD_DIM;
        const u16* gl_v = mixed_qkv + (2 * num_k_heads * HEAD_DIM) + head * HEAD_DIM + v_start;

        if constexpr (V_SPLIT == 4)
        {
            const int qk_idx = bt * V_CHUNK_DIM + t;
            float q = rtc_bf16_to_f(gl_q[qk_idx]);
            float k = rtc_bf16_to_f(gl_k[qk_idx]);

            float sumq = q * q;
            float sumk = k * k;
            RTC_UNROLL
            for (int offset = 16; offset > 0; offset /= 2)
            {
                sumq += rtc_shfl_xor(sumq, offset);
                sumk += rtc_shfl_xor(sumk, offset);
            }
            if (t == 0)
            {
                sh_red[0][bt] = sumq;
                sh_red[1][bt] = sumk;
            }
            __syncthreads();

            sumq = t < HEAD_DIM / 32 ? sh_red[0][t] : 0.0f;
            sumk = t < HEAD_DIM / 32 ? sh_red[1][t] : 0.0f;
            RTC_UNROLL
            for (int offset = 16; offset > 0; offset /= 2)
            {
                sumq += rtc_shfl_xor(sumq, offset);
                sumk += rtc_shfl_xor(sumk, offset);
            }

            q = q * rsqrtf(sumq + 1e-6f);
            k = k * rsqrtf(sumk + 1e-6f);
            sh_k[qk_idx] = k;
            sh_q[qk_idx] = q;
            if constexpr (CHANNELWISE)
                sh_g[qk_idx] = __expf(g[head * HEAD_DIM + qk_idx]);
        }
        else
        {
            float q = rtc_bf16_to_f(gl_q[t]);
            float k = rtc_bf16_to_f(gl_k[t]);

            float sumq = q * q;
            float sumk = k * k;
            RTC_UNROLL
            for (int offset = 16; offset > 0; offset /= 2)
            {
                sumq += rtc_shfl_xor(sumq, offset);
                sumk += rtc_shfl_xor(sumk, offset);
            }
            if (lane == 0)
            {
                sh_red[0][warp] = sumq;
                sh_red[1][warp] = sumk;
            }
            __syncthreads();

            sumq = lane < HEAD_DIM / 32 ? sh_red[0][lane] : 0.0f;
            sumk = lane < HEAD_DIM / 32 ? sh_red[1][lane] : 0.0f;
            RTC_UNROLL
            for (int offset = 16; offset > 0; offset /= 2)
            {
                sumq += rtc_shfl_xor(sumq, offset);
                sumk += rtc_shfl_xor(sumk, offset);
            }

            q = q * rsqrtf(sumq + 1e-6f);
            k = k * rsqrtf(sumk + 1e-6f);
            sh_k[t] = k;
            sh_q[t] = q;
            if constexpr (CHANNELWISE)
                sh_g[t] = __expf(g[head * HEAD_DIM + t]);
        }

        __syncthreads();

        if (t < V_CHUNK_DIM)
        {
            float sum = 0.0f;
            float* sh_k_rd = sh_k + bt * BTS;
            float* sh_g_rd = sh_g + bt * BTS;

            RTC_UNROLL
            for (int e = 0; e < BTS; ++e)
            {
                if constexpr (CHANNELWISE)
                    sum = sum + sh_k_rd[e] * sh_g_rd[e] * st[e];
                else
                    sum = sum + sh_k_rd[e] * st[e];
            }
            sh_dot1[bt][t] = sum;
        }
        __syncthreads();

        if (t < V_CHUNK_DIM)
        {
            const float g_h = CHANNELWISE ? 1.0f : __expf(g[head]);
            const float beta_h = rtc_bf16_to_f(beta[head]);
            float dot1 = 0.0f;
            RTC_UNROLL
            for (int si = 0; si < SUBK; ++si) dot1 += sh_dot1[si][t];
            const float v = rtc_bf16_to_f(gl_v[t]) - dot1 * g_h;
            float v_out = 0.0f;
            float* sh_k_rd = sh_k + bt * BTS;
            float* sh_g_rd = sh_g + bt * BTS;
            float* sh_q_rd = sh_q + bt * BTS;

            RTC_UNROLL
            for (int e = 0; e < BTS; ++e)
            {
                float state = st[e];
                state = state * (CHANNELWISE ? sh_g_rd[e] : g_h) + sh_k_rd[e] * v * beta_h;
                st[e] = state;
                v_out = v_out + sh_q_rd[e] * state;
            }
            sh_dot2[bt][t] = v_out;
        }
        __syncthreads();

        if (t < V_CHUNK_DIM && bt == 0 && core_attn_out)
        {
            u16* out = core_attn_out + head * HEAD_DIM + v_start;
            float v_out = 0.0f;
            RTC_UNROLL
            for (int si = 0; si < SUBK; ++si) v_out += sh_dot2[si][t];
            out[t] = rtc_f_to_bf16_rz(v_out * scale);
        }

        mixed_qkv += (u64) op.tstride * (u64) (2 * HEAD_DIM * num_k_heads + HEAD_DIM * num_v_heads);
        g         += (u64) op.tstride * (u64) num_v_heads * (u64) (CHANNELWISE ? HEAD_DIM : 1);
        beta      += (u64) op.tstride * (u64) num_v_heads;
        if (core_attn_out) core_attn_out += num_v_heads * HEAD_DIM;
    }

    if (t < V_CHUNK_DIM && op.steps > 0)
    {
        RTC_UNROLL
        for (int e = 0; e < BTS; ++e)
            state_st<STATE_HALF>(op.final_state, st_offset + (u64) e * (u64) HEAD_DIM, st[e]);
    }
}

#ifndef K_V_SPLIT
#define K_V_SPLIT 1
#endif
#ifndef K_CHANNELWISE
#define K_CHANNELWISE 0
#endif
#ifndef K_STATE_HALF
#define K_STATE_HALF 0
#endif

#if KERNEL_KIND == 4

#ifndef K_MODE
#define K_MODE 0
#endif

extern "C" __global__ __launch_bounds__((128 / K_V_SPLIT) * SUBK)
void cuda_recurrent_gated_delta_rule_128_rtc
(
    const u16* __restrict__ mixed_qkv,
    const float* __restrict__ g,
    const u16* __restrict__ beta,
    void* __restrict__ recurrent_state,
    u16* __restrict__ core_attn_out,
    const int bsz,
    const int seqlen,
    const int num_k_heads,
    const int num_v_heads,
    const int k_head_dim,
    const int v_head_dim,
    const float scale,
    const int* __restrict__ slots,
    const int history_stride,
    const float* __restrict__ D,
    const int* __restrict__ slots_in
)
{
    (void) bsz; (void) k_head_dim; (void) v_head_dim;
    constexpr int HEAD_DIM = 128;
    constexpr bool CHANNELWISE = (K_CHANNELWISE != 0);
    const int group = num_v_heads / num_k_heads;
    const u64 state_size = (u64) group * (u64) num_k_heads * (u64) HEAD_DIM * (u64) HEAD_DIM;
    ScanOperands op;
    resolve_scan_operands<K_MODE, K_STATE_HALF>(
        op, mixed_qkv, g, beta, recurrent_state, core_attn_out, seqlen,
        (u64) (3 * HEAD_DIM * num_k_heads + HEAD_DIM * (num_v_heads - num_k_heads)),
        (u64) num_v_heads * (u64) (CHANNELWISE ? HEAD_DIM : 1),
        (u64) num_v_heads,
        (u64) num_v_heads * (u64) HEAD_DIM,
        slots, slots_in, (u64) history_stride * state_size, D, nullptr);
    scan_body_128<K_V_SPLIT, CHANNELWISE, K_STATE_HALF>(op, num_k_heads, num_v_heads, scale);
}

#else // KERNEL_KIND == 6

extern "C" __global__ __launch_bounds__((128 / K_V_SPLIT) * SUBK)
void scan_replay_128_rtc
(
    const RtcScanReplayJobBatch batch,
    const int num_k_heads,
    const int num_v_heads,
    const float scale
)
{
    ScanOperands op;
    if (!resolve_scan_operands<SCAN_REPLAY, K_STATE_HALF>(
            op, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0,
            nullptr, nullptr, 0, nullptr, &batch)) return;
    scan_body_128<K_V_SPLIT, (K_CHANNELWISE != 0), K_STATE_HALF>(op, num_k_heads, num_v_heads, scale);
}

#endif

#endif

// ---------------------------------------------------------------------------
// KERNEL_KIND == 7: mamba2_fused_op_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 7

extern "C" __global__ __launch_bounds__(256)
void mamba2_fused_op_rtc
(
    const float* __restrict__ in_proj_out,
    u16* __restrict__ out_xbc,
    u16* __restrict__ out_dt,
    float* __restrict__ out_g,
    float* __restrict__ out_z_gate,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    const int v_dim,
    const int F,
    const int H,
    const int dt_first,
    const float dt_min,
    const float dt_max,
    const int BS,
    const int S,
    const int N
)
{
    int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int cast_elems = BS * F;

    if (idx < cast_elems)
    {
        const int f = idx % F;
        const int row = idx / F;
        const int b = row / S;
        const int s = row % S;
        out_xbc[((u64) b * (u64) F + (u64) f) * (u64) S + (u64) s] =
            rtc_f_to_bf16(in_proj_out[(u64) row * (u64) N + (u64) (v_dim + f)]);
    }
    else
    {
        idx -= cast_elems;
        if (idx < BS * H)
        {
            const int h = idx % H;
            const int row = idx / H;
            float dtv = gdn_softplus(in_proj_out[(u64) row * (u64) N + (u64) (v_dim + F + dt_first + h)] + dt_bias[h]);
            dtv = rtc_fminf(rtc_fmaxf(dtv, dt_min), dt_max);
            out_g[(u64) row * (u64) H + (u64) h] = -__expf(a_log[h]) * dtv;
            out_dt[(u64) row * (u64) H + (u64) h] = rtc_f_to_bf16(dtv);
        }
        else
        {
            idx -= BS * H;
            if (idx >= BS * v_dim) return;
            const int z = idx % v_dim;
            const int row = idx / v_dim;
            out_z_gate[(u64) row * (u64) v_dim + (u64) z] = in_proj_out[(u64) row * (u64) N + (u64) z];
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 8 & 9: conv1d_update_rtc & conv1d_settle_runs_rtc
// Type codes: 0 = bf16, 1 = fp16, 2 = fp32
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 8 || KERNEL_KIND == 9

template <int TC>
RTC_INLINE float conv1d_ld(const void* ptr, u64 idx)
{
    if constexpr (TC == 0) return rtc_bf16_to_f(((const u16*) ptr)[idx]);
    else if constexpr (TC == 1) return rtc_h_to_f(((const rtc_half*) ptr)[idx]);
    else return ((const float*) ptr)[idx];
}

template <int TC>
RTC_INLINE void conv1d_st(void* ptr, u64 idx, float v)
{
    if constexpr (TC == 0) ((u16*) ptr)[idx] = rtc_f_to_bf16(v);
    else if constexpr (TC == 1) ((rtc_half*) ptr)[idx] = rtc_f_to_h(v);
    else ((float*) ptr)[idx] = v;
}

#if KERNEL_KIND == 8

#ifndef K_ACT
#define K_ACT 0
#endif
#ifndef K_HISTORY
#define K_HISTORY 0
#endif
#ifndef K_INCREMENTAL
#define K_INCREMENTAL 0
#endif
#ifndef K_TX
#define K_TX 0
#endif
#ifndef K_TS
#define K_TS 0
#endif
#ifndef K_TW
#define K_TW 0
#endif
#ifndef K_TO
#define K_TO 0
#endif
#ifndef K_CONV
#define K_CONV 4
#endif
#ifndef K_TOKEN_MAJOR
#define K_TOKEN_MAJOR 0
#endif
#ifndef K_DYN
#define K_DYN 0
#endif

extern "C" __global__ __launch_bounds__(CONV1D_NUM_THREADS)
void conv1d_update_rtc
(
    const void* __restrict__ x,
    void* __restrict__ conv_state,
    const int* __restrict__ slots,
    const void* __restrict__ weight,
    const void* __restrict__ bias,
    void* __restrict__ out,
    const int dim,
    const int seqlen,
    const int state_size,
    const int K,
    const int state_dim,
    const int state_off,
    const float* __restrict__ dyn,
    const int dyn_group
)
{
    (void) K;
    constexpr int KW = K_CONV;
    constexpr int KW_ARR = KW > 0 ? KW : 1;
    constexpr bool ACT = (K_ACT != 0);
    constexpr bool HISTORY = (K_HISTORY != 0);
    constexpr bool INCREMENTAL = (K_INCREMENTAL != 0);
    constexpr bool TOKEN_MAJOR = (K_TOKEN_MAJOR != 0);
    constexpr bool DYN = (K_DYN != 0);

    const int d = (int) blockIdx.x * CONV1D_NUM_THREADS + (int) threadIdx.x;
    if (d >= dim) return;
    const int b = (int) blockIdx.y;
    const int slot = slots ? slots[b] : b;

    // Both bf16 (K_TS==0) and fp16 (K_TS==1) are 2-byte state elements
    u16* state_d_raw = (u16*) conv_state + ((u64) slot * (u64) state_dim + (u64) (state_off + d)) * (u64) state_size;

    auto x_in = [&](int s) -> float
    {
        if constexpr (TOKEN_MAJOR)
            return conv1d_ld<K_TX>(x, ((u64) b * (u64) seqlen + (u64) s) * (u64) dim + (u64) d);
        else
            return conv1d_ld<K_TX>(x, ((u64) b * (u64) dim + (u64) d) * (u64) seqlen + (u64) s);
    };

    float w[KW_ARR];
    if constexpr (KW > 0)
    {
        RTC_UNROLL
        for (int k = 0; k < KW; ++k)
            w[k] = conv1d_ld<K_TW>(weight, (u64) d * (u64) KW + (u64) k);
    }

    const float bias_d = bias ? conv1d_ld<K_TW>(bias, (u64) d) : 0.0f;

    float win[KW_ARR];
    if constexpr (KW > 0)
    {
        const int win_off = INCREMENTAL ? state_size - KW : 0;
        RTC_UNROLL
        for (int k = 0; k < KW; ++k)
            win[k] = conv1d_ld<K_TS>(state_d_raw, (u64) (win_off + k));
    }

    float old_state[(HISTORY && !INCREMENTAL && KW > 0) ? KW : 1];
    if constexpr (HISTORY && !INCREMENTAL && KW > 0)
    {
        RTC_UNROLL
        for (int k = 0; k < KW; ++k)
            old_state[k] = win[k];
    }

    for (int s = 0; s < seqlen; ++s)
    {
        if constexpr (KW > 0)
        {
            RTC_UNROLL
            for (int k = 0; k < KW - 1; ++k)
                win[k] = win[k + 1];
            win[KW - 1] = x_in(s);
        }

        float acc = bias_d;
        if constexpr (KW > 0)
        {
            if constexpr (DYN)
            {
                const float* dyn_s = dyn + (((u64) b * (u64) seqlen + (u64) s) * (u64) (dim / dyn_group) + (u64) (d / dyn_group)) * (u64) KW;
                RTC_UNROLL
                for (int k = 0; k < KW; ++k)
                    acc = fmaf(w[k] + dyn_s[KW - 1 - k], win[k], acc);
            }
            else
            {
                RTC_UNROLL
                for (int k = 0; k < KW; ++k)
                    acc = fmaf(w[k], win[k], acc);
            }
        }

        if constexpr (ACT)
            acc *= gdn_sigmoid_fast_exp(acc);

        conv1d_st<K_TO>(out, ((u64) b * (u64) seqlen + (u64) s) * (u64) dim + (u64) d, acc);
    }

    if constexpr (!HISTORY)
    {
        if constexpr (KW > 0)
        {
            RTC_UNROLL
            for (int k = 0; k < KW; ++k)
                conv1d_st<K_TS>(state_d_raw, (u64) k, win[k]);
        }
    }
    else if constexpr (INCREMENTAL)
    {
        const int n = seqlen < state_size ? seqlen : state_size;
        for (int j = 0; j < state_size - n; ++j)
            state_d_raw[j] = state_d_raw[j + n];
        for (int j = 0; j < n; ++j)
            conv1d_st<K_TS>(state_d_raw, (u64) (state_size - n + j), x_in(seqlen - n + j));
    }
    else
    {
        const int total = KW + seqlen;
        const int write_size = state_size < total ? state_size : total;
        const int dst_start = state_size - write_size;
        const int src_start = total - write_size;
        for (int j = 0; j < write_size; ++j)
        {
            const int src_t = src_start + j;
            float v;
            if constexpr (KW > 0)
            {
                if (src_t < KW)
                {
                    v = old_state[0];
                    RTC_UNROLL
                    for (int c = 1; c < KW; ++c)
                        if (src_t == c) v = old_state[c];
                }
                else
                {
                    v = x_in(src_t - KW);
                }
            }
            else
            {
                v = x_in(src_t);
            }
            conv1d_st<K_TS>(state_d_raw, (u64) (dst_start + j), v);
        }
    }
}

#else // KERNEL_KIND == 9

#ifndef K_CONV
#define K_CONV 4
#endif
#ifndef K_TX
#define K_TX 1
#endif
#ifndef K_TO
#define K_TO 1
#endif
#ifndef K_DYN
#define K_DYN 0
#endif
#ifndef K_STACK
#define K_STACK 0
#endif

extern "C" __global__ __launch_bounds__(CONV1D_NUM_THREADS)
void conv1d_settle_runs_rtc
(
    const void* __restrict__ x,
    rtc_half* __restrict__ conv_state,
    const int* __restrict__ slots,
    const float* __restrict__ weight,
    void* __restrict__ out,
    const int dim,
    const int seqlen,
    const int state_size,
    const int K,
    const int state_dim,
    const int state_off,
    const float* __restrict__ dyn,
    const int dyn_group,
    const int stack_slots,
    const int push_slot
)
{
    (void) K;
    constexpr int KW = K_CONV;
    constexpr int KW_ARR = KW > 0 ? KW : 1;
    constexpr bool DYN = (K_DYN != 0);
    constexpr bool STACK = (K_STACK != 0);

    const int d = (int) blockIdx.x * CONV1D_NUM_THREADS + (int) threadIdx.x;
    if (d >= dim) return;
    const int b = (int) blockIdx.y;
    const int s0 = (int) blockIdx.z * CONV1D_RUN;
    const int s1 = s0 + CONV1D_RUN < seqlen ? s0 + CONV1D_RUN : seqlen;

    auto x_in = [&](int s) -> float
    {
        return conv1d_ld<K_TX>(x, ((u64) b * (u64) seqlen + (u64) s) * (u64) dim + (u64) d);
    };

    float w[KW_ARR];
    if constexpr (KW > 0)
    {
        RTC_UNROLL
        for (int k = 0; k < KW; ++k)
            w[k] = weight[(u64) d * (u64) KW + (u64) k];
    }

    float old_state[KW_ARR];
    float win[KW_ARR];
    rtc_half* state_d = nullptr;
    if constexpr (KW > 0)
    {
        if (s0 == 0)
        {
            const int slot = slots ? slots[b] : b;
            state_d = conv_state + ((u64) slot * (u64) state_dim + (u64) (state_off + d)) * (u64) state_size;
            RTC_UNROLL
            for (int k = 0; k < KW; ++k)
                old_state[k] = rtc_h_to_f(state_d[k]);
            RTC_UNROLL
            for (int k = 0; k < KW - 1; ++k)
                win[k] = old_state[k + 1];
        }
        else
        {
            RTC_UNROLL
            for (int k = 0; k < KW - 1; ++k)
                win[k] = x_in(s0 - (KW - 1) + k);
        }
    }

    for (int s = s0; s < s1; ++s)
    {
        if constexpr (KW > 0)
            win[KW - 1] = x_in(s);

        float acc = 0.0f;
        if constexpr (KW > 0)
        {
            if constexpr (DYN)
            {
                const float* dyn_s = dyn + (((u64) b * (u64) seqlen + (u64) s) * (u64) (dim / dyn_group) + (u64) (d / dyn_group)) * (u64) KW;
                RTC_UNROLL
                for (int k = 0; k < KW; ++k)
                    acc = fmaf(w[k] + dyn_s[KW - 1 - k], win[k], acc);
            }
            else
            {
                RTC_UNROLL
                for (int k = 0; k < KW; ++k)
                    acc = fmaf(w[k], win[k], acc);
            }
        }

        if constexpr (STACK)
        {
            float* o = (float*) out + ((u64) b * (u64) seqlen + (u64) s) * (u64) stack_slots * (u64) dim + (u64) d;
            if (push_slot >= 0)
            {
                o[(u64) push_slot * (u64) dim] = o[0];
                o[0] = acc;
            }
            else
                o[0] += acc;
        }
        else
        {
            conv1d_st<K_TO>(out, ((u64) b * (u64) seqlen + (u64) s) * (u64) dim + (u64) d, acc);
        }

        if constexpr (KW > 0)
        {
            RTC_UNROLL
            for (int k = 0; k < KW - 1; ++k)
                win[k] = win[k + 1];
        }
    }

    if constexpr (KW > 0)
    {
        if (s0 == 0)
        {
            RTC_UNROLL
            for (int k = 0; k < KW; ++k)
            {
                const int src_t = seqlen + k;
                float v;
                if (src_t < KW)
                {
                    v = old_state[0];
                    RTC_UNROLL
                    for (int c = 1; c < KW; ++c)
                        if (src_t == c) v = old_state[c];
                }
                else
                {
                    v = x_in(src_t - KW);
                }
                state_d[k] = rtc_f_to_h(v);
            }
        }
    }
}

#endif

// ---------------------------------------------------------------------------
// KERNEL_KIND == 10: gated_delta_net_fused_op_3_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 10

#ifndef K_ALOG_BF16
#define K_ALOG_BF16 0
#endif

extern "C" __global__ __launch_bounds__(256)
void gated_delta_net_fused_op_3_rtc
(
    const float* __restrict__ in_qkv,
    const float* __restrict__ in_ba,
    const u16* __restrict__ in_dt_bias,
    const void* __restrict__ in_a_log,
    u16* __restrict__ out_mixed_qkv,
    u16* __restrict__ out_beta,
    float* __restrict__ out_g,
    const int BS,
    const int S,
    const int F,
    const int H,
    const float beta_scale
)
{
    int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int cast_elems = BS * F;

    if (idx < cast_elems)
    {
        const int f = idx % F;
        const int row = idx / F;
        const int b = row / S;
        const int s = row % S;
        out_mixed_qkv[((u64) b * (u64) F + (u64) f) * (u64) S + (u64) s] = rtc_f_to_bf16(in_qkv[idx]);
    }
    else
    {
        idx -= cast_elems;
        if (idx >= BS * H) return;
        const int h = idx % H;
        const int row = idx / H;

        const float bv = in_ba[(u64) row * (u64) (2 * H) + (u64) h];
        const float av = in_ba[(u64) row * (u64) (2 * H) + (u64) (H + h)];
        const float beta = gdn_sigmoid_fast_exp(bv) * beta_scale;
        const float dt_bias = rtc_bf16_to_f(in_dt_bias[h]);
        const float al = gdn_load_f_or_bf16<K_ALOG_BF16>(in_a_log, (u64) h);
        const float gv = -gdn_softplus(av + dt_bias) * __expf(al);

        out_beta[(u64) row * (u64) H + (u64) h] = rtc_f_to_bf16(beta);
        out_g[(u64) row * (u64) H + (u64) h] = gv;
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 11..14: gdn_ba_gemv & gdn_ba_gate_gemv
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 11 || KERNEL_KIND == 12 || KERNEL_KIND == 13 || KERNEL_KIND == 14

RTC_INLINE float ba_dot8(uint4 a, uint4 b, float acc)
{
    const rtc_half2* a2 = reinterpret_cast<const rtc_half2*>(&a);
    const rtc_half2* b2 = reinterpret_cast<const rtc_half2*>(&b);
    RTC_UNROLL
    for (int i = 0; i < 4; ++i)
    {
#if RTC_ROCM
        if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_fdot2))
            acc = __builtin_amdgcn_fdot2(_rtc_to_v2(a2[i]), _rtc_to_v2(b2[i]), acc, false);
        else
        {
            float2 af = rtc_h2_to_f2(a2[i]);
            float2 bf = rtc_h2_to_f2(b2[i]);
            acc = fmaf(af.x, bf.x, fmaf(af.y, bf.y, acc));
        }
#else
        float2 af = rtc_h2_to_f2(a2[i]);
        float2 bf = rtc_h2_to_f2(b2[i]);
        acc = fmaf(af.y, bf.y, fmaf(af.x, bf.x, acc));
#endif
    }
    return acc;
}

#if KERNEL_KIND == 11

extern "C" __global__ __launch_bounds__(BA_GEMV_WARPS * 32)
void gdn_ba_gemv_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ w_t,
    const rtc_half* __restrict__ bias,
    float* __restrict__ y,
    const int k,
    const int n
)
{
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const int row = (int) blockIdx.x * BA_GEMV_WARPS + warp;
    if (row >= n) return;
    const int r = (int) blockIdx.y;

    const rtc_half2* x2 = (const rtc_half2*) (x + (u64) r * (u64) k);
    const rtc_half2* w2 = (const rtc_half2*) (w_t + (u64) row * (u64) k);

    float sum = 0.0f;
    for (int j = lane; j < k / 2; j += 32)
    {
        float2 xf = rtc_h2_to_f2(x2[j]);
        float2 wf = rtc_h2_to_f2(w2[j]);
        sum = fmaf(xf.x, wf.x, sum);
        sum = fmaf(xf.y, wf.y, sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += rtc_shfl_down(sum, offset);

    if (lane == 0)
    {
        if (bias) sum += rtc_h_to_f(bias[row]);
        y[(u64) r * (u64) n + (u64) row] = sum;
    }
}

#elif KERNEL_KIND == 12

#ifndef K_ROWS
#define K_ROWS 1
#endif

extern "C" __global__ __launch_bounds__(BA_GEMV_WARPS * 32)
void gdn_ba_gemv_rows_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ w_t,
    const rtc_half* __restrict__ bias,
    float* __restrict__ y,
    const int k,
    const int n
)
{
    constexpr int rows = K_ROWS;
    __shared__ float partial[BA_GEMV_WARPS][rows];
    const int col = (int) blockIdx.x;
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const int k8 = k / 8;
    const uint4* w8 = (const uint4*) (w_t + (u64) col * (u64) k);
    const uint4* x8 = (const uint4*) x;

    float acc[rows];
    RTC_UNROLL
    for (int r = 0; r < rows; ++r) acc[r] = 0.0f;

    for (int j = (int) threadIdx.x; j < k8; j += BA_GEMV_WARPS * 32)
    {
        const uint4 w = w8[j];
        RTC_UNROLL
        for (int r = 0; r < rows; ++r) acc[r] = ba_dot8(x8[(u64) r * (u64) k8 + (u64) j], w, acc[r]);
    }

    RTC_UNROLL
    for (int r = 0; r < rows; ++r)
    {
        float v = acc[r];
        for (int offset = 16; offset > 0; offset >>= 1)
            v += rtc_shfl_down(v, offset);
        if (lane == 0) partial[warp][r] = v;
    }
    __syncthreads();

    if ((int) threadIdx.x < rows)
    {
        const int r = (int) threadIdx.x;
        float v = 0.0f;
        RTC_UNROLL
        for (int i = 0; i < BA_GEMV_WARPS; ++i) v += partial[i][r];
        if (bias) v += rtc_h_to_f(bias[col]);
        y[(u64) r * (u64) n + (u64) col] = v;
    }
}

#elif KERNEL_KIND == 13

#ifndef K_ALOG_BF16
#define K_ALOG_BF16 0
#endif

extern "C" __global__ __launch_bounds__(BA_GEMV_WARPS * 32)
void gdn_ba_gate_gemv_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ w_t,
    const rtc_half* __restrict__ bias,
    const u16* __restrict__ dt_bias,
    const void* __restrict__ a_log,
    u16* __restrict__ out_beta,
    float* __restrict__ out_g,
    const int k,
    const int H,
    const int P,
    const float beta_scale,
    const int has_lower_bound,
    const float lower_bound
)
{
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const int col = (int) blockIdx.x * BA_GEMV_WARPS + warp;
    if (col >= (P + 1) * H) return;
    const int r = (int) blockIdx.y;

    const rtc_half2* x2 = (const rtc_half2*) (x + (u64) r * (u64) k);
    const rtc_half2* w2 = (const rtc_half2*) (w_t + (u64) col * (u64) k);

    float sum = 0.0f;
    for (int j = lane; j < k / 2; j += 32)
    {
        float2 xf = rtc_h2_to_f2(x2[j]);
        float2 wf = rtc_h2_to_f2(w2[j]);
        sum = fmaf(xf.x, wf.x, sum);
        sum = fmaf(xf.y, wf.y, sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += rtc_shfl_down(sum, offset);

    if (lane == 0)
    {
        if (bias) sum += rtc_h_to_f(bias[col]);
        if (col < H * P)
        {
            const int h = (P == 1) ? col : (col / P);
            const int p = (P == 1) ? 0 : (col % P);
            out_beta[((u64) r * (u64) P + (u64) p) * (u64) H + (u64) h] =
                rtc_f_to_bf16(gdn_sigmoid_fast_exp(sum) * beta_scale);
        }
        else
        {
            const int h = col - H * P;
            const float dtb = rtc_bf16_to_f(dt_bias[h]);
            const float al = gdn_load_f_or_bf16<K_ALOG_BF16>(a_log, (u64) h);
            float gv = -gdn_softplus(sum + dtb) * __expf(al);
            if (has_lower_bound && gv < lower_bound) gv = lower_bound;
            out_g[((u64) r * (u64) P) * (u64) H + (u64) h] = gv;
            for (int p = 1; p < P; ++p)
                out_g[((u64) r * (u64) P + (u64) p) * (u64) H + (u64) h] = 0.0f;
        }
    }
}

#else // KERNEL_KIND == 14

#ifndef K_ROWS
#define K_ROWS 1
#endif
#ifndef K_ALOG_BF16
#define K_ALOG_BF16 0
#endif

extern "C" __global__ __launch_bounds__(BA_GEMV_WARPS * 32)
void gdn_ba_gate_gemv_rows_rtc
(
    const rtc_half* __restrict__ x,
    const rtc_half* __restrict__ w_t,
    const rtc_half* __restrict__ bias,
    const u16* __restrict__ dt_bias,
    const void* __restrict__ a_log,
    u16* __restrict__ out_beta,
    float* __restrict__ out_g,
    const int k,
    const int H,
    const int P,
    const float beta_scale,
    const int has_lower_bound,
    const float lower_bound
)
{
    constexpr int rows = K_ROWS;
    __shared__ float partial[BA_GEMV_WARPS][rows];
    const int col = (int) blockIdx.x;
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const int k8 = k / 8;
    const uint4* w8 = (const uint4*) (w_t + (u64) col * (u64) k);
    const uint4* x8 = (const uint4*) x;

    float acc[rows];
    RTC_UNROLL
    for (int r = 0; r < rows; ++r) acc[r] = 0.0f;

    for (int j = (int) threadIdx.x; j < k8; j += BA_GEMV_WARPS * 32)
    {
        const uint4 w = w8[j];
        RTC_UNROLL
        for (int r = 0; r < rows; ++r) acc[r] = ba_dot8(x8[(u64) r * (u64) k8 + (u64) j], w, acc[r]);
    }

    RTC_UNROLL
    for (int r = 0; r < rows; ++r)
    {
        float v = acc[r];
        for (int offset = 16; offset > 0; offset >>= 1)
            v += rtc_shfl_down(v, offset);
        if (lane == 0) partial[warp][r] = v;
    }
    __syncthreads();

    if ((int) threadIdx.x < rows)
    {
        const int r = (int) threadIdx.x;
        float v = 0.0f;
        RTC_UNROLL
        for (int i = 0; i < BA_GEMV_WARPS; ++i) v += partial[i][r];
        if (bias) v += rtc_h_to_f(bias[col]);
        if (col < H * P)
        {
            const int h = (P == 1) ? col : (col / P);
            const int p = (P == 1) ? 0 : (col % P);
            out_beta[((u64) r * (u64) P + (u64) p) * (u64) H + (u64) h] =
                rtc_f_to_bf16(gdn_sigmoid_fast_exp(v) * beta_scale);
        }
        else
        {
            const int h = col - H * P;
            const float dtb = rtc_bf16_to_f(dt_bias[h]);
            const float al = gdn_load_f_or_bf16<K_ALOG_BF16>(a_log, (u64) h);
            float gv = -gdn_softplus(v + dtb) * __expf(al);
            if (has_lower_bound && gv < lower_bound) gv = lower_bound;
            out_g[((u64) r * (u64) P) * (u64) H + (u64) h] = gv;
            for (int p = 1; p < P; ++p)
                out_g[((u64) r * (u64) P + (u64) p) * (u64) H + (u64) h] = 0.0f;
        }
    }
}

#endif

// ---------------------------------------------------------------------------
// KERNEL_KIND == 15: gdn_lowrank_gemv_f_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 15

extern "C" __global__ __launch_bounds__(LR_GEMV_WARPS * 32)
void gdn_lowrank_gemv_f_rtc
(
    const float* __restrict__ x,
    const rtc_half* __restrict__ w_t,
    float* __restrict__ y,
    const int k,
    const int n
)
{
    const int warp = (int) threadIdx.x / 32;
    const int lane = (int) threadIdx.x % 32;
    const int row = (int) blockIdx.x * LR_GEMV_WARPS + warp;
    if (row >= n) return;
    const int r = (int) blockIdx.y;

    const float* xr = x + (u64) r * (u64) k;
    const rtc_half* wr = w_t + (u64) row * (u64) k;

    float sum = 0.0f;
    for (int j = lane; j < k; j += 32)
        sum = fmaf(xr[j], rtc_h_to_f(wr[j]), sum);

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += rtc_shfl_down(sum, offset);

    if (lane == 0)
        y[(u64) r * (u64) n + (u64) row] = sum;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 16: kda_gate_op_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 16

#ifndef K_ALOG_BF16
#define K_ALOG_BF16 0
#endif

extern "C" __global__ __launch_bounds__(256)
void kda_gate_op_rtc
(
    const float* __restrict__ in_qkv,
    const float* __restrict__ in_b,
    const float* __restrict__ in_f,
    const u16* __restrict__ in_dt_bias,
    const void* __restrict__ in_a_log,
    u16* __restrict__ out_mixed_qkv,
    u16* __restrict__ out_beta,
    float* __restrict__ out_g,
    const int BS,
    const int S,
    const int F,
    const int H,
    const int Dk,
    const float lower_bound,
    const float beta_scale
)
{
    int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int cast_elems = BS * F;

    if (idx < cast_elems)
    {
        const int f = idx % F;
        const int row = idx / F;
        const int b = row / S;
        const int s = row % S;
        out_mixed_qkv[((u64) b * (u64) F + (u64) f) * (u64) S + (u64) s] = rtc_f_to_bf16(in_qkv[idx]);
        return;
    }
    idx -= cast_elems;

    if (idx < BS * H)
    {
        out_beta[idx] = rtc_f_to_bf16(gdn_sigmoid_fast_exp(in_b[idx]) * beta_scale);
        return;
    }
    idx -= BS * H;

    if (idx >= BS * H * Dk) return;
    const int c = idx % (H * Dk);
    const int h = c / Dk;
    const float fv = in_f[idx] + rtc_bf16_to_f(in_dt_bias[c]);
    const float decay = __expf(gdn_load_f_or_bf16<K_ALOG_BF16>(in_a_log, (u64) h));
    float gv;
    if (lower_bound != 0.0f)
        gv = lower_bound * gdn_sigmoid_fast_exp(decay * fv);
    else
        gv = -decay * gdn_softplus(fv);
    out_g[idx] = gv;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 17: batched_conv_rewind_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 17

struct RtcConvRewindJob
{
    u64 src;
    u64 dst;
    i32 dim;
    i32 cdim;
    i32 stride;
};

struct RtcConvRewindJobBatch
{
    RtcConvRewindJob jobs[REWIND_MAX_JOBS];
    i32 num_jobs;
};

static_assert(sizeof(RtcConvRewindJob) == 32, "RtcConvRewindJob ABI mismatch");
static_assert(sizeof(RtcConvRewindJobBatch) == 2056, "RtcConvRewindJobBatch ABI mismatch");

extern "C" __global__ __launch_bounds__(REWIND_CONV_THREADS)
void batched_conv_rewind_rtc(const RtcConvRewindJobBatch batch)
{
    const int job_idx = (int) blockIdx.y;
    if (job_idx >= batch.num_jobs) return;
    const RtcConvRewindJob j = batch.jobs[job_idx];

    const int d = (int) blockIdx.x * REWIND_CONV_THREADS + (int) threadIdx.x;
    if (d >= j.dim) return;

    const u16* s = (const u16*) j.src + (u64) d * (u64) j.stride;
    u16* t = (u16*) j.dst + (u64) d * (u64) j.stride;

    u16 reg[CONV1D_MAX_K];
    RTC_UNROLL
    for (int k = 0; k < CONV1D_MAX_K; ++k)
        if (k < j.cdim) reg[k] = s[k];
    RTC_UNROLL
    for (int k = 0; k < CONV1D_MAX_K; ++k)
        if (k < j.cdim) t[k] = reg[k];
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 18: gdp_ba_gate_op_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 18

#ifndef K_DT_BF16
#define K_DT_BF16 0
#endif
#ifndef K_ALOG_BF16
#define K_ALOG_BF16 0
#endif

extern "C" __global__ __launch_bounds__(256)
void gdp_ba_gate_op_rtc
(
    const float* __restrict__ in_b,
    const float* __restrict__ in_a,
    const void* __restrict__ dt_bias,
    const void* __restrict__ a_log,
    u16* __restrict__ out_beta,
    float* __restrict__ out_g,
    const int rows,
    const int H,
    const int P,
    const int b_stride,
    const int a_stride,
    const float beta_scale,
    const int has_lower_bound,
    const float lower_bound
)
{
    const int total = rows * P * H;
    const int idx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (idx >= total) return;

    const int h = idx % H;
    const int rp = idx / H;
    const int p = rp % P;
    const int r = rp / P;

    const float bv = in_b[(u64) r * (u64) b_stride + (u64) (h * P + p)];
    out_beta[idx] = rtc_f_to_bf16(gdn_sigmoid_fast_exp(bv) * beta_scale);

    if (p == 0)
    {
        const float av = in_a[(u64) r * (u64) a_stride + (u64) h];
        const float dtb = gdn_load_f_or_bf16<K_DT_BF16>(dt_bias, (u64) h);
        const float al = gdn_load_f_or_bf16<K_ALOG_BF16>(a_log, (u64) h);
        float gv = -gdn_softplus(av + dtb) * __expf(al);
        if (has_lower_bound && gv < lower_bound) gv = lower_bound;
        out_g[idx] = gv;
    }
    else
    {
        out_g[idx] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 19: gdp_pack_qkv_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 19

extern "C" __global__ __launch_bounds__(256)
void gdp_pack_qkv_rtc
(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ qkv,
    const int dq,
    const int dk,
    const int dv
)
{
    const int r = (int) blockIdx.x;
    const int total = dq + dk + dv;
    float* dst = qkv + (u64) r * (u64) total;
    const float* sq = q + (u64) r * (u64) dq;
    const float* sk = k + (u64) r * (u64) dk;
    const float* sv = v + (u64) r * (u64) dv;

    if (((dq | dk | dv) & 3) == 0)
    {
        const int dq4 = dq >> 2, dk4 = dk >> 2, total4 = total >> 2;
        float4* dst4 = (float4*) dst;
        const float4* sq4 = (const float4*) sq;
        const float4* sk4 = (const float4*) sk;
        const float4* sv4 = (const float4*) sv;
        for (int j = (int) threadIdx.x; j < total4; j += (int) blockDim.x)
        {
            if (j < dq4)            dst4[j] = sq4[j];
            else if (j < dq4 + dk4) dst4[j] = sk4[j - dq4];
            else                    dst4[j] = sv4[j - dq4 - dk4];
        }
    }
    else
    {
        for (int j = (int) threadIdx.x; j < total; j += (int) blockDim.x)
        {
            if (j < dq)           dst[j] = sq[j];
            else if (j < dq + dk) dst[j] = sk[j - dq];
            else                  dst[j] = sv[j - dq - dk];
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 20: gdp_expand_conv_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 20

#ifndef K_VEC8
#define K_VEC8 0
#endif

extern "C" __global__ __launch_bounds__(256)
void gdp_expand_conv_rtc
(
    const u16* __restrict__ conv_raw,
    u16* __restrict__ conv_out,
    const int Nk,
    const int Nv,
    const int Hk,
    const int Hv,
    const int P
)
{
    const int row_p = (int) blockIdx.x;
    const int r = row_p / P;
    const int p = row_p % P;

    const int k_dim = Nk * Hk;
    const int v_dim = Nv * Hv;
    const int fdim_qkv = k_dim * (1 + P) + v_dim * P;
    const int step_dim = 2 * k_dim + v_dim;

    const u16* src = conv_raw + (u64) r * (u64) fdim_qkv;
    u16* dst = conv_out + (u64) row_p * (u64) step_dim;

    if constexpr (K_VEC8 != 0)
    {
        const uint4* src8 = (const uint4*) src;
        uint4* dst8 = (uint4*) dst;
        const int Hk8 = Hk >> 3;
        const int Hv8 = Hv >> 3;
        const int k8 = k_dim >> 3;
        const int v8 = v_dim >> 3;
        const int step8 = 2 * k8 + v8;
        const uint4 zero8 = make_uint4(0, 0, 0, 0);

        for (int j = (int) threadIdx.x; j < step8; j += (int) blockDim.x)
        {
            if (j < k8)
            {
                dst8[j] = (p == P - 1) ? src8[j] : zero8;
            }
            else if (j < 2 * k8)
            {
                const int jk = j - k8;
                const int kh = jk / Hk8;
                const int d = jk - kh * Hk8;
                dst8[j] = src8[k8 + (kh * P + p) * Hk8 + d];
            }
            else
            {
                const int jv = j - 2 * k8;
                const int vh = jv / Hv8;
                const int d = jv - vh * Hv8;
                dst8[j] = src8[k8 * (1 + P) + (vh * P + p) * Hv8 + d];
            }
        }
    }
    else
    {
        const u16 zero = 0u;
        for (int j = (int) threadIdx.x; j < step_dim; j += (int) blockDim.x)
        {
            if (j < k_dim)
            {
                dst[j] = (p == P - 1) ? src[j] : zero;
            }
            else if (j < 2 * k_dim)
            {
                const int jk = j - k_dim;
                const int kh = jk / Hk;
                const int d = jk - kh * Hk;
                dst[j] = src[k_dim + (kh * P + p) * Hk + d];
            }
            else
            {
                const int jv = j - 2 * k_dim;
                const int vh = jv / Hv;
                const int d = jv - vh * Hv;
                dst[j] = src[k_dim * (1 + P) + (vh * P + p) * Hv + d];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 21: gdp_expand_qkv_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 21

#ifndef K_VEC8
#define K_VEC8 0
#endif

extern "C" __global__ __launch_bounds__(256)
void gdp_expand_qkv_rtc
(
    const u16* __restrict__ conv_raw,
    u16* __restrict__ q_exp,
    u16* __restrict__ k_exp,
    u16* __restrict__ v_exp,
    const int Nk,
    const int Nv,
    const int Hk,
    const int Hv,
    const int P
)
{
    const int row_p = (int) blockIdx.x;
    const int r = row_p / P;
    const int p = row_p % P;

    const int k_dim = Nk * Hk;
    const int v_dim = Nv * Hv;
    const int fdim_qkv = k_dim * (1 + P) + v_dim * P;

    const u16* src = conv_raw + (u64) r * (u64) fdim_qkv;
    u16* dq = q_exp + (u64) row_p * (u64) k_dim;
    u16* dk = k_exp + (u64) row_p * (u64) k_dim;
    u16* dv = v_exp + (u64) row_p * (u64) v_dim;

    if constexpr (K_VEC8 != 0)
    {
        const uint4* src8 = (const uint4*) src;
        uint4* dq8 = (uint4*) dq;
        uint4* dk8 = (uint4*) dk;
        uint4* dv8 = (uint4*) dv;
        const int Hk8 = Hk >> 3;
        const int Hv8 = Hv >> 3;
        const int k8 = k_dim >> 3;
        const int v8 = v_dim >> 3;
        const uint4 zero8 = make_uint4(0, 0, 0, 0);

        for (int j = (int) threadIdx.x; j < k8; j += (int) blockDim.x)
        {
            dq8[j] = (p == P - 1) ? src8[j] : zero8;
            const int kh = j / Hk8;
            const int d = j - kh * Hk8;
            dk8[j] = src8[k8 + (kh * P + p) * Hk8 + d];
        }
        for (int j = (int) threadIdx.x; j < v8; j += (int) blockDim.x)
        {
            const int vh = j / Hv8;
            const int d = j - vh * Hv8;
            dv8[j] = src8[k8 * (1 + P) + (vh * P + p) * Hv8 + d];
        }
    }
    else
    {
        const u16 zero = 0u;
        for (int j = (int) threadIdx.x; j < k_dim; j += (int) blockDim.x)
        {
            dq[j] = (p == P - 1) ? src[j] : zero;
            const int kh = j / Hk;
            const int d = j - kh * Hk;
            dk[j] = src[k_dim + (kh * P + p) * Hk + d];
        }
        for (int j = (int) threadIdx.x; j < v_dim; j += (int) blockDim.x)
        {
            const int vh = j / Hv;
            const int d = j - vh * Hv;
            dv[j] = src[k_dim * (1 + P) + (vh * P + p) * Hv + d];
        }
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 22: gdp_extract_last_step_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 22

extern "C" __global__ __launch_bounds__(256)
void gdp_extract_last_step_rtc
(
    const u16* __restrict__ src,
    u16* __restrict__ dst,
    const int row_elems,
    const int P
)
{
    const int r = (int) blockIdx.x;
    const u16* s = src + (u64) (r * P + P - 1) * (u64) row_elems;
    u16* d = dst + (u64) r * (u64) row_elems;
    if ((row_elems & 7) == 0 && ((((u64) s) | ((u64) d)) & 15ull) == 0ull)
    {
        const uint4* s8 = (const uint4*) s;
        uint4* d8 = (uint4*) d;
        const int n8 = row_elems >> 3;
        for (int j = (int) threadIdx.x; j < n8; j += (int) blockDim.x)
            d8[j] = s8[j];
    }
    else
    {
        for (int j = (int) threadIdx.x; j < row_elems; j += (int) blockDim.x)
            d[j] = s[j];
    }
}

#endif
