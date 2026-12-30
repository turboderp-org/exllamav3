// Self-contained NVRTC / hipRTC kernels for bighead paged & unpaged chunked attention:
//   KERNEL_KIND == 0: kv_cache_update_paged_rtc       (K_D)
//   KERNEL_KIND == 1: attn_chunked_paged_512x256_rtc  (K_G)
//   KERNEL_KIND == 2: attn_chunked_512x256_rtc        (K_G)
//   KERNEL_KIND == 3: attn_reduce_512x256_rtc
//   KERNEL_KIND == 4: attn_chunked_paged_rtc          (K_D, K_G)
//   KERNEL_KIND == 5: attn_chunked_rtc                (K_D, K_G)
//   KERNEL_KIND == 6: attn_reduce_rtc                 (K_D)

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#define ATTN_PAGE_SIZE 256

RTC_INLINE u64 paged_cache_offset
(
    const i32* __restrict__ block_row,
    i64 logical_pos,
    i64 kv_head,
    i64 n_kv_heads,
    i64 dim,
    int d
)
{
    const i64 logical_page   = logical_pos / ATTN_PAGE_SIZE;
    const i64 offset_in_page = logical_pos % ATTN_PAGE_SIZE;
    const i32 physical_page  = block_row[logical_page];

    return
        ((((u64) physical_page * (u64) ATTN_PAGE_SIZE +
           (u64) offset_in_page) * (u64) n_kv_heads +
          (u64) kv_head) * (u64) dim) + (u64) d;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: kv_cache_update_paged_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

#ifndef K_D
#define K_D 128
#endif

extern "C" __global__ __launch_bounds__(K_D / 2)
void kv_cache_update_paged_rtc
(
    const rtc_half* __restrict__ k,
    const rtc_half* __restrict__ v,
    rtc_half*       __restrict__ k_cache,
    rtc_half*       __restrict__ v_cache,
    const i32*      __restrict__ block_table,
    const i32*      __restrict__ cache_seqlens,
    i64 bsz,
    i64 kv_append_len,
    i64 n_kv_heads,
    i64 num_pages_per_seq
)
{
    (void) bsz;
    const i64 bt_idx  = (i64) blockIdx.x;
    const i64 kv_head = (i64) blockIdx.y;
    const int tid     = (int) threadIdx.x;
    const int d0      = tid * 2;

    const i64 batch  = bt_idx / kv_append_len;
    const i64 kv_pos = bt_idx % kv_append_len;

    const i64 logical_pos = (i64) cache_seqlens[batch] + kv_pos;
    const i32* block_row  = block_table + batch * num_pages_per_seq;

    const u64 src_off =
        ((((u64) batch * (u64) kv_append_len + (u64) kv_pos) * (u64) n_kv_heads +
          (u64) kv_head) * (u64) K_D) + (u64) d0;

    const u64 dst_off =
        paged_cache_offset(block_row, logical_pos, kv_head, n_kv_heads, K_D, d0);

    *(rtc_half2*) (k_cache + dst_off) = *(const rtc_half2*) (k + src_off);
    *(rtc_half2*) (v_cache + dst_off) = *(const rtc_half2*) (v + src_off);
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: attn_chunked_paged_512x256_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 1

#ifndef K_G
#define K_G 1
#endif

extern "C" __global__ __launch_bounds__(256)
void attn_chunked_paged_512x256_rtc
(
    const rtc_half* __restrict__ q,
    const rtc_half* __restrict__ k_cache,
    const rtc_half* __restrict__ v_cache,
    const i32*      __restrict__ block_table,
    const i32*      __restrict__ cache_seqlens,
    float*          __restrict__ workspace,
    i64 bsz,
    i64 q_len,
    i64 kv_append_len,
    i64 n_q_heads,
    i64 n_kv_heads,
    i64 n_chunks,
    i64 kv_chunk_size,
    i64 num_pages_per_seq,
    int causal,
    float scale
)
{
    (void) bsz;
    constexpr int D       = 512;
    constexpr int THREADS = 256;
    constexpr int WARPS   = THREADS / 32;

    const i64 bq_idx  = (i64) blockIdx.x;
    const i64 kv_head = (i64) blockIdx.y;
    const i64 chunk   = (i64) blockIdx.z;

    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int d0 = tid * 2;
    const int d1 = d0 + 1;

    const i64 batch        = bq_idx / q_len;
    const i64 q_pos        = bq_idx % q_len;
    const i64 q_head_start = kv_head * K_G;

    const i64 total_k_len = (i64) cache_seqlens[batch] + kv_append_len;
    const i64 kv_start    = chunk * kv_chunk_size;
    const i64 kv_end      = RTC_MIN(kv_start + kv_chunk_size, total_k_len);

    const i64 causal_limit = causal ? (total_k_len - q_len + q_pos) : (total_k_len - 1);

    const i32* block_row = block_table + batch * num_pages_per_seq;

    __shared__ float partial_smem[K_G * WARPS];
    __shared__ float score_smem[K_G];

    rtc_half2 q_reg[K_G];
    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        const u64 q_off =
            ((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
              (u64) (q_head_start + g)) * (u64) D) + (u64) d0;
        q_reg[g] = *(const rtc_half2*) (q + q_off);
    }

    float m_reg[K_G], l_reg[K_G], o0_reg[K_G], o1_reg[K_G];
    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        m_reg[g]  = -RTC_INF;
        l_reg[g]  = 0.0f;
        o0_reg[g] = 0.0f;
        o1_reg[g] = 0.0f;
    }

    for (i64 kv_pos = kv_start; kv_pos < kv_end; kv_pos++)
    {
        if (kv_pos > causal_limit) break;

        const u64 k_off = paged_cache_offset(block_row, kv_pos, kv_head, n_kv_heads, D, d0);
        const rtc_half2 k_reg = *(const rtc_half2*) (k_cache + k_off);
        const float2 kf       = rtc_h2_to_f2(k_reg);

        float partial[K_G];
        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
        {
            const float2 qf = rtc_h2_to_f2(q_reg[g]);
            partial[g] = qf.x * kf.x + qf.y * kf.y;
        }

        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
        {
            RTC_UNROLL
            for (int mask = 16; mask > 0; mask >>= 1)
                partial[g] += rtc_shfl_xor(partial[g], mask);
        }

        if (lane_id == 0)
        {
            RTC_UNROLL
            for (int g = 0; g < K_G; g++)
                partial_smem[g * WARPS + warp_id] = partial[g];
        }
        __syncthreads();

        if (warp_id == 0 && lane_id < K_G)
        {
            const int g = lane_id;
            float s = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < WARPS; w++)
                s += partial_smem[g * WARPS + w];
            score_smem[g] = s * scale;
        }
        __syncthreads();

        const u64 v_off = paged_cache_offset(block_row, kv_pos, kv_head, n_kv_heads, D, d0);
        const rtc_half2 v_reg = *(const rtc_half2*) (v_cache + v_off);
        const float2 vf       = rtc_h2_to_f2(v_reg);

        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
        {
            const float s     = score_smem[g];
            const float m_new = rtc_fmaxf(m_reg[g], s);
            const float alpha = __expf(m_reg[g] - m_new);
            const float exp_s = __expf(s - m_new);

            o0_reg[g] = alpha * o0_reg[g] + exp_s * vf.x;
            o1_reg[g] = alpha * o1_reg[g] + exp_s * vf.y;
            l_reg[g]  = alpha * l_reg[g]  + exp_s;
            m_reg[g]  = m_new;
        }
    }

    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        float* ws = workspace +
            (((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
               (u64) (q_head_start + g)) * (u64) n_chunks +
              (u64) chunk) * (u64) (D + 2));

        if (tid == 0)
        {
            ws[0] = m_reg[g];
            ws[1] = l_reg[g];
        }
        ws[2 + d0] = o0_reg[g];
        ws[2 + d1] = o1_reg[g];
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 2: attn_chunked_512x256_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 2

#ifndef K_G
#define K_G 1
#endif

extern "C" __global__ __launch_bounds__(256)
void attn_chunked_512x256_rtc
(
    const rtc_half* __restrict__ q,
    const rtc_half* __restrict__ k,
    const rtc_half* __restrict__ v,
    float*          __restrict__ workspace,
    i64 bsz,
    i64 q_len,
    i64 kv_len,
    i64 n_q_heads,
    i64 n_kv_heads,
    i64 n_chunks,
    i64 kv_chunk_size,
    int causal,
    float scale
)
{
    (void) bsz;
    constexpr int D       = 512;
    constexpr int THREADS = 256;
    constexpr int WARPS   = THREADS / 32;

    const i64 bq_idx  = (i64) blockIdx.x;
    const i64 kv_head = (i64) blockIdx.y;
    const i64 chunk   = (i64) blockIdx.z;

    const int tid     = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int d0 = tid * 2;
    const int d1 = d0 + 1;

    const i64 batch        = bq_idx / q_len;
    const i64 q_pos        = bq_idx % q_len;
    const i64 q_head_start = kv_head * K_G;

    const i64 kv_start     = chunk * kv_chunk_size;
    const i64 kv_end       = RTC_MIN(kv_start + kv_chunk_size, kv_len);
    const i64 causal_limit = causal ? (kv_len - q_len + q_pos) : (kv_len - 1);

    __shared__ float partial_smem[K_G * WARPS];
    __shared__ float score_smem[K_G];

    rtc_half2 q_reg[K_G];
    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        const u64 q_off =
            ((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
              (u64) (q_head_start + g)) * (u64) D) + (u64) d0;
        q_reg[g] = *(const rtc_half2*) (q + q_off);
    }

    float m_reg[K_G], l_reg[K_G], o0_reg[K_G], o1_reg[K_G];
    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        m_reg[g]  = -RTC_INF;
        l_reg[g]  = 0.0f;
        o0_reg[g] = 0.0f;
        o1_reg[g] = 0.0f;
    }

    const rtc_half* k_base = k + (((u64) batch * (u64) kv_len * (u64) n_kv_heads + (u64) kv_head) * (u64) D);
    const rtc_half* v_base = v + (((u64) batch * (u64) kv_len * (u64) n_kv_heads + (u64) kv_head) * (u64) D);

    for (i64 kv_pos = kv_start; kv_pos < kv_end; kv_pos++)
    {
        if (kv_pos > causal_limit) break;

        const u64 kv_off = ((u64) kv_pos * (u64) n_kv_heads * (u64) D) + (u64) d0;
        const rtc_half2 k_reg = *(const rtc_half2*) (k_base + kv_off);
        const float2 kf       = rtc_h2_to_f2(k_reg);

        float partial[K_G];
        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
        {
            const float2 qf = rtc_h2_to_f2(q_reg[g]);
            partial[g] = qf.x * kf.x + qf.y * kf.y;
        }

        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
        {
            RTC_UNROLL
            for (int mask = 16; mask > 0; mask >>= 1)
                partial[g] += rtc_shfl_xor(partial[g], mask);
        }

        if (lane_id == 0)
        {
            RTC_UNROLL
            for (int g = 0; g < K_G; g++)
                partial_smem[g * WARPS + warp_id] = partial[g];
        }
        __syncthreads();

        if (warp_id == 0 && lane_id < K_G)
        {
            const int g = lane_id;
            float s = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < WARPS; w++)
                s += partial_smem[g * WARPS + w];
            score_smem[g] = s * scale;
        }
        __syncthreads();

        const rtc_half2 v_reg = *(const rtc_half2*) (v_base + kv_off);
        const float2 vf       = rtc_h2_to_f2(v_reg);

        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
        {
            const float s     = score_smem[g];
            const float m_new = rtc_fmaxf(m_reg[g], s);
            const float alpha = __expf(m_reg[g] - m_new);
            const float exp_s = __expf(s - m_new);

            o0_reg[g] = alpha * o0_reg[g] + exp_s * vf.x;
            o1_reg[g] = alpha * o1_reg[g] + exp_s * vf.y;
            l_reg[g]  = alpha * l_reg[g]  + exp_s;
            m_reg[g]  = m_new;
        }
    }

    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        float* ws = workspace +
            (((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
               (u64) (q_head_start + g)) * (u64) n_chunks +
              (u64) chunk) * (u64) (D + 2));

        if (tid == 0)
        {
            ws[0] = m_reg[g];
            ws[1] = l_reg[g];
        }
        ws[2 + d0] = o0_reg[g];
        ws[2 + d1] = o1_reg[g];
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 3: attn_reduce_512x256_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 3

extern "C" __global__ __launch_bounds__(256)
void attn_reduce_512x256_rtc
(
    const float* __restrict__ workspace,
    rtc_half*    __restrict__ output,
    i64 bsz,
    i64 q_len,
    i64 n_q_heads,
    i64 n_chunks
)
{
    (void) bsz;
    constexpr int D = 512;

    const i64 bq_idx = (i64) blockIdx.x;
    const i64 q_head = (i64) blockIdx.y;
    const int tid    = (int) threadIdx.x;

    const int d0 = tid * 2;
    const int d1 = d0 + 1;

    const i64 batch = bq_idx / q_len;
    const i64 q_pos = bq_idx % q_len;

    float m_acc  = -RTC_INF;
    float l_acc  = 0.0f;
    float o0_acc = 0.0f;
    float o1_acc = 0.0f;

    const float* ws_base = workspace +
        ((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
          (u64) q_head) * (u64) n_chunks * (u64) (D + 2));

    for (i64 c = 0; c < n_chunks; c++)
    {
        const float* ws_c = ws_base + (u64) c * (u64) (D + 2);
        const float m_c   = ws_c[0];
        const float l_c   = ws_c[1];
        if (l_c == 0.0f) continue;

        const float o0_c  = ws_c[2 + d0];
        const float o1_c  = ws_c[2 + d1];

        const float m_new = rtc_fmaxf(m_acc, m_c);
        const float alpha = __expf(m_acc - m_new);
        const float beta  = __expf(m_c  - m_new);

        o0_acc = alpha * o0_acc + beta * o0_c;
        o1_acc = alpha * o1_acc + beta * o1_c;
        l_acc  = alpha * l_acc  + beta * l_c;
        m_acc  = m_new;
    }

    rtc_half* out = output +
        ((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
          (u64) q_head) * (u64) D);

    out[d0] = rtc_f_to_h(l_acc > 0.0f ? (o0_acc / l_acc) : 0.0f);
    out[d1] = rtc_f_to_h(l_acc > 0.0f ? (o1_acc / l_acc) : 0.0f);
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 4: attn_chunked_paged_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 4

#ifndef K_D
#define K_D 128
#endif
#ifndef K_G
#define K_G 1
#endif

extern "C" __global__ __launch_bounds__(K_D)
void attn_chunked_paged_rtc
(
    const rtc_half* __restrict__ q,
    const rtc_half* __restrict__ k_cache,
    const rtc_half* __restrict__ v_cache,
    const i32*      __restrict__ block_table,
    const i32*      __restrict__ cache_seqlens,
    float*          __restrict__ workspace,
    i64 bsz,
    i64 q_len,
    i64 kv_append_len,
    i64 n_q_heads,
    i64 n_kv_heads,
    i64 n_chunks,
    i64 kv_chunk_size,
    i64 num_pages_per_seq,
    int causal,
    float scale
)
{
    (void) bsz;
    constexpr int WARPS = K_D / 32;

    const i64 bq_idx  = (i64) blockIdx.x;
    const i64 kv_head = (i64) blockIdx.y;
    const i64 chunk   = (i64) blockIdx.z;
    const int tid     = (int) threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;

    const i64 batch        = bq_idx / q_len;
    const i64 q_pos        = bq_idx % q_len;
    const i64 q_head_start = kv_head * K_G;

    const i64 total_k_len  = (i64) cache_seqlens[batch] + kv_append_len;
    const i64 kv_start     = chunk * kv_chunk_size;
    const i64 kv_end       = RTC_MIN(kv_start + kv_chunk_size, total_k_len);
    const i64 causal_limit = causal ? (total_k_len - q_len + q_pos) : (total_k_len - 1);

    const i32* block_row = block_table + batch * num_pages_per_seq;

    extern __shared__ __align__(16) u8 smem_raw[];
    rtc_half* kv_smem  = (rtc_half*) smem_raw;
    float* reduce_smem = (float*) (kv_smem + K_D);

    rtc_half q_reg[K_G];
    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        const u64 q_off =
            ((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
              (u64) (q_head_start + g)) * (u64) K_D) + (u64) tid;
        q_reg[g] = q[q_off];
    }

    float m_reg[K_G], l_reg[K_G], o_reg[K_G];
    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        m_reg[g] = -RTC_INF;
        l_reg[g] = 0.0f;
        o_reg[g] = 0.0f;
    }

    for (i64 kv_pos = kv_start; kv_pos < kv_end; kv_pos++)
    {
        if (kv_pos > causal_limit) break;

        const u64 k_off = paged_cache_offset(block_row, kv_pos, kv_head, n_kv_heads, K_D, tid);
        kv_smem[tid] = k_cache[k_off];
        __syncthreads();

        float partial[K_G];
        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
            partial[g] = rtc_h_to_f(q_reg[g]) * rtc_h_to_f(kv_smem[tid]);

        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
        {
            RTC_UNROLL
            for (int mask = 16; mask > 0; mask >>= 1)
                partial[g] += rtc_shfl_xor(partial[g], mask);
        }

        if (lane_id == 0)
        {
            RTC_UNROLL
            for (int g = 0; g < K_G; g++)
                reduce_smem[g * WARPS + warp_id] = partial[g];
        }
        __syncthreads();

        if (tid == 0)
        {
            RTC_UNROLL
            for (int g = 0; g < K_G; g++)
            {
                float s = 0.0f;
                RTC_UNROLL
                for (int w = 0; w < WARPS; w++)
                    s += reduce_smem[g * WARPS + w];
                reduce_smem[g] = s * scale;
            }
        }
        __syncthreads();

        const u64 v_off = paged_cache_offset(block_row, kv_pos, kv_head, n_kv_heads, K_D, tid);
        kv_smem[tid] = v_cache[v_off];
        __syncthreads();

        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
        {
            const float s     = reduce_smem[g];
            const float m_new = rtc_fmaxf(m_reg[g], s);
            const float alpha = __expf(m_reg[g] - m_new);
            const float exp_s = __expf(s - m_new);

            o_reg[g] = alpha * o_reg[g] + exp_s * rtc_h_to_f(kv_smem[tid]);
            l_reg[g] = alpha * l_reg[g] + exp_s;
            m_reg[g] = m_new;
        }
        __syncthreads();
    }

    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        float* ws = workspace +
            (((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
               (u64) (q_head_start + g)) * (u64) n_chunks +
              (u64) chunk) * (u64) (K_D + 2));

        if (tid == 0)
        {
            ws[0] = m_reg[g];
            ws[1] = l_reg[g];
        }
        ws[2 + tid] = o_reg[g];
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 5: attn_chunked_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 5

#ifndef K_D
#define K_D 128
#endif
#ifndef K_G
#define K_G 1
#endif

extern "C" __global__ __launch_bounds__(K_D)
void attn_chunked_rtc
(
    const rtc_half* __restrict__ q,
    const rtc_half* __restrict__ k,
    const rtc_half* __restrict__ v,
    float*          __restrict__ workspace,
    i64 bsz,
    i64 q_len,
    i64 kv_len,
    i64 n_q_heads,
    i64 n_kv_heads,
    i64 n_chunks,
    i64 kv_chunk_size,
    int causal,
    float scale
)
{
    (void) bsz;
    constexpr int WARPS = K_D / 32;

    const i64 bq_idx  = (i64) blockIdx.x;
    const i64 kv_head = (i64) blockIdx.y;
    const i64 chunk   = (i64) blockIdx.z;
    const int tid     = (int) threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;

    const i64 batch        = bq_idx / q_len;
    const i64 q_pos        = bq_idx % q_len;
    const i64 q_head_start = kv_head * K_G;

    const i64 kv_start     = chunk * kv_chunk_size;
    const i64 kv_end       = RTC_MIN(kv_start + kv_chunk_size, kv_len);
    const i64 causal_limit = causal ? ((kv_len - q_len) + q_pos) : (kv_len - 1);

    extern __shared__ __align__(16) u8 smem_raw[];
    rtc_half* kv_smem  = (rtc_half*) smem_raw;
    float* reduce_smem = (float*) (kv_smem + K_D);

    rtc_half q_reg[K_G];
    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        const u64 q_off =
            ((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
              (u64) (q_head_start + g)) * (u64) K_D) + (u64) tid;
        q_reg[g] = q[q_off];
    }

    float m_reg[K_G], l_reg[K_G], o_reg[K_G];
    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        m_reg[g] = -RTC_INF;
        l_reg[g] = 0.0f;
        o_reg[g] = 0.0f;
    }

    const rtc_half* k_base = k + (((u64) batch * (u64) kv_len * (u64) n_kv_heads + (u64) kv_head) * (u64) K_D);
    const rtc_half* v_base = v + (((u64) batch * (u64) kv_len * (u64) n_kv_heads + (u64) kv_head) * (u64) K_D);

    for (i64 kv_pos = kv_start; kv_pos < kv_end; kv_pos++)
    {
        if (kv_pos > causal_limit) break;

        kv_smem[tid] = k_base[((u64) kv_pos * (u64) n_kv_heads * (u64) K_D) + (u64) tid];
        __syncthreads();

        float partial[K_G];
        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
            partial[g] = rtc_h_to_f(q_reg[g]) * rtc_h_to_f(kv_smem[tid]);

        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
        {
            RTC_UNROLL
            for (int mask = 16; mask > 0; mask >>= 1)
                partial[g] += rtc_shfl_xor(partial[g], mask);
        }

        if (lane_id == 0)
        {
            RTC_UNROLL
            for (int g = 0; g < K_G; g++)
                reduce_smem[g * WARPS + warp_id] = partial[g];
        }
        __syncthreads();

        if (tid == 0)
        {
            RTC_UNROLL
            for (int g = 0; g < K_G; g++)
            {
                float s = 0.0f;
                RTC_UNROLL
                for (int w = 0; w < WARPS; w++)
                    s += reduce_smem[g * WARPS + w];
                reduce_smem[g] = s * scale;
            }
        }

        kv_smem[tid] = v_base[((u64) kv_pos * (u64) n_kv_heads * (u64) K_D) + (u64) tid];
        __syncthreads();

        RTC_UNROLL
        for (int g = 0; g < K_G; g++)
        {
            const float s     = reduce_smem[g];
            const float m_new = rtc_fmaxf(m_reg[g], s);
            const float alpha = __expf(m_reg[g] - m_new);
            const float exp_s = __expf(s - m_new);

            o_reg[g] = alpha * o_reg[g] + exp_s * rtc_h_to_f(kv_smem[tid]);
            l_reg[g] = alpha * l_reg[g] + exp_s;
            m_reg[g] = m_new;
        }
        __syncthreads();
    }

    RTC_UNROLL
    for (int g = 0; g < K_G; g++)
    {
        float* ws = workspace +
            (((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
               (u64) (q_head_start + g)) * (u64) n_chunks +
              (u64) chunk) * (u64) (K_D + 2));

        if (tid == 0)
        {
            ws[0] = m_reg[g];
            ws[1] = l_reg[g];
        }
        ws[2 + tid] = o_reg[g];
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 6: attn_reduce_rtc
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 6

#ifndef K_D
#define K_D 128
#endif

extern "C" __global__ __launch_bounds__(K_D)
void attn_reduce_rtc
(
    const float* __restrict__ workspace,
    rtc_half*    __restrict__ output,
    i64 bsz,
    i64 q_len,
    i64 n_q_heads,
    i64 n_chunks
)
{
    (void) bsz;
    const i64 bq_idx = (i64) blockIdx.x;
    const i64 q_head = (i64) blockIdx.y;
    const int tid    = (int) threadIdx.x;

    const i64 batch = bq_idx / q_len;
    const i64 q_pos = bq_idx % q_len;

    float m_acc = -RTC_INF;
    float l_acc = 0.0f;
    float o_acc = 0.0f;

    const float* ws_base = workspace +
        ((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
          (u64) q_head) * (u64) n_chunks * (u64) (K_D + 2));

    for (i64 c = 0; c < n_chunks; c++)
    {
        const float* ws_c = ws_base + (u64) c * (u64) (K_D + 2);
        const float m_c   = ws_c[0];
        const float l_c   = ws_c[1];
        const float o_c   = ws_c[2 + tid];

        if (l_c == 0.0f) continue;

        const float m_new = rtc_fmaxf(m_acc, m_c);
        const float alpha = __expf(m_acc - m_new);
        const float beta  = __expf(m_c  - m_new);

        o_acc = alpha * o_acc + beta * o_c;
        l_acc = alpha * l_acc + beta * l_c;
        m_acc = m_new;
    }

    rtc_half* out = output +
        ((((u64) batch * (u64) q_len + (u64) q_pos) * (u64) n_q_heads +
          (u64) q_head) * (u64) K_D);

    out[tid] = rtc_f_to_h(l_acc > 0.0f ? (o_acc / l_acc) : 0.0f);
}

#endif
