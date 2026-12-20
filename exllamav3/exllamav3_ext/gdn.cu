#include <cuda_fp16.h>
#include <cuda_fp16.hpp>
#include "activation.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "compat.cuh"
#include "graph.cuh"
#include "gdn.cuh"
#include <array>
#include <cmath>
#include <map>

using bfloat16 = __nv_bfloat16;
#define MAX_K_HEADS 32
#define MAX_V_HEADS 64

#define SUBK 4

#define FUSED_OP_2_THREADS 512
#define FUSED_OP_3_THREADS 256

__device__ __forceinline__ float _sigmoid_fast_exp(float x)
{
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ bfloat16 trunc_bf16(float x)
{
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float untrunc_bf16(bfloat16 x)
{
    return __bfloat162float(x);
}

__device__ __forceinline__ float as_float(bfloat16 x)
{
    return __bfloat162float(x);
}

__device__ __forceinline__ float as_float(float x)
{
    return x;
}

__device__ __forceinline__ float softplus(float x)  // beta=1.0, linear threshold=20.0
{
    if (x > 20.0f) return x;
    return log1pf(__expf(x));
}

template<int MAX_HEAD_DIM>
__global__ __launch_bounds__(MAX_HEAD_DIM)
void gated_delta_net_fused_op_kernel
(
    const float* __restrict__ in_qkvz,          // [B,S,Nk, Fseg], float32
    const float* __restrict__ in_ba,            // [B,S,Nk, 2*Ng], float32
    const bfloat16* __restrict__ dt_bias,       // [Nv], bfloat16
    const bfloat16* __restrict__ a_log,         // [Nv], bfloat16
    bfloat16* __restrict__ out_qkv,             // [B, 2*Nk*Hk + Nv*Hv, S], bfloat16
    bfloat16* __restrict__ out_z,               // [B, S, Nv, Hv], bfloat16
    bfloat16* __restrict__ out_beta,            // [B, S, Nv], bfloat16
    float* __restrict__ out_g,                  // [B, S, Nv], float32
    const size_t B,
    const size_t S,
    const size_t Nk,
    const size_t Ng,
    const size_t Hk,
    const size_t Hv,
    const float beta_scale
)
{
    const size_t Nv   = Nk * Ng;
    const size_t Fseg = 2 * Hk + 2 * Ng * Hv;   // per-khead segment in mixed_qkvz
    const size_t Fba  = 2 * Ng;                 // per-khead segment in mixed_ba
    const size_t Nlin = B * S * Nk;
    const size_t Fout = 2 * Nk * Hk + Nv * Hv;  // feature dim in mixed_qkv

    int t = threadIdx.x;

    for (size_t linear = blockIdx.x; linear < Nlin; linear += (size_t) gridDim.x)
    {
        size_t kh = linear % Nk;
        size_t s = (linear / Nk) % S;
        size_t b = (linear / Nk) / S;

        // Base offsets into inputs for this (b,s,kh)
        const size_t base_qkvz = (((b * S) + s) * Nk + kh) * Fseg;
        const size_t base_ba   = (((b * S) + s) * Nk + kh) * Fba;

        // q block: length Hk, source offset 0..Hk-1
        // feature range in out_qkv: [kh*Hk, kh*Hk + Hk)
        const size_t q_feat0 = kh * Hk;
        if (t < Hk)
        {
            const float vq = in_qkvz[base_qkvz + t];
            const size_t f = q_feat0 + t;               // feature index in [0 .. Nk*Hk)
            const size_t out_off = ((b * Fout) + f) * S + s;
            out_qkv[out_off] = trunc_bf16(vq);
        }

        // k block: length Hk, source offset [Hk .. 2*Hk)
        // feature range in out_qkv: [Nk*Hk + kh*Hk, Nk*Hk + kh*Hk + Hk)
        const size_t k_in0 = Hk;
        const size_t k_feat0 = Nk*Hk + kh*Hk;
        if (t < Hk)
        {
            const float vk = in_qkvz[base_qkvz + k_in0 + t];
            const size_t f = k_feat0 + t;
            const size_t out_off = ((b * Fout) + f) * S + s;
            out_qkv[out_off] = trunc_bf16(vk);
        }

        // v and z blocks: each length Ng*Hv
        // v source offset: [2*Hk .. 2*Hk + Ng*Hv)
        // z source offset: [2*Hk + Ng*Hv .. 2*Hk + 2*Ng*Hv)
        const size_t v_in0 = 2*Hk;
        const size_t z_in0 = 2*Hk + Ng*Hv;
        const size_t v_feat_base = 2*Nk*Hk; // start of v block in feature dim

        if (t < Hv)
        {
            for (size_t g = 0; g < Ng; ++g)
            {
                const size_t vhead = kh * Ng + g; // global v-head index in [0..Nv)

                // v -> out_qkv (feature block)
                const float vv = in_qkvz[base_qkvz + v_in0 + g*Hv + t];
                const size_t f = v_feat_base + vhead*Hv + t;
                const size_t out_v_off = ((b * (size_t)Fout) + f) * S + s;
                out_qkv[out_v_off] = trunc_bf16(vv);

                // z -> out_z
                const float vz = in_qkvz[base_qkvz + z_in0 + g*Hv + t];
                const size_t out_z_off = ((((b * S) + s) * Nv) + vhead) * Hv + t;
                out_z[out_z_off] = trunc_bf16(vz);
            }
        }

        // b and a from mixed_ba (each Ng long) -> [B,S,Nv]
        if (t < Ng)
        {
            const size_t vhead = kh * Ng + t;
            const size_t out_va_off = ((b * S) + s) * Nv + vhead;

            // beta = sigmoid(b).bfloat16()
            float b = in_ba[base_ba + t];
            out_beta[out_va_off] = trunc_bf16(_sigmoid_fast_exp(b) * beta_scale);

            // g = -self.a_log.float().exp() * F.softplus(a + self.dt_bias.float())
            float g = in_ba[base_ba + Ng + t];
            float bi = untrunc_bf16(dt_bias[out_va_off % Nv]);
            float al = untrunc_bf16(a_log[out_va_off % Nv]);
            out_g[out_va_off] = -softplus(g + bi) * __expf(al);
        }
    }
}

/*
Single kernel for splitting projected qkvz + ba GDN inputs and producing gate + beta tensors
Also downcasts from float32 to bfloat16
*/

void gated_delta_net_fused_op
(
    const at::Tensor& mixed_qkvz,   // [B,S, Nk*(2*Hk + 2*Ng*Hv)]
    const at::Tensor& mixed_ba,     // [B,S, Nk*(2*Ng)]
    const at::Tensor& dt_bias,      // Nv
    const at::Tensor& a_log,        // Nv
    at::Tensor& mixed_qkv,          // out [B, 2*Nk*Hk + Nv*Hv, S]
    at::Tensor& z,                  // out [B, S, Nv, Hv]
    at::Tensor& beta,               // out [B, S, Nv]
    at::Tensor& g,                  // out [B, S, Nv]
    size_t num_k_heads,
    size_t num_v_heads,
    size_t k_head_dim,
    size_t v_head_dim,
    const float beta_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(mixed_qkvz.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const auto B = mixed_qkvz.size(0);
    const auto S = mixed_qkvz.size(1);
    const auto Nk = num_k_heads;
    const auto Hk = k_head_dim;
    const auto Hv = v_head_dim;
    const auto Nv = num_v_heads;

    TORCH_CHECK(Nk > 0 && Nv > 0 && Hk > 0 && Hv > 0, "gated_delta_net_fused_op: head counts and head dims must be positive");
    TORCH_CHECK(Nv % Nk == 0, "num_v_heads must be divisible by num_k_heads");
    const size_t Ng = Nv / Nk;
    // One thread per v head of a group writes beta and g: the block (max(Hk, Hv) threads) must cover the group
    TORCH_CHECK(Ng <= MAX(Hk, Hv), "gated_delta_net_fused_op: num_v_heads / num_k_heads exceeds max(k_head_dim, v_head_dim)");

    const size_t Fseg = 2*Hk + 2*Ng*Hv;
    TORCH_CHECK(mixed_qkvz.size(2) == Nk * Fseg, "mixed_qkvz last dim should be Nk*(2*Hk + 2*Ng*Hv)");
    TORCH_CHECK(mixed_ba.dim() == 3 && mixed_ba.size(0) == B && mixed_ba.size(1) == S && mixed_ba.size(2) == Nk * (2*Ng),
                "mixed_ba must be [B, S, Nk*(2*Ng)]");
    TORCH_CHECK(mixed_qkv.size(0) == B && mixed_qkv.size(1) == 2*Nk*Hk + Nv*Hv, "mixed_qkv must be [B, 2*Nk*Hk + Nv*Hv, S]");
    TORCH_CHECK(mixed_qkv.size(2) == S, "mixed_qkv must be [B, 2*Nk*Hk + Nv*Hv, S]");
    TORCH_CHECK(z.numel() == B * S * Nv * Hv, "gated_delta_net_fused_op: z must be [B, S, Nv, Hv]");
    TORCH_CHECK(beta.numel() == B * S * Nv && g.numel() == B * S * Nv, "gated_delta_net_fused_op: beta and g must be [B, S, Nv]");
    TORCH_CHECK(dt_bias.numel() == Nv && a_log.numel() == Nv, "gated_delta_net_fused_op: dt_bias and a_log must be [Nv]");
    TORCH_CHECK(mixed_qkvz.is_contiguous() && mixed_ba.is_contiguous() && dt_bias.is_contiguous() && a_log.is_contiguous() &&
                mixed_qkv.is_contiguous() && z.is_contiguous() && beta.is_contiguous() && g.is_contiguous(),
                "gated_delta_net_fused_op: tensors must be contiguous");

    TORCH_CHECK_DTYPE(mixed_qkvz, kFloat);
    TORCH_CHECK_DTYPE(mixed_ba, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kBFloat16);
    TORCH_CHECK_DTYPE(a_log, kBFloat16);
    TORCH_CHECK_DTYPE(mixed_qkv, kBFloat16);
    TORCH_CHECK_DTYPE(z, kBFloat16);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    // Empty batch or sequence: nothing to split
    if (B * S == 0) return;

    const int blocks = B * S * Nk;
    const int threads = MAX(Hk, Hv);

    #define KERNEL_ARGS                         \
        (const float*) mixed_qkvz.data_ptr(),   \
        (const float*) mixed_ba.data_ptr(),     \
        (const bfloat16*) dt_bias.data_ptr(),   \
        (const bfloat16*) a_log.data_ptr(),     \
        (bfloat16*) mixed_qkv.data_ptr(),       \
        (bfloat16*) z.data_ptr(),               \
        (bfloat16*) beta.data_ptr(),            \
        (float*) g.data_ptr(),                  \
        B, S, Nk, Ng, Hk, Hv,                   \
        beta_scale

    if (threads <= 128)
        gated_delta_net_fused_op_kernel<128><<<blocks, threads, 0, stream>>>(KERNEL_ARGS);
    else if (threads <= 256)
        gated_delta_net_fused_op_kernel<256><<<blocks, threads, 0, stream>>>(KERNEL_ARGS);
    else TORCH_CHECK(false, "Max head dim exceeded");

    #undef KERNEL_ARGS

    cuda_check(cudaPeekAtLastError());
}

template <typename a_log_T>
__global__ void gated_delta_net_fused_op_2_kernel
(
    const float* __restrict__ in_b,             // [B,S,H]
    const float* __restrict__ in_a,             // [B,S,H]
    const bfloat16* __restrict__ in_dt_bias,    // [H]
    const a_log_T* __restrict__ in_a_log,       // [H]
    bfloat16* __restrict__ out_beta,            // [B,S,H]
    float* __restrict__ out_g,                  // [B,S,H]
    int B,
    int S,
    int H,
    int rows_per_block,
    const float beta_scale
)
{
    int t = threadIdx.x % H;
    int row = blockIdx.x * rows_per_block + threadIdx.x / H;
    if (row >= B * S) return;

    in_b += row * H + t;
    in_a += row * H + t;
    in_dt_bias += t;
    in_a_log += t;
    out_beta += row * H + t;
    out_g += row * H + t;

    float beta = _sigmoid_fast_exp(*in_b) * beta_scale;
    float dt_bias = as_float(*in_dt_bias);
    float g = -softplus(*in_a + dt_bias) * __expf(as_float(*in_a_log));

    *out_beta = trunc_bf16(beta);
    *out_g = g;
}

/*
For Qwen3.5, producing gate + beta tensors, downcast to bfloat16
Transpose and qkv/z cast handled by Torch
*/

void gated_delta_net_fused_op_2
(
    const at::Tensor& b,            // [B,S,H] float
    const at::Tensor& a,            // [B,S,H] float
    const at::Tensor& dt_bias,      // [H] bfloat16
    const at::Tensor& a_log,        // [H] float
    at::Tensor& beta,               // out [B,S,H] bfloat16
    at::Tensor& g,                  // out [B,S,H] float
    const float beta_scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(b.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(b, kFloat);
    TORCH_CHECK_DTYPE(a, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kBFloat16);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    bool a_log_fp32 = a_log.dtype() == at::kFloat;
    bool a_log_bf16 = a_log.dtype() == at::kBFloat16;

    TORCH_CHECK_SHAPES_FULL(b, a);
    TORCH_CHECK_SHAPES(b, 2, dt_bias, 0, 1);
    TORCH_CHECK_SHAPES(b, 2, a_log, 0, 1);
    TORCH_CHECK_SHAPES_FULL(b, beta);
    TORCH_CHECK_SHAPES_FULL(b, g);

    size_t B = b.size(0);
    size_t S = b.size(1);
    size_t H = b.size(2);

    TORCH_CHECK(H <= FUSED_OP_2_THREADS, "gated_delta_net_fused_op_2: too many heads");
    if (b.numel() == 0) return;     // empty batch, sequence or heads: elementwise no-op
    int rows_per_block = FUSED_OP_2_THREADS / H;
    int threads = rows_per_block * H;
    int blocks = CEIL_DIVIDE(B * S, rows_per_block);

    #define ARGS(a_log_T)                       \
        (const float*) b.data_ptr(),            \
        (const float*) a.data_ptr(),            \
        (const bfloat16*) dt_bias.data_ptr(),   \
        (const a_log_T*) a_log.data_ptr(),      \
        (bfloat16*) beta.data_ptr(),            \
        (float*) g.data_ptr(),                  \
        B,                                      \
        S,                                      \
        H,                                      \
        rows_per_block,                         \
        beta_scale

    if (a_log_fp32)
        gated_delta_net_fused_op_2_kernel<<<blocks, threads, 0, stream>>>(ARGS(float));
    else if (a_log_bf16)
        gated_delta_net_fused_op_2_kernel<<<blocks, threads, 0, stream>>>(ARGS(bfloat16));
    else TORCH_CHECK(false, "gated_delta_net_fused_op_2: unsupported dtype");

    #undef ARGS

    cuda_check(cudaPeekAtLastError());
}


__global__ void mamba2_dt_op_kernel
(
    const float* __restrict__ in_dt,            // [B,S,H]
    const float* __restrict__ in_dt_bias,       // [H]
    const float* __restrict__ in_a_log,         // [H]
    bfloat16* __restrict__ out_dt,              // [B,S,H]
    float* __restrict__ out_g,                  // [B,S,H]
    int rows,
    int H,
    int rows_per_block,
    float dt_min,
    float dt_max
)
{
    int t = threadIdx.x % H;
    int row = blockIdx.x * rows_per_block + threadIdx.x / H;
    if (row >= rows) return;

    float dtv = softplus(in_dt[row * H + t] + in_dt_bias[t]);
    dtv = fminf(fmaxf(dtv, dt_min), dt_max);
    out_g[row * H + t] = -__expf(in_a_log[t]) * dtv;
    out_dt[row * H + t] = trunc_bf16(dtv);
}

/*
Mamba2 discretization: dt = clamp(softplus(dt_raw + dt_bias)), then g = dt * A with
A = -exp(A_log) as the per-head log decay, and dt itself as the input scale (the beta slot of the
recurrent rule kernel)
*/

void mamba2_dt_op
(
    const at::Tensor& dt_raw,       // [B,S,H] float
    const at::Tensor& dt_bias,      // [H] float
    const at::Tensor& a_log,        // [H] float
    at::Tensor& dt,                 // out [B,S,H] bfloat16
    at::Tensor& g,                  // out [B,S,H] float
    float dt_min,
    float dt_max
)
{
    const at::cuda::OptionalCUDAGuard device_guard(dt_raw.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(dt_raw, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kFloat);
    TORCH_CHECK_DTYPE(a_log, kFloat);
    TORCH_CHECK_DTYPE(dt, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    TORCH_CHECK_SHAPES(dt_raw, 2, dt_bias, 0, 1);
    TORCH_CHECK_SHAPES(dt_raw, 2, a_log, 0, 1);
    TORCH_CHECK_SHAPES_FULL(dt_raw, dt);
    TORCH_CHECK_SHAPES_FULL(dt_raw, g);
    TORCH_CHECK(dt_raw.is_contiguous() && dt_bias.is_contiguous() && a_log.is_contiguous() && dt.is_contiguous() && g.is_contiguous(),
                "mamba2_dt_op: tensors must be contiguous");

    size_t B = dt_raw.size(0);
    size_t S = dt_raw.size(1);
    size_t H = dt_raw.size(2);
    TORCH_CHECK(H <= FUSED_OP_2_THREADS, "mamba2_dt_op: too many heads");
    if (dt_raw.numel() == 0) return;    // empty batch, sequence or heads: elementwise no-op

    int rows_per_block = FUSED_OP_2_THREADS / H;
    int threads = rows_per_block * H;
    int blocks = CEIL_DIVIDE(B * S, rows_per_block);

    mamba2_dt_op_kernel<<<blocks, threads, 0, stream>>>
    (
        (const float*) dt_raw.data_ptr(),
        (const float*) dt_bias.data_ptr(),
        (const float*) a_log.data_ptr(),
        (bfloat16*) dt.data_ptr(),
        (float*) g.data_ptr(),
        B * S,
        H,
        rows_per_block,
        dt_min,
        dt_max
    );

    cuda_check(cudaPeekAtLastError());
}


// Scan modes. SCAN_INPLACE: every token reads and writes the row slots[bi] (or bi) of the state
// pool. SCAN_SPEC (speculative pass): the first token reads its state from row slots_in[bi]
// (the sequence's base state) and writes row slots[bi] (its scratch row), later tokens advance
// the scratch row in place; the base row is untouched, so a rejected suffix is undone by
// replaying the accepted prefix from it (SCAN_REPLAY, batched_scan_replay) instead of from a
// per-token snapshot ring. SCAN_REPLAY: one job per block.x from a job table, all pointers
// absolute, no attention output
#define SCAN_INPLACE 0
#define SCAN_SPEC 1
#define SCAN_REPLAY 2

// Recurrent-state storage element: fp32, or fp16 for a half-size pool. The scan computes in fp32
// (each thread's slice lives in registers for the whole pass) and converts on the one load and the
// one store per pass, so fp16 storage rounds once per pass, not once per token
template <typename TS> __device__ __forceinline__ float state_ld(const TS* p) { return *p; }
template <> __device__ __forceinline__ float state_ld<__half>(const __half* p) { return __half2float(*p); }
template <typename TS> __device__ __forceinline__ void state_st(TS* p, float v) { *p = v; }
template <> __device__ __forceinline__ void state_st<__half>(__half* p, float v) { *p = __float2half_rn(v); }

#define REPLAY_MAX_JOBS 48
struct ScanReplayJobBatch { ScanReplayJob jobs[REPLAY_MAX_JOBS]; int num_jobs; };

// Per-block operands of one scan: the batch row's inputs, the state rows and the output
struct ScanOperands
{
    const bfloat16* qkv;
    const float* g;
    const bfloat16* beta;
    void* read_state;       // state read by the first token (TS elements, see state_ld)
    void* final_state;      // state written by every token and read by all but the first
    bfloat16* out;          // nullptr: discard the attention output (replay)
    const float* D;
    int steps;
    int tstride;            // staged token rows between consecutive tokens (replay); 1 otherwise
};

template <int MODE, typename TS>
__device__ __forceinline__ bool resolve_scan_operands
(
    ScanOperands& op,
    const bfloat16* __restrict__ mixed_qkv,
    const float* __restrict__ g,
    const bfloat16* __restrict__ beta,
    void* __restrict__ recurrent_state,
    bfloat16* __restrict__ core_attn_out,
    const int seqlen,
    const size_t qkv_row,       // elements per token
    const size_t g_row,
    const size_t beta_row,
    const size_t out_row,
    const int* __restrict__ slots,
    const int* __restrict__ slots_in,
    const size_t slot_size,
    const float* __restrict__ D,
    const ScanReplayJobBatch* __restrict__ jobs
)
{
    int bi = blockIdx.x;
    if constexpr (MODE == SCAN_REPLAY)
    {
        if (bi >= jobs->num_jobs) return false;
        const ScanReplayJob& j = jobs->jobs[bi];
        op.qkv = (const bfloat16*) j.qkv;
        op.g = (const float*) j.g;
        op.beta = (const bfloat16*) j.beta;
        op.read_state = (void*) j.base;
        op.final_state = (void*) j.scratch;
        op.out = nullptr;
        op.D = (const float*) j.D;
        op.steps = j.prefix;
        op.tstride = j.tstride;
        return true;
    }
    op.qkv = mixed_qkv + (size_t) bi * seqlen * qkv_row;
    op.g = g + (size_t) bi * seqlen * g_row;
    op.beta = beta + (size_t) bi * seqlen * beta_row;
    int state_slot = slots ? slots[bi] : bi;
    op.final_state = (TS*) recurrent_state + (size_t) state_slot * slot_size;
    op.read_state = (MODE == SCAN_SPEC) ? (TS*) recurrent_state + (size_t) slots_in[bi] * slot_size : op.final_state;
    op.out = core_attn_out + (size_t) bi * seqlen * out_row;
    op.D = D;
    op.steps = seqlen;
    op.tstride = 1;
    return true;
}

// MAMBA2 mode computes the Mamba2 (SSD) recurrence, which is the gated delta rule minus the
// delta-correction readback: no q/k L2 norm, v used raw (beta = dt scales it in the update),
// output y = q.S + D*v with no 1/sqrt(dk) scale. Input layout is the conv channel order
// [x (v_dim), B (k_dim), C (k_dim)] with x->v, B->k, C->q
template <int MAX_HEAD_DIM, int V_SPLIT, bool MAMBA2, typename TS>
__device__ __forceinline__ void scan_body
(
    ScanOperands op,
    const int num_k_heads,
    const int num_v_heads,
    const int k_head_dim,
    const int v_head_dim,
    const float scale
)
{
    int group = num_v_heads / num_k_heads;
    const bfloat16* mixed_qkv = op.qkv;
    const float* g = op.g;
    const bfloat16* beta = op.beta;
    bfloat16* core_attn_out = op.out;
    const float* D = op.D;

    // Indexing
    int t = threadIdx.x;
    int bt = threadIdx.y;
    int bts = k_head_dim / SUBK;
    int lane = t % 32;
    int warp = t / 32;
    int head = blockIdx.y;
    int k_head = head / group;
    int v_chunk = blockIdx.z;
    int v_chunk_dim = v_head_dim / V_SPLIT;
    int v_start = v_chunk * v_chunk_dim;

    // Shared buffers
    __shared__ float sh_red[2][MAX_HEAD_DIM / 32];
    __shared__ float sh_k[MAX_HEAD_DIM];
    __shared__ float sh_q[MAX_HEAD_DIM];
    // Per-k-slice partial dot products, reduced in a fixed order by the consumer (a shared
    // atomicAdd across the SUBK slices summed in arrival order and made decode non-reproducible)
    __shared__ float sh_dot1[SUBK][MAX_HEAD_DIM];
    __shared__ float sh_dot2[SUBK][MAX_HEAD_DIM];

    // The thread's state slice (one v column, bts k rows) in registers across tokens, as in
    // scan_body_128; static indexing up to MAX_HEAD_DIM / SUBK keeps it out of scratch
    constexpr int MAX_BTS = MAX_HEAD_DIM / SUBK;
    float st[MAX_BTS];
    const size_t st_offset = head * (k_head_dim * v_head_dim) + v_start + t + bt * bts * v_head_dim;
    if (t < v_chunk_dim)
    {
        const TS* rs = (const TS*) op.read_state + st_offset;
        #pragma unroll
        for (int e = 0; e < MAX_BTS; ++e)
            if (e < bts) st[e] = state_ld(rs + e * v_head_dim);
    }

    // Iterate over sequence dim
    for (int s = 0; s < op.steps; ++s)
    {
        // Advance to q/k head
        const bfloat16* gl_q;
        const bfloat16* gl_k;
        const bfloat16* gl_v;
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

        // Read q/k heads and apply L2 norm
        float q, k;
        if (t < k_head_dim && bt == 0)
        {
            q = __bfloat162float(gl_q[t]);
            k = __bfloat162float(gl_k[t]);

            if constexpr (MAMBA2)
            {
                sh_k[t] = k;
                sh_q[t] = q;
            }
            else
            {
                float sumq = q * q;
                float sumk = k * k;
                #pragma unroll
                for(int offset = 16; offset > 0; offset /= 2)
                {
                    sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                    sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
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
                #pragma unroll
                for(int offset = 16; offset > 0; offset /= 2)
                {
                    sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                    sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
                }

                q = q * rsqrtf(sumq + 1e-6f);
                k = k * rsqrtf(sumk + 1e-6f);

                // Write q, k to shmem
                sh_k[t] = k;
                sh_q[t] = q;
            }
        }

        __syncthreads();

        if constexpr (!MAMBA2)
        {
            if (t < v_chunk_dim)
            {
                // Dot products with last state, one partial per k-slice
                float sum = 0.0f;
                float* sh_k_rd = sh_k + bt * bts;

                #pragma unroll
                for (int e = 0; e < MAX_BTS; ++e)
                    if (e < bts) sum = sum + sh_k_rd[e] * st[e];
                sh_dot1[bt][t] = sum;
            }
            __syncthreads();
        }

        if (t < v_chunk_dim)
        {
            float g_h = __expf(g[head]);
            float beta_h = __bfloat162float(beta[head]);

            // Read v head; delta rule subtracts the decayed state readback, Mamba2 injects raw v
            float v = __bfloat162float(gl_v[t]);
            if constexpr (!MAMBA2)
            {
                float dot1 = 0.0f;
                #pragma unroll
                for (int s = 0; s < SUBK; ++s) dot1 += sh_dot1[s][t];
                v -= dot1 * g_h;
            }

            // Update step
            float v_out = 0.0f;
            float* sh_k_rd = sh_k + bt * bts;
            float* sh_q_rd = sh_q + bt * bts;

            #pragma unroll
            for (int e = 0; e < MAX_BTS; ++e)
            {
                if (e < bts)
                {
                    // State update step, k x v
                    float state = st[e];
                    state = state * g_h + sh_k_rd[e] * v * beta_h;
                    st[e] = state;

                    // Accumulate attn output
                    v_out = v_out + sh_q_rd[e] * state;
                }
            }
            sh_dot2[bt][t] = v_out;
        }
        __syncthreads();

        if (t < v_chunk_dim && bt == 0 && core_attn_out)
        {
            bfloat16* out = core_attn_out + head * v_head_dim + v_start;
            float v_out = 0.0f;
            #pragma unroll
            for (int s = 0; s < SUBK; ++s) v_out += sh_dot2[s][t];

            // Store attn output
            if constexpr (MAMBA2)
                out[t] = __float2bfloat16_rz(v_out + D[head] * __bfloat162float(gl_v[t]));
            else
                out[t] = __float2bfloat16_rz(v_out * scale);
        }

        // Next seq index
        mixed_qkv +=        (size_t) op.tstride * (2 * k_head_dim * num_k_heads + v_head_dim * num_v_heads);
        g +=                (size_t) op.tstride * num_v_heads;
        beta +=             (size_t) op.tstride * num_v_heads;
        if (core_attn_out) core_attn_out += num_v_heads * v_head_dim;
    }

    if (t < v_chunk_dim && op.steps > 0)
    {
        TS* rs = (TS*) op.final_state + st_offset;
        #pragma unroll
        for (int e = 0; e < MAX_BTS; ++e)
            if (e < bts) state_st(rs + e * v_head_dim, st[e]);
    }
}

template <int V_SPLIT, bool CHANNELWISE, typename TS>
__device__ __forceinline__ void scan_body_128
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
    constexpr size_t HEAD_STATE_SIZE = HEAD_DIM * HEAD_DIM;

    int group = num_v_heads / num_k_heads;
    const bfloat16* mixed_qkv = op.qkv;
    const float* g = op.g;
    const bfloat16* beta = op.beta;
    bfloat16* core_attn_out = op.out;

    int t = threadIdx.x;
    int bt = threadIdx.y;
    int lane = t % 32;
    int warp = t / 32;
    int head = blockIdx.y;
    int k_head = head / group;
    int v_chunk = blockIdx.z;
    int v_start = v_chunk * V_CHUNK_DIM;

    __shared__ float sh_red[2][HEAD_DIM / 32];
    __shared__ float sh_k[HEAD_DIM];
    __shared__ float sh_q[HEAD_DIM];
    // Per-k-slice partials, reduced in a fixed order by the consumer (see the generic kernel)
    __shared__ float sh_dot1[SUBK][V_CHUNK_DIM];
    __shared__ float sh_dot2[SUBK][V_CHUNK_DIM];
    __shared__ float sh_g[CHANNELWISE ? HEAD_DIM : 1];

    // Each thread owns one v column over BTS k rows of its head's state and nothing else reads them
    // during the scan, so the slice stays in registers across tokens: read once from read_state,
    // written once to final_state
    float st[BTS];
    const size_t st_offset = head * HEAD_STATE_SIZE + v_start + t + bt * BTS * HEAD_DIM;
    if (t < V_CHUNK_DIM)
    {
        const TS* rs = (const TS*) op.read_state + st_offset;
        #pragma unroll
        for (int e = 0; e < BTS; ++e) st[e] = state_ld(rs + e * HEAD_DIM);
    }

    for (int s = 0; s < op.steps; ++s)
    {
        const bfloat16* gl_q = mixed_qkv + k_head * HEAD_DIM;
        const bfloat16* gl_k = mixed_qkv + (num_k_heads + k_head) * HEAD_DIM;
        const bfloat16* gl_v = mixed_qkv + (2 * num_k_heads * HEAD_DIM) + head * HEAD_DIM + v_start;

        if constexpr (V_SPLIT == 4)
        {
            // Block is (32, 4) = 128 threads = 4 warps (warp id = bt, lane = t).
            // All 4 warps cooperate to load & L2-normalize the 128 Q/K elements with identical
            // reduction order to the 512-thread path, eliminating 384 idle threads & 75% reg waste.
            const int qk_idx = bt * V_CHUNK_DIM + t;
            float q = __bfloat162float(gl_q[qk_idx]);
            float k = __bfloat162float(gl_k[qk_idx]);

            float sumq = q * q;
            float sumk = k * k;
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2)
            {
                sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
            }
            if (t == 0)
            {
                sh_red[0][bt] = sumq;
                sh_red[1][bt] = sumk;
            }
            __syncthreads();

            sumq = t < HEAD_DIM / 32 ? sh_red[0][t] : 0.0f;
            sumk = t < HEAD_DIM / 32 ? sh_red[1][t] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset /= 2)
            {
                sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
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
            float q = __bfloat162float(gl_q[t]);
            float k = __bfloat162float(gl_k[t]);

            float sumq = q * q;
            float sumk = k * k;
            #pragma unroll
            for(int offset = 16; offset > 0; offset /= 2)
            {
                sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
            }
            if (lane == 0)
            {
                sh_red[0][warp] = sumq;
                sh_red[1][warp] = sumk;
            }
            __syncthreads();

            sumq = lane < HEAD_DIM / 32 ? sh_red[0][lane] : 0.0f;
            sumk = lane < HEAD_DIM / 32 ? sh_red[1][lane] : 0.0f;
            #pragma unroll
            for(int offset = 16; offset > 0; offset /= 2)
            {
                sumq += __shfl_xor_sync(0xffffffff, sumq, offset);
                sumk += __shfl_xor_sync(0xffffffff, sumk, offset);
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

            #pragma unroll
            for (int e = 0; e < BTS; ++e)
            {
                if constexpr (CHANNELWISE)
                    // Decay folded per k-channel: kv_mem reads the decayed state
                    sum = sum + sh_k_rd[e] * sh_g_rd[e] * st[e];
                else
                    sum = sum + sh_k_rd[e] * st[e];
            }
            sh_dot1[bt][t] = sum;
        }
        __syncthreads();

        if (t < V_CHUNK_DIM)
        {
            float g_h = CHANNELWISE ? 1.0f : __expf(g[head]);
            float beta_h = __bfloat162float(beta[head]);
            // CHANNELWISE: sh_dot1 already read the decayed state, no head-wide factor
            float dot1 = 0.0f;
            #pragma unroll
            for (int s = 0; s < SUBK; ++s) dot1 += sh_dot1[s][t];
            float v = __bfloat162float(gl_v[t]) - dot1 * g_h;
            float v_out = 0.0f;
            float* sh_k_rd = sh_k + bt * BTS;
            float* sh_g_rd = sh_g + bt * BTS;
            float* sh_q_rd = sh_q + bt * BTS;

            #pragma unroll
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
            bfloat16* out = core_attn_out + head * HEAD_DIM + v_start;
            float v_out = 0.0f;
            #pragma unroll
            for (int s = 0; s < SUBK; ++s) v_out += sh_dot2[s][t];
            out[t] = __float2bfloat16_rz(v_out * scale);
        }

        mixed_qkv +=        (size_t) op.tstride * (2 * HEAD_DIM * num_k_heads + HEAD_DIM * num_v_heads);
        g +=                (size_t) op.tstride * num_v_heads * (CHANNELWISE ? HEAD_DIM : 1);
        beta +=             (size_t) op.tstride * num_v_heads;
        if (core_attn_out) core_attn_out += num_v_heads * HEAD_DIM;
    }

    if (t < V_CHUNK_DIM && op.steps > 0)
    {
        TS* rs = (TS*) op.final_state + st_offset;
        #pragma unroll
        for (int e = 0; e < BTS; ++e) state_st(rs + e * HEAD_DIM, st[e]);
    }
}

// Kernel entry points. The pool is [num_rows, history_stride, (group * num_k_heads), dk, dv];
// a sequence's state occupies one row (history_stride 1 in the production pool)

template <int MAX_HEAD_DIM, int MODE, int V_SPLIT, bool MAMBA2, typename TS>
__global__ __launch_bounds__(MAX_HEAD_DIM * SUBK)
void cuda_recurrent_gated_delta_rule_kernel
(
                                                // k_dim = num_k_heads * k_head_dim
                                                // v_dim = num_v_heads * v_head_dim
    const bfloat16* __restrict__ mixed_qkv,     // [bsz, seqlen, (k_dim + k_dim + v_dim)]
    const float* __restrict__ g,                // [bsz, seqlen, (group * num_k_heads)]
    const bfloat16* __restrict__ beta,          // [bsz, seqlen, (group * num_k_heads)]
    void* __restrict__ recurrent_state,         // [num_rows, history_stride, (group * num_k_heads), k_head_dim, v_head_dim], TS elements
    bfloat16* __restrict__ core_attn_out,       // [bsz, seqlen, num_v_heads, v_head_dim]
    const int bsz,
    const int seqlen,
    const int num_k_heads,
    const int num_v_heads,
    const int k_head_dim,
    const int v_head_dim,
    const float scale,
    const int* __restrict__ slots,              // [bsz], state row written (and read after the first token)
    const int history_stride,
    const float* __restrict__ D,                // [num_v_heads], MAMBA2 only, else nullptr
    const int* __restrict__ slots_in            // [bsz], SCAN_SPEC: state row read by the first token
)
{
    int group = num_v_heads / num_k_heads;
    const size_t state_size = group * num_k_heads * k_head_dim * v_head_dim;
    ScanOperands op;
    resolve_scan_operands<MODE, TS>(
        op, mixed_qkv, g, beta, recurrent_state, core_attn_out, seqlen,
        2 * k_head_dim * num_k_heads + v_head_dim * num_v_heads, num_v_heads, num_v_heads,
        num_v_heads * v_head_dim, slots, slots_in, (size_t) history_stride * state_size, D, nullptr);
    scan_body<MAX_HEAD_DIM, V_SPLIT, MAMBA2, TS>(op, num_k_heads, num_v_heads, k_head_dim, v_head_dim, scale);
}

template <int MODE, int V_SPLIT, bool CHANNELWISE, typename TS>
__global__ __launch_bounds__((128 / V_SPLIT) * SUBK)
void cuda_recurrent_gated_delta_rule_kernel_128
(
                                                // k_head_dim = v_head_dim = 128
    const bfloat16* __restrict__ mixed_qkv,     // [bsz, seqlen, (k_dim + k_dim + v_dim)]
    const float* __restrict__ g,                // [bsz, seqlen, (group * num_k_heads)], or
                                                // [bsz, seqlen, heads, 128] log-decay per
                                                // k-channel when CHANNELWISE (KDA)
    const bfloat16* __restrict__ beta,          // [bsz, seqlen, (group * num_k_heads)]
    void* __restrict__ recurrent_state,         // [num_rows, history_stride, (group * num_k_heads), 128, 128], TS elements
    bfloat16* __restrict__ core_attn_out,       // [bsz, seqlen, num_v_heads, 128]
    const int bsz,
    const int seqlen,
    const int num_k_heads,
    const int num_v_heads,
    const int k_head_dim,
    const int v_head_dim,
    const float scale,
    const int* __restrict__ slots,              // [bsz]
    const int history_stride,
    const float* __restrict__ D,                // unused, matches the generic kernel signature
    const int* __restrict__ slots_in            // [bsz], SCAN_SPEC only
)
{
    constexpr int HEAD_DIM = 128;
    int group = num_v_heads / num_k_heads;
    const size_t state_size = (size_t) group * num_k_heads * HEAD_DIM * HEAD_DIM;
    ScanOperands op;
    resolve_scan_operands<MODE, TS>(
        op, mixed_qkv, g, beta, recurrent_state, core_attn_out, seqlen,
        3 * HEAD_DIM * num_k_heads + HEAD_DIM * (num_v_heads - num_k_heads),
        (size_t) num_v_heads * (CHANNELWISE ? HEAD_DIM : 1), num_v_heads,
        (size_t) num_v_heads * HEAD_DIM, slots, slots_in, (size_t) history_stride * state_size, D, nullptr);
    scan_body_128<V_SPLIT, CHANNELWISE, TS>(op, num_k_heads, num_v_heads, scale);
}

// Replay entry points: block.x = job, job table by value

template <int MAX_HEAD_DIM, int V_SPLIT, bool MAMBA2, typename TS>
__global__ __launch_bounds__(MAX_HEAD_DIM * SUBK)
void scan_replay_kernel
(
    const ScanReplayJobBatch batch,
    const int num_k_heads,
    const int num_v_heads,
    const int k_head_dim,
    const int v_head_dim,
    const float scale
)
{
    ScanOperands op;
    if (!resolve_scan_operands<SCAN_REPLAY, TS>(op, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0,
                                                nullptr, nullptr, 0, nullptr, &batch)) return;
    scan_body<MAX_HEAD_DIM, V_SPLIT, MAMBA2, TS>(op, num_k_heads, num_v_heads, k_head_dim, v_head_dim, scale);
}

template <int V_SPLIT, bool CHANNELWISE, typename TS>
__global__ __launch_bounds__((128 / V_SPLIT) * SUBK)
void scan_replay_kernel_128
(
    const ScanReplayJobBatch batch,
    const int num_k_heads,
    const int num_v_heads,
    const float scale
)
{
    ScanOperands op;
    if (!resolve_scan_operands<SCAN_REPLAY, TS>(op, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0,
                                                nullptr, nullptr, 0, nullptr, &batch)) return;
    scan_body_128<V_SPLIT, CHANNELWISE, TS>(op, num_k_heads, num_v_heads, scale);
}

void cuda_recurrent_gated_delta_rule_gr
(
    const at::Tensor& mixed_qkv,
    const at::Tensor& g,
    const at::Tensor& beta,
    at::Tensor& recurrent_state,
    at::Tensor& core_attn_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    const c10::optional<at::Tensor>& slots,
    bool history,
    const c10::optional<at::Tensor>& slots_in,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(mixed_qkv.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(!graph || slots.has_value(), "cuda_recurrent_gated_delta_rule: graph capture requires slots");
    // history (a speculative pass): the first token reads each row's base state from slots_in and
    // the pass advances the scratch row slots; see SCAN_SPEC
    TORCH_CHECK(!history || (slots.has_value() && slots_in.has_value()),
                "cuda_recurrent_gated_delta_rule: a speculative pass needs slots and slots_in");

    int bsz = mixed_qkv.size(0);
    int seqlen = mixed_qkv.size(1);
    int qkv_dim = mixed_qkv.size(2);

    TORCH_CHECK(num_k_heads > 0, "num_k_heads must be positive");
    TORCH_CHECK(num_v_heads % num_k_heads == 0, "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(k_head_dim >= 32 && k_head_dim % (8 * SUBK) == 0, "k_head_dim must be a positive multiple of 32");
    TORCH_CHECK(MAX(k_head_dim, v_head_dim) <= 256, "Max head dim exceeded");

    TORCH_CHECK(qkv_dim == 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim,
                "mixed_qkv must be [bsz, seqlen, 2*num_k_heads*k_head_dim + num_v_heads*v_head_dim]");
    // 4-dim g = per-k-channel log decay (KDA); 3-dim g = per-head log decay (GDN)
    bool channelwise = g.dim() == 4;
    if (channelwise)
    {
        TORCH_CHECK(g.size(0) == bsz && g.size(1) == seqlen && g.size(2) == num_v_heads &&
                    g.size(3) == k_head_dim,
                    "channelwise g must be [bsz, seqlen, num_v_heads, k_head_dim]");
        TORCH_CHECK(k_head_dim == 128 && v_head_dim == 128,
                    "channelwise decay (KDA) requires 128x128 head dims");
        TORCH_CHECK(g.is_contiguous(), "channelwise g must be contiguous");
    }
    else
    TORCH_CHECK(g.dim() == 3 && g.size(0) == bsz && g.size(1) == seqlen && g.size(2) == num_v_heads,
                "g must be [bsz, seqlen, num_v_heads]");
    TORCH_CHECK(beta.dim() == 3 && beta.size(0) == bsz && beta.size(1) == seqlen && beta.size(2) == num_v_heads,
                "beta must be [bsz, seqlen, num_v_heads]");
    TORCH_CHECK(recurrent_state.dim() == 5 &&
                recurrent_state.size(0) >= (slots.has_value() ? 1 : bsz) &&
                recurrent_state.size(1) >= 1 &&
                recurrent_state.size(2) == num_v_heads &&
                recurrent_state.size(3) == k_head_dim &&
                recurrent_state.size(4) == v_head_dim,
                "recurrent_state must be [num_rows, 1, num_v_heads, k_head_dim, v_head_dim]");
    TORCH_CHECK(core_attn_out.dim() == 4 &&
                core_attn_out.size(0) == bsz &&
                core_attn_out.size(1) == seqlen &&
                core_attn_out.size(2) == num_v_heads &&
                core_attn_out.size(3) == v_head_dim,
                "core_attn_out must be [bsz, seqlen, num_v_heads, v_head_dim]");

    TORCH_CHECK_DTYPE(mixed_qkv, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK(recurrent_state.scalar_type() == at::kFloat || recurrent_state.scalar_type() == at::kHalf,
                "recurrent_state must be float32 or float16");
    const bool state_half = recurrent_state.scalar_type() == at::kHalf;
    TORCH_CHECK_DTYPE(core_attn_out, kBFloat16);
    TORCH_CHECK_DTYPE_OPT(slots, kInt);
    TORCH_CHECK_DTYPE_OPT(slots_in, kInt);
    // The kernel indexes every tensor densely
    TORCH_CHECK(mixed_qkv.is_contiguous() && g.is_contiguous() && beta.is_contiguous() &&
                recurrent_state.is_contiguous() && core_attn_out.is_contiguous(),
                "cuda_recurrent_gated_delta_rule: tensors must be contiguous");

    const int* slots_ptr = (const int*) OPTPTR(slots);
    if (slots_ptr)
    {
        TORCH_CHECK(slots.value().dim() == 1 &&
                    slots.value().size(0) == bsz,
                    "slots must be [bsz]");
        TORCH_CHECK(slots.value().device() == mixed_qkv.device(),
                    "slots must be on the same device as mixed_qkv");
    }
    const int* slots_in_ptr = history ? (const int*) OPTPTR(slots_in) : nullptr;
    if (slots_in_ptr)
    {
        TORCH_CHECK(slots_in.value().dim() == 1 && slots_in.value().size(0) == bsz, "slots_in must be [bsz]");
        TORCH_CHECK(slots_in.value().device() == mixed_qkv.device(), "slots_in must be on the same device as mixed_qkv");
    }

    int v_split = (bsz == 1 && k_head_dim <= 128 && v_head_dim == 128 && num_v_heads <= 64) ? 4 : 1;
    TORCH_CHECK(v_head_dim % v_split == 0, "v_head_dim must be divisible by v_split");

    // Empty batch, sequence or v heads: no step to take, state untouched
    if (bsz == 0 || seqlen == 0 || num_v_heads == 0 || v_head_dim == 0) return;

    dim3 blocks(bsz, num_v_heads, v_split);  // group * num_k_heads
    dim3 threads(MAX(k_head_dim, v_head_dim / v_split), SUBK);
    dim3 threads_128(128 / v_split, SUBK);
    int history_stride = recurrent_state.size(1);

    float scale = 1.0f / sqrtf(k_head_dim);

    #define KERNEL_ARGS                         \
        (const bfloat16*) mixed_qkv.data_ptr(), \
        (const float*) g.data_ptr(),            \
        (const bfloat16*) beta.data_ptr(),      \
        (void*) recurrent_state.data_ptr(),     \
        (bfloat16*) core_attn_out.data_ptr(),   \
        bsz,                                    \
        seqlen,                                 \
        num_k_heads,                            \
        num_v_heads,                            \
        k_head_dim,                             \
        v_head_dim,                             \
        scale,                                  \
        slots_ptr,                              \
        history_stride,                         \
        nullptr,                                \
        slots_in_ptr

    // recurrent_state is kernel param 3, slots is param 12 and slots_in is param 15, patched when
    // running in a graph (slots_in only on speculative-pass slots, where it is recorded)
    // LAUNCH_RULE(kernel, template args...): the state element type is appended from state_half
    #define LAUNCH_RULE_T(TS, TH, K, ...)                                                 \
    {                                                                                     \
        K<__VA_ARGS__, TS><<<blocks, TH, 0, stream>>>(KERNEL_ARGS);                       \
        if (graph)                                                                        \
        {                                                                                 \
            graph->record_param((void*) &K<__VA_ARGS__, TS>, GP_gdn_rule_state, 3);       \
            graph->record_param((void*) &K<__VA_ARGS__, TS>, GP_gdn_rule_slots, 12);      \
            if (history)                                                                  \
                graph->record_param((void*) &K<__VA_ARGS__, TS>, GP_gdn_rule_slots_in, 15); \
            graph->record_param((void*) &K<__VA_ARGS__, TS>, GP_end, 0);                  \
        }                                                                                 \
    }
    #define LAUNCH_RULE(K, ...)                                                           \
    {                                                                                     \
        if (state_half) LAUNCH_RULE_T(__half, threads, K, __VA_ARGS__)                    \
        else            LAUNCH_RULE_T(float, threads, K, __VA_ARGS__)                     \
    }
    #define LAUNCH_RULE_128(K, ...)                                                       \
    {                                                                                     \
        if (state_half) LAUNCH_RULE_T(__half, threads_128, K, __VA_ARGS__)                \
        else            LAUNCH_RULE_T(float, threads_128, K, __VA_ARGS__)                 \
    }

    if (channelwise)
    {
        if (!history)
        {
            if (v_split == 4) LAUNCH_RULE_128(cuda_recurrent_gated_delta_rule_kernel_128, SCAN_INPLACE, 4, true)
            else              LAUNCH_RULE_128(cuda_recurrent_gated_delta_rule_kernel_128, SCAN_INPLACE, 1, true)
        }
        else
        {
            if (v_split == 4) LAUNCH_RULE_128(cuda_recurrent_gated_delta_rule_kernel_128, SCAN_SPEC, 4, true)
            else              LAUNCH_RULE_128(cuda_recurrent_gated_delta_rule_kernel_128, SCAN_SPEC, 1, true)
        }
    }
    else if (!history)
    {
        if (k_head_dim == 128 && v_head_dim == 128)
        {
            if (v_split == 4) LAUNCH_RULE_128(cuda_recurrent_gated_delta_rule_kernel_128, SCAN_INPLACE, 4, false)
            else              LAUNCH_RULE_128(cuda_recurrent_gated_delta_rule_kernel_128, SCAN_INPLACE, 1, false)
        }
        else if (threads.x <= 128)
        {
            if (v_split == 4) LAUNCH_RULE(cuda_recurrent_gated_delta_rule_kernel, 128, SCAN_INPLACE, 4, false)
            else              LAUNCH_RULE(cuda_recurrent_gated_delta_rule_kernel, 128, SCAN_INPLACE, 1, false)
        }
        else if (threads.x <= 256)
                              LAUNCH_RULE(cuda_recurrent_gated_delta_rule_kernel, 256, SCAN_INPLACE, 1, false)
        else TORCH_CHECK(false, "Max head dim exceeded");
    }
    else
    {
        if (k_head_dim == 128 && v_head_dim == 128)
        {
            if (v_split == 4) LAUNCH_RULE_128(cuda_recurrent_gated_delta_rule_kernel_128, SCAN_SPEC, 4, false)
            else              LAUNCH_RULE_128(cuda_recurrent_gated_delta_rule_kernel_128, SCAN_SPEC, 1, false)
        }
        else if (threads.x <= 128)
        {
            if (v_split == 4) LAUNCH_RULE(cuda_recurrent_gated_delta_rule_kernel, 128, SCAN_SPEC, 4, false)
            else              LAUNCH_RULE(cuda_recurrent_gated_delta_rule_kernel, 128, SCAN_SPEC, 1, false)
        }
        else if (threads.x <= 256)
                              LAUNCH_RULE(cuda_recurrent_gated_delta_rule_kernel, 256, SCAN_SPEC, 1, false)
        else TORCH_CHECK(false, "Max head dim exceeded");
    }
    #undef LAUNCH_RULE_128
    #undef LAUNCH_RULE
    #undef LAUNCH_RULE_T
    #undef KERNEL_ARGS

    cuda_check(cudaPeekAtLastError());
}

void cuda_recurrent_gated_delta_rule
(
    const at::Tensor& mixed_qkv,
    const at::Tensor& g,
    const at::Tensor& beta,
    at::Tensor& recurrent_state,
    at::Tensor& core_attn_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    const c10::optional<at::Tensor>& slots,
    bool history,
    const c10::optional<at::Tensor>& slots_in
)
{
    cuda_recurrent_gated_delta_rule_gr(
        mixed_qkv, g, beta, recurrent_state, core_attn_out,
        num_k_heads, num_v_heads, k_head_dim, v_head_dim, slots, history, slots_in, nullptr);
}

// Mamba2 decode helper for the BC graph: reads the in_proj output [z, xBC, dt] (float, row
// stride N >= v_dim + F + dt_first + H) and writes the bf16 conv input (transposed to the conv
// layout [B,F,S], like gated_delta_net_fused_op_3_kernel's out_mixed_qkv), the discretized dt/g
// tensors, and a genuinely contiguous copy of the gate (z) slice. All pointers are statics

__global__ void mamba2_fused_op_kernel
(
    const float* __restrict__ in_proj_out,      // [BS, N], N >= v_dim + F + dt_first + H
    bfloat16* __restrict__ out_xbc,             // [B, F, S]
    bfloat16* __restrict__ out_dt,              // [BS, H]
    float* __restrict__ out_g,                  // [BS, H]
    float* __restrict__ out_z_gate,             // [BS, v_dim], contiguous copy of proj[.., :v_dim]
    const float* __restrict__ dt_bias,          // [H]
    const float* __restrict__ a_log,            // [H]
    const int v_dim,
    const int F,
    const int H,
    const int dt_first,                         // rank's head offset into the (replicated) dt section
    const float dt_min,
    const float dt_max,
    const int BS,
    const int S,
    const int N
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cast_elems = BS * F;

    if (idx < cast_elems)
    {
        int f = idx % F;
        int row = idx / F;                      // b * S + s
        int b = row / S;
        int s = row % S;
        out_xbc[((size_t) b * F + f) * S + s] = trunc_bf16(in_proj_out[(size_t) row * N + v_dim + f]);
    }
    else
    {
        idx -= cast_elems;
        if (idx < BS * H)
        {
            int h = idx % H;
            int row = idx / H;
            float dtv = softplus(in_proj_out[(size_t) row * N + v_dim + F + dt_first + h] + dt_bias[h]);
            dtv = fminf(fmaxf(dtv, dt_min), dt_max);
            out_g[(size_t) row * H + h] = -__expf(a_log[h]) * dtv;
            out_dt[(size_t) row * H + h] = trunc_bf16(dtv);
        }
        else
        {
            idx -= BS * H;
            if (idx >= BS * v_dim) return;
            int z = idx % v_dim;
            int row = idx / v_dim;
            out_z_gate[(size_t) row * v_dim + z] = in_proj_out[(size_t) row * N + z];
        }
    }
}

void mamba2_fused_op_gr
(
    const at::Tensor& proj,         // [B,S,N], N >= v_dim + F + dt_first + H, float
    at::Tensor& xbc,                // out [B, F, S] bfloat16
    at::Tensor& dt,                 // out [B, S, H] bfloat16
    at::Tensor& g,                  // out [B, S, H] float
    at::Tensor& z_gate,             // out [B, S, v_dim] float, contiguous
    const at::Tensor& dt_bias,      // [H] float
    const at::Tensor& a_log,        // [H] float
    int v_dim,
    int dt_first,
    float dt_min,
    float dt_max,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(proj.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(proj, kFloat);
    TORCH_CHECK_DTYPE(xbc, kBFloat16);
    TORCH_CHECK_DTYPE(dt, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);
    TORCH_CHECK_DTYPE(z_gate, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kFloat);
    TORCH_CHECK_DTYPE(a_log, kFloat);

    int B = proj.size(0);
    int S = proj.size(1);
    int N = proj.size(2);
    if (B * S == 0) return;
    int F = xbc.numel() / (B * S);
    int H = dt.numel() / (B * S);
    TORCH_CHECK(N >= v_dim + F + dt_first + H, "mamba2_fused_op: proj too narrow");
    TORCH_CHECK(dt_bias.numel() == H && a_log.numel() == H && g.numel() == B * S * H, "mamba2_fused_op: bad H");
    TORCH_CHECK(z_gate.numel() == B * S * v_dim, "mamba2_fused_op: bad z_gate size");

    int BS = B * S;
    int total = BS * (F + H + v_dim);
    int blocks = CEIL_DIVIDE(total, FUSED_OP_3_THREADS);

    mamba2_fused_op_kernel<<<blocks, FUSED_OP_3_THREADS, 0, stream>>>
    (
        (const float*) proj.data_ptr(),
        (bfloat16*) xbc.data_ptr(),
        (bfloat16*) dt.data_ptr(),
        (float*) g.data_ptr(),
        (float*) z_gate.data_ptr(),
        (const float*) dt_bias.data_ptr(),
        (const float*) a_log.data_ptr(),
        v_dim,
        F,
        H,
        dt_first,
        dt_min,
        dt_max,
        BS,
        S,
        N
    );

    cuda_check(cudaPeekAtLastError());
}

/*
Mamba2 (SSD) recurrence over the conv output channels. mixed_xbc packs [x, B, C] in checkpoint
order, mapping x->v, B->k, C->q of the delta rule kernel with the correction term disabled.
num_k_heads = n_groups, k_head_dim = ssm_state_size, num_v_heads/v_head_dim = mamba heads.
dt (precomputed by mamba2_dt_op along with g = dt * A) takes the beta slot as the input scale,
and D adds the per-head skip connection y += D * x
*/

void cuda_recurrent_mamba2_gr
(
    const at::Tensor& mixed_xbc,
    const at::Tensor& g,
    const at::Tensor& dt,
    const at::Tensor& D,
    at::Tensor& recurrent_state,
    at::Tensor& core_attn_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    const c10::optional<at::Tensor>& slots,
    bool history,
    const c10::optional<at::Tensor>& slots_in,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(mixed_xbc.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(!graph || slots.has_value(), "cuda_recurrent_mamba2: graph capture requires slots");
    TORCH_CHECK(!history || (slots.has_value() && slots_in.has_value()),
                "cuda_recurrent_mamba2: a speculative pass needs slots and slots_in");

    int bsz = mixed_xbc.size(0);
    int seqlen = mixed_xbc.size(1);
    int xbc_dim = mixed_xbc.size(2);

    TORCH_CHECK(num_k_heads > 0, "num_k_heads must be positive");
    TORCH_CHECK(num_v_heads % num_k_heads == 0, "num_v_heads must be divisible by num_k_heads");
    TORCH_CHECK(k_head_dim >= 32 && k_head_dim % (8 * SUBK) == 0, "k_head_dim must be a positive multiple of 32");
    TORCH_CHECK(MAX(k_head_dim, v_head_dim) <= 256, "Max head dim exceeded");

    TORCH_CHECK(xbc_dim == 2 * num_k_heads * k_head_dim + num_v_heads * v_head_dim,
                "mixed_xbc must be [bsz, seqlen, num_v_heads*v_head_dim + 2*num_k_heads*k_head_dim]");
    TORCH_CHECK(g.dim() == 3 && g.size(0) == bsz && g.size(1) == seqlen && g.size(2) == num_v_heads,
                "g must be [bsz, seqlen, num_v_heads]");
    TORCH_CHECK(dt.dim() == 3 && dt.size(0) == bsz && dt.size(1) == seqlen && dt.size(2) == num_v_heads,
                "dt must be [bsz, seqlen, num_v_heads]");
    TORCH_CHECK(D.dim() == 1 && D.size(0) == num_v_heads, "D must be [num_v_heads]");
    TORCH_CHECK(recurrent_state.dim() == 5 &&
                recurrent_state.size(0) >= (slots.has_value() ? 1 : bsz) &&
                recurrent_state.size(1) >= 1 &&
                recurrent_state.size(2) == num_v_heads &&
                recurrent_state.size(3) == k_head_dim &&
                recurrent_state.size(4) == v_head_dim,
                "recurrent_state must be [num_rows, 1, num_v_heads, k_head_dim, v_head_dim]");
    TORCH_CHECK(core_attn_out.dim() == 4 &&
                core_attn_out.size(0) == bsz &&
                core_attn_out.size(1) == seqlen &&
                core_attn_out.size(2) == num_v_heads &&
                core_attn_out.size(3) == v_head_dim,
                "core_attn_out must be [bsz, seqlen, num_v_heads, v_head_dim]");

    TORCH_CHECK_DTYPE(mixed_xbc, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);
    TORCH_CHECK_DTYPE(dt, kBFloat16);
    TORCH_CHECK_DTYPE(D, kFloat);
    TORCH_CHECK(recurrent_state.scalar_type() == at::kFloat || recurrent_state.scalar_type() == at::kHalf,
                "recurrent_state must be float32 or float16");
    const bool state_half = recurrent_state.scalar_type() == at::kHalf;
    TORCH_CHECK_DTYPE(core_attn_out, kBFloat16);
    TORCH_CHECK_DTYPE_OPT(slots, kInt);
    TORCH_CHECK_DTYPE_OPT(slots_in, kInt);
    TORCH_CHECK(mixed_xbc.is_contiguous() && g.is_contiguous() && dt.is_contiguous() && D.is_contiguous() &&
                recurrent_state.is_contiguous() && core_attn_out.is_contiguous(),
                "cuda_recurrent_mamba2: tensors must be contiguous");

    const int* slots_ptr = (const int*) OPTPTR(slots);
    if (slots_ptr)
    {
        TORCH_CHECK(slots.value().dim() == 1 &&
                    slots.value().size(0) == bsz,
                    "slots must be [bsz]");
        TORCH_CHECK(slots.value().device() == mixed_xbc.device(),
                    "slots must be on the same device as mixed_xbc");
    }
    const int* slots_in_ptr = history ? (const int*) OPTPTR(slots_in) : nullptr;
    if (slots_in_ptr)
    {
        TORCH_CHECK(slots_in.value().dim() == 1 && slots_in.value().size(0) == bsz, "slots_in must be [bsz]");
        TORCH_CHECK(slots_in.value().device() == mixed_xbc.device(), "slots_in must be on the same device as mixed_xbc");
    }

    // Empty batch, sequence or v heads: no step to take, state untouched
    if (bsz == 0 || seqlen == 0 || num_v_heads == 0 || v_head_dim == 0) return;

    dim3 blocks(bsz, num_v_heads, 1);
    dim3 threads(MAX(k_head_dim, v_head_dim), SUBK);
    int history_stride = recurrent_state.size(1);

    float scale = 1.0f;  // unused in MAMBA2 mode

    #define KERNEL_ARGS                         \
        (const bfloat16*) mixed_xbc.data_ptr(), \
        (const float*) g.data_ptr(),            \
        (const bfloat16*) dt.data_ptr(),        \
        (void*) recurrent_state.data_ptr(),     \
        (bfloat16*) core_attn_out.data_ptr(),   \
        bsz,                                    \
        seqlen,                                 \
        num_k_heads,                            \
        num_v_heads,                            \
        k_head_dim,                             \
        v_head_dim,                             \
        scale,                                  \
        slots_ptr,                              \
        history_stride,                         \
        (const float*) D.data_ptr(),            \
        slots_in_ptr

    // recurrent_state is kernel param 3 and slots is param 12, patched when running in a graph
    // LAUNCH_RULE(kernel, template args...): the state element type is appended from state_half
    #define LAUNCH_RULE_T(TS, K, ...)                                                     \
    {                                                                                     \
        K<__VA_ARGS__, TS><<<blocks, threads, 0, stream>>>(KERNEL_ARGS);                  \
        if (graph)                                                                        \
        {                                                                                 \
            graph->record_param((void*) &K<__VA_ARGS__, TS>, GP_gdn_rule_state, 3);       \
            graph->record_param((void*) &K<__VA_ARGS__, TS>, GP_gdn_rule_slots, 12);      \
            if (history)                                                                  \
                graph->record_param((void*) &K<__VA_ARGS__, TS>, GP_gdn_rule_slots_in, 15); \
            graph->record_param((void*) &K<__VA_ARGS__, TS>, GP_end, 0);                  \
        }                                                                                 \
    }
    #define LAUNCH_RULE(K, ...)                                                           \
    {                                                                                     \
        if (state_half) LAUNCH_RULE_T(__half, K, __VA_ARGS__)                             \
        else            LAUNCH_RULE_T(float, K, __VA_ARGS__)                              \
    }

    if (!history)
    {
        if (threads.x <= 128)      LAUNCH_RULE(cuda_recurrent_gated_delta_rule_kernel, 128, SCAN_INPLACE, 1, true)
        else if (threads.x <= 256) LAUNCH_RULE(cuda_recurrent_gated_delta_rule_kernel, 256, SCAN_INPLACE, 1, true)
        else TORCH_CHECK(false, "Max head dim exceeded");
    }
    else
    {
        if (threads.x <= 128)      LAUNCH_RULE(cuda_recurrent_gated_delta_rule_kernel, 128, SCAN_SPEC, 1, true)
        else if (threads.x <= 256) LAUNCH_RULE(cuda_recurrent_gated_delta_rule_kernel, 256, SCAN_SPEC, 1, true)
        else TORCH_CHECK(false, "Max head dim exceeded");
    }
    #undef LAUNCH_RULE
    #undef LAUNCH_RULE_T
    #undef KERNEL_ARGS

    cuda_check(cudaPeekAtLastError());
}

void cuda_recurrent_mamba2
(
    const at::Tensor& mixed_xbc,
    const at::Tensor& g,
    const at::Tensor& dt,
    const at::Tensor& D,
    at::Tensor& recurrent_state,
    at::Tensor& core_attn_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    const c10::optional<at::Tensor>& slots,
    bool history,
    const c10::optional<at::Tensor>& slots_in
)
{
    cuda_recurrent_mamba2_gr(
        mixed_xbc, g, dt, D, recurrent_state, core_attn_out,
        num_k_heads, num_v_heads, k_head_dim, v_head_dim, slots, history, slots_in, nullptr);
}

#define CONV1D_MAX_K 16
#define CONV1D_NUM_THREADS 256

// Causal conv1d update for short decode steps. Equivalent to the triton kernel in
// modules/gated_delta_net_fn/conv1d.py but launchable in ~4us instead of ~50us of host time.
//
// out[b,s,d] = act(bias[d] + sum_k w[d,k] * in(b,d,s+k+1)) where the input sequence is the
// concatenation of conv_state[slot,d,0:K] and x[b,d,0:seqlen]. Without history, the last K
// inputs are written back to conv_state[slot,d,0:K]; with history, the last
// min(state_size, K+seqlen) inputs are written to the tail of the state buffer (rewindable).
// INCREMENTAL continues a history pass one step at a time (a recurrent draft model drafting
// token by token): the window is the tail of the buffer (the last K inputs the pass has seen,
// not the committed window at [0:K]), and the whole row shifts left by seqlen before the new
// inputs land at the tail, so after t such steps the tail holds exactly what one history pass
// over those t tokens would have written. The shift runs over the committed window too; that is
// fine because every speculative pass ends in a rewind, which rewrites [0:K] from the tail
// before anything reads it again.
//
// The element types are template parameters: the GDN / Mamba2 mixers run it in bf16 throughout, on a
// channel-major input. The short convolutions of the Inkling2 family (modules/short_conv.py, CausalConv) run
// fp16 or fp32 activations against fp32 weights and an fp16 state, on the token-major projection output
// (TOKEN_MAJOR), with several convolutions of a layer sharing one state buffer (state_dim channels per slot,
// this one's starting at state_off). DYN adds per-token tap offsets shared within a channel group to the
// static taps: dyn[b, s, d / dyn_group, j] goes to the input j steps back.

__device__ __forceinline__ float conv1d_get(const bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float conv1d_get(const half v) { return __half2float(v); }
__device__ __forceinline__ float conv1d_get(const float v) { return v; }
__device__ __forceinline__ void conv1d_put(bfloat16& d, const float v) { d = __float2bfloat16_rn(v); }
__device__ __forceinline__ void conv1d_put(half& d, const float v) { d = __float2half_rn(v); }
__device__ __forceinline__ void conv1d_put(float& d, const float v) { d = v; }

template <bool ACT, bool HISTORY, bool INCREMENTAL = false,
          typename TX = bfloat16, typename TS = bfloat16, typename TW = bfloat16, typename TO = bfloat16,
          bool TOKEN_MAJOR = false, bool DYN = false>
__global__ __launch_bounds__(CONV1D_NUM_THREADS)
void conv1d_update_kernel
(
    const TX* __restrict__ x,                 // (bsz, dim, seqlen), or (bsz, seqlen, dim) with TOKEN_MAJOR
    TS* __restrict__ conv_state,              // (num_slots, state_dim, state_size)
    const int* __restrict__ slots,            // (bsz) or null (identity)
    const TW* __restrict__ weight,            // (dim, K)
    const TW* __restrict__ bias,              // (dim) or null
    TO* __restrict__ out,                     // (bsz, seqlen, dim)
    const int dim,
    const int seqlen,
    const int state_size,
    const int K,
    const int state_dim,
    const int state_off,
    const float* __restrict__ dyn,            // DYN: (bsz, seqlen, dim / dyn_group, K)
    const int dyn_group
)
{
    int d = blockIdx.x * CONV1D_NUM_THREADS + threadIdx.x;
    if (d >= dim) return;
    int b = blockIdx.y;
    int slot = slots ? slots[b] : b;

    TS* state_d = conv_state + ((size_t) slot * state_dim + state_off + d) * state_size;

    auto x_in = [&] (int s) -> float
    {
        if constexpr (TOKEN_MAJOR)
            return conv1d_get(x[((size_t) b * seqlen + s) * dim + d]);
        else
            return conv1d_get(x[((size_t) b * dim + d) * seqlen + s]);
    };

    float w[CONV1D_MAX_K];
    #pragma unroll
    for (int k = 0; k < CONV1D_MAX_K; ++k)
        if (k < K) w[k] = conv1d_get(weight[(size_t) d * K + k]);

    float bias_d = bias ? conv1d_get(bias[d]) : 0.0f;

    // Previous window; win[K-1] slot is filled with the current input each step
    float old_state[CONV1D_MAX_K];
    float win[CONV1D_MAX_K];
    const int win_off = INCREMENTAL ? state_size - K : 0;
    #pragma unroll
    for (int k = 0; k < CONV1D_MAX_K; ++k)
        if (k < K) old_state[k] = conv1d_get(state_d[win_off + k]);
    #pragma unroll
    for (int k = 0; k < CONV1D_MAX_K - 1; ++k)
        if (k < K - 1) win[k] = old_state[k + 1];

    const int last = K > 0 ? K - 1 : 0;     // K = 0: the slot is written but never read
    for (int s = 0; s < seqlen; ++s)
    {
        win[last] = x_in(s);

        float acc = bias_d;
        if constexpr (DYN)
        {
            // win[k] is the input K - 1 - k steps back
            const float* dyn_s = dyn + (((size_t) b * seqlen + s) * (dim / dyn_group) + d / dyn_group) * K;
            #pragma unroll
            for (int k = 0; k < CONV1D_MAX_K; ++k)
                if (k < K) acc = fmaf(w[k] + dyn_s[K - 1 - k], win[k], acc);
        }
        else
        {
            #pragma unroll
            for (int k = 0; k < CONV1D_MAX_K; ++k)
                if (k < K) acc = fmaf(w[k], win[k], acc);
        }

        if constexpr (ACT)
            acc *= _sigmoid_fast_exp(acc);

        conv1d_put(out[((size_t) b * seqlen + s) * dim + d], acc);

        #pragma unroll
        for (int k = 0; k < CONV1D_MAX_K - 1; ++k)
            if (k < K - 1) win[k] = win[k + 1];
    }

    if constexpr (!HISTORY)
    {
        #pragma unroll
        for (int k = 0; k < CONV1D_MAX_K; ++k)
        {
            if (k < K)
            {
                int src_t = seqlen + k;
                float v = (src_t < K) ? old_state[src_t] : x_in(src_t - K);
                conv1d_put(state_d[k], v);
            }
        }
    }
    else if constexpr (INCREMENTAL)
    {
        // Shift the row left by seqlen (one thread owns the whole row, so in order), then append
        int n = seqlen < state_size ? seqlen : state_size;
        for (int j = 0; j < state_size - n; ++j)
            state_d[j] = state_d[j + n];
        for (int j = 0; j < n; ++j)
            conv1d_put(state_d[state_size - n + j], x_in(seqlen - n + j));
    }
    else
    {
        int total = K + seqlen;
        int write_size = state_size < total ? state_size : total;
        int dst_start = state_size - write_size;
        int src_start = total - write_size;
        for (int j = 0; j < write_size; ++j)
        {
            int src_t = src_start + j;
            float v = (src_t < K) ? old_state[src_t] : x_in(src_t - K);
            conv1d_put(state_d[dst_start + j], v);
        }
    }
}

// Settled step over a long sequence, token-major fp family. The filter has no feedback, so the sequence splits
// into runs of CONV1D_RUN tokens, one block per (channel block, sequence, run). A thread still owns one channel
// and walks its run in order, so the block's reads and writes stay coalesced. Run 0 reads the old state and
// writes the new one (the last K inputs); every other run takes its window from the inputs before it. x and
// out must not overlap: a run reads inputs that belong to the run before it.
// STACK: the result goes into a residual stack (bsz, seqlen, stack_slots, dim) instead, added to slot 0, or
// with push_slot >= 0 slot 0 moves there first and starts over from the result (attn_res_apply's two forms)
#define CONV1D_RUN 32
#define CONV1D_RUNS_MIN_SEQLEN 64
static_assert(CONV1D_RUN >= CONV1D_MAX_K, "a run's window must fit in the run before it");

template <typename TX, typename TS, typename TW, typename TO, bool DYN, bool STACK = false>
__global__ __launch_bounds__(CONV1D_NUM_THREADS)
void conv1d_settle_runs_kernel
(
    const TX* __restrict__ x,                 // (bsz, seqlen, dim)
    TS* __restrict__ conv_state,              // (num_slots, state_dim, state_size)
    const int* __restrict__ slots,            // (bsz) or null (identity)
    const TW* __restrict__ weight,            // (dim, K)
    TO* __restrict__ out,                     // (bsz, seqlen, dim); STACK: (bsz, seqlen, stack_slots, dim)
    const int dim,
    const int seqlen,
    const int state_size,
    const int K,
    const int state_dim,
    const int state_off,
    const float* __restrict__ dyn,            // DYN: (bsz, seqlen, dim / dyn_group, K)
    const int dyn_group,
    const int stack_slots,
    const int push_slot
)
{
    int d = blockIdx.x * CONV1D_NUM_THREADS + threadIdx.x;
    if (d >= dim) return;
    int b = blockIdx.y;
    const int s0 = blockIdx.z * CONV1D_RUN;
    const int s1 = s0 + CONV1D_RUN < seqlen ? s0 + CONV1D_RUN : seqlen;

    auto x_in = [&] (int s) -> float
    {
        return conv1d_get(x[((size_t) b * seqlen + s) * dim + d]);
    };

    float w[CONV1D_MAX_K];
    #pragma unroll
    for (int k = 0; k < CONV1D_MAX_K; ++k)
        if (k < K) w[k] = conv1d_get(weight[(size_t) d * K + k]);

    // Window of the K - 1 inputs before the run; win[K-1] is filled with the current input each step
    float old_state[CONV1D_MAX_K];
    float win[CONV1D_MAX_K];
    TS* state_d = nullptr;
    if (s0 == 0)
    {
        int slot = slots ? slots[b] : b;
        state_d = conv_state + ((size_t) slot * state_dim + state_off + d) * state_size;
        #pragma unroll
        for (int k = 0; k < CONV1D_MAX_K; ++k)
            if (k < K) old_state[k] = conv1d_get(state_d[k]);
        #pragma unroll
        for (int k = 0; k < CONV1D_MAX_K - 1; ++k)
            if (k < K - 1) win[k] = old_state[k + 1];
    }
    else
    {
        #pragma unroll
        for (int k = 0; k < CONV1D_MAX_K - 1; ++k)
            if (k < K - 1) win[k] = x_in(s0 - (K - 1) + k);
    }

    const int last = K > 0 ? K - 1 : 0;
    for (int s = s0; s < s1; ++s)
    {
        win[last] = x_in(s);

        float acc = 0.0f;
        if constexpr (DYN)
        {
            const float* dyn_s = dyn + (((size_t) b * seqlen + s) * (dim / dyn_group) + d / dyn_group) * K;
            #pragma unroll
            for (int k = 0; k < CONV1D_MAX_K; ++k)
                if (k < K) acc = fmaf(w[k] + dyn_s[K - 1 - k], win[k], acc);
        }
        else
        {
            #pragma unroll
            for (int k = 0; k < CONV1D_MAX_K; ++k)
                if (k < K) acc = fmaf(w[k], win[k], acc);
        }

        if constexpr (STACK)
        {
            TO* o = out + ((size_t) b * seqlen + s) * stack_slots * dim + d;
            if (push_slot >= 0)
            {
                o[(size_t) push_slot * dim] = o[0];
                o[0] = acc;
            }
            else
                o[0] += acc;
        }
        else
            conv1d_put(out[((size_t) b * seqlen + s) * dim + d], acc);

        #pragma unroll
        for (int k = 0; k < CONV1D_MAX_K - 1; ++k)
            if (k < K - 1) win[k] = win[k + 1];
    }

    if (s0 == 0)
    {
        #pragma unroll
        for (int k = 0; k < CONV1D_MAX_K; ++k)
        {
            if (k < K)
            {
                int src_t = seqlen + k;
                float v = (src_t < K) ? old_state[src_t] : x_in(src_t - K);
                conv1d_put(state_d[k], v);
            }
        }
    }
}

void cuda_causal_conv1d_update_gr
(
    const at::Tensor& x,
    at::Tensor& conv_state,
    const c10::optional<at::Tensor>& slots,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& out,
    bool activation,
    bool history,
    Graph* graph,
    bool incremental,
    const c10::optional<at::Tensor>& dyn,
    bool token_major,
    int state_offset
)
{
    TORCH_CHECK(!incremental || history, "cuda_causal_conv1d_update: incremental steps are history steps");
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(!graph || slots.has_value(), "cuda_causal_conv1d_update: graph capture requires slots");

    // Two element type families: bf16 throughout (the GDN / Mamba2 mixers, with optional token-major
    // fp32 input to read qkv directly without an intermediate cast/transpose), or an fp16 state with
    // fp32 weights and fp16 / fp32 activations (CausalConv)
    const bool fp = conv_state.scalar_type() == at::kHalf;
    const bool bf16_tm_f32 = !fp && token_major && x.scalar_type() == at::kFloat;

    TORCH_CHECK(x.dim() == 3, "x must be (bsz, dim, seqlen), or (bsz, seqlen, dim) with token_major");
    int bsz = x.size(0);
    int dim = token_major ? x.size(2) : x.size(1);
    int seqlen = token_major ? x.size(1) : x.size(2);
    int state_size = conv_state.size(2);
    int K = weight.size(1);

    TORCH_CHECK(K <= CONV1D_MAX_K, "conv kernel size exceeds CONV1D_MAX_K");
    TORCH_CHECK(state_size >= K, "conv_state must have at least K entries");
    TORCH_CHECK(x.is_contiguous() && conv_state.is_contiguous() && weight.is_contiguous() && out.is_contiguous(),
                "x, conv_state, weight and out must be contiguous");
    TORCH_CHECK(conv_state.dim() == 3, "conv_state must be (num_slots, dim, state_size)");
    int state_dim = conv_state.size(1);
    TORCH_CHECK(state_offset >= 0 && state_offset + dim <= state_dim && (fp || state_dim == dim),
                "conv_state must be (num_slots, dim, state_size)");
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == dim,
                "weight must be (dim, K)");
    TORCH_CHECK(out.dim() == 3 && out.size(0) == bsz && out.size(1) == seqlen && out.size(2) == dim,
                "out must be (bsz, seqlen, dim)");
    TORCH_CHECK(!bias.has_value() || (bias.value().dim() == 1 && bias.value().size(0) == dim && bias.value().is_contiguous()),
                "bias must be a contiguous (dim) tensor");
    if (fp)
    {
        TORCH_CHECK(token_major && !activation && !bias.has_value(),
                    "cuda_causal_conv1d_update: the fp16-state form is token-major, without activation or bias");
        TORCH_CHECK_DTYPE(weight, kFloat);
        TORCH_CHECK((x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat) &&
                    (out.scalar_type() == x.scalar_type() || (out.scalar_type() == at::kFloat && !dyn.has_value())),
                    "cuda_causal_conv1d_update: x fp16 or fp32, out of the same type or fp32");
    }
    else
    {
        TORCH_CHECK(!dyn.has_value() && (!token_major || bf16_tm_f32),
                    "cuda_causal_conv1d_update: the bf16 form is channel-major bf16 or token-major fp32, without dynamic taps");
        if (!bf16_tm_f32) TORCH_CHECK_DTYPE(x, kBFloat16);
        TORCH_CHECK_DTYPE(conv_state, kBFloat16);
        TORCH_CHECK_DTYPE(weight, kBFloat16);
        TORCH_CHECK_DTYPE_OPT(bias, kBFloat16);
        TORCH_CHECK_DTYPE(out, kBFloat16);
    }
    TORCH_CHECK_DTYPE_OPT(slots, kInt);

    const int* slots_ptr = (const int*) OPTPTR(slots);
    if (slots_ptr)
    {
        TORCH_CHECK(slots.value().dim() == 1 && slots.value().size(0) == bsz, "slots must be (bsz)");
    }
    else
    {
        TORCH_CHECK(conv_state.size(0) >= bsz, "conv_state too small for batch without slots");
    }

    // Per-token tap offsets, shared within each of dim / dyn_group channel groups
    const float* dyn_ptr = nullptr;
    int dyn_group = 1;
    if (dyn.has_value())
    {
        const at::Tensor& dy = dyn.value();
        TORCH_CHECK_DTYPE(dy, kFloat);
        TORCH_CHECK(dy.is_contiguous() && dy.dim() == 4 && dy.size(0) == bsz && dy.size(1) == seqlen && dy.size(3) == K &&
                    dy.size(2) > 0 && dim % dy.size(2) == 0, "dyn must be a contiguous (bsz, seqlen, groups, K) tensor");
        TORCH_CHECK(x.scalar_type() == at::kHalf, "cuda_causal_conv1d_update: dynamic taps take fp16 activations");
        dyn_ptr = (const float*) dy.data_ptr();
        dyn_group = dim / dy.size(2);
    }

    // Empty batch, channels or sequence: no step to take, state untouched
    if (bsz == 0 || dim == 0 || seqlen == 0) return;

    dim3 blocks(CEIL_DIVIDE(dim, CONV1D_NUM_THREADS), bsz);

    #define KERNEL_ARGS(TX, TS, TW, TO)             \
        (const TX*) x.data_ptr(),                   \
        (TS*) conv_state.data_ptr(),                \
        slots_ptr,                                  \
        (const TW*) weight.data_ptr(),              \
        (const TW*) OPTPTR(bias),                   \
        (TO*) out.data_ptr(),                       \
        dim, seqlen, state_size, K,                 \
        state_dim, state_offset, dyn_ptr, dyn_group

    // conv_state is kernel param 1 and slots is param 2, patched when running in a graph
    #define LAUNCH_CONV(...)                                                              \
    {                                                                                     \
        __VA_ARGS__<<<blocks, CONV1D_NUM_THREADS, 0, stream>>>                            \
            (KERNEL_ARGS(bfloat16, bfloat16, bfloat16, bfloat16));                        \
        if (graph)                                                                        \
        {                                                                                 \
            graph->record_param((void*) &__VA_ARGS__, GP_conv1d_state, 1);                \
            graph->record_param((void*) &__VA_ARGS__, GP_conv1d_slots, 2);                \
            graph->record_param((void*) &__VA_ARGS__, GP_end, 0);                         \
        }                                                                                 \
    }

    // fp16-state family: HIST / INCR as template arguments, activation types TA in and TB out
    #define LAUNCH_CONV_FP(HIST, INCR, TA, TB, DYN)                                       \
    {                                                                                     \
        auto kernel = &conv1d_update_kernel<false, HIST, INCR, TA, half, float, TB, true, DYN>;     \
        kernel<<<blocks, CONV1D_NUM_THREADS, 0, stream>>>(KERNEL_ARGS(TA, half, float, TB));        \
        if (graph)                                                                        \
        {                                                                                 \
            graph->record_param((void*) kernel, GP_conv1d_state, 1);                      \
            graph->record_param((void*) kernel, GP_conv1d_slots, 2);                      \
            graph->record_param((void*) kernel, GP_end, 0);                               \
        }                                                                                 \
    }
    #define LAUNCH_CONV_FP_MODE(TA, TB, DYN)                                              \
    {                                                                                     \
        if (incremental)  { LAUNCH_CONV_FP(true, true, TA, TB, DYN) }                     \
        else if (history) { LAUNCH_CONV_FP(true, false, TA, TB, DYN) }                    \
        else              { LAUNCH_CONV_FP(false, false, TA, TB, DYN) }                   \
    }

    // Token-major fp32 input into bf16 conv state/weight/out (direct qkv read for BC_GatedDeltaNetSplit)
    #define LAUNCH_CONV_TM_F32(ACT, HIST, INCR)                                           \
    {                                                                                     \
        auto kernel = &conv1d_update_kernel<ACT, HIST, INCR, float, bfloat16, bfloat16, bfloat16, true, false>; \
        kernel<<<blocks, CONV1D_NUM_THREADS, 0, stream>>>(KERNEL_ARGS(float, bfloat16, bfloat16, bfloat16));    \
        if (graph)                                                                        \
        {                                                                                 \
            graph->record_param((void*) kernel, GP_conv1d_state, 1);                      \
            graph->record_param((void*) kernel, GP_conv1d_slots, 2);                      \
            graph->record_param((void*) kernel, GP_end, 0);                               \
        }                                                                                 \
    }

    // Settled step of a long sequence into a separate output: one block per run of tokens
    const char* x_lo = (const char*) x.data_ptr();
    const char* o_lo = (const char*) out.data_ptr();
    const bool disjoint = x_lo + x.nbytes() <= o_lo || o_lo + out.nbytes() <= x_lo;
    if (fp && !history && !graph && seqlen >= CONV1D_RUNS_MIN_SEQLEN && disjoint)
    {
        dim3 runs(CEIL_DIVIDE(dim, CONV1D_NUM_THREADS), bsz, CEIL_DIVIDE(seqlen, CONV1D_RUN));
        #define LAUNCH_CONV_RUNS(TA, TB, DYN)                                             \
            conv1d_settle_runs_kernel<TA, half, float, TB, DYN><<<runs, CONV1D_NUM_THREADS, 0, stream>>>    \
            (                                                                             \
                (const TA*) x.data_ptr(), (half*) conv_state.data_ptr(), slots_ptr,       \
                (const float*) weight.data_ptr(), (TB*) out.data_ptr(),                   \
                dim, seqlen, state_size, K, state_dim, state_offset, dyn_ptr, dyn_group,  \
                0, -1                                                                     \
            );
        if (dyn_ptr)                                LAUNCH_CONV_RUNS(half, half, true)
        else if (x.scalar_type() == at::kFloat)     LAUNCH_CONV_RUNS(float, float, false)
        else if (out.scalar_type() == at::kFloat)   LAUNCH_CONV_RUNS(half, float, false)
        else                                        LAUNCH_CONV_RUNS(half, half, false)
        #undef LAUNCH_CONV_RUNS
    }
    else if (fp)
    {
        if (dyn_ptr)                                LAUNCH_CONV_FP_MODE(half, half, true)
        else if (x.scalar_type() == at::kFloat)     LAUNCH_CONV_FP_MODE(float, float, false)
        else if (out.scalar_type() == at::kFloat)   LAUNCH_CONV_FP_MODE(half, float, false)
        else                                        LAUNCH_CONV_FP_MODE(half, half, false)
    }
    else if (bf16_tm_f32)
    {
        if (activation)
        {
            if (incremental)  { LAUNCH_CONV_TM_F32(true, true, true) }
            else if (history) { LAUNCH_CONV_TM_F32(true, true, false) }
            else              { LAUNCH_CONV_TM_F32(true, false, false) }
        }
        else
        {
            if (incremental)  { LAUNCH_CONV_TM_F32(false, true, true) }
            else if (history) { LAUNCH_CONV_TM_F32(false, true, false) }
            else              { LAUNCH_CONV_TM_F32(false, false, false) }
        }
    }
    else if (activation)
    {
        if (incremental)  LAUNCH_CONV(conv1d_update_kernel<true, true, true>)
        else if (history) LAUNCH_CONV(conv1d_update_kernel<true, true>)
        else              LAUNCH_CONV(conv1d_update_kernel<true, false>)
    }
    else
    {
        if (incremental)  LAUNCH_CONV(conv1d_update_kernel<false, true, true>)
        else if (history) LAUNCH_CONV(conv1d_update_kernel<false, true>)
        else              LAUNCH_CONV(conv1d_update_kernel<false, false>)
    }
    #undef LAUNCH_CONV_TM_F32
    #undef LAUNCH_CONV_FP_MODE
    #undef LAUNCH_CONV_FP
    #undef LAUNCH_CONV
    #undef KERNEL_ARGS

    cuda_check(cudaPeekAtLastError());
}

void causal_conv1d_into_stack
(
    const at::Tensor& x,
    at::Tensor& conv_state,
    const c10::optional<at::Tensor>& slots,
    const at::Tensor& weight,
    at::Tensor& stack,
    int push_slot,
    int state_offset
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(x.dim() == 3 && x.is_contiguous() && (x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat),
                "causal_conv1d_into_stack: x must be a contiguous (bsz, seqlen, dim) fp16 or fp32 tensor");
    const int bsz = x.size(0), seqlen = x.size(1), dim = x.size(2);
    TORCH_CHECK_DTYPE(conv_state, kHalf);
    TORCH_CHECK_DTYPE(weight, kFloat);
    TORCH_CHECK_DTYPE(stack, kFloat);
    TORCH_CHECK_DTYPE_OPT(slots, kInt);
    TORCH_CHECK(conv_state.dim() == 3 && conv_state.is_contiguous(), "conv_state must be (num_slots, dim, state_size)");
    const int state_dim = conv_state.size(1), state_size = conv_state.size(2);
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == dim && weight.is_contiguous(), "weight must be (dim, K)");
    const int K = weight.size(1);
    TORCH_CHECK(K <= CONV1D_MAX_K && state_size >= K, "conv kernel size exceeds CONV1D_MAX_K or the state");
    TORCH_CHECK(state_offset >= 0 && state_offset + dim <= state_dim, "state_offset out of range");
    TORCH_CHECK(stack.dim() == 4 && stack.is_contiguous() && stack.size(0) == bsz && stack.size(1) == seqlen &&
                stack.size(3) == dim, "stack must be a contiguous (bsz, seqlen, slots, dim) tensor");
    const int stack_slots = stack.size(2);
    TORCH_CHECK(push_slot < stack_slots && push_slot != 0, "push_slot must be another slot of the stack, or negative");
    const int* slots_ptr = (const int*) OPTPTR(slots);
    TORCH_CHECK(slots_ptr ? slots.value().dim() == 1 && slots.value().size(0) == bsz : conv_state.size(0) >= bsz,
                "slots must be (bsz), or conv_state hold the batch");
    const char* x_lo = (const char*) x.data_ptr();
    const char* o_lo = (const char*) stack.data_ptr();
    TORCH_CHECK(x_lo + x.nbytes() <= o_lo || o_lo + stack.nbytes() <= x_lo, "x and stack must not overlap");
    if (bsz == 0 || dim == 0 || seqlen == 0) return;

    dim3 runs(CEIL_DIVIDE(dim, CONV1D_NUM_THREADS), bsz, CEIL_DIVIDE(seqlen, CONV1D_RUN));
    #define LAUNCH_CONV_STACK(TA)                                                         \
        conv1d_settle_runs_kernel<TA, half, float, float, false, true><<<runs, CONV1D_NUM_THREADS, 0, stream>>>     \
        (                                                                                 \
            (const TA*) x.data_ptr(), (half*) conv_state.data_ptr(), slots_ptr,           \
            (const float*) weight.data_ptr(), (float*) stack.data_ptr(),                  \
            dim, seqlen, state_size, K, state_dim, state_offset, nullptr, 1,              \
            stack_slots, push_slot                                                        \
        );
    if (x.scalar_type() == at::kFloat) LAUNCH_CONV_STACK(float)
    else                               LAUNCH_CONV_STACK(half)
    #undef LAUNCH_CONV_STACK
    cuda_check(cudaPeekAtLastError());
}

void cuda_causal_conv1d_update
(
    const at::Tensor& x,
    at::Tensor& conv_state,
    const c10::optional<at::Tensor>& slots,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& out,
    bool activation,
    bool history,
    bool incremental,
    const c10::optional<at::Tensor>& dyn,
    bool token_major,
    int state_offset
)
{
    cuda_causal_conv1d_update_gr(x, conv_state, slots, weight, bias, out, activation, history, nullptr, incremental,
                                 dyn, token_major, state_offset);
}

// Split-projection (Qwen3.5) decode helper. Replaces the qkv transpose/cast done in Torch plus
// gated_delta_net_fused_op_2: mixed_qkv[b,f,s] = bf16(qkv[b,s,f]), and beta/g computed from the
// packed ba projection (b = ba[..,:H], a = ba[..,H:])

template <typename a_log_T>
__global__ void gated_delta_net_fused_op_3_kernel
(
    const float* __restrict__ in_qkv,           // [B,S,F]
    const float* __restrict__ in_ba,            // [B,S,2H]
    const bfloat16* __restrict__ in_dt_bias,    // [H]
    const a_log_T* __restrict__ in_a_log,       // [H]
    bfloat16* __restrict__ out_mixed_qkv,       // [B,F,S]
    bfloat16* __restrict__ out_beta,            // [B,S,H]
    float* __restrict__ out_g,                  // [B,S,H]
    const int BS,                               // B * S
    const int S,
    const int F,
    const int H,
    const float beta_scale
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cast_elems = BS * F;

    if (idx < cast_elems)
    {
        int f = idx % F;
        int row = idx / F;                      // b * S + s
        int b = row / S;
        int s = row % S;
        out_mixed_qkv[((size_t) b * F + f) * S + s] = trunc_bf16(in_qkv[idx]);
    }
    else
    {
        idx -= cast_elems;
        if (idx >= BS * H) return;
        int h = idx % H;
        int row = idx / H;

        float bv = in_ba[(size_t) row * 2 * H + h];
        float av = in_ba[(size_t) row * 2 * H + H + h];
        float beta = _sigmoid_fast_exp(bv) * beta_scale;
        float dt_bias = as_float(in_dt_bias[h]);
        float gv = -softplus(av + dt_bias) * __expf(as_float(in_a_log[h]));

        out_beta[(size_t) row * H + h] = trunc_bf16(beta);
        out_g[(size_t) row * H + h] = gv;
    }
}

void gated_delta_net_fused_op_3_gr
(
    const at::Tensor& qkv,          // [B,S,F] float
    const at::Tensor& ba,           // [B,S,2H] float
    const at::Tensor& dt_bias,      // [H] bfloat16
    const at::Tensor& a_log,        // [H] float or bfloat16
    at::Tensor& mixed_qkv,          // out [B,F,S] bfloat16
    at::Tensor& beta,               // out [B,S,H] bfloat16
    at::Tensor& g,                  // out [B,S,H] float
    const float beta_scale,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(qkv.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(qkv, kFloat);
    TORCH_CHECK_DTYPE(ba, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kBFloat16);
    TORCH_CHECK_DTYPE(mixed_qkv, kBFloat16);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    int B = qkv.size(0);
    int S = qkv.size(1);
    int F = qkv.size(2);
    int H = beta.size(-1);

    TORCH_CHECK(ba.size(-1) == 2 * H, "ba must be [B,S,2H]");
    TORCH_CHECK(ba.numel() == B * S * 2 * H, "ba must be [B,S,2H]");
    TORCH_CHECK(mixed_qkv.numel() == B * S * F, "mixed_qkv must be [B,F,S]");
    TORCH_CHECK(beta.numel() == B * S * H, "beta must be [B,S,H]");
    TORCH_CHECK(g.numel() == B * S * H, "g must be [B,S,H]");

    bool a_log_fp32 = a_log.dtype() == at::kFloat;
    bool a_log_bf16 = a_log.dtype() == at::kBFloat16;

    int BS = B * S;
    int total = BS * (F + H);
    if (total == 0) return;
    int blocks = CEIL_DIVIDE(total, FUSED_OP_3_THREADS);

    #define ARGS(a_log_T)                       \
        (const float*) qkv.data_ptr(),          \
        (const float*) ba.data_ptr(),           \
        (const bfloat16*) dt_bias.data_ptr(),   \
        (const a_log_T*) a_log.data_ptr(),      \
        (bfloat16*) mixed_qkv.data_ptr(),       \
        (bfloat16*) beta.data_ptr(),            \
        (float*) g.data_ptr(),                  \
        BS, S, F, H,                            \
        beta_scale

    if (a_log_fp32)
        gated_delta_net_fused_op_3_kernel<<<blocks, FUSED_OP_3_THREADS, 0, stream>>>(ARGS(float));
    else if (a_log_bf16)
        gated_delta_net_fused_op_3_kernel<<<blocks, FUSED_OP_3_THREADS, 0, stream>>>(ARGS(bfloat16));
    else TORCH_CHECK(false, "gated_delta_net_fused_op_3: unsupported a_log dtype");

    #undef ARGS

    cuda_check(cudaPeekAtLastError());
}

// Small fp16 GEMV with fp32 accumulation/output for the merged b/a projections. One warp per
// output feature; n is tiny (2 * num_v_heads) so this is launch-bound anyway. Kept out of cublas
// so the x pointer is patchable in captured graphs

#define BA_GEMV_WARPS 8

__global__ __launch_bounds__(BA_GEMV_WARPS * 32)
void gdn_ba_gemv_kernel
(
    const half* __restrict__ x,                 // [rows, k]
    const half* __restrict__ w_t,               // [n, k]
    const half* __restrict__ bias,              // [n] or null
    float* __restrict__ y,                      // [rows, n]
    const int k,
    const int n
)
{
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * BA_GEMV_WARPS + warp;
    if (row >= n) return;
    int r = blockIdx.y;

    const half2* x2 = (const half2*) (x + (size_t) r * k);
    const half2* w2 = (const half2*) (w_t + (size_t) row * k);

    float sum = 0.0f;
    for (int j = lane; j < k / 2; j += 32)
    {
        float2 xf = __half22float2(x2[j]);
        float2 wf = __half22float2(w2[j]);
        sum = fmaf(xf.x, wf.x, sum);
        sum = fmaf(xf.y, wf.y, sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    if (lane == 0)
    {
        if (bias) sum += __half2float(bias[row]);
        y[(size_t) r * n + row] = sum;
    }
}

// Up to BA_GEMV_ROWS_MAX token rows (decode and speculative verify) from a single pass over the weights: one
// block of BA_GEMV_WARPS warps per output column, the warps splitting k, 16-byte loads, each weight chunk
// multiplied into every row's accumulator. The kernel above re-reads the whole of w_t once per row, which for
// a 9-token verify step at k = 5120, n = 96 is nine passes over 1 MB. Same arguments as the kernel above, so
// the x pointer stays patchable in captured graphs. Fixed reduction order, bit-reproducible
#define BA_GEMV_ROWS_MAX 16

__device__ __forceinline__ float ba_dot8(uint4 a, uint4 b, float acc)
{
    const half2* a2 = reinterpret_cast<const half2*>(&a);
    const half2* b2 = reinterpret_cast<const half2*>(&b);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
#if defined(USE_ROCM)
        acc = exl3_fdot2(a2[i], b2[i], acc);
#else
        float2 af = __half22float2(a2[i]);
        float2 bf = __half22float2(b2[i]);
        acc = fmaf(af.y, bf.y, fmaf(af.x, bf.x, acc));
#endif
    }
    return acc;
}

template <int rows>
__global__ __launch_bounds__(BA_GEMV_WARPS * 32)
void gdn_ba_gemv_rows_kernel
(
    const half* __restrict__ x,                 // [rows, k]
    const half* __restrict__ w_t,               // [n, k]
    const half* __restrict__ bias,              // [n] or null
    float* __restrict__ y,                      // [rows, n]
    const int k,
    const int n
)
{
    __shared__ float partial[BA_GEMV_WARPS][rows];
    const int col = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int k8 = k / 8;
    const uint4* w8 = (const uint4*) (w_t + (size_t) col * k);
    const uint4* x8 = (const uint4*) x;

    float acc[rows];
    #pragma unroll
    for (int r = 0; r < rows; ++r) acc[r] = 0.0f;

    for (int j = threadIdx.x; j < k8; j += BA_GEMV_WARPS * 32)
    {
        const uint4 w = w8[j];
        #pragma unroll
        for (int r = 0; r < rows; ++r) acc[r] = ba_dot8(x8[(size_t) r * k8 + j], w, acc[r]);
    }

    #pragma unroll
    for (int r = 0; r < rows; ++r)
    {
        float v = acc[r];
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0) partial[warp][r] = v;
    }
    __syncthreads();

    if (threadIdx.x < rows)
    {
        const int r = threadIdx.x;
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < BA_GEMV_WARPS; ++i) v += partial[i][r];
        if (bias) v += __half2float(bias[col]);
        y[(size_t) r * n + col] = v;
    }
}

template <int r>
static bool ba_gemv_rows_try(const half* x, const half* w_t, const half* bias, float* y, int rows, int k, int n,
                             cudaStream_t stream, Graph* graph)
{
    if constexpr (r > BA_GEMV_ROWS_MAX)
        return false;
    else
    {
        if (rows != r) return ba_gemv_rows_try<r + 1>(x, w_t, bias, y, rows, k, n, stream, graph);
        gdn_ba_gemv_rows_kernel<r><<<n, BA_GEMV_WARPS * 32, 0, stream>>>(x, w_t, bias, y, k, n);
        if (graph)
        {
            graph->record_param((void*) &gdn_ba_gemv_rows_kernel<r>, GP_gdn_ba_x, 0);
            graph->record_param((void*) &gdn_ba_gemv_rows_kernel<r>, GP_end, 0);
        }
        return true;
    }
}

void gdn_ba_gemv_gr
(
    const at::Tensor& x,            // [rows, k] half
    const at::Tensor& w_t,          // [n, k] half
    const c10::optional<at::Tensor>& bias,  // [n] half
    at::Tensor& y,                  // [rows, n] float
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(w_t, kHalf);
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_DTYPE(y, kFloat);

    int k = x.size(-1);
    int n = w_t.size(0);
    int rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= (int) x.size(i);
    TORCH_CHECK(w_t.dim() == 2 && w_t.size(1) == k, "w_t must be [n, k]");
    TORCH_CHECK(y.numel() == (int64_t) rows * n, "y must be [rows, n]");
    TORCH_CHECK(k % 2 == 0, "k must be even");
    TORCH_CHECK(x.is_contiguous() && w_t.is_contiguous() && y.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK((((uintptr_t) x.data_ptr() | (uintptr_t) w_t.data_ptr()) & 3) == 0, "gdn_ba_gemv: x and w_t must be 4-byte aligned (half2 loads)");
    TORCH_CHECK(!bias.has_value() || bias.value().numel() == n, "gdn_ba_gemv: bias must be [n]");

    // No rows or outputs: nothing to do. k = 0 runs: the kernel writes the empty sum (bias or 0)
    if (rows == 0 || n == 0) return;

    const half* bias_ptr = (const half*) OPTPTR(bias);

    // Decode-sized row counts with 16-byte aligned rows take the single-pass kernel
    const bool vec16 = k % 8 == 0 && (((uintptr_t) x.data_ptr() | (uintptr_t) w_t.data_ptr()) & 15) == 0;
    if (vec16 && rows <= BA_GEMV_ROWS_MAX &&
        ba_gemv_rows_try<1>((const half*) x.data_ptr(), (const half*) w_t.data_ptr(), bias_ptr, (float*) y.data_ptr(),
                            rows, k, n, stream, graph))
    {
        cuda_check(cudaPeekAtLastError());
        return;
    }

    dim3 blocks(CEIL_DIVIDE(n, BA_GEMV_WARPS), rows);

    gdn_ba_gemv_kernel<<<blocks, BA_GEMV_WARPS * 32, 0, stream>>>
    (
        (const half*) x.data_ptr(),
        (const half*) w_t.data_ptr(),
        bias_ptr,
        (float*) y.data_ptr(),
        k, n
    );

    if (graph)
    {
        graph->record_param((void*) &gdn_ba_gemv_kernel, GP_gdn_ba_x, 0);
        graph->record_param((void*) &gdn_ba_gemv_kernel, GP_end, 0);
    }

    cuda_check(cudaPeekAtLastError());
}

// Fused b/a GEMV + gate op: rows 0..H*P-1 write beta = bf16(sigmoid(b) * beta_scale),
// rows H*P..(P+1)*H-1 write g = -softplus(a + dt_bias) * exp(a_log) (step 0, 0 for steps 1..P-1,
// optionally clamped to lower_bound). Param 0 is x (GP_gdn_ba_x).

template <typename a_log_T>
__global__ __launch_bounds__(BA_GEMV_WARPS * 32)
void gdn_ba_gate_gemv_kernel
(
    const half* __restrict__ x,                 // [rows, k]
    const half* __restrict__ w_t,               // [(P+1)*H, k]
    const half* __restrict__ bias,              // [(P+1)*H] or null
    const bfloat16* __restrict__ dt_bias,       // [H]
    const a_log_T* __restrict__ a_log,          // [H]
    bfloat16* __restrict__ out_beta,            // [rows * P, H]
    float* __restrict__ out_g,                  // [rows * P, H]
    const int k,
    const int H,
    const int P,
    const float beta_scale,
    const bool has_lower_bound,
    const float lower_bound
)
{
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int col = blockIdx.x * BA_GEMV_WARPS + warp;
    if (col >= (P + 1) * H) return;
    int r = blockIdx.y;

    const half2* x2 = (const half2*) (x + (size_t) r * k);
    const half2* w2 = (const half2*) (w_t + (size_t) col * k);

    float sum = 0.0f;
    for (int j = lane; j < k / 2; j += 32)
    {
        float2 xf = __half22float2(x2[j]);
        float2 wf = __half22float2(w2[j]);
        sum = fmaf(xf.x, wf.x, sum);
        sum = fmaf(xf.y, wf.y, sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    if (lane == 0)
    {
        if (bias) sum += __half2float(bias[col]);
        if (col < H * P)
        {
            int h = (P == 1) ? col : (col / P);
            int p = (P == 1) ? 0 : (col % P);
            out_beta[((size_t) r * P + p) * H + h] = trunc_bf16(_sigmoid_fast_exp(sum) * beta_scale);
        }
        else
        {
            int h = col - H * P;
            float dtb = as_float(dt_bias[h]);
            float gv = -softplus(sum + dtb) * __expf(as_float(a_log[h]));
            if (has_lower_bound && gv < lower_bound) gv = lower_bound;
            out_g[((size_t) r * P) * H + h] = gv;
            for (int p = 1; p < P; ++p)
                out_g[((size_t) r * P + p) * H + h] = 0.0f;
        }
    }
}

template <int rows, typename a_log_T>
__global__ __launch_bounds__(BA_GEMV_WARPS * 32)
void gdn_ba_gate_gemv_rows_kernel
(
    const half* __restrict__ x,                 // [rows, k]
    const half* __restrict__ w_t,               // [(P+1)*H, k]
    const half* __restrict__ bias,              // [(P+1)*H] or null
    const bfloat16* __restrict__ dt_bias,       // [H]
    const a_log_T* __restrict__ a_log,          // [H]
    bfloat16* __restrict__ out_beta,            // [rows * P, H]
    float* __restrict__ out_g,                  // [rows * P, H]
    const int k,
    const int H,
    const int P,
    const float beta_scale,
    const bool has_lower_bound,
    const float lower_bound
)
{
    __shared__ float partial[BA_GEMV_WARPS][rows];
    const int col = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int k8 = k / 8;
    const uint4* w8 = (const uint4*) (w_t + (size_t) col * k);
    const uint4* x8 = (const uint4*) x;

    float acc[rows];
    #pragma unroll
    for (int r = 0; r < rows; ++r) acc[r] = 0.0f;

    for (int j = threadIdx.x; j < k8; j += BA_GEMV_WARPS * 32)
    {
        const uint4 w = w8[j];
        #pragma unroll
        for (int r = 0; r < rows; ++r) acc[r] = ba_dot8(x8[(size_t) r * k8 + j], w, acc[r]);
    }

    #pragma unroll
    for (int r = 0; r < rows; ++r)
    {
        float v = acc[r];
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0) partial[warp][r] = v;
    }
    __syncthreads();

    if (threadIdx.x < rows)
    {
        const int r = threadIdx.x;
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < BA_GEMV_WARPS; ++i) v += partial[i][r];
        if (bias) v += __half2float(bias[col]);
        if (col < H * P)
        {
            const int h = (P == 1) ? col : (col / P);
            const int p = (P == 1) ? 0 : (col % P);
            out_beta[((size_t) r * P + p) * H + h] = trunc_bf16(_sigmoid_fast_exp(v) * beta_scale);
        }
        else
        {
            const int h = col - H * P;
            const float dtb = as_float(dt_bias[h]);
            float gv = -softplus(v + dtb) * __expf(as_float(a_log[h]));
            if (has_lower_bound && gv < lower_bound) gv = lower_bound;
            out_g[((size_t) r * P) * H + h] = gv;
            for (int p = 1; p < P; ++p)
                out_g[((size_t) r * P + p) * H + h] = 0.0f;
        }
    }
}

template <int r, typename a_log_T>
static bool ba_gate_gemv_rows_try
(
    const half* x, const half* w_t, const half* bias,
    const bfloat16* dt_bias, const a_log_T* a_log,
    bfloat16* out_beta, float* out_g,
    int rows, int k, int H, int P, float beta_scale,
    bool has_lower_bound, float lower_bound,
    cudaStream_t stream, Graph* graph
)
{
    if constexpr (r > BA_GEMV_ROWS_MAX)
        return false;
    else
    {
        if (rows != r)
            return ba_gate_gemv_rows_try<r + 1, a_log_T>(x, w_t, bias, dt_bias, a_log, out_beta, out_g,
                                                         rows, k, H, P, beta_scale, has_lower_bound, lower_bound,
                                                         stream, graph);
        gdn_ba_gate_gemv_rows_kernel<r, a_log_T><<<(P + 1) * H, BA_GEMV_WARPS * 32, 0, stream>>>
            (x, w_t, bias, dt_bias, a_log, out_beta, out_g, k, H, P, beta_scale, has_lower_bound, lower_bound);
        if (graph)
        {
            graph->record_param((void*) &gdn_ba_gate_gemv_rows_kernel<r, a_log_T>, GP_gdn_ba_x, 0);
            graph->record_param((void*) &gdn_ba_gate_gemv_rows_kernel<r, a_log_T>, GP_end, 0);
        }
        return true;
    }
}

void gdn_ba_gate_gemv_gr
(
    const at::Tensor& x,
    const at::Tensor& w_t,
    const c10::optional<at::Tensor>& bias,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& beta,
    at::Tensor& g,
    const float beta_scale,
    Graph* graph,
    int num_householder,
    bool has_lower_bound,
    float lower_bound
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(w_t, kHalf);
    TORCH_CHECK_DTYPE_OPT(bias, kHalf);
    TORCH_CHECK_DTYPE(dt_bias, kBFloat16);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    int P = num_householder;
    TORCH_CHECK(P >= 1, "gdn_ba_gate_gemv: num_householder must be >= 1");
    int k = (int) x.size(-1);
    int n = (int) w_t.size(0);
    int H = (int) beta.size(-1);
    int rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= (int) x.size(i);
    TORCH_CHECK(w_t.dim() == 2 && w_t.size(1) == k && n == (P + 1) * H,
                "gdn_ba_gate_gemv: w_t must be [(P+1)*H, k]");
    TORCH_CHECK(beta.numel() == (int64_t) rows * P * H && g.numel() == (int64_t) rows * P * H,
                "gdn_ba_gate_gemv: beta/g shape");
    TORCH_CHECK(dt_bias.numel() == H && a_log.numel() == H, "gdn_ba_gate_gemv: dt_bias/a_log must be [H]");
    TORCH_CHECK(k % 2 == 0, "gdn_ba_gate_gemv: k must be even");
    TORCH_CHECK(x.is_contiguous() && w_t.is_contiguous() && dt_bias.is_contiguous() && a_log.is_contiguous() &&
                beta.is_contiguous() && g.is_contiguous(), "gdn_ba_gate_gemv: tensors must be contiguous");
    TORCH_CHECK((((uintptr_t) x.data_ptr() | (uintptr_t) w_t.data_ptr()) & 3) == 0,
                "gdn_ba_gate_gemv: x and w_t must be 4-byte aligned (half2 loads)");
    TORCH_CHECK(!bias.has_value() || bias.value().numel() == n, "gdn_ba_gate_gemv: bias must be [(P+1)*H]");

    if (rows == 0 || H == 0) return;

    const half* x_ptr = (const half*) x.data_ptr();
    const half* w_ptr = (const half*) w_t.data_ptr();
    const half* bias_ptr = (const half*) OPTPTR(bias);
    const bfloat16* dtb_ptr = (const bfloat16*) dt_bias.data_ptr();
    bfloat16* beta_ptr = (bfloat16*) beta.data_ptr();
    float* g_ptr = (float*) g.data_ptr();

    const bool a_log_fp32 = a_log.dtype() == at::kFloat;
    const bool a_log_bf16 = a_log.dtype() == at::kBFloat16;
    TORCH_CHECK(a_log_fp32 || a_log_bf16, "gdn_ba_gate_gemv: unsupported a_log dtype");

    const bool vec16 = k % 8 == 0 && (((uintptr_t) x_ptr | (uintptr_t) w_ptr) & 15) == 0;
    if (vec16 && rows <= BA_GEMV_ROWS_MAX)
    {
        bool ok = a_log_fp32
            ? ba_gate_gemv_rows_try<1, float>(x_ptr, w_ptr, bias_ptr, dtb_ptr, (const float*) a_log.data_ptr(),
                                              beta_ptr, g_ptr, rows, k, H, P, beta_scale, has_lower_bound, lower_bound,
                                              stream, graph)
            : ba_gate_gemv_rows_try<1, bfloat16>(x_ptr, w_ptr, bias_ptr, dtb_ptr, (const bfloat16*) a_log.data_ptr(),
                                                 beta_ptr, g_ptr, rows, k, H, P, beta_scale, has_lower_bound, lower_bound,
                                                 stream, graph);
        if (ok)
        {
            cuda_check(cudaPeekAtLastError());
            return;
        }
    }

    dim3 blocks(CEIL_DIVIDE(n, BA_GEMV_WARPS), rows);
    if (a_log_fp32)
    {
        gdn_ba_gate_gemv_kernel<float><<<blocks, BA_GEMV_WARPS * 32, 0, stream>>>
            (x_ptr, w_ptr, bias_ptr, dtb_ptr, (const float*) a_log.data_ptr(), beta_ptr, g_ptr,
             k, H, P, beta_scale, has_lower_bound, lower_bound);
        if (graph)
        {
            graph->record_param((void*) &gdn_ba_gate_gemv_kernel<float>, GP_gdn_ba_x, 0);
            graph->record_param((void*) &gdn_ba_gate_gemv_kernel<float>, GP_end, 0);
        }
    }
    else
    {
        gdn_ba_gate_gemv_kernel<bfloat16><<<blocks, BA_GEMV_WARPS * 32, 0, stream>>>
            (x_ptr, w_ptr, bias_ptr, dtb_ptr, (const bfloat16*) a_log.data_ptr(), beta_ptr, g_ptr,
             k, H, P, beta_scale, has_lower_bound, lower_bound);
        if (graph)
        {
            graph->record_param((void*) &gdn_ba_gate_gemv_kernel<bfloat16>, GP_gdn_ba_x, 0);
            graph->record_param((void*) &gdn_ba_gate_gemv_kernel<bfloat16>, GP_end, 0);
        }
    }
    cuda_check(cudaPeekAtLastError());
}

#define LR_GEMV_WARPS 8

// Float-input fp16-weight GEMV for the KDA low-rank second stages (f_b/g_b): x is a graph
// static (a first-stage output), so no parameter recording is needed
__global__ __launch_bounds__(LR_GEMV_WARPS * 32)
void gdn_lowrank_gemv_f_kernel
(
    const float* __restrict__ x,                // [rows, k]
    const half* __restrict__ w_t,               // [n, k]
    float* __restrict__ y,                      // [rows, n]
    const int k,
    const int n
)
{
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row = blockIdx.x * LR_GEMV_WARPS + warp;
    if (row >= n) return;
    int r = blockIdx.y;

    const float* xr = x + (size_t) r * k;
    const half* wr = w_t + (size_t) row * k;

    float sum = 0.0f;
    for (int j = lane; j < k; j += 32)
        sum = fmaf(xr[j], __half2float(wr[j]), sum);

    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    if (lane == 0)
        y[(size_t) r * n + row] = sum;
}

void gdn_lowrank_gemv_f_gr
(
    const at::Tensor& x,            // [.., k] float
    const at::Tensor& w_t,          // [n, k] half
    at::Tensor& y,                  // [.., n] float
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kFloat);
    TORCH_CHECK_DTYPE(w_t, kHalf);
    TORCH_CHECK_DTYPE(y, kFloat);
    int k = x.size(-1);
    int n = w_t.size(0);
    int rows = 1;
    for (int i = 0; i < x.dim() - 1; ++i) rows *= (int) x.size(i);
    TORCH_CHECK(w_t.dim() == 2 && w_t.size(1) == k, "w_t must be [n, k]");
    TORCH_CHECK(y.numel() == (int64_t) rows * n, "y must be [rows, n]");
    TORCH_CHECK(x.is_contiguous() && w_t.is_contiguous() && y.is_contiguous(), "tensors must be contiguous");

    // No rows or outputs: nothing to do. k = 0 runs: the kernel writes the empty sum (0)
    if (rows == 0 || n == 0) return;

    dim3 blocks(CEIL_DIVIDE(n, LR_GEMV_WARPS), rows);
    gdn_lowrank_gemv_f_kernel<<<blocks, LR_GEMV_WARPS * 32, 0, stream>>>
    (
        (const float*) x.data_ptr(),
        (const half*) w_t.data_ptr(),
        (float*) y.data_ptr(),
        k, n
    );
    cuda_check(cudaPeekAtLastError());
}


// KDA gate op: transpose/cast qkv to the conv layout, beta = sigmoid(b), per-channel log
// decay from the low-rank forget path. All inputs/outputs are graph statics
template <typename a_log_T>
__global__ void kda_gate_op_kernel
(
    const float* __restrict__ in_qkv,           // [B,S,F]
    const float* __restrict__ in_b,             // [B,S,H]
    const float* __restrict__ in_f,             // [B,S,H*Dk]
    const bfloat16* __restrict__ in_dt_bias,    // [H*Dk]
    const a_log_T* __restrict__ in_a_log,       // [H]
    bfloat16* __restrict__ out_mixed_qkv,       // [B,F,S]
    bfloat16* __restrict__ out_beta,            // [B,S,H]
    float* __restrict__ out_g,                  // [B,S,H,Dk]
    const int BS,
    const int S,
    const int F,
    const int H,
    const int Dk,
    const float lower_bound,                    // "safe gate" bound; softplus form if 0
    const float beta_scale
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int cast_elems = BS * F;

    if (idx < cast_elems)
    {
        int f = idx % F;
        int row = idx / F;
        int b = row / S;
        int s = row % S;
        out_mixed_qkv[((size_t) b * F + f) * S + s] = trunc_bf16(in_qkv[idx]);
        return;
    }
    idx -= cast_elems;

    if (idx < BS * H)
    {
        out_beta[idx] = trunc_bf16(_sigmoid_fast_exp(in_b[idx]) * beta_scale);
        return;
    }
    idx -= BS * H;

    if (idx >= BS * H * Dk) return;
    int c = idx % (H * Dk);
    int h = c / Dk;
    float fv = in_f[idx] + as_float(in_dt_bias[c]);
    float decay = __expf(as_float(in_a_log[h]));
    float gv;
    if (lower_bound != 0.0f)
        gv = lower_bound * _sigmoid_fast_exp(decay * fv);
    else
        gv = -decay * softplus(fv);
    out_g[idx] = gv;
}

void kda_gate_op_gr
(
    const at::Tensor& qkv,          // [B,S,F] float
    const at::Tensor& b,            // [B,S,H] float
    const at::Tensor& f,            // [B,S,H*Dk] float
    const at::Tensor& dt_bias,      // [H*Dk] bfloat16
    const at::Tensor& a_log,        // [H] float or bfloat16
    at::Tensor& mixed_qkv,          // out [B,F,S] bfloat16
    at::Tensor& beta,               // out [B,S,H] bfloat16
    at::Tensor& g,                  // out [B,S,H,Dk] float
    const float lower_bound,
    const float beta_scale,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(qkv.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(qkv, kFloat);
    TORCH_CHECK_DTYPE(b, kFloat);
    TORCH_CHECK_DTYPE(f, kFloat);
    TORCH_CHECK_DTYPE(dt_bias, kBFloat16);
    TORCH_CHECK_DTYPE(mixed_qkv, kBFloat16);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);
    TORCH_CHECK(a_log.dtype() == at::kFloat || a_log.dtype() == at::kBFloat16, "kda_gate_op: unsupported a_log dtype");
    TORCH_CHECK_DIM(qkv, 3);

    int B = qkv.size(0);
    int S = qkv.size(1);
    int F = qkv.size(2);
    int H = b.size(-1);
    int Dk = H ? (int) (f.size(-1) / H) : 0;
    int BS = B * S;
    TORCH_CHECK(f.size(-1) == (int64_t) H * Dk && f.numel() == (int64_t) BS * H * Dk, "f must be [B,S,H*Dk]");
    TORCH_CHECK(g.numel() == (int64_t) BS * H * Dk, "g must be [B,S,H,Dk]");
    TORCH_CHECK(b.numel() == (int64_t) BS * H, "kda_gate_op: b must be [B,S,H]");
    TORCH_CHECK(beta.numel() == (int64_t) BS * H, "kda_gate_op: beta must be [B,S,H]");
    TORCH_CHECK(mixed_qkv.numel() == (int64_t) BS * F, "kda_gate_op: mixed_qkv must be [B,F,S]");
    TORCH_CHECK(dt_bias.numel() == (int64_t) H * Dk && a_log.numel() == H, "kda_gate_op: dt_bias must be [H*Dk] and a_log [H]");
    TORCH_CHECK(qkv.is_contiguous() && b.is_contiguous() && f.is_contiguous() && dt_bias.is_contiguous() && a_log.is_contiguous() &&
                mixed_qkv.is_contiguous() && beta.is_contiguous() && g.is_contiguous(),
                "kda_gate_op: tensors must be contiguous");

    int total = BS * F + BS * H + BS * H * Dk;
    if (total == 0) return;     // elementwise no-op
    int threads = 256;
    int blocks = CEIL_DIVIDE(total, threads);

    #define LAUNCH_KGO(T)                                                       \
        kda_gate_op_kernel<T><<<blocks, threads, 0, stream>>>                   \
        (                                                                       \
            (const float*) qkv.data_ptr(),                                      \
            (const float*) b.data_ptr(),                                        \
            (const float*) f.data_ptr(),                                        \
            (const bfloat16*) dt_bias.data_ptr(),                               \
            (const T*) a_log.data_ptr(),                                        \
            (bfloat16*) mixed_qkv.data_ptr(),                                   \
            (bfloat16*) beta.data_ptr(),                                        \
            (float*) g.data_ptr(),                                              \
            BS, S, F, H, Dk, lower_bound, beta_scale                            \
        );
    if (a_log.dtype() == at::kFloat) { LAUNCH_KGO(float) }
    else                             { LAUNCH_KGO(bfloat16) }
    #undef LAUNCH_KGO
    cuda_check(cudaPeekAtLastError());
}


void gdn_ba_gemv
(
    const at::Tensor& x,
    const at::Tensor& w_t,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y
)
{
    gdn_ba_gemv_gr(x, w_t, bias, y, nullptr);
}

// Batched rewind kernels: collapse the per-recurrent-layer rewind loop (speculative decoding
// draft rejection/commit) into a couple of launches instead of one launch per layer. The conv
// ring is copied back; the recurrent state is replayed (batched_scan_replay)

#define REWIND_MAX_JOBS 64
#define REWIND_CONV_THREADS 256

struct ConvRewindJobBatch { ConvRewindJob jobs[REWIND_MAX_JOBS]; int num_jobs; };

// conv_state[slot, :, :cdim] <- conv_state[slot, :, p-cdim:p], one thread per channel. Reads its
// (up to CONV1D_MAX_K) elements into registers before writing any of them back, so the copy is
// safe even when src/dst windows overlap (num_tokens < conv_kernel_size) -- no synchronization
// needed since channels are independent and a single thread's read-then-write is self-ordered.
__global__ __launch_bounds__(REWIND_CONV_THREADS)
void batched_conv_rewind_kernel(ConvRewindJobBatch batch)
{
    int job_idx = blockIdx.y;
    if (job_idx >= batch.num_jobs) return;
    ConvRewindJob j = batch.jobs[job_idx];

    int d = blockIdx.x * REWIND_CONV_THREADS + threadIdx.x;
    if (d >= j.dim) return;

    const bfloat16* s = (const bfloat16*) j.src + (size_t) d * j.stride;
    bfloat16* t = (bfloat16*) j.dst + (size_t) d * j.stride;

    bfloat16 reg[CONV1D_MAX_K];
    #pragma unroll
    for (int k = 0; k < CONV1D_MAX_K; ++k)
        if (k < j.cdim) reg[k] = s[k];
    #pragma unroll
    for (int k = 0; k < CONV1D_MAX_K; ++k)
        if (k < j.cdim) t[k] = reg[k];
}

void batched_conv_rewind(std::vector<ConvRewindJob> const& jobs, int device_index)
{
    if (jobs.empty()) return;
    c10::cuda::CUDAGuard device_guard((c10::DeviceIndex) device_index);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    for (size_t base = 0; base < jobs.size(); base += REWIND_MAX_JOBS)
    {
        int n = (int) MIN(jobs.size() - base, (size_t) REWIND_MAX_JOBS);
        ConvRewindJobBatch batch;
        batch.num_jobs = n;
        int max_dim = 0;
        for (int i = 0; i < n; ++i)
        {
            batch.jobs[i] = jobs[base + i];
            TORCH_CHECK(batch.jobs[i].cdim <= CONV1D_MAX_K, "batched_conv_rewind: cdim exceeds CONV1D_MAX_K");
            max_dim = MAX(max_dim, batch.jobs[i].dim);
        }

        dim3 blocks(CEIL_DIVIDE(max_dim, REWIND_CONV_THREADS), n);
        batched_conv_rewind_kernel<<<blocks, REWIND_CONV_THREADS, 0, stream>>>(batch);
        cuda_check(cudaPeekAtLastError());
    }
}

void batched_scan_replay
(
    std::vector<ScanReplayJob> const& jobs,
    int device_index,
    int kind,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    bool state_half
)
{
    if (jobs.empty()) return;
    c10::cuda::CUDAGuard device_guard((c10::DeviceIndex) device_index);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(num_k_heads > 0 && num_v_heads % num_k_heads == 0, "batched_scan_replay: bad head counts");
    TORCH_CHECK(k_head_dim >= 32 && k_head_dim % (8 * SUBK) == 0 && MAX(k_head_dim, v_head_dim) <= 256,
                "batched_scan_replay: bad head dims");
    TORCH_CHECK(kind != 2 || (k_head_dim == 128 && v_head_dim == 128),
                "batched_scan_replay: channelwise decay (KDA) requires 128x128 head dims");
    bool mamba2 = kind == 1;
    bool channelwise = kind == 2;
    float scale = 1.0f / sqrtf(k_head_dim);
    bool can_v_split = !mamba2 && k_head_dim <= 128 && v_head_dim == 128;

    for (size_t base = 0; base < jobs.size(); base += REPLAY_MAX_JOBS)
    {
        int n = (int) MIN(jobs.size() - base, (size_t) REPLAY_MAX_JOBS);
        // One job per block.x. V-split only when this launch would otherwise have <= 64 blocks
        // (matching the forward bsz == 1 threshold); saturated multi-layer launches run unsplit
        // at a quarter of the blocks and Q/K traffic
        int v_split = (can_v_split && (int64_t) n * num_v_heads <= 64) ? 4 : 1;
        dim3 threads(MAX(k_head_dim, v_head_dim / v_split), SUBK);
        dim3 threads_128(128 / v_split, SUBK);

        ScanReplayJobBatch batch;
        batch.num_jobs = n;
        for (int i = 0; i < n; ++i)
        {
            batch.jobs[i] = jobs[base + i];
            TORCH_CHECK(batch.jobs[i].prefix >= 1, "batched_scan_replay: prefix must be at least 1");
            TORCH_CHECK(batch.jobs[i].tstride >= 1, "batched_scan_replay: tstride must be at least 1");
            TORCH_CHECK(batch.jobs[i].base != batch.jobs[i].scratch, "batched_scan_replay: base and scratch rows must differ");
            TORCH_CHECK(!mamba2 || batch.jobs[i].D, "batched_scan_replay: Mamba2 jobs need D");
        }
        dim3 blocks(n, num_v_heads, v_split);

        #define LAUNCH_REPLAY(...)                                                                                          \
        {                                                                                                                   \
            if (state_half) scan_replay_kernel<__VA_ARGS__, __half><<<blocks, threads, 0, stream>>>(batch, num_k_heads, num_v_heads, k_head_dim, v_head_dim, scale); \
            else            scan_replay_kernel<__VA_ARGS__, float><<<blocks, threads, 0, stream>>>(batch, num_k_heads, num_v_heads, k_head_dim, v_head_dim, scale);  \
        }
        #define LAUNCH_REPLAY_128(...)                                                                                      \
        {                                                                                                                   \
            if (state_half) scan_replay_kernel_128<__VA_ARGS__, __half><<<blocks, threads_128, 0, stream>>>(batch, num_k_heads, num_v_heads, scale); \
            else            scan_replay_kernel_128<__VA_ARGS__, float><<<blocks, threads_128, 0, stream>>>(batch, num_k_heads, num_v_heads, scale);  \
        }
        if (channelwise)
        {
            if (v_split == 4) LAUNCH_REPLAY_128(4, true)
            else              LAUNCH_REPLAY_128(1, true)
        }
        else if (mamba2)
        {
            if (threads.x <= 128)      LAUNCH_REPLAY(128, 1, true)
            else if (threads.x <= 256) LAUNCH_REPLAY(256, 1, true)
            else TORCH_CHECK(false, "Max head dim exceeded");
        }
        else if (k_head_dim == 128 && v_head_dim == 128)
        {
            if (v_split == 4) LAUNCH_REPLAY_128(4, false)
            else              LAUNCH_REPLAY_128(1, false)
        }
        else if (threads.x <= 128)
        {
            if (v_split == 4) LAUNCH_REPLAY(128, 4, false)
            else              LAUNCH_REPLAY(128, 1, false)
        }
        else if (threads.x <= 256)     LAUNCH_REPLAY(256, 1, false)
        else TORCH_CHECK(false, "Max head dim exceeded");
        #undef LAUNCH_REPLAY
        #undef LAUNCH_REPLAY_128
        cuda_check(cudaPeekAtLastError());
    }
}

void rewind_recurrent_layers
(
    std::vector<RewindLayer> const& layers,
    int slot,
    int last_history,
    int num_tokens,
    int spec_row,
    int bsz,
    int seqlen,
    int tstride,
    int base_row,
    int scratch_row
)
{
    TORCH_CHECK(0 <= num_tokens && num_tokens <= last_history + 1,
                "rewind_recurrent_layers: ", num_tokens, " tokens outside the recorded history of ", last_history);
    int prefix = last_history + 1 - num_tokens;
    TORCH_CHECK(num_tokens == 0 || prefix == 0 || (prefix <= seqlen && 0 <= spec_row && spec_row < bsz),
                "rewind_recurrent_layers: prefix or batch row outside the staged pass");
    // Row-major pass: row b's tokens start at b * seqlen, one row apart; token-major: at b, bsz apart
    size_t row0 = tstride == 1 ? (size_t) spec_row * seqlen : spec_row;

    std::map<int, std::vector<ConvRewindJob>> conv;
    std::map<std::array<int, 7>, std::vector<ScanReplayJob>> replay;
    for (const RewindLayer& l : layers)
    {
        TORCH_CHECK(num_tokens <= l.conv_cols - l.conv_k,
                    "rewind_recurrent_layers: ", num_tokens, " tokens exceeds conv ring history of ", l.conv_cols - l.conv_k);
        uintptr_t ring = l.conv + (size_t) slot * l.qkv_dim * l.conv_cols * sizeof(bfloat16);
        size_t window = (size_t) (l.conv_cols - num_tokens - l.conv_k) * sizeof(bfloat16);
        conv[l.device_index].emplace_back(ring + window, ring, l.qkv_dim, l.conv_k, l.conv_cols);
        if (num_tokens == 0 || prefix == 0) continue;

        size_t state_row = (size_t) l.num_v_heads * l.k_head_dim * l.v_head_dim * (l.state_half ? sizeof(__half) : sizeof(float));
        int P = l.steps_per_token > 0 ? l.steps_per_token : 1;
        int sq_dim = l.step_qkv_dim > 0 ? l.step_qkv_dim : l.qkv_dim;
        size_t r0 = row0 * P;
        replay[{l.device_index, l.kind, l.num_k_heads, l.num_v_heads, l.k_head_dim, l.v_head_dim, l.state_half}].emplace_back(
            l.qkv + r0 * sq_dim * sizeof(bfloat16),
            l.g + r0 * l.g_dim * sizeof(float),
            l.beta + r0 * l.num_v_heads * sizeof(bfloat16),
            l.state + base_row * state_row,
            l.state + scratch_row * state_row,
            l.D, prefix * P, tstride);
    }
    for (auto const& [device_index, jobs] : conv)
        batched_conv_rewind(jobs, device_index);
    for (auto const& [key, jobs] : replay)
        batched_scan_replay(jobs, key[0], key[1], key[2], key[3], key[4], key[5], key[6] != 0);
}

// ---- Gated DeltaProduct (P >= 1 Householder steps per token) helpers ----------------------------

template <typename dt_T, typename a_log_T>
__global__ __launch_bounds__(256)
void gdp_ba_gate_op_kernel
(
    const float* __restrict__ in_b,         // [rows, H*P] with row stride b_stride
    const float* __restrict__ in_a,         // [rows, H] with row stride a_stride
    const dt_T* __restrict__ dt_bias,       // [H]
    const a_log_T* __restrict__ a_log,      // [H]
    bfloat16* __restrict__ out_beta,        // [rows * P, H]
    float* __restrict__ out_g,              // [rows * P, H]
    const int rows,
    const int H,
    const int P,
    const int b_stride,
    const int a_stride,
    const float beta_scale,
    const bool has_lower_bound,
    const float lower_bound
)
{
    const int total = rows * P * H;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int h = idx % H;
    const int rp = idx / H;
    const int p = rp % P;
    const int r = rp / P;

    const float bv = in_b[(size_t) r * b_stride + h * P + p];
    out_beta[idx] = trunc_bf16(_sigmoid_fast_exp(bv) * beta_scale);

    if (p == 0)
    {
        const float av = in_a[(size_t) r * a_stride + h];
        float gv = -softplus(av + as_float(dt_bias[h])) * __expf(as_float(a_log[h]));
        if (has_lower_bound && gv < lower_bound) gv = lower_bound;
        out_g[idx] = gv;
    }
    else
    {
        out_g[idx] = 0.0f;
    }
}

void gdp_ba_gate_op_gr
(
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& beta,
    at::Tensor& g,
    int num_householder,
    float beta_scale,
    bool has_lower_bound,
    float lower_bound,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(b.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(b, kFloat);
    TORCH_CHECK_DTYPE(a, kFloat);
    TORCH_CHECK_DTYPE(beta, kBFloat16);
    TORCH_CHECK_DTYPE(g, kFloat);

    const int P = num_householder;
    TORCH_CHECK(P >= 1, "gdp_ba_gate_op: num_householder must be >= 1");
    TORCH_CHECK(b.dim() == 3 && a.dim() == 3, "gdp_ba_gate_op: b and a must be 3D [B, S, C]");
    const int B = (int) b.size(0);
    const int S = (int) b.size(1);
    const int H = (int) a.size(2);
    const int rows = B * S;
    TORCH_CHECK(a.size(0) == B && a.size(1) == S && b.size(2) == H * P,
                "gdp_ba_gate_op: shape mismatch between b and a");
    TORCH_CHECK(b.stride(2) == 1 && a.stride(2) == 1 &&
                (B <= 1 || b.stride(0) == S * b.stride(1)) &&
                (B <= 1 || a.stride(0) == S * a.stride(1)),
                "gdp_ba_gate_op: b and a must have uniform row stride");
    TORCH_CHECK(beta.is_contiguous() && g.is_contiguous() && dt_bias.is_contiguous() && a_log.is_contiguous(),
                "gdp_ba_gate_op: outputs and parameters must be contiguous");
    TORCH_CHECK(beta.numel() == (int64_t) rows * P * H && g.numel() == (int64_t) rows * P * H,
                "gdp_ba_gate_op: beta/g numel mismatch");
    TORCH_CHECK(dt_bias.numel() == H && a_log.numel() == H, "gdp_ba_gate_op: dt_bias/a_log must be [H]");

    if (rows == 0 || H == 0) return;

    const int b_stride = (int) b.stride(1);
    const int a_stride = (int) a.stride(1);
    const int total = rows * P * H;
    const int threads = 256;
    const int blocks = CEIL_DIVIDE(total, threads);

    const bool dt_f32 = dt_bias.dtype() == at::kFloat;
    const bool dt_bf16 = dt_bias.dtype() == at::kBFloat16;
    const bool al_f32 = a_log.dtype() == at::kFloat;
    const bool al_bf16 = a_log.dtype() == at::kBFloat16;
    TORCH_CHECK((dt_f32 || dt_bf16) && (al_f32 || al_bf16),
                "gdp_ba_gate_op: dt_bias and a_log must be float32 or bfloat16");

    #define LAUNCH_GDP_BA(DT_T, AL_T) \
        gdp_ba_gate_op_kernel<DT_T, AL_T><<<blocks, threads, 0, stream>>> \
            ((const float*) b.data_ptr(), (const float*) a.data_ptr(), \
             (const DT_T*) dt_bias.data_ptr(), (const AL_T*) a_log.data_ptr(), \
             (bfloat16*) beta.data_ptr(), (float*) g.data_ptr(), \
             rows, H, P, b_stride, a_stride, beta_scale, has_lower_bound, lower_bound)

    if (dt_f32 && al_f32)       LAUNCH_GDP_BA(float, float);
    else if (dt_f32 && al_bf16) LAUNCH_GDP_BA(float, bfloat16);
    else if (dt_bf16 && al_f32) LAUNCH_GDP_BA(bfloat16, float);
    else                        LAUNCH_GDP_BA(bfloat16, bfloat16);

    #undef LAUNCH_GDP_BA
    cuda_check(cudaPeekAtLastError());
}

void gdp_ba_gate_op
(
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& beta,
    at::Tensor& g,
    int num_householder,
    float beta_scale,
    bool has_lower_bound,
    float lower_bound
)
{
    gdp_ba_gate_op_gr(b, a, dt_bias, a_log, beta, g, num_householder, beta_scale, has_lower_bound, lower_bound, nullptr);
}

__global__ __launch_bounds__(256)
void gdp_pack_qkv_kernel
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
    const int r = blockIdx.x;
    const int total = dq + dk + dv;
    float* dst = qkv + (size_t) r * total;
    const float* sq = q + (size_t) r * dq;
    const float* sk = k + (size_t) r * dk;
    const float* sv = v + (size_t) r * dv;

    if (((dq | dk | dv) & 3) == 0)
    {
        const int dq4 = dq >> 2, dk4 = dk >> 2, total4 = total >> 2;
        float4* dst4 = (float4*) dst;
        const float4* sq4 = (const float4*) sq;
        const float4* sk4 = (const float4*) sk;
        const float4* sv4 = (const float4*) sv;
        for (int j = threadIdx.x; j < total4; j += blockDim.x)
        {
            if (j < dq4)           dst4[j] = sq4[j];
            else if (j < dq4 + dk4) dst4[j] = sk4[j - dq4];
            else                   dst4[j] = sv4[j - dq4 - dk4];
        }
    }
    else
    {
        for (int j = threadIdx.x; j < total; j += blockDim.x)
        {
            if (j < dq)           dst[j] = sq[j];
            else if (j < dq + dk) dst[j] = sk[j - dq];
            else                  dst[j] = sv[j - dq - dk];
        }
    }
}

void gdp_pack_qkv_gr
(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& qkv,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(q, kFloat);
    TORCH_CHECK_DTYPE(k, kFloat);
    TORCH_CHECK_DTYPE(v, kFloat);
    TORCH_CHECK_DTYPE(qkv, kFloat);
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() && qkv.is_contiguous(),
                "gdp_pack_qkv: tensors must be contiguous");

    const int dq = (int) q.size(-1);
    const int dk = (int) k.size(-1);
    const int dv = (int) v.size(-1);
    const int rows = (int) (q.numel() / dq);
    TORCH_CHECK(k.numel() == (int64_t) rows * dk && v.numel() == (int64_t) rows * dv &&
                qkv.numel() == (int64_t) rows * (dq + dk + dv),
                "gdp_pack_qkv: shape mismatch");
    if (rows == 0) return;

    gdp_pack_qkv_kernel<<<rows, 256, 0, stream>>>
        ((const float*) q.data_ptr(), (const float*) k.data_ptr(), (const float*) v.data_ptr(),
         (float*) qkv.data_ptr(), dq, dk, dv);
    cuda_check(cudaPeekAtLastError());
}

// Vectorized (uint4 = 8 bf16) or scalar expansion of post-conv GDP tensor [rows, fdim_qkv]
// into packed scan input [rows * P, 2*k_dim + v_dim].
template <bool VEC8>
__global__ __launch_bounds__(256)
void gdp_expand_conv_kernel
(
    const bfloat16* __restrict__ conv_raw,  // [rows, k_dim*(1+P) + v_dim*P]
    bfloat16* __restrict__ conv_out,        // [rows * P, 2*k_dim + v_dim]
    const int Nk,
    const int Nv,
    const int Hk,
    const int Hv,
    const int P
)
{
    const int row_p = blockIdx.x;
    const int r = row_p / P;
    const int p = row_p % P;

    const int k_dim = Nk * Hk;
    const int v_dim = Nv * Hv;
    const int fdim_qkv = k_dim * (1 + P) + v_dim * P;
    const int step_dim = 2 * k_dim + v_dim;

    const bfloat16* src = conv_raw + (size_t) r * fdim_qkv;
    bfloat16* dst = conv_out + (size_t) row_p * step_dim;

    if constexpr (VEC8)
    {
        const uint4* src8 = (const uint4*) src;
        uint4* dst8 = (uint4*) dst;
        const int Hk8 = Hk >> 3;
        const int Hv8 = Hv >> 3;
        const int k8 = k_dim >> 3;
        const int v8 = v_dim >> 3;
        const int step8 = 2 * k8 + v8;
        const uint4 zero8 = make_uint4(0, 0, 0, 0);

        for (int j = threadIdx.x; j < step8; j += blockDim.x)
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
        const bfloat16 zero = __float2bfloat16_rn(0.0f);
        for (int j = threadIdx.x; j < step_dim; j += blockDim.x)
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

void gdp_expand_conv_gr
(
    const at::Tensor& conv_raw,
    at::Tensor& conv_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    int num_householder,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(conv_raw.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(conv_raw, kBFloat16);
    TORCH_CHECK_DTYPE(conv_out, kBFloat16);
    TORCH_CHECK(conv_raw.is_contiguous() && conv_out.is_contiguous(),
                "gdp_expand_conv: tensors must be contiguous");

    const int P = num_householder;
    const int k_dim = num_k_heads * k_head_dim;
    const int v_dim = num_v_heads * v_head_dim;
    const int fdim_qkv = k_dim * (1 + P) + v_dim * P;
    const int step_dim = 2 * k_dim + v_dim;
    TORCH_CHECK(conv_raw.dim() == 3 && conv_raw.size(2) == fdim_qkv,
                "gdp_expand_conv: conv_raw must be [B, S, fdim_qkv]");
    const int rows = (int) (conv_raw.size(0) * conv_raw.size(1));
    TORCH_CHECK(conv_out.numel() == (int64_t) rows * P * step_dim,
                "gdp_expand_conv: conv_out numel mismatch");
    if (rows == 0) return;

    const bool vec8 = ((k_head_dim | v_head_dim) & 7) == 0 &&
                      (((uintptr_t) conv_raw.data_ptr() | (uintptr_t) conv_out.data_ptr()) & 15) == 0;
    if (vec8)
        gdp_expand_conv_kernel<true><<<rows * P, 256, 0, stream>>>
            ((const bfloat16*) conv_raw.data_ptr(), (bfloat16*) conv_out.data_ptr(),
             num_k_heads, num_v_heads, k_head_dim, v_head_dim, P);
    else
        gdp_expand_conv_kernel<false><<<rows * P, 256, 0, stream>>>
            ((const bfloat16*) conv_raw.data_ptr(), (bfloat16*) conv_out.data_ptr(),
             num_k_heads, num_v_heads, k_head_dim, v_head_dim, P);
    cuda_check(cudaPeekAtLastError());
}

void gdp_expand_conv
(
    const at::Tensor& conv_raw,
    at::Tensor& conv_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    int num_householder
)
{
    gdp_expand_conv_gr(conv_raw, conv_out, num_k_heads, num_v_heads, k_head_dim, v_head_dim, num_householder, nullptr);
}

// Separate-output expansion for FLA chunked prefill: reads conv_raw once and writes contiguous
// q_exp [B, S*P, Nk, Hk], k_exp [B, S*P, Nk, Hk], v_exp [B, S*P, Nv, Hv] directly.
template <bool VEC8>
__global__ __launch_bounds__(256)
void gdp_expand_qkv_kernel
(
    const bfloat16* __restrict__ conv_raw,
    bfloat16* __restrict__ q_exp,
    bfloat16* __restrict__ k_exp,
    bfloat16* __restrict__ v_exp,
    const int Nk,
    const int Nv,
    const int Hk,
    const int Hv,
    const int P
)
{
    const int row_p = blockIdx.x;
    const int r = row_p / P;
    const int p = row_p % P;

    const int k_dim = Nk * Hk;
    const int v_dim = Nv * Hv;
    const int fdim_qkv = k_dim * (1 + P) + v_dim * P;

    const bfloat16* src = conv_raw + (size_t) r * fdim_qkv;
    bfloat16* dq = q_exp + (size_t) row_p * k_dim;
    bfloat16* dk = k_exp + (size_t) row_p * k_dim;
    bfloat16* dv = v_exp + (size_t) row_p * v_dim;

    if constexpr (VEC8)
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

        for (int j = threadIdx.x; j < k8; j += blockDim.x)
        {
            dq8[j] = (p == P - 1) ? src8[j] : zero8;
            const int kh = j / Hk8;
            const int d = j - kh * Hk8;
            dk8[j] = src8[k8 + (kh * P + p) * Hk8 + d];
        }
        for (int j = threadIdx.x; j < v8; j += blockDim.x)
        {
            const int vh = j / Hv8;
            const int d = j - vh * Hv8;
            dv8[j] = src8[k8 * (1 + P) + (vh * P + p) * Hv8 + d];
        }
    }
    else
    {
        const bfloat16 zero = __float2bfloat16_rn(0.0f);
        for (int j = threadIdx.x; j < k_dim; j += blockDim.x)
        {
            dq[j] = (p == P - 1) ? src[j] : zero;
            const int kh = j / Hk;
            const int d = j - kh * Hk;
            dk[j] = src[k_dim + (kh * P + p) * Hk + d];
        }
        for (int j = threadIdx.x; j < v_dim; j += blockDim.x)
        {
            const int vh = j / Hv;
            const int d = j - vh * Hv;
            dv[j] = src[k_dim * (1 + P) + (vh * P + p) * Hv + d];
        }
    }
}

void gdp_expand_qkv
(
    const at::Tensor& conv_raw,
    at::Tensor& q_exp,
    at::Tensor& k_exp,
    at::Tensor& v_exp,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    int num_householder
)
{
    const at::cuda::OptionalCUDAGuard device_guard(conv_raw.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(conv_raw, kBFloat16);
    TORCH_CHECK_DTYPE(q_exp, kBFloat16);
    TORCH_CHECK_DTYPE(k_exp, kBFloat16);
    TORCH_CHECK_DTYPE(v_exp, kBFloat16);
    TORCH_CHECK(conv_raw.is_contiguous() && q_exp.is_contiguous() && k_exp.is_contiguous() && v_exp.is_contiguous(),
                "gdp_expand_qkv: tensors must be contiguous");

    const int P = num_householder;
    const int k_dim = num_k_heads * k_head_dim;
    const int v_dim = num_v_heads * v_head_dim;
    const int fdim_qkv = k_dim * (1 + P) + v_dim * P;
    TORCH_CHECK(conv_raw.dim() == 3 && conv_raw.size(2) == fdim_qkv,
                "gdp_expand_qkv: conv_raw must be [B, S, fdim_qkv]");
    const int rows = (int) (conv_raw.size(0) * conv_raw.size(1));
    TORCH_CHECK(q_exp.numel() == (int64_t) rows * P * k_dim &&
                k_exp.numel() == (int64_t) rows * P * k_dim &&
                v_exp.numel() == (int64_t) rows * P * v_dim,
                "gdp_expand_qkv: output numel mismatch");
    if (rows == 0) return;

    const bool vec8 = ((k_head_dim | v_head_dim) & 7) == 0 &&
                      (((uintptr_t) conv_raw.data_ptr() | (uintptr_t) q_exp.data_ptr() |
                        (uintptr_t) k_exp.data_ptr() | (uintptr_t) v_exp.data_ptr()) & 15) == 0;
    if (vec8)
        gdp_expand_qkv_kernel<true><<<rows * P, 256, 0, stream>>>
            ((const bfloat16*) conv_raw.data_ptr(), (bfloat16*) q_exp.data_ptr(),
             (bfloat16*) k_exp.data_ptr(), (bfloat16*) v_exp.data_ptr(),
             num_k_heads, num_v_heads, k_head_dim, v_head_dim, P);
    else
        gdp_expand_qkv_kernel<false><<<rows * P, 256, 0, stream>>>
            ((const bfloat16*) conv_raw.data_ptr(), (bfloat16*) q_exp.data_ptr(),
             (bfloat16*) k_exp.data_ptr(), (bfloat16*) v_exp.data_ptr(),
             num_k_heads, num_v_heads, k_head_dim, v_head_dim, P);
    cuda_check(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void gdp_extract_last_step_kernel
(
    const bfloat16* __restrict__ src,   // [rows * P, row_elems]
    bfloat16* __restrict__ dst,         // [rows, row_elems]
    const int row_elems,
    const int P
)
{
    const int r = blockIdx.x;
    const bfloat16* s = src + (size_t) (r * P + P - 1) * row_elems;
    bfloat16* d = dst + (size_t) r * row_elems;
    if ((row_elems & 7) == 0 && (((uintptr_t) s | (uintptr_t) d) & 15) == 0)
    {
        const uint4* s8 = (const uint4*) s;
        uint4* d8 = (uint4*) d;
        const int n8 = row_elems >> 3;
        for (int j = threadIdx.x; j < n8; j += blockDim.x)
            d8[j] = s8[j];
    }
    else
    {
        for (int j = threadIdx.x; j < row_elems; j += blockDim.x)
            d[j] = s[j];
    }
}

void gdp_extract_last_step_gr
(
    const at::Tensor& core_attn_out_exp,
    at::Tensor& core_attn_out,
    int num_householder,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(core_attn_out_exp.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(core_attn_out_exp, kBFloat16);
    TORCH_CHECK_DTYPE(core_attn_out, kBFloat16);
    TORCH_CHECK(core_attn_out_exp.is_contiguous() && core_attn_out.is_contiguous(),
                "gdp_extract_last_step: tensors must be contiguous");

    const int P = num_householder;
    const int B = (int) core_attn_out.size(0);
    const int S = (int) core_attn_out.size(1);
    const int rows = B * S;
    const int row_elems = (int) (core_attn_out.size(2) * core_attn_out.size(3));
    TORCH_CHECK(core_attn_out_exp.numel() == (int64_t) rows * P * row_elems,
                "gdp_extract_last_step: shape mismatch");
    if (rows == 0) return;

    gdp_extract_last_step_kernel<<<rows, 256, 0, stream>>>
        ((const bfloat16*) core_attn_out_exp.data_ptr(), (bfloat16*) core_attn_out.data_ptr(), row_elems, P);
    cuda_check(cudaPeekAtLastError());
}
