#pragma once

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <cstddef>
#include <cstdint>
#include <vector>

class Graph;

// Packed state widths. The array drives C++ dispatch and the Python tuple exported as GDN_SUPPORTED_STATE_BITS.
constexpr int GDN_STATE_BITS[] = {6, 7, 8, 9, 10, 11, 12, 13};
constexpr int GDN_STATE_BIT_COUNT = sizeof(GDN_STATE_BITS) / sizeof(GDN_STATE_BITS[0]);

// Packed state codec contract:
// Layout: [v head, 32-value k slice, packing words (count = state_format, 32 bits each), v element, word_bytes].
// Scales: one fp16 absmax per [v head, k slice, v element].
// A zero scale stores the slice as zeros.
// Codes: signed in [-bound, bound], bound = 2^(state_format - 1) - 1.
// The peak code is pinned to +/-bound.
// Packing: little-endian fields in 32-bit words.
// Rotation: GDN state is H32-rotated, KDA state is raw.

constexpr int GDN_K_SLICE_SIZE = 32;
constexpr int GDN_PACKING_WORD_BITS = 32;
constexpr int GDN_PACKING_WORD_BYTES = GDN_PACKING_WORD_BITS / 8;
// Public state formats: GDN_STATE_FP32 (0) and GDN_STATE_FP16 (1) unpacked. N is a packed width in bits.
constexpr int GDN_STATE_FP32 = 0, GDN_STATE_FP16 = 1;

enum GdnRecurrence : int { REC_GDN = 0, REC_MAMBA2 = 1, REC_KDA = 2 };

constexpr bool is_packed_state_format(int state_format)
{
    for (int bits : GDN_STATE_BITS)
        if (bits == state_format) return true;
    return false;
}

void check_gdn_scan_geometry(int64_t num_k_heads, int64_t num_v_heads, int64_t k_head_dim, int64_t v_head_dim);

void gated_delta_net_fused_op
(
    const at::Tensor& mixed_qkvz,
    const at::Tensor& mixed_ba,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& mixed_qkv,
    at::Tensor& z,
    at::Tensor& beta,
    at::Tensor& g,
    size_t num_k_heads,
    size_t num_v_heads,
    size_t k_head_dim,
    size_t v_head_dim,
    const float beta_scale
);

void gated_delta_net_fused_op_2
(
    const at::Tensor& b,
    const at::Tensor& a,
    const at::Tensor& dt_bias,
    const at::Tensor& a_log,
    at::Tensor& beta,
    at::Tensor& g,
    const float beta_scale
);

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
    const c10::optional<at::Tensor>& slots_in = c10::nullopt,
    const c10::optional<at::Tensor>& recurrent_scales = c10::nullopt,
    int state_format = GDN_STATE_FP32
);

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
    Graph* graph,
    const c10::optional<at::Tensor>& recurrent_scales = c10::nullopt,
    int state_format = GDN_STATE_FP32
);

// Cache-row codec for contiguous tensors on one CUDA device. Packed geometry is validated when the cache state is configured.
// Layout: packed [nv, dk / 32, state_format, dv, word_bytes] and fp16 scales [nv, dk / 32, dv].
// encode = false decodes the row and its scale row to fp32 [nv, dk, dv].
// encode = true packs fp32 [nv, dk, dv] into the row and its scale row.
// rotate_h32 applies the H32 rotation to each k slice.
void gdn_state_convert
(
    at::Tensor& packed_state,
    at::Tensor& scales,
    at::Tensor& float_state,
    int state_format,
    bool rotate_h32,
    bool encode
);

// Mamba2 discretization: dt = clamp(softplus(dt_raw + dt_bias), dt_min, dt_max), g = -exp(a_log) * dt
void mamba2_dt_op
(
    const at::Tensor& dt_raw,       // [B,S,H] float
    const at::Tensor& dt_bias,      // [H] float
    const at::Tensor& a_log,        // [H] float
    at::Tensor& dt,                 // out [B,S,H] bfloat16
    at::Tensor& g,                  // out [B,S,H] float
    float dt_min,
    float dt_max
);

// Mamba2 BC helper: bf16 conv input + discretized dt/g + a contiguous gate copy, from the
// in_proj output [z, xBC, dt]
void mamba2_fused_op_gr
(
    const at::Tensor& proj,         // [B,S,>= v_dim + F + dt_first + H] float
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
    class Graph* graph
);

// Mamba2 (SSD) recurrence: gated delta rule without the correction term, over conv channel
// order [x, B, C], with dt as input scale and per-head skip y += D * x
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
    const c10::optional<at::Tensor>& slots_in = c10::nullopt
);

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
);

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
    bool incremental = false,
    const c10::optional<at::Tensor>& dyn = c10::nullopt,   // (bsz, seqlen, groups, K) fp32 per-token tap offsets
    bool token_major = false,                              // x is (bsz, seqlen, dim)
    int state_offset = 0                                   // first channel of this convolution in conv_state
);

// Settled step of the fp16-state form (token-major, no history) with its result folded into a residual stack
// in the same pass: stack[.., 0, :] += conv(x), or with push_slot >= 0 slot 0 moves to push_slot first and
// starts over from conv(x). Any sequence length; x and stack must not overlap
void causal_conv1d_into_stack
(
    const at::Tensor& x,                                   // (bsz, seqlen, dim) fp16 or fp32
    at::Tensor& conv_state,                                // (num_slots, state_dim, state_size) fp16
    const c10::optional<at::Tensor>& slots,                // (bsz) int or none (identity)
    const at::Tensor& weight,                              // (dim, K) fp32
    at::Tensor& stack,                                     // (bsz, seqlen, slots, dim) fp32
    int push_slot,
    int state_offset = 0
);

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
    bool incremental = false,
    const c10::optional<at::Tensor>& dyn = c10::nullopt,
    bool token_major = false,
    int state_offset = 0
);

// Split-projection (Qwen3.5) helper: cast/transpose qkv to bf16 mixed_qkv and compute beta/g from
// the packed ba projection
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
);

// Small fp16 GEMV with fp32 accumulation/output for the merged b/a projections. Avoids cublas so
// the x pointer can be patched in captured graphs
void gdn_ba_gemv
(
    const at::Tensor& x,            // [.., k] half
    const at::Tensor& w_t,          // [n, k] half
    const c10::optional<at::Tensor>& bias,  // [n] half
    at::Tensor& y                   // [.., n] float
);

void gdn_ba_gemv_gr
(
    const at::Tensor& x,            // [.., k] half
    const at::Tensor& w_t,          // [n, k] half
    const c10::optional<at::Tensor>& bias,  // [n] half
    at::Tensor& y,                  // [.., n] float
    Graph* graph
);

// Fused fp16 b/a GEMV + gate op: computes beta = bf16(sigmoid(b) * beta_scale) and
// g = -softplus(a + dt_bias) * exp(a_log) directly from x and the packed [(P+1)*H, k] ba weight,
// eliminating the intermediate ba buffer and gated_delta_net_fused_op_3 launch.
// For num_householder = P > 1 (Gated DeltaProduct), beta/g are expanded to [.., seqlen * P, H]
// with g placed in step 0 (0.0 for steps 1..P-1) and optionally clamped at lower_bound.
void gdn_ba_gate_gemv_gr
(
    const at::Tensor& x,                    // [.., k] half
    const at::Tensor& w_t,                  // [(P+1)*H, k] half
    const c10::optional<at::Tensor>& bias,  // [(P+1)*H] half
    const at::Tensor& dt_bias,              // [H] bfloat16
    const at::Tensor& a_log,                // [H] float or bfloat16
    at::Tensor& beta,                       // out [.., H] or [B, S*P, H] bfloat16
    at::Tensor& g,                          // out [.., H] or [B, S*P, H] float
    const float beta_scale,
    Graph* graph,
    int num_householder = 1,
    bool has_lower_bound = false,
    float lower_bound = 0.0f
);

// Gated DeltaProduct (P >= 1) gate op from raw fp32 b [B, S, H*P] and a [B, S, H] (contiguous
// or column slices of a packed ba tensor) into expanded beta [B, S*P, H] bf16 and g [B, S*P, H] fp32.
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
);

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
);

// Pack separate fp32 q [B, S, k_dim], k [B, S, k_dim*P], v [B, S, v_dim*P] into qkv [B, S, fdim_qkv]
void gdp_pack_qkv_gr
(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    at::Tensor& qkv,
    Graph* graph
);

// Expand post-conv GDP tensor [B, S, k_dim*(1+P) + v_dim*P] bf16 into packed scan input
// [B, S*P, 2*k_dim + v_dim] bf16 (q in step P-1, 0 elsewhere; k/v head-interleaved across P steps).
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
);

void gdp_expand_conv
(
    const at::Tensor& conv_raw,
    at::Tensor& conv_out,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    int num_householder
);

// Expand post-conv GDP tensor [B, S, k_dim*(1+P) + v_dim*P] bf16 directly into separate contiguous
// q_exp [B, S*P, Nk, Hk], k_exp [B, S*P, Nk, Hk], v_exp [B, S*P, Nv, Hv] for chunked FLA prefill.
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
);

// Extract every P-th (last Householder) step from [B, S*P, Nv, Hv] into [B, S, Nv, Hv] bf16.
void gdp_extract_last_step_gr
(
    const at::Tensor& core_attn_out_exp,
    at::Tensor& core_attn_out,
    int num_householder,
    Graph* graph
);

// Float-input fp16-weight GEMV for the KDA low-rank second stages (graph statics, no patching)
void gdn_lowrank_gemv_f_gr
(
    const at::Tensor& x,            // [.., k] float
    const at::Tensor& w_t,          // [n, k] half
    at::Tensor& y,                  // [.., n] float
    Graph* graph
);

// KDA (GLM5.3) helper: cast/transpose qkv to bf16 mixed_qkv, beta = sigmoid(b), per-k-channel
// log decay from the low-rank forget path (safe-gate when lower_bound != 0, else softplus)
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
);

// Batched recurrent-state rewind (speculative decoding draft rejection/commit)

// conv_state shift: conv_state[slot, :, :cdim] <- conv_state[slot, :, p-cdim:p]. `dim` independent
// per-channel copies of `cdim` elements, `stride` elements apart in both src and dst (same
// tensor, same per-channel stride). src/dst can overlap when num_tokens < conv_kernel_size.
struct ConvRewindJob
{
    uintptr_t src;
    uintptr_t dst;
    int dim;
    int cdim;
    int stride;

    ConvRewindJob() = default;
    ConvRewindJob(uintptr_t _src, uintptr_t _dst, int _dim, int _cdim, int _stride) :
        src(_src), dst(_dst), dim(_dim), cdim(_cdim), stride(_stride) {}
};

// Recurrent-state replay (the state half of a rewind): rerun the sequential scan over the first
// `prefix` staged tokens of one batch row of the last speculative pass, from the base row into
// the scratch row of the layer's state pool. The scan kernel is the one the pass ran, over the
// same staged inputs and the same initial state, so the result is the state that pass had after
// `prefix` tokens. One job per recurrent layer; a launch carries the jobs of every layer that
// shares the kernel geometry (all layers of a model), so a rewind is one launch per device.
struct ScanReplayJob
{
    uintptr_t qkv;          // staged post-conv qkv rows of this batch row, [prefix, qkv_dim] bf16
    uintptr_t g;            // staged log decay, [prefix, heads] or [prefix, heads, dk] (KDA) fp32
    uintptr_t beta;         // staged beta / dt, [prefix, heads] bf16
    uintptr_t base;         // input row: unpacked fp32/fp16 [heads, dk, dv] or packed [heads, dk / 32, state_format, dv, word_bytes]
    uintptr_t scratch;      // output state row, same layout as base
    uintptr_t D;            // Mamba2 skip scales [heads] fp32, else 0
    int prefix;
    int tstride;            // staged rows between consecutive tokens: 1 for a pass staged (row, token),
                            // the batch size for one staged token-major, one step at a time
    uintptr_t base_scales = 0;     // packed input row scales, else 0
    uintptr_t scratch_scales = 0;  // packed output row scales, else 0

    ScanReplayJob() = default;
    ScanReplayJob(uintptr_t _qkv, uintptr_t _g, uintptr_t _beta, uintptr_t _base, uintptr_t _scratch,
                  uintptr_t _D, int _prefix, int _tstride = 1,
                  uintptr_t _base_scales = 0, uintptr_t _scratch_scales = 0) :
        qkv(_qkv), g(_g), beta(_beta), base(_base), scratch(_scratch), D(_D), prefix(_prefix), tstride(_tstride),
        base_scales(_base_scales), scratch_scales(_scratch_scales) {}
};

void batched_conv_rewind(std::vector<ConvRewindJob> const& jobs, int device_index);

// Addresses and geometry of one layer's recurrent state and staged scan inputs (GDNLayerState), fixed
// for the life of its buffers, from which rewind_recurrent_layers derives the jobs above
struct RewindLayer
{
    int device_index;
    uintptr_t conv;         // conv ring [slots, qkv_dim, conv_cols] bf16
    int conv_cols;
    int conv_k;
    uintptr_t qkv;          // staged rows: [rows, qkv_dim] bf16
    uintptr_t g;            // [rows, g_dim] fp32
    uintptr_t beta;         // [rows, num_v_heads] bf16
    int qkv_dim;
    int g_dim;
    uintptr_t state;        // unpacked or packed state pool
    uintptr_t D;            // Mamba2 skip scales, else 0
    int kind;
    int num_k_heads;
    int num_v_heads;
    int k_head_dim;
    int v_head_dim;
    int state_format;
    uintptr_t scales;       // packed state scale pool, else 0
    int step_qkv_dim;       // staged scan row width (== qkv_dim for P=1, 2*nk*kd + nv*vd for P>1)
    int steps_per_token;    // Householder steps P per token (1 for standard GDN/KDA/Mamba2)
};

// Rewind one sequence in every given layer after a speculative pass of last_history + 1 tokens, keeping
// all but the last num_tokens: batched_conv_rewind per device, and unless the whole pass is kept,
// batched_scan_replay from base_row into scratch_row per device and kernel geometry. (bsz, seqlen,
// tstride) is the shape the staged rows were written in, spec_row the sequence's batch row in it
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
);

// kind: 0 = gated delta rule, 1 = Mamba2, 2 = KDA (channelwise decay, 32-divisible k head dim)
void batched_scan_replay
(
    std::vector<ScanReplayJob> const& jobs,
    int device_index,
    int kind,
    int num_k_heads,
    int num_v_heads,
    int k_head_dim,
    int v_head_dim,
    int state_format = GDN_STATE_FP32  // GDN_STATE_FP32, GDN_STATE_FP16, or packed width N
);
