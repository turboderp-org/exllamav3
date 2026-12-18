#pragma once

#include <ATen/Tensor.h>
#include <vector>
#include <memory>
#include <pybind11/pybind11.h>
namespace py = pybind11;
#include "linear.h"
#include "gated_rmsnorm.h"
#include "../gdn.cuh"

struct BC_GatedDeltaNet
{
    at::Tensor mixed_qkv;
    at::Tensor z;
    at::Tensor beta;
    at::Tensor g;
    at::Tensor qkvz;
    at::Tensor ba;
    at::Tensor conv_temp_a;
    at::Tensor conv_temp_b;
    at::Tensor core_attn_out;
    at::Tensor core_attn_out_f;
    std::shared_ptr<BC_LinearEXL3> qkvz_proj;
    std::shared_ptr<BC_LinearFP16> ba_proj;
    at::Tensor dt_bias;
    at::Tensor a_log;
    int num_k_heads;
    int num_v_heads;
    int k_head_dim;
    int v_head_dim;
    at::Tensor conv1d_weight;
    c10::optional<at::Tensor> conv1d_bias;
    std::shared_ptr<BC_GatedRMSNorm> norm;
    std::shared_ptr<BC_LinearEXL3> o_proj;
    const float beta_scale;

    BC_GatedDeltaNet
    (
        at::Tensor _mixed_qkv,
        at::Tensor _z,
        at::Tensor _beta,
        at::Tensor _g,
        at::Tensor _qkvz,
        at::Tensor _ba,
        at::Tensor _conv_temp_a,
        at::Tensor _conv_temp_b,
        at::Tensor _core_attn_out,
        at::Tensor _core_attn_out_f,
        std::shared_ptr<BC_LinearEXL3> _qkvz_proj,
        std::shared_ptr<BC_LinearFP16> _ba_proj,
        at::Tensor _dt_bias,
        at::Tensor _a_log,
        int _num_k_heads,
        int _num_v_heads,
        int _k_head_dim,
        int _v_head_dim,
        at::Tensor _conv1d_weight,
        c10::optional<at::Tensor> _conv1d_bias,
        std::shared_ptr<BC_GatedRMSNorm> _norm,
        std::shared_ptr<BC_LinearEXL3> _o_proj,
        const float _beta_scale
    ) :
        mixed_qkv       (std::move(_mixed_qkv)),
        z               (std::move(_z)),
        beta            (std::move(_beta)),
        g               (std::move(_g)),
        qkvz            (std::move(_qkvz)),
        ba              (std::move(_ba)),
        conv_temp_a     (std::move(_conv_temp_a)),
        conv_temp_b     (std::move(_conv_temp_b)),
        core_attn_out   (std::move(_core_attn_out)),
        core_attn_out_f (std::move(_core_attn_out_f)),
        qkvz_proj       (_qkvz_proj),
        ba_proj         (_ba_proj),
        dt_bias         (std::move(_dt_bias)),
        a_log           (std::move(_a_log)),
        num_k_heads     (_num_k_heads),
        num_v_heads     (_num_v_heads),
        k_head_dim      (_k_head_dim),
        v_head_dim      (_v_head_dim),
        conv1d_weight   (std::move(_conv1d_weight)),
        conv1d_bias     (std::move(_conv1d_bias)),
        norm            (_norm),
        o_proj          (_o_proj),
        beta_scale      (_beta_scale)
    {}

    at::Tensor run_bsz1_a
    (
        const at::Tensor& x
    );

    void run_bsz1_b
    (
        at::Tensor& mixed_qkv,
        at::Tensor& y,
        at::Tensor& recurrent_state
    );
};


// Split-projection variant (Qwen3.5: in_proj_qkv/in_proj_z/in_proj_b/in_proj_a). b/a projections
// are merged into one fp16 GEMV at construction.
//
// Split-projection GDN, generalized over (bsz, seqlen) up to MAX_BSZ x MAX_QLEN and over
// save_history (captured graph is tied to a specific history-branch kernel). Each (bsz, seqlen)
// shape gets its own lazily-configured Slot with exact-size scratch statics
struct BC_GatedDeltaNetSplit
{
    static constexpr int MAX_BSZ = 32;
    static constexpr int MAX_QLEN = 16;
    static constexpr int MAX_R = 128;   // rows of a slot: bsz * seqlen

    std::shared_ptr<BC_LinearEXL3> qkv_proj;
    std::shared_ptr<BC_LinearEXL3> q_proj;
    std::shared_ptr<BC_LinearEXL3> k_proj;
    std::shared_ptr<BC_LinearEXL3> v_proj;
    std::shared_ptr<BC_LinearEXL3> z_proj;
    std::shared_ptr<BC_LinearEXL3> o_proj;
    at::Tensor ba_weight_t;       // ((P+1)*Nv, hidden) half
    c10::optional<at::Tensor> ba_bias;
    // The unquantized b/a projections behind ba_weight_t, for their runtime LoRA only: the merged
    // GEMV reads the buffer, the deltas land on the b / a halves of the ba static. Not in KDA mode
    // (that graph takes no adapter)
    std::shared_ptr<BC_LinearFP16> b_proj;
    std::shared_ptr<BC_LinearFP16> a_proj;
    at::Tensor dt_bias;
    at::Tensor a_log;
    int num_k_heads;
    int num_v_heads;
    int k_head_dim;
    int v_head_dim;
    int num_householder = 1;
    at::Tensor conv1d_weight;     // (F, K) bfloat16
    c10::optional<at::Tensor> conv1d_bias;
    std::shared_ptr<BC_GatedRMSNorm> norm;
    const float beta_scale;

    // Sliced qkv+z (or q+k+v+z in GDP mode) bundle (exl3_mgemm sliced mode, see attention.h):
    // all input projections read x, cut into equal-width column slices and run as ONE launch when
    // R <= 32. Meta (CPU int32, 5 x slices): target (0 qkv, 1 z; or 0 q, 1 k, 2 v, 3 z), column
    // offset, width, row stride, source. Outputs are fp32, so the carrier is fp32
    c10::optional<at::Tensor> qkvz_ptrs_trellis, qkvz_ptrs_suh, qkvz_ptrs_svh, qkvz_meta;
    float qkvz_K = 0;
    bool qkvz_mcg = false;
    bool qkvz_mul1 = false;
    int qkvz_num_src = 2;
    at::Tensor qkvz_size_n, qkvz_n_stride, qkvz_had_src, qkvz_conv_off, qkvz_carrier;
    void set_qkvz_bundle
    (
        at::Tensor ptrs_trellis,
        at::Tensor ptrs_suh,
        at::Tensor ptrs_svh,
        at::Tensor meta,
        float K,
        bool mcg,
        bool mul1
    );

    // KDA mode (GLM5.3): b/f_a/g_a fp16 GEMVs off x, low-rank f_b/g_b second stages, per-
    // k-channel decay ("safe gate" when lower_bound != 0), sigmoid-gated norm (z = g_b out)
    bool kda = false;
    // GDP mode (NemoChonk / Mistral 5): separate q/k/v/z projections + P Householder steps per token
    bool gdp = false;
    bool has_lower_bound = false;
    float lower_bound = 0.0f;
    at::Tensor b_weight_t;        // (Nv, hidden) half
    at::Tensor f_a_weight_t;      // (Hk, hidden) half
    at::Tensor f_b_weight_t;      // (Nv*Hk, Hk) half
    at::Tensor g_a_weight_t;      // (Hv, hidden) half
    at::Tensor g_b_weight_t;      // (Nv*Hv, Hv) half

    struct Slot
    {
        bool configured = false;

        // Per-shape statics (python tensor cache), exact-sized for this slot's (bsz, seqlen)
        at::Tensor qkv;               // (bsz, seqlen, F) float
        at::Tensor z;                 // (bsz, seqlen, Nv, Hv) float
        at::Tensor z_flat;            // (bsz, seqlen, Nv*Hv) view of z
        at::Tensor ba;                // (bsz, seqlen, 2*Nv) float
        at::Tensor beta;              // (bsz, seqlen, Nv) bfloat16
        at::Tensor g;                 // (bsz, seqlen, Nv) float; KDA: (bsz, seqlen, Nv, Hk)
        at::Tensor mixed_qkv;         // (bsz, F, seqlen) bfloat16
        at::Tensor conv_out;          // (bsz, seqlen, F) bfloat16
        at::Tensor core_attn_out;     // (bsz, seqlen, Nv, Hv) bfloat16
        at::Tensor core_attn_out_f;   // (bsz, seqlen, Nv*Hv) half

        // KDA intermediates
        at::Tensor b_out;             // (bsz, seqlen, Nv) float
        at::Tensor fa_out;            // (bsz, seqlen, Hk) float
        at::Tensor fb_out;            // (bsz, seqlen, Nv*Hk) float
        at::Tensor ga_out;            // (bsz, seqlen, Hv) float

        // GDP intermediates
        at::Tensor q_tmp, k_tmp, v_tmp;  // separate fp32 projection outputs when !conv_fused
        at::Tensor conv_raw;             // (bsz, seqlen, fdim_qkv) bf16 post-conv before P-step expand
        at::Tensor core_attn_out_exp;    // (bsz, seqlen*P, Nv, Hv) bf16 scan output

        // Hadamard scratch for the bypassed exl3_gemm_gr calls, shaped like each projection's input
        at::Tensor qkv_xh, q_xh, k_xh, v_xh, z_xh, o_xh;
        at::Tensor qkvz_c_ptrs, qkvz_xh;   // sliced qkv+z / q+k+v+z bundle: per-slice output pointers, (num_src, R, hidden) scratch

        // Per-graph state: [0] = LoRA off (or none attached), [1] = LoRA on (lazy).
        // State-buffer geometry and conv_fused are baked into each captured graph independently,
        // so toggling use_lora per forward pass never invalidates either graph
        struct SlotGraph
        {
            std::unique_ptr<Graph> graph;
            int state_size = -1;
            int hist_stride = -1;
            int state_format = -1;
            bool conv_fused = false;
        };
        SlotGraph graphs[2];
        // Speculative-pass slots: the conv_out/beta/g statics view one cache's staged scan-input
        // buffers (the rewind replays from them), so the slot is bound to that cache; a pass for
        // another cache reconfigures (and recaptures)
        int64_t stage_key = 0;
    };
    std::vector<Slot> slots;        // history == false (only seqlen == 1 ever populated)
    std::vector<Slot> slots_hist;   // history == true

    bool any_lora() const
    {
        return !kda && (
            (qkv_proj && qkv_proj->has_lora()) ||
            (q_proj && q_proj->has_lora()) ||
            (k_proj && k_proj->has_lora()) ||
            (v_proj && v_proj->has_lora()) ||
            (z_proj && z_proj->has_lora()) ||
            (b_proj && b_proj->has_lora()) ||
            (a_proj && a_proj->has_lora()) ||
            (o_proj && o_proj->has_lora())
        );
    }


    BC_GatedDeltaNetSplit
    (
        std::shared_ptr<BC_LinearEXL3> _qkv_proj,
        std::shared_ptr<BC_LinearEXL3> _z_proj,
        std::shared_ptr<BC_LinearEXL3> _o_proj,
        at::Tensor _ba_weight_t,
        c10::optional<at::Tensor> _ba_bias,
        std::shared_ptr<BC_LinearFP16> _b_proj,
        std::shared_ptr<BC_LinearFP16> _a_proj,
        at::Tensor _dt_bias,
        at::Tensor _a_log,
        int _num_k_heads,
        int _num_v_heads,
        int _k_head_dim,
        int _v_head_dim,
        at::Tensor _conv1d_weight,
        c10::optional<at::Tensor> _conv1d_bias,
        std::shared_ptr<BC_GatedRMSNorm> _norm,
        const float _beta_scale
    ) :
        qkv_proj        (_qkv_proj),
        z_proj          (_z_proj),
        o_proj          (_o_proj),
        ba_weight_t     (std::move(_ba_weight_t)),
        ba_bias         (std::move(_ba_bias)),
        b_proj          (std::move(_b_proj)),
        a_proj          (std::move(_a_proj)),
        dt_bias         (std::move(_dt_bias)),
        a_log           (std::move(_a_log)),
        num_k_heads     (_num_k_heads),
        num_v_heads     (_num_v_heads),
        k_head_dim      (_k_head_dim),
        v_head_dim      (_v_head_dim),
        conv1d_weight   (std::move(_conv1d_weight)),
        conv1d_bias     (std::move(_conv1d_bias)),
        norm            (_norm),
        beta_scale      (_beta_scale)
    {
        slots.resize(MAX_BSZ * MAX_QLEN);
        slots_hist.resize(MAX_BSZ * MAX_QLEN);
    }

    Slot& slot(int bsz, int seqlen, bool history)
    {
        std::vector<Slot>& v = history ? slots_hist : slots;
        return v[(bsz - 1) * MAX_QLEN + (seqlen - 1)];
    }

    // KDA-mode constructor
    BC_GatedDeltaNetSplit
    (
        std::shared_ptr<BC_LinearEXL3> _qkv_proj,
        std::shared_ptr<BC_LinearEXL3> _o_proj,
        at::Tensor _b_weight_t,
        at::Tensor _f_a_weight_t,
        at::Tensor _f_b_weight_t,
        at::Tensor _g_a_weight_t,
        at::Tensor _g_b_weight_t,
        at::Tensor _dt_bias,
        at::Tensor _a_log,
        float _lower_bound,
        int _num_k_heads,
        int _num_v_heads,
        int _k_head_dim,
        int _v_head_dim,
        at::Tensor _conv1d_weight,
        c10::optional<at::Tensor> _conv1d_bias,
        std::shared_ptr<BC_GatedRMSNorm> _norm,
        const float _beta_scale
    ) :
        qkv_proj        (_qkv_proj),
        z_proj          (nullptr),
        o_proj          (_o_proj),
        dt_bias         (std::move(_dt_bias)),
        a_log           (std::move(_a_log)),
        num_k_heads     (_num_k_heads),
        num_v_heads     (_num_v_heads),
        k_head_dim      (_k_head_dim),
        v_head_dim      (_v_head_dim),
        conv1d_weight   (std::move(_conv1d_weight)),
        conv1d_bias     (std::move(_conv1d_bias)),
        norm            (_norm),
        beta_scale      (_beta_scale),
        kda             (true),
        lower_bound     (_lower_bound),
        b_weight_t      (std::move(_b_weight_t)),
        f_a_weight_t    (std::move(_f_a_weight_t)),
        f_b_weight_t    (std::move(_f_b_weight_t)),
        g_a_weight_t    (std::move(_g_a_weight_t)),
        g_b_weight_t    (std::move(_g_b_weight_t))
    {
        slots.resize(MAX_BSZ * MAX_QLEN);
        slots_hist.resize(MAX_BSZ * MAX_QLEN);
    }

    // GDP-mode constructor (separate q/k/v/z projections + P Householder steps per token)
    BC_GatedDeltaNetSplit
    (
        std::shared_ptr<BC_LinearEXL3> _q_proj,
        std::shared_ptr<BC_LinearEXL3> _k_proj,
        std::shared_ptr<BC_LinearEXL3> _v_proj,
        std::shared_ptr<BC_LinearEXL3> _z_proj,
        std::shared_ptr<BC_LinearEXL3> _o_proj,
        at::Tensor _ba_weight_t,
        c10::optional<at::Tensor> _ba_bias,
        std::shared_ptr<BC_LinearFP16> _b_proj,
        std::shared_ptr<BC_LinearFP16> _a_proj,
        at::Tensor _dt_bias,
        at::Tensor _a_log,
        int _num_k_heads,
        int _num_v_heads,
        int _k_head_dim,
        int _v_head_dim,
        int _num_householder,
        bool _has_lower_bound,
        float _lower_bound,
        at::Tensor _conv1d_weight,
        c10::optional<at::Tensor> _conv1d_bias,
        std::shared_ptr<BC_GatedRMSNorm> _norm,
        const float _beta_scale
    ) :
        qkv_proj        (nullptr),
        q_proj          (_q_proj),
        k_proj          (_k_proj),
        v_proj          (_v_proj),
        z_proj          (_z_proj),
        o_proj          (_o_proj),
        ba_weight_t     (std::move(_ba_weight_t)),
        ba_bias         (std::move(_ba_bias)),
        b_proj          (std::move(_b_proj)),
        a_proj          (std::move(_a_proj)),
        dt_bias         (std::move(_dt_bias)),
        a_log           (std::move(_a_log)),
        num_k_heads     (_num_k_heads),
        num_v_heads     (_num_v_heads),
        k_head_dim      (_k_head_dim),
        v_head_dim      (_v_head_dim),
        num_householder (_num_householder),
        conv1d_weight   (std::move(_conv1d_weight)),
        conv1d_bias     (std::move(_conv1d_bias)),
        norm            (_norm),
        beta_scale      (_beta_scale),
        gdp             (true),
        has_lower_bound (_has_lower_bound),
        lower_bound     (_lower_bound)
    {
        slots.resize(MAX_BSZ * MAX_QLEN);
        slots_hist.resize(MAX_BSZ * MAX_QLEN);
    }

    bool needs_configure(int bsz, int seqlen, bool history, int64_t stage_key = 0);
    void set_stage_key(int bsz, int seqlen, bool history, int64_t stage_key) { slot(bsz, seqlen, history).stage_key = stage_key; }

    void configure_slot_gdp
    (
        int bsz,
        int seqlen,
        bool history,
        at::Tensor q_tmp,
        at::Tensor k_tmp,
        at::Tensor v_tmp,
        at::Tensor qkv,
        at::Tensor z,
        at::Tensor ba,
        at::Tensor beta,
        at::Tensor g,
        at::Tensor conv_raw,
        at::Tensor conv_out,
        at::Tensor core_attn_out_exp,
        at::Tensor core_attn_out,
        at::Tensor core_attn_out_f,
        at::Tensor q_xh,
        at::Tensor k_xh,
        at::Tensor v_xh,
        at::Tensor z_xh,
        at::Tensor o_xh
    );

    void configure_slot_kda
    (
        int bsz,
        int seqlen,
        bool history,
        at::Tensor qkv,
        at::Tensor z,
        at::Tensor b_out,
        at::Tensor fa_out,
        at::Tensor fb_out,
        at::Tensor ga_out,
        at::Tensor beta,
        at::Tensor g,
        at::Tensor mixed_qkv,
        at::Tensor conv_out,
        at::Tensor core_attn_out,
        at::Tensor core_attn_out_f,
        at::Tensor qkv_xh,
        at::Tensor o_xh
    );

    void configure_slot
    (
        int bsz,
        int seqlen,
        bool history,
        at::Tensor qkv,
        at::Tensor z,
        at::Tensor ba,
        at::Tensor beta,
        at::Tensor g,
        at::Tensor mixed_qkv,
        at::Tensor conv_out,
        at::Tensor core_attn_out,
        at::Tensor core_attn_out_f,
        at::Tensor qkv_xh,
        at::Tensor z_xh,
        at::Tensor o_xh
    );

    void run_bszN_gr
    (
        const at::Tensor& x,
        at::Tensor& y,
        at::Tensor& conv_state,
        at::Tensor& recurrent_state,
        const at::Tensor& slots,            // conv ring rows (cache slots)
        const at::Tensor& slots_scan,       // recurrent-state pool rows the scan writes
        bool history,
        const c10::optional<at::Tensor>& slots_in,   // pool rows a speculative pass starts from
        Slot& s,
        bool active_lora,
        Slot::SlotGraph& sg,
        Graph* graph,
        const c10::optional<at::Tensor>& recurrent_scales,
        int state_format
    );

    void run_bszN
    (
        const at::Tensor& x,
        at::Tensor& y,
        at::Tensor& conv_state,
        at::Tensor& recurrent_state,
        const at::Tensor& slots,
        const at::Tensor& slots_scan,
        bool history,
        const c10::optional<at::Tensor>& slots_in,
        bool use_lora = true,
        const c10::optional<at::Tensor>& recurrent_scales = c10::nullopt,
        int state_format = GDN_STATE_FP32
    );
};


// Mamba2 (NemotronH): in_proj -> [z, xBC, dt] split -> conv1d -> SSD recurrence -> grouped gated
// norm -> o_proj.
//
// Mamba2 (NemotronH), generalized over (bsz, seqlen), see BC_GatedDeltaNetSplit above. Padded
// projection dims (hidden % 128 != 0) stage through per-slot zero-padded statics like BC_Attention:
// x copies into xp at the graph head, the padded o_proj output trims into y at the tail
struct BC_Mamba2
{
    static constexpr int MAX_BSZ = 8;
    static constexpr int MAX_QLEN = 16;

    std::shared_ptr<BC_LinearEXL3> in_proj;
    std::shared_ptr<BC_LinearEXL3> o_proj;
    at::Tensor dt_bias;             // [H] float
    at::Tensor a_log;               // [H] float
    at::Tensor d_skip;              // [H] float
    float dt_min;
    float dt_max;
    int dt_first;                   // TP: rank's head offset into the replicated dt section
    int num_k_heads;
    int num_v_heads;
    int k_head_dim;
    int v_head_dim;
    int hidden_size;                // exact width of x and y
    at::Tensor conv1d_weight;       // (F, K) bfloat16
    c10::optional<at::Tensor> conv1d_bias;
    std::shared_ptr<BC_GatedRMSNorm> norm;
    int v_dim;
    bool padded_in;                 // in_proj K padded (hidden_size != in_proj->K)
    bool padded_out;                // o_proj N padded (hidden_size != o_proj->N)

    struct Slot
    {
        bool configured = false;

        c10::optional<at::Tensor> xp;   // (R, K_padded) half, zero-padded input staging
        at::Tensor proj;                // (bsz, seqlen, N_padded) float, in_proj output
        at::Tensor mixed_xbc;           // (bsz, F, seqlen) bfloat16, conv input
        at::Tensor dt;                  // (bsz, seqlen, H) bfloat16
        at::Tensor g;                   // (bsz, seqlen, H) float
        at::Tensor conv_out;            // (bsz, seqlen, F) bfloat16
        at::Tensor core_attn_out;       // (bsz, seqlen, H, Hv) bfloat16
        at::Tensor core_attn_out_f;     // (bsz, seqlen, H*Hv) half
        c10::optional<at::Tensor> yp;   // (R, No_padded) o_dtype, padded o_proj output

        // z_gate is its own contiguous buffer, NOT a narrow()+view() of proj: proj's row stride
        // is N_padded (> v_dim), so such a view has gaps between rows once bsz*seqlen > 1 that
        // gated_rms_norm_kernel's raw rows*dim indexing silently misreads. mamba2_fused_op_gr
        // writes a real contiguous copy of proj[.., :v_dim] into it instead
        at::Tensor z_gate;              // (bsz, seqlen, groups, gs) float, contiguous
        at::Tensor core_g;              // (bsz, seqlen, groups, gs) view of core_attn_out (contiguous, safe)
        at::Tensor core_f_g;            // (bsz, seqlen, groups, gs) view of core_attn_out_f (contiguous, safe)

        // Hadamard scratch for the bypassed exl3_gemm_gr calls (in_proj/o_proj)
        at::Tensor in_xh, o_xh;

        // Per-slot state geometry snapshot (see BC_GatedDeltaNetSplit::Slot)
        int graph_state_size = -1;
        int graph_hist_stride = -1;
        bool graph_state_half = false;
        bool graph_conv_fused = false;
        // Speculative-pass slots: the conv_out/beta/g statics view one cache's staged scan-input
        // buffers (the rewind replays from them), so the slot is bound to that cache; a pass for
        // another cache reconfigures (and recaptures)
        int64_t stage_key = 0;

        std::unique_ptr<Graph> graph;
    };
    std::vector<Slot> slots;        // history == false (only seqlen == 1 ever populated)
    std::vector<Slot> slots_hist;   // history == true


    BC_Mamba2
    (
        std::shared_ptr<BC_LinearEXL3> _in_proj,
        std::shared_ptr<BC_LinearEXL3> _o_proj,
        at::Tensor _dt_bias,
        at::Tensor _a_log,
        at::Tensor _d_skip,
        float _dt_min,
        float _dt_max,
        int _num_k_heads,
        int _num_v_heads,
        int _k_head_dim,
        int _v_head_dim,
        int _hidden_size,
        at::Tensor _conv1d_weight,
        c10::optional<at::Tensor> _conv1d_bias,
        std::shared_ptr<BC_GatedRMSNorm> _norm,
        bool _padded_in,
        bool _padded_out,
        int _dt_first = 0
    ) :
        in_proj         (_in_proj),
        o_proj          (_o_proj),
        dt_bias         (std::move(_dt_bias)),
        a_log           (std::move(_a_log)),
        d_skip          (std::move(_d_skip)),
        dt_min          (_dt_min),
        dt_max          (_dt_max),
        num_k_heads     (_num_k_heads),
        num_v_heads     (_num_v_heads),
        k_head_dim      (_k_head_dim),
        v_head_dim      (_v_head_dim),
        hidden_size     (_hidden_size),
        conv1d_weight   (std::move(_conv1d_weight)),
        conv1d_bias     (std::move(_conv1d_bias)),
        norm            (_norm),
        padded_in       (_padded_in),
        padded_out      (_padded_out),
        dt_first        (_dt_first)
    {
        v_dim = num_v_heads * v_head_dim;
        slots.resize(MAX_BSZ * MAX_QLEN);
        slots_hist.resize(MAX_BSZ * MAX_QLEN);
    }

    Slot& slot(int bsz, int seqlen, bool history)
    {
        std::vector<Slot>& v = history ? slots_hist : slots;
        return v[(bsz - 1) * MAX_QLEN + (seqlen - 1)];
    }

    bool needs_configure(int bsz, int seqlen, bool history, int64_t stage_key = 0);
    void set_stage_key(int bsz, int seqlen, bool history, int64_t stage_key) { slot(bsz, seqlen, history).stage_key = stage_key; }

    void configure_slot
    (
        int bsz,
        int seqlen,
        bool history,
        c10::optional<at::Tensor> xp,
        at::Tensor proj,
        at::Tensor mixed_xbc,
        at::Tensor dt,
        at::Tensor g,
        at::Tensor z_gate,
        at::Tensor conv_out,
        at::Tensor core_attn_out,
        at::Tensor core_attn_out_f,
        c10::optional<at::Tensor> yp,
        at::Tensor in_xh,
        at::Tensor o_xh
    );

    void run_bszN_gr
    (
        const at::Tensor& x,
        at::Tensor& y,
        at::Tensor& conv_state,
        at::Tensor& recurrent_state,
        const at::Tensor& slots,            // conv ring rows (cache slots)
        const at::Tensor& slots_scan,       // recurrent-state pool rows the scan writes
        bool history,
        const c10::optional<at::Tensor>& slots_in,   // pool rows a speculative pass starts from
        Slot& s,
        Graph* graph
    );

    void run_bszN
    (
        const at::Tensor& x,
        at::Tensor& y,
        at::Tensor& conv_state,
        at::Tensor& recurrent_state,
        const at::Tensor& slots,
        const at::Tensor& slots_scan,
        bool history,
        const c10::optional<at::Tensor>& slots_in
    );
};