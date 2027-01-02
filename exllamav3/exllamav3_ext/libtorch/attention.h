#pragma once

#include <ATen/Tensor.h>
#include <vector>
#include <memory>
#include "../graph.cuh"
#include "../triton_kernel.h"
#include "linear.h"

// Graph-captured decode attention block, following the BC_GatedDeltaNetSplit pattern: run() is
// the bound entry point controlling the mode (first run eager, second run captured, later runs
// patch-and-replay), run_gr() is the workload — q/k/v projections, fused q/k norm + RoPE, cache
// append and the flash-decoding attention kernels (AOT-compiled Triton cubins launched through
// TritonKernel), then o_proj — all recorded as one graph. Intermediates live in static buffers
// allocated python-side through g_tensor_cache (shared between layers on the same device); the
// only per-call updates are the pointers patched into the graph: input x, output y,
// cache_seqlens, block_table and RoPE positions.
//
// One lazily configured slot per (bsz, q_len, regime) with bsz <= 4, q_len <= 16. The attention
// kernels bake the split configuration per slot; the block-table width and split length are
// runtime kernel arguments frozen at capture, so when the generator's block table grows the slot
// is reconfigured (recapture, no recompile unless the split count changes). Instances are built
// per cache layer, since the cache tensors are baked into the captured graphs.
//
// QSA (Qwen3.8-Flash-Next): set_qsa() arms the sparse-indexer stages, following the DSA-on-MLA
// pattern (mla_attention.h). Armed instances project + append raw indexer keys and rebuild the
// touched pooled block keys every step in BOTH regimes, so the planes stay complete while dense
// slots serve; regime-1 slots (context past the sparse threshold, bsz == 1, q_len == 1)
// additionally norm + rope the indexer queries, score the pooled plane (fewq with uniform head
// weights), select top-k blocks (capture-safe radix top-k), expand them to token indices plus
// the query's tail block, and run the gathered GQA attention instead of the dense flash-decoding
// kernels. Causality lives in the selection; the index list is a slot static, so sparse replay
// patches nothing beyond what the dense path patches plus the scoring bounds.
//
// Inkling2 family: three optional stage groups, armed like QSA and included in run_gr only when armed.
// set_head_clip(): per-head L2 clips (with a learned scale and the log position scale on the queries) in
// place of the head norms. set_kv_conv(): short causal convolutions on the key and value projections, over
// the layer's conv tails; the slot regime then selects the conv mode (settled step, speculative pass,
// incremental speculative step), since the mode picks the kernel. set_query_terms(): a relative position
// bias and a sink logit per query, projected from the query's input, for the per-query forms of the
// attention kernels. Such a module may also be fed separate query, key and value inputs (xk, xv).

struct BC_Attention
{
    static constexpr int MAX_BSZ = 32;
    static constexpr int MAX_QLEN = 32;
    static constexpr int MAX_REGIMES = 4;   // QSA: dense / sparse; kv_conv: the three conv modes; 3: tree-masked dense

    // Model config. hidden_size_padded > hidden_size when the model dim is not a multiple of
    // the EXL3 tile alignment (gpt-oss): the projections' K/N pad to 128 and the graph stages
    // the input through a zero-padded static and trims the o_proj output back down
    int num_q_heads;
    int num_kv_heads;
    int head_dim;
    int v_head_dim;         // output lanes per head; == head_dim unless V is zero-padded in the cache
    int hidden_size;
    int hidden_size_padded;
    int page_size;

    // Learned attention sinks (one logit per q head, fp32), passed to the combine kernel
    // (compiled with HAS_SINKS) as a static pointer
    c10::optional<at::Tensor> sinks;

    // Projections. K/V run as one fused mgemm when the pointer tables are given (and
    // bsz * q_len is small enough), otherwise as separate GEMMs
    std::shared_ptr<BC_LinearEXL3> q_proj;
    std::shared_ptr<BC_LinearEXL3> k_proj;
    std::shared_ptr<BC_LinearEXL3> v_proj;
    c10::optional<at::Tensor> kv_ptrs_trellis;
    c10::optional<at::Tensor> kv_ptrs_suh;
    c10::optional<at::Tensor> kv_ptrs_svh;
    float kv_K;
    bool kv_mcg;
    bool kv_mul1;
    std::shared_ptr<BC_LinearEXL3> o_proj;

    // V shares the K projection output (copied to a static before norm + RoPE touch K)
    bool use_k_as_v;

    // Output gate: 0 = none, 1 = headwise (g_proj emits one gate per head, broadcast across
    // head_dim; always an unquantized fp16 projection, so it runs as a captured cublas gemm over
    // the statically staged input, like the fp16 full gate), 2 = full (o *= act(g), g from its
    // own projection or the fused q+g mgemm), 3 = interleaved (q_proj emits q/g interleaved per
    // head). gate_softplus selects softplus instead of sigmoid for the headwise gate (Laguna)
    int gate_mode;
    bool gate_softplus;
    std::shared_ptr<BC_LinearEXL3> g_proj;
    c10::optional<at::Tensor> g_weight;   // unquantized full gate: fp16 (hidden, qh*hd)
    std::shared_ptr<BC_LinearFP16> g_proj_fp16;   // the fp16 gate's linear behind g_weight, for its runtime LoRA only
    c10::optional<at::Tensor> qg_ptrs_trellis;
    c10::optional<at::Tensor> qg_ptrs_suh;
    c10::optional<at::Tensor> qg_ptrs_svh;
    float qg_K;
    bool qg_mcg;
    bool qg_mul1;

    // Sliced Q/K/V(/G) bundle: every projection cut into equal-width column slices and run as
    // ONE exl3_mgemm in sliced mode, so the wide Q matrix can't leave the K/V groups idle.
    // Meta (CPU int32, 5 x slices): target (0 q, 1 k, 2 v, 3 g), column offset, width, row
    // stride, source index. The per-slot output pointer table comes from the statics
    c10::optional<at::Tensor> qkv_ptrs_trellis;
    c10::optional<at::Tensor> qkv_ptrs_suh;      // per source
    c10::optional<at::Tensor> qkv_ptrs_svh;
    c10::optional<at::Tensor> qkv_meta;
    float qkv_K;
    bool qkv_mcg;
    bool qkv_mul1;
    at::Tensor qkv_size_n, qkv_n_stride, qkv_had_src;   // device int32, per slice
    at::Tensor qkv_had_src_in;   // separate inputs: qkv_had_src, then the input (0 q, 1 k, 2 v) of each source
    at::Tensor qkv_carrier;   // (slices, MAX_R, width) zero-stride dtype/width carrier for the mgemm C argument
    int qkv_num_src = 0;
    int qkv_n_div = 0;           // slices of unequal width: a width dividing all of them
    bool qkv_has_rel = false;    // the relative-state projection rides in the bundle (target 4)
    bool qkv_has_qsa = false;    // the QSA indexer qk projection rides in the bundle (target 5)

    // Head norms, fused into the RoPE kernel
    c10::optional<at::Tensor> q_norm;
    c10::optional<at::Tensor> k_norm;
    float norm_eps;
    float norm_constant_bias;

    // Optional V norm (RMSNorm, possibly unweighted), applied to the raw projection output
    bool v_norm;
    c10::optional<at::Tensor> v_norm_w;
    float v_norm_eps;
    float v_norm_constant_bias;
    float v_norm_constant_scale;

    // RoPE; nullopt for NoPE models (rope stage skipped entirely; head norms, which share the
    // rope kernel, must be absent in that case)
    c10::optional<at::Tensor> inv_freq;
    int rope_style;
    float attn_factor;
    float l4_scaling_beta;
    int l4_scaling_original;
    int rotate_dims;

    // Cache tensors: fp16 (pages, page_size, kvh, hd) or packed int32 + scales
    bool quant_cache;
    at::Tensor cache_k;
    at::Tensor cache_v;
    c10::optional<at::Tensor> cache_k_scales;
    c10::optional<at::Tensor> cache_v_scales;

    // Shared statics (python tensor cache): hadamard scratch for the EXL3 GEMMs, sized
    // (2, MAX_R, max(hidden_size, num_q_heads * head_dim)), and the H32 rotation matrix for
    // quantized-cache kernels (any small tensor when unused)
    at::Tensor xh;
    at::Tensor h32;

    // QSA indexer (set_qsa) / NoPE DSA Lightning Indexer (set_dsa): paged raw and pooled key
    // planes (flat views of CacheLayer_qsa side planes; aliased when compress_ratio == 1)
    bool qsa = false;
    bool qsa_dsa = false;
    std::shared_ptr<BC_LinearEXL3> qsa_qk_proj;
    at::Tensor qsa_q_norm_w;
    at::Tensor qsa_k_norm_w;
    at::Tensor dsa_q_in_norm_w;
    c10::optional<at::Tensor> dsa_q_in_norm_b;
    at::Tensor dsa_wq_w;
    at::Tensor dsa_wk_w;
    c10::optional<at::Tensor> dsa_k_norm_b;
    at::Tensor dsa_weights_w;
    float qsa_norm_eps = 0.0f;
    int qsa_n_heads = 0;
    int qsa_head_dim = 0;
    int qsa_topk = 0;            // blocks selected per query (token_budget / compress_ratio)
    int qsa_cr = 0;              // compress ratio P (tokens per block)
    at::Tensor qsa_raw_plane;    // flat (pages * page_size, D_i) fp16
    at::Tensor qsa_pool_plane;   // flat (pages * page_size / P, D_i) fp16

    // VRAM block cache of an offloaded QSA layer (set_hot): cache_k / cache_v (and scales) alias
    // host memory; attention kernels read the VRAM hot pool (page_size = compress_ratio) through
    // hot_vbt rebuilt each step by claim / fill / map (qsa_hot.py)
    bool hot = false;
    at::Tensor hot_k;
    at::Tensor hot_v;
    c10::optional<at::Tensor> hot_k_scales;
    c10::optional<at::Tensor> hot_v_scales;
    at::Tensor hot_slot_of;
    at::Tensor hot_owner;
    at::Tensor hot_stamp;
    at::Tensor hot_claim;
    at::Tensor hot_state;
    at::Tensor hot_misses;
    at::Tensor hot_vbt;

    // Head clips (set_head_clip)
    bool clip = false;
    c10::optional<at::Tensor> clip_q_scale;     // (q heads, head_dim) fp32
    c10::optional<at::Tensor> clip_k_scale;     // (kv heads, head_dim) fp32
    float clip_q_threshold = 0.0f;
    float clip_k_threshold = 0.0f;
    float clip_q_log_alpha = 0.0f;              // != 0: queries scale with the log of their position
    float clip_q_log_floor = 0.0f;
    float clip_k_log_alpha = 0.0f;
    float clip_k_log_floor = 0.0f;

    // Key / value convolutions (set_kv_conv); the conv state and slots arrive per call
    bool kv_conv = false;
    at::Tensor conv_k_weight;                   // (kv heads * head_dim, K) fp32
    at::Tensor conv_v_weight;
    c10::optional<at::Tensor> conv_k_dyn;       // (groups * K, hidden) fp32: per-token tap offsets from the input
    c10::optional<at::Tensor> conv_v_dyn;
    int conv_k_offset = 0;                      // first channel of each convolution in the conv state
    int conv_v_offset = 0;
    int conv_groups = 1;

    // Per-query logit terms (set_query_terms)
    bool per_query = false;
    std::shared_ptr<BC_LinearEXL3> rel_proj;
    c10::optional<at::Tensor> rel_scale;        // (q heads, d_rel) fp32
    at::Tensor rel_bank;                        // (d_rel, extent) fp16, reversed along extent for forward loads
    float rel_threshold = 0.0f;
    float rel_log_alpha = 0.0f;
    float rel_log_floor = 0.0f;
    at::Tensor sink_weight;                     // (q heads, hidden) fp32
    c10::optional<at::Tensor> sink_bias;        // (q heads) fp32

    struct Slot
    {
        bool configured = false;
        int runs[2] = {0, 0};     // [0] = LoRA off (or none attached), [1] = LoRA on
        int in_form = -1;     // inputs of the runs so far: 0 one, 1 separate, 2 separate and stacked
        int block_n = 0;
        int splits_cap = 0;   // grid height of the split kernel; the live split count is a
                              // runtime argument patched per call, extra splits idle
        int programs = 0;
        dim3 upd_grid;

        // Static intermediates (python tensor cache) and precomputed views. gate_a/gate_b by
        // gate mode: full = qg (2, R, qh*hd) with q aliasing qg[0]; interleaved = qg_i
        // (R, 2*qh*hd) staging + g (R, qh*hd). xp: input staging, present when the hidden dim
        // is padded or the gate projection is fp16 (the cublas node needs a static input).
        // yp: padded o_proj output, only when hidden_size_padded > hidden_size
        at::Tensor q, kv, o, partial_o, partial_ml, gate_a, gate_b, xp, yp;
        at::Tensor q2, q4, k4, v4, o2, o4, qg2, g2;
        at::Tensor qkv_c_ptrs;   // sliced bundle: per-slice output pointers into the statics

        std::shared_ptr<TritonKernel> k_split;
        std::shared_ptr<TritonKernel> k_combine;   // null when num_splits == 1
        std::shared_ptr<TritonKernel> k_update;    // null when quant_cache

        // QSA statics/kernels (qsa == true). The projection/stage/append/pool pieces exist in
        // both regimes; scoring, selection and the gathered attention only in regime-1 slots
        at::Tensor qsa_qk;       // (R, (H_i + 1) * D_i) fused projection output
        at::Tensor qsa_q;        // (R, H_i, D_i) normed queries
        at::Tensor qsa_q4;       // rope view (bsz, q_len, H_i, rotate_dims)
        at::Tensor qsa_kraw;     // (R, D_i) raw keys
        at::Tensor qsa_wts;      // (R, H_i) fp16, filled with 1.0 (uniform head weights)
        at::Tensor qsa_scores;   // (R, S_max) fp32/fp16 static, or undefined when dynamic per call
        int qsa_scores_cap = 0;  // full pooled-plane capacity (S_max), for split top-k sizing
        at::Tensor qsa_pool_idx; // (R, KP_pool) i32 selected block ids
        at::Tensor qsa_indices;  // (R, K_pad) i32 expanded token indices (aliases qsa_pool_idx when cr == 1)
        at::Tensor qsa_arr;      // batched (bsz > 1): (2, MAX_BSZ) i32 per-job [q_pos0, T_pool]
        at::Tensor dsa_qin;      // DSAIndexer: (R, hidden) fp16 q_input_norm output (regime 1)
        at::Tensor dsa_knorm;    // DSAIndexer: (R, D_i) fp16 k_norm output (both regimes)
        std::shared_ptr<TritonKernel> k_qsa_stage, k_qsa_raw_append, k_qsa_pool_update,
            k_qsa_fewq, k_qsa_expand, k_qsa_split, k_qsa_combine,
            k_dsa_q_norm, k_dsa_k_norm;
        bool qsa_fused_prep = false;
        int qsa_prep_gy = 0;
        int qsa_fewq_gy = 0;
        int qsa_splits = 0;
        int qsa_split_len = 0;
        int qsa_programs = 0;

        // Hot block cache stages (hot == true)
        std::shared_ptr<TritonKernel> k_hot_claim, k_hot_fill, k_hot_map;
        int hot_gx = 0;
        int hot_gy = 0;
        int hot_fill_programs = 0;

        // Inkling2-family statics (configure_slot_extras)
        at::Tensor kvc;          // (2, R, kvh * hd) K/V after their convolutions (k4 / v4 then view these)
        at::Tensor dyn;          // (2, R, groups * K) fp32 per-token tap offsets
        at::Tensor rel_st;       // (R, qh * d_rel) projected relative states
        at::Tensor rel;          // (R, qh, extent) relative bias table
        at::Tensor qsinks;       // (R, qh) fp32 sink logits

        std::unique_ptr<Graph> graph[2];   // [0] base (no LoRA), [1] with LoRA (lazy)
    };
    std::vector<std::unique_ptr<Slot>> slots;

    bool any_lora() const
    {
        return (q_proj && q_proj->has_lora()) ||
               (k_proj && k_proj->has_lora()) ||
               (v_proj && v_proj->has_lora()) ||
               (o_proj && o_proj->has_lora()) ||
               (g_proj && g_proj->has_lora()) ||
               (g_proj_fp16 && g_proj_fp16->has_lora()) ||
               (rel_proj && rel_proj->has_lora()) ||
               (qsa_qk_proj && qsa_qk_proj->has_lora());
    }

    BC_Attention
    (
        int num_q_heads,
        int num_kv_heads,
        int head_dim,
        int v_head_dim,
        int hidden_size,
        int hidden_size_padded,
        int page_size,
        std::shared_ptr<BC_LinearEXL3> q_proj,
        std::shared_ptr<BC_LinearEXL3> k_proj,
        std::shared_ptr<BC_LinearEXL3> v_proj,
        c10::optional<at::Tensor> kv_ptrs_trellis,
        c10::optional<at::Tensor> kv_ptrs_suh,
        c10::optional<at::Tensor> kv_ptrs_svh,
        float kv_K,
        bool kv_mcg,
        bool kv_mul1,
        std::shared_ptr<BC_LinearEXL3> o_proj,
        bool use_k_as_v,
        int gate_mode,
        bool gate_softplus,
        std::shared_ptr<BC_LinearEXL3> g_proj,
        c10::optional<at::Tensor> g_weight,
        std::shared_ptr<BC_LinearFP16> g_proj_fp16,
        c10::optional<at::Tensor> qg_ptrs_trellis,
        c10::optional<at::Tensor> qg_ptrs_suh,
        c10::optional<at::Tensor> qg_ptrs_svh,
        float qg_K,
        bool qg_mcg,
        bool qg_mul1,
        c10::optional<at::Tensor> qkv_ptrs_trellis,
        c10::optional<at::Tensor> qkv_ptrs_suh,
        c10::optional<at::Tensor> qkv_ptrs_svh,
        c10::optional<at::Tensor> qkv_meta,
        float qkv_K,
        bool qkv_mcg,
        bool qkv_mul1,
        c10::optional<at::Tensor> q_norm,
        c10::optional<at::Tensor> k_norm,
        float norm_eps,
        float norm_constant_bias,
        bool v_norm,
        c10::optional<at::Tensor> v_norm_w,
        float v_norm_eps,
        float v_norm_constant_bias,
        float v_norm_constant_scale,
        c10::optional<at::Tensor> inv_freq,
        int rope_style,
        float attn_factor,
        float l4_scaling_beta,
        int l4_scaling_original,
        int rotate_dims,
        bool quant_cache,
        at::Tensor cache_k,
        at::Tensor cache_v,
        c10::optional<at::Tensor> cache_k_scales,
        c10::optional<at::Tensor> cache_v_scales,
        at::Tensor xh,
        at::Tensor h32,
        c10::optional<at::Tensor> sinks
    );

    void set_qsa
    (
        std::shared_ptr<BC_LinearEXL3> qk_proj,
        at::Tensor q_norm_w,
        at::Tensor k_norm_w,
        float norm_eps,
        int n_heads,
        int head_dim,
        int topk,
        int compress_ratio,
        at::Tensor raw_plane,
        at::Tensor pool_plane
    );

    void set_dsa
    (
        at::Tensor q_in_norm_w,
        c10::optional<at::Tensor> q_in_norm_b,
        at::Tensor wq_b_w,
        at::Tensor wk_w,
        at::Tensor k_norm_w,
        c10::optional<at::Tensor> k_norm_b,
        at::Tensor weights_w,
        float norm_eps,
        int n_heads,
        int head_dim,
        int topk,
        at::Tensor pool_plane
    );

    void set_hot
    (
        at::Tensor hot_k,
        at::Tensor hot_v,
        c10::optional<at::Tensor> hot_k_scales,
        c10::optional<at::Tensor> hot_v_scales,
        at::Tensor slot_of,
        at::Tensor owner,
        at::Tensor stamp,
        at::Tensor claim,
        at::Tensor state,
        at::Tensor misses,
        at::Tensor vbt
    );

    void set_head_clip
    (
        c10::optional<at::Tensor> q_scale,
        float q_threshold,
        float q_log_alpha,
        float q_log_floor,
        c10::optional<at::Tensor> k_scale,
        float k_threshold,
        float k_log_alpha,
        float k_log_floor
    );

    void set_kv_conv
    (
        at::Tensor k_weight,
        at::Tensor v_weight,
        c10::optional<at::Tensor> k_dyn,
        c10::optional<at::Tensor> v_dyn,
        int k_offset,
        int v_offset,
        int groups
    );

    void set_query_terms
    (
        std::shared_ptr<BC_LinearEXL3> rel_proj,
        c10::optional<at::Tensor> rel_scale,
        at::Tensor rel_bank,
        float rel_threshold,
        float rel_log_alpha,
        float rel_log_floor,
        at::Tensor sink_weight,
        c10::optional<at::Tensor> sink_bias
    );

    bool needs_configure(int bsz, int q_len, int regime);

    void configure_slot
    (
        int bsz,
        int q_len,
        int regime,
        at::Tensor q,
        at::Tensor kv,
        at::Tensor o,
        at::Tensor partial_o,
        at::Tensor partial_ml,
        c10::optional<at::Tensor> gate_a,
        c10::optional<at::Tensor> gate_b,
        std::shared_ptr<TritonKernel> k_split,
        std::shared_ptr<TritonKernel> k_combine,
        std::shared_ptr<TritonKernel> k_update,
        int block_n,
        int splits_cap,
        int programs,
        c10::optional<at::Tensor> xp,
        c10::optional<at::Tensor> yp
    );

    // Attaches the QSA statics/kernels to an already-configured slot. Selection pieces are
    // nullopt/null for regime-0 slots
    void configure_slot_qsa
    (
        int bsz,
        int q_len,
        int regime,
        at::Tensor qk,
        at::Tensor q,
        at::Tensor kraw,
        std::shared_ptr<TritonKernel> k_stage,
        std::shared_ptr<TritonKernel> k_raw_append,
        std::shared_ptr<TritonKernel> k_pool_update,
        int rotate_dims,
        c10::optional<at::Tensor> wts,
        c10::optional<at::Tensor> scores,
        c10::optional<at::Tensor> pool_idx,
        c10::optional<at::Tensor> indices,
        std::shared_ptr<TritonKernel> k_fewq,
        std::shared_ptr<TritonKernel> k_expand,
        std::shared_ptr<TritonKernel> k_split,
        std::shared_ptr<TritonKernel> k_combine,
        int fewq_gy,
        int qsa_splits,
        int qsa_split_len,
        int qsa_programs,
        c10::optional<at::Tensor> dsa_arr = c10::nullopt,
        c10::optional<at::Tensor> dsa_qin = c10::nullopt,
        c10::optional<at::Tensor> dsa_knorm = c10::nullopt,
        std::shared_ptr<TritonKernel> k_dsa_q_norm = nullptr,
        std::shared_ptr<TritonKernel> k_dsa_k_norm = nullptr,
        int qsa_scores_cap = 0
    );

    void configure_slot_hot
    (
        int bsz,
        int q_len,
        int regime,
        std::shared_ptr<TritonKernel> k_claim,
        std::shared_ptr<TritonKernel> k_fill,
        std::shared_ptr<TritonKernel> k_map,
        int gx,
        int gy,
        int fill_programs
    );

    // Attaches the Inkling2-family statics to an already-configured slot, each for its armed stage group
    void configure_slot_extras
    (
        int bsz,
        int q_len,
        int regime,
        c10::optional<at::Tensor> kvc,
        c10::optional<at::Tensor> dyn,
        c10::optional<at::Tensor> rel_st,
        c10::optional<at::Tensor> rel,
        c10::optional<at::Tensor> qsinks
    );

    // xk, xv: separate key and value inputs (x is then the query input). conv_state, conv_slots: the layer's
    // conv tails and the batch's slots in them (kv_conv). clip_positions: (bsz * q_len) int64 absolute query
    // positions, for the log position scales
    void run
    (
        int bsz,
        int q_len,
        const at::Tensor& x,
        at::Tensor& y,
        const at::Tensor& cache_seqlens,
        const at::Tensor& block_table,
        int64_t position,
        const c10::optional<at::Tensor>& positions,
        const c10::optional<at::Tensor>& position_ids,
        const c10::optional<at::Tensor>& inv_freq_override,
        int regime,
        int64_t t_total,
        const c10::optional<at::Tensor>& xk,
        const c10::optional<at::Tensor>& xv,
        const c10::optional<at::Tensor>& conv_state,
        const c10::optional<at::Tensor>& conv_slots,
        const c10::optional<at::Tensor>& clip_positions,
        bool use_lora = true,
        const c10::optional<at::Tensor>& qsa_scores = c10::nullopt,
        const c10::optional<at::Tensor>& tree_mask = c10::nullopt,
        const c10::optional<at::Tensor>& pos_offsets = c10::nullopt
    );

    void run_gr
    (
        int bsz,
        int q_len,
        Slot& s,
        const at::Tensor& x,
        at::Tensor& y,
        const at::Tensor& cache_seqlens,
        const at::Tensor& block_table,
        int64_t position,
        const c10::optional<at::Tensor>& positions,
        const c10::optional<at::Tensor>& position_ids,
        const c10::optional<at::Tensor>& inv_freq_override,
        int regime,
        int64_t t_total,
        const c10::optional<at::Tensor>& xk,
        const c10::optional<at::Tensor>& xv,
        const c10::optional<at::Tensor>& conv_state,
        const c10::optional<at::Tensor>& conv_slots,
        const c10::optional<at::Tensor>& clip_positions,
        const c10::optional<at::Tensor>& qsa_scores_override,
        bool active_lora,
        const c10::optional<at::Tensor>& tree_mask,
        const c10::optional<at::Tensor>& pos_offsets,
        Graph* graph
    );

    void hot_stages
    (
        Slot& s,
        const at::Tensor& cache_seqlens,
        const at::Tensor& block_table,
        void* pool_idx,
        cudaStream_t stream,
        Graph* graph
    );

private:
    int slot_idx(int bsz, int q_len, int regime) const
        { return (regime * MAX_BSZ + bsz - 1) * MAX_QLEN + (q_len - 1); }

    Slot& slot(int bsz, int q_len, int regime)
    {
        auto& p = slots[slot_idx(bsz, q_len, regime)];
        if (!p) p = std::make_unique<Slot>();
        return *p;
    }
};
