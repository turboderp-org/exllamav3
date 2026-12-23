#include <Python.h>
#include <numeric>
#include <ATen/ATen.h>
#include "../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include "attention.h"
#include "../util.h"
#include "../cuda_drv.h"
#include "../util.cuh"
#include "../quant/exl3_gemm.cuh"
#include "../hgemm.cuh"
#include "../rope.cuh"
#include "../cache/q_cache.cuh"
#include "../add.cuh"
#include "../activation.cuh"
#include "../norm.cuh"
#include "../dsa_topk.cuh"
#include "../attn_res.cuh"
#include "../gdn.cuh"

// Whether separate query, key and value inputs are consecutive slabs of one tensor, in that order (as the
// residual site hands over its three normed mixes)
static inline bool inputs_stacked(const at::Tensor& x, const at::Tensor& xk, const at::Tensor& xv)
{
    const int64_t n = x.numel();
    return
        xk.numel() == n && xv.numel() == n &&
        x.storage().is_alias_of(xk.storage()) && x.storage().is_alias_of(xv.storage()) &&
        xk.storage_offset() == x.storage_offset() + n && xv.storage_offset() == x.storage_offset() + 2 * n;
}

BC_Attention::BC_Attention
(
    int _num_q_heads,
    int _num_kv_heads,
    int _head_dim,
    int _v_head_dim,
    int _hidden_size,
    int _hidden_size_padded,
    int _page_size,
    std::shared_ptr<BC_LinearEXL3> _q_proj,
    std::shared_ptr<BC_LinearEXL3> _k_proj,
    std::shared_ptr<BC_LinearEXL3> _v_proj,
    c10::optional<at::Tensor> _kv_ptrs_trellis,
    c10::optional<at::Tensor> _kv_ptrs_suh,
    c10::optional<at::Tensor> _kv_ptrs_svh,
    float _kv_K,
    bool _kv_mcg,
    bool _kv_mul1,
    std::shared_ptr<BC_LinearEXL3> _o_proj,
    bool _use_k_as_v,
    int _gate_mode,
    bool _gate_softplus,
    std::shared_ptr<BC_LinearEXL3> _g_proj,
    c10::optional<at::Tensor> _g_weight,
    std::shared_ptr<BC_LinearFP16> _g_proj_fp16,
    c10::optional<at::Tensor> _qg_ptrs_trellis,
    c10::optional<at::Tensor> _qg_ptrs_suh,
    c10::optional<at::Tensor> _qg_ptrs_svh,
    float _qg_K,
    bool _qg_mcg,
    bool _qg_mul1,
    c10::optional<at::Tensor> _qkv_ptrs_trellis,
    c10::optional<at::Tensor> _qkv_ptrs_suh,
    c10::optional<at::Tensor> _qkv_ptrs_svh,
    c10::optional<at::Tensor> _qkv_meta,
    float _qkv_K,
    bool _qkv_mcg,
    bool _qkv_mul1,
    c10::optional<at::Tensor> _q_norm,
    c10::optional<at::Tensor> _k_norm,
    float _norm_eps,
    float _norm_constant_bias,
    bool _v_norm,
    c10::optional<at::Tensor> _v_norm_w,
    float _v_norm_eps,
    float _v_norm_constant_bias,
    float _v_norm_constant_scale,
    c10::optional<at::Tensor> _inv_freq,
    int _rope_style,
    float _attn_factor,
    float _l4_scaling_beta,
    int _l4_scaling_original,
    int _rotate_dims,
    bool _quant_cache,
    at::Tensor _cache_k,
    at::Tensor _cache_v,
    c10::optional<at::Tensor> _cache_k_scales,
    c10::optional<at::Tensor> _cache_v_scales,
    at::Tensor _xh,
    at::Tensor _h32,
    c10::optional<at::Tensor> _sinks
) :
    num_q_heads         (_num_q_heads),
    num_kv_heads        (_num_kv_heads),
    head_dim            (_head_dim),
    v_head_dim          (_v_head_dim),
    hidden_size         (_hidden_size),
    hidden_size_padded  (_hidden_size_padded),
    page_size           (_page_size),
    sinks               (std::move(_sinks)),
    q_proj              (_q_proj),
    k_proj              (_k_proj),
    v_proj              (_v_proj),
    kv_ptrs_trellis     (std::move(_kv_ptrs_trellis)),
    kv_ptrs_suh         (std::move(_kv_ptrs_suh)),
    kv_ptrs_svh         (std::move(_kv_ptrs_svh)),
    kv_K                (_kv_K),
    kv_mcg              (_kv_mcg),
    kv_mul1             (_kv_mul1),
    o_proj              (_o_proj),
    use_k_as_v          (_use_k_as_v),
    gate_mode           (_gate_mode),
    gate_softplus       (_gate_softplus),
    g_proj              (_g_proj),
    g_weight            (std::move(_g_weight)),
    g_proj_fp16         (std::move(_g_proj_fp16)),
    qg_ptrs_trellis     (std::move(_qg_ptrs_trellis)),
    qg_ptrs_suh         (std::move(_qg_ptrs_suh)),
    qg_ptrs_svh         (std::move(_qg_ptrs_svh)),
    qg_K                (_qg_K),
    qg_mcg              (_qg_mcg),
    qg_mul1             (_qg_mul1),
    qkv_ptrs_trellis    (std::move(_qkv_ptrs_trellis)),
    qkv_ptrs_suh        (std::move(_qkv_ptrs_suh)),
    qkv_ptrs_svh        (std::move(_qkv_ptrs_svh)),
    qkv_meta            (std::move(_qkv_meta)),
    qkv_K               (_qkv_K),
    qkv_mcg             (_qkv_mcg),
    qkv_mul1            (_qkv_mul1),
    q_norm              (std::move(_q_norm)),
    k_norm              (std::move(_k_norm)),
    norm_eps            (_norm_eps),
    norm_constant_bias  (_norm_constant_bias),
    v_norm              (_v_norm),
    v_norm_w            (std::move(_v_norm_w)),
    v_norm_eps          (_v_norm_eps),
    v_norm_constant_bias (_v_norm_constant_bias),
    v_norm_constant_scale (_v_norm_constant_scale),
    inv_freq            (std::move(_inv_freq)),
    rope_style          (_rope_style),
    attn_factor         (_attn_factor),
    l4_scaling_beta     (_l4_scaling_beta),
    l4_scaling_original (_l4_scaling_original),
    rotate_dims         (_rotate_dims),
    quant_cache         (_quant_cache),
    cache_k             (std::move(_cache_k)),
    cache_v             (std::move(_cache_v)),
    cache_k_scales      (std::move(_cache_k_scales)),
    cache_v_scales      (std::move(_cache_v_scales)),
    xh                  (std::move(_xh)),
    h32                 (std::move(_h32))
{
    TORCH_CHECK(gate_mode >= 0 && gate_mode <= 3, "BC_Attention: unsupported gate mode");
    TORCH_CHECK(gate_mode != 1 || (g_weight && !qg_ptrs_trellis && !g_proj), "BC_Attention: headwise gate requires an fp16 gate weight");
    TORCH_CHECK(!g_weight || gate_mode == 1 || (gate_mode == 2 && !qg_ptrs_trellis && !g_proj), "BC_Attention: fp16 gate weight requires full gate mode without a quantized g projection");
    slots.resize(MAX_REGIMES * MAX_BSZ * MAX_QLEN);

    if (qkv_ptrs_trellis)
    {
        TORCH_CHECK(qkv_ptrs_suh && qkv_ptrs_svh && qkv_meta, "BC_Attention: incomplete qkv bundle");
        TORCH_CHECK(gate_mode == 0 || gate_mode == 2 || gate_mode == 3, "BC_Attention: qkv bundle needs gate mode 0, 2 or 3");
        const at::Tensor& meta = qkv_meta.value();
        TORCH_CHECK(meta.device().is_cpu() && meta.dtype() == at::kInt && meta.dim() == 2 && meta.size(0) == 5,
                    "BC_Attention: qkv_meta must be a CPU int32 (5, slices) tensor");
        int slices = (int) meta.size(1);
        TORCH_CHECK(qkv_ptrs_trellis.value().size(0) == slices && qkv_ptrs_svh.value().size(0) == slices,
                    "BC_Attention: qkv pointer tables must have one entry per slice");
        qkv_num_src = (int) qkv_ptrs_suh.value().size(0);
        auto dev = qkv_ptrs_trellis.value().device();
        qkv_size_n = meta.select(0, 2).contiguous().to(dev);
        qkv_n_stride = meta.select(0, 3).contiguous().to(dev);
        qkv_had_src = meta.select(0, 4).contiguous().to(dev);
        // Separate query, key and value inputs: a source reads the input of its target (the gate reads the
        // query's)
        {
            auto m = meta.accessor<int, 2>();
            std::vector<int> map(slices + qkv_num_src, 0);
            int div = 0, w_max = 0;
            for (int j = 0; j < slices; ++j)
            {
                TORCH_CHECK(m[4][j] >= 0 && m[4][j] < qkv_num_src, "BC_Attention: bad qkv slice source");
                map[j] = m[4][j];
                map[slices + m[4][j]] = (m[0][j] == 1 || m[0][j] == 2) ? m[0][j] : 0;
                qkv_has_rel = qkv_has_rel || m[0][j] == 4;
                qkv_has_qsa = qkv_has_qsa || m[0][j] == 5;
                div = std::gcd(div, m[2][j]);
                w_max = MAX(w_max, m[2][j]);
            }
            qkv_had_src_in = at::tensor(map, at::TensorOptions().dtype(at::kInt)).to(dev);
            TORCH_CHECK(m[2][0] == w_max, "BC_Attention: the first qkv slice has to be a widest one");
            qkv_n_div = div == w_max ? 0 : div;
        }
        int width = meta[2][0].item<int>();
        // Sliced mode writes every slice through qkv_c_ptrs, so the carrier is never touched and
        // needs no backing beyond one element: a zero-stride expansion to the shape mgemm checks
        qkv_carrier = at::empty({1, 1, 1}, at::TensorOptions().dtype(at::kHalf).device(dev))
                      .expand({slices, MAX_BSZ * MAX_QLEN, width});
    }
}

void BC_Attention::set_qsa
(
    std::shared_ptr<BC_LinearEXL3> _qk_proj,
    at::Tensor _q_norm_w,
    at::Tensor _k_norm_w,
    float _norm_eps,
    int _n_heads,
    int _head_dim,
    int _topk,
    int _compress_ratio,
    at::Tensor _raw_plane,
    at::Tensor _pool_plane
)
{
    TORCH_CHECK(_qk_proj, "BC_Attention: QSA requires a quantized index_qk projection");
    qsa = true;
    qsa_dsa = false;
    qsa_qk_proj = std::move(_qk_proj);
    qsa_q_norm_w = std::move(_q_norm_w);
    qsa_k_norm_w = std::move(_k_norm_w);
    qsa_norm_eps = _norm_eps;
    qsa_n_heads = _n_heads;
    qsa_head_dim = _head_dim;
    qsa_topk = _topk;
    qsa_cr = _compress_ratio;
    qsa_raw_plane = std::move(_raw_plane);
    qsa_pool_plane = std::move(_pool_plane);
}

void BC_Attention::set_dsa
(
    at::Tensor _q_in_norm_w,
    c10::optional<at::Tensor> _q_in_norm_b,
    at::Tensor _wq_b_w,
    at::Tensor _wk_w,
    at::Tensor _k_norm_w,
    c10::optional<at::Tensor> _k_norm_b,
    at::Tensor _weights_w,
    float _norm_eps,
    int _n_heads,
    int _head_dim,
    int _topk,
    at::Tensor _pool_plane
)
{
    TORCH_CHECK(_q_in_norm_w.is_contiguous() && _wq_b_w.is_contiguous() && _wk_w.is_contiguous() &&
                _k_norm_w.is_contiguous() && _weights_w.is_contiguous() && _pool_plane.is_contiguous(),
                "BC_Attention: DSA indexer tensors must be contiguous");
    TORCH_CHECK(!_q_in_norm_b || _q_in_norm_b.value().is_contiguous(),
                "BC_Attention: DSA q_in_norm_b must be contiguous");
    TORCH_CHECK(!_k_norm_b || _k_norm_b.value().is_contiguous(),
                "BC_Attention: DSA k_norm_b must be contiguous");
    qsa = true;
    qsa_dsa = true;
    dsa_q_in_norm_w = std::move(_q_in_norm_w);
    dsa_q_in_norm_b = std::move(_q_in_norm_b);
    dsa_wq_w = std::move(_wq_b_w);
    dsa_wk_w = std::move(_wk_w);
    qsa_k_norm_w = std::move(_k_norm_w);
    dsa_k_norm_b = std::move(_k_norm_b);
    dsa_weights_w = std::move(_weights_w);
    qsa_norm_eps = _norm_eps;
    qsa_n_heads = _n_heads;
    qsa_head_dim = _head_dim;
    qsa_topk = _topk;
    qsa_cr = 1;
    qsa_raw_plane = _pool_plane;
    qsa_pool_plane = std::move(_pool_plane);
}

void BC_Attention::set_hot
(
    at::Tensor _hot_k,
    at::Tensor _hot_v,
    c10::optional<at::Tensor> _hot_k_scales,
    c10::optional<at::Tensor> _hot_v_scales,
    at::Tensor _slot_of,
    at::Tensor _owner,
    at::Tensor _stamp,
    at::Tensor _claim,
    at::Tensor _state,
    at::Tensor _misses,
    at::Tensor _vbt
)
{
    TORCH_CHECK(qsa, "BC_Attention: set_hot requires set_qsa first");
    TORCH_CHECK(_hot_k_scales.has_value() == quant_cache && _hot_v_scales.has_value() == quant_cache,
                "BC_Attention: hot scale planes iff quantized cache");
    TORCH_CHECK(_vbt.dim() == 2 && _vbt.dtype() == at::kInt && _vbt.is_contiguous(),
                "BC_Attention: vbt must be contiguous int32 (rows, stride)");
    hot = true;
    hot_k = std::move(_hot_k);
    hot_v = std::move(_hot_v);
    hot_k_scales = std::move(_hot_k_scales);
    hot_v_scales = std::move(_hot_v_scales);
    hot_slot_of = std::move(_slot_of);
    hot_owner = std::move(_owner);
    hot_stamp = std::move(_stamp);
    hot_claim = std::move(_claim);
    hot_state = std::move(_state);
    hot_misses = std::move(_misses);
    hot_vbt = std::move(_vbt);
}

void BC_Attention::set_head_clip
(
    c10::optional<at::Tensor> _q_scale,
    float _q_threshold,
    float _q_log_alpha,
    float _q_log_floor,
    c10::optional<at::Tensor> _k_scale,
    float _k_threshold,
    float _k_log_alpha,
    float _k_log_floor
)
{
    TORCH_CHECK(!inv_freq && !q_norm && !k_norm, "BC_Attention: head clips stand in for the head norms, without RoPE");
    clip = true;
    clip_q_scale = std::move(_q_scale);
    clip_q_threshold = _q_threshold;
    clip_q_log_alpha = _q_log_alpha;
    clip_q_log_floor = _q_log_floor;
    clip_k_scale = std::move(_k_scale);
    clip_k_threshold = _k_threshold;
    clip_k_log_alpha = _k_log_alpha;
    clip_k_log_floor = _k_log_floor;
}

void BC_Attention::set_kv_conv
(
    at::Tensor _k_weight,
    at::Tensor _v_weight,
    c10::optional<at::Tensor> _k_dyn,
    c10::optional<at::Tensor> _v_dyn,
    int _k_offset,
    int _v_offset,
    int _groups
)
{
    TORCH_CHECK(!use_k_as_v && !qsa, "BC_Attention: key / value convolutions with shared K/V or a QSA indexer");
    TORCH_CHECK(_k_dyn.has_value() == _v_dyn.has_value(), "BC_Attention: key and value convolutions must both be dynamic or static");
    kv_conv = true;
    conv_k_weight = std::move(_k_weight);
    conv_v_weight = std::move(_v_weight);
    conv_k_dyn = std::move(_k_dyn);
    conv_v_dyn = std::move(_v_dyn);
    conv_k_offset = _k_offset;
    conv_v_offset = _v_offset;
    conv_groups = _groups;
}

void BC_Attention::set_query_terms
(
    std::shared_ptr<BC_LinearEXL3> _rel_proj,
    c10::optional<at::Tensor> _rel_scale,
    at::Tensor _rel_bank,
    float _rel_threshold,
    float _rel_log_alpha,
    float _rel_log_floor,
    at::Tensor _sink_weight,
    c10::optional<at::Tensor> _sink_bias
)
{
    TORCH_CHECK(_rel_proj && !_rel_proj->bias, "BC_Attention: the relative bias needs a quantized projection without bias");
    TORCH_CHECK(!sinks && !qsa, "BC_Attention: per-query terms with learned sinks or a QSA indexer");
    TORCH_CHECK(_rel_bank.is_contiguous() && _rel_bank.dtype() == at::kHalf && _rel_bank.dim() == 2,
                "BC_Attention: rel_bank must be contiguous fp16 (d_rel, extent)");
    per_query = true;
    rel_proj = std::move(_rel_proj);
    rel_scale = std::move(_rel_scale);
    rel_bank = std::move(_rel_bank);
    rel_threshold = _rel_threshold;
    rel_log_alpha = _rel_log_alpha;
    rel_log_floor = _rel_log_floor;
    sink_weight = std::move(_sink_weight);
    sink_bias = std::move(_sink_bias);
}

bool BC_Attention::needs_configure(int bsz, int q_len, int regime)
{
    TORCH_CHECK(1 <= bsz && bsz <= MAX_BSZ && 1 <= q_len && q_len <= MAX_QLEN, "BC_Attention: shape out of range");
    TORCH_CHECK(0 <= regime && regime < MAX_REGIMES, "BC_Attention: bad regime");
    const auto& p = slots[slot_idx(bsz, q_len, regime)];
    return !p || !p->configured;
}

void BC_Attention::configure_slot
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
)
{
    TORCH_CHECK(regime == 0 || (qsa && regime == 1) || (kv_conv && regime < 3) || (!kv_conv && (regime == 2 || regime == 3)), "BC_Attention: bad regime for this module");
    Slot& s = slot(bsz, q_len, regime);
    int R = bsz * q_len;

    s.q = std::move(q);
    s.kv = std::move(kv);
    s.o = std::move(o);
    s.partial_o = std::move(partial_o);
    s.partial_ml = std::move(partial_ml);
    if (gate_a) s.gate_a = gate_a.value();
    if (gate_b) s.gate_b = gate_b.value();
    s.k_split = k_split;
    s.k_combine = k_combine;
    s.k_update = k_update;
    s.block_n = block_n;
    s.splits_cap = splits_cap;

    if (hidden_size_padded != hidden_size || g_weight || qsa_dsa)
    {
        // Zero-padded staging for the projection input (also required for an fp16 gate or
        // DSAIndexer: captured cublas nodes read a static input). The pad columns of xp are
        // zeroed python-side at configure and never written after
        TORCH_CHECK(xp, "BC_Attention: padded hidden size, fp16 gate, or DSAIndexer requires the xp static");
        s.xp = xp.value();
        TORCH_CHECK(s.xp.is_contiguous(), "BC_Attention: statics must be contiguous");
        TORCH_CHECK(s.xp.size(0) >= R && s.xp.size(1) == hidden_size_padded, "BC_Attention: bad xp shape");
    }
    if (hidden_size_padded != hidden_size)
    {
        // Padded o_proj output, trimmed to the exact width at the end of the graph
        TORCH_CHECK(yp, "BC_Attention: padded hidden size requires the yp static");
        s.yp = yp.value();
        TORCH_CHECK(s.yp.is_contiguous(), "BC_Attention: statics must be contiguous");
        TORCH_CHECK(s.yp.size(0) >= R && s.yp.size(1) == hidden_size_padded, "BC_Attention: bad yp shape");
    }

    TORCH_CHECK(s.q.is_contiguous() && s.kv.is_contiguous() && s.o.is_contiguous(), "BC_Attention: statics must be contiguous");
    TORCH_CHECK(quant_cache == (k_update == nullptr), "BC_Attention: k_update iff fp16 cache");
    TORCH_CHECK(k_combine, "BC_Attention: combine kernel required");

    s.q2 = s.q.view({R, num_q_heads * head_dim});
    s.q4 = s.q.view({bsz, q_len, num_q_heads, head_dim});
    s.k4 = s.kv.select(0, 0).view({bsz, q_len, num_kv_heads, head_dim});
    s.v4 = s.kv.select(0, 1).view({bsz, q_len, num_kv_heads, head_dim});
    // The combine kernel writes v_head_dim lanes per head, so o is already the o_proj input
    // layout (the gate stages assume the full head width and are declined python-side)
    TORCH_CHECK(v_head_dim == head_dim || gate_mode == 0, "BC_Attention: gates require v_head_dim == head_dim");
    s.o2 = s.o.view({R, num_q_heads * v_head_dim});
    s.o4 = s.o.view({bsz, q_len, num_q_heads, v_head_dim});

    int n_q = num_q_heads * head_dim;
    if (gate_mode == 1)
    {
        // Headwise gate: one fp16 value per head, from the captured cublas gemm over the staged
        // input
        TORCH_CHECK(gate_a, "BC_Attention: headwise gate requires the g static");
        s.g2 = s.gate_a.view({R, num_q_heads});
    }
    else if (gate_mode == 2)
    {
        // Full gate: q aliases qg[0] (python passes q as that slice); mgemm writes qg whole
        TORCH_CHECK(gate_a, "BC_Attention: full gate requires the qg static");
        s.qg2 = s.gate_a.view({2, R, n_q});
        s.g2 = s.qg2.select(0, 1);
        TORCH_CHECK(s.q.data_ptr() == s.qg2.select(0, 0).data_ptr(), "BC_Attention: q must alias qg[0]");
    }
    else if (gate_mode == 3)
    {
        // Interleaved: q_proj emits (R, 2 * n_q), deinterleaved into q and g
        TORCH_CHECK(gate_a && gate_b, "BC_Attention: interleaved gate requires qg and g statics");
        s.qg2 = s.gate_a.view({R, 2 * n_q});
        s.g2 = s.gate_b.view({R, n_q});
    }

    // Sliced Q/K/V bundle: output pointers into this slot's statics, one per slice
    if (qkv_ptrs_trellis)
    {
        const at::Tensor& meta = qkv_meta.value();
        int slices = (int) meta.size(1);
        auto target = meta.accessor<int, 2>();
        std::vector<int64_t> ptrs(slices);
        at::Tensor kv2 = s.kv.view({2, R, num_kv_heads * head_dim});
        for (int j = 0; j < slices; ++j)
        {
            void* base;
            switch (target[0][j])
            {
                case 0: base = gate_mode == 3 ? s.qg2.data_ptr() : s.q2.data_ptr(); break;   // interleaved: the full q/g row
                case 1: base = kv2.select(0, 0).data_ptr(); break;
                case 2: base = kv2.select(0, 1).data_ptr(); break;
                case 3: TORCH_CHECK(gate_mode == 2, "BC_Attention: gate slice without a full gate"); base = s.g2.data_ptr(); break;
                // The relative states (target 4) and QSA index_qk_proj (target 5) are statics of
                // configure_slot_extras / configure_slot_qsa, which patch these entries
                case 4: base = nullptr; break;
                case 5: base = nullptr; break;
                default: TORCH_CHECK(false, "BC_Attention: bad qkv slice target");
            }
            ptrs[j] = base ? (int64_t) ((half*) base + target[1][j]) : 0;
        }
        s.qkv_c_ptrs = at::tensor(ptrs, at::TensorOptions().dtype(at::kLong)).to(s.q.device());
    }

    // Split / combine grid width: the row layout is the Python side's (triton_paged.decode_row_layout),
    // which compiled the kernels for it
    s.programs = programs;
    s.upd_grid = dim3(bsz * q_len, num_kv_heads, 1);

    s.graph[0] = std::make_unique<Graph>();
    s.graph[1].reset();
    s.runs[0] = 0;
    s.runs[1] = 0;
    s.in_form = -1;
    s.configured = true;
}

void BC_Attention::configure_slot_qsa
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
    c10::optional<at::Tensor> dsa_arr,
    c10::optional<at::Tensor> dsa_qin,
    c10::optional<at::Tensor> dsa_knorm,
    std::shared_ptr<TritonKernel> k_dsa_q_norm,
    std::shared_ptr<TritonKernel> k_dsa_k_norm,
    int qsa_scores_cap
)
{
    TORCH_CHECK(qsa, "BC_Attention: configure_slot_qsa without set_qsa/set_dsa");
    Slot& s = slot(bsz, q_len, regime);
    TORCH_CHECK(s.configured, "BC_Attention: configure_slot before configure_slot_qsa");
    if (qsa_dsa)
    {
        TORCH_CHECK(k_dsa_k_norm && k_raw_append && dsa_knorm.has_value(),
                    "BC_Attention: DSA plane kernels/statics missing");
        if (regime == 1)
            TORCH_CHECK(k_dsa_q_norm && dsa_qin.has_value(),
                        "BC_Attention: DSA sparse q_norm kernel/static missing");
        s.qsa_q = std::move(q);
        s.qsa_kraw = std::move(kraw);
        s.dsa_knorm = dsa_knorm.value();
        if (dsa_qin.has_value())
            s.dsa_qin = dsa_qin.value();
        s.k_qsa_raw_append = k_raw_append;
        s.k_dsa_k_norm = k_dsa_k_norm;
        s.k_dsa_q_norm = k_dsa_q_norm;
        s.qsa_fused_prep = false;
    }
    else
    {
        TORCH_CHECK(k_stage && ((k_raw_append && k_pool_update) || (!k_raw_append && !k_pool_update)),
                    "BC_Attention: QSA plane kernels missing");

        s.qsa_qk = std::move(qk);
        s.qsa_q = std::move(q);
        s.qsa_kraw = std::move(kraw);
        s.qsa_q4 = s.qsa_q.view({bsz, q_len, qsa_n_heads, qsa_head_dim})
            .narrow(3, 0, rotate_dims);
        s.k_qsa_stage = k_stage;
        s.k_qsa_raw_append = k_raw_append;
        s.k_qsa_pool_update = k_pool_update;
        s.qsa_fused_prep = (!k_raw_append && !k_pool_update);
        s.qsa_prep_gy = (regime == 1 ? q_len * qsa_n_heads : 0) + q_len + (q_len / qsa_cr + 1);
    }

    if (qkv_has_qsa && s.qkv_c_ptrs.defined())
    {
        const at::Tensor& meta = qkv_meta.value();
        auto target = meta.accessor<int, 2>();
        at::Tensor ptrs = s.qkv_c_ptrs.cpu();
        auto p = ptrs.accessor<int64_t, 1>();
        for (int j = 0; j < (int) meta.size(1); ++j)
            if (target[0][j] == 5)
                p[j] = (int64_t) ((half*) s.qsa_qk.data_ptr() + target[1][j]);
        s.qkv_c_ptrs = ptrs.to(s.q.device());
    }

    if (regime == 1)
    {
        TORCH_CHECK(bsz >= 1 && bsz <= MAX_BSZ && q_len >= 1 && q_len <= MAX_QLEN,
                    "BC_Attention: QSA sparse slot shape out of range");
        TORCH_CHECK(wts && (scores || qsa_scores_cap > 0) && pool_idx && k_fewq && k_split && k_combine &&
                    (qsa_dsa || (indices && k_expand)),
                    "BC_Attention: QSA sparse statics/kernels missing");
        if (bsz > 1)
        {
            TORCH_CHECK(dsa_arr.has_value(), "BC_Attention: batched QSA sparse slot requires dsa_arr");
            s.qsa_arr = dsa_arr.value();
        }
        s.qsa_wts = wts.value();
        if (scores)
        {
            s.qsa_scores = scores.value();
            s.qsa_scores_cap = qsa_scores_cap > 0 ? qsa_scores_cap : (int) s.qsa_scores.size(1);
        }
        else
        {
            TORCH_CHECK(qsa_scores_cap > 0 && qsa_scores_cap % 128 == 0,
                        "BC_Attention: dynamic QSA score slot requires qsa_scores_cap (positive multiple of 128)");
            s.qsa_scores = at::Tensor();
            s.qsa_scores_cap = qsa_scores_cap;
        }
        s.qsa_pool_idx = pool_idx.value();
        s.qsa_indices = indices ? indices.value() : s.qsa_pool_idx;
        s.k_qsa_fewq = k_fewq;
        s.k_qsa_expand = k_expand;
        s.k_qsa_split = k_split;
        s.k_qsa_combine = k_combine;
        s.qsa_fewq_gy = fewq_gy;
        s.qsa_splits = qsa_splits;
        s.qsa_split_len = qsa_split_len;
        s.qsa_programs = qsa_programs;
    }
}

void BC_Attention::configure_slot_hot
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
)
{
    TORCH_CHECK(hot, "BC_Attention: configure_slot_hot without set_hot");
    Slot& s = slot(bsz, q_len, regime);
    TORCH_CHECK(s.configured, "BC_Attention: configure_slot before configure_slot_hot");
    TORCH_CHECK(k_claim && k_fill && k_map && gx > 0 && gy > 0 && fill_programs > 0,
                "BC_Attention: hot stages missing");
    s.k_hot_claim = std::move(k_claim);
    s.k_hot_fill = std::move(k_fill);
    s.k_hot_map = std::move(k_map);
    s.hot_gx = gx;
    s.hot_gy = gy;
    s.hot_fill_programs = fill_programs;
}

void BC_Attention::hot_stages
(
    Slot& s,
    const at::Tensor& cache_seqlens,
    const at::Tensor& block_table,
    void* pool_idx,
    cudaStream_t stream,
    Graph* graph
)
{
    TORCH_CHECK(s.k_hot_claim, "BC_Attention: slot has no hot stages");
    void* state = hot_state.data_ptr();
    {
        std::vector<void*> args =
        {
            (void*) block_table.data_ptr(),
            (void*) cache_seqlens.data_ptr(),
            pool_idx,
            (void*) hot_slot_of.data_ptr(),
            (void*) hot_owner.data_ptr(),
            (void*) hot_stamp.data_ptr(),
            (void*) hot_claim.data_ptr(),
            state,
            (void*) hot_misses.data_ptr(),
            (void*) (intptr_t) (int) block_table.size(1),
        };
        s.k_hot_claim->launch(s.hot_gx, s.hot_gy, 1, args, stream);
        if (graph)
        {
            graph->record_param(s.k_hot_claim->handle(), GP_attn_block_table, 0);
            graph->record_param(s.k_hot_claim->handle(), GP_attn_seqlens, 1);
            graph->record_param(s.k_hot_claim->handle(), GP_attn_num_pages, 9, 4);
            graph->record_param(s.k_hot_claim->handle(), GP_end, 0);
        }
    }
    {
        void* dead = state;
        std::vector<void*> args =
        {
            (void*) cache_k.data_ptr(), (void*) hot_k.data_ptr(),
            (void*) cache_v.data_ptr(), (void*) hot_v.data_ptr(),
            quant_cache ? (void*) cache_k_scales.value().data_ptr() : dead,
            quant_cache ? (void*) hot_k_scales.value().data_ptr() : dead,
            quant_cache ? (void*) cache_v_scales.value().data_ptr() : dead,
            quant_cache ? (void*) hot_v_scales.value().data_ptr() : dead,
            (void*) hot_slot_of.data_ptr(),
            (void*) hot_owner.data_ptr(),
            (void*) hot_stamp.data_ptr(),
            state,
            (void*) hot_misses.data_ptr(),
        };
        s.k_hot_fill->launch(s.hot_fill_programs, 1, 1, args, stream);
    }
    {
        std::vector<void*> args =
        {
            (void*) block_table.data_ptr(),
            (void*) cache_seqlens.data_ptr(),
            pool_idx,
            (void*) hot_slot_of.data_ptr(),
            state,
            (void*) hot_vbt.data_ptr(),
            (void*) (intptr_t) (int) block_table.size(1),
        };
        s.k_hot_map->launch(s.hot_gx, s.hot_gy, 1, args, stream);
        if (graph)
        {
            graph->record_param(s.k_hot_map->handle(), GP_attn_block_table, 0);
            graph->record_param(s.k_hot_map->handle(), GP_attn_seqlens, 1);
            graph->record_param(s.k_hot_map->handle(), GP_attn_num_pages, 6, 4);
            graph->record_param(s.k_hot_map->handle(), GP_end, 0);
        }
    }
}

void BC_Attention::configure_slot_extras
(
    int bsz,
    int q_len,
    int regime,
    c10::optional<at::Tensor> kvc,
    c10::optional<at::Tensor> dyn,
    c10::optional<at::Tensor> rel_st,
    c10::optional<at::Tensor> rel,
    c10::optional<at::Tensor> qsinks
)
{
    Slot& s = slot(bsz, q_len, regime);
    TORCH_CHECK(s.configured, "BC_Attention: configure_slot before configure_slot_extras");
    const int64_t R = bsz * q_len;
    const int64_t n_kv = num_kv_heads * head_dim;

    if (kv_conv)
    {
        // The projections keep writing s.kv; everything after the convolutions reads the conv output
        TORCH_CHECK(kvc, "BC_Attention: key / value convolutions need the kvc static");
        s.kvc = kvc.value();
        TORCH_CHECK(s.kvc.is_contiguous() && s.kvc.dtype() == at::kHalf && s.kvc.numel() == 2 * R * n_kv, "BC_Attention: bad kvc shape");
        at::Tensor kvc3 = s.kvc.view({2, R, n_kv});
        s.k4 = kvc3.select(0, 0).view({bsz, q_len, num_kv_heads, head_dim});
        s.v4 = kvc3.select(0, 1).view({bsz, q_len, num_kv_heads, head_dim});
        if (conv_k_dyn)
        {
            const int64_t taps = conv_k_dyn.value().size(0);
            TORCH_CHECK(dyn, "BC_Attention: dynamic convolutions need the dyn static");
            s.dyn = dyn.value();
            TORCH_CHECK(s.dyn.is_contiguous() && s.dyn.dtype() == at::kFloat && s.dyn.numel() == 2 * R * taps, "BC_Attention: bad dyn shape");
        }
    }
    if (per_query)
    {
        TORCH_CHECK(rel_st && qsinks, "BC_Attention: per-query terms need the rel_st and qsinks statics");
        s.rel_st = rel_st.value();
        s.rel = rel ? rel.value() : at::Tensor();
        s.qsinks = qsinks.value();
        const int64_t d_rel = rel_bank.size(0);
        TORCH_CHECK(s.rel_st.is_contiguous() && s.rel_st.dtype() == at::kHalf && s.rel_st.numel() == R * num_q_heads * d_rel &&
                    s.qsinks.is_contiguous() && s.qsinks.dtype() == at::kFloat && s.qsinks.numel() == R * num_q_heads,
                    "BC_Attention: bad per-query static shapes");
    }
    TORCH_CHECK(!qkv_has_rel || per_query, "BC_Attention: relative-state slices without per-query terms");
    if (qkv_has_rel)
    {
        // The bundle's relative-state slices write into this slot's static
        const at::Tensor& meta = qkv_meta.value();
        auto target = meta.accessor<int, 2>();
        at::Tensor ptrs = s.qkv_c_ptrs.cpu();
        auto p = ptrs.accessor<int64_t, 1>();
        for (int j = 0; j < (int) meta.size(1); ++j)
            if (target[0][j] == 4)
                p[j] = (int64_t) ((half*) s.rel_st.data_ptr() + target[1][j]);
        s.qkv_c_ptrs = ptrs.to(s.q.device());
    }
}

// Live split configuration from the current block-table bound (same formula as the python
// dispatch path, so the two produce identical numerics)
#define SPLIT_MIN_BLOCKS 1   // key blocks per split (was 4): short contexts get more CTAs
static inline void split_config(int bt_width, int page_size, int q_len, int block_n, int splits_cap,
                                int* num_splits, int* split_len)
{
    int bound = bt_width * page_size + q_len;
    *num_splits = MAX(1, MIN(splits_cap, CEIL_DIVIDE(bound, SPLIT_MIN_BLOCKS * block_n)));
    *split_len = CEIL_DIVIDE(CEIL_DIVIDE(bound, *num_splits), block_n) * block_n;
}

void BC_Attention::run_gr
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
)
{
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
    int R = bsz * q_len;
    // Separate key and value inputs: every projection on its own input. Three inputs stacked in one tensor
    // still go through the sliced bundle; otherwise only the q/gate pair can bundle
    const bool split_in = xk.has_value();
    const bool stacked_in = split_in && inputs_stacked(x, xk.value(), xv.value());
    bool use_mgemm = kv_ptrs_trellis.has_value() && (R <= 32 || !k_proj) && !split_in;
    TORCH_CHECK(use_mgemm || (k_proj && (v_proj || use_k_as_v)), "BC_Attention: no k/v projection path for this batch shape");

    at::Tensor xh_flat = xh.view({-1});
    at::Tensor x2 = x.view({R, hidden_size});
    at::Tensor x2k = split_in ? xk.value().view({R, hidden_size}) : x2;
    at::Tensor x2v = split_in ? xv.value().view({R, hidden_size}) : x2;

    // Padded hidden dim: stage the input through the zero-padded static; everything downstream
    // works at the padded width (the projections' actual K). An fp16 gate also stages: the
    // gate gemm is a captured cublas node with no patchable sites, so its input must be static
    const int hs = hidden_size_padded;
    TORCH_CHECK(!split_in || (hs == hidden_size && !g_weight && !qsa_dsa && k_proj && v_proj),
                "BC_Attention: separate inputs need unpadded, unstaged inputs and separate k/v projections");
    if (hs != hidden_size || g_weight || qsa_dsa)
    {
        at::Tensor xp2 = s.xp.narrow(0, 0, R);
        copy2d_gr(x2, xp2, graph);
        x2 = xp2;
    }

    // Q (and gate) projections into the static buffers
    at::Tensor xh_q = xh_flat.narrow(0, 0, (int64_t) R * hs).view({R, hs});
    bool use_qg_mgemm = gate_mode == 2 && qg_ptrs_trellis.has_value() && R <= 32;
    bool use_qkv = qkv_ptrs_trellis.has_value() && R <= 32 && (!split_in || stacked_in);
    if (use_qkv)
    {
        // Q, K, V (and a quantized full gate) as one sliced mgemm; the K/V section below is
        // skipped. The carrier only supplies the dtype and slice width. Stacked inputs: the three
        // slabs from the query input on, each source reading its own
        at::Tensor x3 = stacked_in ? x.as_strided({3, R, hs}, {(int64_t) R * hs, hs, 1}) : x2.view({1, R, hs});
        at::Tensor xh_b = xh_flat.narrow(0, 0, (int64_t) qkv_num_src * R * hs).view({qkv_num_src, R, hs});
        at::Tensor carrier = qkv_carrier.narrow(1, 0, R);
        exl3_mgemm_gr(x3, qkv_ptrs_trellis.value(), carrier, qkv_ptrs_suh.value(), xh_b, qkv_ptrs_svh.value(),
                      c10::nullopt, c10::nullopt, qkv_K, -1, qkv_mcg, qkv_mul1, -1, -1, 0, graph,
                      1, qkv_size_n, s.qkv_c_ptrs, qkv_n_stride, stacked_in ? qkv_had_src_in : qkv_had_src, qkv_num_src,
                      qkv_n_div);
        if (gate_mode == 2 && g_weight)
        {
            hgemm_gr(x2, g_weight.value(), s.g2, graph);
            if (active_lora && g_proj_fp16) g_proj_fp16->lora_gr(x2, s.g2, graph);
        }
        // Runtime LoRA deltas on the bundle's q (and quantized gate) output; k/v below
        if (active_lora)
        {
            if (gate_mode == 3)
                q_proj->lora_gr(x2, s.qg2, graph);
            else
                q_proj->lora_gr(x2, s.q2, graph);
            if (gate_mode == 2 && g_proj)
                g_proj->lora_gr(x2, s.g2, graph);
        }
        if (gate_mode == 3)
            deinterleave_qg_gr(s.qg2, s.q2, s.g2, head_dim, graph);
    }
    else if (gate_mode == 3)
    {
        exl3_gemm_gr(x2, q_proj->trellis, s.qg2, q_proj->suh, xh_q, q_proj->svh, -1, q_proj->mcg, q_proj->mul1, 0, graph);
        if (q_proj->bias)
            add_gr(s.qg2, q_proj->bias.value(), s.qg2, graph);
        if (active_lora) q_proj->lora_gr(x2, s.qg2, graph);
        deinterleave_qg_gr(s.qg2, s.q2, s.g2, head_dim, graph);
    }
    else if (use_qg_mgemm)
    {
        at::Tensor x3q = x2.view({1, R, hs});
        at::Tensor xh_qg = xh_flat.narrow(0, 0, (int64_t) 2 * R * hs).view({2, R, hs});
        exl3_mgemm_gr(x3q, qg_ptrs_trellis.value(), s.qg2, qg_ptrs_suh.value(), xh_qg, qg_ptrs_svh.value(),
                      c10::nullopt, c10::nullopt, qg_K, -1, qg_mcg, qg_mul1, -1, -1, 0, graph);
        if (active_lora)
        {
            q_proj->lora_gr(x2, s.q2, graph);
            if (g_proj)
                g_proj->lora_gr(x2, s.g2, graph);
        }
    }
    else
    {
        exl3_gemm_gr(x2, q_proj->trellis, s.q2, q_proj->suh, xh_q, q_proj->svh, -1, q_proj->mcg, q_proj->mul1, 0, graph);
        if (q_proj->bias)
            add_gr(s.q2, q_proj->bias.value(), s.q2, graph);
        if (active_lora) q_proj->lora_gr(x2, s.q2, graph);
        if (gate_mode == 1)
        {
            TORCH_CHECK(g_weight, "BC_Attention: headwise gate requires the fp16 gate weight");
            hgemm_gr(x2, g_weight.value(), s.g2, graph);
            if (active_lora && g_proj_fp16) g_proj_fp16->lora_gr(x2, s.g2, graph);
        }
        else if (gate_mode == 2)
        {
            if (g_weight)
            {
                // Unquantized gate: cublas gemm over the staged (static) input, output static,
                // weight static -- nothing to patch at replay (the LoRA nodes patch their
                // static operands)
                hgemm_gr(x2, g_weight.value(), s.g2, graph);
                if (active_lora && g_proj_fp16) g_proj_fp16->lora_gr(x2, s.g2, graph);
            }
            else
            {
                TORCH_CHECK(g_proj, "BC_Attention: full gate without fused qg needs a g projection");
                exl3_gemm_gr(x2, g_proj->trellis, s.g2, g_proj->suh, xh_q, g_proj->svh, -1, g_proj->mcg, g_proj->mul1, 0, graph);
                if (g_proj->bias)
                    add_gr(s.g2, g_proj->bias.value(), s.g2, graph);
                if (active_lora) g_proj->lora_gr(x2, s.g2, graph);
            }
        }
    }

    at::Tensor kv2 = s.kv.view({2, R, num_kv_heads * head_dim});
    if (use_qkv)
    {
        // K and V already written by the sliced bundle; only their runtime LoRA deltas remain
        // (stacked_in uses separate key/value inputs x2k / x2v)
        if (active_lora)
        {
            at::Tensor k2 = kv2.select(0, 0);
            at::Tensor v2 = kv2.select(0, 1);
            if (k_proj) k_proj->lora_gr(x2k, k2, graph);
            if (v_proj) v_proj->lora_gr(x2v, v2, graph);
        }
    }
    else if (split_in)
    {
        at::Tensor k2 = kv2.select(0, 0);
        at::Tensor v2 = kv2.select(0, 1);
        at::Tensor xh_k = xh_flat.narrow(0, 0, (int64_t) R * hs).view({R, hs});
        exl3_gemm_gr(x2k, k_proj->trellis, k2, k_proj->suh, xh_k, k_proj->svh, -1, k_proj->mcg, k_proj->mul1, 0, graph);
        if (k_proj->bias)
            add_gr(k2, k_proj->bias.value(), k2, graph);
        if (active_lora) k_proj->lora_gr(x2k, k2, graph);
        exl3_gemm_gr(x2v, v_proj->trellis, v2, v_proj->suh, xh_k, v_proj->svh, -1, v_proj->mcg, v_proj->mul1, 0, graph);
        if (v_proj->bias)
            add_gr(v2, v_proj->bias.value(), v2, graph);
        if (active_lora) v_proj->lora_gr(x2v, v2, graph);
    }
    else if (use_k_as_v)
    {
        // V shares the K projection output; copy it out before norm + RoPE modify K in place
        at::Tensor k2 = kv2.select(0, 0);
        at::Tensor xh_k = xh_flat.narrow(0, 0, (int64_t) R * hs).view({R, hs});
        exl3_gemm_gr(x2, k_proj->trellis, k2, k_proj->suh, xh_k, k_proj->svh, -1, k_proj->mcg, k_proj->mul1, 0, graph);
        if (k_proj->bias)
            add_gr(k2, k_proj->bias.value(), k2, graph);
        if (active_lora) k_proj->lora_gr(x2, k2, graph);
        at::Tensor v2 = kv2.select(0, 1);
        if (v_norm)
        {
            // Norm is per head: view (R, kvh * hd) as (R * kvh, hd)
            at::Tensor k2h = k2.view({R * num_kv_heads, head_dim});
            at::Tensor v2h = v2.view({R * num_kv_heads, head_dim});
            rms_norm_gr(k2h, v_norm_w, v2h, v_norm_eps, v_norm_constant_bias, v_norm_constant_scale, graph);
        }
        else
            exl3_gpu_memcpy_d2d_async(
                v2.data_ptr(), k2.data_ptr(),
                (size_t) R * num_kv_heads * head_dim * sizeof(half),
                stream
            );
    }
    else if (use_mgemm)
    {
        at::Tensor x3 = x2.view({1, R, hs});
        at::Tensor xh_kv = xh_flat.narrow(0, 0, (int64_t) 2 * R * hs).view({2, R, hs});
        exl3_mgemm_gr(x3, kv_ptrs_trellis.value(), kv2, kv_ptrs_suh.value(), xh_kv, kv_ptrs_svh.value(),
                      c10::nullopt, c10::nullopt, kv_K, -1, kv_mcg, kv_mul1, -1, -1, 0, graph);
        if (active_lora)
        {
            at::Tensor k2 = kv2.select(0, 0);
            at::Tensor v2 = kv2.select(0, 1);
            if (k_proj) k_proj->lora_gr(x2, k2, graph);
            if (v_proj) v_proj->lora_gr(x2, v2, graph);
        }
    }
    else
    {
        at::Tensor k2 = kv2.select(0, 0);
        at::Tensor v2 = kv2.select(0, 1);
        at::Tensor xh_k = xh_flat.narrow(0, 0, (int64_t) R * hs).view({R, hs});
        exl3_gemm_gr(x2, k_proj->trellis, k2, k_proj->suh, xh_k, k_proj->svh, -1, k_proj->mcg, k_proj->mul1, 0, graph);
        if (k_proj->bias)
            add_gr(k2, k_proj->bias.value(), k2, graph);
        if (active_lora) k_proj->lora_gr(x2, k2, graph);
        exl3_gemm_gr(x2, v_proj->trellis, v2, v_proj->suh, xh_k, v_proj->svh, -1, v_proj->mcg, v_proj->mul1, 0, graph);
        if (v_proj->bias)
            add_gr(v2, v_proj->bias.value(), v2, graph);
        if (active_lora) v_proj->lora_gr(x2, v2, graph);
    }

    // Per-query logit terms, from the query's input: the relative states (clipped and projected through the
    // bank below, with the other clips) and one sink logit per head
    if (per_query)
    {
        at::Tensor rel2 = s.rel_st.view({R, -1});
        if (!(use_qkv && qkv_has_rel))
            exl3_gemm_gr(x2, rel_proj->trellis, rel2, rel_proj->suh, xh_q, rel_proj->svh, -1, rel_proj->mcg, rel_proj->mul1, 0, graph);
        if (active_lora) rel_proj->lora_gr(x2, rel2, graph);
        at::Tensor qs2 = s.qsinks.view({R, num_q_heads});
        row_proj_gr(x2, sink_weight, sink_bias, qs2, graph);
    }

    // Key / value convolutions over the layer's conv tails, with per-token tap offsets projected from the
    // key and value inputs when dynamic. The regime is the conv mode
    if (kv_conv)
    {
        TORCH_CHECK(conv_state && conv_slots, "BC_Attention: key / value convolutions need the conv state and slots");
        const int n_kv = num_kv_heads * head_dim;
        const int K = (int) conv_k_weight.size(1);
        at::Tensor state = conv_state.value();
        at::Tensor kvc3 = s.kvc.view({2, bsz, q_len, n_kv});
        c10::optional<at::Tensor> dyn_k, dyn_v;
        if (conv_k_dyn)
        {
            at::Tensor d3 = s.dyn.view({2, R, conv_groups * K});
            at::Tensor dk = d3.select(0, 0), dv = d3.select(0, 1);
            row_proj_gr(x2k, conv_k_dyn.value(), c10::nullopt, dk, graph);
            row_proj_gr(x2v, conv_v_dyn.value(), c10::nullopt, dv, graph);
            dyn_k = dk.view({bsz, q_len, conv_groups, K});
            dyn_v = dv.view({bsz, q_len, conv_groups, K});
        }
        at::Tensor k_out = kvc3.select(0, 0), v_out = kvc3.select(0, 1);
        cuda_causal_conv1d_update_gr(kv2.select(0, 0).view({bsz, q_len, n_kv}), state, conv_slots, conv_k_weight, c10::nullopt,
                                     k_out, false, regime >= 1, graph, regime == 2, dyn_k, true, conv_k_offset);
        cuda_causal_conv1d_update_gr(kv2.select(0, 1).view({bsz, q_len, n_kv}), state, conv_slots, conv_v_weight, c10::nullopt,
                                     v_out, false, regime >= 1, graph, regime == 2, dyn_v, true, conv_v_offset);
    }

    if (v_norm && !use_k_as_v)
    {
        // Norm is per head: view (R, kvh * hd) as (R * kvh, hd)
        at::Tensor v2h = s.v4.view({R * num_kv_heads, head_dim});
        rms_norm_gr(v2h, v_norm_w, v2h, v_norm_eps, v_norm_constant_bias, v_norm_constant_scale, graph);
    }

    // Fused head norm + RoPE, in place on the statics. All position sources and inv_freq are
    // patched per call; the kernel branches on the pointers at runtime, so one graph covers the
    // scalar/positions/position_ids modes. NoPE modules (no inv_freq) skip RoPE and, when head
    // RMSNorm weights are present, run rms_norm_gr in place on q4 / k4 directly. Whether each
    // stage exists must be constant between capture and replay, so it keys on members alone
    TORCH_CHECK(inv_freq || !inv_freq_override, "BC_Attention: inv_freq override on a NoPE module");
    if (inv_freq)
    {
        c10::optional<at::Tensor> out_k4 = s.k4;
        const at::Tensor& ivf = inv_freq_override ? inv_freq_override.value() : inv_freq.value();
        rope_gr(s.q4, s.q4, s.k4, out_k4, ivf, (uint32_t) position, positions, position_ids, rope_style,
                attn_factor, q_norm, k_norm, norm_eps, norm_constant_bias, l4_scaling_beta,
                l4_scaling_original, rotate_dims, 0, graph);
    }
    else if (q_norm || k_norm)
    {
        // NoPE with head RMSNorm (e.g. Muse Glimmer 1.5 full-attention layers)
        if (q_norm)
        {
            at::Tensor q2h = s.q4.view({R * num_q_heads, head_dim});
            rms_norm_gr(q2h, q_norm, q2h, norm_eps, norm_constant_bias, 1.0f, graph);
        }
        if (k_norm)
        {
            at::Tensor k2h = s.k4.view({R * num_kv_heads, head_dim});
            rms_norm_gr(k2h, k_norm, k2h, norm_eps, norm_constant_bias, 1.0f, graph);
        }
    }

    // Head clips, in place on the statics, and the relative bias table: the clipped relative states through
    // the bank. The positions (log position scales) are patched per call
    const c10::optional<at::Tensor> no_pos;
    if (clip)
    {
        const bool q_log = clip_q_log_alpha != 0.0f, k_log = clip_k_log_alpha != 0.0f;
        TORCH_CHECK(!(q_log || k_log) || clip_positions, "BC_Attention: log position scales need the query positions");
        head_clip_gr(s.q4, clip_q_scale, q_log ? clip_positions : no_pos, c10::nullopt, s.q4,
                     clip_q_threshold, clip_q_log_alpha, clip_q_log_floor, graph);
        head_clip_gr(s.k4, clip_k_scale, k_log ? clip_positions : no_pos, c10::nullopt, s.k4,
                     clip_k_threshold, clip_k_log_alpha, clip_k_log_floor, graph);
    }
    if (per_query)
    {
        const bool r_log = rel_log_alpha != 0.0f;
        TORCH_CHECK(!r_log || clip_positions, "BC_Attention: log position scales need the query positions");
        at::Tensor rel3 = s.rel_st.view({R, num_q_heads, -1});
        head_clip_gr(rel3, rel_scale, r_log ? clip_positions : no_pos, c10::nullopt, rel3,
                     rel_threshold, rel_log_alpha, rel_log_floor, graph);
    }

    // Cache append (before attention: the split kernel counts the new tokens as part of the
    // sequence and reads them back from the cache)
    if (quant_cache)
    {
        quant_cache_paged_gr(s.k4, cache_k, cache_k_scales.value(), s.v4, cache_v, cache_v_scales.value(),
                             cache_seqlens, block_table, page_size, q_len, 0.0f, true, graph);
    }
    else
    {
        std::vector<void*> args =
        {
            (void*) s.k4.data_ptr(),
            (void*) s.v4.data_ptr(),
            (void*) cache_k.data_ptr(),
            (void*) cache_v.data_ptr(),
            (void*) block_table.data_ptr(),
            (void*) cache_seqlens.data_ptr(),
            (void*) (intptr_t) (int) block_table.size(1),
        };
        s.k_update->launch(s.upd_grid.x, s.upd_grid.y, s.upd_grid.z, args, stream);
        if (graph)
        {
            graph->record_param(s.k_update->handle(), GP_attn_block_table, 4);
            graph->record_param(s.k_update->handle(), GP_attn_seqlens, 5);
            graph->record_param(s.k_update->handle(), GP_attn_num_pages, 6, 4);
            graph->record_param(s.k_update->handle(), GP_end, 0);
        }
    }

    // QSA/DSA indexer planes (both regimes, so the selection has complete history once it
    // activates): DSAIndexer projects + LayerNorms k_idx directly into the paged plane;
    // QSAIndexer runs fused q/raw-key projection then _qsa_prep_kernel or the legacy 3-kernel path
    if (qsa && qsa_dsa)
    {
        hgemm_gr(x2, dsa_wk_w, s.qsa_kraw, graph);
        {
            void* kb = dsa_k_norm_b ? dsa_k_norm_b.value().data_ptr() : qsa_k_norm_w.data_ptr();
            std::vector<void*> args =
            {
                (void*) s.qsa_kraw.data_ptr(),
                (void*) qsa_k_norm_w.data_ptr(),
                kb,
                (void*) s.dsa_knorm.data_ptr(),
                (void*) (intptr_t) R,
            };
            s.k_dsa_k_norm->launch(R, 1, 1, args, stream);
        }
        {
            std::vector<void*> args =
            {
                (void*) s.dsa_knorm.data_ptr(),
                (void*) qsa_pool_plane.data_ptr(),
                (void*) block_table.data_ptr(),
                (void*) cache_seqlens.data_ptr(),
                (void*) (intptr_t) (int) block_table.size(1),
                (void*) (intptr_t) q_len,
            };
            s.k_qsa_raw_append->launch(R, 1, 1, args, stream);
            if (graph)
            {
                graph->record_param(s.k_qsa_raw_append->handle(), GP_attn_block_table, 2);
                graph->record_param(s.k_qsa_raw_append->handle(), GP_attn_seqlens, 3);
                graph->record_param(s.k_qsa_raw_append->handle(), GP_attn_num_pages, 4, 4);
                graph->record_param(s.k_qsa_raw_append->handle(), GP_end, 0);
            }
        }
    }
    else if (qsa)
    {
        if (!(use_qkv && qkv_has_qsa))
        {
            exl3_gemm_gr(x2, qsa_qk_proj->trellis, s.qsa_qk, qsa_qk_proj->suh,
                         xh_flat.narrow(0, 0, (int64_t) R * hs).view({R, hs}),
                         qsa_qk_proj->svh, -1, qsa_qk_proj->mcg, qsa_qk_proj->mul1, 0, graph);
        }
        if (active_lora) qsa_qk_proj->lora_gr(x2, s.qsa_qk, graph);
        if (s.qsa_fused_prep)
        {
            const at::Tensor& ivf = inv_freq_override ? inv_freq_override.value() : inv_freq.value();
            std::vector<void*> args =
            {
                (void*) s.qsa_qk.data_ptr(),
                (void*) qsa_q_norm_w.data_ptr(),
                (void*) qsa_k_norm_w.data_ptr(),
                (void*) s.qsa_q.data_ptr(),
                (void*) qsa_raw_plane.data_ptr(),
                (void*) qsa_pool_plane.data_ptr(),
                (void*) ivf.data_ptr(),
                (void*) block_table.data_ptr(),
                (void*) cache_seqlens.data_ptr(),
                (void*) (intptr_t) (int) block_table.size(1),
            };
            s.k_qsa_stage->launch(bsz, s.qsa_prep_gy, 1, args, stream);
            if (graph)
            {
                graph->record_param(s.k_qsa_stage->handle(), GP_rope_inv_freq, 6);
                graph->record_param(s.k_qsa_stage->handle(), GP_attn_block_table, 7);
                graph->record_param(s.k_qsa_stage->handle(), GP_attn_seqlens, 8);
                graph->record_param(s.k_qsa_stage->handle(), GP_attn_num_pages, 9, 4);
                graph->record_param(s.k_qsa_stage->handle(), GP_end, 0);
            }
        }
        else
        {
            {
                std::vector<void*> args =
                {
                    (void*) s.qsa_qk.data_ptr(),
                    (void*) qsa_q_norm_w.data_ptr(),
                    (void*) s.qsa_q.data_ptr(),
                    (void*) s.qsa_kraw.data_ptr(),
                    (void*) (intptr_t) R,
                };
                s.k_qsa_stage->launch(R, qsa_n_heads + 1, 1, args, stream);
            }
            {
                std::vector<void*> args =
                {
                    (void*) s.qsa_kraw.data_ptr(),
                    (void*) qsa_raw_plane.data_ptr(),
                    (void*) block_table.data_ptr(),
                    (void*) cache_seqlens.data_ptr(),
                    (void*) (intptr_t) (int) block_table.size(1),
                    (void*) (intptr_t) q_len,
                };
                s.k_qsa_raw_append->launch(R, 1, 1, args, stream);
                if (graph)
                {
                    graph->record_param(s.k_qsa_raw_append->handle(), GP_attn_block_table, 2);
                    graph->record_param(s.k_qsa_raw_append->handle(), GP_attn_seqlens, 3);
                    graph->record_param(s.k_qsa_raw_append->handle(), GP_attn_num_pages, 4, 4);
                    graph->record_param(s.k_qsa_raw_append->handle(), GP_end, 0);
                }
            }
            {
                std::vector<void*> args =
                {
                    (void*) qsa_raw_plane.data_ptr(),
                    (void*) qsa_pool_plane.data_ptr(),
                    (void*) qsa_k_norm_w.data_ptr(),
                    inv_freq ? (void*) inv_freq.value().data_ptr() : (void*) s.qsa_kraw.data_ptr(),
                    (void*) block_table.data_ptr(),
                    (void*) cache_seqlens.data_ptr(),
                    (void*) (intptr_t) (int) block_table.size(1),
                    (void*) (intptr_t) q_len,
                };
                // grid height = compiled MAXPOOLS = q_len / P + 1
                s.k_qsa_pool_update->launch(bsz, q_len / qsa_cr + 1, 1, args, stream);
                if (graph)
                {
                    graph->record_param(s.k_qsa_pool_update->handle(), GP_attn_block_table, 4);
                    graph->record_param(s.k_qsa_pool_update->handle(), GP_attn_seqlens, 5);
                    graph->record_param(s.k_qsa_pool_update->handle(), GP_attn_num_pages, 6, 4);
                    graph->record_param(s.k_qsa_pool_update->handle(), GP_end, 0);
                }
            }
        }
    }

    if (qsa && regime == 1)
    {
        // Sparse regime (single-job or batched MULTIROW): derive per-job [q_pos0, T_pool] when
        // batched, rope the indexer queries (unless already roped by _qsa_prep_kernel), score
        // the pooled plane (uniform head weights), select top-k blocks, expand to token indices
        // plus each query's tail block, and gather-attend. Causality lives entirely in selection
        const bool multirow = bsz > 1;
        int64_t t_scan = t_total / qsa_cr;
        int* arr_pos = nullptr;
        int* arr_bound = nullptr;
        c10::optional<at::Tensor> arr_bound_t;
        if (multirow)
        {
            dsa_seq_state_gr(cache_seqlens, s.qsa_arr, bsz, q_len, graph, qsa_cr);
            arr_pos = (int*) s.qsa_arr.data_ptr();
            arr_bound = arr_pos + (int) s.qsa_arr.size(1);
            arr_bound_t = s.qsa_arr.select(0, 1).narrow(0, 0, bsz);
        }
        if (qsa_dsa)
        {
            void* qb = dsa_q_in_norm_b ? dsa_q_in_norm_b.value().data_ptr() : dsa_q_in_norm_w.data_ptr();
            std::vector<void*> args =
            {
                (void*) x2.data_ptr(),
                (void*) dsa_q_in_norm_w.data_ptr(),
                qb,
                (void*) s.dsa_qin.data_ptr(),
                (void*) (intptr_t) R,
            };
            s.k_dsa_q_norm->launch(R, 1, 1, args, stream);
            hgemm_gr(s.dsa_qin, dsa_wq_w, s.qsa_q.view({R, qsa_n_heads * qsa_head_dim}), graph);
            hgemm_gr(x2, dsa_weights_w, s.qsa_wts, graph);
        }
        if (!s.qsa_fused_prep && inv_freq)
        {
            c10::optional<at::Tensor> no_k = {};
            c10::optional<at::Tensor> no_ko = {};
            c10::optional<at::Tensor> no_n = {};
            c10::optional<at::Tensor> no_pids = {};
            const at::Tensor& ivf = inv_freq_override ? inv_freq_override.value() : inv_freq.value();
            if (multirow)
            {
                c10::optional<at::Tensor> seq_pos = cache_seqlens;
                rope_gr(s.qsa_q4, s.qsa_q4, no_k, no_ko, ivf, 0u, seq_pos,
                        no_pids, rope_style, attn_factor, no_n, no_n, norm_eps, 0.0f, 0.0f,
                        0, rotate_dims, 0, graph);
            }
            else
            {
                rope_gr(s.qsa_q4, s.qsa_q4, no_k, no_ko, ivf, (uint32_t) position, positions,
                        position_ids, rope_style, attn_factor, no_n, no_n, norm_eps, 0.0f, 0.0f,
                        0, rotate_dims, 0, graph);
            }
        }
        const bool dyn_scores = !s.qsa_scores.defined();
        TORCH_CHECK(!dyn_scores || qsa_scores_override.has_value(),
                    "BC_Attention: dynamic QSA slot requires qsa_scores tensor");
        const at::Tensor& scores_buf = dyn_scores ? qsa_scores_override.value() : s.qsa_scores;
        const int s_stride = (int) scores_buf.size(1);
        if (dyn_scores)
        {
            TORCH_CHECK(scores_buf.dim() == 2 && scores_buf.size(0) >= R && scores_buf.is_contiguous() &&
                        s_stride % 128 == 0 && s_stride >= t_scan && ((uintptr_t) scores_buf.data_ptr()) % 16 == 0,
                        "BC_Attention: dynamic qsa_scores must be contiguous, 16B aligned, width multiple of 128 >= t_scan");
        }
        {
            std::vector<void*> args =
            {
                (void*) s.qsa_q.data_ptr(),
                (void*) s.qsa_wts.data_ptr(),
                (void*) qsa_pool_plane.data_ptr(),
                (void*) scores_buf.data_ptr(),
                multirow ? (void*) arr_bound : (void*) (uintptr_t) (uint32_t) (int) t_scan,
                (void*) (uintptr_t) (uint32_t) R,
                multirow ? (void*) arr_pos : (void*) (uintptr_t) (uint32_t) (int) position,
                multirow ? (void*) arr_bound : (void*) (uintptr_t) (uint32_t) (int) t_scan,
                (void*) block_table.data_ptr(),
                (void*) (uintptr_t) (uint32_t) (multirow ? (int) block_table.size(1) : 0),
                (void*) (uintptr_t) (uint32_t) s_stride,
            };
            s.k_qsa_fewq->launch(R, s.qsa_fewq_gy, 1, args, stream);
            if (graph)
            {
                if (dyn_scores)
                    graph->record_param(s.k_qsa_fewq->handle(), GP_dsa_scores, 3);
                if (!multirow)
                {
                    graph->record_param(s.k_qsa_fewq->handle(), GP_dsa_T, 4, 4);
                    graph->record_param(s.k_qsa_fewq->handle(), GP_dsa_qpos, 6, 4);
                    graph->record_param(s.k_qsa_fewq->handle(), GP_dsa_bound_max, 7, 4);
                }
                graph->record_param(s.k_qsa_fewq->handle(), GP_attn_block_table, 8);
                if (multirow)
                    graph->record_param(s.k_qsa_fewq->handle(), GP_attn_num_pages, 9, 4);
                if (dyn_scores)
                    graph->record_param(s.k_qsa_fewq->handle(), GP_dsa_stride, 10, 4);
                graph->record_param(s.k_qsa_fewq->handle(), GP_end, 0);
            }
        }
        // Batched: per-job pool bound rides as a device pointer (t_seq = q_len), so no scan-width
        // patch is needed. Single-row: dynamic scores and eager calls narrow to [0, t_scan) (capture
        // passes s.qsa_scores_cap as split_t_hint so the split top-k kernel is still chosen for large
        // caches without ever reading past t_scan); static graphs scan the full -inf-initialized buffer
        const at::Tensor qsa_scores_view = multirow
            ? scores_buf
            : ((graph && !dyn_scores) ? scores_buf : scores_buf.narrow(1, 0, t_scan));
        if (!graph && !multirow)
            dsa_topk_prepare_cap(scores_buf.device().index(), s.qsa_scores_cap, (int) s.qsa_pool_idx.size(1));
        if (multirow)
            dsa_topk_gr(qsa_scores_view, s.qsa_pool_idx, qsa_topk, graph, arr_bound_t, q_len, 0, dyn_scores);
        else
            dsa_topk_gr(qsa_scores_view, s.qsa_pool_idx, qsa_topk, graph, {}, 0,
                        graph ? s.qsa_scores_cap : 0, dyn_scores);
        if (s.k_qsa_expand)
        {
            std::vector<void*> args =
            {
                (void*) s.qsa_pool_idx.data_ptr(),
                (void*) s.qsa_indices.data_ptr(),
                multirow ? (void*) arr_pos : (void*) (uintptr_t) (uint32_t) (int) position,
            };
            int k_pad = (int) s.qsa_indices.size(1);
            s.k_qsa_expand->launch(R, CEIL_DIVIDE(k_pad, 256), 1, args, stream);
            if (graph && !multirow)
            {
                graph->record_param(s.k_qsa_expand->handle(), GP_dsa_qpos, 2, 4);
                graph->record_param(s.k_qsa_expand->handle(), GP_end, 0);
            }
        }
        if (hot)
            hot_stages(s, cache_seqlens, block_table, (void*) s.qsa_pool_idx.data_ptr(), stream, graph);
        {
            // Single-job passes num_pages_per_seq 0 (all rows read block-table row 0); batched
            // passes the live block-table stride so row r selects job (r / SEQ)'s block-table row
            void* att_bt = hot ? hot_vbt.data_ptr() : block_table.data_ptr();
            int att_stride = !multirow ? 0 : hot ? (int) hot_vbt.size(1) : (int) block_table.size(1);
            void* att_ks = quant_cache ? (hot ? hot_k_scales.value().data_ptr() : cache_k_scales.value().data_ptr()) : s.q.data_ptr();
            void* att_vs = quant_cache ? (hot ? hot_v_scales.value().data_ptr() : cache_v_scales.value().data_ptr()) : s.q.data_ptr();
            std::vector<void*> args =
            {
                (void*) s.q.data_ptr(),
                hot ? hot_k.data_ptr() : cache_k.data_ptr(),
                hot ? hot_v.data_ptr() : cache_v.data_ptr(),
                att_bt,
                (void*) s.qsa_indices.data_ptr(),
                (void*) s.partial_o.data_ptr(),
                (void*) s.partial_ml.data_ptr(),
                (void*) (intptr_t) (int) s.qsa_indices.size(1),
                (void*) (intptr_t) att_stride,
                (void*) (intptr_t) s.qsa_splits,
                (void*) (intptr_t) s.qsa_split_len,
                // Packed K/V pages: group scales + H32 (dead args for fp16 caches)
                att_ks,
                att_vs,
                (void*) h32.data_ptr(),
            };
            s.k_qsa_split->launch(s.qsa_programs, s.qsa_splits, 1, args, stream);
            if (graph && !hot)
            {
                graph->record_param(s.k_qsa_split->handle(), GP_attn_block_table, 3);
                if (multirow)
                    graph->record_param(s.k_qsa_split->handle(), GP_attn_num_pages, 8, 4);
                graph->record_param(s.k_qsa_split->handle(), GP_end, 0);
            }
        }
        {
            std::vector<void*> args =
            {
                (void*) s.partial_o.data_ptr(),
                (void*) s.partial_ml.data_ptr(),
                (void*) s.o.data_ptr(),
                (void*) h32.data_ptr(),
                (void*) (intptr_t) s.qsa_splits,
                (void*) s.q.data_ptr(),  // sinks: dead arg, HAS_SINKS = false
            };
            // Full output gate (gate_mode 2/3) is fused directly into k_qsa_combine
            if (gate_mode == 2 || gate_mode == 3)
                args.push_back((void*) s.g2.data_ptr());
            s.k_qsa_combine->launch(s.qsa_programs, s.k_qsa_combine->grid_y, 1, args, stream);
        }
    }
    else
    {

    // Flash-decoding split kernel + combine, with the split configuration derived from the
    // current block-table bound per call. An offloaded layer faults the active blocks into the
    // VRAM hot pool and reads them through hot_vbt (static stride), keeping the same split geometry
    if (hot)
        hot_stages(s, cache_seqlens, block_table, hot_state.data_ptr(), stream, graph);
    void* scales_k = quant_cache ? (hot ? hot_k_scales.value().data_ptr() : cache_k_scales.value().data_ptr()) : s.q.data_ptr();
    void* scales_v = quant_cache ? (hot ? hot_v_scales.value().data_ptr() : cache_v_scales.value().data_ptr()) : s.q.data_ptr();
    int num_splits, split_len;
    split_config((int) block_table.size(1), page_size, q_len, s.block_n, s.splits_cap, &num_splits, &split_len);
    {
        std::vector<void*> args =
        {
            (void*) s.q.data_ptr(),
            hot ? hot_k.data_ptr() : cache_k.data_ptr(),
            hot ? hot_v.data_ptr() : cache_v.data_ptr(),
            hot ? hot_vbt.data_ptr() : block_table.data_ptr(),
            (void*) cache_seqlens.data_ptr(),
            (void*) s.o.data_ptr(),
            (void*) s.partial_o.data_ptr(),
            (void*) s.partial_ml.data_ptr(),
            scales_k,
            scales_v,
            (void*) h32.data_ptr(),
            (void*) (intptr_t) split_len,
            (void*) (intptr_t) (hot ? (int) hot_vbt.size(1) : (int) block_table.size(1)),
            (void*) (intptr_t) num_splits,
            (void*) s.q.data_ptr(),  // sinks: dead arg, slots compile with HAS_SINKS = false
        };
        // Tree-masked dense slot (regime == 3): tree_mask and pos_offsets follow sinks
        if (regime == 3)
        {
            args.push_back((void*) tree_mask.value().data_ptr());
            args.push_back((void*) pos_offsets.value().data_ptr());
        }
        // Per-query kernels take the clipped relative states and reversed fp16 bank
        else if (per_query)
        {
            args.push_back((void*) s.rel_st.data_ptr());
            args.push_back((void*) rel_bank.data_ptr());
        }
        // Launched at the split cap so the captured grid never changes; splits at or above the
        // live count exit without storing
        s.k_split->launch(s.programs, s.splits_cap, 1, args, stream);
        if (graph)
        {
            if (!hot)
                graph->record_param(s.k_split->handle(), GP_attn_block_table, 3);
            graph->record_param(s.k_split->handle(), GP_attn_seqlens, 4);
            graph->record_param(s.k_split->handle(), GP_attn_split_len, 11, 4);
            if (!hot)
                graph->record_param(s.k_split->handle(), GP_attn_num_pages, 12, 4);
            graph->record_param(s.k_split->handle(), GP_attn_num_splits, 13, 4);
            if (regime == 3)
            {
                graph->record_param(s.k_split->handle(), GP_attn_tree_mask, 15);
                graph->record_param(s.k_split->handle(), GP_attn_pos_offsets, 16);
            }
            graph->record_param(s.k_split->handle(), GP_end, 0);
        }
    }
    {
        std::vector<void*> args =
        {
            (void*) s.partial_o.data_ptr(),
            (void*) s.partial_ml.data_ptr(),
            (void*) s.o.data_ptr(),
            (void*) h32.data_ptr(),
            (void*) (intptr_t) num_splits,
            // Static sink pointer when the module has learned sinks or sinks per query (combine
            // compiled with HAS_SINKS), dead arg otherwise
            per_query ? (void*) s.qsinks.data_ptr() : sinks ? (void*) sinks.value().data_ptr() : (void*) s.q.data_ptr(),
        };
        // Full output gate (gate_mode 2/3) and per-query combine take the gate logits directly
        if (per_query || gate_mode == 2 || gate_mode == 3)
            args.push_back((gate_mode == 2 || gate_mode == 3) ? (void*) s.g2.data_ptr() : (void*) s.q.data_ptr());
        s.k_combine->launch(s.programs, s.k_combine->grid_y, 1, args, stream);
        if (graph)
        {
            graph->record_param(s.k_combine->handle(), GP_attn_num_splits, 4, 4);
            graph->record_param(s.k_combine->handle(), GP_end, 0);
        }
    }

    }   // regime == 0

    // Output gate (full gates 2/3 are fused into k_combine / k_qsa_combine above)
    if (gate_mode == 1)
    {
        // Headwise: one gate value per head, broadcast across head_dim
        at::Tensor g3 = s.g2.view({bsz, q_len, num_q_heads});
        if (gate_softplus)
            mul_softplus_broadcast__gr(s.o4, g3, graph);
        else
            mul_sigmoid_broadcast__gr(s.o4, g3, graph);
    }

    // Output projection. With a padded hidden dim the GEMM writes the padded static (N of the
    // quantized o_proj), bias included, and the exact-width columns are copied out to y
    at::Tensor y2 = y.view({R, hidden_size});
    at::Tensor c2 = y2;
    if (hs != hidden_size)
        c2 = s.yp.narrow(0, 0, R);
    at::Tensor xh_o = xh_flat.narrow(0, 0, (int64_t) R * num_q_heads * v_head_dim).view({R, num_q_heads * v_head_dim});
    exl3_gemm_gr(s.o2, o_proj->trellis, c2, o_proj->suh, xh_o, o_proj->svh, -1, o_proj->mcg, o_proj->mul1, 0, graph);
    if (o_proj->bias)
        add_gr(c2, o_proj->bias.value(), c2, graph);
    if (active_lora) o_proj->lora_gr(s.o2, c2, graph);
    if (hs != hidden_size)
        copy2d_gr(c2, y2, graph);
}

void BC_Attention::run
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
    bool use_lora,
    const c10::optional<at::Tensor>& qsa_scores,
    const c10::optional<at::Tensor>& tree_mask,
    const c10::optional<at::Tensor>& pos_offsets
)
{
    py::gil_scoped_release release;
    Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const auto& sp = slots[slot_idx(bsz, q_len, regime)];
    TORCH_CHECK(sp && sp->configured, "BC_Attention: slot not configured");
    Slot& s = *sp;
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "BC_Attention: x and y must be contiguous");
    TORCH_CHECK(regime == 0 || qsa || kv_conv || regime == 2 || regime == 3, "BC_Attention: regime without a QSA indexer or convolutions");
    TORCH_CHECK(regime != 3 || (tree_mask.has_value() && pos_offsets.has_value() &&
                tree_mask.value().is_contiguous() && pos_offsets.value().is_contiguous()),
                "BC_Attention: regime 3 requires contiguous tree_mask and pos_offsets");
    TORCH_CHECK(!hot || bsz <= hot_vbt.size(0), "BC_Attention: batch exceeds hot block table rows");
    TORCH_CHECK(xk.has_value() == xv.has_value() && (!xk || (xk.value().is_contiguous() && xv.value().is_contiguous())),
                "BC_Attention: xk and xv come together, contiguous");
    // The captured graph holds the projections of one input form
    const int in_form = !xk ? 0 : (inputs_stacked(x, xk.value(), xv.value()) ? 2 : 1);
    TORCH_CHECK(s.in_form < 0 || s.in_form == in_form, "BC_Attention: input form changed between runs of a slot");
    s.in_form = in_form;

    // Separate graphs for LoRA-off (index 0) and LoRA-on (index 1, lazy) so toggling use_lora
    // per forward pass (e.g. SoloSpec draft/verify) never invalidates or re-captures graphs
    const bool active_lora = use_lora && any_lora();
    const int gi = active_lora ? 1 : 0;
    if (!s.graph[gi])
    {
        s.graph[gi] = std::make_unique<Graph>();
        s.runs[gi] = 0;
    }
    Graph* g = s.graph[gi].get();

    // A runtime LoRA attached or detached since capture changes graph[1]'s node list: drop and
    // re-record it below (graph[0] has no LoRA nodes so stays warm across attach/detach)
    if (active_lora && g->refresh()) s.runs[gi] = 0;

    // First run per slot executes eagerly (GEMM autotune, kernel warmup); the second run is
    // captured, then launched below like every later run, with only the I/O pointers patched.
    // A disabled graph runs the same C++ path eagerly every time
    if (s.runs[gi] == 0 || g->disabled)
    {
        run_gr(bsz, q_len, s, x, y, cache_seqlens, block_table, position, positions, position_ids, inv_freq_override, regime, t_total,
               xk, xv, conv_state, conv_slots, clip_positions, qsa_scores, active_lora, tree_mask, pos_offsets, nullptr);
        s.runs[gi] = 1;
        return;
    }

    if (!g->ready)
    {
        GraphCapture capture(*g);
        run_gr(bsz, q_len, s, x, y, cache_seqlens, block_table, position, positions, position_ids, inv_freq_override, regime, t_total,
               xk, xv, conv_state, conv_slots, clip_positions, qsa_scores, active_lora, tree_mask, pos_offsets, g);
        capture.finish();
        s.runs[gi] = 2;
    }

    int R = bsz * q_len;
    const bool split_in = xk.has_value();
    const bool stacked_in = split_in && inputs_stacked(x, xk.value(), xv.value());
    bool use_mgemm = kv_ptrs_trellis.has_value() && (R <= 32 || !k_proj) && !split_in;
    bool use_qg_mgemm = gate_mode == 2 && qg_ptrs_trellis.has_value() && R <= 32;

    std::vector<PPTR> params;
    params.reserve(48);

    // Padded hidden dim or fp16 gate: x feeds the staging copy at the head of the graph and the
    // projections read the (static) buffer; otherwise the projections read x directly
    bool padded = hidden_size_padded != hidden_size;
    bool staged = padded || g_weight.has_value() || qsa_dsa;
    void* xptr = staged ? s.xp.data_ptr() : (void*) x.data_ptr();
    if (staged)
        params.emplace_back(GP_copy2d_src, (void*) x.data_ptr());

    bool use_qkv = qkv_ptrs_trellis.has_value() && R <= 32 && (!split_in || stacked_in);
    // (separate inputs are never staged)
    void* xkptr = split_in ? (void*) xk.value().data_ptr() : xptr;
    void* xvptr = split_in ? (void*) xv.value().data_ptr() : xptr;

    // Runtime LoRA nodes follow each projection in run_gr; their sites are patched in the same
    // order (static intermediates included, to keep the site walk aligned). Output pointers are
    // only read when the corresponding projection carries an adapter (zero work on the non-LoRA path)
    auto q_out_ptr = [&]() -> void* { return gate_mode == 3 ? s.qg2.data_ptr() : s.q2.data_ptr(); };
    auto g_out_ptr = [&]() -> void* { return s.g2.data_ptr(); };
    auto k_out_ptr = [&]() -> void* { return s.kv.data_ptr(); };
    auto v_out_ptr = [&]() -> void* { return (void*) ((char*) s.kv.data_ptr() + s.kv.nbytes() / 2); };

    // Q / gate projections (an fp16 gate is a cublas node with no patchable sites)
    if (use_qkv)
    {
        params.emplace_back(GP_mgemm_A, xptr);   // one sliced mgemm covers q, k, v (and a quantized gate)
        if (active_lora)
        {
            if (gate_mode == 2 && g_weight && g_proj_fp16 && g_proj_fp16->has_lora())
                g_proj_fp16->lora_args(params, xptr, g_out_ptr());
            if (q_proj->has_lora())
                q_proj->lora_args(params, xptr, q_out_ptr());
            if (gate_mode == 2 && g_proj && g_proj->has_lora())
                g_proj->lora_args(params, xptr, g_out_ptr());
        }
    }
    else if (use_qg_mgemm)
    {
        params.emplace_back(GP_mgemm_A, xptr);
        if (active_lora)
        {
            if (q_proj->has_lora())
                q_proj->lora_args(params, xptr, q_out_ptr());
            if (g_proj && g_proj->has_lora())
                g_proj->lora_args(params, xptr, g_out_ptr());
        }
    }
    else
    {
        params.emplace_back(GP_gemm_A, xptr);
        if (active_lora && q_proj->has_lora())
            q_proj->lora_args(params, xptr, q_out_ptr());
        if (gate_mode == 2 && !g_weight)
        {
            params.emplace_back(GP_gemm_A, xptr);
            if (active_lora && g_proj->has_lora())
                g_proj->lora_args(params, xptr, g_out_ptr());
        }
        else if (active_lora && (gate_mode == 1 || gate_mode == 2) && g_proj_fp16 && g_proj_fp16->has_lora())
            g_proj_fp16->lora_args(params, xptr, g_out_ptr());
    }

    // K/V projections
    if (use_qkv)
    {
        // written by the bundle above (stacked_in uses separate key/value inputs xkptr / xvptr)
        if (active_lora)
        {
            if (k_proj && k_proj->has_lora()) k_proj->lora_args(params, xkptr, k_out_ptr());
            if (v_proj && v_proj->has_lora()) v_proj->lora_args(params, xvptr, v_out_ptr());
        }
    }
    else if (split_in)
    {
        params.emplace_back(GP_gemm_A, xkptr);
        if (active_lora && k_proj->has_lora()) k_proj->lora_args(params, xkptr, k_out_ptr());
        params.emplace_back(GP_gemm_A, xvptr);
        if (active_lora && v_proj->has_lora()) v_proj->lora_args(params, xvptr, v_out_ptr());
    }
    else if (use_k_as_v)
    {
        params.emplace_back(GP_gemm_A, xptr);
        if (active_lora && k_proj->has_lora()) k_proj->lora_args(params, xptr, k_out_ptr());
    }
    else if (use_mgemm)
    {
        params.emplace_back(GP_mgemm_A, xptr);
        if (active_lora)
        {
            if (k_proj && k_proj->has_lora()) k_proj->lora_args(params, xptr, k_out_ptr());
            if (v_proj && v_proj->has_lora()) v_proj->lora_args(params, xptr, v_out_ptr());
        }
    }
    else
    {
        params.emplace_back(GP_gemm_A, xptr);
        if (active_lora && k_proj->has_lora()) k_proj->lora_args(params, xptr, k_out_ptr());
        params.emplace_back(GP_gemm_A, xptr);
        if (active_lora && v_proj->has_lora()) v_proj->lora_args(params, xptr, v_out_ptr());
    }

    // Per-query terms: relative-state projection and sink logits, both from the query input
    if (per_query)
    {
        if (!(use_qkv && qkv_has_rel))
            params.emplace_back(GP_gemm_A, xptr);
        if (active_lora && rel_proj->has_lora())
            rel_proj->lora_args(params, xptr, s.rel_st.data_ptr());
        params.emplace_back(GP_row_proj_x, xptr);
    }

    // Key / value convolutions: tap projections from the key and value inputs, then the two convolutions
    // over this call's conv state and slots
    if (kv_conv)
    {
        if (conv_k_dyn)
        {
            params.emplace_back(GP_row_proj_x, xkptr);
            params.emplace_back(GP_row_proj_x, xvptr);
        }
        for (int i = 0; i < 2; ++i)
        {
            params.emplace_back(GP_conv1d_state, (void*) conv_state.value().data_ptr());
            params.emplace_back(GP_conv1d_slots, (void*) conv_slots.value().data_ptr());
        }
    }

    // RoPE: which position source is active is a runtime branch in the kernel, so nulls are
    // patched like any other value. NoPE graphs contain no rope node
    if (inv_freq)
    {
        const at::Tensor& ivf = inv_freq_override ? inv_freq_override.value() : inv_freq.value();
        int pid_stride = (position_ids && position_ids.value().dim() == 3) ? rotate_dims : 1;
        params.emplace_back(GP_rope_inv_freq, (void*) ivf.data_ptr());
        params.emplace_back(GP_rope_position, (void*) (uintptr_t) (uint32_t) position);
        params.emplace_back(GP_rope_positions, positions ? (void*) positions.value().data_ptr() : nullptr);
        params.emplace_back(GP_rope_position_ids, position_ids ? (void*) position_ids.value().data_ptr() : nullptr);
        params.emplace_back(GP_rope_pid_stride, (void*) (uintptr_t) pid_stride);
    }

    // Clips: query positions for the log position scales (null where a clip has none)
    void* cpos = clip_positions ? (void*) clip_positions.value().data_ptr() : nullptr;
    if (clip)
    {
        params.emplace_back(GP_head_clip_positions, clip_q_log_alpha != 0.0f ? cpos : nullptr);
        params.emplace_back(GP_head_clip_positions, clip_k_log_alpha != 0.0f ? cpos : nullptr);
    }
    if (per_query)
        params.emplace_back(GP_head_clip_positions, rel_log_alpha != 0.0f ? cpos : nullptr);

    // Cache append and attention: the block-table geometry and split configuration are runtime
    // kernel arguments, patched per call like the pointers, so context growth never recaptures
    int bt_width = (int) block_table.size(1);
    if (quant_cache)
    {
        params.emplace_back(GP_qcache_seqlens, (void*) cache_seqlens.data_ptr());
        params.emplace_back(GP_qcache_block_table, (void*) block_table.data_ptr());
        params.emplace_back(GP_qcache_blocks_per_seq, (void*) (uintptr_t) bt_width);
    }
    else
    {
        params.emplace_back(GP_attn_block_table, (void*) block_table.data_ptr());
        params.emplace_back(GP_attn_seqlens, (void*) cache_seqlens.data_ptr());
        params.emplace_back(GP_attn_num_pages, (void*) (uintptr_t) bt_width);
    }

    // QSA/DSA plane stages
    if (qsa && qsa_dsa)
    {
        params.emplace_back(GP_attn_block_table, (void*) block_table.data_ptr());
        params.emplace_back(GP_attn_seqlens, (void*) cache_seqlens.data_ptr());
        params.emplace_back(GP_attn_num_pages, (void*) (uintptr_t) bt_width);
    }
    else if (qsa)
    {
        if (!(use_qkv && qkv_has_qsa))
            params.emplace_back(GP_gemm_A, xptr);
        if (active_lora && qsa_qk_proj->has_lora())
            qsa_qk_proj->lora_args(params, xptr, s.qsa_qk.data_ptr());
        if (s.qsa_fused_prep)
        {
            const at::Tensor& ivf = inv_freq_override ? inv_freq_override.value() : inv_freq.value();
            params.emplace_back(GP_rope_inv_freq, (void*) ivf.data_ptr());
            params.emplace_back(GP_attn_block_table, (void*) block_table.data_ptr());
            params.emplace_back(GP_attn_seqlens, (void*) cache_seqlens.data_ptr());
            params.emplace_back(GP_attn_num_pages, (void*) (uintptr_t) bt_width);
        }
        else
        {
            params.emplace_back(GP_attn_block_table, (void*) block_table.data_ptr());
            params.emplace_back(GP_attn_seqlens, (void*) cache_seqlens.data_ptr());
            params.emplace_back(GP_attn_num_pages, (void*) (uintptr_t) bt_width);
            params.emplace_back(GP_attn_block_table, (void*) block_table.data_ptr());
            params.emplace_back(GP_attn_seqlens, (void*) cache_seqlens.data_ptr());
            params.emplace_back(GP_attn_num_pages, (void*) (uintptr_t) bt_width);
        }
    }

    auto push_hot = [&]()
    {
        for (int i = 0; i < 2; ++i)
        {
            params.emplace_back(GP_attn_block_table, (void*) block_table.data_ptr());
            params.emplace_back(GP_attn_seqlens, (void*) cache_seqlens.data_ptr());
            params.emplace_back(GP_attn_num_pages, (void*) (uintptr_t) bt_width);
        }
    };

    if (qsa && regime == 1)
    {
        // Indexer-query rope (when !qsa_fused_prep), scoring/top-k bounds (in block units), tail
        // expansion and the gathered attention. The index list and split configuration are slot statics
        const bool multirow = bsz > 1;
        int t_scan = (int) (t_total / qsa_cr);
        if (multirow)
            params.emplace_back(GP_attn_seqlens, (void*) cache_seqlens.data_ptr());
        if (!s.qsa_fused_prep && inv_freq)
        {
            const at::Tensor& ivf = inv_freq_override ? inv_freq_override.value() : inv_freq.value();
            if (multirow)
            {
                params.emplace_back(GP_rope_inv_freq, (void*) ivf.data_ptr());
                params.emplace_back(GP_rope_position, (void*) (uintptr_t) 0u);
                params.emplace_back(GP_rope_positions, (void*) cache_seqlens.data_ptr());
                params.emplace_back(GP_rope_position_ids, nullptr);
                params.emplace_back(GP_rope_pid_stride, (void*) (uintptr_t) 1);
            }
            else
            {
                int pid_stride = (position_ids && position_ids.value().dim() == 3) ? rotate_dims : 1;
                params.emplace_back(GP_rope_inv_freq, (void*) ivf.data_ptr());
                params.emplace_back(GP_rope_position, (void*) (uintptr_t) (uint32_t) position);
                params.emplace_back(GP_rope_positions, positions ? (void*) positions.value().data_ptr() : nullptr);
                params.emplace_back(GP_rope_position_ids, position_ids ? (void*) position_ids.value().data_ptr() : nullptr);
                params.emplace_back(GP_rope_pid_stride, (void*) (uintptr_t) pid_stride);
            }
        }
        const bool dyn_scores = !s.qsa_scores.defined();
        void* scores_ptr = nullptr;
        int s_stride = 0;
        if (dyn_scores)
        {
            TORCH_CHECK(qsa_scores.has_value(), "BC_Attention: dynamic QSA slot requires qsa_scores tensor");
            const at::Tensor& sb = qsa_scores.value();
            s_stride = (int) sb.size(1);
            TORCH_CHECK(sb.dim() == 2 && sb.size(0) >= R && sb.is_contiguous() &&
                        s_stride % 128 == 0 && s_stride >= t_scan && ((uintptr_t) sb.data_ptr()) % 16 == 0,
                        "BC_Attention: dynamic qsa_scores must be contiguous, 16B aligned, width multiple of 128 >= t_scan");
            scores_ptr = sb.data_ptr();
        }
        if (multirow)
        {
            if (dyn_scores)
                params.emplace_back(GP_dsa_scores, scores_ptr);
            params.emplace_back(GP_attn_block_table, (void*) block_table.data_ptr());
            params.emplace_back(GP_attn_num_pages, (void*) (uintptr_t) bt_width);
            if (dyn_scores)
            {
                params.emplace_back(GP_dsa_stride, (void*) (uintptr_t) (uint32_t) s_stride);
                params.emplace_back(GP_dsa_scores, scores_ptr);                              // top-k
                params.emplace_back(GP_dsa_stride, (void*) (uintptr_t) (uint32_t) s_stride); // top-k
            }
            if (hot)
                push_hot();
            else
            {
                params.emplace_back(GP_attn_block_table, (void*) block_table.data_ptr());    // gather
                params.emplace_back(GP_attn_num_pages, (void*) (uintptr_t) bt_width);        // gather
            }
        }
        else
        {
            if (dyn_scores)
                params.emplace_back(GP_dsa_scores, scores_ptr);
            params.emplace_back(GP_dsa_T, (void*) (uintptr_t) (uint32_t) t_scan);
            params.emplace_back(GP_dsa_qpos, (void*) (uintptr_t) (uint32_t) position);
            params.emplace_back(GP_dsa_bound_max, (void*) (uintptr_t) (uint32_t) t_scan);
            params.emplace_back(GP_attn_block_table, (void*) block_table.data_ptr());
            if (dyn_scores)
            {
                params.emplace_back(GP_dsa_stride, (void*) (uintptr_t) (uint32_t) s_stride);
                params.emplace_back(GP_dsa_scores, scores_ptr);                              // top-k
            }
            params.emplace_back(GP_dsa_T, (void*) (uintptr_t) (uint32_t) t_scan);   // top-k
            if (dyn_scores)
                params.emplace_back(GP_dsa_stride, (void*) (uintptr_t) (uint32_t) s_stride); // top-k
            if (s.k_qsa_expand)
                params.emplace_back(GP_dsa_qpos, (void*) (uintptr_t) (uint32_t) position);   // expand
            if (hot)
                push_hot();
            else
                params.emplace_back(GP_attn_block_table, (void*) block_table.data_ptr());    // gather
        }
    }
    else
    {
        int num_splits, split_len;
        split_config(bt_width, page_size, q_len, s.block_n, s.splits_cap, &num_splits, &split_len);
        if (hot)
            push_hot();
        else
            params.emplace_back(GP_attn_block_table, (void*) block_table.data_ptr());
        params.emplace_back(GP_attn_seqlens, (void*) cache_seqlens.data_ptr());
        params.emplace_back(GP_attn_split_len, (void*) (uintptr_t) split_len);
        if (!hot)
            params.emplace_back(GP_attn_num_pages, (void*) (uintptr_t) bt_width);
        params.emplace_back(GP_attn_num_splits, (void*) (uintptr_t) num_splits);
        if (regime == 3)
        {
            params.emplace_back(GP_attn_tree_mask, (void*) tree_mask.value().data_ptr());
            params.emplace_back(GP_attn_pos_offsets, (void*) pos_offsets.value().data_ptr());
        }
        params.emplace_back(GP_attn_num_splits, (void*) (uintptr_t) num_splits);   // combine kernel
    }
    void* yptr = padded ? s.yp.data_ptr() : (void*) y.data_ptr();
    params.emplace_back(GP_gemm_C, yptr);
    if (o_proj->bias)
    {
        params.emplace_back(GP_add_x, yptr);
        params.emplace_back(GP_add_z, yptr);
    }
    if (active_lora && o_proj->has_lora())
        o_proj->lora_args(params, s.o2.data_ptr(), yptr);
    if (padded)
        params.emplace_back(GP_copy2d_dst, (void*) y.data_ptr());
    g->launch(params, stream);
}
