#include <Python.h>
#include <cstdlib>
#include "gated_delta_net.h"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include "../util.h"
#include "../hgemm.cuh"
#include "../quant/exl3_gemm.cuh"
#include "../quant/bits_k.cuh"
#if defined(USE_ROCM)
    #include "../rocm/quant/exl3_gemv_multirow_rdna.cuh"
#else
    #include "../quant/exl3_gemv_fp32.cuh"
#endif
#include "../gdn.cuh"
#include "../add.cuh"

using namespace torch::indexing;

static bool gdn_fuse_conv_enabled()
{
    static int enabled = -1;
    if (enabled < 0)
    {
        const char* e = std::getenv("EXL3_GDN_FUSE_CONV");
        enabled = (e && *e == '0') ? 0 : 1;
    }
    return enabled != 0;
}

at::Tensor BC_GatedDeltaNet::run_bsz1_a
(
    const at::Tensor& x
)
{
    py::gil_scoped_release _;

    qkvz_proj->run(x, qkvz);
    ba_proj->run(x, ba);

    gated_delta_net_fused_op
    (
        qkvz, ba,
        dt_bias, a_log,
        mixed_qkv, z, beta, g,
        num_k_heads,
        num_v_heads,
        k_head_dim,
        v_head_dim,
        beta_scale
    );

    return mixed_qkv;
}

void BC_GatedDeltaNet::run_bsz1_b
(
    at::Tensor& mixed_qkv,
    at::Tensor& y,
    at::Tensor& recurrent_state
)
{
    cuda_recurrent_gated_delta_rule
    (
        mixed_qkv.transpose(1, 2),
        g,
        beta,
        recurrent_state,
        core_attn_out,
        num_k_heads,
        num_v_heads,
        k_head_dim,
        v_head_dim,
        c10::nullopt,
        false
    );

    norm->run(core_attn_out, core_attn_out_f, z);
    o_proj->run(core_attn_out_f, y);
}

bool BC_GatedDeltaNetSplit::needs_configure(int bsz, int seqlen, bool history, int64_t stage_key)
{
    TORCH_CHECK(1 <= bsz && bsz <= MAX_BSZ && 1 <= seqlen && seqlen <= MAX_QLEN,
                "BC_GatedDeltaNetSplit: shape out of range");
    Slot& s = slot(bsz, seqlen, history);
    return !s.configured || (history && s.stage_key != stage_key);
}

void BC_GatedDeltaNetSplit::configure_slot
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
)
{
    Slot& s = slot(bsz, seqlen, history);

    s.qkv             = std::move(qkv);
    s.z               = std::move(z);
    s.ba              = std::move(ba);
    s.beta            = std::move(beta);
    s.g               = std::move(g);
    s.mixed_qkv       = std::move(mixed_qkv);
    s.conv_out        = std::move(conv_out);
    s.core_attn_out   = std::move(core_attn_out);
    s.core_attn_out_f = std::move(core_attn_out_f);
    s.qkv_xh          = std::move(qkv_xh);
    s.z_xh            = std::move(z_xh);
    s.o_xh            = std::move(o_xh);
    s.z_flat = s.z.view({bsz, seqlen, -1});

    // Sliced qkv+z bundle: output pointers into this slot's statics, one per slice
    if (qkvz_ptrs_trellis)
    {
        int R = bsz * seqlen;
        const at::Tensor& meta = qkvz_meta.value();
        int slices = (int) meta.size(1);
        auto t = meta.accessor<int, 2>();
        std::vector<int64_t> ptrs(slices);
        for (int j = 0; j < slices; ++j)
        {
            float* base = (float*) (t[0][j] == 0 ? s.qkv.data_ptr() : s.z_flat.data_ptr());
            ptrs[j] = (int64_t) (base + t[1][j]);
        }
        s.qkvz_c_ptrs = at::tensor(ptrs, at::TensorOptions().dtype(at::kLong)).to(s.qkv.device());
        s.qkvz_xh = at::empty({qkvz_num_src, R, s.qkv_xh.size(-1)}, s.qkv_xh.options());
    }

    TORCH_CHECK(s.qkv.is_contiguous() && s.z.is_contiguous() && s.ba.is_contiguous() &&
                s.beta.is_contiguous() && s.g.is_contiguous() && s.mixed_qkv.is_contiguous() &&
                s.conv_out.is_contiguous() && s.core_attn_out.is_contiguous() &&
                s.core_attn_out_f.is_contiguous(),
                "BC_GatedDeltaNetSplit: statics must be contiguous");

    s.graphs[0] = Slot::SlotGraph{std::make_unique<Graph>()};
    s.graphs[1] = Slot::SlotGraph{};
    s.stage_key = 0;
    s.configured = true;
}

void BC_GatedDeltaNetSplit::configure_slot_kda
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
)
{
    Slot& s = slot(bsz, seqlen, history);

    s.qkv             = std::move(qkv);
    s.z               = std::move(z);
    s.b_out           = std::move(b_out);
    s.fa_out          = std::move(fa_out);
    s.fb_out          = std::move(fb_out);
    s.ga_out          = std::move(ga_out);
    s.beta            = std::move(beta);
    s.g               = std::move(g);
    s.mixed_qkv       = std::move(mixed_qkv);
    s.conv_out        = std::move(conv_out);
    s.core_attn_out   = std::move(core_attn_out);
    s.core_attn_out_f = std::move(core_attn_out_f);
    s.qkv_xh          = std::move(qkv_xh);
    s.o_xh            = std::move(o_xh);
    s.z_flat = s.z.view({bsz, seqlen, -1});

    TORCH_CHECK(s.qkv.is_contiguous() && s.z.is_contiguous() && s.b_out.is_contiguous() &&
                s.fa_out.is_contiguous() && s.fb_out.is_contiguous() && s.ga_out.is_contiguous() &&
                s.beta.is_contiguous() && s.g.is_contiguous() && s.mixed_qkv.is_contiguous() &&
                s.conv_out.is_contiguous() && s.core_attn_out.is_contiguous() &&
                s.core_attn_out_f.is_contiguous(),
                "BC_GatedDeltaNetSplit (KDA): statics must be contiguous");

    s.graphs[0] = Slot::SlotGraph{std::make_unique<Graph>()};
    s.graphs[1] = Slot::SlotGraph{};
    s.stage_key = 0;
    s.configured = true;
}

void BC_GatedDeltaNetSplit::configure_slot_gdp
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
)
{
    Slot& s = slot(bsz, seqlen, history);

    s.q_tmp             = std::move(q_tmp);
    s.k_tmp             = std::move(k_tmp);
    s.v_tmp             = std::move(v_tmp);
    s.qkv               = std::move(qkv);
    s.z                 = std::move(z);
    s.ba                = std::move(ba);
    s.beta              = std::move(beta);
    s.g                 = std::move(g);
    s.conv_raw          = std::move(conv_raw);
    s.conv_out          = std::move(conv_out);
    s.core_attn_out_exp = std::move(core_attn_out_exp);
    s.core_attn_out     = (bsz == 1 && seqlen == 1)
                              ? s.core_attn_out_exp.narrow(1, num_householder - 1, 1)
                              : std::move(core_attn_out);
    s.core_attn_out_f   = std::move(core_attn_out_f);
    s.q_xh              = std::move(q_xh);
    s.k_xh              = std::move(k_xh);
    s.v_xh              = std::move(v_xh);
    s.z_xh              = std::move(z_xh);
    s.o_xh              = std::move(o_xh);
    s.z_flat = s.z.view({bsz, seqlen, -1});

    if (qkvz_ptrs_trellis)
    {
        int R = bsz * seqlen;
        const at::Tensor& meta = qkvz_meta.value();
        int slices = (int) meta.size(1);
        auto t = meta.accessor<int, 2>();
        void* bases[4] = { s.q_tmp.data_ptr(), s.k_tmp.data_ptr(), s.v_tmp.data_ptr(), s.z_flat.data_ptr() };
        std::vector<int64_t> ptrs(slices);
        for (int j = 0; j < slices; ++j)
        {
            float* base = (float*) bases[t[0][j]];
            ptrs[j] = (int64_t) (base + t[1][j]);
        }
        s.qkvz_c_ptrs = at::tensor(ptrs, at::TensorOptions().dtype(at::kLong)).to(s.q_tmp.device());
        s.qkvz_xh = at::empty({qkvz_num_src, R, s.q_xh.size(-1)}, s.q_xh.options());
    }

    TORCH_CHECK(s.q_tmp.is_contiguous() && s.k_tmp.is_contiguous() && s.v_tmp.is_contiguous() &&
                s.qkv.is_contiguous() && s.z.is_contiguous() && s.ba.is_contiguous() &&
                s.beta.is_contiguous() && s.g.is_contiguous() && s.conv_raw.is_contiguous() &&
                s.conv_out.is_contiguous() && s.core_attn_out_exp.is_contiguous() &&
                s.core_attn_out.is_contiguous() && s.core_attn_out_f.is_contiguous(),
                "BC_GatedDeltaNetSplit (GDP): statics must be contiguous");

    s.graphs[0] = Slot::SlotGraph{std::make_unique<Graph>()};
    s.graphs[1] = Slot::SlotGraph{};
    s.stage_key = 0;
    s.configured = true;
}

void BC_GatedDeltaNetSplit::set_qkvz_bundle
(
    at::Tensor ptrs_trellis,
    at::Tensor ptrs_suh,
    at::Tensor ptrs_svh,
    at::Tensor meta,
    float K,
    bool mcg,
    bool mul1
)
{
    TORCH_CHECK(!kda, "BC_GatedDeltaNetSplit: qkvz bundle is for the split (non-KDA) projections");
    TORCH_CHECK(meta.device().is_cpu() && meta.dtype() == at::kInt && meta.dim() == 2 && meta.size(0) == 5,
                "BC_GatedDeltaNetSplit: qkvz_meta must be a CPU int32 (5, slices) tensor");
    int slices = (int) meta.size(1);
    int expected_src = gdp ? 4 : 2;
    TORCH_CHECK(ptrs_trellis.size(0) == slices && ptrs_svh.size(0) == slices && ptrs_suh.size(0) == expected_src,
                "BC_GatedDeltaNetSplit: qkvz pointer tables must cover every slice / source");
    auto dev = ptrs_trellis.device();
    qkvz_num_src = expected_src;
    qkvz_size_n = meta.select(0, 2).contiguous().to(dev);
    qkvz_n_stride = meta.select(0, 3).contiguous().to(dev);
    qkvz_had_src = meta.select(0, 4).contiguous().to(dev);
    {
        auto t = meta.accessor<int, 2>();
        const int k_dim = num_k_heads * k_head_dim;
        std::vector<int> conv_off(slices);
        for (int j = 0; j < slices; ++j)
        {
            if (!gdp)
            {
                conv_off[j] = (t[0][j] == 0) ? t[1][j] : -1;
            }
            else
            {
                int tgt = t[0][j];
                if (tgt == 0)      conv_off[j] = t[1][j];
                else if (tgt == 1) conv_off[j] = k_dim + t[1][j];
                else if (tgt == 2) conv_off[j] = k_dim * (1 + num_householder) + t[1][j];
                else               conv_off[j] = -1;
            }
        }
        qkvz_conv_off = at::tensor(conv_off, at::TensorOptions().dtype(at::kInt)).to(dev);
    }
    int width = meta[2][0].item<int>();
    qkvz_carrier = at::empty({slices, MAX_R, width}, at::TensorOptions().dtype(at::kFloat).device(dev));
    qkvz_ptrs_trellis = std::move(ptrs_trellis);
    qkvz_ptrs_suh = std::move(ptrs_suh);
    qkvz_ptrs_svh = std::move(ptrs_svh);
    qkvz_meta = std::move(meta);
    qkvz_K = K;
    qkvz_mcg = mcg;
    qkvz_mul1 = mul1;
}

void BC_GatedDeltaNetSplit::run_bszN_gr
(
    const at::Tensor& x,
    at::Tensor& y,
    at::Tensor& conv_state,
    at::Tensor& recurrent_state,
    const at::Tensor& slots,
    const at::Tensor& slots_scan,
    bool history,
    const c10::optional<at::Tensor>& slots_in,
    Slot& s,
    bool active_lora,
    Slot::SlotGraph& sg,
    Graph* graph,
    const c10::optional<at::Tensor>& recurrent_scales,
    int state_format
)
{
    int bsz = (int) x.size(0);
    int seqlen = (int) x.size(1);
    int R = bsz * seqlen;
    bool use_qkvz = qkvz_ptrs_trellis.has_value() && !kda && R <= 32;
    bool conv_fused = false;

    // qkv/z projections: bypass BC_LinearEXL3::run_gr, which hard-refuses graph capture above 1
    // row -- call exl3_gemm_gr directly with this slot's own xh scratch instead, exactly like
    // BC_GatedMLP::run_bszN_gr does for shared-expert projections
    if (use_qkvz)
    {
        // All input projections as one sliced mgemm into the statics (no biases by construction)
        TORCH_CHECK(x.is_contiguous(), "BC_GatedDeltaNetSplit: input must be contiguous");
        at::Tensor& conv_dst = gdp ? s.conv_raw : s.conv_out;
        const bool any_qkv_lora = active_lora && (
            gdp ? ((q_proj && q_proj->has_lora()) || (k_proj && k_proj->has_lora()) || (v_proj && v_proj->has_lora()))
                : (qkv_proj && qkv_proj->has_lora())
        );
        // A runtime LoRA on q/k/v adds its delta before the conv1d reads it, which the fused
        // mgemm + conv1d epilogue cannot do: when active, take the separate launches
        if (!any_qkv_lora &&
            gdn_fuse_conv_enabled() && (bsz == 1 || seqlen == 1) && R >= 1 && R <= 4 &&
            x.scalar_type() == at::kHalf &&
            conv_state.scalar_type() == at::kBFloat16 && conv_state.is_contiguous() &&
            conv_state.size(1) == conv_dst.size(2) &&
            conv1d_weight.scalar_type() == at::kBFloat16 && conv1d_weight.is_contiguous() &&
            (!conv1d_bias || (conv1d_bias->scalar_type() == at::kBFloat16 && conv1d_bias->is_contiguous())) &&
            conv_dst.scalar_type() == at::kBFloat16 && conv_dst.is_contiguous() &&
            slots.scalar_type() == at::kInt && slots.is_contiguous())
        {
            const BitsK bk = bits_from_K(qkvz_K);
            const int cb = qkvz_mul1 ? 2 : (qkvz_mcg ? 1 : 0);
            cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();
#if defined(USE_ROCM)
            if (!bk.half || exl3_rocm_half_gemv_enabled())
            {
                conv_fused = exl3_mgemv_multirow_conv1d_try_launch
                (
                    (const half*) x.data_ptr(),
                    (const uintptr_t*) qkvz_ptrs_trellis.value().data_ptr(),
                    (void*) qkvz_carrier.data_ptr(),
                    (const uintptr_t*) qkvz_ptrs_suh.value().data_ptr(),
                    (half*) s.qkvz_xh.data_ptr(),
                    (const uintptr_t*) qkvz_ptrs_svh.value().data_ptr(),
                    (const int*) qkvz_size_n.data_ptr(),
                    (void**) s.qkvz_c_ptrs.data_ptr(),
                    (const int*) qkvz_n_stride.data_ptr(),
                    (const int*) qkvz_had_src.data_ptr(),
                    qkvz_num_src,
                    (const int*) qkvz_conv_off.data_ptr(),
                    (void*) conv_state.data_ptr(),
                    (const int*) slots.data_ptr(),
                    (const void*) conv1d_weight.data_ptr(),
                    conv1d_bias ? (const void*) conv1d_bias->data_ptr() : nullptr,
                    (void*) conv_dst.data_ptr(),
                    (int) conv_dst.size(2),
                    (int) conv_state.size(2),
                    (int) conv1d_weight.size(1),
                    bsz,
                    history,
                    R,
                    (int) x.size(2),
                    (int) qkvz_carrier.size(2),
                    1,
                    (int) qkvz_carrier.size(0),
                    bk.half ? EXL3_HALF_BITS(bk.bits) : bk.bits,
                    cb,
                    x.get_device(),
                    stream,
                    graph
                );
            }
#else
            conv_fused = exl3_mgemm_fp32_conv1d_try_launch
            (
                (const half*) x.data_ptr(),
                (const uintptr_t*) qkvz_ptrs_trellis.value().data_ptr(),
                (void*) qkvz_carrier.data_ptr(),
                (const uintptr_t*) qkvz_ptrs_suh.value().data_ptr(),
                (const uintptr_t*) qkvz_ptrs_svh.value().data_ptr(),
                (const int*) qkvz_size_n.data_ptr(),
                (void**) s.qkvz_c_ptrs.data_ptr(),
                (const int*) qkvz_n_stride.data_ptr(),
                (const int*) qkvz_had_src.data_ptr(),
                (const int*) qkvz_conv_off.data_ptr(),
                (void*) conv_state.data_ptr(),
                (const int*) slots.data_ptr(),
                (const void*) conv1d_weight.data_ptr(),
                conv1d_bias ? (const void*) conv1d_bias->data_ptr() : nullptr,
                (void*) conv_dst.data_ptr(),
                (int) conv_dst.size(2),
                (int) conv_state.size(2),
                (int) conv1d_weight.size(1),
                bsz,
                history,
                R,
                (int) x.size(2),
                (int) qkvz_carrier.size(2),
                1,
                (int) qkvz_carrier.size(0),
                bk.bits,
                bk.half,
                cb,
                x.get_device(),
                stream,
                graph
            );
#endif
            if (conv_fused)
                AT_CUDA_CHECK(cudaPeekAtLastError());
        }
        if (!conv_fused)
        {
            at::Tensor x3 = x.view({1, R, x.size(2)});
            at::Tensor carrier = qkvz_carrier.narrow(1, 0, R);
            exl3_mgemm_gr(x3, qkvz_ptrs_trellis.value(), carrier, qkvz_ptrs_suh.value(), s.qkvz_xh, qkvz_ptrs_svh.value(),
                          c10::nullopt, c10::nullopt, qkvz_K, -1, qkvz_mcg, qkvz_mul1, -1, -1, 0, graph,
                          1, qkvz_size_n, s.qkvz_c_ptrs, qkvz_n_stride, qkvz_had_src, qkvz_num_src);
            if (gdp)
            {
                if (active_lora)
                {
                    q_proj->lora_gr(x, s.q_tmp, graph);
                    k_proj->lora_gr(x, s.k_tmp, graph);
                    v_proj->lora_gr(x, s.v_tmp, graph);
                }
                gdp_pack_qkv_gr(s.q_tmp, s.k_tmp, s.v_tmp, s.qkv, graph);
            }
            else if (active_lora)
            {
                qkv_proj->lora_gr(x, s.qkv, graph);
            }
        }
        // z is not a conv input, so its delta follows either form (no-op without an adapter)
        if (active_lora) z_proj->lora_gr(x, s.z_flat, graph);
    }
    else if (gdp)
    {
        exl3_gemm_gr(x, q_proj->trellis, s.q_tmp, q_proj->suh, s.q_xh, q_proj->svh, -1, q_proj->mcg, q_proj->mul1, 0, graph);
        if (q_proj->bias) add_gr(s.q_tmp, q_proj->bias.value(), s.q_tmp, graph);
        if (active_lora) q_proj->lora_gr(x, s.q_tmp, graph);

        exl3_gemm_gr(x, k_proj->trellis, s.k_tmp, k_proj->suh, s.k_xh, k_proj->svh, -1, k_proj->mcg, k_proj->mul1, 0, graph);
        if (k_proj->bias) add_gr(s.k_tmp, k_proj->bias.value(), s.k_tmp, graph);
        if (active_lora) k_proj->lora_gr(x, s.k_tmp, graph);

        exl3_gemm_gr(x, v_proj->trellis, s.v_tmp, v_proj->suh, s.v_xh, v_proj->svh, -1, v_proj->mcg, v_proj->mul1, 0, graph);
        if (v_proj->bias) add_gr(s.v_tmp, v_proj->bias.value(), s.v_tmp, graph);
        if (active_lora) v_proj->lora_gr(x, s.v_tmp, graph);

        gdp_pack_qkv_gr(s.q_tmp, s.k_tmp, s.v_tmp, s.qkv, graph);
    }
    else
    {
        exl3_gemm_gr(x, qkv_proj->trellis, s.qkv, qkv_proj->suh, s.qkv_xh, qkv_proj->svh, -1, qkv_proj->mcg, qkv_proj->mul1, 0, graph);
        if (qkv_proj->bias)
            add_gr(s.qkv, qkv_proj->bias.value(), s.qkv, graph);
        if (active_lora && !kda)
            qkv_proj->lora_gr(x, s.qkv, graph);
    }
    if (graph) sg.conv_fused = conv_fused;

    if (kda)
    {
        // KDA: three fp16 GEMVs off x (patched inputs), low-rank second stages and the gate op
        // run entirely on graph statics. z (the sigmoid norm gate) is the g_b output
        gdn_ba_gemv_gr(x, b_weight_t, {}, s.b_out, graph);
        gdn_ba_gemv_gr(x, f_a_weight_t, {}, s.fa_out, graph);
        gdn_ba_gemv_gr(x, g_a_weight_t, {}, s.ga_out, graph);
        gdn_lowrank_gemv_f_gr(s.fa_out, f_b_weight_t, s.fb_out, graph);
        gdn_lowrank_gemv_f_gr(s.ga_out, g_b_weight_t, s.z_flat, graph);
        kda_gate_op_gr
        (
            s.qkv, s.b_out, s.fb_out,
            dt_bias, a_log,
            s.mixed_qkv, s.beta, s.g,
            lower_bound, beta_scale,
            graph
        );

        cuda_causal_conv1d_update_gr
        (
            s.mixed_qkv,
            conv_state,
            slots,
            conv1d_weight,
            conv1d_bias,
            s.conv_out,
            true,
            history,
            graph
        );
    }
    else
    {
        if (!use_qkvz)
        {
            exl3_gemm_gr(x, z_proj->trellis, s.z_flat, z_proj->suh, s.z_xh, z_proj->svh, -1, z_proj->mcg, z_proj->mul1, 0, graph);
            if (z_proj->bias)
                add_gr(s.z_flat, z_proj->bias.value(), s.z_flat, graph);
            if (active_lora) z_proj->lora_gr(x, s.z_flat, graph);
        }

        if (active_lora && ((b_proj && b_proj->has_lora()) || (a_proj && a_proj->has_lora())))
        {
            // A runtime LoRA on b / a adds to the raw projection output, ahead of the gate: the
            // separate GEMV into the ba static, the deltas onto its two halves (column slices;
            // lora_b takes the row stride), then the gate op. Its mixed_qkv output is unused:
            // the conv1d reads s.qkv directly below, as in the fused form
            gdn_ba_gemv_gr(x, ba_weight_t, ba_bias, s.ba, graph);
            at::Tensor ba_b = s.ba.narrow(-1, 0, num_v_heads * num_householder);
            at::Tensor ba_a = s.ba.narrow(-1, num_v_heads * num_householder, num_v_heads);
            if (b_proj) b_proj->lora_gr(x, ba_b, graph);
            if (a_proj) a_proj->lora_gr(x, ba_a, graph);
            if (gdp)
            {
                gdp_ba_gate_op_gr
                (
                    ba_b, ba_a,
                    dt_bias, a_log,
                    s.beta, s.g,
                    num_householder, beta_scale, has_lower_bound, lower_bound,
                    graph
                );
            }
            else
            {
                gated_delta_net_fused_op_3_gr
                (
                    s.qkv, s.ba,
                    dt_bias, a_log,
                    s.mixed_qkv, s.beta, s.g,
                    beta_scale,
                    graph
                );
            }
        }
        else
        {
            // Fused b/a GEMV + gate op produces s.beta and s.g directly, and conv1d either ran inside
            // the qkvz mgemm epilogue above (conv_fused) or reads s.qkv directly (token-major fp32)
            gdn_ba_gate_gemv_gr(x, ba_weight_t, ba_bias, dt_bias, a_log, s.beta, s.g, beta_scale, graph,
                                num_householder, has_lower_bound, lower_bound);
        }

        if (!conv_fused)
        {
            cuda_causal_conv1d_update_gr
            (
                s.qkv,
                conv_state,
                slots,
                conv1d_weight,
                conv1d_bias,
                gdp ? s.conv_raw : s.conv_out,
                true,
                history,
                graph,
                false,
                c10::nullopt,
                true    // token_major: read s.qkv [bsz, seqlen, F] fp32 directly
            );
        }
    }

    if (gdp)
    {
        gdp_expand_conv_gr
        (
            s.conv_raw,
            s.conv_out,
            num_k_heads,
            num_v_heads,
            k_head_dim,
            v_head_dim,
            num_householder,
            graph
        );
    }

    cuda_recurrent_gated_delta_rule_gr
    (
        s.conv_out,
        s.g,
        s.beta,
        recurrent_state,
        gdp ? s.core_attn_out_exp : s.core_attn_out,
        num_k_heads,
        num_v_heads,
        k_head_dim,
        v_head_dim,
        slots_scan,
        history,
        slots_in,
        graph,
        recurrent_scales,
        state_format
    );

    if (gdp && R > 1)
    {
        gdp_extract_last_step_gr(s.core_attn_out_exp, s.core_attn_out, num_householder, graph);
    }

    norm->run_gr(s.core_attn_out, s.core_attn_out_f, s.z, graph);

    exl3_gemm_gr(s.core_attn_out_f, o_proj->trellis, y, o_proj->suh, s.o_xh, o_proj->svh, -1, o_proj->mcg, o_proj->mul1, 0, graph);
    if (o_proj->bias)
        add_gr(y, o_proj->bias.value(), y, graph);
    if (active_lora && !kda)
        o_proj->lora_gr(s.core_attn_out_f, y, graph);
}

void BC_GatedDeltaNetSplit::run_bszN
(
    const at::Tensor& x,
    at::Tensor& y,
    at::Tensor& conv_state,
    at::Tensor& recurrent_state,
    const at::Tensor& slots,
    const at::Tensor& slots_scan,
    bool history,
    const c10::optional<at::Tensor>& slots_in,
    bool use_lora,
    const c10::optional<at::Tensor>& recurrent_scales,
    int state_format
)
{
    py::gil_scoped_release release;
    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    int bsz = (int) x.size(0);
    int seqlen = (int) x.size(1);
    TORCH_CHECK(bsz >= 1 && bsz <= MAX_BSZ && seqlen >= 1 && seqlen <= MAX_QLEN,
                "BC_GatedDeltaNetSplit::run_bszN: shape out of range");
    Slot& s = slot(bsz, seqlen, history);
    TORCH_CHECK(s.configured, "BC_GatedDeltaNetSplit::run_bszN: slot not configured");

    // Separate graphs for LoRA-off (index 0) and LoRA-on (index 1, lazy) so toggling use_lora
    // per forward pass never invalidates either graph
    const bool active_lora = use_lora && any_lora();
    Slot::SlotGraph& sg = s.graphs[active_lora ? 1 : 0];
    if (!sg.graph) sg.graph = std::make_unique<Graph>();

    // A runtime LoRA attached or detached since capture changes graphs[1]'s node list: re-record
    if (active_lora) sg.graph->refresh();

    if (sg.graph->disabled || (!sg.graph->ready && !sg.graph->ready_to_record))
    {
        run_bszN_gr(x, y, conv_state, recurrent_state, slots, slots_scan, history, slots_in, s, active_lora, sg,
                    nullptr, recurrent_scales, state_format);
        sg.graph->ready_to_record = true;
        sg.state_size = (int) conv_state.size(2);
        sg.hist_stride = (int) recurrent_state.size(1);
        sg.state_format = state_format;
        return;
    }

    // The captured graph bakes in the state-buffer geometry (scalar kernel args can't be patched),
    // so a cache with different dimensions or state format falls back to the eager path. The snapshot is per slot:
    // another slot's eager run against a second cache must not re-arm this slot's replay
    if ((int) conv_state.size(2) != sg.state_size ||
        (int) recurrent_state.size(1) != sg.hist_stride ||
        state_format != sg.state_format)
    {
        run_bszN_gr(x, y, conv_state, recurrent_state, slots, slots_scan, history, slots_in, s, active_lora, sg,
                    nullptr, recurrent_scales, state_format);
        return;
    }

    if (!sg.graph->ready)
    {
        GraphCapture capture(*sg.graph);
        run_bszN_gr(x, y, conv_state, recurrent_state, slots, slots_scan, history, slots_in, s, active_lora, sg,
                    sg.graph.get(), recurrent_scales, state_format);
        capture.finish();
    }

    // Runtime LoRA sites follow their projections in run_bszN_gr and are patched in the same
    // order (static outputs with their own addresses); no entries without an active adapter
    void* xptr = (void*) x.data_ptr();
    std::vector<PPTR> args;
    args.reserve(24);
    if (kda)
    {
        args.emplace_back(GP_gemm_A, xptr);                           // qkv_proj input
        args.emplace_back(GP_gdn_ba_x, xptr);                         // b_proj input
        args.emplace_back(GP_gdn_ba_x, xptr);                         // f_a input
        args.emplace_back(GP_gdn_ba_x, xptr);                         // g_a input
    }
    else if (qkvz_ptrs_trellis.has_value() && (int) (x.size(0) * x.size(1)) <= 32)
    {
        args.emplace_back(GP_mgemm_A, xptr);                          // sliced qkv+z(+conv1d) bundle input
        if (sg.conv_fused)
        {
            // conv1d ran in the mgemm epilogue (never with an active q/k/v adapter): its params follow here
            args.emplace_back(GP_conv1d_state, (void*) conv_state.data_ptr());
            args.emplace_back(GP_conv1d_slots, (void*) slots.data_ptr());
        }
        else if (gdp)
        {
            if (active_lora && q_proj->has_lora()) q_proj->lora_args(args, xptr, s.q_tmp.data_ptr());
            if (active_lora && k_proj->has_lora()) k_proj->lora_args(args, xptr, s.k_tmp.data_ptr());
            if (active_lora && v_proj->has_lora()) v_proj->lora_args(args, xptr, s.v_tmp.data_ptr());
        }
        else if (active_lora && qkv_proj->has_lora())
            qkv_proj->lora_args(args, xptr, s.qkv.data_ptr());
        if (active_lora && z_proj->has_lora())
            z_proj->lora_args(args, xptr, s.z_flat.data_ptr());
        args.emplace_back(GP_gdn_ba_x, xptr);
        if (active_lora && b_proj && b_proj->has_lora())
            b_proj->lora_args(args, xptr, s.ba.data_ptr());
        if (active_lora && a_proj && a_proj->has_lora())
        {
            void* ba_a_ptr = (void*) ((char*) s.ba.data_ptr() +
                                      (size_t) num_v_heads * num_householder * s.ba.stride(-1) * s.ba.element_size());
            a_proj->lora_args(args, xptr, ba_a_ptr);
        }
    }
    else
    {
        if (gdp)
        {
            args.emplace_back(GP_gemm_A, xptr);                       // q_proj input
            if (active_lora && q_proj->has_lora()) q_proj->lora_args(args, xptr, s.q_tmp.data_ptr());
            args.emplace_back(GP_gemm_A, xptr);                       // k_proj input
            if (active_lora && k_proj->has_lora()) k_proj->lora_args(args, xptr, s.k_tmp.data_ptr());
            args.emplace_back(GP_gemm_A, xptr);                       // v_proj input
            if (active_lora && v_proj->has_lora()) v_proj->lora_args(args, xptr, s.v_tmp.data_ptr());
        }
        else
        {
            args.emplace_back(GP_gemm_A, xptr);                       // qkv_proj input
            if (active_lora && qkv_proj->has_lora())
                qkv_proj->lora_args(args, xptr, s.qkv.data_ptr());
        }
        args.emplace_back(GP_gemm_A, xptr);                           // z_proj input
        if (active_lora && z_proj->has_lora())
            z_proj->lora_args(args, xptr, s.z_flat.data_ptr());
        args.emplace_back(GP_gdn_ba_x, xptr);
        if (active_lora && b_proj && b_proj->has_lora())
            b_proj->lora_args(args, xptr, s.ba.data_ptr());
        if (active_lora && a_proj && a_proj->has_lora())
        {
            void* ba_a_ptr = (void*) ((char*) s.ba.data_ptr() +
                                      (size_t) num_v_heads * num_householder * s.ba.stride(-1) * s.ba.element_size());
            a_proj->lora_args(args, xptr, ba_a_ptr);
        }
    }
    if (!sg.conv_fused)
    {
        args.emplace_back(GP_conv1d_state, (void*) conv_state.data_ptr());
        args.emplace_back(GP_conv1d_slots, (void*) slots.data_ptr());
    }
    args.emplace_back(GP_gdn_rule_state, (void*) recurrent_state.data_ptr());
    args.emplace_back(GP_gdn_rule_slots, (void*) slots_scan.data_ptr());
    // The speculative-pass scan reads its first token's state from slots_in (recorded after the
    // slots param, so it patches in that order)
    if (history)
        args.emplace_back(GP_gdn_rule_slots_in, (void*) slots_in.value().data_ptr());
    if (is_packed_state_format(state_format))
        args.emplace_back(GP_gdn_rule_scales, (void*) recurrent_scales.value().data_ptr());
    args.emplace_back(GP_gemm_C, (void*) y.data_ptr());               // o_proj output
    // The o_proj bias add runs in place on y, which is a different tensor every call
    if (o_proj->bias)
    {
        args.emplace_back(GP_add_x, (void*) y.data_ptr());
        args.emplace_back(GP_add_z, (void*) y.data_ptr());
    }
    if (active_lora && !kda)
        o_proj->lora_args(args, s.core_attn_out_f.data_ptr(), (void*) y.data_ptr());
    sg.graph->launch(args, stream);
}

bool BC_Mamba2::needs_configure(int bsz, int seqlen, bool history, int64_t stage_key)
{
    TORCH_CHECK(1 <= bsz && bsz <= MAX_BSZ && 1 <= seqlen && seqlen <= MAX_QLEN,
                "BC_Mamba2: shape out of range");
    Slot& s = slot(bsz, seqlen, history);
    return !s.configured || (history && s.stage_key != stage_key);
}

void BC_Mamba2::configure_slot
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
)
{
    Slot& s = slot(bsz, seqlen, history);

    s.xp              = std::move(xp);
    s.proj            = std::move(proj);
    s.mixed_xbc       = std::move(mixed_xbc);
    s.dt              = std::move(dt);
    s.g               = std::move(g);
    s.conv_out        = std::move(conv_out);
    s.core_attn_out   = std::move(core_attn_out);
    s.core_attn_out_f = std::move(core_attn_out_f);
    s.yp              = std::move(yp);
    s.in_xh           = std::move(in_xh);
    s.o_xh            = std::move(o_xh);

    TORCH_CHECK(padded_in == s.xp.has_value(), "BC_Mamba2: xp presence must match padded_in");
    TORCH_CHECK(padded_out == s.yp.has_value(), "BC_Mamba2: yp presence must match padded_out");

    TORCH_CHECK(s.proj.is_contiguous() && s.mixed_xbc.is_contiguous() && s.dt.is_contiguous() &&
                s.g.is_contiguous() && s.conv_out.is_contiguous() && s.core_attn_out.is_contiguous() &&
                s.core_attn_out_f.is_contiguous() && z_gate.is_contiguous(),
                "BC_Mamba2: statics must be contiguous");

    int gs = v_dim / num_k_heads;
    s.z_gate = z_gate.view({bsz, seqlen, num_k_heads, gs});
    s.core_g = s.core_attn_out.view({bsz, seqlen, num_k_heads, gs});
    s.core_f_g = s.core_attn_out_f.view({bsz, seqlen, num_k_heads, gs});

    s.graph = std::make_unique<Graph>();
    s.stage_key = 0;
    s.configured = true;
}

void BC_Mamba2::run_bszN_gr
(
    const at::Tensor& x,
    at::Tensor& y,
    at::Tensor& conv_state,
    at::Tensor& recurrent_state,
    const at::Tensor& slots,
    const at::Tensor& slots_scan,
    bool history,
    const c10::optional<at::Tensor>& slots_in,
    Slot& s,
    Graph* graph
)
{
    int bsz = (int) x.size(0);
    int seqlen = (int) x.size(1);
    int R = bsz * seqlen;

    // Padded in_proj K: stage x through the zero-padded static (pad columns are zeroed at
    // configure time and only the exact width is ever copied in)
    at::Tensor x_in = x;
    if (s.xp)
    {
        at::Tensor x2 = x.reshape({R, hidden_size});
        at::Tensor xp2 = s.xp.value();
        copy2d_gr(x2, xp2, graph);
        x_in = xp2.view({bsz, seqlen, -1});
    }

    // in_proj: bypass BC_LinearEXL3::run_gr for the same reason as BC_GatedDeltaNetSplit above
    exl3_gemm_gr(x_in, in_proj->trellis, s.proj, in_proj->suh, s.in_xh, in_proj->svh, -1, in_proj->mcg, in_proj->mul1, 0, graph);
    if (in_proj->bias)
        add_gr(s.proj, in_proj->bias.value(), s.proj, graph);

    mamba2_fused_op_gr(s.proj, s.mixed_xbc, s.dt, s.g, s.z_gate, dt_bias, a_log, v_dim, dt_first, dt_min, dt_max, graph);

    cuda_causal_conv1d_update_gr
    (
        s.mixed_xbc,
        conv_state,
        slots,
        conv1d_weight,
        conv1d_bias,
        s.conv_out,
        true,
        history,
        graph
    );

    cuda_recurrent_mamba2_gr
    (
        s.conv_out,
        s.g,
        s.dt,
        d_skip,
        recurrent_state,
        s.core_attn_out,
        num_k_heads,
        num_v_heads,
        k_head_dim,
        v_head_dim,
        slots_scan,
        history,
        slots_in,
        graph
    );

    norm->run_gr(s.core_g, s.core_f_g, s.z_gate, graph);

    // Padded o_proj N: the GEMM writes the padded static, then the exact width copies out to y
    if (s.yp)
    {
        at::Tensor yp3 = s.yp.value().view({bsz, seqlen, -1});
        exl3_gemm_gr(s.core_attn_out_f, o_proj->trellis, yp3, o_proj->suh, s.o_xh, o_proj->svh, -1, o_proj->mcg, o_proj->mul1, 0, graph);
        if (o_proj->bias)
            add_gr(yp3, o_proj->bias.value(), yp3, graph);
        at::Tensor y2 = y.reshape({R, hidden_size});
        at::Tensor yp2 = s.yp.value();
        copy2d_gr(yp2, y2, graph);
    }
    else
    {
        exl3_gemm_gr(s.core_attn_out_f, o_proj->trellis, y, o_proj->suh, s.o_xh, o_proj->svh, -1, o_proj->mcg, o_proj->mul1, 0, graph);
        if (o_proj->bias)
            add_gr(y, o_proj->bias.value(), y, graph);
    }
}

void BC_Mamba2::run_bszN
(
    const at::Tensor& x,
    at::Tensor& y,
    at::Tensor& conv_state,
    at::Tensor& recurrent_state,
    const at::Tensor& slots,
    const at::Tensor& slots_scan,
    bool history,
    const c10::optional<at::Tensor>& slots_in
)
{
    py::gil_scoped_release release;
    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    int bsz = (int) x.size(0);
    int seqlen = (int) x.size(1);
    TORCH_CHECK(bsz >= 1 && bsz <= MAX_BSZ && seqlen >= 1 && seqlen <= MAX_QLEN,
                "BC_Mamba2::run_bszN: shape out of range");
    Slot& s = slot(bsz, seqlen, history);
    TORCH_CHECK(s.configured, "BC_Mamba2::run_bszN: slot not configured");

    if (s.graph->disabled || (!s.graph->ready && !s.graph->ready_to_record))
    {
        run_bszN_gr(x, y, conv_state, recurrent_state, slots, slots_scan, history, slots_in, s, nullptr);
        s.graph->ready_to_record = true;
        s.graph_state_size = (int) conv_state.size(2);
        s.graph_hist_stride = (int) recurrent_state.size(1);
        s.graph_state_half = recurrent_state.scalar_type() == at::kHalf;
        return;
    }

    // The captured graph bakes in the state-buffer geometry (scalar kernel args can't be patched),
    // so a cache with different dimensions or state element type falls back to the eager path. The snapshot is per slot:
    // another slot's eager run against a second cache must not re-arm this slot's replay
    if ((int) conv_state.size(2) != s.graph_state_size ||
        (int) recurrent_state.size(1) != s.graph_hist_stride ||
        (recurrent_state.scalar_type() == at::kHalf) != s.graph_state_half)
    {
        run_bszN_gr(x, y, conv_state, recurrent_state, slots, slots_scan, history, slots_in, s, nullptr);
        return;
    }

    if (!s.graph->ready)
    {
        GraphCapture capture(*s.graph);
        run_bszN_gr(x, y, conv_state, recurrent_state, slots, slots_scan, history, slots_in, s, s.graph.get());
        capture.finish();
    }

    std::vector<PPTR> args;
    args.reserve(8);
    if (s.xp)
        args.emplace_back(GP_copy2d_src, (void*) x.data_ptr());
    else
        args.emplace_back(GP_gemm_A, (void*) x.data_ptr());     // in_proj input
    args.emplace_back(GP_conv1d_state,   (void*) conv_state.data_ptr());
    args.emplace_back(GP_conv1d_slots,   (void*) slots.data_ptr());
    args.emplace_back(GP_gdn_rule_state, (void*) recurrent_state.data_ptr());
    args.emplace_back(GP_gdn_rule_slots, (void*) slots_scan.data_ptr());
    if (history)
        args.emplace_back(GP_gdn_rule_slots_in, (void*) slots_in.value().data_ptr());
    if (s.yp)
        args.emplace_back(GP_copy2d_dst, (void*) y.data_ptr());
    else
    {
        args.emplace_back(GP_gemm_C, (void*) y.data_ptr());     // o_proj output
        // The o_proj bias add runs in place on y, which is a different tensor every call (the
        // padded path adds on the yp static instead)
        if (o_proj->bias)
        {
            args.emplace_back(GP_add_x, (void*) y.data_ptr());
            args.emplace_back(GP_add_z, (void*) y.data_ptr());
        }
    }
    s.graph->launch(args, stream);
}
