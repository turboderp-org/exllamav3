"""
Unit and parity tests for NemoChonk (Mistral 5) architecture components:
  - hybrid_layer_pattern parser
  - 3-stream Wide Residual expand/reader/writer
  - Gated DeltaProduct (GDP, P=3, Dk=128, Dv=64) prefill, decode, speculative rewind, discard, stash/unstash
  - NoPE Sparse MQA + DSA Lightning Indexer (dense <= topk, sparse > topk, paged cache, mixed batch)
  - Clamped ReLU^2 + 3D stacked MXFP4 (unpacked and packed_fp16_source) + routed_latent_norm
  - End-to-end synthetic NemoChonkModel + NemoChonkMTPModel + NemoChonkVisionModel + Generator
"""

import json
import os
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from exllamav3 import Config, Model, Cache, CacheLayer_quant
from exllamav3.architecture.nemochonk import parse_hybrid_layer_pattern, NemoChonkModel
from exllamav3.modules.attention_fn.qsa_triton import qsa_sparse_attend_rows
from exllamav3.modules.attention_fn.mla_triton import _mla_plane_update_kernel
from exllamav3.modules.quant import LinearFP16Packed


_MXFP4_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _dequant_mxfp4_ref(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_MXFP4_LUT, dtype = torch.float32, device = w.device)
    lo = lut[(w & 0x0F).long()]
    hi = lut[((w >> 4) & 0x0F).long()]
    *prefix, n_out, k_half = w.shape
    vals = torch.stack((lo, hi), dim = -1).reshape(*prefix, n_out, (k_half * 2) // 32, 32)
    s = torch.exp2(scale.float() - 127.0).unsqueeze(-1)
    return (vals * s).reshape(*prefix, n_out, k_half * 2)


def _clamped_relu2_ref(x: torch.Tensor, c: float = 16.0) -> torch.Tensor:
    return F.relu(c * torch.tanh(x.float() / c)).pow(2)


def _build_synthetic_nemochonk(
    tmp_path,
    dsa_topk = 16,
    include_mtp = True,
    include_vision = True,
    router_bias_space = "score",
    gdp_decay_lower_bound = None,
    mtp_shortcut_moe = True,
    omit_mtp_shortcut_moe = False,
):
    """Build a small self-contained NemoChonk HF checkpoint on disk with every block type
    ('M-M*E': GDP+dense, GDP-only, SparseMQA+ShortcutLatentMoE) + optional MTP + Vision."""
    H = 256
    I_dense = 512
    E = 8
    top_k = 2
    latent = 128
    I_exp = 256
    V = 256
    n_heads = 4
    head_dim = 64
    dsa_h = 4
    dsa_d = 64
    gdp_h = 4
    gdp_dk = 128
    gdp_dv = 64
    gdp_p = 3
    S = 3
    v_dim = 128
    v_inter = 256
    v_heads = 4
    v_hd = 32

    cfg = {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "model_type": "nemochonk",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "vocab_size": V,
        "hidden_size": H,
        "num_hidden_layers": 3,
        "spatial_merge_size": 2,
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "text_config": {
            "model_type": "nemochonk_text",
            "vocab_size": V,
            "hidden_size": H,
            "intermediate_size": I_dense,
            "num_hidden_layers": 3,
            "num_attention_heads": n_heads,
            "num_key_value_heads": 1,
            "head_dim": head_dim,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": False,
            "hybrid_layer_pattern": "M-M*E",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "wide_residual_num_streams": S,
            "wide_residual_max_forget": 0.1,
            "gdp_n_qk_heads": gdp_h,
            "gdp_n_v_heads": gdp_h,
            "gdp_qk_head_dim": gdp_dk,
            "gdp_v_head_dim": gdp_dv,
            "gdp_conv_kernel_size": 4,
            "gdp_num_householder": gdp_p,
            "gdp_decay_lower_bound": gdp_decay_lower_bound,
            "dsa_topk": dsa_topk,
            "dsa_n_heads": dsa_h,
            "dsa_head_dim": dsa_d,
            "dsa_norm_eps": 1e-6,
            "moe_num_experts": E,
            "moe_num_experts_per_tok": top_k,
            "moe_routed_scale": 3.16,
            "moe_expert_hidden_dim": I_exp,
            "moe_num_shared_experts": 1,
            "moe_expert_latent_dim": latent,
            "moe_expert_latent_rms_norm": True,
            "moe_router_bias_space": router_bias_space,
            "moe_shortcut_pos1": True,
            "moe_packed_mxfp4": True,
            "mtp_num_hidden_layers": 1 if include_mtp else 0,
            "mtp_depth": 3,
            "mtp_is_moe": True,
            "mtp_shortcut_moe": mtp_shortcut_moe,
            "mtp_dsa_topk": dsa_topk,
            "mtp_dsa_n_heads": dsa_h,
            "mtp_dsa_head_dim": dsa_d,
            "mtp_dsa_norm_eps": 1e-6,
        },
    }
    if omit_mtp_shortcut_moe:
        cfg["text_config"].pop("mtp_shortcut_moe", None)
    if include_vision:
        cfg["vision_config"] = {
            "model_type": "nemochonk_vision",
            "hidden_size": v_dim,
            "intermediate_size": v_inter,
            "num_hidden_layers": 1,
            "num_attention_heads": v_heads,
            "head_dim": v_hd,
            "num_channels": 3,
            "image_size": 112,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-5,
            "hidden_act": "silu",
        }
        pp = {
            "image_processor_type": "PixtralImageProcessor",
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "patch_size": {"height": 14, "width": 14},
            "rescale_factor": 1.0 / 255.0,
            "size": {"longest_edge": 112},
        }
        with open(os.path.join(tmp_path, "preprocessor_config.json"), "w") as f:
            json.dump(pp, f)

    with open(os.path.join(tmp_path, "config.json"), "w") as f:
        json.dump(cfg, f)

    g = torch.Generator().manual_seed(42)

    def rbf(shape, scale = 0.05):
        return (torch.randn(shape, generator = g, dtype = torch.float32) * scale).to(torch.bfloat16)

    def add_wr(t, pfx):
        t[f"{pfx}.reader.read_logit"] = rbf((S,), 0.5)
        t[f"{pfx}.writer.write_logit"] = rbf((S,), 0.5)
        t[f"{pfx}.writer.retention_logit"] = rbf((S,), 0.5)

    def add_gdp(t, pfx):
        dq = gdp_h * gdp_dk
        dk = gdp_h * gdp_p * gdp_dk
        dv = gdp_h * gdp_p * gdp_dv
        do = gdp_h * gdp_dv
        t[f"{pfx}.q_proj.weight"] = rbf((dq, H))
        t[f"{pfx}.k_proj.weight"] = rbf((dk, H))
        t[f"{pfx}.v_proj.weight"] = rbf((dv, H))
        t[f"{pfx}.o_gate_proj.weight"] = rbf((do, H))
        t[f"{pfx}.decay_proj.weight"] = rbf((gdp_h, H))
        t[f"{pfx}.beta_proj.weight"] = rbf((gdp_h * gdp_p, H))
        t[f"{pfx}.o_proj.weight"] = rbf((H, do))
        t[f"{pfx}.q_conv1d"] = rbf((dq, 4), 0.2)
        t[f"{pfx}.k_conv1d"] = rbf((dk, 4), 0.2)
        t[f"{pfx}.v_conv1d"] = rbf((dv, 4), 0.2)
        t[f"{pfx}.A_log"] = rbf((gdp_h,), 0.5)
        t[f"{pfx}.dt_bias"] = rbf((gdp_h,), 0.2)
        t[f"{pfx}.o_norm"] = torch.ones((do,), dtype = torch.bfloat16)

    def add_mqa(t, pfx):
        t[f"{pfx}.q_proj.weight"] = rbf((n_heads * head_dim, H))
        t[f"{pfx}.k_proj.weight"] = rbf((head_dim, H))
        t[f"{pfx}.v_proj.weight"] = rbf((head_dim, H))
        t[f"{pfx}.o_proj.weight"] = rbf((H, n_heads * head_dim))
        t[f"{pfx}.indexer_q_input_norm.weight"] = torch.ones((H,), dtype = torch.bfloat16)
        t[f"{pfx}.indexer_q_input_norm.bias"] = torch.zeros((H,), dtype = torch.bfloat16)
        t[f"{pfx}.indexer_wq_b.weight"] = rbf((dsa_h * dsa_d, H))
        t[f"{pfx}.indexer_wk.weight"] = rbf((dsa_d, H))
        t[f"{pfx}.indexer_k_norm.weight"] = torch.ones((dsa_d,), dtype = torch.bfloat16)
        t[f"{pfx}.indexer_k_norm.bias"] = torch.zeros((dsa_d,), dtype = torch.bfloat16)
        t[f"{pfx}.indexer_weights_proj.weight"] = rbf((dsa_h, H))

    def add_moe(t, pfx, has_reader = True, has_shortcut = True):
        if has_reader:
            t[f"{pfx}.shortcut_moe_reader.read_logit"] = rbf((S,), 0.5)
        if has_shortcut:
            t[f"{pfx}.shortcut_moe_pre_norm.weight"] = torch.ones((H,), dtype = torch.bfloat16)
        t[f"{pfx}.gate.weight"] = rbf((E, H), 0.2)
        t[f"{pfx}.router_biases"] = (torch.randn((E,), generator = g) * 0.05).float()
        t[f"{pfx}.routed_expert_down_proj.weight"] = rbf((latent, H))
        t[f"{pfx}.routed_expert_norm.weight"] = torch.ones((latent,), dtype = torch.bfloat16)
        t[f"{pfx}.routed_expert_up_proj.weight"] = rbf((H, latent))
        # Valid MXFP4 nibbles and small E8M0 exponents (122..125 => 2^-5..2^-2)
        t[f"{pfx}.experts_w1_weight"] = torch.randint(0, 256, (E, I_exp, latent // 2), generator = g, dtype = torch.uint8)
        t[f"{pfx}.experts_w1_scale"] = torch.randint(120, 124, (E, I_exp, latent // 32), generator = g, dtype = torch.uint8)
        t[f"{pfx}.experts_w2_weight"] = torch.randint(0, 256, (E, latent, I_exp // 2), generator = g, dtype = torch.uint8)
        t[f"{pfx}.experts_w2_scale"] = torch.randint(120, 124, (E, latent, I_exp // 32), generator = g, dtype = torch.uint8)
        t[f"{pfx}.shared_w1.weight"] = rbf((I_exp, H))
        t[f"{pfx}.shared_w2.weight"] = rbf((H, I_exp))

    t = {}
    lm = "model.language_model"
    t[f"{lm}.embed_tokens.weight"] = rbf((V, H), 0.1)
    t[f"{lm}.wide_residual_readout.read_logit"] = rbf((S,), 0.5)
    t[f"{lm}.norm.weight"] = torch.ones((H,), dtype = torch.bfloat16)
    t["lm_head.weight"] = rbf((V, H), 0.1)

    # Layer 0: M- (GDP + dense)
    add_wr(t, f"{lm}.layers.0.attention_connection")
    t[f"{lm}.layers.0.attention_norm.weight"] = torch.ones((H,), dtype = torch.bfloat16)
    add_gdp(t, f"{lm}.layers.0.mixer")
    add_wr(t, f"{lm}.layers.0.ffn_connection")
    t[f"{lm}.layers.0.ffn_norm.weight"] = torch.ones((H,), dtype = torch.bfloat16)
    t[f"{lm}.layers.0.ffn.w1.weight"] = rbf((I_dense, H))
    t[f"{lm}.layers.0.ffn.w2.weight"] = rbf((H, I_dense))

    # Layer 1: M (GDP mixer-only)
    add_wr(t, f"{lm}.layers.1.attention_connection")
    t[f"{lm}.layers.1.attention_norm.weight"] = torch.ones((H,), dtype = torch.bfloat16)
    add_gdp(t, f"{lm}.layers.1.mixer")

    # Layer 2: *E (Sparse MQA + Latent Shortcut MoE)
    add_wr(t, f"{lm}.layers.2.attention_connection")
    t[f"{lm}.layers.2.attention_norm.weight"] = torch.ones((H,), dtype = torch.bfloat16)
    add_mqa(t, f"{lm}.layers.2.mixer")
    add_wr(t, f"{lm}.layers.2.ffn_connection")
    t[f"{lm}.layers.2.ffn_norm.weight"] = torch.ones((H,), dtype = torch.bfloat16)
    add_moe(t, f"{lm}.layers.2.ffn", has_reader = True)

    if include_mtp:
        t["mtp.pre_fc_norm_embedding.weight"] = torch.ones((H,), dtype = torch.bfloat16)
        t["mtp.pre_fc_norm_hidden.weight"] = torch.ones((H,), dtype = torch.bfloat16)
        t["mtp.fc.weight"] = rbf((H, 2 * H))
        t["mtp.norm.weight"] = torch.ones((H,), dtype = torch.bfloat16)
        t["mtp.layers.0.attention_norm.weight"] = torch.ones((H,), dtype = torch.bfloat16)
        add_mqa(t, "mtp.layers.0.mixer")
        t["mtp.layers.0.ffn_norm.weight"] = torch.ones((H,), dtype = torch.bfloat16)
        add_moe(t, "mtp.layers.0.ffn", has_reader = False, has_shortcut = mtp_shortcut_moe and not omit_mtp_shortcut_moe)

    if omit_mtp_shortcut_moe:
        cfg["text_config"].pop("mtp_shortcut_moe", None)
    if include_vision:
        vt = "model.vision_tower"
        mmp = "model.multi_modal_projector"
        t[f"{vt}.patch_conv.weight"] = rbf((v_dim, 3, 14, 14))
        t[f"{vt}.ln_pre.weight"] = torch.ones((v_dim,), dtype = torch.bfloat16)
        t[f"{vt}.layers.0.attention_norm.weight"] = torch.ones((v_dim,), dtype = torch.bfloat16)
        t[f"{vt}.layers.0.attention.q_proj.weight"] = rbf((v_dim, v_dim))
        t[f"{vt}.layers.0.attention.k_proj.weight"] = rbf((v_dim, v_dim))
        t[f"{vt}.layers.0.attention.v_proj.weight"] = rbf((v_dim, v_dim))
        t[f"{vt}.layers.0.attention.o_proj.weight"] = rbf((v_dim, v_dim))
        t[f"{vt}.layers.0.ffn_norm.weight"] = torch.ones((v_dim,), dtype = torch.bfloat16)
        t[f"{vt}.layers.0.feed_forward.w1.weight"] = rbf((v_inter, v_dim))
        t[f"{vt}.layers.0.feed_forward.w2.weight"] = rbf((v_dim, v_inter))
        t[f"{vt}.layers.0.feed_forward.w3.weight"] = rbf((v_inter, v_dim))
        t[f"{mmp}.pre_mm_projector_norm.weight"] = torch.ones((v_dim,), dtype = torch.bfloat16)
        t[f"{mmp}.patch_merger.weight"] = rbf((v_dim, v_dim * 4))
        t[f"{mmp}.w_in.weight"] = rbf((H, v_dim))
        t[f"{mmp}.w_out.weight"] = rbf((H, H))

    save_file(t, os.path.join(tmp_path, "model.safetensors"))
    return t


@pytest.mark.nogpu
def test_parse_hybrid_layer_pattern():
    full = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    specs = parse_hybrid_layer_pattern(full)
    assert len(specs) == 40
    assert sum(1 for s in specs if s["mixer_type"] == "gdp") == 32
    assert sum(1 for s in specs if s["mixer_type"] == "sparse_mqa") == 8
    assert sum(1 for s in specs if s["ffn_type"] == "dense") == 4
    assert sum(1 for s in specs if s["ffn_type"] == "moe") == 28
    assert sum(1 for s in specs if s["ffn_type"] == "none") == 8
    assert specs[2] == {
        "block_idx": 2, "mixer_type": "gdp", "mixer_sublayer_idx": 4,
        "ffn_type": "none", "ffn_sublayer_idx": None,
    }
    flash = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
    fspecs = parse_hybrid_layer_pattern(flash)
    assert len(fspecs) == 52
    assert sum(1 for s in fspecs if s["mixer_type"] == "gdp") == 40
    assert sum(1 for s in fspecs if s["mixer_type"] == "sparse_mqa") == 12
    assert sum(1 for s in fspecs if s["ffn_type"] == "dense") == 4
    assert sum(1 for s in fspecs if s["ffn_type"] == "moe") == 36
    assert sum(1 for s in fspecs if s["ffn_type"] == "none") == 12
    with pytest.raises(ValueError):
        parse_hybrid_layer_pattern("-M")
    with pytest.raises(ValueError):
        parse_hybrid_layer_pattern("M--")
    with pytest.raises(ValueError):
        parse_hybrid_layer_pattern("MX")


@torch.inference_mode()
def test_sparse_mqa_qsa_kernel_matches_sdpa(device):
    """Paged and uncached qsa_sparse_attend_rows with NemoChonk MQA geometry (H=24, kvh=1, D=256) match SDPA."""
    R, H, D, kv_len, K = 7, 24, 256, 400, 64
    page_size = 256
    q = torch.randn((R, H, D), device = device, dtype = torch.half)
    k = torch.randn((kv_len, 1, D), device = device, dtype = torch.half)
    v = torch.randn((kv_len, 1, D), device = device, dtype = torch.half)
    scale = D ** -0.5

    # Include -1 padded entries in the last row
    idx = torch.stack([torch.randperm(kv_len, device = device)[:K] for _ in range(R)]).to(torch.int32)
    idx[-1, 20:] = -1

    # Uncached kernel
    out_nc = qsa_sparse_attend_rows(q, k, v, idx, scale, block_table = None)

    # Paged kernel (store pages in reversed order to verify indirection)
    num_pages = 3
    k_cache = torch.zeros((num_pages, page_size, 1, D), device = device, dtype = torch.half)
    v_cache = torch.zeros((num_pages, page_size, 1, D), device = device, dtype = torch.half)
    bt = torch.tensor([[2, 0]], dtype = torch.int32, device = device)
    seqlens = torch.tensor([0], dtype = torch.int32, device = device)
    with torch.cuda.device(device):
        _mla_plane_update_kernel[(kv_len,)](
            k.view(1, kv_len, D).contiguous(), k_cache.view(num_pages, page_size, D),
            bt, seqlens, bt.shape[1], kv_len, page_size = page_size, D = D, DST_D = 0, DST_OFF = 0,
        )
        _mla_plane_update_kernel[(kv_len,)](
            v.view(1, kv_len, D).contiguous(), v_cache.view(num_pages, page_size, D),
            bt, seqlens, bt.shape[1], kv_len, page_size = page_size, D = D, DST_D = 0, DST_OFF = 0,
        )
    out_paged = qsa_sparse_attend_rows(
        q, k_cache.view(-1, 1, D), v_cache.view(-1, 1, D), idx, scale,
        block_table = bt.expand(R, -1).contiguous(), page_size = page_size,
    )
    torch.testing.assert_close(out_paged, out_nc, rtol = 1e-3, atol = 1e-3)

    # Reference masked SDPA
    for r in range(R):
        valid = idx[r][idx[r] >= 0].long()
        qr = q[r].float()                       # (H, D)
        kr = k[valid, 0].float()                # (M, D)
        vr = v[valid, 0].float()                # (M, D)
        att = torch.softmax((qr @ kr.T) * scale, dim = -1)
        ref = (att @ vr).half()
        torch.testing.assert_close(out_paged[r], ref, rtol = 2e-2, atol = 2e-2)


@torch.inference_mode()
def test_nemochonk_gdp_rewind_discard_and_stash(tmp_path, device):
    """GDP speculative verification rewind (num_tokens=0,1,2), discard, and stash/unstash match clean forward."""
    _build_synthetic_nemochonk(tmp_path, dsa_topk = 64, include_mtp = False, include_vision = False)
    cfg = Config.from_directory(str(tmp_path))
    model = Model.from_config(cfg)
    cache = Cache(model, max_num_tokens = 512, max_batch_size = 2, max_history = 4, recurrent_dtype = torch.float)
    model.load(device = device)
    try:
        ids = torch.randint(0, 256, (1, 14), generator = torch.Generator().manual_seed(0), dtype = torch.long)
        bt0 = torch.tensor([[0]], dtype = torch.int32)
        bt1 = torch.tensor([[1]], dtype = torch.int32)

        # Clean reference: prefill 0..9, then decode 10, 11
        rs_ref = cache.get_new_state()
        model.forward(ids[:, :10], params = {
            "attn_mode": "flash_attn", "block_table": bt0, "cache": cache,
            "cache_seqlens": torch.tensor([0], dtype = torch.int32), "recurrent_states": [rs_ref],
        })
        stashed = rs_ref.stash()
        out_ref_10 = model.forward(ids[:, 10:11], params = {
            "attn_mode": "flash_attn", "block_table": bt0, "cache": cache,
            "cache_seqlens": torch.tensor([10], dtype = torch.int32), "recurrent_states": [rs_ref],
        }).float()
        out_ref_11 = model.forward(ids[:, 11:12], params = {
            "attn_mode": "flash_attn", "block_table": bt0, "cache": cache,
            "cache_seqlens": torch.tensor([11], dtype = torch.int32), "recurrent_states": [rs_ref],
        }).float()

        # Unstash into slot 1, run a 4-token speculative pass (10..13), rewind 3 (keep token 10), then decode 11
        rs_test = cache.get_new_state()
        rs_test.position = stashed["position"]
        rs_test.unstash(stashed)
        # Copy slot 0 KV page to slot 1 so SparseMQA history also matches
        cache.copy_page(cache, 0, 1, 10)
        model.forward(ids[:, 10:14], params = {
            "attn_mode": "flash_attn", "block_table": bt1, "cache": cache,
            "cache_seqlens": torch.tensor([10], dtype = torch.int32),
            "recurrent_states": [rs_test], "recurrent_history": True,
        })
        rs_test.rewind(3)  # keep only token 10
        assert rs_test.position == 11
        out_after_rewind = model.forward(ids[:, 11:12], params = {
            "attn_mode": "flash_attn", "block_table": bt1, "cache": cache,
            "cache_seqlens": torch.tensor([11], dtype = torch.int32), "recurrent_states": [rs_test],
        }).float()
        torch.testing.assert_close(out_after_rewind, out_ref_11, rtol = 1e-2, atol = 1e-2)

        # Test discard (roll back all tokens of a speculative pass)
        rs_test.position = stashed["position"]
        rs_test.unstash(stashed)
        cache.copy_page(cache, 0, 1, 10)
        model.forward(ids[:, 10:13], params = {
            "attn_mode": "flash_attn", "block_table": bt1, "cache": cache,
            "cache_seqlens": torch.tensor([10], dtype = torch.int32),
            "recurrent_states": [rs_test], "recurrent_history": True,
        })
        rs_test.discard()
        assert rs_test.position == 10
        out_after_discard = model.forward(ids[:, 10:11], params = {
            "attn_mode": "flash_attn", "block_table": bt1, "cache": cache,
            "cache_seqlens": torch.tensor([10], dtype = torch.int32), "recurrent_states": [rs_test],
        }).float()
        torch.testing.assert_close(out_after_discard, out_ref_10, rtol = 1e-2, atol = 1e-2)
    finally:
        model.unload()


@torch.inference_mode()
def test_nemochonk_sparse_dsa_and_packed_mxfp4(tmp_path, device):
    """Sparse DSA (kv_len > dsa_topk), packed_fp16_source MXFP4 conversion mode, MTP, and Vision."""
    from testlib.compare import assert_close_mr

    _build_synthetic_nemochonk(tmp_path, dsa_topk = 8, include_mtp = True, include_vision = True)

    # 1. Packed MXFP4 vs unpacked parity (including kv_len > dsa_topk=8!)
    cfg_unp = Config.from_directory(str(tmp_path))
    m_unp = Model.from_config(cfg_unp)
    cache_unp = Cache(m_unp, max_num_tokens = 512, max_batch_size = 2, max_history = 4, recurrent_dtype = torch.float)
    m_unp.load(device = device)

    ids = torch.randint(0, 256, (1, 20), generator = torch.Generator().manual_seed(0), dtype = torch.long)
    out_nc = m_unp.forward(ids, params = {"attn_mode": "flash_attn_nc"}).float().cpu()
    rs = cache_unp.get_new_state()
    bt = torch.tensor([[0]], dtype = torch.int32)
    out_pf = m_unp.forward(ids[:, :16], params = {
        "attn_mode": "flash_attn", "block_table": bt, "cache": cache_unp,
        "cache_seqlens": torch.tensor([0], dtype = torch.int32), "recurrent_states": [rs],
    }).float().cpu()
    out_dec = m_unp.forward(ids[:, 16:20], params = {
        "attn_mode": "flash_attn", "block_table": bt, "cache": cache_unp,
        "cache_seqlens": torch.tensor([16], dtype = torch.int32), "recurrent_states": [rs],
    }).float().cpu()
    # Scores can be close enough at the cutoff for one of the 20 rows to select a different token
    assert_close_mr(torch.cat([out_pf, out_dec], dim = 1), out_nc, rtol = 2e-2, atol = 2e-2, mismatch_ratio = 1 / 20)

    # Quantized KV cache (CacheLayer_qsa_quant) parity in sparse DSA mode
    cache_q = Cache(
        m_unp, max_num_tokens = 512, max_batch_size = 2, max_history = 4,
        layer_type = CacheLayer_quant, k_bits = 8, v_bits = 8, recurrent_dtype = torch.float,
    )
    for cl in cache_q.layers.values():
        cl.alloc(device)
    for rl in cache_q.get_all_recurrent_layers().values():
        rl.alloc(device)
    rs_q = cache_q.get_new_state()
    out_q_pf = m_unp.forward(ids[:, :16], params = {
        "attn_mode": "flash_attn", "block_table": bt, "cache": cache_q,
        "cache_seqlens": torch.tensor([0], dtype = torch.int32), "recurrent_states": [rs_q],
    }).float().cpu()
    out_q_dec = m_unp.forward(ids[:, 16:20], params = {
        "attn_mode": "flash_attn", "block_table": bt, "cache": cache_q,
        "cache_seqlens": torch.tensor([16], dtype = torch.int32), "recurrent_states": [rs_q],
    }).float().cpu()
    assert_close_mr(torch.cat([out_q_pf, out_q_dec], dim = 1), out_nc, rtol = 5e-2, atol = 5e-2, mismatch_ratio = 1 / 20)

    # Conversion calibration capture: every quantized linear's qmap must be captured even when seq_len <= dsa_topk
    from exllamav3.modules import Linear as _Linear
    for blk in m_unp.modules[m_unp.first_block_idx : m_unp.last_kv_module_idx + 1]:
        capture_H = {}
        x_in = torch.randn((1, 4, 3, 256), device = device, dtype = torch.float)
        blk.forward(x_in, params = {
            "attn_mode": "flash_attn_nc",
            "capture": capture_H,
            "activate_all_experts": True,
            "capture_only": True,
        })
        for lin in blk:
            if isinstance(lin, _Linear) and lin.qmap is not None:
                assert lin.qmap in capture_H, f"Missing capture_H for {lin.key} ({lin.qmap})"

    # Test MTP attachment and forward
    draft = Model.from_config(cfg_unp, component = "mtp")
    draft_cache = Cache(draft, max_num_tokens = 512, max_batch_size = 2)
    draft.attach_to(m_unp)
    draft.load(device = device)
    p = {"attn_mode": "flash_attn_nc"}
    p.update(draft.draft_verifier_params)
    m_unp.forward(ids, params = p)
    th = p["export_states"][-1]
    assert th.shape == (1, 20, 256)
    mtp_out = draft.forward(ids, params = {
        "attn_mode": "flash_attn", "block_table": bt, "cache": draft_cache,
        "cache_seqlens": torch.tensor([0], dtype = torch.int32), "target_hidden": th,
    })
    assert mtp_out.shape == (1, 20, 256) and torch.isfinite(mtp_out).all()
    draft.unload()
    m_unp.unload()

    # 2. packed_fp16_source mode (EXL3 conversion source)
    cfg_pack = Config.from_directory(str(tmp_path))
    cfg_pack.infer_params.packed_fp16_source = True
    m_pack = Model.from_config(cfg_pack)
    m_pack.load(device = device)
    out_pack = m_pack.forward(ids, params = {"attn_mode": "flash_attn_nc"}).float().cpu()
    n_packed = sum(1 for mod in m_pack if hasattr(mod, "inner") and isinstance(mod.inner, LinearFP16Packed))
    assert n_packed == 8 * 2
    torch.testing.assert_close(out_pack, out_nc, rtol = 0, atol = 0)
    m_pack.unload()

    # 3. Vision encoder + PatchMerger + projector
    vis = Model.from_config(cfg_unp, component = "vision")
    vis.load(device = device)
    img = torch.randn((1, 3, 56, 56), device = device, dtype = torch.half)
    h, w = 4, 4
    row_idx = torch.arange(h, dtype = torch.int).unsqueeze(1) * vis.max_edge_features
    col_idx = torch.arange(w, dtype = torch.int).unsqueeze(0)
    pos_ids = (row_idx + col_idx).flatten().unsqueeze(0)
    v_out = vis.forward(img, params = {
        "causal": False, "features_size": (h, w), "inv_freq": vis.inv_freq, "position_ids": pos_ids,
    })
    assert v_out.shape == (1, 4, 256) and torch.isfinite(v_out).all()
    vis.unload()


@torch.inference_mode()
def test_nemochonk_flash_logit_bias_and_non_shortcut_mtp(tmp_path, device):
    """Flash config (moe_router_bias_space='logit', gdp_decay_lower_bound=-20.0, omitted mtp_shortcut_moe):
    router selects in logit space with unbiased sigmoid weights, MTP loads without shortcut_moe_pre_norm,
    and calibration capture covers every quantized linear."""
    from exllamav3.modules import Linear as _Linear

    _build_synthetic_nemochonk(
        tmp_path,
        dsa_topk = 8,
        include_mtp = True,
        include_vision = False,
        router_bias_space = "logit",
        gdp_decay_lower_bound = -20.0,
        mtp_shortcut_moe = False,
        omit_mtp_shortcut_moe = True,
    )
    cfg = Config.from_directory(str(tmp_path))
    assert cfg.moe_router_bias_space == "logit"
    assert cfg.gdp_decay_lower_bound == -20.0
    assert cfg.mtp_shortcut_moe is False

    model = Model.from_config(cfg)
    cache = Cache(model, max_num_tokens = 512, max_batch_size = 2, max_history = 4, recurrent_dtype = torch.float)
    model.load(device = device)
    draft = Model.from_config(cfg, component = "mtp")
    draft_cache = Cache(draft, max_num_tokens = 512, max_batch_size = 2)
    draft.attach_to(model)
    draft.load(device = device)
    try:
        moe_blk = model.modules[model.first_block_idx + 2]
        assert moe_blk.mlp.router_type == "ds3_logit"
        mtp_blk = draft.modules[draft.first_block_idx]
        assert mtp_blk.mlp.router_type == "ds3_logit"
        assert mtp_blk.alt_mlp_norm is None
        assert mtp_blk.mlp.alt_residual_channel is False

        # Verify logit-space selection parity against fp32 reference on both bsz=1 and bsz>1
        rcfg = moe_blk.mlp.routing_cfg
        rcfg.e_score_correction_bias = torch.tensor(
            [1.5, -1.2, 0.8, -0.9, 1.1, -0.6, 0.4, -1.4], dtype = torch.float32, device = device,
        )
        rcfg.e_score_bias_f32 = None
        for bsz in (1, 5):
            y = torch.randn((bsz, 256), generator = torch.Generator().manual_seed(bsz), dtype = torch.half).to(device)
            sel, w = moe_blk.mlp.routing_fn(bsz, rcfg, y, {})
            logits = y.float() @ rcfg.gate_tensor.float()
            scores = torch.sigmoid(logits)
            ref_sel = torch.topk(logits + rcfg.e_score_correction_bias.unsqueeze(0), k = 2, dim = -1).indices
            ref_w = scores.gather(1, ref_sel)
            ref_w = (ref_w / (ref_w.sum(dim = -1, keepdim = True) + 1e-20) * rcfg.routed_scaling_factor).half()
            assert torch.equal(sel, ref_sel)
            torch.testing.assert_close(w, ref_w, rtol = 2e-3, atol = 2e-3)

        # Prefill + decode + MTP forward
        ids = torch.randint(0, 256, (1, 18), generator = torch.Generator().manual_seed(1), dtype = torch.long)
        out_nc = model.forward(ids, params = {"attn_mode": "flash_attn_nc"}).float().cpu()
        rs = cache.get_new_state()
        bt = torch.tensor([[0]], dtype = torch.int32)
        out_pf = model.forward(ids[:, :14], params = {
            "attn_mode": "flash_attn", "block_table": bt, "cache": cache,
            "cache_seqlens": torch.tensor([0], dtype = torch.int32), "recurrent_states": [rs],
        }).float().cpu()
        out_dec = model.forward(ids[:, 14:18], params = {
            "attn_mode": "flash_attn", "block_table": bt, "cache": cache,
            "cache_seqlens": torch.tensor([14], dtype = torch.int32), "recurrent_states": [rs],
        }).float().cpu()
        torch.testing.assert_close(torch.cat([out_pf, out_dec], dim = 1), out_nc, rtol = 2e-2, atol = 2e-2)

        p = {"attn_mode": "flash_attn_nc"}
        p.update(draft.draft_verifier_params)
        model.forward(ids, params = p)
        mtp_out = draft.forward(ids, params = {
            "attn_mode": "flash_attn", "block_table": bt, "cache": draft_cache,
            "cache_seqlens": torch.tensor([0], dtype = torch.int32), "target_hidden": p["export_states"][-1],
        })
        assert mtp_out.shape == (1, 18, 256) and torch.isfinite(mtp_out).all()

        # Calibration capture on Flash MoE block (activate_all_experts + logit bias)
        capture_H = {}
        x_in = torch.randn((1, 4, 3, 256), device = device, dtype = torch.float)
        moe_blk.forward(x_in, params = {
            "attn_mode": "flash_attn_nc", "capture": capture_H,
            "activate_all_experts": True, "capture_only": True,
        })
        for lin in moe_blk:
            if isinstance(lin, _Linear) and lin.qmap is not None:
                assert lin.qmap in capture_H, f"Missing capture_H for {lin.key} ({lin.qmap})"
    finally:
        draft.unload()
        model.unload()


@pytest.mark.parametrize("quant,sysmem", [(False, False), (False, True), (True, True)])
@torch.inference_mode()
def test_nemochonk_dsa_bc_attn_and_hot_cache(quant, sysmem, device):
    """BC_Attention + DSAIndexer (NoPE) + QSAHotCache parity against eager path across dense,
    threshold-crossing, sparse, multi-query (MTP verify), and mixed-length batched decode."""
    from exllamav3.modules import Attention, Linear, LayerNorm
    from exllamav3.modules.qsa_indexer import DSAIndexer
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from exllamav3.modules.quant.fp16 import LinearFP16
    from exllamav3.modules.attention_fn import bc_attn as bc_mod
    from exllamav3.cache import CacheLayer_fp16, CacheLayer_quant
    from testlib.compare import assert_rel_close
    from testlib.exl3 import rand_scale, rand_trellis

    # Non-power-of-two hidden_size (384 = 3 * 128) exercises masked _dsa_layernorm_kernel
    H, qh, kvh, hd = 384, 16, 1, 128
    idx_h, idx_d, topk = 4, 64, 64
    max_tok = 1024
    gen = torch.Generator().manual_seed(17)

    def make_exl3(key, in_f, out_f, out_dtype = torch.half):
        lin = Linear(None, key, in_f, out_f, qmap = None, out_dtype = out_dtype)
        lin.inner = LinearEXL3(
            config = None, in_features = in_f, out_features = out_f,
            suh = rand_scale(in_f, gen).to(device), svh = rand_scale(out_f, gen).to(device),
            trellis = rand_trellis(in_f, out_f, 4, gen).to(device),
            mcg = None, mul1 = torch.zeros(1, dtype = torch.uint32, device = device),
            out_dtype = out_dtype, key = key,
        )
        lin.quant_type = "exl3"
        lin.device = device
        return lin

    def make_fp16(key, in_f, out_f):
        lin = Linear(None, key, in_f, out_f, qmap = None, out_dtype = torch.half, pad_to = 1)
        w = (torch.randn((in_f, out_f), generator = gen) * 0.05).half().to(device).contiguous()
        lin.inner = LinearFP16(in_f, out_f, w, None, in_f, out_f, 0, 0, out_dtype = torch.half, key = key)
        lin.quant_type = "fp16"
        lin.device = device
        return lin

    def make_ln(key, dim):
        ln = LayerNorm(None, key, 1e-6, out_dtype = torch.half)
        ln.weight = (torch.ones(dim) + 0.05 * torch.randn(dim, generator = gen)).half().to(device)
        ln.bias = (0.02 * torch.randn(dim, generator = gen)).half().to(device)
        ln.device = device
        return ln

    dsa = DSAIndexer(
        config = None, key = "m", hidden_size = H, n_heads = idx_h, head_dim = idx_d,
        token_budget = topk, norm_eps = 1e-6,
        submodules = {
            "q_input_norm": make_ln("m.qn", H),
            "wq_b": make_fp16("m.wqb", H, idx_h * idx_d),
            "wk": make_fp16("m.wk", H, idx_d),
            "k_norm": make_ln("m.kn", idx_d),
            "weights_proj": make_fp16("m.wp", H, idx_h),
        },
    )
    dsa.device = device
    attn = Attention(
        config = None, key = "m", layer_idx = 0, hidden_size = H, head_dim = hd,
        num_q_heads = qh, num_kv_heads = kvh, rope_settings = None, sm_scale = None,
        q_proj = make_exl3("m.q", H, qh * hd),
        k_proj = make_exl3("m.k", H, kvh * hd),
        v_proj = make_exl3("m.v", H, kvh * hd),
        o_proj = make_exl3("m.o", qh * hd, H, out_dtype = torch.float),
        out_dtype = torch.float,
        qsa_indexer = dsa,
    )
    attn.device = device
    attn.bc_attn = {}

    if quant:
        cls, kw = attn.cache_layer_type(CacheLayer_quant, {"k_bits": 4, "v_bits": 4})
    else:
        cls, kw = attn.cache_layer_type(CacheLayer_fp16, {})
    bc_kw = dict(kw)
    if sysmem:
        bc_kw["sysmem"] = True
        bc_kw["hot_tokens"] = 512

    layer_bc = cls(None, attn, 0, max_tok, **bc_kw)
    layer_ref = cls(None, attn, 0, max_tok, **kw)
    layer_bc.alloc(device)
    layer_ref.alloc(device)
    try:
        bca = bc_mod.build_bc_attn(attn, layer_bc)
        assert bca is not None and bca.qsa and bca.qsa_dsa
        assert (bca.hot is not None) == sysmem

        # (bsz, q_len, init_lens, n_steps): covers dense, crossing topk=64, sparse, MTP verify, mixed batch
        cases = [
            (1, 1, [62], 6),        # dense -> crosses topk=64 -> sparse (graph warmup, capture, replay)
            (1, 2, [100], 4),       # sparse MTP verify (q_len=2)
            (2, 1, [30, 100], 4),   # mixed-length batch (one < topk, one > topk)
        ]
        for bsz, q_len, init_lens, n_steps in cases:
            pages_per_seq = (max_tok // 256) // bsz
            bt = torch.arange(bsz * pages_per_seq, dtype = torch.int32, device = device).view(bsz, pages_per_seq)
            for b, L in enumerate(init_lens):
                x0 = (torch.randn((1, L, H), generator = gen) * 0.2).half().to(device)
                cs0 = torch.tensor([0], dtype = torch.int32)
                for lyr in (layer_bc, layer_ref):
                    attn.forward(x0, {
                        "cache": lyr, "block_table": bt[b:b+1].contiguous(),
                        "cache_seqlens": cs0, "attn_mode": "flash_attn", "position": 0,
                    })
            if layer_bc.hot is not None:
                layer_bc.hot.reset()

            seqlens = torch.tensor(init_lens, dtype = torch.int32)
            for _ in range(n_steps):
                x = (torch.randn((bsz, q_len, H), generator = gen) * 0.2).half().to(device)
                attn.bc_attn[id(layer_bc)] = bca
                y_bc = attn.forward(x, {
                    "cache": layer_bc, "block_table": bt,
                    "cache_seqlens": seqlens.clone(), "attn_mode": "flash_attn", "position": int(seqlens[0]),
                })
                attn.bc_attn[id(layer_ref)] = False
                y_ref = attn.forward(x, {
                    "cache": layer_ref, "block_table": bt,
                    "cache_seqlens": seqlens.clone(), "attn_mode": "flash_attn", "position": int(seqlens[0]),
                })
                assert_rel_close(y_bc, y_ref, 5e-3)
                seqlens += q_len

        if layer_bc.hot is not None:
            st = layer_bc.hot.state.cpu().tolist()
            assert st[4] > 0, "QSAHotCache recorded 0 lookups"
            assert st[3] < st[4], "QSAHotCache had 0% hit rate"
            assert st[5] == 0, f"QSAHotCache had {st[5]} fill failures"
    finally:
        attn.bc_attn.clear()
        layer_bc.free()
        layer_ref.free()


@pytest.mark.parametrize("quant,sysmem,compand_a", [
    (False, False, 0.0),
    (False, True, 0.0),
    (True, False, 0.0),
    (True, True, 0.0),
    (True, True, 0.5),
])
@torch.inference_mode()
def test_nemochonk_dsa_sparse_prefill_union_parity(quant, sysmem, compand_a, device):
    """DSAIndexer sparse prefill union + stage_unique / _union_dequant_slabs matches row-gather."""
    from exllamav3.modules import Attention, Linear, LayerNorm
    from exllamav3.modules.qsa_indexer import DSAIndexer
    from exllamav3.modules.quant.fp16 import LinearFP16
    from exllamav3.modules.attention_fn import qsa_triton as qt
    from exllamav3.cache import CacheLayer_fp16, CacheLayer_quant

    H, qh, kvh, hd = 256, 16, 1, 128
    idx_h, idx_d, topk = 4, 64, 64
    max_tok = 512
    gen = torch.Generator().manual_seed(23)

    def make_fp16(key, in_f, out_f, out_dtype = torch.half):
        lin = Linear(None, key, in_f, out_f, qmap = None, out_dtype = out_dtype, pad_to = 1)
        w = (torch.randn((in_f, out_f), generator = gen) * 0.05).half().to(device).contiguous()
        lin.inner = LinearFP16(in_f, out_f, w, None, in_f, out_f, 0, 0, out_dtype = out_dtype, key = key)
        lin.quant_type = "fp16"
        lin.device = device
        return lin

    def make_ln(key, dim):
        ln = LayerNorm(None, key, 1e-6, out_dtype = torch.half)
        ln.weight = (torch.ones(dim) + 0.05 * torch.randn(dim, generator = gen)).half().to(device)
        ln.bias = (0.02 * torch.randn(dim, generator = gen)).half().to(device)
        ln.device = device
        return ln

    dsa = DSAIndexer(
        config = None, key = "m", hidden_size = H, n_heads = idx_h, head_dim = idx_d,
        token_budget = topk, norm_eps = 1e-6,
        submodules = {
            "q_input_norm": make_ln("m.qn", H),
            "wq_b": make_fp16("m.wqb", H, idx_h * idx_d),
            "wk": make_fp16("m.wk", H, idx_d),
            "k_norm": make_ln("m.kn", idx_d),
            "weights_proj": make_fp16("m.wp", H, idx_h),
        },
    )
    dsa.device = device
    attn = Attention(
        config = None, key = "m", layer_idx = 0, hidden_size = H, head_dim = hd,
        num_q_heads = qh, num_kv_heads = kvh, rope_settings = None, sm_scale = None,
        q_proj = make_fp16("m.q", H, qh * hd),
        k_proj = make_fp16("m.k", H, kvh * hd),
        v_proj = make_fp16("m.v", H, kvh * hd),
        o_proj = make_fp16("m.o", qh * hd, H, out_dtype = torch.float),
        out_dtype = torch.float,
        qsa_indexer = dsa,
    )
    attn.device = device

    if quant:
        cls, kw = attn.cache_layer_type(CacheLayer_quant, {"k_bits": 6, "v_bits": 6, "compand_a": compand_a})
    else:
        cls, kw = attn.cache_layer_type(CacheLayer_fp16, {})
    kw = dict(kw)
    if sysmem:
        kw["sysmem"] = True
        kw["hot_tokens"] = 0
    layer = cls(None, attn, 0, max_tok, **kw)
    layer.alloc(device)
    bt = torch.arange(max_tok // 256, dtype = torch.int32, device = device).unsqueeze(0)
    try:
        x0 = (torch.randn((1, 128, H), generator = gen) * 0.2).half().to(device)
        x1 = (torch.randn((1, 128, H), generator = gen) * 0.2).half().to(device)
        attn.forward(x0, {
            "cache": layer, "block_table": bt,
            "cache_seqlens": torch.tensor([0], dtype = torch.int32),
            "attn_mode": "flash_attn", "position": 0,
        })
        p1 = {
            "cache": layer, "block_table": bt,
            "cache_seqlens": torch.tensor([128], dtype = torch.int32),
            "attn_mode": "flash_attn", "position": 128,
        }
        prev = qt._qsa_union_enable
        try:
            qt._qsa_union_enable = True
            y_union = attn.forward(x1, dict(p1))
            qt._qsa_union_enable = False
            y_rows = attn.forward(x1, dict(p1))
        finally:
            qt._qsa_union_enable = prev
        torch.testing.assert_close(y_union.float(), y_rows.float(), rtol = 1e-2, atol = 1e-2)
    finally:
        layer.free()


@torch.inference_mode()
def test_mlp_clamped_relu2_ext_and_fallback(device):
    """MLP clamped_relu2 matches _clamped_relu2_ref on both the ext.clamped_relu2_mul fast path
    (contiguous fp16/fp32, even numel) and the torch fallback (non-contiguous / odd numel)."""
    from exllamav3.modules.mlp import MLP
    mlp = MLP(
        config = None,
        key = "m",
        hidden_size = 64,
        intermediate_size = 128,
        key_up = "m.up",
        key_down = "m.down",
        activation_fn = "clamped_relu2",
        act_limit = 16.0,
    )
    torch.manual_seed(0)
    # Contiguous fp16 fast path
    x16 = (torch.randn(16, 128, device = device) * 10.0).half()
    ref16 = _clamped_relu2_ref(x16, 16.0).half()
    y16 = mlp.activation_fn_call(x16.clone())
    assert y16.dtype == torch.half
    torch.testing.assert_close(y16, ref16, rtol = 1e-3, atol = 1e-3)

    # Contiguous fp32 fast path (emits fp16)
    x32 = torch.randn(16, 128, device = device, dtype = torch.float) * 10.0
    ref32 = _clamped_relu2_ref(x32, 16.0).half()
    y32 = mlp.activation_fn_call(x32)
    assert y32.dtype == torch.half
    torch.testing.assert_close(y32, ref32, rtol = 1e-3, atol = 1e-3)

    # Fallback: non-contiguous view and odd numel
    x_nc = x16[:, ::2]
    assert not x_nc.is_contiguous()
    torch.testing.assert_close(mlp.activation_fn_call(x_nc), _clamped_relu2_ref(x_nc, 16.0).half(), rtol = 1e-3, atol = 1e-3)
    x_odd = (torch.randn(1, 33, device = device) * 10.0).half()
    torch.testing.assert_close(mlp.activation_fn_call(x_odd), _clamped_relu2_ref(x_odd, 16.0).half(), rtol = 1e-3, atol = 1e-3)
