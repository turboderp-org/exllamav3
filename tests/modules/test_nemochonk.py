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


def _build_synthetic_nemochonk(tmp_path, dsa_topk = 16, include_mtp = True, include_vision = True):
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
            "gdp_decay_lower_bound": None,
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
            "moe_router_bias_space": "score",
            "moe_shortcut_pos1": True,
            "moe_packed_mxfp4": True,
            "mtp_num_hidden_layers": 1 if include_mtp else 0,
            "mtp_depth": 3,
            "mtp_is_moe": True,
            "mtp_shortcut_moe": True,
            "mtp_dsa_topk": dsa_topk,
            "mtp_dsa_n_heads": dsa_h,
            "mtp_dsa_head_dim": dsa_d,
            "mtp_dsa_norm_eps": 1e-6,
        },
    }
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

    def add_moe(t, pfx, has_reader = True):
        if has_reader:
            t[f"{pfx}.shortcut_moe_reader.read_logit"] = rbf((S,), 0.5)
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
        add_moe(t, "mtp.layers.0.ffn", has_reader = False)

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
    torch.testing.assert_close(torch.cat([out_pf, out_dec], dim = 1), out_nc, rtol = 2e-2, atol = 2e-2)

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
    torch.testing.assert_close(torch.cat([out_q_pf, out_q_dec], dim = 1), out_nc, rtol = 5e-2, atol = 5e-2)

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
