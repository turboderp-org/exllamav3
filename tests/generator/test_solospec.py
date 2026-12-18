"""
Unit tests for SoloSpec chain-mode self-speculative diffusion drafting:
  - Directory auto-detection (Config.from_directory -> SoloSpecConfig -> Model.from_config -> SoloSpecModel)
  - Soft-embedding block construction (anchor + top-k carry + mask padding) on both CPU and CUDA embeddings
  - Foreign-LoRA guard in SoloSpecModel.attach_to()
  - GDNState.discard() (prefix=0 conv-only rewind leaving base_row untouched)
  - BC_Attention separate non-causal dense regime (regime=2) without clobbering causal slots
"""

import json
import types
import pytest
import torch

from exllamav3 import Config, Model
from exllamav3.architecture.solospec import SoloSpecConfig, SoloSpecModel, is_solospec_dir
from exllamav3.cache.cache import FP16_STATE_FORMAT
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.gated_delta_net import GDNLayerState, GDNState


def _write_solospec_dir(tmp_path, depth = 31, r = 128, alpha = 256):
    d = tmp_path / "solospec_adapter"
    d.mkdir()
    with open(d / "adapter_config.json", "w", encoding = "utf8") as f:
        json.dump({
            "peft_type": "LORA",
            "r": r,
            "lora_alpha": alpha,
            "target_modules": ["o_proj", "out_proj"],
        }, f)
    with open(d / "manifest.json", "w", encoding = "utf8") as f:
        json.dump({"format": "SoloSpec two-pass LoRA and LiteTree"}, f)
    lt = d / "litetree"
    lt.mkdir()
    with open(lt / "config.json", "w", encoding = "utf8") as f:
        json.dump({"depth": depth, "K": 20}, f)
    return d


def test_solospec_config_and_model_detection(tmp_path):
    d = _write_solospec_dir(tmp_path, depth = 31, r = 128, alpha = 256)
    assert is_solospec_dir(str(d))

    # Plain non-SoloSpec PEFT dir without manifest/marker must not be auto-detected as SoloSpec
    plain = tmp_path / "plain_lora"
    plain.mkdir()
    with open(plain / "adapter_config.json", "w", encoding = "utf8") as f:
        json.dump({"peft_type": "LORA", "r": 16, "lora_alpha": 32}, f)
    assert not is_solospec_dir(str(plain))

    cfg = Config.from_directory(str(d))
    assert isinstance(cfg, SoloSpecConfig)
    assert cfg.block_size == 32
    assert cfg.lora_r == 128 and cfg.lora_alpha == 256.0
    assert cfg.mask_token == "<|fim_pad|>"

    model = Model.from_config(cfg)
    assert isinstance(model, SoloSpecModel)
    assert model.modules == []
    assert model.caps["load_with_target"] is True
    assert model.caps["solospec_draft"] is True
    assert model.caps["draft_uses_target_cache"] is True
    assert model.caps["block_draft"] is True
    assert model.caps["default_draft_size"] == 15
    assert model.draft_verifier_params == {"use_lora": False}


@pytest.mark.parametrize("embed_on_cuda", [False, True])
@torch.inference_mode()
def test_solospec_build_draft_embeddings(tmp_path, device, embed_on_cuda):
    d = _write_solospec_dir(tmp_path)
    cfg = Config.from_directory(str(d))
    dm = Model.from_config(cfg)

    vocab, hidden = 64, 16
    mask_id = 63
    edev = device if embed_on_cuda else torch.device("cpu")
    weight = torch.randn((vocab, hidden), dtype = torch.half, device = edev)

    class DummyEmbed:
        def __init__(self):
            self.device = edev
            self.vocab_size = vocab
        def forward(self, ids, params):
            return torch.nn.functional.embedding(ids.to(edev), weight)

    dummy_target = types.SimpleNamespace(modules = [DummyEmbed()])
    dm.mask_token_id = mask_id

    anchor_ids = torch.tensor([[3], [7]], dtype = torch.long)
    # Row 0 has a 2-position top-3 carry (placed on CUDA to exercise D2H safety when edev is CPU)
    c_ids = torch.tensor([[1, 2, 4], [5, 6, 8]], dtype = torch.long, device = device)
    c_w = torch.tensor([[0.5, 0.3, 0.2], [0.7, 0.2, 0.1]], dtype = torch.float32, device = device)
    out = dm.build_draft_embeddings(dummy_target, anchor_ids, [(c_ids, c_w), None], draft_width = 6)

    assert out.shape == (2, 6, hidden) and out.device == edev
    # Pos 0: anchor embeddings
    assert torch.equal(out[0, 0], weight[3])
    assert torch.equal(out[1, 0], weight[7])
    # Row 0 pos 1..2: weighted soft carry
    exp1 = (weight[c_ids[0].to(edev)] * c_w[0].to(edev, dtype = torch.half).unsqueeze(-1)).sum(dim = 0)
    exp2 = (weight[c_ids[1].to(edev)] * c_w[1].to(edev, dtype = torch.half).unsqueeze(-1)).sum(dim = 0)
    assert torch.allclose(out[0, 1], exp1, atol = 1e-3)
    assert torch.allclose(out[0, 2], exp2, atol = 1e-3)
    # Remaining positions: mask embedding
    for p in (3, 4, 5):
        assert torch.equal(out[0, p], weight[mask_id])
    for p in (1, 2, 3, 4, 5):
        assert torch.equal(out[1, p], weight[mask_id])


@pytest.mark.parametrize("draft_width", [8, 16])
@torch.inference_mode()
def test_gdn_state_discard_restores_conv_and_preserves_base_row(device, draft_width):
    """Verify GDNState.discard() (prefix=0 rewind) restores conv_state bit-exact and keeps
    base_row untouched without flipping parity, for both partial and full history widths."""
    fdim_qkv = 256
    conv_k = 4
    num_v_heads, k_dim, v_dim = 4, 64, 64
    max_history = 16

    dummy_mod = types.SimpleNamespace(
        fdim_qkv = fdim_qkv,
        conv_kernel_size = conv_k,
        num_k_heads = 2,
        num_v_heads = num_v_heads,
        k_head_dim = k_dim,
        v_head_dim = v_dim,
        kda = False,
        layer_idx = 0,
    )
    layer_state = GDNLayerState(
        dummy_mod, max_batch_size = 1, max_history = max_history, cache_id = 1, state_format = FP16_STATE_FORMAT
    )
    layer_state.alloc(device)

    # Seed initial committed conv tail and base recurrent row
    g = torch.Generator(device = device).manual_seed(123)
    init_conv = torch.randn((1, fdim_qkv, conv_k), generator = g, device = device, dtype = torch.bfloat16)
    init_rec = torch.randn((1, num_v_heads, k_dim, v_dim), generator = g, device = device, dtype = torch.half)
    layer_state.conv_state[:, :, :conv_k].copy_(init_conv)
    layer_state.recurrent_state[0].copy_(init_rec)

    dummy_cache = types.SimpleNamespace(
        model = types.SimpleNamespace(loaded_tp = False),
        get_all_recurrent_layers = lambda: {(0, 0): layer_state},
    )
    st = GDNState(cache = dummy_cache, slot = 0, position = 10, clear = False, test_state = True)
    assert st.base_row() == 0 and st.scratch_row() == 1

    # Simulate a speculative draft pass of length `draft_width` (history=True):
    # conv1d_update shifts old conv tail into ring history and writes new inputs; scratch_row gets mutated
    x_in = torch.randn((1, fdim_qkv, draft_width), generator = g, device = device, dtype = torch.bfloat16)
    w_conv = torch.randn((fdim_qkv, conv_k), generator = g, device = device, dtype = torch.bfloat16)
    slots = torch.zeros((1,), dtype = torch.int32, device = device)
    out = torch.empty((1, draft_width, fdim_qkv), device = device, dtype = torch.bfloat16)
    ext.cuda_causal_conv1d_update(x_in, layer_state.conv_state, slots, w_conv, None, out, True, True)
    layer_state.recurrent_state[st.scratch_row()].fill_(42.0)
    layer_state.staged_views(1, draft_width)
    st.position += draft_width
    st.last_history = draft_width - 1
    st.spec_row = 0
    st.spec_shape = (1, draft_width, 1)

    st.discard()

    assert st.position == 10
    assert st.last_history == 0
    assert st.parity == 0
    assert torch.equal(layer_state.conv_state[:, :, :conv_k], init_conv)
    assert torch.equal(layer_state.recurrent_state[st.base_row()], init_rec)


@torch.inference_mode()
def test_sparse_head_exclude_ids_and_lm_head_argmax_suppress(device):
    """SparseHead exclude_ids keeps mask_token_id out of the sparse subset even if observed,
    and Model.lm_head_argmax suppresses suppress_token_id on full-head and probe paths."""
    from exllamav3.modules.linear import Linear
    from exllamav3.modules.quant import LinearFP16

    k, n = 128, 256
    mask_id = 7
    w = torch.randn((k, n), dtype = torch.half, device = device)
    # Give mask_id a huge column norm so it would dominate argmax if not excluded/suppressed
    w[:, mask_id] = 10.0

    lin = Linear(None, "lm_head", k, n, pad_to = 128, out_dtype = torch.float)
    lin.device = device
    lin.inner = LinearFP16(k, n, w, None, k, n, 0, 0, out_dtype = torch.float, key = "lm_head")
    lin.quant_type = "fp16"

    sh = lin.make_sparse_head(64, n, rebuild_interval = 1, min_evidence = 1.0, exclude_ids = [mask_id])
    # Heavily observe mask_id alongside normal tokens; mask_id must never enter the active subset
    sh.observe(torch.tensor([mask_id] * 50 + list(range(20)), dtype = torch.long), weight = 1.0)
    sh.maintain()
    assert sh.member[mask_id].item() == -1
    assert sh.n_active > 0

    dummy_model = types.SimpleNamespace(
        loaded_tp = False,
        logit_layer_idx = 0,
        modules = [lin],
        config = types.SimpleNamespace(vocab_size = n, unpadded_vocab_size = n),
    )
    x = torch.ones((1, 4, k), dtype = torch.half, device = device)

    # Full-head path suppresses mask_id
    p_full = {"sparse_head": False, "suppress_token_id": mask_id, "export_draft_conf": True}
    ids_full = Model.lm_head_argmax(dummy_model, x, p_full)
    assert (ids_full != mask_id).all()
    assert p_full["draft_conf"].shape == (1, 4)

    # Sparse path never picks mask_id either (excluded from subset)
    p_sparse = {"sparse_head": True, "suppress_token_id": mask_id, "export_draft_conf": True}
    ids_sparse = Model.lm_head_argmax(dummy_model, x, p_sparse)
    assert (ids_sparse != mask_id).all()
    assert p_sparse["draft_conf"].shape == (1, 4)

