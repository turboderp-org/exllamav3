"""
Nanbeige looped transformer (NanbeigeForCausalLM) and looped-target DFlash2 support:
- Config parsing (num_loops, loop_loss_weights override, skip_loop_final_norm, head_dim != hidden/heads),
  loop_layer_map(), and loop_tap_exports().
- Model construction, prepare_layer_map() inter-loop model.norm insertion (fp32 between passes, fp16 before
  lm_head), per-(layer, pass) KV cache instance separation, prefill stop point, and conversion_schedule().
- Forward parity against modeling_nanbeige.py reference loop (both skip_loop_final_norm=False and True)
  and exact execution-order tap capture across loop passes.
- DFlash2 attachment to Nanbeige (embed_modules=1, no final-norm tap, 0-based virtual layer taps),
  autosplit tap budgeting (including repeated physical layers tapped on both passes), and clean re-attach
  between Inkling2 and Nanbeige targets.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from exllamav3.architecture.architectures import ARCHITECTURES
from exllamav3.architecture.dflash2 import DFlash2Model
from exllamav3.architecture.nanbeige import NanbeigeConfig, NanbeigeModel, _LoopRMSNorm
from exllamav3.model.config import Config
from exllamav3.model.model import Model
from exllamav3.model.model_ls import _autosplit_tap_counts
from exllamav3.modules import RMSNorm


def _write_nanbeige_dir(tmp_path, **overrides):
    cfg = {
        "architectures": ["NanbeigeForCausalLM"],
        "model_type": "nanbeige",
        "vocab_size": 166144,
        "hidden_size": 3072,
        "intermediate_size": 10752,
        "num_hidden_layers": 22,
        "num_attention_heads": 48,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-5,
        "rope_theta": 120000000,
        "max_position_embeddings": 524288,
        "tie_word_embeddings": False,
        "num_loops": 2,
        "loop_loss_weights": [],
        "skip_loop_final_norm": False,
        "bos_token_id": 166100,
        "eos_token_id": 166101,
        "pad_token_id": 0,
    }
    cfg.update(overrides)
    tmp_path.mkdir(parents = True, exist_ok = True)
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding = "utf8")
    # Minimal valid empty safetensors file (8-byte header length 2 + "{}")
    (tmp_path / "model.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    return str(tmp_path)


def _drafter(target_layer_ids = None, vocab_size: int = 166144, hidden_size: int = 3072, mask_token_id: int = 166143):
    model = object.__new__(DFlash2Model)
    model.caps = {}
    model.config = SimpleNamespace(
        vocab_size = vocab_size,
        hidden_size = hidden_size,
        mask_token_id = mask_token_id,
        target_layer_ids = list(target_layer_ids if target_layer_ids is not None else [1, 10, 22, 32, 40]),
        output_multiplier = 1.0,
        final_logit_softcapping = 0.0,
        selector_softcap_mode = "before_correction",
    )
    model.input_layer = SimpleNamespace(embed_modules = 1, attached_model = None)
    model.draft_verifier_params = {"export_state_layers": set(model.config.target_layer_ids)}
    model.attached_model = None
    return model


@pytest.mark.nogpu
def test_nanbeige_architecture_registered():
    assert "NanbeigeForCausalLM" in ARCHITECTURES
    entry = ARCHITECTURES["NanbeigeForCausalLM"]
    assert entry["config_class"] is NanbeigeConfig
    assert entry["model_class"] is NanbeigeModel


@pytest.mark.nogpu
def test_nanbeige_config_parsing_and_loop_map(tmp_path):
    d = _write_nanbeige_dir(tmp_path)
    cfg = Config.from_directory(d)
    assert isinstance(cfg, NanbeigeConfig)
    assert cfg.hidden_size == 3072
    assert cfg.head_dim == 128
    assert cfg.num_q_heads == 48
    assert cfg.num_kv_heads == 8
    assert cfg.num_hidden_layers == 22
    assert cfg.num_loops == 2
    assert cfg.skip_loop_final_norm is False
    assert cfg.rope_settings.rope_theta == 120000000.0
    assert cfg.loop_layer_map() == list(range(22)) * 2
    assert cfg.loop_tap_exports([1, 10, 22, 32, 40]) == [(1, 0), (10, 0), (0, 1), (10, 1), (18, 1)]

    # Non-empty loop_loss_weights overrides num_loops (matching modeling_nanbeige._get_num_loops)
    d3 = _write_nanbeige_dir(tmp_path / "l3", num_loops = 1, loop_loss_weights = [0.5, 1.0])
    cfg3 = Config.from_directory(d3)
    assert cfg3.num_loops == 3
    assert cfg3.loop_layer_map() == list(range(22)) * 3
    assert cfg3.loop_tap_exports([0, 22, 44, 65]) == [(0, 0), (0, 1), (0, 2), (21, 2)]

    # Non-looped variant
    d1 = _write_nanbeige_dir(tmp_path / "l1", num_loops = 1, loop_loss_weights = [])
    cfg1 = Config.from_directory(d1)
    assert cfg1.num_loops == 1
    assert cfg1.loop_layer_map() is None
    assert cfg1.loop_tap_exports([0, 21]) == [(0, 0), (21, 0)]

    # Rejects out-of-bounds virtual layer IDs, empty tap lists, and duplicate tap IDs
    with pytest.raises(ValueError, match = "outside"):
        cfg.loop_tap_exports([1, 44])
    with pytest.raises(ValueError, match = "outside"):
        cfg.loop_tap_exports([-1])
    with pytest.raises(ValueError, match = "empty"):
        cfg.loop_tap_exports([])
    with pytest.raises(ValueError, match = "unique"):
        cfg.loop_tap_exports([1, 10, 10])


@pytest.mark.nogpu
def test_nanbeige_model_fwd_modules_kv_instances_and_schedule(tmp_path):
    # skip_loop_final_norm = False (Nanbeige4.3-3B default)
    cfg = Config.from_directory(_write_nanbeige_dir(tmp_path / "norm_on"))
    model = Model.from_config(cfg)
    assert isinstance(model, NanbeigeModel)
    assert len(model.modules) == 25  # embed + 22 layers + norm + lm_head
    assert isinstance(model.modules[model.logit_layer_idx - 1], _LoopRMSNorm)

    # Every physical layer has two distinct KV cache instances: pass 0 and pass 1
    for layer_idx in range(22):
        assert model.get_layer_instances(layer_idx) == [(layer_idx, 0), (layer_idx, 1)]

    # fwd_modules: embed (1) + pass0 (22) + inter-loop norm (1) + pass1 (22) + final norm (1) + lm_head (1) = 48
    assert len(model.fwd_modules) == 48
    assert model.fwd_modules[0][0].key == "model.embed_tokens"
    assert [(m.layer_idx, inst) for m, inst, _ in model.fwd_modules[1:23]] == [(i, 0) for i in range(22)]
    assert model.fwd_modules[23][0].key == "model.norm"
    assert model.fwd_modules[23][1] == 1  # inter-loop norm runs with instance > 0
    assert [(m.layer_idx, inst) for m, inst, _ in model.fwd_modules[24:46]] == [(i, 1) for i in range(22)]
    assert model.fwd_modules[46][0].key == "model.norm"
    assert model.fwd_modules[46][1] == 0  # final norm runs with instance == 0
    assert model.fwd_modules[47][0].key == "lm_head"

    # Prefill runs through pass 0, inter-loop norm, and pass 1 up to last KV layer (22, 1)
    assert model.last_kv_module_idx == 22
    assert model.last_kv_module_idx_instance == (22, 1)
    assert model.last_kv_end == 46

    # Conversion schedule captures pass 0 + inter-loop norm (instance=1), then quantizes on pass 1
    sched = model.conversion_schedule()
    assert sched[0] == (0, 0, "full")
    assert sched[1:23] == [(i, 0, "capture") for i in range(1, 23)]
    assert sched[23] == (23, 1, "capture")
    assert sched[24:46] == [(i, 1, "full") for i in range(1, 23)]
    assert sched[46] == (23, 0, "full")
    assert sched[47] == (24, 0, "full")

    # skip_loop_final_norm = True: no inter-loop norm inserted, plain RMSNorm used
    cfg_skip = Config.from_directory(_write_nanbeige_dir(tmp_path / "norm_off", skip_loop_final_norm = True))
    model_skip = Model.from_config(cfg_skip)
    assert type(model_skip.modules[model_skip.logit_layer_idx - 1]) is RMSNorm
    assert len(model_skip.fwd_modules) == 47
    assert [(m.layer_idx, inst) for m, inst, _ in model_skip.fwd_modules[1:45]] == (
        [(i, 0) for i in range(22)] + [(i, 1) for i in range(22)]
    )
    assert model_skip.fwd_modules[45][0].key == "model.norm"
    assert model_skip.last_kv_end == 45
    sched_skip = model_skip.conversion_schedule()
    assert len(sched_skip) == 47
    assert sched_skip[1:23] == [(i, 0, "capture") for i in range(1, 23)]
    assert sched_skip[23:45] == [(i, 1, "full") for i in range(1, 23)]
    assert sched_skip[45] == (23, 0, "full")
    assert sched_skip[46] == (24, 0, "full")

    # Custom user layer_map is rejected when num_loops > 1
    cfg_bad = Config.from_directory(_write_nanbeige_dir(tmp_path / "bad_lm"), layer_map = "0..10")
    with pytest.raises(AssertionError, match = "layer map"):
        Model.from_config(cfg_bad)


@pytest.mark.nogpu
def test_loop_rms_norm_dtypes_and_export_suppression():
    norm = _LoopRMSNorm(config = None, key = "model.norm", rms_norm_eps = 1e-5, out_dtype = torch.half)
    calls = []

    def fake_super_forward(self, x, params, out_dtype = None, residual = None, residual_in = None):
        calls.append((out_dtype, set(params.get("export_state_norm_keys", ())) if params else set()))
        y = x.to(out_dtype or self.out_dtype)
        if params and self.key in params.get("export_state_norm_keys", ()):
            params.setdefault("export_states", []).append(y.half())
        return y

    x = torch.ones(1, 2, 4, dtype = torch.float32)
    with patch.object(RMSNorm, "forward", fake_super_forward):
        # Intermediate pass (layer_instance=1): fp32 output and no norm export
        p = {"layer_instance": 1, "export_state_norm_keys": {"model.norm"}}
        y_mid = norm.forward(x, p)
        assert y_mid.dtype == torch.float32
        assert "export_states" not in p
        assert p["export_state_norm_keys"] == {"model.norm"}  # caller params not mutated

        # Final pass (layer_instance=0): fp16 output and honors export_state_norm_keys
        p["layer_instance"] = 0
        y_final = norm.forward(x, p)
        assert y_final.dtype == torch.float16
        assert len(p["export_states"]) == 1

        # Autosplit pass (no layer_instance) and explicit layer_instance=None: fp16 output
        y_auto = norm.forward(x, {"autosplit_measure": True})
        assert y_auto.dtype == torch.float16
        y_none = norm.forward(x, {"layer_instance": None})
        assert y_none.dtype == torch.float16

    assert calls == [
        (torch.float32, set()),
        (None, {"model.norm"}),
        (None, set()),
        (None, set()),
    ]

    with pytest.raises(NotImplementedError, match = "_LoopRMSNorm"):
        norm.tp_export(None, None)


@pytest.mark.nogpu
def test_nanbeige_forward_parity_kv_separation_and_tap_capture(tmp_path):
    """
    End-to-end CPU forward_ls and prefill_ls check on a 2-layer, 2-loop NanbeigeModel:
    - Matches modeling_nanbeige.py reference loop for both skip_loop_final_norm=False and True.
    - Verifies pass 0 and pass 1 write distinct KV slots without clobbering.
    - Verifies tapped hidden states arrive in exact virtual execution order [0, 2, 3].
    """
    torch.manual_seed(0)
    dim = 8
    embed_w = torch.randn(16, dim)
    norm_w = torch.randn(dim)
    layer_scales = [torch.randn(dim), torch.randn(dim)]
    head_w = torch.randn(16, dim)

    def ref_rms(x):
        var = x.float().pow(2).mean(dim = -1, keepdim = True)
        return x.float() * torch.rsqrt(var + 1e-5) * norm_w

    class _StubEmbed:
        layer_idx = None
        device = torch.device("cpu")
        caps = {}
        key = "model.embed_tokens"

        def prepare_for_device(self, x, params):
            return x

        def forward(self, x, params):
            return embed_w[x].float()

    class _StubBlock:
        device = torch.device("cpu")
        caps = {}

        def __init__(self, layer_idx: int, kv_log: dict):
            self.layer_idx = layer_idx
            self.key = f"model.layers.{layer_idx}"
            self.kv_log = kv_log

        def prepare_for_device(self, x, params):
            return x

        def forward(self, x, params):
            inst = params.get("layer_instance", 0)
            # Record KV write keyed by (layer_idx, instance); verify pass 0 and pass 1 never collide
            slot = (self.layer_idx, inst)
            assert slot not in self.kv_log, f"KV slot {slot} overwritten in same forward"
            self.kv_log[slot] = x.clone()
            if params.get("prefill") and not (
                params.get("export_state_layers") and slot in params["export_state_layers"]
            ):
                return x
            out = x + torch.sin(x) * layer_scales[self.layer_idx]
            exp = params.get("export_state_layers")
            if exp and ((self.layer_idx in exp and inst == 0) or slot in exp):
                params.setdefault("export_states", []).append(out.half().clone())
            return out

    class _StubLoopNorm(_LoopRMSNorm):
        device = torch.device("cpu")
        caps = {}

        def __init__(self):
            super().__init__(config = None, key = "model.norm", rms_norm_eps = 1e-5, out_dtype = torch.half)
            self.weight = torch.nn.Parameter(norm_w.clone(), requires_grad = False)

        def prepare_for_device(self, x, params):
            return x

    def fake_rms_forward(self, x, params, out_dtype = None, residual = None, residual_in = None):
        y = ref_rms(x).to(out_dtype or self.out_dtype)
        if params and self.key in params.get("export_state_norm_keys", ()):
            params.setdefault("export_states", []).append(y.half())
        return y

    class _StubHead:
        layer_idx = None
        device = torch.device("cpu")
        caps = {"logits_output": True}
        key = "lm_head"

        def prepare_for_device(self, x, params):
            return x

        def forward(self, x, params):
            assert x.dtype == torch.half
            return torch.matmul(x.float(), head_w.T)

    ids = torch.tensor([[1, 5, 3]])
    for skip_norm in (False, True):
        cfg = Config.from_directory(
            _write_nanbeige_dir(
                tmp_path / f"tiny_{skip_norm}",
                vocab_size = 16,
                hidden_size = dim,
                intermediate_size = 16,
                num_hidden_layers = 2,
                num_attention_heads = 2,
                num_key_value_heads = 2,
                head_dim = 4,
                num_loops = 2,
                skip_loop_final_norm = skip_norm,
            )
        )
        kv_log = {}
        cfg.layer_map = cfg.loop_layer_map()
        model = object.__new__(NanbeigeModel)
        model.config = cfg
        model.component = "text"
        model.modules = [
            _StubEmbed(),
            _StubBlock(0, kv_log),
            _StubBlock(1, kv_log),
            _StubLoopNorm(),
            _StubHead(),
        ]
        model.first_block_idx = 1
        model.last_kv_module_idx = 2
        model.logit_layer_idx = 4
        model.prepare_layer_map()

        # Reference modeling_nanbeige.py loop
        h = embed_w[ids].float()
        ref_taps = []
        for loop_idx in range(2):
            for lidx in range(2):
                h = h + torch.sin(h) * layer_scales[lidx]
                if (lidx, loop_idx) in {(0, 0), (0, 1), (1, 1)}:
                    ref_taps.append(h.half().clone())
            if not skip_norm:
                h = ref_rms(h)
        if skip_norm:
            h = ref_rms(h)
        ref_logits = torch.matmul(h.half().float(), head_w.T)

        tap_exports = cfg.loop_tap_exports([0, 2, 3])
        assert tap_exports == [(0, 0), (0, 1), (1, 1)]
        params = {"export_state_layers": set(tap_exports)}
        with patch.object(RMSNorm, "forward", fake_rms_forward):
            logits = model.forward_ls(ids, params)

        torch.testing.assert_close(logits, ref_logits, rtol = 1e-5, atol = 1e-5)
        assert set(kv_log.keys()) == {(0, 0), (1, 0), (0, 1), (1, 1)}
        # Pass 0 and pass 1 saw different hidden states at the same physical layers, both in fp32
        assert kv_log[(0, 0)].dtype == torch.float32
        assert kv_log[(0, 1)].dtype == torch.float32
        assert not torch.allclose(kv_log[(0, 0)], kv_log[(0, 1)])
        assert len(params["export_states"]) == 3
        for got, exp_t in zip(params["export_states"], ref_taps):
            torch.testing.assert_close(got, exp_t)

        # Prefill populates all 4 KV slots and still exports taps
        kv_log.clear()
        p_pre = {"export_state_layers": set(tap_exports)}
        with patch.object(RMSNorm, "forward", fake_rms_forward):
            model.prefill_ls(ids, p_pre)
        assert set(kv_log.keys()) == {(0, 0), (1, 0), (0, 1), (1, 1)}
        assert len(p_pre["export_states"]) == 3


@pytest.mark.nogpu
def test_nanbeige_single_loop_and_three_loop_variants(tmp_path):
    # num_loops == 1: plain non-looped Llama-style layout, plain RMSNorm, plain int DFlash2 taps
    cfg1 = Config.from_directory(_write_nanbeige_dir(tmp_path / "l1", num_loops = 1, loop_loss_weights = []))
    model1 = Model.from_config(cfg1)
    model1.loaded_tp = False
    assert type(model1.modules[model1.logit_layer_idx - 1]) is RMSNorm
    assert len(model1.fwd_modules) == 25
    assert model1.last_kv_module_idx_instance == (22, 0)
    assert model1.last_kv_end == 23
    assert model1.conversion_schedule() == [(i, 0, "full") for i in range(25)]

    draft1 = _drafter(target_layer_ids = [1, 10, 21])
    draft1.attach_to(model1)
    assert draft1.draft_verifier_params == {"export_state_layers": {1, 10, 21}}
    assert "export_state_norm_keys" not in draft1.draft_verifier_params
    assert draft1.input_layer.embed_modules == 1

    bad_draft1 = _drafter(target_layer_ids = [1, 22])
    with pytest.raises(ValueError, match = "outside"):
        bad_draft1.attach_to(model1)
    assert bad_draft1.attached_model is None

    # num_loops == 3 (via loop_loss_weights): two inter-loop norms (instance 1, 2) + final norm (instance 0)
    cfg3 = Config.from_directory(
        _write_nanbeige_dir(tmp_path / "l3", num_loops = 1, loop_loss_weights = [0.5, 1.0])
    )
    model3 = Model.from_config(cfg3)
    model3.loaded_tp = False
    norm_idx = model3.logit_layer_idx - 1
    assert isinstance(model3.modules[norm_idx], _LoopRMSNorm)
    # 1 embed + 22 pass0 + 1 norm(1) + 22 pass1 + 1 norm(2) + 22 pass2 + 1 norm(0) + 1 lm_head = 71
    assert len(model3.fwd_modules) == 71
    assert model3.fwd_modules[23][0].key == "model.norm" and model3.fwd_modules[23][1] == 1
    assert model3.fwd_modules[46][0].key == "model.norm" and model3.fwd_modules[46][1] == 2
    assert model3.fwd_modules[69][0].key == "model.norm" and model3.fwd_modules[69][1] == 0
    assert model3.last_kv_module_idx_instance == (22, 2)
    assert model3.last_kv_end == 69

    sched3 = model3.conversion_schedule()
    assert len(sched3) == 71
    assert sched3[0] == (0, 0, "full")
    assert sched3[1:23] == [(i, 0, "capture") for i in range(1, 23)]
    assert sched3[23] == (norm_idx, 1, "capture")
    assert sched3[24:46] == [(i, 1, "capture") for i in range(1, 23)]
    assert sched3[46] == (norm_idx, 2, "capture")
    assert sched3[47:69] == [(i, 2, "full") for i in range(1, 23)]
    assert sched3[69] == (norm_idx, 0, "full")
    assert sched3[70] == (24, 0, "full")

    draft3 = _drafter(target_layer_ids = [1, 22, 44, 65])
    draft3.attach_to(model3)
    assert draft3.draft_verifier_params == {"export_state_layers": {(1, 0), (0, 1), (0, 2), (21, 2)}}
    assert draft3.input_layer.embed_modules == 1


@pytest.mark.nogpu
def test_dflash2_attach_nanbeige_autosplit_and_reattach(tmp_path):
    cfg = Config.from_directory(_write_nanbeige_dir(tmp_path / "nb"))
    target = Model.from_config(cfg)
    target.loaded_tp = False
    draft = _drafter(target_layer_ids = [1, 10, 22, 32, 40])

    # verifier_params_for resolves looped taps without mutating the unattached drafter
    resolved = draft.verifier_params_for(target)
    assert resolved == {"export_state_layers": {(1, 0), (10, 0), (0, 1), (10, 1), (18, 1)}}
    assert "export_state_norm_keys" not in resolved
    assert draft.attached_model is None
    assert draft.input_layer.embed_modules == 1

    # Autosplit tap budgeting counts physical layer 10 twice (tapped on pass 0 and pass 1)
    assert _autosplit_tap_counts(resolved["export_state_layers"]) == {0: 1, 1: 1, 10: 2, 18: 1}

    # attach_to installs resolved taps and keeps embed_modules = 1 (Nanbeige has no embed_norm)
    draft.attach_to(target)
    assert draft.draft_verifier_params == resolved
    assert "export_state_norm_keys" not in draft.draft_verifier_params
    assert draft.input_layer.embed_modules == 1
    assert draft.attached_model() is target

    # Load_gen resolves unattached Nanbeige DFlash2 taps for autosplit
    unattached = _drafter(target_layer_ids = [1, 10, 22, 32, 40])
    captured = {}

    def fake_autosplit(*args):
        captured["export_state_layers"] = args[15]
        captured["export_state_norm_keys"] = args[18]
        return iter(())

    target._load_autosplit = fake_autosplit
    with patch("torch.cuda.device_count", return_value = 1), \
         patch("torch.cuda.memory_allocated", return_value = 0), \
         patch("exllamav3.model.model.free_mem"), \
         patch("exllamav3.model.model.g_tensor_cache.drop_all"):
        list(target.load_gen(reserve_per_device = [1.0], draft_model = unattached))

    assert captured["export_state_layers"] == {(1, 0), (10, 0), (0, 1), (10, 1), (18, 1)}
    assert captured["export_state_norm_keys"] is None
    assert unattached.attached_model is None

    # Invalid target_layer_id (44 >= 44) rejected without mutating the drafter
    bad_draft = _drafter(target_layer_ids = [1, 10, 22, 32, 44])
    with pytest.raises(ValueError, match = "outside"):
        bad_draft.attach_to(target)
    assert bad_draft.attached_model is None

    # Re-attaching from an Inkling-like target (embed_modules=2 + norm key) to Nanbeige resets both
    draft.draft_verifier_params["export_state_norm_keys"] = {"model.llm.norm"}
    draft.input_layer.embed_modules = 2
    draft.attach_to(target)
    assert "export_state_norm_keys" not in draft.draft_verifier_params
    assert draft.input_layer.embed_modules == 1
