"""
DFlash2 on looped targets (Inkling 2 Mini) and selector_softcap_mode:
- Looped layer-execution tap IDs map to (layer, instance) exports plus the final norm, and anchor/mask tokens
  pass through the target's embedding norm (cleanly reset on re-attach).
- selector_softcap_mode ("before_correction" vs "after_correction") applies the softcap once across dense,
  sparse-head, and tensor-parallel head paths (skipping the head's own cap via head_raw_logits and capping
  exported confidence after the walk when mode is "after_correction").
- Unpadded vocabulary filtering/clamping across dense walk, sparse draft head (construction and top-k),
  and tensor-parallel top-k / argmax.
- Autosplit tap budgeting resolves unattached drafter taps, collapses (layer, instance) tuples (including
  repeated passes on the same layer), and forwards export_state_norm_keys.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from exllamav3.architecture.dflash2 import DFlash2Config, DFlash2Model
from exllamav3.architecture.inkling2_loop_mtp import inkling2_tap_exports
from exllamav3.model.model import Model
from exllamav3.model.model_ls import _autosplit_tap_counts
from exllamav3.model.model_tp import Model_TPMixin
from exllamav3.modules import Linear, RMSNorm
from exllamav3.modules.arch_specific.dflash import DFlashInputLayer
from exllamav3.modules.arch_specific.dflash2 import DFlash2Selector
from exllamav3.modules.sparse_head import SparseHead

# Inkling 2 Mini: 24 layers, layers 6..17 run three times (48 executions)
VISITS = list(range(6)) + list(range(6, 18)) * 3 + list(range(18, 24))


class _NS(SimpleNamespace):
    """Weakref-capable SimpleNamespace for target/model stubs."""
    pass


def _norm(key: str) -> RMSNorm:
    norm = object.__new__(RMSNorm)
    norm.key = key
    return norm


def _looped_target(
    vocab_size: int = 201024,
    unpadded_vocab_size: int = 200058,
    hidden_size: int = 2304,
    embed_norm_key: str = "model.llm.embed_norm",
    final_norm = None,
    loaded_tp: bool = False,
):
    embed = SimpleNamespace(key = "model.llm.embed")
    embed_norm = _norm(embed_norm_key) if embed_norm_key is not None else SimpleNamespace(key = "other")
    norm = _norm("model.llm.norm") if final_norm is None else final_norm
    head = SimpleNamespace(key = "model.llm.unembed", sparse_head = None)
    cfg = SimpleNamespace(
        vocab_size = vocab_size,
        unpadded_vocab_size = unpadded_vocab_size,
        hidden_size = hidden_size,
        num_hidden_layers = 24,
        loop_layer_map = lambda: list(VISITS),
    )
    return _NS(
        config = cfg,
        modules = [embed, embed_norm, norm, head],
        logit_layer_idx = 3,
        loaded_tp = loaded_tp,
    )


def _plain_target(vocab_size: int = 201024, hidden_size: int = 2304, num_hidden_layers: int = 50):
    cfg = SimpleNamespace(
        vocab_size = vocab_size,
        hidden_size = hidden_size,
        num_hidden_layers = num_hidden_layers,
    )
    return _NS(
        config = cfg,
        modules = [SimpleNamespace(key = "embed"), _norm("norm"), SimpleNamespace(key = "lm_head")],
        logit_layer_idx = 2,
        loaded_tp = False,
    )


def _drafter(target_layer_ids = None, mask_token_id: int = 200056):
    model = object.__new__(DFlash2Model)
    model.caps = {}
    model.config = SimpleNamespace(
        vocab_size = 201024,
        hidden_size = 2304,
        mask_token_id = mask_token_id,
        target_layer_ids = list(target_layer_ids or [5, 23, 41, 48]),
        output_multiplier = 1.0,
        final_logit_softcapping = 30.0,
        selector_softcap_mode = "after_correction",
    )
    model.input_layer = SimpleNamespace(embed_modules = 1, attached_model = None)
    model.draft_verifier_params = {"export_state_layers": set(model.config.target_layer_ids)}
    model.attached_model = None
    return model


@pytest.mark.nogpu
def test_looped_target_attach_verifier_params_and_reattach():
    model = _drafter()
    looped = _looped_target()

    # verifier_params_for resolves taps without mutating the unattached drafter
    resolved = model.verifier_params_for(looped)
    assert resolved == {
        "export_state_layers": {(4, 0), (10, 1), (16, 2)},
        "export_state_norm_keys": {"model.llm.norm"},
    }
    assert model.attached_model is None
    assert model.draft_verifier_params == {"export_state_layers": {5, 23, 41, 48}}
    assert model.input_layer.embed_modules == 1

    # attach_to installs the looped taps and embedding norm
    model.attach_to(looped)
    assert model.draft_verifier_params == resolved
    assert model.input_layer.embed_modules == 2
    assert model.attached_model() is looped

    # Re-attaching to a non-looped target clears looped norm keys and resets embed_modules
    plain = _plain_target(num_hidden_layers = 60)
    model.attach_to(plain)
    assert model.draft_verifier_params == {"export_state_layers": {5, 23, 41, 48}}
    assert "export_state_norm_keys" not in model.draft_verifier_params
    assert model.input_layer.embed_modules == 1
    assert model.attached_model() is plain


@pytest.mark.nogpu
def test_looped_target_validation_rejects_invalid_configs_without_mutating():
    model = _drafter(target_layer_ids = [5, 23, 41])
    with pytest.raises(ValueError, match = "final output"):
        model.attach_to(_looped_target())
    assert model.attached_model is None

    model = _drafter(target_layer_ids = [5, 18, 48])
    with pytest.raises(ValueError, match = "repeated pass"):
        model.attach_to(_looped_target())

    model = _drafter()
    with pytest.raises(ValueError, match = "final norm"):
        model.attach_to(_looped_target(final_norm = SimpleNamespace(key = "not_a_norm")))

    zero_head_target = _looped_target()
    zero_head_target.logit_layer_idx = 0
    with pytest.raises(ValueError, match = "final norm"):
        model.attach_to(zero_head_target)

    with pytest.raises(ValueError, match = "embedding norm"):
        model.attach_to(_looped_target(embed_norm_key = None))

    with pytest.raises(NotImplementedError, match = "TP mode"):
        model.attach_to(_looped_target(loaded_tp = True))

    assert inkling2_tap_exports(VISITS, [5, 23, 41, 48]) == [(4, 0), (10, 1), (16, 2)]


@pytest.mark.nogpu
def test_dflash_input_layer_embed_modules_and_device_handoff():
    moved = []

    class Embedding:
        def prepare_for_device(self, x, params):
            moved.append("Embedding")
            return x

        def forward(self, ids, params):
            return ids.unsqueeze(-1).float()

    class Scale:
        def __init__(self, factor: float):
            self.factor = factor

        def prepare_for_device(self, x, params):
            moved.append(f"Scale({self.factor})")
            return x

        def forward(self, x, params):
            return x * self.factor

    target = SimpleNamespace(loaded_tp = False, modules = [Embedding(), Scale(10.0), Scale(100.0)])
    layer = object.__new__(DFlashInputLayer)
    layer.native_draft_len = 2
    layer.mask_token_id = 9
    layer.input_embedding_scale = 1.0
    layer.attached_model = lambda: target

    # Default embed_modules = 1 (class attribute) skips prepare_for_device and runs only modules[0]
    assert DFlashInputLayer.forward(layer, torch.tensor([[3]]), {}).tolist() == [[[3.0], [9.0]]]
    assert moved == []

    # With embed_modules = 2, both table and embedding norm run and move inputs onto their devices
    layer.embed_modules = 2
    assert DFlashInputLayer.forward(layer, torch.tensor([[3]]), {}).tolist() == [[[30.0], [90.0]]]
    assert moved == ["Embedding", "Scale(10.0)"]


@pytest.mark.nogpu
def test_selector_softcap_mode_config_validation():
    for mode, expected in ((None, "before_correction"), ("before_correction", "before_correction"), ("after_correction", "after_correction")):
        cfg_data = {
            "dflash_config->selector_rank": 64,
            "dflash_config->selector_top_k": 8,
            "dflash_config->selector_softcap_mode": mode,
        }
        cfg = object.__new__(DFlash2Config)
        cfg.block_size = 8
        cfg.hidden_size = 64
        cfg.vocab_size = 128

        def read_cfg(t, keys, default):
            for k in (keys if isinstance(keys, list) else [keys]):
                if k in cfg_data and cfg_data[k] is not None:
                    return cfg_data[k]
            return default

        cfg.read_cfg = read_cfg
        with patch("exllamav3.architecture.dflash2.DFlashConfig.__init__", return_value = None):
            DFlash2Config.__init__(cfg, "dummy")
        assert cfg.selector_softcap_mode == expected

    bad = object.__new__(DFlash2Config)
    bad.block_size = 8
    bad.hidden_size = 64
    bad.vocab_size = 128
    bad.read_cfg = lambda t, keys, default: (
        "invalid_mode" if "selector_softcap_mode" in str(keys) else
        64 if "selector_rank" in str(keys) else
        8 if "selector_top_k" in str(keys) else default
    )
    with patch("exllamav3.architecture.dflash2.DFlashConfig.__init__", return_value = None):
        with pytest.raises(AssertionError, match = "selector_softcap_mode"):
            DFlash2Config.__init__(bad, "dummy")


class _UnitProjection:
    def forward(self, hidden, params):
        return torch.ones((*hidden.shape[:-1], 1), device = hidden.device)


def _tiny_selector(top_k: int = 2):
    selector = object.__new__(DFlash2Selector)
    selector.top_k = top_k
    selector.hidden_proj = _UnitProjection()
    # Following token 0, the correction favours token 2 by +3.0
    selector.pred_codebook = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
    selector.succ_codebook = torch.tensor([[0.0], [0.0], [3.0], [0.0]])
    return selector


@pytest.mark.nogpu
def test_softcap_after_correction_changes_selector_path():
    # Uncapped (after_correction): 7.0 vs 3.5 + 3.0 -> token 1.
    # Capped before correction (cap=2.0): ~2.0 vs ~1.88 + 3.0 -> token 2.
    selector = _tiny_selector()
    raw = torch.tensor([[[0.0, 7.0, 3.5, -9.0]]])
    hidden, anchor = torch.zeros(1, 1, 4), torch.tensor([0])
    after, _ = selector.walk_block(hidden, raw, anchor, softcap = 0.0)
    before, _ = selector.walk_block(hidden, raw, anchor, softcap = 2.0)
    assert after.tolist() == [[0, 1]]
    assert before.tolist() == [[0, 2]]


class _CappingHead:
    softcap = 30.0
    sparse_head = None

    def prepare_for_device(self, state, params):
        return state

    def forward(self, state, params):
        self.params = params
        raw = torch.full((1, 3, 8), 45.0)
        # Put a huge value in a padding column (index 7 >= unpadded_vocab_size 6)
        raw[..., 7] = 999.0
        return raw if params.get("head_raw_logits") else torch.tanh(raw / 30.0) * 30.0


class _RecordingSelector:
    device = torch.device("cpu")
    top_k = 2

    def walk_block(self, hidden, logits, anchor, return_confidence = False, **kwargs):
        self.logits, self.kwargs = logits, kwargs
        return torch.tensor([[1, 2, 3]]), torch.tensor([[0.0, 45.0, -45.0]]) if return_confidence else None

    def walk_candidates(self, hidden, unary, cands, anchor, return_confidence = False):
        self.unary, self.cands = unary, cands
        return torch.tensor([[1, 2, 3]]), torch.tensor([[0.0, 45.0, -45.0]]) if return_confidence else None


def _sampling_drafter(mode: str, cap: float, sparse_head = None):
    head = _CappingHead()
    head.sparse_head = sparse_head
    target = SimpleNamespace(
        loaded_tp = False,
        logit_layer_idx = 0,
        modules = [head],
        config = SimpleNamespace(vocab_size = 8, unpadded_vocab_size = 6),
    )
    model = object.__new__(DFlash2Model)
    model.config = SimpleNamespace(
        output_multiplier = 1.0,
        final_logit_softcapping = cap,
        selector_softcap_mode = mode,
    )
    model.attached_model = lambda: target
    model.selector = _RecordingSelector()
    return model, head


@pytest.mark.nogpu
def test_dense_head_after_correction_uses_raw_logits_unpadded_vocab_and_caps_confidence():
    model, head = _sampling_drafter("after_correction", 30.0)
    params = {"dflash2_anchor_ids": torch.tensor([[1]]), "export_draft_conf": True}

    ids = DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), params)

    assert ids.tolist() == [[1, 2, 3]]
    assert head.params["head_raw_logits"] is True
    assert "head_raw_logits" not in params
    torch.testing.assert_close(model.selector.logits[..., :6], torch.full((1, 2, 6), 45.0))
    assert model.selector.kwargs == {"vocab_size": 6, "scale": 1.0, "softcap": 0.0}
    expected = torch.tanh(torch.tensor([[0.0, 45.0, -45.0]]) / 30.0) * 30.0
    torch.testing.assert_close(params["draft_conf"], expected)


@pytest.mark.nogpu
def test_dense_head_before_correction_caps_once_and_probe_crops_unpadded():
    # Drafter with its own cap: raw head logits, capped once in the selector's top-k
    recorded_probe = []
    fake_sh = SimpleNamespace(
        ready = True,
        n_active = 4,
        argmax = lambda x: (torch.zeros((1, 2), dtype = torch.long), None),
        record_probe = lambda full_ids, sparse_ids: recorded_probe.append(full_ids),
    )
    model, head = _sampling_drafter("before_correction", 30.0, sparse_head = fake_sh)
    params = {"dflash2_anchor_ids": torch.tensor([[1]]), "sparse_head": "probe", "export_draft_conf": True}
    DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), params)
    assert head.params["head_raw_logits"] is True
    assert model.selector.kwargs == {"vocab_size": 6, "scale": 1.0, "softcap": 30.0}
    # Confidence is not capped a second time in before_correction mode
    torch.testing.assert_close(params["draft_conf"], torch.tensor([[0.0, 45.0, -45.0]]))
    # Probe argmax ignores padding column 7 (value 999.0) because it crops to unpadded_vocab_size = 6
    assert int(recorded_probe[0].max()) < 6

    # Drafter without its own cap: head's own output as is
    model, head = _sampling_drafter("before_correction", 0.0)
    DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), {"dflash2_anchor_ids": torch.tensor([[1]])})
    assert not head.params.get("head_raw_logits")
    assert model.selector.kwargs == {"vocab_size": 6, "scale": 1.0, "softcap": 0.0}


@pytest.mark.nogpu
def test_linear_forward_honors_head_raw_logits():
    lin = Linear(config = None, key = "unembed", in_features = 4, out_features = 4, pad_to = 1, softcap = 30.0)
    lin.inner = SimpleNamespace(forward = lambda x, params, out_dtype: x.clone())
    x = torch.tensor([[45.0, -45.0, 0.0, 10.0]])

    softcapped_calls = []

    def fake_softcap(inp, out, cap):
        softcapped_calls.append(cap)
        out.copy_(torch.tanh(inp / cap) * cap)

    with patch("exllamav3.modules.linear.ext.softcap", side_effect = fake_softcap):
        raw_out = lin.forward(x, {"head_raw_logits": True})
        capped_out = lin.forward(x, {})

    assert softcapped_calls == [30.0]
    torch.testing.assert_close(raw_out, x)
    torch.testing.assert_close(capped_out, torch.tanh(x / 30.0) * 30.0)


@pytest.mark.nogpu
def test_sparse_head_topk_softcap_and_unpadded_vocab_filtering():
    sh = object.__new__(SparseHead)
    sh.linear = SimpleNamespace(pre_scale = 1.0, softcap = 30.0, post_scale = 1.0)
    sh.vocab_size = 8
    sh.n_active = 4
    # Active slots hold real ids [1, 3, 5] plus padded id 7; slot 4 is unfilled (-1)
    sh.cols = torch.tensor([1, 3, 7, 5, -1, -1])
    raw_logits = torch.tensor([[10.0, 45.0, 999.0, 20.0, float("-inf"), float("-inf")]])
    sh._logits = lambda x: raw_logits.clone()

    # head_softcap = False skips the linear's softcap; vocab_size = 6 filters out padded column id 7 (999.0)
    unary, cands = SparseHead.topk(sh, torch.zeros(1, 1, 4), k = 2, scale = 1.0, softcap = 0.0,
                                   head_softcap = False, vocab_size = 6)
    assert set(cands[0, 0].tolist()) == {3, 5}
    torch.testing.assert_close(unary[0, 0].sort(descending = True).values, torch.tensor([45.0, 20.0]))

    # head_softcap = True applies linear.softcap = 30.0
    unary_cap, _ = SparseHead.topk(sh, torch.zeros(1, 1, 4), k = 2, scale = 1.0, softcap = 0.0,
                                   head_softcap = True, vocab_size = 6)
    expected_cap = torch.tanh(torch.tensor([45.0, 20.0]) / 30.0) * 30.0
    torch.testing.assert_close(unary_cap[0, 0].sort(descending = True).values, expected_cap)

    # Requesting more than valid columns never returns unfilled -1 slots or padded ids >= 6
    _, cands_all = SparseHead.topk(sh, torch.zeros(1, 1, 4), k = 5, vocab_size = 6)
    assert sorted(cands_all[0, 0].tolist()) == [1, 3, 5]

    # When filtering leaves 0 valid columns (all active slots are padded or -1), topk returns empty shape (*shape, 0)
    sh_empty = object.__new__(SparseHead)
    sh_empty.linear = SimpleNamespace(pre_scale = 1.0, softcap = 30.0, post_scale = 1.0)
    sh_empty.vocab_size = 8
    sh_empty.n_active = 3
    sh_empty.cols = torch.tensor([6, 7, -1, -1])
    sh_empty._logits = lambda x: torch.full((x.shape[0], 4), 10.0)
    u_empty, c_empty = SparseHead.topk(sh_empty, torch.zeros(1, 2, 4), k = 2, head_softcap = False, vocab_size = 6)
    assert u_empty.shape == (1, 2, 0)
    assert c_empty.shape == (1, 2, 0)

    # That 0-valid-column sparse head triggers clean dense fallback in DFlash2Model.sample_from_state
    sh_empty.enabled = True
    sh_empty.evidence = 10.0
    sh_empty.min_evidence = 1.0
    sh_empty.mode_sparse = True
    assert sh_empty.ready is True
    model, _ = _sampling_drafter("after_correction", 30.0, sparse_head = sh_empty)
    DFlash2Model.sample_from_state(
        model, torch.zeros(1, 3, 4), {"dflash2_anchor_ids": torch.tensor([[1]]), "sparse_head": True}
    )
    assert hasattr(model.selector, "logits") and not hasattr(model.selector, "cands")


@pytest.mark.nogpu
def test_sample_from_state_sparse_head_fallback_when_underpopulated():
    # Underpopulated sparse head (n_active < top_k) falls back to the dense head
    small_sh = SimpleNamespace(ready = True, n_active = 1)
    model, head = _sampling_drafter("after_correction", 30.0, sparse_head = small_sh)
    DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), {"dflash2_anchor_ids": torch.tensor([[1]]), "sparse_head": True})
    assert hasattr(model.selector, "logits") and not hasattr(model.selector, "cands")

    # Populated sparse head where unpadded filtering leaves < top_k candidates also falls back cleanly to dense
    filtered_short_sh = SimpleNamespace(
        ready = True,
        n_active = 4,
        topk = lambda x, k, **kw: (torch.zeros(1, 2, 1), torch.zeros(1, 2, 1, dtype = torch.long)),
    )
    model, head = _sampling_drafter("after_correction", 30.0, sparse_head = filtered_short_sh)
    DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), {"dflash2_anchor_ids": torch.tensor([[1]]), "sparse_head": True})
    assert hasattr(model.selector, "logits") and not hasattr(model.selector, "cands")

    # Populated sparse head with >= top_k valid candidates uses sparse path and caps confidence in after_correction
    recorded_kw = {}
    def good_topk(x, k, **kw):
        recorded_kw.update(kw)
        return torch.full((1, 2, k), 45.0), torch.tensor([[[1, 2], [3, 4]]])

    good_sh = SimpleNamespace(ready = True, n_active = 4, topk = good_topk)
    model, head = _sampling_drafter("after_correction", 30.0, sparse_head = good_sh)
    params = {"dflash2_anchor_ids": torch.tensor([[1]]), "sparse_head": True, "export_draft_conf": True}
    DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), params)
    assert recorded_kw == {"scale": 1.0, "softcap": 0.0, "head_softcap": False, "head_pre_scale": True, "vocab_size": 6}
    assert hasattr(model.selector, "cands") and not hasattr(model.selector, "logits")
    expected = torch.tanh(torch.tensor([[0.0, 45.0, -45.0]]) / 30.0) * 30.0
    torch.testing.assert_close(params["draft_conf"], expected)


@pytest.mark.nogpu
def test_tp_topk_and_argmax_clamp_to_unpadded_vocab_and_dflash2_tp_softcap():
    dispatched = []

    class DummyTP(Model_TPMixin):
        def __init__(self):
            self.active_devices = [0]
            self.tp_output_device = 0
            self.logit_layer_idx = 0
            self.modules = [SimpleNamespace(key = "lm_head")]
            self.plan = {0: {"lm_head": (0, 201024, "channels")}}
            self.config = SimpleNamespace(vocab_size = 201024, unpadded_vocab_size = 200058)

        def tp_drain_acks(self):
            pass

        def tp_worker_dispatch_single(self, dev, fn, args):
            dispatched.append((fn.__name__, args))
            return torch.zeros(1, 2, 2), torch.zeros(1, 2, 2, dtype = torch.long)

    tp = DummyTP()
    tp.tp_dispatch_lm_head_argmax(torch.zeros(1, 2, 4), return_max = True)
    tp.tp_dispatch_lm_head_topk(("staged", {"head_raw_logits": True}), top_k = 16, scale = 1.0, softcap = 0.0)

    # Both argmax and topk clamp to unpadded_vocab_size (200058), not padded vocab_size (201024)
    assert dispatched[0][0] == "mp_model_forward_lm_head_argmax"
    assert dispatched[0][1][-1] == 200058
    assert dispatched[1][0] == "mp_model_forward_lm_head_topk"
    assert dispatched[1][1][-4] == 200058

    # DFlash2Model.sample_from_state forwards head_raw_logits, topk_cap=0, vocab_size=unpadded, and caps confidence
    tp_calls = []
    target = SimpleNamespace(
        loaded_tp = True,
        config = SimpleNamespace(vocab_size = 201024, unpadded_vocab_size = 200058),
        tp_producer = SimpleNamespace(send = lambda x: "staged"),
        tp_dispatch_lm_head_topk = lambda args, k, **kw: (
            tp_calls.append((args, k, kw)) or (torch.zeros(1, 2, k), torch.zeros(1, 2, k, dtype = torch.long))
        ),
    )
    model = object.__new__(DFlash2Model)
    model.config = SimpleNamespace(output_multiplier = 1.0, final_logit_softcapping = 30.0, selector_softcap_mode = "after_correction")
    model.attached_model = lambda: target
    model.selector = _RecordingSelector()
    params = {"dflash2_anchor_ids": torch.tensor([[1]]), "export_draft_conf": True}

    DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), params)
    assert tp_calls == [(("staged", {"head_raw_logits": True}), 2, {"scale": 1.0, "softcap": 0.0, "vocab_size": 200058})]
    expected = torch.tanh(torch.tensor([[0.0, 45.0, -45.0]]) / 30.0) * 30.0
    torch.testing.assert_close(params["draft_conf"], expected)


@pytest.mark.nogpu
def test_pre_scale_bypass_across_linear_sparse_dense_and_tp():
    # Linear.forward honors head_raw_unscaled + head_raw_logits independently
    lin = Linear(config = None, key = "lm_head", in_features = 4, out_features = 4, pad_to = 1,
                 pre_scale = 0.2, softcap = 20.0)
    lin.inner = SimpleNamespace(forward = lambda x, params, out_dtype: x.clone())
    x = torch.tensor([[10.0, -10.0, 0.0, 5.0]])

    def fake_softcap(inp, out, cap):
        out.copy_(torch.tanh(inp / cap) * cap)

    with patch("exllamav3.modules.linear.ext.softcap", side_effect = fake_softcap):
        full_out = lin.forward(x, {})
        raw_scaled = lin.forward(x, {"head_raw_logits": True})
        raw_unscaled = lin.forward(x, {"head_raw_logits": True, "head_raw_unscaled": True})

    torch.testing.assert_close(full_out, torch.tanh((x * 0.2) / 20.0) * 20.0)
    torch.testing.assert_close(raw_scaled, x * 0.2)
    torch.testing.assert_close(raw_unscaled, x)

    # SparseHead.topk honors head_pre_scale alongside head_softcap
    sh = object.__new__(SparseHead)
    sh.linear = SimpleNamespace(pre_scale = 0.2, softcap = 20.0, post_scale = 1.0)
    sh.vocab_size = 4
    sh.n_active = 4
    sh.cols = torch.tensor([0, 1, 2, 3])
    sh._logits = lambda _: torch.tensor([[10.0, 40.0, 5.0, 20.0]])
    u_raw, _ = SparseHead.topk(sh, torch.zeros(1, 1, 4), k = 2, head_softcap = False, head_pre_scale = False)
    u_pre, _ = SparseHead.topk(sh, torch.zeros(1, 1, 4), k = 2, head_softcap = False, head_pre_scale = True)
    torch.testing.assert_close(u_raw[0, 0].sort(descending = True).values, torch.tensor([40.0, 20.0]))
    torch.testing.assert_close(u_pre[0, 0].sort(descending = True).values, torch.tensor([8.0, 4.0]))

    # DFlash2Model.sample_from_state bypasses target pre_scale + softcap across dense, sparse, and TP
    for use_sparse in (False, True):
        recorded_kw = {}
        fake_sh = SimpleNamespace(
            ready = True,
            n_active = 4,
            topk = lambda x, k, **kw: (recorded_kw.update(kw) or torch.full((1, 2, k), 45.0), torch.tensor([[[1, 2], [3, 4]]])),
        ) if use_sparse else None
        model, head = _sampling_drafter("before_correction", 0.0, sparse_head = fake_sh)
        head.pre_scale = 0.2
        params = {"dflash2_anchor_ids": torch.tensor([[1]])}
        if use_sparse:
            params["sparse_head"] = True
        DFlash2Model.sample_from_state(model, torch.zeros(1, 3, 4), params)
        if use_sparse:
            assert recorded_kw == {"scale": 1.0, "softcap": 0.0, "head_softcap": False, "head_pre_scale": False, "vocab_size": 6}
        else:
            assert head.params["head_raw_logits"] is True
            assert head.params["head_raw_unscaled"] is True

    tp_calls = []
    tp_target = SimpleNamespace(
        loaded_tp = True,
        logit_layer_idx = 0,
        modules = [SimpleNamespace(pre_scale = 0.2, softcap = 20.0)],
        config = SimpleNamespace(vocab_size = 8, unpadded_vocab_size = 6),
        tp_producer = SimpleNamespace(send = lambda x: "staged"),
        tp_dispatch_lm_head_topk = lambda args, k, **kw: (
            tp_calls.append((args, k, kw)) or (torch.zeros(1, 2, k), torch.zeros(1, 2, k, dtype = torch.long))
        ),
    )
    tp_model = object.__new__(DFlash2Model)
    tp_model.config = SimpleNamespace(output_multiplier = 1.0, final_logit_softcapping = 0.0, selector_softcap_mode = "before_correction")
    tp_model.attached_model = lambda: tp_target
    tp_model.selector = _RecordingSelector()
    DFlash2Model.sample_from_state(tp_model, torch.zeros(1, 3, 4), {"dflash2_anchor_ids": torch.tensor([[1]])})
    assert tp_calls == [(
        ("staged", {"head_raw_logits": True, "head_raw_unscaled": True}),
        2,
        {"scale": 1.0, "softcap": 0.0, "vocab_size": 6},
    )]


@pytest.mark.nogpu
def test_autosplit_tap_counts_and_unattached_drafter_budgeting():
    assert _autosplit_tap_counts(None) == {}
    assert _autosplit_tap_counts({5, 10, 15}) == {5: 1, 10: 1, 15: 1}
    assert _autosplit_tap_counts({(4, 0), (10, 1), (16, 2)}) == {4: 1, 10: 1, 16: 1}
    # Repeated passes on the same looped layer retain one copy per tapped pass; (10, 0) and 10 deduplicate
    assert _autosplit_tap_counts({10, (10, 0), (10, 1), (16, 2)}) == {10: 2, 16: 1}

    # Model.load_gen resolves an unattached DFlash2Model's taps and forwards both layer taps and norm keys
    target = object.__new__(Model)
    target.caps = {}
    target.config = SimpleNamespace(
        vocab_size = 201024,
        unpadded_vocab_size = 200058,
        hidden_size = 2304,
        num_hidden_layers = 24,
        loop_layer_map = lambda: list(VISITS),
        infer_params = SimpleNamespace(moe_cpu_offload = 0, moe_cpu_split = 0),
        stc = SimpleNamespace(),
    )
    target.modules = [
        SimpleNamespace(key = "model.llm.embed", device = torch.device("cpu")),
        _norm("model.llm.embed_norm"),
        _norm("model.llm.norm"),
        SimpleNamespace(key = "model.llm.unembed", device = torch.device("cpu")),
    ]
    target.logit_layer_idx = 3
    target.cache_weakrefs = {}

    draft = _drafter()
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
        list(target.load_gen(reserve_per_device = [1.0], draft_model = draft))

    assert captured["export_state_layers"] == {(4, 0), (10, 1), (16, 2)}
    assert captured["export_state_norm_keys"] == {"model.llm.norm"}
    # Still unattached after load (Generator attaches later)
    assert draft.attached_model is None


@pytest.mark.nogpu
def test_generator_forwards_unpadded_vocab_size_to_sparse_head():
    import exllamav3.generator.generator as gen_mod
    from exllamav3.modules.sparse_head import token_stats_path

    real_empty = torch.empty

    def _cpu_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    for unpadded, expected_vocab in ((200058, 200058), (None, 201024)):
        calls = []

        class _Head:
            def make_sparse_head(self, capacity, vocab_size, **kwargs):
                calls.append((capacity, vocab_size, kwargs))
                return SimpleNamespace(benchmark = lambda: None)

        cfg = SimpleNamespace(vocab_size = 201024, directory = "/tmp/inkling_stub")
        if unpadded is not None:
            cfg.unpadded_vocab_size = unpadded
        model = SimpleNamespace(
            config = cfg,
            caps = {},
            loaded_tp = False,
            logit_layer_idx = 1,
            modules = [SimpleNamespace(), _Head()],
            pipeline = None,
        )
        draft = SimpleNamespace(
            caps = {"default_draft_size": 7, "dflash_draft": True},
            pipeline = None,
        )
        cache = SimpleNamespace(max_num_tokens = 256)
        draft_cache = SimpleNamespace(max_num_tokens = 256)

        with patch.object(gen_mod, "PageTable", return_value = SimpleNamespace(max_pages = 1)), \
             patch.object(gen_mod.torch, "empty", side_effect = _cpu_empty):
            gen = gen_mod.Generator(
                model = model,
                cache = cache,
                tokenizer = SimpleNamespace(),
                draft_model = draft,
                draft_cache = draft_cache,
                sparse_draft_head = 4096,
                pipelined_prefill = False,
            )
            gen.filter_pool.shutdown(wait = False)

        assert len(calls) == 1
        cap_arg, vocab_arg, kw = calls[0]
        assert cap_arg == 4096
        assert vocab_arg == expected_vocab
        assert kw["profile_path"] == token_stats_path("/tmp/inkling_stub", expected_vocab)

