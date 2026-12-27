"""
HyV4Flash DFly2 / DFly2-LC drafter unit tests (CPU-only, no checkpoint required):
- HyV4DFlyInputLayer fuse012 gating (gate, gate1, gate2), sample_from_anchor row sizing, and tensor export
- HyV4DFlyLogitCorrectionHead low-rank SwiGLU + slot_scale math and tensor export
- HyV4FlashDFlyModel.sample_from_state in DFly2-LC mode (batched base_logits, slot_scale clamping,
  vocab_limit / suppress_token_id, and confidence_head_with_lc concatenation)
"""

from types import SimpleNamespace
import weakref

import pytest
import torch
import torch.nn.functional as F

from exllamav3.architecture.hy_v4_flash_dfly import (
    HyV4DFlyInputLayer,
    HyV4DFlyLogitCorrectionHead,
    HyV4FlashDFlyModel,
)


class _DummyNorm:
    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def forward(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        return x * self.scale


class _DummyLinear:
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        # weight: (out, in)
        self.weight = weight
        self.bias = bias
        self.device = weight.device

    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        return x.to(self.device)

    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        # Match LinearEXL3 / LinearFP16, which require contiguous inputs
        assert x.is_contiguous(), f"non-contiguous input {tuple(x.shape)}"
        y = F.linear(x.float(), self.weight.float(), self.bias.float() if self.bias is not None else None)
        return y.to(out_dtype) if out_dtype is not None else y


class _DummyEmbed:
    def __init__(self, table: torch.Tensor):
        self.table = table
        self.device = table.device

    def forward(self, ids: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        y = self.table[ids]
        return y.to(out_dtype) if out_dtype is not None else y


@pytest.mark.nogpu
def test_dfly_input_layer_fuse012_and_sample_from_anchor():
    h = 8
    layer = object.__new__(HyV4DFlyInputLayer)
    layer.key = "model.dfly_layers.mtp_fusion"
    layer.device = torch.device("cpu")
    layer.hidden_size = h
    layer.mask_token_id = 3
    layer.block_size = 5
    layer.sample_from_anchor = True
    layer.fuse012 = True
    layer.max_rows = 5
    layer.enorm = _DummyNorm(1.0)
    layer.hnorm = _DummyNorm(1.0)
    eh_w = torch.randn(h, 2 * h)
    layer.eh_proj = _DummyLinear(eh_w)
    layer.gate = torch.full((h,), 0.5)
    layer.gate1 = torch.full((h,), 0.25)
    layer.gate2 = torch.full((h,), -0.125)
    layer.mask_emb = None

    table = torch.randn(8, h)
    te = _DummyEmbed(table)
    layer.target_embedding = weakref.ref(te)

    seed_ids = torch.tensor([[1], [2]])
    target_hidden = torch.randn(2, 1, h)
    params = {"target_hidden": target_hidden, "draft_block_window": 4}
    out = HyV4DFlyInputLayer.forward(layer, seed_ids, params)

    # sample_from_anchor=True -> rows == window (no +1)
    assert out.shape == (2, 4, h)
    seed_emb = table[seed_ids].half().float()
    mask_emb = table[torch.full((1, 1), 3)].half().float()
    fused = F.linear(torch.cat((seed_emb.half(), target_hidden.half()), dim = -1).float(), eh_w)

    assert torch.allclose(out[:, 0:1], seed_emb + 0.5 * fused, atol = 1e-4)
    assert torch.allclose(out[:, 1:2], mask_emb + 0.25 * fused, atol = 1e-4)
    assert torch.allclose(out[:, 2:3], mask_emb - 0.125 * fused, atol = 1e-4)
    assert torch.allclose(out[:, 3:4], mask_emb.expand(2, 1, h), atol = 1e-4)

    tensors = HyV4DFlyInputLayer.get_tensors(layer)
    assert set(tensors.keys()) == {
        "model.dfly_layers.mtp_fusion.gate",
        "model.dfly_layers.mtp_fusion.gate1",
        "model.dfly_layers.mtp_fusion.gate2",
    }

    # Hy4.0 mode (sample_from_anchor=False, fuse012=False) -> rows == window + 1
    layer.sample_from_anchor = False
    layer.fuse012 = False
    layer.gate1 = None
    layer.gate2 = None
    layer.max_rows = 32
    out_legacy = HyV4DFlyInputLayer.forward(layer, seed_ids, params)
    assert out_legacy.shape == (2, 5, h)
    assert torch.allclose(out_legacy[:, 1:2], mask_emb.expand(2, 1, h), atol = 1e-4)


@pytest.mark.nogpu
def test_dfly_logit_correction_head_math_and_slot_scale():
    torch.manual_seed(0)
    h, w, r, v = 8, 12, 4, 16
    head = object.__new__(HyV4DFlyLogitCorrectionHead)
    head.key = "model.dfly_layers.logit_correction"
    head.device = torch.device("cpu")
    head.rank = r
    head.num_slots = 3
    head.hidden_norm = _DummyNorm(1.0)
    head.embed_norm = _DummyNorm(1.0)
    w_gate = torch.randn(w, 2 * h)
    w_up = torch.randn(w, 2 * h)
    w_down = torch.randn(r, w)
    w_out = torch.randn(v, r)
    head.gate_proj = _DummyLinear(w_gate)
    head.up_proj = _DummyLinear(w_up)
    head.down_proj = _DummyLinear(w_down)
    head.out_proj = _DummyLinear(w_out)
    head.slot_scale = torch.tensor([0.5, 1.5, 2.0])

    logits = torch.randn(2, 1, v)
    hidden = torch.randn(2, 1, h).half()
    prev_emb = torch.randn(2, 1, h).half()

    corrected, low = HyV4DFlyLogitCorrectionHead.correct_logits(head, logits, hidden, prev_emb, 1, {})

    c = torch.cat((hidden, prev_emb), dim = -1).float()
    a = F.silu(F.linear(c, w_gate)) * F.linear(c, w_up)
    expected_low = F.linear(a.half().float(), w_down) * 1.5
    expected_delta = F.linear(expected_low.half().float(), w_out)
    assert torch.allclose(low.float(), expected_low.half().float(), atol = 1e-4)
    assert torch.allclose(corrected, logits + expected_delta, atol = 1e-4)
    assert set(HyV4DFlyLogitCorrectionHead.get_tensors(head).keys()) == {
        "model.dfly_layers.logit_correction.slot_scale"
    }


@pytest.mark.nogpu
def test_dfly_sample_from_state_logit_correction_and_conf_with_lc():
    torch.manual_seed(1)
    h, w, r, v = 8, 12, 4, 16
    unpadded_v = 14

    head = object.__new__(HyV4DFlyLogitCorrectionHead)
    head.key = "model.dfly_layers.logit_correction"
    head.device = torch.device("cpu")
    head.rank = r
    head.num_slots = 3
    head.hidden_norm = _DummyNorm(1.0)
    head.embed_norm = _DummyNorm(1.0)
    head.gate_proj = _DummyLinear(torch.randn(w, 2 * h) * 0.1)
    head.up_proj = _DummyLinear(torch.randn(w, 2 * h) * 0.1)
    head.down_proj = _DummyLinear(torch.randn(r, w) * 0.1)
    head.out_proj = _DummyLinear(torch.randn(v, r) * 0.1)
    head.slot_scale = torch.tensor([1.0, 1.0, 1.0])

    lm_head = _DummyLinear(torch.randn(v, h))
    te = _DummyEmbed(torch.randn(v, h))
    class _DummyTarget:
        def __init__(self):
            self.modules = [te, lm_head]
            self.logit_layer_idx = 1
            self.config = SimpleNamespace(vocab_size = v, unpadded_vocab_size = unpadded_v)

    target = _DummyTarget()

    conf_w = torch.randn(1, h + r)
    conf_b = torch.randn(1)
    conf_head = _DummyLinear(conf_w, conf_b)

    model = object.__new__(HyV4FlashDFlyModel)
    model.attached_model = weakref.ref(target)
    model.head = head
    model.input_layer = SimpleNamespace(target_embedding = weakref.ref(te))
    model.block_size = 7
    model.sample_from_anchor = True
    model.use_logit_correction = True
    model.confidence_head_with_lc = True
    model.confidence = conf_head

    # Requesting draft_window=5 must clamp to len(slot_scale)=3
    state = torch.randn(2, 5, h).half()
    params = {
        "dfly_seed_emb": torch.randn(2, 1, h).half(),
        "draft_window": 5,
        "export_draft_conf": True,
        "suppress_token_id": 0,
    }
    ids = HyV4FlashDFlyModel.sample_from_state(model, state, params)
    assert ids.shape == (2, 3)
    assert (ids < unpadded_v).all()
    assert (ids != 0).all()
    assert params["draft_conf"].shape == (2, 3)

    # Also cover confidence_head_with_lc=False when bsz > 1 and window < state.shape[1]
    model.confidence_head_with_lc = False
    model.confidence = _DummyLinear(torch.randn(1, h), torch.randn(1))
    head.slot_scale = torch.ones(7)
    state_b3 = torch.randn(3, 7, h).half()
    params_b3 = {
        "dfly_seed_emb": torch.randn(3, 1, h).half(),
        "draft_window": 4,
        "export_draft_conf": True,
    }
    ids_b3 = HyV4FlashDFlyModel.sample_from_state(model, state_b3, params_b3)
    assert ids_b3.shape == (3, 4)
    assert (ids_b3 < unpadded_v).all()
    assert params_b3["draft_conf"].shape == (3, 4)
