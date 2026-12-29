"""
Unit tests for compact TP prefill broadcast on conv-less multi-stream PLELayer:
verifies that broadcasting (value fp16, pre-activated gate_s fp32) + local _apply_gate_to_streams()
is strictly bit-identical between owner and stub ranks (using only IEEE-754 exact fp32 mul/add,
safe across heterogeneous GPU architectures), matches the ext.ple_gate reference path within fp32
SFU tolerance, reduces broadcast volume by ~2 * hc_mult x, and stays disabled during tp_warmup.
"""

import pytest
import torch

from exllamav3.model.model_tp_backend import TPBackendNull
from exllamav3.modules.ple import PLELayer


class _RecordingBackend:
    def __init__(self):
        self.payloads = []
        self.total_bytes = 0

    def broadcast(self, tensor: torch.Tensor, src_device: int):
        self.total_bytes += tensor.numel() * tensor.element_size()
        self.payloads.append(tensor.clone())


class _ReplayBackend:
    def __init__(self, payloads):
        self._it = iter(payloads)

    def broadcast(self, tensor: torch.Tensor, src_device: int):
        tensor.copy_(next(self._it))


def _make_stub(device, H = 4, D = 256, with_branch_scales = False):
    stub = PLELayer(
        config = None, key = "test.ple", layer_idx = -1,
        hidden_size = D, hc_mult = H, ple_embed_dim = 64,
        ngram_size = 2, heads_per_ngram = 4, eos_token_id = 0,
        conv_kernel_size = 0, rms_norm_eps = 1e-6, stub = True,
    )
    stub.device = device
    stub.tp_owner = 0
    if with_branch_scales:
        stub.branch_scales = (torch.randn((H, D), dtype = torch.float32, device = device) * 0.1).contiguous()
    return stub


@pytest.mark.parametrize("with_branch_scales", [False, True])
@pytest.mark.parametrize("with_keep_rows", [False, True])
def test_ple_compact_broadcast_bit_identical(device, with_branch_scales, with_keep_rows):
    torch.manual_seed(123 + int(with_branch_scales) * 10 + int(with_keep_rows))
    bsz, seq, H, D = 1, 128, 4, 256
    stub = _make_stub(device, H = H, D = D, with_branch_scales = with_branch_scales)

    x = torch.randn((bsz, seq, H, D), dtype = torch.float32, device = device)
    gate = torch.randn((bsz, seq, H), dtype = torch.float32, device = device)
    value = (torch.randn((bsz, seq, D), dtype = torch.float16, device = device) * 0.5).contiguous()
    keep = (torch.rand((bsz, seq), device = device) > 0.25).float() if with_keep_rows else None

    # Reference full-stack output (matching forward_streams_reference + keep + x + delta)
    from exllamav3.ext import exllamav3_ext as ext
    ref_gated = torch.empty((bsz, seq, H, D), dtype = torch.float32, device = device)
    ext.ple_gate(gate, value, ref_gated, stub.gate_scale)
    if stub.branch_scales is not None:
        ref_gated.addcmul_(stub.branch_scales, value.float().unsqueeze(2))
    if keep is not None:
        ref_gated = ref_gated * keep[:, :, None, None]
    ref_out = x + ref_gated
    full_bytes = ref_out.numel() * ref_out.element_size()

    # Compact owner broadcast payload (pre-activated gate_s) + stub receive & local apply
    g = gate * stub.gate_scale
    gate_s = torch.sigmoid(torch.sign(g) * torch.sqrt(torch.clamp(g.abs(), min = 1e-6))).contiguous()
    rec = _RecordingBackend()
    val_send = (value * keep.half().unsqueeze(-1)).contiguous() if keep is not None else value.contiguous()
    rec.broadcast(val_send, 0)
    rec.broadcast(gate_s, 0)
    owner_out = stub._apply_gate_to_streams(x, gate_s, val_send)

    stub_out = stub.forward(x, {"backend": _ReplayBackend(rec.payloads)})

    # Owner and stub ranks must be strictly bit-identical (IEEE-754 exact mul/add only)
    assert torch.equal(owner_out, stub_out), (
        f"owner/stub mismatch: max_diff={(owner_out - stub_out).abs().max().item()}"
    )
    # Matches ext.ple_gate reference within fp32 SFU rounding tolerance
    max_diff = (owner_out - ref_out).abs().max().item()
    assert max_diff < 1e-5, f"ref mismatch: max_diff={max_diff}"
    # Masked rows must remain bit-identical to input streams x
    if keep is not None:
        masked = (keep == 0).unsqueeze(-1).unsqueeze(-1).expand_as(x)
        assert torch.equal(owner_out[masked], x[masked])
    assert rec.total_bytes < full_bytes // 6, (
        f"expected >=6x broadcast reduction, got {rec.total_bytes} vs {full_bytes}"
    )


def test_ple_compact_broadcast_disabled_on_tp_warmup(device):
    torch.manual_seed(42)
    bsz, seq, H, D = 1, 128, 4, 256
    stub = _make_stub(device, H = H, D = D, with_branch_scales = True)
    x = torch.randn((bsz, seq, H, D), dtype = torch.float32, device = device)
    params = {"backend": TPBackendNull(), "tp_warmup": True}

    assert not stub._use_tp_compact(x, params)
    out = stub.forward(x, params)
    assert torch.equal(out, x)
