"""
Unit test for compact TP prefill broadcast on conv-less multi-stream PLELayer:
verifies that broadcasting (value fp16, gate fp32) + local _apply_gate_to_streams() is bit-identical
to computing forward_streams_reference() and broadcasting the full (bsz, seq, hc_mult, hidden) fp32
stream stack, including branch_scales and ple_keep_rows masking, while reducing broadcast volume by
~2 * hc_mult x.
"""

import pytest
import torch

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


@pytest.mark.parametrize("with_branch_scales", [False, True])
@pytest.mark.parametrize("with_keep_rows", [False, True])
def test_ple_compact_broadcast_bit_identical(device, with_branch_scales, with_keep_rows):
    torch.manual_seed(123 + int(with_branch_scales) * 10 + int(with_keep_rows))
    bsz, seq, H, D = 1, 128, 4, 256

    # Build a lightweight stub PLELayer to exercise _apply_gate_to_streams & stub.forward()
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

    # Compact owner broadcast payload + stub receive & local apply
    rec = _RecordingBackend()
    val_send = (value * keep.half().unsqueeze(-1)).contiguous() if keep is not None else value.contiguous()
    gate_send = gate.contiguous()
    rec.broadcast(val_send, 0)
    rec.broadcast(gate_send, 0)
    owner_out = stub._apply_gate_to_streams(x, gate_send, val_send)

    stub_out = stub.forward(x, {"backend": _ReplayBackend(rec.payloads)})

    assert torch.equal(owner_out, ref_out), (
        f"owner mismatch: max_diff={(owner_out - ref_out).abs().max().item()}"
    )
    assert torch.equal(stub_out, ref_out), (
        f"stub mismatch: max_diff={(stub_out - ref_out).abs().max().item()}"
    )
    assert rec.total_bytes < full_bytes // 6, (
        f"expected >=6x broadcast reduction, got {rec.total_bytes} vs {full_bytes}"
    )
