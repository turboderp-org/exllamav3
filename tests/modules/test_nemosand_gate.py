from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

from exllamav3.modules import row_table as rt
from exllamav3.modules.nemosand import NemoSandBridge, NemoSandPreBlock, _nemosand_gate
from exllamav3.util.nemosand_manifest import NemoSandManifest
from testlib.checkpoint import module_config

KEY = "layers.1.engram.embed"
ROWS = 128
EMBED_DIM = 256
NUM_HEADS = 24
HEAD_SIZES = [5] * 23 + [13]
MULTIPLIERS = [76632096046245, 4839876093313, 35959672319349, 73987337458391]
DONOR_IDS = {"a": 10, "b": 11, "c": 12, "d": 13}
RECIPIENT_IDS = {1001: b"a", 1002: b"b", 1003: b"c", 1004: b"d"}


class FakeRecipient:

    def id_to_token(self, token_id: int):
        piece = RECIPIENT_IDS.get(token_id)
        return piece.decode() if piece is not None else None


def _token_map() -> np.ndarray:
    arr = np.zeros(NemoSandManifest.TOKEN_MAP_SIZE, dtype = np.int64)
    arr[2] = 2
    for i, token_id in enumerate(DONOR_IDS.values()):
        arr[token_id] = 100 + i
    return arr


def _tokenizers(tmp_path):
    recipient = Tokenizer(models.BPE(vocab = {"a": 10}, merges = []))
    recipient.save(str(tmp_path / "tokenizer.json"))
    donor = Tokenizer(models.BPE(vocab = {k: v for k, v in DONOR_IDS.items()}, merges = []))
    donor_path = tmp_path / "donor_tokenizer.json"
    donor.save(str(donor_path))
    return donor_path


def _make_block(tmp_path, device, alpha = 0.8, tau = 0.05, stream_mask = [0.0, 0.0, 1.0]):
    donor_path = _tokenizers(tmp_path)
    token_map = _token_map()
    # Each selected row contributes to a distinct channel of the residual.
    weight = torch.eye(ROWS, EMBED_DIM).to(torch.float8_e4m3fn)
    scale = torch.full((ROWS, 8), 127, dtype = torch.uint8)
    config = module_config({f"{KEY}.weight": weight, f"{KEY}.scale": scale}, str(tmp_path))
    config.directory = str(tmp_path)
    config.hidden_size = 256
    config.wide_residual_num_streams = 3

    kv = np.zeros(((3 + 1) * 256, NUM_HEADS * EMBED_DIM), dtype = np.float16)
    kv[3 * 256:].reshape(EMBED_DIM, NUM_HEADS, EMBED_DIM)[:] = np.eye(EMBED_DIM, dtype = np.float16)[:, None, :]
    kv_path = tmp_path / "kv_f16.bin"
    kv.tofile(kv_path)
    gate = np.zeros((3, 256), dtype = np.float32)
    gate[:, :] = 1.0
    gate_path = tmp_path / "gate_f32.bin"
    gate.tofile(gate_path)

    manifest = SimpleNamespace(
        stream_mask = stream_mask,
        alpha = alpha,
        tau = tau,
        ngram_size = 4,
        heads_per_ngram = 8,
        head_vocab_sizes = HEAD_SIZES,
        layer_multipliers = MULTIPLIERS,
        token_map = token_map,
        donor_tokenizer = str(donor_path),
        kv_f16_path = str(kv_path),
        gate_f32_path = str(gate_path),
    )
    block = NemoSandPreBlock(config = config, manifest = manifest)
    block.load(device)
    block.bridge = NemoSandBridge(FakeRecipient(), str(donor_path), token_map)
    return block


def test_gate_dots_sign_floor_and_stream_mask(device):
    D = 256
    eps = 1e-5
    dots = [-9.0, -4.0, -1e-7, 0.0, 1e-7, 4.0]
    x = torch.ones((1, 1, 3, D), dtype = torch.float32, device = device)
    key = torch.ones_like(x)
    value = torch.ones((1, 1, D), dtype = torch.float32, device = device)
    keep = torch.ones((1, 1), dtype = torch.float32, device = device)
    stream_mask = torch.tensor([0.0, 0.0, 1.0], dtype = torch.float32, device = device)

    for dot in dots:
        w = torch.full((3, D), dot * (1.0 + eps) / math.sqrt(D), dtype = torch.float32, device = device)
        out = _nemosand_gate(x, key, value, w, 0.8, 0.05, stream_mask, keep)
        assert torch.equal(out[:, :, :2], x[:, :, :2])
        signed = math.copysign(1.0, dot if dot != 0 else 1.0) * math.sqrt(max(abs(dot), 1e-6))
        if dot == 0.0:
            signed = math.sqrt(1e-6)
        gate = max(torch.sigmoid(torch.tensor(signed)).item() - 0.05, 0.0) * 0.8
        expected = x + value.unsqueeze(-2) * gate * stream_mask.view(1, 1, 3, 1)
        torch.testing.assert_close(out, expected, rtol = 1e-4, atol = 1e-4)
        if dot == 0.0:
            assert out[0, 0, 2, 0].item() > 1.3


@pytest.mark.parametrize("tau", [0.049, 0.05, 0.051])
def test_gate_threshold_tau(device, tau):
    D = 256
    eps = 1e-5
    # sigmoid(signed_sqrt(dot)) == the threshold value when tau == 0.05
    dot = -(math.log((1.0 - 0.05) / 0.05) ** 2)
    x = torch.ones((1, 1, 3, D), dtype = torch.float32, device = device)
    key = torch.ones_like(x)
    value = torch.full((1, 1, D), -2.0, dtype = torch.float32, device = device)
    keep = torch.ones((1, 1), dtype = torch.float32, device = device)
    stream_mask = torch.tensor([0.0, 0.0, 1.0], dtype = torch.float32, device = device)
    w = torch.full((3, D), dot * (1.0 + eps) / math.sqrt(D), dtype = torch.float32, device = device)
    out = _nemosand_gate(x, key, value, w, 0.8, tau, stream_mask, keep)
    pre = torch.sigmoid(torch.tensor(-math.log((1.0 - 0.05) / 0.05))).item()
    gate = max(pre - tau, 0.0) * 0.8
    expected = x + value.unsqueeze(-2) * gate * stream_mask.view(1, 1, 3, 1)
    torch.testing.assert_close(out, expected, rtol = 2e-3, atol = 2e-3)
    assert torch.equal(out[:, :, :2], x[:, :, :2])


def test_gate_alpha_keep_and_negative_values(device):
    D = 256
    eps = 1e-5
    x = torch.randn((2, 3, 3, D), dtype = torch.float32, device = device)
    key = torch.randn((2, 3, 3, D), dtype = torch.float32, device = device)
    value = torch.randn((2, 3, D), dtype = torch.float32, device = device)
    w = torch.full((3, D), 0.1, dtype = torch.float32, device = device)
    keep = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype = torch.float32, device = device)
    stream_mask = torch.tensor([0.0, 0.0, 1.0], dtype = torch.float32, device = device)

    zero = _nemosand_gate(x, key, value, w, 0.0, 0.05, stream_mask, keep)
    assert torch.equal(zero, x)
    out = _nemosand_gate(x, key, value, w, 0.8, 0.05, stream_mask, keep)
    assert torch.equal(out[keep == 0], x[keep == 0])
    assert torch.equal(out[:, :, :2], x[:, :, :2])
    assert not torch.equal(out[:, :, 2], x[:, :, 2])


def test_preblock_disabled_mask_keep_and_zero_alpha(tmp_path, device):
    block = _make_block(tmp_path, device)
    ids = torch.tensor([[1001, 1002, 5, 1003]], dtype = torch.int64)
    prev = torch.tensor([[-1, -1, -1, -1, -1, -1, -1]], dtype = torch.int64)
    x = torch.randn((1, 4, 3, 256), dtype = torch.float32, device = device)
    params = {"input_ids": ids, "prev_ids": prev}
    out = block.forward(x, params)
    assert out.shape == x.shape and out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert torch.equal(out[:, :, :2], x[:, :, :2])
    assert torch.equal(out[:, 2], x[:, 2])
    assert not torch.equal(out[:, 0, 2], x[:, 0, 2])
    assert not torch.equal(out[:, 3, 2], x[:, 3, 2])

    block.alpha = 0.0
    zero = block.forward(x, params)
    assert torch.equal(zero, x)


def test_preblock_chunks_singleton_batch_and_replay(tmp_path, device):
    block = _make_block(tmp_path, device)
    ids = torch.tensor([[1001, 1002, 1003, 1004, 1001, 1002]], dtype = torch.int64)
    prev = torch.tensor([[-1, -1, -1, 1004, 1001, 1002, 1003]], dtype = torch.int64)
    x = torch.zeros((1, 6, 3, 256), dtype = torch.float32, device = device)

    full_params = {"input_ids": ids, "prev_ids": prev}
    full = block.forward(x, full_params)

    # singleton calls with explicit history agree with the full call
    hist = torch.cat([prev, ids], dim = 1)
    outputs = []
    for i in range(ids.shape[1]):
        p = {"input_ids": ids[:, i:i + 1], "prev_ids": hist[:, i:i + 7]}
        outputs.append(block.forward(x[:, i:i + 1], p))
    singleton = torch.cat(outputs, dim = 1)
    torch.testing.assert_close(singleton, full, rtol = 0, atol = 0)

    empty = torch.full_like(prev, -1)
    fresh = block.forward(x, {"input_ids": ids, "prev_ids": empty})
    assert not torch.equal(full[:, 0], fresh[:, 0])
    assert torch.equal(full[:, 3:], fresh[:, 3:])
    batch_params = {"input_ids": ids.repeat(2, 1), "prev_ids": torch.cat([prev, empty])}
    batch_out = block.forward(x.repeat(2, 1, 1, 1), batch_params)
    torch.testing.assert_close(batch_out, torch.cat([full, fresh]), rtol = 0, atol = 0)

    replay = block.forward(x, full_params)
    torch.testing.assert_close(replay, full, rtol = 0, atol = 0)


def test_preblock_prefetch_skips_decode_and_stages_prefill(tmp_path, device, monkeypatch):
    block = _make_block(tmp_path, device)
    ids = torch.full((2, rt.PREFETCH_MIN_TOKENS // 2), 1001, dtype = torch.int64)
    prev = torch.full((2, 7), 1002, dtype = torch.int64)
    params = {"input_ids": ids, "prev_ids": prev}
    before = prev.clone()
    monkeypatch.setattr(rt, "PREFETCH_ENABLED", False)
    block.prefetch(ids, params)
    monkeypatch.setattr(rt, "PREFETCH_ENABLED", True)
    block.prefetch(ids[:, :1], params)
    block.prefetch(ids[:, :-1], params)
    assert not block.bridge._piece_cache
    block.prefetch(ids, params)
    assert torch.equal(prev, before)
    block.forward(torch.zeros((*ids.shape, 3, 256), device = device), params)
    assert block.ple_embedding.prefetch_stats["hit"] == 1


def test_preblock_requires_prev_ids_past_position_zero(tmp_path, device):
    block = _make_block(tmp_path, device)
    ids = torch.tensor([[1001, 1002]], dtype = torch.int64)
    x = torch.randn((1, 2, 3, 256), dtype = torch.float32, device = device)
    with pytest.raises(ValueError, match = "prev_ids"):
        block.forward(x, {"input_ids": ids, "position": 1})
    with pytest.raises(ValueError, match = "prev_ids"):
        block.forward(x, {"input_ids": ids, "cache_seqlens": torch.tensor([1])})
    out = block.forward(x, {"input_ids": ids})
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("seq_len", [1, 8, 9])
def test_preblock_sequence_lengths_and_mixed_keep(tmp_path, device, seq_len):
    block = _make_block(tmp_path, device)
    ids = torch.tensor([[1001 + (i % 4) for i in range(seq_len)]], dtype = torch.int64)
    keep_zero = torch.zeros(seq_len, dtype = torch.bool)
    if seq_len > 1:
        ids[0, -1] = 5
        keep_zero[-1] = True
    prev = torch.tensor([[-1, -1, 1004, 1001, 1002, 1003, 1004]], dtype = torch.int64)
    x = torch.randn((1, seq_len, 3, 256), dtype = torch.float32, device = device)
    params = {"input_ids": ids, "prev_ids": prev}

    block.prefetch(ids, params)
    assert "input_ids" in params and params["input_ids"] is ids
    out = block.forward(x, params)
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert torch.equal(out[:, :, :2], x[:, :, :2])
    if keep_zero.any():
        assert torch.equal(out[:, keep_zero], x[:, keep_zero])
    assert not torch.equal(out[:, ~keep_zero, 2], x[:, ~keep_zero, 2])
