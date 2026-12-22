from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models

from exllamav3.loader.nemosand import NemoSandAdapter
from exllamav3.model.config import InferParams
from exllamav3.modules import row_table as rt
from exllamav3.modules.nemosand import NemoSandPreBlock, _nemosand_gate
from testlib.nemosand import make_adapter


@pytest.fixture
def block(tmp_path, device, request):
    recipient = Tokenizer(models.BPE(vocab = {c: i for i, c in enumerate("abcd", 1001)}, merges = []))
    recipient.save(str(tmp_path / "tokenizer.json"))
    config = SimpleNamespace(directory = str(tmp_path), hidden_size = 256, wide_residual_num_streams = 3, infer_params = InferParams())
    adapter = NemoSandAdapter.load(make_adapter(tmp_path), config.hidden_size)
    if hasattr(request, "param"):
        adapter.stream_mask = request.param
    block = NemoSandPreBlock(config, adapter)
    block.load(device)
    assert block.ple_embedding.table.on_disk and block.ple_embedding.scale.on_disk
    yield block
    block.unload()


def test_gate_dots_sign_floor_and_stream_mask(device):
    D = 256
    eps = 1e-5
    dots = [-9.0, -4.0, -1e-7, 0.0, 1e-7, 4.0]
    x = torch.ones((1, 1, 3, D), dtype = torch.float32, device = device)
    key = torch.ones_like(x)
    value = torch.ones((1, 1, D), dtype = torch.float32, device = device)
    stream_mask = torch.tensor([0.0, 0.0, 1.0], dtype = torch.float32, device = device)

    for dot in dots:
        w = torch.full((3, D), dot * (1.0 + eps) / math.sqrt(D), dtype = torch.float32, device = device)
        out = _nemosand_gate(x, key, value, w, 0.8, 0.05, stream_mask)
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
    stream_mask = torch.tensor([0.0, 0.0, 1.0], dtype = torch.float32, device = device)
    w = torch.full((3, D), dot * (1.0 + eps) / math.sqrt(D), dtype = torch.float32, device = device)
    out = _nemosand_gate(x, key, value, w, 0.8, tau, stream_mask)
    pre = torch.sigmoid(torch.tensor(-math.log((1.0 - 0.05) / 0.05))).item()
    gate = max(pre - tau, 0.0) * 0.8
    expected = x + value.unsqueeze(-2) * gate * stream_mask.view(1, 1, 3, 1)
    torch.testing.assert_close(out, expected, rtol = 2e-3, atol = 2e-3)
    assert torch.equal(out[:, :, :2], x[:, :, :2])


@pytest.mark.parametrize("block", [[0, 0, 1], [0, 1, 1], [1, 0, 1]], indirect = True)
def test_projection_matches_full_adapter(block, device):
    ids = torch.tensor([[1001, 5, 1002], [1002, 1003, 5]])
    prev = torch.full((2, 7), -1)
    x = torch.randn((2, 3, 3, 256), generator = torch.Generator().manual_seed(7)).to(device)
    windows, keep = block.bridge.build_windows(prev, ids)
    emb = block.ple_embedding.forward(windows, {}).view(2, 3, -1)
    kv = torch.from_file(block.adapter.kv, size = 4 * 256 * 6144, dtype = torch.float16).view(-1, 6144).to(device, torch.float32)
    full = torch.nn.functional.linear(emb, kv).view(2, 3, 4, 256)
    mask = torch.tensor(block.adapter.stream_mask, device = device)
    expected = _nemosand_gate(x, full[:, :, :3], full[:, :, 3], torch.ones_like(x), 0.8, 0.05, mask)
    expected[~keep] = x[~keep]
    out = block.forward(x, {"input_ids": ids, "prev_ids": prev})
    torch.testing.assert_close(out, expected, rtol = 0, atol = 0)
    assert block.kv_w.numel() == (4 - block.adapter.stream_mask.index(1)) * 256 * 6144


def test_preblock_disabled_mask_keep_and_zero_alpha(block, device):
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
    zero = block.forward(x, {})
    assert torch.equal(zero, x)


def test_preblock_dead_suffix_skips_row_lookup(block, device):
    block.adapter.token_map[10] = -1
    x = torch.ones((1, 2, 3, 256), device = device)
    misses = block.ple_embedding.prefetch_stats["miss"]
    out = block.forward(x, {"input_ids": torch.tensor([[1001, 5]])})
    assert torch.equal(out, x)
    assert block.ple_embedding.prefetch_stats["miss"] == misses


def test_preblock_chunks_singleton_batch_and_replay(block, device):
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


def test_preblock_prefetch_skips_decode_and_stages_prefill(block, device, monkeypatch):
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
    x = torch.zeros((*ids.shape, 3, 256), device = device)
    with monkeypatch.context() as patch:
        def unexpected_encode(*args):
            raise AssertionError("prefetched suffixes were tokenized twice")
        patch.setattr(block.bridge, "build_windows", unexpected_encode)
        prefetched = block.forward(x, params)
    assert block.ple_embedding.prefetch_stats["hit"] == 1
    assert torch.equal(prefetched, block.forward(x, params))


@pytest.mark.parametrize("changed", ["input_ids", "prev_ids"])
def test_preblock_prefetch_rejects_stale_history(block, device, changed, monkeypatch):
    monkeypatch.setattr(rt, "PREFETCH_ENABLED", True)
    ids = torch.full((1, rt.PREFETCH_MIN_TOKENS), 1001)
    params = {"input_ids": ids, "prev_ids": torch.full((1, 7), 1002)}
    x = torch.zeros((*ids.shape, 3, 256), device = device)
    before = block.forward(x, params)
    block.prefetch(ids, params)
    params[changed][0, -1] = 5
    out = block.forward(x, params)
    assert not torch.equal(before, out)
    assert torch.equal(out, block.forward(x, params))


def test_preblock_requires_prev_ids_past_position_zero(block, device):
    ids = torch.tensor([[1001, 1002]], dtype = torch.int64)
    x = torch.randn((1, 2, 3, 256), dtype = torch.float32, device = device)
    with pytest.raises(ValueError, match = "prev_ids"):
        block.forward(x, {"input_ids": ids, "position": 1})
    with pytest.raises(ValueError, match = "prev_ids"):
        block.forward(x, {"input_ids": ids, "cache_seqlens": torch.tensor([1])})
    out = block.forward(x, {"input_ids": ids})
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("seq_len", [1, 8, 9])
def test_preblock_sequence_lengths_and_mixed_keep(block, device, seq_len):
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
