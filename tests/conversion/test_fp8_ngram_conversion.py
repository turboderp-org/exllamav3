"""
FP8 hashed n-gram embedding tables with a per-tensor scalar weight_scale (Qwen4-35B-A3B-FP8) vs
fixed-width FP8 tables with a per-block E8M0 .scale table (DeepSeek-V4.1 Engram).

Contracts (CPU only, real safetensors files):

- NgramSource loads optional {prefix}.weight_scale and applies it in decode_rows() / rows_on()
  (and compute_head_bias()) across shard boundaries.
- Non-scalar or non-float weight_scale raises AssertionError in both NgramSource and NGramEmbedding.
- prepare_ngram_table_for_conversion() routes sharded F8_E4M3 + scalar weight_scale tables to
  quantize_ngram_tables() (not copy_tensors_streamed), while F8_E4M3 + .scale tables still take
  the unquantized copy_tensors_streamed() path (copying both weight and scale tensors).
- ngram_sources_from_dir() accepts a synthetic Qwen4-FP8 checkpoint and returns NgramSource with
  weight_scale populated, while still rejecting DeepSeek-style fixed-width FP8 + .scale tables.
- NGramEmbedding applies weight_scale in fetch_rows(), forward_reference(), and _decode() for both
  disk-streamed and RAM loads, preserves weight_scale across tp_export() / tp_import(), clears it
  in unload() and quantized (.trellis) loads so calibration never double-scales, and applies E8M0
  .scale in fetch_rows().
"""

import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from exllamav3.conversion import ngram as ngram_conv
from exllamav3.conversion.ngram import (
    NgramSource,
    compute_head_bias,
    ngram_sources_from_dir,
    prepare_ngram_table_for_conversion,
)
from exllamav3.loader.safetensors import SafetensorsCollection
from exllamav3.modules.ngram_embedding import NGramEmbedding

from testlib.checkpoint import module_config, write_tensors

pytestmark = pytest.mark.nogpu

PARENT = "model.language_model.layers.1.ple.ple_embedding"
KEY = f"{PARENT}.ngram_embedding"
HEAD_DIM = 32
NGRAM_SIZE = 3
HEADS_PER_NGRAM = 2
NUM_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM  # 4
PLE_EMBED_DIM = NUM_HEADS * HEAD_DIM            # 128
SHARD_ROWS = 32
TOTAL_ROWS = SHARD_ROWS * 2                     # 64
HEAD_SIZES = [13, 17, 17, 17]                   # sums to 64
HEAD_OFFSETS = [0, 13, 30, 47]
MULTIPLIERS = [11, 29, 43]
SCALE_VAL = 0.005126953125                      # exact BF16 scale from Qwen4-35B-A3B-FP8


def _make_fp8_shards(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    s0 = (torch.randn((SHARD_ROWS, HEAD_DIM), generator = gen) * 40.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    s1 = (torch.randn((SHARD_ROWS, HEAD_DIM), generator = gen) * 40.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return s0, s1


def _write_qwen4_fp8_dir(
    tmp_path,
    scale_tensor: torch.Tensor | None = None,
    include_config: bool = False,
) -> tuple[str, torch.Tensor, float | None]:
    """Write a 2-shard Qwen4-FP8-style n-gram table with optional scalar weight_scale."""
    model_dir = str(tmp_path / "qwen4_fp8")
    s0, s1 = _make_fp8_shards(seed = 7)
    f0 = {
        f"{KEY}.shard_0.weight": s0,
        f"{PARENT}.ngram_heads_offsets": torch.tensor(HEAD_OFFSETS, dtype = torch.int64),
        f"{PARENT}.ngram_heads_vocab_sizes": torch.tensor(HEAD_SIZES, dtype = torch.int64),
        f"{PARENT}.layer_multipliers": torch.tensor(MULTIPLIERS, dtype = torch.int64),
    }
    scale_f = None
    if scale_tensor is not None:
        f0[f"{KEY}.weight_scale"] = scale_tensor
        if scale_tensor.is_floating_point() and scale_tensor.numel() == 1:
            scale_f = float(scale_tensor.float().item())
    f1 = {f"{KEY}.shard_1.weight": s1}
    write_tensors(f0, model_dir, "model-00001-of-00002.safetensors")
    write_tensors(f1, model_dir, "model-00002-of-00002.safetensors")

    if include_config:
        cfg = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "vocab_size": 128,
                "hidden_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 256,
                "eos_token_id": 0,
                "hc_count": 2,
                "ple_layer_ids": [2],
                "ple_embed_dim": PLE_EMBED_DIM,
                "ple_conv_kernel_size": 4,
                "ngram_size": NGRAM_SIZE,
                "heads_per_ngram": HEADS_PER_NGRAM,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 64,
                "shared_expert_intermediate_size": 64,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 32,
                "indexer_budget": 16,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                    "mrope_section": [4, 2, 2],
                },
            },
        }
        with open(os.path.join(model_dir, "config.json"), "w") as f:
            json.dump(cfg, f)

    return model_dir, torch.cat([s0, s1], dim = 0), scale_f


def _make_ngram_module(config, stream_from_disk: bool = True) -> NGramEmbedding:
    return NGramEmbedding(
        config = config,
        key = KEY,
        ngram_size = NGRAM_SIZE,
        heads_per_ngram = HEADS_PER_NGRAM,
        ple_embed_dim = PLE_EMBED_DIM,
        eos_token_id = 0,
        stream_from_disk = stream_from_disk,
        out_dtype = torch.float32,
    )


@pytest.mark.parametrize("scale_tensor", [
    torch.tensor([SCALE_VAL], dtype = torch.bfloat16),
    torch.tensor(SCALE_VAL, dtype = torch.float16),
    torch.tensor([SCALE_VAL], dtype = torch.float32),
], ids = ["bf16_1d", "fp16_0d", "fp32_1d"])
def test_ngram_source_applies_weight_scale_across_shards(tmp_path, scale_tensor):
    model_dir, full_fp8, expected_scale = _write_qwen4_fp8_dir(tmp_path, scale_tensor = scale_tensor)
    stc = SafetensorsCollection(model_dir)
    try:
        src = NgramSource(file_map = stc.tensor_file_map, prefix = KEY, row_dim = HEAD_DIM)
        assert src.weight_scale == pytest.approx(expected_scale)

        # Span shard_0 -> shard_1 boundary
        got = src.rows_on(20, 44, "cpu")
        want = full_fp8[20:44].float() * expected_scale
        assert torch.allclose(got, want, atol = 1e-6, rtol = 0.0)

        # decode_rows() matches rows_on() on arbitrary gathered rows (used by convert_ngram --verify_rows)
        idx = [0, 31, 32, 63]
        raw = torch.cat([src.read_rows(i, i + 1) for i in idx])
        assert torch.allclose(src.decode_rows(raw), full_fp8[idx].float() * expected_scale, atol = 1e-6, rtol = 0.0)

        # compute_head_bias() uses scaled rows
        bias = compute_head_bias(src, "cpu", rows_per_head = 64)
        for h, (off, sz) in enumerate(zip(HEAD_OFFSETS, HEAD_SIZES)):
            want_h = (full_fp8[off : off + sz].float() * expected_scale).mean(dim = 0).half()
            assert torch.allclose(bias[h], want_h, atol = 1e-3, rtol = 0.0)
    finally:
        stc.close()


@pytest.mark.parametrize("bad_scale", [
    torch.tensor([1.0, 2.0], dtype = torch.bfloat16),
    torch.tensor([1], dtype = torch.int32),
], ids = ["non_scalar", "non_float"])
def test_invalid_weight_scale_rejected(tmp_path, bad_scale):
    model_dir, _, _ = _write_qwen4_fp8_dir(tmp_path, scale_tensor = bad_scale)
    stc = SafetensorsCollection(model_dir)
    try:
        with pytest.raises(AssertionError):
            NgramSource(file_map = stc.tensor_file_map, prefix = KEY, row_dim = HEAD_DIM)

        cfg = SimpleNamespace(stc = stc, infer_params = None)
        mod = _make_ngram_module(cfg, stream_from_disk = True)
        with pytest.raises(AssertionError):
            mod.load(torch.device("cpu"))
    finally:
        stc.close()


def test_prepare_conversion_quantizes_qwen4_fp8_and_copies_deepseek_e8m0(tmp_path, monkeypatch):
    # 1. Qwen4-FP8 sharded F8_E4M3 + scalar BF16 weight_scale -> routes to quantize_ngram_tables()
    qwen_dir, full_fp8, expected_scale = _write_qwen4_fp8_dir(
        tmp_path, scale_tensor = torch.tensor([SCALE_VAL], dtype = torch.bfloat16)
    )
    stc = SafetensorsCollection(qwen_dir)
    out_dir = str(tmp_path / "qwen_out")
    captured = {}

    def fake_quantize(sources, out_path, K, devices, resume):
        captured["sources"] = sources
        captured["out_path"] = out_path
        captured["K"] = K
        captured["devices"] = devices
        captured["resume"] = resume
        write_tensors({f"{KEY}.trellis": torch.zeros((TOTAL_ROWS, 1 + HEAD_DIM * K // 16), dtype = torch.int16)},
                      os.path.dirname(out_path), os.path.basename(out_path))

    monkeypatch.setattr(ngram_conv, "quantize_ngram_tables", fake_quantize)
    try:
        cfg = SimpleNamespace(stc = stc, infer_params = None)
        mod = _make_ngram_module(cfg)
        model = SimpleNamespace(modules = [[mod]])
        res = prepare_ngram_table_for_conversion(
            {"out_dir": out_dir, "bits": 4.0, "devices": "0"}, cfg, model
        )
        assert res == os.path.join(out_dir, "ngram_embedding.safetensors")
        assert len(captured["sources"]) == 1
        src = captured["sources"][0]
        assert src.weight_scale == pytest.approx(expected_scale)
        assert torch.allclose(src.rows_on(0, TOTAL_ROWS, "cpu"), full_fp8.float() * expected_scale, atol = 1e-6)
        assert stc.has_tensor(f"{KEY}.trellis")
    finally:
        stc.close()

    # 2. DeepSeek-V4.1 style F8_E4M3 .weight + per-block E8M0 .scale -> still copied unquantized
    ds_dir = str(tmp_path / "ds_fp8")
    ds_out = str(tmp_path / "ds_out")
    ds_key = "model.layers.1.engram.ngram_embedding"
    ds_w = _make_fp8_shards(seed = 11)[0]
    ds_s = torch.full((SHARD_ROWS, 1), 125, dtype = torch.uint8)
    write_tensors({f"{ds_key}.weight": ds_w, f"{ds_key}.scale": ds_s}, ds_dir)
    ds_stc = SafetensorsCollection(ds_dir)
    quant_called = []
    monkeypatch.setattr(ngram_conv, "quantize_ngram_tables", lambda *a, **kw: quant_called.append(1))
    try:
        ds_cfg = SimpleNamespace(stc = ds_stc, infer_params = None)
        ds_mod = NGramEmbedding(
            config = ds_cfg,
            key = ds_key,
            ngram_size = NGRAM_SIZE,
            heads_per_ngram = HEADS_PER_NGRAM,
            ple_embed_dim = PLE_EMBED_DIM,
            eos_token_id = 0,
            head_vocab_sizes = [8, 8, 8, 8],
            layer_multipliers = MULTIPLIERS,
        )
        ds_model = SimpleNamespace(modules = [[ds_mod]])
        res = prepare_ngram_table_for_conversion(
            {"out_dir": ds_out, "bits": 4.0, "devices": "0"}, ds_cfg, ds_model
        )
        assert not quant_called
        with safe_open(res, framework = "pt") as f:
            assert set(f.keys()) == {f"{ds_key}.weight", f"{ds_key}.scale"}
            assert torch.equal(f.get_tensor(f"{ds_key}.weight").view(torch.uint8), ds_w.view(torch.uint8))
            assert torch.equal(f.get_tensor(f"{ds_key}.scale"), ds_s)
    finally:
        ds_stc.close()


def test_prepare_conversion_copies_sharded_fixed_width_e8m0(tmp_path, monkeypatch):
    """Sharded fixed-width FP8 + E8M0 .scale tables copy all weight and scale shards via RowTable.find()."""
    sh_dir = str(tmp_path / "sharded_e8m0")
    sh_out = str(tmp_path / "sharded_e8m0_out")
    sh_key = "model.layers.1.engram.ngram_embedding"
    w0, w1 = _make_fp8_shards(seed = 23)
    s0 = torch.full((SHARD_ROWS, 1), 124, dtype = torch.uint8)
    s1 = torch.full((SHARD_ROWS, 1), 126, dtype = torch.uint8)
    write_tensors({f"{sh_key}.shard_0.weight": w0, f"{sh_key}.shard_0.scale": s0},
                  sh_dir, "model-00001-of-00002.safetensors")
    write_tensors({f"{sh_key}.shard_1.weight": w1, f"{sh_key}.shard_1.scale": s1},
                  sh_dir, "model-00002-of-00002.safetensors")
    stc = SafetensorsCollection(sh_dir)
    quant_called = []
    monkeypatch.setattr(ngram_conv, "quantize_ngram_tables", lambda *a, **kw: quant_called.append(1))
    try:
        cfg = SimpleNamespace(stc = stc, infer_params = None)
        mod = NGramEmbedding(
            config = cfg,
            key = sh_key,
            ngram_size = NGRAM_SIZE,
            heads_per_ngram = HEADS_PER_NGRAM,
            ple_embed_dim = PLE_EMBED_DIM,
            eos_token_id = 0,
            head_vocab_sizes = HEAD_SIZES,
            layer_multipliers = MULTIPLIERS,
        )
        model = SimpleNamespace(modules = [[mod]])
        res = prepare_ngram_table_for_conversion(
            {"out_dir": sh_out, "bits": 4.0, "devices": "0"}, cfg, model
        )
        assert not quant_called
        with safe_open(res, framework = "pt") as f:
            assert set(f.keys()) == {
                f"{sh_key}.shard_0.weight",
                f"{sh_key}.shard_1.weight",
                f"{sh_key}.shard_0.scale",
                f"{sh_key}.shard_1.scale",
            }
            assert torch.equal(f.get_tensor(f"{sh_key}.shard_0.weight").view(torch.uint8), w0.view(torch.uint8))
            assert torch.equal(f.get_tensor(f"{sh_key}.shard_1.weight").view(torch.uint8), w1.view(torch.uint8))
            assert torch.equal(f.get_tensor(f"{sh_key}.shard_0.scale"), s0)
            assert torch.equal(f.get_tensor(f"{sh_key}.shard_1.scale"), s1)
    finally:
        stc.close()


def test_ngram_sources_from_dir_accepts_qwen4_fp8(tmp_path):
    model_dir, full_fp8, expected_scale = _write_qwen4_fp8_dir(
        tmp_path, scale_tensor = torch.tensor([SCALE_VAL], dtype = torch.bfloat16), include_config = True
    )
    sources = ngram_sources_from_dir(model_dir)
    assert len(sources) == 1
    assert sources[0].prefix == KEY
    assert sources[0].weight_scale == pytest.approx(expected_scale)
    assert torch.allclose(sources[0].rows_on(0, TOTAL_ROWS, "cpu"), full_fp8.float() * expected_scale, atol = 1e-6)

    # Adding a per-block E8M0 .scale table makes it a fixed-width FP8 table, which
    # ngram_sources_from_dir() must still reject
    write_tensors(
        {f"{KEY}.shard_0.scale": torch.full((SHARD_ROWS, 1), 127, dtype = torch.uint8)},
        model_dir,
        "model-00003-of-00003.safetensors",
    )
    with pytest.raises(ValueError, match = "Fixed-width FP8 n-gram table"):
        ngram_sources_from_dir(model_dir)


@pytest.mark.parametrize("stream_from_disk", [True, False], ids = ["disk", "ram"])
def test_ngram_embedding_unquantized_weight_scale_and_tp_roundtrip(tmp_path, stream_from_disk):
    model_dir, full_fp8, expected_scale = _write_qwen4_fp8_dir(
        tmp_path, scale_tensor = torch.tensor([SCALE_VAL], dtype = torch.bfloat16)
    )
    stc = SafetensorsCollection(model_dir)
    cfg = SimpleNamespace(stc = stc, infer_params = None)
    mod = _make_ngram_module(cfg, stream_from_disk = stream_from_disk)
    try:
        mod.load(torch.device("cpu"))
        assert mod.weight_scale == pytest.approx(expected_scale)

        uids = torch.tensor([0, 12, 31, 32, 47, 63], dtype = torch.int64)
        want_rows = full_fp8[uids].float() * expected_scale
        got_rows = mod.fetch_rows(uids, out_dtype = torch.float32)
        assert torch.allclose(got_rows, want_rows, atol = 1e-6, rtol = 0.0)

        # _decode() fast path matches fetch_rows()
        raw = mod.table.fetch(uids)
        got_dec = mod._decode(raw, SimpleNamespace(uids = uids), uids.numel())
        assert torch.allclose(got_dec, want_rows, atol = 1e-6, rtol = 0.0)

        # forward_reference() matches scaled gather
        tokens = torch.tensor([[0, 0, 5, 9, 12, 3]], dtype = torch.int64)
        ref_ids = mod.compute_ngram_ids(tokens, out_len = 4)
        want_out = (full_fp8[ref_ids].float() * expected_scale).reshape(1, 4, PLE_EMBED_DIM)
        got_out = mod.forward_reference(tokens, {}, out_dtype = torch.float32)
        assert torch.allclose(got_out, want_out, atol = 1e-6, rtol = 0.0)

        # tp_export() / tp_import() preserves weight_scale
        sent = {}
        class _FakeProducer:
            def send(self, t):
                k = len(sent)
                sent[k] = t.clone()
                return k
        class _FakeConsumer:
            def recv(self, k, cuda = False):
                return sent[k].clone()

        exported = mod.tp_export(None, _FakeProducer())
        assert exported["weight_scale"] == pytest.approx(expected_scale)
        imported = NGramEmbedding.tp_import({"consumer": _FakeConsumer(), "device": torch.device("cpu")}, exported, None)
        try:
            assert imported.weight_scale == pytest.approx(expected_scale)
            assert torch.allclose(imported.fetch_rows(uids, out_dtype = torch.float32), want_rows, atol = 1e-6)
        finally:
            imported.unload()
            assert imported.weight_scale is None
    finally:
        mod.unload()
        assert mod.weight_scale is None
        stc.close()


def test_ngram_embedding_trellis_load_ignores_source_weight_scale(tmp_path):
    """During conversion calibration, both source .weight_scale and quantized .trellis are in stc;
    loading .trellis must NOT retain or apply weight_scale."""
    model_dir, _, _ = _write_qwen4_fp8_dir(
        tmp_path, scale_tensor = torch.tensor([SCALE_VAL], dtype = torch.bfloat16)
    )
    stc = SafetensorsCollection(model_dir)
    quant_path = write_tensors(
        {
            f"{KEY}.shard_0.trellis": torch.zeros((SHARD_ROWS, 1 + HEAD_DIM * 2 // 16), dtype = torch.int16),
            f"{KEY}.shard_1.trellis": torch.zeros((SHARD_ROWS, 1 + HEAD_DIM * 2 // 16), dtype = torch.int16),
            f"{KEY}.head_offsets": torch.tensor(HEAD_OFFSETS, dtype = torch.int64),
            f"{KEY}.head_vocab_sizes": torch.tensor(HEAD_SIZES, dtype = torch.int64),
            f"{KEY}.layer_multipliers": torch.tensor(MULTIPLIERS, dtype = torch.int64),
            f"{KEY}.head_bias": torch.ones((NUM_HEADS, HEAD_DIM), dtype = torch.float16),
        },
        str(tmp_path / "quant"),
        "ngram_embedding.safetensors",
    )
    stc.add_tensor_files(quant_path, warn_if_override = False)
    cfg = SimpleNamespace(stc = stc, infer_params = None)
    mod = _make_ngram_module(cfg, stream_from_disk = True)
    try:
        mod.load(torch.device("cpu"))
        assert mod.K == 2
        assert mod.weight_scale is None
        assert mod.scale is None
        # Zero trellis words have fp16 row scale 0, so decoded rows equal head_bias (1.0) without weight_scale
        uids = torch.tensor([0, 13, 31, 32, 47, 63], dtype = torch.int64)
        got = mod.fetch_rows(uids, out_dtype = torch.float32)
        assert torch.allclose(got, torch.ones((uids.numel(), HEAD_DIM), dtype = torch.float32), atol = 1e-6, rtol = 0.0)
    finally:
        mod.unload()
        stc.close()


def test_ngram_embedding_fetch_rows_applies_e8m0_scale(tmp_path):
    """Unquantized E8M0 per-block .scale table (DeepSeek-V4.1) decodes identically in fetch_rows()."""
    w = _make_fp8_shards(seed = 19)[0]
    e8m0 = torch.tensor([[124, 128]] * SHARD_ROWS, dtype = torch.uint8)
    cfg = module_config(
        {
            f"{KEY}.weight": w,
            f"{KEY}.scale": e8m0,
        },
        tmp_path / "e8m0",
    )
    mod = NGramEmbedding(
        config = cfg,
        key = KEY,
        ngram_size = NGRAM_SIZE,
        heads_per_ngram = HEADS_PER_NGRAM,
        ple_embed_dim = PLE_EMBED_DIM,
        eos_token_id = 0,
        stream_from_disk = True,
        head_vocab_sizes = [8, 8, 8, 8],
        layer_multipliers = MULTIPLIERS,
    )
    try:
        mod.load(torch.device("cpu"))
        uids = torch.tensor([0, 5, 31], dtype = torch.int64)
        got = mod.fetch_rows(uids, out_dtype = torch.float32)
        s = (e8m0[uids].float() - 127.0).exp2()
        want = (w[uids].float().view(3, 2, -1) * s.unsqueeze(-1)).view(3, -1)
        assert torch.allclose(got, want, atol = 1e-6, rtol = 0.0)
    finally:
        mod.unload()
        cfg.stc.close()
