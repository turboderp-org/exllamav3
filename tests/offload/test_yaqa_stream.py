"""
CPU-only unit tests for the streaming variant in util/yaqa_stream.py (--diag --unweighted runs of a model that
fits neither in VRAM nor in VRAM+RAM).

No real model is loaded: a small fake causal-LM (embedding + a few 2-linear layers + norm + lm_head) is saved to a
temporary safetensors checkpoint, and the stream machinery (shard reader, RAM tier, attach/detach, per-layer
checkpointing) is checked against a direct (non-streamed) reference run.
"""

import json
import os
import types

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

import util.yaqa_hessians as yh
import util.yaqa_stream as ys

pytestmark = [pytest.mark.nogpu]


# ---- A small fake causal-LM with the plain naming the key mapper treats as identity --------------------------

class FakeLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim, bias = False)
        self.linear2 = nn.Linear(dim, dim, bias = False)

    def forward(self, x, **kw):
        return self.linear2(torch.relu(self.linear1(x)))


class FakeBackbone(nn.Module):
    def __init__(self, dim, n_layers):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, dim)
        self.layers = nn.ModuleList([FakeLayer(dim) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, input_ids, **kw):
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class FakeForLM(nn.Module):
    def __init__(self, dim, n_layers, vocab = 16):
        super().__init__()
        self.model = FakeBackbone(dim, n_layers)
        self.lm_head = nn.Linear(dim, vocab, bias = False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(self, input_ids, **kw):
        h = self.model(input_ids, **kw)
        out = types.SimpleNamespace()
        out.logits = self.lm_head(h)
        return out


def make_fake_model(dim, n_layers, seed):
    torch.manual_seed(seed)
    return FakeForLM(dim, n_layers)


def save_fake_checkpoint(model, dir):
    # state_dict (not named_parameters): a real checkpoint stores persistent buffers too, and the
    # stream's meta-buffer materialization reads them back
    os.makedirs(dir, exist_ok = True)
    tensors = {n: p.detach() for n, p in model.state_dict().items()}
    save_file(tensors, f"{dir}/model.safetensors")
    with open(f"{dir}/model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {}, "weight_map": {k: "model.safetensors" for k in tensors}}, f)


def save_fake_checkpoint_mm(model, dir, prefix = "model.language_model."):
    # A multimodal-style checkpoint: the backbone weights keep a longer prefix ("model.language_model.X")
    # than the loaded text-only model ("model.X"); lm_head stays top-level. This is what makes the checkpoint
    # key differ from the model's parameter name, which the stream's attach/detach must map
    os.makedirs(dir, exist_ok = True)
    tensors = {}
    for n, t in model.state_dict().items():
        key = prefix + n[len("model."):] if n.startswith("model.") else n
        tensors[key] = t.detach()
    save_file(tensors, f"{dir}/model.safetensors")
    with open(f"{dir}/model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {}, "weight_map": {k: "model.safetensors" for k in tensors}}, f)


def load_fake_model(dir, dim, n_layers):
    m = FakeForLM(dim, n_layers)
    from safetensors import safe_open
    with safe_open(f"{dir}/model.safetensors", framework = "pt", device = "cpu") as f:
        m.load_state_dict({k: f.get_tensor(k) for k in f.keys()})
    return m


def make_args(model_dir, cal_data, out_dir, **over):
    base = dict(
        model_dir = model_dir, cal_data = cal_data, out_dir = out_dir, device = "0",
        layers = None, rows = None, skip_rows = 0, cols = None, sides = "out", diag = True,
        unweighted = True, samples = 1, temperature = 1.0, seed = 0, tf32 = True,
        pattern = ".*", key_prefix = None, head = None, log_interval = 1000, dry_run = True,
        cpu_budget = 10.0, pinned_layers = 0,
    )
    base.update(over)
    return types.SimpleNamespace(**base)


def make_rows(rows_of_ids):
    # load_rows returns each row as [1, n] (batch 1)
    return [torch.tensor([r], dtype = torch.long) for r in rows_of_ids]


# ---- ShardStore ---------------------------------------------------------------------------------------------

def test_shard_store_reads_tensors(tmp_path):
    m = make_fake_model(8, 2, seed = 0)
    save_fake_checkpoint(m, str(tmp_path))
    store = ys.ShardStore(str(tmp_path))
    expected = dict(m.named_parameters())
    for key, t in expected.items():
        got = store.get(key)
        assert torch.equal(got, t), key
    store.close()


def test_shard_store_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        ys.ShardStore(str(tmp_path / "nope"))


# ---- checkpoint key mapping -------------------------------------------------------------------------------

def test_key_mapping_plain_causal_lm(monkeypatch):
    # plain naming: checkpoint keys are "model.layers.N..." -> prefix "model.", the map is identity
    monkeypatch.setattr(yh, "checkpoint_keys", lambda d: [
        "model.embed_tokens.weight", "model.layers.0.linear1.weight", "model.layers.0.linear2.weight",
        "model.norm.weight", "lm_head.weight",
    ])
    assert ys.checkpoint_backbone_prefix("/x") == "model."
    assert ys.map_ckpt_key("model.layers.0.linear1.weight", "model", "model.") == "model.layers.0.linear1.weight"
    assert ys.map_ckpt_key("lm_head.weight", "model", "model.") == "lm_head.weight"


def test_key_mapping_multimodal_prefix(monkeypatch):
    # a multimodal checkpoint keeps "model.language_model" and extra mtp/visual keys that must be skipped
    monkeypatch.setattr(yh, "checkpoint_keys", lambda d: [
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.linear_attn.dt_bias",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.norm.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "mtp.layers.0.fc.weight",
        "lm_head.weight",
    ])
    assert ys.checkpoint_backbone_prefix("/x") == "model.language_model."
    assert ys.map_ckpt_key("model.layers.0.linear_attn.dt_bias", "model", "model.language_model.") \
        == "model.language_model.layers.0.linear_attn.dt_bias"
    assert ys.map_ckpt_key("model.embed_tokens.weight", "model", "model.language_model.") \
        == "model.language_model.embed_tokens.weight"
    assert ys.map_ckpt_key("lm_head.weight", "model", "model.language_model.") == "lm_head.weight"


# ---- checkpoint tensor bytes + the model-aware VRAM peak estimate -------------------------------------------

def test_checkpoint_tensor_meta_reads_headers(tmp_path):
    # header-only scan: bytes = prod(shape) * dtype size (the fake model is float32), no tensor data read
    m = make_fake_model(8, 2, seed = 0)
    save_fake_checkpoint(m, str(tmp_path))
    meta = ys.checkpoint_tensor_meta(str(tmp_path))
    assert meta["model.embed_tokens.weight"] == (16 * 8 * 4, [16, 8])
    assert meta["model.layers.0.linear1.weight"] == (8 * 8 * 4, [8, 8])
    assert meta["model.norm.weight"] == (8 * 4, [8])
    assert meta["lm_head.weight"] == (8 * 16 * 4, [16, 8])  # nn.Linear weight is [out, in]


def test_stream_peak_bytes_plain(tmp_path):
    # resident (embed 512 + norm weight/bias 32 + 32 + lm_head 512) + 1 pinned layer (512) + one streamed
    # layer (512) + boundary states (2 layers * 10 tokens * 8 hidden * 2) + logits (10 * 16 * 8) + overhead
    m = make_fake_model(8, 2, seed = 0)
    save_fake_checkpoint(m, str(tmp_path))
    resident = 512 + 32 + 32 + 512
    layer = 512
    peak = ys.stream_peak_bytes(str(tmp_path), cols = 10, pinned_layers = 1)
    assert peak == resident + layer + layer + (2 * 10 * 8 * 2) + (10 * 16 * 8) + 3.5 * 1024 ** 3
    # zero pinned layers: the pinned term drops out, everything else is the same
    peak0 = ys.stream_peak_bytes(str(tmp_path), cols = 10, pinned_layers = 0)
    assert peak - peak0 == layer


def test_stream_peak_bytes_pinned_capped_at_layer_count(tmp_path):
    # asking for more pinned layers than the model has pins all of them, not more
    m = make_fake_model(8, 2, seed = 0)
    save_fake_checkpoint(m, str(tmp_path))
    assert ys.stream_peak_bytes(str(tmp_path), cols = 10, pinned_layers = 10) \
        == ys.stream_peak_bytes(str(tmp_path), cols = 10, pinned_layers = 2)


def test_stream_peak_bytes_multimodal_prefix(tmp_path):
    # the multimodal checkpoint keeps "model.language_model": the layers/norm match under that prefix,
    # the top-level lm_head still matches, and the visual/mtp keys are ignored
    m = make_fake_model(8, 2, seed = 0)
    save_fake_checkpoint_mm(m, str(tmp_path))
    peak = ys.stream_peak_bytes(str(tmp_path), cols = 10, pinned_layers = 0)
    assert peak == (512 + 32 + 32 + 512) + 512 + (2 * 10 * 8 * 2) + (10 * 16 * 8) + 3.5 * 1024 ** 3


# ---- RamTier LRU -------------------------------------------------------------------------------------------

class FakeStore:
    def __init__(self, tensors):
        self.tensors = tensors

    def get(self, key, device = "cpu"):
        return self.tensors[key]

    def close(self):
        pass


def test_ram_tier_lru_eviction():
    # four 100-byte tensors, cap 250 -> only the two most recently used survive
    tensors = {f"k{i}": torch.full((25,), float(i)) for i in range(4)}  # 25 float32 = 100 bytes
    tier = ys.RamTier(FakeStore(tensors), cap_bytes = 250)
    for i in range(4):
        tier.ensure([f"k{i}"])
    assert tier.used <= 250
    assert set(tier.cache) == {"k2", "k3"}  # k0, k1 evicted (least recently used)
    # re-ensure k0: it evicts the current LRU (k2), keeping k3 and adding k0
    tier.ensure(["k0"])
    assert "k2" not in tier.cache and "k0" in tier.cache and "k3" in tier.cache


def test_ram_tier_zero_cap():
    tier = ys.RamTier(FakeStore({"a": torch.ones(10)}), cap_bytes = 0)
    out = tier.ensure(["a"])
    assert torch.equal(out["a"], torch.ones(10))
    assert tier.cache == {}  # nothing is retained


def test_ram_tier_clones_into_anonymous_memory():
    # The tier must hold independent copies, never views over the store's tensors: the store's tensors are
    # mmap views over the shards, and keeping them in the tier (as .contiguous() would) leaves the tier in
    # page cache, which the kernel reclaims under the streaming's fault storm and re-faults from NVMe
    # (reclaim thrash -> global OOM). A clone makes the tier honest anonymous RAM the kernel can swap
    src = torch.arange(16.0).reshape(4, 4)
    tier = ys.RamTier(FakeStore({"k": src}), cap_bytes = 1024)
    t = tier.ensure(["k"])["k"]
    assert t.data_ptr() != src.data_ptr()  # independent storage
    assert torch.equal(t, src)
    src.add_(1.0)  # the shard's data changes; the tier's copy must not
    assert torch.equal(t, torch.arange(16.0).reshape(4, 4))


# ---- attach/detach + checkpoint backward correctness ------------------------------------------------------

def test_attach_detach_swap_keeps_grad():
    # The layer-local backward needs the weight (dx = dy @ W); the .data-swap attach must keep it alive through
    # the recompute even though detach empties the shell before the backward runs. early_stop=False (as the
    # streamer uses) makes the recompute run fn in full, so the detach actually runs and the shell is empty again
    torch.manual_seed(0)
    layer = nn.Linear(8, 4, bias = False)
    layer.weight.requires_grad_(False)
    W = torch.randn(4, 8)

    def attach():
        layer.weight.data = W.clone()

    def detach():
        layer.weight.data = torch.empty(0, dtype = torch.float32)

    detach()

    def fn(x):
        attach()
        out = layer(x)
        detach()
        return out

    x = torch.randn(3, 8, requires_grad = True)
    out = torch.utils.checkpoint.checkpoint(fn, x, use_reentrant = False, early_stop = False)

    layer.weight.data = W.clone()
    xr = x.detach().clone().requires_grad_(True)
    yr = layer(xr)
    g = torch.randn(3, 4)
    yr.backward(g)
    ref = xr.grad.clone()
    layer.weight.data = W.clone()

    out.backward(g)
    assert torch.allclose(x.grad, ref)
    assert layer.weight.data.numel() == 0  # shell is empty again


# ---- build_stream_model + stream output matches the direct run ----------------------------------------------

def build_streamed(tmp_path, dim, n_layers, seed):
    m0 = make_fake_model(dim, n_layers, seed)
    save_fake_checkpoint(m0, str(tmp_path))
    model_dir = str(tmp_path)
    model, streamer = ys.build_stream_model(
        model_dir, "cpu", 10 * 1024**3, builder = lambda d: make_fake_model(dim, n_layers, seed = 1))
    return model, streamer, model_dir


def test_stream_output_matches_direct(tmp_path):
    dim, n_layers, seed = 8, 3, 7
    model, streamer, model_dir = build_streamed(tmp_path, dim, n_layers, seed)
    ref = load_fake_model(model_dir, dim, n_layers)

    ids = torch.randint(0, 16, (1, 12))
    with torch.no_grad():
        streamed = model(input_ids = ids, use_cache = False).logits
        direct = ref(input_ids = ids, use_cache = False).logits
    assert torch.allclose(streamed, direct, atol = 1e-5)
    # the forward leaves only the last layer resident (the backward's recompute re-attaches it and
    # detach_all frees it); freeing it explicitly shows the stream releases every layer
    streamer.detach_all()
    for i in range(n_layers):
        assert all(p.data.numel() == 0 for p in streamer.layers[i].parameters())


def test_build_stream_model_meta_init(tmp_path):
    # The real path meta-inits the model (accelerate init_empty_weights): at LayerStreamer init the layer params
    # are meta, and set_data cannot cross from meta to a real device ("incompatible tensor type").
    # build_stream_model must replace the meta layer params with real empty shells on the compute device, and the
    # streamed pass over the meta-built model must still match the direct (checkpoint) reference
    m0 = make_fake_model(8, 2, seed = 0)
    save_fake_checkpoint(m0, str(tmp_path))
    model_dir = str(tmp_path)

    def meta_builder(d):
        from accelerate import init_empty_weights
        with init_empty_weights():
            return FakeForLM(8, 2)

    model, streamer = ys.build_stream_model(model_dir, "cpu", 10 * 1024**3, builder = meta_builder)
    # every streamed layer param is now a real empty shell on the compute device (not meta)
    for i in range(2):
        for p in streamer.layers[i].parameters():
            assert not p.is_meta and p.data.numel() == 0 and p.device.type == "cpu"

    ref = load_fake_model(model_dir, 8, 2)
    ids = torch.randint(0, 16, (1, 12))
    with torch.no_grad():
        streamed = model(input_ids = ids, use_cache = False).logits
        direct = ref(input_ids = ids, use_cache = False).logits
    assert torch.allclose(streamed, direct, atol = 1e-5)


def test_stream_multimodal_prefix(tmp_path):
    # The checkpoint keeps "model.language_model" while the loaded model names the backbone "model". The RAM
    # tier is keyed by checkpoint keys, so attach must index by the mapped key, not the model's parameter name
    # (indexing by the model name raised KeyError: 'model.layers.0.linear1.weight' on the real multimodal model)
    m0 = make_fake_model(8, 2, seed = 0)
    save_fake_checkpoint_mm(m0, str(tmp_path))
    model_dir = str(tmp_path)
    model, streamer = ys.build_stream_model(
        model_dir, "cpu", 10 * 1024**3, builder = lambda d: make_fake_model(8, 2, seed = 1))

    ids = torch.randint(0, 16, (1, 12))
    with torch.no_grad():
        streamed = model(input_ids = ids, use_cache = False).logits
        direct = m0(input_ids = ids, use_cache = False).logits
    assert torch.allclose(streamed, direct, atol = 1e-5)
    # the forward leaves only the last layer resident (the backward's recompute re-attaches it and
    # detach_all frees it); freeing it explicitly shows the stream releases every layer
    streamer.detach_all()
    for i in range(2):
        assert all(p.data.numel() == 0 for p in streamer.layers[i].parameters())


# ---- architecture generalization: per-layer buffers, missing final norm, tied lm_head ------------------------

class FakeBufLayer(nn.Module):
    # A layer with a persistent buffer (a per-layer rotary inv_freq, GPT-J style): the buffer is part of
    # the state dict, so the checkpoint stores it; a meta-init'd layer keeps it meta and the stream must
    # materialize it from the checkpoint, or the forward fails deep in the layer
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim, bias = False)
        self.linear2 = nn.Linear(dim, dim, bias = False)
        self.register_buffer("scale_freq", torch.arange(1, dim + 1, dtype = torch.float32), persistent = True)

    def forward(self, x, **kw):
        x = self.linear1(x) * self.scale_freq
        return self.linear2(torch.relu(x))


class FakeBufBackbone(nn.Module):
    def __init__(self, dim, n_layers):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, dim)
        self.layers = nn.ModuleList([FakeBufLayer(dim) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, input_ids, **kw):
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class FakeBufForLM(nn.Module):
    def __init__(self, dim, n_layers, vocab = 16):
        super().__init__()
        self.model = FakeBufBackbone(dim, n_layers)
        self.lm_head = nn.Linear(dim, vocab, bias = False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def forward(self, input_ids, **kw):
        h = self.model(input_ids, **kw)
        out = types.SimpleNamespace()
        out.logits = self.lm_head(h)
        return out


def make_fake_buf_model(dim, n_layers, seed):
    torch.manual_seed(seed)
    return FakeBufForLM(dim, n_layers)


def test_stream_meta_buffers_from_checkpoint(tmp_path):
    # A meta-init'd layer's persistent buffers stay meta; the stream materializes them from the checkpoint
    # (they are stored there, being part of the state dict) and the streamed pass matches the direct run
    dim, n_layers, seed = 8, 2, 3
    m0 = make_fake_buf_model(dim, n_layers, seed)
    save_fake_checkpoint(m0, str(tmp_path))
    model_dir = str(tmp_path)

    def meta_builder(d):
        from accelerate import init_empty_weights
        with init_empty_weights():
            return FakeBufForLM(dim, n_layers)

    model, streamer = ys.build_stream_model(model_dir, "cpu", 10 * 1024**3, builder = meta_builder)
    for i in range(n_layers):
        buf = streamer.layers[i].scale_freq
        assert not buf.is_meta
        assert torch.equal(buf, m0.model.layers[i].scale_freq)

    # direct reference: rebuild the model from the checkpoint's tensors
    from safetensors import safe_open
    ref = FakeBufForLM(dim, n_layers)
    with safe_open(f"{model_dir}/model.safetensors", framework = "pt", device = "cpu") as f:
        ref.load_state_dict({k: f.get_tensor(k) for k in f.keys()})
    ids = torch.randint(0, 16, (1, 12))
    with torch.no_grad():
        streamed = model(input_ids = ids, use_cache = False).logits
        direct = ref(input_ids = ids, use_cache = False).logits
    assert torch.allclose(streamed, direct, atol = 1e-5)


def test_stream_no_final_norm(tmp_path):
    # An architecture without a final norm (GPT-2 style): the resident load must not assume one exists
    class NoNormBackbone(FakeBackbone):
        def __init__(self, dim, n_layers):
            super().__init__(dim, n_layers)
            del self.norm

        def forward(self, input_ids, **kw):
            h = self.embed_tokens(input_ids)
            for layer in self.layers:
                h = layer(h)
            return h

    class NoNormForLM(FakeForLM):
        def __init__(self, dim, n_layers, vocab = 16):
            nn.Module.__init__(self)
            self.model = NoNormBackbone(dim, n_layers)
            self.lm_head = nn.Linear(dim, vocab, bias = False)

    dim, n_layers, seed = 8, 2, 4
    torch.manual_seed(seed)
    m0 = NoNormForLM(dim, n_layers)
    save_fake_checkpoint(m0, str(tmp_path))
    model_dir = str(tmp_path)

    def builder(d):
        torch.manual_seed(1234)  # different weights: the stream must load the checkpoint's
        m = NoNormForLM(dim, n_layers)
        return m

    model, streamer = ys.build_stream_model(model_dir, "cpu", 10 * 1024**3, builder = builder)
    ids = torch.randint(0, 16, (1, 12))
    with torch.no_grad():
        streamed = model(input_ids = ids, use_cache = False).logits
        direct = m0(input_ids = ids, use_cache = False).logits
    assert torch.allclose(streamed, direct, atol = 1e-5)


def test_stream_tied_lm_head_absent_from_checkpoint(tmp_path):
    # A tied-weight model (tie_word_embeddings): the checkpoint omits lm_head.weight; the stream must skip it
    # (the embed's tensor stands in) instead of KeyError'ing on the missing checkpoint entry
    dim, n_layers, seed = 8, 2, 5
    m0 = make_fake_model(dim, n_layers, seed)
    m0.lm_head.weight = m0.model.embed_tokens.weight  # tie
    os.makedirs(tmp_path, exist_ok = True)
    # named_parameters() dedupes tied weights, so the checkpoint omits lm_head.weight, as HF does for
    # tie_word_embeddings models
    tensors = {n: p.detach() for n, p in m0.named_parameters()}
    save_file(tensors, f"{tmp_path}/model.safetensors")
    with open(f"{tmp_path}/model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {}, "weight_map": {k: "model.safetensors" for k in tensors}}, f)
    model_dir = str(tmp_path)

    def builder(d):
        m = make_fake_model(dim, n_layers, seed = 1)  # different weights: the stream must load the checkpoint's
        m.lm_head.weight = m.model.embed_tokens.weight
        return m

    model, streamer = ys.build_stream_model(model_dir, "cpu", 10 * 1024**3, builder = builder)
    ids = torch.randint(0, 16, (1, 12))
    with torch.no_grad():
        streamed = model(input_ids = ids, use_cache = False).logits
        direct = m0(input_ids = ids, use_cache = False).logits
    assert torch.allclose(streamed, direct, atol = 1e-5)


def test_fisher_multimodal_matches_reference(tmp_path):
    # Full Fisher diag for the multimodal (prefix-mapped) stream path vs a direct reference: the key mapping
    # and the attach must produce the same Hout diagonal as the plain case (this is the actual deliverable)
    dim, n_layers, seed = 8, 3, 17
    m0 = make_fake_model(dim, n_layers, seed)
    save_fake_checkpoint_mm(m0, str(tmp_path))
    model_dir = str(tmp_path)
    model, streamer = ys.build_stream_model(
        model_dir, "cpu", 10 * 1024**3, builder = lambda d: make_fake_model(dim, n_layers, seed = 1))
    rows = make_rows([[i % 16 for i in range(10)], [(i * 3) % 16 for i in range(7)]])
    args = make_args(model_dir, "/cal", "/out")

    ref_coll, ref_head = run_reference(m0, rows, args)
    stream_coll, stream_head, stream_tokens = stream_pass(model, streamer, rows, args)
    stream_head = stream_head / stream_tokens

    assert len(ref_coll) == len(stream_coll)
    for (rn, rc), (sn, sc) in zip(ref_coll.items(), stream_coll.items()):
        assert torch.allclose(rc.hout, sc.hout, atol = 1e-4), f"{rn} vs {sn}"
    assert torch.allclose(ref_head, stream_head, atol = 1e-4)


def test_find_targets_stream_keys_match_checkpoint(tmp_path):
    # The stream wraps layers as layers.N.core.<sub>; find_targets must map those back to the checkpoint
    # key (no ".core"), or the hess files are saved under the model name and convert.py (which looks up
    # <checkpoint_key>.safetensors) misses them and quantizes the tensors uncalibrated
    m0 = make_fake_model(8, 2, seed = 0)
    save_fake_checkpoint_mm(m0, str(tmp_path))
    model_dir = str(tmp_path)
    model, _ = ys.build_stream_model(model_dir, "cpu", 10 * 1024**3, builder = lambda d: make_fake_model(8, 2, seed = 1))
    args = make_args(model_dir, "/cal", "/out")
    targets, first, last, head = yh.find_targets(args, model)
    with open(f"{model_dir}/model.safetensors.index.json") as f:
        ckpt_keys = set(json.load(f)["weight_map"])
    layer_targets = [(name, key) for name, (key, mod) in targets.items() if key != "lm_head"]
    assert layer_targets, "no layer targets found"
    for name, key in layer_targets:
        assert ".core." not in key, key
        assert f"{key}.weight" in ckpt_keys, key


# ---- full Fisher diag: streamed run vs direct reference ----------------------------------------------------

def run_reference(model, rows, args):
    # A direct (non-streamed) out pass: forward + Fisher backward, accumulating Hout diag = sum d^2 per output
    # channel, the same way main() does. The reference leaves the weights differentiable (no start_graph needed:
    # d w.r.t. a layer output is independent of whether the weights require a gradient)
    targets = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ".layers." in name:
            targets[name] = (name, mod)
    collectors = {name: yh.Collector(name, name, mod, "cpu", False, True, True)
                  for name, (key, mod) in targets.items()}

    def ref_hook(m, inp, out, c):
        out.register_hook(lambda d, c = c: c.backward("out", d))
        return None  # a non-None return would substitute the handle for the layer output

    for name, (key, mod) in targets.items():
        mod.register_forward_hook(lambda m, inp, out, c = collectors[name]: ref_hook(m, inp, out, c))
    for c in collectors.values():
        c.begin_pass("out")
    head_diag = None
    head_tokens = 0
    for r, ids in enumerate(rows):
        logits = model(input_ids = ids, use_cache = False).logits[0]
        if head_diag is None:
            head_diag = torch.zeros(logits.shape[-1])
        probs = torch.softmax(logits.detach().float() / args.temperature, dim = -1)
        g = torch.Generator().manual_seed(args.seed + r)
        samples = torch.multinomial(probs, args.samples, replacement = True, generator = g)
        pos = torch.arange(probs.shape[0])
        for k in range(args.samples):
            grad = probs.to(logits.dtype, copy = True)
            grad[pos, samples[:, k]] -= 1.0
            logits.backward(grad, retain_graph = k < args.samples - 1)
            yh.accumulate_head_diag(head_diag, grad)
            head_tokens += ids.numel()
        for c in collectors.values():
            c.end_row()
    for c in collectors.values():
        c.end_pass("out")
    return collectors, head_diag / head_tokens


def test_fisher_diag_matches_reference(tmp_path):
    dim, n_layers, seed = 8, 3, 11
    model, streamer, model_dir = build_streamed(tmp_path, dim, n_layers, seed)
    ref = load_fake_model(model_dir, dim, n_layers)
    rows = make_rows([[i % 16 for i in range(10)], [(i * 3) % 16 for i in range(7)]])
    args = make_args(model_dir, "/cal", "/out")

    ref_coll, ref_head = run_reference(ref, rows, args)
    stream_coll, stream_head, stream_tokens = stream_pass(model, streamer, rows, args)
    stream_head = stream_head / stream_tokens

    # The streamed model's linears carry a ".core." (StreamCheckpointLayer wraps the layer as self.core); the
    # reference's do not. They correspond one-to-one in module order, so compare positionally
    assert len(ref_coll) == len(stream_coll)
    for (rn, rc), (sn, sc) in zip(ref_coll.items(), stream_coll.items()):
        assert torch.allclose(rc.hout, sc.hout, atol = 1e-4), f"{rn} vs {sn}"
    assert torch.allclose(ref_head, stream_head, atol = 1e-4)


# ---- regression: the deferred detach (a saved multiply-by-Parameter must stay real through the backward) ----

class FakeMulLayer(nn.Module):
    # A layer with an elementwise multiply by a frozen Parameter (the GDN norm's x * weight). The multiply
    # saves the Parameter itself (a live reference that resolves .data at backward time), unlike a matmul
    # (which saves a surviving view) -- this is what the old detach-in-fn got wrong
    def __init__(self, dim):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim, bias = False)
        self.linear2 = nn.Linear(dim, dim, bias = False)
        self.gate = nn.Parameter(torch.ones(dim), requires_grad = False)

    def forward(self, x, **kw):
        x = torch.relu(self.linear1(x))
        x = self.linear2(x)
        return x * self.gate


class FakeMulBackbone(nn.Module):
    def __init__(self, dim, n_layers):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, dim)
        self.layers = nn.ModuleList([FakeMulLayer(dim) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, input_ids, **kw):
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class FakeMulForLM(nn.Module):
    def __init__(self, dim, n_layers, vocab = 16):
        super().__init__()
        self.model = FakeMulBackbone(dim, n_layers)
        self.lm_head = nn.Linear(dim, vocab, bias = False)

    def forward(self, input_ids, **kw):
        h = self.model(input_ids, **kw)
        out = types.SimpleNamespace()
        out.logits = self.lm_head(h)
        return out


def make_fake_mul_model(dim, n_layers, seed):
    torch.manual_seed(seed)
    return FakeMulForLM(dim, n_layers)


def test_stream_backward_deferred_detach_mul(tmp_path):
    # The backward starts with every shell empty (no manual re-attach). A saved tensor that IS a layer
    # Parameter (the multiply gate) resolves its .data at backward time, so the detach must happen AFTER the
    # layer-local backward, not inside the checkpointed fn. The old detach-in-fn raised CheckpointError
    # (recomputed [0] vs [dim]) on the multiply; a matmul-only layer would not have caught it
    dim, n_layers, seed = 8, 3, 7
    m0 = make_fake_mul_model(dim, n_layers, seed)
    save_fake_checkpoint(m0, str(tmp_path))
    model_dir = str(tmp_path)
    model, streamer = ys.build_stream_model(
        model_dir, "cpu", 10 * 1024**3, builder = lambda d: make_fake_mul_model(dim, n_layers, seed = 1))
    rows = make_rows([[i % 16 for i in range(10)], [(i * 3) % 16 for i in range(7)]])
    args = make_args(model_dir, "/cal", "/out")

    ref_coll, ref_head = run_reference(m0, rows, args)
    stream_coll, stream_head, stream_tokens = stream_pass(model, streamer, rows, args)
    stream_head = stream_head / stream_tokens

    assert len(ref_coll) == len(stream_coll)
    for (rn, rc), (sn, sc) in zip(ref_coll.items(), stream_coll.items()):
        assert torch.allclose(rc.hout, sc.hout, atol = 1e-4), f"{rn} vs {sn}"
    assert torch.allclose(ref_head, stream_head, atol = 1e-4)
    # every shell is empty once the pass is done (detach_all freed the last layer)
    for i in range(n_layers):
        assert all(p.data.numel() == 0 for p in streamer.layers[i].parameters())


def test_stream_backward_deferred_detach_mul_pinned(tmp_path):
    # The deferred-detach regression with a pinned layer present: the pinned layer's weights are never
    # detached, and the streamed layers' detach timing must be unchanged
    dim, n_layers, seed = 8, 3, 11
    m0 = make_fake_mul_model(dim, n_layers, seed)
    save_fake_checkpoint(m0, str(tmp_path))
    model_dir = str(tmp_path)
    model, streamer = ys.build_stream_model(
        model_dir, "cpu", 10 * 1024**3, builder = lambda d: make_fake_mul_model(dim, n_layers, seed = 1),
        pinned_layers = 1)
    rows = make_rows([[i % 16 for i in range(10)], [(i * 3) % 16 for i in range(7)]])
    args = make_args(model_dir, "/cal", "/out")

    ref_coll, ref_head = run_reference(m0, rows, args)
    stream_coll, stream_head, stream_tokens = stream_pass(model, streamer, rows, args)
    stream_head = stream_head / stream_tokens

    assert len(ref_coll) == len(stream_coll)
    for (rn, rc), (sn, sc) in zip(ref_coll.items(), stream_coll.items()):
        assert torch.allclose(rc.hout, sc.hout, atol = 1e-4), f"{rn} vs {sn}"
    assert torch.allclose(ref_head, stream_head, atol = 1e-4)
    # the pinned layer keeps its weights resident; the streamed layers' shells are empty after the pass
    assert any(p.data.numel() > 0 for p in streamer.layers[0].parameters())
    for i in (1, 2):
        assert all(p.data.numel() == 0 for p in streamer.layers[i].parameters())


# ---- pinned layers (VRAM-resident) -------------------------------------------------------------------------

def test_pin_first_loads_weights(tmp_path):
    # pin_first loads the first n layers' weights into the compute device and marks them pinned; the rest
    # stay empty shells (a meta-init'd model, as the real build is)
    dim, n_layers, seed = 8, 4, 5
    m0 = make_fake_model(dim, n_layers, seed)
    save_fake_checkpoint(m0, str(tmp_path))
    model_dir = str(tmp_path)

    def meta_builder(d):
        from accelerate import init_empty_weights
        with init_empty_weights():
            return FakeForLM(dim, n_layers)

    model, streamer = ys.build_stream_model(model_dir, "cpu", 10 * 1024**3, builder = meta_builder,
                                            pinned_layers = 2)
    assert streamer.pinned == {0, 1}
    expected = dict(m0.named_parameters())
    for i in (0, 1):
        for name, param in streamer.layers[i].named_parameters():
            assert torch.equal(param.data, expected[f"model.layers.{i}.{name}"]), name
    for i in (2, 3):
        for param in streamer.layers[i].parameters():
            assert param.data.numel() == 0


def test_pinned_stream_matches_direct(tmp_path):
    # A streamed pass with pinned layers must produce the same logits and the same Fisher factors as a direct
    # (non-streamed) run: pinning only changes where the weights live, not what is computed
    dim, n_layers, seed = 8, 3, 9
    m0 = make_fake_model(dim, n_layers, seed)
    save_fake_checkpoint(m0, str(tmp_path))
    model_dir = str(tmp_path)
    model, streamer = ys.build_stream_model(
        model_dir, "cpu", 10 * 1024**3, builder = lambda d: make_fake_model(dim, n_layers, seed = 1),
        pinned_layers = 2)

    ids = torch.randint(0, 16, (1, 12))
    with torch.no_grad():
        streamed = model(input_ids = ids, use_cache = False).logits
        direct = m0(input_ids = ids, use_cache = False).logits
    assert torch.allclose(streamed, direct, atol = 1e-5)

    rows = make_rows([[i % 16 for i in range(10)], [(i * 3) % 16 for i in range(7)]])
    args = make_args(model_dir, "/cal", "/out")
    ref_coll, ref_head = run_reference(m0, rows, args)
    stream_coll, stream_head, stream_tokens = stream_pass(model, streamer, rows, args)
    stream_head = stream_head / stream_tokens

    assert len(ref_coll) == len(stream_coll)
    for (rn, rc), (sn, sc) in zip(ref_coll.items(), stream_coll.items()):
        assert torch.allclose(rc.hout, sc.hout, atol = 1e-4), f"{rn} vs {sn}"
    assert torch.allclose(ref_head, stream_head, atol = 1e-4)
    # the pinned layers stay resident (never attached, never detached); the streamed ones are empty after
    # the pass
    for i in streamer.pinned:
        assert any(p.data.numel() > 0 for p in streamer.layers[i].parameters())
    for i in range(n_layers):
        if i not in streamer.pinned:
            assert all(p.data.numel() == 0 for p in streamer.layers[i].parameters())


def test_stream_eta_uses_processed_rows_after_resume(tmp_path, capsys):
    # After a resume, the elapsed time only covers the rows this process actually ran, so the ETA must
    # divide by those, not by the row index (the old formula under-estimated: 8074 s over 65 processed
    # rows reported an ETA of 3606 s for 67 remaining rows instead of ~8300 s)
    dim, n_layers, seed = 8, 2, 19
    rows = make_rows([[i % 16 for i in range(6)], [i % 16 for i in range(8)], [(i + 1) % 16 for i in range(5)]])
    model, streamer, model_dir = build_streamed(tmp_path, dim, n_layers, seed)
    args = make_args(model_dir, "/cal", "/out", log_interval = 1)
    stream_pass(model, streamer, rows, args, resume_row = 1)
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith(" -- Stream pass:")]
    assert len(lines) == 2  # rows 2 and 3 (row 1 was skipped on resume)
    parts = lines[0].split(", ")
    el = float(parts[1].split()[0])  # elapsed over exactly one processed row
    eta = float(parts[2].split()[1])  # one row left -> ETA must be ~ the elapsed, not elapsed / 2
    assert eta >= 0.9 * el


# ---- checkpoint / resume (streamed) ------------------------------------------------------------------------

def stream_pass(model, streamer, rows, args, resume_row = 0, head_diag = None, head_tokens = 0, checkpointable = False,
                signature = None, collectors = None):
    # The streamed out pass with hooks + start_graph attached (a thin wrapper over stream_out_pass for tests).
    # Pass collectors (e.g. state restored from a checkpoint) to reuse them instead of building fresh ones
    targets, first, last, head = yh.find_targets(args, model)
    targets = {k: v for k, v in targets.items() if v[0] != "lm_head"}
    if collectors is None:
        collectors = {name: yh.Collector(name, key, mod, "cpu", False, True, True)
                      for name, (key, mod) in targets.items()}
    kind = ["out"]
    last_input = [None, None]

    def forward_hook(c, inp, out):
        x = inp[0]
        lx, leader = last_input
        same = lx is not None and (x is lx or (
            x.data_ptr() == lx.data_ptr() and x.shape == lx.shape and x.stride() == lx.stride() and
            x.dtype == lx.dtype and x.device == lx.device))
        if not same:
            last_input[:] = x, c
            leader = None
        c.forward(kind[0], x, leader)
        if out.requires_grad:
            out.register_hook(lambda d, c = c: c.backward(kind[0], d))
        return None  # a non-None return would substitute the handle for the layer output

    for name, (key, mod) in targets.items():
        mod.register_forward_hook(lambda m, inp, out, c = collectors[name]: forward_hook(c, inp, out))

    def start_graph(mod, a, kw):
        if len(a):
            return (a[0].detach().requires_grad_(True),) + tuple(a[1:]), kw
        kw = dict(kw)
        kw["hidden_states"] = kw["hidden_states"].detach().requires_grad_(True)
        return a, kw

    if first is not None:
        first.register_forward_pre_hook(start_graph, with_kwargs = True)

    head_diag, head_tokens, _ = ys.stream_out_pass(
        model, streamer, rows, collectors, args, "cpu", head_diag, head_tokens, resume_row,
        checkpointable, signature)
    return collectors, head_diag, head_tokens


def test_stream_resume_is_additive(tmp_path):
    # Run the streamed pass over the first two rows (writing a checkpoint), restore that state into fresh
    # collectors, then resume from row 2. The skipped rows are not re-accumulated, so the result must equal a
    # single uninterrupted run over all three rows
    dim, n_layers, seed = 8, 2, 13
    rows = make_rows([[i % 16 for i in range(6)], [i % 16 for i in range(8)], [(i + 1) % 16 for i in range(5)]])

    # Phase 1: a fresh model processes rows 0..1 and writes a checkpoint
    model1, streamer1, model_dir = build_streamed(tmp_path / "p1", dim, n_layers, seed)
    args = make_args(model_dir, "/cal", str(tmp_path), dry_run = False)
    signature = yh.checkpoint_signature(args)
    stream_pass(model1, streamer1, rows[:2], args, resume_row = 0, checkpointable = True, signature = signature)
    assert (tmp_path / ".yaqa_checkpoint.safetensors").exists()
    ck = yh.load_checkpoint(str(tmp_path), signature)
    assert ck is not None and ck["row"] == 2

    # Phase 2: a fresh model, fresh collectors with the checkpointed state restored (keep_state), resume from row 2
    model2, streamer2, _ = build_streamed(tmp_path / "p2", dim, n_layers, seed)
    targets, first, last, head = yh.find_targets(args, model2)
    targets = {k: v for k, v in targets.items() if v[0] != "lm_head"}
    coll2 = {name: yh.Collector(name, key, mod, "cpu", False, True, True)
             for name, (key, mod) in targets.items()}
    for name, c in coll2.items():
        t = ck["tensors"].get(f"hout:{name}")
        if t is not None:
            c.hout = t.to("cpu")
            c.count = ck["counts"][name]
            c.keep_state = True
    hd2 = ck["tensors"]["hout:lm_head"].clone()
    ht2 = ck["head_tokens"]
    coll2, hd2, ht2 = stream_pass(model2, streamer2, rows, args, resume_row = 2, head_diag = hd2,
                                  head_tokens = ht2, collectors = coll2)

    # Reference: a single uninterrupted run over all three rows
    ref = load_fake_model(str(tmp_path / "p1"), dim, n_layers)
    ref_args = make_args(model_dir, "/cal", "/out")
    ref_coll, ref_head = run_reference(ref, rows, ref_args)

    # coll2's keys carry a ".core." (the streamed layers); ref_coll's do not. They correspond one-to-one in module
    # order, so compare positionally
    assert len(ref_coll) == len(coll2)
    for (rn, rc), (sn, sc) in zip(ref_coll.items(), coll2.items()):
        assert torch.allclose(rc.hout, sc.hout, atol = 1e-4), f"{rn} vs {sn}"
    assert torch.allclose(ref_head, hd2 / ht2, atol = 1e-4)