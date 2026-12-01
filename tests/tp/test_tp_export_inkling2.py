"""
Tensor-parallel support of the Inkling2 family (Inkling2LoopModel), from the pieces a rank is built of:

  - a looped model's ranks walk their modules by the model's layer map, each visit with its layer instance, and
    hold one cache layer and one recurrent state per instance of a module (the passes share weights only)
  - the residual stack and what mixes it are replicated: ExpandBlockStates, AttnResidual, MessageGate, and the
    convolutions on the sublayer outputs
  - the attention's Inkling pieces follow its head split: key / value convolutions (static and dynamic) by K/V
    head, head clips, the relative bias and the projected sinks by query head
  - conv tails live in the attention module's tail bank on every rank, a rank without heads included
  - the block drafter (Inkling2DraftModel) borrows the target's input embedding and output head, which a
    tensor-parallel target keeps in its ranks
  - the graph-captured attention step on a rank's conv tails (the sliding-window layers included), with the
    cause traced when a step leaves it

Bare modules on the CPU with synthetic weights (no config, no workers, loading stubbed; fakes from testlib.tp
for the quantized projections), through the reference forwards where numbers are compared.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from exllamav3.cache.fp16 import CacheLayer_fp16
from exllamav3.cache.recurrent import mp_cache_recurrent_clear, mp_cache_recurrent_stash, mp_cache_recurrent_unstash
from exllamav3.model.model import Model
from exllamav3.model.model_tp_alloc import tp_add_layer, tp_layer_instances, tp_layer_key
from exllamav3.model.model_tp_fn import mp_cache_page_copy, mp_cpu_cache_tensors, mp_model_forward, mp_set_fwd_modules
from exllamav3.modules import RMSNorm
from exllamav3.modules import attn_residual
from exllamav3.modules.arch_specific.inkling2_mtp import Inkling2DraftInput
from exllamav3.modules.attention_fn import bc_attn
from exllamav3.modules.attn import Attention
from exllamav3.modules.attn_residual import AttnResidual, ExpandBlockStates, MessageGate, stack_slots
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.rel_bias import HeadClip, RelativeBias
from exllamav3.modules.short_conv import CausalConv, mp_cache_short_conv_recurrent_rewind
from exllamav3.modules.sliding_attn import SlidingAttention, SWATailState
from exllamav3.modules.transformer import TransformerBlock
from testlib.tp import FakeChild, FakeProducer, RecordingBackend, stub_loading

pytestmark = pytest.mark.nogpu

CPU = torch.device("cpu")
HIDDEN, HEAD_DIM, KV_HEADS, GQA = 64, 32, 4, 2
Q_HEADS = KV_HEADS * GQA
KERNEL = 4
D_REL, EXTENT = 48, 8       # head boundaries of the bias projection fall inside its 128-channel blocks
MAX_BLOCKS, RANK = 3, 4
PASSES = 3
CACHE_ID = 1234
KEY = "model.llm.layers.6"


class Consumer:
    """A rank's end of the tensor channel, on the CPU: the slice a rank asks for is applied as SMConsumer.recv
    applies it"""

    def recv(self, e, cuda = False, slice_dim = None, first = None, last = None):
        if e is None:
            return None
        t = e["t"]
        return t.clone() if slice_dim is None else t.narrow(slice_dim, first, last - first).clone()


def rank(**fields) -> dict:
    return {"device": CPU, "consumer": Consumer()} | fields


class FakeLinear:
    """A projection with a real (in, out) weight: exports it, and imports the column range of an output split"""

    caps = {}
    quant_type = "fp16"

    def __init__(self, key, weight):
        self.key, self.weight, self.device = key, weight, CPU
        self.in_features, self.out_features = weight.shape
        self.split = None

    def __iter__(self):
        yield self

    def storage_size(self):
        return self.weight.numel() * 2

    def recons_size(self):
        return 0

    def forward(self, x, params, out_dtype = None):
        return (x.double() @ self.weight.double()).float()

    def tp_export(self, plan, producer):
        return {"cls": FakeLinear, "kwargs": {"key": self.key, "out_features": self.out_features},
                "weight": producer.send(self.weight)}

    @staticmethod
    def tp_import_split(local_context, exported, plan, split):
        split_out, first, last = split
        assert split_out
        w = local_context["consumer"].recv(exported["weight"], slice_dim = 1, first = first, last = last)
        m = FakeLinear(exported["kwargs"]["key"], w)
        m.split = split
        return m


def conv(key, channels, heads = KV_HEADS, dynamic = False):
    c = CausalConv(config = None, key = key, layer_idx = 0, channels = channels, kernel_size = KERNEL,
                   dynamic = dynamic, dyn_features = HIDDEN, num_heads = heads)
    c.device = CPU
    c.weight = torch.randn(channels, KERNEL)
    c.dyn_proj = torch.randn(heads * KERNEL, HIDDEN) * 0.1 if dynamic else None
    return c


def clip(key, heads, dim, scaled = True, **kw):
    c = HeadClip(config = None, key = key, threshold = 4.0, scaled = scaled, **kw)
    c.device = CPU
    c.scale = torch.rand(heads, dim) + 0.5 if scaled else None
    return c


def rel_bias():
    rb = RelativeBias(
        config = None, key = f"{KEY}.attn", hidden_size = HIDDEN, num_heads = Q_HEADS, d_rel = D_REL, extent = EXTENT,
        clip = clip(f"{KEY}.attn.rel_l2_clip", Q_HEADS, D_REL),
        proj = FakeLinear(f"{KEY}.attn.wr_du", torch.randn(HIDDEN, Q_HEADS * D_REL)),
    )
    rb.device = CPU
    rb.bank = torch.randn(D_REL, EXTENT)
    rb.bank_half = rb.bank.half()
    return rb


def gate(name):
    g = MessageGate(config = None, key = f"{KEY}.controllers.{name}", hidden_size = HIDDEN, rank = RANK, rms_norm_eps = 1e-6)
    g.device = CPU
    g.down = torch.randn(RANK, 2 * HIDDEN) * 0.1
    g.forget_t, g.gain_t = torch.randn(RANK, HIDDEN) * 0.1, torch.randn(RANK, HIDDEN) * 0.1
    return g


def rms(name):
    n = RMSNorm(config = None, key = f"{KEY}.{name}", rms_norm_eps = 1e-6)
    n.device = CPU
    n.weight = torch.nn.Parameter(torch.rand(HIDDEN).half() + 0.5, requires_grad = False)
    return n


def site(gated = True, norms = None, push_block = False):
    """Attention site of a looped layer: three roles, their message gates, the output convolution"""
    s = AttnResidual(
        config = None, key = f"{KEY}.attn_res.attn", hidden_size = HIDDEN, max_blocks = MAX_BLOCKS, num_blocks = 2,
        queries = "model.llm.attn_res.attn_queries.5",
        norms = norms,
        gates = [gate(n) for n in ("attn", "k", "v")] if gated else None,
        message_queries = [("mq", 0), ("mq_kv", 0), ("mq_kv", 1)] if gated else None,
        conv = conv(f"{KEY}.attn_sconv", HIDDEN),
        push_block = push_block, loop_entry = gated, loop_entry_block = 1, loop_num_blocks = 2,
    )
    s.device = CPU
    s.queries = torch.randn(3, HIDDEN)
    s.msg_queries = torch.randn(3, HIDDEN) if gated else None
    return s


def attention(cls = Attention, projections = FakeChild):
    """An Inkling attention layer of the looped range with one cache attached: K/V pages (the paged layer) and
    recurrent state per pass. Returns it with the convolutions of the block's two sites, whose tails it carries"""
    swa = cls is SlidingAttention
    kv = KV_HEADS * HEAD_DIM
    k_conv, v_conv = (conv(f"{KEY}.attn.{n}_sconv", kv, dynamic = not swa) for n in "kv")
    site_convs = [conv(f"{KEY}.attn_sconv", HIDDEN), conv(f"{KEY}.mlp_sconv", HIDDEN)]
    m = cls(
        config = None, key = f"{KEY}.attn", layer_idx = 6, hidden_size = HIDDEN, head_dim = HEAD_DIM,
        num_q_heads = Q_HEADS, num_kv_heads = KV_HEADS, rope_settings = None,
        q_proj = projections("q"), k_proj = projections("k"), v_proj = projections("v"), o_proj = projections("o"),
        g_proj = projections("g"), full_gate = True,
        q_norm = clip(f"{KEY}.attn.q_l2_clip", Q_HEADS, HEAD_DIM),
        k_norm = clip(f"{KEY}.attn.k_l2_clip", KV_HEADS, HEAD_DIM, scaled = False),
        k_conv = k_conv, v_conv = v_conv,
        rel_bias = rel_bias(),
        sink_proj = FakeLinear(f"{KEY}.attn.attn_sink_proj", torch.randn(HIDDEN, Q_HEADS)),
        conv_tails = [k_conv, v_conv] + site_convs,
        out_dtype = torch.float,
        **({"sliding_window": 8} if swa else {}),
    )
    m.device = CPU
    for _ in range(PASSES):
        if not swa:
            m.cache_layers.append(CacheLayer_fp16(None, m, CACHE_ID, 256))
        m.recurrent_layers.append(m.layer_state_cls(m, 2, 0, CACHE_ID))
    return m, site_convs


def import_shard(cls, first, last):
    """(module, its rank's shard for K/V heads [first, last), the rank's copies of the site convolutions)"""
    m, site_convs = attention(cls)
    exported = m.tp_export({}, FakeProducer())
    with stub_loading(cls):
        convs = [CausalConv.tp_import(rank(), c.tp_export({}, FakeProducer()), {}) for c in site_convs]
        shard = cls.tp_import(rank(), exported, {m.key: (first, last, "heads")}, conv_tails = convs)
    return m, shard, convs


# Layer instances on a rank

def test_layer_instances_are_filed_in_order_with_the_first_under_the_cache_id():
    lookup = {}
    for layer in "abc":
        tp_add_layer(lookup, CACHE_ID, layer)
    tp_add_layer(lookup, CACHE_ID + 1, "other")
    # A module that runs once keeps the key every other module uses
    assert lookup[CACHE_ID] == "a" and lookup[CACHE_ID + 1] == "other"
    assert tp_layer_instances(lookup, CACHE_ID) == ["a", "b", "c"]
    assert tp_layer_instances(lookup, CACHE_ID + 1) == ["other"]
    assert [lookup[tp_layer_key(CACHE_ID, i)] for i in (None, 0, 1, 2)] == ["a", "a", "b", "c"]
    with pytest.raises(KeyError):
        tp_layer_instances(lookup, CACHE_ID + 2)


def test_fwd_table_repeats_looped_modules_by_instance():
    model = Model(SimpleNamespace(layer_map = [0, 1, 2, 1, 2, 1, 2, 3], layer_map_str = None))
    model.modules = [SimpleNamespace(layer_idx = i) for i in (None, 0, 1, 2, 3, None)]
    model.last_kv_module_idx = 5
    model.prepare_layer_map()
    assert model.tp_fwd_modules() == [(0, 0), (1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (2, 2), (3, 2), (4, 0), (5, 0)]
    assert model.last_kv_module_idx_instance == (5, 0)


def test_rank_walks_its_modules_by_layer_instance():
    visits = []

    class Module:
        caps = {}

        def __init__(self, key):
            self.key = key

        def prepare_for_device(self, x, params):
            return x

        def forward(self, x, params):
            visits.append((self.key, params["layer_instance"], params.get("prefill")))
            return x + 1

    def context():
        return {"modules": [Module(k) for k in "abc"], "inf_consumer": SimpleNamespace(recv = lambda e, **kw: e)}

    # Without a map: the modules in load order, each once
    x = torch.zeros(1, 2, 4)
    out = mp_model_forward(context(), x, {"tp_warmup": True}, (2, 0), False, None)
    assert [v[:2] for v in visits] == [("a", 0), ("b", 0), ("c", 0)] and torch.equal(out, x + 3)

    ctx = context()
    mp_set_fwd_modules(ctx, [(0, 0), (1, 0), (1, 1), (1, 2), (2, 0)])
    visits.clear()
    out = mp_model_forward(ctx, x, {"tp_warmup": True}, (2, 0), False, None)
    assert [v[:2] for v in visits] == [("a", 0), ("b", 0), ("b", 1), ("b", 2), ("c", 0)] and torch.equal(out, x + 5)

    # A prefill ends on the instance it is told to, not on the module's first visit
    visits.clear()
    params = {"tp_warmup": True}
    assert mp_model_forward(ctx, x, params, (1, 1), True, None) is None
    assert visits == [("a", 0, False), ("b", 0, False), ("b", 1, True)]
    assert "prefill" not in params


def test_rank_state_calls_reach_every_layer_instance():
    log = []

    class Layer:
        def __init__(self, tag):
            self.tag = tag

        def clear(self, slot):
            log.append(("clear", self.tag, slot))

        def stash(self, slot, position):
            return self.tag, slot, position

        def unstash(self, slot, stashed, position):
            log.append(("unstash", self.tag, stashed))

        def rewind(self, slot, last_history, num_tokens):
            log.append(("rewind", self.tag, slot, last_history, num_tokens))

    modules = []
    for name, instances in (("a", 1), ("b", PASSES)):
        lookup = {}
        for i in range(instances):
            tp_add_layer(lookup, CACHE_ID, Layer(f"{name}{i}"))
        modules.append(SimpleNamespace(key = name, tp_recurrent_lookup = lookup))
    ctx = {"recurrent_modules": modules, "recurrent_cache": {}}
    tags = ["a0", "b0", "b1", "b2"]

    mp_cache_recurrent_clear(ctx, CACHE_ID, 1)
    assert log == [("clear", t, 1) for t in tags]
    mp_cache_recurrent_stash(ctx, CACHE_ID, 7, 1, 5)
    assert ctx["recurrent_cache"][7] == [(t, 1, 5) for t in tags]
    log.clear()
    mp_cache_recurrent_unstash(ctx, CACHE_ID, 7, 1, 5)
    assert log == [("unstash", t, (t, 1, 5)) for t in tags], "every instance takes back its own stash"
    log.clear()
    mp_cache_short_conv_recurrent_rewind(ctx, CACHE_ID, 1, 3, 2)
    assert log == [("rewind", t, 1, 3, 2) for t in tags]


def test_rank_page_calls_reach_every_layer_instance():
    copies = []

    class Layer:
        def __init__(self, tag):
            self.tag = tag

        def copy_page(self, source, from_page, to_page, num_tokens):
            copies.append((self.tag, source.tag, from_page, to_page, num_tokens))

        def get_tensors(self):
            return [self.tag, None]

    lookup = {}
    for i in range(PASSES):
        tp_add_layer(lookup, CACHE_ID, Layer(i))
    ctx = {"kv_modules": [SimpleNamespace(tp_cache_lookup = lookup)]}
    mp_cache_page_copy(ctx, CACHE_ID, 2, 3, 100)
    assert copies == [(i, i, 2, 3, 100) for i in range(PASSES)]
    assert mp_cpu_cache_tensors(ctx, [CACHE_ID]) == list(range(PASSES))


def test_tail_state_clears_and_rewinds_on_the_ranks():
    # Under TP the main process's layer states hold no tensors: the ranks clear and rewind their own
    class ParentLayer:
        def get_checkpoint_size(self):
            return 0

        def clear(self, slot):
            raise AssertionError("cleared a layer state of the main process")

        @property
        def tails(self):
            raise AssertionError("read the tails of a layer state of the main process")

    calls = []
    model = SimpleNamespace(loaded_tp = True, tp_dispatch_all = lambda fn, args: calls.append((fn, args)))
    cache = SimpleNamespace(model = model, get_all_recurrent_layers = lambda: {(6, 0): ParentLayer()})
    state = SWATailState(cache, 1, 0)
    assert calls == [(mp_cache_recurrent_clear, (id(cache), 1))]
    state.position, state.last_history = 5, 3
    state.rewind(2)
    assert calls[1:] == [(mp_cache_short_conv_recurrent_rewind, (id(cache), 1, 3, 2))]
    assert (state.position, state.last_history) == (3, 0)


# Replicated: the residual stack and what mixes it

def test_expand_block_states_round_trip():
    m = ExpandBlockStates(config = None, key = "model.llm.attn_res.expand", max_blocks = MAX_BLOCKS)
    m.device = CPU
    r = ExpandBlockStates.tp_import(rank(), m.tp_export({}, FakeProducer()), {})
    x = torch.randn(2, 3, HIDDEN)
    assert r.device == CPU and torch.equal(r.forward(x, {}), m.forward(x, {}))


def test_message_gate_round_trip_and_allocation():
    g = gate("mlp")
    r = MessageGate.tp_import(rank(), g.tp_export({}, FakeProducer()), {})
    x, message = torch.randn(2, 3, HIDDEN), torch.randn(2, 3, HIDDEN)
    assert torch.equal(r.forward(x, {}, message = message), g.forward(x, {}, message = message))
    # Replicated on every rank, fp32
    tpa, = g.make_tp_allocation({})
    assert (tpa.key, tpa.storage_per_device, tpa.storage_to_split) == (g.key, 4 * RANK * HIDDEN * 4, 0)


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("push_block", [False, True])
def test_site_round_trip_mixes_and_applies_alike(gated, push_block):
    s = site(gated, push_block = push_block)
    r = AttnResidual.tp_import(rank(), s.tp_export({}, FakeProducer()), {})
    assert (r.push_block, r.loop_entry, r.loop_entry_block, r.loop_num_blocks) == (push_block, gated, 1, 2)
    assert r.conv is not None and r.conv is not s.conv and torch.equal(r.conv.weight, s.conv.weight)
    # Every pass of the loop: the first mixes, the later ones restart from the loop entry and gate in messages
    for instance in range(PASSES if gated else 1):
        stack = torch.randn(2, 5, stack_slots(MAX_BLOCKS), HIDDEN)
        out = torch.randn(2, 5, HIDDEN)
        results = []
        for m in (s, r):
            params = {"layer_instance": instance}
            post, _, y, normed = m.mix_norm(stack.clone(), params, None)
            results.append((y, m.apply_(None, out, post, None, params).clone()))
        assert torch.equal(results[0][0], results[1][0]), f"pass {instance}: sublayer inputs differ"
        assert torch.equal(results[0][1], results[1][1]), f"pass {instance}: stacks differ"
        assert results[0][0].shape == (2, 5, 3, HIDDEN)


def test_site_norms_travel_with_it():
    s = site(norms = [rms(f"{r}_input_norm") for r in "qkv"])
    with stub_loading():
        r = AttnResidual.tp_import(rank(), s.tp_export({}, FakeProducer()), {})
    assert [n.key for n in r.norms] == [n.key for n in s.norms]
    assert all(torch.equal(a.weight, b.weight) for a, b in zip(r.norms, s.norms))
    assert r.fuse_norms and torch.equal(r._norm_weights(), s._norm_weights())


def test_site_allocation_counts_the_replicated_stack():
    s = site()
    by_key = {t.key: t for t in s.make_tp_allocation({})}
    assert by_key[s.key].overhead_per_device == stack_slots(MAX_BLOCKS) * HIDDEN * 4
    assert all(g.key in by_key for g in s.gates)


def test_gates_take_the_row_kernels_on_a_rank():
    # ext.attn_res_gate runs more than 256 rows as matrix products, which round by device. Ranks each gate
    # their own copy of the stack and replicated decisions read the result, so they stay on the row kernels
    s = site(norms = [rms(f"{r}_input_norm") for r in "qkv"])
    s.gate_w = tuple(torch.stack([getattr(g, n) for g in s.gates]) for n in ("down", "forget_t", "gain_t"))
    x = torch.randn(2, 300, stack_slots(MAX_BLOCKS), HIDDEN)
    for params, expect in (({}, [600]), ({"backend": RecordingBackend()}, [256, 256, 88])):
        with patch.object(attn_residual, "ext") as ext:
            y = s._mix_norm_kernel(x, params, True)
        rows = [call.args[1].shape[1] for call in ext.attn_res_gate.call_args_list]
        assert rows == expect
        assert all(call.args[0].is_contiguous() and call.args[1].is_contiguous() for call in ext.attn_res_gate.call_args_list)
        assert len(y) == 3 and y[0].shape == (2, 300, HIDDEN) and y[0].dtype == torch.half


def test_block_hands_site_convs_to_the_attention():
    seen = []

    class Site(FakeChild):
        def __init__(self, key, conv):
            super().__init__(key)
            self.conv = conv

        def tp_export(self, plan, producer):
            return {"cls": Site, "key": self.key, "conv": self.conv}

        @staticmethod
        def tp_import(local_context, exported, plan):
            return Site(exported["key"], exported["conv"])

    class Attn(FakeChild):
        def tp_export(self, plan, producer):
            return {"cls": Attn, "key": self.key}

        @staticmethod
        def tp_import(local_context, exported, plan, **kwargs):
            seen.append(kwargs)
            return Attn(exported["key"])

    class Mlp(FakeChild):
        num_slices = 1

        def tp_export(self, plan, producer):
            return {"cls": Mlp, "key": self.key}

        @staticmethod
        def tp_import(local_context, exported, plan):
            return Mlp(exported["key"])

    def roundtrip(**sites):
        block = TransformerBlock(config = None, key = KEY, layer_idx = 6, attn = Attn("attn"), mlp = Mlp("mlp"), **sites)
        block.device = CPU
        return TransformerBlock.tp_import(rank(), block.tp_export({}, FakeProducer()), {})

    block = roundtrip(attn_hc = Site("attn_site", "attn_conv"), mlp_hc = Site("mlp_site", "mlp_conv"))
    assert seen == [{"conv_tails": ["attn_conv", "mlp_conv"]}]
    assert (block.attn_hc.key, block.mlp_hc.key, block.attn.key) == ("attn_site", "mlp_site", "attn")
    # Blocks without such sites import their attention as before
    seen.clear()
    roundtrip(attn_norm = FakeChild("attn_norm"), mlp_norm = FakeChild("mlp_norm"))
    assert seen == [{}]


# Split with the attention's heads

@pytest.mark.parametrize("dynamic", [False, True])
def test_conv_shard_is_the_head_range_of_the_whole(dynamic):
    c = conv(f"{KEY}.attn.k_sconv", KV_HEADS * HEAD_DIM, dynamic = dynamic)
    exported = c.tp_export({}, FakeProducer())
    first, last = 1, 3
    shard = CausalConv.tp_import_split(rank(), exported, {}, (first, last))
    lo, hi = first * HEAD_DIM, last * HEAD_DIM
    assert (shard.channels, shard.num_heads, shard.kernel_size, shard.dynamic) == (hi - lo, last - first, KERNEL, dynamic)
    assert torch.equal(shard.weight, c.weight[lo : hi])
    if dynamic:
        assert torch.equal(shard.dyn_proj, c.dyn_proj[first * KERNEL : last * KERNEL])
    x = torch.randn(2, 7, KV_HEADS * HEAD_DIM)
    dyn_input = torch.randn(2, 7, HIDDEN) if dynamic else None
    whole = c.forward_reference(x, dyn_input)[..., lo : hi]
    assert torch.allclose(shard.forward_reference(x[..., lo : hi].contiguous(), dyn_input), whole, rtol = 1e-5, atol = 1e-5)

    # Replicated: the convolutions on the sublayer outputs
    whole = CausalConv.tp_import(rank(), exported, {})
    assert (whole.channels, whole.num_heads) == (c.channels, c.num_heads) and torch.equal(whole.weight, c.weight)


def test_head_clip_shard_keeps_its_heads_scales():
    c = clip(f"{KEY}.attn.q_l2_clip", Q_HEADS, HEAD_DIM, log_alpha = 0.5, log_floor = 2)
    exported = c.tp_export({}, FakeProducer())
    shard = HeadClip.tp_import_split(rank(), exported, {}, (2, 6))
    assert (shard.threshold, shard.log_alpha, shard.log_floor) == (4.0, 0.5, 2)
    assert torch.equal(shard.scale, c.scale[2 : 6])
    x = torch.randn(1, 5, Q_HEADS, HEAD_DIM) * 3
    params = {"position": 3}
    assert torch.equal(shard.forward_reference(x[:, :, 2 : 6], params), c.forward_reference(x, params)[:, :, 2 : 6])
    # Unscaled clips have nothing to split
    plain = clip(f"{KEY}.attn.k_l2_clip", KV_HEADS, HEAD_DIM, scaled = False)
    assert HeadClip.tp_import_split(rank(), plain.tp_export({}, FakeProducer()), {}, (1, 3)).scale is None


@pytest.mark.parametrize("first, last", [(0, 2), (2, 6), (6, 8), (0, 8)])
def test_relative_bias_shard_is_the_head_range_of_the_whole(first, last):
    rb = rel_bias()
    shard = RelativeBias.tp_import_split(rank(), rb.tp_export({}, FakeProducer()), {}, (first, last))
    # The projection is cut on the 128-channel blocks around the heads, which the forward then picks out of it
    split_out, lo, hi = shard.proj.split
    assert split_out and lo % 128 == 0 and (hi % 128 == 0 or hi == Q_HEADS * D_REL)
    assert lo <= first * D_REL and last * D_REL <= hi and lo > first * D_REL - 128 and hi < last * D_REL + 128
    assert shard.proj_first == first * D_REL - lo
    assert (shard.num_heads, shard.d_rel, shard.extent) == (last - first, D_REL, EXTENT)
    assert torch.equal(shard.bank, rb.bank) and torch.equal(shard.clip.scale, rb.clip.scale[first : last])
    x = torch.randn(2, 3, HIDDEN)
    whole = rb.forward(x, {})
    assert whole.shape == (2, 3, Q_HEADS, EXTENT)
    assert torch.allclose(shard.forward(x, {}).float(), whole[:, :, first : last].float(), rtol = 1e-2, atol = 1e-2)


@pytest.mark.parametrize("cls", [Attention, SlidingAttention])
def test_attention_shard_takes_its_heads_of_the_inkling_pieces(cls):
    first, last = 1, 3
    m, shard, convs = import_shard(cls, first, last)
    kv = (last - first) * HEAD_DIM
    assert (shard.num_kv_heads, shard.num_q_heads, shard.full_gate) == (last - first, (last - first) * GQA, True)

    # Key / value convolutions by K/V head, clips, bias and sinks by query head
    for name in ("k_conv", "v_conv"):
        whole, part = getattr(m, name), getattr(shard, name)
        assert (part.channels, part.num_heads, part.dynamic) == (kv, last - first, whole.dynamic)
        assert torch.equal(part.weight, whole.weight[first * HEAD_DIM : last * HEAD_DIM])
    assert torch.equal(shard.q_norm.scale, m.q_norm.scale[first * GQA : last * GQA])
    assert isinstance(shard.k_norm, HeadClip) and shard.k_norm.scale is None
    assert shard.rel_bias.num_heads == (last - first) * GQA
    assert torch.equal(shard.rel_bias.clip.scale, m.rel_bias.clip.scale[first * GQA : last * GQA])
    assert shard.sink_proj.split == (True, first * GQA, last * GQA)

    # One tail bank per pass: the shard's key and value channels, then the block's two convolutions whole
    assert shard.conv_tails == [shard.k_conv, shard.v_conv] + convs
    assert [c.tail_offset for c in shard.conv_tails] == [0, kv, 2 * kv, 2 * kv + HIDDEN]
    states = tp_layer_instances(shard.tp_recurrent_lookup, CACHE_ID)
    assert len(states) == PASSES and len({id(s) for s in states}) == PASSES and states == shard.recurrent_layers
    assert all(type(s) is m.layer_state_cls and s.tails.channels == 2 * kv + 2 * HIDDEN for s in states)
    assert shard.all_recurrent_modules() == [shard]
    if cls is Attention:
        layers = tp_layer_instances(shard.tp_cache_lookup, CACHE_ID)
        assert shard.has_split_cache and len(layers) == PASSES and layers == shard.cache_layers
        assert all(layer.shape[2] == last - first for layer in layers)
    else:
        assert all(s.k_state.shape[2] == last - first for s in states)

    # Every convolution finds the bank of the pass it runs in through the rank's states
    for instance in range(PASSES):
        params = {"recurrent_states": [SimpleNamespace(exported = True, cache = CACHE_ID)], "layer_instance": instance}
        assert all(c.tails(params) is states[instance].tails for c in shard.conv_tails)


@pytest.mark.parametrize("cls", [Attention, SlidingAttention])
def test_rank_without_heads_still_carries_the_block_conv_tails(cls):
    m, stub, convs = import_shard(cls, 2, 2)
    assert stub.num_kv_heads == 0 and stub.k_conv is None and stub.rel_bias is None and stub.sink_proj is None
    assert not stub.caps.get("kv_cache") and not getattr(stub, "cache_layers", [])
    assert stub.conv_tails == convs and [c.tail_offset for c in convs] == [0, HIDDEN]
    states = tp_layer_instances(stub.tp_recurrent_lookup, CACHE_ID)
    assert len(states) == PASSES and all(s.tails.channels == 2 * HIDDEN for s in states)
    assert stub.all_recurrent_modules() == [stub]
    params = {"recurrent_states": [SimpleNamespace(exported = True, cache = CACHE_ID)], "layer_instance": 2}
    assert convs[1].tails(params) is states[2].tails

    # Its forward contributes zeros to the reduction, whichever form the separate role inputs arrive in
    roles = torch.randn(2, 5, 3, HIDDEN).half()
    for x in (roles, tuple(roles.unbind(2)), roles[:, :, 0]):
        backend = RecordingBackend()
        y = stub.forward(x, {"backend": backend})
        assert y.shape == (2, 5, HIDDEN) and y.dtype == torch.float and not y.any()
        assert backend.calls == [("all_reduce", False)]


def test_conv_tails_resolve_through_the_cache_without_tp():
    c = conv(f"{KEY}.attn_sconv", HIDDEN)
    c.layer_idx = 6
    banks = {(6, i): SimpleNamespace(tails = object()) for i in range(PASSES)}
    cache = SimpleNamespace(get_recurrent_layer = lambda layer_instance: banks[layer_instance])
    for instance in (None, 0, 2):
        params = {"recurrent_states": [SimpleNamespace(exported = False, cache = cache)], "layer_instance": instance}
        assert c.tails(params) is banks[6, instance or 0].tails


def test_attention_allocation_counts_tails_and_bias_projection():
    m, _ = attention(Attention, projections = lambda key: FakeLinear(key, torch.zeros(4, 4)))
    tpa, = m.make_tp_allocation({})
    base = 4 * m.q_proj.storage_size() + sum(cl.storage_size() for cl in m.cache_layers)
    tails = PASSES * 2 * (2 * KV_HEADS * HEAD_DIM + 2 * HIDDEN) * KERNEL * 2     # slots x channels x kernel, fp16
    assert tpa.storage_to_split == base + tails + m.rel_bias.proj.storage_size()
    assert (tpa.channel_unit, tpa.channels_to_split * tpa.channel_width) == ("heads", KV_HEADS)


def test_moe_export_carries_both_softcaps():
    class Proj(FakeChild):
        out_features = 128

    mlp = BlockSparseMLP(
        config = None, key = f"{KEY}.mlp", hidden_size = HIDDEN, intermediate_size = 128, num_experts = 2,
        num_experts_per_tok = 1, router_type = "dots", routed_scaling_factor = 1.0, routing_gate = Proj("gate"),
        gates = [Proj("g0"), Proj("g1")], ups = [Proj("u0"), Proj("u1")], downs = [Proj("d0"), Proj("d1")],
        activation_fn = "swiglu_softcap", act_limit = 7.0, act_limit2 = 5.0,
        interm_dtype = torch.half, out_dtype = torch.float,
    )
    mlp.device = CPU
    kwargs = mlp.tp_export({}, FakeProducer())["kwargs"]
    assert (kwargs["activation_fn"], kwargs["act_limit"], kwargs["act_limit2"]) == ("swiglu_softcap", 7.0, 5.0)


# The block drafter on a tensor-parallel target

class Unloaded:
    """A module of a tensor-parallel target in the main process: constructed, its weights with the ranks"""

    def prepare_for_device(self, x, params):
        return x

    def forward(self, x, params):
        raise AssertionError("ran a module the main process holds no weights of")


class Loaded:
    def __init__(self, fn):
        self.fn = fn

    def prepare_for_device(self, x, params):
        return x

    def forward(self, x, params):
        return self.fn(x)


@pytest.mark.parametrize("loaded_tp", [False, True])
def test_draft_input_embeds_through_the_target_wherever_its_modules_are(loaded_tp):
    block = 4
    table = torch.randn(10, HIDDEN)
    # The target's embedding and embedding norm, then a module the drafter has no business with
    embed = [Loaded(lambda x: table[x]), Loaded(lambda x: x * 2.0), Unloaded()]
    target = SimpleNamespace(
        loaded_tp = loaded_tp,
        modules = [Unloaded()] * 3 if loaded_tp else embed,
        # (the output device's shards of the modules, which run in the main process)
        tp_output_rank_modules = lambda: embed,
    )
    m = Inkling2DraftInput(config = None, key = "mask_embed", key_fuse = "fuse_weight", norm_keys = [],
                           block_size = block, rms_norm_eps = 1e-6, embed_modules = 2)
    m.device = CPU
    m.mask = torch.randn(HIDDEN).half()
    m.attached_model = lambda: target

    ids = torch.tensor([[3], [7]])
    y = m.forward(ids, {})
    assert y.shape == (2, block, HIDDEN) and y.dtype == torch.float
    assert torch.equal(y[:, 0], table[ids[:, 0]] * 2.0), "anchor: the target's normed embedding"
    assert torch.equal(y[:, 1:], m.mask.float().expand(2, block - 1, HIDDEN)), "the rest of the block: the mask vector"


@pytest.mark.parametrize("split", [False, True])
def test_tp_head_argmax_finds_the_head_by_its_key_and_crops_to_the_vocabulary(split):
    # Inkling's head is "model.llm.unembed", wider than the vocabulary the drafter may land on
    key = "model.llm.unembed"
    model = Model(SimpleNamespace(vocab_size = 1024, unpadded_vocab_size = 1000))
    model.modules = [SimpleNamespace(key = "model.llm.embed"), SimpleNamespace(key = key)]
    model.logit_layer_idx = 1
    model.active_devices, model.tp_output_device = [1, 0], 0
    model.plan = [{key: (0, 512, "channels")}, {key: (512, 1024, "channels")}] if split else \
                 [{key: (0, 1024, "channels")}, {key: (1024, 1024, "channels")}]

    calls = []
    winner = (torch.tensor([[3.0]]), torch.tensor([[700]]))
    gathered = (torch.tensor([[[1.0, 3.0]]]), torch.tensor([[[5, 700]]]))

    def dispatch_single(device, fn, args):
        calls.append((device, args))
        return winner

    model.tp_worker_dispatch_single = dispatch_single
    model.tp_worker_dispatch = lambda device, fn, args: calls.append((device, args))
    model.tp_worker_result = lambda device: gathered if device == 0 else None

    ids, conf = model.tp_dispatch_lm_head_argmax(("state", {}), return_max = True)
    assert (ids.item(), conf.item()) == (700, 3.0)
    # (state, params, shard offset, gather devices, gather dims, vocabulary)
    assert [(device, args[2]) for device, args in calls] == ([(1, 512), (0, 0)] if split else [(0, 0)])
    assert all(args[-1] == 1000 for _, args in calls), "the head's surplus rows must not win"


# The graph-captured attention step on a rank

@pytest.mark.parametrize("enabled", [False, True])
def test_graph_step_takes_a_rank_conv_tails_when_enabled(enabled):
    bank = SimpleNamespace(buf = torch.zeros(2, 8, KERNEL))
    module = SimpleNamespace(
        k_conv = SimpleNamespace(tails = lambda params: bank), device = CPU, layer_idx = 6,
        q_norm = None, k_norm = None, rel_bias = None,
    )
    slots = torch.tensor([0], dtype = torch.int32)
    params = {"recurrent_states": [SimpleNamespace(exported = True, cache = CACHE_ID)], "recurrent_slots": slots,
              "recurrent_history": True, "layer_instance": 2}
    with patch.object(bc_attn, "_tp_conv", enabled):
        extras = bc_attn.step_extras(module, params, 1, 1)
    if not enabled:
        assert extras is None, "a rank's step stays on the eager path"
    else:
        assert extras["conv_state"] is bank.buf and extras["conv_mode"] == 1
        assert torch.equal(extras["conv_slots"], slots)
    # Without recurrent states the convolutions have no tails for the graph, whatever the switch
    with patch.object(bc_attn, "_tp_conv", enabled):
        assert bc_attn.step_extras(module, {}, 1, 1) is None


@pytest.mark.parametrize("kv_heads, d_rel, enabled, expect", [
    (4, 48, True, (4, 1)),      # 2 query heads x 48 states per K/V head: four of them reach a boundary
    (4, 64, True, (1, 4)),      # every head already starts on one
    (6, 48, True, (2, 3)),      # the heads cannot be grouped that way: left as it is
    (4, 48, False, (1, 4)),
])
def test_graph_step_head_unit_cuts_the_bias_projection_on_block_boundaries(kv_heads, d_rel, enabled, expect):
    module = SimpleNamespace(num_q_heads = kv_heads * GQA, num_kv_heads = kv_heads, rel_bias = SimpleNamespace(d_rel = d_rel))
    unit = (2, 3) if kv_heads == 6 else (1, kv_heads)
    with patch.object(bc_attn, "_tp_conv", enabled):
        assert bc_attn.tp_head_unit(module, *unit) == expect
        assert bc_attn.tp_head_unit(SimpleNamespace(rel_bias = None), 1, 4) == (1, 4)


def test_graph_step_says_why_it_was_left(capsys):
    # EXL3_BC_ATTN_TRACE: a sliding-window or paged layer that steps eagerly names the cause, once
    module = SimpleNamespace(k_conv = SimpleNamespace(tails = None), device = 1, layer_idx = 7,
                             q_norm = None, k_norm = None, rel_bias = None)
    rank = {"recurrent_states": [SimpleNamespace(exported = True, cache = CACHE_ID)]}
    with patch.object(bc_attn, "_bc_trace", True), patch.object(bc_attn, "_tp_conv", False):
        assert bc_attn.step_extras(module, rank, 1, 1) is None
        assert bc_attn.step_extras(module, rank, 1, 1) is None
        assert bc_attn.step_extras(module, {}, 1, 1) is None
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 and all("layer 7 device 1" in line for line in lines)
    assert "EXL3_TP_BC_CONV" in lines[0] and "recurrent states" in lines[1]
    with patch.object(bc_attn, "_bc_trace", False), patch.object(bc_attn, "_tp_conv", False):
        assert bc_attn.step_extras(SimpleNamespace(**vars(module)), rank, 1, 1) is None
    assert capsys.readouterr().out == ""
