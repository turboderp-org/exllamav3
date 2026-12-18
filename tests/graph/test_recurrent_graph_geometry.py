"""
BC_GatedDeltaNetSplit / BC_Mamba2 capture one CUDA graph per (bsz, seqlen, history) slot, and each graph bakes in
the geometry of the recurrent state buffers it was captured against (conv-state width, history stride). A process
can hold several caches with different max_history (e.g. one with and one without speculative history).
Regression: an older slot must fall back to eager when it is replayed against a cache whose geometry differs from
the one it captured, even after another slot's eager run against the new cache.

Runs over every registry model tagged "recurrent". The scenario runs twice, in child processes with graph capture
enabled and disabled; every generation's decode logits must match the eager run (testlib.graph.assert_matches_eager).

Unit tests capture GDN rule graphs directly: state and scale pointer patching, history pointers, a shared kernel
across two layers, and format-change fallback.
"""

from typing import NamedTuple

import pytest
import torch

from exllamav3.cache.cache import DEFAULT_STATE_FORMAT
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules import Linear
from testlib.checkpoint import module_config
from testlib.env import get_test_device
from testlib.exl3 import checkpoint_tensors, generator
from testlib.gdn import MIN_SUPPORTED_STATE_BITS, WORD_BYTES
from testlib.graph import (assert_matches_eager, generate_with_logits, load_with_caches,
                           run_with_and_without_graphs, unload_model)

NEW_TOKENS = 12
PROMPTS = [
    "The quick brown fox jumps over the lazy dog because",
    "In 1969, the first humans landed on the Moon. The mission was called",
    "Water boils at 100 degrees Celsius at sea level, but on a mountain",
]


def scenario(model_dir: str) -> list:
    """The cache-switching sequence (child process); [(label, tokens, step logits)] per generation"""
    torch.manual_seed(0)
    # cache A: decode without speculative history; cache B: e.g. a generator with 4 draft tokens
    _, model, (cache_a, cache_b), tok = load_with_caches(model_dir, get_test_device(),
                                                         [{"max_history": 0}, {"max_history": 4}])
    out = []

    def keep(label, result):
        tokens, logits = result
        out.append((label, tokens, [l.cpu() for l in logits]))

    # 1) capture the bsz-1 decode slot against cache A's geometry
    (a0,) = generate_with_logits(model, cache_a, tok, PROMPTS[:1], NEW_TOKENS)
    keep("cache A bsz-1", a0)
    # 2) first use of the bsz-2 slot against cache B (eager run) - with an instance-level guard this re-armed the
    #    bsz-1 slot for cache B's geometry
    b1, b2 = generate_with_logits(model, cache_b, tok, PROMPTS[1:3], NEW_TOKENS)
    keep("cache B bsz-2 (1)", b1)
    keep("cache B bsz-2 (2)", b2)
    # 3) bsz-1 decode against cache B must not replay the graph captured against cache A
    (c0,) = generate_with_logits(model, cache_b, tok, PROMPTS[:1], NEW_TOKENS)
    keep("cache B bsz-1 after slot re-arm", c0)
    # 4) and cache A still works
    (a1,) = generate_with_logits(model, cache_a, tok, PROMPTS[:1], NEW_TOKENS)
    keep("cache A bsz-1 after cache B", a1)
    unload_model(model)
    return out


@pytest.mark.models("recurrent")
def test_graph_slots_follow_cache_geometry(model_id, model_dir, device):
    graphed, eager = run_with_and_without_graphs(scenario, model_dir, device = device)
    assert_matches_eager([(f"{model_id}, {l}", t, g) for l, t, g in graphed],
                         [(f"{model_id}, {l}", t, g) for l, t, g in eager])


# Unit-level graph tests for the packed scan's recorded parameter sites

GRAPH_KEY = "model.layers.0.self_attn.q_proj"


class GdnGeometry(NamedTuple):
    nk: int
    nv: int
    kd: int
    vd: int
    hs: int


def _gdn_weights(tmp_path, device, nk, nv, kd, vd, hs, seed):
    qkv_dim, v_dim = 2 * nk * kd + nv * vd, nv * vd

    def linear(name, k, n, s):
        t = checkpoint_tensors(GRAPH_KEY, k, n, 4, generator(s), codebook = "mul1")
        module = Linear(module_config(t, tmp_path / name, no_reconstruct = True), GRAPH_KEY, k, n)
        module.load(device)
        return module.inner.bc

    linears = (linear("qkv", hs, qkv_dim, seed + 1), linear("z", hs, v_dim, seed + 2),
               linear("o", v_dim, hs, seed + 3))
    gen = generator(seed)
    ba_weight_t = (torch.randn((2 * nv, hs), generator = gen) * 0.05).half().to(device)
    conv1d_weight = (torch.randn((qkv_dim, 4), generator = gen) * 0.1).bfloat16().to(device)
    dt_bias = torch.zeros((nv,), dtype = torch.bfloat16, device = device)
    a_log = torch.zeros((nv,), dtype = torch.float, device = device)
    norm = ext.BC_GatedRMSNorm(torch.ones(vd, dtype = torch.float, device = device), 1e-6, 0.0, 1)
    return linears, ba_weight_t, dt_bias, a_log, conv1d_weight, norm


def _gdn_graph_case(tmp_path, device, seed, nk = 2, nv = 4, kd = 128, vd = 128, hs = 256):
    geometry = GdnGeometry(nk, nv, kd, vd, hs)
    weights = _gdn_weights(tmp_path, device, nk, nv, kd, vd, hs, seed)
    torch.manual_seed(seed + 1)
    x = (torch.randn((1, 1, hs), device = device) * 0.5).half()
    conv0 = torch.zeros((2, 2 * nk * kd + nv * vd, 4), dtype = torch.bfloat16, device = device)
    return weights, geometry, x, conv0


def _gdn_layer(weights, geometry):
    nk, nv, kd, vd, _ = geometry
    linears, ba_weight_t, dt_bias, a_log, conv1d_weight, norm = weights
    return ext.BC_GatedDeltaNetSplit(
        linears[0], linears[1], linears[2], ba_weight_t, None, None, None, dt_bias, a_log,
        nk, nv, kd, vd, conv1d_weight, None, norm, 1.0,
    )


def _configure_gdn_slot(bc, device, bsz, seqlen, history, geometry):
    nk, nv, kd, vd, hs = geometry
    qkv_dim, v_dim = 2 * nk * kd + nv * vd, nv * vd
    specs = [((bsz, seqlen, qkv_dim), torch.float), ((bsz, seqlen, nv, vd), torch.float),
             ((bsz, seqlen, 2 * nv), torch.float), ((bsz, seqlen, nv), torch.bfloat16),
             ((bsz, seqlen, nv), torch.float), ((bsz, qkv_dim, seqlen), torch.bfloat16),
             ((bsz, seqlen, qkv_dim), torch.bfloat16), ((bsz, seqlen, nv, vd), torch.bfloat16),
             ((bsz, seqlen, v_dim), torch.half), ((bsz, seqlen, hs), torch.half),
             ((bsz, seqlen, hs), torch.half), ((bsz, seqlen, v_dim), torch.half)]
    bc.configure_slot(bsz, seqlen, history,
                      *[torch.empty(shape, dtype = dtype, device = device) for shape, dtype in specs])


def _run_gdn(bc, x, conv_state, recurrent_state, slots, slots_scan, history, slots_in, scales, state_format):
    y = torch.empty(x.shape, dtype = torch.float, device = x.device)
    bc.run_bszN(x, y, conv_state, recurrent_state, slots, slots_scan, history, slots_in,
                False, scales, state_format)
    return y


def _packed_state(rows, geometry, bits, device, seed):
    nv, kd = geometry.nv, geometry.kd
    gen = torch.Generator(device = "cpu").manual_seed(seed)
    state = torch.randint(
        -128, 127, (rows, 1, nv, kd // ext.GDN_K_SLICE_SIZE, bits, geometry.vd, WORD_BYTES),
        dtype = torch.int8, generator = gen,
    ).to(device)
    scales = torch.rand((rows, 1, nv, kd // ext.GDN_K_SLICE_SIZE, geometry.vd), generator = gen) * 0.1 + 0.05
    return state, scales.half().to(device)


def _slots(device, *values):
    return torch.tensor(list(values), dtype = torch.int32, device = device)


def _check_eager_capture_replay(bc, x, conv0, state, scales, state_format, history,
                                slots, slots_scan, slots_in, cap_slots, cap_slots_scan, cap_slots_in):
    state_ref, scales_ref = state.clone(), scales.clone()
    y_ref = _run_gdn(bc, x, conv0.clone(), state_ref, slots, slots_scan, history, slots_in, scales_ref, state_format)
    state_cap, scales_cap = state.clone(), scales.clone()
    _run_gdn(
        bc, x, conv0.clone(), state_cap, cap_slots, cap_slots_scan, history, cap_slots_in, scales_cap, state_format
    )
    state_rep, scales_rep = state.clone(), scales.clone()
    y_rep = _run_gdn(bc, x, conv0.clone(), state_rep, slots, slots_scan, history, slots_in, scales_rep, state_format)
    assert torch.equal(y_rep, y_ref) and torch.equal(state_rep, state_ref) and torch.equal(scales_rep, scales_ref)
    return y_ref, state_ref, scales_ref


@pytest.fixture
def deterministic_gemv(monkeypatch):
    # EXL3_GEMV=2 is the documented test override forcing the deterministic small-m GEMM path; these tests
    # assert bit-exact eager/capture/replay equality, which preexisting Split-K arrival-order variation breaks.
    monkeypatch.setenv("EXL3_GEMV", "2")


@torch.inference_mode()
def test_packed_rule_graph_patches_state_scales_and_history_pointers(tmp_path, device, deterministic_gemv):
    weights, geometry, x, conv0 = _gdn_graph_case(tmp_path, device, 101)
    bc = _gdn_layer(weights, geometry)
    _configure_gdn_slot(bc, device, 1, 1, False, geometry)
    _configure_gdn_slot(bc, device, 1, 1, True, geometry)
    state, scales = _packed_state(2, geometry, DEFAULT_STATE_FORMAT, device, seed = 103)

    # Non-history slot: eager reference, graph capture, and replay on new pointers and slot values.
    y_ref, state_ref, scales_ref = _check_eager_capture_replay(
        bc, x, conv0, state, scales, DEFAULT_STATE_FORMAT, False,
        _slots(device, 1), _slots(device, 0), None, _slots(device, 0), _slots(device, 1), None,
    )
    # History slot: distinct slots_in/base row and slots_scan/scratch row pointers.
    hist_state, hist_scales = _packed_state(4, geometry, DEFAULT_STATE_FORMAT, device, seed = 104)
    _check_eager_capture_replay(
        bc, x, conv0, hist_state, hist_scales, DEFAULT_STATE_FORMAT, True,
        _slots(device, 0), _slots(device, 1), _slots(device, 2),
        _slots(device, 1), _slots(device, 2), _slots(device, 3),
    )
    # Replaying the non-history slot after the history slot still uses its own graph.
    state_rep2, scales_rep2 = state.clone(), scales.clone()
    y_rep2 = _run_gdn(bc, x, conv0.clone(), state_rep2, _slots(device, 1), _slots(device, 0), False, None,
                      scales_rep2, DEFAULT_STATE_FORMAT)
    assert torch.equal(y_rep2, y_ref)
    assert torch.equal(state_rep2, state_ref) and torch.equal(scales_rep2, scales_ref)


@torch.inference_mode()
def test_packed_rule_graph_replays_two_layers_and_format_change(tmp_path, device, deterministic_gemv):
    weights, geometry, x, conv0 = _gdn_graph_case(tmp_path, device, 201)
    layer_a, layer_b, layer_ref = (_gdn_layer(weights, geometry) for _ in range(3))
    for layer in (layer_a, layer_b, layer_ref):
        _configure_gdn_slot(layer, device, 1, 1, False, geometry)

    # Two layers use the same rule kernel pointer (same geometry and format).
    for layer in (layer_a, layer_b):
        state, scales = _packed_state(2, geometry, DEFAULT_STATE_FORMAT, device, seed = 203)
        _check_eager_capture_replay(
            layer, x, conv0, state, scales, DEFAULT_STATE_FORMAT, False,
            _slots(device, 0), _slots(device, 1), None, _slots(device, 1), _slots(device, 0), None,
        )
    # Another width captures its own graph.
    state_w, scales_w = _packed_state(2, geometry, MIN_SUPPORTED_STATE_BITS, device, seed = 204)
    y_want, state_want, scales_want = _check_eager_capture_replay(
        layer_ref, x, conv0, state_w, scales_w, MIN_SUPPORTED_STATE_BITS, False,
        _slots(device, 0), _slots(device, 1), None, _slots(device, 1), _slots(device, 0), None,
    )
    # A width change on a captured slot does not replay the old graph.
    state_fmt, scales_fmt = state_w.clone(), scales_w.clone()
    y_fmt = _run_gdn(layer_a, x, conv0.clone(), state_fmt, _slots(device, 0), _slots(device, 1), False,
                     None, scales_fmt, MIN_SUPPORTED_STATE_BITS)
    assert torch.equal(y_fmt, y_want)
    assert torch.equal(state_fmt, state_want) and torch.equal(scales_fmt, scales_want)
