"""
MLA window rings (MLAttention(window_ring = True), cache/mla.py) against the same layer over a paged cache. Both
give the gathered kernels the same rows in the same order, so the outputs must match bit for bit.

tests/cache/test_mla_ring_state.py checks the same without a GPU.
"""

import pytest
import torch

from exllamav3.cache import CacheLayer_quant
from exllamav3.constants import PAGE_SIZE
from exllamav3.util.rope import RopeStyle

from testlib.exl3 import checkpoint_tensors, generator
from testlib.mla import KEY, load_mla, make_cache, make_qcache, cached_params, ring_cache, run_ring_module

# Same widths as the EXL3 graph test in test_mla.py
H, HIDDEN, KV, NOPE, ROPE, VH = 16, 1024, 512, 128, 64, 128


def weights(seed: int, exl3: bool) -> dict:
    """Hy4-shaped sliding layer (sinks, output gate); the decode graph needs EXL3 projections"""
    g = generator(seed)
    shapes = (
        ("q_proj", HIDDEN, H * (NOPE + ROPE)),
        ("kv_a_proj_with_mqa", HIDDEN, KV + ROPE),
        ("o_proj", H * VH, HIDDEN),
        ("linear_gate", HIDDEN, H * VH),
    )
    t = {}
    for name, k, n in shapes:
        if exl3:
            t.update(checkpoint_tensors(f"{KEY}.{name}", k, (n + 127) // 128 * 128, 4, g, codebook = "mul1"))
        else:
            t[f"{KEY}.{name}.weight"] = (torch.randn(n, k, generator = g) * 0.085).half()
    t[f"{KEY}.kv_a_layernorm.weight"] = (torch.randn(KV, generator = g) * 0.1 + 1).half()
    t[f"{KEY}.kv_b_proj.weight"] = (torch.randn(H * (NOPE + VH), KV, generator = g) * 0.085).half()
    t[f"{KEY}.sinks"] = torch.randn(H, generator = g)
    return t


def build(directory, device, window: int, ring: bool, seed: int = 0, exl3: bool = False):
    return load_mla(
        weights(seed, exl3), directory, device, H = H, hidden = HIDDEN, kv_lora = KV, nope = NOPE, rope_dim = ROPE,
        v_head = VH, rope_style = RopeStyle.GPTJ, key_sinks = "sinks", key_out_gate = "linear_gate",
        window = window, window_ring = ring,
    )


def run_paged(module, x, layer, bt, chunks, seqlens = None):
    bsz = x.shape[0]
    seqlens = torch.zeros((bsz,), dtype = torch.int32, device = x.device) if seqlens is None else seqlens.clone()
    outs, a = [], 0
    for n in chunks:
        outs.append(module.forward(x[:, a : a + n].contiguous(), cached_params(layer, bt, seqlens)))
        seqlens = seqlens + n
        a += n
    return torch.cat(outs, dim = 1)


def inputs(device, bsz, S, seed = 0, scale = 0.5):
    g = torch.Generator(device = "cpu").manual_seed(seed)
    return (torch.randn((bsz, S, HIDDEN), generator = g) * scale).half().to(device)


def pair(tmp_path, device, window, seed = 0, exl3 = False):
    paged = build(tmp_path / "paged", device, window, False, seed, exl3)
    ring = build(tmp_path / "ring", device, window, True, seed, exl3)
    assert ring.caps.get("recurrent_cache") and not ring.caps.get("kv_cache")
    return paged, ring


SCHEDULES = {
    "short": [17, 1, 1, 100, 1],
    "decode": [300] + [1] * 500,
    "verify": [200, 6, 1, 6, 6, 16, 1, 300, 6, 1, 33, 6],
    "chunks": [2048, 2048, 1, 6, 512, 1],
    "pieces": [511, 1, 512, 513, 514, 1023, 1024, 1025, 7, 257],
}


@pytest.mark.parametrize("window", [64, 512])
@pytest.mark.parametrize("schedule", list(SCHEDULES))
def test_ring_equals_paged(tmp_path, device, window, schedule):
    chunks = SCHEDULES[schedule]
    S = sum(chunks)
    paged, ring = pair(tmp_path, device, window)
    x = inputs(device, 1, S)
    pages = -(-S // PAGE_SIZE)
    bt = torch.arange(pages, dtype = torch.int32, device = device).view(1, pages)
    ref = run_paged(paged, x, make_cache(paged, pages * PAGE_SIZE), bt, chunks)
    cache = ring_cache(ring, 2)
    out = run_ring_module(ring, x, [cache.get_new_state()], chunks)
    assert torch.isfinite(ref).all() and ref.abs().max() > 0
    assert torch.equal(out, ref), f"ring output differs from the paged cache's ({(out != ref).sum().item()} values)"


@pytest.mark.parametrize("graph", [True, False])
def test_ring_equals_paged_decode_graph(tmp_path, device, graph):
    """Decode steps and draft passes through the captured graph, and through dispatch with the graph off"""
    import exllamav3.modules.attention_fn.bc_mla as bcm
    chunks = [64] + [1] * 300 + [6, 1] * 60 + [16] * 40
    S = sum(chunks)
    paged, ring = pair(tmp_path, device, 64, seed = 5, exl3 = True)
    assert ring.q_proj.quant_type == "exl3"
    x = inputs(device, 2, S, seed = 5, scale = 0.03)
    pages = -(-S // PAGE_SIZE)
    bt = torch.arange(2 * pages, dtype = torch.int32, device = device).view(2, pages)
    enable = bcm.bc_attn_enable
    bcm.bc_attn_enable = enable and graph
    try:
        ref = run_paged(paged, x, make_cache(paged, 2 * pages * PAGE_SIZE), bt, chunks)
        cache = ring_cache(ring, 2)
        states = [cache.get_new_state(), cache.get_new_state()]
        out = run_ring_module(ring, x, states, chunks)
        if graph and enable:
            assert any(bool(v) for v in ring.dispatch_cache.values()), "decode graph declined the ring layer"
    finally:
        bcm.bc_attn_enable = enable
        paged.dispatch_cache.clear()
        ring.dispatch_cache.clear()
    assert states[0].window_beg > 0, "the ring was meant to move"
    assert torch.equal(out, ref)


@pytest.mark.parametrize("bits", [8, 4])
def test_ring_equals_paged_quant_cache(tmp_path, device, bits):
    chunks = [300, 1, 1, 6, 513, 1, 2048, 1, 6]
    S = sum(chunks)
    paged, ring = pair(tmp_path, device, 512, seed = 7)
    x = inputs(device, 1, S, seed = 7)
    pages = -(-S // PAGE_SIZE)
    bt = torch.arange(pages, dtype = torch.int32, device = device).view(1, pages)
    ref = run_paged(paged, x, make_qcache(paged, pages * PAGE_SIZE, bits), bt, chunks)
    cache = ring_cache(ring, 1, layer_type = CacheLayer_quant, k_bits = bits, v_bits = bits)
    out = run_ring_module(ring, x, [cache.get_new_state()], chunks)
    assert torch.equal(out, ref)


def test_batch_rows_at_different_positions(tmp_path, device):
    """Two sequences in one batch, one past the window and one still short"""
    paged, ring = pair(tmp_path, device, 64, seed = 9)
    lead = [900, 40]
    chunks = [1, 6, 1, 1, 16, 1] * 10 + [150]
    S = sum(chunks)
    pages = 8
    bt = torch.arange(2 * pages, dtype = torch.int32, device = device).view(2, pages)
    layer = make_cache(paged, 2 * pages * PAGE_SIZE)
    cache = ring_cache(ring, 2)
    states = [cache.get_new_state(), cache.get_new_state()]
    for b, n in enumerate(lead):
        xb = inputs(device, 1, n, seed = 20 + b)
        run_paged(paged, xb, layer, bt[b : b + 1], [n])
        run_ring_module(ring, xb, [states[b]], [n])
    x = inputs(device, 2, S, seed = 9)
    ref = run_paged(paged, x, layer, bt, chunks, seqlens = torch.tensor(lead, dtype = torch.int32, device = device))
    out = run_ring_module(ring, x, states, chunks)
    assert torch.equal(out, ref)


def test_rejected_drafts(tmp_path, device):
    """Draft passes with a rejected tail: the state rewinds in place and the next pass overwrites the rows"""
    import random
    rng = random.Random(11)
    paged, ring = pair(tmp_path, device, 64, seed = 11)
    pages = 16
    bt = torch.arange(pages, dtype = torch.int32, device = device).view(1, pages)
    layer = make_cache(paged, pages * PAGE_SIZE)
    cache = ring_cache(ring, 1)
    state = cache.get_new_state()
    pos, step = 0, 0
    x = inputs(device, 1, 300, seed = 11)
    assert torch.equal(run_ring_module(ring, x, [state], [300]), run_paged(paged, x, layer, bt, [300]))
    pos = 300
    while pos < 3000:
        q = rng.choice([1, 6, 6, 16])
        x = inputs(device, 1, q, seed = 1000 + step)
        step += 1
        seqlens = torch.tensor([pos], dtype = torch.int32, device = device)
        ref = run_paged(paged, x, layer, bt, [q], seqlens = seqlens)
        out = run_ring_module(ring, x, [state], [q])
        assert torch.equal(out, ref), f"pass of {q} rows at {pos}"
        rejected = rng.randrange(q)
        state.rewind(rejected)
        pos += q - rejected
        assert state.position == pos
    assert state.window_beg > 0


@pytest.mark.parametrize("boundary", [256, 1024])
def test_checkpoint_restores_into_another_slot(tmp_path, device, boundary):
    """Prefix reuse: a checkpoint at a page boundary, restored into another slot"""
    paged, ring = pair(tmp_path, device, 512, seed = 13)
    tail = [1, 1, 6, 300, 1, 600, 1]
    S = boundary + sum(tail)
    x = inputs(device, 1, S, seed = 13)
    pages = -(-S // PAGE_SIZE)
    bt = torch.arange(pages, dtype = torch.int32, device = device).view(1, pages)
    ref = run_paged(paged, x, make_cache(paged, pages * PAGE_SIZE), bt, [boundary] + tail)

    cache = ring_cache(ring, 2)
    first = cache.get_new_state()
    out_a = run_ring_module(ring, x[:, :boundary], [first], [boundary])
    stashed = first.stash()
    run_ring_module(ring, inputs(device, 1, 1500, seed = 99), [first], [1500])     # the first job goes on
    other = cache.new_from_stashed(stashed, boundary)
    assert other.slot != first.slot
    out_b = run_ring_module(ring, x[:, boundary:], [other], tail)
    assert torch.equal(torch.cat((out_a, out_b), dim = 1), ref)
