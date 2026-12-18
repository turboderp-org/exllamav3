"""
Recurrent checkpoint storage (cache/recurrent.py). HostPool: stashes copy into pooled host buffers keyed by
exact shape and dtype that eviction returns, so the allocator sees no per-checkpoint churn (issue #432), and
host_copy matches a plain .cpu() for strided device sources. RecurrentCache.close(): drops every checkpoint,
counts a stash shared by two keys once, returns the buffers and empties the pool so a replacement cache
allocates fresh memory. Checked against the pool's allocation/reuse counters and buffer identity.
GDNLayerState: fp32, fp16 and packed recurrent-state layout, storage, checkpoints and TP mappings.
"""

import re
from types import SimpleNamespace

import pytest
import torch

from exllamav3.cache import recurrent
from exllamav3.cache.cache import (
    DEFAULT_STATE_FORMAT, FP32_STATE_FORMAT, FP16_STATE_FORMAT,
    is_packed_state_format, state_format_dtype,
)
from exllamav3.cache.recurrent import HostPool, RecurrentCache, host_copy, host_pool
from exllamav3.modules.gated_delta_net import GDNLayerState
from testlib.gdn import K_SLICE_SIZE, MIN_SUPPORTED_STATE_BITS, MAX_SUPPORTED_STATE_BITS, WORD_BYTES, gdn_layer_module


@pytest.fixture(autouse = True)
def fresh_pool(monkeypatch):
    # host_pool is process-global: start every test from an empty free list and freed-bytes counter
    monkeypatch.setattr(recurrent, "_freed_bytes", 0)
    host_pool.free.clear()
    yield
    host_pool.free.clear()


def free_count(pool):
    return sum(len(v) for v in pool.free.values())


# HostPool

@pytest.mark.nogpu
def test_take_reuses_exact_shape_and_dtype():
    pool = HostPool()
    a = pool.take((4, 8), torch.float32)
    b = pool.take((4, 8), torch.float32)
    assert pool.allocated == 2
    pool.give(a)
    c = pool.take((4, 8), torch.float32)
    assert c is a
    assert (pool.allocated, pool.reused) == (2, 1)
    # neither a different shape nor a different dtype may be served from a free buffer
    pool.give(c)
    d = pool.take((8, 4), torch.float32)
    e = pool.take((4, 8), torch.float16)
    assert pool.allocated == 4
    assert d.shape == (8, 4) and e.dtype == torch.float16
    assert e is not c
    assert pool.take((4, 8), torch.float32) is c


@pytest.mark.nogpu
def test_give_walks_a_stashed_structure():
    pool = HostPool()
    t = [pool.take((3,), torch.float32) for _ in range(4)]
    stashed = {"position": 2048, "checkpoint_size": 12345, "tp_handle": 7,
               "layer_a": (t[0], t[1]), "layer_b": [t[2], (t[3],)]}
    pool.give(stashed)
    assert free_count(pool) == 4
    ids = {id(x) for x in t}
    for _ in range(4):
        assert id(pool.take((3,), torch.float32)) in ids
    assert pool.reused == 4


def test_give_does_not_pool_device_tensors(device):
    pool = HostPool()
    pool.give(torch.zeros(3, device = device))
    assert free_count(pool) == 0


@pytest.mark.nogpu
def test_release_drops_idle_buffers_only():
    pool = HostPool()
    held = pool.take((5,), torch.float32)
    idle = pool.take((5,), torch.float32)
    pool.give(idle)
    pool.release()
    assert free_count(pool) == 0
    assert pool.take((5,), torch.float32) is not idle
    held.fill_(1.0)                       # the buffer still in use is untouched


def test_host_copy_matches_cpu_for_strided_sources(device):
    before = host_pool.allocated
    state = torch.randn(4, 6, 16, 16, device = device)
    conv = torch.randn(4, 24, 8, device = device)
    for src in (state[2, :1], conv[1, :, :4], state[3]):
        out = host_copy(src)
        assert out.device.type == "cpu"
        assert torch.equal(out, src.cpu())
        assert out.shape == src.shape
    assert host_pool.allocated == before + 3
    # a second stash of the same shapes reuses the buffers once the first is returned
    host_pool.give([host_copy(state[0, :1])])
    host_copy(state[1, :1])
    assert host_pool.reused >= 1
    host_pool.release()


# RecurrentCache.close()

class FakeState:
    """Stand-in for a recurrent layer state: stash() copies two tensors into pooled host buffers."""

    def __init__(self, position, rows = 64):
        self.position = position
        self.rows = rows
        self.checkpoint_size = 2 * rows * 1024 * 2

    def stash(self):
        return {
            "position": self.position,
            "checkpoint_size": self.checkpoint_size,
            "a": recurrent.host_copy(torch.ones(self.rows, 1024, dtype = torch.float16)),
            "b": recurrent.host_copy(torch.ones(self.rows, 1024, dtype = torch.float16)),
        }


def make_cache(max_size = 10 * 1024**2):
    return RecurrentCache(SimpleNamespace(loaded_tp = False), max_size)


@pytest.mark.nogpu
def test_close_drops_checkpoints_and_releases_the_pool():
    cache = make_cache()
    for i in range(5):
        cache.put(i, FakeState(position = i * 256))
    assert len(cache) == 5 and cache.current_size == 5 * FakeState(0).checkpoint_size
    cache.pagetable = object()

    cache.close()

    assert len(cache) == 0
    assert cache.current_size == 0
    assert cache.pagetable is None
    # The buffers were handed back to the pool and the pool emptied, so the RAM is free
    assert host_pool.free == {}
    assert cache.get_stashed(0) is None


@pytest.mark.nogpu
def test_close_is_idempotent_and_the_cache_stays_usable_for_bookkeeping():
    cache = make_cache()
    cache.put(1, FakeState(position = 0))
    cache.close()
    cache.close()
    assert len(cache) == 0 and cache.current_size == 0


@pytest.mark.nogpu
def test_close_counts_a_shared_stash_once():
    cache = make_cache()
    cache.put(1, FakeState(position = 0))
    cache[2] = cache[1]  # two keys, one stash
    cache.update_total_size()
    assert cache.current_size == FakeState(0).checkpoint_size

    cache.close()
    assert len(cache) == 0 and host_pool.free == {}


@pytest.mark.nogpu
def test_closed_cache_frees_memory_for_a_replacement():
    """A new cache's stashes don't come out of the old cache's buffers once they are released."""
    allocated, reused = host_pool.allocated, host_pool.reused
    old = make_cache()
    old.put(1, FakeState(position = 0))
    old.close()
    assert host_pool.allocated == allocated + 2

    new = make_cache()
    new.put(1, FakeState(position = 0))
    # Allocated fresh, since the pool was emptied and the old buffers' memory returned
    assert host_pool.allocated == allocated + 4 and host_pool.reused == reused


# GDNLayerState


def _gdn_layer_state(state_format, slots = 2, max_history = 3, dk = 128, dv = 128, mamba2 = False):
    module = gdn_layer_module(4, 4, dk, dv, mamba2 = mamba2)
    return GDNLayerState(module, slots, max_history, cache_id = 0, state_format = state_format)


@pytest.mark.nogpu
@pytest.mark.parametrize("mamba2,requested,expected", [
    (False, DEFAULT_STATE_FORMAT, DEFAULT_STATE_FORMAT),
    (False, FP16_STATE_FORMAT, FP16_STATE_FORMAT),
    (True, DEFAULT_STATE_FORMAT, FP32_STATE_FORMAT),
    (True, FP16_STATE_FORMAT, FP32_STATE_FORMAT),
])
def test_gdn_layer_state_mamba2_uses_fp32(mamba2, requested, expected):
    assert _gdn_layer_state(requested, mamba2 = mamba2).state_format == expected


@pytest.mark.nogpu
def test_gdn_layer_state_rejects_packed_bad_geometry():
    with pytest.raises(RuntimeError, match = re.escape("k_head_dim must be a positive multiple of 32")):
        _gdn_layer_state(DEFAULT_STATE_FORMAT, dk = 48)


@pytest.mark.nogpu
@pytest.mark.parametrize("state_format", [
    pytest.param(FP32_STATE_FORMAT, id = "fp32"),
    pytest.param(FP16_STATE_FORMAT, id = "fp16"),
    pytest.param(DEFAULT_STATE_FORMAT, id = "int12"),
])
def test_gdn_layer_state_pool_layout_and_accounting(state_format):
    slots, max_history, dk, dv = 2, 3, 128, 128
    ls = _gdn_layer_state(state_format, slots, max_history, dk, dv)
    m, packed = ls.module, is_packed_state_format(state_format)
    scales = ls.recurrent_scales
    tensors = ls.get_state_tensors()
    assert len(tensors) == 2 and tensors[0] is ls.conv_state and tensors[1] is ls.recurrent_state
    assert ls.conv_state.dtype == torch.bfloat16
    assert ls.recurrent_state.dtype == state_format_dtype(state_format)
    if packed:
        assert scales is not None and scales.dtype == torch.float16
    else:
        assert scales is None
    view = ls.scan_state()
    assert view.state_format == state_format and view.state is ls.recurrent_state and view.scales is scales
    conv_bytes = slots * m.fdim_qkv * (m.conv_kernel_size + max_history) * 2
    if packed:
        state_row_bytes = m.num_v_heads * m.v_head_dim * (m.k_head_dim * state_format // 8)
        scale_row_bytes = m.num_v_heads * m.v_head_dim * (m.k_head_dim // K_SLICE_SIZE) * 2
    else:
        state_row_bytes = m.num_v_heads * m.k_head_dim * m.v_head_dim * state_format_dtype(state_format).itemsize
        scale_row_bytes = 0
    pool_bytes = 2 * slots * (state_row_bytes + scale_row_bytes)
    staged_bytes = slots * (max_history + 1) * (m.fdim_qkv * 2 + m.num_v_heads * 6)
    checkpoint_bytes = m.fdim_qkv * m.conv_kernel_size * 2 + state_row_bytes + scale_row_bytes
    assert ls.storage_size() == conv_bytes + pool_bytes + staged_bytes
    assert ls.get_checkpoint_size() == checkpoint_bytes
    if packed:
        reconstructed = GDNLayerState(ls.module, **ls.tp_export(None)["args"])
        assert reconstructed.state_format == state_format and reconstructed.packed
        assert reconstructed.recurrent_state.dtype == torch.int8
        assert reconstructed.recurrent_scales.dtype == torch.float16


@pytest.mark.nogpu
@pytest.mark.parametrize("state_format", [FP16_STATE_FORMAT, DEFAULT_STATE_FORMAT], ids = ["fp16", "packed"])
def test_gdn_layer_state_clear_and_stash_round_trip(state_format):
    ls = _gdn_layer_state(state_format)
    ls.alloc(torch.device("cpu"))
    m, packed = ls.module, is_packed_state_format(state_format)
    scales = ls.recurrent_scales
    assert (scales is not None) == packed
    ls.recurrent_state.fill_(1)
    if packed:
        scales.fill_(1)
    ls.clear(0)
    assert not ls.recurrent_state[0:2].any().item() and ls.recurrent_state[2:4].all().item()
    if packed:
        assert not scales[0:2].any().item() and scales[2:4].all().item()
        slices = m.k_head_dim // K_SLICE_SIZE
        values = torch.full((1, 1, m.num_v_heads, slices, state_format, m.v_head_dim, WORD_BYTES), 3,
                            dtype = torch.int8)
        scale_values = torch.full((1, 1, m.num_v_heads, slices, m.v_head_dim), 0.5, dtype = torch.float16)
        ls.recurrent_state[0:1].copy_(values)
        scales[0:1].copy_(scale_values)
    else:
        ls.recurrent_state[0:1].fill_(2)
        values = ls.recurrent_state[0:1].clone()
    ls.conv_state[0, :, :m.conv_kernel_size].fill_(1)
    conv = ls.conv_state[0, :, :m.conv_kernel_size].clone()
    before = host_pool.allocated
    stashed = ls.stash(0, 0, 0)
    assert len(stashed) == (3 if packed else 2) and host_pool.allocated == before + len(stashed)
    if packed:
        stashed_values, stashed_scales, _ = stashed
        assert stashed_values.shape == values.shape and stashed_values.dtype == torch.int8
        assert stashed_scales.shape == scale_values.shape and stashed_scales.dtype == torch.float16
        assert torch.equal(stashed_values, values) and torch.equal(stashed_scales, scale_values)
        ls.recurrent_state[0:1].zero_()
        scales[0:1].zero_()
        ls.unstash(0, stashed, 0, 0)
        assert torch.equal(ls.recurrent_state[0:1], values) and torch.equal(scales[0:1], scale_values)
    else:
        assert torch.equal(stashed[0], values) and torch.equal(stashed[1], conv)
        ls.recurrent_state[0:1].zero_()
        ls.conv_state[0, :, :m.conv_kernel_size].zero_()
        ls.unstash(0, stashed, 0, 0)
        assert torch.equal(ls.recurrent_state[0:1], values)
        assert torch.equal(ls.conv_state[0, :, :m.conv_kernel_size], conv)
    host_pool.give(stashed)
    assert free_count(host_pool) == len(stashed)
    ls.free()
    assert ls.device is None


@pytest.mark.nogpu
@pytest.mark.parametrize("packed", [False, True])
def test_gdn_layer_state_tp_stash_pieces_order_and_v_head_mapping(packed):
    dk = dv = 128
    state = GDNLayerState(gdn_layer_module(
        2, 4, dk, dv, tp_kv_first = 1, tp_k_heads_total = 4,
    ), 1, 0, cache_id = 0, state_format = DEFAULT_STATE_FORMAT if packed else FP16_STATE_FORMAT)
    conv_mapping = {"dim": 0, "total": 8 * dk + 8 * dv, "pieces": [
        (0, 2 * dk, dk), (2 * dk, 4 * dk, 5 * dk), (4 * dk, 4 * dk + 4 * dv, 8 * dk + 2 * dv)]}
    v_head_mapping = {"dim": 2, "total": 8, "pieces": [(0, 4, 2)]}
    assert state.tp_stash_pieces() == [v_head_mapping] * (2 if packed else 1) + [conv_mapping]


@pytest.mark.parametrize("state_format", [-1, MIN_SUPPORTED_STATE_BITS - 1, MAX_SUPPORTED_STATE_BITS + 1])
@pytest.mark.nogpu
def test_gdn_layer_state_rejects_invalid_state_formats(state_format):
    state = _gdn_layer_state(FP32_STATE_FORMAT)
    with pytest.raises(ValueError, match = "state format"):
        state.set_state_format(state_format)
