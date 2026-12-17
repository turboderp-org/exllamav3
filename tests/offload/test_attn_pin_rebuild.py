"""
CPU-only regression tests for the Attention pinned-weight bundle rebuild (the RAM-tier
offload fix).

When an Attention module is placed in the RAM tier, sc_offload loads it on the compute device
and then calls pin_linears() to move the linear trellis to pinned host memory. Pinning swaps
each child linear's inner BC for a new one over the zero-copy alias; the fused q/kv/qg bundles
(SlicedMultiLinear / MultiLinear) that load_local built still held raw device addresses of the
old, now-freed VRAM trellis. The qkv GEMM then read dangling memory -> "illegal memory access"
on the first warmup kernel of the first RAM-tier Attention block whose freed segment had been
released (MLP.pin_linears and GatedDeltaNet.pin_linears already honour this contract).

Attention must therefore rebuild its bundles against the pinned linears after pinning, without
re-allocating the KV cache layers the cache already owns. These tests pin that contract
without a GPU.
"""

import types
import unittest.mock as mock

import pytest
import torch

from exllamav3.modules.module import Module
from exllamav3.modules.attn import Attention
from exllamav3.modules.multilinear import SlicedMultiLinear

pytestmark = [pytest.mark.nogpu]


def _bare_attn():
    """An Attention that passes isinstance without running __init__ (no load, no GPU)."""
    return Attention.__new__(Attention)


def test_attn_overrides_pin_linears():
    # The regression: Attention inherited Module.pin_linears, which pinned the children but left
    # the fused q/kv/qg bundle pointer tables pointing at the old VRAM trellis. The override
    # must exist.
    assert Attention.pin_linears is not Module.pin_linears


def test_attn_pin_linears_rebuilds_bundles_without_realloc():
    # pin_linears must pin the children (super), then rebuild the bundles via load_local with
    # alloc_cache=False (the KV cache is already allocated; re-allocating it would transiently
    # double it and OOM a tight VRAM budget).
    attn = _bare_attn()
    attn.device = torch.device("cuda", 0)
    attn.modules = []          # nothing for super().pin_linears() to pin
    load_local = mock.Mock()
    attn.load_local = load_local
    attn.pin_linears()
    load_local.assert_called_once_with(torch.device("cuda", 0), alloc_cache = False)


def test_attn_pin_linears_noop_off_device():
    # Not loaded (device None) or on CPU: pin the children but do not rebuild the bundles.
    attn = _bare_attn()
    attn.device = None
    attn.modules = []
    load_local = mock.Mock()
    attn.load_local = load_local
    attn.pin_linears()
    load_local.assert_not_called()

    attn2 = _bare_attn()
    attn2.device = torch.device("cpu")
    attn2.modules = []
    load_local2 = mock.Mock()
    attn2.load_local = load_local2
    attn2.pin_linears()
    load_local2.assert_not_called()


def _cpu_bare_attn():
    """An Attention with just the attributes load_local touches on a cpu device."""
    attn = _bare_attn()
    attn.num_kv_heads = 4
    attn.cache_layers = []
    attn.recurrent_layers = []
    attn.rope_settings = None
    attn.key_sinks = None
    attn.config = types.SimpleNamespace(infer_params = types.SimpleNamespace(no_reconstruct = False))
    attn.use_k_as_v = False
    attn.g_proj = None
    attn.interleaved_gate = False
    attn.q_norm = None
    return attn


def test_attn_load_local_alloc_cache_guard():
    # load_local must allocate the cache layers (and the conv-tail state pool) when
    # alloc_cache=True (initial load) and skip them when False (the pin_linears rebuild).
    # Exercised on CPU, where the bundle-building branches are inert (they require a non-cpu
    # device).
    cl = mock.Mock()
    rl = mock.Mock()
    attn = _cpu_bare_attn()
    attn.cache_layers = [cl]
    attn.recurrent_layers = [rl]
    attn.load_local(torch.device("cpu"), alloc_cache = True)
    cl.alloc.assert_called_once_with(torch.device("cpu"))
    rl.alloc.assert_called_once_with(torch.device("cpu"))
    cl.alloc.reset_mock()
    rl.alloc.reset_mock()

    attn2 = _cpu_bare_attn()
    attn2.cache_layers = [cl]
    attn2.recurrent_layers = [rl]
    attn2.load_local(torch.device("cpu"), alloc_cache = False)
    cl.alloc.assert_not_called()
    rl.alloc.assert_not_called()


class _FakeInner:
    def __init__(self, in_features: int, out_features: int, K: int):
        self.in_features = in_features
        self.out_features = out_features
        self.K = K
        self.mcg = 8
        self.mul1 = 0
        self.bias = None
        self.trellis = torch.zeros(in_features // 16, out_features // 16, 16 * K, dtype = torch.int16)
        self.suh = torch.zeros(16, dtype = torch.float)
        self.svh = torch.zeros(out_features, dtype = torch.float)


class _FakeLinear:
    quant_type = "exl3"
    softcap = False
    post_scale = 1.0
    def __init__(self, in_features: int, out_features: int, K: int):
        self.in_features = in_features
        self.out_features = out_features
        self.inner = _FakeInner(in_features, out_features, K)


def test_sliced_bundle_pointers_stale_after_pin_and_rebuilt_after_rebuild():
    # Mechanism check: SlicedMultiLinear captures raw trellis data_ptrs at construction. When
    # pinning swaps inner.trellis for a zero-copy alias, the existing table still names the old
    # (freed) storage; rebuilding the bundle (as load_local does) re-derives the alias pointers.
    q = _FakeLinear(512, 256, 4)
    k = _FakeLinear(512, 256, 4)
    bundle = SlicedMultiLinear(torch.device("cpu"), [q, k])
    assert bundle.ptrs_trellis.tolist() == [
        q.inner.trellis.data_ptr(), k.inner.trellis.data_ptr()]

    # Simulate pin_linears: swap each trellis for a fresh alias tensor (the old one would be
    # freed; keep a reference so the allocator cannot hand back the same address).
    old = [q.inner.trellis, k.inner.trellis]
    q.inner.trellis = torch.zeros_like(old[0])
    k.inner.trellis = torch.zeros_like(old[1])

    # The pre-pin table now names freed memory: exactly the use-after-move the IMA came from.
    assert bundle.ptrs_trellis.tolist() != [
        q.inner.trellis.data_ptr(), k.inner.trellis.data_ptr()]

    # The load_local rebuild re-derives the pointers from the (pinned) linears.
    rebuilt = SlicedMultiLinear(torch.device("cpu"), [q, k])
    assert rebuilt.ptrs_trellis.tolist() == [
        q.inner.trellis.data_ptr(), k.inner.trellis.data_ptr()]