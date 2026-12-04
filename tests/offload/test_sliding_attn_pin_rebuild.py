"""
CPU-only regression tests for the SlidingAttention pinned-weight bundle rebuild (the RAM-tier
offload fix).

SlidingAttention is a standalone Module (not an Attention subclass): its load_local builds the
same fused q/kv/qg bundles (MultiLinear / SlicedMultiLinear) that Attention does, capturing the
child linears' original VRAM trellis addresses in their pointer tables. When the module is
placed in the RAM tier, pinning swaps each child linear's inner for a zero-copy alias over the
pinned host trellis; the old bundles would keep reading freed memory -> "illegal memory
access" on the first forward.

SlidingAttention must therefore rebuild its bundles against the pinned linears after pinning
(the same contract Attention.pin_linears honours), without re-allocating the window state pool
the cache already owns. These tests pin that contract without a GPU.
"""

import types
import unittest.mock as mock

import pytest
import torch

from exllamav3.modules.module import Module
from exllamav3.modules.sliding_attn import SlidingAttention

pytestmark = [pytest.mark.nogpu]


def _bare_sliding():
    """A SlidingAttention that passes isinstance without running __init__ (no load, no GPU)."""
    return SlidingAttention.__new__(SlidingAttention)


def test_sliding_overrides_pin_linears():
    # The regression: SlidingAttention used to inherit Module.pin_linears, which pinned the
    # children but left the fused q/kv/qg bundles pointing at the old VRAM trellis. The
    # override must exist.
    assert SlidingAttention.pin_linears is not Module.pin_linears


def test_sliding_pin_linears_rebuilds_bundles_without_realloc():
    # pin_linears must pin the children (super), then rebuild the bundles via load_local with
    # alloc_state=False (the window state pool is already allocated; re-allocating it would
    # transiently double it).
    sa = _bare_sliding()
    sa.device = torch.device("cuda", 0)
    sa.modules = []          # nothing for super().pin_linears() to pin
    load_local = mock.Mock()
    sa.load_local = load_local
    sa.pin_linears()
    load_local.assert_called_once_with(torch.device("cuda", 0), alloc_state = False)


def test_sliding_pin_linears_noop_off_device():
    # Not loaded (device None) or on CPU: pin the children but do not rebuild the bundles.
    sa = _bare_sliding()
    sa.device = None
    sa.modules = []
    load_local = mock.Mock()
    sa.load_local = load_local
    sa.pin_linears()
    load_local.assert_not_called()

    sa2 = _bare_sliding()
    sa2.device = torch.device("cpu")
    sa2.modules = []
    load_local2 = mock.Mock()
    sa2.load_local = load_local2
    sa2.pin_linears()
    load_local2.assert_not_called()


def _cpu_bare_sliding():
    """A SlidingAttention with just the attributes load_local touches on a cpu device."""
    sa = _bare_sliding()
    sa.num_kv_heads = 4
    sa.recurrent_layers = []
    sa.rope_settings = None
    sa.key_sinks = None
    sa.config = types.SimpleNamespace(infer_params = types.SimpleNamespace(no_reconstruct = False))
    sa.use_k_as_v = False
    sa.g_proj = None
    sa.q_norm = None
    return sa


def test_sliding_load_local_alloc_state_guard():
    # load_local must allocate the window state pool when alloc_state=True (initial load) and
    # skip it when False (the pin_linears rebuild). Exercised on CPU, where the bundle-building
    # branches are inert (they require a non-cpu device).
    rl = mock.Mock()
    sa = _cpu_bare_sliding()
    sa.recurrent_layers = [rl]
    sa.load_local(torch.device("cpu"), alloc_state = True)
    rl.alloc.assert_called_once_with(torch.device("cpu"))
    rl.alloc.reset_mock()

    sa2 = _cpu_bare_sliding()
    sa2.recurrent_layers = [rl]
    sa2.load_local(torch.device("cpu"), alloc_state = False)
    rl.alloc.assert_not_called()