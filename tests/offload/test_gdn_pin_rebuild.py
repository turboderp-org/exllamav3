"""
CPU-only regression tests for the GDN pinned-weight BC rebuild (the RAM-tier offload fix).

When a GDN module is placed in the RAM tier, sc_offload loads it on the compute device and then
calls pin_linears() to move the linear trellis to pinned host memory. Pinning swaps each child
linear's inner BC for a new one over the zero-copy alias; the composite GDN BC (and the sliced
qkvz bundle) that load_local built still pointed at the old, now-freed VRAM trellis. The GEMM
then read dangling memory -> "illegal memory access" on the first warmup kernel.

GDN must therefore rebuild its composite BC against the pinned linears after pinning (the same
contract MLP.pin_linears already honours), without re-allocating the recurrent pool the cache
already owns. These tests pin that contract without a GPU.
"""

import unittest.mock as mock

import pytest
import torch

from exllamav3.modules.module import Module
from exllamav3.modules.gated_delta_net import GatedDeltaNet

pytestmark = [pytest.mark.nogpu]


def _bare_gdn():
    """A GatedDeltaNet that passes isinstance without running __init__ (no load, no GPU)."""
    return GatedDeltaNet.__new__(GatedDeltaNet)


def test_gdn_overrides_pin_linears():
    # The regression: GDN used to inherit Module.pin_linears, which pinned the children but left
    # the composite GDN BC pointing at the old VRAM trellis. The override must exist.
    assert GatedDeltaNet.pin_linears is not Module.pin_linears


def test_gdn_pin_linears_rebuilds_bc_without_realloc():
    # pin_linears must pin the children (super), then rebuild the BC via load_local with
    # alloc_recurrent=False (the recurrent pool is already allocated; re-allocating it would
    # transiently double it and OOM a tight VRAM budget).
    gdn = _bare_gdn()
    gdn.device = torch.device("cuda", 0)
    gdn.modules = []          # nothing for super().pin_linears() to pin
    load_local = mock.Mock()
    gdn.load_local = load_local
    gdn.pin_linears()
    load_local.assert_called_once_with(torch.device("cuda", 0), alloc_recurrent = False)


def test_gdn_pin_linears_noop_off_device():
    # Not loaded (device None) or on CPU: pin the children but do not rebuild a BC.
    gdn = _bare_gdn()
    gdn.device = None
    gdn.modules = []
    load_local = mock.Mock()
    gdn.load_local = load_local
    gdn.pin_linears()
    load_local.assert_not_called()

    gdn2 = _bare_gdn()
    gdn2.device = torch.device("cpu")
    gdn2.modules = []
    load_local2 = mock.Mock()
    gdn2.load_local = load_local2
    gdn2.pin_linears()
    load_local2.assert_not_called()


def test_gdn_load_local_alloc_recurrent_guard():
    # load_local must allocate the recurrent pool when alloc_recurrent=True (initial load) and
    # skip it when False (the pin_linears rebuild). Exercised on CPU, where the BC-building
    # branches are inert (they require a non-cpu device).
    def gdn_with_state():
        gdn = _bare_gdn()
        gdn.num_k_heads = 4
        rl = mock.Mock()
        gdn.recurrent_layers = [rl]
        gdn.qkvz_proj = None
        gdn.ba_proj = None
        gdn.o_proj = None
        gdn.conv1d_weight = None
        gdn.conv1d_q_weight = None
        gdn.conv1d_weight_flat = None
        return gdn, rl

    gdn, rl = gdn_with_state()
    gdn.load_local(torch.device("cpu"), alloc_recurrent = True)
    rl.alloc.assert_called_once_with(torch.device("cpu"))
    rl.alloc.reset_mock()

    gdn, rl = gdn_with_state()
    gdn.load_local(torch.device("cpu"), alloc_recurrent = False)
    rl.alloc.assert_not_called()