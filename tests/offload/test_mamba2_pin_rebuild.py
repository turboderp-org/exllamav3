"""
CPU-only regression tests for the Mamba2 pinned-weight BC rebuild (the RAM-tier offload fix).

When a Mamba2 module is placed in the RAM tier, sc_offload loads it on the compute device and
then calls pin_linears() to move the linear trellis to pinned host memory. Pinning swaps the
in_proj / o_proj inner BC for a new one over the zero-copy alias; the BC_Mamba2 that load_local
built still held the old, now-freed VRAM BC objects. The scan GEMM then read dangling memory
-> "illegal memory access" on the first forward.

Mamba2 must therefore rebuild its BC against the pinned linears after pinning (the same
contract GatedDeltaNet.pin_linears honours), without re-allocating the recurrent pool the
cache already owns. These tests pin that contract without a GPU.
"""

import unittest.mock as mock

import pytest
import torch

from exllamav3.modules.module import Module
from exllamav3.modules.mamba2 import Mamba2

pytestmark = [pytest.mark.nogpu]


def _bare_mamba2():
    """A Mamba2 that passes isinstance without running __init__ (no load, no GPU)."""
    return Mamba2.__new__(Mamba2)


def test_mamba2_overrides_pin_linears():
    # The regression: Mamba2 used to inherit Module.pin_linears, which pinned the children but
    # left BC_Mamba2 holding the old VRAM BC objects. The override must exist.
    assert Mamba2.pin_linears is not Module.pin_linears


def test_mamba2_pin_linears_rebuilds_bc_without_realloc():
    # pin_linears must pin the children (super), then rebuild the BC via load_local with
    # alloc_recurrent=False (the state pool is already allocated; re-allocating it would
    # transiently double it and OOM a tight VRAM budget).
    m = _bare_mamba2()
    m.device = torch.device("cuda", 0)
    m.modules = []          # nothing for super().pin_linears() to pin
    load_local = mock.Mock()
    m.load_local = load_local
    m.pin_linears()
    load_local.assert_called_once_with(torch.device("cuda", 0), alloc_recurrent = False)


def test_mamba2_pin_linears_noop_off_device():
    # Not loaded (device None) or on CPU: pin the children but do not rebuild the BC.
    m = _bare_mamba2()
    m.device = None
    m.modules = []
    load_local = mock.Mock()
    m.load_local = load_local
    m.pin_linears()
    load_local.assert_not_called()

    m2 = _bare_mamba2()
    m2.device = torch.device("cpu")
    m2.modules = []
    load_local2 = mock.Mock()
    m2.load_local = load_local2
    m2.pin_linears()
    load_local2.assert_not_called()


def test_mamba2_load_local_alloc_recurrent_guard():
    # load_local must allocate the recurrent pool when alloc_recurrent=True (initial load) and
    # skip it when False (the pin_linears rebuild). Exercised on CPU, where the BC-building
    # branch is inert (it requires a non-cpu device).
    def mamba2_with_state():
        m = _bare_mamba2()
        m.num_k_heads = 4
        m.num_v_heads = 1
        m.recurrent_layers = [mock.Mock()]
        m.fdim_qkv = 8
        m.conv_kernel_size = 4
        return m, m.recurrent_layers[0]

    m, rl = mamba2_with_state()
    m.load_local(torch.device("cpu"), alloc_recurrent = True)
    rl.alloc.assert_called_once_with(torch.device("cpu"))
    rl.alloc.reset_mock()

    m, rl = mamba2_with_state()
    m.load_local(torch.device("cpu"), alloc_recurrent = False)
    rl.alloc.assert_not_called()