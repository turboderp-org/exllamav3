"""
CPU-only regression tests for the MoE (BlockSparseMLP) pinned-weight rebuild (the RAM-tier
offload fix).

When a block-sparse MoE module is placed in the RAM tier, sc_offload loads it on the compute
device and then calls pin_linears() to move the expert linears' trellis to pinned host memory.
Pinning swaps each expert linear's inner handles; the fused expert machinery that load_local
built (the MultiLinear pointer tables, BC_BlockSparseMLP and its per-expert BC lists, the raw
trellis data_ptr tables) captured the original VRAM addresses and would keep reading freed
memory -> "illegal memory access" on the first forward.

BlockSparseMLP must therefore rebuild that machinery against the pinned linears after
pinning (the same contract MLP.pin_linears honours). The lazily built batched-reconstruct
state captures the bundles' pointers too, so it is dropped. These tests pin that contract
without a GPU.
"""

import unittest.mock as mock

import pytest
import torch

from exllamav3.modules.module import Module
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP

pytestmark = [pytest.mark.nogpu]


def _bare_moe():
    """A BlockSparseMLP that passes isinstance without running __init__ (no load, no GPU)."""
    return BlockSparseMLP.__new__(BlockSparseMLP)


def test_moe_overrides_pin_linears():
    # The regression: BlockSparseMLP used to inherit Module.pin_linears, which pinned the
    # expert linears but left the fused expert bundles pointing at the old VRAM trellis. The
    # override must exist.
    assert BlockSparseMLP.pin_linears is not Module.pin_linears


def test_moe_pin_linears_rebuilds_fused_machinery():
    # pin_linears must pin the children (super), then rebuild the fused machinery via
    # load_local + load_routing (against the pinned linears) and drop the lazily built
    # batched-reconstruct state (it captured the old bundles' pointers).
    moe = _bare_moe()
    moe.device = torch.device("cuda", 0)
    moe.modules = []          # nothing for super().pin_linears() to pin
    moe.batch_recon = "stale"
    load_local = mock.Mock()
    load_routing = mock.Mock()
    moe.load_local = load_local
    moe.load_routing = load_routing
    moe.pin_linears()
    load_local.assert_called_once_with()
    load_routing.assert_called_once_with()
    assert moe.batch_recon is None


def test_moe_pin_linears_noop_off_device():
    # Not loaded (device None) or on CPU: pin the children but do not rebuild the machinery
    # (and do not drop the batched-reconstruct state).
    moe = _bare_moe()
    moe.device = None
    moe.modules = []
    moe.batch_recon = "keep"
    load_local = mock.Mock()
    moe.load_local = load_local
    moe.pin_linears()
    load_local.assert_not_called()
    assert moe.batch_recon == "keep"

    moe2 = _bare_moe()
    moe2.device = torch.device("cpu")
    moe2.modules = []
    moe2.batch_recon = "keep"
    load_local2 = mock.Mock()
    moe2.load_local = load_local2
    moe2.pin_linears()
    load_local2.assert_not_called()
    assert moe2.batch_recon == "keep"