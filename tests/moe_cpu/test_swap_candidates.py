"""
Choice of the swaps in a dynamic-placement sweep (BlockSparseMLP._split_sweep_candidates, run_pending_swap_sweeps):
experts are ranked by long-run and recent hits together, noise does not cause swaps, and the budget goes to the swaps
that gain the most in any layer.
"""

from types import SimpleNamespace

import pytest
import torch

import exllamav3.modules.block_sparse_mlp_cpu as bsc

pytestmark = pytest.mark.nogpu

E, FIRST = 16, 8


class Layer(bsc.BlockSparseMLP_CPU):
    def __init__(self, recent, long = None):
        self.num_experts, self.cpu_split_first, self.device, self.key = E, FIRST, None, "layer"
        self._split_map = torch.arange(E)
        self._split_hist = torch.tensor(recent, dtype = torch.float)
        self._split_long = torch.zeros(E) if long is None else torch.tensor(long, dtype = torch.float)
        self._split_folded = torch.zeros(E)
        self._swap_tick_count = 0
        self.swapped = []

    def _split_swap_experts(self, r_cold, r_hot, mp):
        mp[r_cold], mp[r_hot] = int(mp[r_hot]), int(mp[r_cold])
        self.swapped.append((r_cold, r_hot))
        return True


def pairs(layer):
    return [(c, h) for _, c, h in layer._split_sweep_candidates()]


def test_hot_worker_expert_replaces_coldest():
    recent = [100.0] * E
    recent[3], recent[12] = 10.0, 400.0
    assert pairs(Layer(recent)) == [(3, 12)]


def test_noise_is_left_alone():
    # 5 hits against 1 clears any ratio but not three standard deviations
    recent = [1.0] * FIRST + [5.0] * (E - FIRST)
    assert pairs(Layer(recent)) == []
    assert pairs(Layer([20.0 * r for r in recent])) != []


def test_no_hits():
    assert pairs(Layer([0.0] * E, [1.0] * E)) == []


def test_long_run_profile_outweighs_a_short_burst():
    # GPU expert 0 idles in this session but is busy in the long run; worker expert 12 the other way round
    long, recent = [1000.0] * E, [100.0] * E
    long[0], long[12] = 5000.0, 200.0
    recent[0], recent[12] = 20.0, 250.0
    assert pairs(Layer(recent)) == [(0, 12)]
    assert pairs(Layer(recent, long)) == []


def test_long_run_counts_take_each_hit_once():
    layer = Layer([64.0] * E)
    layer._split_sweep_candidates()
    layer._split_sweep_layer([])                    # halves the recent counts
    assert torch.equal(layer._split_hist, torch.full((E,), 32.0))
    layer._split_hist += 10.0
    layer._split_sweep_candidates()
    assert torch.allclose(layer._split_long, torch.full((E,), 64.0 * bsc._LONG_DECAY + 10.0))


def test_budget_goes_to_the_largest_gains(monkeypatch):
    monkeypatch.setenv("EXL3_MOE_CPU_SWAP_MAX", "2")
    layers = []
    for hot in (200.0, 900.0, 800.0):
        recent = [50.0] * E
        recent[0], recent[9] = 5.0, hot
        layers.append(Layer(recent))
    bsc.run_pending_swap_sweeps(SimpleNamespace(moe_cpu_swap_pending = True, moe_cpu_swap_modules = layers))
    assert [l.swapped for l in layers] == [[], [(0, 9)], [(0, 9)]]
    assert int(layers[1]._split_map[9]) == 0 and int(layers[1]._split_map[0]) == 9
    assert all(torch.allclose(l._split_hist[1], torch.tensor(25.0)) for l in layers)     # all layers decay
