"""
Degenerate-parameter contracts of the sampler presets (generator/sampler/presets.py).

TopPSampler defines top_p == 0 as pure argmax; ComboSampler, the single class exposing the common sampling
settings, must guarantee the same token for the same value, as it already does for temperature == 0.0 and
top_k == 1. Invalid parameters raise ValueError naming the parameter (not a bare assert, which python -O
strips, and not a silent pass-through to the truncation steps).
"""

import pytest
import torch

from exllamav3.generator.sampler import (
    ArgmaxSampler,
    CategoricalSampler,
    ComboSampler,
    TopKSampler,
    TopPSampler,
)


def edge_logits(device) -> torch.Tensor:
    """Fixed-seed logits with -inf entries and tied maxima"""
    g = torch.Generator().manual_seed(1234)
    logits = torch.randn(4, 1000, generator = g)
    logits[:, ::7] = float("-inf")
    logits[1, 17] = logits[1, 500] = 9.0     # tied maxima, set after the masking
    logits[3, 42] = logits[3, 900] = 8.0
    return logits.to(device)


def sample(sampler, logits) -> list[int]:
    out = sampler.forward(logits)
    if isinstance(out, tuple):
        out = out[0]
    return out.reshape(-1).tolist()


@torch.inference_mode()
def test_greedy_presets_select_argmax(device):
    logits = edge_logits(device)
    ref = sample(ArgmaxSampler(), logits)
    assert len(ref) == logits.shape[0]
    cases = [
        ("combo_top_p_0", lambda: ComboSampler(top_p = 0)),
        ("combo_temp_0", lambda: ComboSampler(temperature = 0.0)),
        ("combo_top_k_1", lambda: ComboSampler(top_k = 1)),
        ("top_p_0", lambda: TopPSampler(top_p = 0)),
        ("top_k_1", lambda: TopKSampler(top_k = 1)),
        ("categorical_temp_0", lambda: CategoricalSampler(temperature = 0)),
    ]
    for name, make in cases:
        got = sample(make(), logits)
        assert got == ref, f"{name}: sampled {got}, argmax {ref}"


@torch.inference_mode()
def test_greedy_tokens_are_finite_and_in_vocab(device):
    logits = edge_logits(device)
    bsz, dim = logits.shape
    for s in (ArgmaxSampler(), ComboSampler(top_p = 0), TopPSampler(top_p = 0)):
        for r, t in enumerate(sample(s, logits)):
            assert 0 <= t < dim, f"row {r}: token {t} out of vocabulary range"
            assert torch.isfinite(logits[r, t]), f"row {r}: sampled -inf logit position {t}"


@torch.inference_mode()
def test_top_p_bounds_still_accepted(device):
    """top_p = 0 keeps its greedy meaning, top_p = 1.0 its no-truncation meaning"""
    logits = edge_logits(device)
    for s in (
        TopPSampler(top_p = 0),
        TopPSampler(top_p = 1.0),
        ComboSampler(top_p = 0),
        ComboSampler(top_p = 1.0),
    ):
        assert len(sample(s, logits)) == logits.shape[0]


@torch.inference_mode()
def test_combo_default_top_k_disabled_samples(device):
    """top_k = 0, the documented 'disabled' default, still constructs and samples"""
    s = ComboSampler()
    logits = edge_logits(device)
    ids = sample(s, logits)
    assert len(ids) == logits.shape[0]
    for r, t in enumerate(ids):
        assert 0 <= t < logits.shape[1]
        assert torch.isfinite(logits[r, t])


def test_rejects_invalid_top_k():
    for bad in (0, -3):
        with pytest.raises(ValueError, match = "top_k"):
            TopKSampler(top_k = bad)


def test_rejects_invalid_top_p():
    with pytest.raises(ValueError, match = "top_p"):
        TopPSampler(top_p = -0.1)
    with pytest.raises(ValueError, match = "top_p"):
        ComboSampler(top_p = -0.1)
