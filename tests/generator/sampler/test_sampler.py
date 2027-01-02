"""
Sampler stack (CustomSampler steps, presets, and the fused logit-space kernels they collapse to).

Deterministic steps are checked against hand-computed logits/probabilities (case table), DRY against a
brute-force oracle following llama.cpp's llama_sampler_dry_apply, and the stochastic samplers (top-K, top-P,
min-P, categorical, XTC) by a chi-square comparison of a sample histogram with the exact truncated
distribution computed in torch. The collapse of eligible stacks to SS_Fused is pinned so the statistical
tests cannot silently fall back to the eager path, and the fused and eager paths must draw identical tokens
for the same seed.
"""

import math
import random

import numpy as np
import pytest
import torch

import exllamav3.generator.sampler.custom as sampler_custom
from exllamav3 import TopKSampler, TopPSampler
from exllamav3.generator.sampler.custom import (
    CustomSampler,
    SS_AdaptiveP,
    SS_Argmax,
    SS_BanTokens,
    SS_DRY,
    SS_Fused,
    SS_LogitBias,
    SS_MinP,
    SS_Normalize,
    SS_PresFreqP,
    SS_RepP,
    SS_Sample,
    SS_Sample_mn,
    SS_Sort,
    SS_Temperature,
    SS_TopK,
    SS_TopNSigma,
    SS_TopP,
    SS_XTC,
)
from exllamav3.generator.sampler.presets import (
    AdaptivePSampler,
    ArgmaxSampler,
    CategoricalSampler,
    ComboSampler,
    DefaultSampler,
)

DIMS = [
    (1, 16),
    (9, 16),
    (1, 32768),
    (2, 128256),
    (1, 256000),
]
DIM_IDS = [f"{b}x{v}" for b, v in DIMS]

ni = -float("inf")

custom_test_cases = [
    {
        "name": "presfreq_p 1",
        "sampler": CustomSampler([
            SS_PresFreqP(0.5, 0.5),
            SS_Sample_mn()
        ]),
        "input": [[2] * 256000],
        "input_seq": [[0, 1000, 20000, 200000, 1000]],
        "expect_logits": [[1] + [2] * 999 + [0.5] + [2] * 18999 + [1] + [2] * 179999 + [1] + [2] * 55999],
    },
    {
        "name": "presfreq_p 2",
        "sampler": CustomSampler([
            SS_PresFreqP(1, 1),
            SS_Sample_mn()
        ]),
        "input": [[10, 10, 10, 10, 10, 10, 10, 10, 10, 10]],
        "input_seq": [[0, 0, 0, 1, 1, 1, 1, 1, 1, 9]],
        "expect_logits": [[6, 3, 10, 10, 10, 10, 10, 10, 10, 8]],
    },
    {
        "name": "presfreq_p 3",
        "sampler": CustomSampler([
            SS_PresFreqP(1, 0, 4, 4),
            SS_Sample_mn()
        ]),
        "input": [[2, 2, 2, 2, 2, 2, 2, 2, 2, 2]],
        "input_seq": [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]],
        "expect_logits": [[2, 2, 2, 1.75, 1.5, 1.25, 1, 1, 1, 1]],
    },
    {
        # OAI/vLLM semantics: negative penalties reward reuse (presence used to be silently dropped)
        "name": "presfreq_p negative presence",
        "sampler": CustomSampler([
            SS_PresFreqP(-1, 0),
            SS_Sample_mn()
        ]),
        "input": [[10, 10, 10, 10, 10, 10, 10, 10, 10, 10]],
        "input_seq": [[0, 0, 0, 1, 1, 1, 1, 1, 1, 9]],
        "expect_logits": [[11, 11, 10, 10, 10, 10, 10, 10, 10, 11]],
    },
    {
        "name": "presfreq_p negative frequency",
        "sampler": CustomSampler([
            SS_PresFreqP(0, -1),
            SS_Sample_mn()
        ]),
        "input": [[10, 10, 10, 10, 10, 10, 10, 10, 10, 10]],
        "input_seq": [[0, 0, 0, 1, 1, 1, 1, 1, 1, 9]],
        "expect_logits": [[13, 16, 10, 10, 10, 10, 10, 10, 10, 11]],
    },
    {
        "name": "presfreq_p negative presence with decay",
        "sampler": CustomSampler([
            SS_PresFreqP(-1, 0, 4, 4),
            SS_Sample_mn()
        ]),
        "input": [[2, 2, 2, 2, 2, 2, 2, 2, 2, 2]],
        "input_seq": [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]],
        "expect_logits": [[2, 2, 2, 2.25, 2.5, 2.75, 3, 3, 3, 3]],
    },
    {
        "name": "rep_p 1",
        "sampler": CustomSampler([
            SS_RepP(2),
            SS_Sample_mn()
        ]),
        "input": [[2] * 256000],
        "input_seq": [[0, 1000, 20000, 200000]],
        "expect_logits": [[1] + [2] * 999 + [1] + [2] * 18999 + [1] + [2] * 179999 + [1] + [2] * 55999],
    },
    {
        "name": "rep_p 2",
        "sampler": CustomSampler([
            SS_RepP(2, 4, 4),
            SS_Sample_mn()
        ]),
        "input": [[2, 2, 2, 2, 2, 2, 2, 2, 2, 2]],
        "input_seq": [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]],
        "expect_logits": [[2, 2, 2, 1.75, 1.5, 1.25, 1, 1, 1, 1]],
    },
    {
        "name": "rep_p 3",
        "sampler": CustomSampler([
            SS_RepP(2),
            SS_Sample_mn()
        ]),
        "input": [[2, 2, -2, 2, 2, 2]],
        "input_seq": [[1, 2, 3]],
        "expect_logits": [[2, 1, -4, 1, 2, 2]],
    },
    {
        "name": "temp, top_p, sample",
        "sampler": CustomSampler([
            SS_Temperature(0.75),
            SS_TopP(0.95),
            SS_Sample_mn()
        ]),
        "input": [[5, 3, 2.5, 1, 4, 2, 1.5]],
        "expect_indices": [[0, 4, 1, 2, 5, 6, 3]],
        "expect_probs": [[0.75014, 0.19774, 0.05212, 0, 0, 0, 0]],
    },
    {
        "name": "min_p, sample",
        "sampler": CustomSampler([
            SS_MinP(0.16),
            SS_Sample_mn()
        ]),
        "input": [[3, 3.5, 4, 4.5, 5, 5.5]] * 2,
        "expect_probs": [[0, 0, 0.10154, 0.16741, 0.27600, 0.45505]] * 2,
    },
    {
        # mean 1, population std sqrt(2) = 1.4142: cutoff 3 - 1.8385 = 1.1615 (sample std 1.5811 would keep 1)
        "name": "top_n_sigma, sample",
        "sampler": CustomSampler([
            SS_TopNSigma(1.3),
            SS_Sample_mn()
        ]),
        "input": [[3, 2, 1, 0, -1]],
        "expect_logits": [[3, 2, ni, ni, ni]],
    },
    {
        # Row 0: mean 0.8, std 1.6, cutoff 4 - 1.6 = 2.4. Row 1: mean 1, std sqrt(2), cutoff 1.5858
        "name": "top_n_sigma, batch",
        "sampler": CustomSampler([
            SS_TopNSigma(1.0),
            SS_Sample_mn()
        ]),
        "input": [[4, 0, 0, 0, 0], [3, 2, 1, 0, -1]],
        "expect_logits": [[4, ni, ni, ni, ni], [3, 2, ni, ni, ni]],
    },
    {
        # Banned tokens are left out of the statistics: mean 1.5, std sqrt(1.25), cutoff 3 - 1.6771 = 1.3229
        "name": "top_n_sigma, after ban_tokens",
        "sampler": CustomSampler([
            SS_BanTokens([4]),
            SS_TopNSigma(1.5),
            SS_Sample_mn()
        ]),
        "input": [[3, 2, 1, 0, -1]],
        "expect_logits": [[3, 2, ni, ni, ni]],
    },
    {
        # Statistics and cutoff do not depend on the order of the sorted logits
        "name": "sort, top_n_sigma, sample",
        "sampler": CustomSampler([
            SS_Sort(),
            SS_TopNSigma(1.5),
            SS_Sample_mn()
        ]),
        "input": [[1, 3, 0, 2, -1]],
        "expect_indices": [[1, 3, 0, 2, 4]],
        "expect_logits": [[3, 2, 1, ni, ni]],
    },
    {
        # The kept set does not depend on temperature (T > 0)
        "name": "top_n_sigma, temperature",
        "sampler": CustomSampler([
            SS_Temperature(0.5),
            SS_TopNSigma(1.5),
            SS_Sample_mn()
        ]),
        "input": [[3, 2, 1, 0, -1]],
        "expect_logits": [[6, 4, 2, ni, ni]],
    },
    {
        # Zero variance (all equal finite logits) keeps all finite tokens; padded -inf stays -inf
        "name": "top_n_sigma, zero variance",
        "sampler": CustomSampler([
            SS_TopNSigma(1.0),
            SS_Sample_mn()
        ]),
        "input": [[2, 2, 2, ni, ni]],
        "expect_logits": [[2, 2, 2, ni, ni]],
    },
    {
        "name": "sort, min_p, sample",
        "sampler": CustomSampler([
            SS_Sort(),
            SS_MinP(0.16),
            SS_Sample_mn()
        ]),
        "input": [[3, 3.5, 4, 4.5, 5, 5.5]] * 2,
        "expect_indices": [[5, 4, 3, 2, 1, 0]] * 2,
        "expect_probs": [[0.45505, 0.27600, 0.16741, 0.10154, 0, 0]] * 2,
    },
    {
        "name": "top_k",
        "sampler": CustomSampler([
            SS_TopK(5),
        ]),
        "input": [[3.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9]] * 3,
        "expect_logits": [[3.0, 2.9, 2.8, 2.7, 2.6]] * 3,
        "expect_indices": [[0, 9, 8, 7, 6]] * 3,
    },
    {
        "name": "ban_tokens",
        "sampler": CustomSampler([
            SS_BanTokens([1, 3])
        ]),
        "input": [[1.0, 2.0, 3.0, 4.0, 5.0]] * 2,
        "expect_logits": [[1.0, ni, 3.0, ni, 5.0]] * 2,
    },
    {
        "name": "ban_tokens, sorted",
        "sampler": CustomSampler([
            SS_Sort(),
            SS_BanTokens([0, 2])
        ]),
        "input": [[5.0, 3.0, 4.0, 1.0]],
        "expect_indices": [[0, 2, 1, 3]],
        "expect_logits": [[ni, ni, 3.0, 1.0]],
    },
    {
        "name": "ban_tokens, after temperature",
        "sampler": CustomSampler([
            SS_Temperature(2.0),
            SS_BanTokens([1])
        ]),
        "input": [[2.0, 4.0, 6.0, 8.0]],
        "expect_logits": [[1.0, ni, 3.0, 4.0]],
    },
    {
        "name": "ban_tokens, normalized",
        "sampler": CustomSampler([
            SS_Normalize(),
            SS_BanTokens([0])
        ]),
        "input": [[2.0, 1.0, 0.0, -1.0]],
        "expect_probs": [[0.0, 0.236883, 0.087144, 0.032059]],
    },
    {
        # Token IDs past the end of the vocabulary are ignored
        "name": "ban_tokens, normalized and sorted",
        "sampler": CustomSampler([
            SS_Normalize(),
            SS_Sort(),
            SS_BanTokens([1, 999])
        ]),
        "input": [[2.0, 1.0, 0.0, -1.0]],
        "expect_indices": [[0, 1, 2, 3]],
        "expect_probs": [[0.643914, 0.0, 0.087144, 0.032059]],
    },
    {
        # Two tokens over the threshold, so only the more likely one is excluded
        "name": "xtc",
        "sampler": CustomSampler([
            SS_XTC(1.0, 0.1)
        ]),
        "input": [[2.0, 1.0, 0.0, -1.0]] * 2,
        "expect_probs": [[0.0, 0.236883, 0.087144, 0.032059]] * 2,
    },
    {
        # Only one token over the threshold, leaving nothing to choose between
        "name": "xtc, single candidate",
        "sampler": CustomSampler([
            SS_XTC(1.0, 0.3)
        ]),
        "input": [[2.0, 1.0, 0.0, -1.0]],
        "expect_probs": [[0.643914, 0.236883, 0.087144, 0.032059]],
    },
    {
        # Three tokens over the threshold, of which the two more likely are excluded
        "name": "xtc, unprotected",
        "sampler": CustomSampler([
            SS_XTC(1.0, 0.1)
        ]),
        "input": [[2.0, 1.0, 0.5, -1.0]],
        "expect_probs": [[0.0, 0.0, 0.135989, 0.030343]],
    },
    {
        # Same distribution with the least likely of the three protected, so it neither is excluded
        # nor counts as the one to keep, and the token above it survives in its place
        "name": "xtc, protected token",
        "sampler": CustomSampler([
            SS_XTC(1.0, 0.1, protected_token_ids = [2])
        ]),
        "input": [[2.0, 1.0, 0.5, -1.0]],
        "expect_probs": [[0.0, 0.224208, 0.135989, 0.030343]],
    },
    {
        # Reweighting for a probability below 1, leaving the result unnormalized
        "name": "xtc, partial probability",
        "sampler": CustomSampler([
            SS_XTC(0.5, 0.1)
        ]),
        "input": [[2.0, 1.0, 0.0, -1.0]],
        "expect_probs": [[0.169081, 0.236883, 0.087144, 0.032059]],
    },
    {
        # logit_bias adds a per-token value to the logits; out-of-range IDs are ignored and the
        # two batch rows share the same bias vector
        "name": "logit_bias",
        "sampler": CustomSampler([
            SS_LogitBias({1: 5.0, 3: -2.0, 100: 9.0}),
            SS_Sample_mn()
        ]),
        "input": [[1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0]],
        "expect_logits": [[1.0, 6.0, 1.0, -1.0, 1.0], [0.0, 5.0, 0.0, -2.0, 0.0]],
    },
    {
        # logit_bias with -inf bans a token, matching a hard mask
        "name": "logit_bias ban",
        "sampler": CustomSampler([
            SS_LogitBias({2: -float("inf")})
        ]),
        "input": [[1.0, 2.0, 3.0, 4.0]],
        "expect_logits": [[1.0, 2.0, ni, 4.0]],
    },
    {
        # logit_bias after another logits step exercises the SS.LOGITS branch; zero and
        # non-finite bias values are dropped, so token 0 (nan) and token 3 (0.0) are unchanged
        "name": "logit_bias, after ban_tokens",
        "sampler": CustomSampler([
            SS_BanTokens([2]),
            SS_LogitBias({0: float("nan"), 1: 4.0, 3: float("inf")})
        ]),
        "input": [[1.0, 1.0, 1.0, 1.0]],
        # nan and +inf biases are dropped (tokens 0 and 3 unchanged); 4.0 adds to token 1
        "expect_logits": [[1.0, 5.0, ni, 1.0]],
    },
    {
        # DRY: the context suffix [1, 2, 3] repeats earlier, so token 1, which would extend that
        # repeat to length 4, is penalized by multiplier * base ** (3 - allowed_length) = 1.75
        "name": "dry",
        "sampler": CustomSampler([
            SS_DRY(1.0, 1.75, 2, 0, []),
            SS_Sample_mn()
        ]),
        "input": [[2] * 8],
        "input_seq": [[0, 1, 2, 3, 1, 2, 3]],
        "expect_logits": [[2, 0.25, 2, 2, 2, 2, 2, 2]],
    },
    {
        # A repeat no longer than allowed_length is not penalized
        "name": "dry, allowed length",
        "sampler": CustomSampler([
            SS_DRY(1.0, 1.75, 4, 0, []),
            SS_Sample_mn()
        ]),
        "input": [[2] * 8],
        "input_seq": [[0, 1, 2, 3, 1, 2, 3]],
        "expect_logits": [[2] * 8],
    },
    {
        # dry_range bounds the window: the earlier occurrence of [1, 2, 3] falls outside the
        # last 4 tokens
        "name": "dry, range",
        "sampler": CustomSampler([
            SS_DRY(1.0, 1.75, 2, 4, []),
            SS_Sample_mn()
        ]),
        "input": [[2] * 8],
        "input_seq": [[1, 2, 3, 1, 2, 3]],
        "expect_logits": [[2] * 8],
    },
    {
        # Same context without the range cap
        "name": "dry, full range",
        "sampler": CustomSampler([
            SS_DRY(1.0, 1.75, 2, 0, []),
            SS_Sample_mn()
        ]),
        "input": [[2] * 8],
        "input_seq": [[1, 2, 3, 1, 2, 3]],
        "expect_logits": [[2, 0.25, 2, 2, 2, 2, 2, 2]],
    },
    {
        # A sequence breaker (9) caps the match at its distance from the end of the context:
        # the full repeat of [1, 2, 9, 3] has length 4, but rep_limit is 1, so the exponent is
        # 1 - allowed_length = 0 and token 1 is penalized by the bare multiplier, not by
        # multiplier * base ** 3
        "name": "dry, breaker caps match",
        "sampler": CustomSampler([
            SS_DRY(0.5, 2.0, 1, 0, [9]),
            SS_Sample_mn()
        ]),
        "input": [[2] * 10],
        "input_seq": [[1, 2, 9, 3, 1, 2, 9, 3]],
        "expect_logits": [[2, 1.5, 2, 2, 2, 2, 2, 2, 2, 2]],
    },
    {
        # A breaker token (9) is never penalized, even where it would extend a repeat
        "name": "dry, breaker not penalized",
        "sampler": CustomSampler([
            SS_DRY(1.0, 1.75, 2, 0, [9]),
            SS_Sample_mn()
        ]),
        "input": [[2] * 10],
        "input_seq": [[1, 2, 9, 1, 2]],
        "expect_logits": [[2] * 10],
    },
    {
        # Control for the case above: without breakers the same context penalizes token 9
        "name": "dry, no breakers control",
        "sampler": CustomSampler([
            SS_DRY(1.0, 1.75, 2, 0, []),
            SS_Sample_mn()
        ]),
        "input": [[2] * 10],
        "input_seq": [[1, 2, 9, 1, 2]],
        "expect_logits": [[2, 2, 2, 2, 2, 2, 2, 2, 2, 1]],
    },
    {
        # Two rows with independent histories; the second row's run of token 4 gives the
        # longest match 6 and penalty base ** (6 - 2)
        "name": "dry, batch",
        "sampler": CustomSampler([
            SS_DRY(1.0, 1.75, 2, 0, []),
            SS_Sample_mn()
        ]),
        "input": [[2] * 8] * 2,
        "input_seq": [[0, 1, 2, 3, 1, 2, 3], [4, 4, 4, 4, 4, 4, 4]],
        "expect_logits": [[2, 0.25, 2, 2, 2, 2, 2, 2], [2, 2, 2, 2, -7.37890625, 2, 2, 2]],
    },
    {
        # The exponent clamp: llama.cpp computes FLOAT_MAX_LOG / log(base) in float32, which
        # for base = 2.0 is exactly 128, so the penalty is 2 ** 128 and saturates the float32
        # logit to -inf. A float64 clamp would land on 127 and a finite logit
        "name": "dry, exponent clamp",
        "sampler": CustomSampler([
            SS_DRY(1.0, 2.0, 2, 0, []),
            SS_Sample_mn()
        ]),
        "input": [[2] * 8],
        "input_seq": [[3] * 200],
        "expect_logits": [[2, 2, 2, ni, 2, 2, 2, 2]],
    },
    {
        # DRY after another logits step exercises the SS.LOGITS branch
        "name": "dry, after ban_tokens",
        "sampler": CustomSampler([
            SS_BanTokens([0]),
            SS_DRY(1.0, 1.75, 2, 0, []),
            SS_Sample_mn()
        ]),
        "input": [[2] * 8],
        "input_seq": [[1, 2, 3, 1, 2, 3]],
        "expect_logits": [[ni, 0.25, 2, 2, 2, 2, 2, 2]],
    },
]


# Helpers

@pytest.fixture
def set_fused(monkeypatch):
    """set_fused(enabled): switch the fused-sampler collapse for samplers built afterwards (the
    EXL3_FUSED_SAMPLER default), restored after the test"""
    def set_(enabled: bool):
        monkeypatch.setattr(sampler_custom, "fused_sampler_enable", enabled)
    return set_


def fused_mode(sampler):
    fs = [s for s in sampler.steps if isinstance(s, SS_Fused)]
    return fs[0].mode if fs else None


def rand_logits(dim, device):
    torch.manual_seed(0)
    random.seed(0)
    return torch.randn(dim, dtype = torch.half, device = device) * 2


def sample_histogram(sampler, logits, num_samples):
    """Empirical (bsz, vocab) distribution of num_samples draws of sampler.forward(logits)"""
    samples = torch.stack([sampler.forward(logits) for _ in range(num_samples)], dim = -1)
    vocab = logits.shape[-1]
    histogram = torch.stack([torch.bincount(row, minlength = vocab) for row in samples]).float()
    return histogram / num_samples


def chi_square(histogram, true_dist, min_p = 0.00001):
    """Largest per-row chi-square statistic of an empirical distribution against the true one"""
    observed = histogram.clamp(min = min_p)
    expected = true_dist.clamp(min = min_p)
    chisq = ((observed - expected).square() / expected).sum(dim = -1, keepdim = True)
    return chisq.max().item()


def chi_square_bound(probs_ref, num_samples):
    # The chi-square statistic grows with the number of unclamped cells (~k_eff / n even for a perfect
    # sampler), so the bound scales with the effective support
    k_eff = (probs_ref > 1e-5).sum(dim = -1).max().item()
    return max(0.01, 3.0 * k_eff / num_samples)


# Deterministic steps

@pytest.mark.parametrize("case", custom_test_cases, ids = [c["name"] for c in custom_test_cases])
@torch.inference_mode()
def test_cases(case: dict, device):
    sampler = case["sampler"]
    inputs = torch.tensor(case["input"], dtype = torch.float, device = device)
    sequence_ids = torch.tensor(case["input_seq"], dtype = torch.long, device = "cpu", pin_memory = True) \
        if "input_seq" in case else None
    state = sampler.forward(
        inputs,
        rand_u32 = 0,
        return_state = True,
        sequence_ids = sequence_ids
    )

    if "expect_probs" in case:
        expect_probs = torch.tensor(case["expect_probs"], dtype = torch.float, device = device)
        torch.testing.assert_close(state.probs[:, :expect_probs.shape[-1]], expect_probs)

    if "expect_indices" in case:
        expect_indices = torch.tensor(case["expect_indices"], dtype = torch.long, device = device)
        torch.testing.assert_close(state.indices[:, :expect_indices.shape[-1]], expect_indices)

    if "expect_logits" in case:
        expect_logits = torch.tensor(case["expect_logits"], dtype = torch.float, device = device)
        torch.testing.assert_close(state.logits[:, :expect_logits.shape[-1]], expect_logits)

    if "expect_sample" in case:
        expect_sample = torch.tensor(case["expect_sample"], dtype = torch.float, device = device)
        torch.testing.assert_close(state.sample, expect_sample)


# Statistical tests

TOPK_CASES = [(dim, k) for dim in DIMS for k in (1, 24, 8, 32, 50) if k <= dim[-1]]


@pytest.mark.parametrize("dim, k", TOPK_CASES, ids = [f"{b}x{v}-k{k}" for (b, v), k in TOPK_CASES])
@torch.inference_mode()
def test_topk(dim: tuple, k, device):
    temperature = 0.8
    logits = rand_logits(dim, device)

    # Reference. Tokens tied exactly at the k-th value are excluded from the comparison: the
    # fused sampler keeps all ties, torch.topk (and the eager sort path) truncates them in
    # arbitrary sort order, and both are valid for indistinguishable tokens
    logits_ref = logits.float() / temperature
    probs_ref = torch.softmax(logits_ref, dim = -1)
    topk_values, topk_indices = torch.topk(probs_ref, k, dim = -1)
    tie_mask = probs_ref == topk_values[..., -1:]
    mask = probs_ref >= topk_values[..., -1:]
    probs_ref = probs_ref.masked_fill(~mask, 0)
    probs_ref /= probs_ref.sum(dim = -1, keepdim = True)

    sampler = TopKSampler(top_k = k, temperature = temperature)
    histogram = sample_histogram(sampler, logits, min(dim[-1] * 200, 10000))

    probs_ref = torch.where(tie_mask, histogram, probs_ref)
    assert chi_square(histogram, probs_ref) < 0.01


@pytest.mark.parametrize("dim", DIMS, ids = DIM_IDS)
@pytest.mark.parametrize("p", [0.1, 0.45, 0.50])
@torch.inference_mode()
def test_topp(dim: tuple, p, device):
    temperature = 0.6
    logits = rand_logits(dim, device)

    # Reference. When the prefix ends inside a group of exact ties, the fused sampler keeps the whole
    # group at the weight of the ties the prefix reaches, spread evenly, where the eager sort path
    # keeps those ties in arbitrary sort order; both are valid for indistinguishable tokens
    logits_ref = logits.float() / temperature
    probs_ref = torch.softmax(logits_ref, dim = -1)
    sorted_values, sorted_indices = torch.sort(probs_ref, descending = True, dim = 1)
    cumsum = sorted_values.cumsum(dim = -1)
    mask = (cumsum - sorted_values) < p
    mask[:, 0] = True
    last = sorted_values.gather(1, mask.sum(dim = -1, keepdim = True) - 1)
    group = sorted_values == last
    share = (group & mask).sum(dim = -1, keepdim = True) / group.sum(dim = -1, keepdim = True)
    sorted_values = torch.where(group, last * share, sorted_values * mask)
    probs_ref.scatter_(1, sorted_indices, sorted_values)
    probs_ref /= probs_ref.sum(dim = -1, keepdim = True)

    sampler = TopPSampler(top_p = p, temperature = temperature)
    histogram = sample_histogram(sampler, logits, min(dim[-1] * 200, 20000))
    assert chi_square(histogram, probs_ref) < 0.02


# The statistical tests above and below are only meaningful if the chains they build actually
# collapse to the fused kernel path; pin the collapse here so a matcher regression can't
# silently divert everything to the eager path and make them vacuous. Reference nodes
# (SS_Sample_mn) and non-canonical stacks must keep using the step-by-step path.

@pytest.mark.nogpu
def test_fused_collapse(set_fused):
    set_fused(True)
    assert fused_mode(TopKSampler(1, 0.8)) == SS_Fused.MODE_GREEDY
    assert fused_mode(CustomSampler([SS_Argmax()])) == SS_Fused.MODE_GREEDY
    assert fused_mode(CategoricalSampler(0.7)) == SS_Fused.MODE_SAMPLE
    assert fused_mode(DefaultSampler()) == SS_Fused.MODE_SAMPLE_MINP
    assert fused_mode(CustomSampler([SS_Temperature(0.8), SS_MinP(0.1), SS_Sample()])) == SS_Fused.MODE_SAMPLE_MINP
    assert fused_mode(TopKSampler(50, 0.8)) == SS_Fused.MODE_SAMPLE_FILTERS
    assert fused_mode(TopPSampler(0.9, 0.8)) == SS_Fused.MODE_SAMPLE_FILTERS
    assert fused_mode(TopPSampler(0.9, 0.8, temperature_last = True)) == SS_Fused.MODE_SAMPLE_FILTERS
    assert fused_mode(ComboSampler(temperature = 0.8, min_p = 0.05, top_k = 50, top_p = 0.9)) == SS_Fused.MODE_SAMPLE_FILTERS
    # Top-n-sigma collapses into MODE_SAMPLE_MINP (alone or with min-P) and MODE_SAMPLE_FILTERS (with top-K/top-P)
    assert fused_mode(CustomSampler([SS_TopNSigma(1.0), SS_Sample()])) == SS_Fused.MODE_SAMPLE_MINP
    assert fused_mode(CustomSampler([SS_Temperature(0.8), SS_TopNSigma(1.0), SS_Sample()])) == SS_Fused.MODE_SAMPLE_MINP
    assert fused_mode(ComboSampler(temperature = 0.8, top_n_sigma = 1.0)) == SS_Fused.MODE_SAMPLE_MINP
    assert fused_mode(ComboSampler(temperature = 0.8, top_n_sigma = 1.0, min_p = 0.05)) == SS_Fused.MODE_SAMPLE_MINP
    assert fused_mode(ComboSampler(temperature = 0.8, top_n_sigma = 1.0, top_k = 50, top_p = 0.9)) == SS_Fused.MODE_SAMPLE_FILTERS
    assert fused_mode(CustomSampler([SS_TopNSigma(1.0), SS_Argmax()])) == SS_Fused.MODE_GREEDY
    # Leading penalties keep a fused tail
    assert fused_mode(ComboSampler(rep_p = 1.2, temperature = 0.8, min_p = 0.05)) == SS_Fused.MODE_SAMPLE_MINP
    # A leading ban step also keeps a fused tail
    assert fused_mode(CustomSampler([
        SS_BanTokens([1, 2]), SS_Temperature(0.8), SS_MinP(0.05), SS_Sample()
    ])) == SS_Fused.MODE_SAMPLE_MINP
    # A leading logit_bias step also keeps a fused tail
    assert fused_mode(ComboSampler(
        temperature = 0.8, min_p = 0.05, logit_bias = {1: 5.0}
    )) == SS_Fused.MODE_SAMPLE_MINP
    # As does a leading DRY step, standalone or through ComboSampler
    assert fused_mode(CustomSampler([
        SS_DRY(0.8, 1.75, 2, 0, [1]), SS_Temperature(0.8), SS_MinP(0.05), SS_Sample()
    ])) == SS_Fused.MODE_SAMPLE_MINP
    assert fused_mode(ComboSampler(dry_multiplier = 0.8, temperature = 0.8, min_p = 0.05)) \
        == SS_Fused.MODE_SAMPLE_MINP
    # Reference/multinomial nodes and non-canonical filter orders stay on the eager path
    assert fused_mode(CustomSampler([SS_MinP(0.1), SS_Sample_mn()])) is None
    assert fused_mode(CustomSampler([SS_TopP(0.9), SS_MinP(0.1), SS_Temperature(0.8), SS_Sample()])) is None
    assert fused_mode(CustomSampler([SS_TopK(50), SS_TopNSigma(1.0), SS_Sample()])) is None
    # XTC needs the sorted distribution, so it has no fused form
    assert fused_mode(CustomSampler([SS_Temperature(0.8), SS_XTC(0.5, 0.1), SS_Sample()])) is None
    # An empty ban list, a zero/inf top-n-sigma, a zero XTC probability, an XTC threshold above
    # half, a zero DRY multiplier and a DRY base below 1 are no-ops, and a no-op does not keep
    # the tail off the fused path
    for neutral in [
        SS_BanTokens([]),
        SS_TopNSigma(0.0),
        SS_TopNSigma(float("inf")),
        SS_XTC(0.0, 0.1),
        SS_XTC(0.5, 0.6),
        SS_DRY(0.0),
        SS_DRY(0.5, 0.5),
    ]:
        assert fused_mode(CustomSampler([
            neutral, SS_Temperature(0.8), SS_MinP(0.05), SS_Sample()
        ])) == SS_Fused.MODE_SAMPLE_MINP


@pytest.mark.parametrize("dim", DIMS, ids = DIM_IDS)
@pytest.mark.parametrize("min_p", [0.05, 0.25])
@pytest.mark.parametrize("temp_first", [False, True])
@torch.inference_mode()
def test_minp(dim: tuple, min_p, temp_first, device):
    temperature = 0.8
    logits = rand_logits(dim, device)

    # Reference: min-P thresholds the tempered distribution when temperature comes first,
    # the untempered one when it comes last
    logits_f = logits.float()
    if temp_first:
        probs_ref = torch.softmax(logits_f / temperature, dim = -1)
        mask = probs_ref >= probs_ref.amax(dim = -1, keepdim = True) * min_p
        probs_ref = probs_ref.masked_fill(~mask, 0)
    else:
        probs_pre = torch.softmax(logits_f, dim = -1)
        mask = probs_pre >= probs_pre.amax(dim = -1, keepdim = True) * min_p
        probs_ref = torch.softmax(logits_f / temperature, dim = -1).masked_fill(~mask, 0)
    probs_ref /= probs_ref.sum(dim = -1, keepdim = True)

    if temp_first:
        sampler = CustomSampler([SS_Temperature(temperature), SS_MinP(min_p), SS_Sample()])
    else:
        sampler = CustomSampler([SS_MinP(min_p), SS_Temperature(temperature), SS_Sample()])
    if sampler_custom.fused_sampler_enable:
        assert fused_mode(sampler) == SS_Fused.MODE_SAMPLE_MINP

    num_samples = min(dim[-1] * 200, 10000)
    histogram = sample_histogram(sampler, logits, num_samples)
    assert chi_square(histogram, probs_ref) < chi_square_bound(probs_ref, num_samples)


@pytest.mark.parametrize("dim", DIMS, ids = DIM_IDS)
@torch.inference_mode()
def test_gumbel(dim: tuple, device):
    temperature = 0.7
    logits = rand_logits(dim, device)
    probs_ref = torch.softmax(logits.float() / temperature, dim = -1)

    sampler = CategoricalSampler(temperature)
    if sampler_custom.fused_sampler_enable:
        assert fused_mode(sampler) == SS_Fused.MODE_SAMPLE

    # Untruncated sampling has a large effective support on big vocabularies
    num_samples = min(dim[-1] * 200, 10000)
    histogram = sample_histogram(sampler, logits, num_samples)
    assert chi_square(histogram, probs_ref) < chi_square_bound(probs_ref, num_samples)


@pytest.mark.parametrize("dim", DIMS, ids = DIM_IDS)
@torch.inference_mode()
def test_fused_eager_parity(dim: tuple, device, set_fused):
    """
    For temperature/min-P chains the collapsed path draws the same Gumbel noise per token as
    the step-by-step path (Philox keyed on (rand_u32, flat index)), so both must pick the same
    token for the same seed, modulo float rounding at exact ties.
    """
    logits = rand_logits(dim, device)

    def build():
        return CustomSampler([SS_MinP(0.08), SS_Temperature(0.8), SS_Sample()])

    set_fused(True)
    fused = build()
    set_fused(False)
    eager = build()
    assert fused_mode(fused) == SS_Fused.MODE_SAMPLE_MINP
    assert fused_mode(eager) is None

    mismatches = [
        seed for seed in range(100)
        if not torch.equal(fused.forward(logits.clone(), rand_u32 = seed), eager.forward(logits.clone(), rand_u32 = seed))
    ]
    assert not mismatches, f"fused and eager paths disagree for seeds {mismatches}"


@pytest.mark.parametrize("dim", DIMS, ids = DIM_IDS)
@pytest.mark.parametrize("n_sigma", [1.0, 2.0])
@pytest.mark.parametrize("temp_first", [False, True])
@torch.inference_mode()
def test_top_n_sigma(dim: tuple, n_sigma, temp_first, device):
    temperature = 0.8
    logits = rand_logits(dim, device)

    # Reference in float64: top-n-sigma is invariant to positive temperature scaling
    lf = logits.double()
    mean = lf.mean(dim = -1, keepdim = True)
    std = ((lf - mean) ** 2).mean(dim = -1, keepdim = True).sqrt()
    thresh = (lf.amax(dim = -1, keepdim = True) - n_sigma * std).float()
    mask = logits.float() >= thresh
    probs_ref = torch.softmax(logits.float() / temperature, dim = -1).masked_fill(~mask, 0.0)
    probs_ref /= probs_ref.sum(dim = -1, keepdim = True)

    sampler = ComboSampler(temperature = temperature, top_n_sigma = n_sigma, temp_last = not temp_first)
    if sampler_custom.fused_sampler_enable:
        assert fused_mode(sampler) == SS_Fused.MODE_SAMPLE_MINP

    num_samples = min(dim[-1] * 200, 10000)
    histogram = sample_histogram(sampler, logits, num_samples)
    assert chi_square(histogram, probs_ref) < chi_square_bound(probs_ref, num_samples)


@pytest.mark.parametrize("dim", DIMS, ids = DIM_IDS)
@pytest.mark.parametrize("combo", [
    dict(temperature = 0.8, top_n_sigma = 1.5),
    dict(temperature = 0.8, top_n_sigma = 1.5, min_p = 0.05),
], ids = ["nsigma", "nsigma_minp"])
@torch.inference_mode()
def test_top_n_sigma_fused_eager_parity(dim: tuple, combo, device, set_fused):
    """Fused and eager paths with top-n-sigma (including shifted logits, -inf padding, and masks)
    draw the same Philox Gumbel stream per token index, so both must pick identical tokens for
    the same seed."""
    logits = rand_logits(dim, device) + 50.0
    # Mask out tail entries as -inf to verify finite-only statistics in both paths
    if dim[-1] >= 16:
        logits[:, -4:] = -float("inf")

    set_fused(True)
    fused = ComboSampler(**combo)
    set_fused(False)
    eager = ComboSampler(**combo)
    assert fused_mode(fused) == SS_Fused.MODE_SAMPLE_MINP
    assert fused_mode(eager) is None

    # Also test with an explicit logit_mask (bans token 0) so fused mask-before-stats is covered
    mask = torch.zeros((1, dim[-1]), dtype = torch.half, device = device)
    mask[0, 0] = -float("inf")

    mismatches = [
        seed for seed in range(50)
        if not torch.equal(
            fused.forward(logits.clone(), rand_u32 = seed, logit_mask = mask),
            eager.forward(logits.clone(), rand_u32 = seed, logit_mask = mask),
        )
    ]
    assert not mismatches, f"fused and eager top-n-sigma disagree for seeds {mismatches}"


@pytest.mark.parametrize("dim", [(1, 16), (2, 128256)], ids = ["1x16", "2x128256"])
@torch.inference_mode()
def test_top_n_sigma_mode3_filters(dim: tuple, device):
    """Mode 3 fused path combining top-n-sigma with min-P, top-K, and top-P matches the exact
    truncated distribution."""
    temperature, n_sigma, min_p, top_k, top_p = 0.8, 1.5, 0.05, 50, 0.9
    logits = rand_logits(dim, device)
    logits[:, -4:] = -float("inf")

    # Exact reference in float64/float32 matching ComboSampler order:
    # TopNSigma -> MinP -> TopK -> TopP -> Temperature (temp_last=True)
    lf = logits.double()
    valid = torch.isfinite(lf)
    cnt = valid.sum(dim = -1, keepdim = True)
    mean = lf.masked_fill(~valid, 0.0).sum(dim = -1, keepdim = True) / cnt
    std = ((lf - mean).masked_fill(~valid, 0.0) ** 2).sum(dim = -1, keepdim = True).div(cnt).sqrt()
    m = lf.amax(dim = -1, keepdim = True)
    thresh_ns = (m - n_sigma * std).float()
    thresh_mp = (m.float() + math.log(min_p))
    thresh = torch.maximum(thresh_ns, thresh_mp)

    kept = logits.float().masked_fill(logits.float() < thresh, -float("inf"))
    probs_pre = torch.softmax(kept, dim = -1)
    sorted_p, sorted_idx = torch.sort(probs_pre, dim = -1, descending = True)
    sorted_l = kept.gather(-1, sorted_idx)
    if top_k < dim[-1]:
        # SS_Fused keeps exact ties at the top-K boundary
        kth_val = sorted_l[:, top_k - 1 : top_k]
        sorted_p = torch.where(sorted_l >= kth_val, sorted_p, torch.zeros_like(sorted_p))
        sorted_p /= sorted_p.sum(dim = -1, keepdim = True)
    csum = sorted_p.cumsum(dim = -1)
    keep_p = (csum - sorted_p) < top_p
    keep_p[:, 0] = True
    # SS_Fused splits a tie group at the top-P crossing uniformly across the tied tokens
    weights_sorted = (keep_p & (sorted_p > 0)).float()
    for r in range(dim[0]):
        n_keep = int((keep_p[r] & (sorted_p[r] > 0)).sum().item())
        c_val = sorted_l[r, n_keep - 1]
        tied = (sorted_l[r] == c_val) & (sorted_p[r] > 0)
        n_tied = int(tied.sum().item())
        if n_tied > 1:
            k_in = int((tied & keep_p[r]).sum().item())
            weights_sorted[r, tied] = k_in / n_tied
    weights = torch.zeros_like(weights_sorted).scatter(-1, sorted_idx, weights_sorted)
    probs_ref = torch.softmax(logits.float() / temperature, dim = -1) * weights
    probs_ref /= probs_ref.sum(dim = -1, keepdim = True)

    sampler = ComboSampler(
        temperature = temperature,
        top_n_sigma = n_sigma,
        min_p = min_p,
        top_k = top_k,
        top_p = top_p,
        temp_last = True,
    )
    if sampler_custom.fused_sampler_enable:
        assert fused_mode(sampler) == SS_Fused.MODE_SAMPLE_FILTERS

    num_samples = min(dim[-1] * 200, 10000)
    histogram = sample_histogram(sampler, logits, num_samples)
    assert chi_square(histogram, probs_ref) < chi_square_bound(probs_ref, num_samples)


@pytest.mark.parametrize("steps, expected", [
    ([SS_Argmax()], [0, 1]),
    ([SS_Sort(), SS_Argmax()], [0, 1]),
    ([SS_TopK(3), SS_Argmax()], [0, 1]),
    ([SS_MinP(0.1), SS_Argmax()], [0, 1]),
    # Two tokens per row clear the threshold, and scaling the more likely one drops it
    # below the one XTC keeps
    ([SS_XTC(1.0, 0.1), SS_Argmax()], [1, 3]),
    # The same scaling at a low probability is too small to reorder them
    ([SS_XTC(0.05, 0.1), SS_Argmax()], [0, 1]),
], ids = ["argmax", "sort", "top_k", "min_p", "xtc", "xtc_low_p"])
@torch.inference_mode()
def test_argmax_sorted(steps, expected, device, set_fused):
    """
    Stacks ending in Argmax normally collapse to the fused step. An explicit sort, XTC, or a
    disabled fused sampler reaches the eager path, where Argmax has to map a sorted position back
    to a token ID per row.
    """
    logits = torch.tensor(
        [[2.0, 1.0, 0.0, -1.0],
         [0.0, 3.0, 1.0, 2.0]],
        dtype = torch.float,
        device = device
    )
    set_fused(False)
    sample = CustomSampler(steps).forward(logits, rand_u32 = 0)
    assert sample.tolist() == expected


# DRY

def dry_reference_penalties(window, breakers, multiplier, base, allowed_length):
    """
    Brute-force DRY oracle: computes each match length by direct comparison of the window with
    the sequence ending at every earlier position, rather than SS_DRY's chunked run-length scan,
    so the two cannot share an indexing bug. The penalty arithmetic follows
    llama_sampler_dry_apply, with the exponent clamp computed in float32 via numpy.
    """
    m = len(window)
    mult = float(np.float32(multiplier))
    b = float(np.float32(base))
    if np.float32(b) > np.float32(1.000001):
        max_exp = int(np.float32(88.7228391) / np.log(np.float32(b)))
    else:
        max_exp = 0
    rep_limit = m
    for i in range(m):
        if window[m - 1 - i] in breakers:
            rep_limit = i
            break
    if rep_limit < allowed_length:
        return {}
    best = {}
    for i in range(m - 1):
        length = 0
        while length <= i and window[i - length] == window[m - 1 - length]:
            length += 1
        length = min(length, rep_limit)
        tok = window[i + 1]
        if length >= allowed_length and tok not in breakers:
            best[tok] = max(best.get(tok, 0), length)
    penalties = {}
    for tok, length in best.items():
        exponent = length - allowed_length
        if max_exp and exponent > max_exp:
            exponent = max_exp
        penalties[tok] = mult * float(np.float64(b) ** exponent)
    return penalties


@pytest.mark.parametrize("past_on_host", [True, False], ids = ["host", "device"])
@torch.inference_mode()
def test_dry_oracle(past_on_host, device):
    """
    Randomized differential test of SS_DRY against the brute-force oracle, exact to the bit
    since both sides compute the penalty in float64 and round once to float32. past_ids are
    given on the host and on the device (the kernel uploads host ids); a slice of the cases
    injects out-of-vocabulary and negative past IDs, which match as ordinary tokens but are
    never penalized or treated as breakers, and the last cases use windows long enough to
    spread the offset scan over several kernel blocks.
    """
    rng = random.Random(11)
    for case in range(220):
        dim = rng.choice([16, 33, 64])
        # the last cases span several scan blocks of the kernel (1024 offsets each)
        n = rng.randint(3, 60) if case < 200 else rng.randint(1500, 3000)
        alphabet = rng.randint(2, 8)
        seq = [rng.randrange(alphabet) for _ in range(n)]
        if case % 5 == 0:
            seq[rng.randrange(n)] = rng.choice([-1, dim, dim + 7])
        multiplier = rng.choice([0.5, 1.0, 2.7])
        base = rng.choice([1.0, 1.05, 1.75, 2.0, 3.0])
        allowed = rng.choice([0, 1, 2, 5])
        dry_range = rng.choice([0, 3, 7, 100])
        breakers = frozenset(rng.sample(range(alphabet + 2), rng.randint(0, 3)))

        sampler = CustomSampler([SS_DRY(multiplier, base, allowed, dry_range, breakers or None)])
        logits = torch.zeros((1, dim), dtype = torch.float, device = device)
        if past_on_host:
            seq_t = torch.tensor([seq], dtype = torch.long).pin_memory()
        else:
            seq_t = torch.tensor([seq], dtype = torch.long, device = device)
        state = sampler.forward(logits, sequence_ids = seq_t, rand_u32 = 0, return_state = True)

        m = n if dry_range <= 0 else min(n, dry_range)
        window = seq[-m:]
        if m <= allowed:
            penalties = {}
        else:
            penalties = dry_reference_penalties(window, breakers, multiplier, base, allowed)
        expect = torch.zeros(dim)
        for tok, val in penalties.items():
            if 0 <= tok < dim:
                expect[tok] = torch.tensor(val, dtype = torch.float64).to(torch.float32)
        assert torch.equal(state.logits[0].cpu(), -expect), \
            (seq, multiplier, base, allowed, dry_range, sorted(breakers))


@pytest.mark.nogpu
def test_dry_validation():
    with pytest.raises(AssertionError):
        SS_DRY(-0.5)
    with pytest.raises(AssertionError):
        SS_DRY(1.0, 1.75, 2.5)
    with pytest.raises(AssertionError):
        SS_DRY(1.0, 1.75, 2, 0.5)


class _DryStubTokenizer:
    """
    Minimal stand-in for the breaker-derivation interface of Tokenizer, matching what
    dry_default_sequence_breaker_tokens reads.
    """
    def __init__(self, breaker_pieces = True):
        self.extended_id_to_piece = {7: "<x>"} if breaker_pieces else {}
        self.actual_vocab_size = 12
        self.breaker_pieces = breaker_pieces

    def get_id_to_piece_list(self, include_special_tokens = False):
        # IDs 1 and 3 contain default breaker characters
        if self.breaker_pieces:
            return ["a", "b.", "c", "d\n", "e", "f", "g"]
        return ["a", "b", "c", "d", "e", "f", "g"]


@torch.inference_mode()
def test_dry_default_breakers(device):
    """
    With dry_sequence_breakers = None the default set derives per tokenizer from the one passed
    to forward(), as the generator does: token 3 is a breaker for the stub, so it caps the match
    at rep_limit 2 and is itself not penalized, while the tokenizer-less call penalizes it, and
    a later tokenizer without breaker pieces penalizes it again through the same sampler
    """
    logits = torch.zeros((1, 12), dtype = torch.float, device = device)
    seq_t = torch.tensor([[0, 5, 2, 3, 5, 2]], dtype = torch.long, device = "cpu", pin_memory = True)
    sampler = CustomSampler([SS_DRY(1.0, 1.75, 2, 0)])

    state = sampler.forward(logits.clone(), sequence_ids = seq_t, rand_u32 = 0, return_state = True)
    assert state.logits[0, 3].item() == -1.0, state.logits

    state = sampler.forward(
        logits.clone(), sequence_ids = seq_t, rand_u32 = 0, return_state = True,
        tokenizer = _DryStubTokenizer(),
    )
    assert torch.equal(state.logits[0], logits[0]), state.logits

    # Not latched to the first tokenizer seen: a vocabulary without breaker pieces penalizes
    state = sampler.forward(
        logits.clone(), sequence_ids = seq_t, rand_u32 = 0, return_state = True,
        tokenizer = _DryStubTokenizer(breaker_pieces = False),
    )
    assert state.logits[0, 3].item() == -1.0, state.logits


# Ban tokens, XTC

@pytest.mark.parametrize("dim", DIMS, ids = DIM_IDS)
@torch.inference_mode()
def test_ban_tokens(dim: tuple, device):
    """
    The ban runs before the collapsed tail, so the fused kernel has to honor the -inf logits it
    writes.
    """
    logits = rand_logits(dim, device)

    banned = sorted({0, 1, 2, dim[-1] // 2, dim[-1] - 1})
    sampler = CustomSampler([
        SS_BanTokens(banned),
        SS_Temperature(0.8),
        SS_MinP(0.02),
        SS_Sample()
    ])
    if sampler_custom.fused_sampler_enable:
        assert fused_mode(sampler) == SS_Fused.MODE_SAMPLE_MINP

    banned_t = torch.tensor(banned, dtype = torch.long, device = device)
    for seed in range(200):
        sample = sampler.forward(logits, rand_u32 = seed)
        assert not torch.isin(sample, banned_t).any(), seed


@pytest.mark.parametrize("dim", DIMS, ids = DIM_IDS)
@pytest.mark.parametrize("probability", [0.5, 1.0])
@torch.inference_mode()
def test_xtc(dim: tuple, probability, device):
    """
    SS_XTC reweights instead of drawing an outcome per token. The reference below is the
    distribution that draw produces on average, so the sampled tokens have to follow it.
    """
    threshold = 0.1
    logits = rand_logits(dim, device)
    probs_ref = torch.softmax(logits.float(), dim = -1)

    # Reference for the excluded set, which is every token above the threshold except the least
    # likely of them
    sorted_probs, sorted_indices = torch.sort(probs_ref, dim = -1, descending = True)
    qualifies = sorted_probs >= threshold
    counts = qualifies.sum(dim = -1, keepdim = True)
    excluded = torch.zeros_like(qualifies).scatter_(
        -1, sorted_indices, qualifies & (qualifies.cumsum(dim = -1) < counts)
    )

    truncated = probs_ref.masked_fill(excluded, 0.0)
    truncated /= truncated.sum(dim = -1, keepdim = True)
    probs_ref = (1.0 - probability) * probs_ref + probability * truncated

    sampler = CustomSampler([SS_XTC(probability, threshold), SS_Sample()])
    assert fused_mode(sampler) is None

    # Untruncated sampling has a large effective support on big vocabularies
    num_samples = min(dim[-1] * 200, 10000)
    histogram = sample_histogram(sampler, logits, num_samples)
    assert chi_square(histogram, probs_ref) < chi_square_bound(probs_ref, num_samples)


@pytest.mark.parametrize("dim", DIMS, ids = DIM_IDS)
@pytest.mark.parametrize("threshold", [0.02, 0.1, 0.4])
@pytest.mark.parametrize("probability", [0.35, 1.0])
@torch.inference_mode()
def test_xtc_bound(dim: tuple, threshold, probability, device):
    """
    SS_XTC reads only the first 1/threshold positions. The reference below scans the whole
    vocabulary, so a wrong bound shows up as a wrong distribution. Both are normalized before
    comparing, the step leaving its result unnormalized.
    """
    logits = rand_logits(dim, device)
    probs = torch.softmax(logits.float(), dim = -1)

    sorted_probs, sorted_indices = torch.sort(probs, dim = -1, descending = True)
    qualifies = sorted_probs >= threshold
    counts = qualifies.sum(dim = -1, keepdim = True)
    excluded = qualifies & (qualifies.cumsum(dim = -1) < counts)
    x_mass = (sorted_probs * excluded).sum(dim = -1, keepdim = True)
    scale = (1.0 - probability) / (1.0 + probability * x_mass / (1.0 - x_mass))
    reference = torch.zeros_like(probs).scatter_(
        -1,
        sorted_indices,
        sorted_probs * torch.where(excluded, scale, torch.ones_like(scale))
    )
    reference /= reference.sum(dim = -1, keepdim = True)

    state = CustomSampler([SS_XTC(probability, threshold)]).forward(logits, return_state = True)
    result = torch.zeros_like(probs).scatter_(-1, state.indices, state.probs)
    result /= result.sum(dim = -1, keepdim = True)

    torch.testing.assert_close(result, reference)


@pytest.mark.nogpu
def test_sampler_is_stateful():
    assert AdaptivePSampler().is_stateful is True
    assert ComboSampler(adaptive_target = 0.5).is_stateful is True
    assert CustomSampler([SS_AdaptiveP(target = 0.5, decay = 0.0)]).is_stateful is True
    # Disabled Adaptive-P (target=1.0) simplifies to SS_NoOp and stays stateless
    assert CustomSampler([SS_AdaptiveP(target = 1.0, decay = 0.9), SS_Sample()]).is_stateful is False
    assert ComboSampler().is_stateful is False
    assert DefaultSampler().is_stateful is False
    assert ArgmaxSampler().is_stateful is False
