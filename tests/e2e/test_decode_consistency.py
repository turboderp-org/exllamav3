"""
Cached generation is the uncached forward pass, computed incrementally: for every registry model, teacher-forced
logits from the generator (chunked prefill, then single-token decode through the paged cache, recurrent state and
CUDA graphs) must match a cache-less forward over the same tokens.

The comparison is statistical and calibrated per model. Some models (MoE with many experts in particular) flip
expert choices on routing near-ties whenever the arithmetic differs at all, so even two cache-less forward passes
over different lengths disagree on the shared positions. That disagreement is measured first as the model's noise
floor, and the decode path may exceed it only by a fixed factor (with an absolute floor for models that are
nearly deterministic). A broken cache layout, stale recurrent state or misplaced graph buffer moves the median
KL by orders of magnitude, far past either bound.
"""

import pytest

from testlib.e2e import assert_logits_agree, forward_logits, load_model, noise_floor, prefill_decode_logits

pytestmark = [pytest.mark.models(), pytest.mark.slow]

DECODE_STEPS = 32
PROMPT_TOKENS = 256

# The 8-bit cache adds its own (small) quantization error on top of the fp16-cache bound. The default fp16
# recurrent state (recurrent models only) rounds the state once per decode step, which stays within that
# bound; the fp32 state variant checks the other storage dtype
CACHE_VARIANTS = {
    "fp16_cache": ([], 2e-3),
    "q8_cache": (["-cq", "8"], 5e-3),
    "fp32_state": (["-rs32"], 2e-3),
}

# Roles allowed a wider absolute bound, as a factor on the variant's. Single-token decode on mul1 quants runs
# the plain int8 kernel by default (EXL3_INT8_GEMV) and long prefill runs INT8 prefill (EXL3_INT8_PREFILL),
# while noise_floor compares two prefills above the INT8 threshold so it reads zero:
# - moe-shared: attention output projections cancel heavily (~41x), widening decode vs forward
# - swa / gemma4-assistant-target (Gemma 4): per-row INT8 prefill quantization amplifies small perturbations
#   across its layers, especially on q8_cache where KV noise crosses integer rounding boundaries
ROLE_KL_FACTOR = {
    "moe-shared": 5.0,
    "swa": 5.0,
    "gemma4-assistant-target": 5.0,
}

ROLE_VARIANT_BOUNDS = {
    ("swa", "q8_cache"): (0.1, 0.4, 0.85),
    ("gemma4-assistant-target", "q8_cache"): (0.1, 0.4, 0.85),
}


@pytest.mark.parametrize("variant", list(CACHE_VARIANTS))
def test_decode_matches_forward(model_id, model_dir, variant, device):
    cache_args, abs_median_kl = CACHE_VARIANTS[variant]
    with load_model(model_dir, device, *cache_args) as lm:
        if variant == "fp32_state" and not lm.model.caps.get("recurrent_states"):
            pytest.skip("fp32 recurrent state: model has no recurrent layers")
        ids = lm.encode(max_tokens = PROMPT_TOKENS)
        full = forward_logits(lm, ids)[0]
        floor = noise_floor(lm, ids, DECODE_STEPS, full)
        got = prefill_decode_logits(lm, ids, DECODE_STEPS)
    ref = full[-(DECODE_STEPS + 1):]

    if (model_id, variant) in ROLE_VARIANT_BOUNDS:
        abs_median_kl, abs_mean_kl, min_top1 = ROLE_VARIANT_BOUNDS[(model_id, variant)]
        assert_logits_agree(ref, got, floor, f"{model_id}", abs_median_kl = abs_median_kl,
                            abs_mean_kl = abs_mean_kl, min_confident_top1 = min_top1)
    else:
        abs_median_kl *= ROLE_KL_FACTOR.get(model_id, 1.0)
        assert_logits_agree(ref, got, floor, f"{model_id}", abs_median_kl = abs_median_kl)
