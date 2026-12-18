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

from testlib.e2e import (assert_logits_agree, forward_logits, has_gdn_kda_state, load_model, noise_floor,
                         prefill_decode_logits, state_format_variants)

pytestmark = [pytest.mark.models(), pytest.mark.slow]

DECODE_STEPS = 32
PROMPT_TOKENS = 256
STATE_FORMAT_VARIANTS = state_format_variants()

# The 8-bit cache adds its own quantization error on top of the fp16-cache bound. The state variants cover the
# default format (packed int12 / Mamba2 fp32) and explicit fp16 and fp32 storage.
CACHE_VARIANTS = {
    "default_state": ([], 2e-3),
    "q8_cache": (["-cq", "8"], 5e-3),
} | {name: (v["cli"], 2e-3) for name, v in STATE_FORMAT_VARIANTS.items()}

# Roles allowed a wider absolute bound, as a factor on the variant's. Single-token decode on mul1 quants runs
# the plain int8 kernel by default (EXL3_INT8_GEMV), whose deviation is relative to the size a projection's
# output would have without cancellation: on this model the attention output projections cancel heavily, so
# decode sits further from the forward pass than the bound above, and its noise floor is zero (cache-less
# passes of two lengths agree exactly) so the floor does not widen it. Accepted for now; a broken cache or
# state still lands orders of magnitude past this
ROLE_KL_FACTOR = {
    "moe-shared": 5.0,
}


@pytest.mark.parametrize("variant", list(CACHE_VARIANTS))
def test_decode_matches_forward(model_id, model_dir, variant, device):
    cache_args, abs_median_kl = CACHE_VARIANTS[variant]
    with load_model(model_dir, device, *cache_args) as lm:
        if variant in STATE_FORMAT_VARIANTS and not has_gdn_kda_state(lm.model):
            pytest.skip(f"{variant}: model has no GDN/KDA recurrent state")
        ids = lm.encode(max_tokens = PROMPT_TOKENS)
        full = forward_logits(lm, ids)[0]
        floor = noise_floor(lm, ids, DECODE_STEPS, full)
        got = prefill_decode_logits(lm, ids, DECODE_STEPS)
    ref = full[-(DECODE_STEPS + 1):]

    abs_median_kl *= ROLE_KL_FACTOR.get(model_id, 1.0)
    assert_logits_agree(ref, got, floor, f"{model_id}", abs_median_kl = abs_median_kl)
