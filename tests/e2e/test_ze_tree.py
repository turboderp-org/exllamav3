"""
ZE draft-tree exactness: with a fixed seed, the selector/ZE tree
run must produce the identical token sequence as plain decode
(draft off), and must actually accept drafted tokens (tree fired).
"""
import pytest
import torch

from testlib.e2e import REFERENCE_TEXT, greedy, load_model

pytestmark = [pytest.mark.model(), pytest.mark.slow]

NEW_TOKENS = 96
PROMPT_TOKENS = 160


@pytest.mark.parametrize("case", ["dflash2"])
@torch.inference_mode()
def test_ze_tree_is_exact_with_draft(case, model_registry, device):
    from exllamav3.generator.sampler import ComboSampler

    entry = model_registry.get("dflash2-target")
    if not entry.available or not entry.draft or not model_registry.get(entry.draft).available:
        pytest.skip("dflash2 target/draft not available")
    draft_dir = model_registry.get(entry.draft).path
    with load_model(entry.path, device, "-dm", draft_dir) as lm:
        ids = lm.tokenizer.encode(REFERENCE_TEXT, add_bos=True)[:, :PROMPT_TOKENS]
        sampler = ComboSampler(temperature=1.0, top_k=64, top_p=0.95)
        plain = lm.generator(draft_model=None, draft_cache=None, ngram_match_min=0,
                             hybrid_draft_tokens=0, spec_tree_n=0)
        ref_tokens, _, _ = greedy(plain, ids, NEW_TOKENS, sampler=sampler, seed=1234)
        del plain
        gen = lm.generator(spec_tree_n=16)
        tokens, _, events = greedy(gen, ids, NEW_TOKENS, sampler=sampler, seed=1234)
    assert tokens == ref_tokens, "ZE tree run diverged from plain decode"
    assert events.get("eos", {}).get("accepted_draft_tokens", 0) > 0, "no draft tokens accepted: tree did not fire"

