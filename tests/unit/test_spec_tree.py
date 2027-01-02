"""Unit tests for anchor-rooted best-first DraftTree (CPU-only, stdlib-only)."""

import pytest
from exllamav3.generator.spec_tree import MAX_TREE_N, DraftTree, build_draft_tree, build_draft_tree_fn


def test_draft_tree_masks_offsets_and_children():
    t = DraftTree()
    n1 = t.add_node(100, parent=0)
    n2 = t.add_node(101, parent=0)
    n3 = t.add_node(200, parent=n1)
    assert (n1, n2, n3) == (1, 2, 3)
    assert t.n_total == 4
    assert t.draft_tokens == [100, 101, 200]
    assert t.pos_offsets == [0, 1, 1, 2]
    assert t.children == [[1, 2], [3], [], []]
    assert t.tree_mask == [0b0001, 0b0011, 0b0101, 0b1011]


def test_build_draft_tree_best_first_and_budget():
    # Depth 0: tok 10 (-0.1) beats tok 11 (-1.0); Depth 1: tok 20 (-0.2), tok 21 (-0.5)
    cand_ids = [[10, 11], [20, 21], [30]]
    cand_scores = [[-0.1, -1.0], [-0.2, -0.5], [-0.3]]
    tree = build_draft_tree(cand_ids, cand_scores, budget=5)
    assert tree.n_total == 5
    # Expansion order: 10 (-0.1), 10->20 (-0.3), 10->21 (-0.6), 10->20->30 (-0.6)
    assert tree.draft_tokens == [10, 20, 21, 30]
    assert tree.pos_offsets == [0, 1, 2, 2, 3]
    assert tree.children[0] == [1]
    assert tree.children[1] == [2, 3]
    assert tree.children[2] == [4]


def test_build_draft_tree_dedups_and_skips_nonfinite():
    cand_ids = [[1, 1, 2], [3]]
    cand_scores = [[-0.1, -0.05, float("-inf")], [-0.2]]
    tree = build_draft_tree(cand_ids, cand_scores, budget=8)
    assert tree.draft_tokens == [1, 3]
    assert tree.n_total == 3


def test_build_draft_tree_budget_bounds():
    with pytest.raises(ValueError):
        build_draft_tree([[1]], [[-0.1]], budget=1)
    with pytest.raises(ValueError):
        build_draft_tree([[1]], [[-0.1]], budget=MAX_TREE_N + 1)


def test_build_draft_tree_fn_parent_conditioned():
    def children(d, ptok):
        if d == 0:
            return [(10, -0.2), (11, -0.3)]
        if d == 1 and ptok == 10:
            return [(20, -0.1)]
        if d == 1 and ptok == 11:
            return [(21, -0.05)]
        return []
    tree = build_draft_tree_fn(children, budget=5, max_depth=2)
    assert tree.draft_tokens == [10, 11, 20, 21]
    assert tree.children[1] == [3]
    assert tree.children[2] == [4]


def test_custom_sampler_inv_temp_fused_and_unfused():
    from exllamav3.generator.sampler.custom import (
        CustomSampler,
        SS_Argmax,
        SS_Sample,
        SS_Temperature,
        SS_TopK,
        SS_XTC,
    )
    assert CustomSampler([SS_Argmax()]).inv_temp == 0.0
    assert abs(CustomSampler([SS_Temperature(0.7), SS_Sample()]).inv_temp - (1.0 / 0.7)) < 1e-6
    # Non-fused stack (XTC prevents fused collapse) still reports inv_temp accurately
    assert abs(CustomSampler([SS_Temperature(0.5), SS_XTC(0.5, 0.1), SS_Sample()]).inv_temp - 2.0) < 1e-6
    # Temperature 1.0 simplifies to SS_NoOp before collapsing
    assert CustomSampler([SS_Temperature(1.0), SS_XTC(0.5, 0.1), SS_Sample()]).inv_temp == 1.0
    assert abs(CustomSampler([SS_TopK(40), SS_Temperature(0.8), SS_Sample()]).inv_temp - 1.25) < 1e-6


def test_peek_rng_u32_matches_sequential_draws_without_advancing():
    import random
    from types import SimpleNamespace
    from exllamav3.generator.spec_tree import peek_rng_u32

    job = SimpleNamespace(rng=random.Random(1234))
    state_before = job.rng.getstate()
    peeked = peek_rng_u32(job, 16)
    assert job.rng.getstate() == state_before
    drawn = [job.rng.randint(0, (1 << 32) - 1) for _ in range(16)]
    assert peeked == drawn
