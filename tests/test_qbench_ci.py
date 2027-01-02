import json
import os
import sys

import pytest
import torch

EVAL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval")
if EVAL_DIR not in sys.path:
    sys.path.insert(0, EVAL_DIR)

from qbench.data import get_test_groups
from qbench.measure import METRICS_VERSION, _cluster_bootstrap_ci95, print_stats

pytestmark = pytest.mark.nogpu


def test_metrics_version_bumped():
    assert METRICS_VERSION >= 6


def test_cluster_bootstrap_determinism_and_bounds():
    # Two distinct conversation levels: 0.01 vs 0.05 across 4 conversations
    kl_rows = [
        torch.full((50,), 0.01),
        torch.full((50,), 0.01),
        torch.full((50,), 0.05),
        torch.full((50,), 0.05),
    ]
    groups = ["c0", "c1", "c2", "c3"]
    ci1 = _cluster_bootstrap_ci95(kl_rows, groups, n_boot = 2000, seed = 7)
    ci2 = _cluster_bootstrap_ci95(kl_rows, groups, n_boot = 2000, seed = 7)
    assert ci1 == ci2
    lo, hi, n_groups = ci1
    assert n_groups == 4
    assert 0.01 - 1e-6 <= lo <= 0.03 <= hi <= 0.05 + 1e-6


def test_cluster_bootstrap_resamples_whole_conversations():
    # Same 200 tokens split into 2 polar conversations -> wide CI [0.0, 1.0],
    # unlike i.i.d. token resampling which would be tight around 0.5.
    kl_rows = [
        torch.zeros(50),
        torch.zeros(50),
        torch.ones(50),
        torch.ones(50),
    ]
    groups = ["a", "a", "b", "b"]
    lo, hi, n_groups = _cluster_bootstrap_ci95(kl_rows, groups, n_boot = 2000, seed = 0)
    assert n_groups == 2
    assert lo == pytest.approx(0.0)
    assert hi == pytest.approx(1.0)


def test_cluster_bootstrap_skips_nonfinite_and_single_group():
    kl_rows = [torch.tensor([0.1, float("nan"), 0.2]), torch.tensor([float("inf"), 0.4])]
    lo, hi, n_groups = _cluster_bootstrap_ci95(kl_rows, [0, 1], n_boot = 1000, seed = 0)
    assert n_groups == 2
    assert 0.14 <= lo <= hi <= 0.41

    assert _cluster_bootstrap_ci95([torch.ones(10), torch.zeros(10)], [0, 0]) is None
    assert _cluster_bootstrap_ci95([torch.ones(10)], [0, 1]) is None


def test_get_test_groups_from_trace(tmp_path):
    with_conv = tmp_path / "trace_conv.json"
    with_conv.write_text(
        json.dumps({
            "vocab_size": 100,
            "rows": [
                {"conversation": 1, "input_ids": [1, 2], "response_ids": [3]},
                {"conversation": 1, "input_ids": [1, 2, 3], "response_ids": [4]},
                {"conversation": 2, "input_ids": [5], "response_ids": [6]},
            ],
        })
    )
    assert get_test_groups({"test_trace": str(with_conv)}) == [1, 1, 2]

    no_conv = tmp_path / "trace_plain.json"
    no_conv.write_text(
        json.dumps({
            "vocab_size": 100,
            "rows": [
                {"input_ids": [1, 2], "response_ids": [3]},
                {"conversation": 1, "input_ids": [5], "response_ids": [6]},
            ],
        })
    )
    assert get_test_groups({"test_trace": str(no_conv)}) is None
    assert get_test_groups({}) is None


def test_print_stats_with_and_without_ci(capsys):
    base = {
        "ppl": 5.1234,
        "kld": 0.012345,
        "kld_median": 0.005000,
        "kld_p90": 0.030000,
        "kld_p99": 0.100000,
    }
    print_stats("plain", base)
    out_plain = capsys.readouterr().out
    assert "95%ci" not in out_plain

    print_stats("traced", {**base, "kld_ci95": [0.010100, 0.015200]})
    out_ci = capsys.readouterr().out
    assert "95%ci [0.010100, 0.015200]" in out_ci
