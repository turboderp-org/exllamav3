"""Unit tests for DraftConfidenceCalibrator."""
import pytest

from exllamav3.generator.draft_confidence import DraftConfidenceCalibrator

pytestmark = pytest.mark.nogpu


def _populated_calibrator(confidence: float = 0.4) -> DraftConfidenceCalibrator:
    cal = DraftConfidenceCalibrator(confidence=confidence, bin_width=0.1, min_count=5, burn_in=10)
    # bin 9 (~0.95): 90% acceptance; bin 7 (~0.75): 70%; bin 5 (~0.55): 50%; bin 2 (~0.25): 20%
    for score, accepted, total in [
        (0.95, 9, 10),
        (0.75, 7, 10),
        (0.55, 5, 10),
        (0.25, 2, 10),
    ]:
        for i in range(total):
            cal.add_label(score, i < accepted)
    return cal


def test_estimate_before_burn_in_and_sparse_bins():
    cal = DraftConfidenceCalibrator(confidence=0.4, bin_width=1.0, min_count=5, burn_in=10)
    assert cal.estimate(0.5) == 1.0
    for _ in range(9):
        cal.add_label(0.5, False)
    # Still below burn_in
    assert cal.estimate(0.5) == 1.0

    # Spread across sparse bins so total >= burn_in, but no bin reaches min_count
    cal2 = DraftConfidenceCalibrator(confidence=0.4, bin_width=1.0, min_count=5, burn_in=10)
    for b in range(10):
        cal2.add_label(float(b), False)
    assert cal2.estimate(0.5) == 1.0


def test_estimate_lookup_nearest_lower_and_fallback():
    cal = _populated_calibrator(confidence=0.4)
    # Exact bins
    assert cal.estimate(0.95) == pytest.approx(0.9)
    assert cal.estimate(0.75) == pytest.approx(0.7)
    assert cal.estimate(0.55) == pytest.approx(0.5)
    assert cal.estimate(0.25) == pytest.approx(0.2)
    # Between populated bins -> nearest populated bin below
    assert cal.estimate(0.85) == pytest.approx(0.7)
    assert cal.estimate(0.65) == pytest.approx(0.5)
    assert cal.estimate(1.50) == pytest.approx(0.9)
    # Below lowest populated bin -> fallback to lowest populated bin
    assert cal.estimate(0.05) == pytest.approx(0.2)


def test_estimate_cache_invalidation_on_add_and_decay():
    cal = DraftConfidenceCalibrator(confidence=0.4, bin_width=1.0, decay=0.5, min_count=4.0, burn_in=4.0)
    for _ in range(4):
        cal.add_label(1.0, True)
    assert cal.estimate(1.0) == pytest.approx(1.0)
    # Populate a higher bin with 0% acceptance -> cache must invalidate
    for _ in range(4):
        cal.add_label(2.0, False)
    assert cal.estimate(2.0) == pytest.approx(0.0)
    # Decay halves counts below min_count (4 -> 2 < 4) -> falls back to optimistic 1.0
    cal.decay_step()
    assert cal.estimate(2.0) == 1.0


def test_reach_cut_returns_full_block_before_burn_in():
    cal = DraftConfidenceCalibrator(confidence=0.4, burn_in=32)
    assert cal.reach_cut([0.1, 0.1, 0.1, 0.1], floor=2) == 4
    assert cal.reach_cut([0.1, 0.1, 0.1, 0.1]) == 4


def test_reach_cut_truncates_on_cumulative_product():
    cal = _populated_calibrator(confidence=0.4)
    # reach: i=0 -> 0.9, i=1 -> 0.9*0.7 = 0.63, i=2 -> 0.63*0.5 = 0.315 < 0.4 -> cuts at 2
    assert cal.reach_cut([0.95, 0.75, 0.55, 0.95], floor=0) == 2


def test_reach_cut_can_discard_entire_block_with_default_floor():
    cal = _populated_calibrator(confidence=0.4)
    # First position has 0.2 < 0.4 -> default floor=0 returns 0 so low-confidence blocks can be skipped
    assert cal.reach_cut([0.25, 0.95, 0.95]) == 0
    assert cal.reach_cut([]) == 0


def test_reach_cut_respects_floor():
    cal = _populated_calibrator(confidence=0.4)
    # reach drops below 0.4 at i=0 (0.2 < 0.4), but floor=3 holds until i=3
    assert cal.reach_cut([0.25, 0.25, 0.25, 0.25, 0.25], floor=3) == 3
    # floor larger than block length returns full block
    assert cal.reach_cut([0.25, 0.25], floor=3) == 2


def test_reach_cut_keeps_full_block_when_high_confidence():
    cal = _populated_calibrator(confidence=0.4)
    # 0.9^5 = 0.59049 >= 0.4 -> keeps all 5
    assert cal.reach_cut([0.95, 0.95, 0.95, 0.95, 0.95], floor=3) == 5
    assert cal.reach_cut([0.95, 0.95, 0.95, 0.95, 0.95]) == 5


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("x_cpu", [False, True])
@pytest.mark.parametrize("cal_mode", ["none", "full", "early_stop", "missing_conf"])
def test_iterate_draftmodel_mtp_gen_seqlens_and_staging(batch_size, x_cpu, cal_mode):
    """MTP drafting never mutates in-flight cache_seqlens tensors and produces contiguous per-step
    staging for batch_size >= 1 across x_cpu, calibrator early-stop, and missing draft_conf."""
    from types import SimpleNamespace
    import torch
    from exllamav3.generator.generator import Generator

    seen_seqlens_refs = []
    seen_input_devices = []

    # Per-step token ids (step, batch) and confidences (step, batch)
    step_ids = [
        torch.tensor([[10 + b] for b in range(batch_size)], dtype = torch.long),
        torch.tensor([[20 + b] for b in range(batch_size)], dtype = torch.long),
        torch.tensor([[30 + b] for b in range(batch_size)], dtype = torch.long),
    ]
    step_confs = [
        torch.tensor([[0.95] for _ in range(batch_size)], dtype = torch.float),
        torch.tensor([[0.25 if cal_mode == "early_stop" else 0.95] for _ in range(batch_size)], dtype = torch.float),
        torch.tensor([[0.95] for _ in range(batch_size)], dtype = torch.float),
    ]

    class _FakeMTP:
        caps = {"block_draft": False, "draft_uses_target_cache": False}
        def forward(self, input_ids, params):
            # Retain the exact tensor reference (NOT a clone) to prove later steps never mutate it in place
            seen_seqlens_refs.append(params["cache_seqlens"])
            seen_input_devices.append(input_ids.device.type)
            return torch.zeros((batch_size, 1, 4), dtype = torch.float)
        def sample_from_state(self, state, params):
            idx = params["draft_step"]
            if params.get("export_draft_conf") and cal_mode != "missing_conf":
                params["draft_conf"] = step_confs[idx]
            return step_ids[idx]

    jobs = []
    for b in range(batch_size):
        seq = SimpleNamespace(kv_position = 5 + b * 3, block_index_tensor = torch.zeros((1, 16), dtype = torch.int32))
        jobs.append(SimpleNamespace(
            sequences = [seq],
            embeddings = [],
            time_first_token = 1.0,
            mtp_last_hidden = torch.zeros((1, 1, 4), dtype = torch.float),
            mtp_last_aux = [],
            is_prefill_done = lambda: True,
            get_max_seq_len = lambda: 12,
            get_input_ids_list = lambda b=b: [torch.tensor([[b + 1]], dtype = torch.long)],
        ))

    embed_mod = SimpleNamespace(device = torch.device("cpu"), caps = {"x_cpu": x_cpu})
    lm_head = SimpleNamespace(prepare_for_device = lambda s, p: s)

    g = Generator.__new__(Generator)
    g.active_jobs = jobs
    g.model = SimpleNamespace(modules = [embed_mod, lm_head], logit_layer_idx = 1, caps = ())
    g.draft_model = _FakeMTP()
    g.cache = object()
    g.draft_cache = object()
    g.num_draft_tokens = 3
    g.target_recurrent = False
    g._sparse_flag = False
    g._mtp_stepped = False
    g.draft_calibrator = None if cal_mode == "none" else _populated_calibrator(confidence = 0.4)
    g.draft_input_ids_pinned = torch.zeros((batch_size, 1), dtype = torch.long)
    g.draft_ids_pinned = torch.zeros((batch_size, 4), dtype = torch.long)
    staging = {}
    def _staging(name, rows, width = None, dtype = torch.int32):
        shape = (rows,) if width is None else (rows, width)
        t = staging.get((name, shape, dtype))
        if t is None:
            t = staging[(name, shape, dtype)] = torch.zeros(shape, dtype = dtype)
        return t
    g._staging = _staging

    out = g.iterate_draftmodel_mtp_gen([], window = 3)
    expected_steps = 2 if cal_mode == "early_stop" else 3
    assert len(seen_seqlens_refs) == expected_steps
    # Every step's cache_seqlens tensor must still hold its original value (not mutated to K+window)
    for step_idx, ref in enumerate(seen_seqlens_refs):
        assert ref.tolist() == [5 + b * 3 + step_idx for b in range(batch_size)]
    assert out.shape == (batch_size, expected_steps)
    expected_ids = [[10 + b, 20 + b] + ([] if expected_steps == 2 else [30 + b]) for b in range(batch_size)]
    assert out.tolist() == expected_ids
    if cal_mode in ("full", "early_stop"):
        assert g._draft_conf_round is not None
        assert g._draft_conf_round["window"] == expected_steps
        assert g._draft_conf_round["conf"].shape == (batch_size, expected_steps)
        assert g._draft_conf_round["conf"].is_contiguous()
    else:
        assert g._draft_conf_round is None
