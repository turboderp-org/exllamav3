"""Unit tests for DraftConfidenceCalibrator.reach_cut()."""
import pytest

from exllamav3.generator.draft_confidence import DraftConfidenceCalibrator

pytestmark = pytest.mark.nogpu


def _populated_calibrator(confidence: float = 0.4) -> DraftConfidenceCalibrator:
    cal = DraftConfidenceCalibrator(confidence=confidence, bin_width=0.1, min_count=5, burn_in=10)
    # bin 9 (~0.95): 90% acceptance; bin 7 (~0.75): 70%; bin 5 (~0.55): 50%; bin 2 (~0.25): 20%
    cal.bins = {
        9: [10, 9],
        7: [10, 7],
        5: [10, 5],
        2: [10, 2],
    }
    cal.total = 40
    return cal


def test_reach_cut_returns_full_block_before_burn_in():
    cal = DraftConfidenceCalibrator(confidence=0.4, burn_in=32)
    assert cal.reach_cut([0.1, 0.1, 0.1, 0.1], floor=2) == 4


def test_reach_cut_truncates_on_cumulative_product():
    cal = _populated_calibrator(confidence=0.4)
    # reach: i=0 -> 0.9, i=1 -> 0.9*0.7 = 0.63, i=2 -> 0.63*0.5 = 0.315 < 0.4 -> cuts at 2
    assert cal.reach_cut([0.95, 0.75, 0.55, 0.95], floor=0) == 2


def test_reach_cut_respects_floor():
    cal = _populated_calibrator(confidence=0.4)
    # reach drops below 0.4 at i=1 (0.2 < 0.4), but floor=3 holds until i=3
    assert cal.reach_cut([0.25, 0.25, 0.25, 0.25, 0.25], floor=3) == 3


def test_reach_cut_keeps_full_block_when_high_confidence():
    cal = _populated_calibrator(confidence=0.4)
    # 0.9^5 = 0.59049 >= 0.4 -> keeps all 5
    assert cal.reach_cut([0.95, 0.95, 0.95, 0.95, 0.95], floor=3) == 5
