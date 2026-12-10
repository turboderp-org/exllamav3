"""
CPU-only unit tests for the rolling checkpoint/resume in util/yaqa_hessians.py (--diag --unweighted runs)
and the lm_head Fisher diagonal.

No model is loaded: collectors are built from small nn.Linear modules on CPU, and the checkpoint round-trip,
signature gating, restored-state protection in begin_pass and the head-diag accumulation are checked directly.
"""

import argparse
import time

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open

import util.yaqa_hessians as yh

pytestmark = [pytest.mark.nogpu]


def sig(**over):
    base = dict(
        model = "/model",
        cal = "/cal",
        layers = None,
        rows = None,
        skip_rows = 0,
        cols = None,
        sides = "out",
        diag = True,
        unweighted = True,
        samples = 1,
        temperature = 1.0,
        seed = 0,
        tf32 = True,
        pattern = "p",
        key_prefix = None,
    )
    base.update(over)
    return base


def collector(name, in_f, out_f, hout = None, count = 0):
    m = nn.Linear(in_f, out_f, bias = False)
    c = yh.Collector(name, name, m, None, False, True, True)
    if hout is not None:
        c.hout = hout
    c.count = count
    return c


def test_checkpoint_roundtrip(tmp_path):
    s = sig()
    collectors = {
        "a": collector("a", 4, 8, torch.arange(8.0), 100),
        "b": collector("b", 4, 8, torch.arange(8.0) + 1, 200),
    }
    head = torch.arange(3.0) * 10
    yh.save_checkpoint(str(tmp_path), s, 7, collectors, head, 12345)

    ck = yh.load_checkpoint(str(tmp_path), s)
    assert ck is not None
    assert ck["row"] == 7
    assert ck["head_tokens"] == 12345
    assert ck["counts"] == {"a": 100, "b": 200}
    assert set(ck["tensors"]) == {"hout:a", "hout:b", "hout:lm_head"}
    assert torch.equal(ck["tensors"]["hout:a"], torch.arange(8.0))
    assert torch.equal(ck["tensors"]["hout:b"], torch.arange(8.0) + 1)
    assert torch.equal(ck["tensors"]["hout:lm_head"], head)


def test_checkpoint_ignores_foreign_signature(tmp_path):
    s = sig()
    yh.save_checkpoint(str(tmp_path), s, 7, {"a": collector("a", 4, 8, torch.arange(8.0), 100)}, None, 0)
    assert yh.load_checkpoint(str(tmp_path), sig(seed = 1)) is None
    assert yh.load_checkpoint(str(tmp_path), sig(diag = False)) is None
    assert yh.load_checkpoint(str(tmp_path), sig(model = "/other")) is None
    assert yh.load_checkpoint(str(tmp_path), s) is not None


def test_checkpoint_missing_file(tmp_path):
    assert yh.load_checkpoint(str(tmp_path), sig()) is None


def test_checkpoint_no_head(tmp_path):
    s = sig()
    full = collector("a", 4, 8, torch.arange(8.0), 100)
    empty = collector("b", 4, 8)
    empty.hout = None  # a module with no output side
    yh.save_checkpoint(str(tmp_path), s, 3, {"a": full, "b": empty}, None, 0)
    ck = yh.load_checkpoint(str(tmp_path), s)
    assert set(ck["tensors"]) == {"hout:a"}
    assert ck["counts"] == {"a": 100}
    assert ck["head_tokens"] is None


def test_begin_pass_keeps_restored_state():
    c = collector("a", 4, 8, torch.arange(8.0) * 2, 100)
    c.keep_state = True  # as set by the resume path
    c.begin_pass("out")
    assert torch.equal(c.hout, torch.arange(8.0) * 2)
    assert c.count == 100
    assert c.keep_state is False  # consumed by the first begin_pass

    fresh = collector("b", 4, 8)
    fresh.begin_pass("out")
    assert torch.equal(fresh.hout, torch.zeros(8))
    assert fresh.count == 0


def test_resume_is_additive():
    # The checkpointed state is a partial sum with a partial token count; end_pass normalizes by the total,
    # so restored + new must equal a single uninterrupted run
    c = collector("a", 4, 8, torch.arange(1.0, 9.0), 40)
    c.keep_state = True
    c.begin_pass("out")
    d = torch.full((8,), 0.5)
    c.backward("out", d.expand(20, 8))
    c.end_pass("out")
    assert torch.allclose(c.hout, (torch.arange(1.0, 9.0) + 20 * 0.25) / 60)


def test_head_diag_accumulation():
    torch.manual_seed(0)
    grad = torch.randn(4096, 128, dtype = torch.bfloat16)
    d = torch.zeros(128)
    yh.accumulate_head_diag(d, grad)
    # chunked fp32 sum of the bf16 squares, compared against the reference in float32
    assert torch.allclose(d, grad.float().square().sum(0), rtol = 1e-4, atol = 1e-2)
    assert d.shape == (128,)


def test_head_diag_normalization_matches_token_count():
    # head_diag is a plain sum over tokens; main() divides by head_tokens = tokens (rows * cols * samples),
    # the same normalization the collectors apply with end_pass
    torch.manual_seed(1)
    grad = torch.randn(128, 64, dtype = torch.float32)
    d = torch.zeros(64)
    yh.accumulate_head_diag(d, grad)
    assert torch.allclose(d / grad.shape[0], (grad ** 2).mean(0))


def test_mem_available_gb(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal: 16000000 kB\nMemFree: 300000 kB\nMemAvailable: 8123456 kB\n")
    assert yh.mem_available_gb(str(p)) == pytest.approx(8123456 / 1024**2)
    assert yh.mem_available_gb(str(tmp_path / "nope")) is None


PSI_OK = "some avg10=2.50 avg60=1.00 avg300=0.50 total=123\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n"


def test_psi_some_avg10(tmp_path):
    p = tmp_path / "psi"
    p.write_text(PSI_OK)
    assert yh.psi_some_avg10(str(p)) == pytest.approx(2.50)
    assert yh.psi_some_avg10(str(tmp_path / "nope")) is None


def test_ramwatch_warns_below_threshold(tmp_path):
    m = tmp_path / "meminfo"
    m.write_text("MemAvailable: 800000 kB\n")  # ~0.76 GB, under the 1 GB warning threshold
    p = tmp_path / "psi"
    p.write_text(PSI_OK)
    log = []
    w = yh.RamWatch(interval = 0.05, warn_gb = 1.0, meminfo = str(m), psi = str(p), log = log.append)
    w.start()
    time.sleep(0.15)  # several ticks
    assert w.stop() == pytest.approx(800000 / 1024**2)
    # the startup tick and the stop tick are forced; the sub-threshold level is never reported quietly
    assert log and log[0].startswith(" !! RAM:")
    assert all(l.startswith(" !! RAM:") for l in log)
    assert len(log) >= 2  # startup tick + forced stop tick (the mid-run ones are throttled to one a minute)


def test_ramwatch_quiet_when_healthy(tmp_path):
    m = tmp_path / "meminfo"
    m.write_text("MemAvailable: 8000000 kB\n")  # ~7.6 GB
    p = tmp_path / "psi"
    p.write_text(PSI_OK)  # 2.5% pressure: healthy
    log = []
    w = yh.RamWatch(interval = 0.05, warn_gb = 1.0, meminfo = str(m), psi = str(p), log = log.append)
    w.start()
    time.sleep(0.12)
    assert w.stop() == pytest.approx(8000000 / 1024**2)
    # healthy: only the forced ticks (startup and stop) are logged
    assert len(log) == 2
    assert all(l.startswith(" -- RAM:") for l in log)
    assert "min so far" in log[0]


def test_ramwatch_tracks_falling_level(tmp_path):
    m = tmp_path / "meminfo"
    m.write_text("MemAvailable: 8000000 kB\n")
    p = tmp_path / "psi"
    p.write_text(PSI_OK)
    log = []
    w = yh.RamWatch(interval = 0.05, warn_gb = 1.0, meminfo = str(m), psi = str(p), log = log.append)
    w.start()
    time.sleep(0.08)
    m.write_text("MemAvailable: 500000 kB\n")  # drops under the threshold mid-run
    time.sleep(0.12)
    assert w.stop() == pytest.approx(500000 / 1024**2)  # the minimum, not the startup level
    assert any(l.startswith(" !! RAM:") for l in log)


def test_ramwatch_warns_on_psi_pressure(tmp_path):
    # MemAvailable can stay "healthy" while the kernel thrashes (it counts reclaimable page cache as
    # available even when reclaim cannot keep up); the PSI stall share is what actually predicts the OOM
    m = tmp_path / "meminfo"
    m.write_text("MemAvailable: 8000000 kB\n")  # ~7.6 GB: no avail warning
    p = tmp_path / "psi"
    p.write_text("some avg10=42.00 avg60=30.00 avg300=20.00 total=999\nfull avg10=1.00 avg60=0.50 avg300=0.10 total=5\n")
    log = []
    w = yh.RamWatch(interval = 0.05, warn_gb = 1.0, warn_psi = 15.0, meminfo = str(m), psi = str(p), log = log.append)
    w.start()
    time.sleep(0.1)
    assert w.stop() == pytest.approx(8000000 / 1024**2)
    assert any(l.startswith(" !! RAM:") for l in log)


def test_row_cap_changes_signature(tmp_path):
    # A warmup run (-r 3) must never resume from, or clobber the resume point of, the full run's checkpoint
    def ns(rows):
        return argparse.Namespace(
            model_dir = "/model", cal_data = "/cal", layers = None, rows = rows, skip_rows = 0,
            cols = None, sides = "out", diag = True, unweighted = True, samples = 1, temperature = 1.0,
            seed = 0, tf32 = True, pattern = "p", key_prefix = None)
    s_full = yh.checkpoint_signature(ns(None))
    s_warm = yh.checkpoint_signature(ns(3))
    assert s_full != s_warm
    yh.save_checkpoint(str(tmp_path), s_warm, 3, {"a": collector("a", 4, 8, torch.arange(8.0), 30)}, None, 0)
    assert yh.load_checkpoint(str(tmp_path), s_full) is None
    assert yh.load_checkpoint(str(tmp_path), s_warm) is not None


def test_pinned_layers_not_in_signature():
    # Pinned layers only change where the weights live, not what is computed, so they must stay out of the
    # checkpoint signature: resuming with a different --pinned_layers must not reset the run
    def ns(pinned):
        return argparse.Namespace(
            model_dir = "/model", cal_data = "/cal", layers = None, rows = None, skip_rows = 0,
            cols = None, sides = "out", diag = True, unweighted = True, samples = 1, temperature = 1.0,
            seed = 0, tf32 = True, pattern = "p", key_prefix = None, pinned_layers = pinned)
    assert yh.checkpoint_signature(ns(0)) == yh.checkpoint_signature(ns(6))