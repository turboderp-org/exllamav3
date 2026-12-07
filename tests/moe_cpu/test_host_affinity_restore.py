"""
Host affinity restore (issue #638): _apply_host_affinity() confines the process to the
worker-free cores and saves the pre-pin mask in _HOST_ORIG_CPUS, but nothing restored it
on unload — later spawned processes inherited the confined mask, and the next CPU MoE
load never replanned. _restore_host_affinity() restores the saved mask and resets the
globals when the last counted host shuts down. Mocked-host tests: no GPU, no model, no
real affinity change (apply_process_affinity is stubbed and its calls recorded).
"""

import pytest

import exllamav3.model.moe_cpu_host as mch

pytestmark = pytest.mark.nogpu

# 4 physical cores, SMT: order = one LP per core, then the siblings (adjacent-pair layout)
ORDER_SMT = [0, 2, 4, 6, 1, 3, 5, 7]


@pytest.fixture
def fresh_host_affinity(monkeypatch):
    calls = []
    monkeypatch.setattr(mch, "apply_process_affinity", lambda cpus: calls.append(list(cpus)) or None)
    monkeypatch.setattr(mch, "process_cpus", lambda: list(range(8)))
    monkeypatch.setattr(mch, "_HOST_AFFINITY_THREADS", None)
    monkeypatch.setattr(mch, "_HOST_ORIG_CPUS", None)
    monkeypatch.setattr(mch, "_HOST_AFFINITY_LIVE", 0)
    monkeypatch.setattr(mch.ext, "exl3_moe_cpu_core_order", lambda: (ORDER_SMT, 4))
    return calls


def test_restore_after_single_host_restores_original_mask(fresh_host_affinity, capsys):
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True
    assert fresh_host_affinity == [[6, 7]]
    assert mch._HOST_ORIG_CPUS == list(range(8))
    assert mch._HOST_AFFINITY_LIVE == 1
    mch._restore_host_affinity()
    assert fresh_host_affinity == [[6, 7], list(range(8))]
    assert mch._HOST_ORIG_CPUS is None
    assert mch._HOST_AFFINITY_THREADS is None
    assert mch._HOST_AFFINITY_LIVE == 0
    assert "restored original mask (LPs [0, 1, 2, 3, 4, 5, 6, 7])" in capsys.readouterr().out


def test_restore_waits_for_last_host(fresh_host_affinity):
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True   # text model
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True   # draft / MTP head
    assert mch._HOST_AFFINITY_LIVE == 2
    mch._restore_host_affinity()   # first host out: placement must stay
    assert fresh_host_affinity == [[6, 7]]
    assert mch._HOST_ORIG_CPUS == list(range(8))
    assert mch._HOST_AFFINITY_THREADS == 3
    mch._restore_host_affinity()   # last host out: mask comes back
    assert fresh_host_affinity == [[6, 7], list(range(8))]
    assert mch._HOST_ORIG_CPUS is None
    assert mch._HOST_AFFINITY_THREADS is None
    assert mch._HOST_AFFINITY_LIVE == 0


def test_restore_without_apply_is_noop(fresh_host_affinity):
    mch._restore_host_affinity()
    assert fresh_host_affinity == []
    assert mch._HOST_ORIG_CPUS is None
    assert mch._HOST_AFFINITY_THREADS is None
    assert mch._HOST_AFFINITY_LIVE == 0


def test_failed_apply_does_not_count_toward_restore(fresh_host_affinity, monkeypatch):
    assert mch._apply_host_affinity(threads = 3, host_cores = 0) is False   # nothing to pin
    mch._restore_host_affinity()
    assert fresh_host_affinity == []
    monkeypatch.setattr(mch, "apply_process_affinity", lambda cpus: "denied")
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is False   # OS refused
    assert mch._HOST_ORIG_CPUS is None
    mch._restore_host_affinity()
    assert mch._HOST_AFFINITY_LIVE == 0


def test_joining_host_does_not_count_without_active_placement(fresh_host_affinity):
    # First host plans nothing (host_cores=0 leaves _HOST_ORIG_CPUS unset); a later host
    # must not join a placement that was never applied
    assert mch._apply_host_affinity(threads = 3, host_cores = 0) is False
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is False
    assert mch._HOST_AFFINITY_LIVE == 0
    mch._restore_host_affinity()
    assert fresh_host_affinity == []


def test_reload_replans_after_restore(fresh_host_affinity):
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True
    mch._restore_host_affinity()
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True   # reload replans
    assert fresh_host_affinity == [[6, 7], list(range(8)), [6, 7]]
    assert mch._HOST_ORIG_CPUS == list(range(8))
    assert mch._HOST_AFFINITY_LIVE == 1


def _counted_host():
    """A host that started (and counted toward the placement) but never spawned a real
    worker: every attribute shutdown() touches, with proc/shm/conn unset."""
    host = object.__new__(mch.MoeCpuHost)
    host.proc = None
    host.started = True
    host.shm = None
    host.conn = None
    host.specs = []
    host.by_key = {}
    host.aux = {}
    host.acked = 0
    host.live_layers = 0
    host.seq = 0
    host.wseq = 0
    host.next_slot = 0
    host.next_wslot = 0
    host.slot_last_seq = [0] * mch.MOE_MAX_SLOTS
    host.wslot_prev_seq = [0] * mch.MOE_MAX_WSLOTS
    host.arena_views = []
    host.layer_blocks = []
    host.layer_auxloc = []
    host._promo = {}
    host.arena_maps = []
    host._arena_pending = None
    host._affinity_counted = True
    return host


def test_shutdown_restores_mask_for_counted_host(fresh_host_affinity):
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True
    host = _counted_host()
    host.shutdown()
    assert fresh_host_affinity == [[6, 7], list(range(8))]
    assert mch._HOST_ORIG_CPUS is None
    assert host._affinity_counted is False
    host.shutdown()   # atexit after the live-layers path: must not double-count
    assert fresh_host_affinity == [[6, 7], list(range(8))]
    assert mch._HOST_AFFINITY_LIVE == 0


def test_shutdown_of_uncounted_host_does_not_restore(fresh_host_affinity):
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True
    host = _counted_host()
    host._affinity_counted = False   # never started: e.g. failed before ensure_started()
    host.shutdown()
    assert fresh_host_affinity == [[6, 7]]
    assert mch._HOST_ORIG_CPUS == list(range(8))
    assert mch._HOST_AFFINITY_LIVE == 1
