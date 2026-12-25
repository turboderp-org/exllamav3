"""
CPU expert-offload host affinity (exllamav3/model/moe_cpu_affinity.py): the native pool pins
worker threads to one LP per physical core; the host process must be kept off those LPs or a
preempted worker stalls every per-phase barrier. These tests cover the topology binding, the
pure placement planner (against hand-worked topologies), and the OS round-trip (against the affinity the OS
reports). No GPU or model needed.
"""

import multiprocessing
import os
import platform
import subprocess
import sys

import pytest

import exllamav3.model.moe_cpu_host as mch
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.model import moe_cpu_affinity as mca
from exllamav3.model.moe_cpu_affinity import (apply_process_affinity, default_worker_threads, parse_host_lps,
                                              plan_host_cpus, process_cpus, sync_host_torch_threads)

pytestmark = pytest.mark.nogpu


def test_core_order_binding_shape():
    # The binding reports the pool's topology whether or not the workers pin to it (the host
    # placement and the worker-count default use it either way)
    order, n_phys = ext.exl3_moe_cpu_core_order()
    ncpu = os.cpu_count() or 1
    assert 1 <= n_phys <= len(order) <= ncpu
    assert len(set(order)) == len(order)
    # Windows entries encode (group << 16) | bit-within-group
    if sys.platform == "win32":
        assert all(0 <= e & 0xFFFF < 64 for e in order)


@pytest.mark.skipif(not sys.platform.startswith("linux") or platform.machine() != "x86_64", reason = "Linux x86-64")
def test_time_slice_is_set_and_inherited():
    # In a child process: the setting would stay with the test runner. Policy and nice level must survive it
    code = (
        "import os, threading, subprocess\n"
        "from exllamav3.model.moe_cpu_affinity import request_time_slice\n"
        "expected = os.nice(3)\n"
        "assert not request_time_slice(0)\n"
        "assert request_time_slice(100)\n"
        "nice = []\n"
        "t = threading.Thread(target = lambda: nice.append(os.getpriority(os.PRIO_PROCESS, threading.get_native_id())))\n"
        "t.start(); t.join()\n"
        "assert nice[0] == os.getpriority(os.PRIO_PROCESS, 0) == expected\n"
        "assert os.sched_getscheduler(0) == os.SCHED_OTHER\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True)
    assert r.returncode == 0, r.stderr


# 4 physical cores, SMT: order = one LP per core, then the siblings (adjacent-pair layout)
ORDER_SMT = [0, 2, 4, 6, 1, 3, 5, 7]
ORDER_NOSMT = [0, 1, 2, 3]


def test_default_threads_reserves_host_cores():
    assert default_worker_threads(n_physical = 12, host_cores = 1) == 11
    assert default_worker_threads(n_physical = 12, host_cores = 0) == 12
    assert default_worker_threads(n_physical = 1, host_cores = 1) == 1   # never below one worker


def test_plan_reserves_last_core_with_both_siblings():
    # 3 workers on cores 0..2 -> host gets core 3 = LPs 6 and 7
    assert plan_host_cpus(ORDER_SMT, 4, threads = 3, host_cores = 1) == [6, 7]


def test_plan_reserves_two_cores():
    assert plan_host_cpus(ORDER_SMT, 4, threads = 2, host_cores = 2) == [4, 6, 5, 7]


def test_plan_more_host_cores_than_free_takes_all_free():
    assert plan_host_cpus(ORDER_SMT, 4, threads = 3, host_cores = 2) == [6, 7]


def test_plan_falls_back_to_free_siblings_when_workers_cover_every_core():
    assert plan_host_cpus(ORDER_SMT, 4, threads = 4, host_cores = 1) == [1, 3, 5, 7]
    # workers spill onto siblings 1 and 3: only the untouched siblings remain
    assert plan_host_cpus(ORDER_SMT, 4, threads = 6, host_cores = 1) == [5, 7]


def test_plan_none_when_nothing_is_free():
    assert plan_host_cpus(ORDER_SMT, 4, threads = 8, host_cores = 1) is None
    assert plan_host_cpus(ORDER_SMT, 4, threads = 9, host_cores = 1) is None
    assert plan_host_cpus(ORDER_NOSMT, 4, threads = 4, host_cores = 1) is None
    assert plan_host_cpus(ORDER_SMT, 4, threads = 3, host_cores = 0) is None
    assert plan_host_cpus([], 0, threads = 3, host_cores = 1) is None


def test_plan_no_smt_reserves_plain_core():
    assert plan_host_cpus(ORDER_NOSMT, 4, threads = 3, host_cores = 1) == [3]


def test_plan_rejects_multi_group_windows_encoding():
    # (group 1 << 16) | bit entries cannot be expressed in a single-group process mask
    assert plan_host_cpus([0, 2, (1 << 16) | 0, (1 << 16) | 2, 1, 3], 4, threads = 3, host_cores = 1) is None


# Hybrid CPU topology: 4 P-cores (SMT) + 4 E-cores (no SMT), n_physical = 8
ORDER_HYBRID = [0, 2, 4, 6, 8, 9, 10, 11, 1, 3, 5, 7]


def test_plan_hybrid_prefers_pcores_over_ecores():
    # Workers take cores 0..5 (all 4 P-cores + 2 E-cores): fall back to P-core SMT siblings
    assert plan_host_cpus(ORDER_HYBRID, 8, threads = 6, host_cores = 2) == [1, 3, 5, 7]
    # Workers leave P-core 3 free: take that idle P-core (primary + sibling), not trailing E-cores
    assert plan_host_cpus(ORDER_HYBRID, 8, threads = 3, host_cores = 1) == [6, 7]
    assert plan_host_cpus(ORDER_HYBRID, 8, threads = 3, host_cores = 5) == [6, 7]
    # Workers leave P-cores 2 and 3 free: take both idle P-cores
    assert plan_host_cpus(ORDER_HYBRID, 8, threads = 2, host_cores = 2) == [4, 6, 5, 7]


def test_parse_host_lps():
    assert parse_host_lps("1, 3, 5") == [1, 3, 5]
    assert parse_host_lps(" , ") is None
    with pytest.raises(ValueError):
        parse_host_lps("1, bad")
    with pytest.raises(ValueError):
        parse_host_lps("-1, 2")


def test_host_affinity_env_lps_override(fresh_host_affinity, monkeypatch):
    monkeypatch.setenv("EXL3_MOE_HOST_LPS", "1, 3, 5")
    # Explicit LP override applies even when host_cores = 0
    mch._apply_host_affinity(threads = 3, host_cores = 0)
    assert fresh_host_affinity == [[1, 3, 5]]


def test_host_affinity_env_lps_empty_falls_back(fresh_host_affinity, monkeypatch):
    monkeypatch.setenv("EXL3_MOE_HOST_LPS", " , ")
    mch._apply_host_affinity(threads = 3, host_cores = 1)
    assert fresh_host_affinity == [[6, 7]]


def test_host_affinity_env_lps_invalid_never_raises(fresh_host_affinity, monkeypatch, capsys):
    monkeypatch.setenv("EXL3_MOE_HOST_LPS", "1, nope")
    mch._apply_host_affinity(threads = 3, host_cores = 1)
    assert fresh_host_affinity == []
    assert mch._HOST_ORIG_CPUS is None
    assert "invalid EXL3_MOE_HOST_LPS" in capsys.readouterr().out


def _current_process_cpus() -> set[int]:
    if sys.platform == "win32":
        import ctypes
        k = ctypes.WinDLL("kernel32", use_last_error = True)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        proc_mask, sys_mask = ctypes.c_size_t(), ctypes.c_size_t()
        assert k.GetProcessAffinityMask(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(proc_mask), ctypes.byref(sys_mask))
        return {i for i in range(64) if proc_mask.value >> i & 1}
    return set(os.sched_getaffinity(0))


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason = "needs two LPs")
def test_apply_process_affinity_round_trip():
    before = _current_process_cpus()
    target = sorted(before)[-1:]          # last LP only
    try:
        assert apply_process_affinity(target) is None
        assert _current_process_cpus() == set(target)
    finally:
        assert apply_process_affinity(sorted(before)) is None
    assert _current_process_cpus() == before


def test_process_cpus_matches_os():
    assert set(process_cpus()) == _current_process_cpus()


def _widen_in_child(cpus, queue):
    # Spawned child of a confined parent: restore the parent's pre-pin mask, report the result
    from exllamav3.model.moe_cpu_affinity import apply_process_affinity, process_cpus
    queue.put((apply_process_affinity(cpus), sorted(process_cpus())))


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason = "needs two LPs")
def test_worker_spawned_after_host_pin_can_restore_full_mask():
    before = sorted(_current_process_cpus())
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    try:
        assert apply_process_affinity(before[-1:]) is None
        proc = ctx.Process(target = _widen_in_child, args = (before, queue))
        proc.start()
    finally:
        assert apply_process_affinity(before) is None
    err, child_cpus = queue.get(timeout = 120)
    proc.join(timeout = 60)
    assert err is None
    assert child_cpus == before


@pytest.fixture
def fresh_host_affinity(monkeypatch):
    calls = []
    orig_threads = mch.torch.get_num_threads()
    mca._reset_host_torch_threads_state()
    monkeypatch.setattr(mch, "apply_process_affinity", lambda cpus: calls.append(list(cpus)) or None)
    monkeypatch.setattr(mch, "process_cpus", lambda: list(range(8)))
    monkeypatch.setattr(mch, "_HOST_AFFINITY_THREADS", None)
    monkeypatch.setattr(mch, "_HOST_ORIG_CPUS", None)
    monkeypatch.setattr(mch, "_HOST_ORIG_TORCH_THREADS", None)
    monkeypatch.setattr(mch, "_HOST_AFFINITY_LIVE", 0)
    monkeypatch.setattr(mch.ext, "exl3_moe_cpu_core_order", lambda: (ORDER_SMT, 4))
    yield calls
    mca._reset_host_torch_threads_state()
    mch.torch.set_num_threads(orig_threads)


def test_tuning_defaults_threads_to_physical_minus_host(monkeypatch):
    monkeypatch.delenv("EXL3_MOE_CPU_THREADS", raising = False)
    monkeypatch.setenv("EXL3_MOE_HOST_CORES", "1")
    tuning = mch.MoeCpuTuning()
    _, n_phys = ext.exl3_moe_cpu_core_order()
    if n_phys:
        assert tuning.threads == max(1, n_phys - 1)
    else:   # topology unreadable: legacy default
        assert tuning.threads == max(1, (os.cpu_count() or 2) // 2)
    assert tuning.host_cores == 1


def test_tuning_host_cores_zero_keeps_legacy_default(monkeypatch):
    monkeypatch.delenv("EXL3_MOE_CPU_THREADS", raising = False)
    monkeypatch.setenv("EXL3_MOE_HOST_CORES", "0")
    assert mch.MoeCpuTuning().threads == max(1, (os.cpu_count() or 2) // 2)


def test_tuning_explicit_threads_wins(monkeypatch):
    monkeypatch.setenv("EXL3_MOE_CPU_THREADS", "3")
    assert mch.MoeCpuTuning().threads == 3


def test_host_affinity_applied_once_per_process(fresh_host_affinity, capsys):
    mch._apply_host_affinity(threads = 3, host_cores = 1)
    mch._apply_host_affinity(threads = 3, host_cores = 1)      # MTP head / draft / reload
    mch._apply_host_affinity(threads = 4, host_cores = 1)      # wider later host: notice only
    assert fresh_host_affinity == [[6, 7]]
    assert mch._HOST_ORIG_CPUS == list(range(8))
    assert mch.torch.get_num_threads() <= 2
    out = capsys.readouterr().out
    assert "host on LPs [6, 7]" in out
    assert "planned for 3 workers" in out


def test_host_affinity_disabled_does_not_pin(fresh_host_affinity):
    mch._apply_host_affinity(threads = 3, host_cores = 0)
    assert fresh_host_affinity == []
    assert mch._HOST_ORIG_CPUS is None


def test_host_affinity_os_failure_leaves_host_unpinned(fresh_host_affinity, monkeypatch, capsys):
    monkeypatch.setattr(mch, "apply_process_affinity", lambda cpus: "denied")
    mch._apply_host_affinity(threads = 3, host_cores = 1)
    assert mch._HOST_ORIG_CPUS is None
    assert "!! CPU MoE host affinity: denied; host threads left unpinned" in capsys.readouterr().out


def test_spawn_hands_pre_pin_mask_to_worker(monkeypatch):
    captured = {}

    class FakeConn:
        def close(self): pass

    class FakeProcess:
        def __init__(self, target, args, daemon):
            captured["target"], captured["args"] = target, args
        def start(self): pass

    class FakeCtx:
        Process = FakeProcess
        @staticmethod
        def Pipe(duplex): return FakeConn(), FakeConn()

    monkeypatch.setattr(mch.multiprocessing, "get_context", lambda method: FakeCtx())
    monkeypatch.setattr(mch.cleanupper, "register_atexit", lambda fn: None)
    monkeypatch.setattr(mch, "_HOST_ORIG_CPUS", [0, 1, 2, 3])
    host = object.__new__(mch.MoeCpuHost)
    host.proc, host.model_dir, host.threads, host.stage_threads, host.pinned = None, "m", 3, 1, False
    host.component = "text"
    host._spawn()
    assert captured["target"] is mch._moe_cpu_child_main
    assert captured["args"][6] == [0, 1, 2, 3]


def _counted_host():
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


def test_restore_host_affinity_and_torch_threads(fresh_host_affinity, capsys):
    mch.torch.set_num_threads(4)
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True   # second host shares placement
    assert mch._HOST_AFFINITY_LIVE == 2
    assert mch.torch.get_num_threads() == 2

    mch._restore_host_affinity()   # first host out: placement stays active
    assert fresh_host_affinity == [[6, 7]]
    assert mch._HOST_AFFINITY_LIVE == 1
    assert mch.torch.get_num_threads() == 2

    mch._restore_host_affinity()   # last host out: mask & torch threads restored
    assert fresh_host_affinity == [[6, 7], list(range(8))]
    assert mch._HOST_ORIG_CPUS is None
    assert mch._HOST_ORIG_TORCH_THREADS is None
    assert mch._HOST_AFFINITY_THREADS is None
    assert mch._HOST_AFFINITY_LIVE == 0
    assert mch.torch.get_num_threads() == 4
    assert "restored original mask (LPs [0, 1, 2, 3, 4, 5, 6, 7])" in capsys.readouterr().out

    # Subsequent reload replans from scratch
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True
    assert fresh_host_affinity == [[6, 7], list(range(8)), [6, 7]]
    assert mch._HOST_AFFINITY_LIVE == 1


def test_restore_host_affinity_edge_cases(fresh_host_affinity, monkeypatch):
    # Restore without apply is a no-op
    mch._restore_host_affinity()
    assert fresh_host_affinity == []
    assert mch._HOST_AFFINITY_LIVE == 0

    # Disabled / failed apply does not count and later host does not join an inactive placement
    assert mch._apply_host_affinity(threads = 3, host_cores = 0) is False
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is False
    assert mch._HOST_AFFINITY_LIVE == 0

    monkeypatch.setattr(mch, "_HOST_AFFINITY_THREADS", None)
    monkeypatch.setattr(mch, "apply_process_affinity", lambda cpus: "denied")
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is False
    assert mch._HOST_ORIG_CPUS is None
    assert mch._HOST_AFFINITY_LIVE == 0


def test_shutdown_host_affinity_refcount(fresh_host_affinity):
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True
    uncounted = _counted_host()
    uncounted._affinity_counted = False
    uncounted.shutdown()
    assert mch._HOST_AFFINITY_LIVE == 1
    assert fresh_host_affinity == [[6, 7]]

    counted = _counted_host()
    counted.shutdown()
    assert fresh_host_affinity == [[6, 7], list(range(8))]
    assert mch._HOST_ORIG_CPUS is None
    assert counted._affinity_counted is False
    counted.shutdown()   # double shutdown (e.g. atexit) must not double-count
    assert fresh_host_affinity == [[6, 7], list(range(8))]
    assert mch._HOST_AFFINITY_LIVE == 0


def test_sync_host_torch_threads_updates_preexisting_and_late_worker_threads(fresh_host_affinity):
    import threading
    import torch

    torch.set_num_threads(4)
    ready = threading.Event()
    check_cap = threading.Event()
    capped = threading.Event()
    check_restore = threading.Event()
    observed = {}

    def preexisting_worker():
        # Initialize OpenMP TLS on this thread before host affinity is applied (like a server worker)
        torch.set_num_threads(4)
        _ = torch.zeros(1024)
        observed["initial"] = torch.get_num_threads()
        ready.set()

        check_cap.wait()
        observed["before_sync"] = torch.get_num_threads()
        sync_host_torch_threads()
        observed["after_cap_sync"] = torch.get_num_threads()
        capped.set()

        check_restore.wait()
        sync_host_torch_threads()
        observed["after_restore_sync"] = torch.get_num_threads()

    t_pre = threading.Thread(target = preexisting_worker)
    t_pre.start()
    ready.wait()

    # Main thread applies host affinity (2 LPs -> cap = 2)
    assert mch._apply_host_affinity(threads = 3, host_cores = 1) is True
    assert torch.get_num_threads() == 2

    check_cap.set()
    capped.wait()
    assert observed["initial"] == 4
    assert observed["after_cap_sync"] == 2

    # Late worker spawned while cap is active also restores cleanly once affinity is released
    late_ready = threading.Event()
    late_restore = threading.Event()
    late_obs = {}

    def late_worker():
        sync_host_torch_threads()
        late_obs["during_cap"] = torch.get_num_threads()
        late_ready.set()
        late_restore.wait()
        sync_host_torch_threads()
        late_obs["after_restore"] = torch.get_num_threads()

    t_late = threading.Thread(target = late_worker)
    t_late.start()
    late_ready.wait()
    assert late_obs["during_cap"] == 2

    mch._restore_host_affinity()
    assert torch.get_num_threads() == 4
    check_restore.set()
    late_restore.set()
    t_pre.join()
    t_late.join()

    assert observed["after_restore_sync"] == 4
    assert late_obs["after_restore"] == 4
