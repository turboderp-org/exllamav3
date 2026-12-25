"""
Host-side CPU placement for the CPU MoE offload path.

The worker pool (cpu/moe_mul1.cpp Pool) runs one compute thread per physical core, pinned by
default in physical_core_order(): one LP per core first, then every SMT sibling. The parent
process (the thread driving the forward pass, CUDA's driver threads, an API server's executor
threads) is not pinned, so the scheduler can drop it on a worker's LP, where the worker becomes
the straggler at every per-phase barrier of the job. This module plans and applies the host
placement, with the workers pinned or floating alike (the pool reports its topology either way).
"""
import os
import sys
import threading

# Per-thread OpenMP (libgomp) thread cap synced across threads when host affinity is active.
# Under libgomp, torch.set_num_threads() updates the calling thread's TLS nthreads-var and
# the global default for uninitialized future threads, but leaves pre-existing threads (such
# as an API server's generation worker thread) at their old count -- causing severe barrier
# thrashing when those threads are pinned to 1-2 LPs.
# State tuple is (epoch, cap, restore), swapped atomically as an immutable reference.
_HOST_TORCH_STATE: tuple[int, int | None, int | None] = (0, None, None)
_HOST_TORCH_TLS = threading.local()


def set_host_torch_threads_cap(cap: int | None, restore: int | None = None):
    """Set (cap > 0) or clear (cap is None) the PyTorch CPU thread cap for host-pinned
    execution, applying it immediately on the calling thread. Other threads sync on their
    next call to sync_host_torch_threads()."""
    global _HOST_TORCH_STATE
    epoch = _HOST_TORCH_STATE[0] + 1
    _HOST_TORCH_STATE = (epoch, cap, restore)
    sync_host_torch_threads()


def sync_host_torch_threads():
    """Sync the calling thread's PyTorch CPU thread count to the active host-affinity cap
    (or restore it once host affinity has been released). Fast path is a single integer
    check (~30 ns when inactive, ~60-80 ns once synced on this thread)."""
    state = _HOST_TORCH_STATE
    epoch = state[0]
    if epoch == 0:
        return
    tls = _HOST_TORCH_TLS
    if getattr(tls, "epoch", 0) == epoch:
        return
    import torch
    _, cap, restore = state
    if cap is not None:
        cur = torch.get_num_threads()
        if getattr(tls, "orig", None) is None and cur > cap:
            tls.orig = cur
        if cur > cap:
            torch.set_num_threads(cap)
    else:
        orig = getattr(tls, "orig", None)
        if orig is not None:
            tls.orig = None
            torch.set_num_threads(orig)
        elif restore is not None and torch.get_num_threads() < restore:
            torch.set_num_threads(restore)
    tls.epoch = epoch


def _reset_host_torch_threads_state():
    """Reset the process-wide epoch and thread-local sync state (tests only)."""
    global _HOST_TORCH_STATE, _HOST_TORCH_TLS
    _HOST_TORCH_STATE = (0, None, None)
    _HOST_TORCH_TLS = threading.local()


def request_time_slice(us: int) -> bool:
    """
    Ask the Linux scheduler for time slices of `us` microseconds for every thread of this process, and by inheritance
    the ones created later. On a loaded machine a thread that becomes runnable preempts others the sooner the shorter
    its own slice is; its share of the CPU does not change. A job of the expert pool takes 0.1-0.3 ms and waits for its
    last thread, so with the default slice of several milliseconds one thread waiting its turn stalls a whole layer.
    Needs no privileges. Kernels before 6.12 ignore the value. Returns whether it was set.
    """
    import ctypes, platform
    if us <= 0 or not sys.platform.startswith("linux") or platform.machine() != "x86_64":
        return False

    class SchedAttr(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("policy", ctypes.c_uint32), ("flags", ctypes.c_uint64),
                    ("nice", ctypes.c_int32), ("priority", ctypes.c_uint32), ("runtime", ctypes.c_uint64),
                    ("deadline", ctypes.c_uint64), ("period", ctypes.c_uint64),
                    ("util_min", ctypes.c_uint32), ("util_max", ctypes.c_uint32)]

    SCHED_SETATTR, SCHED_GETATTR, SCHED_OTHER, SCHED_BATCH = 314, 315, 0, 3
    syscall = ctypes.CDLL(None, use_errno = True).syscall
    ok = True
    for tid in map(int, os.listdir("/proc/self/task")):
        # Read first: the call replaces nice level and policy too
        attr = SchedAttr()
        size = ctypes.sizeof(attr)
        if syscall(SCHED_GETATTR, tid, ctypes.byref(attr), size, 0) or attr.policy not in (SCHED_OTHER, SCHED_BATCH):
            ok = False
            continue
        attr.size, attr.runtime = size, us * 1000
        ok = syscall(SCHED_SETATTR, tid, ctypes.byref(attr), 0) == 0 and ok
    return ok


def _lp(enc: int) -> int:
    return enc & 0xFFFF


def default_worker_threads(n_physical: int, host_cores: int) -> int:
    """Pool size when nothing explicit is configured: every physical core minus the reserved
    host cores, never below one."""
    return max(1, n_physical - max(0, host_cores))


def parse_host_lps(spec: str) -> list[int] | None:
    """Parse a comma-separated logical-processor list (e.g. '1, 3, 5'). Returns None if empty;
    raises ValueError on non-integer or negative entries."""
    parts = [x.strip() for x in spec.split(",") if x.strip()]
    if not parts:
        return None
    lps = [int(x) for x in parts]
    if any(lp < 0 for lp in lps):
        raise ValueError(f"negative LP in {spec!r}")
    return lps


def plan_host_cpus(order: list[int], n_physical: int, threads: int, host_cores: int) -> list[int] | None:
    """
    LPs (encoded as the pool encodes them) the host process should be confined to, or None
    when no placement is possible or wanted.

    Workers take order[:threads]. Reserved cores are the last `host_cores` physical cores no
    worker occupies; the host gets those cores' LPs and their SMT siblings. On hybrid CPUs
    where non-SMT E-cores are enumerated last (0 < len(siblings) < n_physical), free P-cores
    are preferred over E-cores, falling back to P-core SMT siblings when workers cover every
    P-core. When the workers cover every core the host gets the sibling LPs no worker took
    instead (it shares cores but never an LP with a worker). Multi-group Windows encodings are
    refused: the process-wide affinity API addresses one processor group.
    """
    if host_cores <= 0 or n_physical <= 0 or not order:
        return None
    if any(enc >> 16 for enc in order):
        return None
    primaries = order[:n_physical]
    siblings = order[n_physical:]
    if threads < n_physical:
        # x86 SMT is 2-way and the pool appends siblings in core order: core k's sibling is
        # siblings[k] (absent for cores without SMT, e.g. hybrid E-cores enumerated last).
        # On hybrid CPUs (e.g. Intel P+E), trailing physical cores are slow E-cores; prefer
        # free P-cores first, or P-core SMT siblings when workers occupy every P-core.
        if siblings and len(siblings) < n_physical:
            if threads < len(siblings):
                chosen = range(threads, len(siblings))[-host_cores:]
                return [primaries[k] for k in chosen] + [siblings[k] for k in chosen]
            return list(siblings)
        chosen = range(threads, n_physical)[-host_cores:]
        return [primaries[k] for k in chosen] + [siblings[k] for k in chosen if k < len(siblings)]
    return order[threads:] or None


def process_cpus() -> list[int]:
    """LPs this process may currently run on (Windows: its processor group's mask). Raises
    OSError when the OS refuses."""
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        proc_mask, sys_mask = ctypes.c_size_t(), ctypes.c_size_t()
        if not kernel32.GetProcessAffinityMask(kernel32.GetCurrentProcess(), ctypes.byref(proc_mask), ctypes.byref(sys_mask)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [lp for lp in range(64) if proc_mask.value >> lp & 1]
    return sorted(os.sched_getaffinity(0))


def apply_process_affinity(cpus: list[int]) -> str | None:
    """Confine every thread of this process to `cpus`. Returns None on success, else a reason.
    Threads created later inherit the mask (Windows: process mask; Linux: the creator's)."""
    try:
        if sys.platform == "win32":
            import ctypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            kernel32.SetProcessAffinityMask.restype = ctypes.c_int
            mask = 0
            for enc in cpus:
                lp = _lp(enc)
                if lp >= 64:
                    return f"LP {lp} is outside a single 64-LP Windows processor group"
                mask |= 1 << lp
            if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), mask):
                return f"SetProcessAffinityMask failed (error {ctypes.get_last_error()})"
            return None
        if hasattr(os, "sched_setaffinity"):
            cpu_set = {_lp(enc) for enc in cpus}
            for tid in os.listdir("/proc/self/task"):
                try:
                    os.sched_setaffinity(int(tid), cpu_set)
                except ProcessLookupError:
                    pass   # thread exited between listdir and the call
            return None
        return "no affinity API on this platform"
    except OSError as e:
        return str(e)
