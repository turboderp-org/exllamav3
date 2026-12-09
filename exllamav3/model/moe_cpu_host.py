from __future__ import annotations
import ctypes
import mmap
import os
import queue
import threading
import time
import multiprocessing
from multiprocessing import shared_memory
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

from ..ext import exllamav3_ext as ext
from ..util.backend import MOE_MEMOPS
from ..util.device_copy import host_to_device
from ..util.misc import Cleanupper, install_parent_death_signal
from ..util.shm import check_shm_capacity
from ..util.memory import check_host_memory, windows_memory_status, host_memory_available
from .moe_cpu_affinity import (plan_host_cpus, parse_host_lps, default_worker_threads,
                              apply_process_affinity, process_cpus)
from .model_tp_cuda import (
    cuda_host_register,
    cuda_host_unregister,
    cuda_host_get_device_pointer,
    CUDA_HOST_REGISTER_PORTABLE,
    CUDA_HOST_REGISTER_MAPPED,
)

cleanupper = Cleanupper()

"""
Persistent-worker handoff for CPU-offloaded MoE experts, following the native TP backend's
CPU-helper pattern: one spawned child process owns the expert weights and consumes a job ring in
pinned shared memory. The parent's forward pass never blocks on the CPU: for each offloaded
layer it enqueues, onto the CUDA stream, contiguous D2H copies of the staged inputs, a kernel
publishing the job's sequence number, a blocking kernel that waits for the worker's completion
flag, and the contiguous H2D readback (strided GPU<->CPU copies are forbidden here: torch stages
them host-side at enqueue time, outside stream order, which reads/writes the slots at the wrong
time).

Loading is incremental: the child is spawned at the first layer registration and receives layer
specs over a pipe as the parent's loader reaches each MoE layer, loading the expert tensors
concurrently with the parent's GPU loading. After a module commits on the GPU side (no OOM
rollback), the loader waits for the child's ack for that layer, so the progress bar reflects
combined progress and there is no bulk stall at the end. Re-registering a key (autosplit
rollback retry) returns the existing layer index without reloading.

Shared-memory layout constants mirror cpu/moe_handoff.h.
"""

MOE_JOB_RING = 256
MOE_MAX_SLOTS = 8
MOE_JOB_MAX_EXPERTS = 256   # structural capacity of MoeJob.experts[]; see cpu/moe_handoff.h
# sizeof(MoeJob): 7 uint32 fields + experts[MOE_JOB_MAX_EXPERTS] + seq_hi, all 4-byte
# fields so no compiler padding -- recompute this if the struct's fixed fields ever change
MOE_JOB_BYTES = (7 + MOE_JOB_MAX_EXPERTS + 1) * 4
MOE_JOB_SEQ_HI = 7 + MOE_JOB_MAX_EXPERTS   # u32 index of MoeJob.seq_hi
# Flag width (MOE_FLAG_BITS in cpu/moe_handoff.h): ROCm's stream wait has no cyclic compare, so its
# flags are 64-bit and never wrap; CUDA's are 32-bit and compared cyclically
MOE_FLAG_BITS = 64 if torch.version.hip else 32
MOE_CTRL_JOBS_OFFSET = 384
MOE_SLOT_FLAGS_OFFSET = MOE_CTRL_JOBS_OFFSET + MOE_JOB_RING * MOE_JOB_BYTES
MOE_MAX_WSLOTS = 8
MOE_FLAGS_SIZE = 3 * 64 * MOE_MAX_SLOTS + 2 * 64 * MOE_MAX_WSLOTS
MOE_STAGE_RING = 64
MOE_STAGE_TAIL_OFFSET = MOE_SLOT_FLAGS_OFFSET + MOE_FLAGS_SIZE
MOE_STAGE_HEAD_OFFSET = MOE_STAGE_TAIL_OFFSET + 64
MOE_STAGE_JOBS_OFFSET = MOE_STAGE_TAIL_OFFSET + 128
MOE_CTRL_SIZE = MOE_STAGE_JOBS_OFFSET + MOE_STAGE_RING * MOE_JOB_BYTES


def _set_job_seq(job, seq: int):
    """Sequence number into a job descriptor (u32 view) as its two 32-bit halves"""
    job[0] = seq & 0xFFFFFFFF
    job[MOE_JOB_SEQ_HI] = seq >> 32


def _write_flag(u32: np.ndarray, offset: int, value: int):
    """Host-side write of a handoff flag at a byte offset into the region"""
    if MOE_FLAG_BITS == 64:
        u32[offset // 4 : offset // 4 + 2].view(np.uint64)[0] = value
    else:
        u32[offset // 4] = value & 0xFFFFFFFF


def _align64(x):
    return (x + 63) & ~63


class MoeCpuTuning:
    """
    Tunable knobs for the CPU MoE offload path, collected in one place: env vars are read once
    here (at import time) instead of scattered os.environ.get calls, so a config-file migration
    or an automated sweep only has one object to touch. MoeCpuHost copies the values it needs at
    construction time (plain scalars -- this class is never bound into C++; anything the native
    side needs is propagated explicitly as a call or pipe-message parameter).

    For a same-process sweep, mutate fields on the module-level TUNING singleton before
    constructing each MoeCpuHost (each model load constructs a fresh one); env vars only matter
    at the first import.
    """

    def __init__(self):
        # --- CPU worker / staging ---
        self.num_slots = int(os.environ.get("EXL3_MOE_CPU_SLOTS", 4))
        assert 1 <= self.num_slots <= 8, "EXL3_MOE_CPU_SLOTS must be 1..8 (MOE_MAX_SLOTS in moe_handoff.h)"
        self.cap_rows = int(os.environ.get("EXL3_MOE_CPU_SLOT_ROWS", 64))
        # Physical cores kept free of pool workers for the host process, whether the pool pins
        # its workers (EXL3_MOE_CPU_PIN) or lets them float; the host is confined to them once
        # the worker has started, see moe_cpu_affinity.py. 0 disables the reservation
        self.host_cores = int(os.environ.get("EXL3_MOE_HOST_CORES", 1))
        # Thread count fallback chain ends here; config.infer_params.moe_cpu_threads (or the
        # draft/MTP equivalent) takes precedence per host when set (MoeCpuHost.__init__).
        # Default: physical cores minus host_cores; cpu_count/2 when host_cores is 0 or the
        # topology is unreadable
        order, n_phys = ext.exl3_moe_cpu_core_order()
        # The pools' placement (moe_mul1.cpp): the main one pins the physical-core prefix of the core order, the
        # others its SMT siblings, wrapping around when short
        self.n_phys, self.n_lps = n_phys, len(order)
        self.threads = int(os.environ.get(
            "EXL3_MOE_CPU_THREADS",
            default_worker_threads(n_phys, self.host_cores) if n_phys and self.host_cores > 0
            else max(1, (os.cpu_count() or 2) // 2)))
        self.num_wslots = min(int(os.environ.get("EXL3_MOE_CPU_WSLOTS", 2)), MOE_MAX_WSLOTS)
        self.wslot_size = int(os.environ.get("EXL3_MOE_CPU_WSLOT_MB", 32)) * 1024 * 1024
        self.stage_threads = int(os.environ.get("EXL3_MOE_CPU_STAGE_THREADS", 4))
        # madvise(MADV_HUGEPAGE) on the expert-weight arena chunks: with defrag=madvise (the
        # common default), the kernel does SYNCHRONOUS compaction on first touch of a hinted
        # region once easily-compactable free memory runs low, which can stall loading badly.
        # On Windows the same flag makes each arena chunk attempt MEM_LARGE_PAGES at
        # VirtualAlloc time (no post-hoc promotion exists there), negotiating the request
        # size down per chunk and falling back to a plain mapping per chunk
        self.arena_hugepage = os.environ.get("EXL3_MOE_ARENA_HUGEPAGE", "1") != "0"
        # Packed ("swizzled") expert trellis layout: repacked at arena rehome so the banded
        # CPU kernels' tile groups stream sequentially from DRAM. The group is per matrix and
        # ISA-dependent -- exl3_moe_cpu_swizzle_group is the single rule (band-8 on the
        # AVX-512 tiers, band-2 + planar dwords/halfwords on AVX2, native on scalar).
        # EXL3_MOE_CPU_SWIZZLE=0 restores the native layout everywhere.
        self.swizzle = os.environ.get("EXL3_MOE_CPU_SWIZZLE", "1") != "0"
        # Experts read per deferred-load pass when the worker loads a layer. Each pass is read
        # into loader tensors and then copied into the arena, so this bounds the transient host
        # memory on top of the arena to a slice of a layer instead of the whole layer (~1.2 GiB
        # per layer on a 512-expert model). 0 loads the whole layer in one pass
        self.load_batch_experts = int(os.environ.get("EXL3_MOE_CPU_LOAD_BATCH", 32))

        # --- GPU-streaming prefill ---
        self.stream_t_explicit = "EXL3_MOE_STREAM_T" in os.environ
        self.stream_t = int(os.environ.get("EXL3_MOE_STREAM_T", 8))
        self.stream_fused_t = int(os.environ.get("EXL3_MOE_STREAM_FUSED_T", 256))
        self.stream_min_rows = int(os.environ.get("EXL3_MOE_STREAM_MIN_ROWS", 32))
        self.batch_experts = max(1, min(
            int(os.environ.get("EXL3_MOE_STREAM_BATCH_EXPERTS", 24)), MOE_JOB_MAX_EXPERTS))

        # --- pinned expert arena (experimental, opt-in) ---
        # EXL3_MOE_PINNED_ARENA=1: the worker's expert arena is memfd-backed and shared with the
        # parent, which maps and page-locks it, so streamed prefill DMAs each expert's block
        # straight out of the arena on the copy stream instead of having the worker's stager
        # thread memcpy it into the pinned handoff ring first (the stager is the prefill
        # bottleneck on fully offloaded models). Costs: the arena is registered with CUDA
        # (~0.2 s per GiB at load), and shmem pages only get transparent hugepages when
        # /sys/kernel/mm/transparent_hugepage/shmem_enabled allows it (advise/always/
        # within_size), so on a default (never) system the CPU kernels run on 4K pages;
        # EXL3_MOE_ARENA_HUGE=2m|1g backs the memfd with hugetlbfs pages instead (requires
        # vm.nr_hugepages / hugepages-1048576kB reservations); Windows uses named sections, no
        # hugepage variant.
        self.pinned_arena = os.environ.get("EXL3_MOE_PINNED_ARENA", "0") != "0"
        self.arena_huge = os.environ.get("EXL3_MOE_ARENA_HUGE", "").strip().lower()
        assert self.arena_huge in ("", "2m", "1g"), "EXL3_MOE_ARENA_HUGE must be 2m or 1g"
        if self.arena_huge and os.name == "nt":
            raise RuntimeError("EXL3_MOE_ARENA_HUGE is Linux-only (hugetlbfs memfd); unset it on Windows")
        # Batched reconstruct tier for the streamed heavy experts (see moe_batch_recon.py):
        # experts too hot for the fused kernel are dequantized in groups with one launch per
        # projection and run through padded bmm. EXL3_MOE_STREAM_BATCH_RECON=0 restores the
        # per-expert loop
        self.stream_batch_recon = os.environ.get("EXL3_MOE_STREAM_BATCH_RECON", "1") != "0"
        # Fused-tier row tiles (32 / 64-row kernel instances per expert range), as EXL3_MOE_MTILE
        # on the GPU side
        self.mtile = os.environ.get("EXL3_MOE_MTILE", "1") != "0"

        # CPU kernel tier selection policy (EXL3_MOE_CPU_TIER):
        #   auto (default): sub-1s mini-benchmark of all hardware-supported SIMD tiers on worker
        #                   startup, picking the fastest tier for the active layout & thread count.
        #   heuristic:      static highest-supported tier (vbmi > vnni > bw > avx2 > scalar).
        #   <tier name>:    pin a specific tier (scalar, avx2, bw, vnni, vbmi).
        # When EXL3_MOE_CPU_MAX_ISA is set without EXL3_MOE_CPU_TIER, default to heuristic so
        # legacy ISA-cap tests and scripts always exercise the exact tier they capped to.
        tier_env = os.environ.get("EXL3_MOE_CPU_TIER", "").strip().lower()
        if tier_env:
            self.tier_mode = tier_env
        elif os.environ.get("EXL3_MOE_CPU_MAX_ISA", "").strip():
            self.tier_mode = "heuristic"
        else:
            self.tier_mode = "auto"

        # --- debug / kill switches ---
        self.stream_debug = bool(os.environ.get("EXL3_MOE_STREAM_DEBUG"))
        self.cpu_prof = bool(os.environ.get("EXL3_MOE_CPU_PROF"))
        self.memops = MOE_MEMOPS

        # --- in-process worker / bounded pinning & cold-tail tier ---
        self.inprocess = (os.name != "nt") and (os.environ.get("EXL3_MOE_INPROCESS", "1") != "0")
        self.pinned_max_mib = max(0, int(os.environ.get("EXL3_MOE_PINNED_MAX_MIB", 0)))
        self.arena_chunk_mb = max(4, int(os.environ.get("EXL3_MOE_ARENA_CHUNK_MB", 256)))
        self.ram_budget_mb = os.environ.get("EXL3_MOE_RAM_BUDGET_MB", "").strip()
        self.cold_slots = max(1, int(os.environ.get("EXL3_MOE_COLD_SLOTS", 16)))


TUNING = MoeCpuTuning()
ext.exl3_moe_cpu_set_memops(TUNING.memops)

# Host placement is per process: planned for the first started host's worker count and kept
# for later hosts (MTP head, draft model, reload). Workers spawned after it restore the
# pre-pin mask (_HOST_ORIG_CPUS) so their pool can pin outside the host's LPs. The placement
# is released by _restore_host_affinity() when the last counted host shuts down, so the
# process-wide mask does not leak into processes spawned afterwards (or into a later load,
# which then replans from the full mask instead of reusing a stale one)
_HOST_AFFINITY_THREADS: int | None = None
_HOST_ORIG_CPUS: list[int] | None = None
_HOST_ORIG_TORCH_THREADS: int | None = None
_HOST_AFFINITY_LIVE: int = 0

# Resolved CPU kernel tier for this process (shared across parent, worker(s), and reloads so
# every layer's packed trellis layout matches the parent's GPU unswizzle/swap views)
_RESOLVED_TIER: str | None = None
_RESOLVED_TIER_TIMINGS: list[tuple[str, float]] = []


def _apply_host_affinity(threads: int, host_cores: int) -> bool:
    """Confine the host process to the CPUs the worker pool leaves free. Never raises: an OS
    failure leaves the host unpinned with a notice. Returns True when this host joined the
    process-wide placement (its shutdown must release it via _restore_host_affinity), False
    when no placement is active for this host."""
    global _HOST_AFFINITY_THREADS, _HOST_ORIG_CPUS, _HOST_ORIG_TORCH_THREADS, _HOST_AFFINITY_LIVE
    if _HOST_AFFINITY_THREADS is not None:
        if threads > _HOST_AFFINITY_THREADS:
            print(f" -- CPU MoE host affinity: placement planned for {_HOST_AFFINITY_THREADS} workers, "
                  f"kept for a {threads}-thread worker")
        if _HOST_ORIG_CPUS is None:
            return False
        _HOST_AFFINITY_LIVE += 1
        return True
    _HOST_AFFINITY_THREADS = threads
    env_lps = os.environ.get("EXL3_MOE_HOST_LPS", "").strip()
    if env_lps:
        try:
            cpus = parse_host_lps(env_lps)
        except ValueError as e:
            print(f" !! CPU MoE host affinity: invalid EXL3_MOE_HOST_LPS ({e}); host threads left unpinned")
            return False
    else:
        cpus = None
    if cpus is None:
        order, n_phys = ext.exl3_moe_cpu_core_order()
        cpus = plan_host_cpus(order, n_phys, threads, host_cores)
        if cpus is None:
            if host_cores > 0 and n_phys:
                print(" -- CPU MoE host affinity: no LP free of workers in one processor group; "
                      "host threads left unpinned")
            return False
    try:
        orig = process_cpus()
    except OSError as e:
        print(f" !! CPU MoE host affinity: {e}; host threads left unpinned")
        return False
    err = apply_process_affinity(cpus)
    if err is not None:
        print(f" !! CPU MoE host affinity: {err}; host threads left unpinned")
        return False
    _HOST_ORIG_CPUS = orig
    _HOST_AFFINITY_LIVE = 1
    # Cap PyTorch's CPU OpenMP pool to the host's pinned LP budget: leaving 24+ libgomp/vcomp
    # threads spinning on 1-2 LPs causes catastrophic barrier thrashing on CPU tensor ops
    # (e.g. TableEmbedding / RAM RowTable index_select & unique at 32k tokens)
    host_threads = max(1, len(cpus))
    cur_torch_threads = torch.get_num_threads()
    if cur_torch_threads > host_threads:
        _HOST_ORIG_TORCH_THREADS = cur_torch_threads
        torch.set_num_threads(host_threads)
    print(f" -- CPU MoE host affinity: host on LPs {[enc & 0xFFFF for enc in cpus]}")
    return True


def _restore_host_affinity():
    """Release one host's share of the process-wide placement. When the last counted host
    shuts down, restore the mask _apply_host_affinity() saved and reset the globals, so a
    later load replans and processes spawned afterwards no longer inherit the confined
    mask. Never raises: a failed restore leaves a notice and the globals reset."""
    global _HOST_AFFINITY_THREADS, _HOST_ORIG_CPUS, _HOST_ORIG_TORCH_THREADS, _HOST_AFFINITY_LIVE
    if _HOST_AFFINITY_LIVE <= 0:
        return
    _HOST_AFFINITY_LIVE -= 1
    if _HOST_AFFINITY_LIVE > 0 or _HOST_ORIG_CPUS is None:
        return
    orig = _HOST_ORIG_CPUS
    orig_torch_threads = _HOST_ORIG_TORCH_THREADS
    _HOST_ORIG_CPUS = None
    _HOST_ORIG_TORCH_THREADS = None
    _HOST_AFFINITY_THREADS = None
    err = apply_process_affinity(orig)
    if orig_torch_threads is not None:
        torch.set_num_threads(orig_torch_threads)
    if err is not None:
        print(f" !! CPU MoE host affinity: could not restore original mask: {err}")
    else:
        print(f" -- CPU MoE host affinity: restored original mask (LPs {[enc & 0xFFFF for enc in orig]})")


# memfd_create only ships in CPython when the interpreter was built against glibc >= 2.27; conda
# and manylinux-built interpreters lack it (and the os.MFD_* constants) even on kernels that
# have had the syscall since 4.17 (PR #341 discussion). Resolve it at runtime instead: os first,
# then libc's symbol, then the raw syscall by architecture. The MFD_* values are kernel ABI
MFD_CLOEXEC = 0x0001
MFD_HUGETLB = 0x0004
MFD_HUGE_2MB = 21 << 26
MFD_HUGE_1GB = 30 << 26
_MEMFD_SYSCALL = {"x86_64": 319, "aarch64": 279, "riscv64": 279, "loongarch64": 279,
                  "ppc64le": 360, "ppc64": 360, "s390x": 350, "i686": 356, "armv7l": 385}


def _memfd_via_libc(name: str, flags: int) -> int:
    """libc's memfd_create symbol (any glibc >= 2.27 / musl >= 1.1.20 at runtime)"""
    import ctypes
    libc = ctypes.CDLL(None, use_errno = True)
    fn = libc.memfd_create   # AttributeError when the runtime libc predates it
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    fd = fn(name.encode(), flags)
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


def _memfd_via_syscall(name: str, flags: int) -> int:
    """Raw memfd_create syscall, for a runtime libc without the wrapper"""
    import ctypes
    nr = _MEMFD_SYSCALL.get(os.uname().machine)
    if nr is None:
        raise RuntimeError(f"no memfd_create syscall number known for {os.uname().machine}")
    libc = ctypes.CDLL(None, use_errno = True)
    libc.syscall.restype = ctypes.c_long
    fd = libc.syscall(ctypes.c_long(nr), ctypes.c_char_p(name.encode()), ctypes.c_uint(flags))
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return int(fd)


def _memfd_create(name: str, flags: int = 0) -> int:
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, flags)
    try:
        return _memfd_via_libc(name, flags)
    except AttributeError:
        pass
    try:
        return _memfd_via_syscall(name, flags)
    except RuntimeError as e:
        raise RuntimeError(
            f"CPU MoE pinned arena: this Python build has no os.memfd_create and no fallback "
            f"applies ({e}). Unset EXL3_MOE_PINNED_ARENA to use the staged path.") from e


# Windows large pages: there is no madvise/promotion path, so MEM_LARGE_PAGES must be requested
# at VirtualAlloc time. That requires SeLockMemoryPrivilege enabled on this process's token
# (the privilege is granted-but-disabled by default for accounts that have it), and the size
# must be a multiple of GetLargePageMinimum() (2 MiB on x64). Large pages are committed and
# non-pageable, so allocation can fail on a fragmented or busy system -- callers fall back to
# a plain anonymous mapping per chunk. A failed request is expensive to repeat (the kernel
# searches for contiguous memory each time) and contiguity does not come back during a load,
# so the arena remembers how far down the size ladder it had to go (see _HugeArena._new_chunk).

_WIN32_LARGE_PAGE_SUPPORT = None


def _win32_enable_lock_memory_privilege() -> bool:
    """Best-effort SeLockMemoryPrivilege enable on the current process token. Returns True
    only when the privilege ends up enabled."""
    import ctypes
    from ctypes import wintypes

    TOKEN_ADJUST_PRIVILEGES = 0x0020
    SE_PRIVILEGE_ENABLED = 0x00000002

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class LUID_AND_ATTRIBUTES(ctypes.Structure):
        _fields_ = [("Luid", LUID), ("Attributes", wintypes.DWORD)]

    class TOKEN_PRIVILEGES(ctypes.Structure):
        _fields_ = [("PrivilegeCount", wintypes.DWORD),
                    ("Privileges", LUID_AND_ATTRIBUTES * 1)]

    advapi32 = ctypes.WinDLL("advapi32", use_last_error = True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    # GetCurrentProcess returns the -1 pseudo-handle; without a pointer-sized restype ctypes
    # truncates it to 32 bits and OpenProcessToken fails with ERROR_INVALID_HANDLE
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi32.LookupPrivilegeValueW.argtypes = [
        wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.POINTER(LUID)]
    advapi32.AdjustTokenPrivileges.argtypes = [
        wintypes.HANDLE, wintypes.BOOL, ctypes.POINTER(TOKEN_PRIVILEGES),
        wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(
            kernel32.GetCurrentProcess(),
            TOKEN_ADJUST_PRIVILEGES,
            ctypes.byref(token)):
        return False
    try:
        luid = LUID()
        if not advapi32.LookupPrivilegeValueW(None, "SeLockMemoryPrivilege", ctypes.byref(luid)):
            return False
        tp = TOKEN_PRIVILEGES()
        tp.PrivilegeCount = 1
        tp.Privileges[0] = LUID_AND_ATTRIBUTES(luid, SE_PRIVILEGE_ENABLED)
        advapi32.AdjustTokenPrivileges(token, False, ctypes.byref(tp), 0, None, None)
        # AdjustTokenPrivileges returns success even when it silently dropped privileges it
        # couldn't assign; GetLastError distinguishes full assignment from partial
        return ctypes.get_last_error() == 0
    finally:
        kernel32.CloseHandle(token)


def _win32_large_page_alloc(size: int, min_size: int):
    """Allocate MEM_LARGE_PAGES memory of up to `size` bytes, halving the request on each
    failure down to `min_size`, and return the largest buffer obtained (a ctypes byte array
    bound to the allocation -- buffer-protocol compatible, so it drops into the same
    memoryview / torch.frombuffer consumers as an mmap object), or None when even `min_size`
    cannot be supplied. A large request needs that many physically contiguous 2 MiB regions,
    which a fragmented or busy system often cannot supply even when smaller runs exist, so a
    shrunken chunk is still a win over falling back to 4K pages outright. A weakref.finalize
    on the array issues VirtualFree(MEM_RELEASE) when the last reference dies, giving the
    chunk the same free-on-GC lifetime semantics as an mmap object."""
    import ctypes
    import weakref

    global _WIN32_LARGE_PAGE_SUPPORT
    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    kernel32.GetLargePageMinimum.restype = ctypes.c_size_t

    if _WIN32_LARGE_PAGE_SUPPORT is None:
        large_page_min = kernel32.GetLargePageMinimum()
        _WIN32_LARGE_PAGE_SUPPORT = bool(large_page_min) and _win32_enable_lock_memory_privilege()
        if not _WIN32_LARGE_PAGE_SUPPORT and os.environ.get("EXL3_MOE_ARENA_DEBUG"):
            print(" -- arena: MEM_LARGE_PAGES unavailable "
                  f"(GetLargePageMinimum={large_page_min}, SeLockMemoryPrivilege "
                  "not enabled); arena chunks will use regular pages", flush = True)
    if not _WIN32_LARGE_PAGE_SUPPORT:
        return None

    granularity = kernel32.GetLargePageMinimum()
    MEM_RESERVE = 0x2000
    MEM_COMMIT = 0x1000
    MEM_LARGE_PAGES = 0x20000000
    PAGE_READWRITE = 0x04
    kernel32.VirtualAlloc.restype = ctypes.c_void_p
    kernel32.VirtualAlloc.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
    kernel32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]

    want = (size + granularity - 1) // granularity * granularity
    floor = (min_size + granularity - 1) // granularity * granularity
    addr = None
    while True:
        addr = kernel32.VirtualAlloc(
            None, want, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE)
        if addr or want <= floor:
            break
        want = max(want >> 1, floor)
    if not addr:
        return None
    buf = (ctypes.c_uint8 * want).from_address(addr)
    weakref.finalize(buf, kernel32.VirtualFree, ctypes.c_void_p(addr), 0, 0x8000)  # MEM_RELEASE
    if want < size and os.environ.get("EXL3_MOE_ARENA_DEBUG"):
        print(f" -- arena: MEM_LARGE_PAGES negotiated down to {want >> 20} MiB "
              f"(asked {size >> 20} MiB)", flush = True)
    return buf


def _fractional_native_subset(native, q, p, e):
    """Native halfwords for planes[..., p::2, e::2], retaining the tile-prefix strides."""
    # q is odd: the even plane/lane steps leave xor 1 entirely in the start index.
    return native.as_strided(
        native.shape[:-1] + ((q - p + 1) // 2, 4),
        native.stride()[:-1] + (2, 2 * q),
        native.storage_offset() + ((q * e + p) ^ 1))


def _copy_repacked(dst, tensor, group, planar):
    """Copy a [k/16, n/16, 16K] trellis tensor into a same-shape view, applying the packed
    CPU layout (exl3_moe_cpu_swizzle_group / exl3_moe_cpu_planar_layout): tile (kt, nt) moves
    to (nt/group, kt, nt%group). Integer planar tiles transpose dword w to 8*(w%bits) + w//bits.
    Fractional planar tiles use Q = 2*bits+1 halfword planes, with chronological halfword j
    packed at 8*(j%Q) + j//Q from native[j ^ 1] (no byte swap within a halfword).
    Copies write directly into `dst` on the caller's CPU/CUDA stream, without a full-tensor
    temporary. Group 0 is a plain copy."""
    tk, tn, ps = tensor.shape
    if not group:
        dst.copy_(tensor)
    elif planar and ps % 16 == 8:
        assert group == 2, "fractional planar layout requires group 2"
        q = ps // 8
        native = tensor.view(tk, tn // group, group, ps).permute(1, 0, 2, 3)
        planes = dst.view(tn // group, tk, group, q, 8)
        if q == 3 and dst.device.type == "cpu" and tensor.device.type == "cpu":
            # Measurements favor six single-plane copies for 1.5-bit CPU-to-CPU.
            # The even 2*q step keeps xor 1 in start, preserving the byte mapping
            # in bounded four-halfword slices.
            for p in range(q):
                for e in range(2):
                    start = (q * e + p) ^ 1
                    planes[..., p, e::2].copy_(native[..., start::2 * q])
        else:
            for p in range(2):
                for e in range(2):
                    planes[..., p::2, e::2].copy_(_fractional_native_subset(native, q, p, e))
    elif planar:
        wd = ps // 2
        dst.view(torch.int32).view(tn // group, tk, group, wd // 8, 8).copy_(
            tensor.view(torch.int32).view(tk, tn // group, group, 8, wd // 8).permute(1, 0, 2, 4, 3))
    else:
        dst.view(tn // group, tk, group, ps).copy_(
            tensor.view(tk, tn // group, group, ps).permute(1, 0, 2, 3))


def _copy_unpacked(dst, packed, group, planar):
    """The inverse of _copy_repacked: a packed-layout [k/16, n/16, 16K] view back to native
    tile order (and integer dword / fractional halfword order) directly in `dst`.
    Fractional native halfword h comes from packed[8*((h ^ 1)%Q) + (h ^ 1)//Q]."""
    tk, tn, ps = dst.shape
    if not group:
        dst.copy_(packed)
    elif planar and ps % 16 == 8:
        assert group == 2, "fractional planar layout requires group 2"
        q = ps // 8
        native = dst.view(tk, tn // group, group, ps)
        planes = packed.view(tn // group, tk, group, q, 8).permute(1, 0, 2, 3, 4)
        if q == 3 and dst.device.type == "cpu" and packed.device.type == "cpu":
            for p in range(q):
                for e in range(2):
                    start = (q * e + p) ^ 1
                    native[..., start::2 * q].copy_(planes[..., p, e::2])
        else:
            for p in range(2):
                for e in range(2):
                    _fractional_native_subset(native, q, p, e).copy_(planes[..., p::2, e::2])
    elif planar:
        wd = ps // 2
        dst.view(torch.int32).view(tk, tn // group, group, 8, wd // 8).copy_(
            packed.view(torch.int32).view(tn // group, tk, group, wd // 8, 8).permute(1, 0, 2, 4, 3))
    else:
        dst.view(tk, tn // group, group, ps).copy_(
            packed.view(tn // group, tk, group, ps).permute(1, 0, 2, 3))


class _HugeArena:
    """
    Growable pool of large mmap chunks that expert weights are copied into, so hugepage
    promotion (see promote_hugepages) has few, large regions to work with instead of
    thousands of separate small (sub-2MB) loader allocations
    """
    _DEFAULT_CHUNK_BYTES = 1 << 30   # sentinel for un-overridden CHUNK_BYTES
    CHUNK_BYTES = 1 << 30   # 1 GiB
    SHARED_CHUNK_BYTES = max(4, int(os.environ.get("EXL3_MOE_ARENA_CHUNK_MB", 256))) << 20
    WIN32_LARGE_FLOOR = 64 << 20   # smallest MEM_LARGE_PAGES chunk worth having (Windows)
    CHECK_STEP = 256 << 20   # host-memory guard granularity for lazily committed chunks

    def __init__(self, shared = False, huge = "", conn = None, chunk_bytes = None, on_chunk_sealed = None):
        """shared: back each chunk with shared memory and publish it over `conn` as
        ("chunk", index, size, name) so the parent can map the same pages and page-lock them
        for DMA: Linux sends a memfd descriptor after the message (SCM_RIGHTS, name = None),
        Windows a named pagefile section. huge: "2m"/"1g" requests hugetlbfs memfds (Linux)."""
        self.shared = shared
        self.huge = huge
        self.conn = conn
        self._chunk_bytes_override = chunk_bytes
        self.on_chunk_sealed = on_chunk_sealed
        self.chunks = []
        self.used_bytes = []
        self._cur_fd = None
        self.cur = None
        self.cur_off = 0
        # A private anonymous chunk (Linux, not shared) only takes RAM for the pages rehome()
        # writes, and the last chunk of a load is usually mostly unused, so the host-memory
        # guard runs on bytes written (in CHECK_STEP slices) rather than on whole chunks.
        # Shared, hugetlb and Windows chunks are committed up front and keep the per-chunk check
        self.lazy = not shared and os.name != "nt"
        self.written = 0
        self.checked = 0
        self.win32_large_bytes = 0   # bytes of chunks backed by MEM_LARGE_PAGES (Windows)
        # Largest MEM_LARGE_PAGES request still worth making (Windows), None until the first
        # attempt: the size the last chunk was served at, or below the smallest size that failed
        self.win32_large_ceiling = None

    def _effective_chunk_bytes(self):
        if self.CHUNK_BYTES != _HugeArena._DEFAULT_CHUNK_BYTES:
            return self.CHUNK_BYTES
        if self._chunk_bytes_override is not None:
            return self._chunk_bytes_override
        if self.shared and not self.huge and os.name != "nt":
            return self.SHARED_CHUNK_BYTES
        return self.CHUNK_BYTES

    def _seal_current_chunk(self):
        if self.cur is None:
            return None
        idx = len(self.chunks) - 1
        # Round used tail up to 2 MiB to preserve hugepage alignment while freeing/skipping
        # pinning on unused chunk tails
        used = (min(len(self.cur), (self.cur_off + (2 << 20) - 1) & ~((2 << 20) - 1))
                if self.cur_off else min(len(self.cur), 4096))
        while len(self.used_bytes) <= idx:
            self.used_bytes.append(used)
        self.used_bytes[idx] = used
        if self._cur_fd is not None:
            if not self.huge and used < len(self.cur):
                try:
                    os.ftruncate(self._cur_fd, used)
                except OSError:
                    pass
            try:
                os.close(self._cur_fd)
            except OSError:
                pass
            self._cur_fd = None
        if self.on_chunk_sealed is not None:
            self.on_chunk_sealed(idx, used)
        return idx, used

    def seal_last_chunk(self):
        return self._seal_current_chunk()

    def release(self):
        if self._cur_fd is not None:
            try:
                os.close(self._cur_fd)
            except OSError:
                pass
            self._cur_fd = None
        self.cur = None
        chunks, self.chunks = self.chunks, []
        return chunks

    def _new_chunk(self, min_bytes):
        self._seal_current_chunk()
        size = max(self._effective_chunk_bytes(), (min_bytes + (2 << 20) - 1) & ~((2 << 20) - 1))
        if not self.lazy:
            check_host_memory(size, f"CPU MoE expert arena chunk {len(self.chunks)} "
                                    f"({(sum(len(c) for c in self.chunks) + size) >> 20} MiB in total)")
        if self.shared and os.name == "nt":
            # Named pagefile-backed section as a plain mmap (a SharedMemory owner's finalizer
            # trips on the layer tensors' exports at worker exit). It charges commit and gets
            # page-locked by the parent, so both free RAM and commit must cover the chunk
            index = len(self.chunks)
            avail_phys, avail_commit = windows_memory_status()
            if size > min(avail_phys, avail_commit):
                raise RuntimeError(
                    f"CPU MoE pinned arena: chunk {index} needs {size >> 20} MiB, but only "
                    f"{avail_phys >> 20} MiB of physical RAM and {avail_commit >> 20} MiB of commit "
                    f"are available. Free RAM, offload fewer experts, or unset EXL3_MOE_PINNED_ARENA.")
            name = f"exl3_moe_arena_{os.getpid()}_{index}"
            try:
                m = mmap.mmap(-1, size, tagname = name)
            except OSError as e:
                raise RuntimeError(
                    f"CPU MoE pinned arena: cannot create the {size >> 20} MiB section for chunk "
                    f"{index} ({e.strerror}). Free RAM or commit, or unset EXL3_MOE_PINNED_ARENA.") from e
            if self.conn is not None:
                self.conn.send(("chunk", index, size, name))
        elif self.shared:
            flags = 0
            if self.huge == "1g":
                size = (size + (1 << 30) - 1) & ~((1 << 30) - 1)
                flags = MFD_HUGETLB | MFD_HUGE_1GB
            elif self.huge == "2m":
                flags = MFD_HUGETLB | MFD_HUGE_2MB
            fd = _memfd_create(f"exl3_moe_arena_{len(self.chunks)}", flags)
            try:
                if self.huge:
                    # Preallocate hugetlbfs pages up front to fail cleanly on insufficient reservation
                    os.posix_fallocate(fd, 0, size)
                else:
                    # Sparse size for non-hugetlb memfd; trimmed to exact used tail on seal
                    os.ftruncate(fd, size)
                m = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            except OSError as e:
                os.close(fd)
                raise RuntimeError(
                    f"CPU MoE pinned arena: cannot allocate a {size >> 20} MiB "
                    f"{'hugetlb ' if self.huge else ''}memfd chunk ({e.strerror}). "
                    + ("Reserve hugepages (vm.nr_hugepages / hugepages-1048576kB) or unset "
                       "EXL3_MOE_ARENA_HUGE." if self.huge else
                       "Check the memory cgroup limit, or unset EXL3_MOE_PINNED_ARENA.")) from e
            if not self.huge and TUNING.arena_hugepage:
                # Honoured only where shmem_enabled permits (advise/always/within_size)
                try:
                    m.madvise(mmap.MADV_HUGEPAGE)
                except Exception:
                    pass
            if self.conn is not None:
                # SCM_RIGHTS over the pipe's socketpair. socket.send_fds rather than
                # multiprocessing.reduction.send_handle: the latter blocks for an
                # acknowledgement byte, which would stall the worker's loading until the
                # parent next pumps the pipe
                import socket
                self.conn.send(("chunk", len(self.chunks), size, None))
                with socket.socket(fileno = os.dup(self.conn.fileno())) as sock:
                    socket.send_fds(sock, [b"F"], [fd])
            if self.conn is not None and not self.huge:
                self._cur_fd = fd
            else:
                os.close(fd)
        elif os.name == "nt":
            # mmap.MAP_PRIVATE / mmap.PROT_* don't exist on Windows; an anonymous mapping is
            # writable by default there. Windows has no post-hoc hugepage promotion, so the
            # EXL3_MOE_ARENA_HUGEPAGE knob is honoured here instead: each chunk first tries a
            # MEM_LARGE_PAGES VirtualAlloc (needs SeLockMemoryPrivilege and physically
            # contiguous 2 MiB regions), halving the request down to 64 MiB -- and no lower
            # than what the placement needs -- before falling back to a plain mapping, still
            # at full chunk size since regular pages have no contiguity constraint. Later
            # chunks start at the size the previous one was served at instead of walking the
            # ladder from the top again, and stop asking once the smallest size has failed
            m = None
            if TUNING.arena_hugepage:
                floor = max(self.WIN32_LARGE_FLOOR, min_bytes)
                ceiling = self.win32_large_ceiling
                if ceiling is None or ceiling >= floor:
                    m = _win32_large_page_alloc(size if ceiling is None else min(size, ceiling), floor)
                    self.win32_large_ceiling = len(m) if m is not None else floor // 2
            if m is not None:
                self.win32_large_bytes += len(m)
            else:
                m = mmap.mmap(-1, size)
        else:
            m = mmap.mmap(-1, size, mmap.MAP_PRIVATE, mmap.PROT_READ | mmap.PROT_WRITE)
        self.chunks.append(m)
        self.used_bytes.append(size)
        self.cur = m
        self.cur_off = 0
        if os.environ.get("EXL3_MOE_ARENA_DEBUG"):
            total = sum(len(c) for c in self.chunks)
            print(f" -- arena: new chunk {len(m)/1e6:.1f} MB, {len(self.chunks)} chunks, "
                  f"{total/1e9:.3f} GB total", flush = True)

    def reserve(self, nbytes):
        """Make sure the next `nbytes` of rehomes land contiguously in the current chunk;
        returns the (chunk index, byte offset) they will start at"""
        aligned = (nbytes + 63) & ~63
        if self.cur is None or self.cur_off + aligned > len(self.cur):
            self._new_chunk(aligned)
        return len(self.chunks) - 1, self.cur_off

    def promote_hugepages(self):
        """One-shot MADV_COLLAPSE (Linux 6.1+) over each chunk, meant to run once after all
        expert weights are loaded. Deliberately NOT done via a live MADV_HUGEPAGE hint during the
        per-tensor writes in rehome(): with the common defrag=madvise policy, that hint makes the
        kernel do SYNCHRONOUS compaction on every first touch of a hinted region once easily-
        compactable free memory runs low, which turned into multi-second stalls per offloaded
        layer partway through a large model's load. A single explicit collapse pass after
        loading gets the same steady-state throughput benefit without blocking incremental
        per-layer progress. Best-effort: silently leaves chunks at 4K pages if collapse fails or
        the kernel doesn't support it."""
        import mmap, os, time
        if not TUNING.arena_hugepage:
            return
        if os.name == "nt":
            # MEM_LARGE_PAGES is decided at VirtualAlloc time (see _new_chunk); there is no
            # promotion step to run here, only coverage to report. Large pages are locked in
            # RAM, which the user did not ask for explicitly, so say so whenever they are in
            # use; an account without the privilege gets regular pages and no message
            total = sum(len(c) for c in self.chunks)
            if self.win32_large_bytes:
                print(f" -- CPU MoE arena: {self.win32_large_bytes/1e9:.2f} GB of {total/1e9:.2f} GB "
                      f"on large pages (locked in RAM, never paged out; set "
                      f"EXL3_MOE_ARENA_HUGEPAGE=0 to use regular pages)", flush = True)
            elif _WIN32_LARGE_PAGE_SUPPORT and total:
                print(" -- CPU MoE arena: no large pages could be allocated, using regular pages "
                      "(physical memory is too fragmented; large pages are usually available "
                      "again after a reboot)", flush = True)
            return
        collapse = getattr(mmap, "MADV_COLLAPSE", 25)
        t0 = time.perf_counter()
        for c in self.chunks:
            try:
                c.madvise(collapse)
            except Exception:
                pass
        if os.environ.get("EXL3_MOE_ARENA_DEBUG"):
            print(f" -- arena: MADV_COLLAPSE issued on {len(self.chunks)} chunks "
                  f"in {time.perf_counter() - t0:.1f} s", flush = True)

    def rehome(self, tensor, band_swizzle = 0, planar = False):
        """Copy `tensor` into the arena and return a same-dtype/shape view over the copy. The
        arena outlives every tensor it hands out (held for the process lifetime), so the
        returned view stays valid.

        band_swizzle/planar: repack a [k/16, n/16, 16K] trellis tensor with the given packed
        layout during the copy (see _copy_repacked). The returned view keeps the original
        logical shape; only the byte order differs (consumed by the swz-aware kernels in
        moe_mul1.cpp)."""
        import torch
        if tensor is None or tensor.numel() == 0:
            return tensor
        nbytes = tensor.numel() * tensor.element_size()
        aligned = (nbytes + 63) & ~63
        if self.lazy:
            if self.written + aligned > self.checked:
                step = max(aligned, self.CHECK_STEP)
                check_host_memory(step, f"CPU MoE expert arena ({(self.written + step) >> 20} MiB in total)")
                self.checked = self.written + step
            self.written += aligned
        if self.cur is None or self.cur_off + aligned > len(self.cur):
            self._new_chunk(aligned)
        off = self.cur_off
        self.cur_off += aligned
        buf = memoryview(self.cur)[off : off + nbytes]
        dst = torch.frombuffer(buf, dtype = torch.uint8)
        if band_swizzle or planar:
            _copy_repacked(dst.view(tensor.dtype).view(tensor.shape), tensor, band_swizzle, planar)
        else:
            dst.copy_(tensor.contiguous().view(torch.uint8).reshape(-1))
        return dst.view(tensor.dtype).view(tensor.shape)


def _trim_glibc():
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except Exception:
        pass


def _install_in_arena(stc, views, keys, cext, swz, handle = None, ei = None, is_cold = False, cold_slots = 16):
    """Replace one expert's projections in-place inside arena `views` (or ColdPool if `is_cold`) using `stc`."""
    cpu = torch.device("cpu")
    projs = views if len(keys) == 3 else views[1:]
    gated = len(keys) == 3
    if is_cold:
        locs = []
        for key, plist in zip(keys, projs):
            v_tr, v_suh, v_svh, v_bias = plist
            locs.append(stc.get_tensor_location(key + ".trellis")[:3])
            v_suh.copy_(stc.get_tensor(key + ".suh", cpu, float2half = True))
            v_svh.copy_(stc.get_tensor(key + ".svh", cpu, float2half = True))
            if v_bias is not None:
                v_bias.copy_(stc.get_tensor(key + ".bias", cpu, float2half = True))
        if gated:
            gp, go, gb = [locs[0][0]], [locs[0][1]], [locs[0][2]]
            up, uo, ub = [locs[1][0]], [locs[1][1]], [locs[1][2]]
            dp, do, db = [locs[2][0]], [locs[2][1]], [locs[2][2]]
        else:
            gp, go, gb = [], [], []
            up, uo, ub = [locs[0][0]], [locs[0][1]], [locs[0][2]]
            dp, do, db = [locs[1][0]], [locs[1][1]], [locs[1][2]]
        cext.exl3_moe_cpu_attach_cold(
            handle, [ei], gp, go, gb, up, uo, ub, dp, do, db,
            [], [], [], [], [], [], [], [], [], cold_slots
        )
        return
    for key, plist in zip(keys, projs):
        v_tr, v_suh, v_svh, v_bias = plist
        new = stc.get_tensor(key + ".trellis", cpu)
        assert new.shape == v_tr.shape, f"install shape mismatch: {key}"
        grp = cext.exl3_moe_cpu_swizzle_group(new.shape[2] / 16.0) if swz else 0
        if grp:
            _copy_repacked(v_tr, new, grp, cext.exl3_moe_cpu_planar_layout(new.shape[2] / 16.0))
        else:
            v_tr.copy_(new)
        v_suh.copy_(stc.get_tensor(key + ".suh", cpu, float2half = True))
        v_svh.copy_(stc.get_tensor(key + ".svh", cpu, float2half = True))
        if v_bias is not None:
            v_bias.copy_(stc.get_tensor(key + ".bias", cpu, float2half = True))


def _load_layer_into_arena(stc, arena, spec, cext, swz, rehome_pool):
    """Load one MoE layer's experts into `arena` (and attach ColdPool for tail beyond `ram_experts`) and return the C++ handle."""
    cpu = torch.device("cpu")

    def fetch(keys, load_trellis: bool):
        out = []
        for k in keys:
            if load_trellis:
                trellis = stc.get_tensor(k + ".trellis", cpu)
            else:
                _, _, _, shp, _ = stc.get_tensor_location(k + ".trellis")
                trellis = torch.empty((0, shp[0], shp[1], shp[2]), dtype = torch.int16)
            suh = stc.get_tensor(k + ".suh", cpu, float2half = True)
            svh = stc.get_tensor(k + ".svh", cpu, float2half = True)
            bias = stc.get_tensor(k + ".bias", cpu, optional = True, float2half = True)
            out.append((trellis, suh, svh, bias))
        return out

    def rehome_trellis(t):
        grp = cext.exl3_moe_cpu_swizzle_group(t.shape[2] / 16.0) if swz else 0
        pln = grp and cext.exl3_moe_cpu_planar_layout(t.shape[2] / 16.0)
        return arena.rehome(t, band_swizzle = grp, planar = pln)

    def nbytes(t):
        return t.numel() * t.element_size()

    def rehome_experts(g, u, d, is_ram: bool):
        gs, us, ds, blocks, auxlocs = [], [], [], [], []
        for e in range(len(u)):
            projs = ([g[e]] if g else []) + [u[e], d[e]]
            if is_ram:
                total = sum(nbytes(t[0]) for t in projs)
                assert all(nbytes(t[0]) % 64 == 0 for t in projs), "trellis size not 64-byte aligned"
                blocks.append(arena.reserve(total))
                trellis = [rehome_trellis(t[0]) for t in projs]
            else:
                blocks.append(None)
                trellis = [t[0] for t in projs]
            aux, locs = [], []
            for t in projs:
                pa, pl = [], []
                for a in (t[1], t[2], t[3]):
                    if a is None or a.numel() == 0:
                        pl.append(None)
                    else:
                        pl.append(arena.reserve(nbytes(a)) + (nbytes(a),))
                    pa.append(arena.rehome(a))
                aux.append(tuple(pa))
                locs.append(pl)
            auxlocs.append(locs)
            if g:
                gs.append((trellis[0],) + aux[0])
            us.append((trellis[-2],) + aux[-2])
            ds.append((trellis[-1],) + aux[-1])
        return gs, us, ds, blocks, auxlocs

    def biases(ts):
        return [t[3] for t in ts] if ts and ts[0][3] is not None else []

    num_experts = len(spec["up_keys"])
    ram_count = min(num_experts, max(0, int(spec.get("ram_experts", num_experts))))
    cold_slots = max(1, int(spec.get("cold_slots", TUNING.cold_slots)))
    batch = TUNING.load_batch_experts or num_experts
    g, u, d, blocks, auxlocs = [], [], [], [], []
    pending = None

    def collect(fut):
        bg_, bu_, bd_, bb, ba = fut.result()
        g.extend(bg_)
        u.extend(bu_)
        d.extend(bd_)
        blocks.extend(bb)
        auxlocs.extend(ba)

    def load_range(start_e, end_e, load_trellis: bool):
        nonlocal pending
        for e0 in range(start_e, end_e, batch):
            sl = slice(e0, min(end_e, e0 + batch))
            stc.begin_deferred_load()
            bg = fetch(spec["gate_keys"][sl], load_trellis) if spec["gate_keys"] else []
            bu = fetch(spec["up_keys"][sl], load_trellis)
            bd = fetch(spec["down_keys"][sl], load_trellis)
            stc.end_deferred_load()
            if pending is not None:
                collect(pending)
            pending = rehome_pool.submit(rehome_experts, bg, bu, bd, load_trellis)

    if ram_count > 0:
        load_range(0, ram_count, True)
    if ram_count < num_experts:
        load_range(ram_count, num_experts, False)
    if pending is not None:
        collect(pending)

    handle = cext.exl3_moe_cpu_make_layer(
        [t[0] for t in g], [t[1] for t in g], [t[2] for t in g],
        [t[0] for t in u], [t[1] for t in u], [t[2] for t in u],
        [t[0] for t in d], [t[1] for t in d], [t[2] for t in d],
        biases(g), biases(u), biases(d),
        spec["activation"], spec["act_limit"], spec["act_limit2"],
        1 if swz else 0,
    )
    if ram_count < num_experts:
        cold_ids = list(range(ram_count, num_experts))
        def loc_lists(keys):
            paths, offs, bsz = [], [], []
            for k in keys:
                p, o, b, _, _ = stc.get_tensor_location(k + ".trellis")
                paths.append(p); offs.append(o); bsz.append(b)
            return paths, offs, bsz
        gp, go, gb = loc_lists(spec["gate_keys"][ram_count:]) if spec["gate_keys"] else ([], [], [])
        up, uo, ub = loc_lists(spec["up_keys"][ram_count:])
        dp, do, db = loc_lists(spec["down_keys"][ram_count:])
        cext.exl3_moe_cpu_attach_cold(
            handle, cold_ids,
            gp, go, gb, up, uo, ub, dp, do, db,
            [], [], [], [], [], [], [], [], [],
            cold_slots,
        )
    return handle, (g, u, d), blocks, auxlocs, ram_count


def _moe_cpu_child_main(conn, model_dir, threads, stage_threads, pinned = False, huge = "", cpus = None,
                        pin_siblings = False):
    """
    Child entry point: receives ("layer", spec) messages, loading each layer's expert tensors
    (deferred, multithreaded) and acking, until ("start", shm_name, layout) switches it into the
    worker loop. Errors are reported over the pipe before exiting.
    """
    import signal
    import traceback
    import torch  # noqa: F401
    from ..ext import exllamav3_ext as cext
    from ..loader.safetensors import SafetensorsCollection
    from ..util.misc import install_parent_death_signal as ipds

    # Terminal Ctrl-C is delivered to the whole foreground process group; shutdown is
    # orchestrated by the parent (quit flag) or the kernel (PDEATHSIG), never by SIGINT
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    ipds()

    if cpus is not None:
        # Spawned after the host was confined: drop the inherited host mask, or the pool's
        # worker pins fail (Windows refuses a thread mask outside the process mask)
        err = apply_process_affinity(cpus)
        if err is not None:
            print(f" !! CPU MoE worker affinity: {err}; worker confined to the host's LPs")
    if pin_siblings:
        # A draft component's pool beside the main model's: share its physical cores, not its LPs
        cext.exl3_moe_cpu_pool_pin_siblings()

    if os.name == "nt":
        # Hold 1 ms timer resolution for this process (per-process since Windows 10 2004): the
        # worker's poll loops back off to 50 us sleeps, which otherwise round up to the default
        # 15.6 ms quantum -- one quantum per job-ring poll miss lands directly on token latency
        try:
            ctypes.WinDLL("winmm").timeBeginPeriod(1)
        except Exception:
            pass

    shm = None
    arena = None
    layer_handles = []
    t_entry = time.time()
    try:
        stc = SafetensorsCollection(model_dir)
        if os.environ.get("EXL3_MOE_ARENA_DEBUG"):
            print(f" -- worker: entered main at {t_entry:.3f}, checkpoint index ready at {time.time():.3f} "
                  f"({time.time() - t_entry:.2f} s)", flush = True)
        # Pinned mode: memfd-backed chunks, published to the parent as they are created
        arena = _HugeArena(shared = pinned, huge = huge, conn = conn if pinned else None)
        swz = TUNING.swizzle

        # Per-layer, per-expert arena views retained for runtime expert installs (dynamic
        # placement): the arena memory is what the compute kernels read, so an in-place copy
        # into these views (with the same swizzle transform rehome applied) replaces an
        # expert's weights. The parent quiesces (full sync, ring drained) before sending an
        # install, so the workers never observe a torn write
        layer_views = []
        layer_ram_counts = []
        layer_cold_slots = []

        # The pipe is drained by its own thread into a queue: the parent registers layers as
        # fast as it loads its own, and a send that had to wait for a child busy rehoming the
        # previous layer would couple the two loads through the socket buffer
        inbox = queue.Queue()
        def receive():
            while True:
                try:
                    m = conn.recv()
                except EOFError:
                    m = ("quit",)
                inbox.put(m)
                if m[0] == "quit":
                    return
        threading.Thread(target = receive, daemon = True).start()
        rehome_pool = ThreadPoolExecutor(max_workers = 1)
        debug = bool(os.environ.get("EXL3_MOE_ARENA_DEBUG"))
        if debug:
            print(f" -- worker: affinity {len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else '?'} cpus, "
                  f"torch threads {torch.get_num_threads()}, loader stage threads {stage_threads}", flush = True)
        while True:
            t_wait = time.perf_counter()
            msg = inbox.get()
            t_wait = time.perf_counter() - t_wait
            if msg[0] == "tier":
                req_tier, req_spec = msg[1], msg[2]
                if req_tier == "auto":
                    bk, bn, bK = req_spec if req_spec is not None else (2048, 1024, 4.0)
                    tb0 = time.perf_counter()
                    best, timings = cext.exl3_moe_cpu_benchmark_tiers(
                        threads, int(bk), int(bn), float(bK), TUNING.swizzle, True
                    )
                    tb_ms = (time.perf_counter() - tb0) * 1000.0
                    conn.send(("tier", best, timings, tb_ms))
                elif req_tier:
                    cext.exl3_moe_cpu_select_tier(req_tier)
                continue
            if msg[0] == "layer":
                t_layer = time.perf_counter()
                spec = msg[1]
                h, views, blocks, auxlocs, ram_count = _load_layer_into_arena(
                    stc, arena, spec, cext, swz, rehome_pool
                )
                layer_handles.append(h)
                layer_views.append(views)
                layer_ram_counts.append(ram_count)
                layer_cold_slots.append(max(1, int(spec.get("cold_slots", TUNING.cold_slots))))
                if debug:
                    print(f" -- worker: layer {len(layer_views) - 1}: waited {t_wait * 1000:.0f} ms for the spec, "
                          f"loaded in {(time.perf_counter() - t_layer) * 1000:.0f} ms, done at {time.time():.3f}", flush = True)
                if len(layer_views) % 4 == 3:
                    _trim_glibc()
                # The ack carries the expert block locations and C++ layer handle
                conn.send(("ok", blocks if pinned else None, auxlocs if pinned else None, h))
            elif msg[0] == "seal":
                arena.seal_last_chunk()
                conn.send(("sealed",))
            elif msg[0] == "start":
                shm_name, layout = msg[1], msg[2]
                break
            elif msg[0] == "quit":
                return

        arena.seal_last_chunk()
        rehome_pool.shutdown(wait = True)
        stc.close()
        _trim_glibc()
        shm = shared_memory.SharedMemory(name = shm_name)
        base = np.frombuffer(shm.buf, dtype = np.uint8).ctypes.data
        cext.exl3_moe_cpu_set_prof(layout.get("cpu_prof", False))

        def install(li, ei, keys):
            """Replace expert ei of layer li with the checkpoint tensors at `keys`."""
            views = layer_views[li]
            _install_in_arena(
                stc, [p[ei] for p in views], keys, cext, swz,
                handle = layer_handles[li], ei = ei,
                is_cold = (ei >= layer_ram_counts[li]),
                cold_slots = layer_cold_slots[li],
            )

        # The compute loop runs on its own thread (worker_run releases the GIL); the main
        # thread keeps serving the pipe for runtime installs
        worker = threading.Thread(
            target = cext.exl3_moe_cpu_worker_run,
            args = (
                base,
                layout["num_slots"], layout["slot_size"], layout["cap_rows"],
                layout["max_hi"], layout["max_ho"], layout["max_topk"],
                layout["wstage_off"], layout["num_wslots"], layout["wslot_size"],
                threads, stage_threads,
            ),
            daemon = True,
        )
        worker.start()

        threading.Thread(target = arena.promote_hugepages, daemon = True).start()

        while True:
            msg = inbox.get()
            if msg[0] == "install":
                try:
                    install(msg[1], msg[2], msg[3])
                    conn.send(("ok",))
                except Exception:
                    conn.send(("err", traceback.format_exc()))
            elif msg[0] == "attach_cold":
                try:
                    li = msg[1]
                    cext.exl3_moe_cpu_attach_cold(layer_handles[li], *msg[2:])
                    conn.send(("ok",))
                except Exception:
                    conn.send(("err", traceback.format_exc()))
            elif msg[0] == "deactivate_cold":
                try:
                    li = msg[1]
                    cext.exl3_moe_cpu_deactivate_cold(layer_handles[li], msg[2])
                    conn.send(("ok",))
                except Exception:
                    conn.send(("err", traceback.format_exc()))
            elif msg[0] == "quit":
                break
        worker.join(timeout = 2.0)
    except Exception:
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:
            pass
        raise
    finally:
        for h in layer_handles:
            try:
                cext.exl3_moe_cpu_free_layer(h)
            except Exception:
                pass
        try:
            cext.exl3_moe_cpu_close_cold_fds()
        except Exception:
            pass
        if arena is not None:
            arena.release()
        if shm is not None:
            shm.close()


def probe_bandwidth(timed_copy, floor_s = 0.5, cap_s = 2.0, asleep_gbs = 5.0):
    """Sustained pinned->device rate in GB/s from repeated `timed_copy()` calls. An idle link
    sits at Gen1 (the Windows driver drops it after a few idle seconds) and retrains only after
    0.2-0.3 s of sustained traffic, so: copy for at least floor_s, then until the last 8 copies
    are within 5% of the best, up to cap_s while the rate still looks asleep. Median of the
    last 8, so one copy straddling the retrain step cannot win."""
    import time
    t0 = time.perf_counter()
    best, trace = 0.0, []
    while True:
        rate = timed_copy()
        trace.append(rate)
        best = max(best, rate)
        t = time.perf_counter() - t0
        tail = trace[-8:]
        steady = len(tail) == 8 and min(tail) >= 0.95 * best
        if t >= cap_s or (t >= floor_s and steady and best >= asleep_gbs):
            return sorted(tail)[len(tail) // 2]


def _pinning_exhausted(e: Exception) -> bool:
    """Whether a cudaHostRegister failure means the process has no page-locked memory left
    (cudaErrorMemoryAllocation, reported as "out of memory"), as opposed to a bad mapping"""
    return "out of memory" in str(e).lower()


def _pools_share_lps(hosts):
    """Whether the main model's pool and the other components' would run on the same LPs: no SMT, fewer SMT siblings
    than draft threads, or a main pool larger than the physical cores"""
    text = hosts.get("text")
    others = sum(host.threads for comp, host in hosts.items() if comp != "text")
    return text is not None and others > 0 and \
        (text.threads > TUNING.n_phys or others > TUNING.n_lps - TUNING.n_phys)


# Hot polling trades busy cores for the wake-up of a napping worker. That wake-up is only slow enough to be worth the
# trade on Windows; elsewhere a worker is back before polling would have saved anything
HOT_POLLING = os.name == "nt"


def set_moe_cpu_hot(config, text, draft):
    """Hot polling of a config's CPU MoE workers across the MTP draft/verify handoff: `text` for the main model's,
    `draft` for every other component's. Does nothing where hot polling is off (HOT_POLLING)"""
    if not HOT_POLLING:
        return
    hosts = getattr(config, "moe_cpu_hosts", {})
    if text and draft and _pools_share_lps(hosts):
        # Two hot pools on the same LPs time-slice each other (2-3x slower steps): only the drafting one polls
        text = False
    for comp, host in hosts.items():
        host.set_hot(text if comp == "text" else draft)


class MoeCpuHost:

    @classmethod
    def for_config(cls, config):
        """The worker host of this config's component (infer_params.moe_cpu_component), created
        on first use and shared by every offloaded layer of the component"""
        comp = getattr(config.infer_params, "moe_cpu_component", "text")
        hosts = getattr(config, "moe_cpu_hosts", None)
        if hosts is None:
            hosts = {}
            config.moe_cpu_hosts = hosts
        host = hosts.get(comp)
        if host is None:
            host = cls(config)
            hosts[comp] = host
        return host

    def __init__(self, config):
        self.config = config
        self.model_dir = config.directory
        self.specs = []
        self.by_key = {}
        self.live_layers = 0
        self.acked = 0
        self.started = False
        self._affinity_counted = False
        self.shm = None
        self.shm_mmap = None
        self.proc = None
        self.conn = None
        self._tier_synced = False
        self._loader_thread = None
        self._worker_thread = None
        self._inproc_inbox = None
        self._inproc_outbox = None
        self._inproc_arena = None
        self._inproc_views = []
        self._inproc_stc = None
        self._inproc_loaded = False
        self._stc_retained = False
        self._sealed_ack = False
        self.layer_handles = []
        self.layer_ram_counts = []
        self.cold_slots = TUNING.cold_slots
        self._auto_ram_mb = None
        self.seq = 0
        self.next_slot = 0
        self.slot_last_seq = [0] * MOE_MAX_SLOTS
        self.num_slots = TUNING.num_slots
        self.cap_rows = TUNING.cap_rows
        # Per-component thread override: config.infer_params.moe_cpu_threads for the main model,
        # draft_moe_cpu_threads for anything else (MTP head / draft model); falls back to the
        # tuning default (EXL3_MOE_CPU_THREADS env, else physical cores minus EXL3_MOE_HOST_CORES)
        comp = getattr(config.infer_params, "moe_cpu_component", "text")
        self.component = comp
        self.inprocess = (os.name != "nt") and (comp == "text") and TUNING.inprocess
        cfg_threads = getattr(config.infer_params,
            "moe_cpu_threads" if comp == "text" else "draft_moe_cpu_threads", None)
        self.threads = cfg_threads or TUNING.threads
        self.stage_threads = TUNING.stage_threads
        # GPU-streaming prefill: experts with at least stream_t assigned tokens are streamed to
        # the GPU (weights DMA'd through a pinned staging ring) while the tail stays on the CPU
        self.num_wslots = TUNING.num_wslots
        self.wslot_size = TUNING.wslot_size
        self.stream_t = TUNING.stream_t
        self.stream_min_rows = TUNING.stream_min_rows
        self.batch_experts = TUNING.batch_experts
        self.wseq = 0
        self.next_wslot = 0
        self.wslot_prev_seq = [0] * MOE_MAX_WSLOTS
        self.aux = {}
        self._dev_bufs = {}      # per device: persistent streamed-prefill buffers (see _device_buffers)
        # Pinned arena (config.infer_params.moe_cpu_pinned_arena, EXL3_MOE_PINNED_ARENA its
        # default): parent-side mappings of the worker's memfd chunks (or in-process mmap chunks),
        # and per layer the per-expert (chunk, byte offset) of its contiguous [gate | up | down] block
        self.pinned = bool(getattr(config.infer_params, "moe_cpu_pinned_arena", TUNING.pinned_arena))
        self.pinned_max_bytes = (max(0, int(os.environ.get("EXL3_MOE_PINNED_MAX_MIB", TUNING.pinned_max_mib))) << 20)
        self.pinned_bytes = 0
        self.arena_maps = []
        self.arena_views = []
        # Chunks are registered in order; the first one the driver refuses for lack of page-locked
        # memory (or EXL3_MOE_PINNED_MAX_MIB cap) ends the pinning, and experts in it and later
        # chunks stream through the staged path instead
        self.arena_registered = None
        # Pending chunk in out-of-process mode: (index, size, name, mapping, fd)
        self._arena_pending = None
        self.layer_blocks = []
        self.layer_auxloc = []
        # Promote-on-miss transfers (see block_sparse_mlp_cpu._split_promote_decide): per device a
        # stream of its own and two expert-sized staging buffers (packed and native order)
        self._promo = {}
        self.batch_recon = TUNING.stream_batch_recon

    def _worker_alive(self):
        if self.inprocess:
            if self.started:
                return self._worker_thread is not None and self._worker_thread.is_alive()
            return self._loader_thread is not None and self._loader_thread.is_alive()
        return self.proc is not None and self.proc.is_alive()

    def _inprocess_on_chunk_sealed(self, idx, used):
        if self._inproc_outbox is not None:
            self._inproc_outbox.put(("pin_chunk", idx, used))

    def _inprocess_pin_chunk(self, idx, used):
        assert idx == len(self.arena_views), "in-process arena chunk sealed out of order"
        m = self._inproc_arena.chunks[idx]
        if self.arena_registered is not None or (
            self.pinned_max_bytes > 0 and self.pinned_bytes + used > self.pinned_max_bytes
        ):
            if self.arena_registered is None:
                self.arena_registered = idx
                print(f" !! CPU MoE pinned arena: reached budget ({self.pinned_bytes >> 20} MiB registered) "
                      f"at chunk {idx}; experts in the remaining chunks use the staged path", flush = True)
            self.arena_views.append(None)
            return
        view = None
        try:
            view = torch.frombuffer(m, dtype = torch.int16, count = used // 2)
            cuda_host_register(view.data_ptr(), used, flags = CUDA_HOST_REGISTER_PORTABLE)
        except Exception as e:
            view = None
            if _pinning_exhausted(e):
                self.arena_registered = idx
                self.arena_views.append(None)
                print(f" !! CPU MoE pinned arena: no page-locked memory left for chunk {idx} "
                      f"({self.pinned_bytes >> 20} MiB registered); experts in the remaining chunks "
                      f"use the staged path", flush = True)
                return
            raise RuntimeError(
                f"CPU MoE pinned arena: in-process chunk {idx} ({used >> 20} MiB) could not be "
                f"registered ({e}). Unset EXL3_MOE_PINNED_ARENA to use the staged path.") from e
        self.pinned_bytes += used
        self.arena_views.append(view)
        if os.environ.get("EXL3_MOE_ARENA_DEBUG"):
            print(f" -- pinned arena: registered in-process chunk {idx} ({used >> 20} MiB)", flush = True)

    def _inprocess_loader_main(self):
        import traceback
        from ..loader.safetensors import SafetensorsCollection
        try:
            cfg_stc = getattr(self.config, "stc", None)
            if cfg_stc is not None and hasattr(cfg_stc, "clone_reader"):
                stc = cfg_stc.clone_reader()
            else:
                stc = SafetensorsCollection(self.model_dir)
            self._inproc_stc = stc
            arena = _HugeArena(
                shared = False,
                huge = "",
                conn = None,
                chunk_bytes = _HugeArena.SHARED_CHUNK_BYTES if self.pinned else None,
                on_chunk_sealed = self._inprocess_on_chunk_sealed if self.pinned else None,
            )
            self._inproc_arena = arena
            swz = TUNING.swizzle
            rehome_pool = ThreadPoolExecutor(max_workers = 1)
            debug = bool(os.environ.get("EXL3_MOE_ARENA_DEBUG"))
            try:
                while True:
                    msg = self._inproc_inbox.get()
                    if msg[0] == "layer":
                        t_layer = time.perf_counter()
                        h, views, blocks, auxlocs, ram_count = _load_layer_into_arena(
                            stc, arena, msg[1], ext, swz, rehome_pool
                        )
                        self._inproc_views.append(views)
                        self._inproc_outbox.put(("ok", blocks if self.pinned else None, auxlocs if self.pinned else None, h, ram_count))
                        if debug:
                            print(f" -- worker(inproc): layer {len(self._inproc_views) - 1} loaded in "
                                  f"{(time.perf_counter() - t_layer) * 1000:.0f} ms", flush = True)
                        if len(self._inproc_views) % 4 == 3:
                            _trim_glibc()
                    elif msg[0] == "finish_load":
                        arena.seal_last_chunk()
                        rehome_pool.shutdown(wait = True)
                        stc.close()
                        _trim_glibc()
                        self._inproc_outbox.put(("loaded",))
                        return
                    elif msg[0] == "quit":
                        return
            finally:
                rehome_pool.shutdown(wait = False)
        except Exception:
            self._inproc_outbox.put(("err", traceback.format_exc()))

    def _retain_stc(self):
        if not self._stc_retained:
            stc = getattr(self.config, "stc", None)
            if stc is not None and hasattr(stc, "retain"):
                stc.retain()
                self._stc_retained = True

    def _release_stc_retain(self):
        if self._stc_retained:
            self._stc_retained = False
            stc = getattr(self.config, "stc", None)
            if stc is not None and hasattr(stc, "release_retain"):
                stc.release_retain()

    def _spawn(self):
        if self.inprocess:
            if self._loader_thread is not None:
                return
            self._retain_stc()
            self._inproc_inbox = queue.Queue()
            self._inproc_outbox = queue.Queue()
            self._loader_thread = threading.Thread(target = self._inprocess_loader_main, daemon = True)
            self._loader_thread.start()
            cleanupper.register_atexit(self.shutdown)
            return
        if self.proc is not None:
            return
        self._retain_stc()
        ctx = multiprocessing.get_context("spawn")
        self.conn, child_conn = ctx.Pipe(duplex = True)
        self.proc = ctx.Process(
            target = _moe_cpu_child_main,
            args = (child_conn, self.model_dir, self.threads, self.stage_threads,
                    self.pinned, TUNING.arena_huge if self.pinned else "", _HOST_ORIG_CPUS,
                    self.component != "text"),
            daemon = True,
        )
        self.proc.start()
        child_conn.close()
        # Parent -> child messages go through a queue and a sender thread: a layer spec is tens
        # of KB, and a direct send would block the loading thread until the child's receiver
        # takes it, which it only gets to do between its own loader calls
        self._send_queue = queue.Queue()
        def sender():
            while True:
                msg = self._send_queue.get()
                if msg is None:
                    return
                try:
                    self.conn.send(msg)
                except Exception:
                    return
        self._sender = threading.Thread(target = sender, daemon = True)
        self._sender.start()
        # Cleanupper fires at the end of the __main__ scope, before interpreter teardown breaks
        # the shm views and pipe machinery that shutdown() needs; PDEATHSIG in the child covers
        # the paths where no Python hook runs at all
        cleanupper.register_atexit(self.shutdown)

    def _ensure_tier(self, bench_spec):
        """Resolve and synchronize the active CPU kernel tier between parent and child worker
        before the first layer is sent. Separated from _spawn() because model.py pre-spawns the
        worker before any layer's dimensions or bitrate are known."""
        global _RESOLVED_TIER, _RESOLVED_TIER_TIMINGS
        if getattr(self, "_tier_synced", False):
            return
        tier_arg = _RESOLVED_TIER
        if tier_arg is None:
            mode = getattr(TUNING, "tier_mode", "heuristic")
            if mode == "auto":
                simd_tiers = [t for t in ext.exl3_moe_cpu_supported_tiers() if t != "scalar"]
                if len(simd_tiers) >= 2:
                    tier_arg = "auto"
                else:
                    tier_arg = ext.exl3_moe_cpu_active_tier()
                    _RESOLVED_TIER = tier_arg
            else:
                if mode:
                    try:
                        ext.exl3_moe_cpu_select_tier(mode)
                    except RuntimeError:
                        # Unsupported/unrecognized EXL3_MOE_CPU_TIER already warned at extension
                        # init and fell back to heuristic; keep the active fallback tier.
                        pass
                tier_arg = ext.exl3_moe_cpu_active_tier()
                _RESOLVED_TIER = tier_arg

        if self.inprocess:
            if tier_arg == "auto":
                bk, bn, bK = bench_spec if bench_spec is not None else (2048, 1024, 4.0)
                tb0 = time.perf_counter()
                best, timings = ext.exl3_moe_cpu_benchmark_tiers(
                    self.threads, int(bk), int(bn), float(bK), TUNING.swizzle, True
                )
                tb_ms = (time.perf_counter() - tb0) * 1000.0
                _RESOLVED_TIER = best
                _RESOLVED_TIER_TIMINGS = list(timings)
                if _RESOLVED_TIER_TIMINGS:
                    k_str = f"{float(bK):g}"
                    summary = ", ".join(f"{name} {gbps:.1f}" for name, gbps in _RESOLVED_TIER_TIMINGS)
                    disp = ext.exl3_moe_cpu_active_tier_display()
                    print(f" -- CPU MoE tier benchmark ({int(bk)}x{int(bn)}, K={k_str}, {self.threads} threads, "
                          f"{tb_ms:.0f} ms): {summary} GB/s -> {disp}", flush = True)
            elif tier_arg:
                try:
                    ext.exl3_moe_cpu_select_tier(tier_arg)
                except RuntimeError:
                    pass
            self._tier_synced = True
            return

        if tier_arg == "auto":
            self._send_queue.put(("tier", "auto", bench_spec))
            timeout = float(os.environ.get("EXL3_MOE_CPU_START_TIMEOUT", "60"))
            t0 = time.time()
            while True:
                if self.conn.poll(0.05):
                    msg = self.conn.recv()
                    if msg[0] == "err":
                        raise RuntimeError(f"CPU MoE worker tier benchmark failed:\n{msg[1]}")
                    if msg[0] == "tier":
                        _RESOLVED_TIER = msg[1]
                        _RESOLVED_TIER_TIMINGS = list(msg[2])
                        tb_ms = msg[3] if len(msg) > 3 else (time.time() - t0) * 1000.0
                        ext.exl3_moe_cpu_select_tier(_RESOLVED_TIER)
                        if _RESOLVED_TIER_TIMINGS:
                            bk, bn, bK = bench_spec if bench_spec is not None else (2048, 1024, 4.0)
                            k_str = f"{bK:g}"
                            summary = ", ".join(f"{name} {gbps:.1f}" for name, gbps in _RESOLVED_TIER_TIMINGS)
                            disp = ext.exl3_moe_cpu_active_tier_display()
                            print(f" -- CPU MoE tier benchmark ({int(bk)}x{int(bn)}, K={k_str}, {self.threads} threads, "
                                  f"{tb_ms:.0f} ms): {summary} GB/s -> {disp}", flush = True)
                        break
                    raise RuntimeError(f"Unexpected message from CPU MoE worker during tier selection: {msg[0]!r}")
                if not self.proc.is_alive():
                    raise RuntimeError("CPU MoE worker process died during tier selection")
                if time.time() - t0 > timeout:
                    raise RuntimeError(
                        f"CPU MoE worker tier benchmark timeout ({timeout:.0f} s; EXL3_MOE_CPU_START_TIMEOUT overrides)")
        else:
            self._send_queue.put(("tier", tier_arg, None))
        self._tier_synced = True

    def _pump(self, timeout):
        """Receive one message from the worker/loader, surfacing errors and death"""
        if self.inprocess:
            try:
                msg = self._inproc_outbox.get(timeout = timeout if timeout > 0 else 0.0)
            except queue.Empty:
                if not self._inproc_loaded and not self._worker_alive():
                    raise RuntimeError("CPU MoE in-process loader thread died")
                return False
            if msg[0] == "err":
                raise RuntimeError(f"CPU MoE in-process worker failed:\n{msg[1]}")
            if msg[0] == "ok":
                self.layer_blocks.append(msg[1])
                self.layer_auxloc.append(msg[2])
                self.layer_handles.append(msg[3])
                self.layer_ram_counts.append(msg[4] if len(msg) > 4 else self.specs[self.acked].get("ram_experts", self.specs[self.acked]["num_experts"]))
                self.acked += 1
            elif msg[0] == "pin_chunk":
                self._inprocess_pin_chunk(msg[1], msg[2])
            elif msg[0] == "loaded":
                self._inproc_loaded = True
            return True
        if self.conn.poll(timeout):
            msg = self.conn.recv()
            if msg[0] == "err":
                raise RuntimeError(f"CPU MoE worker failed:\n{msg[1]}")
            if msg[0] == "ok":
                # Layer acks arrive in registration order: entry i describes specs[i]
                self.layer_blocks.append(msg[1] if len(msg) > 1 else None)
                self.layer_auxloc.append(msg[2] if len(msg) > 2 else None)
                self.layer_handles.append(msg[3] if len(msg) > 3 else self.acked)
                self.layer_ram_counts.append(self.specs[self.acked].get("ram_experts", self.specs[self.acked]["num_experts"]))
                self.acked += 1
            elif msg[0] == "chunk":
                self._attach_chunk(msg[1], msg[2], msg[3])
            elif msg[0] == "sealed":
                self._sealed_ack = True
            return True
        if not self.proc.is_alive():
            raise RuntimeError("CPU MoE worker process died")
        return False

    def _register_handoff(self, size):
        """Page-lock the handoff segment. It is registered after the arena chunks (its size depends
        on the layers), so when the pinned budget ran out on them it can run out here too; the
        segment is what the staged path runs on, so arena chunks are given back, last first, until
        it fits"""
        while True:
            try:
                cuda_host_register(self.base_ptr, size,
                                   flags = CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_MAPPED)
                return
            except Exception as e:
                last = max((i for i, v in enumerate(self.arena_views) if v is not None), default = None)
                if not _pinning_exhausted(e) or last is None:
                    raise
                self.pinned_bytes = max(0, self.pinned_bytes - self.arena_views[last].numel() * 2)
                cuda_host_unregister(self.arena_views[last].data_ptr())
                self.arena_views[last] = None
                if last < len(self.arena_maps) and self.arena_maps[last] is not None:
                    self.arena_maps[last].close()
                    self.arena_maps[last] = None
                self.arena_registered = last
                print(f" !! CPU MoE pinned arena: chunk {last} released to page-lock the handoff "
                      f"segment; experts in it and the remaining chunks use the staged path", flush = True)


    def _attach_chunk(self, index, size, name):
        """Pinned arena: map arena chunk `index` (Linux: descriptor sent right after the
        ("chunk", ...) message; Windows: section `name`) and page-lock the chunk before it. The
        worker fills its chunks strictly in order, so a chunk is complete once its successor is
        published; the last one is page-locked when loading is done (ensure_started). A chunk is
        never page-locked while the worker writes it: on Windows the driver's per-page probe
        rewrites each page's first byte, and a concurrent write there is lost. Registration still
        overlaps the rest of the load. Any failure closes the mapping before the error leaves
        this frame."""
        import socket
        self._pin_pending_chunk()
        assert index == len(self.arena_maps), "arena chunk published out of order"
        fd_keep = None
        if name is not None:
            # Opening by name fails loudly if the worker already dropped the section
            m = shared_memory.SharedMemory(name = name)
        else:
            with socket.socket(fileno = os.dup(self.conn.fileno())) as sock:
                _, fds, _, _ = socket.recv_fds(sock, 1, 1)
            assert len(fds) == 1, "arena chunk descriptor missing"
            fd_keep = fds[0]
            try:
                m = mmap.mmap(fd_keep, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            except Exception:
                os.close(fd_keep)
                raise
        if self.arena_registered is not None:
            # Page-locked memory ran out at an earlier chunk: nothing past it is pinned, and the
            # mapping is not needed either (the staged path reads the arena in the worker)
            m.close()
            if fd_keep is not None:
                os.close(fd_keep)
            self.arena_maps.append(None)
            self.arena_views.append(None)
            return
        self._arena_pending = (index, size, name, m, fd_keep)

    def _pin_pending_chunk(self):
        """Page-lock the chunk published last (see _attach_chunk), once the worker has finished it"""
        if self._arena_pending is None:
            return
        index, size, name, m, fd = self._arena_pending
        self._arena_pending = None
        pin_size = size
        if fd is not None:
            try:
                pin_size = min(size, os.fstat(fd).st_size)
            except OSError:
                pin_size = size
            finally:
                os.close(fd)
        if self.pinned_max_bytes > 0 and self.pinned_bytes + pin_size > self.pinned_max_bytes:
            m.close()
            self.arena_registered = index
            self.arena_maps.append(None)
            self.arena_views.append(None)
            print(f" !! CPU MoE pinned arena: reached budget ({self.pinned_bytes >> 20} MiB registered) "
                  f"at chunk {index}; experts in the remaining chunks use the staged path", flush = True)
            return
        view = None
        try:
            if pin_size < size and name is None:
                m.resize(pin_size)
            # count = pin_size // 2: a section opened by name reports its page-rounded size, and
            # frombuffer rejects a buffer shorter than the advertised chunk
            view = torch.frombuffer(m.buf if name is not None else m, dtype = torch.int16,
                                    count = pin_size // 2)
            cuda_host_register(view.data_ptr(), pin_size, flags = CUDA_HOST_REGISTER_PORTABLE)
        except Exception as e:
            view = None   # no tensor over an unmapped region may survive in the traceback's frame
            m.close()
            if _pinning_exhausted(e):
                # The driver has no page-locked memory left for this process (WDDM and WSL2 cap
                # it at about half of RAM; the KV tiers and other processes share the budget).
                # Not a fault: keep what is pinned, stage the rest
                self.arena_registered = index
                self.arena_maps.append(None)
                self.arena_views.append(None)
                print(f" !! CPU MoE pinned arena: no page-locked memory left for chunk {index} "
                      f"({self.pinned_bytes >> 20} MiB registered); experts in the remaining chunks "
                      f"use the staged path", flush = True)
                return
            raise RuntimeError(
                f"CPU MoE pinned arena: chunk {index} ({pin_size >> 20} MiB) could not be attached "
                f"({e}). Unset EXL3_MOE_PINNED_ARENA to use the staged path.") from e
        self.pinned_bytes += pin_size
        self.arena_maps.append(m)
        self.arena_views.append(view)
        if os.environ.get("EXL3_MOE_ARENA_DEBUG"):
            print(f" -- pinned arena: mapped + registered chunk {index} ({pin_size >> 20} MiB)",
                  flush = True)

    def compute_ram_experts(self, num_experts: int, expert_bytes: int) -> int:
        """Compute how many experts of a layer fit inside the configured CPU RAM budget."""
        if num_experts <= 0 or expert_bytes <= 0:
            return num_experts
        env_mcr = os.environ.get("EXL3_MOE_RAM_BUDGET_MB")
        if env_mcr is not None and env_mcr.strip():
            s = env_mcr.strip().lower()
            ram_mb = -1 if s == "auto" else int(s)
        else:
            ram_mb = int(getattr(self.config.infer_params, "moe_cpu_ram_mb", 0) or 0)
        if ram_mb == 0:
            return num_experts
        if ram_mb < 0:
            if self._auto_ram_mb is None:
                avail = host_memory_available()
                reserve = max(2048 << 20, int(os.environ.get("EXL3_HOST_MEM_RESERVE_MB", 2048)) << 20)
                if avail is None:
                    self._auto_ram_mb = 0
                else:
                    usable = max(0, avail - reserve)
                    self._auto_ram_mb = max(0, int((usable * 0.75)) >> 20)
            ram_mb = self._auto_ram_mb
            if ram_mb == 0:
                return 0
        total_map = getattr(self.config.infer_params, "moe_cpu_total_layers", None)
        if isinstance(total_map, dict) and self.component in total_map:
            total_layers = max(1, int(total_map[self.component]))
        else:
            total_layers = max(1, int(getattr(self.config, "num_hidden_layers", len(self.specs) + 1) or 1))
        per_layer_bytes = (ram_mb << 20) // total_layers
        return min(num_experts, max(0, per_layer_bytes // expert_bytes))

    def register_layer(self, key, gate_keys, up_keys, down_keys, activation, act_limit, hi, ho, topk,
                       proj_dims = None, aux = None, interm_fp32 = False, act_limit2 = 0.0,
                       ram_experts = None, cold_slots = None):
        if key in self.by_key:
            # Autosplit rollback retry: the child keeps its copy, reuse the index, but take
            # the re-fetched aux tensors: the retry runs on a different device, and the stored
            # copies live on the one the layer just rolled back from. Streamed-prefill dequant
            # builds raw pointer tables from these, so stale entries are device-A addresses
            # handed to kernels on device B (illegal memory access on the first  multi-chunk
            # prefill after a cross-device rollback)
            idx = self.by_key[key]
            self.live_layers += 1
            if aux is not None:
                self.aux[idx] = aux
            return idx
        assert not self.started, "cannot register layers after the worker has started"
        bench_spec = None
        if proj_dims:
            pd = proj_dims.get("u") or proj_dims.get("g") or proj_dims.get("d")
            if pd:
                bench_spec = (int(pd[0]), int(pd[1]), float(pd[2]))
        if bench_spec is None:
            bench_spec = (int(hi), max(128, int(ho)), 4.0)
        self._spawn()
        self._ensure_tier(bench_spec)
        spec = dict(
            gate_keys = gate_keys, up_keys = up_keys, down_keys = down_keys,
            # activation: BlockSparseMLP.activation_fn_idx (0 silu, 1 gelu, 2 gateless relu2, 3 swiglu_oai,
            # 5 swiglu_softcap, which takes act_limit for the gate and act_limit2 for the up projection)
            activation = activation, act_limit = act_limit, act_limit2 = act_limit2,
            hi = hi, ho = ho, topk = topk,
            num_experts = len(up_keys),
            proj_dims = proj_dims,
            interm_fp32 = interm_fp32,      # resident experts' gate/up output dtype (BlockSparseMLP interm_dtype)
            cold_slots = int(cold_slots) if cold_slots is not None else self.cold_slots,
        )
        if proj_dims is not None:
            # Deterministic per-expert byte layout (gate, up, down), mirrored by the worker's
            # stage function
            def tb(d):
                k, n, K = d
                return (k // 16) * (n // 16) * int(16 * K) * 2
            gb = tb(proj_dims["g"]) if proj_dims.get("g") else 0
            ub, db = tb(proj_dims["u"]), tb(proj_dims["d"])
            spec["proj_bytes"] = (gb, ub, db)
            spec["expert_bytes"] = gb + ub + db
        if ram_experts is None and spec.get("expert_bytes"):
            ram_experts = self.compute_ram_experts(len(up_keys), spec["expert_bytes"])
        elif ram_experts is None:
            ram_experts = len(up_keys)
        spec["ram_experts"] = min(len(up_keys), max(0, int(ram_experts)))
        self.specs.append(spec)
        self.live_layers += 1
        idx = len(self.specs) - 1
        self.by_key[key] = idx
        if aux is not None:
            self.aux[idx] = aux
        msg = ("layer", {k: v for k, v in spec.items() if k != "proj_dims"})
        if self.inprocess:
            self._inproc_inbox.put(msg)
        else:
            self._send_queue.put(msg)
        return idx

    def commit_module(self, module_key):
        """
        Called by the loader after a top-level module has committed on the GPU side: take whatever
        the worker has sent so far (acks, pinned-arena chunks, errors) without waiting for it. The
        worker loads behind the parent at its own pace and the parent only waits for it in
        ensure_started, before the first forward; an error in the worker still surfaces within a
        module of happening
        """
        if self.inprocess:
            if self._inproc_outbox is None:
                return
            while not self._inproc_outbox.empty():
                if not self._pump(0):
                    break
            return
        if self.proc is None or self.conn is None:
            return
        while self.conn.poll(0):
            self._pump(0)

    def ensure_started(self):
        if self.started or not self.specs:
            return
        while self.acked < len(self.specs):
            self._pump(1.0)
        if self.inprocess:
            self._inproc_inbox.put(("finish_load",))
            while not self._inproc_loaded:
                self._pump(1.0)
            if self._loader_thread is not None:
                self._loader_thread.join(timeout = 5)
            # Drain any remaining pin_chunk messages posted right before loaded
            while not self._inproc_outbox.empty():
                self._pump(0)
        else:
            if self._arena_pending is not None and self._arena_pending[4] is not None:
                self._sealed_ack = False
                self._send_queue.put(("seal",))
                while not self._sealed_ack:
                    self._pump(1.0)
            self._pin_pending_chunk()
        self._release_stc_retain()

        max_hi = max(s["hi"] for s in self.specs)
        max_ho = max(s["ho"] for s in self.specs)
        max_topk = max(s["topk"] for s in self.specs)
        # All staged sections must be contiguous 2D blocks: torch implements strided GPU<->CPU
        # copies with a host-side staging pass at enqueue time, which breaks stream ordering (the
        # readback would ship the slot's *previous* contents). Uniform dims keep every copy a
        # full-width contiguous slice
        assert all(s["hi"] == max_hi and s["ho"] == max_ho and s["topk"] == max_topk
                   for s in self.specs), "CPU MoE offload requires uniform expert dims and top-k"

        off_x = 0
        off_sel = _align64(off_x + self.cap_rows * max_hi * 2)
        off_w = _align64(off_sel + self.cap_rows * max_topk * 4)
        off_out = _align64(off_w + self.cap_rows * max_topk * 2)
        slot_size = _align64(off_out + self.cap_rows * max_ho * 4)
        self.layout = dict(
            num_slots = self.num_slots, slot_size = slot_size, cap_rows = self.cap_rows,
            max_hi = max_hi, max_ho = max_ho, max_topk = max_topk,
        )

        self.layout["wstage_off"] = MOE_CTRL_SIZE + self.num_slots * slot_size
        self.layout["num_wslots"] = self.num_wslots
        self.layout["wslot_size"] = self.wslot_size
        self.layout["cpu_prof"] = TUNING.cpu_prof
        size = MOE_CTRL_SIZE + self.num_slots * slot_size + self.num_wslots * self.wslot_size
        if self.inprocess:
            self.shm_mmap = mmap.mmap(-1, size, mmap.MAP_PRIVATE, mmap.PROT_READ | mmap.PROT_WRITE)
            raw_buf = self.shm_mmap
        else:
            check_shm_capacity(size, "The CPU MoE offload handoff segment")
            self.shm = shared_memory.SharedMemory(create = True, size = size)
            raw_buf = self.shm.buf
        buf = np.frombuffer(raw_buf, dtype = np.uint8)
        buf[:MOE_CTRL_SIZE] = 0
        self.base_ptr = buf.ctypes.data
        self._register_handoff(size)
        # GPU-visible alias of the registered buffer: equal to base_ptr under UVA (Linux
        # desktop), but a distinct address under WDDM (Windows), where the host VA is not a
        # valid device pointer
        self.gpu_base_ptr = cuda_host_get_device_pointer(self.base_ptr)

        u32 = np.frombuffer(raw_buf, dtype = np.uint32)
        self.v_quit = u32[0:1]
        self.v_pass_wake = u32[16:17]
        self.v_hot = u32[17:18]
        self.v_abort = u32[32:33]
        self.v_ready = u32[48:49]
        self.v_jobs_tail = u32[64:65]
        self.v_jobs_head = u32[80:81]
        self.v_jobs = np.frombuffer(
            raw_buf, dtype = np.uint32,
            offset = MOE_CTRL_JOBS_OFFSET, count = MOE_JOB_RING * (MOE_JOB_BYTES // 4)).reshape(MOE_JOB_RING, MOE_JOB_BYTES // 4)

        self.slots = []
        for s in range(self.num_slots):
            sbase = MOE_CTRL_SIZE + s * slot_size
            def view(off, count, dtype):
                return torch.frombuffer(raw_buf, dtype = dtype, count = count,
                                        offset = sbase + off)
            # Device-visible aliases of the slot's data sections, for the fused issue/collect
            # kernels' zero-copy accesses (same mapped registration as the flag words)
            gpu_data = self.gpu_base_ptr + sbase
            self.slots.append(dict(
                x = view(off_x, self.cap_rows * max_hi, torch.half).view(self.cap_rows, max_hi),
                sel = view(off_sel, self.cap_rows * max_topk, torch.int32).view(self.cap_rows, max_topk),
                w = view(off_w, self.cap_rows * max_topk, torch.half).view(self.cap_rows, max_topk),
                out = view(off_out, self.cap_rows * max_ho, torch.float).view(self.cap_rows, max_ho),
                x_dev = gpu_data + off_x,
                sel_dev = gpu_data + off_sel,
                w_dev = gpu_data + off_w,
                out_dev = gpu_data + off_out,
                data_ready = self.gpu_base_ptr + MOE_SLOT_FLAGS_OFFSET + s * 64,
                done = self.gpu_base_ptr + MOE_SLOT_FLAGS_OFFSET + 64 * MOE_MAX_SLOTS + s * 64,
                consumed = self.gpu_base_ptr + MOE_SLOT_FLAGS_OFFSET + 2 * 64 * MOE_MAX_SLOTS + s * 64,
            ))
        # Per-device empty-job gates for the fused kernels (issue writes, collect reads)
        self.dev_count = {}

        # Weight-staging views, flags and streams for GPU-streamed prefill
        self.wviews = []
        for s in range(self.num_wslots):
            self.wviews.append(torch.frombuffer(
                raw_buf, dtype = torch.int16, count = self.wslot_size // 2,
                offset = self.layout["wstage_off"] + s * self.wslot_size))
        # Wslot flag banks sit after data_ready/done/consumed (keep in sync with
        # moe_handoff.h's layout comment and the watchdog unblock above)
        fl = self.gpu_base_ptr + MOE_SLOT_FLAGS_OFFSET + 3 * 64 * MOE_MAX_SLOTS
        self.stage_done_addr = [fl + s * 64 for s in range(MOE_MAX_WSLOTS)]
        self.pinned_free_addr = [fl + 64 * MOE_MAX_WSLOTS + s * 64 for s in range(MOE_MAX_WSLOTS)]
        self.v_stage_tail = u32[MOE_STAGE_TAIL_OFFSET // 4 : MOE_STAGE_TAIL_OFFSET // 4 + 1]
        self.v_stage_head = u32[MOE_STAGE_HEAD_OFFSET // 4 : MOE_STAGE_HEAD_OFFSET // 4 + 1]
        self.v_stage_jobs = np.frombuffer(
            raw_buf, dtype = np.uint32,
            offset = MOE_STAGE_JOBS_OFFSET, count = MOE_STAGE_RING * (MOE_JOB_BYTES // 4)).reshape(MOE_STAGE_RING, MOE_JOB_BYTES // 4)
        # Per-device CUDA state for the streamed-prefill path (copy stream, VRAM ring, events)
        self.sstate = {}

        if self.inprocess:
            # Confine host/CUDA threads before starting the in-process worker so the C++ pool's
            # pthread_setaffinity_np worker pins (and worker 0) are not overwritten onto host_cpus.
            self._affinity_counted = _apply_host_affinity(self.threads, TUNING.host_cores)
            ext.exl3_moe_cpu_set_prof(self.layout.get("cpu_prof", False))
            self._worker_thread = threading.Thread(
                target = ext.exl3_moe_cpu_worker_run,
                args = (
                    self.base_ptr,
                    self.layout["num_slots"], self.layout["slot_size"], self.layout["cap_rows"],
                    self.layout["max_hi"], self.layout["max_ho"], self.layout["max_topk"],
                    self.layout["wstage_off"], self.layout["num_wslots"], self.layout["wslot_size"],
                    self.threads, self.stage_threads,
                ),
                daemon = True,
            )
            self._worker_thread.start()
        else:
            self._send_queue.put(("start", self.shm.name, self.layout))

        t0 = time.time()
        # Startup is now just the shared-memory attach, layer registration and thread spawn
        # (hugepage promotion runs in the worker's background); the limit stays generous for
        # slow hosts and is overridable
        timeout = float(os.environ.get("EXL3_MOE_CPU_START_TIMEOUT", "60"))
        self.started = True
        while not self.v_ready[0]:
            if not self._worker_alive():
                self.started = False
                raise RuntimeError("CPU MoE worker died during startup")
            if time.time() - t0 > timeout:
                self.started = False
                raise RuntimeError(
                    f"CPU MoE worker startup timeout ({timeout:.0f} s; EXL3_MOE_CPU_START_TIMEOUT overrides)")
            time.sleep(0.005)
        self._flags_u32 = u32
        self._start_watchdog()
        if self.inprocess and self._inproc_arena is not None:
            threading.Thread(target = self._inproc_arena.promote_hugepages, daemon = True).start()
        kern = ext.exl3_moe_cpu_active_tier_display()
        mode_tag = "in-process" if self.inprocess else "worker"
        total_cpu_exp = sum(len(s["up_keys"]) for s in self.specs)
        ram_cpu_exp = sum(self.layer_ram_counts) if self.layer_ram_counts else total_cpu_exp
        cold_info = f", {ram_cpu_exp}/{total_cpu_exp} experts in RAM ({total_cpu_exp - ram_cpu_exp} cold disk LRU/{self.cold_slots}s)" \
            if ram_cpu_exp < total_cpu_exp else ""
        print(f" -- CPU MoE {mode_tag} started: {len(self.specs)} layers, {kern}, {self.threads} threads{cold_info}")
        if not self.inprocess:
            # The worker was spawned before this and pins its own threads; keep the host off them
            self._affinity_counted = _apply_host_affinity(self.threads, TUNING.host_cores)

    def _start_watchdog(self):
        """
        GPU-side waits go through stream memops (no timeout, unlike the fallback kernel's 30s
        abort), so a dead worker would otherwise hang the stream forever. Detect it host-side
        and unblock every pending GEQ wait by writing satisfying values into the flags, then set
        the abort flag so the next begin_pass raises.
        """
        def wd():
            while True:
                if not self.started or (not self.inprocess and self.proc is None) or (self.inprocess and self._worker_thread is None):
                    return
                if not self._worker_alive():
                    try:
                        u32 = self._flags_u32
                        seq, wseq = self.seq + 1, self.wseq + 1
                        done0 = MOE_SLOT_FLAGS_OFFSET + 64 * MOE_MAX_SLOTS
                        cons0 = MOE_SLOT_FLAGS_OFFSET + 2 * 64 * MOE_MAX_SLOTS
                        for s in range(MOE_MAX_SLOTS):
                            _write_flag(u32, done0 + s * 64, seq)
                            _write_flag(u32, cons0 + s * 64, seq)
                        fl = MOE_SLOT_FLAGS_OFFSET + 3 * 64 * MOE_MAX_SLOTS
                        for s in range(MOE_MAX_WSLOTS):
                            _write_flag(u32, fl + s * 64, wseq)                         # stage_done
                            _write_flag(u32, fl + 64 * MOE_MAX_WSLOTS + s * 64, wseq)   # pinned_free
                        self.v_abort[0] = 1
                    except Exception:
                        pass
                    return
                time.sleep(0.5)

        threading.Thread(target = wd, daemon = True).start()

    def begin_pass(self):
        if not self.started:
            self.ensure_started()
        if not self.started:
            return
        if self.v_abort[0]:
            raise RuntimeError("CPU MoE worker timed out (abort flag set)")
        self.v_pass_wake[0] += 1

    def submit(self, layer_idx, y, selected_experts, routing_weights):
        """
        Enqueue the routed-expert computation for one offloaded layer onto the current CUDA
        stream; returns the (asynchronously filled) float output tensor. Never synchronizes the
        host with the stream.
        """
        # Device guard: the flag kernels launch on the *current* device's current stream, which
        # need not match the layer's device (e.g. a model loaded entirely on cuda:1)
        with torch.cuda.device(y.device):
            spec = self.specs[layer_idx]
            h = y.shape[1]
            out = torch.empty((y.shape[0], h), dtype = torch.float, device = y.device)
            if os.environ.get("EXL3_MOE_SUBMIT_PROF"):
                if not hasattr(self, "_prof_ev"):
                    self._prof_ev = []
                ev0 = torch.cuda.Event(enable_timing = True)
                ev1 = torch.cuda.Event(enable_timing = True)
                ev0.record()
                jobs, rtmp = self._issue_compute(layer_idx, y, selected_experts, routing_weights, spec, out, h)
                self._collect_compute(jobs, out, rtmp, h)
                ev1.record()
                self._prof_ev.append((ev0, ev1))
                if len(self._prof_ev) >= 64:
                    done_ms = [a.elapsed_time(b) for a, b in self._prof_ev[:-1] if b.query()]
                    if done_ms:
                        done_ms.sort()
                        print(f" -- submit prof ({len(done_ms)} brackets, stream ms): "
                              f"med {done_ms[len(done_ms) // 2]:.3f} "
                              f"p90 {done_ms[int(len(done_ms) * 0.9)]:.3f} "
                              f"max {done_ms[-1]:.3f}", flush = True)
                    self._prof_ev = self._prof_ev[-1:]
            else:
                jobs, rtmp = self._issue_compute(layer_idx, y, selected_experts, routing_weights, spec, out, h)
                self._collect_compute(jobs, out, rtmp, h)
        return out

    def submit_issue(self, layer_idx, y, selected_experts, routing_weights):
        """
        Two-phase submit for the per-layer expert split: stage this layer's inputs and publish
        the compute job(s) nwo, defer the stream-side waits and readbacks to submit_collect so
        the caller can enqueue its own GPU expert work in between. That work then executes
        concurrently with the worker instead of behind the flag wait.
        """
        with torch.cuda.device(y.device):
            spec = self.specs[layer_idx]
            h = y.shape[1]
            out = torch.empty((y.shape[0], h), dtype = torch.float, device = y.device)
            jobs, rtmp = self._issue_compute(layer_idx, y, selected_experts, routing_weights, spec, out, h)
        return (jobs, rtmp, out, h, y.device)

    def submit_collect(self, handle):
        """Enqueue the deferred flag waits and readbacks; returns the (asynchronously
        filled) output tensor. Never synchronizes the host."""
        jobs, rtmp, out, h, dev = handle
        with torch.cuda.device(dev):
            self._collect_compute(jobs, out, rtmp, h)
        return out

    def submit_issue_fused(self, layer_idx, y, selected_experts, routing_weights,
                           split_map, split_hist, first_cpu):
        """
        Kernel-fused variant of submit_issue for decode-size jobs: ONE kernel launch stages
        sel/x/w straight into the pinned slot with zero-copy stores (replacing the int32
        cast, the zero-pad and three cudaMemcpyAsync launches), doubling as moe_split_map in
        dynamic-placement mode (in-place sel translate + hit histogram). When no selected
        expert is CPU-resident, the activation/weight payload is skipped entirely, the
        worker skips the compute, and the fused collect skips the readback: an inactive
        layer costs two flag memops and two near-empty kernels, and no PCIe payload.

        Returns None if the job shape does not fit the single-slot fast path (caller falls
        back to the copy path). selected_experts must hold RAW router ids here; translation
        (dynamic map or static tail offset) happens inside the kernel.
        """
        rows = y.shape[0]
        spec = self.specs[layer_idx]
        if rows > self.cap_rows or not (y.is_contiguous() and routing_weights.is_contiguous()):
            return None
        h_ = y.shape[1]
        dev = y.device
        counts = self.dev_count.get(dev)
        if counts is None:
            counts = self.dev_count[dev] = \
                torch.zeros((self.num_slots,), dtype = torch.int32, device = dev)
        slot_idx = self.next_slot
        self.next_slot = (self.next_slot + 1) % self.num_slots
        self.seq += 1
        seq = self.seq
        slot = self.slots[slot_idx]
        # One extension call: the job descriptor into the shared ring, the slot's consumed wait,
        # the issue kernel and the data_ready flag, all on the stream of y's device. It declines
        # (touching nothing) only when the job ring is near overflow, which a long prefill can
        # reach; then throttle on the worker's progress and retry
        cpp_layer = self.layer_handles[layer_idx]
        args = (self.base_ptr, seq, cpp_layer, rows, spec["topk"], slot_idx, self.slot_last_seq[slot_idx],
                selected_experts.view(-1), split_map, split_hist, y, routing_weights,
                slot["sel_dev"], slot["x_dev"], slot["w_dev"], counts, spec["hi"], first_cpu,
                slot["data_ready"], slot["consumed"], self.gpu_base_ptr + 128)
        if not ext.exl3_moe_split_issue_fused(*args):
            while int(self.v_jobs_tail[0]) - int(self.v_jobs_head[0]) >= MOE_JOB_RING - 4:
                if self.v_abort[0] or not self._worker_alive():
                    raise RuntimeError("CPU MoE worker failed (ring stall)")
                time.sleep(0.0002)
            ext.exl3_moe_split_issue_fused(*args)
        self.slot_last_seq[slot_idx] = seq
        return (seq, slot_idx, rows, h_, spec["ho"], dev, counts)

    def submit_collect_fused(self, handle, final_2d):
        """Fold the worker's partial into final_2d (rows, h) in place, straight from the
        pinned slot, or, for a job the issue kernel recorded as empty, do nothing (no
        PCIe reads). Never synchronizes the host."""
        seq, slot_idx, rows, h_, ho, dev, counts = handle
        slot = self.slots[slot_idx]
        ext.exl3_moe_split_collect_fused(
            final_2d, slot["out_dev"], counts, slot_idx, ho,
            slot["done"], seq, slot["consumed"], self.gpu_base_ptr + 128)

    def _issue_compute(self, layer_idx, y, selected_experts, routing_weights, spec, out, h):
        """
        Stage inputs and publish one compute job per cap_rows chunk (descriptors, D2H copies
        and data_ready flags only). Waits and readbacks are deferred to _collect_compute so
        other GPU work can be enqueued in between. BUT! Only up to num_slots jobs deep: a
        deeper batch inline-collects the (i - num_slots)-th job before reusing its slot.
        Without the window, slot reuse inside one batch waits on a consumed flag whose write
        (in the deferred collect) sits BEHIND the wait on the same stream (an in-stream
        deadlock (second-prompt freeze)) and even under the old done-flag gating the
        worker's next compute could overwrite a slot output the deferred readback had not
        fetched yet. Caller holds device guard.
        """
        rows = y.shape[0]
        h_ = y.shape[1]
        hi = spec["hi"]
        ho = spec["ho"]
        sel32 = selected_experts.to(torch.int32)
        # Zero-pad up to the quantized input width on the GPU so every D2H below is a contiguous
        # full-width block (see the assert in ensure_started for why this matters)
        y_pad = torch.nn.functional.pad(y, (0, hi - h_)) if hi != h_ else y
        rtmp = torch.empty((min(self.cap_rows, rows), ho), dtype = torch.float, device = y.device) \
            if ho != h_ else None
        jobs = []
        for a in range(0, rows, self.cap_rows):
            if len(jobs) >= self.num_slots:
                self._collect_one(jobs.pop(0), out, rtmp, h)
            b = min(a + self.cap_rows, rows)
            n = b - a
            slot_idx = self.next_slot
            self.next_slot = (self.next_slot + 1) % self.num_slots
            self.seq += 1
            seq = self.seq
            slot = self.slots[slot_idx]

            # Descriptor first (host-visible before the GPU can publish the data flag). Throttle
            # against ring overflow: a long prefill enqueues every job of the pass with no host
            # sync, and overwriting unconsumed descriptors corrupts the whole stream
            tail = int(self.v_jobs_tail[0])
            if tail - int(self.v_jobs_head[0]) >= MOE_JOB_RING - 4:
                while tail - int(self.v_jobs_head[0]) >= MOE_JOB_RING - 4:
                    if self.v_abort[0] or not self._worker_alive():
                        raise RuntimeError("CPU MoE worker failed (ring stall)")
                    time.sleep(0.0002)
            job = self.v_jobs[tail % MOE_JOB_RING]
            _set_job_seq(job, seq)
            job[1] = self.layer_handles[layer_idx]
            job[2] = n
            job[3] = spec["topk"]
            job[4] = slot_idx
            job[5] = 0    # MOE_JOB_KIND_COMPUTE
            self.v_jobs_tail[0] = tail + 1

            # Serialize on the previous tenant's output having been read back (consumed flag,
            # written by the collecting stream after its D2H), not merely computed (done flag):
            # with offloaded layers spread over multiple devices, the previous tenant's collect
            # may sit queued on a different stream than this issue
            if self.slot_last_seq[slot_idx]:
                ext.exl3_moe_flag_wait(slot["consumed"], self.slot_last_seq[slot_idx], self.gpu_base_ptr + 128)
            slot["x"][:n].copy_(y_pad[a:b], non_blocking = True)
            slot["sel"][:n].copy_(sel32[a:b], non_blocking = True)
            slot["w"][:n].copy_(routing_weights[a:b], non_blocking = True)
            ext.exl3_moe_flag_write(slot["data_ready"], seq)
            self.slot_last_seq[slot_idx] = seq
            jobs.append((seq, slot_idx, a, b, n))
        return jobs, rtmp

    def _collect_one(self, job, out, rtmp, h):
        seq, slot_idx, a, b, n = job
        slot = self.slots[slot_idx]
        ext.exl3_moe_flag_wait(slot["done"], seq, self.gpu_base_ptr + 128)
        if rtmp is None:
            out[a:b].copy_(slot["out"][:n], non_blocking = True)
        else:
            rtmp[:n].copy_(slot["out"][:n], non_blocking = True)
            out[a:b] = rtmp[:n, :h]
        # Publish consumption AFTER the readback on this same stream: the slot's next tenant
        # (possibly issuing from another device) gates on this
        ext.exl3_moe_flag_write(slot["consumed"], seq)

    def _collect_compute(self, jobs, out, rtmp, h):
        """Wait for each still-pending job and read its output back; the padded width is
        trimmed on the GPU. Jobs beyond the slot count were already collected inline by the
        issue loop's sliding window. Caller holds the device guard."""
        for job in jobs:
            self._collect_one(job, out, rtmp, h)

    def _max_proj_numel(self):
        mx = 0
        for s in self.specs:
            pd = s.get("proj_dims")
            if pd:
                for k in ("g", "u", "d"):
                    if pd.get(k):
                        mx = max(mx, pd[k][0] * pd[k][1])
        return mx

    def _stream_layout(self, spec):
        """Packed trellis layout of a layer's streamed projections as ((group, planar) for g, u,
        d), plus whether any of them needs the GPU restore pass. The arena holds the bytes in
        the layout the CPU kernel tier wants per bitrate (exl3_moe_cpu_swizzle_group /
        exl3_moe_cpu_planar_layout, the same rule the child loader and expert replacement
        apply), and the GPU kernels only read native order, so every packed projection is
        restored after its DMA. Rates are fixed per layer, so the policy is cached on the spec;
        a layer with nothing packed reads vram_slots directly (no ring, no copy pass)"""
        lay = spec.get("stream_layout")
        if lay is None:
            pd = spec["proj_dims"]
            lay = []
            for nm in ("g", "u", "d"):
                if pd.get(nm) and TUNING.swizzle:
                    K = pd[nm][2]
                    lay.append((int(ext.exl3_moe_cpu_swizzle_group(K)),
                                int(ext.exl3_moe_cpu_planar_layout(K))))
                else:
                    lay.append((0, 0))
            lay = spec["stream_layout"] = (tuple(lay), any(g or p for g, p in lay))
        return lay

    def _device_buffers(self, device, spec = None):
        """The persistent device-side buffers of the streamed-prefill path (VRAM weight ring,
        native-order ring for restored experts, reconstruct scratch, fused-tier buffers, batched
        tier statics), created on first request per device. The autosplit loader requests them
        during a layer's measured load (prefill_worst_case_parts), before the worker starts, so
        they count as allocated when the split is planned instead of appearing on the first real
        prefill; _ensure_stream_state adopts them. The native-order ring exists only once a
        layer whose experts arrive packed asks for it (spec given), so hosts whose tier packs
        nothing never allocate it; once allocated it stays for later layers to account for"""
        key = torch.device(device).index or 0
        d = self._dev_bufs.get(key)
        mx = self._max_proj_numel()
        if d is None:
            d = dict(
                vram_slots = [torch.empty(self.wslot_size // 2, dtype = torch.int16, device = device)
                              for _ in range(self.num_wslots)],
                native_slots = None,
                w_scratch = None,
                fused_bufs = {},
                recon = {},
            )
            self._dev_bufs[key] = d
        if spec is not None and d["native_slots"] is None and self._stream_layout(spec)[1]:
            d["native_slots"] = [torch.empty(self.wslot_size // 2, dtype = torch.int16, device = device)
                                 for _ in range(self.num_wslots)]
        # Reconstruct scratch sized for the largest projection registered so far; grows if a
        # later layer is larger
        if mx and (d["w_scratch"] is None or d["w_scratch"].numel() < mx):
            d["w_scratch"] = torch.empty(mx, dtype = torch.half, device = device)
        return d

    def _ensure_stream_state(self, device):
        key = torch.device(device).index or 0
        st = self.sstate.get(key)
        if st is not None:
            return st
        bufs = self._device_buffers(device)
        st = dict(
            copy_stream = torch.cuda.Stream(device = device),
            vram_slots = bufs["vram_slots"],
            native_slots = bufs["native_slots"],
            wready_ev = [torch.cuda.Event() for _ in range(self.num_wslots)],
            wconsumed_ev = [torch.cuda.Event() for _ in range(self.num_wslots)],
            wslot_used = [False] * self.num_wslots,
            w_scratch = bufs["w_scratch"],
            # Fused-tier (exl3_moe) temp buffers per (hidden, intermediate) shape and the
            # batched reconstruct tier state per layer, shared with the preallocated buffers
            fused_t = TUNING.stream_fused_t,
            fused_bufs = bufs["fused_bufs"],
            # Batched reconstruct tier state per layer (moe_batch_recon.BatchReconLayer)
            recon = bufs["recon"],
        )

        # Probe pinned->device bandwidth once: the break-even assignment count for streaming an
        # expert scales inversely with the link's bandwidth, so a chipset-attached x4 card needs
        # a much hotter expert to justify the weight DMA than a CPU-direct x16 one. An explicit
        # EXL3_MOE_STREAM_T overrides the scaling.
        probe = min(self.wslot_size, 16 << 20)
        ev0, ev1 = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        def timed_copy():
            ev0.record(st["copy_stream"])
            st["vram_slots"][0][:probe // 2].copy_(self.wviews[0][:probe // 2], non_blocking = True)
            ev1.record(st["copy_stream"])
            ev1.synchronize()
            return probe / (ev0.elapsed_time(ev1) * 1e-3) / 1e9   # GB/s
        with torch.cuda.stream(st["copy_stream"]):
            # streaming keeps the link awake, so the sustained awake rate is the one to use
            bw = probe_bandwidth(timed_copy)
        st["bw"] = bw
        if st["native_slots"] is not None:
            # The ring was carved on the compute stream during the measured load; the copy
            # stream writes into it, so its first write is ordered after that stream (the
            # allocator may have recycled a block whose last user is still queued there)
            st["copy_stream"].wait_stream(torch.cuda.current_stream())
        if TUNING.stream_t_explicit:
            st["stream_t"] = self.stream_t
        else:
            # Calibrated on Qwen3.8-Flash-Next (512 experts, 410 on the CPU, 12 threads) over
            # gen5 x16 (57 GB/s), gen5 x8 (29 GB/s) and gen4 x4 (6.7 GB/s) links: 8 was best
            # on both gen5 links (4 and 16 both slower), 16 on gen4 x4 (32 no better). The
            # break-even count grows with the square root of the bandwidth deficit, not
            # linearly: the tail's CPU cost falls with the same rows the streaming gains
            st["stream_t"] = max(self.stream_t, int(round(self.stream_t * (25.0 / max(bw, 0.5)) ** 0.5)))
        if TUNING.stream_debug:
            print(f" -- stream state cuda:{key}: pinned->device {bw:.1f} GB/s, "
                  f"stream_t {st['stream_t']}")
        self.sstate[key] = st
        return st

    def _dq_linear(self, x, trellis_view, dims, suh, svh, bias, w_scratch, out_dtype = torch.half):
        """reconstruct-path linear: had_in(x * suh) @ W -> had_out * svh (+ bias). out_dtype
        follows the resident experts (fp32 for the down projection, the model's interm_dtype
        for gate/up): on models with massive activations the output-side Hadamard concentrates
        a 128-block past the fp16 range, and an in-place fp16 transform overflows to inf"""
        k, n, K = dims
        xh = torch.empty_like(x)
        ext.had_r_128(x, xh, suh, None, 1.0)
        w = w_scratch[:k * n].view(k, n)
        ext.reconstruct(w, trellis_view, K, False, True)
        y = torch.empty((x.shape[0], n), dtype = out_dtype, device = x.device)
        ext.hgemm(xh, w, y)
        ext.had_r_128(y, y, None, svh, 1.0)
        if bias is not None:
            y += bias
        return y

    def _act(self, spec, g, u):
        act = spec["activation"]
        if act in (0, 1):
            # Nonzero act_limit clamps up symmetrically and the activated gate from above,
            # before the multiply (mirrors the act_mul kernels; DS4 ships swiglu_limit = 10
            # with plain silu)
            fn = torch.nn.functional.silu if act == 0 else torch.nn.functional.gelu
            av, uf = fn(g.float()), u.float()
            lim = spec["act_limit"]
            if lim:
                av = av.clamp(max = lim)
                uf = uf.clamp(-lim, lim)
            return (av * uf).half()
        if act == 3:
            lim = spec["act_limit"]
            gf = g.float().clamp(max = lim)
            uf = u.float().clamp(-lim, lim)
            return ((uf + 1.0) * gf * torch.sigmoid(1.702 * gf)).half()
        if act == 5:
            a = torch.empty(g.shape, dtype = torch.half, device = g.device)
            ext.softcap_swiglu_mul(g, u, a, spec["act_limit"], spec["act_limit2"])
            return a
        uf = torch.nn.functional.relu(u.float())
        return (uf * uf).half()

    # -- promote-on-miss transfers ---------------------------------------------------------------
    #
    # With the pinned arena the parent maps the worker's expert memory, so an expert moves between
    # the GPU slot tensors and its arena block by DMA on a side stream: no checkpoint read, no
    # worker message, no quiesce. The arena holds the bytes in the CPU tier's packed layout
    # (_stream_layout), the GPU slots in native order, so a transfer repacks through the staging
    # buffers with the same bounded strided copies the child loader uses, including fractional
    # halfword planes. The caller orders the transfers against the compute streams
    # (block_sparse_mlp_cpu._split_promote_decide).

    def set_hot(self, hot):
        """Keep the worker polling between passes (the next one is a draft/verify handoff away, sooner than a nap's
        wake-up), or let it nap again"""
        if self.started:
            self.v_hot[0] = 1 if hot else 0


    def promote_ready(self, layer_idx, cpu_local):
        """Whether worker expert `cpu_local` of `layer_idx` can be moved by DMA: the arena is
        mapped here and the expert's chunks were page-locked (the pinning may have stopped short)"""
        if not self.pinned or layer_idx >= len(self.layer_blocks) or self.layer_blocks[layer_idx] is None:
            return False
        if self.layer_blocks[layer_idx][cpu_local] is None:
            return False
        if layer_idx not in self.aux or self.specs[layer_idx].get("expert_bytes") is None:
            return False
        chunks = {self.layer_blocks[layer_idx][cpu_local][0]}
        for proj in self.layer_auxloc[layer_idx][cpu_local]:
            chunks |= {loc[0] for loc in proj if loc is not None}
        return all(c < len(self.arena_views) and self.arena_views[c] is not None for c in chunks)


    def _promo_state(self, device):
        key = torch.device(device).index or 0
        P = self._promo.get(key)
        if P is None:
            eb = max(sp.get("expert_bytes") or 0 for sp in self.specs)
            P = self._promo[key] = dict(
                stream = torch.cuda.Stream(device = device),
                raw = torch.empty(eb // 2, dtype = torch.int16, device = device),
            )
        return P


    def promo_stream(self, device):
        return self._promo_state(device)["stream"]


    def promo_drain(self):
        """Wait for the in-flight promote-on-miss transfers, ahead of releasing the GPU slots and arena pages they write"""
        for P in self._promo.values():
            P["stream"].synchronize()


    def _promo_parts(self, layer_idx, linears):
        """(projection index in the worker's (g, u, d) order, name, Linear, byte offset, bytes) of
        the expert's projections; `linears` is (gate or None, up, down)"""
        spec = self.specs[layer_idx]
        gb, ub, db = spec["proj_bytes"]
        parts, li, off = [], 0, 0
        for name, lin, nb in zip(("g", "u", "d"), linears, (gb, ub, db)):
            if lin is None:
                continue
            parts.append((li, name, lin, off, nb))
            li += 1
            off += nb
        return parts


    def promote_expert(self, layer_idx, cpu_local, linears):
        """Copy worker expert `cpu_local` into the GPU slot `linears` (gate or None, up, down):
        the trellis block by DMA from the arena, repacked to native order, the aux tensors from
        their GPU copies. Enqueued on the device's promotion stream; returns the event after it"""
        spec = self.specs[layer_idx]
        eb = spec["expert_bytes"]
        ci, off = self.layer_blocks[layer_idx][cpu_local]
        src = self.arena_views[ci][off // 2 : (off + eb) // 2]
        layout, _ = self._stream_layout(spec)
        aux = self.aux[layer_idx]
        up = linears[1]
        P = self._promo_state(up.trellis.device)
        stream = P["stream"]
        with torch.cuda.stream(stream):
            raw = P["raw"][:eb // 2]
            # Raw memcpy: torch's copy_ does not take the registered arena for pinned memory and would
            # copy synchronously (the same for the device-to-host copies of demote_expert)
            ext.cuda_memcpy_async(raw.data_ptr(), src.data_ptr(), eb, 1)
            for li, name, lin, o, nb in self._promo_parts(layer_idx, linears):
                dst = lin.trellis.view(torch.int16)
                piece = raw[o // 2 : (o + nb) // 2]
                group, planar = layout[("g", "u", "d").index(name)]
                if group:
                    _copy_unpacked(dst, piece.view(dst.shape), group, planar)
                else:
                    dst.view(-1).copy_(piece)
                for an, attr in (("suh", "suh"), ("svh", "svh"), ("bias", "bias")):
                    lst = aux.get(f"{an}_{name}")
                    t = getattr(lin, attr, None)
                    if lst is None or lst[cpu_local] is None or t is None:
                        continue
                    t.copy_(lst[cpu_local], non_blocking = True)
            ev = torch.cuda.Event()
            ev.record(stream)
        return ev


    def demote_expert(self, layer_idx, cpu_local, linears):
        """Copy the GPU slot `linears` into worker expert `cpu_local`: the trellis block repacked
        and DMA'd into the arena, the aux tensors into both their GPU copies (the streamed
        prefill's) and the arena (the CPU kernel's). The worker slot must be unused (unmapped)
        until the returned event has landed"""
        spec = self.specs[layer_idx]
        eb = spec["expert_bytes"]
        ci, off = self.layer_blocks[layer_idx][cpu_local]
        dst_block = self.arena_views[ci][off // 2 : (off + eb) // 2]
        layout, _ = self._stream_layout(spec)
        aux = self.aux[layer_idx]
        locs = self.layer_auxloc[layer_idx][cpu_local]
        up = linears[1]
        P = self._promo_state(up.trellis.device)
        stream = P["stream"]
        hold = []
        with torch.cuda.stream(stream):
            raw = P["raw"][:eb // 2]
            for li, name, lin, o, nb in self._promo_parts(layer_idx, linears):
                srct = lin.trellis.view(torch.int16)
                piece = raw[o // 2 : (o + nb) // 2]
                group, planar = layout[("g", "u", "d").index(name)]
                if group:
                    _copy_repacked(piece.view(srct.shape), srct, group, planar)
                else:
                    piece.copy_(srct.view(-1))
                for j, (an, attr) in enumerate((("suh", "suh"), ("svh", "svh"), ("bias", "bias"))):
                    lst = aux.get(f"{an}_{name}")
                    t = getattr(lin, attr, None)
                    if lst is None or lst[cpu_local] is None or t is None:
                        continue
                    lst[cpu_local].copy_(t, non_blocking = True)
                    loc = locs[li][j]
                    if loc is not None:
                        lc, lo, ln = loc
                        tc = t.contiguous()
                        if tc is not t:
                            hold.append(tc)      # a temporary: kept alive until the copy has landed
                        ext.cuda_memcpy_async(self.arena_views[lc].data_ptr() + lo, tc.data_ptr(), ln, 2)
            ext.cuda_memcpy_async(dst_block.data_ptr(), raw.data_ptr(), eb, 2)
            ev = torch.cuda.Event()
            ev.record(stream)
            if hold:
                # Temporaries live until their copies have landed; landed entries are dropped on the
                # next call (no synchronization on the transfer stream)
                P["hold"] = [(e, ts) for e, ts in P.get("hold", ()) if not e.query()] + [(ev, hold)]
        return ev


    def install_expert(self, layer_idx, local_idx, keys):
        """Dynamic placement: replace worker expert `local_idx` of `layer_idx` with the
        checkpoint tensors at `keys` (per-projection prefixes, gate first when gated). The
        caller must have quiesced (full stream sync => job ring drained, worker idle) before
        calling; blocks until complete."""
        if self.inprocess:
            views = self._inproc_views[layer_idx]
            ram_cnt = self.layer_ram_counts[layer_idx] if layer_idx < len(self.layer_ram_counts) else len(views[1])
            _install_in_arena(
                self._inproc_stc, [p[local_idx] for p in views], keys, ext, TUNING.swizzle,
                handle = self.layer_handles[layer_idx], ei = local_idx,
                is_cold = (local_idx >= ram_cnt),
                cold_slots = self.specs[layer_idx].get("cold_slots", self.cold_slots),
            )
            self._inproc_stc.close()
            return
        self._send_queue.put(("install", layer_idx, local_idx, keys))
        msg = self.conn.recv()
        if msg[0] != "ok":
            raise RuntimeError(f"CPU MoE worker expert install failed: {msg[1] if len(msg) > 1 else msg}")

    def _coalesced_h2d_arena(self, raw, batch, blocks, exp_b):
        """Issue true async H2D DMAs out of the cudaHostRegister'd arena on the current
        stream (copy_stream). PyTorch tensor.copy_(non_blocking=True) does not recognise
        externally registered memory as pinned and falls back to synchronous pageable
        staging copies (amplifying single-channel RAM traffic 3x). Adjacent experts in the
        same arena chunk with contiguous offsets are coalesced into one cudaMemcpyAsync."""
        raw_base = raw.data_ptr()
        n = len(batch)
        bi = 0
        while bi < n:
            ci, off = blocks[batch[bi]]
            run_bi = bi
            run_off = off
            run_len = 1
            while bi + run_len < n:
                ci2, off2 = blocks[batch[bi + run_len]]
                if ci2 == ci and off2 == run_off + run_len * exp_b:
                    run_len += 1
                else:
                    break
            src_ptr = self.arena_views[ci].data_ptr() + run_off
            dst_ptr = raw_base + run_bi * exp_b
            ext.cuda_memcpy_async(dst_ptr, src_ptr, run_len * exp_b, 1)
            bi += run_len

    def _order_streamed_experts(self, streamed, counts_h, fused_t):
        """Group streamed experts by execution tier (heavy recon, mid m_tile=64, small)
        while preserving ascending worker-slot order inside each tier so physically
        adjacent experts in the arena still coalesce into larger H2D DMAs."""
        if not fused_t:
            return sorted(streamed)
        heavy = []
        mid64 = []
        small = []
        for e in streamed:
            c = counts_h[e]
            if c > fused_t:
                heavy.append(e)
            elif c > 32:
                mid64.append(e)
            else:
                small.append(e)
        heavy.sort()
        mid64.sort()
        small.sort()
        return heavy + mid64 + small

    def _enqueue_stream_batch_dma(self, layer_idx, batch, st, spec, y_device, blocks, pinned_chunks,
                                  exp_b, gb, ub, pd, layout, restore, abort):
        """Enqueue one batch's H2D DMA + optional unswizzle on copy_stream and return its wslot."""
        copy_stream = st["copy_stream"]
        ws = self.next_wslot
        self.next_wslot = (self.next_wslot + 1) % self.num_wslots
        self.wseq += 1
        seq = self.wseq

        if blocks is not None and all(blocks[e] is not None for e in batch) and (
            pinned_chunks is None or all(blocks[e][0] < pinned_chunks for e in batch)
        ):
            with torch.cuda.stream(copy_stream):
                if st["wslot_used"][ws]:
                    copy_stream.wait_event(st["wconsumed_ev"][ws])
                raw = st["vram_slots"][ws]
                self._coalesced_h2d_arena(raw, batch, blocks, exp_b)
        else:
            stail = int(self.v_stage_tail[0])
            while stail - int(self.v_stage_head[0]) >= MOE_STAGE_RING - 2:
                if self.v_abort[0] or not self._worker_alive():
                    raise RuntimeError("CPU MoE worker failed (stage ring stall)")
                time.sleep(0.0002)
            job = self.v_stage_jobs[stail % MOE_STAGE_RING]
            _set_job_seq(job, seq)
            job[1] = self.layer_handles[layer_idx]
            job[2] = len(batch)
            job[3] = 0
            job[4] = ws
            job[5] = 1    # MOE_JOB_KIND_STAGE
            job[6] = self.wslot_prev_seq[ws] & 0xFFFFFFFF
            for bi, e in enumerate(batch):
                job[7 + bi] = e
            self.v_stage_tail[0] = stail + 1
            self.wslot_prev_seq[ws] = seq

            nbytes = len(batch) * exp_b
            with torch.cuda.stream(copy_stream):
                if st["wslot_used"][ws]:
                    copy_stream.wait_event(st["wconsumed_ev"][ws])
                ext.exl3_moe_flag_wait(self.stage_done_addr[ws], seq, abort)
                ext.cuda_memcpy_async(st["vram_slots"][ws].data_ptr(), self.wviews[ws].data_ptr(), nbytes, 1)
                ext.exl3_moe_flag_write(self.pinned_free_addr[ws], seq)

        if restore and st["native_slots"] is None:
            st["native_slots"] = self._device_buffers(y_device, spec)["native_slots"]
            copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(copy_stream):
            if restore:
                for pi, (name, off) in enumerate((("g", 0), ("u", gb), ("d", gb + ub))):
                    if not pd.get(name):
                        continue
                    k, n, K = pd[name]
                    ext.moe_unswizzle_trellis(
                        st["vram_slots"][ws], st["native_slots"][ws], len(batch), exp_b, off,
                        k // 16, n // 16, K, layout[pi][0], layout[pi][1])
            st["wready_ev"][ws].record(copy_stream)
        st["wslot_used"][ws] = True
        return ws

    def attach_cold_slots(self, layer_idx, slot_ids, gp, go, gb, up, uo, ub, dp, do, db, aux_cpu, aux_dev):
        """Attach disk-backed cold experts (e.g. lent GPU slots) onto a running worker layer."""
        if not slot_ids:
            return
        spec = self.specs[layer_idx]
        need_len = max(slot_ids) + 1
        if need_len > spec["num_experts"]:
            spec["num_experts"] = need_len
        if layer_idx < len(self.layer_blocks) and self.layer_blocks[layer_idx] is not None:
            while len(self.layer_blocks[layer_idx]) < need_len:
                self.layer_blocks[layer_idx].append(None)
        if layer_idx < len(self.layer_auxloc) and self.layer_auxloc[layer_idx] is not None:
            while len(self.layer_auxloc[layer_idx]) < need_len:
                self.layer_auxloc[layer_idx].append(None)
        aux = self.aux.get(layer_idx)
        if aux is not None and aux_dev:
            for k, new_list in aux_dev.items():
                lst = aux.get(k)
                if lst is None and new_list is not None:
                    lst = [None] * need_len
                    aux[k] = lst
                if lst is not None and new_list is not None:
                    while len(lst) < need_len:
                        lst.append(None)
                    for sid, val in zip(slot_ids, new_list):
                        lst[sid] = val
        cslots = spec.get("cold_slots", self.cold_slots)
        args = (
            slot_ids, gp, go, gb, up, uo, ub, dp, do, db,
            aux_cpu.get("suh_g", []), aux_cpu.get("svh_g", []), aux_cpu.get("bias_g", []),
            aux_cpu.get("suh_u", []), aux_cpu.get("svh_u", []), aux_cpu.get("bias_u", []),
            aux_cpu.get("suh_d", []), aux_cpu.get("svh_d", []), aux_cpu.get("bias_d", []),
            cslots,
        )
        if self.inprocess:
            ext.exl3_moe_cpu_attach_cold(self.layer_handles[layer_idx], *args)
            return
        self._send_queue.put(("attach_cold", layer_idx, *args))
        msg = self.conn.recv()
        if msg[0] != "ok":
            raise RuntimeError(f"CPU MoE attach_cold failed: {msg[1] if len(msg) > 1 else msg}")

    def deactivate_cold_slots(self, layer_idx, slot_ids):
        """Mark previously attached lent GPU slots inactive on CPU ColdPool after reclaim."""
        if not slot_ids:
            return
        if self.inprocess:
            ext.exl3_moe_cpu_deactivate_cold(self.layer_handles[layer_idx], slot_ids)
            return
        self._send_queue.put(("deactivate_cold", layer_idx, slot_ids))
        msg = self.conn.recv()
        if msg[0] != "ok":
            raise RuntimeError(f"CPU MoE deactivate_cold failed: {msg[1] if len(msg) > 1 else msg}")

    def submit_prefill(self, layer_idx, y, selected_experts, routing_weights, precomputed_counts = None):
        """
        Split the routed-expert workload by per-expert token count (synchronous single-call wrapper).
        """
        partial, pending = self.begin_prefill(
            layer_idx, y, selected_experts, routing_weights,
            precomputed_counts = precomputed_counts, defer_compute = False)
        if pending is not None:
            return self.finish_prefill(pending)
        return partial

    def begin_prefill(self, layer_idx, y, selected_experts, routing_weights,
                      precomputed_counts = None, defer_compute = True):
        """
        Two-phase prefill helper. When `defer_compute=True` and streamed experts exist,
        launches the CPU tail (if any) plus the first `num_wslots` batches of async H2D DMA +
        unswizzle on copy_stream and returns `(None, state)` immediately so the caller's
        GPU-resident experts overlap the initial H2D latency. Call `finish_prefill(state)`
        after GPU-resident work completes to consume all streamed batches and collect tail.
        """
        spec = self.specs[layer_idx]
        rows = y.shape[0]
        if (rows < self.stream_min_rows or spec.get("expert_bytes") is None
                or spec["expert_bytes"] > self.wslot_size or layer_idx not in self.aux):
            return self.submit(layer_idx, y, selected_experts, routing_weights), None

        with torch.cuda.device(y.device):
            st = self._ensure_stream_state(y.device)
            E = spec["num_experts"]
            flat = selected_experts.reshape(-1)
            if precomputed_counts is not None:
                neg, counts_h = precomputed_counts
                shifted = None
            else:
                shifted = flat + 1
                counts1 = torch.zeros(E + 1, dtype = torch.long, device = flat.device)
                counts1.scatter_add_(0, shifted, torch.ones_like(shifted))
                counts1_h = counts1.tolist()
                neg, counts_h = counts1_h[0], counts1_h[1:]
            streamed = [e for e in range(E) if counts_h[e] >= st["stream_t"]]
            total_cpu = sum(counts_h)
            n_str = sum(counts_h[e] for e in streamed)
            if TUNING.stream_debug:
                print(f" -- stream L{layer_idx}: rows {rows}, streamed experts "
                      f"{len(streamed)}/{E}, assignments {n_str}/{total_cpu}")
            if not streamed:
                return self.submit(layer_idx, y, selected_experts, routing_weights), None

            state = self._prepare_prefill_streamed(
                layer_idx, y, selected_experts, routing_weights, spec, streamed, st,
                counts_h, flat, shifted, neg, total_cpu - n_str)
            if not defer_compute:
                return self.finish_prefill(state), None
            return None, state

    def _stream_fused_t(self, spec, aux, h):
        """Fused-kernel row capacity for a streamed layer, 0 when the layer isn't eligible
        (same rule as support_fused on the GPU side: silu/gelu/swiglu_softcap gated or relu2
        gateless, no per-expert biases, no padded dims)"""
        return TUNING.stream_fused_t if (
            spec["activation"] in (0, 1, 2, 5) and spec["hi"] == h and spec["ho"] == h
            and not any(aux.get(b) is not None for b in ("bias_g", "bias_u", "bias_d"))
        ) else 0

    def _stream_recon_layer(self, st, layer_idx, spec, aux, device):
        """Batched reconstruct tier state for a streamed layer, built once per (device,
        layer); None when disabled or the experts carry biases (a batched add would be needed)"""
        if not self.batch_recon or any(aux.get(b) is not None for b in ("bias_g", "bias_u", "bias_d")):
            return None
        recon = st["recon"].get(layer_idx)
        if recon is None:
            from ..modules.moe_batch_recon import BatchReconLayer
            pd = spec["proj_dims"]
            gated = pd.get("g") is not None
            scales = {p: (aux["suh_" + p], aux["svh_" + p])
                      for p in (("g", "u", "d") if gated else ("u", "d"))}
            recon = BatchReconLayer(
                pd.get("g"), pd["u"], pd["d"], (False, True), (False, True), (False, True),
                spec["activation"], spec["act_limit"], device, scales,
                act_limit2 = spec["act_limit2"])
            st["recon"][layer_idx] = recon
        return recon

    def _stream_fused_bufs(self, st, spec, device):
        """Fused-tier temp buffers for a streamed layer's (hidden, intermediate) shape, kept
        per device (the kernel reads both dims from the buffers, so they must match the layer)"""
        key = (spec["hi"], spec["proj_dims"]["u"][1])
        fbufs = st["fused_bufs"].get(key)
        if fbufs is None:
            conc = ext.exl3_moe_max_concurrency(torch.device(device).index or 0)
            fbufs = tuple(
                torch.empty((conc, TUNING.stream_fused_t, dim), dtype = torch.half, device = device)
                for dim in (key[0], key[0], key[1], key[1]))
            st["fused_bufs"][key] = fbufs
        return fbufs

    def prefill_worst_case_parts(self, layer_idx, rows, device, assignments):
        """Autosplit worst case for one layer's prefill on `device` with `assignments` routed
        rows on CPU-resident experts, as (fixed, variable) bytes: the outputs and lists that
        live for the whole call, and the larger of one batched-reconstruct group and the
        per-expert path (freed before the GPU-side tiers allocate theirs). The persistent
        device buffers are allocated for real here (_device_buffers) so the load accounts for
        them"""
        spec = self.specs[layer_idx]
        h, hi = spec["ho"], spec["hi"]
        A = assignments
        # Plain CPU path: the fp32 output and the readback staging
        fixed = rows * h * 4 + min(self.cap_rows, rows) * h * 4
        if (rows < self.stream_min_rows or spec.get("expert_bytes") is None
                or spec["expert_bytes"] > self.wslot_size or layer_idx not in self.aux):
            return fixed, 0
        aux = self.aux[layer_idx]
        pd = spec["proj_dims"]
        gated = pd.get("g") is not None
        n = pd["u"][1]
        # Streamed path: padded fp32 output, the tail's compressed output, the input copy with
        # its zero row, and the sorted assignment lists
        fixed += (rows + 1) * h * 4 + rows * h * 4 + (rows + 1) * hi * 2 + A * 32
        with torch.cuda.device(device):
            bufs = self._device_buffers(device, spec)
            if self._stream_fused_t(spec, aux, h):
                self._stream_fused_bufs(bufs, spec, device)
            recon = self._stream_recon_layer(bufs, layer_idx, spec, aux, device)
        dq_sub = int(os.environ.get("EXL3_PREFILL_SUB_CHUNK", "4096"))
        r = min(rows, A)
        if dq_sub > 0:
            r = min(r, dq_sub)
        isz = 4 if spec.get("interm_fp32") else 2
        per_expert = r * (hi * 2 + n * isz * (2 if gated else 1) + (n * 2 if isz == 4 else 0) + h * 4)
        batched = recon.worst_case_bytes(A, slot_mode = False) if recon is not None else 0
        return fixed, max(per_expert, batched)

    def _prepare_prefill_streamed(self, layer_idx, y, selected_experts, routing_weights, spec,
                                  streamed, st, counts_h, flat, shifted, neg, tail_assign):
        rows = y.shape[0]
        h = y.shape[1]
        E = spec["num_experts"]
        topk = selected_experts.shape[1]

        # Group assignments by expert once on compute stream (sync-free)
        order = torch.argsort(flat)
        token_sorted = torch.div(order, topk, rounding_mode = "floor")
        weight_sorted = routing_weights.reshape(-1).index_select(0, order)
        offs = [neg]
        for c in counts_h:
            offs.append(offs[-1] + c)

        # CPU tail: skip the entire mask + nonzero() stream sync when host already knows
        # every CPU assignment was promoted to the streamed GPU path (common at chunk=4096)
        tail_jobs = None
        tidx = None
        out_t = None
        rtmp = None
        if tail_assign > 0:
            if shifted is None:
                shifted = flat + 1
            table = np.zeros(E + 1, dtype = np.bool_)
            for e in streamed:
                table[e + 1] = True
            smask1 = host_to_device(torch.from_numpy(table), y.device)
            is_streamed = smask1.index_select(0, shifted)
            sel_tail = flat.masked_fill(is_streamed, -1).view(rows, topk)
            tidx = (sel_tail >= 0).any(dim = 1).nonzero(as_tuple = True)[0]
            n_tail = tidx.shape[0]
            if n_tail:
                out_t = torch.empty((n_tail, h), dtype = torch.float, device = y.device)
                tail_jobs, rtmp = self._issue_compute(
                    layer_idx, y.index_select(0, tidx), sel_tail.index_select(0, tidx),
                    routing_weights.index_select(0, tidx), spec, out_t, h)

        aux = self.aux[layer_idx]
        pd = spec["proj_dims"]
        gb, ub, db = spec["proj_bytes"]
        exp_b = spec["expert_bytes"]
        per_slot = min(self.wslot_size // exp_b, self.batch_experts)
        gated = pd.get("g") is not None
        abort = self.gpu_base_ptr + 128
        blocks = self.layer_blocks[layer_idx] if self.pinned else None
        pinned_chunks = self.arena_registered
        layout, restore = self._stream_layout(spec)

        fused_t = self._stream_fused_t(spec, aux, h)
        ordered_streamed = self._order_streamed_experts(streamed, counts_h, fused_t)
        batches = [ordered_streamed[i0 : i0 + per_slot]
                   for i0 in range(0, len(ordered_streamed), per_slot)]

        # Prefetch up to `num_wslots` initial batches onto copy_stream immediately so H2D DMA
        # overlaps the caller's GPU-resident expert compute
        prefetched_ws = []
        n_prefetch = min(len(batches), self.num_wslots)
        for bi in range(n_prefetch):
            ws = self._enqueue_stream_batch_dma(
                layer_idx, batches[bi], st, spec, y.device, blocks, pinned_chunks,
                exp_b, gb, ub, pd, layout, restore, abort)
            prefetched_ws.append(ws)

        return dict(
            layer_idx = layer_idx, y = y, spec = spec, st = st, counts_h = counts_h,
            token_sorted = token_sorted, weight_sorted = weight_sorted, offs = offs,
            tail_jobs = tail_jobs, tidx = tidx, out_t = out_t, rtmp = rtmp,
            aux = aux, pd = pd, gb = gb, ub = ub, db = db, exp_b = exp_b,
            gated = gated, abort = abort, blocks = blocks, pinned_chunks = pinned_chunks,
            layout = layout, restore = restore, fused_t = fused_t,
            batches = batches, prefetched_ws = prefetched_ws, next_enqueue = n_prefetch,
        )

    def finish_prefill(self, state, out_ext = None):
        """Phase 2 of overlapped streamed prefill. When `out_ext` ((rows + 1, h) fp32) is
        provided, accumulates directly into it instead of allocating a separate output buffer."""
        from ..modules.moe_batch_recon import RECON_ROWS
        layer_idx = state["layer_idx"]
        y = state["y"]
        spec = state["spec"]
        st = state["st"]
        counts_h = state["counts_h"]
        token_sorted = state["token_sorted"]
        weight_sorted = state["weight_sorted"]
        offs = state["offs"]
        tail_jobs = state["tail_jobs"]
        tidx = state["tidx"]
        out_t = state["out_t"]
        rtmp = state["rtmp"]
        aux = state["aux"]
        pd = state["pd"]
        gb, ub = state["gb"], state["ub"]
        exp_b = state["exp_b"]
        gated = state["gated"]
        abort = state["abort"]
        blocks = state["blocks"]
        pinned_chunks = state["pinned_chunks"]
        layout = state["layout"]
        restore = state["restore"]
        fused_t = state["fused_t"]
        batches = state["batches"]
        ws_queue = state["prefetched_ws"]
        next_enq = state["next_enqueue"]

        rows = y.shape[0]
        h = y.shape[1]

        with torch.cuda.device(y.device):
            # Reuse caller's fhs_ext when provided (eliminates duplicate out_ext + out-of-place add);
            # otherwise allocate only now (after GPU-resident scratch has been freed)
            if (
                out_ext is None or out_ext.shape != (rows + 1, h) or
                out_ext.dtype != torch.float or out_ext.device != y.device
            ):
                out_ext = torch.zeros((rows + 1, h), dtype = torch.float, device = y.device)
            out = out_ext[:rows]
            recon = self._stream_recon_layer(st, layer_idx, spec, aux, y.device)
            recon_ctx = None
            fbufs = None
            if fused_t and any(counts_h[e] <= fused_t for b in batches for e in b):
                fbufs = self._stream_fused_bufs(st, spec, y.device)

            for bidx, batch in enumerate(batches):
                ws = ws_queue[bidx]
                torch.cuda.current_stream().wait_event(st["wready_ev"][ws])
                vslot = st["native_slots"][ws] if restore else st["vram_slots"][ws]
                per_e = [(bi, e, token_sorted[offs[e] : offs[e] + counts_h[e]],
                          weight_sorted[offs[e] : offs[e] + counts_h[e]])
                         for bi, e in enumerate(batch)]

                n_fused = sum(1 for _, e, _, _ in per_e if counts_h[e] <= fused_t) if fused_t else 0
                if TUNING.stream_debug:
                    print(f" --   batch L{layer_idx} ws{ws}: {len(batch)} experts, fused_t {fused_t}, "
                          f"n_fused {n_fused}, counts {[counts_h[e] for e in batch]}")
                if n_fused:
                    base = vslot.data_ptr()
                    tbl = [[] for _ in range(9)]
                    for bi, e, _, _ in per_e:
                        bb = bi * exp_b
                        if gated:
                            tbl[0].append(base + bb)
                            tbl[1].append(aux["suh_g"][e].data_ptr())
                            tbl[2].append(aux["svh_g"][e].data_ptr())
                        tbl[3].append(base + bb + gb)
                        tbl[4].append(aux["suh_u"][e].data_ptr())
                        tbl[5].append(aux["svh_u"][e].data_ptr())
                        tbl[6].append(base + bb + gb + ub)
                        tbl[7].append(aux["suh_d"][e].data_ptr())
                        tbl[8].append(aux["svh_d"][e].data_ptr())
                    if not gated:
                        for i in (0, 1, 2):
                            tbl[i] = tbl[i + 3]
                    tblt = host_to_device(torch.tensor(tbl, dtype = torch.int64), y.device)
                    batch_counts = [counts_h[e] for _, e, _, _ in per_e]
                    ec = host_to_device(torch.tensor(batch_counts + [0], dtype = torch.long), y.device)
                    tok = torch.cat([seg for _, _, seg, _ in per_e])
                    wts = torch.cat([wseg for _, _, _, wseg in per_e]).half()
                    Ku, Kd = pd["u"][2], pd["d"][2]
                    Kg = pd["g"][2] if gated else Ku
                    fc = [c for c in batch_counts if c <= fused_t]
                    t1 = sum(1 for c in fc if 16 < c <= 32)
                    t2 = sum(1 for c in fc if c > 32)
                    tiers = [(t2, 33, fused_t, 64), (t1, 17, 32, 32), (len(fc) - t1 - t2, 1, 16, 16)] \
                        if TUNING.mtile and (t1 or t2) else [(n_fused, 1, fused_t, 16)]
                    for n_act, lo, hi, mt in tiers:
                        if not n_act:
                            continue
                        ord_t = None
                        if mt == 64 and n_act > 1:
                            # Schedule heaviest experts first across SMs to avoid tail wave imbalance
                            ord_idx = [bi for bi, c in enumerate(batch_counts) if lo <= c <= hi]
                            ord_idx.sort(key = lambda bi: -batch_counts[bi])
                            ord_t = host_to_device(torch.tensor(ord_idx, dtype = torch.int32), y.device)
                        ext.exl3_moe(
                            y, out, ec, tok, wts,
                            fbufs[0], fbufs[1], fbufs[2], fbufs[3],
                            spec["activation"], Kg, Ku, Kd,
                            tblt[0], tblt[1], tblt[2], tblt[3], tblt[4], tblt[5],
                            tblt[6], tblt[7], tblt[8],
                            False, True, False, True, False, True,
                            float(spec["act_limit"] or 0.0), float(spec["act_limit2"] or 0.0),
                            n_act, None, None, lo, hi, mt, ord_t
                        )

                heavy = [(bi, e) for bi, e, _, _ in per_e if not (fused_t and counts_h[e] <= fused_t)]
                if recon is not None:
                    row_cap = min(recon.max_rows, RECON_ROWS)
                    single = [(bi, e) for bi, e in heavy if counts_h[e] > row_cap]
                    heavy = [(bi, e) for bi, e in heavy if counts_h[e] <= row_cap]
                else:
                    single = heavy
                    heavy = []
                if heavy:
                    if recon_ctx is None:
                        hi = spec["hi"]
                        y_in = y if y.shape[1] == hi else torch.nn.functional.pad(y, (0, hi - y.shape[1]))
                        # exl3_moe_rows only indexes valid [0, rows) rows (zeros padded rows itself),
                        # so y_in needs no sentinel row copy
                        recon_ctx = (
                            y_in if y_in.is_contiguous() else y_in.contiguous(),
                            torch.cat([token_sorted, torch.full((1,), rows, dtype = token_sorted.dtype,
                                                                device = y.device)]),
                            torch.cat([weight_sorted.half(), torch.zeros((1,), dtype = torch.half,
                                                                         device = y.device)]),
                        )
                    y_ext, tok_ext, w_ext = recon_ctx
                    base = vslot.data_ptr()
                    slot_of = {e: bi for bi, e in heavy}
                    for grp in recon.plan([e for _, e in heavy], lambda e: counts_h[e]):
                        bb = [base + slot_of[e] * exp_b for e in grp]
                        recon.run_group(
                            y_ext, out_ext, tok_ext, w_ext,
                            grp, [offs[e] for e in grp], [counts_h[e] for e in grp],
                            ptrs = (bb if gated else None, [b + gb for b in bb], [b + gb + ub for b in bb]))
                    heavy = []
                single_ids = {e for _, e in single} if recon is not None else None
                dq_sub = int(os.environ.get("EXL3_PREFILL_SUB_CHUNK", "4096"))
                for bi, e, idx, wseg in per_e:
                    if fused_t and counts_h[e] <= fused_t:
                        continue
                    if single_ids is not None and e not in single_ids:
                        continue
                    boff = (bi * exp_b) // 2
                    hi = spec["hi"]
                    def tview(off_b, dims):
                        k, n, K = dims
                        numel = (k // 16) * (n // 16) * int(16 * K)
                        return vslot[boff + off_b // 2 : boff + off_b // 2 + numel] \
                            .view(k // 16, n // 16, int(16 * K))
                    idt = torch.float if spec.get("interm_fp32") else torch.half
                    n_e = idx.shape[0]
                    step = dq_sub if (dq_sub > 0 and n_e > dq_sub) else n_e
                    for r0 in range(0, n_e, step):
                        r1 = min(r0 + step, n_e)
                        idx_s = idx[r0:r1]
                        xg = y.index_select(0, idx_s)
                        if xg.shape[1] != hi:
                            xg = torch.nn.functional.pad(xg, (0, hi - xg.shape[1]))
                        we = wseg[r0:r1].float().unsqueeze(1)
                        if gated:
                            gy = self._dq_linear(xg, tview(0, pd["g"]), pd["g"],
                                                 aux["suh_g"][e], aux["svh_g"][e],
                                                 aux["bias_g"][e] if aux.get("bias_g") else None,
                                                 st["w_scratch"], out_dtype = idt)
                        uy = self._dq_linear(xg, tview(gb, pd["u"]), pd["u"],
                                             aux["suh_u"][e], aux["svh_u"][e],
                                             aux["bias_u"][e] if aux.get("bias_u") else None,
                                             st["w_scratch"], out_dtype = idt)
                        del xg
                        a = self._act(spec, gy if gated else None, uy) if gated else self._act(spec, None, uy)
                        if gated:
                            del gy
                        del uy
                        dy = self._dq_linear(a, tview(gb + ub, pd["d"]), pd["d"],
                                             aux["suh_d"][e], aux["svh_d"][e],
                                             aux["bias_d"][e] if aux.get("bias_d") else None,
                                             st["w_scratch"], out_dtype = torch.float)
                        del a
                        dy_h = dy[:, :h]
                        dy_h.mul_(we)
                        out.index_add_(0, idx_s, dy_h)
                        del dy, dy_h
                st["wconsumed_ev"][ws].record(torch.cuda.current_stream())

                # Keep the double-buffer pipeline full: immediately enqueue next unstarted batch
                if next_enq < len(batches):
                    nws = self._enqueue_stream_batch_dma(
                        layer_idx, batches[next_enq], st, spec, y.device, blocks, pinned_chunks,
                        exp_b, gb, ub, pd, layout, restore, abort)
                    ws_queue.append(nws)
                    next_enq += 1

            if tail_jobs:
                self._collect_compute(tail_jobs, out_t, rtmp, h)
                out.index_add_(0, tidx, out_t)
            return out

    def unregister(self):
        # Called per offloaded layer on unload; shut down when the model releases the last
        # one. A LIVE COUNT, not specs.pop(): register_layer hands out stable indices into
        # specs (and returns cached indices on autosplit rollback retries), so removing
        # entries desyncs every later layer's index and the ack bookkeeping — under tight
        # autosplit budgets with split layers on every device this hung the load
        if self.live_layers == 0:
            return
        self.live_layers -= 1
        if self.live_layers == 0:
            self.shutdown()

    def shutdown(self):
        self._release_stc_retain()
        if self.inprocess:
            try:
                if self.v_quit is not None:
                    self.v_quit[0] = 1
                if self._inproc_inbox is not None:
                    self._inproc_inbox.put(("quit",))
                if self._worker_thread is not None:
                    self._worker_thread.join(timeout = 5)
                    self._worker_thread = None
                if self._loader_thread is not None:
                    self._loader_thread.join(timeout = 5)
                    self._loader_thread = None
            except Exception:
                pass
            for h in self.layer_handles:
                try:
                    ext.exl3_moe_cpu_free_layer(h)
                except Exception:
                    pass
            self.layer_handles = []
            self.layer_ram_counts = []
            self._inproc_views = []
            try:
                ext.exl3_moe_cpu_close_cold_fds()
            except Exception:
                pass
            if self._inproc_stc is not None:
                try:
                    self._inproc_stc.close()
                except Exception:
                    pass
                self._inproc_stc = None
        if self.proc is not None:
            try:
                if self.started and self.shm is not None:
                    self.v_quit[0] = 1
                    # The child's main thread serves the pipe at runtime (expert installs);
                    # the flag stops its compute thread, the message unblocks the recv loop
                    if self.conn is not None:
                        self._send_queue.put(("quit",))
                elif self.conn is not None:
                    self._send_queue.put(("quit",))
                self._send_queue.put(None)
                self._sender.join(timeout = 5)
                self.proc.join(timeout = 5)
                if self.proc.is_alive():
                    self.proc.terminate()
                    self.proc.join(timeout = 2)
                if self.proc.is_alive():
                    self.proc.kill()
            except Exception:
                pass
            self.proc = None
        self._tier_synced = False
        # Full reset: a later re-registration must not resolve stale indices against a worker
        # that no longer exists
        self.specs = []
        self.by_key = {}
        self.aux = {}
        self.acked = 0
        self.live_layers = 0
        self.layer_handles = []
        self.layer_ram_counts = []
        self.seq = self.wseq = 0
        self.next_slot = self.next_wslot = 0
        self.slot_last_seq = [0] * MOE_MAX_SLOTS
        self.wslot_prev_seq = [0] * MOE_MAX_WSLOTS
        self.pinned_bytes = 0
        self._sealed_ack = False
        self._inproc_loaded = False
        cleanupper.unregister_atexit(self.shutdown)
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None
        if self.shm is not None or self.shm_mmap is not None:
            try:
                cuda_host_unregister(self.base_ptr)
            except Exception:
                pass
            # Drop every view over the buffer before closing, or mmap refuses to unmap
            self.slots = None
            self.wviews = None
            self.sstate = None
            self._dev_bufs = {}
            self.v_quit = self.v_pass_wake = self.v_hot = self.v_abort = self.v_ready = None
            self.v_jobs_tail = self.v_jobs_head = self.v_jobs = None
            self.v_stage_tail = self.v_stage_head = self.v_stage_jobs = None
            self._flags_u32 = None
            import gc
            gc.collect()
        # Pinned arena mappings: unpin, drop the views, unmap.
        for view in self.arena_views:
            if view is None:
                continue
            try:
                cuda_host_unregister(view.data_ptr())
            except Exception:
                pass
        self.arena_views = []
        self.layer_blocks = []
        self.layer_auxloc = []
        self._promo = {}
        maps, self.arena_maps = self.arena_maps, []
        if self._inproc_arena is not None:
            maps.extend(self._inproc_arena.release())
            self._inproc_arena = None
        if self._arena_pending is not None:
            maps.append(self._arena_pending[3])
            if len(self._arena_pending) > 4 and self._arena_pending[4] is not None:
                try:
                    os.close(self._arena_pending[4])
                except OSError:
                    pass
            self._arena_pending = None
        if maps:
            import gc
            gc.collect()
            for m in maps:
                if m is None:
                    continue
                try:
                    m.close()
                except Exception:
                    pass
        if self.shm is not None:
            try:
                self.shm.close()
                self.shm.unlink()
            except Exception:
                pass
            self.shm = None
        if self.shm_mmap is not None:
            try:
                self.shm_mmap.close()
            except Exception:
                pass
            self.shm_mmap = None
        self.started = False
        self.by_key = {}
        # Last counted host out releases the process-wide placement: restore the mask
        # saved at apply time so processes spawned afterwards (and a later load, which
        # then replans) see the full mask again. Clearing the flag first keeps a second
        # shutdown() (atexit after the live-layers path) from double-counting
        if self._affinity_counted:
            self._affinity_counted = False
            _restore_host_affinity()
