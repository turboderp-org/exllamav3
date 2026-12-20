"""
sc_offload.py — 3-tier (VRAM / pinned-RAM / disk) weight placement and per-forward streaming
for the self-calibration pipeline (sc_trace.py generation, sc_measure.py measurement).

This module only *composes* native exllamav3 primitives; it never loads or runs weights by
itself and never allocates GPU memory at import. It is safe to import on a CPU-only box for
unit tests (no torch.cuda allocation here).

Tiers
-----
- vram : module loaded onto the compute device (weights resident).
- ram  : native pinned path (``model_ls._load_single``) — ``load(device)`` then ``pin_linears()``:
         weights move to pinned host and are swapped for zero-copy CUDA aliases, so the GEMM runs
         on the compute device reading the weights over PCIe while the tier's bytes live in host
         RAM, not VRAM. A RAM-tier module that owns a KV cache keeps the cache on the device.
- disk : module left unloaded; a wrapped forward streams its weights from the checkpoint
         (deferred load, arena = False so the slab is untouched), runs, then unloads.

Placement is decided by ``plan_tiers`` from byte budgets; ``apply_plan`` loads the vram/ram
modules and installs the disk wrappers. ``uninstall`` restores the original forwards so the
default fast path is byte-for-byte unchanged when offloading is not requested.
"""
from __future__ import annotations

import gc
import math
import os
import threading
from collections import deque

import torch

from exllamav3.modules.linear import Linear
from exllamav3.util.memory import gc_paused, free_mem, malloc_trim
from exllamav3.util.tensor import g_tensor_cache

MB = 1024 ** 2
GB = 1024 ** 3


def _walk(mod):
    """Yield a module and every descendant (mirrors sc_measure's walk)."""
    yield mod
    for child in getattr(mod, "modules", []):
        yield from _walk(child)


def module_weight_bytes(mod) -> int:
    """FP16 working-form bytes of a top-level module's linears.

    Exact for an unquantized (fp16) checkpoint; for a quantized model this is the GEMM working
    form, several times larger than the stored format. Tiers must be sized by the bytes they
    actually hold — the stored checkpoint format — use stc_module_stored_bytes for that."""
    total = 0
    for m in _walk(mod):
        if isinstance(m, Linear):
            total += 2 * m.in_features * m.out_features
    return total


def stc_weight_bytes(stc) -> int:
    """Checkpoint-header weight bytes for the whole collection (fp8 -> fp16 expansion).

    Reuses sc_measure's estimate_resident_bytes header scan: useful for cross-checking a plan and
    for sizing without loading any module."""
    total = 0
    for key, filename in stc.tensor_file_map.items():
        tensor = stc.file_headers[filename][key]
        start, end = tensor["data_offsets"]
        total += max(2 * math.prod(tensor["shape"]), end - start)
    return total


def stc_module_stored_bytes(stc, modules) -> dict[str, int]:
    """Bytes each top-level module actually occupies in the checkpoint (stored format), from the
    header scan. Tiers must be sized by stored bytes: the pinned-RAM and disk tiers hold the
    checkpoint tensors as-is, and a quantized module stores far less than its fp16 working form
    (at 6bpw, ~2.4x less). Tensors matching no module key (e.g. a vision tower the runtime does
    not load) are ignored; attribution goes to the longest module key (the owning module)."""
    keys = {m.key for m in modules}
    sizes: dict[str, int] = {}
    for key, filename in stc.tensor_file_map.items():
        tensor = stc.file_headers[filename][key]
        start, end = tensor["data_offsets"]
        parts = key.split(".")
        for i in range(len(parts), 0, -1):
            mod_key = ".".join(parts[:i])
            if mod_key in keys:
                sizes[mod_key] = sizes.get(mod_key, 0) + (end - start)
                break
    return sizes


def has_kv_cache(mod) -> bool:
    """True if the module (or a descendant) owns a KV cache.

    The KV cache is allocated on the module's load device during ``load`` and must persist across
    forwards, so a KV-cache module can never be in the disk tier (its wrapper would unload it and
    free the cache), and a RAM-tier KV-cache module is loaded on the compute device first so the
    cache lands there before the weights are pinned to host."""
    return any(c.caps.get("kv_cache") for c in _walk(mod))


def has_recurrent_cache(mod) -> bool:
    """True if the module (or a descendant) owns recurrent state (GatedDeltaNet / KDA / Mamba2).

    The state pool is allocated on the module's load device during ``load`` (GDN.load_local) and
    is cleared there on ``unload`` — so, like a KV cache, a recurrent module can never be in the
    disk tier: the stream wrapper would free the state and re-allocate it zeroed on the next
    forward, silently resetting the model's memory between tokens."""
    return any(c.caps.get("recurrent_cache") for c in _walk(mod))


def kv_bytes_of_module(mod) -> int:
    """Bytes this module's (and its descendants') KV cache will occupy on the compute device.

    Uses each cache layer's own ``storage_size()``: CacheLayer_fp16 is k + v in fp16,
    CacheLayer_quant is the packed int tensors + fp16 scale tensors, so a quantized cache
    (-cq) is reserved at its real size instead of an fp16 over-reserve. Falls back to the
    fp16 shape computation for layers without a storage_size."""
    total = 0
    for c in _walk(mod):
        for cl in getattr(c, "cache_layers", []):
            storage = getattr(cl, "storage_size", None)
            if callable(storage):
                total += storage()
            else:
                shape = getattr(cl, "shape", None)
                if shape:
                    total += 2 * int(math.prod(shape)) * 2  # k + v, fp16 fallback
    return total


def recurrent_bytes_of_module(mod) -> int:
    """Bytes this module's (and its descendants') recurrent state pool will occupy on the
    compute device, from the state layers' ``storage_size()`` (conv ring + recurrent pool +
    spec staging, sized by the cache's max_batch_size / max_history)."""
    total = 0
    for c in _walk(mod):
        for ls in getattr(c, "recurrent_layers", []):
            storage = getattr(ls, "storage_size", None)
            total += storage() if callable(storage) else 0
    return total


def recurrent_bytes(model) -> int:
    """Bytes the whole model's recurrent state pools will occupy on the compute device.

    Every recurrent layer's state is allocated on the compute device when its module loads,
    regardless of the module's weight tier (pin_linears only pins linears), so the full pool is
    reserved out of the VRAM budget before placing weights — alongside the KV cache."""
    return sum(recurrent_bytes_of_module(m) for m in model.get_recurrent_layers())


def x_cpu_split(stc, mod):
    """(device_bytes, host_bytes) of an x_cpu module's stored checkpoint tensors, by where the
    runtime actually keeps them.

    A quantized RowTable embedding (cap x_cpu) decodes on the device from ids in host RAM: the
    trellis stays in host RAM behind the TableEmbedding and only the 1-bit-per-element signs
    tensor loads onto the device. Tiers must be sized by that split — the trellis counts against
    the RAM budget, never the VRAM tier, and the module loads once and stays resident."""
    if not any(c.caps.get("x_cpu") for c in _walk(mod)):
        return (0, 0)
    prefix = mod.key
    device_b = host_b = 0
    for key, filename in stc.tensor_file_map.items():
        if not (key == prefix or key.startswith(prefix + ".")):
            continue
        start, end = stc.file_headers[filename][key]["data_offsets"]
        if key.endswith(".trellis"):
            host_b += end - start
        else:
            device_b += end - start
    return (device_b, host_b)


def kv_bytes(model) -> int:
    """Bytes the whole model's KV cache will occupy on the compute device.

    The cache is allocated on the compute device regardless of where a layer's weights live, so
    this is reserved out of the VRAM budget before placing weights (sc_trace: every attention
    module's cache persists via the Cache object, so all of it is reserved)."""
    return sum(kv_bytes_of_module(m) for m in model.get_cache_layers())


def host_resident_split(stc, mod, stored_bytes: int) -> tuple[int, int]:
    """(vram_bytes, host_bytes) of a host-resident module — a module that is pre-placed in the
    RAM tier, loaded on its native device and never streamed:

    - x_cpu RowTable embeddings: the trellis lives in host RAM, the 1-bit signs on the device
      (see x_cpu_split).
    - prefer_cpu modules (an mmap n-gram table, an unquantized embedding): the loader loads
      them on the CPU; their bytes live in page-cache / mlocked RAM, never in VRAM, so they
      charge the RAM tier only."""
    split = x_cpu_split(stc, mod)
    if split != (0, 0):
        return split
    if getattr(mod, "caps", {}).get("prefer_cpu"):
        return (0, stored_bytes)
    return (0, 0)


def plan_tiers(
    modules,
    vram_budget: int,
    ram_budget: int,
    kv_reserve: int = 0,
    headroom: int = 0,
    hotness: list[int] | None = None,
    bytes_fn=None,
    no_disk: set[str] | None = None,
    fixed_host: dict[str, tuple[int, int]] | None = None,
) -> dict[str, str]:
    """Assign each top-level module a tier from byte budgets.

    Fills VRAM (after reserving ``kv_reserve`` + ``headroom``) first, then pinned RAM, then disk,
    walking modules in ``hotness`` order (default: forward-index order). ``hotness`` is a
    permutation of module indices; putting the hottest/largest first keeps the coldest (disk) set
    as small as possible. ``no_disk`` (keys) holds modules that must persist (a KV cache or
    recurrent state pool), so they are vram or ram even if that overruns the RAM budget.
    ``fixed_host`` (key -> (vram_bytes, host_bytes)) pre-places host-resident modules (x_cpu
    RowTable embeddings: signs on the device, trellis in host RAM): they take the ram tier and
    consume both budgets before the walk, whatever the budgets say. Returns
    {module.key: "vram"|"ram"|"disk"} with a fallback to "disk".
    """
    bytes_fn = bytes_fn or module_weight_bytes
    no_disk = no_disk or set()
    vram_for_weights = max(0, vram_budget - kv_reserve - headroom)
    order = list(range(len(modules))) if hotness is None else list(hotness)
    plan = {}
    vram_used = 0
    ram_used = 0
    for key, (vram_b, host_b) in (fixed_host or {}).items():
        plan[key] = "ram"
        vram_used += vram_b
        ram_used += host_b
    for i in order:
        key = modules[i].key
        if key in plan:
            continue
        b = bytes_fn(modules[i])
        if vram_used + b <= vram_for_weights:
            plan[key] = "vram"
            vram_used += b
        elif key in no_disk or ram_used + b <= ram_budget:
            plan[key] = "ram"
            ram_used += b
        else:
            plan[key] = "disk"
    for m in modules:
        plan.setdefault(m.key, "disk")
    return plan


def hotness_by_size(modules, bytes_fn=None) -> list[int]:
    """Generation hotness: every module runs every forward, so rank by size descending — the
    largest weights land in VRAM and the streamed (RAM+disk) set is minimized."""
    bytes_fn = bytes_fn or module_weight_bytes
    return sorted(range(len(modules)), key=lambda i: bytes_fn(modules[i]), reverse=True)


def hotness_by_pass_frequency(modules, pass_count) -> list[int]:
    """Measurement hotness: a module at index i is run by the passes whose spawn index <= i, so
    rank by how many passes run it (desc). ``pass_count[i]`` is that count for module i."""
    return sorted(range(len(modules)), key=lambda i: pass_count[i], reverse=True)


def assert_tier_feasible(vram_budget: int, kv_reserve: int, headroom: int, ram_used: int,
                         ram_budget: int, what: str = "3-tier plan"):
    """Check the plan physically fits before anything is loaded; raise ValueError otherwise.

    - The reserved KV cache + recurrent state + headroom lands on the compute device no matter
      where the weights are placed (caches and state pools are allocated there even for
      RAM/disk-tier modules), so it must fit the VRAM budget.
    - The RAM tier's bytes land in host RAM (as do fixed host-resident tables); the plan can't
      demote resident modules to disk, so they must fit the RAM budget."""
    if kv_reserve + headroom > vram_budget:
        raise ValueError(
            f"{what}: VRAM infeasible — reserved cache/state {kv_reserve / GB:.2f} GiB + headroom "
            f"{headroom / GB:.2f} GiB exceeds the {vram_budget / GB:.2f} GiB budget. Raise it to "
            f"at least {(kv_reserve + headroom) / GB:.2f} GiB (the KV cache and recurrent state are "
            f"allocated on the compute device regardless of where the weights live)")
    if ram_used > ram_budget:
        raise ValueError(
            f"{what}: RAM infeasible — the plan needs {ram_used / GB:.2f} GiB for the RAM tier "
            f"(resident modules can't be placed on disk), exceeding the {ram_budget / GB:.2f} GiB "
            f"budget. Raise it to at least {ram_used / GB:.2f} GiB")


def _load(mod, device, stc, arena: bool):
    """Load one module through its checkpoint's deferred-load bracket (native _load_single
    pattern). arena = False keeps the tensors out of the slab (pinned / streamed loads)."""
    defer = mod.can_defer_load()
    with gc_paused():
        if defer:
            stc.begin_deferred_load(arena=arena)
        try:
            mod.load(device)
        except BaseException:
            if defer:
                stc.abort_deferred_load()
            raise
        if defer:
            stc.end_deferred_load()


def load_resident_tiers(modules, plan: dict[str, str], device, stc, check_disk_kv: bool = True):
    """Load the vram/ram modules per ``plan`` (disk modules left unloaded).

    VRAM-tier modules load onto the compute device (weights + any KV cache / recurrent state
    resident). RAM-tier modules take the native pinned path: load onto the compute device (so a
    KV cache or recurrent state pool is allocated there and persists), then ``pin_linears()``
    moves the linear weights to pinned host, freeing the VRAM while compute stays on the device.
    When ``check_disk_kv`` (sc_trace) a disk-tier module that owns a KV cache or recurrent state
    is rejected, because its wrapper would unload it and free the persistent state; sc_measure
    passes check_disk_kv = False because it builds no cache at all, so disk-tier attention
    modules re-allocate nothing per forward as the plain streaming path already does."""
    for mod in modules:
        tier = plan.get(mod.key, "disk")
        if tier == "disk":
            if check_disk_kv and has_kv_cache(mod):
                raise AssertionError(f"disk-tier module {mod.key} owns a KV cache; cache modules must be vram or ram")
            if check_disk_kv and has_recurrent_cache(mod):
                raise AssertionError(f"disk-tier module {mod.key} owns recurrent state; state pools must be vram or ram")
        elif tier == "vram":
            _load(mod, device, stc, arena=True)
        elif tier == "ram":
            # Native host-resident modules (prefer_cpu cap: an mmap n-gram table, an unquantized
            # embedding) load on the CPU, as the default loader does — their storage is
            # page-cache / mlocked RAM either way, and pinning is a no-op for them
            dev = torch.device("cpu") if mod.caps.get("prefer_cpu") else device
            _load(mod, dev, stc, arena=False)
            mod.pin_linears()
        # "disk": left unloaded (streamed by the caller: wrapper in sc_trace, per-pass in sc_measure)


def apply_plan(model, plan: dict[str, str], device, stc, prefetch=None):
    """Load the vram/ram modules per ``plan`` and wrap disk modules' forwards.

    Returns (disk_wrapped_modules, uninstall); ``uninstall`` restores the original forwards."""
    load_resident_tiers(model.modules, plan, device, stc)
    disk_keys = {k for k, t in plan.items() if t == "disk"}
    wrapped, uninstall = install_tiered_forward(model, disk_keys, device, stc, prefetch)
    return wrapped, uninstall


def _make_stream_wrapper(orig, mod, device, stc, prefetch=None):
    """Stream a disk-tier module's weights from disk, run the original forward, then release.

    arena = False keeps the streamed tensors out of the slab (the slab holds the resident vram
    modules, so it must never be released mid-run). mod.device is set for the duration so the
    GEMM and residual/device-hop bookkeeping see the compute device; it returns to None on
    unload. ``prefetch`` (optional DiskPrefetcher) is told at stream start so a background
    thread warms the page cache for the successor module while this one streams."""
    def wrapper(*args, **kwargs):
        if prefetch is not None:
            prefetch.notify_stream(mod.key)
        defer = mod.can_defer_load()
        if defer:
            stc.begin_deferred_load(arena=False)
        mod.device = device
        try:
            mod.load(device)
        except BaseException:
            if defer:
                stc.abort_deferred_load()
            raise
        if defer:
            stc.end_deferred_load()
        try:
            return orig(*args, **kwargs)
        finally:
            mod.unload()
            g_tensor_cache.drop_all()
            gc.collect()

    return wrapper


def install_tiered_forward(model, disk_keys: set[str], device, stc, prefetch=None):
    """Wrap each disk-tier top-level module's forward to stream from disk per forward.

    Returns (wrapped_modules, uninstall); ``uninstall`` restores the original forwards."""
    wrapped = []
    originals = {}
    for mod in model.modules:
        if mod.key not in disk_keys:
            continue
        orig = mod.forward
        originals[id(mod)] = orig
        mod.forward = _make_stream_wrapper(orig, mod, device, stc, prefetch)
        wrapped.append(mod)

    def uninstall():
        for mod in wrapped:
            mod.forward = originals[id(mod)]

    return wrapped, uninstall


class DiskPrefetcher:
    """
    Page-cache-warm prefetch for the disk tier: a background thread reads the next disk
    module's checkpoint byte ranges through the page cache while the current module streams,
    so the stream wrapper's synchronous load hits RAM instead of the disk.

    The wrapper itself must stay synchronous — the checkpoint's deferred-load brackets are
    shared state, not safe to enter from a second thread — so this thread never touches the
    loader; it only reads the same file ranges the wrapper will read next. With zero disk
    modules (the small-box plan) it is a no-op and costs nothing.

    Disk modules stream in model forward order each step, so the successor of the module
    being streamed is the next disk module in that order. ``notify_stream(key)`` (called at
    the start of a module's stream) queues that successor; the worker warms queued modules
    in order. ``warmed_bytes`` counts bytes actually read (tests / run log).
    """

    def __init__(self, stc, modules, disk_keys, read_chunk: int = 1 << 20):
        self._ranges = {}
        self._order = []
        for m in modules:
            if m.key in disk_keys:
                self._order.append(m.key)
                self._ranges[m.key] = self._ranges_for(stc, m)
        self._chunk = read_chunk
        self._queue = deque()
        self._in_queue = set()
        self._cond = threading.Condition()
        self._active = False
        self._stop = False
        self._thread = None
        self.warmed_bytes = 0

    @staticmethod
    def _ranges_for(stc, mod):
        """The (path, start, end) byte spans of a module's checkpoint tensors, per file,
        merged and in file order (mirrors stc_module_stored_bytes' key attribution).
        Tolerates a collection without headers (nothing to warm)."""
        prefix = mod.key
        tmap = getattr(stc, "tensor_file_map", None) or {}
        headers = getattr(stc, "file_headers", None) or {}
        spans = {}
        for key, path in tmap.items():
            if key != prefix and not key.startswith(prefix + "."):
                continue
            offs = headers.get(path, {}).get(key, {}).get("data_offsets")
            if not offs:
                continue
            start, end = offs
            lo, hi = spans.get(path, (start, end))
            spans[path] = (min(lo, start), max(hi, end))
        return [(p, s, e) for p, (s, e) in sorted(spans.items())]

    def start(self):
        if not self._order or self._thread is not None:
            return
        if not any(self._ranges.values()):
            return  # nothing to warm: don't even start the thread
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def notify_stream(self, module_key: str):
        """A disk module starts streaming: queue its successor for warming (idempotent)."""
        if not self._order or module_key not in self._order:
            return
        nxt = self._order[(self._order.index(module_key) + 1) % len(self._order)]
        with self._cond:
            if nxt not in self._in_queue:
                self._in_queue.add(nxt)
                self._queue.append(nxt)
            self._cond.notify()

    def wait_idle(self):
        """Block until the queue is drained and no warm is in flight (tests)."""
        with self._cond:
            while self._queue or self._active:
                self._cond.wait(timeout=0.05)

    def stop(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=10)
            self._thread = None

    def _run(self):
        buf = bytearray(self._chunk)
        while True:
            with self._cond:
                while not self._queue and not self._stop:
                    self._cond.wait(timeout=0.05)
                if self._queue:
                    key = self._queue.popleft()
                    self._in_queue.discard(key)
                    self._active = True
                else:
                    return
            try:
                n = 0
                for path, start, end in self._ranges.get(key, []):
                    n += self._read_range(path, start, end, buf)
                self.warmed_bytes += n
            except Exception:
                pass  # a warm failure must never take down the run
            finally:
                with self._cond:
                    self._active = False
                    self._cond.notify_all()

    def _read_range(self, path, start, end, buf) -> int:
        """Read [start, end) into the page cache through a reused buffer; bytes read."""
        total = 0
        try:
            with open(path, "rb") as f:
                f.seek(start)
                remaining = end - start
                mv = memoryview(buf)
                while remaining > 0:
                    n = min(len(mv), remaining)
                    r = f.readinto(mv[:n])
                    if r == 0:
                        break
                    total += r
                    remaining -= r
        except OSError:
            pass
        return total


def ram_bytes() -> int:
    """Current process RSS in bytes (0 if unavailable)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def mem_available_bytes() -> int:
    """MemAvailable from /proc/meminfo in bytes (0 if unreadable, e.g. non-Linux)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def warn_ram_headroom(ram_used: int, mem_available: int, margin: int = int(1.5 * GB),
                      what: str = "ram tier") -> None:
    """Warn (don't fail) when the RAM tier's bytes plus ``margin`` exceed MemAvailable.

    The tier's memory is pinned (not reclaimable); the margin is what must stay free for the OS
    and this process's non-pinned growth (the checkpoint page cache, Python objects). A run that
    starts over that line is the one the kernel OOM killer picks; the 1.5 GiB margin is a free-RAM
    floor that keeps a run safe on small boxes without wasting RAM on large ones."""
    if mem_available > 0 and ram_used + margin > mem_available:
        print(f" !! {what}: RAM tier {ram_used / GB:.2f} GiB + {margin / GB:.1f} GiB margin "
              f"exceeds MemAvailable {mem_available / GB:.2f} GiB; the run risks an OOM-kill — "
              f"raise --vram_budget (weights to VRAM) or lower --ram_budget (stream from disk)")


def assert_ram_rss(budget: int | None, what: str = "ram"):
    """Raise MemoryError if the process RSS exceeds the pinned-RAM budget."""
    if budget is None:
        return
    rss = ram_bytes()
    if rss > budget:
        raise MemoryError(f"{what}: RSS {rss / GB:.2f} GiB exceeds budget {budget / GB:.2f} GiB")


def assert_ram_growth(base: int, allowed: int | None, what: str = "ram growth",
                      slack: int = 512 * MB):
    """Raise MemoryError if the process RSS grew more than ``allowed`` + ``slack`` since ``base``.

    Delta-based on purpose: the process baseline (Python, torch, mmap'd checkpoint pages) and
    anything the tier budget doesn't own (e.g. sc_measure's fan-out states, bounded by
    --max-sys) don't count against the tier budget — only unexpected growth beyond the planned
    bytes (plus ``slack`` for pinned-allocation overhead) fails."""
    if allowed is None:
        return
    rss = ram_bytes()
    if rss - base > allowed + slack:
        raise MemoryError(
            f"{what}: RSS grew {(rss - base) / GB:.2f} GiB (baseline {base / GB:.2f} GiB), "
            f"exceeding {allowed / GB:.2f} GiB + {slack / MB:.0f} MiB slack")


def flush():
    """gc.collect() + torch.cuda.empty_cache() (native free_mem) + malloc_trim.

    The trim returns glibc-arena memory to the OS so RSS doesn't ratchet between passes
    (freed fan-out states / streamed tensors otherwise strand pages in the arenas)."""
    free_mem()
    malloc_trim()


def print_plan(plan: dict[str, str], modules, bytes_fn=None) -> None:
    bytes_fn = bytes_fn or module_weight_bytes
    by_tier = {}
    for m in modules:
        by_tier.setdefault(plan.get(m.key, "disk"), []).append(m.key)
    for tier in ("vram", "ram", "disk"):
        keys = by_tier.get(tier, [])
        total = sum(bytes_fn(m) for m in modules if plan.get(m.key, "disk") == tier)
        print(f"  {tier:4s}: {len(keys):3d} modules  {total / GB:8.3f} GiB")