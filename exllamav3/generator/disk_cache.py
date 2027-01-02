from __future__ import annotations
import atexit
import errno
import hashlib
import heapq
import json
import logging
import os
import platform
import shutil
import sqlite3
import struct
import sys
import threading
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch

from ..constants import PAGE_SIZE
from ..version import __version__
from ..cache.recurrent import host_pool, new_checkpoint_handle
from ..model.model_tp_fn import (
    mp_disk_layout, mp_disk_set_layout, mp_disk_write, mp_disk_read,
    mp_disk_state_describe, mp_disk_state_write, mp_disk_state_read, pack_stash, unpack_stash,
)
from .cpu_cache import _align

logger = logging.getLogger(__name__)

PAGE_MAGIC = b"EXL3KVP1"
STATE_MAGIC = b"EXL3RCS1"
_HEADER = struct.Struct("<II")       # (header json length, payload-descriptor length)

# Several processes can use the same root. A process does not remove a file that it does not know (a temporary
# file, a rank marker) if the file changed in the last _STRAY_AGE seconds: the file can belong to a write of
# an other process. For the same reason, the root budget does not remove a directory whose index changed in
# the last _STRAY_AGE seconds. The writer touches the index at least each _TOUCH_INTERVAL seconds while it works
_STRAY_AGE = 600
_TOUCH_INTERVAL = 60

# Bump when a change to the code alters the bytes of a page image or a checkpoint (a kernel or module computing
# K/V differently, a new checkpoint layout). Part of the fingerprint, so existing caches are left alone until
# then; the version string and the model/cache identity cover the rest
DISK_CACHE_FORMAT_VERSION = 2


# ---------------------------------------------------------------------------------------------------------------
# Fingerprint: everything that changes the bytes of a page image or a checkpoint. A cache directory belongs to
# exactly one fingerprint, so a requantized model, a different cache layer or bit width, a different draft cache
# or a code change that alters K/V numerics (DISK_CACHE_FORMAT_VERSION) can never restore stale pages.
# ---------------------------------------------------------------------------------------------------------------

def model_identity(config) -> str:
    """
    config.json, the raw safetensors headers (names, shapes, dtypes, offsets) and samples of the weights. A
    requantization at the same bitrate can give the same headers and the same file sizes, but not the same
    weights. Thus each file adds its size and seven 64 kB samples, spread through the file. This reads less
    than 1 MB per file.
    """
    h = hashlib.blake2b(digest_size = 16)
    h.update(json.dumps(getattr(config, "config_dict", {}), sort_keys = True, default = str).encode())
    directory = getattr(config, "directory", None)
    if directory and os.path.isdir(directory):
        for name in sorted(os.listdir(directory)):
            if not name.endswith(".safetensors"):
                continue
            path = os.path.join(directory, name)
            size = os.path.getsize(path)
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h.update(name.encode())
                h.update(str(size).encode())
                h.update(f.read(n))
                for k in range(1, 8):
                    f.seek(size * k // 8)
                    h.update(f.read(65536))
    return h.hexdigest()


def _layer_key(key, layer) -> str | None:
    """The module key of a cache layer: Cache.layers is keyed by (layer_idx, instance) tuples, the layer holds
    its module; later instances of a relayered layer carry '#instance' (matching _side_keymap and mp_disk_layout)"""
    module = getattr(layer, "attention", None)
    base = getattr(module, "key", None) or getattr(key, "key", None)
    if base is not None and isinstance(key, tuple) and len(key) >= 2 and key[1]:
        return f"{base}#{key[1]}"
    return base


def cache_fingerprint(caches: list, canonical: list[dict], image_size: int) -> tuple[str, dict]:
    """(fingerprint, its inputs in clear) for page images in the canonical layout `canonical` (one entry per
    cache tensor: rows, row bytes, dtype, image offset), which does not depend on a tensor-parallel split"""
    parts = {
        "exllamav3": __version__,
        "format": DISK_CACHE_FORMAT_VERSION,
        "page_size": PAGE_SIZE,
        "image_size": image_size,
        "segments": [[seg["rows"], seg["canonical_row_bytes"], seg["dtype"], seg["image_offset"]] for seg in canonical],
        "caches": [],
    }
    for cache in caches:
        model = getattr(cache, "model", None)
        c = {
            "model": model_identity(model.config) if model is not None else None,
            "layers": [
                [_layer_key(key, layer), type(layer).__name__,
                 getattr(layer, "k_bits", None), getattr(layer, "v_bits", None)]
                for key, layer in cache.layers.items()
            ],
            "recurrent": [
                [str(k), type(l).__name__, l.get_checkpoint_size(), str(getattr(getattr(l, "recurrent_state", None), "dtype", None))]
                for k, l in (cache.get_all_recurrent_layers() if hasattr(cache, "get_all_recurrent_layers") else {}).items()
            ],
        }
        parts["caches"].append(c)
    text = json.dumps(parts, sort_keys = True)
    return hashlib.blake2b(text.encode(), digest_size = 16).hexdigest(), parts


def _raw(t: torch.Tensor) -> memoryview:
    """The bytes of a host tensor of any dtype (bf16 included) without a copy"""
    return memoryview(t.contiguous().reshape(-1).view(torch.uint8).numpy())


def _itemsize(dtype_name: str) -> int:
    return torch.empty((), dtype = getattr(torch, dtype_name)).element_size()


_LINUX_IOPRIO_SET_SYSCALL = {
    "x86_64": 251, "amd64": 251,
    "aarch64": 30, "arm64": 30, "riscv64": 30,
    "ppc64le": 273, "ppc64": 273,
    "s390x": 282,
}
_SYNC_FILE_RANGE_WAIT_BEFORE = 1
_SYNC_FILE_RANGE_WRITE = 2
_BG_WRITE_CHUNK = 4 * 1024 * 1024   # 4 MiB writeback window for paced Linux background writes
_libc_sfr = False                    # lazily resolved libc.sync_file_range (or None if unavailable)


def _get_sync_file_range():
    global _libc_sfr
    if _libc_sfr is False:
        _libc_sfr = None
        if sys.platform.startswith("linux"):
            try:
                import ctypes
                libc = ctypes.CDLL("libc.so.6", use_errno = True)
                fn = libc.sync_file_range
                fn.argtypes = (ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint)
                fn.restype = ctypes.c_int
                _libc_sfr = fn
            except Exception:
                pass
    return _libc_sfr


def _set_writer_bg_priority(background: bool = True):
    """Lower the calling writer thread's I/O and CPU priority so write-behind yields to foreground reads.
    background = False (Windows only) returns it to normal while something waits for a write."""
    if not background and os.name != "nt":
        return
    if os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentThread.restype = ctypes.c_void_p
            k32.SetThreadPriority.argtypes = (ctypes.c_void_p, ctypes.c_int)
            # THREAD_MODE_BACKGROUND_BEGIN / _END
            k32.SetThreadPriority(k32.GetCurrentThread(), 0x00010000 if background else 0x00020000)
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6", use_errno = True)
            # On Linux/NPTL, setpriority(PRIO_PROCESS, 0, ...) and ioprio_set(IOPRIO_WHO_PROCESS, 0, ...)
            # apply to the calling thread only, leaving the main decode thread untouched
            libc.setpriority.argtypes = (ctypes.c_int, ctypes.c_uint, ctypes.c_int)
            libc.setpriority.restype = ctypes.c_int
            libc.setpriority(0, 0, 19)
            nr = _LINUX_IOPRIO_SET_SYSCALL.get(platform.machine().lower())
            if nr is not None:
                libc.syscall.argtypes = (ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_int)
                libc.syscall.restype = ctypes.c_long
                # Try IOPRIO_CLASS_IDLE (3 << 13); fall back to lowest best-effort (2 << 13 | 7)
                if libc.syscall(nr, 1, 0, 3 << 13) != 0:
                    libc.syscall(nr, 1, 0, (2 << 13) | 7)
        except Exception:
            pass


def _write_bg(f, file_offset: int, buf, pace: bool):
    """Write buf at file_offset; when pace=True on Linux, initiate chunked async writeback and drop
    cleaned pages from the OS page cache so write-behind does not burst the NVMe or evict hot read caches."""
    mv = memoryview(buf)
    if mv.nbytes == 0:
        return
    if mv.ndim != 1 or mv.format != "B":
        mv = mv.cast("B")
    n = len(mv)
    if not pace or not sys.platform.startswith("linux"):
        f.seek(file_offset)
        f.write(mv)
        return
    fd = f.fileno()
    sfr = _get_sync_file_range()
    fadvise = getattr(os, "posix_fadvise", None)
    fadv_dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    f.seek(file_offset)
    if n <= _BG_WRITE_CHUNK:
        f.write(mv)
        f.flush()
        try:
            if sfr is not None:
                sfr(fd, file_offset, n, _SYNC_FILE_RANGE_WRITE)
            if fadvise is not None and fadv_dontneed is not None:
                fadvise(fd, 0, 0, fadv_dontneed)
        except OSError:
            pass
        return
    prev_off = -1
    prev_len = 0
    pos = 0
    while pos < n:
        end = min(pos + _BG_WRITE_CHUNK, n)
        chunk_len = end - pos
        chunk_off = file_offset + pos
        f.write(mv[pos:end])
        f.flush()
        try:
            if sfr is not None:
                sfr(fd, chunk_off, chunk_len, _SYNC_FILE_RANGE_WRITE)
                if prev_off >= 0:
                    sfr(fd, prev_off, prev_len, _SYNC_FILE_RANGE_WAIT_BEFORE)
                    if fadvise is not None and fadv_dontneed is not None:
                        fadvise(fd, prev_off, prev_len, fadv_dontneed)
            elif fadvise is not None and fadv_dontneed is not None and prev_off >= 0:
                fadvise(fd, prev_off, prev_len, fadv_dontneed)
        except OSError:
            pass
        prev_off = chunk_off
        prev_len = chunk_len
        pos = end
    if fadvise is not None and fadv_dontneed is not None:
        try:
            fadvise(fd, 0, 0, fadv_dontneed)
        except OSError:
            pass


def _tensor_placeholders(struct) -> list[dict]:
    """The {"__t__", "shape", "dtype"} entries of a packed structure, in tensor order"""
    out = []
    def collect(obj):
        if isinstance(obj, dict):
            if "__t__" in obj:
                out.append(obj)
            else:
                for v in obj.values():
                    collect(v)
        elif isinstance(obj, list):
            for o in obj:
                collect(o)
    collect(struct)
    out.sort(key = lambda d: d["__t__"])
    return out


# ---------------------------------------------------------------------------------------------------------------

class DiskPageCache:
    """
    Third tier for the paged KV cache and the recurrent checkpoint cache: a directory of page images and
    checkpoints on disk, written through from the CPU page tier (CPUPageCache) and the recurrent cache, read
    back by promotion into the CPU tier when an allocation needs a page that is in neither VRAM nor system
    memory. Pages and checkpoints are keyed by the same chained content hash the page table uses (blake2b over
    previous hash and token ids, stable across processes), so a context that was generated in one process can
    be resumed in the next.

    Layout: <root>/<fingerprint>/manifest.json, index.sqlite, pages/<hh>/<phash>.kv, states/<phash>.rs. Each
    file is self-describing (its header carries the hash, the parent hash, the tokens and the fingerprint), so
    the SQLite index is a rebuildable cache of the metadata and the directory is reconciled against it at open.
    The fingerprint covers the model weights (safetensors headers and samples), the cache configuration (layer
    types, bit widths, the slot segment table), the checkpoint layout, the page size and the format version, so
    a directory can never serve pages computed under a different configuration.

    Write path: every page entering the CPU tier is queued for the writer thread, which waits for the tier's
    device-to-host copy (a CUDA event recorded by the store) and writes the slab straight from pinned memory.
    Writing on the way in rather than on the way out keeps the CPU tier's slot recycling free of any wait on
    the disk: an evicted slot has already been written, or was deliberately never queued. The only coupling is
    that a slot with a write still queued is passed over by the tier's eviction. Checkpoints are written the
    same way from RecurrentCache.put, which defers returning a stash's buffers to the pool until the write is
    done. Multimodal pages (placeholder ids are per-process) and pages without a content hash are never written.

    Read path: Generator.enqueue hands the tier a job's page hashes; those on disk but in no higher tier are
    promoted into CPU-tier slots on a reader pool, bounded so promotions never evict each other, and the
    allocation then restores them with the ordinary host-to-device copy, waiting on a read still in flight.
    Hashes the prefetch did not reach are promoted synchronously by the allocation when it meets them.

    Checkpoints are written only once their anchor page is on disk (a checkpoint without its page is
    unrestorable and the states of a hybrid model outweigh its pages several times over), and pruned at idle
    to the ones some root-to-leaf chain still needs at min_state_distance spacing counted from the root;
    orphans go with the same pass.

    Checkpoints are stored per layer in the same spirit: every stashed tensor of every recurrent layer at full
    width, keyed by the layer's module key, with the state's ints (position, window) alongside. A process
    without TP writes and reads them directly from the stash dict; a tensor-parallel side has its ranks write
    and read their own pieces (each layer state's tp_stash_pieces, model_tp_fn.mp_disk_state_*), so a
    checkpoint moves between splits and between TP and non-TP loads like a page does.

    Tensor-parallel caches: the page image on disk is the canonical layout regardless of how the heads are
    split across ranks, so a file written under one split restores under another, or without TP. The main
    process assigns every cache tensor its place in the image from the ranks' shard geometry (mp_disk_layout)
    and creates each page file; the ranks write and read their own strided chunks of it (model_tp_fn
    DiskRankWorker) and signal completion with marker files that this process's writer thread polls, since
    only the main thread may use the dispatch pipes. A local draft cache next to a TP main cache occupies
    the leading part of the image, written and read here as in the non-TP case.

    Eviction keeps the root within max_size: the budget is shared by every fingerprint directory under the
    root (other models, other cache modes, with or without a draft cache). At open, sibling directories no
    process has used for a while are removed whole, least recently used first, until what remains fits, and
    this directory then runs within the rest. Within a directory: orphaned chains first (parent in no tier),
    then whole trees, least recently used root first, pruned tail-first; a page's checkpoint goes with the
    page; checkpoints whose page is still in a higher tier go last. Across directories, the least recently
    used entry of the root goes first: when the sibling directories hold entries used before this directory's
    next eviction candidate, or this directory has nothing left to evict, the writer thread reclaims from the
    siblings instead, the least recently used leaf page (with its checkpoint) or orphaned checkpoint of any of
    them first, whether or not another process is using that directory. So a new model takes over the space
    of the models used before it as it fills its cache. Access times are wall-clock milliseconds in every
    index, so recency compares across directories, and a process whose files were taken drops them from its
    mirror when a read misses. All SQLite writes of this directory happen on the writer thread (the sibling
    indexes are also read once at open); the main thread works from an in-memory mirror of the index, which
    it brings up to date for the hashes of each coming allocation with one read of the index (adopt), so the
    pages and checkpoints another process writes to the directory are found without a reopen. A directory's
    share of the root is recomputed from what the siblings hold whenever one of them took a page of this
    directory (a read miss) and at every touch interval, so a directory that fills up later does get its
    share from one that filled the root first. The processes using a root must agree on its budget, since each
    evicts the others' entries against its own: every directory records the budget of the process using it
    (budget.json), and a live declaration of a different budget refuses the open.
    """

    def __init__(
        self,
        root_dir: str,
        caches: list,
        cpu_tier,
        max_size: int,
        read_threads: int = 4,
        fingerprint: str | None = None,
        min_state_distance: int = 4096,
        min_free: int | None = None,
    ):
        """
        :param root_dir:
            Directory holding one subdirectory per fingerprint (created as needed)
        :param caches:
            The caches whose pages the CPU tier images ([cache] or [cache, draft_cache])
        :param cpu_tier:
            The CPUPageCache this tier backs; must not be tensor-parallel (the slabs live in the rank processes)
        :param max_size:
            Budget in bytes for the whole root directory, all fingerprints together
        :param read_threads:
            Reader pool size for promotions
        :param fingerprint:
            Override of the computed fingerprint (tests)
        :param min_free:
            Free space in bytes that the tier leaves on the file system. Below it, no new writes start. Default
            is 2% of the file system, but not more than 16 GB

        :param min_state_distance:
            Minimum spacing, in tokens, between the recurrent checkpoints kept along any root-to-leaf chain of
            pages on disk; closer ones are pruned at idle (see prune_states). 0 keeps every checkpoint
        """
        self.cpu_tier = cpu_tier
        self.root_dir = root_dir
        self.root_size = int(max_size)
        self.max_size = int(max_size)       # this directory's share: root budget minus the other directories
        self.pagetable = None

        # Canonical page image: this process's slab first (its segments at their slab offsets, so the local
        # part of the image is the slab byte for byte), then every tensor-parallel cache tensor at full width
        self.local_bytes = cpu_tier.slab_size
        canonical = []
        for t, offset, shape, dtype in cpu_tier.segments:
            nbytes = t[0].numel() * t.element_size()
            rows = PAGE_SIZE if len(shape) >= 1 and shape[0] == PAGE_SIZE else 1
            canonical.append({"rows": rows, "canonical_row_bytes": nbytes // rows, "dtype": str(dtype),
                              "image_offset": offset})
        self.tp_groups = []     # (model, cache_ids, devices)
        image_end = self.local_bytes
        rank_layouts = []       # (model, devices, per-device layout lists) to send back once offsets are known
        for model, cache_ids in cpu_tier.tp_groups:
            devices = list(model.active_devices)
            layouts = model.tp_worker_dispatch_wait_multi(devices, mp_disk_layout, (cache_ids,))
            # Union of the ranks' tensors, in the main process's layer order, each at full width
            entries = {}
            for layout in layouts:
                for seg in layout:
                    ident = (seg["cache_id"], seg["key"], seg["idx"])
                    known = entries.setdefault(ident, seg)
                    assert known["canonical_row_bytes"] == seg["canonical_row_bytes"] and known["rows"] == seg["rows"], \
                        f"ranks disagree on the page layout of {seg['key']}"
            order = []
            for cache in caches:
                if id(cache) not in cache_ids:
                    continue
                for lkey, layer in cache.layers.items():
                    key = _layer_key(lkey, layer)
                    idx = 0
                    while (id(cache), key, idx) in entries:
                        order.append((id(cache), key, idx))
                        idx += 1
            assert len(order) == len(entries), "tensor-parallel cache layout does not match the main process's layers"
            offsets = {}
            for ident in order:
                seg = entries[ident]
                offsets[ident] = image_end
                canonical.append({"rows": seg["rows"], "canonical_row_bytes": seg["canonical_row_bytes"],
                                  "dtype": seg["dtype"], "image_offset": image_end})
                image_end = _align(image_end + seg["rows"] * seg["canonical_row_bytes"], 256)
            for layout in layouts:
                for seg in layout:
                    seg["image_offset"] = offsets[(seg["cache_id"], seg["key"], seg["idx"])]
            self.tp_groups.append((model, cache_ids, devices))
            rank_layouts.append((model, devices, layouts))
        self.image_size = _align(image_end, 4096)
        for model, devices, layouts in rank_layouts:
            model.tp_worker_dispatch_wait_multi(devices, mp_disk_set_layout, (self.image_size,), [(l,) for l in layouts])
        assert self.image_size, "No paged cache layers to attach the disk cache tier to"

        if fingerprint is None:
            self.fingerprint, parts = cache_fingerprint(caches, canonical, self.image_size)
        else:
            self.fingerprint, parts = fingerprint, {"override": fingerprint}
        # Temporary files carry the process id, so two processes never write the same temporary file
        self._tmp_suffix = f".{os.getpid()}.tmp"
        self.dir = os.path.join(root_dir, self.fingerprint[:16])
        self.pages_dir = os.path.join(self.dir, "pages")
        self.states_dir = os.path.join(self.dir, "states")
        os.makedirs(self.pages_dir, exist_ok = True)
        os.makedirs(self.states_dir, exist_ok = True)
        if min_free is None:
            usage = shutil.disk_usage(self.dir)
            min_free = min(16 * 1024**3, usage.total // 50)
        manifest = os.path.join(self.dir, "manifest.json")
        if not os.path.exists(manifest):
            with open(manifest, "w") as f:
                json.dump({"fingerprint": self.fingerprint, "inputs": parts}, f, indent = 2, default = str)
        self._declare_budget()

        # Mirrors of the index: phash -> {"prev_hash", "size", "last_access"} and phash -> {"size",
        # "last_access", "position"}. Updated by the main thread, persisted by the writer
        self.pages: dict[bytes, dict] = {}
        self.states: dict[bytes, dict] = {}
        self.total_size = 0
        self.access_serial = 0

        # Writes queued but not yet on disk. A page here must not have its slot recycled; a state here keeps a
        # reference to its stash so the buffers cannot return to the pool
        self.pending_pages: set[bytes] = set()
        self.pending_states: dict[bytes, dict] = {}
        # Entries dropped from the mirror whose file and index row the writer has not removed yet. adopt()
        # must not take them back from the index: the mirror would then count a file that is about to go
        # (and, if the page is written again meanwhile, count it twice)
        self.pending_deletes: set[tuple[str, bytes]] = set()
        # side ("target" / "draft") -> (model, cache) of the recurrent states stashed under that key, set by the
        # Generator; decides whether a side is written here or by the model's ranks
        self.recurrent_sides: dict[str, tuple] = {}
        # Checkpoints offered by the recurrent cache (note_state) whose anchor page is not on disk yet: written
        # when the page lands (the writer thread queues the hash in _ready_states, the main thread writes),
        # dropped if the checkpoint leaves RAM before that
        self.state_candidates: dict[bytes, dict] = {}
        self._ready_states = deque()
        self.min_state_distance = int(min_state_distance)
        self._deferred_release: dict[int, tuple] = {}     # id(stash) -> (stash, release fn)
        # Releases the writer thread could not run itself (see _state_written): waiting to be run
        # by the main thread, which is the only thread allowed on the tensor-parallel pipes
        self._deferred_ready: deque = deque()
        self._promotions = 0                              # reads in flight
        self.max_promotions = max(2, cpu_tier.max_slots // 4)

        self._order = deque()
        self._order_pops = 0
        self._order_rebuild = 64
        self._reclaim_pending = False
        self._refresh_pending = False
        # Access stamp of the least recently used entry the sibling directories hold (None: they hold nothing),
        # as of the last scan. _make_room takes from them rather than evicting a more recently used entry here
        self._sibling_oldest = None
        # Freed beyond the shortfall by a reclaim from the siblings, so the next writes do not each start one;
        # and how far this directory may run over its share while a reclaim is queued, at least two pages so
        # the write that queues the reclaim is not skipped for it
        self._reclaim_margin = min(self.root_size // 64, 256 * 1024**2)
        self._reclaim_slack = max(self._reclaim_margin, 2 * self.page_file_size)

        self.metrics = {
            "page_writes": 0, "page_write_bytes": 0, "page_reads": 0, "page_read_bytes": 0,
            "page_read_failures": 0, "state_writes": 0, "state_reads": 0, "evictions": 0, "skipped_mm": 0,
            "write_errors": 0, "states_pruned": 0, "state_candidates_dropped": 0, "skipped_low_space": 0,
            "pages_adopted": 0, "states_adopted": 0,
        }
        # Read-only connection of the main thread for adopt(), opened on first use
        self._query_conn = None

        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._done_cv = threading.Condition(self._lock)     # signalled after every operation of the writer
        self._urgent = 0            # callers blocked on a page write (wait_page)
        self._queue = deque()
        self._tp_waits = []         # tensor-parallel transfers in flight: (kind, phash, markers, payload)
        self._closed = False
        # A full disk (or a run of other write failures) turns the tier read-only for the rest of the session:
        # whatever is on disk still restores, nothing new is queued, one message says so
        self.write_disabled = False
        self._consecutive_failures = 0
        # A full disk pauses the writes for a time and does not stop them for the session: space comes back
        # when files are removed. Writes also stop while the free space is below min_free
        self.min_free = min_free
        self._space_pause_until = 0.0
        self._space_checked = 0.0
        self._space_ok = True

        self._last_touch = 0.0
        # Activity summary for the log: metric values at the last report, and the times of the last report and
        # the last activity
        self._report_base = None
        self._report_time = time.time()
        self._activity_time = 0.0

        self._bg_io = os.environ.get("EXL3_DISK_CACHE_BG_IO", "1") != "0"
        self._load_index()
        self._reclaim_root()
        self._scan_siblings()
        self._writer = threading.Thread(target = self._writer_loop, name = "disk_cache_writer", daemon = True)
        self._writer.start()
        self._readers = ThreadPoolExecutor(read_threads, thread_name_prefix = "disk_cache_read")
        # A process that ends without Generator.close() would otherwise kill the writer mid-file (daemon
        # thread) and lose whatever was queued; drain it at exit instead. Held by weak reference so the hook
        # does not keep a dropped tier alive
        import weakref
        ref = weakref.ref(self)
        atexit.register(lambda: (lambda d: d and d.close())(ref()))


    # -- index -------------------------------------------------------------------------------------------------

    def _connect(self):
        # An other process can hold the write lock of the index for a short time
        conn = sqlite3.connect(os.path.join(self.dir, "index.sqlite"), timeout = 60)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("CREATE TABLE IF NOT EXISTS pages (phash BLOB PRIMARY KEY, prev_hash BLOB, size INTEGER, "
                     "last_access INTEGER)")
        conn.execute("CREATE TABLE IF NOT EXISTS states (phash BLOB PRIMARY KEY, size INTEGER, last_access INTEGER, "
                     "position INTEGER)")
        return conn


    def _page_path(self, phash: bytes) -> str:
        return os.path.join(self.pages_dir, phash[:1].hex(), phash.hex() + ".kv")


    def _state_path(self, phash: bytes) -> str:
        return os.path.join(self.states_dir, phash.hex() + ".rs")


    def _load_index(self):
        """Load the mirror from SQLite and reconcile it with the directory: rows without a file are dropped,
        files without a row are adopted from their headers (a crash between rename and insert)"""
        conn = self._connect()
        try:
            for attempt in range(5):
                try:
                    self._reconcile(conn)
                    break
                except sqlite3.OperationalError as e:
                    # Another process writes to this directory: a write that follows a read on one connection
                    # fails at once when the index changed in between (WAL snapshot), not after the busy
                    # timeout. Start over from a fresh read
                    if "locked" not in str(e).lower() or attempt == 4:
                        raise
                    conn.rollback()
                    self.pages.clear()
                    self.states.clear()
                    time.sleep(0.1 * (attempt + 1))
        finally:
            conn.close()
        self.total_size = sum(m["size"] for m in self.pages.values()) + sum(m["size"] for m in self.states.values())
        self.access_serial = max([m["last_access"] for m in self.pages.values()] +
                                 [m["last_access"] for m in self.states.values()] + [0])


    def _reconcile(self, conn):
        # The reads complete before the first write, so the writes begin their own transaction and wait on the
        # busy handler like any other writer instead of failing on a stale read snapshot
        page_rows = conn.execute("SELECT phash, prev_hash, size, last_access FROM pages").fetchall()
        state_rows = conn.execute("SELECT phash, size, last_access, position FROM states").fetchall()
        for phash, prev_hash, size, last_access in page_rows:
            if os.path.exists(self._page_path(phash)):
                self.pages[phash] = {"prev_hash": prev_hash, "size": size, "last_access": last_access}
            else:
                conn.execute("DELETE FROM pages WHERE phash = ?", (phash,))
        for phash, size, last_access, position in state_rows:
            if os.path.exists(self._state_path(phash)):
                self.states[phash] = {"size": size, "last_access": last_access, "position": position}
            else:
                conn.execute("DELETE FROM states WHERE phash = ?", (phash,))
        if True:
            for dirpath, _, filenames in os.walk(self.pages_dir):
                for name in filenames:
                    path = os.path.join(dirpath, name)
                    try:
                        phash = bytes.fromhex(name[:-3]) if name.endswith(".kv") else None
                    except ValueError:
                        phash = None
                    if phash is None:
                        # A .tmp, a rank marker of an interrupted transfer, or a stray. A new one can belong to
                        # a write of an other process
                        self._remove_stray(path)
                        continue
                    if phash in self.pages:
                        continue
                    meta = self._read_page_header(path)
                    if meta is None:
                        os.remove(path)
                        continue
                    self.pages[phash] = {"prev_hash": meta["prev_hash"], "size": os.path.getsize(path), "last_access": 0}
                    conn.execute("INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?)",
                                 (phash, meta["prev_hash"], self.pages[phash]["size"], 0))
            for name in os.listdir(self.states_dir):
                path = os.path.join(self.states_dir, name)
                try:
                    phash = bytes.fromhex(name[:-3]) if name.endswith(".rs") else None
                except ValueError:
                    phash = None
                if phash is None:
                    self._remove_stray(path)
                    continue
                if phash in self.states:
                    continue
                meta = self._read_state_header(path)
                if meta is None:
                    os.remove(path)
                    continue
                self.states[phash] = {"size": os.path.getsize(path), "last_access": 0, "position": meta.get("position", 0)}
                conn.execute("INSERT OR REPLACE INTO states VALUES (?, ?, ?, ?)",
                             (phash, self.states[phash]["size"], 0, self.states[phash]["position"]))
            conn.commit()


    @staticmethod
    def _remove_stray(path: str):
        try:
            if os.path.getmtime(path) < time.time() - _STRAY_AGE:
                os.remove(path)
        except OSError:
            pass


    @staticmethod
    def _dir_size(path: str) -> int:
        total = 0
        for dirpath, _, filenames in os.walk(path):
            for name in filenames:
                try:
                    total += os.path.getsize(os.path.join(dirpath, name))
                except OSError:
                    pass
        return total


    def _reclaim_root(self):
        """
        The budget is for the root: other fingerprint directories (other models, other cache modes) count
        against it. Remove the least recently used of them, whole, until this directory can have at least its
        own current size plus whatever is left; a directory's recency is the mtime of its index, touched
        on every flush and close.
        """
        siblings = []
        active = 0
        for name in os.listdir(self.root_dir):
            path = os.path.join(self.root_dir, name)
            if path == self.dir or not os.path.isfile(os.path.join(path, "manifest.json")):
                continue
            index = os.path.join(path, "index.sqlite")
            used = os.path.getmtime(index) if os.path.exists(index) else os.path.getmtime(path)
            if used > time.time() - _STRAY_AGE:
                # An other process can use this directory now: count its size, but do not remove it
                active += self._dir_size(path)
                continue
            siblings.append((used, path, self._dir_size(path)))
        siblings.sort()
        others = active + sum(sz for _, _, sz in siblings)
        while siblings and others + self.total_size > self.root_size:
            _, path, sz = siblings.pop(0)
            shutil.rmtree(path, ignore_errors = True)
            others -= sz
            self.metrics["dirs_evicted"] = self.metrics.get("dirs_evicted", 0) + 1
        self.max_size = max(0, self.root_size - others)
        if self.total_size > self.max_size:
            with self._lock:
                self._make_room(0)


    def _sibling_dirs(self) -> list[str]:
        out = []
        try:
            names = os.listdir(self.root_dir)
        except OSError:
            return out
        for name in names:
            path = os.path.join(self.root_dir, name)
            if path != self.dir and os.path.isfile(os.path.join(path, "manifest.json")):
                out.append(path)
        return out


    def _load_siblings(self) -> tuple[list[dict], int]:
        """
        Open the index of every sibling directory and read its entries. Returns (siblings, bytes they hold);
        each sibling is a dict with its open connection, which the caller closes (_close_siblings)
        """
        sibs = []
        others = 0
        for path in self._sibling_dirs():
            index = os.path.join(path, "index.sqlite")
            overhead = 0
            # The index files count toward the root like everything else in the directory (_reclaim_root sizes
            # a directory by walking it; this must agree)
            for name in ("index.sqlite", "index.sqlite-wal", "index.sqlite-shm", "manifest.json"):
                try:
                    overhead += os.path.getsize(os.path.join(path, name))
                except OSError:
                    pass
            try:
                conn = sqlite3.connect(index, timeout = 60)
            except sqlite3.Error:
                others += self._dir_size(path)
                continue
            try:
                pages = {h: (ph, sz, la) for h, ph, sz, la in conn.execute("SELECT phash, prev_hash, size, last_access FROM pages")}
                states = {h: (sz, la) for h, sz, la in conn.execute("SELECT phash, size, last_access FROM states")}
            except sqlite3.Error:
                conn.close()
                others += self._dir_size(path)
                continue
            used = sum(v[1] for v in pages.values()) + sum(v[0] for v in states.values()) + overhead
            others += used
            sibs.append({"path": path, "conn": conn, "pages": pages, "states": states, "dirty": False})
        return sibs, others


    @staticmethod
    def _close_siblings(sibs: list[dict]):
        for s in sibs:
            try:
                if s["dirty"]:
                    s["conn"].commit()
            except sqlite3.Error:
                pass
            s["conn"].close()


    @staticmethod
    def _sibling_heap(sibs: list[dict]) -> list:
        """Reclaim candidates of the siblings: orphaned checkpoints and the leaves of every chain, in a heap over
        the access stamps"""
        heap = []
        for i, s in enumerate(sibs):
            children = {h: 0 for h in s["pages"]}
            for h, (ph, _, _) in s["pages"].items():
                if ph is not None and ph in children:
                    children[ph] += 1
            s["children"] = children
            for h, (sz, la) in s["states"].items():
                if h not in s["pages"]:
                    heapq.heappush(heap, (la, i, "state", h))
            for h, n in children.items():
                if n == 0:
                    heapq.heappush(heap, (s["pages"][h][2], i, "page", h))
        return heap


    def _scan_siblings(self):
        """At open: note the access stamp of the siblings' least recently used entry (see _make_room)"""
        sibs, _ = self._load_siblings()
        try:
            heap = self._sibling_heap(sibs)
            self._sibling_oldest = heap[0][0] if heap else None
        finally:
            self._close_siblings(sibs)


    def _reclaim_siblings(self, nbytes: int, older_than: int | None = None):
        """
        Writer thread. Make room for nbytes in this directory by removing the least recently used entries of
        the sibling directories, any of them, in use by another process or not: orphaned checkpoints and leaf
        pages (each with its checkpoint), by their index's access stamps, oldest first across all siblings.
        Removing a leaf keeps every remaining chain restorable; its parent becomes the next candidate of that
        chain. The sibling's index rows go with the files, so its owner's next open is consistent, and an
        owner still running drops a taken page from its mirror when the read misses (read_page_into). A
        little more than the shortfall is freed (_reclaim_margin) so the next writes do not each start a pass.

        With older_than, only entries used before that stamp are taken: this directory's own least recently
        used entry, which _make_room evicts instead once the siblings hold nothing older. This directory's
        share of the root is then recomputed from what the siblings hold, and the stamp of their least
        recently used entry noted for the next _make_room.
        """
        sibs, others = self._load_siblings()
        try:
            heap = self._sibling_heap(sibs)
            need = others + self.total_size + nbytes + self._reclaim_margin - self.root_size
            freed = 0
            while need > 0 and heap and (older_than is None or heap[0][0] < older_than):
                _, i, kind, h = heapq.heappop(heap)
                s = sibs[i]
                if kind == "page":
                    ph, sz, _ = s["pages"].pop(h)
                    self._remove_file(os.path.join(s["path"], "pages", h[:1].hex(), h.hex() + ".kv"))
                    s["conn"].execute("DELETE FROM pages WHERE phash = ?", (h,))
                    self.metrics["pages_reclaimed"] = self.metrics.get("pages_reclaimed", 0) + 1
                    if h in s["states"]:
                        sz += s["states"].pop(h)[0]
                        self._remove_file(os.path.join(s["path"], "states", h.hex() + ".rs"))
                        s["conn"].execute("DELETE FROM states WHERE phash = ?", (h,))
                        self.metrics["states_reclaimed"] = self.metrics.get("states_reclaimed", 0) + 1
                    if ph is not None and ph in s["children"]:
                        s["children"][ph] -= 1
                        if s["children"][ph] == 0:
                            heapq.heappush(heap, (s["pages"][ph][2], i, "page", ph))
                else:
                    sz = s["states"].pop(h)[0]
                    self._remove_file(os.path.join(s["path"], "states", h.hex() + ".rs"))
                    s["conn"].execute("DELETE FROM states WHERE phash = ?", (h,))
                    self.metrics["states_reclaimed"] = self.metrics.get("states_reclaimed", 0) + 1
                s["dirty"] = True
                others -= sz
                need -= sz
                freed += sz
            if freed:
                self.metrics["reclaim_passes"] = self.metrics.get("reclaim_passes", 0) + 1
            oldest = heap[0][0] if heap else None
        finally:
            self._close_siblings(sibs)
        with self._lock:
            self.max_size = max(0, self.root_size - others)
            self._sibling_oldest = oldest


    def _refresh_share(self):
        """
        Writer thread. Recompute this directory's share of the root from what the siblings hold now. The share
        is otherwise only recomputed when this directory reclaims from them, so a process that owns the whole
        root would never yield any of it: a sibling that fills up takes this directory's least recently used
        pages (its reads then miss), but this directory would refill the space at once with its stale share.
        Triggered by such a read miss and at every touch interval; when the share shrank below what the
        directory holds, its own least recently used entries go
        """
        sibs, others = self._load_siblings()
        try:
            heap = self._sibling_heap(sibs)
            oldest = heap[0][0] if heap else None
        finally:
            self._close_siblings(sibs)
        with self._lock:
            self.max_size = max(0, self.root_size - others)
            self._sibling_oldest = oldest
            if self.total_size > self.max_size:
                self._make_room(0)


    def _schedule_refresh(self):
        with self._lock:
            if self._refresh_pending or self._closed:
                return
            self._refresh_pending = True
            self._enqueue(("refresh",))


    def _read_missed(self):
        """A page this directory's mirror holds has no file: a sibling directory took it (or another process
        using this directory evicted it). Count it, and have the share re-read"""
        self.metrics["page_read_failures"] += 1
        self._schedule_refresh()


    @staticmethod
    def _remove_file(path: str):
        try:
            os.remove(path)
        except OSError:
            pass


    def _declare_budget(self):
        """
        The root budget is one number for every process using the root, since each process evicts the others'
        entries against its own idea of it: a process with a smaller budget would keep stripping the pages of
        one with a larger budget. Each directory records the budget of the process using it (budget.json); a
        declaration counts while its directory is in use, by the same rule the stray handling applies (the
        index touched within _STRAY_AGE), so the declarations of processes that exited or crashed expire.
        A live declaration of a different budget, in this directory or a sibling, is an error.
        """
        mine = {"root_size": self.root_size, "pid": os.getpid(), "time": time.time()}
        for path in [self.dir] + self._sibling_dirs():
            bf = os.path.join(path, "budget.json")
            if not os.path.isfile(bf):
                continue
            try:
                with open(bf) as f:
                    declared = json.load(f)
                if not self._declaration_live(path, declared):
                    continue
            except (OSError, ValueError):
                continue
            other = int(declared.get("root_size", -1))
            if other != self.root_size:
                raise ValueError(
                    f"Disk cache root {self.root_dir} is in use by another process (pid {declared.get('pid')}, "
                    f"{os.path.basename(path)}) with a budget of {other} bytes; this process asked for "
                    f"{self.root_size} bytes. Processes sharing a disk cache root must use the same disk cache size"
                )
        try:
            tmp = os.path.join(self.dir, f"budget.json{self._tmp_suffix}")
            with open(tmp, "w") as f:
                json.dump(mine, f)
            os.replace(tmp, os.path.join(self.dir, "budget.json"))
        except OSError:
            pass


    @staticmethod
    def _declaration_live(path: str, declared: dict) -> bool:
        """A budget declaration counts while the process that made it runs (same host). Where that cannot be
        checked, while its directory was in use recently, by the stray rule"""
        pid = declared.get("pid")
        if isinstance(pid, int) and hasattr(os, "kill") and os.name != "nt":
            try:
                os.kill(pid, 0)
                return True
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
            except OSError:
                pass
        index = os.path.join(path, "index.sqlite")
        try:
            used = os.path.getmtime(index) if os.path.exists(index) else float(declared.get("time", 0))
        except OSError:
            return False
        return used >= time.time() - _STRAY_AGE


    def _retract_budget(self):
        """Remove this process's declaration at close, so a later process (or a reopen) with another budget
        is not refused on its account"""
        bf = os.path.join(self.dir, "budget.json")
        try:
            with open(bf) as f:
                if json.load(f).get("pid") == os.getpid():
                    os.remove(bf)
        except (OSError, ValueError):
            pass


    def _touch_dir(self):
        self._last_touch = time.time()
        try:
            os.utime(os.path.join(self.dir, "index.sqlite"))
        except OSError:
            pass


    def _read_page_header(self, path: str) -> dict | None:
        try:
            with open(path, "rb") as f:
                if f.read(len(PAGE_MAGIC)) != PAGE_MAGIC:
                    return None
                hlen, tlen = _HEADER.unpack(f.read(_HEADER.size))
                meta = json.loads(f.read(hlen))
                if meta.get("fingerprint") != self.fingerprint or meta.get("image_size") != self.image_size:
                    return None
                meta["prev_hash"] = bytes.fromhex(meta["prev_hash"]) if meta["prev_hash"] else None
                meta["phash"] = bytes.fromhex(meta["phash"])
                meta["tokens_len"] = tlen
                meta["data_offset"] = len(PAGE_MAGIC) + _HEADER.size + hlen
                return meta
        except (OSError, ValueError, KeyError):
            return None


    def _read_state_header(self, path: str) -> dict | None:
        try:
            with open(path, "rb") as f:
                if f.read(len(STATE_MAGIC)) != STATE_MAGIC:
                    return None
                hlen, _ = _HEADER.unpack(f.read(_HEADER.size))
                meta = json.loads(f.read(hlen))
                if meta.get("fingerprint") != self.fingerprint:
                    return None
                meta["data_offset"] = len(STATE_MAGIC) + _HEADER.size + hlen
                return meta
        except (OSError, ValueError, KeyError):
            return None


    def attach(self, pagetable):
        self.pagetable = pagetable


    # -- queries (main thread) ---------------------------------------------------------------------------------

    def has_page(self, phash: bytes) -> bool:
        return phash in self.pages


    def has_state(self, phash: bytes) -> bool:
        return phash in self.states or phash in self.pending_states


    def page_prev_hash(self, phash: bytes):
        return self.pages[phash]["prev_hash"]


    def adopt(self, hashes: list) -> int:
        """
        Enter into the mirror the pages and checkpoints among `hashes` that another process using this
        directory wrote after the mirror was loaded. The index is what the processes share and the mirror a
        snapshot of it taken at open, so without this a page computed by a sibling process is invisible here
        until a reopen. Called from prefetch with the hashes of a coming allocation: one read of the index
        per enqueue covers exactly what the allocation will ask about, bounded by the prompt's length. A row
        whose write the other process has not committed yet is found by the next job that asks for it. The
        read never waits on a writer (WAL). Returns the number of entries adopted
        """
        with self._lock:
            missing_pages = [h for h in hashes if h not in self.pages and h not in self.pending_pages
                             and ("page", h) not in self.pending_deletes]
            missing_states = [h for h in hashes if h not in self.states and h not in self.pending_states
                              and ("state", h) not in self.pending_deletes]
        if not missing_pages and not missing_states:
            return 0
        if self._query_conn is None:
            # WAL readers do not wait on writers; the short timeout covers the rare exclusive moments (an index
            # being rebuilt or switched to WAL by another process), after which the next enqueue simply retries
            self._query_conn = sqlite3.connect(os.path.join(self.dir, "index.sqlite"), timeout = 1.0,
                                               check_same_thread = False)
        adopted = 0
        try:
            for table, missing in (("pages", missing_pages), ("states", missing_states)):
                for i in range(0, len(missing), 500):
                    chunk = missing[i:i + 500]
                    marks = ",".join("?" * len(chunk))
                    if table == "pages":
                        rows = self._query_conn.execute(
                            f"SELECT phash, prev_hash, size, last_access FROM pages WHERE phash IN ({marks})", chunk
                        ).fetchall()
                    else:
                        rows = self._query_conn.execute(
                            f"SELECT phash, size, last_access, position FROM states WHERE phash IN ({marks})", chunk
                        ).fetchall()
                    with self._lock:
                        for row in rows:
                            if table == "pages":
                                phash, prev_hash, size, last_access = row
                                if phash in self.pages or phash in self.pending_pages or \
                                        ("page", phash) in self.pending_deletes:
                                    continue
                                self.pages[phash] = {"prev_hash": prev_hash, "size": size, "last_access": last_access}
                                self.metrics["pages_adopted"] += 1
                            else:
                                phash, size, last_access, position = row
                                if phash in self.states or phash in self.pending_states or \
                                        ("state", phash) in self.pending_deletes:
                                    continue
                                self.states[phash] = {"size": size, "last_access": last_access, "position": position}
                                self.metrics["states_adopted"] += 1
                            self.total_size += size
                            adopted += 1
        except sqlite3.Error as e:
            # Another process may be rebuilding the index; the mirror is still valid, the next query retries
            logger.warning(f"Disk cache tier: index read failed ({e})")
            self._query_conn.close()
            self._query_conn = None
        return adopted


    def __len__(self):
        return len(self.pages)


    @property
    def page_file_size(self) -> int:
        """Size of one page file, as write_page reserves it"""
        return len(PAGE_MAGIC) + _HEADER.size + 256 + PAGE_SIZE * 8 + self.image_size


    def chain_prev(self, phash: bytes):
        """The hash of the page before phash, from VRAM, the CPU tier or the disk tier. None for a first page
        or for a page that is in no tier"""
        pt = self.pagetable
        page = pt.get_live_page(phash) if pt is not None else None
        if page is not None:
            return page.prev_hash
        e = self.cpu_tier.entries.get(phash)
        if e is not None:
            return e["prev_hash"]
        m = self.pages.get(phash)
        return m["prev_hash"] if m is not None else None


    # -- write path --------------------------------------------------------------------------------------------

    def _stamp(self) -> int:
        """Access stamp: wall-clock milliseconds, kept strictly increasing within the process so the eviction
        order stays a total order; comparable across directories (and processes) for the root-wide reclaim"""
        now = int(time.time() * 1000)
        self.access_serial = now if now > self.access_serial else self.access_serial + 1
        return self.access_serial

    def _touch(self, meta: dict, kind: str, phash: bytes):
        meta["last_access"] = self._stamp()
        self._enqueue(("touch", kind, phash, meta["last_access"]))


    def write_page(self, phash: bytes, prev_hash: bytes | None, tokens: torch.Tensor, slot: int, events: list,
                   persistable: bool = True):
        """
        Queue the page image in CPU-tier slot `slot` for writing (called by CPUPageCache.store once the
        device-to-host copies are enqueued; `events` are recorded after them, one per device). Returns True if
        queued, in which case the slot must stay untouched until the write completes (pending_pages).

        `persistable` is the page's CachePage.persistable: False when a multimodal placeholder id precedes the
        end of the page's chain. Placeholder ids are allocated per process, so after a restart a different
        image can take the same ids and so the same page hashes, and every text page hashed behind it would
        then serve K/V computed for the old image. Such pages stay in the in-process tiers only.
        """
        self.drain_ready_states()
        if phash in self.pages or phash in self.pending_pages or not self._can_write():
            return False
        if not persistable:
            self.metrics["skipped_mm"] += 1
            return False
        tokens_bytes = tokens.contiguous().numpy().tobytes()
        size = len(PAGE_MAGIC) + _HEADER.size + 256 + len(tokens_bytes) + self.image_size
        markers = None
        if self.tp_groups:
            # The ranks write straight into the file, so it has to exist before they are told; the dispatch
            # must come from this thread. Their chunks land asynchronously (rank worker threads), the
            # writer thread picks the file up once every rank's marker is there
            tmp = self._page_path(phash) + self._tmp_suffix
            try:
                data_offset = self._create_page_file(tmp, phash, prev_hash, tokens_bytes)
            except OSError as e:
                self._write_failed("page", None, e)
                return False
            markers = []
            for model, cache_ids, devices in self.tp_groups:
                model.tp_dispatch_all(mp_disk_write, (slot, tmp, data_offset))
                markers += [f"{tmp}.d{dev}" for dev in devices]
        with self._lock:
            if not self._make_room(size):
                if markers is not None:
                    self._remove_tmp(tmp)
                return False
            self.total_size += size         # reserved; corrected to the file size once written
            self.pending_pages.add(phash)
            self._enqueue(("page", phash, prev_hash, tokens_bytes, slot, events, size, markers))
        return True


    def _page_header(self, phash: bytes, prev_hash: bytes | None, crc: int | None = None) -> bytes:
        meta = {
            "phash": phash.hex(),
            "prev_hash": prev_hash.hex() if prev_hash is not None else None,
            "fingerprint": self.fingerprint,
            "image_size": self.image_size,
            "page_size": PAGE_SIZE,
        }
        if crc is not None:
            meta["crc32"] = crc
        return json.dumps(meta).encode()


    def _create_page_file(self, tmp: str, phash: bytes, prev_hash: bytes | None, tokens_bytes: bytes,
                          crc: int | None = None) -> int:
        """Write the header and tokens and size the file for the whole image; returns the image's offset"""
        header = self._page_header(phash, prev_hash, crc)
        os.makedirs(os.path.dirname(tmp), exist_ok = True)
        with open(tmp, "wb") as f:
            f.write(PAGE_MAGIC)
            f.write(_HEADER.pack(len(header), len(tokens_bytes)))
            f.write(header)
            f.write(tokens_bytes)
            data_offset = f.tell()
            f.truncate(data_offset + self.image_size)
        return data_offset


    def _sides(self, stashed: dict):
        """(top-level ints, {side: side dict}) of a stash: a PairedState stash has "target"/"draft" sides, a
        bare dict is one unnamed side"""
        if any(isinstance(stashed.get(k), dict) for k in ("target", "draft")):
            sides = {k: stashed[k] for k in ("target", "draft") if isinstance(stashed.get(k), dict)}
            top = {k: v for k, v in stashed.items() if k not in sides}
            return top, sides
        return {}, {"__root__": stashed}


    def _side_keymap(self, side: str):
        """
        {stash key -> name in the file} for a side's recurrent layers (identity when unknown, as in tests). The
        name is the module key, which is what the tensor-parallel ranks know their layers by. A layer that runs
        more than once in the forward pass has one state per instance under the same module, so the later
        instances carry their number
        """
        info = self.recurrent_sides.get(side)
        if info is None:
            return None
        _, cache = info
        return {
            k: l.module.key if k[1] == 0 else f"{l.module.key}#{k[1]}"
            for k, l in cache.get_all_recurrent_layers().items()
        }


    def _side_is_tp(self, side: str) -> bool:
        info = self.recurrent_sides.get(side)
        return info is not None and bool(getattr(info[0], "loaded_tp", False))


    def write_state(self, phash: bytes, stashed: dict, force: bool = False):
        """
        Queue a checkpoint stash for writing. Non-TP sides are serialized from the stash on the writer thread;
        a tensor-parallel side is described by its ranks (dispatch, main thread), the file is created here and
        the ranks write their pieces, the writer thread publishing the file once their markers are in. The
        stash's buffers (and rank handles) stay alive until then, so the caller routes their release through
        release_after_write. With force = True, the spacing test (min_state_distance) does not apply: the
        caller writes the last checkpoint of a chain (see Generator.flush_cache_to_disk).
        """
        self.drain_deferred_releases()      # main thread, and the moment the freed buffers are reused
        if phash in self.states or phash in self.pending_states or not self._can_write():
            return False
        if not force and not self._spaced(phash, stashed.get("position", 0)):
            self.metrics["state_candidates_dropped"] += 1
            return False
        top, sides = self._sides(stashed)
        size = stashed["checkpoint_size"] + 4096
        with self._lock:
            if not self._make_room(size):
                return False
            self.total_size += size
            self.pending_states[phash] = stashed
        try:
            layout = self._state_layout(phash, top, sides)
        except Exception as e:
            with self._lock:
                self.total_size -= size
                self._state_written(phash)
            self._write_failed("state", None, e)
            return False
        self._enqueue(("state", phash, stashed, size, layout))
        return True


    def _state_layout(self, phash: bytes, top: dict, sides: dict) -> dict:
        """
        Plan a checkpoint file: per side, the ints and per layer the structure and full-width tensors with
        their offsets in the image. Local sides are planned from the stash itself, TP sides from the ranks'
        descriptions (dispatched now, from the main thread); for TP sides the file is also created and the
        ranks' writes dispatched here, since neither may happen from the writer thread.
        """
        manifest = {"phash": phash.hex(), "fingerprint": self.fingerprint, "position": top.get("position", 0),
                    "top": {k: v for k, v in top.items() if not isinstance(v, (dict, list, tuple, torch.Tensor))},
                    "sides": {}}
        local_writes = []       # (offset, tensor) for the writer thread
        tp_writes = []          # (model, cache_id, handle, image_offset, layers)
        image_end = 0
        for side, d in sides.items():
            ints = {k: v for k, v in d.items() if isinstance(v, (int, float, str, bool)) and k != "tp_handle"}
            layers = {}
            if "tp_handle" in d:
                model, cache = self.recurrent_sides[side]
                descs = model.tp_worker_dispatch_wait_multi(
                    model.active_devices, mp_disk_state_describe, (id(cache), d["tp_handle"]))
                for desc in descs:
                    for layer in desc:
                        entry = layers.get(layer["key"])
                        shapes = []
                        for t in layer["tensors"]:
                            shape = list(t["shape"])
                            if t["split"] is not None:
                                shape[t["split"]["dim"]] = t["split"]["total"]
                            shapes.append(shape)
                        if entry is None:
                            layers[layer["key"]] = {
                                "struct": layer["struct"],
                                "tensors": [{"shape": sh, "dtype": t["dtype"]} for sh, t in zip(shapes, layer["tensors"])],
                            }
                        else:
                            assert [e["shape"] for e in entry["tensors"]] == shapes, \
                                f"ranks disagree on the checkpoint layout of {layer['key']}"
            else:
                keymap = self._side_keymap(side) or {}
                for k, v in d.items():
                    if k in ints:
                        continue
                    tensors = []
                    struct = pack_stash(v, tensors)
                    key = keymap.get(k, k if isinstance(k, str) else str(k))
                    assert key not in layers, f"two recurrent layers stash under the name {key}"
                    layers[key] = {
                        "struct": struct,
                        "tensors": [{"shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch.")} for t in tensors],
                        "_tensors": tensors,
                    }
            # Offsets, 64-byte aligned, one image for the side
            off = 0
            for entry in layers.values():
                for t in entry["tensors"]:
                    n = 1
                    for x in t["shape"]:
                        n *= x
                    t["nbytes"] = n * _itemsize(t["dtype"])
                    t["offset"] = off
                    off = _align(off + t["nbytes"], 64)
            image_offset = image_end
            image_end = _align(image_end + off, 256)
            for entry in layers.values():
                for t, tensor in zip(entry["tensors"], entry.pop("_tensors", [])):
                    local_writes.append((image_offset + t["offset"], tensor))
            manifest["sides"][side] = {"ints": ints, "image_offset": image_offset, "image_size": off, "layers": layers}
            if "tp_handle" in d:
                model, cache = self.recurrent_sides[side]
                tp_writes.append((model, id(cache), d["tp_handle"], image_offset, layers))
        header = json.dumps(manifest).encode()
        path = self._state_path(phash)
        tmp = path + self._tmp_suffix
        layout = {"header": header, "tmp": tmp, "path": path, "local": local_writes, "image_size": image_end, "markers": None}
        if tp_writes:
            data_offset = self._create_state_file(tmp, header, image_end)
            markers = []
            for model, cache_id, handle, image_offset, layers in tp_writes:
                model.tp_dispatch_all(mp_disk_state_write, (cache_id, handle, tmp, data_offset + image_offset, layers))
                markers += [f"{tmp}.d{dev}" for dev in model.active_devices]
            layout["markers"] = markers
            layout["data_offset"] = data_offset
        return layout


    def _create_state_file(self, tmp: str, header: bytes, image_size: int) -> int:
        os.makedirs(os.path.dirname(tmp), exist_ok = True)
        with open(tmp, "wb") as f:
            f.write(STATE_MAGIC)
            f.write(_HEADER.pack(len(header), 0))
            f.write(header)
            data_offset = f.tell()
            f.truncate(data_offset + image_size)
        return data_offset


    def note_state(self, phash: bytes, stashed: dict) -> bool:
        """
        Offer a checkpoint for persistence. Written right away if its anchor page is on disk or on its way
        there, else kept as a candidate until the page lands (or dropped if the checkpoint leaves RAM first).
        Returns True if written or kept.
        """
        self.drain_ready_states()
        if phash in self.states or phash in self.pending_states or not self._can_write():
            return False
        if phash in self.pages or phash in self.pending_pages:
            return self.write_state(phash, stashed)
        with self._lock:
            self.state_candidates[phash] = stashed
        return True


    def drain_ready_states(self):
        """Main thread: write the candidates whose anchor page the writer has published since the last call"""
        while True:
            with self._lock:
                if not self._ready_states:
                    return
                phash = self._ready_states.popleft()
                stashed = self.state_candidates.pop(phash, None)
            if stashed is not None:
                self.write_state(phash, stashed)


    def release_after_write(self, stashed: dict, release_fn):
        """Call release_fn(stashed) now, or once every queued write of this stash has completed. A candidate
        whose page has reached the disk (or is being written) is written first; one whose page has not is
        dropped, its page may still come later but the checkpoint will not"""
        with self._lock:
            cands = [k for k, v in self.state_candidates.items() if v is stashed]
            for k in cands:
                del self.state_candidates[k]
        for k in cands:
            if k in self.pages or k in self.pending_pages:
                self.write_state(k, stashed)
            else:
                self.metrics["state_candidates_dropped"] += 1
        with self._lock:
            pending = any(s is stashed for s in self.pending_states.values())
            if pending:
                self._deferred_release[id(stashed)] = (stashed, release_fn)
                return
        release_fn(stashed)


    def _spaced(self, phash: bytes, position: int) -> bool:
        """Whether a checkpoint at `position` anchored on page phash is at least min_state_distance past the
        nearest checkpoint below it on its chain (the root counting as position 0): the same test
        prune_states applies, so a checkpoint the prune would drop is not written in the first place"""
        if self.min_state_distance <= 0:
            return True
        with self._lock:
            h = self._prev_of(phash)
            steps = 0
            while h is not None and steps <= len(self.pages) + len(self.pending_pages):
                m = self.states.get(h)
                if m is not None:
                    return position - m["position"] >= self.min_state_distance
                if h in self.pending_states:
                    return position - self.pending_states[h].get("position", 0) >= self.min_state_distance
                h = self._prev_of(h)
                steps += 1
        return position >= self.min_state_distance


    def _prev_of(self, phash: bytes) -> bytes | None:
        """Lock held. The previous page of a page on disk or queued for it (a flush queues a whole chain at
        once, so the chain walks must see queued pages or the spacing test would take every candidate above
        them for a root), None for a root or a page in neither"""
        m = self.pages.get(phash)
        if m is not None:
            return m["prev_hash"]
        if phash in self.pending_pages:
            e = self.cpu_tier.entries.get(phash)
            if e is not None:
                return e["prev_hash"]
        return None


    def prune_states(self) -> int:
        """
        Drop the checkpoints no chain needs: orphans (anchor page not on disk) and, along every root-to-leaf
        chain of pages, those less than min_state_distance tokens past the previous kept checkpoint, the root
        counting as one at position 0. Walked from the root, the decision for a checkpoint depends only on
        the chain prefix below it, so every leaf through a shared prefix agrees on it and a branched cache
        prunes consistently; a resumed prompt then replays at most one interval. A checkpoint survives if any
        chain through it keeps it. Returns the number dropped.
        """
        with self._lock:
            if not self.states:
                return 0
            # Queued pages and checkpoints count as present (nothing queued is dropped here): the leaf a flush
            # has just queued, on pages it has just queued, then retires the previous leaf in this same prune
            # instead of lingering until the next one
            pages = dict(self.pages)
            for h in self.pending_pages:
                if h not in pages:
                    pages[h] = {"prev_hash": self._prev_of(h)}
            states = {h: m["position"] for h, m in self.states.items()}
            states.update({h: st.get("position", 0) for h, st in self.pending_states.items()})
            children = {h: [] for h in pages}
            for h, m in pages.items():
                ph = m["prev_hash"]
                if ph is not None and ph in children:
                    children[ph].append(h)
            leaves = [h for h, c in children.items() if not c]
            keep = set()
            for leaf in leaves:
                chain = []
                h = leaf
                while h is not None and len(chain) <= len(pages):
                    chain.append(h)
                    h = pages[h]["prev_hash"] if h in pages else None
                last_kept = 0
                deepest = None
                for h in reversed(chain):
                    pos = states.get(h)
                    if pos is None:
                        continue
                    deepest = h
                    if pos - last_kept >= self.min_state_distance:
                        keep.add(h)
                        last_kept = pos
                # Always keep the last checkpoint of the chain. A conversation continues from the end of its
                # chain, so this checkpoint is the resume point of the next request. Without it, the next
                # request processes up to min_state_distance tokens again
                if deepest is not None:
                    keep.add(deepest)
            drop = [h for h in states if h not in keep and h not in self.pending_states]
            for h in drop:
                self._drop("state", h)
            self.metrics["states_pruned"] += len(drop)
        return len(drop)


    def rekey_state(self, old: bytes, new: bytes, stashed: dict):
        """A deferred page's checkpoint moves to the page's final hash; on disk that is a fresh write under the
        new key (the old one, if it was written, is an orphan and goes with the next eviction pass)"""
        with self._lock:
            if old in self.state_candidates:
                self.state_candidates[new] = self.state_candidates.pop(old)
                return
            if old in self.pending_states:
                # Not written yet. The queued op holds a layout whose header and path carry the old hash, so
                # replace it: queue a new write under the new hash, then remove the old op. In this order, the
                # stash always has a pending write, so its buffers do not go back to the pool. A
                # tensor-parallel write is already dispatched to the ranks and cannot be replaced; it stays
                # under the old hash, which is then an orphan
                self.write_state(new, stashed)
                for i, op in enumerate(self._queue):
                    if op[0] == "state" and op[1] == old and op[4]["markers"] is None:
                        del self._queue[i]
                        self.total_size -= op[3]
                        self._state_written(old)
                        break
                return
        if old in self.states:
            with self._lock:
                self._drop("state", old)
        self.write_state(new, stashed)


    def _can_write(self) -> bool:
        """Main thread. Return False when no new write may start: closed, disabled, paused after a full disk,
        or free space below min_free (examined at most each 5 seconds)"""
        if self._closed or self.write_disabled:
            return False
        now = time.time()
        if now < self._space_pause_until:
            self.metrics["skipped_low_space"] = self.metrics.get("skipped_low_space", 0) + 1
            return False
        if now - self._space_checked > 5.0:
            self._space_checked = now
            try:
                usage = shutil.disk_usage(self.dir)
                self._space_ok = usage.free >= self.min_free
            except OSError:
                self._space_ok = True
        if not self._space_ok:
            self.metrics["skipped_low_space"] = self.metrics.get("skipped_low_space", 0) + 1
        return self._space_ok


    def _enqueue(self, op):
        with self._cv:
            self._queue.append(op)
            self._cv.notify()


    def _make_room(self, nbytes: int) -> bool:
        """
        Lock held by the caller (the writer thread inserts into the mirrors while this walks them). Make nbytes
        fit in this directory's share of the root. The least recently used entry of the whole root goes first:
        this directory's own next eviction candidate only when the sibling directories hold nothing used before
        it (or it is orphaned, so worth nothing), otherwise the writer thread reclaims from the siblings
        (_reclaim_siblings) and the share grows. While that reclaim is queued, the write goes through as long
        as the directory stays within _reclaim_slack of its share; past that, or when there is nothing left to
        take anywhere, the caller skips its write. Never blocks and never spins
        """
        older_than = None
        while self.total_size + nbytes > self.max_size:
            entry = self._peek_order()
            older_than = None if entry is None else self._entry_access(entry)
            if entry is not None and (entry[2] or self._sibling_oldest is None or
                                      self._sibling_oldest >= older_than):
                self._evict_one()
                continue
            if self._sibling_oldest is None:
                break
            # The siblings hold the least recently used entries: take from them instead
            if not self._reclaim_pending:
                self._reclaim_pending = True
                self._enqueue(("reclaim", nbytes, older_than))
            if self.total_size + nbytes <= self.max_size + self._reclaim_slack:
                return True
            break
        if self.total_size + nbytes <= self.max_size:
            return True
        self.metrics["skipped_budget"] = self.metrics.get("skipped_budget", 0) + 1
        if not self._reclaim_pending:
            self._reclaim_pending = True
            self._enqueue(("reclaim", nbytes, older_than))
        return False


    def _entry_access(self, entry) -> int:
        kind, phash, _ = entry
        return (self.pages if kind == "page" else self.states)[phash]["last_access"]


    def _peek_order(self):
        """The next live entry of the eviction order, (kind, phash, orphaned), or None when nothing is left;
        entries dropped since the order was built are skipped"""
        while True:
            if not self._order or self._order_pops >= self._order_rebuild:
                self._build_order()
                if not self._order:
                    return None
            entry = self._order[0]
            kind, phash, _ = entry
            if phash in (self.pages if kind == "page" else self.states):
                return entry
            self._order.popleft()
            self._order_pops += 1


    def _evict_one(self) -> bool:
        """Drop the next entry of the eviction order; False when nothing is left to drop"""
        entry = self._peek_order()
        if entry is None:
            return False
        self._order.popleft()
        self._order_pops += 1
        kind, phash, _ = entry
        self._drop(kind, phash)
        if kind == "page" and phash in self.states:
            self._drop("state", phash)
        self.metrics["evictions"] += 1
        return True


    def _drop(self, kind: str, phash: bytes):
        table = self.pages if kind == "page" else self.states
        meta = table.pop(phash)
        self.total_size -= meta["size"]
        self.pending_deletes.add((kind, phash))
        self._enqueue(("delete", kind, phash))


    def _rooted_elsewhere(self, h: bytes) -> bool:
        pt = self.pagetable
        if pt is not None and pt.get_live_page(h) is not None:
            return True
        return h in self.cpu_tier


    def _build_order(self):
        """
        Eviction order over the mirror: orphaned states (anchor page in no tier), orphaned page chains, then
        rooted trees least recently used root first, each pruned leaf-first. Same policy as the CPU tier, over
        last_access instead of the page table's serial.
        """
        pages = self.pages
        children = {h: [] for h in pages}
        roots, orphan_roots = [], []
        for h, m in pages.items():
            ph = m["prev_hash"]
            if ph is not None and ph in children:
                children[ph].append(h)
            elif ph is None or self._rooted_elsewhere(ph):
                roots.append(h)
            else:
                orphan_roots.append(h)

        # Entries are (kind, phash, orphaned): an orphaned entry cannot be restored, so it goes before anything
        # of a sibling directory (_make_room)
        order = []
        for h in self.states:
            if h not in pages and not self._rooted_elsewhere(h):
                order.append(("state", h, True))

        def prune(root, orphaned):
            remaining = {}
            heap = []
            stack = [root]
            while stack:
                h = stack.pop()
                n = len(children[h])
                remaining[h] = n
                if n == 0:
                    heapq.heappush(heap, (pages[h]["last_access"], h))
                stack.extend(children[h])
            while heap:
                _, h = heapq.heappop(heap)
                order.append(("page", h, orphaned))
                ph = pages[h]["prev_hash"]
                if ph is not None and ph in remaining:
                    remaining[ph] -= 1
                    if remaining[ph] == 0:
                        heapq.heappush(heap, (pages[ph]["last_access"], ph))

        access = lambda h: pages[h]["last_access"]
        for root in sorted(orphan_roots, key = access):
            prune(root, True)
        for root in sorted(roots, key = access):
            prune(root, False)
        # Checkpoints whose page is on disk went with their page above; those anchored on a page still in a
        # higher tier only (not on disk) are the last resort, least recently used first
        anchored = [h for h in self.states if h not in pages and self._rooted_elsewhere(h)]
        order += [("state", h, False) for h in sorted(anchored, key = lambda h: self.states[h]["last_access"])]
        self._order = deque(order)
        self._order_pops = 0


    # -- writer thread -----------------------------------------------------------------------------------------

    def _writer_loop(self):
        # Write-behind runs at background I/O (and CPU/memory) priority so it yields the disk to
        # foreground reads (streamed n-gram tables, cache restores) instead of colliding with decode;
        # EXL3_DISK_CACHE_BG_IO=0 keeps normal priority
        background = self._bg_io
        if background:
            _set_writer_bg_priority()
        conn = self._connect()
        try:
            while True:
                with self._cv:
                    while not self._queue and not self._tp_waits:
                        if self._report_base is not None:
                            # Unreported activity: wake up to write the summary when the activity stops.
                            # The write-behind of the generator queues pages each 2 seconds, so a shorter
                            # quiet time would give one line for each of its steps
                            if not self._cv.wait(timeout = 5.0):
                                self._report_activity()
                        else:
                            self._cv.wait()
                    if self._tp_waits and (not self._queue or self._queue[0][0] in ("flush", "stop")):
                        # Transfers the ranks are still doing: poll their markers, and hold a flush/stop
                        # behind them (they are what the flush is for)
                        self._cv.wait(timeout = 0.001)
                        self._poll_tp_waits(conn)
                        if self._tp_waits or not self._queue:
                            continue
                    op = self._queue.popleft()
                    want_background = self._bg_io and not self._urgent
                if want_background != background:
                    # The generator is blocked on a write: at background priority any other disk load on the
                    # machine (a download) would hold it for tens of seconds
                    _set_writer_bg_priority(want_background)
                    background = want_background
                kind = op[0]
                if kind in ("page", "state", "touch"):
                    self._note_activity()
                try:
                    if kind == "page":
                        self._do_write_page(conn, *op[1:])
                    elif kind == "state":
                        self._do_write_state(conn, *op[1:])
                    elif kind == "touch":
                        _, k, phash, serial = op
                        conn.execute(f"UPDATE {'pages' if k == 'page' else 'states'} SET last_access = ? WHERE phash = ?",
                                     (serial, phash))
                    elif kind == "delete":
                        _, k, phash = op
                        path = self._page_path(phash) if k == "page" else self._state_path(phash)
                        try:
                            os.remove(path)
                        except FileNotFoundError:
                            pass
                        conn.execute(f"DELETE FROM {'pages' if k == 'page' else 'states'} WHERE phash = ?", (phash,))
                        with self._lock:
                            self.pending_deletes.discard((k, phash))
                    elif kind == "reclaim":
                        try:
                            self._reclaim_siblings(*op[1:])
                        finally:
                            with self._lock:
                                self._reclaim_pending = False
                    elif kind == "refresh":
                        try:
                            self._refresh_share()
                        finally:
                            with self._lock:
                                self._refresh_pending = False
                    elif kind == "flush":
                        conn.commit()
                        self._touch_dir()
                        op[1].set()
                    elif kind == "stop":
                        conn.commit()
                        self._touch_dir()
                        self._report_activity()
                        op[1].set()
                        return
                except Exception as e:
                    self._write_failed(kind, op, e)
                else:
                    if kind in ("page", "state"):
                        self._consecutive_failures = 0
                with self._lock:
                    self._done_cv.notify_all()
                if not self._queue:
                    try:
                        conn.commit()
                    except sqlite3.Error as e:
                        self._write_failed("index commit", None, e)
                    if time.time() - self._last_touch > _TOUCH_INTERVAL:
                        # Shows other processes that this directory is in use (see _reclaim_root), and takes
                        # note of what they hold by now
                        self._touch_dir()
                        self._schedule_refresh()
        finally:
            conn.close()
            with self._lock:
                self._done_cv.notify_all()


    _REPORTED = ("page_writes", "page_write_bytes", "state_writes", "page_reads", "page_read_bytes", "state_reads")

    def _note_activity(self):
        """Writer thread. Start an activity summary, or write the current one if it is 10 seconds old"""
        now = time.time()
        self._activity_time = now
        if self._report_base is None:
            self._report_base = {k: self.metrics[k] for k in self._REPORTED}
            self._report_time = now
        elif now - self._report_time >= 10.0:
            self._report_activity(final = False)


    def _report_activity(self, final: bool = True):
        """Writer thread. Log what was written and read since the last summary"""
        base = self._report_base
        if base is None:
            return
        d = {k: self.metrics[k] - base[k] for k in self._REPORTED}
        now = time.time()
        self._report_base = None if final else {k: self.metrics[k] for k in self._REPORTED}
        self._report_time = now
        parts = []
        if d["page_writes"] or d["state_writes"]:
            parts.append(f"saved {d['page_writes']} pages ({d['page_writes'] * PAGE_SIZE} tokens) and "
                         f"{d['state_writes']} checkpoints, {d['page_write_bytes'] / 1024**2:.0f} MB of pages")
        if d["page_reads"] or d["state_reads"]:
            parts.append(f"restored {d['page_reads']} pages ({d['page_reads'] * PAGE_SIZE} tokens) and "
                         f"{d['state_reads']} checkpoints")
        if not parts:
            return
        logger.info(
            f"Disk cache tier: {'; '.join(parts)}{'' if final else ' (continues)'}. On disk: {len(self.pages)} "
            f"pages, {len(self.states)} checkpoints, {self.total_size / 1024**3:.1f} of "
            f"{self.max_size / 1024**3:.1f} GB"
        )


    def _write_failed(self, kind: str, op, e: Exception):
        """Writer thread. Undo the reservation of a failed page/state write and, on a disk-space error or a run
        of failures, stop writing for the rest of the session: the queue is drained of writes so slots and
        stash buffers are released, reads are unaffected"""
        self.metrics["write_errors"] += 1
        with self._lock:
            if op is not None and kind == "page":
                self.pending_pages.discard(op[1])
                self.total_size -= op[6]
                tmp = self._page_path(op[1]) + self._tmp_suffix
                self._remove_tmp(tmp)
                for model, cache_ids, devices in self.tp_groups:
                    for dev in devices:
                        self._remove_tmp(f"{tmp}.d{dev}")
                        self._remove_tmp(f"{tmp}.d{dev}.err")
            elif op is not None and kind == "state":
                self.total_size -= op[3]
                self._remove_tmp(self._state_path(op[1]) + self._tmp_suffix)
                self._state_written(op[1])
            out_of_space = isinstance(e, OSError) and e.errno in (errno.ENOSPC, errno.EDQUOT)
            if self.write_disabled:
                return
            if out_of_space:
                # Pause, do not stop: space comes back when files are removed. A full disk is not a fault of
                # the tier, so it does not count to the limit of consecutive failures
                if time.time() >= self._space_pause_until:
                    logger.warning(f"Disk cache tier: {kind} failed ({e}); writes paused for 60 seconds "
                          f"(restores from what is already on disk continue)")
                self._space_pause_until = time.time() + 60
                self._drop_queued_writes()
                return
            self._consecutive_failures += 1
            if self._consecutive_failures >= 3 or (isinstance(e, OSError) and e.errno == errno.EROFS):
                self.write_disabled = True
                reason = "read-only file system" if isinstance(e, OSError) and e.errno == errno.EROFS else \
                    f"{self._consecutive_failures} consecutive failures"
                logger.warning(f"Disk cache tier: {kind} failed ({e}); {reason}, writes disabled for the rest of this "
                      f"session (restores from what is already on disk continue)")
                self._drop_queued_writes()
            else:
                logger.warning(f"Disk cache tier: {kind} failed: {e}")


    def _drop_queued_writes(self):
        """Lock held. Remove the queued page and state writes. Their slots and stash buffers are then free"""
        kept = deque()
        for q in self._queue:
            if q[0] == "page":
                self.pending_pages.discard(q[1])
                self.total_size -= q[6]
            elif q[0] == "state":
                self.total_size -= q[3]
                self._state_written(q[1])
            else:
                kept.append(q)
        self._queue = kept
        self._done_cv.notify_all()


    def abort(self):
        """
        Stop all writes for the rest of the session. Call this after a generator error. After an error, the
        contents of the cache are not known to be correct, and the disk tier must not keep them for the next
        process. Queued writes are removed. Restores from the files on disk continue.
        """
        with self._lock:
            if not self.write_disabled:
                logger.warning("Disk cache tier: generator error, writes disabled for the rest of this session")
            self.write_disabled = True
            self.state_candidates.clear()
            self._drop_queued_writes()


    @staticmethod
    def _remove_tmp(path: str):
        try:
            os.remove(path)
        except OSError:
            pass


    def _do_write_page(self, conn, phash, prev_hash, tokens_bytes, slot, events, size, markers = None):
        for ev in events:
            ev.synchronize()
        path = self._page_path(phash)
        tmp = path + self._tmp_suffix
        slab = self.cpu_tier.slab_view(slot)
        if markers is None:
            # The full image is here, so the header can carry a checksum of the tokens and the image. The file
            # is published by rename after the write, so a killed process leaves only a temp file; but the file
            # gets its full size before the image is written, and a power loss between the rename and the data
            # writeback can leave a published file of the right size with zeros in place of data. The checksum
            # finds this on read. (Tensor-parallel pages are written in parts by the ranks and have no checksum.)
            crc = zlib.crc32(memoryview(slab.numpy()), zlib.crc32(tokens_bytes)) if slab is not None else None
            data_offset = self._create_page_file(tmp, phash, prev_hash, tokens_bytes, crc)
        else:
            data_offset = len(PAGE_MAGIC) + _HEADER.size + len(self._page_header(phash, prev_hash)) + len(tokens_bytes)
        if slab is not None:
            # This process's part of the image: the local slab, at the front
            with open(tmp, "r+b") as f:
                _write_bg(f, data_offset, slab.numpy(), self._bg_io)
        if markers is not None:
            # The ranks' chunks are still landing; finished by _poll_tp_waits
            self._tp_waits.append(("page", phash, markers, (prev_hash, size, tmp, path)))
            return
        self._publish_page(conn, phash, prev_hash, size, tmp, path)


    def _publish_page(self, conn, phash, prev_hash, size, tmp, path):
        os.replace(tmp, path)
        actual = os.path.getsize(path)
        with self._lock:
            self.pending_pages.discard(phash)
            stamp = self._stamp()
            old = self.pages.get(phash)
            if old is not None:
                # Never two entries' sizes for one file
                self.total_size -= old["size"]
            self.pages[phash] = {"prev_hash": prev_hash, "size": actual, "last_access": stamp}
            self.total_size += actual - size
            if phash in self.state_candidates:
                self._ready_states.append(phash)
        conn.execute("INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?)", (phash, prev_hash, actual, stamp))
        self.metrics["page_writes"] += 1
        self.metrics["page_write_bytes"] += actual


    def _poll_tp_waits(self, conn):
        """Writer thread. Finish the tensor-parallel transfers whose every rank marker has appeared"""
        still = []
        for wait in self._tp_waits:
            kind, phash, markers, payload = wait
            done = all(os.path.exists(m) or os.path.exists(m + ".err") for m in markers)
            if not done:
                still.append(wait)
                continue
            failed = any(os.path.exists(m + ".err") for m in markers)
            for m in markers:
                self._remove_tmp(m)
                self._remove_tmp(m + ".err")
            if kind == "page":
                prev_hash, size, tmp, path = payload
                if failed:
                    self._write_failed("page", ("page", phash, None, None, None, None, size), OSError("a rank failed to write its shard"))
                    continue
                try:
                    self._publish_page(conn, phash, prev_hash, size, tmp, path)
                except Exception as e:
                    self._write_failed("page", ("page", phash, None, None, None, None, size), e)
            elif kind == "state":
                tmp, path, size, position = payload
                if failed:
                    self._write_failed("state", ("state", phash, None, size), OSError("a rank failed to write its part"))
                    continue
                try:
                    self._publish_state(conn, phash, tmp, path, size, position)
                except Exception as e:
                    self._write_failed("state", ("state", phash, None, size), e)
            else:
                tokens, done_cb = payload
                with self._lock:
                    self._promotions -= 1
                if failed:
                    self._read_missed()
                    with self._lock:
                        if phash in self.pages:
                            self._drop("page", phash)
                    done_cb(None)
                elif tokens is None:
                    with self._lock:
                        if phash in self.pages:
                            self._drop("page", phash)
                    done_cb(None)
                else:
                    with self._lock:
                        if phash in self.pages:
                            self._touch(self.pages[phash], "page", phash)
                    self.metrics["page_reads"] += 1
                    self.metrics["page_read_bytes"] += self.image_size
                    done_cb(tokens)
        self._tp_waits = still


    def _do_write_state(self, conn, phash, stashed, size, layout):
        tmp, path = layout["tmp"], layout["path"]
        if layout["markers"] is None:
            data_offset = self._create_state_file(tmp, layout["header"], layout["image_size"])
        else:
            data_offset = layout["data_offset"]
        with open(tmp, "r+b") as f:
            for offset, tensor in layout["local"]:
                _write_bg(f, data_offset + offset, _raw(tensor), self._bg_io)
        if layout["markers"] is not None:
            self._tp_waits.append(("state", phash, layout["markers"], (tmp, path, size, stashed.get("position", 0))))
            return
        self._publish_state(conn, phash, tmp, path, size, stashed.get("position", 0))


    def _publish_state(self, conn, phash, tmp, path, size, position):
        os.replace(tmp, path)
        actual = os.path.getsize(path)
        with self._lock:
            stamp = self._stamp()
            old = self.states.get(phash)
            if old is not None:
                self.total_size -= old["size"]
            self.states[phash] = {"size": actual, "last_access": stamp, "position": position}
            self.total_size += actual - size
            self._state_written(phash)
        conn.execute("INSERT OR REPLACE INTO states VALUES (?, ?, ?, ?)", (phash, actual, stamp, position))
        self.metrics["state_writes"] += 1


    def _state_written(self, phash):
        """Lock held. Drop the pending reference and run a deferred release once nothing else is queued for
        the same stash"""
        stashed = self.pending_states.pop(phash, None)
        if stashed is None:
            return
        if any(s is stashed for s in self.pending_states.values()):
            return
        deferred = self._deferred_release.pop(id(stashed), None)
        if deferred is not None:
            # Writer thread. The release is the recurrent cache's own, and it dispatches on the
            # tensor-parallel command pipes to drop the ranks' copy of the stash; only the main
            # thread may touch those pipes, so park it for the main thread instead of running it here
            self._deferred_ready.append(deferred)


    def drain_deferred_releases(self):
        """Run the stash releases the writer thread parked (see _state_written). Call from the
        main thread; every release that was deferred still runs, just not from the writer."""
        while True:
            with self._lock:
                if not self._deferred_ready:
                    return
                stashed, release_fn = self._deferred_ready.popleft()
            release_fn(stashed)


    # -- read path ---------------------------------------------------------------------------------------------

    def _read_tokens(self, phash: bytes):
        """(header meta, token ids) of a page file, or None if missing or invalid (the entry is then dropped)"""
        path = self._page_path(phash)
        meta = self._read_page_header(path)
        try:
            if meta is None or meta["phash"] != phash:
                raise ValueError("bad header")
            with open(path, "rb") as f:
                f.seek(meta["data_offset"])
                raw = f.read(meta["tokens_len"])
            if len(raw) != meta["tokens_len"] or meta["tokens_len"] <= 0 or meta["tokens_len"] % 8 != 0:
                raise ValueError("short token read")
            tokens = torch.frombuffer(bytearray(raw), dtype = torch.long).clone()
            meta["image_offset"] = meta["data_offset"] + meta["tokens_len"]
            return meta, tokens
        except (OSError, ValueError):
            self._read_missed()
            with self._lock:
                if phash in self.pages:
                    self._drop("page", phash)
            return None


    def read_page_into(self, phash: bytes, slab: torch.Tensor | None) -> torch.Tensor | None:
        """Read this process's part of the page image for phash into `slab` (a CPU-tier slab view, None when
        there is no local part). Returns the page's token ids, or None if the file is missing or invalid (the
        entry is then dropped from the index)"""
        r = self._read_tokens(phash)
        if r is None:
            return None
        meta, tokens = r
        if slab is not None:
            try:
                with open(self._page_path(phash), "rb") as f:
                    f.seek(meta["image_offset"])
                    if f.readinto(memoryview(slab.numpy())) != self.local_bytes:
                        raise ValueError("short read")
                crc = meta.get("crc32")
                if crc is not None and zlib.crc32(memoryview(slab.numpy()), zlib.crc32(tokens.numpy().tobytes())) != crc:
                    raise ValueError("checksum mismatch")
            except (OSError, ValueError) as e:
                logger.warning(f"Disk cache tier: page {phash.hex()[:12]} unreadable ({e}), dropped")
                self._read_missed()
                with self._lock:
                    if phash in self.pages:
                        self._drop("page", phash)
                return None
        with self._lock:
            if phash in self.pages:
                self._touch(self.pages[phash], "page", phash)
        self.metrics["page_reads"] += 1
        self.metrics["page_read_bytes"] += self.image_size
        return tokens


    def read_state(self, phash: bytes) -> dict | None:
        """
        Load a checkpoint: local sides into pooled host buffers under the stash's own keys, tensor-parallel
        sides into the ranks' recurrent caches under fresh handles (dispatched and waited for here, on the
        main thread). None if not on disk or unreadable.
        """
        self.drain_deferred_releases()      # main thread; see _state_written
        with self._lock:
            if phash in self.pending_states:
                return self.pending_states[phash]
            if phash not in self.states:
                return None
        path = self._state_path(phash)
        meta = self._read_state_header(path)
        handles = []    # (model, cache_id, handle) created for TP sides, dropped again on failure
        try:
            if meta is None or meta["phash"] != phash.hex():
                raise ValueError("bad header")
            data_offset = meta["data_offset"]
            stashed = dict(meta["top"])
            sides_out = {}
            markers = []
            with open(path, "rb") as f:
                for side, info in meta["sides"].items():
                    d = dict(info["ints"])
                    if self._side_is_tp(side):
                        model, cache = self.recurrent_sides[side]
                        handle = new_checkpoint_handle()
                        handles.append((model, id(cache), handle))
                        model.tp_dispatch_all(mp_disk_state_read,
                                              (id(cache), handle, path, data_offset + info["image_offset"], info["layers"]))
                        markers += [f"{path}.d{dev}" for dev in model.active_devices]
                        d["tp_handle"] = handle
                    else:
                        keymap = self._side_keymap(side)
                        inverse = {v: k for k, v in keymap.items()} if keymap else {}
                        for key, entry in info["layers"].items():
                            tensors = []
                            for t in entry["tensors"]:
                                tensor = host_pool.take(t["shape"], getattr(torch, t["dtype"]))
                                f.seek(data_offset + info["image_offset"] + t["offset"])
                                if f.readinto(_raw(tensor)) != t["nbytes"]:
                                    raise ValueError("short read")
                                tensors.append(tensor)
                            d[inverse.get(key, key)] = unpack_stash(entry["struct"], tensors)
                        # A file that doesn't hold every layer of this cache can't be restored from
                        if keymap and not all(k in d for k in keymap):
                            host_pool.give(d)
                            raise ValueError("layers missing")
                    sides_out[side] = d
            if markers:
                deadline = time.time() + 120
                while not all(os.path.exists(m) or os.path.exists(m + ".err") for m in markers):
                    if time.time() > deadline:
                        raise TimeoutError("ranks did not finish reading the checkpoint")
                    time.sleep(0.0005)
                failed = any(os.path.exists(m + ".err") for m in markers)
                for m in markers:
                    self._remove_tmp(m)
                    self._remove_tmp(m + ".err")
                if failed:
                    raise ValueError("a rank failed to read its part")
            if "__root__" in sides_out:
                stashed.update(sides_out["__root__"])
            else:
                stashed.update(sides_out)
        except (OSError, ValueError, AttributeError, KeyError, TimeoutError) as e:
            from ..cache.recurrent import mp_cache_recurrent_del
            for model, cache_id, handle in handles:
                try:
                    model.tp_dispatch_all(mp_cache_recurrent_del, (cache_id, handle))
                except Exception:
                    pass
            logger.warning(f"Disk cache tier: checkpoint {phash.hex()[:12]} unreadable ({e}), dropped")
            with self._lock:
                if phash in self.states:
                    self._drop("state", phash)
            return None
        with self._lock:
            if phash in self.states:
                self._touch(self.states[phash], "state", phash)
        self.metrics["state_reads"] += 1
        return stashed


    def submit_promotion(self, phash: bytes, slot: int, done, wait_events: list = ()):
        """Read a page into CPU-tier slot `slot`: this process's part on the reader pool after the stream
        copies `wait_events` mark have completed, the ranks' parts by the ranks themselves; done(tokens or
        None) runs on a background thread when everything has landed"""
        with self._lock:
            self._promotions += 1
        slab = self.cpu_tier.slab_view(slot)
        if self.tp_groups:
            r = self._read_tokens(phash)
            if r is None:
                with self._lock:
                    self._promotions -= 1
                done(None)
                return
            meta, tokens = r
            path = self._page_path(phash)
            markers = []
            for model, cache_ids, devices in self.tp_groups:
                model.tp_dispatch_all(mp_disk_read, (slot, path, meta["image_offset"]))
                markers += [f"{path}.d{dev}" for dev in devices]
            if slab is not None:
                # The local part is read here, synchronously: small next to the ranks' shards, and the
                # ranks are already on their way
                for ev in wait_events:
                    ev.synchronize()
                if self.read_page_into(phash, slab) is None:
                    tokens = None
            with self._cv:
                self._tp_waits.append(("read", phash, markers, (tokens, done)))
                self._cv.notify()
            return
        def task():
            try:
                for ev in wait_events:
                    ev.synchronize()
                tokens = self.read_page_into(phash, slab)
            except Exception:
                tokens = None
            finally:
                with self._lock:
                    self._promotions -= 1
            done(tokens)
        self._readers.submit(task)


    def prefetch(self, hashes: list, serial: int):
        """Promote the pages of a coming allocation from disk into the CPU tier ahead of time, in prefix order,
        up to the in-flight bound; the allocation promotes synchronously whatever this did not reach. Pages
        another process wrote to the directory are adopted first, so they are promoted like any other"""
        self.adopt(hashes)
        pt = self.pagetable
        for h in hashes:
            if self._promotions >= self.max_promotions:
                break
            if h not in self.pages or h in self.cpu_tier:
                continue
            if pt is not None and pt.get_live_page(h) is not None:
                continue
            self.cpu_tier.begin_promote(h, serial)


    # -- lifecycle ---------------------------------------------------------------------------------------------

    def flush(self):
        """Block until every queued write has reached the disk and the index"""
        ev = threading.Event()
        self._enqueue(("flush", ev))
        ev.wait()


    def wait_page(self, phash: bytes):
        """
        Block until the queued write of one page is complete. The write moves to the front of the queue and the
        writer runs at normal priority meanwhile, so the caller doesn't wait for the rest of the backlog
        """
        if self.tp_groups:
            return self.flush()
        with self._lock:
            for i, op in enumerate(self._queue):
                if op[0] == "delete" and op[1] == "page" and op[2] == phash:
                    break       # the file this write replaces has to go first
                if op[0] == "page" and op[1] == phash:
                    del self._queue[i]
                    self._queue.appendleft(op)
                    break
            self._urgent += 1
            try:
                self._cv.notify()
                while phash in self.pending_pages and self._writer.is_alive():
                    self._done_cv.wait(timeout = 1.0)
            finally:
                self._urgent -= 1


    def wait_progress(self, timeout: float):
        """Block until the writer completes an operation, or for `timeout` seconds"""
        with self._lock:
            if self.pending_pages:
                self._done_cv.wait(timeout = timeout)


    def close(self):
        """Drain the writer and reader pools; the directory stays for the next process"""
        if self._closed:
            return
        self.drain_ready_states()
        with self._lock:
            cands = list(self.state_candidates.items())
            self.state_candidates.clear()
        for k, stashed in cands:
            if k in self.pages or k in self.pending_pages:
                self.write_state(k, stashed)
            else:
                self.metrics["state_candidates_dropped"] += 1
        self._closed = True
        self._retract_budget()
        if self._query_conn is not None:
            self._query_conn.close()
            self._query_conn = None
        self._readers.shutdown(wait = True)
        ev = threading.Event()
        self._enqueue(("stop", ev))     # held behind any rank transfer still in flight
        ev.wait()
        self._writer.join()
        self.drain_deferred_releases()
        for stashed, fn in list(self._deferred_release.values()):
            fn(stashed)
        self._deferred_release.clear()
        self.pending_states.clear()
