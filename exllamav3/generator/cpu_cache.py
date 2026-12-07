from __future__ import annotations
import heapq
import threading
import torch
from collections import deque
from ..constants import PAGE_SIZE
from ..util.pinned_arena import PinnedArena


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


class CPUPageCache:
    """
    Second-tier page cache in pinned system memory.

    Stores complete, hashed K/V pages evicted from the GPU page cache, keyed by the same chained page hash the
    PageTable uses. Each entry occupies one fixed-size slot holding the concatenated per-layer cache state of one
    page across all attached caches (main and draft cache, so restored pages remain valid for speculative
    decoding). Pages are pushed when PageTable.evict repurposes them and restored during allocation whenever a
    missing page hash is found here, replacing a prefill pass over the page with one host-to-device copy per
    layer tensor.

    All transfers are enqueued on each cache tensor's current stream. Pushes are therefore ordered before
    anything that could overwrite the dying page, restores are ordered before any kernel that could read the
    restored page, and slot recycling is race-free because a given byte range of a slot only ever moves over the
    stream of its fixed segment device.

    Eviction mirrors the GPU tier's policy: orphaned chains first, then whole trees, least recently used root
    first, pruned tail-first. A chain whose parent page is still live in the GPU page table counts as rooted.
    The order is consumed as a snapshot and rebuilt after at most max(64, max_slots/8) evictions, so recency
    updates between rebuilds are approximated.

    With a disk tier attached (DiskPageCache) every stored page is also queued for writing from its slot, and
    pages found on disk are promoted into a slot (asynchronously by the enqueue-time prefetch, synchronously by
    the allocation) and then restored as any other entry; fetch() waits on a promotion still in flight. A slot
    with a write or a read in flight is passed over by eviction.
    """

    def __init__(
        self,
        caches: list,
        max_size: int,
    ):
        """
        :param caches:
            List of Cache objects whose paged layers make up one page image, i.e. [cache] or
            [cache, draft_cache]. The model must be loaded (cache tensors allocated). Each cache names its
            own model, which is what the dispatch follows: in tensor-parallel mode the cache is sharded
            across worker processes and the main process holds no tensors to copy from, so this object keeps
            only the slot table and the eviction policy and every transfer is dispatched per rank. A slot
            index means the same page image on every rank, and the budget counts whole pages across all of
            them

        :param max_size:
            Capacity in bytes of pinned system memory, committed and locked up front as one arena (per rank
            in tensor-parallel mode), so the budget is what the tier occupies and a host that cannot hold it
            fails here rather than during generation
        """

        # A draft cache belongs to the draft model, with its own workers and its own view of which cache ids
        # exist, so caches are grouped by owning model and each group is dispatched separately. Grouping is by
        # identity rather than by id() so that a model whose object is recreated is never conflated with the
        # old one.
        tp_groups = {}
        local_caches = []
        for cache in caches:
            cache_model = getattr(cache, "model", None)
            if cache_model is not None and cache_model.loaded_tp:
                group = tp_groups.setdefault(id(cache_model), (cache_model, []))
                group[1].append(id(cache))
            else:
                local_caches.append(cache)

        self.tp_groups = list(tp_groups.values())
        self.tp = bool(self.tp_groups)

        # The two are not exclusive: a model can be TP while its MTP draft model, being one layer, is not, in
        # which case a slot has a local slab for the draft cache and per-rank buffers for the main one. Both
        # halves are keyed by the same slot index, so a page is stored and restored as one image either way.
        #
        # Segment table: one entry per paged local cache tensor. Every cache tensor is page-major, so one page
        # is the contiguous slice tensor[page_index]. TP caches have no entry here, since their tensors live in
        # the workers and the ranks hold the host buffers themselves.
        self.segments = []
        self._sysmem_layers = []
        offset = 0
        for cache in local_caches:
            for layer in cache.layers.values():
                if getattr(layer, "is_sysmem", False):
                    self._sysmem_layers.append(layer)
                for t in layer.get_archive_tensors():
                    if t is None:
                        continue
                    assert t.device.type in ("cuda", "cpu"), \
                        "Cannot build CPU page cache tier before the model (and its cache tensors) are loaded."
                    page_shape = tuple(t.shape[1:])
                    nbytes = t[0].numel() * t.element_size()
                    self.segments.append((t, offset, page_shape, t.dtype))
                    offset = _align(offset + nbytes, 256)

        # Size of this process's half of a slot, which is what a slab has to hold
        self.slab_size = _align(offset, 4096) if self.segments else 0

        tp_bytes = 0
        for cache_model, cache_ids in self.tp_groups:
            tp_bytes += cache_model.tp_cpu_cache_init(cache_ids)
        assert offset or tp_bytes, "No paged cache layers to attach CPU page cache tier to."

        # A whole page image, across every rank and this process, which is what the budget is spent in
        self.slot_size = _align(offset + tp_bytes, 4096)
        self.max_slots = int(max_size) // self.slot_size
        assert self.max_slots >= 2, \
            f"CPU page cache of {max_size} bytes is smaller than two pages ({self.slot_size} bytes per page)."

        for cache_model, cache_ids in self.tp_groups:
            cache_model.tp_cpu_cache_init(cache_ids, self.max_slots)

        self.pagetable = None
        self.disk_tier = None
        # Sysmem QSA layers archive host-side K/V, but their dirty hot pages flush D2H on the layer's own
        # device: include it, so the syncs after flush_page_to_cpu cover it even when every archived
        # tensor of that device is a host tensor
        devs = {t.device for t, _, _, _ in self.segments if t.device.type == "cuda"}
        devs |= {torch.device(layer.device) for layer in self._sysmem_layers
                 if getattr(layer, "device", None) is not None and torch.device(layer.device).type == "cuda"}
        self._devices = sorted(devs, key = str)

        # phash -> {slot, prev_hash, access_serial, tokens, pending (Event of a promotion in flight, else
        # None), failed (a promotion that found no readable file)}
        self.entries = {}
        self.slot_views = []
        self.free_slots = deque()
        # slot -> events recorded after the last stream copies into or out of its slab. Slab bytes otherwise only
        # move on the segment devices' streams, which orders them; a disk promotion writes the slab from a host
        # thread and has to wait for these first
        self.slot_events = {}
        # Slots handed out so far. In TP mode this is the only record the main process keeps of them, since the
        # buffers themselves belong to the ranks
        self.num_slots = 0

        # Eviction order snapshot
        self._order = deque()
        self._order_pops = 0
        self._order_rebuild = max(64, self.max_slots // 8)

        self.metrics = {
            "pushes": 0,        # pages copied to the tier on GPU eviction
            "dedup_hits": 0,    # pushes skipped because the page was already stored
            "restores": 0,      # pages copied back into the GPU cache at allocation
            "evictions": 0,     # tier entries dropped to make room
            "promotions": 0,    # pages brought in from the disk tier
            "promotion_failures": 0,
        }

        # This process's half of every slot: slot i is the slab_size bytes at i * slab_size. Each rank holds
        # the same for its own shard, so there is nothing to allocate here for a cache that is entirely TP.
        self.arena = None
        if self.segments:
            self.arena = PinnedArena(self.max_slots * self.slab_size, "CPU page cache")


    def attach(self, pagetable):
        self.pagetable = pagetable
        if self.disk_tier is not None:
            self.disk_tier.attach(pagetable)


    def attach_disk(self, disk_tier):
        self.disk_tier = disk_tier
        disk_tier.attach(self.pagetable)


    def slab_view(self, slot: int) -> torch.Tensor | None:
        """This process's slab of a slot as a flat uint8 tensor (pinned); None when every cache is
        tensor-parallel and the slabs live in the ranks"""
        if self.arena is None:
            return None
        base = slot * self.slab_size
        return self.arena.tensor[base : base + self.slab_size]


    def _busy(self, phash: bytes, e: dict) -> bool:
        """A slot whose contents are still being read from disk or written to it must not be recycled"""
        pending = e.get("pending")
        if pending is not None and not pending.is_set():
            return True
        return self.disk_tier is not None and phash in self.disk_tier.pending_pages


    def __contains__(self, phash: bytes):
        return phash in self.entries


    def __len__(self):
        return len(self.entries)


    def _make_views(self, slot: int):
        base = slot * self.slab_size
        views = []
        for t, offset, page_shape, dtype in self.segments:
            nbytes = t[0].numel() * t.element_size()
            views.append(self.arena.tensor[base + offset : base + offset + nbytes].view(dtype).view(page_shape))
        return views


    def _new_slot(self, protect: set | None):
        """
        Index of a slot to write into: a recycled one, a fresh one while the budget allows, or the eviction
        candidate. The index is the whole identity of a slot: it is the position of the slot's slab in this
        process's arena and in every rank's.
        """

        if self.free_slots:
            return self.free_slots.popleft()
        if self.num_slots >= self.max_slots:
            return self._evict_one(protect)

        if self.segments:
            self.slot_views.append(self._make_views(self.num_slots))

        self.num_slots += 1
        return self.num_slots - 1


    def _evict_one(self, protect: set | None):
        assert self.entries, "CPU page cache has no entries to evict (logic error)"
        # Entries claimed by the allocation in progress (a restore protects every page of the chain it is
        # bringing back, hundreds of pages on a long prompt) are passed over and requeued; they are only
        # taken once every entry has been deferred, i.e. everything is protected. A deferral does not count
        # as an order pop. Pops are consumed entries only, so one call walks past the whole protected run in
        # a single pass and reaches the first unprotected candidate
        deferred = 0
        while True:
            if not self._order or self._order_pops >= self._order_rebuild:
                self._build_order()
                deferred = 0
            h = self._order.popleft()
            e = self.entries.get(h)
            if e is not None and ((protect and h in protect) or self._busy(h, e)) and deferred < len(self.entries):
                self._order.append(h)
                deferred += 1
                continue
            self._order_pops += 1
            e = self.entries.pop(h, None)
            if e is not None:
                if self._busy(h, e):
                    # Everything is busy or protected and this slot's bytes are still in use: wait the
                    # transfer out rather than hand out a slot something is reading or writing
                    pending = e.get("pending")
                    if pending is not None:
                        pending.wait()
                    if self.disk_tier is not None and h in self.disk_tier.pending_pages:
                        self.disk_tier.flush()
                self.metrics["evictions"] += 1
                return e["slot"]


    def _build_order(self):
        """
        Snapshot of the eviction order over current entries; see class docstring.
        """
        entries = self.entries
        children = {h: [] for h in entries}
        roots = []
        orphan_roots = []
        pt = self.pagetable
        for h, e in entries.items():
            ph = e["prev_hash"]
            if ph is not None and ph in children:
                children[ph].append(h)
            elif ph is None or (pt is not None and pt.get_live_page(ph) is not None):
                roots.append(h)
            else:
                orphan_roots.append(h)

        order = []
        def prune(root):
            remaining = {}
            heap = []
            stack = [root]
            while stack:
                h = stack.pop()
                n = len(children[h])
                remaining[h] = n
                if n == 0:
                    e = entries[h]
                    heapq.heappush(heap, (e["access_serial"], e["slot"], h))
                stack.extend(children[h])
            while heap:
                _, _, h = heapq.heappop(heap)
                order.append(h)
                ph = entries[h]["prev_hash"]
                if ph is not None and ph in remaining:
                    remaining[ph] -= 1
                    if remaining[ph] == 0:
                        e = entries[ph]
                        heapq.heappush(heap, (e["access_serial"], e["slot"], ph))

        serial = lambda h: entries[h]["access_serial"]
        for root in sorted(orphan_roots, key = serial):
            prune(root)
        for root in sorted(roots, key = serial):
            prune(root)

        self._order = deque(order)
        self._order_pops = 0


    def store(self, page, serial: int, protect: set | None = None):
        """
        Copy a dying page's cache state into the tier (device-to-host, async on the current stream). Duplicate
        hashes only refresh the entry's recency.
        """
        e = self.entries.get(page.phash)
        if e is not None:
            e["access_serial"] = serial
            self.metrics["dedup_hits"] += 1
            return
        slot = self._new_slot(protect)
        if self._sysmem_layers:
            any_flushed = False
            for layer in self._sysmem_layers:
                if layer.flush_page_to_cpu(page.page_index, non_blocking = True):
                    any_flushed = True
            if any_flushed:
                for dev in self._devices:
                    torch.cuda.current_stream(dev).synchronize()
        for v, (t, _, _, _) in zip(self.slot_views[slot] if self.segments else (), self.segments):
            v.copy_(t[page.page_index], non_blocking = (t.device.type == "cuda"))
        if self.tp:
            # Each rank copies its own shard of the page
            for m, ids in self.tp_groups:
                m.tp_cpu_cache_store(ids, slot, page.page_index)
        tokens = page.sequence.clone()
        self.entries[page.phash] = {
            "slot": slot,
            "prev_hash": page.prev_hash,
            "access_serial": serial,
            "tokens": tokens,
            "pending": None,
        }
        self.metrics["pushes"] += 1
        if self.disk_tier is not None:
            events = self._copy_events()
            self.slot_events[slot] = events
            # Write-through: the writer waits for the copies above before it reads the slab
            self.disk_tier.write_page(page.phash, page.prev_hash, tokens, slot, events, page.persistable)


    def _copy_events(self) -> list:
        """Events recorded on the current stream of every device a slot's segments come from"""
        events = []
        for dev in self._devices:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(dev))
            events.append(ev)
        return events


    def begin_promote(self, phash: bytes, serial: int, protect: set | None = None) -> dict | None:
        """
        Start bringing a page from the disk tier into a slot: the entry exists from here on (so the hash is
        found by `in` and by the chain walks) with its promotion event pending until the read completes;
        fetch() waits on it. Returns the entry, or None if the page is not on disk.
        """
        e = self.entries.get(phash)
        if e is not None:
            return e
        disk = self.disk_tier
        if disk is None or not disk.has_page(phash):
            return None
        slot = self._new_slot(protect)
        e = {
            "slot": slot,
            "prev_hash": disk.page_prev_hash(phash),
            "access_serial": serial,
            "tokens": None,
            "pending": threading.Event(),
            "failed": False,
            "from_disk": True,
        }
        self.entries[phash] = e

        def done(tokens):
            if tokens is None:
                e["failed"] = True
            else:
                e["tokens"] = tokens
            e["pending"].set()

        # The slot's previous tenant may still have copies in flight on the streams (a restore of it enqueued
        # by an earlier allocation, or its own store); the reader waits for them before writing the slab
        disk.submit_promotion(phash, slot, done, self.slot_events.pop(slot, []))
        self.metrics["promotions"] += 1
        return e


    def promote(self, phash: bytes, serial: int, protect: set | None = None) -> dict | None:
        """Bring a page from the disk tier into a slot and wait for it; None if it is not on disk or the file
        turned out unreadable"""
        e = self.begin_promote(phash, serial, protect)
        if e is None:
            return None
        if e["pending"] is not None:
            e["pending"].wait()
        if e.get("failed"):
            self._drop_failed(phash, e)
            return None
        return e


    def _drop_failed(self, phash: bytes, e: dict):
        if self.entries.get(phash) is e:
            del self.entries[phash]
            self.free_slots.append(e["slot"])
        self.metrics["promotion_failures"] += 1


    def fetch(self, phash: bytes, page_index: int, serial: int) -> dict | None:
        """
        Copy a stored page back into the GPU cache at page_index (host-to-device, async on the current stream).
        The entry remains in the tier; the restored copy may well be evicted again before this one goes stale.
        Returns the entry so the caller can restore page metadata (token IDs), or None when the entry was a
        promotion from disk that failed (the page is then left to prefill).
        """
        e = self.entries[phash]
        pending = e.get("pending")
        if pending is not None:
            pending.wait()
            if e.get("failed"):
                self._drop_failed(phash, e)
                return None
        e["access_serial"] = serial
        if self._sysmem_layers:
            had_dirty = False
            for layer in self._sysmem_layers:
                if layer.invalidate_hot_page(page_index):
                    had_dirty = True
            if had_dirty:
                for dev in self._devices:
                    torch.cuda.current_stream(dev).synchronize()
        for v, (t, _, _, _) in zip(self.slot_views[e["slot"]] if self.segments else (), self.segments):
            t[page_index].copy_(v, non_blocking = (t.device.type == "cuda"))
        if self._sysmem_layers:
            for layer in self._sysmem_layers:
                layer.mark_restored_full_page(page_index)
        for m, ids in self.tp_groups:
            m.tp_cpu_cache_fetch(ids, e["slot"], page_index)
        if self.disk_tier is not None:
            self.slot_events[e["slot"]] = self._copy_events()
        self.metrics["restores"] += 1
        return e

    def close(self):
        """
        Drop the cache tensor references and return the pinned memory to the OS. Optional: the same happens
        when the tier is garbage collected, this just makes it deterministic.
        """
        self.slot_views = []
        if self.arena is not None:
            self.arena.close()
            self.arena = None
        self.segments = []
        self.entries = {}
        self.free_slots.clear()
        self.slot_events = {}
        self.num_slots = 0
        self.pagetable = None
        self.disk_tier = None
