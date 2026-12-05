from __future__ import annotations
from typing_extensions import override
import os
import numpy as np
import torch
from .cache import CacheLayer
from .fp16 import CacheLayer_fp16
from .quant import CacheLayer_quant
from ..constants import PAGE_SIZE
from ..ext import exllamav3_ext as ext
from ..util.backend import ROCM


def _qsa_sysmem_enabled() -> bool:
    return (not ROCM) and os.environ.get("EXL3_QSA_KV_SYSMEM", "0") == "1"


def _qsa_hot_pages(total_pages: int) -> int:
    want = int(os.environ.get("EXL3_QSA_HOT_PAGES", "96"))
    return max(8, min(want, total_pages))


def _qsa_sink_pages(hot_pages: int) -> int:
    want = int(os.environ.get("EXL3_QSA_SINK_PAGES", "16"))
    return max(0, min(want, hot_pages // 4))


def _qsa_warm_budget() -> int:
    return max(0, int(os.environ.get("EXL3_QSA_WARM_BUDGET", "8")))


class QSAPlanes:
    """
    Mixin adding the QSA indexer's side planes to a K/V cache layer: per-token RAW indexer keys
    (unnormed, unroped) and per-4-token-block POOLED keys (fp32 mean -> norm -> rope at block
    start, written once a block completes). PAGE_SIZE is a multiple of the compress ratio, so
    blocks never straddle pages and page sharing / copy-on-write / defrag carry the planes along
    with the KV they describe. The planes stay fp16 whatever the K/V storage is: they are the
    input to every block score, and 128 + 32 values per token is small next to the K/V.
    """

    def _init_planes(self, attention, max_num_tokens: int):
        idx = attention.qsa_indexer
        assert idx is not None
        assert PAGE_SIZE % idx.compress_ratio == 0
        self.compress_ratio = idx.compress_ratio
        self.index_head_dim = idx.head_dim
        self.raw_k_shape = (
            (max_num_tokens // PAGE_SIZE, PAGE_SIZE, idx.head_dim)
            if attention else None
        )
        self.pooled_shape = (
            (max_num_tokens // PAGE_SIZE, PAGE_SIZE // idx.compress_ratio, idx.head_dim)
            if attention else None
        )
        self.raw_k = None
        self.pooled = None

    @override
    def alloc(self, device: torch.device):
        super().alloc(device)
        self.raw_k = torch.zeros(self.raw_k_shape, dtype = torch.half, device = device)
        self.pooled = torch.zeros(self.pooled_shape, dtype = torch.half, device = device)

    @override
    def free(self):
        self.raw_k = None
        self.pooled = None
        super().free()

    @override
    def get_tensors(self):
        return super().get_tensors() + [self.raw_k, self.pooled]

    @override
    def copy_page(self, source, from_page: int, to_page: int, num_tokens: int):
        super().copy_page(source, from_page, to_page, num_tokens)
        self.raw_k[to_page, :num_tokens].copy_(source.raw_k[from_page, :num_tokens], non_blocking = True)
        nb = (num_tokens + self.compress_ratio - 1) // self.compress_ratio
        self.pooled[to_page, :nb].copy_(source.pooled[from_page, :nb], non_blocking = True)

    @override
    def storage_size(self):
        planes = (np.prod(self.raw_k_shape) + np.prod(self.pooled_shape)) * torch.half.itemsize
        return int(super().storage_size() + planes)


class _QSASysmemMixin:
    """Tiered pinned-RAM KV cache with GPU write-back LRU hot-page pool, dual-anchor
    (sink + recent) residency, and bc_attn CUDA Graph support (seqlen 1..8).
    Works identically for both FP16 (CacheLayer_qsa) and Quantized (CacheLayer_qsa_quant)."""

    def _init_sysmem_state(self):
        self.is_sysmem = _qsa_sysmem_enabled()
        self.hot_pages = 0
        self.page_to_slot: dict[int, int] = {}
        self.slot_to_page: list[int] = []
        self.slot_dirty: list[bool] = []
        self.slot_tick: list[int] = []
        self._tick = 0
        self._map_version = 0
        self._cached_bt_key = None
        self._cached_bt_val = None
        self._kv_bt_gpu = None
        self._kv_bt_cpu = None
        self._kv_bt_state = None
        self._prefill_bt_gpu = None
        self._anchor_pages: set[int] = set()
        self._raw_k_tail_cpu = None
        self._raw_k_tail_block: list[int] = []
        self._page_written_end: list[int] = []

    def _alloc_sysmem_meta(self, total_pages: int, device: torch.device):
        self.hot_pages = _qsa_hot_pages(total_pages)
        self.page_to_slot = {}
        self.slot_to_page = [-1] * self.hot_pages
        self.slot_dirty = [False] * self.hot_pages
        self.slot_tick = [0] * self.hot_pages
        self._tick = 0
        self._map_version = 0
        self._cached_bt_key = None
        self._cached_bt_val = None
        self._kv_bt_gpu = torch.zeros((1, total_pages), dtype = torch.int32, device = device)
        self._kv_bt_cpu = torch.zeros(total_pages, dtype = torch.int32, pin_memory = True)
        self._kv_bt_state = None
        self._prefill_bt_gpu = None
        self._anchor_pages = set()
        self._raw_k_tail_cpu = torch.zeros(
            (total_pages, self.compress_ratio, self.index_head_dim),
            dtype = torch.half,
            device = "cpu",
        )
        self._raw_k_tail_block = [-1] * total_pages
        self._page_written_end = [0] * total_pages

    def _free_sysmem_meta(self):
        self.page_to_slot = {}
        self.slot_to_page = []
        self.slot_dirty = []
        self.slot_tick = []
        self._cached_bt_key = None
        self._cached_bt_val = None
        self._kv_bt_gpu = None
        self._kv_bt_cpu = None
        self._kv_bt_state = None
        self._prefill_bt_gpu = None
        self._anchor_pages = set()
        self._raw_k_tail_cpu = None
        self._raw_k_tail_block = []
        self._page_written_end = []

    def _save_raw_k_tail(self, slot: int, phys_page: int):
        if self._raw_k_tail_cpu is None or self.raw_k is None:
            return
        end_in_page = self._page_written_end[phys_page]
        cr = self.compress_ratio
        rem = end_in_page % cr
        if rem > 0:
            b_start = end_in_page - rem
            self._raw_k_tail_cpu[phys_page, :rem].copy_(self.raw_k[slot, b_start : end_in_page])
            self._raw_k_tail_block[phys_page] = b_start
        else:
            self._raw_k_tail_block[phys_page] = -1

    def _restore_raw_k_tail(self, phys_page: int, slot: int):
        if self._raw_k_tail_cpu is None or self.raw_k is None:
            return
        b_start = self._raw_k_tail_block[phys_page]
        if b_start >= 0:
            rem = self._page_written_end[phys_page] - b_start
            if rem > 0:
                self.raw_k[slot, b_start : b_start + rem].copy_(
                    self._raw_k_tail_cpu[phys_page, :rem], non_blocking = True
                )

    def _evict_slot(self, slot: int):
        old_p = self.slot_to_page[slot]
        if old_p >= 0:
            if self.slot_dirty[slot]:
                self._copy_slot_to_cpu(slot, old_p, non_blocking = True)
                self._save_raw_k_tail(slot, old_p)
                self.slot_dirty[slot] = False
            self.page_to_slot.pop(old_p, None)
            self.slot_to_page[slot] = -1
            self._map_version += 1

    def ensure_gpu_pages(
        self,
        phys_pages: list[int],
        load_from_cpu: bool = True,
        protect: set[int] | None = None,
    ) -> list[int]:
        self._tick += 1
        t = self._tick
        p2s = self.page_to_slot
        st = self.slot_tick
        slots: list[int] = []
        missed = False
        for p in phys_pages:
            s = p2s.get(p)
            if s is None:
                missed = True
                break
            st[s] = t
            slots.append(s)
        if not missed:
            return slots

        pinned = set(phys_pages)
        prot = protect if protect is not None else self._anchor_pages
        slots = []
        s2p = self.slot_to_page
        hp = self.hot_pages
        for p in phys_pages:
            s = p2s.get(p)
            if s is not None:
                st[s] = t
                slots.append(s)
                continue
            # Prefer 1:1 identity slot (slot == p) when p < hot_pages and current tenant is neither pinned nor protected
            vic = -1
            if p < hp and (s2p[p] < 0 or (s2p[p] not in pinned and s2p[p] not in prot)):
                vic = p
            else:
                # Pass 1: empty slot or non-anchor LRU slot
                best_tick = 1 << 62
                best_non_anchor = -1
                best_any_tick = 1 << 62
                best_any = -1
                for cand in range(hp):
                    cp = s2p[cand]
                    if cp < 0:
                        vic = cand
                        break
                    if cp in pinned:
                        continue
                    ct = st[cand]
                    if ct < best_any_tick:
                        best_any_tick = ct
                        best_any = cand
                    if cp not in prot and ct < best_tick:
                        best_tick = ct
                        best_non_anchor = cand
                if vic < 0:
                    vic = best_non_anchor if best_non_anchor >= 0 else best_any
            assert vic >= 0, f"Hot page pool ({hp}) smaller than working set ({len(pinned)})"
            self._evict_slot(vic)
            if load_from_cpu:
                self._copy_cpu_to_slot(p, vic, non_blocking = True)
                self._restore_raw_k_tail(p, vic)
            p2s[p] = vic
            s2p[vic] = p
            self.slot_dirty[vic] = False
            st[vic] = t
            self._map_version += 1
            slots.append(vic)
        return slots

    def _compute_anchor_pages(self, pages_list: list[int]) -> list[int]:
        n_pages = len(pages_list)
        if n_pages <= self.hot_pages:
            return [p for p in pages_list if p >= 0]
        k_sink = _qsa_sink_pages(self.hot_pages)
        k_recent = max(1, self.hot_pages - k_sink)
        out: list[int] = []
        seen: set[int] = set()
        for p in pages_list[:k_sink]:
            if p >= 0 and p not in seen:
                seen.add(p)
                out.append(p)
        for p in pages_list[n_pages - k_recent:]:
            if p >= 0 and p not in seen:
                seen.add(p)
                out.append(p)
        return out

    def prepare_bc_attn_sysmem(
        self,
        bt_cpu: torch.Tensor,
        cs_cpu: torch.Tensor,
        seqlen: int,
        is_sparse: bool = True,
    ) -> torch.Tensor | None:
        """Prepare remapped kv_block_table for native C++ bc_attn CUDA Graph at ANY context length (0..256K).
        Supports seqlen 1..8 (single decode AND MTP speculative verify).
        Maintains dual-anchor (sink + recent) hot pages in VRAM when context exceeds hot_pages."""
        if bt_cpu is None or cs_cpu is None or cs_cpu.shape[0] != 1 or seqlen < 1 or seqlen > 8:
            return None
        past = int(cs_cpu[0].item())
        total = past + seqlen
        n_pages = (total + PAGE_SIZE - 1) // PAGE_SIZE
        if not is_sparse and n_pages > self.hot_pages:
            return None
        pages_list = bt_cpu[0, :n_pages].tolist()
        w0 = past // PAGE_SIZE
        w1 = (total - 1) // PAGE_SIZE
        write_pages = [pages_list[wi] for wi in range(w0, w1 + 1)]
        if any(wp < 0 for wp in write_pages):
            return None

        p2s = self.page_to_slot
        if n_pages <= self.hot_pages:
            self._anchor_pages = set(p for p in pages_list if p >= 0)
            missing = [p for p in pages_list if p >= 0 and p not in p2s]
            if missing:
                self.ensure_gpu_pages(pages_list, load_from_cpu = True)
        else:
            anchors = self._compute_anchor_pages(pages_list)
            self._anchor_pages = set(anchors)
            prot = self._anchor_pages | set(write_pages)
            # Always guarantee write pages are GPU-resident immediately
            for i, wp in enumerate(write_pages):
                if wp not in p2s:
                    need_load = (past % PAGE_SIZE != 0) if i == 0 else False
                    self.ensure_gpu_pages([wp], load_from_cpu = need_load, protect = prot)
            # Smoothly warm missing sink/recent anchor pages (async DMA, bounded per step so zero stall)
            budget = _qsa_warm_budget()
            if budget > 0:
                warm_miss = [p for p in anchors if p not in p2s]
                if warm_miss:
                    # Prioritize sink pages + most recent pages first
                    take = warm_miss[:budget]
                    self.ensure_gpu_pages(take, load_from_cpu = True, protect = prot)

        self._tick += 1
        t = self._tick
        for wi, wp in zip(range(w0, w1 + 1), write_pages):
            ws = p2s[wp]
            self.slot_tick[ws] = t
            self.slot_dirty[ws] = True
            end_in_p = min(PAGE_SIZE, total - wi * PAGE_SIZE)
            if end_in_p > self._page_written_end[wp] or (wi == w0 and past % PAGE_SIZE == 0):
                self._page_written_end[wp] = end_in_p

        pages_tuple = tuple(pages_list)
        state = (self._map_version, n_pages, pages_tuple)
        if self._kv_bt_state != state:
            mapped = [p2s.get(p, -1 - p) for p in pages_list]
            self._kv_bt_cpu[:n_pages] = torch.tensor(mapped, dtype = torch.int32)
            self._kv_bt_gpu[0, :n_pages].copy_(self._kv_bt_cpu[:n_pages], non_blocking = True)
            self._kv_bt_state = state
        return self._kv_bt_gpu

    def prepare_write_pages_sysmem(self, bt_cpu: torch.Tensor, cs_cpu: torch.Tensor, seqlen: int) -> torch.Tensor:
        """Ensure all pages written by this step are GPU-hot (protecting the full write set)
        before update_planes runs, and return the remapped kv_block_table for raw_k & KV writes."""
        bsz = cs_cpu.shape[0]
        all_write: list[tuple[int, bool, int]] = []
        write_set: set[int] = set()
        for b in range(bsz):
            pos = int(cs_cpu[b].item())
            rem = seqlen
            cur = pos
            while rem > 0:
                p_idx = cur // PAGE_SIZE
                p_off = cur % PAGE_SIZE
                take = min(rem, PAGE_SIZE - p_off)
                phys_page = int(bt_cpu[b, p_idx].item())
                full_overwrite = (p_off == 0 and take == PAGE_SIZE)
                all_write.append((phys_page, full_overwrite, p_off + take))
                write_set.add(phys_page)
                cur += take
                rem -= take
        prot = self._anchor_pages | write_set
        p2s = self.page_to_slot
        self._tick += 1
        t = self._tick
        for phys_page, full_overwrite, end_in_p in all_write:
            s = p2s.get(phys_page)
            if s is None:
                s = self.ensure_gpu_pages([phys_page], load_from_cpu = not full_overwrite, protect = prot)[0]
            self.slot_tick[s] = t
            self.slot_dirty[s] = True
            if full_overwrite or end_in_p > self._page_written_end[phys_page]:
                self._page_written_end[phys_page] = end_in_p
        return self.build_kv_bt_sysmem(bt_cpu, cs_cpu, seqlen)

    def build_kv_bt_sysmem(self, bt_cpu: torch.Tensor, cs_cpu: torch.Tensor, seqlen: int) -> torch.Tensor:
        """Build (bsz, max_pages) int32 GPU block table mapping hot pages -> slot >= 0,
        cold pages -> (-1 - phys_page) < 0. Zero D2H sync, zero hot-pool thrashing."""
        bsz = cs_cpu.shape[0]
        max_total = int((cs_cpu + seqlen).max().item())
        max_pages = (max_total + PAGE_SIZE - 1) // PAGE_SIZE
        p2s = self.page_to_slot
        if bsz == 1:
            pages_list = bt_cpu[0, :max_pages].tolist()
            # Keep anchor set updated for future evictions
            if max_pages > self.hot_pages:
                self._anchor_pages = set(self._compute_anchor_pages(pages_list))
            pages_tuple = tuple(pages_list)
            state = (self._map_version, max_pages, pages_tuple)
            if self._kv_bt_state != state:
                mapped = [p2s.get(p, -1 - p) if p >= 0 else -1 for p in pages_list]
                self._kv_bt_cpu[:max_pages] = torch.tensor(mapped, dtype = torch.int32)
                self._kv_bt_gpu[0, :max_pages].copy_(self._kv_bt_cpu[:max_pages], non_blocking = True)
                self._kv_bt_state = state
            return self._kv_bt_gpu[:, :max_pages]

        bt_host = torch.full((bsz, max_pages), -1, dtype = torch.int32)
        for b in range(bsz):
            tot_b = int(cs_cpu[b].item()) + seqlen
            np_b = (tot_b + PAGE_SIZE - 1) // PAGE_SIZE
            pages_b = bt_cpu[b, :np_b].tolist()
            bt_host[b, :np_b] = torch.tensor([p2s.get(p, -1 - p) if p >= 0 else -1 for p in pages_b], dtype = torch.int32)
        return bt_host.to(self.device, non_blocking = True)

    def flush_page_to_cpu(self, phys_page: int, non_blocking: bool = False) -> bool:
        s = self.page_to_slot.get(phys_page)
        if s is not None and self.slot_dirty[s]:
            self._copy_slot_to_cpu(s, phys_page, non_blocking = non_blocking)
            self._save_raw_k_tail(s, phys_page)
            self.slot_dirty[s] = False
            return True
        return False

    def flush_all_dirty_to_cpu(self, non_blocking: bool = True) -> bool:
        any_flushed = False
        for s, p in enumerate(self.slot_to_page):
            if p >= 0 and self.slot_dirty[s]:
                self._copy_slot_to_cpu(s, p, non_blocking = non_blocking)
                self._save_raw_k_tail(s, p)
                self.slot_dirty[s] = False
                any_flushed = True
        return any_flushed

    def mark_restored_full_page(self, phys_page: int):
        if phys_page < len(self._page_written_end):
            self._page_written_end[phys_page] = PAGE_SIZE
            self._raw_k_tail_block[phys_page] = -1

    def clear_hot_slots_keep_tail(self):
        if self.page_to_slot:
            self.page_to_slot.clear()
            for i in range(len(self.slot_to_page)):
                self.slot_to_page[i] = -1
                self.slot_dirty[i] = False
            self._map_version += 1
            self._kv_bt_state = None
            self._cached_bt_key = None

    def rotate_sysmem_meta(self, all_rotations: list[int]):
        if self._raw_k_tail_cpu is None:
            return
        buf_t = torch.empty_like(self._raw_k_tail_cpu[0])
        buf_b = -1
        buf_e = 0
        tail = self._raw_k_tail_cpu
        tblk = self._raw_k_tail_block
        wend = self._page_written_end
        for ri in range(0, len(all_rotations), 2):
            r_dst = all_rotations[ri]
            r_src = all_rotations[ri + 1]
            if r_dst == -1:
                buf_t.copy_(tail[r_src])
                buf_b = tblk[r_src]
                buf_e = wend[r_src]
            elif r_src == -1:
                tail[r_dst].copy_(buf_t)
                tblk[r_dst] = buf_b
                wend[r_dst] = buf_e
            else:
                tail[r_dst].copy_(tail[r_src])
                tblk[r_dst] = tblk[r_src]
                wend[r_dst] = wend[r_src]

    def invalidate_hot_page(self, phys_page: int) -> bool:
        if phys_page < len(self._raw_k_tail_block):
            self._raw_k_tail_block[phys_page] = -1
            self._page_written_end[phys_page] = 0
        s = self.page_to_slot.get(phys_page)
        if s is not None:
            was_dirty = self.slot_dirty[s]
            self.slot_dirty[s] = False
            self.page_to_slot.pop(phys_page, None)
            self.slot_to_page[s] = -1
            self._map_version += 1
            return was_dirty
        return False

    def invalidate_all_hot_pages(self):
        if self.page_to_slot:
            self.page_to_slot.clear()
            for i in range(len(self.slot_to_page)):
                self.slot_to_page[i] = -1
                self.slot_dirty[i] = False
            self._map_version += 1
            self._kv_bt_state = None
            self._cached_bt_key = None
        for i in range(len(self._raw_k_tail_block)):
            self._raw_k_tail_block[i] = -1
            self._page_written_end[i] = 0

    def _copy_raw_k_tail_page(self, source, from_page: int, to_page: int, num_tokens: int):
        cr = self.compress_ratio
        rem = num_tokens % cr
        self._page_written_end[to_page] = num_tokens
        if rem == 0:
            self._raw_k_tail_block[to_page] = -1
            return
        b_start = num_tokens - rem
        if getattr(source, "is_sysmem", False):
            src_slot = source.page_to_slot.get(from_page)
            if src_slot is not None:
                self._raw_k_tail_cpu[to_page, :rem].copy_(source.raw_k[src_slot, b_start : num_tokens])
            else:
                self._raw_k_tail_cpu[to_page, :rem].copy_(source._raw_k_tail_cpu[from_page, :rem])
        else:
            self._raw_k_tail_cpu[to_page, :rem].copy_(source.raw_k[from_page, b_start : num_tokens])
        self._raw_k_tail_block[to_page] = b_start


class CacheLayer_qsa(_QSASysmemMixin, QSAPlanes, CacheLayer_fp16):
    def __init__(
        self,
        config,
        attention,
        cache_id: int,
        max_num_tokens: int
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)
        self._init_planes(attention, max_num_tokens)
        self._init_sysmem_state()
        self.gpu_k = None
        self.gpu_v = None

    def _copy_slot_to_cpu(self, slot: int, phys_page: int, non_blocking: bool = True):
        self.k[phys_page].copy_(self.gpu_k[slot], non_blocking = non_blocking)
        self.v[phys_page].copy_(self.gpu_v[slot], non_blocking = non_blocking)

    def _copy_cpu_to_slot(self, phys_page: int, slot: int, non_blocking: bool = True):
        self.gpu_k[slot].copy_(self.k[phys_page], non_blocking = non_blocking)
        self.gpu_v[slot].copy_(self.v[phys_page], non_blocking = non_blocking)

    @override
    def alloc(self, device: torch.device):
        self.is_sysmem = _qsa_sysmem_enabled()
        if not self.is_sysmem:
            super().alloc(device)
            return
        self.device = device
        if self.shape:
            total_pages = self.shape[0]
            self._alloc_sysmem_meta(total_pages, device)
            self.k = torch.zeros(self.shape, dtype = torch.half, device = "cpu", pin_memory = True)
            self.v = torch.zeros(self.shape, dtype = torch.half, device = "cpu", pin_memory = True)
            gpu_shape = (self.hot_pages,) + self.shape[1:]
            self.gpu_k = torch.zeros(gpu_shape, dtype = torch.half, device = device)
            self.gpu_v = torch.zeros(gpu_shape, dtype = torch.half, device = device)
        else:
            self.k = self.v = self.gpu_k = self.gpu_v = None
        self.raw_k_hot_shape = (self.hot_pages, PAGE_SIZE, self.index_head_dim)
        self.raw_k = torch.zeros(self.raw_k_hot_shape, dtype = torch.half, device = device)
        self.pooled = torch.zeros(self.pooled_shape, dtype = torch.half, device = device)

    @override
    def free(self):
        self.gpu_k = None
        self.gpu_v = None
        self._free_sysmem_meta()
        super().free()

    def write_kv_gpu_hot(self, cs_cpu: torch.Tensor, bt_cpu: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        bsz, seqlen = k.shape[:2]
        if bsz == 1 and seqlen == 1:
            pos = int(cs_cpu[0].item())
            p_idx = pos // PAGE_SIZE
            p_off = pos - p_idx * PAGE_SIZE
            phys_page = int(bt_cpu[0, p_idx].item())
            slot = self.page_to_slot.get(phys_page)
            if slot is None:
                slot = self.ensure_gpu_pages([phys_page], load_from_cpu = (p_off != 0))[0]
            else:
                self._tick += 1
                self.slot_tick[slot] = self._tick
            self.gpu_k[slot, p_off].copy_(k[0, 0], non_blocking = True)
            self.gpu_v[slot, p_off].copy_(v[0, 0], non_blocking = True)
            self.slot_dirty[slot] = True
            return

        for b in range(bsz):
            pos = int(cs_cpu[b].item())
            rem = seqlen
            src_off = 0
            while rem > 0:
                p_idx = pos // PAGE_SIZE
                p_off = pos % PAGE_SIZE
                take = min(rem, PAGE_SIZE - p_off)
                phys_page = int(bt_cpu[b, p_idx].item())
                full_overwrite = (p_off == 0 and take == PAGE_SIZE)
                slot = self.ensure_gpu_pages([phys_page], load_from_cpu = not full_overwrite)[0]
                self.gpu_k[slot, p_off : p_off + take].copy_(k[b, src_off : src_off + take], non_blocking = True)
                self.gpu_v[slot, p_off : p_off + take].copy_(v[b, src_off : src_off + take], non_blocking = True)
                self.slot_dirty[slot] = True
                pos += take
                src_off += take
                rem -= take

    @override
    def update_kv_direct(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        if not self.is_sysmem:
            super().update_kv_direct(cache_seqlens, block_table, k, v, length)
            return
        cs_cpu = cache_seqlens.detach().to("cpu") if cache_seqlens.device.type != "cpu" else cache_seqlens
        bt_cpu = block_table.detach().to("cpu") if block_table.device.type != "cpu" else block_table
        self.write_kv_gpu_hot(cs_cpu, bt_cpu, k, v)

    @override
    def copy_page(self, source, from_page: int, to_page: int, num_tokens: int):
        if not self.is_sysmem:
            super().copy_page(source, from_page, to_page, num_tokens)
            return
        if getattr(source, "is_sysmem", False):
            source.flush_page_to_cpu(from_page, non_blocking = False)
        self.invalidate_hot_page(to_page)
        self.k[to_page, :num_tokens].copy_(source.k[from_page, :num_tokens])
        self.v[to_page, :num_tokens].copy_(source.v[from_page, :num_tokens])
        self._copy_raw_k_tail_page(source, from_page, to_page, num_tokens)
        nb = (num_tokens + self.compress_ratio - 1) // self.compress_ratio
        self.pooled[to_page, :nb].copy_(source.pooled[from_page, :nb], non_blocking = True)

    @override
    def get_tensors(self):
        if not self.is_sysmem:
            return super().get_tensors()
        return CacheLayer_fp16.get_tensors(self) + [self.pooled]

    @override
    def storage_size(self):
        if not self.is_sysmem:
            return super().storage_size()
        raw_shape = getattr(self, "raw_k_hot_shape", None) or (
            _qsa_hot_pages(self.raw_k_shape[0]), PAGE_SIZE, self.index_head_dim
        )
        planes = (np.prod(raw_shape) + np.prod(self.pooled_shape)) * torch.half.itemsize
        hot_kv = (2 * (self.hot_pages or _qsa_hot_pages(self.shape[0])) * np.prod(self.shape[1:]) * torch.half.itemsize) if self.shape else 0
        return int(planes + hot_kv)

    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_qsa,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens
            }
        }


class CacheLayer_qsa_quant(_QSASysmemMixin, QSAPlanes, CacheLayer_quant):
    def __init__(
        self,
        config,
        attention,
        cache_id: int,
        max_num_tokens: int,
        k_bits: int,
        v_bits: int,
        compand_a: float = 0.0,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens, k_bits, v_bits, compand_a)
        self._init_planes(attention, max_num_tokens)
        self._init_sysmem_state()
        self.gpu_qk = None
        self.gpu_qv = None
        self.gpu_sk = None
        self.gpu_sv = None

    def _copy_slot_to_cpu(self, slot: int, phys_page: int, non_blocking: bool = True):
        self.qk[phys_page].copy_(self.gpu_qk[slot], non_blocking = non_blocking)
        self.qv[phys_page].copy_(self.gpu_qv[slot], non_blocking = non_blocking)
        self.sk[phys_page].copy_(self.gpu_sk[slot], non_blocking = non_blocking)
        self.sv[phys_page].copy_(self.gpu_sv[slot], non_blocking = non_blocking)

    def _copy_cpu_to_slot(self, phys_page: int, slot: int, non_blocking: bool = True):
        self.gpu_qk[slot].copy_(self.qk[phys_page], non_blocking = non_blocking)
        self.gpu_qv[slot].copy_(self.qv[phys_page], non_blocking = non_blocking)
        self.gpu_sk[slot].copy_(self.sk[phys_page], non_blocking = non_blocking)
        self.gpu_sv[slot].copy_(self.sv[phys_page], non_blocking = non_blocking)

    @override
    def alloc(self, device: torch.device):
        self.is_sysmem = _qsa_sysmem_enabled()
        if not self.is_sysmem:
            super().alloc(device)
            return
        self.device = device
        if self.shape:
            total_pages = self.shape[0]
            self._alloc_sysmem_meta(total_pages, device)
            self.qk = torch.zeros(self.qshape_k, dtype = torch.int, device = "cpu", pin_memory = True)
            self.qv = torch.zeros(self.qshape_v, dtype = torch.int, device = "cpu", pin_memory = True)
            self.sk = torch.zeros(self.qshape_s, dtype = torch.half, device = "cpu", pin_memory = True)
            self.sv = torch.zeros(self.qshape_s, dtype = torch.half, device = "cpu", pin_memory = True)
            self.gpu_qk = torch.zeros((self.hot_pages,) + self.qshape_k[1:], dtype = torch.int, device = device)
            self.gpu_qv = torch.zeros((self.hot_pages,) + self.qshape_v[1:], dtype = torch.int, device = device)
            self.gpu_sk = torch.zeros((self.hot_pages,) + self.qshape_s[1:], dtype = torch.half, device = device)
            self.gpu_sv = torch.zeros((self.hot_pages,) + self.qshape_s[1:], dtype = torch.half, device = device)
        else:
            self.qk = self.qv = self.sk = self.sv = None
            self.gpu_qk = self.gpu_qv = self.gpu_sk = self.gpu_sv = None
        self.raw_k_hot_shape = (self.hot_pages, PAGE_SIZE, self.index_head_dim)
        self.raw_k = torch.zeros(self.raw_k_hot_shape, dtype = torch.half, device = device)
        self.pooled = torch.zeros(self.pooled_shape, dtype = torch.half, device = device)

    @override
    def free(self):
        self.gpu_qk = self.gpu_qv = self.gpu_sk = self.gpu_sv = None
        self._free_sysmem_meta()
        super().free()

    def write_kv_gpu_hot(self, cs_cpu: torch.Tensor, bt_cpu: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        bsz, seqlen = k.shape[:2]
        # Ensure all touched write pages are GPU-resident, then quantize directly into gpu_qk/qv/sk/sv!
        max_w_pages = 0
        for b in range(bsz):
            pos = int(cs_cpu[b].item())
            w0 = pos // PAGE_SIZE
            w1 = (pos + seqlen - 1) // PAGE_SIZE
            max_w_pages = max(max_w_pages, w1 + 1)
            rem = seqlen
            cur_pos = pos
            while rem > 0:
                p_idx = cur_pos // PAGE_SIZE
                p_off = cur_pos % PAGE_SIZE
                take = min(rem, PAGE_SIZE - p_off)
                phys_page = int(bt_cpu[b, p_idx].item())
                full_overwrite = (p_off == 0 and take == PAGE_SIZE)
                slot = self.ensure_gpu_pages([phys_page], load_from_cpu = not full_overwrite)[0]
                self.slot_dirty[slot] = True
                cur_pos += take
                rem -= take

        slot_bt = torch.zeros((bsz, max_w_pages), dtype = torch.int32)
        p2s = self.page_to_slot
        for b in range(bsz):
            pos = int(cs_cpu[b].item())
            w0 = pos // PAGE_SIZE
            w1 = (pos + seqlen - 1) // PAGE_SIZE
            for wi in range(w0, w1 + 1):
                slot_bt[b, wi] = p2s[int(bt_cpu[b, wi].item())]

        ext.quant_cache_paged(
            k.contiguous(), self.gpu_qk, self.gpu_sk,
            v.contiguous(), self.gpu_qv, self.gpu_sv,
            cs_cpu.to(device = self.device, dtype = torch.int32, non_blocking = True),
            slot_bt.to(device = self.device, non_blocking = True),
            PAGE_SIZE,
            seqlen,
            self.compand_a,
            True,
        )

    @override
    def update_kv_direct(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        if not self.is_sysmem:
            super().update_kv_direct(cache_seqlens, block_table, k, v, length)
            return
        cs_cpu = cache_seqlens.detach().to("cpu") if cache_seqlens.device.type != "cpu" else cache_seqlens
        bt_cpu = block_table.detach().to("cpu") if block_table.device.type != "cpu" else block_table
        self.write_kv_gpu_hot(cs_cpu, bt_cpu, k, v)

    @override
    def copy_page(self, source, from_page: int, to_page: int, num_tokens: int):
        if not self.is_sysmem:
            super().copy_page(source, from_page, to_page, num_tokens)
            return
        if getattr(source, "is_sysmem", False):
            source.flush_page_to_cpu(from_page, non_blocking = False)
        self.invalidate_hot_page(to_page)
        self.qk[to_page, :num_tokens, :].copy_(source.qk[from_page, :num_tokens, :])
        self.qv[to_page, :num_tokens, :].copy_(source.qv[from_page, :num_tokens, :])
        self.sk[to_page, :num_tokens, :].copy_(source.sk[from_page, :num_tokens, :])
        self.sv[to_page, :num_tokens, :].copy_(source.sv[from_page, :num_tokens, :])
        self._copy_raw_k_tail_page(source, from_page, to_page, num_tokens)
        nb = (num_tokens + self.compress_ratio - 1) // self.compress_ratio
        self.pooled[to_page, :nb].copy_(source.pooled[from_page, :nb], non_blocking = True)

    @override
    def get_tensors(self):
        if not self.is_sysmem:
            return super().get_tensors()
        return CacheLayer_quant.get_tensors(self) + [self.pooled]

    @override
    def storage_size(self):
        if not self.is_sysmem:
            return super().storage_size()
        raw_shape = getattr(self, "raw_k_hot_shape", None) or (
            _qsa_hot_pages(self.raw_k_shape[0]), PAGE_SIZE, self.index_head_dim
        )
        planes = (np.prod(raw_shape) + np.prod(self.pooled_shape)) * torch.half.itemsize
        if not self.shape:
            return int(planes)
        hp = self.hot_pages or _qsa_hot_pages(self.shape[0])
        hot_qk = hp * np.prod(self.qshape_k[1:]) * torch.int.itemsize
        hot_qv = hp * np.prod(self.qshape_v[1:]) * torch.int.itemsize
        hot_s = 2 * hp * np.prod(self.qshape_s[1:]) * torch.half.itemsize
        return int(planes + hot_qk + hot_qv + hot_s)

    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_qsa_quant,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "k_bits": self.k_bits,
                "v_bits": self.v_bits,
            }
        }
