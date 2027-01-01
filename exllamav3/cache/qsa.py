from __future__ import annotations
import os
from typing_extensions import override
import numpy as np
import torch
from .cache import CacheLayer, alloc_sysmem_views
from .fp16 import CacheLayer_fp16
from .quant import CacheLayer_quant
from ..constants import PAGE_SIZE

# Default VRAM block cache size (tokens) per offloaded QSA layer. Sized so single-job decode and
# speculative verification fit within half the pool while retaining blocks across consecutive steps;
# EXL3_QSA_HOT_TOKENS=0 disables the block cache (direct PCIe reads).
DEFAULT_HOT_TOKENS = 16384
MAX_AUTO_HOT_TOKENS = 65536


def _qsa_default_hot_tokens(attention, max_batch_size: int, max_history: int, max_num_tokens: int) -> int:
    env = os.environ.get("EXL3_QSA_HOT_TOKENS", "").strip()
    if env:
        req = max(0, int(env))
        cr = attention.qsa_indexer.compress_ratio
        return (min(req, max_num_tokens) // cr) * cr
    idx = attention.qsa_indexer
    cr = idx.compress_ratio
    if not hasattr(idx, "block_topk") or not hasattr(idx, "sparse_threshold"):
        return (min(DEFAULT_HOT_TOKENS, max_num_tokens) // cr) * cr
    from ..modules.attention_fn.bc_attn import MAX_QLEN, MAX_R, _qsa_kp_pool
    from ..modules.attention_fn.qsa_hot import step_entries
    from ..util.backend import DECODE_MAX_BSZ
    q_len = max(1, min(max_history + 1, MAX_QLEN))
    bsz = max(1, min(max_batch_size, DECODE_MAX_BSZ, MAX_R // q_len))
    kp = _qsa_kp_pool(idx.block_topk)
    thr = idx.sparse_threshold()
    min_entries = min(step_entries(1, 1, sparse, thr, kp, cr) for sparse in (False, True))
    if max_num_tokens < 2 * min_entries * cr:
        # Cache is too small for a hot pool to serve even a single-token step; read host directly
        return 0
    entries = max(step_entries(bsz, q_len, sparse, thr, kp, cr) for sparse in (False, True))
    desired = max(DEFAULT_HOT_TOKENS, -(-2 * entries * cr // 4096) * 4096)
    desired = min(desired, MAX_AUTO_HOT_TOKENS, max_num_tokens)
    return (desired // cr) * cr


class QSAHotCache:
    """
    VRAM block cache in front of a sysmem-offloaded QSA K/V cache layer.

    Host planes (mapped pinned memory) remain authoritative; every write goes to host memory. During
    graph-captured decode (BC_Attention), the attention kernels read K/V from this small VRAM pool of
    `num_slots` blocks (1 block = `compress_ratio` tokens) via a block-granular slot table rebuilt
    each step by qsa_hot.py. Consecutive decode steps and speculative verify rows share most selected
    blocks, avoiding repeated PCIe reads.

    Residency (all int32, VRAM):
      slot_of  (num_pages, PAGE_SIZE // block)  physical block -> slot (-1 if absent)
      owner    (num_slots,)                     slot -> physical block
      stamp    (num_slots,)                     epoch of last step using the slot
      claim    (num_pages * blocks_per_page,)   epoch of last step claiming the block
      state    (8,)                             [epoch (from 1), cursor, step misses, total misses,
                                                 total lookups, fill failures, -, -]
      misses   (num_slots,)                     this step's claimed physical blocks
    """

    def __init__(self, host_planes: list[torch.Tensor], num_slots: int, block: int):
        assert PAGE_SIZE % block == 0
        dev = host_planes[0].device
        num_pages = host_planes[0].shape[0]
        self.block = block
        self.blocks_per_page = PAGE_SIZE // block
        self.num_pages = num_pages
        self.num_slots = num_slots
        self.host = host_planes
        self.hot = [torch.zeros((num_slots, block, *p.shape[2:]), dtype = p.dtype, device = dev) for p in host_planes]
        self.slot_of = torch.full((num_pages, self.blocks_per_page), -1, dtype = torch.int32, device = dev)
        self.owner = torch.full((num_slots,), -1, dtype = torch.int32, device = dev)
        self.stamp = torch.zeros((num_slots,), dtype = torch.int32, device = dev)
        self.claim = torch.zeros((num_pages * self.blocks_per_page,), dtype = torch.int32, device = dev)
        self.state = torch.zeros((8,), dtype = torch.int32, device = dev)
        self.state[0] = 1
        self.misses = torch.zeros((num_slots,), dtype = torch.int32, device = dev)

    @staticmethod
    def vram_bytes(plane_specs: list[tuple[tuple, torch.dtype]], num_pages: int, num_slots: int, block: int) -> int:
        planes = sum(num_slots * block * int(np.prod(shape[2:])) * dtype.itemsize for shape, dtype in plane_specs)
        residency = 2 * num_pages * (PAGE_SIZE // block) * 4 + 3 * num_slots * 4 + 8 * 4
        return planes + residency

    def invalidate_range(self, block_table: torch.Tensor, seqlens: torch.Tensor, length: int):
        """Drop residency of every block overlapping [seqlens[b], seqlens[b] + length)."""
        if length <= 0:
            return
        dev = self.slot_of.device
        blk, bpp = self.block, self.blocks_per_page
        s = seqlens.to(device = dev, dtype = torch.long).view(-1)
        last = (s + length - 1) // blk
        j = torch.minimum(
            (s // blk).unsqueeze(1) + torch.arange(-(-length // blk) + 1, device = dev),
            last.unsqueeze(1),
        )
        bt = block_table.to(device = dev)[:s.shape[0]].long()
        pb = bt.gather(1, j // bpp) * bpp + j % bpp
        self.slot_of.view(-1).index_fill_(0, pb.flatten(), -1)

    def invalidate_pages(self, pages):
        """Drop residency of every block on the given physical page(s)."""
        self.slot_of[pages] = -1

    def reset(self):
        self.slot_of.fill_(-1)


class QSAPlanes:
    """
    Mixin adding the QSA indexer's side planes to a K/V cache layer: per-token RAW indexer keys
    (unnormed, unroped) and per-4-token-block POOLED keys (fp32 mean -> norm -> rope at block
    start, written once a block completes). PAGE_SIZE is a multiple of the compress ratio, so
    blocks never straddle pages and page sharing / copy-on-write / defrag carry the planes along
    with the KV they describe. The planes stay fp16 whatever the K/V storage is: they are the
    input to every block score, and 128 + 32 values per token is small next to the K/V.

    With sysmem=True, the large K/V tensors (and raw_k, which is only read once per 4-token block)
    live in a single mapped PinnedArena exposed as zero-copy CUDA views (pinned_cuda_view), leaving
    only the compact pooled plane and an optional small QSAHotCache block pool in VRAM.
    """

    @classmethod
    def can_sysmem(cls, attention) -> bool:
        return True

    @classmethod
    def default_hot_tokens(cls, attention, max_batch_size: int, max_history: int, max_num_tokens: int) -> int:
        return _qsa_default_hot_tokens(attention, max_batch_size, max_history, max_num_tokens)

    def _init_planes(
        self,
        attention,
        max_num_tokens: int,
        sysmem: bool = False,
        hot_tokens: int | None = None,
    ):
        idx = attention.qsa_indexer
        assert idx is not None
        self.index_head_dim = idx.head_dim
        self.compress_ratio = idx.compress_ratio
        assert PAGE_SIZE % self.compress_ratio == 0
        num_pages = max_num_tokens // PAGE_SIZE
        self.raw_k_shape = (num_pages, PAGE_SIZE, self.index_head_dim)
        self.pooled_shape = (num_pages, PAGE_SIZE // self.compress_ratio, self.index_head_dim)
        self.sysmem = bool(sysmem)
        if self.sysmem:
            if hot_tokens is None:
                hot_tokens = _qsa_default_hot_tokens(attention, 1, 0, max_num_tokens)
            hot_tokens = max(0, min(int(hot_tokens), max_num_tokens))
            hot_tokens = (hot_tokens // self.compress_ratio) * self.compress_ratio
            assert hot_tokens * attention.num_kv_heads * attention.head_dim < 2 ** 31, \
                f"hot_tokens must be below {2 ** 31 // (attention.num_kv_heads * attention.head_dim)} for this model"
            self.hot_tokens = hot_tokens
        else:
            self.hot_tokens = 0
        self._arena = None
        self._host_slices = []
        self.hot = None
        self.raw_k = None
        self.pooled = None

    @override
    def alloc(self, device: torch.device):
        self.free()
        try:
            if self.sysmem:
                specs = self._kv_sysmem_specs()
                if self.compress_ratio > 1:
                    specs = specs + [(self.raw_k_shape, torch.half)]
                self._arena, self._host_slices, views = alloc_sysmem_views(
                    specs, device, what = f"QSA sysmem KV cache (layer {getattr(self.attention, 'layer_idx', '?')})",
                )
                self.device = device
                if self.compress_ratio > 1:
                    kv_views = views[:-1]
                    self.raw_k = views[-1]
                else:
                    kv_views = views
                self._set_kv_sysmem_views(kv_views)
                if self.hot_tokens > 0 and kv_views:
                    self.hot = QSAHotCache(kv_views, self.hot_tokens // self.compress_ratio, self.compress_ratio)
                self.pooled = torch.zeros(self.pooled_shape, dtype = torch.half, device = device)
                if self.compress_ratio == 1:
                    self.raw_k = self.pooled
            else:
                super().alloc(device)
                self.pooled = torch.zeros(self.pooled_shape, dtype = torch.half, device = device)
                self.raw_k = self.pooled if self.compress_ratio == 1 else torch.zeros(
                    self.raw_k_shape, dtype = torch.half, device = device
                )
        except BaseException:
            self.free()
            raise

    @override
    def free(self):
        self.hot = None
        self.raw_k = None
        self.pooled = None
        super().free()
        self._host_slices = []
        if self._arena is not None:
            self._arena.close()
            self._arena = None

    @override
    def update_kv(self, cache_seqlens, block_table, k, v, length):
        super().update_kv(cache_seqlens, block_table, k, v, length)
        if self.hot is not None:
            self.hot.invalidate_range(block_table, cache_seqlens, length)

    @override
    def update_kv_direct(self, cache_seqlens, block_table, k, v, length):
        super().update_kv_direct(cache_seqlens, block_table, k, v, length)
        if self.hot is not None:
            self.hot.invalidate_range(block_table, cache_seqlens, length)

    @override
    def copy_page(self, source, from_page: int, to_page: int, num_tokens: int):
        super().copy_page(source, from_page, to_page, num_tokens)
        if self.raw_k is not self.pooled:
            self.raw_k[to_page, :num_tokens].copy_(source.raw_k[from_page, :num_tokens], non_blocking = True)
        nb = (num_tokens + self.compress_ratio - 1) // self.compress_ratio
        self.pooled[to_page, :nb].copy_(source.pooled[from_page, :nb], non_blocking = True)
        if self.hot is not None:
            self.hot.invalidate_pages(to_page)

    def pages_rewritten(self, pages = None):
        """Drop hot residency for pages rewritten outside BC_Attention (defrag, CPU-tier restore)."""
        if self.hot is not None:
            if pages is None:
                self.hot.reset()
            else:
                self.hot.invalidate_pages(pages)

    @override
    def copy_align(self) -> int:
        # raw_k is not archived, so a copied page can only be continued from a block boundary
        return self.compress_ratio

    @override
    def get_tensors(self):
        planes = [self.pooled] if self.raw_k is self.pooled else [self.raw_k, self.pooled]
        return super().get_tensors() + planes

    @override
    def get_archive_tensors(self):
        # Archived prefix pages are always full (PAGE_SIZE tokens, divisible by compress_ratio),
        # so every pooled block key on the page is already complete and raw_k is never read again.
        return super().get_tensors() + [self.pooled]

    @override
    def storage_size(self):
        pooled = int(np.prod(self.pooled_shape) * torch.half.itemsize)
        if self.sysmem:
            hot_vram = (
                QSAHotCache.vram_bytes(
                    self._kv_sysmem_specs(),
                    self.pooled_shape[0],
                    self.hot_tokens // self.compress_ratio,
                    self.compress_ratio,
                ) if self.hot_tokens > 0 and self._kv_sysmem_specs() else 0
            )
            return pooled + hot_vram
        raw = 0 if self.compress_ratio == 1 else int(np.prod(self.raw_k_shape) * torch.half.itemsize)
        return super().storage_size() + raw + pooled


class CacheLayer_qsa(QSAPlanes, CacheLayer_fp16):
    """fp16 KV cache layer with the QSA indexer planes."""

    def __init__(
        self,
        config,
        attention,
        cache_id: int,
        max_num_tokens: int,
        sysmem: bool = False,
        hot_tokens: int | None = None,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)
        self._init_planes(attention, max_num_tokens, sysmem = sysmem, hot_tokens = hot_tokens)

    def _kv_sysmem_specs(self):
        return [(self.shape, torch.half), (self.shape, torch.half)] if self.shape else []

    def _set_kv_sysmem_views(self, views):
        if views:
            self.k, self.v = views
        else:
            self.k = self.v = None

    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_qsa,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "sysmem": self.sysmem,
                "hot_tokens": self.hot_tokens,
            }
        }


class CacheLayer_qsa_quant(QSAPlanes, CacheLayer_quant):
    """Quantized KV cache layer (CacheLayer_quant packing, read online by the dense and the
    gathered sparse attention kernels) with the fp16 QSA indexer planes."""

    def __init__(
        self,
        config,
        attention,
        cache_id: int,
        max_num_tokens: int,
        k_bits: int,
        v_bits: int,
        compand_a: float = 0.0,
        sysmem: bool = False,
        hot_tokens: int | None = None,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens, k_bits, v_bits, compand_a)
        self._init_planes(attention, max_num_tokens, sysmem = sysmem, hot_tokens = hot_tokens)

    def _kv_sysmem_specs(self):
        if not self.shape:
            return []
        return [
            (self.qshape_k, torch.int),
            (self.qshape_v, torch.int),
            (self.qshape_s, torch.half),
            (self.qshape_s, torch.half),
        ]

    def _set_kv_sysmem_views(self, views):
        if views:
            self.qk, self.qv, self.sk, self.sv = views
        else:
            self.qk = self.qv = self.sk = self.sv = None

    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_qsa_quant,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "k_bits": self.k_bits,
                "v_bits": self.v_bits,
                "compand_a": self.compand_a,
                "sysmem": self.sysmem,
                "hot_tokens": self.hot_tokens,
            }
        }
