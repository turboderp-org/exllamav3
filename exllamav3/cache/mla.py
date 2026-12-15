from __future__ import annotations
import math
from typing_extensions import override
import torch
from ..constants import PAGE_SIZE
from .cache import CacheLayer, alloc_sysmem_views
from .recurrent import host_copy, new_checkpoint_handle, mp_cache_recurrent_stash, mp_cache_recurrent_unstash
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..modules import MLAttention
    from ..model import Config
    from .cache import Cache
import numpy as np


def _alloc_mla_sysmem(layer, latent_specs: list, device: torch.device) -> list[torch.Tensor]:
    """Allocate latent tensors and optional rope/raw-indexer planes in one PinnedArena, keeping
    k_pool (or k_idx when kpool == 0) in VRAM."""
    has_rope = math.prod(layer.shape_r) > 0
    specs = list(latent_specs)
    if has_rope:
        specs.append((layer.shape_r, torch.half))
    if layer.kpool and layer.shape_i:
        specs.append((layer.shape_i, torch.half))
    layer._arena, layer._host_slices, views = alloc_sysmem_views(
        specs, device,
        what = f"MLA sysmem KV cache (layer {getattr(layer.attention, 'layer_idx', '?')})",
    )
    latents = views[: len(latent_specs)]
    idx = len(latent_specs)
    layer.v = views[idx] if has_rope else torch.zeros(layer.shape_r, dtype = torch.half, device = device)
    idx += int(has_rope)
    if layer.kpool and layer.shape_i:
        layer.k_idx = views[idx]
    else:
        layer.k_idx = torch.zeros(layer.shape_i, dtype = torch.half, device = device) if layer.shape_i else None
    layer.k_pool = torch.zeros(layer.shape_p, dtype = torch.half, device = device) if layer.shape_p else None
    return latents


def _mla_sysmem_storage_size(layer) -> int:
    if layer.kpool and layer.shape_p:
        return int(np.prod(layer.shape_p) * torch.half.itemsize)
    if layer.shape_i:
        return int(np.prod(layer.shape_i) * torch.half.itemsize)
    return 0


class CacheLayer_MLA_fp16(CacheLayer):
    """
    Cache layer for multi-head latent attention.

    MLA is MQA over a compressed latent, so instead of per-head K and V this stores one latent
    vector and one shared RoPE key per token:

        k -> ckv  (pages, PAGE_SIZE, 1, kv_lora_rank)
        v -> kpe  (pages, PAGE_SIZE, 1, qk_rope_head_dim)

    The two tensors occupy the regular k/v slots, so paging, page copying, storage accounting and
    TP export all work unchanged; only the widths differ, and the latent doubles as both K and V
    inside the attention kernel.

    For a 128-head model this is 1152 bytes per token per layer against 81920 for the same model's
    expanded K/V, which is the entire reason to run attention in absorbed form.

    With sysmem=True on a sparse indexed MLA layer (`indexer_mode is not None`), the large `k`/`v`
    tensors (plus `k_idx` when `kpool > 0`) live in a single mapped PinnedArena exposed as zero-copy
    CUDA views (`pinned_cuda_view`), keeping only `k_pool` (or `k_idx` when `kpool == 0`) in VRAM.
    """

    @classmethod
    def can_sysmem(cls, attention) -> bool:
        return getattr(attention, "indexer_mode", None) is not None

    def __init__(
        self,
        config: Config | None,
        attention: MLAttention,
        cache_id: int,
        max_num_tokens: int,
        sysmem: bool = False,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)

        assert max_num_tokens % PAGE_SIZE == 0, \
            f"max_num_tokens must be a multiple of {PAGE_SIZE}."

        if attention:
            pages = max_num_tokens // PAGE_SIZE
            self.kv_lora_rank = attention.kv_lora_rank
            self.qk_rope_head_dim = attention.qk_rope_head_dim
            self.shape_c = (pages, PAGE_SIZE, 1, self.kv_lora_rank)
            self.shape_r = (pages, PAGE_SIZE, 1, self.qk_rope_head_dim)
            # DSA-on-MLA layers with their own lightning indexer (GLM-5.2 "full" layers) keep a
            # per-token indexer-key plane alongside the latent
            idx_dim = getattr(attention, "idx_plane_dim", None)
            self.shape_i = (pages, PAGE_SIZE, idx_dim) if idx_dim else None
            # K-pool indexer compression (GLM5.3): a pooled-key plane maintained
            # incrementally, one entry per kpool consecutive tokens (pools never straddle
            # pages since PAGE_SIZE % kpool == 0)
            kpool = getattr(attention, "index_kpool", 0)
            self.kpool = kpool if (idx_dim and kpool) else 0
            self.shape_p = (pages, PAGE_SIZE // kpool, attention.index_head_dim) \
                if self.kpool else None
        else:
            self.kv_lora_rank = None
            self.qk_rope_head_dim = None
            self.shape_c = None
            self.shape_r = None
            self.shape_i = None
            self.kpool = 0
            self.shape_p = None

        self.sysmem = bool(sysmem) and attention is not None and self.can_sysmem(attention)
        self._arena = None
        self._host_slices = []
        self.k = None      # latent, (pages, PAGE_SIZE, 1, kv_lora_rank)
        self.v = None      # rope key, (pages, PAGE_SIZE, 1, qk_rope_head_dim)
        self.k_idx = None  # indexer keys, (pages, PAGE_SIZE, index_head_dim), roped
        self.k_pool = None # pooled indexer keys, (pages, PAGE_SIZE // kpool, index_head_dim)
        self.device = None


    @override
    def alloc(self, device: torch.device):
        self.free()
        try:
            self.device = device
            if self.sysmem and self.shape_c:
                (self.k,) = _alloc_mla_sysmem(self, [(self.shape_c, torch.half)], device)
            else:
                self.k = torch.zeros(self.shape_c, dtype = torch.half, device = device) if self.shape_c else None
                self.v = torch.zeros(self.shape_r, dtype = torch.half, device = device) if self.shape_r else None
                self.k_idx = torch.zeros(self.shape_i, dtype = torch.half, device = device) if self.shape_i else None
                self.k_pool = torch.zeros(self.shape_p, dtype = torch.half, device = device) if self.shape_p else None
        except BaseException:
            self.free()
            raise


    @override
    def free(self):
        self.device = None
        self.k = None
        self.v = None
        self.k_idx = None
        self.k_pool = None
        self._host_slices = []
        if self._arena is not None:
            self._arena.close()
            self._arena = None


    @override
    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1) -> tuple:
        return self.k, self.v


    @override
    def update_kv(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        # fp16 storage: attention already wrote through update_kv_direct
        pass


    @override
    def update_kv_direct(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        """Append new latent (k) and rope-key (v) rows, shaped (bsz, length, kv_lora_rank) and
        (bsz, length, qk_rope_head_dim)."""
        from ..modules.attention_fn.mla_triton import mla_kv_append
        mla_kv_append(
            k.reshape(k.shape[0], length, self.kv_lora_rank),
            v.reshape(v.shape[0], length, self.qk_rope_head_dim),
            self.k, self.v, block_table, cache_seqlens,
        )


    def update_idx_direct(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor,
                          k_idx: torch.Tensor, length: int):
        """Append new indexer-key rows, shaped (bsz, length, index_head_dim), roped."""
        from ..modules.attention_fn.mla_triton import mla_plane_append
        mla_plane_append(
            k_idx.reshape(k_idx.shape[0], length, self.shape_i[-1]),
            self.k_idx, block_table, cache_seqlens,
        )


    def get_idx(self) -> torch.Tensor:
        return self.k_idx


    def get_pool(self) -> torch.Tensor:
        return self.k_pool


    def update_pool_direct(self, pool_seqlens: torch.Tensor, block_table: torch.Tensor,
                           pool_keys: torch.Tensor):
        """Append newly completed pooled keys, shaped (bsz, n_new, index_head_dim);
        pool_seqlens counts existing complete pools per row (cache_seqlens // kpool)."""
        from ..modules.attention_fn.mla_triton import mla_plane_append
        mla_plane_append(pool_keys, self.k_pool, block_table, pool_seqlens)


    @override
    def copy_align(self) -> int:
        return self.kpool or 1


    @override
    def copy_page(self, source: CacheLayer_MLA_fp16, from_page: int, to_page: int, num_tokens: int):
        assert self.shape_c == source.shape_c and self.shape_r == source.shape_r
        self.k[to_page, :num_tokens, :, :].copy_(source.k[from_page, :num_tokens, :, :], non_blocking = True)
        self.v[to_page, :num_tokens, :, :].copy_(source.v[from_page, :num_tokens, :, :], non_blocking = True)
        if self.k_idx is not None:
            self.k_idx[to_page, :num_tokens, :].copy_(source.k_idx[from_page, :num_tokens, :], non_blocking = True)
        if self.k_pool is not None:
            # Pool entries covering the copied tokens (partial-pool entries are never read)
            n_pool = -(-num_tokens // self.kpool)
            self.k_pool[to_page, :n_pool, :].copy_(source.k_pool[from_page, :n_pool, :], non_blocking = True)


    @override
    def get_tensors(self):
        return [t for t in [self.k, self.v, self.k_idx, self.k_pool] if t is not None]


    @override
    def get_archive_tensors(self):
        # With kpool, archived prefix pages are always full (PAGE_SIZE tokens, divisible by kpool),
        # so every pooled key on the page is complete in k_pool and k_idx is never read again;
        # without kpool, k_idx is the scored plane and must be archived.
        if self.k_pool is not None:
            return [t for t in [self.k, self.v, self.k_pool] if t is not None]
        return self.get_tensors()


    @override
    def storage_size(self):
        if self.sysmem:
            return _mla_sysmem_storage_size(self)
        return int((
            (np.prod(self.shape_c) if self.shape_c else 0) +
            (np.prod(self.shape_r) if self.shape_r else 0) +
            (np.prod(self.shape_i) if self.shape_i else 0) +
            (np.prod(self.shape_p) if self.shape_p else 0)
        ) * torch.half.itemsize)


    @override
    def overhead_size(self):
        return 0


    @override
    def tp_export(self, plan):
        # The latent cache is MQA and cannot be split across ranks; each rank holds a full copy
        # and writes it independently from its replicated kv_a projection
        return {
            "cls": CacheLayer_MLA_fp16,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "sysmem": self.sysmem,
            }
        }


class CacheLayer_MLA_quant(CacheLayer):
    """
    Quantized MLA cache layer: the compressed latent is stored in the same packed format as the
    MHA quantized cache (32-value groups, absmax midpoint grid, power-of-two bit planes, values
    in the H32-rotated domain), written by the same CUDA quantizer and read online by the shared
    Triton plane loaders inside the MLA attention kernels -- no fp16 temporaries at any point.

    The shared RoPE key stays fp16 unconditionally: it is 64 values per token against the
    latent's 512, it is the input to every head's positional score, and keeping it exact removes
    the one part of the cache whose error is coherent across heads. Accordingly `k_bits` sets the
    latent width and `v_bits` is accepted for interface compatibility but unused (there is no
    separate V -- the latent is both).

    Per token at 512/64: fp16 1152 B; Q8 672 B (1.7x); Q6 544 B (2.1x); Q4 416 B (2.8x).

    With sysmem=True on a sparse indexed MLA layer (`indexer_mode is not None`), `qk`/`sk`/`v`
    (plus `k_idx` when `kpool > 0`) live in a single mapped PinnedArena exposed as zero-copy CUDA
    views (`pinned_cuda_view`), keeping only `k_pool` (or `k_idx` when `kpool == 0`) in VRAM.
    """

    @classmethod
    def can_sysmem(cls, attention) -> bool:
        return getattr(attention, "indexer_mode", None) is not None

    def __init__(
        self,
        config: Config | None,
        attention: MLAttention,
        cache_id: int,
        max_num_tokens: int,
        k_bits: int,
        v_bits: int | None = None,
        compand_a: float = 0.0,
        sysmem: bool = False,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)

        assert max_num_tokens % PAGE_SIZE == 0, \
            f"max_num_tokens must be a multiple of {PAGE_SIZE}."
        assert 2 <= k_bits <= 8, "quantized MLA cache must be from 2 to 8 bits"
        assert compand_a == 0.0, \
            "compander is not supported by the online-dequant loaders (same as the MHA qc path)"

        self.bits = k_bits
        self.k_bits = k_bits
        self.v_bits = v_bits

        if attention:
            pages = max_num_tokens // PAGE_SIZE
            self.kv_lora_rank = attention.kv_lora_rank
            self.qk_rope_head_dim = attention.qk_rope_head_dim
            assert self.kv_lora_rank % 32 == 0
            groups = self.kv_lora_rank // 32
            self.qshape = (pages, PAGE_SIZE, groups * k_bits)
            self.sshape = (pages, PAGE_SIZE, groups)
            self.shape_r = (pages, PAGE_SIZE, 1, self.qk_rope_head_dim)
            idx_dim = getattr(attention, "idx_plane_dim", None)
            self.shape_i = (pages, PAGE_SIZE, idx_dim) if idx_dim else None
            kpool = getattr(attention, "index_kpool", 0)
            self.kpool = kpool if (idx_dim and kpool) else 0
            self.shape_p = (pages, PAGE_SIZE // kpool, attention.index_head_dim) \
                if self.kpool else None
        else:
            self.qshape = None
            self.sshape = None
            self.shape_r = None
            self.shape_i = None
            self.kpool = 0
            self.shape_p = None

        self.sysmem = bool(sysmem) and attention is not None and self.can_sysmem(attention)
        self._arena = None
        self._host_slices = []
        self.qk = None     # packed latent, int32
        self.sk = None     # fp16 group scales
        self.v = None      # rope key, fp16
        self.k_idx = None  # indexer keys, fp16, roped
        self.k_pool = None # pooled indexer keys, fp16
        self.device = None
        self._scratch = {}


    @override
    def alloc(self, device: torch.device):
        self.free()
        try:
            self.device = device
            if self.sysmem and self.qshape:
                self.qk, self.sk = _alloc_mla_sysmem(
                    self, [(self.qshape, torch.int), (self.sshape, torch.half)], device,
                )
            else:
                self.qk = torch.zeros(self.qshape, dtype = torch.int, device = device) if self.qshape else None
                self.sk = torch.zeros(self.sshape, dtype = torch.half, device = device) if self.sshape else None
                self.v = torch.zeros(self.shape_r, dtype = torch.half, device = device) if self.shape_r else None
                self.k_idx = torch.zeros(self.shape_i, dtype = torch.half, device = device) if self.shape_i else None
                self.k_pool = torch.zeros(self.shape_p, dtype = torch.half, device = device) if self.shape_p else None
        except BaseException:
            self.free()
            raise


    @override
    def free(self):
        self.device = None
        self.qk = None
        self.sk = None
        self.v = None
        self.k_idx = None
        self.k_pool = None
        self._scratch = {}
        self._host_slices = []
        if self._arena is not None:
            self._arena.close()
            self._arena = None


    def get_qc(self):
        """Packed latent + scales + fp16 rope pages for the online-dequant attention kernels."""
        return self.qk, self.sk, self.v, self.bits


    @override
    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1) -> tuple:
        raise NotImplementedError(
            "CacheLayer_MLA_quant has no dequantize-to-fp16 path; the attention kernels read the "
            "packed cache directly via get_qc()"
        )


    @override
    def update_kv(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        raise NotImplementedError("use update_kv_direct")


    @override
    def update_kv_direct(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        """Quantize new latent rows (k) into the packed pages and copy their rope keys (v)."""
        from ..modules.attention_fn.mla_triton import mla_kv_quant_append
        mla_kv_quant_append(
            k.reshape(k.shape[0], length, self.kv_lora_rank),
            v.reshape(v.shape[0], length, self.qk_rope_head_dim),
            self.qk,
            self.sk,
            self.v,
            block_table,
            cache_seqlens,
            self.bits,
        )


    def update_idx_direct(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor,
                          k_idx: torch.Tensor, length: int):
        """Append new indexer-key rows, shaped (bsz, length, index_head_dim), roped."""
        from ..modules.attention_fn.mla_triton import mla_plane_append
        mla_plane_append(
            k_idx.reshape(k_idx.shape[0], length, self.shape_i[-1]),
            self.k_idx, block_table, cache_seqlens,
        )


    def get_idx(self) -> torch.Tensor:
        return self.k_idx


    def get_pool(self) -> torch.Tensor:
        return self.k_pool


    def update_pool_direct(self, pool_seqlens: torch.Tensor, block_table: torch.Tensor,
                           pool_keys: torch.Tensor):
        from ..modules.attention_fn.mla_triton import mla_plane_append
        mla_plane_append(pool_keys, self.k_pool, block_table, pool_seqlens)


    @override
    def copy_align(self) -> int:
        return self.kpool or 1


    @override
    def copy_page(self, source: CacheLayer_MLA_quant, from_page: int, to_page: int, num_tokens: int):
        assert self.qshape == source.qshape and self.shape_r == source.shape_r
        self.qk[to_page, :num_tokens, :].copy_(source.qk[from_page, :num_tokens, :], non_blocking = True)
        self.sk[to_page, :num_tokens, :].copy_(source.sk[from_page, :num_tokens, :], non_blocking = True)
        self.v[to_page, :num_tokens, :, :].copy_(source.v[from_page, :num_tokens, :, :], non_blocking = True)
        if self.k_idx is not None:
            self.k_idx[to_page, :num_tokens, :].copy_(source.k_idx[from_page, :num_tokens, :], non_blocking = True)
        if self.k_pool is not None:
            n_pool = -(-num_tokens // self.kpool)
            self.k_pool[to_page, :n_pool, :].copy_(source.k_pool[from_page, :n_pool, :], non_blocking = True)


    @override
    def get_tensors(self):
        return [t for t in [self.qk, self.sk, self.v, self.k_idx, self.k_pool] if t is not None]


    @override
    def get_archive_tensors(self):
        if self.k_pool is not None:
            return [t for t in [self.qk, self.sk, self.v, self.k_pool] if t is not None]
        return self.get_tensors()


    @override
    def storage_size(self):
        if self.sysmem:
            return _mla_sysmem_storage_size(self)
        return int(
            (np.prod(self.qshape) if self.qshape else 0) * torch.int.itemsize +
            (np.prod(self.sshape) if self.sshape else 0) * torch.half.itemsize +
            ((np.prod(self.shape_r) if self.shape_r else 0) +
             (np.prod(self.shape_i) if self.shape_i else 0) +
             (np.prod(self.shape_p) if self.shape_p else 0)) * torch.half.itemsize
        )


    @override
    def overhead_size(self):
        # Contiguous quantization temporaries for one row (scaled by chunk length at runtime)
        return int(np.prod(self.qshape[2:])) * torch.int.itemsize + \
            int(np.prod(self.sshape[2:])) * torch.half.itemsize


    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_MLA_quant,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "k_bits": self.k_bits,
                "v_bits": self.v_bits,
                "sysmem": self.sysmem,
            }
        }


# Window rings: a sliding-window MLA layer never reads past its window, so it keeps the last rows of each
# sequence in a ring per job slot (recurrent state) instead of a paged cache as long as the context. The ring
# is a short run of ordinary MLA cache pages read through its own block table, so the paged kernels run on it
# unchanged. Row 0 of the ring is absolute position window_beg (MLARingState)

# Rows kept behind the window for in-place rollback
RING_MARGIN = PAGE_SIZE


def ring_rows(window: int, history: int = 0) -> int:
    """Ring size in rows (whole pages): window, rollback margin, and room for a page or the widest draft pass"""
    return -(-(window - 1 + RING_MARGIN + max(PAGE_SIZE, history + 1)) // PAGE_SIZE) * PAGE_SIZE


def ring_pieces(n: int, rows: int, window: int) -> list[int]:
    """Split a chunk of n rows into the fewest equal pieces that fit the ring next to the window"""
    room = rows - (window - 1)
    k = -(-n // room)
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def ring_drop(fill: int, m: int, rows: int, window: int) -> int:
    """Rows to drop from the start of a ring holding `fill` rows before it takes m more"""
    if fill + m <= rows:
        return 0
    return fill - min(window - 1 + RING_MARGIN, rows - m)


def ring_shift(fill: int, n: int, rows: int, window: int) -> int:
    """Total rows dropped while taking a chunk of n rows"""
    shift = 0
    for m in ring_pieces(n, rows, window):
        drop = ring_drop(fill, m, rows, window)
        shift += drop
        fill += m - drop
    return shift


class MLARingLayerState:
    """Rings of one MLA layer: a regular MLA cache layer of slots * ring_rows tokens, pages_per_slot pages per slot"""

    def __init__(
        self,
        module: MLAttention,
        max_batch_size: int,
        max_history: int,
        cache_id: int,
        layer_type: type | None = None,
        layer_kwargs: dict | None = None,
    ):
        assert module.window > 0, "MLARingLayerState: the layer has no window"
        self.module = module
        self.cache_id = cache_id
        self.max_batch_size = max_batch_size
        self.max_history = max_history
        self.window = module.window
        self.ring_rows = ring_rows(self.window, max_history)
        self.pages_per_slot = self.ring_rows // PAGE_SIZE
        self._layer_type = layer_type or CacheLayer_MLA_fp16
        self._layer_kwargs = dict(layer_kwargs or {})
        self.layer = self._layer_type(
            None, module, cache_id, max_batch_size * self.ring_rows, **self._layer_kwargs
        )
        self.row_bytes = int(self.layer.storage_size()) // (max_batch_size * self.ring_rows)
        self.device = None
        self._block_tables = {}


    def get_checkpoint_size(self):
        return (self.window - 1) * self.row_bytes


    def storage_size(self):
        return int(self.layer.storage_size())


    def alloc(self, device):
        self.layer.alloc(device)
        self.device = device
        self._block_tables = {}


    def free(self):
        self.layer.free()
        self.device = None
        self._block_tables = {}


    def clear(self, idx: int):
        pass


    def rewind(self, slot: int, last_history: int, num_tokens: int):
        pass  # Rows past the position are overwritten on the next advance


    def get_state_tensors(self):
        return self.layer.get_tensors()


    def slot_rows(self) -> list[torch.Tensor]:
        """Layer tensors as (slots, ring_rows, ...)"""
        return [t.view(self.max_batch_size, self.ring_rows, *t.shape[2:]) for t in self.layer.get_tensors()]


    def block_table(self, slots: tuple) -> torch.Tensor:
        bt = self._block_tables.get(slots)
        if bt is None:
            if len(self._block_tables) > 4096:
                self._block_tables.clear()
            pps = self.pages_per_slot
            bt = torch.tensor(
                [[slot * pps + j for j in range(pps)] for slot in slots], dtype = torch.int32, device = self.device
            )
            self._block_tables[slots] = bt
        return bt


    def move(self, slot: int, drop: int, keep: int):
        """Move `keep` rows down by `drop` rows, to the start of the slot's ring"""
        if drop <= 0 or keep <= 0:
            return
        for rows in self.slot_rows():
            src = rows[slot, drop : drop + keep]
            rows[slot, :keep].copy_(src.clone() if drop < keep else src)


    def stash(self, slot: int, fill: int):
        """Host copy of the window before ring row `fill`"""
        a = max(0, fill - (self.window - 1))
        return tuple(host_copy(rows[slot, a : fill]) for rows in self.slot_rows())


    def unstash(self, slot: int, stashed, fill: int):
        a = max(0, fill - (self.window - 1))
        for rows, s in zip(self.slot_rows(), stashed):
            assert s.shape[0] == fill - a, "MLARingLayerState: checkpoint does not hold the window of its position"
            rows[slot, a : fill].copy_(s)


    def tp_export(self, plan):
        return {
            "cls": MLARingLayerState,
            "args": {
                "max_batch_size": self.max_batch_size,
                "max_history": self.max_history,
                "cache_id": self.cache_id,
                "layer_type": self._layer_type,
                "layer_kwargs": self._layer_kwargs,
            }
        }


class MLARingExportedState:
    """Lightweight stand-in for an MLARingState in TP worker processes."""
    exported = True

    def __init__(self, cache: int, slot: int, position: int, window_beg: int):
        self.cache = cache
        self.slot = slot
        self.position = position
        self.window_beg = window_beg


class MLARingState:
    """Job-level state for MLA window rings (see SWAState): position and window_beg, shared by every ring layer"""

    exported = False

    # A restored ring holds exactly one window, so no fixed amount of in-place rollback is guaranteed
    guaranteed_rollback = 0

    stash_by_rollback = True

    def __init__(
        self,
        cache: Cache,
        slot: int,
        position: int,
        clear: bool = True,
        stashed: dict | None = None,
        test_state: bool = False,
    ):
        assert test_state or position == 0 or stashed is not None, \
            "State must be new, restored from checkpoint or marked as a test state."
        self.cache = cache
        self.slot = slot
        self.position = position
        self.last_history = 0
        layers = list(cache.get_all_recurrent_layers().values())
        assert layers and all(isinstance(l, MLARingLayerState) for l in layers), \
            "MLARingState: every recurrent layer of the model must be an MLA window ring"
        geometry = {(l.window, l.ring_rows) for l in layers}
        assert len(geometry) == 1, "MLARingState: the ring layers must share one window and ring size"
        self.window, self.ring_rows = geometry.pop()
        self.window_beg = position
        # Position the rings were last moved for (see post_advance)
        self.settled = position
        self.checkpoint_size = sum(l.get_checkpoint_size() for l in layers)
        if stashed is not None:
            self.unstash(stashed)


    def free(self):
        self.cache.release_state(self)


    def floor(self) -> int:
        """Lowest position whose window is still in the ring"""
        return self.window_beg + self.window - 1 if self.window_beg else 0


    def rollback_capacity(self) -> int:
        """Number of tokens the state can rewind in place"""
        return max(0, self.position - self.floor())


    def rewind(self, num_tokens: int):
        assert 0 <= num_tokens <= self.rollback_capacity(), \
            f"MLARingState: rewind {num_tokens} exceeds capacity {self.rollback_capacity()}"
        self.position -= num_tokens
        self.settled = self.position
        self.last_history = 0


    def can_stash_at(self, position: int) -> bool:
        return 0 <= self.position - position <= self.rollback_capacity()


    def post_advance(self):
        # Layers move their rings during the forward pass; apply the same shift here
        n = self.position - self.settled
        if n > 0:
            self.window_beg += ring_shift(self.settled - self.window_beg, n, self.ring_rows, self.window)
        self.settled = self.position


    def stash_header(self):
        return {
            "position": self.position,
            "checkpoint_size": self.checkpoint_size,
        }


    def stash_layers(self, layers: dict):
        fill = self.position - self.window_beg
        return {k: l.stash(self.slot, fill) for k, l in layers.items()}


    def stash(self):
        assert self.position >= self.floor(), "MLARingState: the window of the position is gone"
        stashed = self.stash_header()
        if not self.cache.model.loaded_tp:
            stashed.update(self.stash_layers(self.cache.get_all_recurrent_layers()))
        else:
            fill = self.position - self.window_beg
            cp_handle = new_checkpoint_handle()
            self.cache.model.tp_dispatch_all(mp_cache_recurrent_stash, (id(self.cache), cp_handle, self.slot, fill))
            stashed["tp_handle"] = cp_handle
        return stashed


    def unstash(self, stashed: dict):
        assert self.position == stashed["position"]
        # A checkpoint is one window, restored to the start of the ring
        self.window_beg = max(0, self.position - (self.window - 1))
        self.settled = self.position
        fill = self.position - self.window_beg
        if not self.cache.model.loaded_tp:
            for k, l in self.cache.get_all_recurrent_layers().items():
                l.unstash(self.slot, stashed[k], fill)
        else:
            cp_handle = stashed["tp_handle"]
            self.cache.model.tp_dispatch_all(mp_cache_recurrent_unstash, (id(self.cache), cp_handle, self.slot, fill))


    def tp_export(self):
        return MLARingExportedState(
            cache = id(self.cache),
            slot = self.slot,
            position = self.position,
            window_beg = self.window_beg,
        )


    def reset(self):
        self.position = 0
        self.window_beg = 0
        self.settled = 0
        self.last_history = 0
