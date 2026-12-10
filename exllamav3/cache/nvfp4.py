from __future__ import annotations
from typing_extensions import override
import torch
from ..constants import PAGE_SIZE
from ..model import Config
from .cache import CacheLayer
from typing import TYPE_CHECKING
from exllamav3.ext import exllamav3_ext as ext
if TYPE_CHECKING:
    from ..modules import Attention
import numpy as np

class CacheLayer_nvfp4(CacheLayer):
    """
    NVFP4 KV cache (the vLLM Qwen 4 store format): per token, blocks of 16 values along head_dim, packed E2M1 nibbles
    plus one E4M3 scale byte per block, no rotation and no per-tensor scale. Attention reads a dequantized fp16 pool
    from get_kv. Deliberately not a CacheLayer_quant subclass, so the online-dequant and BC paths decline it.
    """

    def __init__(
        self,
        config: Config | None,
        attention: Attention,
        cache_id: int,
        max_num_tokens: int,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)

        assert max_num_tokens % PAGE_SIZE == 0, \
            f"max_num_tokens must be a multiple of {PAGE_SIZE}."
        assert attention.head_dim % 16 == 0, "nvfp4 cache needs head_dim to be a multiple of 16"

        num_pages = max_num_tokens // PAGE_SIZE
        self.shape = (num_pages, PAGE_SIZE, attention.num_kv_heads, attention.head_dim)
        self.token_dim = attention.num_kv_heads * attention.head_dim
        self.qshape = (num_pages, PAGE_SIZE, self.token_dim // 2)
        self.qshape_s = (num_pages, PAGE_SIZE, self.token_dim // 16)

        self.qk = None
        self.qv = None
        self.sk = None
        self.sv = None
        self.device = None


    @override
    def alloc(self, device: torch.device):
        self.device = device
        self.qk = torch.zeros(self.qshape, dtype = torch.uint8, device = device)
        self.qv = torch.zeros(self.qshape, dtype = torch.uint8, device = device)
        self.sk = torch.zeros(self.qshape_s, dtype = torch.uint8, device = device)
        self.sv = torch.zeros(self.qshape_s, dtype = torch.uint8, device = device)


    @override
    def free(self):
        self.device = None
        self.qk = None
        self.qv = None
        self.sk = None
        self.sv = None


    @override
    def update_kv_direct(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        ext.nvfp4_quant_cache_paged(
            k.contiguous(), self.qk, self.sk,
            v.contiguous(), self.qv, self.sv,
            cache_seqlens, block_table,
            PAGE_SIZE,
            length,
            True
        )


    def round_trip(self, k: torch.Tensor, v: torch.Tensor):
        """New (bsz, n, heads, head_dim) K/V as the cache stores them, so attention sees the NVFP4 values (as vLLM
        does). Store the originals, not these: re-quantizing is not exact for block amax in [9, 10] * 2^-9."""
        bsz, n = k.shape[:2]
        pps = -(-n // PAGE_SIZE)
        bt = torch.arange(bsz * pps, dtype = torch.int32, device = k.device).view(bsz, pps)
        sl = torch.zeros(bsz, dtype = torch.int32, device = k.device)
        q = [torch.empty((bsz * pps, PAGE_SIZE, self.token_dim // d), dtype = torch.uint8, device = k.device)
             for d in (2, 16, 2, 16)]
        o = [torch.empty((bsz * pps, PAGE_SIZE, *k.shape[2:]), dtype = torch.half, device = k.device) for _ in range(2)]
        ext.nvfp4_quant_cache_paged(k.contiguous(), q[0], q[1], v.contiguous(), q[2], q[3], sl, bt, PAGE_SIZE, n, True)
        ext.nvfp4_dequant_cache_paged(q[0], q[1], o[0], q[2], q[3], o[1], sl + n, bt, PAGE_SIZE)
        return tuple(t.view(bsz, pps * PAGE_SIZE, *k.shape[2:])[:, :n].contiguous() for t in o)


    @override
    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1):
        # ponytail: full dequant, windowed dequant if transient memory bites
        k = torch.empty(self.shape, dtype = torch.half, device = self.device)
        v = torch.empty(self.shape, dtype = torch.half, device = self.device)
        ext.nvfp4_dequant_cache_paged(self.qk, self.sk, k, self.qv, self.sv, v, cache_seqlens, block_table, PAGE_SIZE)
        return k, v


    @override
    def update_kv(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        ext.nvfp4_quant_cache_paged(
            k, self.qk, self.sk,
            v, self.qv, self.sv,
            cache_seqlens, block_table,
            PAGE_SIZE,
            length,
            False
        )


    @override
    def copy_page(self, source: CacheLayer_nvfp4, from_page: int, to_page: int, num_tokens: int):
        assert self.qshape == source.qshape
        for dst, src in ((self.qk, source.qk), (self.qv, source.qv), (self.sk, source.sk), (self.sv, source.sv)):
            dst[to_page, :num_tokens, :].copy_(src[from_page, :num_tokens, :], non_blocking = True)


    @override
    def get_tensors(self):
        return [self.qk, self.qv, self.sk, self.sv]


    @override
    def storage_size(self):
        return 2 * (np.prod(self.qshape) + np.prod(self.qshape_s))


    @override
    def overhead_size(self):
        # Per token: the new rows' NVFP4 round trip. ponytail: get_kv's full-size fp16 pools are not counted,
        # TP plans can run short by 2 * shape * 2 bytes per layer; windowed dequant would remove them
        return 2 * self.token_dim * torch.half.itemsize


    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_nvfp4,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
            }
        }
