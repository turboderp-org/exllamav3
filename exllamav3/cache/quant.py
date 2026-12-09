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

NVFP4_BITS = 14


def parse_cache_quant_spec(spec: str) -> tuple[int, int]:
    """Parse -cq spec (e.g. '4', '4,3', 'nvfp4', 'nvfp4,4') into (k_bits, v_bits)."""
    parts = [p.strip().lower() for p in spec.split(",")]
    if len(parts) == 1:
        parts = [parts[0], parts[0]]
    elif len(parts) != 2:
        raise ValueError("Specify either one or two bitrates/formats for cache quantization")
    out = []
    for p in parts:
        if p in ("nvfp4", "fp4"):
            out.append(NVFP4_BITS)
        else:
            out.append(int(p))
    return out[0], out[1]


class CacheLayer_quant(CacheLayer):

    def __init__(
        self,
        config: Config | None,
        attention: Attention,
        cache_id: int,
        max_num_tokens: int,
        k_bits: int,
        v_bits: int,
        compand_a: float = 0.0,
    ):
        super().__init__(config, attention, cache_id, max_num_tokens)
        self.compand_a = compand_a

        assert max_num_tokens % PAGE_SIZE == 0, \
            f"max_num_tokens must be a multiple of {PAGE_SIZE}."
        valid_bits = lambda b: (2 <= b <= 8) or (b == NVFP4_BITS)
        assert valid_bits(k_bits) and valid_bits(v_bits), \
            "quantized cache must be from 2 to 8 bits or NVFP4 (14)"
        assert compand_a == 0.0 or (k_bits != NVFP4_BITS and v_bits != NVFP4_BITS), \
            "NVFP4 cache does not use companding"

        self.shape = (
            (max_num_tokens // PAGE_SIZE, PAGE_SIZE, attention.num_kv_heads, attention.head_dim)
            if attention else None
        )

        self.k_bits = k_bits
        self.v_bits = v_bits
        self.k_nvfp4 = (k_bits == NVFP4_BITS)
        self.v_nvfp4 = (v_bits == NVFP4_BITS)
        pbits_k = 4 if self.k_nvfp4 else k_bits
        pbits_v = 4 if self.v_nvfp4 else v_bits
        self.token_dim = attention.num_kv_heads * attention.head_dim
        self.qshape_k = ((max_num_tokens // PAGE_SIZE, PAGE_SIZE, self.token_dim // 32 * pbits_k) if attention else None)
        self.qshape_v = ((max_num_tokens // PAGE_SIZE, PAGE_SIZE, self.token_dim // 32 * pbits_v) if attention else None)
        self.qshape_sk = ((max_num_tokens // PAGE_SIZE, PAGE_SIZE, self.token_dim // (16 if self.k_nvfp4 else 32)) if attention else None)
        self.qshape_sv = ((max_num_tokens // PAGE_SIZE, PAGE_SIZE, self.token_dim // (16 if self.v_nvfp4 else 32)) if attention else None)

        self.qk = None
        self.qv = None
        self.sk = None
        self.sv = None
        self.device = None


    @override
    def alloc(self, device: torch.device):
        self.device = device
        self.qk = torch.zeros(self.qshape_k, dtype = torch.int, device = device) if self.shape else None
        self.qv = torch.zeros(self.qshape_v, dtype = torch.int, device = device) if self.shape else None
        self.sk = torch.zeros(self.qshape_sk, dtype = torch.float8_e4m3fn if self.k_nvfp4 else torch.half, device = device) if self.shape else None
        self.sv = torch.zeros(self.qshape_sv, dtype = torch.float8_e4m3fn if self.v_nvfp4 else torch.half, device = device) if self.shape else None


    @override
    def free(self):
        self.device = None
        self.qk = None
        self.qv = None
        self.sk = None
        self.sv = None


    def get_qkv(self):
        # Raw quantized tensors for attention kernels with online dequant; no temp allocation
        return self.qk, self.sk, self.qv, self.sv, self.k_bits, self.v_bits

    def update_kv_direct(
        self,
        cache_seqlens: torch.Tensor,
        block_table: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        length: int
    ):
        # Quantize new contiguous K/V rows (bsz, length, kv_heads, head_dim) straight into the
        # paged quantized cache at positions cache_seqlens..+length
        ext.quant_cache_paged(
            k.contiguous(), self.qk, self.sk,
            v.contiguous(), self.qv, self.sv,
            cache_seqlens, block_table,
            PAGE_SIZE,
            length,
            self.compand_a,
            True
        )

    @override
    def get_kv(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor, sliding_window: int = -1):
        k = torch.empty(self.shape, dtype = torch.half, device = self.device)
        v = torch.empty(self.shape, dtype = torch.half, device = self.device)
        ext.dequant_cache_paged(self.qk, self.sk, k, self.qv, self.sv, v, cache_seqlens, block_table, PAGE_SIZE, sliding_window, self.compand_a)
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
        ext.quant_cache_paged(
            k, self.qk, self.sk,
            v, self.qv, self.sv,
            cache_seqlens, block_table,
            PAGE_SIZE,
            length,
            self.compand_a,
            False
        )


    @override
    def copy_page(self, source: CacheLayer_quant, from_page: int, to_page: int, num_tokens: int):
        assert self.qshape_k == source.qshape_k
        assert self.qshape_v == source.qshape_v
        assert self.qshape_sk == source.qshape_sk
        assert self.qshape_sv == source.qshape_sv
        self.qk[to_page, :num_tokens, :].copy_(source.qk[from_page, :num_tokens, :], non_blocking = True)
        self.qv[to_page, :num_tokens, :].copy_(source.qv[from_page, :num_tokens, :], non_blocking = True)
        self.sk[to_page, :num_tokens, :].copy_(source.sk[from_page, :num_tokens, :], non_blocking = True)
        self.sv[to_page, :num_tokens, :].copy_(source.sv[from_page, :num_tokens, :], non_blocking = True)


    @override
    def get_tensors(self):
        return [self.qk, self.qv, self.sk, self.sv]


    @override
    def storage_size(self):
        sk_sz = torch.float8_e4m3fn.itemsize if self.k_nvfp4 else torch.half.itemsize
        sv_sz = torch.float8_e4m3fn.itemsize if self.v_nvfp4 else torch.half.itemsize
        return (
            np.prod(self.qshape_k) * torch.int.itemsize +
            np.prod(self.qshape_v) * torch.int.itemsize +
            np.prod(self.qshape_sk) * sk_sz +
            np.prod(self.qshape_sv) * sv_sz
        )


    @override
    def overhead_size(self):
        return 2 * np.prod(self.shape[2:]) * torch.half.itemsize


    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_quant,
            "args": {
                "cache_id": self.cache_id,
                "max_num_tokens": self.max_num_tokens,
                "k_bits": self.k_bits,
                "v_bits": self.v_bits,
            }
        }