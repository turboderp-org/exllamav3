"""
CUDA kernel for paged decode attention over a quantized K/V cache (exllamav3_ext/paged_attn_quant.cuh), in place of the Triton
Flash-Decoding split kernel inside BC_Attention. It unpacks K and V from the cache straight to registers, takes the same launch
arguments and writes the same partials, so the graph slots, the C++ side and the Triton combine kernel are unchanged.
"""

import torch

from ...constants import PAGE_SIZE
from ...ext import exllamav3_ext as ext
from ...util.backend import CUDA_PAGED_QUANT, ROCM
from .rtc import compile_image
from .smem import device_capability, smem_limit

TILE = 64           # tokens
WARPS = 4
_kernels = {}
_failed = False


def serves(device, head_dim: int, k_bits: int, v_bits: int) -> bool:
    """Whether the kernels cover this cache. The caller rules out windows, softcap, sinks and relative bias"""
    if ROCM or _failed or not CUDA_PAGED_QUANT or PAGE_SIZE != 256 or head_dim not in (128, 256) or not (k_bits and v_bits):
        return False
    cap = device_capability(device)
    return cap == (12, 0) or CUDA_PAGED_QUANT == 2 and cap >= (9, 0)


def _compile(device, source: str, macros: dict, *kernels: tuple):
    """Kernels (class, name, warps, shared bytes) of one shape, or None (and serves() is False from then on) when NVRTC cannot build them"""
    global _failed
    key = (device.index, source, *macros.items())
    if key not in _kernels:
        major, minor = device_capability(device)
        try:
            with torch.cuda.device(device):
                image = compile_image(["paged_attn_common.cuh", source], macros, [f"-arch=sm_{major}{minor}", "-std=c++17"])
                _kernels[key] = [cls(image, *args) for cls, *args in kernels]
        except (OSError, AttributeError, RuntimeError) as e:
            print(f" !! CUDA paged attention kernel not available, using Triton: {e}")
            _kernels[key], _failed = None, True
    return _kernels[key]


def _decode_shared_bytes(rows: int, head_dim: int) -> int:
    """sizeof(Shared)"""
    return rows * (2 * head_dim + 2 * 2 * TILE + 8 + 4) + 16


def per_sm(device, rows: int, head_dim: int) -> int:
    """Decode programs an SM runs at once: a third only adds to the wait for memory"""
    return min(2, smem_limit(device) // _decode_shared_bytes(rows, head_dim))


def decode_rows(rows: int, head_dim: int) -> int:
    """Rows per program for the (query, head) rows of one K/V head: the fewest programs, since each reads the head's whole cache"""
    programs = -(-rows // (8192 // head_dim + 32))
    return -(-rows // (programs * 16)) * 16


def compile_decode(device, c: dict):
    """The split kernel for the constexprs `c` of the Triton one, or None"""
    rows, head_dim = c["BLOCK_ROWS"], c["head_dim"]
    macros = dict(HD = head_dim, NKV = c["n_kv_heads"], GROUP = c["n_q_heads"] // c["n_kv_heads"], KB = c["QCK"], VB = c["QCV"], SCALE = c["scale"], ROWS = rows, QL = c["q_len"])
    kernels = _compile(device, "paged_attn_quant.cuh", macros, (ext.TritonKernel, "paged_attn_quant", WARPS, _decode_shared_bytes(rows, head_dim)))
    return kernels and kernels[0]
