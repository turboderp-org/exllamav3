"""
RDNA4 (gfx1200, gfx1201) form of the paged Flash-Decoding split kernel for quantized K/V caches, in place of the
Triton one inside BC_Attention: exllamav3_ext/rocm/attn_decode_rdna4.cuh, compiled per shape by hipRTC the way the
Triton kernels are compiled per shape. It takes the same launch arguments and writes the same partials, so the graph
slots, the C++ side and the Triton combine kernel are unchanged.
"""

import torch

from ...constants import PAGE_SIZE
from ...ext import exllamav3_ext as ext
from ...util.backend import RDNA4_DECODE, gfx_arch
from .rtc import compile_image

HEAD_DIMS = (128, 256)  # one wave per 64 dims; 512 would not fit the LDS
WAVES_PER_WGP = 12      # 3 work groups of 4 waves at head_dim 256: as many as fit the 128 KB of LDS at 32 rows
_kernels = {}


def serves(device, head_dim: int, k_bits: int, v_bits: int, block_rows: int) -> bool:
    """Whether the kernel covers this shape. The caller rules out windows, softcap, sinks and relative bias"""
    return (
        RDNA4_DECODE and gfx_arch(device) in ("gfx1200", "gfx1201") and PAGE_SIZE == 256
        and head_dim in HEAD_DIMS and bool(k_bits and v_bits) and block_rows in (16, 32)
    )


def geometry(head_dim: int, programs: int, num_wgps: int) -> tuple[int, int]:
    """(tokens per tile, most splits)"""
    return head_dim // 4, max(1, min(WAVES_PER_WGP * num_wgps // (programs * head_dim // 64), 128))


def compile_split(device: torch.device, c: dict):
    """The split kernel for the constexprs `c` of the Triton one, or None when hipRTC cannot build it"""
    defines = dict(
        QL = c["q_len"], GROUP = c["n_q_heads"] // c["n_kv_heads"], NKV = c["n_kv_heads"], HD = c["head_dim"],
        KB = c["QCK"], VB = c["QCV"], SCALE = c["scale"], BLOCK_ROWS = c["BLOCK_ROWS"],
    )
    key = (device.index, *defines.values())
    if key not in _kernels:
        options = [f"--offload-arch={gfx_arch(device)}", "-std=c++17", "-O3", "-ffast-math", "-fno-finite-math-only", "-Wno-pass-failed"]
        try:
            with torch.cuda.device(device):
                image = compile_image(["rocm/attn_decode_rdna4.cuh"], defines, options)
                _kernels[key] = ext.TritonKernel(image, "attn_decode_split_rdna4", c["head_dim"] // 64, 0)
        except (OSError, AttributeError, RuntimeError) as e:
            print(f" !! RDNA4 decode attention kernel not available, using Triton: {e}")
            _kernels[key] = None
    return _kernels[key]
