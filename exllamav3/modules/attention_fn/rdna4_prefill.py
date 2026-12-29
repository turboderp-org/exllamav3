"""
RDNA4 (gfx1200, gfx1201) kernels for prefill attention over a quantized K/V cache, in place of the Triton one:
exllamav3_ext/rocm/attn_prefill_rdna4.cuh, compiled per shape by hipRTC.
"""

import torch

from ...constants import PAGE_SIZE
from ...util.backend import RDNA4_PREFILL, gfx_arch
from .rtc import Kernel, compile_image
from .windowed_prefill import attend_windows, visible_tokens

ROWS = 128          # per program: 8 waves of 16
STEP = 16           # tokens
GROUPS_PER_WGP = 3  # what the registers allow at head_dim 256
_kernels = {}


def serves(device, head_dim: int, k_bits: int, v_bits: int) -> bool:
    """Whether the kernels cover this cache. The caller rules out windows, softcap, sinks and relative bias"""
    return RDNA4_PREFILL and gfx_arch(device) in ("gfx1200", "gfx1201") and PAGE_SIZE == 256 and head_dim in (128, 256) and bool(k_bits and v_bits)


def _compile(device, macros: dict):
    """The three kernels for one shape, or None when hipRTC cannot build them"""
    key = (device.index, *macros.values())
    if key not in _kernels:
        try:
            with torch.cuda.device(device):
                image = compile_image(["rocm/attn_prefill_rdna4.cuh"], macros, [f"--offload-arch={gfx_arch(device)}", "-std=c++17", "-O3", "-Wno-pass-failed"])
                small = macros["HD"] // 64
                _kernels[key] = [Kernel(image, name, waves, 0) for name, waves in (("paged_attn_rotate", small), ("paged_attn_unpack", small), ("paged_attn_tiles", ROWS // 16))]
        except (OSError, AttributeError, RuntimeError) as e:
            print(f" !! RDNA4 prefill attention kernel not available, using Triton: {e}")
            _kernels[key] = None
    return _kernels[key]


def prefill(q, k_cache, v_cache, k_scales, v_scales, block_table, cache_seqlens, k_bits, v_bits, n_kv_heads, scale, max_kv_len, out):
    """Causal attention of a chunk (batch, q_len, heads, head_dim) whose K and V are already in the cache, or None"""
    bsz, q_len, n_q_heads, head_dim = q.shape
    tokens = visible_tokens(block_table, q_len, max_kv_len)
    if tokens < 2 * q_len:
        return None     # the start of a context, where most of a program's tokens are hidden from most of its rows: Triton is faster
    kernels = _compile(q.device, dict(HD = head_dim, NKV = n_kv_heads, GROUP = n_q_heads // n_kv_heads, KB = k_bits, VB = v_bits, SCALE = scale))
    if kernels is None:
        return None
    rotate, unpack, attend = kernels
    row_tiles = -(-q_len // ROWS) * ROWS // 16
    rows = torch.empty(bsz * n_q_heads * row_tiles * 16 * head_dim, dtype = torch.float16, device = q.device)
    rotate.launch((row_tiles, bsz * n_q_heads, 1), [rows, q, q_len])
    programs = 4 * GROUPS_PER_WGP * torch.cuda.get_device_properties(q.device).multi_processor_count
    return attend_windows(unpack, attend, ROWS, STEP, programs, q, rows, (k_cache, v_cache, k_scales, v_scales), block_table, cache_seqlens, v_bits, n_kv_heads, tokens, out)
