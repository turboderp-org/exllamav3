"""
ROCm RDNA3 (gfx11*) and RDNA4 (gfx12*) runtime-compiled (hipRTC via exllamav3/util/rtc.py)
paged attention kernels, writing the same partial_o / partial_ml layout as Triton so
BC_Attention graphs and Triton combine kernels stay unchanged.

- Decode (`rtc_kernels/attn_decode_rdna.cuh`): quantized K/V caches (2..8 bits, mixed K/V),
  head_dim 128 or 256, compile-time CAUSAL, WINDOW_LEFT (with split clamping), and SOFTCAP.
  Static per-head sinks work via the Triton combine kernel.
- Prefill (`rtc_kernels/attn_prefill_rdna.cuh`): quantized (2..8 bits) and FP16 K/V caches,
  compile-time CAUSAL, WINDOW_LEFT, SOFTCAP, and static per-head sinks via Triton combine.
"""

import os
import torch

from ...constants import PAGE_SIZE
from ...ext import exllamav3_ext as ext
from ...util import rtc
from ...util.backend import (
    ROCM,
    RDNA_DECODE,
    RDNA_PREFILL,
    RDNA_FP16_PREFILL,
    gfx_arch,
)
from .windowed_prefill import attend_windows, visible_tokens

HEAD_DIMS = (128, 256)
PREFILL_ROWS = 128       # 8 waves of 16 rows per workgroup
PREFILL_STEP = 16        # tokens per step
_kernels = {}
_failed = False

_RTC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "exllamav3_ext",
    "rtc_kernels",
)


def _rdna_gen(device) -> int:
    """Return 12 for RDNA4 (gfx12*), 11 for RDNA3 (gfx11*), or 0 otherwise."""
    if not ROCM or _failed or PAGE_SIZE != 256:
        return 0
    arch = gfx_arch(device)
    if arch.startswith("gfx12"):
        return 12
    if arch.startswith("gfx11"):
        return 11
    return 0


def serves_decode(
    device,
    head_dim: int,
    k_bits: int,
    v_bits: int,
    block_rows: int = 16,
    *,
    q_len: int = 1,
    n_q_heads: int = 1,
    n_kv_heads: int = 1,
    page_size: int = PAGE_SIZE,
    causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
) -> bool:
    """Whether the RDNA3/4 hipRTC decode split kernel covers this shape."""
    if not RDNA_DECODE or _rdna_gen(device) == 0:
        return False
    if page_size != 256 or head_dim not in HEAD_DIMS or block_rows not in (16, 32):
        return False
    if not (2 <= k_bits <= 8 and 2 <= v_bits <= 8):
        return False
    if not (1 <= q_len <= 16) or n_kv_heads <= 0 or n_q_heads % n_kv_heads != 0:
        return False
    if causal:
        if window_right > 0:
            return False
    else:
        if window_right >= 0:
            return False
    return True


def serves_prefill(
    device,
    head_dim: int,
    k_bits: int,
    v_bits: int,
    *,
    q_len: int = 256,
    page_size: int = PAGE_SIZE,
    causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
) -> bool:
    """Whether the RDNA3/4 hipRTC prefill kernels cover and should serve this shape."""
    gen = _rdna_gen(device)
    if gen == 0 or page_size != 256 or head_dim not in HEAD_DIMS:
        return False
    if causal:
        if window_right > 0:
            return False
    else:
        if window_right >= 0:
            return False

    quant = (k_bits > 0 or v_bits > 0)
    if quant:
        if not RDNA_PREFILL or not (2 <= k_bits <= 8 and 2 <= v_bits <= 8):
            return False
        # On RDNA4 (gfx12*, 128 KB LDS, h8 WMMA), windowed prefill wins across HD=128/256.
        # On RDNA3 (gfx11*, 64 KB LDS, h16 WMMA), it wins 2.2-5.4x at HD=256 for q_len < 256
        # (before Triton's staged prefill saturates) and trails Triton at larger q_len / HD=128.
        if RDNA_PREFILL == 1 and gen < 12:
            if head_dim != 256 or q_len >= 256:
                return False
        return True
    else:
        if not RDNA_FP16_PREFILL:
            return False
        # On RDNA3 (gfx11*), Triton FP16 prefill beats the h16 WMMA path unless forced (=2).
        if RDNA_FP16_PREFILL == 1 and (gen < 12 or head_dim != 256):
            return False
        return True


def decode_geometry(device, head_dim: int, programs: int, num_wgps: int) -> tuple[int, int]:
    """(tokens per tile, max splits) for RDNA3 (64 KB LDS) and RDNA4 (128 KB LDS)."""
    waves_per_wgp = 12 if _rdna_gen(device) >= 12 else 8
    return head_dim // 4, max(1, min(waves_per_wgp * num_wgps // (programs * head_dim // 64), 128))


def _compile(device, source: str, macros: dict, extra_opts: tuple[str, ...], specs: tuple):
    """Compile (with persistent disk cache via util/rtc.py) and load HIP kernels."""
    global _failed
    dev = torch.device(device)
    key = (dev.index, source, tuple(sorted(macros.items())), extra_opts, specs)
    if key not in _kernels:
        try:
            with torch.cuda.device(dev):
                src_path = os.path.join(_RTC_DIR, source)
                defines = {k: repr(v) if isinstance(v, float) else str(v) for k, v in macros.items()}
                image = rtc.compile_files(
                    [src_path],
                    defines = defines,
                    options = ("-std=c++17", "-O3", "-Wno-pass-failed") + extra_opts,
                    include_dirs = (_RTC_DIR,),
                    device = dev,
                )
                mod = None
                out = []
                for kind, name, waves, smem in specs:
                    if kind == "triton":
                        out.append(ext.TritonKernel(image, name, waves, smem))
                    else:
                        if mod is None:
                            mod = rtc.RTCModule(image, device = dev)
                        out.append(mod.get_kernel(name, waves * 32, shared_bytes = smem))
                _kernels[key] = out
        except (OSError, AttributeError, RuntimeError) as e:
            print(f" !! RDNA paged attention kernel not available, using Triton: {e}")
            _kernels[key], _failed = None, True
    return _kernels[key]


# ---- Decode

def _decode_macros(head_dim: int, n_kv_heads: int, group: int, k_bits: int, v_bits: int,
                   scale: float, block_rows: int, q_len: int, causal: bool, window_left: int, softcap: float) -> dict:
    return dict(
        QL = q_len,
        GROUP = group,
        NKV = n_kv_heads,
        HD = head_dim,
        KB = k_bits,
        VB = v_bits,
        SCALE = float(scale),
        BLOCK_ROWS = block_rows,
        CAUSAL = 1 if causal else 0,
        WINDOW_LEFT = int(window_left) if window_left >= 0 else -1,
        SOFTCAP = float(softcap or 0.0),
    )


def compile_decode(device: torch.device, c: dict):
    """Return an ext.TritonKernel for BC_Attention matching Triton split constexprs `c`, or None."""
    head_dim = c["head_dim"]
    macros = _decode_macros(
        head_dim = head_dim,
        n_kv_heads = c["n_kv_heads"],
        group = c["n_q_heads"] // c["n_kv_heads"],
        k_bits = c["QCK"],
        v_bits = c["QCV"],
        scale = c["scale"],
        block_rows = c["BLOCK_ROWS"],
        q_len = c["q_len"],
        causal = bool(c["CAUSAL"]),
        window_left = int(c["WINDOW_LEFT"]),
        softcap = float(c["SOFTCAP"]),
    )
    kernels = _compile(
        device,
        "attn_decode_rdna.cuh",
        macros,
        ("-ffast-math", "-fno-finite-math-only"),
        (("triton", "attn_decode_split_rdna", head_dim // 64, 0),),
    )
    return kernels and kernels[0]


def decode_eager(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    k_bits: int,
    v_bits: int,
    n_kv_heads: int,
    scale: float,
    causal: bool,
    window_left: int,
    softcap: float,
    sinks: torch.Tensor | None,
    max_kv_len: int | None,
    out: torch.Tensor,
) -> torch.Tensor | None:
    """Eager quantized-cache decode via RDNA3/4 hipRTC split kernel + Triton combine, or None."""
    import triton
    from .triton_paged import _get_h32, _paged_attn_decode_combine_kernel, combine_subtiles, decode_row_layout

    bsz, q_len, n_q_heads, head_dim = q.shape
    group = n_q_heads // n_kv_heads
    block_rows, h_blocks = decode_row_layout(q_len, group, head_dim)
    if block_rows not in (16, 32):
        return None
    programs = bsz * n_kv_heads * h_blocks

    macros = _decode_macros(
        head_dim = head_dim,
        n_kv_heads = n_kv_heads,
        group = group,
        k_bits = k_bits,
        v_bits = v_bits,
        scale = scale,
        block_rows = block_rows,
        q_len = q_len,
        causal = causal,
        window_left = window_left,
        softcap = softcap,
    )
    kernels = _compile(
        q.device,
        "attn_decode_rdna.cuh",
        macros,
        ("-ffast-math", "-fno-finite-math-only"),
        (("rtc", "attn_decode_split_rdna", head_dim // 64, 0),),
    )
    if kernels is None:
        return None
    k_split = kernels[0]

    num_wgps = torch.cuda.get_device_properties(q.device).multi_processor_count
    block_n, splits_cap = decode_geometry(q.device, head_dim, programs, num_wgps)
    num_pages_per_seq = block_table.shape[1]
    max_k_len = num_pages_per_seq * PAGE_SIZE + q_len
    if max_kv_len is not None:
        max_k_len = min(max_k_len, max_kv_len + q_len)
    eff_span = min(max_k_len, window_left + q_len + block_n) if window_left >= 0 else max_k_len
    splits = max(1, min(splits_cap, triton.cdiv(eff_span, block_n)))
    split_len = triton.cdiv(triton.cdiv(max_k_len, splits), block_n) * block_n

    partial_o = torch.empty(programs * splits * block_rows * head_dim, dtype = torch.float32, device = q.device)
    partial_ml = torch.empty(programs * splits * block_rows * 2, dtype = torch.float32, device = q.device)
    h32 = _get_h32(q.device)
    has_sinks = sinks is not None
    sinks_arg = sinks if has_sinks else q
    block_table = block_table.contiguous()
    cache_seqlens = cache_seqlens.contiguous()

    k_split.launch(
        (programs, splits, 1),
        [
            q, k_cache, v_cache, block_table, cache_seqlens, out, partial_o, partial_ml,
            k_scales, v_scales, h32, split_len, num_pages_per_seq, splits, sinks_arg,
        ],
    )
    rows_sub, d_sub = combine_subtiles(block_rows, head_dim)
    grid_c = (programs, (block_rows // rows_sub) * (head_dim // d_sub))
    _paged_attn_decode_combine_kernel[grid_c](
        partial_o, partial_ml, out, h32, splits, sinks_arg,
        QCV = v_bits, HAS_SINKS = has_sinks, q_len = q_len,
        n_q_heads = n_q_heads, n_kv_heads = n_kv_heads,
        head_dim = head_dim, HD_PAD = head_dim, V_DIM = head_dim,
        BLOCK_ROWS = block_rows, ROWS_SUB = rows_sub, D_SUB = d_sub,
        num_warps = 4, num_stages = 1,
    )
    return out


# ---- Prefill

def prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    k_bits: int,
    v_bits: int,
    n_kv_heads: int,
    scale: float,
    max_kv_len: int | None,
    out: torch.Tensor,
    *,
    causal: bool = True,
    window_left: int = -1,
    softcap: float = 0.0,
    sinks: torch.Tensor | None = None,
    staging_pages: int | None = None,
) -> torch.Tensor | None:
    """Prefill attention over a quantized (2..8 bits) or FP16 (0 bits) paged cache on RDNA3/4."""
    bsz, q_len, n_q_heads, head_dim = q.shape
    tokens = visible_tokens(block_table, q_len, max_kv_len)
    if causal and tokens < 2 * q_len:
        return None     # start of a context: Triton is faster when most tiles are masked

    quant = (k_bits > 0 and v_bits > 0)
    macros = dict(
        HD = head_dim,
        NKV = n_kv_heads,
        GROUP = n_q_heads // n_kv_heads,
        KB = k_bits if quant else 0,
        VB = v_bits if quant else 0,
        SCALE = float(scale),
        CAUSAL = 1 if causal else 0,
        WINDOW_LEFT = int(window_left) if window_left >= 0 else -1,
        SOFTCAP = float(softcap or 0.0),
    )
    small = head_dim // 64
    pack_name = "paged_attn_unpack" if quant else "paged_attn_pack_fp16"
    kernels = _compile(
        q.device,
        "attn_prefill_rdna.cuh",
        macros,
        (),
        (
            ("rtc", "paged_attn_rotate", small, 0),
            ("rtc", pack_name, small, 0),
            ("rtc", "paged_attn_tiles", PREFILL_ROWS // 16, 0),
        ),
    )
    if kernels is None:
        return None
    rotate, unpack, attend = kernels
    row_tiles = -(-q_len // PREFILL_ROWS) * PREFILL_ROWS // 16
    rows = torch.empty(bsz * n_q_heads * row_tiles * 16 * head_dim, dtype = torch.float16, device = q.device)
    rotate.launch((row_tiles, bsz * n_q_heads, 1), [rows, q, q_len])
    groups_per_wgp = 3 if _rdna_gen(q.device) >= 12 else 2
    programs = 4 * groups_per_wgp * torch.cuda.get_device_properties(q.device).multi_processor_count
    return attend_windows(
        unpack,
        attend,
        PREFILL_ROWS,
        PREFILL_STEP,
        programs,
        q,
        rows,
        (k_cache, v_cache, k_scales, v_scales),
        block_table,
        cache_seqlens,
        v_bits if quant else 0,
        n_kv_heads,
        tokens,
        out,
        sinks = sinks,
        staging_pages = staging_pages,
    )


# ---- Sparse prefill (QSA)

def serves_qsa_union(device, n_q_heads: int, n_kv_heads: int, head_dim: int, cr: int) -> bool:
    return (
        bool(RDNA_FP16_PREFILL) and _rdna_gen(device) == 11
        and n_q_heads == 8 * n_kv_heads and head_dim == 256 and cr == 4
    )


def qsa_union(q, k, v, union_phys, union_masks, union_len, out, pos0: int, sm_scale: float) -> bool:
    """FP16 _qsa_union_attn_kernel for groups of 4 rows. Returns False if the kernel isn't available."""
    n_groups, max_u = union_phys.shape
    n_kv_heads = k.shape[1]
    kernels = _compile(
        q.device, "qsa_attend_rdna.cuh", dict(NKV = n_kv_heads, SCALE = float(sm_scale)), (),
        (("rtc", "qsa_union_attn", 8, 0),),
    )
    if kernels is None:
        return False
    kernels[0].launch(
        n_groups * n_kv_heads, [q, k, v, union_phys, union_masks, union_len, out, q.shape[0], pos0, max_u]
    )
    return True
