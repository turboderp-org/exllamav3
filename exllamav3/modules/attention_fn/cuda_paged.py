"""
CUDA runtime-compiled (NVRTC via exllamav3/util/rtc.py) paged attention kernels for sm_80+
(Ampere, Ada, Hopper, Blackwell), writing the same partial_o / partial_ml layout as Triton
so BC_Attention graphs and Triton combine kernels stay unchanged.

- Decode (`rtc_kernels/paged_attn_quant.cuh`): quantized K/V caches (2..8 bits, mixed K/V),
  head_dim 128 or 256, sm_80+, register-only K/V unpacking with compile-time CAUSAL,
  WINDOW_LEFT (with split clamping), and SOFTCAP switches. Static per-head sinks work via
  the Triton combine kernel.
- Prefill (`rtc_kernels/paged_attn_tiles.cuh`): quantized (2..8 bits) and FP16 K/V caches,
  TMA cp.async.bulk on sm_90+ and cp.async.cg on sm_80..sm_89, with compile-time CAUSAL,
  WINDOW_LEFT, SOFTCAP, and static per-head sinks via Triton combine.
"""

import os
import torch

from ...constants import PAGE_SIZE
from ...ext import exllamav3_ext as ext
from ...util import rtc
from ...util.backend import CUDA_PAGED_QUANT, CUDA_PAGED_FP16_PREFILL, ROCM
from .smem import device_capability, smem_limit
from .windowed_prefill import attend_windows, visible_tokens

TILE = 64            # tokens, decode
WARPS = 4
UNPACK_WARPS = 4
_kernels = {}
_failed = False

_RTC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "exllamav3_ext",
    "rtc_kernels",
)


def _arch_ok(device) -> bool:
    if ROCM or _failed or PAGE_SIZE != 256:
        return False
    return device_capability(device) >= (8, 0)


def serves_decode(
    device,
    head_dim: int,
    k_bits: int,
    v_bits: int,
    *,
    q_len: int = 1,
    n_q_heads: int = 1,
    n_kv_heads: int = 1,
    page_size: int = PAGE_SIZE,
    causal: bool = True,
    window_left: int = -1,
    window_right: int = -1,
    softcap: float = 0.0,
) -> bool:
    """Whether the CUDA RTC decode split kernel covers and should serve this shape."""
    if not CUDA_PAGED_QUANT or not _arch_ok(device):
        return False
    if page_size != 256 or head_dim not in (128, 256):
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
    # At HD=128 with >=128 rows per KV head and no softcap, Triton's 128-row wide FP16-acc
    # decode kernel reads the KV cache once and beats splitting into two 64-row CUDA programs
    # by 15-22% across sm_86/sm_89/sm_120. EXL3_CUDA_PAGED_QUANT=2 overrides for testing.
    rows = q_len * (n_q_heads // n_kv_heads)
    if CUDA_PAGED_QUANT == 1 and head_dim == 128 and rows >= 128 and not softcap:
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
    """Whether the CUDA RTC windowed prefill kernels cover and should serve this shape."""
    if not _arch_ok(device) or page_size != 256 or head_dim not in (128, 256, 512):
        return False
    if causal:
        if window_right > 0:
            return False
    else:
        if window_right >= 0:
            return False

    quant = (k_bits > 0 or v_bits > 0)
    if quant:
        if not CUDA_PAGED_QUANT or not (2 <= k_bits <= 8 and 2 <= v_bits <= 8):
            return False
        # HD=256 and HD=512 win across sm_80+; HD=128 is flat/slower on sm_86/sm_89
        # and mixed on sm_120. =2 enables HD=128 for testing.
        if CUDA_PAGED_QUANT == 1 and head_dim not in (256, 512):
            return False
        return True
    else:
        if not CUDA_PAGED_FP16_PREFILL:
            return False
        # FP16 prefill wins over Triton at HD=256 and HD=512 across sm_80+.
        # At HD=128 Triton is already tied or faster unless forced (=2).
        if CUDA_PAGED_FP16_PREFILL == 1 and head_dim not in (256, 512):
            return False
        return True


def _compile(device, source: str, macros: dict, specs: tuple):
    """Compile (with persistent disk cache via util/rtc.py) and load kernels for one shape.

    `specs` is a tuple of `(kind, entry_name, warps, shared_bytes)` where `kind` is
    `"triton"` (ext.TritonKernel for BC_Attention graphs) or `"rtc"` (rtc.RTCKernel for
    eager Python launches). Returns None (and disables future attempts) on compiler failure.
    """
    global _failed
    dev = torch.device(device)
    key = (dev.index, source, tuple(sorted(macros.items())), specs)
    if key not in _kernels:
        try:
            with torch.cuda.device(dev):
                src_path = os.path.join(_RTC_DIR, source)
                defines = {k: repr(v) if isinstance(v, float) else str(v) for k, v in macros.items()}
                image = rtc.compile_files(
                    [src_path],
                    defines = defines,
                    options = ("-std=c++17",),
                    include_dirs = (_RTC_DIR,),
                    device = dev,
                )
                mod = None
                out = []
                for kind, name, warps, smem in specs:
                    if kind == "triton":
                        out.append(ext.TritonKernel(image, name, warps, smem))
                    else:
                        if mod is None:
                            mod = rtc.RTCModule(image, device = dev)
                        out.append(mod.get_kernel(name, warps * 32, shared_bytes = smem))
                _kernels[key] = out
        except (OSError, AttributeError, RuntimeError) as e:
            print(f" !! CUDA paged attention kernel not available, using Triton: {e}")
            _kernels[key], _failed = None, True
    return _kernels[key]


# ---- Decode

def _decode_shared_bytes(rows: int, head_dim: int) -> int:
    """sizeof(Shared) in paged_attn_quant.cuh"""
    return rows * (2 * head_dim + 2 * 2 * TILE + 8 + 4) + 16


def per_sm(device, rows: int, head_dim: int) -> int:
    """Decode programs an SM runs concurrently: a third only adds memory-wait latency."""
    return max(1, min(2, smem_limit(device) // _decode_shared_bytes(rows, head_dim)))


def decode_rows(rows: int, head_dim: int) -> int:
    """Rows per program for the (query, head) rows of one K/V head."""
    programs = -(-rows // (8192 // head_dim + 32))
    return -(-rows // (programs * 16)) * 16


def _decode_macros(head_dim: int, n_kv_heads: int, group: int, k_bits: int, v_bits: int,
                   scale: float, rows: int, q_len: int, causal: bool, window_left: int, softcap: float) -> dict:
    return dict(
        HD = head_dim,
        NKV = n_kv_heads,
        GROUP = group,
        KB = k_bits,
        VB = v_bits,
        SCALE = float(scale),
        ROWS = rows,
        QL = q_len,
        CAUSAL = 1 if causal else 0,
        WINDOW_LEFT = int(window_left) if window_left >= 0 else -1,
        SOFTCAP = float(softcap or 0.0),
    )


def compile_decode(device, c: dict):
    """Return an ext.TritonKernel for BC_Attention matching Triton split constexprs `c`, or None."""
    rows, head_dim = c["BLOCK_ROWS"], c["head_dim"]
    macros = _decode_macros(
        head_dim = head_dim,
        n_kv_heads = c["n_kv_heads"],
        group = c["n_q_heads"] // c["n_kv_heads"],
        k_bits = c["QCK"],
        v_bits = c["QCV"],
        scale = c["scale"],
        rows = rows,
        q_len = c["q_len"],
        causal = bool(c["CAUSAL"]),
        window_left = int(c["WINDOW_LEFT"]),
        softcap = float(c["SOFTCAP"]),
    )
    kernels = _compile(
        device,
        "paged_attn_quant.cuh",
        macros,
        (("triton", "paged_attn_quant", WARPS, _decode_shared_bytes(rows, head_dim)),),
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
    """Eager quantized-cache decode via CUDA RTC split kernel + Triton combine, or None on fallback."""
    import triton
    from .triton_paged import _get_h32, _paged_attn_decode_combine_kernel, combine_subtiles

    bsz, q_len, n_q_heads, head_dim = q.shape
    group = n_q_heads // n_kv_heads
    rows_total = q_len * group
    block_rows = decode_rows(rows_total, head_dim)
    h_blocks = triton.cdiv(rows_total, block_rows)
    programs = bsz * n_kv_heads * h_blocks

    macros = _decode_macros(
        head_dim = head_dim,
        n_kv_heads = n_kv_heads,
        group = group,
        k_bits = k_bits,
        v_bits = v_bits,
        scale = scale,
        rows = block_rows,
        q_len = q_len,
        causal = causal,
        window_left = window_left,
        softcap = softcap,
    )
    kernels = _compile(
        q.device,
        "paged_attn_quant.cuh",
        macros,
        (("rtc", "paged_attn_quant", WARPS, _decode_shared_bytes(block_rows, head_dim)),),
    )
    if kernels is None:
        return None
    k_split = kernels[0]

    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    target = per_sm(q.device, block_rows, head_dim) * sm_count
    num_pages_per_seq = block_table.shape[1]
    max_k_len = num_pages_per_seq * PAGE_SIZE + q_len
    if max_kv_len is not None:
        max_k_len = min(max_k_len, max_kv_len + q_len)
    eff_span = min(max_k_len, window_left + q_len + TILE) if window_left >= 0 else max_k_len
    splits = max(1, min(target // programs, triton.cdiv(eff_span, TILE), 128))
    split_len = triton.cdiv(triton.cdiv(max_k_len, splits), TILE) * TILE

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
    """Prefill attention over a quantized (2..8 bits) or FP16 (0 bits) paged cache, or None."""
    _, q_len, n_q_heads, head_dim = q.shape
    tokens = visible_tokens(block_table, q_len, max_kv_len)
    if tokens <= 512:
        return None     # over before two launches pay off

    quant = (k_bits > 0 and v_bits > 0)
    # 8 warps fill the registers of an SM; a short chunk needs fewer and leaves room for more programs.
    # For HD=512, pairs of warps cooperate per 16-row tile (DV_SPLIT=2) so each warp keeps 128 FP32 acc regs.
    if head_dim == 512:
        warps = 2 if q_len <= 16 else (4 if q_len <= 32 else 8)
        rows = (warps // 2) * 16
        tile, stages, psm = 16, 2, 1
        xchg_bytes = (warps // 2) * 4096
    else:
        warps = next((w for w in (2, 4) if q_len <= w * 4096 // head_dim), 8)
        rows = warps * 4096 // head_dim
        tile, stages, psm = (32, 256 // head_dim + 1, 1) if warps == 8 else (4096 // head_dim, 2, 3)
        xchg_bytes = 0
    is_tma = device_capability(q.device) >= (9, 0)
    smem = (stages * (tile * head_dim * 4 + (16 if is_tma else 0)) + xchg_bytes + 127) & -128
    if smem > smem_limit(q.device):
        return None

    macros = dict(
        HD = head_dim,
        NKV = n_kv_heads,
        GROUP = n_q_heads // n_kv_heads,
        KB = k_bits if quant else 0,
        VB = v_bits if quant else 0,
        SCALE = float(scale),
        WARPS = warps,
        TILE = tile,
        STAGES = stages,
        CAUSAL = 1 if causal else 0,
        WINDOW_LEFT = int(window_left) if window_left >= 0 else -1,
        SOFTCAP = float(softcap or 0.0),
    )
    pack_name = "paged_attn_unpack" if quant else "paged_attn_pack_fp16"
    kernels = _compile(
        q.device,
        "paged_attn_tiles.cuh",
        macros,
        (
            ("rtc", pack_name, UNPACK_WARPS, 0),
            ("rtc", "paged_attn_tiles", warps, smem),
        ),
    )
    if kernels is None:
        return None
    programs = 4 * psm * torch.cuda.get_device_properties(q.device).multi_processor_count
    return attend_windows(
        *kernels,
        rows,
        tile,
        programs,
        q,
        q,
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
