"""
Backend facts and the per-backend defaults the modules consult.

The tuning defaults and kernel selections the Python side decides differently between the CUDA and ROCm
builds live here, so the choices are reviewable in one place; the modules import these names rather than
testing torch.version.hip themselves. Environment overrides keep their existing names (doc/env_vars.md).
"""

import os
import torch

# True for a ROCm torch (HIP runtime); the C++ extension's USE_ROCM
ROCM = bool(torch.version.hip)

_gfx_arch_cache = {}


def gfx_arch(device) -> str:
    """ROCm: the device's gfx target without feature flags (e.g. "gfx1100"), for per-architecture tunings
    measured on that target; "" on CUDA"""
    if not ROCM:
        return ""
    idx = device.index if isinstance(device, torch.device) else device
    if idx is None:
        idx = torch.cuda.current_device()
    arch = _gfx_arch_cache.get(idx)
    if arch is None:
        arch = _gfx_arch_cache[idx] = torch.cuda.get_device_properties(idx).gcnArchName.split(":")[0]
    return arch


def _env(name: str, cuda, rocm):
    """Environment override, else the backend's default (returned as a string, like the override)"""
    return os.environ.get(name, str(rocm if ROCM else cuda))


# --- Tuning defaults --------------------------------------------------------------------------------------

# Q/K/V(/G/index) and GDN QKV+Z projections as one sliced GEMM bundle (mgemm)
QKV_SLICE = _env("EXL3_QKV_SLICE", 1, 1) != "0"

# int8-activation GEMV for mul1 tensors at small m (exl3_gemv_int8.cu, which holds the same default): off on
# ROCm, where the RDNA fdot2 GEMVs are faster at these shapes
INT8_GEMV_MODE = int(_env("EXL3_INT8_GEMV", 2, 0))

# INT8 tensor-core / WMMA prefill for mul1 tensors (igemm_had.cu on CUDA sm_80+, rocm/igemm_had_rocm.cu on RDNA3/4)
INT8_PREFILL_MODE = int(_env("EXL3_INT8_PREFILL", 1, 1))

# Runtime-compiled (NVRTC) paged attention kernels on CUDA sm_80+ (rtc_kernels/paged_attn_quant.cuh,
# paged_attn_tiles.cuh). 1: default heuristic (decode sm_80+ except HD=128 rows>=128; prefill HD=256/512
# on sm_80+); 2: force across all supported shapes (testing); 0: Triton.
CUDA_PAGED_QUANT = int(_env("EXL3_CUDA_PAGED_QUANT", 1, 0))
# FP16 paged prefill via paged_attn_tiles.cuh (1: HD=256 and 512 on sm_80+; 2: HD=128, 256, 512; 0: Triton)
CUDA_PAGED_FP16_PREFILL = int(_env("EXL3_CUDA_PAGED_FP16_PREFILL", 1, 0))

# Runtime-compiled (hipRTC) paged attention kernels on ROCm RDNA3/4 (gfx11*, gfx12*):
# rtc_kernels/attn_decode_rdna.cuh and attn_prefill_rdna.cuh. Legacy EXL3_ROCM_RDNA4_* aliases honored.
# RDNA_PREFILL: 1 enables HD=128/256 on gfx12* and HD=256 q_len<256 on gfx11*; 2 forces all shapes; 0: Triton.
RDNA_DECODE = (
    _env("EXL3_ROCM_RDNA_DECODE", 0, _env("EXL3_ROCM_RDNA4_DECODE", 0, 1)) != "0"
)
RDNA_PREFILL = int(
    _env("EXL3_ROCM_RDNA_PREFILL", 0, _env("EXL3_ROCM_RDNA4_PREFILL", 0, 1))
)
RDNA_FP16_PREFILL = int(_env("EXL3_ROCM_RDNA_FP16_PREFILL", 0, 1))

# Fused MoE prefill kernel: on RDNA3 and earlier the RDNA kernel (rocm/quant/exl3_moe_inner_rdna.cuh)
# pipelines and tiles rows up to 512 without the batched reconstruct tier. On RDNA4 (gfx12+) and CUDA,
# handing experts above 128 rows to the batched reconstruct tier (moe_batch_recon.py) is substantially
# faster (+15-31% prefill on gfx1201) and shrinks the fused-tier scratch buffers by 4x. Per-device
# helpers avoid initializing CUDA/HIP at import time; the module constants remain for compatibility.
MOE_FUSED_ROWS = int(_env("EXL3_MOE_FUSED_ROWS", 128, 512))
MOE_BATCH_RECON = _env("EXL3_MOE_BATCH_RECON", 1, 0) != "0"
MOE_MTILE = _env("EXL3_MOE_MTILE", 1, 0) != "0"


def moe_batch_recon(device = None) -> bool:
    """Whether the batched reconstruct tier handles MoE prefill experts above moe_fused_rows(device).
    Explicit EXL3_MOE_BATCH_RECON overrides; enabled by default on CUDA and RDNA4 (gfx12+), off on earlier ROCm."""
    env = os.environ.get("EXL3_MOE_BATCH_RECON")
    if env is not None:
        return env != "0"
    if not ROCM:
        return True
    if device is None and not torch.cuda.is_available():
        return False
    return gfx_arch(0 if device is None else device).startswith("gfx12")


def moe_fused_rows(device = None) -> int:
    """Fused MoE prefill row cap per expert before handing off to batched/per-expert reconstruct.
    Explicit EXL3_MOE_FUSED_ROWS overrides; 128 on CUDA and RDNA4 (gfx12+), 512 on earlier ROCm."""
    env = os.environ.get("EXL3_MOE_FUSED_ROWS")
    if env is not None:
        return int(env)
    if not ROCM:
        return 128
    if device is None and not torch.cuda.is_available():
        return 512
    return 128 if gfx_arch(0 if device is None else device).startswith("gfx12") else 512

# CPU MoE handoff (model/moe_cpu_host.py, cpu/moe_handoff.cu): stream memory operations for the flag waits and
# writes on CUDA. On ROCm, hipStreamWriteValue64 / hipStreamWaitValue64 do not reliably order the slot copies
# against the flags (the worker or the GPU can read data from before the handoff), so ROCm uses the flag
# kernels (system-scope release / acquire), which are exact there and no slower
MOE_MEMOPS = _env("EXL3_MOE_MEMOPS", 1, 0) != "0"

# mHC launch-count folds at decode row counts (hc_mix_fused, hc_fuse.cuh): apply_ deferred into the next
# site's mix, the following RMSNorm run inside its finalize. Bit-identical to the unfused launches; wins on
# CUDA for R <= 8 (+6-11% at R = 1, neutral/slower past R = 8 due to 1-block/row norm) and up to R <= 32 on
# ROCm where per-launch overhead dominates
HC_FOLD = _env("EXL3_HC_FOLD", 1, 1) != "0"
HC_FOLD_MAX_R = 32 if ROCM else 8

# Largest batch that takes the decode paths running a layer's attention, GDN, MLP or MoE as one C++ call. At
# most MAX_BSZ of BC_Attention and BC_GatedDeltaNetSplit and MAX_BSZN of mlp.h, which are the same on every
# backend. ROCm stops at 8, where its own multi-row decode kernels end
DECODE_MAX_BSZ = 8 if ROCM else 32

# Split-decode attention (triton_paged.py, bc_attn.py): AMD's Triton backend runs the split kernel at
# 8 warps / 1 stage without spilling to scratch, where 4 / 2 does. gfx1100 is measured separately: at
# head_dim <= 128 a 32-key tile at 2 warps / 2 stages beats the 8192 / head_dim tile across context
# lengths (more splits at short contexts, far fewer stalls at long ones); the QSA sparse split kernel
# keeps the pair below
ATTN_SPLIT_WARPS_STAGES = (8, 1) if ROCM else (4, 2)


def attn_decode_config(device, hd_pad: int) -> tuple[int, int, int]:
    """(block_n, num_warps, num_stages) for the paged decode attention split kernel; block_n is the
    kv tile, the top of the shared-memory ladder on devices that cannot hold it"""
    if hd_pad <= 128 and gfx_arch(device) == "gfx1100":
        return 32, 2, 2
    return max(16, 8192 // hd_pad), *ATTN_SPLIT_WARPS_STAGES


# --- Turing (sm_75) prefill ---------------------------------------------------------------------------------
#
# Triton lowers tl.dot to scalar FMA on sm_75 (no tensor-core path for that target), so the paged prefill
# kernels run at a small fraction of the part's HMMA rate and prefill time grows linearly with context. On
# sm_75 a prefill chunk attends over a dense fp16 copy of its window instead: the quantized-cache staging
# pass (which dequantizes the referenced window anyway) or a gather of fp16 pages, then PyTorch's
# memory-efficient SDPA (cutlass FMHA, tensor cores), or the fa75 kernel (exllamav3_ext/turing) for head_dim
# 256 where the cutlass kernel is slow. Decode and draft verification stay on the Triton kernels, which read
# the packed cache directly. EXL3_SDPA_PREFILL / EXL3_FA75 force either path on or off on any CUDA device

_cc_cache = {}
_l2_cache = {}


def compute_capability(device) -> tuple[int, int]:
    """(major, minor) of a CUDA device; (0, 0) on ROCm, where the HIP major is a gfx generation"""
    if ROCM:
        return (0, 0)
    idx = device.index if isinstance(device, torch.device) else device
    if idx is None:
        idx = torch.cuda.current_device()
    cc = _cc_cache.get(idx)
    if cc is None:
        cc = _cc_cache[idx] = torch.cuda.get_device_capability(idx)
    return cc


def l2_cache_size(device) -> int:
    """L2 cache size in bytes for the given CUDA/HIP device."""
    idx = device.index if isinstance(device, torch.device) else device
    if idx is None:
        idx = torch.cuda.current_device()
    sz = _l2_cache.get(idx)
    if sz is None:
        sz = _l2_cache[idx] = int(torch.cuda.get_device_properties(idx).L2_cache_size)
    return sz


def auto_reconstruct_threshold(device, in_features: int, out_features: int, int8_prefill: bool) -> int:
    """Row threshold at or below which LinearEXL3 uses the quantized GEMM/GEMV path (exl3_gemm) instead
    of reconstructing weights + running dense GEMM (INT8 prefill or FP16 reconstruct + hgemm_recon).

    Tuned per architecture, reconstruct path (INT8 vs FP16), and whether the reconstructed weight matrix
    fits inside ~60% of the GPU's L2 cache. CUDA values sit on exl3_gemm's 128-row M-tile boundaries to
    avoid launching an extra partial tile wave (e.g. 129..144). Override with EXL3_RECONSTRUCT_THRESHOLD."""
    env = os.environ.get("EXL3_RECONSTRUCT_THRESHOLD")
    if env is not None and env.strip():
        return int(env)
    if isinstance(device, torch.device) and device.type != "cuda":
        return 128
    if ROCM:
        return 64 if int8_prefill else 96
    cc = compute_capability(device)
    if cc < (8, 0):
        return 256
    elem_bytes = 1 if int8_prefill else 2
    l2_fit = (in_features * out_features * elem_bytes) <= int(0.6 * l2_cache_size(device))
    if cc == (8, 9):
        # Ada (e.g. RTX 4090): 2x Ampere Tensor Core rate at 1 TB/s VRAM; L2-spilling reconstruct stays
        # DRAM-bound while exl3_gemm scales with compute, pushing the crossover well above 128.
        return (128 if l2_fit else 256) if int8_prefill else (128 if l2_fit else 512)
    if cc < (9, 0):
        # Ampere (sm_80..sm_87, e.g. RTX 3090/3090 Ti)
        return 128 if int8_prefill else 384
    # Hopper / Blackwell (sm_90+, e.g. RTX 5090 / RTX PRO 6000)
    return 128 if int8_prefill else (128 if l2_fit else 256)


def _sm75_switch(name: str, device) -> bool:
    env = os.environ.get(name)
    if env is not None:
        return env.strip().lower() not in ("0", "", "false", "off", "no")
    return compute_capability(device) == (7, 5)


def sdpa_prefill(device) -> bool:
    """Prefill chunks attend over a dense fp16 window with SDPA / fa75 (sm_75 default; EXL3_SDPA_PREFILL)"""
    return _sm75_switch("EXL3_SDPA_PREFILL", device)


def fa75_prefill(device) -> bool:
    """The fa75 kernel for head_dim 256 on that path (sm_75 default; EXL3_FA75)"""
    return _sm75_switch("EXL3_FA75", device)


def qc_prefill_two_pass_min_q(device) -> int:
    """Query length from which quantized-cache prefill stages the window as fp16 (triton_paged.py):
    EXL3_QC_PF_TWO_PASS_MIN_Q, else 9 where the window path takes every prefill chunk, else 256"""
    env = os.environ.get("EXL3_QC_PF_TWO_PASS_MIN_Q")
    if env is not None:
        return int(env)
    return 9 if sdpa_prefill(device) else 256


# DSA decode (bc_dsa.py, bc_mla.py, dsa_triton.py): the MQA split kernel (dsa_mqa.py) where the shape allows
# it on ROCm, fewer key splits per row, and upstream's split kernel at 8 warps (spills far less to scratch on
# these parts) where it does not
DSA_MQA = ROCM
DSA_N_SPLITS = 8 if ROCM else 16
DSA_SPLIT_WARPS = 8 if ROCM else 4
