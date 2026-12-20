"""
Turing (sm_75) configuration gating and CUDA kernel dispatch guard contracts.

Runs without a GPU: mocks CUDA visibility / compute capability to verify InferParams threshold gating on
sm_75-only, sm_80+, mixed-arch, and CPU-only hosts, and verifies static SMEM / PTX / dispatch contracts
in the modified CUDA sources.
"""

import pathlib
import re
import sys
import types

import pytest

from exllamav3.model import config as cfg_mod
from exllamav3.model.config import InferParams

pytestmark = pytest.mark.nogpu

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXT_DIR = REPO_ROOT / "exllamav3" / "exllamav3_ext"


def _patch_cuda(monkeypatch, caps: list[tuple[int, int]], *, available: bool | None = None, int8_mode: int = 2):
    if available is None:
        available = bool(caps)
    monkeypatch.setattr(cfg_mod, "INT8_GEMV_MODE", int8_mode)
    monkeypatch.setattr(cfg_mod.torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(cfg_mod.torch.cuda, "device_count", lambda: len(caps))
    monkeypatch.setattr(
        cfg_mod,
        "compute_capability",
        lambda dev: caps[dev.index if hasattr(dev, "index") and dev.index is not None else int(dev)],
    )


def _clear_mgemm_env(monkeypatch):
    monkeypatch.delenv("EXL3_MGEMM_K_THRESHOLD", raising = False)
    monkeypatch.delenv("EXL3_MGEMM_N_THRESHOLD", raising = False)


def test_infer_params_disables_int8_thresholds_without_cuda(monkeypatch):
    _clear_mgemm_env(monkeypatch)
    _patch_cuda(monkeypatch, [], available = False, int8_mode = 2)
    ip = InferParams()
    assert ip.mgemm_K_threshold == 0
    assert ip.mgemm_n_threshold == 0
    assert ip.use_mgemm(K = 4, out_features = 16384, mul1 = True, device = "cuda:0") is True


def test_infer_params_disables_int8_thresholds_on_sm75_only(monkeypatch):
    _clear_mgemm_env(monkeypatch)
    _patch_cuda(monkeypatch, [(7, 5), (7, 5)], int8_mode = 2)
    ip = InferParams()
    assert ip.mgemm_K_threshold == 0
    assert ip.mgemm_n_threshold == 0
    assert ip.use_mgemm(K = 3, out_features = 12288, mul1 = True, device = "cuda:0") is True
    assert ip.use_mgemm(K = 4, out_features = 16384, mul1 = True, device = "cuda:1") is True


def test_infer_params_enables_int8_thresholds_on_sm80_plus(monkeypatch):
    _clear_mgemm_env(monkeypatch)
    _patch_cuda(monkeypatch, [(8, 6)], int8_mode = 2)
    ip = InferParams()
    assert ip.mgemm_K_threshold == 6
    assert ip.mgemm_n_threshold == 8192


def test_infer_params_respects_int8_mode_zero(monkeypatch):
    _clear_mgemm_env(monkeypatch)
    _patch_cuda(monkeypatch, [(8, 6)], int8_mode = 0)
    ip = InferParams()
    assert ip.mgemm_K_threshold == 0
    assert ip.mgemm_n_threshold == 0


def test_infer_params_env_override_on_sm80_plus(monkeypatch):
    monkeypatch.setenv("EXL3_MGEMM_K_THRESHOLD", "4")
    monkeypatch.setenv("EXL3_MGEMM_N_THRESHOLD", "4096")
    _patch_cuda(monkeypatch, [(8, 6)], int8_mode = 2)
    ip = InferParams()
    assert ip.mgemm_K_threshold == 4
    assert ip.mgemm_n_threshold == 4096
    assert ip.mgemm_K_env is True


def test_use_mgemm_mixed_arch_keeps_sm75_fused(monkeypatch):
    _clear_mgemm_env(monkeypatch)
    _patch_cuda(monkeypatch, [(8, 6), (7, 5)], int8_mode = 2)

    fake_ext_mod = types.ModuleType("exllamav3.ext")
    fake_ext_mod.exllamav3_ext = types.SimpleNamespace(exl3_gemv_int8_max_k = lambda idx: 5)
    monkeypatch.setitem(sys.modules, "exllamav3.ext", fake_ext_mod)

    ip = InferParams()
    assert ip.mgemm_K_threshold == 6
    assert ip.mgemm_n_threshold == 8192
    # sm_86 wide mul1 layer below K cap can unfuse for int8 GEMV
    assert ip.use_mgemm(K = 4, out_features = 12288, mul1 = True, device = "cuda:0") is False
    # sm_75 declines exl3_gemv_int8, so it must keep fused MGEMM even on a mixed-arch host
    assert ip.use_mgemm(K = 4, out_features = 12288, mul1 = True, device = "cuda:1") is True
    # Non-mul1 tensors always stay fused
    assert ip.use_mgemm(K = 4, out_features = 12288, mul1 = False, device = "cuda:0") is True


def test_dp4a_smem_guard_uses_device_smem_max():
    src = (EXT_DIR / "quant" / "exl3_moe_coop_dp4a.cu").read_text(encoding = "utf-8")
    assert "if (smem > 98 * 1024)" not in src
    assert src.count("DevCtx::instance().get_smem_max(device)") == 2
    assert src.count("if (smem > smem_max)") == 4


def test_hgemm_f16acc_sm75_dispatch_and_smem_budget():
    src = (EXT_DIR / "hgemm_f16acc.cu").read_text(encoding = "utf-8")
    assert "major * 10 + minor < 75" in src
    assert "constexpr int SM75_MIN_ROWS = 96, SM75_MAX_ROWS = 128;" in src
    assert "else if (major == 7 && minor == 5)" in src
    assert "if (batch != 1 || M < SM75_MIN_ROWS || M > SM75_MAX_ROWS) return false;" in src
    assert "blocks * 2 >= props->multiProcessorCount && blocks <= props->multiProcessorCount" in src
    assert src.count("props->major * 10 + props->minor >= 75") == 2
    assert "if (props->major == 7 && props->minor == 5) launch_config<OUT_F32, 64, true>" in src
    assert "uint4 v = make_uint4(0u, 0u, 0u, 0u);" in src
    assert src.count("#elif __CUDA_ARCH__ >= 750") == 2
    assert src.count("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16") == 2
    assert src.count("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32") == 2
    assert "TORCH_CHECK(CF::SMEM_BYTES <= (size_t) smem_max" in src
    # Verify Config<64, true> fits comfortably within sm_75's 64 KiB cap (48 KiB < 64 KiB)
    bm, bn, bk, pad, stages = 128, 64, 64, 0, 2
    smem_64_tuned = stages * (bm * (bk + pad) + bk * (bn + pad)) * 2
    assert smem_64_tuned == 49152
    assert smem_64_tuned <= 64 * 1024
    # Config<128, true> hits the exact 64 KiB cap (legal but loses to cuBLAS across 72/72 shapes on 2080 Ti)
    smem_128_tuned = stages * (bm * (bk + pad) + bk * (128 + pad)) * 2
    assert smem_128_tuned == 65536 == 64 * 1024
    # Confirm Config<128, false> exceeds sm_75's 64 KiB cap
    smem_128_untuned = stages * (bm * (bk + 8) + bk * (128 + 8)) * 2
    assert smem_128_untuned == 71680 > 64 * 1024


def test_exl3_gemm_h_acc_enables_sm75_with_override():
    src = (EXT_DIR / "quant" / "exl3_gemm_inner.cuh").read_text(encoding = "utf-8")
    assert re.search(r"#ifndef\s+EXL3_GEMM_H_ACC\s+#if\s+defined\(__CUDA_ARCH__\)\s+&&\s+\(__CUDA_ARCH__\s*==\s*860\s*\|\|\s*__CUDA_ARCH__\s*==\s*750\)", src)
