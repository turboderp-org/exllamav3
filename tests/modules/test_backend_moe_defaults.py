import torch
import pytest
from exllamav3.util import backend


def test_moe_defaults_env_overrides(monkeypatch):
    monkeypatch.setenv("EXL3_MOE_BATCH_RECON", "0")
    monkeypatch.setenv("EXL3_MOE_FUSED_ROWS", "256")
    assert backend.moe_batch_recon(0) is False
    assert backend.moe_fused_rows(0) == 256

    monkeypatch.setenv("EXL3_MOE_BATCH_RECON", "1")
    monkeypatch.setenv("EXL3_MOE_FUSED_ROWS", "64")
    assert backend.moe_batch_recon(0) is True
    assert backend.moe_fused_rows(0) == 64


def test_moe_defaults_by_arch(monkeypatch):
    monkeypatch.delenv("EXL3_MOE_BATCH_RECON", raising = False)
    monkeypatch.delenv("EXL3_MOE_FUSED_ROWS", raising = False)

    monkeypatch.setattr(backend, "ROCM", False)
    assert backend.moe_batch_recon(0) is True
    assert backend.moe_fused_rows(0) == 128

    monkeypatch.setattr(backend, "ROCM", True)
    monkeypatch.setattr(backend, "gfx_arch", lambda dev = 0: "gfx1201")
    assert backend.moe_batch_recon(0) is True
    assert backend.moe_fused_rows(0) == 128

    monkeypatch.setattr(backend, "gfx_arch", lambda dev = 0: "gfx1200")
    assert backend.moe_batch_recon(0) is True
    assert backend.moe_fused_rows(0) == 128

    monkeypatch.setattr(backend, "gfx_arch", lambda dev = 0: "gfx1100")
    assert backend.moe_batch_recon(0) is False
    assert backend.moe_fused_rows(0) == 512
