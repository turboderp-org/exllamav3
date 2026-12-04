"""
Parity and dispatch checks for block-packed Hessian accumulation (hessian_packed.py), including the
cuBLAS FP32 SYRK fallback used on SM103 (GB300) to avoid the Triton _syrk_packed_kernel deadlock.
"""

import pytest
import torch

from exllamav3.modules.quant.exl3_lib import hessian_packed as hp


@pytest.mark.parametrize("n", [64, 96, 128, 192, 200])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half, torch.float32])
def test_accumulate_cublas_matches_pack_reference(n, dtype):
    gen = torch.Generator(device = "cpu").manual_seed(1234 + n)
    x1 = torch.randn((48, n), generator = gen, dtype = dtype)
    x2 = torch.randn((19, n), generator = gen, dtype = dtype)

    packed = torch.zeros(hp.packed_numel(n), dtype = torch.float32)
    hp._accumulate_cublas_(packed, x1)
    hp._accumulate_cublas_(packed, x2)
    hp._accumulate_cublas_(packed, x1[:0])

    ref = x1.float().T @ x1.float() + x2.float().T @ x2.float()
    torch.testing.assert_close(hp.unpack(packed, n), ref, rtol = 1e-4, atol = 1e-4)
    torch.testing.assert_close(packed, hp.pack(ref), rtol = 1e-4, atol = 1e-4)


def test_use_cublas_dispatch_sm103_and_env(monkeypatch):
    hp._DEVICE_CAP_CACHE.clear()
    monkeypatch.delenv("EXLLAMA_HESSIAN_CUBLAS", raising = False)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (10, 3))
    assert hp._use_cublas_accumulate(torch.device("cuda:0")) is True

    hp._DEVICE_CAP_CACHE.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (12, 0))
    assert hp._use_cublas_accumulate(torch.device("cuda:0")) is False

    monkeypatch.setenv("EXLLAMA_HESSIAN_CUBLAS", "1")
    assert hp._use_cublas_accumulate(torch.device("cuda:0")) is True

    monkeypatch.setenv("EXLLAMA_HESSIAN_CUBLAS", "0")
    hp._DEVICE_CAP_CACHE.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (10, 3))
    assert hp._use_cublas_accumulate(torch.device("cuda:0")) is False
