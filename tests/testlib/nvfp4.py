"""
Torch reference for the NVFP4 KV cache format (vLLM Qwen 4 `_store_qat_row`): blocks of 16 values along the last dim,
one E4M3 scale byte per block, E2M1 codes by threshold sum (ties as in vLLM), low nibble = even index.
"""

import torch

_LUT = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
_THRESH = [(0.25, False), (0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True), (5.0, False)]  # (t, inclusive)


def nvfp4_quant_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x: [..., D] half|float, D % 16 == 0 -> (packed uint8 [..., D//2], scales uint8 [..., D//16])"""
    *lead, D = x.shape
    assert D % 16 == 0
    xb = x.float().reshape(*lead, D // 16, 16)
    a = xb.abs()
    amax = torch.where(a.isnan(), torch.full_like(a, float("inf")), a).amax(dim = -1)   # codes still see the NaN
    s8 = torch.clamp(amax * torch.tensor(1.0 / 6.0, dtype = torch.float32), 2 ** -9, 448).to(torch.float8_e4m3fn)
    scales = s8.view(torch.uint8).clone()
    scales[~torch.isfinite(amax)] = 0x7F
    s = s8.float().unsqueeze(-1)
    code = torch.zeros_like(xb, dtype = torch.uint8)
    for t, incl in _THRESH:
        code += ((a >= t * s) if incl else (a > t * s)).to(torch.uint8)
    sign = torch.signbit(xb).to(torch.uint8)
    code = code | (sign << 3)
    code = code.reshape(*lead, D // 2, 2)
    packed = code[..., 0] | (code[..., 1] << 4)
    return packed, scales


def nvfp4_dequant_ref(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """packed uint8 [..., D//2], scales uint8 [..., D//16] -> half [..., D]"""
    *lead, H = packed.shape
    lut = torch.tensor(_LUT, dtype = torch.float32, device = packed.device)
    nib = torch.stack([packed & 0xF, packed >> 4], dim = -1).reshape(*lead, H // 8, 16).long()
    val = lut[nib & 7] * torch.where((nib & 8) != 0, -1.0, 1.0)
    val = val * scales.view(torch.float8_e4m3fn).float().unsqueeze(-1)
    return val.reshape(*lead, H * 2).half()
