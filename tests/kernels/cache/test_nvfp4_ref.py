"""
Torch reference quantizer for the NVFP4 KV cache (vLLM Qwen 4 `_store_qat_row` format): 16-value blocks, one E4M3 scale
per block, E2M1 codes by a threshold sum, low nibble = even index.
"""

import pytest
import torch

from testlib.nvfp4 import nvfp4_quant_ref, nvfp4_dequant_ref

pytestmark = pytest.mark.nogpu


def test_ref_golden_block():
    x = torch.tensor([6, -3, 1.5, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.0, 0, 0, 0, 0, 0.1])
    p, s = nvfp4_quant_ref(x)
    assert s.tolist() == [0x38]                       # e4m3(1.0)
    codes = [(b >> sh) & 0xF for b in p.tolist() for sh in (0, 4)]
    # ties: 0.25->0, 0.75->2(1.0), 1.25->2, 1.75->4(2.0), 2.5->4, 3.5->6(4.0), 5.0->6
    assert codes == [7, 0xD, 3, 0, 2, 2, 4, 4, 6, 6, 0x8, 0, 0, 0, 0, 0]


def test_ref_scale_clamps():
    assert nvfp4_quant_ref(torch.zeros(16))[1].item() == 0x01           # 2^-9, smallest subnormal
    assert nvfp4_quant_ref(torch.full((16,), 60000.))[1].item() == 0x7E  # 448
    assert nvfp4_quant_ref(torch.tensor([float("inf")] + [0.] * 15))[1].item() == 0x7F
    assert nvfp4_quant_ref(torch.tensor([float("nan")] + [1.] * 15))[0][0].item() & 0xF == 0  # vLLM: NaN fails every compare


def test_ref_dequant_inverts_on_grid():
    torch.manual_seed(0); x = torch.randn(64, 256).half()
    p, s = nvfp4_quant_ref(x); y = nvfp4_dequant_ref(p, s)
    p2, s2 = nvfp4_quant_ref(y)
    assert torch.equal(p, p2) and torch.equal(s, s2)                     # idempotent
