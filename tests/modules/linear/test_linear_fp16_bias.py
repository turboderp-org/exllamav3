"""
Regression tests for bias handling in Linear.load_fp16 and LinearFP16Packed:
- the 2D block-scaled (E8M0) branch of Linear.load_fp16 must load `.bias` on both the eager and
  packed_fp16_source paths instead of hardcoding bias=None;
- LinearFP16Packed must apply `global_scale` (from `Linear.weight_scale`) to `bias` as well as
  weights, matching eager LinearFP16 in forward() and get_tensors().
"""

from types import SimpleNamespace

import pytest
import torch

from exllamav3.modules import Linear
from exllamav3.modules.quant import fp16 as fp16_mod
from exllamav3.modules.quant.fp16 import LinearFP16, LinearFP16Packed, PackedSegment

KEY = "model.layers.0.mlp.up_proj"
pytestmark = pytest.mark.nogpu


@pytest.fixture(autouse = True)
def _stub_bc(monkeypatch):
    monkeypatch.setattr(fp16_mod.ext, "BC_LinearFP16", lambda *args, **kwargs: None, raising = False)


class _FakeTensorCollection:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self._tensors = tensors

    def has_tensor(self, key: str) -> bool:
        return key in self._tensors

    def has_tensor_group(self, key, subkeys) -> bool:
        if isinstance(key, list):
            return False
        for s in subkeys:
            if isinstance(s, list):
                if all(self.has_tensor(key + "." + item) for item in s):
                    return True
            elif self.has_tensor(key + "." + s):
                return True
        return False

    def get_tensor(
        self,
        key: str,
        device = None,
        optional: bool = False,
        float2half: bool = False,
        transpose: bool = False,
        pad_to = None,
        **kwargs,
    ):
        t = self._tensors.get(key)
        if t is None:
            if optional:
                return None
            raise KeyError(key)
        if float2half and t.dtype in (torch.float, torch.bfloat16):
            t = t.half()
        if pad_to is not None and tuple(t.shape) != tuple(pad_to):
            padded = torch.zeros(pad_to, dtype = t.dtype, device = t.device)
            slices = tuple(slice(0, s) for s in t.shape)
            padded[slices] = t
            t = padded
        if transpose:
            t = t.T.contiguous()
        return t.to(device) if device is not None else t


def _make_linear(tensors, k, n, *, packed_fp16_source: bool, weight_scale: float = 1.0):
    stc = _FakeTensorCollection(tensors)
    cfg = SimpleNamespace(
        stc = stc,
        max_output_size = None,
        infer_params = SimpleNamespace(packed_fp16_source = packed_fp16_source),
    )
    return Linear(cfg, KEY, k, n, weight_scale = weight_scale)


@pytest.mark.parametrize("weight_scale", [1.0, 2.0])
def test_load_fp16_e8m0_loads_bias_for_eager_and_packed(weight_scale):
    """The 2D E8M0 block-scaled branch in Linear.load_fp16 must preserve `.bias` in both eager
    and packed_fp16_source modes."""
    gen = torch.Generator().manual_seed(7)
    k, n = 128, 128
    w_fp8 = (torch.randn((n, k), generator = gen) * 0.5).to(torch.float8_e4m3fn)
    scale = torch.randint(122, 130, (n // 128, k // 128), dtype = torch.uint8, generator = gen)
    bias = torch.randn((n,), generator = gen).half()
    tensors = {
        f"{KEY}.weight": w_fp8,
        f"{KEY}.scale": scale,
        f"{KEY}.bias": bias,
    }

    eager = _make_linear(tensors, k, n, packed_fp16_source = False, weight_scale = weight_scale)
    packed = _make_linear(tensors, k, n, packed_fp16_source = True, weight_scale = weight_scale)
    assert eager.load_fp16(KEY)
    assert packed.load_fp16(KEY)

    assert isinstance(eager.inner, LinearFP16) and not isinstance(eager.inner, LinearFP16Packed)
    assert isinstance(packed.inner, LinearFP16Packed)
    expected_bias = (bias.float() * weight_scale).half()
    assert eager.inner.bias is not None
    assert packed.inner.bias is not None
    assert torch.equal(eager.inner.bias, expected_bias)
    assert torch.equal(packed.inner.bias, expected_bias)
    assert torch.equal(eager.inner.get_weight_tensor(), packed.inner.get_weight_tensor())

    x = torch.randn((2, 4, k), generator = gen).half()
    with torch.inference_mode():
        assert torch.equal(eager.inner.forward(x, {}), packed.inner.forward(x, {}))

    t_eager = eager.inner.get_tensors(KEY)
    t_packed = packed.inner.get_tensors(KEY)
    assert torch.equal(t_packed[f"{KEY}.bias"], t_eager[f"{KEY}.bias"])


@pytest.mark.parametrize("weight_scale", [2.0, 0.25])
def test_packed_fp16_scales_bias_by_global_scale(weight_scale):
    """LinearFP16Packed with global_scale != 1.0 must scale bias identically to eager LinearFP16."""
    gen = torch.Generator().manual_seed(13)
    k, n = 128, 128
    w_fp8 = (torch.randn((n, k), generator = gen) * 0.5).to(torch.float8_e4m3fn)
    ws = torch.rand((n, 1), generator = gen) * 0.2 + 0.05
    bias_f32 = torch.randn((n,), generator = gen).float()
    tensors = {
        f"{KEY}.weight": w_fp8,
        f"{KEY}.weight_scale": ws,
        f"{KEY}.bias": bias_f32,
    }

    eager = _make_linear(tensors, k, n, packed_fp16_source = False, weight_scale = weight_scale)
    packed = _make_linear(tensors, k, n, packed_fp16_source = True, weight_scale = weight_scale)
    assert eager.load_fp16(KEY)
    assert packed.load_fp16(KEY)

    assert isinstance(packed.inner, LinearFP16Packed)
    assert eager.inner.bias is not None and packed.inner.bias is not None
    assert torch.equal(packed.inner.bias, eager.inner.bias)
    assert torch.equal(packed.inner.get_weight_tensor(), eager.inner.get_weight_tensor())

    x = torch.randn((2, 4, k), generator = gen).half()
    with torch.inference_mode():
        y_eager = eager.inner.forward(x, {})
        y_packed = packed.inner.forward(x, {})
    assert torch.equal(y_packed, y_eager)

    t_eager = eager.inner.get_tensors(KEY)
    t_packed = packed.inner.get_tensors(KEY)
    assert torch.equal(t_packed[f"{KEY}.bias"], t_eager[f"{KEY}.bias"])


def test_packed_fp16_direct_constructor_scales_bias():
    """Direct LinearFP16Packed construction with global_scale != 1.0 scales bias consistently."""
    gen = torch.Generator().manual_seed(29)
    n, k = 32, 64
    w_fp4 = torch.randint(-128, 128, (n, k // 2), dtype = torch.int8, generator = gen)
    scale = torch.randint(124, 130, (n, k // 32), dtype = torch.uint8, generator = gen)
    bias = torch.randn((n,), generator = gen).half()
    seg = PackedSegment(w_fp4, scale, 1)

    mod_unit = LinearFP16Packed(k, n, [seg], bias.clone(), lambda t: t, global_scale = 1.0)
    mod_scaled = LinearFP16Packed(k, n, [seg], bias.clone(), lambda t: t, global_scale = 3.5)

    expected_bias = (bias.float() * 3.5).half()
    assert torch.equal(mod_scaled.bias, expected_bias)
    x = torch.randn((2, k), generator = gen).half()
    with torch.inference_mode():
        y_unit = mod_unit.forward(x, {})
        y_scaled = mod_scaled.forward(x, {})
    expected_w = (mod_unit.get_weight_tensor().float() * 3.5).half()
    expected_y = torch.matmul(x, expected_w) + expected_bias
    assert torch.equal(y_scaled, expected_y)
    assert not torch.equal(y_scaled, y_unit)
