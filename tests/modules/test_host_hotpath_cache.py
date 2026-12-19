import torch
import pytest
from exllamav3.util.tensor import GTensorCache


def test_gtensor_cache_fast_path_and_string_key_compat():
    c = GTensorCache()
    dev = torch.device("cpu")
    a = c.get(dev, (4, 8), torch.float32, "tag_a")
    b = c.get(dev, (4, 8), torch.float32, "tag_a")
    assert a.data_ptr() == b.data_ptr()
    assert a.shape == (4, 8)
    # List shape works and resolves to same backing tensor
    d = c.get(dev, [4, 8], torch.float32, "tag_a")
    assert d.data_ptr() == a.data_ptr()

    # String keys preserved in .cache for callers/tests inspecting tags via "/"
    assert all(isinstance(k, str) for k in c.cache)
    assert {k.rsplit("/", 1)[-1] for k in c.cache} == {"tag_a"}

    # get_bucketed hits fast path and returns exact requested slice length
    x1 = c.get_bucketed(dev, 5, torch.float16, "buck")
    x2 = c.get_bucketed(dev, 7, torch.float16, "buck")
    x3 = c.get_bucketed(dev, 5, torch.float16, "buck")
    assert x1.shape == (5,) and x2.shape == (7,) and x3.shape == (5,)
    assert x1.data_ptr() == x2.data_ptr() == x3.data_ptr()
    assert {k.rsplit("/", 1)[-1] for k in c.cache} == {"tag_a", "buck"}

    # Edge cases: numel 0 and 1
    assert c.get_bucketed(dev, 0, torch.float32, "zero").shape == (0,)
    assert c.get_bucketed(dev, 1, torch.float32, "zero").shape == (1,)

    # drop_all invalidates both cache and _fast
    gen0 = c.gen
    c.drop_all()
    assert c.gen == gen0 + 1
    assert len(c.cache) == 0 and len(c._fast) == 0

    # Direct cache.clear() also invalidates _fast safely
    t1 = c.get(dev, (2,), torch.float32, "clr")
    c.cache.clear()
    t2 = c.get(dev, (2,), torch.float32, "clr")
    assert t2.shape == (2,)
    assert len(c.cache) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA/ROCm required")
def test_sliced_multilinear_c_ptrs_cache():
    from exllamav3.modules.multilinear import SlicedMultiLinear

    # Build a minimal SlicedMultiLinear instance without loading EXL3 weights
    sml = object.__new__(SlicedMultiLinear)
    sml.device = torch.device("cuda:0")
    sml.num_src = 2
    sml._out_features = (256, 128)
    sml.slice_targets = [0, 0, 1]
    sml.slice_offsets = [0, 128, 0]
    sml._c_ptrs_cache = {}

    o0 = torch.empty((4, 256), dtype = torch.float32, device = sml.device)
    o1 = torch.empty((4, 128), dtype = torch.float32, device = sml.device)
    p1 = sml.c_ptrs([o0, o1])
    p2 = sml.c_ptrs([o0, o1])
    assert p1 is p2
    expected = [o0.data_ptr(), o0.data_ptr() + 128 * 4, o1.data_ptr()]
    assert p1.cpu().tolist() == expected

    # Different dtype at a different buffer produces a fresh entry with updated stride
    o0_h = torch.empty((4, 256), dtype = torch.float16, device = sml.device)
    p3 = sml.c_ptrs([o0_h, o1])
    assert p3 is not p1
    assert p3.cpu().tolist() == [o0_h.data_ptr(), o0_h.data_ptr() + 128 * 2, o1.data_ptr()]

    sml.unload()
    assert len(sml._c_ptrs_cache) == 0

