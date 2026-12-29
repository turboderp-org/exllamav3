"""
Tests for exllamav3.util.rtc: NVRTC / hipRTC discovery, in-memory header VFS,
process-safe disk cache, parallel precompile, occupancy query, direct Driver-API launch,
and cross-architecture offline compilation.
"""

import ctypes
import pytest
import torch

from exllamav3.util import rtc


_HEADER_MATH = """
#pragma once
__device__ __forceinline__ float add_bias(float x, float b) {
    return x * (float)(SCALE) + b;
}
"""

_KERNEL_SRC = """
#include "rtc_test_math.cuh"

extern "C" __global__ void scale_add(const float* __restrict__ x, float* __restrict__ y, float bias, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = add_bias(x[i], bias);
    }
}
"""


def test_rtc_compile_header_and_launch(device, tmp_path):
    cache_dir = str(tmp_path / "rtc_cache")
    rtc.clear_memory_cache()

    kern = rtc.compile_kernel(
        _KERNEL_SRC,
        "scale_add",
        block_dim = 128,
        defines = {"SCALE": 2.5},
        headers = {"rtc_test_math.cuh": _HEADER_MATH},
        device = device,
        cache_dir = cache_dir,
        use_cache = True,
    )

    n = 1025
    x = torch.randn(n, dtype = torch.float32, device = device)
    y = torch.empty_like(x)
    grid = (n + 127) // 128
    kern.launch(grid, [x, y, 3.25, n])
    torch.cuda.synchronize(device)

    expected = x * 2.5 + 3.25
    assert torch.allclose(y, expected, atol = 1e-6, rtol = 1e-6)

    occ = kern.max_active_blocks_per_sm()
    assert occ >= 1


def test_rtc_disk_and_memory_cache_hits(device, tmp_path):
    cache_dir = str(tmp_path / "rtc_cache")
    rtc.clear_memory_cache()
    before = rtc.cache_stats()

    # 1. Cold compile -> writes disk cache
    img1 = rtc.compile_image(
        _KERNEL_SRC,
        name = "scale_add.cu",
        defines = {"SCALE": 4.0},
        headers = {"rtc_test_math.cuh": _HEADER_MATH},
        device = device,
        cache_dir = cache_dir,
        use_cache = True,
    )
    after_cold = rtc.cache_stats()
    assert after_cold["compiles"] == before["compiles"] + 1

    # 2. Memory cache hit
    img2 = rtc.compile_image(
        _KERNEL_SRC,
        name = "scale_add.cu",
        defines = {"SCALE": 4.0},
        headers = {"rtc_test_math.cuh": _HEADER_MATH},
        device = device,
        cache_dir = cache_dir,
        use_cache = True,
    )
    after_mem = rtc.cache_stats()
    assert img2 == img1
    assert after_mem["mem_hits"] == after_cold["mem_hits"] + 1

    # 3. Drop memory cache -> disk cache hit (zero recompile)
    rtc.clear_memory_cache()
    img3 = rtc.compile_image(
        _KERNEL_SRC,
        name = "scale_add.cu",
        defines = {"SCALE": 4.0},
        headers = {"rtc_test_math.cuh": _HEADER_MATH},
        device = device,
        cache_dir = cache_dir,
        use_cache = True,
    )
    after_disk = rtc.cache_stats()
    assert img3 == img1
    assert after_disk["disk_hits"] == after_mem["disk_hits"] + 1
    assert after_disk["compiles"] == after_cold["compiles"]

    # 4. Changing a define invalidates the cache key
    img4 = rtc.compile_image(
        _KERNEL_SRC,
        name = "scale_add.cu",
        defines = {"SCALE": 5.0},
        headers = {"rtc_test_math.cuh": _HEADER_MATH},
        device = device,
        cache_dir = cache_dir,
        use_cache = True,
    )
    assert img4 != img1
    assert rtc.cache_stats()["compiles"] == after_cold["compiles"] + 1


def test_rtc_parallel_precompile_batch(device, tmp_path):
    cache_dir = str(tmp_path / "rtc_cache")
    rtc.clear_memory_cache()

    specs = [
        rtc.RTCSpec(
            source = _KERNEL_SRC,
            name = f"scale_add_{k}.cu",
            defines = {"SCALE": float(k)},
            headers = {"rtc_test_math.cuh": _HEADER_MATH},
        )
        for k in (1, 2, 3, 4, 2, 3)  # includes duplicates to verify dedup
    ]
    imgs = rtc.precompile_batch(specs, device = device, max_workers = 4, cache_dir = cache_dir, use_cache = True)
    assert len(imgs) == 6
    assert imgs[1] == imgs[4]
    assert imgs[2] == imgs[5]
    assert imgs[0] != imgs[1]


def test_rtc_compile_error_reports_log(device, tmp_path):
    bad_src = 'extern "C" __global__ void broken() { undeclared_symbol = 1; }'
    with pytest.raises(RuntimeError, match = "undeclared_symbol"):
        rtc.compile_image(bad_src, name = "broken.cu", device = device, cache_dir = str(tmp_path), use_cache = False)


def test_rtc_cross_arch_compile(tmp_path):
    """NVRTC / hipRTC can cross-compile for multiple target archs without those GPUs attached."""
    cache_dir = str(tmp_path / "rtc_cache")
    rtc.clear_memory_cache()
    archs = ("gfx1100", "gfx1201") if rtc.is_rocm() else ("sm_80", "sm_89", "sm_120")
    for arch in archs:
        img = rtc.compile_image(
            _KERNEL_SRC,
            name = "cross.cu",
            defines = {"SCALE": 1.5},
            headers = {"rtc_test_math.cuh": _HEADER_MATH},
            arch = arch,
            cache_dir = cache_dir,
            use_cache = True,
        )
        assert len(img) > 0
