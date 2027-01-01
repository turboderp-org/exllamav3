"""
Phase 0 tests for NVRTC / hipRTC runtime compilation:
- Python exllamav3.util.rtc: library discovery, in-memory header VFS, atomic disk/memory cache,
  parallel precompile batch, compile error logs, Driver-API launch & occupancy.
- C++ ext.RTCKernel: Driver-API launch, occupancy query, Graph capture + param-patched replay,
  and C++ rtc_get_or_compile cold-miss callback + hot C++ cache hit.
- Self-contained rtc_headers/ (rtc_types, rtc_fp16, rtc_ptx, rtc_codebook):
  bit-exact EXL3 codebook parity across all 65,536 indices (cb=0, 1, 2), BF16/PTX/MMA checks,
  and cross-architecture compile-matrix verification (sm_75..sm_120 on CUDA, gfx1030..gfx1201 on ROCm).
"""

import pytest
import torch

from exllamav3.ext import exllamav3_ext as ext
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

_HEADERS_SMOKE_SRC = """
#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"
#include "rtc_codebook.cuh"

extern "C" __global__ void test_codebook_all(
    u16* __restrict__ out_single,
    u32* __restrict__ out_pair,
    int cb_mode
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 65536) {
        rtc_half h;
        if (cb_mode == 0)      h = rtc_decode_3inst<0>((u32) idx);
        else if (cb_mode == 1) h = rtc_decode_3inst<1>((u32) idx);
        else                   h = rtc_decode_3inst<2>((u32) idx);
        out_single[idx] = rtc_u16_from_h(h);
    }
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < 32768) {
        u32 a = (u32)(p * 2), b = (u32)(p * 2 + 1);
        rtc_half2 h2;
        if (cb_mode == 0)      h2 = rtc_decode_3inst_2<0>(a, b);
        else if (cb_mode == 1) h2 = rtc_decode_3inst_2<1>(a, b);
        else                   h2 = rtc_decode_3inst_2<2>(a, b);
        out_pair[p] = rtc_u32_from_h2(h2);
    }
}

extern "C" __global__ void test_primitives(
    const u32* __restrict__ a,
    const u32* __restrict__ b,
    u32* __restrict__ out_perm,
    u32* __restrict__ out_shf,
    u32* __restrict__ out_dp4a_uu,
    i32* __restrict__ out_dp4a_us,
    const float* __restrict__ f_in,
    u16* __restrict__ bf16_out,
    float* __restrict__ f_roundtrip,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out_perm[i] = rtc_byte_perm(a[i], b[i], 0x5410u);
    out_shf[i] = rtc_shf_r_wrap(a[i], b[i], (u32)(i & 31));
    out_dp4a_uu[i] = rtc_dp4a_uu(a[i], b[i], 17u);
    out_dp4a_us[i] = rtc_dp4a_us(a[i], b[i], -13);
    u16 bf = rtc_f_to_bf16(f_in[i]);
    bf16_out[i] = bf;
    f_roundtrip[i] = rtc_bf16_to_f(bf);
}

#if !RTC_ROCM
extern "C" __global__ void test_mma_identity(float* __restrict__ out_c) {
    // 16x8x16 MMA of all-1.0 fp16 matrices -> every element of C should equal 16.0
    int lane = threadIdx.x & 31;
    u32 one2 = rtc_u32_from_h2(rtc_f2_to_h2(1.0f, 1.0f));
    u32 a[4] = {one2, one2, one2, one2};
    u32 b[2] = {one2, one2};
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    rtc_mma_m16n8k16_f32(c, a, b);
    int row0 = lane / 4;
    int col0 = (lane % 4) * 2;
    out_c[row0 * 8 + col0]           = c[0];
    out_c[row0 * 8 + col0 + 1]       = c[1];
    out_c[(row0 + 8) * 8 + col0]     = c[2];
    out_c[(row0 + 8) * 8 + col0 + 1] = c[3];
}
#endif
"""


def _ref_codebook_u16(cb: int) -> torch.Tensor:
    """Exact CPU reference for EXL3 codebooks cb=0,1,2 across all 65,536 16-bit indices."""
    import numpy as np
    idx = np.arange(65536, dtype = np.uint32)
    if cb == 0:
        x = (idx * np.uint32(89226354) + np.uint32(64248484))
        x = (x & np.uint32(0x8fff8fff)) ^ np.uint32(0x3b603b60)
        lo = (x & np.uint32(0xffff)).astype(np.uint16).view(np.float16)
        hi = (x >> np.uint32(16)).astype(np.uint16).view(np.float16)
        res = (lo + hi).view(np.uint16)
    elif cb == 1:
        x = idx * np.uint32(0xCBAC1FED)
        x = (x & np.uint32(0x8fff8fff)) ^ np.uint32(0x3b603b60)
        lo = (x & np.uint32(0xffff)).astype(np.uint16).view(np.float16)
        hi = (x >> np.uint32(16)).astype(np.uint16).view(np.float16)
        res = (lo + hi).view(np.uint16)
    else:
        x = idx * np.uint32(0x83DCD12D)
        b0 = (x & np.uint32(0xff))
        b1 = ((x >> np.uint32(8)) & np.uint32(0xff))
        b2 = ((x >> np.uint32(16)) & np.uint32(0xff))
        b3 = ((x >> np.uint32(24)) & np.uint32(0xff))
        s = (b0 + b1 + b2 + b3 + np.uint32(0x6400)).astype(np.uint16).view(np.float16)
        k_inv = np.uint16(0x1eee).view(np.float16)
        k_bias = np.uint16(0xc931).view(np.float16)
        # Exact single-rounding FMA in float16
        res = (s.astype(np.float64) * k_inv.astype(np.float64) + k_bias.astype(np.float64)).astype(np.float16).view(np.uint16)
    return torch.from_numpy(res.copy())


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

    assert torch.allclose(y, x * 2.5 + 3.25, atol = 1e-6, rtol = 1e-6)
    assert kern.max_active_blocks_per_sm() >= 1


def test_rtc_disk_and_memory_cache_hits(device, tmp_path):
    cache_dir = str(tmp_path / "rtc_cache")
    rtc.clear_memory_cache()
    before = rtc.cache_stats()

    img1 = rtc.compile_image(
        _KERNEL_SRC, name = "scale_add.cu", defines = {"SCALE": 4.0},
        headers = {"rtc_test_math.cuh": _HEADER_MATH},
        device = device, cache_dir = cache_dir, use_cache = True,
    )
    after_cold = rtc.cache_stats()
    assert after_cold["compiles"] == before["compiles"] + 1

    img2 = rtc.compile_image(
        _KERNEL_SRC, name = "scale_add.cu", defines = {"SCALE": 4.0},
        headers = {"rtc_test_math.cuh": _HEADER_MATH},
        device = device, cache_dir = cache_dir, use_cache = True,
    )
    after_mem = rtc.cache_stats()
    assert img2 == img1
    assert after_mem["mem_hits"] == after_cold["mem_hits"] + 1

    rtc.clear_memory_cache()
    img3 = rtc.compile_image(
        _KERNEL_SRC, name = "scale_add.cu", defines = {"SCALE": 4.0},
        headers = {"rtc_test_math.cuh": _HEADER_MATH},
        device = device, cache_dir = cache_dir, use_cache = True,
    )
    after_disk = rtc.cache_stats()
    assert img3 == img1
    assert after_disk["disk_hits"] == after_mem["disk_hits"] + 1
    assert after_disk["compiles"] == after_cold["compiles"]

    img4 = rtc.compile_image(
        _KERNEL_SRC, name = "scale_add.cu", defines = {"SCALE": 5.0},
        headers = {"rtc_test_math.cuh": _HEADER_MATH},
        device = device, cache_dir = cache_dir, use_cache = True,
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
        for k in (1, 2, 3, 4, 2, 3)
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


def test_cpp_rtc_kernel_launch_and_graph_replay(device, tmp_path):
    """Verify C++ ext.RTCKernel launch, occupancy, and Graph capture + param-patched replay."""
    image = rtc.compile_image(
        _KERNEL_SRC, name = "scale_add.cu", defines = {"SCALE": 3.0},
        headers = {"rtc_test_math.cuh": _HEADER_MATH},
        device = device, cache_dir = str(tmp_path / "rtc_cache"), use_cache = True,
    )
    with torch.cuda.device(device):
        k = ext.RTCKernel(image, "scale_add", 128, 1, 1, 0)
        assert k.max_active_blocks_per_sm() >= 1

        n = 513
        grid = ((n + 127) // 128, 1, 1)
        x1 = torch.randn(n, dtype = torch.float32, device = device)
        y1 = torch.full((n,), -999.0, dtype = torch.float32, device = device)
        k.launch(grid, [x1, y1, 1.5, n])
        torch.cuda.synchronize(device)
        assert torch.allclose(y1, x1 * 3.0 + 1.5, atol = 1e-6)

        # Capture with (x1, y1, bias=1.5), then replay patched to fresh (x2, y2, bias=-2.25)
        y1_sentinel = torch.full((n,), -777.0, dtype = torch.float32, device = device)
        x2 = torch.randn(n, dtype = torch.float32, device = device)
        y2 = torch.empty(n, dtype = torch.float32, device = device)
        ext.rtc_test_graph_replay(
            k, grid,
            [x1, y1_sentinel, 1.5, n],
            [x2, y2, -2.25, n],
            [0, 1, 2],  # patch x ptr, y ptr, and float bias scalar
        )
        torch.cuda.synchronize(device)
        assert torch.allclose(y2, x2 * 3.0 - 2.25, atol = 1e-6)
        # y1_sentinel must not have been written during the patched replay
        assert (y1_sentinel == -777.0).all()


def test_cpp_rtc_get_or_compile_callback(device, tmp_path):
    """Verify C++ rtc_get_or_compile calls Python on cold miss and hits C++ cache on hot lookup."""
    src_file = tmp_path / "cb_test.cu"
    src_file.write_text(
        'extern "C" __global__ void mul_k(const float* x, float* y, int n) {\n'
        '    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
        '    if (i < n) y[i] = x[i] * (float)(MULT);\n'
        '}\n'
    )
    ext.rtc_clear_cpp_cache()
    assert ext.rtc_cpp_cache_size() == 0

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    k1 = ext.rtc_get_or_compile(
        dev_idx, "test_mul_k_7", [str(src_file)], "mul_k",
        [("MULT", "7")], [], 128, 1, 1, 0,
    )
    assert ext.rtc_cpp_cache_size() == 1
    k2 = ext.rtc_get_or_compile(
        dev_idx, "test_mul_k_7", [str(src_file)], "mul_k",
        [("MULT", "7")], [], 128, 1, 1, 0,
    )
    assert ext.rtc_cpp_cache_size() == 1

    x = torch.randn(256, dtype = torch.float32, device = device)
    y = torch.empty_like(x)
    with torch.cuda.device(device):
        k2.launch((2, 1, 1), [x, y, 256])
        torch.cuda.synchronize(device)
    assert torch.allclose(y, x * 7.0, atol = 1e-6)
    ext.rtc_clear_cpp_cache()


def test_rtc_headers_codebook_and_primitives(device, tmp_path):
    """Verify rtc_headers/ bit-exact EXL3 codebook (all 65536 indices), PTX, BF16, and MMA."""
    cache_dir = str(tmp_path / "rtc_cache")
    image = rtc.compile_image(
        _HEADERS_SMOKE_SRC, name = "headers_smoke.cu",
        device = device, cache_dir = cache_dir, use_cache = True,
    )
    mod = rtc.RTCModule(image, device = device)
    try:
        k_cb = mod.get_kernel("test_codebook_all", 256)
        for cb in (0, 1, 2):
            out_s = torch.empty(65536, dtype = torch.uint16, device = device)
            out_p = torch.empty(32768, dtype = torch.uint32, device = device)
            k_cb.launch(65536 // 256, [out_s, out_p, cb])
            torch.cuda.synchronize(device)

            ref_u16 = _ref_codebook_u16(cb)
            got_s = out_s.cpu()
            got_p = out_p.cpu().view(torch.uint16)
            assert torch.equal(got_s, ref_u16), f"cb={cb} single mismatch"
            assert torch.equal(got_p, ref_u16), f"cb={cb} pair mismatch"

        # Primitives: byte_perm, shf_r_wrap, dp4a_uu, dp4a_us, bf16
        k_prim = mod.get_kernel("test_primitives", 128)
        n = 256
        torch.manual_seed(0)
        a = torch.randint(0, 2**31, (n,), dtype = torch.int32, device = device).to(torch.uint32)
        b = torch.randint(0, 2**31, (n,), dtype = torch.int32, device = device).to(torch.uint32)
        f_in = torch.randn(n, dtype = torch.float32, device = device) * 10.0
        out_perm = torch.empty(n, dtype = torch.uint32, device = device)
        out_shf = torch.empty(n, dtype = torch.uint32, device = device)
        out_uu = torch.empty(n, dtype = torch.uint32, device = device)
        out_us = torch.empty(n, dtype = torch.int32, device = device)
        bf_out = torch.empty(n, dtype = torch.uint16, device = device)
        f_rt = torch.empty(n, dtype = torch.float32, device = device)
        k_prim.launch((n + 127) // 128, [a, b, out_perm, out_shf, out_uu, out_us, f_in, bf_out, f_rt, n])
        torch.cuda.synchronize(device)

        # Check BF16 round-trip exact parity with torch.bfloat16
        ref_bf = f_in.to(torch.bfloat16)
        assert torch.equal(bf_out.view(torch.bfloat16), ref_bf)
        assert torch.equal(f_rt, ref_bf.float())

        # Check bit ops on CPU
        ac, bc = a.cpu().tolist(), b.cpu().tolist()
        for i in range(n):
            av, bv = ac[i], bc[i]
            # byte_perm(av, bv, 0x5410) = lo16(av) | (lo16(bv) << 16)
            assert out_perm[i].item() == ((av & 0xffff) | ((bv & 0xffff) << 16))
            assert out_shf[i].item() == ((((bv << 32) | av) >> (i & 31)) & 0xffffffff)
            uu = 17 + sum(((av >> (8 * k)) & 0xff) * ((bv >> (8 * k)) & 0xff) for k in range(4))
            assert out_uu[i].item() == uu
            def s8(v): return v - 256 if v >= 128 else v
            us = -13 + sum(((av >> (8 * k)) & 0xff) * s8((bv >> (8 * k)) & 0xff) for k in range(4))
            assert out_us[i].item() == us

        if not rtc.is_rocm():
            k_mma = mod.get_kernel("test_mma_identity", 32)
            out_c = torch.zeros(16 * 8, dtype = torch.float32, device = device)
            k_mma.launch(1, [out_c])
            torch.cuda.synchronize(device)
            assert torch.allclose(out_c, torch.full_like(out_c, 16.0), atol = 1e-5)
    finally:
        mod.close()


def test_rtc_headers_cross_arch_matrix(tmp_path):
    """Compile all rtc_headers/ and Tier 1a RTC kernels across every supported SM/gfx architecture."""
    cache_dir = str(tmp_path / "rtc_cache")
    rtc.clear_memory_cache()
    archs = (
        ("gfx1030", "gfx1100", "gfx1201")
        if rtc.is_rocm()
        else ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120")
    )
    specs = [
        rtc.RTCSpec(source = _HEADERS_SMOKE_SRC, name = f"matrix_{a}.cu", arch = a)
        for a in archs
    ]
    imgs = rtc.precompile_batch(specs, cache_dir = cache_dir, use_cache = True)
    assert len(imgs) == len(archs)
    for arch, img in zip(archs, imgs):
        assert len(img) > 0, f"empty image for {arch}"

    # Tier 1a RTC kernels cross-arch compile check
    for arch in archs:
        img_sq = rtc.compile_files(
            ["rtc_kernels/exl3_gemv_int8.cuh"],
            defines = {"BITS": 4, "M_ROWS": 1, "C_FP32": 0, "RESIDUAL": 0, "HALF": 0, "IS_COOP": 0},
            arch = arch, cache_dir = cache_dir, use_cache = True,
        )
        img_coop = rtc.compile_files(
            ["rtc_kernels/exl3_gemv_int8.cuh"],
            defines = {"BITS": 7, "M_ROWS": 1, "C_FP32": 1, "RESIDUAL": 1, "HALF": 0, "IS_COOP": 1},
            arch = arch, cache_dir = cache_dir, use_cache = True,
        )
        assert len(img_sq) > 0 and len(img_coop) > 0
        # Tier 1b RTC kernels cross-arch compile check (GEMM, MGEMM, and CUDA Split-K)
        tm, tk, tn, shs, frs = (16, 16, 256, 3, 3) if rtc.is_rocm() else (16, 32, 128, 4, 3)
        for kk in (0, 1):
            img_gemm = rtc.compile_files(
                ["rtc_kernels/exl3_gemm.cuh"],
                defines = {
                    "KERNEL_KIND": kk, "K_BITS": 4, "K_HALF": 0, "K_C_FP32": 0, "K_CB": 2,
                    "K_TM": tm, "K_TK": tk, "K_TN": tn, "K_SH_STAGES": shs, "K_FRAG_STAGES": frs,
                },
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_gemm) > 0
        # Tier 1c-i RTC fused MoE cross-arch compile check
        img_moe = rtc.compile_files(
            ["rtc_kernels/exl3_moe.cuh"],
            defines = {
                "KERNEL_KIND": 0, "K_GATE": 4, "K_HALF_G": 0, "K_UP": 4, "K_HALF_U": 0,
                "K_DOWN": 4, "K_HALF_D": 0, "K_CB": 2, "K_MTILE": 16, "K_NTILE": 256,
                "K_PIPE": 1 if rtc.is_rocm() else 0, "K_PIPE_I8": 0,
            },
            arch = arch, cache_dir = cache_dir, use_cache = True,
        )
        assert len(img_moe) > 0
        # Tier 1c-ii RTC decode coop MoE cross-arch compile check
        for kk in (1, 2, 3):
            img_coop = rtc.compile_files(
                ["rtc_kernels/exl3_moe_coop.cuh"],
                defines = {"KERNEL_KIND": kk, "K_BITS": 4, "K_CB": 2, "K_WIDE": 1, "K_HALF": 0},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_coop) > 0
        # Tier 1d-i RTC quantize_tiles & quant_misc cross-arch compile check
        img_qt = rtc.compile_files(
            ["rtc_kernels/quantize_tiles.cuh"],
            defines = {"KERNEL_KIND": 1, "K_BITS": 4, "K_CB": 2, "K_LT": 256, "K_GROUPED": 1, "K_NT": 512},
            arch = arch, cache_dir = cache_dir, use_cache = True,
        )
        assert len(img_qt) > 0
        img_qtf = rtc.compile_files(
            ["rtc_kernels/quantize_tiles.cuh"],
            defines = {"KERNEL_KIND": 3, "K_KA": 2},
            arch = arch, cache_dir = cache_dir, use_cache = True,
        )
        assert len(img_qtf) > 0
        img_qm = rtc.compile_files(
            ["rtc_kernels/quant_misc.cuh"],
            defines = {"KERNEL_KIND": 0, "K_BITS": 4},
            arch = arch, cache_dir = cache_dir, use_cache = True,
        )
        assert len(img_qm) > 0
        # Tier 1d-ii RTC reconstruct & hadamard cross-arch compile check
        for kk in (0, 2, 4):
            img_rec = rtc.compile_files(
                ["rtc_kernels/reconstruct.cuh"],
                defines = {"KERNEL_KIND": kk, "K_BITS": 4, "K_CB": 2, "K_HALF": 0},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_rec) > 0
        for kk, defs in (
            (0, {"K_PRE": 1, "K_POST": 0, "K_EVEN": 1, "K_WARPS": 8}),
            (3, {"K_FP32": 0, "K_PRE": 1, "K_POST": 0, "K_WARPS": 8}),
            (6, {"K_PRE": 1}),
            (9, {"K_ACT": 0, "K_FP32": 0, "K_PRE": 1}),
            (11, {"K_OUT_FP32": 0, "K_POST": 1, "K_WARPS": 8}),
        ):
            img_had = rtc.compile_files(
                ["rtc_kernels/hadamard.cuh"],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_had) > 0
        # Tier 2 RTC q_cache & dsv4_pool_quant cross-arch compile check
        for kk, defs in (
            (0, {"K_BITS": 4, "K_COMPAND": 1}),
            (1, {"K_BITS": 4, "K_COMPAND": 1}),
            (2, {"K_BITS": 4, "V_BITS": 4, "K_COMPAND": 0, "K_WARPS": 4}),
            (3, {"K_BITS": 4, "V_BITS": 4, "K_COMPAND": 1, "K_WARPS": 8}),
            (4, {"K_BITS": 4, "K_WARPS": 4}),
        ):
            img_qc = rtc.compile_files(
                ["rtc_kernels/q_cache.cuh"],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_qc) > 0
        # Group 1A RTC util_kernels cross-arch compile check
        for kk, defs in (
            (0, {}), (1, {}), (2, {}), (3, {"K_FP32": 0}),
            (4, {"K_Q": 8}), (5, {"K_FMT": 0, "K_SCALE_E8M0": 1, "K_HAS_SCALE": 1, "K_SRC_T": 0}),
            (6, {}), (7, {"K_FP32": 0}),
        ):
            img_u = rtc.compile_files(
                ["rtc_kernels/util_kernels.cuh"],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_u) > 0
        # Group 1B RTC add_act & norm_rope cross-arch compile check
        for kk, defs in (
            (0, {"K_TX": 0, "K_TY": 0, "K_TZ": 0}),
            (1, {"K_FP32": 0}),
            (2, {}), (3, {}),
            (4, {"K_ACT": 0, "K_FP32": 0}),
            (5, {"K_FP32": 1}), (6, {}), (7, {}), (10, {}), (11, {}), (12, {}),
        ):
            img_aa = rtc.compile_files(
                ["rtc_kernels/add_act.cuh"],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_aa) > 0
        for kk, defs in (
            (0, {"K_RES_MODE": 2, "K_TX_FP32": 0, "K_TY_FP32": 0, "K_TW_BF16": 1, "K_TR_FP16": 1}),
            (1, {"K_TY_FP32": 0, "K_TW_BF16": 1, "K_TG_FP32": 0, "K_THREADS": 32}),
            (2, {"K_ROPE_MODE": 2, "K_NORM_BF16": 1}),
            (3, {}),
        ):
            img_nr = rtc.compile_files(
                ["rtc_kernels/norm_rope.cuh"],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_nr) > 0
        # Group 1C RTC heads & lora cross-arch compile check
        for kk, defs in (
            (0, {}), (1, {}),
            (2, {"K_M": 2, "K_KS1": 1}), (3, {"K_M": 4, "K_KS1": 0}),
            (4, {}), (5, {}), (6, {}), (7, {}),
        ):
            img_hd = rtc.compile_files(
                ["rtc_kernels/heads.cuh"],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_hd) > 0
        for kk, defs in (
            (0, {}), (1, {"K_Y_FP32": 0}), (1, {"K_Y_FP32": 1}),
            *([] if rtc.is_rocm() else [(2, {"K_M_TILES": 1, "K_Y_FP32": 0}), (2, {"K_M_TILES": 2, "K_Y_FP32": 1})]),
        ):
            img_lr = rtc.compile_files(
                ["rtc_kernels/lora.cuh"],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_lr) > 0
        # Group 2 RTC generator cache/penalty/sampling cross-arch compile check
        for kk, defs in (
            (0, {"K_ELEM_BYTES": 16}), (1, {}), (2, {}),
            (3, {"K_FP16": 1}), (4, {"K_FP16": 1}), (5, {"K_FP16": 0}),
            (6, {}), (7, {}), (8, {}), (9, {}), (10, {}), (11, {}),
            (12, {"K_FP16": 1}), (12, {"K_FP16": 0}),
        ):
            img_gm = rtc.compile_files(
                ["rtc_kernels/gen_misc.cuh"],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_gm) > 0
        for kk, defs in (
            (0, {"K_FP16": 1}), (1, {"K_FP16": 1}), (2, {"K_FP16": 0}), (3, {}),
            (4, {"K_FP16": 1, "K_MODE": 3}), (5, {}),
            (6, {"K_FP16": 1, "K_MODE": 3}), (7, {"K_FP16": 1, "K_MODE": 3}),
            (8, {"K_FP16": 1, "K_MODE": 3}), (9, {}),
            (10, {"K_FP16": 1}), (11, {}),
            (12, {"K_FP16": 1}), (12, {"K_FP16": 0}), (13, {}),
        ):
            img_fs = rtc.compile_files(
                ["rtc_kernels/sampling_fused.cuh"],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_fs) > 0
        # Group 3 RTC parallel collectives & MoE handoff cross-arch compile check
        for kk, defs in (
            (0, {}), (1, {}),
            (2, {"K_PRODUCER": 1, "K_WIDE": 1}), (3, {"K_PRODUCER": 0, "K_WIDE": 0}),
            (4, {}), (5, {}),
            (6, {"K_DTYPE": 1}), (7, {"K_DTYPE": 0}),
            (8, {"K_DTYPE": 1, "K_NRANKS": 2}), (9, {"K_DTYPE": 2, "K_NRANKS": 4}),
            (10, {"K_BITS": 64 if rtc.is_rocm() else 32}),
            (11, {"K_BITS": 64 if rtc.is_rocm() else 32}),
        ):
            img_pg = rtc.compile_files(
                ["rtc_kernels/parallel.cuh"],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_pg) > 0
        # Group 4A RTC arch-specific kernels (dflash2, dsv4_compress, ple, dsa_topk, attn_res)
        for path, kk, defs in (
            ("rtc_kernels/dflash2.cuh", 0, {"K_TX_FP32": 0, "K_TB_BF16": 1, "K_TO_FP32": 1, "K_ACCUM": 1}),
            ("rtc_kernels/dflash2.cuh", 1, {"K_TG_FP32": 0, "K_TC_BF16": 1}),
            ("rtc_kernels/dflash2.cuh", 2, {"K_FP32": 0, "K_K": 16, "K_E": 16}),
            ("rtc_kernels/dsv4_compress.cuh", 0, {}),
            ("rtc_kernels/dsv4_compress.cuh", 1, {}),
            ("rtc_kernels/dsv4_compress.cuh", 2, {}),
            ("rtc_kernels/ple.cuh", 0, {}),
            ("rtc_kernels/ple.cuh", 1, {"K_W_BF16": 1, "K_HAS_CONV": 1}),
            ("rtc_kernels/dsa_topk.cuh", 0, {"K_VEC": 1, "K_FP32": 0}),
            ("rtc_kernels/dsa_topk.cuh", 1, {"K_VEC": 1, "K_FP32": 1}),
            ("rtc_kernels/dsa_topk.cuh", 2, {"K_FP32": 0}),
            ("rtc_kernels/dsa_topk.cuh", 3, {}),
            ("rtc_kernels/attn_res.cuh", 0, {"K_NORM": 1}),
            ("rtc_kernels/attn_res.cuh", 1, {}),
            ("rtc_kernels/attn_res.cuh", 2, {}),
            ("rtc_kernels/attn_res.cuh", 3, {}),
            ("rtc_kernels/attn_res.cuh", 4, {"K_NORM": 1}),
            ("rtc_kernels/attn_res.cuh", 5, {}),
            ("rtc_kernels/attn_res.cuh", 6, {"K_FP16": 1, "K_BANK": 1}),
            ("rtc_kernels/attn_res.cuh", 7, {"K_FP16": 1}),
        ):
            img_4a = rtc.compile_files(
                [path],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_4a) > 0
        # Group 4B RTC dense GEMM, INT8 Hadamard GEMM & deterministic routing
        for path, kk, defs in (
            ("rtc_kernels/routing_gemm.cuh", 0, {}),
            ("rtc_kernels/routing_gemm.cuh", 1, {}),
            ("rtc_kernels/routing_gemm.cuh", 2, {}),
            ("rtc_kernels/routing_gemm.cuh", 4, {}),
            ("rtc_kernels/routing_gemm.cuh", 6, {}),
            ("rtc_kernels/routing_gemm.cuh", 7, {}),
            ("rtc_kernels/routing.cuh", 0, {}),
            ("rtc_kernels/routing.cuh", 2, {"K_ACT": 1}),
            ("rtc_kernels/routing.cuh", 3, {"K_ACT": 0}),
            ("rtc_kernels/routing.cuh", 4, {"K_FP32": 1}),
            ("rtc_kernels/routing.cuh", 5, {}),
            ("rtc_kernels/routing.cuh", 6, {"K_ACT": 1, "K_LOGIT_BIAS": 1}),
            ("rtc_kernels/routing.cuh", 7, {}),
            ("rtc_kernels/routing.cuh", 8, {}),
            ("rtc_kernels/routing.cuh", 13, {}),
            ("rtc_kernels/routing.cuh", 14, {}),
            ("rtc_kernels/routing.cuh", 15, {}),
            ("rtc_kernels/routing.cuh", 17, {}),
            *(
                [
                    ("rtc_kernels/routing.cuh", 9, {"K_RT": 4}),
                    ("rtc_kernels/routing.cuh", 10, {"K_M": 4}),
                    ("rtc_kernels/routing.cuh", 11, {"K_U": 8}),
                    ("rtc_kernels/routing.cuh", 12, {"K_ACT": 1, "K_U": 8}),
                ]
                if rtc.is_rocm()
                else [
                    ("rtc_kernels/routing.cuh", 1, {"K_OUT_F32": 1, "K_RB": 4, "K_VEC16": 1}),
                    *(
                        [
                            ("rtc_kernels/hgemm_f16acc.cuh", 0, {"K_OUT_F32": 0, "K_TILE_N": 64, "K_TUNED": 1}),
                            ("rtc_kernels/hgemm_f16acc.cuh", 1, {"K_F16": 1}),
                            ("rtc_kernels/igemm_had.cuh", 0, {"K_OUT_F32": 0, "K_HAS_SVH": 1}),
                        ]
                        if arch != "sm_75"
                        else []
                    ),
                ]
            ),
        ):
            img_4b = rtc.compile_files(
                [path],
                defines = {"KERNEL_KIND": kk, **defs},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_4b) > 0
        # Group 4C RTC attention & Turing fa75
        for path, defs in (
            ("rtc_kernels/attention.cuh", {"KERNEL_KIND": 0, "K_D": 512}),
            ("rtc_kernels/attention.cuh", {"KERNEL_KIND": 1, "K_G": 8}),
            ("rtc_kernels/attention.cuh", {"KERNEL_KIND": 2, "K_G": 16}),
            ("rtc_kernels/attention.cuh", {"KERNEL_KIND": 3}),
            ("rtc_kernels/attention.cuh", {"KERNEL_KIND": 4, "K_D": 128, "K_G": 4}),
            ("rtc_kernels/attention.cuh", {"KERNEL_KIND": 5, "K_D": 256, "K_G": 8}),
            ("rtc_kernels/attention.cuh", {"KERNEL_KIND": 6, "K_D": 128}),
            *([] if rtc.is_rocm() else [("rtc_kernels/fa75.cuh", {})]),
        ):
            img_4c = rtc.compile_files(
                [path],
                defines = defs,
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_4c) > 0
        # Group 4D Part 1: RTC hyperconnections & GatedResidual (hc_mix_tiled, hc_mix)
        for path, defs in (
            ("rtc_kernels/hc_mix_tiled.cuh", {"KERNEL_KIND": 0, "K_NB": 2, "K_FOLD_APPLY": 1, "K_Y_FP32": 0}),
            ("rtc_kernels/hc_mix_tiled.cuh", {"KERNEL_KIND": 1}),
            ("rtc_kernels/hc_mix_tiled.cuh", {"KERNEL_KIND": 2}),
            ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 0, "K_H": 4, "K_M": 24, "K_FN_HALF": 1}),
            ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 1, "K_H": 4, "K_M": 24, "K_FN_HALF": 0}),
            ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 2, "K_H": 4, "K_M": 24, "K_FN_HALF": 1, "K_Y_FP32": 0}),
            ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 3, "K_H": 4, "K_M": 24, "K_HEAD": 0, "K_HALF_OUT": 1, "K_NORM": 1}),
            ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 4, "K_H": 4, "K_Y_FP32": 0, "K_HAS_COMB": 1, "K_XW": 0}),
            ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 5, "K_H": 4, "K_WEIGHTED": 0}),
            ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 7, "K_H": 4, "K_HALF_OUT": 1}),
            ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 8, "K_H": 4, "K_BLOCK_T": 64, "K_UNROLL": 5, "K_RB": 1, "K_WEIGHTED": 0, "K_FOLD_APPLY": 1, "K_Y_FP32": 0}),
            ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 9, "K_H": 4, "K_BLOCK_T": 128, "K_JB": 4, "K_RB": 4, "K_WEIGHTED": 0, "K_FOLD_APPLY": 1, "K_Y_FP32": 0}),
            ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 10, "K_H": 4, "K_UNROLL": 5, "K_RB": 4, "K_HALF_OUT": 1, "K_FOLD_APPLY": 1, "K_Y_FP32": 0, "K_CPB": 1}),
            *(
                [("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 6, "K_H": 4, "K_RB": 4, "K_NI": 2, "K_WEIGHTED": 0})]
                if rtc.is_rocm()
                else [
                    ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 11, "K_H": 4, "K_WEIGHTED": 0, "K_FOLD_APPLY": 1, "K_Y_FP32": 0}),
                    ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 12, "K_H": 4, "K_NWARPS": 8}),
                    ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 13, "K_H": 4, "K_HALF_OUT": 1}),
                    ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 14, "K_HAS_APPLY": 1, "K_Y_FP32": 0}),
                    ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 15}),
                    ("rtc_kernels/hc_mix.cuh", {"KERNEL_KIND": 16}),
                ]
            ),
        ):
            img_4d1 = rtc.compile_files(
                [path],
                defines = defs,
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_4d1) > 0
        # Group 4D Part 2: RTC GDN / Mamba2 / KDA / GDP / CausalConv1d (final CUDA .cu!)
        for defs in (
            {"KERNEL_KIND": 0, "K_MAX_HEAD_DIM": 128},
            {"KERNEL_KIND": 3, "K_MAX_HEAD_DIM": 128, "K_MODE": 1, "K_V_SPLIT": 1, "K_MAMBA2": 1, "K_STATE_HALF": 1},
            {"KERNEL_KIND": 4, "K_MODE": 0, "K_V_SPLIT": 4, "K_CHANNELWISE": 1, "K_STATE_HALF": 1},
            {"KERNEL_KIND": 6, "K_V_SPLIT": 4, "K_CHANNELWISE": 0, "K_STATE_HALF": 0},
            {"KERNEL_KIND": 8, "K_ACT": 1, "K_HISTORY": 1, "K_INCREMENTAL": 1, "K_TX": 0, "K_TS": 0, "K_TW": 0, "K_TO": 0, "K_TOKEN_MAJOR": 0, "K_DYN": 0},
            {"KERNEL_KIND": 9, "K_TX": 1, "K_TO": 1, "K_DYN": 1, "K_STACK": 0},
            {"KERNEL_KIND": 12, "K_ROWS": 4},
            {"KERNEL_KIND": 14, "K_ROWS": 4, "K_ALOG_BF16": 1},
            {"KERNEL_KIND": 16, "K_ALOG_BF16": 1},
            {"KERNEL_KIND": 17},
            {"KERNEL_KIND": 18, "K_DT_BF16": 1, "K_ALOG_BF16": 0},
            {"KERNEL_KIND": 20, "K_VEC8": 1},
        ):
            img_4d2 = rtc.compile_files(
                ["rtc_kernels/gdn.cuh"],
                defines = defs,
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_4d2) > 0
        if rtc.is_rocm():
            # Group 5A: ROCm INT8 WMMA GEMM + RDNA3 WMMA GEMM
            for defs in (
                {"KERNEL_KIND": 0, "K_BM": 64, "K_MWARPS": 2, "K_NWARPS": 4, "K_OUT_F32": 0, "K_HAS_SVH": 1},
                {"KERNEL_KIND": 0, "K_BM": 128, "K_MWARPS": 4, "K_NWARPS": 2, "K_OUT_F32": 1, "K_HAS_SVH": 0},
                {"KERNEL_KIND": 1, "K_BM": 64, "K_MWARPS": 2, "K_NWARPS": 4, "K_CHECK_KN": 1},
            ):
                img_ig = rtc.compile_files(
                    ["rtc_kernels/igemm_had_rocm.cuh"],
                    defines = defs,
                    arch = arch, cache_dir = cache_dir, use_cache = True,
                )
                assert len(img_ig) > 0
            if arch in ("gfx1100", "gfx1151"):
                for out_fp32 in (0, 1):
                    img_wg = rtc.compile_files(
                        ["rtc_kernels/wmma_gemm_rdna.cuh"],
                        defines = {
                            "K_OUT_FP32": out_fp32, "K_WM": 2, "K_WN": 2, "K_TM": 4, "K_TN": 4,
                            "K_KS": 2, "K_SB": 1, "K_SW": 8, "K_BITS": 128, "K_AL": 1,
                        },
                        arch = arch, cache_dir = cache_dir, use_cache = True,
                    )
                    assert len(img_wg) > 0
            # Group 5B: ROCm RDNA GEMV / mGEMV / multi-row GEMV / fused MoE decode
            for path, defs in (
                ("rtc_kernels/exl3_gemv_rdna.cuh", {"KERNEL_KIND": 0}),
                ("rtc_kernels/exl3_gemv_rdna.cuh", {"KERNEL_KIND": 3, "K_BITS": 4, "K_C_FP32": 0, "K_CB": 2, "K_WARPS": 8}),
                ("rtc_kernels/exl3_gemv_rdna.cuh", {"KERNEL_KIND": 5, "K_BITS": 6, "K_C_FP32": 1, "K_CB": 1, "K_WARPS": 8}),
                ("rtc_kernels/exl3_mgemv_rdna.cuh", {"KERNEL_KIND": 1, "K_BITS": 4, "K_C_FP32": 0, "K_CB": 2, "K_WARPS": 8}),
                ("rtc_kernels/exl3_gemv_multirow_rdna.cuh", {"KERNEL_KIND": 3, "K_BITS": 18, "K_C_FP32": 0, "K_CB": 2, "K_WARPS": 4, "K_M": 4}),
                ("rtc_kernels/exl3_gemv_multirow_rdna.cuh", {"KERNEL_KIND": 5, "K_BITS": 4, "K_WARPS": 8, "K_M": 2}),
                ("rtc_kernels/exl3_gemv_multirow_rdna.cuh", {"KERNEL_KIND": 6}),
                ("rtc_kernels/exl3_gemv_multirow_rdna.cuh", {"KERNEL_KIND": 7}),
                ("rtc_kernels/exl3_gemv_multirow_rdna.cuh", {"KERNEL_KIND": 9, "K_BITS": 19, "K_C_FP32": 1, "K_CB": 2, "K_WARPS": 4}),
            ):
                img_5b = rtc.compile_files(
                    [path],
                    defines = defs,
                    arch = arch, cache_dir = cache_dir, use_cache = True,
                )
                assert len(img_5b) > 0
        if not rtc.is_rocm():
            for kk in (4, 5):
                img_dp4a = rtc.compile_files(
                    ["rtc_kernels/exl3_moe_coop.cuh"],
                    defines = {"KERNEL_KIND": kk, "K_BITS": 3, "K_HALF": 0, "K_WIDE": 0, "K_BSZ1": 1},
                    arch = arch, cache_dir = cache_dir, use_cache = True,
                )
                assert len(img_dp4a) > 0
        if not rtc.is_rocm():
            img_sk = rtc.compile_files(
                ["rtc_kernels/exl3_gemm.cuh"],
                defines = {
                    "KERNEL_KIND": 2, "K_BITS": 4, "K_HALF": 0, "K_C_FP32": 0, "K_CB": 2,
                    "K_TN": 256, "K_KSTEP": 4, "K_SH_STAGES": 3, "K_THREADS": 128, "K_MIN_BLKS": 3,
                },
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_sk) > 0
            img_gemv = rtc.compile_files(
                ["rtc_kernels/exl3_gemv.cuh"],
                defines = {"BITS": 4, "C_FP32": 0, "CB": 2, "MMODE": 0, "CFG": 0, "SMEM_STAGE": 0, "HALF": 0, "BOUND": 1},
                arch = arch, cache_dir = cache_dir, use_cache = True,
            )
            assert len(img_gemv) > 0
            for kk, bits, fc in ((0, 4, 0), (1, 4, 1), (2, 6, 0), (3, 6, 0)):
                img_fp32 = rtc.compile_files(
                    ["rtc_kernels/exl3_gemv_fp32.cuh"],
                    defines = {
                        "KERNEL_KIND": kk, "BITS": bits, "M_ROWS": 1,
                        "C_FP32": 0, "FUSE_CONV": fc,
                    },
                    arch = arch, cache_dir = cache_dir, use_cache = True,
                )
                assert len(img_fp32) > 0


def test_rtc_grid_sync_odd_and_even(device, tmp_path):
    """Verify sense-reversing rtc_grid_sync across odd & even sync counts and varying grid sizes."""
    src = """
    #include "rtc_ptx.cuh"
    extern "C" __global__ void grid_sync_test(u32* barrier, int* buf, int n_syncs) {
        int b = blockIdx.x;
        int g = gridDim.x;
        for (int s = 0; s < n_syncs; ++s) {
            if (threadIdx.x == 0) buf[s * g + b] = (s + 1) * 100 + b;
            rtc_grid_sync(barrier);
            if (threadIdx.x == 0) {
                int sum = 0;
                for (int i = 0; i < g; ++i) sum += buf[s * g + i];
                buf[(n_syncs + s) * g + b] = sum;
            }
            if (s + 1 < n_syncs) rtc_grid_sync(barrier);
        }
    }
    """
    image = rtc.compile_image(src, name = "grid_sync_test.cu", device = device, cache_dir = str(tmp_path), use_cache = False)
    with torch.cuda.device(device):
        k = ext.RTCKernel(image, "grid_sync_test", 128, 1, 1, 0)
        barrier = torch.zeros(1, dtype = torch.uint32, device = device)
        # Exercise odd (1, 3) and even (2) sync counts back-to-back with different grid sizes
        for g, n_syncs in ((1, 3), (4, 1), (8, 3), (6, 2), (12, 1), (3, 4)):
            buf = torch.zeros(2 * n_syncs * g, dtype = torch.int32, device = device)
            k.launch((g, 1, 1), [barrier, buf, n_syncs])
            torch.cuda.synchronize(device)
            for s in range(n_syncs):
                expected = g * (s + 1) * 100 + g * (g - 1) // 2
                got = buf[(n_syncs + s) * g : (n_syncs + s + 1) * g].cpu().tolist()
                assert got == [expected] * g, f"g={g}, n_syncs={n_syncs}, s={s}: {got} != {expected}"
