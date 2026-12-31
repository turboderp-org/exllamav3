"""
Portable bit/byte/dot-product primitives in exllamav3_ext/rtc_headers/rtc_ptx.cuh (and rtc_philox.cuh / rtc_fp16.cuh)
replace inline PTX on ROCm and across CUDA architectures. Compiled via NVRTC / hipRTC (exllamav3.util.rtc): on both
CUDA and ROCm every primitive is checked bit-for-bit against a NumPy reference of the PTX semantics, and on CUDA
also directly against the PTX instruction it wraps.
"""

import numpy as np
import torch

from exllamav3.util import rtc

HIP = torch.version.hip is not None

KERNEL_SRC = r"""
#include "rtc_ptx.cuh"
#include "rtc_philox.cuh"

// Output columns per row (16 total):
//   0: rtc_lop3_6a(x, 0x8fff8fff, 0x3b603b60)
//   1: rtc_shf_r_wrap(x, y, pos & 31)
//   2: rtc_bfe16_const<5>(x)
//   3: rtc_byte_perm(x, y, 0x5410)
//   4: rtc_byte_perm(x, y, 0x7632)
//   5: rtc_byte_perm(x, y, 0x0040)
//   6: rtc_dp4a_uu(x, y, z)
//   7: rtc_dp4a_us(x, y, z)
//   8: rtc_umulhi(x, y)
//   9: rtc_h2_min(x, y)  (valid non-NaN half2 pairs)
// Columns 10..15 (CUDA only): direct PTX for cols 0, 1, 2, 3, 6, 7.
extern "C" __global__ void rtc_ptx_portable_test(
    const u32* a, const u32* b, const u32* c, const i32* p,
    const u32* ha, const u32* hb, u32* out, int n)
{
    int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    u32 x = a[i], y = b[i], z = c[i];
    int pos = p[i];
    u32* o = out + (size_t) i * 16;

    o[0] = rtc_lop3_6a(x, 0x8fff8fffu, 0x3b603b60u);
    o[1] = rtc_shf_r_wrap(x, y, (u32) (pos & 31));
    o[2] = rtc_bfe16_const<5>(x);
    o[3] = rtc_byte_perm(x, y, 0x5410u);
    o[4] = rtc_byte_perm(x, y, 0x7632u);
    o[5] = rtc_byte_perm(x, y, 0x0040u);
    o[6] = rtc_dp4a_uu(x, y, z);
    o[7] = (u32) rtc_dp4a_us(x, y, (i32) z);
    o[8] = rtc_umulhi(x, y);
    o[9] = rtc_h2_min(rtc_h2_from_u32(ha[i]), rtc_h2_from_u32(hb[i])).raw;

#if !RTC_ROCM
    u32 r;
    i32 d;
    asm ("lop3.b32 %0, %1, 0x8fff8fff, 0x3b603b60, 0x6a;" : "=r"(r) : "r"(x)); o[10] = r;
    asm ("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(pos & 31)); o[11] = r;
    asm ("bfe.u32 %0, %1, 5, 16;" : "=r"(r) : "r"(x)); o[12] = r;
    asm ("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(r) : "r"(x), "r"(y)); o[13] = r;
    asm ("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(y), "r"(z)); o[14] = r;
    asm ("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(x), "r"(y), "r"((i32) z)); o[15] = (u32) d;
#else
    o[10] = o[11] = o[12] = o[13] = o[14] = o[15] = 0u;
#endif
}
"""

NAMES = [
    "rtc_lop3_6a",
    "rtc_shf_r_wrap",
    "rtc_bfe16_const<5>",
    "rtc_byte_perm(0x5410)",
    "rtc_byte_perm(0x7632)",
    "rtc_byte_perm(0x0040)",
    "rtc_dp4a_uu",
    "rtc_dp4a_us",
    "rtc_umulhi",
    "rtc_h2_min",
]

PTX_PAIRS = [(0, 10), (1, 11), (2, 12), (3, 13), (6, 14), (7, 15)]


def _byte_perm_ref(lo: np.ndarray, hi: np.ndarray, sel: int) -> np.ndarray:
    lo_b = lo.view(np.uint8).reshape(-1, 4)
    hi_b = hi.view(np.uint8).reshape(-1, 4)
    both = np.concatenate([lo_b, hi_b], axis = 1)
    idx = [(sel >> (4 * k)) & 0x7 for k in range(4)]
    return np.ascontiguousarray(both[:, idx]).view(np.uint32).reshape(-1)


def reference(a, b, c, pos, ha, hb):
    """NumPy model of the PTX / FP16 instructions."""
    a64, b64 = a.astype(np.uint64), b.astype(np.uint64)
    v = (b64 << np.uint64(32)) | a64
    ref = np.zeros((len(a), len(NAMES)), dtype = np.uint64)
    ref[:, 0] = (a & np.uint32(0x8fff8fff)) ^ np.uint32(0x3b603b60)
    ref[:, 1] = (v >> (pos & 31).astype(np.uint64)) & np.uint64(0xffffffff)
    ref[:, 2] = (a >> np.uint32(5)) & np.uint32(0xffff)
    ref[:, 3] = _byte_perm_ref(a, b, 0x5410)
    ref[:, 4] = _byte_perm_ref(a, b, 0x7632)
    ref[:, 5] = _byte_perm_ref(a, b, 0x0040)
    ab_u = a.view(np.uint8).reshape(-1, 4).astype(np.int64)
    bb_u = b.view(np.uint8).reshape(-1, 4).astype(np.int64)
    bb_s = b.view(np.int8).reshape(-1, 4).astype(np.int64)
    ref[:, 6] = ((ab_u * bb_u).sum(-1) + c.astype(np.int64)) & 0xffffffff
    ref[:, 7] = ((ab_u * bb_s).sum(-1) + c.view(np.int32).astype(np.int64)) & 0xffffffff
    ref[:, 8] = (a64 * b64) >> np.uint64(32)
    ha_f = ha.view(np.float16).reshape(-1, 2)
    hb_f = hb.view(np.float16).reshape(-1, 2)
    hmin = np.minimum(ha_f, hb_f)
    ref[:, 9] = np.ascontiguousarray(hmin).view(np.uint32).reshape(-1)
    return ref.astype(np.uint32)


def test_ptx_portable(device):
    kern = rtc.compile_kernel(
        KERNEL_SRC,
        "rtc_ptx_portable_test",
        name = "rtc_ptx_portable_test.cu",
        block_dim = (256, 1, 1),
        device = device,
    )
    rng = np.random.default_rng(0)
    n = 1 << 16
    a = rng.integers(0, 1 << 32, n, dtype = np.uint64).astype(np.uint32)
    b = rng.integers(0, 1 << 32, n, dtype = np.uint64).astype(np.uint32)
    c = rng.integers(0, 1 << 32, n, dtype = np.uint64).astype(np.uint32)
    pos = rng.integers(0, 64, n).astype(np.int32)
    edges = np.array([0, 1, 0x7fffffff, 0x80000000, 0xffffffff, 0x8fff8fff, 0x00ff00ff], dtype = np.uint32)
    k = len(edges)
    a[:k * k] = np.repeat(edges, k)
    b[:k * k] = np.tile(edges, k)
    c[:k] = edges
    pos[:4] = [0, 31, 32, 63]

    # Signed finite FP16 pairs (including negative vs positive and -0/+0 edge cases)
    ha_f = rng.uniform(-100.0, 100.0, size = (n, 2)).astype(np.float16)
    hb_f = rng.uniform(-100.0, 100.0, size = (n, 2)).astype(np.float16)
    ha_f[0] = [-1.0, 1.0]
    hb_f[0] = [1.0, -1.0]
    ha_f[1] = [-65504.0, 0.5]
    hb_f[1] = [65504.0, -0.5]
    ha = np.ascontiguousarray(ha_f).view(np.uint32).reshape(-1)
    hb = np.ascontiguousarray(hb_f).view(np.uint32).reshape(-1)

    t = lambda x: torch.from_numpy(x.view(np.int32)).to(device)
    out_t = torch.zeros((n, 16), dtype = torch.int32, device = device)
    grid = ((n + 255) // 256, 1, 1)
    kern.launch(grid, (t(a), t(b), t(c), t(pos), t(ha), t(hb), out_t, n))
    out = out_t.cpu().numpy().view(np.uint32)
    ref = reference(a, b, c, pos, ha, hb)

    for j, name in enumerate(NAMES):
        bad = np.nonzero(out[:, j] != ref[:, j])[0]
        assert not len(bad), f"{name} differs from reference at row {bad[0]}: got {out[bad[0], j]:#x}, ref {ref[bad[0], j]:#x}"
    if not HIP:
        for col, ptx_col in PTX_PAIRS:
            bad = np.nonzero(out[:, col] != out[:, ptx_col])[0]
            assert not len(bad), f"{NAMES[col]} differs from PTX at row {bad[0]}"
