// Pure-C++ host launcher for block-quantized FP8 (E4M3/E5M2) and FP4 (E2M1) weight dequantization.
// Device kernel is runtime-compiled via NVRTC / hipRTC from rtc_kernels/util_kernels.cuh.

#include "dequant_blocks.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "util.h"
#include "rtc_kernel.h"

namespace {

constexpr int DB_TILE_O = 32;
constexpr int DB_TILE_I = 64;
constexpr int DB_FMT_E2M1 = 1;

}  // namespace

void dequant_blocks
(
    const at::Tensor& packed,
    const c10::optional<at::Tensor>& scale,
    at::Tensor out,
    int64_t fmt,
    double global_scale,
    int64_t col0,
    bool src_transposed,
    int64_t block_rows,
    int64_t block_cols
)
{
    const at::cuda::OptionalCUDAGuard device_guard(packed.device());
    TORCH_CHECK_DTYPE(packed, kByte);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK(packed.dim() == 2 && out.dim() == 2, "dequant_blocks: 2D tensors expected");
    TORCH_CHECK(packed.is_contiguous() && out.is_contiguous(), "dequant_blocks: contiguous tensors expected");
    TORCH_CHECK(fmt >= 0 && fmt <= 2, "dequant_blocks: unknown format");
    TORCH_CHECK(!src_transposed || fmt != DB_FMT_E2M1, "dequant_blocks: transposed source is fp8 only");
    const bool fp4 = fmt == DB_FMT_E2M1;
    int rows, cols;
    if (src_transposed) { cols = (int) packed.size(0); rows = (int) packed.size(1); }
    else { rows = (int) packed.size(0); cols = (int) (fp4 ? packed.size(1) * 2 : packed.size(1)); }
    TORCH_CHECK(out.size(1) >= col0 + rows && out.size(0) >= cols, "dequant_blocks: output too small");

    bool has_scale = scale.has_value();
    bool e8m0 = false;
    int sc = 1, br = rows, bc = cols;
    const void* scale_ptr = nullptr;
    if (has_scale)
    {
        const at::Tensor& s = scale.value();
        TORCH_CHECK(s.is_contiguous(), "dequant_blocks: scale must be contiguous");
        TORCH_CHECK(s.dtype() == at::kByte || s.dtype() == at::kFloat, "dequant_blocks: scale must be uint8 (E8M0) or float32");
        e8m0 = s.dtype() == at::kByte;
        int sr = s.dim() == 0 ? 1 : (int) s.size(0);
        sc = s.dim() < 2 ? 1 : (int) s.size(1);
        if (block_rows > 0) br = (int) block_rows;
        else { TORCH_CHECK(rows % sr == 0, "dequant_blocks: rows not divisible by the scale grid"); br = rows / sr; }
        if (block_cols > 0) bc = (int) block_cols;
        else { TORCH_CHECK(cols % sc == 0, "dequant_blocks: cols not divisible by the scale grid"); bc = cols / sc; }
        TORCH_CHECK((int64_t) br * sr >= rows && (int64_t) bc * sc >= cols, "dequant_blocks: scale grid does not cover the weight");
        TORCH_CHECK(!fp4 || (bc % 2 == 0), "dequant_blocks: fp4 scale blocks must cover whole bytes");
        scale_ptr = s.data_ptr();
    }

    if (!rows || !cols) return;

    int gx = (cols + DB_TILE_I - 1) / DB_TILE_I;
    int gy = (rows + DB_TILE_O - 1) / DB_TILE_O;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    char key[64];
    snprintf(key, sizeof(key), "util_deqblk_f%d_e%d_s%d_t%d",
             (int) fmt, e8m0 ? 1 : 0, has_scale ? 1 : 0, src_transposed ? 1 : 0);
    auto k = rtc_get_or_compile(
        packed.get_device(),
        key,
        {"rtc_kernels/util_kernels.cuh"},
        "dequant_blocks_rtc",
        {
            {"KERNEL_KIND",  "5"},
            {"K_FMT",        std::to_string((int) fmt)},
            {"K_SCALE_E8M0", e8m0 ? "1" : "0"},
            {"K_HAS_SCALE",  has_scale ? "1" : "0"},
            {"K_SRC_T",      src_transposed ? "1" : "0"},
        },
        {},
        32, 8, 1,
        0
    );

    const void* p = packed.data_ptr();
    void* o = out.data_ptr();
    int pstride = (int) packed.size(1);
    int ostride = (int) out.size(1);
    int c0 = (int) col0;
    float gs = (float) global_scale;
    void* args[] = { &p, &scale_ptr, &o, &rows, &cols, &pstride, &ostride, &c0, &sc, &br, &bc, &gs };
    k->launch(gx, gy, 1, args, stream);
}
