// Pure-C++ host launcher for EXL3 weight reconstruction (rotated, original/Hadamard, batched, int8).
// All device kernels are runtime-compiled via NVRTC / hipRTC from rtc_kernels/reconstruct.cuh.

#include "reconstruct.cuh"
#include "../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "../util.h"
#include "../rtc_kernel.h"
#include "bits_k.cuh"

namespace {

constexpr int RECON_THREADS = 256;

// Global weight scale for mul1 reconstruct_int8_slice:
// exact codebook is (byte_sum - 510.2683) * K_INV with K_INV = 1774 / 262144.
// q = (byte_sum - 509) >> 2 maps [0, 1020] -> [-128, 127] with bin center 4*q + 510.5, zero clipping.
constexpr float RECON_INT8_SCALE_MUL1 = 4.0f * (1774.0f / 262144.0f);

std::shared_ptr<RTCKernel> get_recon_rtc(int device, int kind, const char* entry, int K, int cb, bool half)
{
    char key[96];
    snprintf(key, sizeof(key), "recon_k%d_b%d_cb%d_h%d", kind, K, cb, half ? 1 : 0);
    return rtc_get_or_compile(
        device,
        key,
        {"rtc_kernels/reconstruct.cuh"},
        entry,
        {
            {"KERNEL_KIND", std::to_string(kind)},
            {"K_BITS",      std::to_string(K)},
            {"K_CB",        std::to_string(cb)},
            {"K_HALF",      half ? "1" : "0"},
        },
        {},
        RECON_THREADS, 1, 1,
        0
    );
}

int codebook_id(const BitsK& bk, bool mcg, bool mul1)
{
    if (bk.half) return 2;
    if (mcg) return 1;
    if (mul1) return 2;
    return 0;
}

}  // namespace

/*
Reconstruct encoded+packed tensor
*/
void reconstruct_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset
)
{
    const Exl3DeviceGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_SHAPES(unpacked, 0, packed, 0, 16);
    TORCH_CHECK_SIZE(packed, 2, 16 * K + (bk.half ? 8 : 0));
    TORCH_CHECK_DTYPE(unpacked, kHalf);

    int rows = (int) packed.size(0);
    int packed_cols = (int) packed.size(1);

    TORCH_CHECK(unpacked.size(1) % 128 == 0, "unpacked N dimension must be divisible by 128");
    TORCH_CHECK(n_offset % 128 == 0, "n_offset must be divisible by 128");
    TORCH_CHECK(n_offset >= 0, "n_offset must be non-negative");
    TORCH_CHECK(n_offset + unpacked.size(1) <= packed.size(1) * 16, "reconstruct slice exceeds packed tensor bounds");

    if (unpacked.numel() == 0)
        return;

    int cols = (int) (unpacked.size(1) / 16);
    int packed_n_offset = (int) (n_offset / 16);
    int cb = codebook_id(bk, mcg, mul1);

    auto k = get_recon_rtc(unpacked.get_device(), 0, "reconstruct_rtc", K, cb, bk.half);
    void* out_p = unpacked.data_ptr();
    const void* pk_p = packed.data_ptr();
    void* args[] = { &out_p, &pk_p, &packed_cols, &packed_n_offset };
    k->launch(cols / 8, rows, 1, args, stream);
}

void reconstruct
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K_,
    bool mcg,
    bool mul1
)
{
    TORCH_CHECK_SHAPES(unpacked, 1, packed, 1, 16);
    reconstruct_slice(unpacked, packed, K_, mcg, mul1, 0);
}

/*
Reconstruct in the original (unrotated) basis: fused suh/H/W_hat/H/svh. Both dims must be
multiples of 128. n_offset slices along n; svh must be pre-offset by the caller.
*/
void reconstruct_had_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    at::Tensor suh,
    at::Tensor svh,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset
)
{
    const Exl3DeviceGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_SHAPES(unpacked, 0, packed, 0, 16);
    TORCH_CHECK_SIZE(packed, 2, 16 * K + (bk.half ? 8 : 0));
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DTYPE(suh, kHalf);
    TORCH_CHECK_DTYPE(svh, kHalf);

    TORCH_CHECK(unpacked.size(0) % 128 == 0, "reconstruct_had: K dimension must be divisible by 128");
    TORCH_CHECK(unpacked.size(1) % 128 == 0, "reconstruct_had: N dimension must be divisible by 128");
    TORCH_CHECK(n_offset % 128 == 0, "n_offset must be divisible by 128");
    TORCH_CHECK(n_offset >= 0, "n_offset must be non-negative");
    TORCH_CHECK(n_offset + unpacked.size(1) <= packed.size(1) * 16, "reconstruct slice exceeds packed tensor bounds");
    TORCH_CHECK(suh.numel() >= unpacked.size(0), "reconstruct_had: suh size");
    TORCH_CHECK(svh.numel() >= unpacked.size(1), "reconstruct_had: svh size");

    if (unpacked.numel() == 0)
        return;

    int cb = codebook_id(bk, mcg, mul1);
    auto k = get_recon_rtc(unpacked.get_device(), 2, "reconstruct_had_rtc", K, cb, bk.half);

    void* out_p = unpacked.data_ptr();
    const void* pk_p = packed.data_ptr();
    const void* suh_p = suh.data_ptr();
    const void* svh_p = svh.data_ptr();
    int packed_blocks_n = (int) packed.size(1);
    int packed_n_offset = (int) (n_offset / 16);
    void* args[] = { &out_p, &pk_p, &suh_p, &svh_p, &packed_blocks_n, &packed_n_offset };
    k->launch((int) (unpacked.size(1) / 128), (int) (unpacked.size(0) / 128), 1, args, stream);
}

#if defined(USE_ROCM)
/*
Transposed variant of reconstruct_had_slice: writes [N_slice, K] row-major fp16 directly so
torch.mm(x, w.t()) uses fast TN GEMM kernels on gfx1201 instead of slow NN Tensile fallbacks.
*/
void reconstruct_had_slice_t
(
    at::Tensor unpacked,
    at::Tensor packed,
    at::Tensor suh,
    at::Tensor svh,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset
)
{
    const Exl3DeviceGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_SHAPES(unpacked, 1, packed, 0, 16);
    TORCH_CHECK_SIZE(packed, 2, 16 * K + (bk.half ? 8 : 0));
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DTYPE(suh, kHalf);
    TORCH_CHECK_DTYPE(svh, kHalf);

    TORCH_CHECK(unpacked.size(1) % 128 == 0, "reconstruct_had_t: K dimension must be divisible by 128");
    TORCH_CHECK(unpacked.size(0) % 128 == 0, "reconstruct_had_t: N dimension must be divisible by 128");
    TORCH_CHECK(n_offset % 128 == 0, "n_offset must be divisible by 128");
    TORCH_CHECK(n_offset >= 0, "n_offset must be non-negative");
    TORCH_CHECK(n_offset + unpacked.size(0) <= packed.size(1) * 16, "reconstruct slice exceeds packed tensor bounds");
    TORCH_CHECK(suh.numel() >= unpacked.size(1), "reconstruct_had_t: suh size");
    TORCH_CHECK(svh.numel() >= unpacked.size(0), "reconstruct_had_t: svh size");

    if (unpacked.numel() == 0)
        return;

    int cb = codebook_id(bk, mcg, mul1);
    auto k = get_recon_rtc(unpacked.get_device(), 5, "reconstruct_had_t_rtc", K, cb, bk.half);

    void* out_p = unpacked.data_ptr();
    const void* pk_p = packed.data_ptr();
    const void* suh_p = suh.data_ptr();
    const void* svh_p = svh.data_ptr();
    int packed_blocks_n = (int) packed.size(1);
    int packed_n_offset = (int) (n_offset / 16);
    void* args[] = { &out_p, &pk_p, &suh_p, &svh_p, &packed_blocks_n, &packed_n_offset };
    k->launch((int) (unpacked.size(0) / 128), (int) (unpacked.size(1) / 128), 1, args, stream);
}
#endif

/*
Batched reconstruct_had over B whole matrices of one shape: unpacked is [B, k, n] fp16
(contiguous), packed_ptrs / suh_ptrs / svh_ptrs are int64 device tensors of B addresses of
[k/16, n/16, 16K] trellis tensors and their k-length suh / n-length svh vectors. One launch
dequantizes all B matrices into the original basis (see reconstruct_had_slice).
*/
void reconstruct_had_batch
(
    at::Tensor unpacked,
    at::Tensor packed_ptrs,
    at::Tensor suh_ptrs,
    at::Tensor svh_ptrs,
    float K_,
    bool mcg,
    bool mul1
)
{
    const Exl3DeviceGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DIM(unpacked, 3);
    TORCH_CHECK(unpacked.is_contiguous(), "reconstruct_had_batch: unpacked must be contiguous");
    TORCH_CHECK_DTYPE(packed_ptrs, kLong);
    TORCH_CHECK_DTYPE(suh_ptrs, kLong);
    TORCH_CHECK_DTYPE(svh_ptrs, kLong);
    TORCH_CHECK(packed_ptrs.device() == unpacked.device(), "reconstruct_had_batch: pointer tables must be on the output device");
    TORCH_CHECK(packed_ptrs.is_contiguous() && suh_ptrs.is_contiguous() && svh_ptrs.is_contiguous(),
                "reconstruct_had_batch: pointer tables must be contiguous");

    int batch = (int) unpacked.size(0);
    int k_dim = (int) unpacked.size(1);
    int n_dim = (int) unpacked.size(2);
    TORCH_CHECK(packed_ptrs.numel() >= batch && suh_ptrs.numel() >= batch && svh_ptrs.numel() >= batch,
                "reconstruct_had_batch: pointer table too short");
    TORCH_CHECK(k_dim % 128 == 0, "reconstruct_had_batch: K dimension must be divisible by 128");
    TORCH_CHECK(n_dim % 128 == 0, "reconstruct_had_batch: N dimension must be divisible by 128");
    if (!batch || !unpacked.numel())
        return;

    int cb = codebook_id(bk, mcg, mul1);
    auto k = get_recon_rtc(unpacked.get_device(), 3, "reconstruct_had_batch_rtc", K, cb, bk.half);

    void* out_p = unpacked.data_ptr();
    const void* pk_ptrs = packed_ptrs.data_ptr();
    const void* su_ptrs = suh_ptrs.data_ptr();
    const void* sv_ptrs = svh_ptrs.data_ptr();
    int packed_blocks_n = n_dim / 16;
    uint64_t out_stride = (uint64_t) k_dim * (uint64_t) n_dim;
    void* args[] = { &out_p, &pk_ptrs, &su_ptrs, &sv_ptrs, &packed_blocks_n, &out_stride };
    k->launch(n_dim / 128, k_dim / 128, batch, args, stream);
}

/*
Batched reconstruct over B whole matrices of one shape: unpacked is [B, k, n] fp16 (contiguous),
packed_ptrs an int64 device tensor of B addresses of [k/16, n/16, 16K] trellis tensors. One
launch dequantizes all B matrices (rotated basis, as reconstruct).
*/
void reconstruct_batch
(
    at::Tensor unpacked,
    at::Tensor packed_ptrs,
    float K_,
    bool mcg,
    bool mul1
)
{
    const Exl3DeviceGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(!bk.half || mul1, "reconstruct: half-integer bitrates require the mul1 codebook");
    TORCH_CHECK_DTYPE(unpacked, kHalf);
    TORCH_CHECK_DIM(unpacked, 3);
    TORCH_CHECK(unpacked.is_contiguous(), "reconstruct_batch: unpacked must be contiguous");
    TORCH_CHECK_DTYPE(packed_ptrs, kLong);
    TORCH_CHECK(packed_ptrs.device() == unpacked.device(), "reconstruct_batch: pointer table must be on the output device");
    TORCH_CHECK(packed_ptrs.is_contiguous(), "reconstruct_batch: pointer table must be contiguous");

    int batch = (int) unpacked.size(0);
    int k_dim = (int) unpacked.size(1);
    int n_dim = (int) unpacked.size(2);
    TORCH_CHECK(packed_ptrs.numel() >= batch, "reconstruct_batch: pointer table too short");
    TORCH_CHECK(k_dim % 16 == 0, "reconstruct_batch: K dimension must be divisible by 16");
    TORCH_CHECK(n_dim % 128 == 0, "reconstruct_batch: N dimension must be divisible by 128");
    if (!batch || !unpacked.numel())
        return;

    int cb = codebook_id(bk, mcg, mul1);
    auto k = get_recon_rtc(unpacked.get_device(), 1, "reconstruct_batch_rtc", K, cb, bk.half);

    void* out_p = unpacked.data_ptr();
    const void* pk_ptrs = packed_ptrs.data_ptr();
    int packed_blocks_n = n_dim / 16;
    uint64_t out_stride = (uint64_t) k_dim * (uint64_t) n_dim;
    void* args[] = { &out_p, &pk_ptrs, &packed_blocks_n, &out_stride };
    k->launch(n_dim / 128, k_dim / 16, batch, args, stream);
}

float reconstruct_int8_slice
(
    at::Tensor unpacked,
    at::Tensor packed,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset
)
{
    const Exl3DeviceGuard device_guard(unpacked.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const BitsK bk = bits_from_K(K_);
    const int K = bk.bits;
    TORCH_CHECK(mul1 && !mcg, "reconstruct_int8_slice: requires the mul1 codebook");
    TORCH_CHECK_DTYPE(unpacked, kChar);
    TORCH_CHECK_DIM(unpacked, 2);
    TORCH_CHECK(unpacked.is_contiguous(), "reconstruct_int8_slice: unpacked must be contiguous [N_slice, K]");
    TORCH_CHECK_SHAPES(unpacked, 1, packed, 0, 16);
    TORCH_CHECK_SIZE(packed, 2, 16 * K + (bk.half ? 8 : 0));

    int size_n = (int) unpacked.size(0);
    int size_k = (int) unpacked.size(1);
    int packed_cols = (int) packed.size(1);

    TORCH_CHECK(size_k % 128 == 0, "reconstruct_int8_slice: K must be divisible by 128");
    TORCH_CHECK(size_n % 32 == 0, "reconstruct_int8_slice: N_slice must be divisible by 32");
    TORCH_CHECK(n_offset % 32 == 0, "reconstruct_int8_slice: n_offset must be divisible by 32");
    TORCH_CHECK(n_offset >= 0, "reconstruct_int8_slice: n_offset must be non-negative");
    TORCH_CHECK(n_offset + size_n <= packed.size(1) * 16, "reconstruct_int8_slice: slice exceeds packed bounds");

    if (unpacked.numel() == 0)
        return RECON_INT8_SCALE_MUL1;

    int packed_n_offset = (int) (n_offset / 16);
    auto k = get_recon_rtc(unpacked.get_device(), 4, "reconstruct_int8_rtc", K, 2, bk.half);

    void* out_p = unpacked.data_ptr();
    const void* pk_p = packed.data_ptr();
    void* args[] = { &out_p, &pk_p, &packed_cols, &packed_n_offset, &size_k };
    k->launch(size_n / 32, size_k / 128, 1, args, stream);
    return RECON_INT8_SCALE_MUL1;
}
