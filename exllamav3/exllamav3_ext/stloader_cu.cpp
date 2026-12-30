// Pure-C++ host launcher for in-place BF16 -> FP16 safetensors conversion.
// Device kernel is runtime-compiled via NVRTC / hipRTC from rtc_kernels/util_kernels.cuh.

#include "stloader_cu.cuh"
#include <cstdint>
#include <memory>

#include "util.h"
#include "rtc_kernel.h"

namespace {

// Exact IEEE-754 round-to-nearest-even BF16 -> FP16 in pure integer ops (immune to -Ofast/-ffast-math).
inline uint16_t bf16_bits_to_fp16_bits(uint16_t b)
{
    const uint32_t sign = b & 0x8000u;
    const uint32_t exp  = (b >> 7) & 0xffu;
    const uint32_t man  = b & 0x7fu;

    if (exp == 0xffu)
        return (uint16_t) (man ? (sign | 0x7e00u | (man << 3)) : (sign | 0x7c00u));
    if (exp > 142u)
        return (uint16_t) (sign | 0x7c00u);
    if (exp >= 113u)
        return (uint16_t) (sign | ((exp - 112u) << 10) | (man << 3));
    if (exp >= 110u)
        return (uint16_t) (sign | ((0x80u | man) << (exp - 110u)));
    if (exp >= 102u)
    {
        const uint32_t m = 0x80u | man;
        const uint32_t sh = 110u - exp;
        const uint32_t half_bit = 1u << (sh - 1u);
        const uint32_t rem = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) q += 1u;
        return (uint16_t) (sign | q);
    }
    return (uint16_t) sign;
}

}  // namespace

void inplace_bf16_to_fp16_cpu
(
    void* buffer,
    const size_t numel
)
{
    uint16_t* p = (uint16_t*) buffer;
    for (size_t i = 0; i < numel; ++i)
        p[i] = bf16_bits_to_fp16_bits(p[i]);
}

cudaError_t inplace_bf16_to_fp16_cuda
(
    void* buffer,
    const size_t numel,
    cudaStream_t stream
)
{
    uint8_t* pairs = (uint8_t*) buffer;
    size_t n = numel;
    void* head = nullptr;
    if (n && ((uintptr_t) pairs & 2))
    {
        head = pairs;
        pairs += 2;
        n -= 1;
    }
    uint64_t numel2 = (uint64_t) (n / 2);
    int odd_tail = (int) (n & 1);
    size_t total_threads = (size_t) numel2 + (size_t) odd_tail;
    if (!total_threads && !head) return cudaSuccess;
    int blocks = (int) (total_threads ? CEIL_DIVIDE(total_threads, (size_t) 1024) : 1);

    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;

    auto k = rtc_get_or_compile(
        dev,
        "util_bf16_to_fp16",
        {"rtc_kernels/util_kernels.cuh"},
        "inplace_bf16_to_fp16_rtc",
        {{"KERNEL_KIND", "0"}},
        {},
        1024, 1, 1,
        0
    );
    void* buf_p = (void*) pairs;
    void* args[] = { &buf_p, &numel2, &odd_tail, &head };
    CUresult r = k->try_launch(blocks, 1, 1, args, stream);
    return r == CUDA_SUCCESS ? cudaSuccess : cudaErrorUnknown;
}
