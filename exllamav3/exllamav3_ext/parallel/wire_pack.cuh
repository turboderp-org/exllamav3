#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

// Shared 16-byte vectorized wire pack/unpack/round/store helpers for direct TP all-reduce kernels
// (used by both GPU-SHM direct all-reduce in all_reduce_cpu.cu and CUDA IPC P2P all-reduce in
// all_reduce_p2p.cu so wire rounding is structurally identical across paths):
//   - fp32 / bf16 tensors use a bf16 wire (16 bytes per 8 elements, round-to-nearest-up)
//   - fp16 tensors use a verbatim fp16 wire (16 bytes per 8 elements)
#define TP_WIRE_FLOAT 0
#define TP_WIRE_HALF  1
#define TP_WIRE_BF16  2

template <int dtype>
__device__ __forceinline__ uint4 tp_wire_pack_u4(const uint8_t* data, size_t i)
{
    if constexpr (dtype == TP_WIRE_FLOAT)
    {
        const uint4* d4 = (const uint4*) data;
        uint4 v0 = d4[2 * i];
        uint4 v1 = d4[2 * i + 1];
        return uint4 {
            ((v0.y + 0x8000u) & 0xffff0000u) | ((v0.x + 0x8000u) >> 16),
            ((v0.w + 0x8000u) & 0xffff0000u) | ((v0.z + 0x8000u) >> 16),
            ((v1.y + 0x8000u) & 0xffff0000u) | ((v1.x + 0x8000u) >> 16),
            ((v1.w + 0x8000u) & 0xffff0000u) | ((v1.z + 0x8000u) >> 16)
        };
    }
    else
    {
        // TP_WIRE_HALF (fp16 wire) and TP_WIRE_BF16 (bf16 wire): raw 16B copy
        return ((const uint4*) data)[i];
    }
}

template <int dtype>
__device__ __forceinline__ void tp_wire_unpack_8f(uint4 p, float out[8])
{
    if constexpr (dtype == TP_WIRE_HALF)
    {
        half2 h0 = *reinterpret_cast<const half2*>(&p.x);
        half2 h1 = *reinterpret_cast<const half2*>(&p.y);
        half2 h2 = *reinterpret_cast<const half2*>(&p.z);
        half2 h3 = *reinterpret_cast<const half2*>(&p.w);
        out[0] = __half2float(h0.x); out[1] = __half2float(h0.y);
        out[2] = __half2float(h1.x); out[3] = __half2float(h1.y);
        out[4] = __half2float(h2.x); out[5] = __half2float(h2.y);
        out[6] = __half2float(h3.x); out[7] = __half2float(h3.y);
    }
    else
    {
        out[0] = __uint_as_float(p.x << 16);
        out[1] = __uint_as_float(p.x & 0xffff0000u);
        out[2] = __uint_as_float(p.y << 16);
        out[3] = __uint_as_float(p.y & 0xffff0000u);
        out[4] = __uint_as_float(p.z << 16);
        out[5] = __uint_as_float(p.z & 0xffff0000u);
        out[6] = __uint_as_float(p.w << 16);
        out[7] = __uint_as_float(p.w & 0xffff0000u);
    }
}

template <int dtype>
__device__ __forceinline__ void tp_wire_round_8f(float acc[8])
{
    if constexpr (dtype == TP_WIRE_HALF)
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            acc[k] = __half2float(__float2half_rn(acc[k]));
    }
    else
    {
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            acc[k] = __uint_as_float((__float_as_uint(acc[k]) + 0x8000u) & 0xffff0000u);
    }
}

template <int dtype>
__device__ __forceinline__ void tp_wire_store_8f(uint8_t* data, size_t i, const float acc[8])
{
    if constexpr (dtype == TP_WIRE_FLOAT)
    {
        uint4* d4 = (uint4*) data;
        d4[2 * i] = uint4 {
            (__float_as_uint(acc[0]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[1]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[2]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[3]) + 0x8000u) & 0xffff0000u
        };
        d4[2 * i + 1] = uint4 {
            (__float_as_uint(acc[4]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[5]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[6]) + 0x8000u) & 0xffff0000u,
            (__float_as_uint(acc[7]) + 0x8000u) & 0xffff0000u
        };
    }
    else if constexpr (dtype == TP_WIRE_HALF)
    {
        half2 h0 = __floats2half2_rn(acc[0], acc[1]);
        half2 h1 = __floats2half2_rn(acc[2], acc[3]);
        half2 h2 = __floats2half2_rn(acc[4], acc[5]);
        half2 h3 = __floats2half2_rn(acc[6], acc[7]);
        uint4 packed;
        packed.x = *reinterpret_cast<uint32_t*>(&h0);
        packed.y = *reinterpret_cast<uint32_t*>(&h1);
        packed.z = *reinterpret_cast<uint32_t*>(&h2);
        packed.w = *reinterpret_cast<uint32_t*>(&h3);
        ((uint4*) data)[i] = packed;
    }
    else
    {
        uint4 packed {
            (((__float_as_uint(acc[1]) + 0x8000u) & 0xffff0000u) | ((__float_as_uint(acc[0]) + 0x8000u) >> 16)),
            (((__float_as_uint(acc[3]) + 0x8000u) & 0xffff0000u) | ((__float_as_uint(acc[2]) + 0x8000u) >> 16)),
            (((__float_as_uint(acc[5]) + 0x8000u) & 0xffff0000u) | ((__float_as_uint(acc[4]) + 0x8000u) >> 16)),
            (((__float_as_uint(acc[7]) + 0x8000u) & 0xffff0000u) | ((__float_as_uint(acc[6]) + 0x8000u) >> 16))
        };
        ((uint4*) data)[i] = packed;
    }
}
