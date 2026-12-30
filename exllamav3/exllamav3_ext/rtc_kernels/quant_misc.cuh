// Runtime-compiled (NVRTC / hipRTC) small quant utility kernels:
//   KERNEL_KIND:
//     0 = pack_trellis_rtc       (K_BITS)
//     1 = unpack_trellis_rtc     (K_BITS)
//     2 = pack_signs_rtc
//     3 = pack_trellis_frac_rtc
//     4 = unpack_trellis_frac_rtc
//     5 = count_inf_nan_rtc      (K_FP32)
//     6 = count_inf_nan_rows_rtc (K_FP32)
//     7 = pack_upper_add_rtc
//     8 = thrash_l2_read_rtc

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(128)
void pack_trellis_rtc(u16* __restrict__ g_packed, const u16* __restrict__ g_unpacked)
{
    constexpr int K = K_BITS;
    constexpr int packed_size = 256 * K / 16;
    __shared__ u16 s_unpacked[256];
    __shared__ u16 s_packed[packed_size];

    int t = threadIdx.x;
    g_packed += (u64) (gridDim.x * blockIdx.y + blockIdx.x) * packed_size;
    g_unpacked += (u64) (gridDim.x * blockIdx.y + blockIdx.x) * 256;

    ((u32*) s_unpacked)[t] = ((const u32*) g_unpacked)[t];
    __syncthreads();

    const int spans = 16;
    const int len = 256 / spans;
    if (t < spans)
    {
        int i = len * t;
        int j = K * t;
        int k = 32;
        u32 buf = 0u;
        for (int n = 0; n < len; ++n)
        {
            u32 v = (u32) s_unpacked[i] & ((1u << K) - 1u);
            k -= K;
            buf |= (v << k);
            if (k <= 16)
            {
                s_packed[j] = (u16) (buf >> 16);
                buf <<= 16;
                k += 16;
                j++;
            }
            i++;
        }
    }
    __syncthreads();

    if (t < packed_size / 2)
        ((u32*) g_packed)[t] = rtc_swap16(((const u32*) s_packed)[t]);
}

#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(128)
void unpack_trellis_rtc(u16* __restrict__ g_unpacked, const u16* __restrict__ g_packed)
{
    constexpr int K = K_BITS;
    constexpr int packed_size = 256 * K / 16;
    __shared__ u16 s_packed[packed_size];

    int t = threadIdx.x;
    g_packed += (u64) (gridDim.x * blockIdx.y + blockIdx.x) * packed_size;
    g_unpacked += (u64) (gridDim.x * blockIdx.y + blockIdx.x) * 256;

    if (t < packed_size / 2)
        ((u32*) s_packed)[t] = ((const u32*) g_packed)[t];
    __syncthreads();

    int b0 = t * 2 * K + K - 16 + 256 * K;
    int b1 = b0 + K;
    int b2 = b1 + 16;
    int i0 = b0 / 32;
    int i1 = (b2 - 1) / 32;
    int s1 = (i1 + 1) * 32 - b2;

    u32 a = ((const u32*) s_packed)[i0 % (K * 256 / 32)];
    u32 b = ((const u32*) s_packed)[i1 % (K * 256 / 32)];

    u32 w1 = rtc_funnelshift_r(b, a, (u32) s1);
    u32 w0 = (w1 >> K) & 0xffffu;
    w1 &= 0xffffu;
    ((u32*) g_unpacked)[t] = (w1 << 16) | w0;
}

#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(32)
void pack_signs_rtc(u16* __restrict__ g_packed, const u16* __restrict__ g_unpacked, int cols)
{
    int t = threadIdx.x;
    int idx = 32 * blockIdx.x + t;
    if (idx >= cols) return;
    g_unpacked += (u64) 16 * idx;
    g_packed += idx;

    u16 out = 0u;
    for (int i = 0; i < 16; ++i)
    {
        u16 v = *g_unpacked++ & 0x8000u;
        out >>= 1;
        out |= v;
    }
    *g_packed = out;
}

#elif KERNEL_KIND == 3 || KERNEL_KIND == 4

namespace rtc_frac_ns {

constexpr int FRAC_MAX_WORDS = 64;

RTC_INLINE int frac_d(int i, int ka, u32 mask) { return ka + (int) ((mask >> (i & 15)) & 1u); }

RTC_INLINE int frac_s(int i, int ka, u32 mask, int bpb)
{
    int s = (i >> 4) * bpb;
    for (int j = 0; j <= (i & 15); ++j) s += frac_d(j, ka, mask);
    return s;
}

RTC_INLINE u32 frac_window(const u32* words, int nw, int start)
{
    const int R = nw * 32;
    start %= R; if (start < 0) start += R;
    const int wi = start >> 5, o = start & 31;
    const u64 v = ((u64) words[wi] << 32) | (u64) words[(wi + 1) % nw];
    return (u32) ((v >> (48 - o)) & 0xffffu);
}

}  // namespace rtc_frac_ns

#if KERNEL_KIND == 3
extern "C" __global__ __launch_bounds__(128)
void pack_trellis_frac_rtc(
    u16* __restrict__ g_packed, const u16* __restrict__ g_unpacked,
    int num_tiles, int ka, u32 mask, int bpb)
{
    using namespace rtc_frac_ns;
    const int tile = blockIdx.x * 128 + threadIdx.x;
    if (tile >= num_tiles) return;
    const int nw = bpb / 2;
    u32 words[FRAC_MAX_WORDS];
    for (int w = 0; w < nw; ++w) words[w] = 0u;
    const u16* idx = g_unpacked + (u64) tile * 256;
    int pos = 0;
    for (int i = 0; i < 256; ++i)
    {
        const int d = frac_d(i, ka, mask);
        const u32 v = (u32) idx[i] & ((1u << d) - 1u);
        for (int b = d - 1; b >= 0; --b, ++pos)
            if ((v >> b) & 1u) words[pos >> 5] |= 1u << (31 - (pos & 31));
    }
    u32* out = (u32*) (g_packed + (u64) tile * bpb);
    for (int w = 0; w < nw; ++w) out[w] = words[w];
}
#else
extern "C" __global__ __launch_bounds__(32)
void unpack_trellis_frac_rtc(
    u16* __restrict__ g_unpacked, const u16* __restrict__ g_packed,
    int ka, u32 mask, int bpb)
{
    using namespace rtc_frac_ns;
    __shared__ u32 words[FRAC_MAX_WORDS];
    const int tile = blockIdx.x;
    const int t = threadIdx.x;
    const int nw = bpb / 2;
    for (int w = t; w < nw; w += 32) words[w] = ((const u32*) (g_packed + (u64) tile * bpb))[w];
    rtc_syncwarp();
    for (int j = 0; j < 8; ++j)
    {
        const int i = t * 8 + j;
        g_unpacked[(u64) tile * 256 + i] = (u16) frac_window(words, nw, frac_s(i, ka, mask, bpb) - 16);
    }
}
#endif

#elif KERNEL_KIND == 5

RTC_INLINE u64 warp_reduce_sum_u64(u64 v)
{
    for (int offset = 16; offset > 0; offset >>= 1)
        v += rtc_shfl_down(v, offset);
    return v;
}

extern "C" __global__ __launch_bounds__(1024)
void count_inf_nan_rtc(const void* __restrict__ x, u64* __restrict__ y, u64 numel)
{
    constexpr int NUM_THREADS = 1024;
    constexpr u64 BLOCK_SIZE = 32768u;
    __shared__ u64 shared[NUM_THREADS / 32];

    u64 idx = (u64) blockIdx.x * BLOCK_SIZE + threadIdx.x;
    u64 max_idx = (u64) blockIdx.x * BLOCK_SIZE + BLOCK_SIZE;
    if (max_idx > numel) max_idx = numel;

    u64 thread_inf = 0u, thread_nan = 0u;
    for (; idx < max_idx; idx += NUM_THREADS)
    {
        if constexpr (K_FP32 != 0)
        {
            float val = ((const float*) x)[idx];
            if (rtc_isinf_f(val)) thread_inf++;
            if (rtc_isnan_f(val)) thread_nan++;
        }
        else
        {
            rtc_half val = ((const rtc_half*) x)[idx];
            if (rtc_isinf_h(val)) thread_inf++;
            if (rtc_isnan_h(val)) thread_nan++;
        }
    }

    auto block_sum = [&](u64 v) -> u64
    {
        int lane_id = threadIdx.x & 31;
        int warp_id = threadIdx.x >> 5;
        v = warp_reduce_sum_u64(v);
        if (lane_id == 0) shared[warp_id] = v;
        __syncthreads();
        if (warp_id == 0)
        {
            v = lane_id < (NUM_THREADS / 32) ? shared[lane_id] : 0u;
            v = warp_reduce_sum_u64(v);
        }
        __syncthreads();
        return v;
    };

    thread_inf = block_sum(thread_inf);
    thread_nan = block_sum(thread_nan);
    if (threadIdx.x == 0)
    {
        rtc_atomic_add_u64(y + 0, thread_inf);
        rtc_atomic_add_u64(y + 1, thread_nan);
    }
}

#elif KERNEL_KIND == 6

extern "C" __global__ __launch_bounds__(256)
void count_inf_nan_rows_rtc(
    void* __restrict__ x,
    u64* __restrict__ inf_nan,
    u8* __restrict__ row_finite,
    u64* __restrict__ bad_rows,
    i64 rows,
    i64 dim,
    int zero_bad_inplace)
{
    constexpr int ROW_THREADS = 256;
    i64 r = (i64) blockIdx.x;
    if (r >= rows) return;

    u64 t_inf = 0u, t_nan = 0u;
    for (i64 c = threadIdx.x; c < dim; c += ROW_THREADS)
    {
        if constexpr (K_FP32 != 0)
        {
            float val = ((float*) x)[r * dim + c];
            if (rtc_isinf_f(val)) t_inf++;
            if (rtc_isnan_f(val)) t_nan++;
        }
        else
        {
            rtc_half val = ((rtc_half*) x)[r * dim + c];
            if (rtc_isinf_h(val)) t_inf++;
            if (rtc_isnan_h(val)) t_nan++;
        }
    }

    __shared__ u64 s_inf[ROW_THREADS];
    __shared__ u64 s_nan[ROW_THREADS];
    s_inf[threadIdx.x] = t_inf;
    s_nan[threadIdx.x] = t_nan;
    __syncthreads();

    for (int stride = ROW_THREADS >> 1; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
        {
            s_inf[threadIdx.x] += s_inf[threadIdx.x + stride];
            s_nan[threadIdx.x] += s_nan[threadIdx.x + stride];
        }
        __syncthreads();
    }

    bool ok = (s_inf[0] == 0u) && (s_nan[0] == 0u);
    if (threadIdx.x == 0)
    {
        if (s_inf[0]) rtc_atomic_add_u64(inf_nan + 0, s_inf[0]);
        if (s_nan[0]) rtc_atomic_add_u64(inf_nan + 1, s_nan[0]);
        if (row_finite) row_finite[r] = ok ? (u8) 1 : (u8) 0;
        if (bad_rows && !ok) rtc_atomic_add_u64(bad_rows, 1u);
    }

    if (zero_bad_inplace && !ok)
    {
        for (i64 c = threadIdx.x; c < dim; c += ROW_THREADS)
        {
            if constexpr (K_FP32 != 0) ((float*) x)[r * dim + c] = 0.0f;
            else                       ((rtc_half*) x)[r * dim + c] = rtc_h_from_u16(0u);
        }
    }
}

#elif KERNEL_KIND == 7

extern "C" __global__ __launch_bounds__(256)
void pack_upper_add_rtc(float* __restrict__ packed_H, const float* __restrict__ gram, int n, int nb)
{
    constexpr int ROW_THREADS = 256;
    constexpr int PACK_BLOCK = 64;
    int pid = blockIdx.x;
    int bi = 0;
    int base = 0;
    for (int r = 0; r < nb; ++r)
    {
        int row_len = nb - r;
        if (pid >= base && pid < base + row_len) { bi = r; break; }
        base += row_len;
    }
    int bj = bi + (pid - base);
    int r0 = bi * PACK_BLOCK;
    int c0 = bj * PACK_BLOCK;
    float* dst = packed_H + (i64) pid * (PACK_BLOCK * PACK_BLOCK);

    for (int idx = threadIdx.x; idx < PACK_BLOCK * PACK_BLOCK; idx += ROW_THREADS)
    {
        int r = idx >> 6;
        int c = idx & 63;
        int gr = r0 + r;
        int gc = c0 + c;
        if (gr < n && gc < n)
            dst[idx] += gram[(i64) gr * n + gc];
    }
}

#elif KERNEL_KIND == 8

__device__ u32 g_l2_thrash_sink;

extern "C" __global__ __launch_bounds__(256)
void thrash_l2_read_rtc(const uint4* __restrict__ ptr, u64 count_u4)
{
    u64 idx = (u64) blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64) gridDim.x * blockDim.x;
    u32 acc = 0u;
    for (; idx < count_u4; idx += stride)
    {
        uint4 v = rtc_ldcg_u4(ptr + idx);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    RTC_UNROLL
    for (int off = 16; off > 0; off >>= 1)
        acc ^= rtc_shfl_xor(acc, off);
    if ((threadIdx.x & 31) == 0 && acc == 0x13579bdfu)
        g_l2_thrash_sink = acc;
}

#endif
