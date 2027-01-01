// NVRTC / hipRTC utility kernels (ported from stloader_cu.cu, softcap.cu, histogram.cu,
// moe_unswizzle.cu, dequant_blocks.cu, and rocm/hgemm_narrow_rdna.cuh). Zero system headers.
//
// Compile-time macros:
//   KERNEL_KIND:
//     0 = inplace_bf16_to_fp16_rtc  ()
//     1 = softcap_f32_rtc           ()
//     2 = softcap_f16_rtc           ()
//     3 = histogram_rtc             (K_FP32)
//     4 = moe_unswizzle_rtc         (K_Q)
//     5 = dequant_blocks_rtc        (K_FMT, K_SCALE_E8M0, K_HAS_SCALE, K_SRC_T)
//     6 = hgemm_narrow_partial_rtc  ()
//     7 = hgemm_narrow_reduce_rtc   (K_FP32)
//     8 = moe_unswizzle_nsplit_rtc  (K_Q)

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif
#ifndef K_FP32
#define K_FP32 0
#endif
#ifndef K_Q
#define K_Q 0
#endif
#ifndef K_FMT
#define K_FMT 0
#endif
#ifndef K_SCALE_E8M0
#define K_SCALE_E8M0 0
#endif
#ifndef K_HAS_SCALE
#define K_HAS_SCALE 0
#endif
#ifndef K_SRC_T
#define K_SRC_T 0
#endif

// ============================================================================================
// KERNEL_KIND 0: inplace_bf16_to_fp16_rtc
// ============================================================================================

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(1024)
void inplace_bf16_to_fp16_rtc
(
    void* __restrict__ buffer,
    const u64 numel2,
    const int odd_tail,
    void* __restrict__ head
)
{
    u64 i = (u64) blockIdx.x * 1024u + (u64) threadIdx.x;

    if (i < numel2)
    {
        const u32* rd2 = (const u32*) buffer;
        rtc_half2* wr2 = (rtc_half2*) buffer;
        u32 b2 = rd2[i];
        float lo = rtc_bf16_to_f((u16) (b2 & 0xffffu));
        float hi = rtc_bf16_to_f((u16) (b2 >> 16));
        wr2[i] = rtc_f2_to_h2(lo, hi);
    }
    else if (i == numel2 && odd_tail)
    {
        const u16* rd = (const u16*) buffer;
        rtc_half* wr = (rtc_half*) buffer;
        wr[numel2 * 2] = rtc_f_to_h(rtc_bf16_to_f(rd[numel2 * 2]));
    }

    if (head && i == 0)
    {
        u16 b = *(const u16*) head;
        *(rtc_half*) head = rtc_f_to_h(rtc_bf16_to_f(b));
    }
}

// ============================================================================================
// KERNEL_KIND 1 & 2: softcap_f32_rtc / softcap_f16_rtc
// ============================================================================================

#elif KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(1024)
void softcap_f32_rtc
(
    const float* __restrict__ x,
    float* __restrict__ y,
    const u64 numel,
    const float scale
)
{
    u64 idx = (u64) blockIdx.x * 1024u + (u64) threadIdx.x;
    if (idx >= numel) return;
    float v = x[idx];
    v /= scale;
    v = tanhf(v);
    v *= scale;
    y[idx] = v;
}

#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(1024)
void softcap_f16_rtc
(
    const rtc_half* __restrict__ x,
    rtc_half* __restrict__ y,
    const u64 numel,
    const float scale
)
{
    u64 idx = ((u64) blockIdx.x * 1024u + (u64) threadIdx.x) * 2u;
    if (idx >= numel) return;
    if (idx + 1u >= numel)
    {
        float v = rtc_h_to_f(x[idx]);
        y[idx] = rtc_f_to_h(tanhf(v / scale) * scale);
        return;
    }

    rtc_half2 v01 = *((const rtc_half2*) (x + idx));
    float v0 = rtc_h2_lo_f(v01) / scale;
    float v1 = rtc_h2_hi_f(v01) / scale;
    v0 = tanhf(v0) * scale;
    v1 = tanhf(v1) * scale;
    *((rtc_half2*) (y + idx)) = rtc_f2_to_h2(v0, v1);
}

// ============================================================================================
// KERNEL_KIND 3: histogram_rtc
// ============================================================================================

#elif KERNEL_KIND == 3

template <bool FP32>
RTC_INLINE void histogram_body
(
    const void* __restrict__ input_ptr,
    u64* __restrict__ output_ptr,
    u64 numel,
    u64 num_bins,
    float min_value,
    float max_value,
    int exclusive
)
{
    __shared__ u64 histogram[1024];

    for (int i = threadIdx.x; i < (int) num_bins; i += 1024)
        histogram[i] = 0;
    __syncthreads();

    for (u64 i = threadIdx.x; i < numel; i += 1024u)
    {
        float val;
        if constexpr (FP32)
            val = ((const float*) input_ptr)[i];
        else
            val = rtc_h_to_f(((const rtc_half*) input_ptr)[i]);

        if (exclusive)
        {
            if (val < min_value) continue;
            if (val > max_value) continue;
        }

        val -= min_value;
        val /= (max_value - min_value);
        val *= (float) num_bins;
        int idx = (int) val;
        if (idx < 0) idx = 0;
        if (idx >= (int) num_bins) idx = (int) num_bins - 1;
#if RTC_ROCM
        __hip_atomic_fetch_add(&histogram[idx], (u64) 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#else
        atomicAdd((unsigned long long*) &histogram[idx], 1ULL);
#endif
    }
    __syncthreads();

    for (int i = threadIdx.x; i < (int) num_bins; i += 1024)
        output_ptr[i] = histogram[i];
}

extern "C" __global__ __launch_bounds__(1024)
void histogram_rtc
(
    const void* __restrict__ input_ptr,
    u64* __restrict__ output_ptr,
    u64 numel,
    u64 num_bins,
    float min_value,
    float max_value,
    int exclusive
)
{
    histogram_body<(K_FP32 != 0)>(input_ptr, output_ptr, numel, num_bins, min_value, max_value, exclusive);
}

// ============================================================================================
// KERNEL_KIND 4 & 8: moe_unswizzle_rtc / moe_unswizzle_nsplit_rtc
// ============================================================================================

#elif KERNEL_KIND == 4 || KERNEL_KIND == 8

constexpr int MOE_NSPLIT_MAX_WORKERS = 8;

struct NsplitDesc
{
    int num_workers;
    int split_along_k;
    u64 w_base_b[MOE_NSPLIT_MAX_WORKERS];
    u64 w_expert_stride_b[MOE_NSPLIT_MAX_WORKERS];
    u64 w_proj_off_b[MOE_NSPLIT_MAX_WORKERS];
    int w_tile_start[MOE_NSPLIT_MAX_WORKERS];
    int w_tile_count[MOE_NSPLIT_MAX_WORKERS];
};

template <int Q>
RTC_INLINE void moe_unswizzle_restore_run
(
    const u8* __restrict__ src_base,
    uint4* __restrict__ d,
    const int kt,
    const int r,
    const int tiles_k,
    const int tiles_n,
    const int tile_b,
    const int group,
    const int planar
)
{
    constexpr int NUM_THREADS = 128;
    if (!group)
    {
        const u64 src_off = ((u64) kt * (u64) tiles_n + (u64) r * 8u) * (u64) tile_b;
        const u64 run_b = (u64) 8 * (u64) tile_b;
        const uint4* s = reinterpret_cast<const uint4*>(src_base + src_off);
        for (int i = threadIdx.x; i < (int) (run_b / 16u); i += NUM_THREADS)
            d[i] = s[i];
        return;
    }
    const u64 sub_b = (u64) group * (u64) tile_b;
    if constexpr (Q > 0 && (Q % 2 == 0))
    {
        constexpr int bits = Q / 2;
        constexpr int wd = 8 * bits;
        constexpr int n_dw = 2 * wd;
        static_assert(n_dw <= NUM_THREADS, "moe_unswizzle: n_dw exceeds threads");
        const int i = threadIdx.x;
        if (i < n_dw)
        {
            const int w = i >= wd ? i - wd : i;
            const int src_idx = (i - w) + 8 * (w % bits) + w / bits;
            RTC_UNROLL
            for (int s = 0; s < 4; ++s)
            {
                const u64 sub_src = ((u64) (r * 4 + s) * (u64) tiles_k + (u64) kt) * sub_b;
                const u32* ss = reinterpret_cast<const u32*>(src_base + sub_src);
                u32* dd = reinterpret_cast<u32*>(d + (u64) s * (sub_b / 16u));
                dd[i] = ss[src_idx];
            }
        }
        return;
    }
    else
    {
        for (int s = 0; s < 8 / group; ++s)
        {
            const u64 sub_src = ((u64) (r * (8 / group) + s) * (u64) tiles_k + (u64) kt) * sub_b;
            uint4* sd = d + (u64) s * (sub_b / 16u);
            if (!planar)
            {
                const uint4* ss = reinterpret_cast<const uint4*>(src_base + sub_src);
                for (int i = threadIdx.x; i < (int) (sub_b / 16u); i += NUM_THREADS)
                    sd[i] = ss[i];
                continue;
            }
            if (tile_b % 32)
            {
                const int q = Q ? Q : tile_b / 16;
                const int wd = tile_b / 4;
                const u32* ss = reinterpret_cast<const u32*>(src_base + sub_src);
                u32* dd = reinterpret_cast<u32*>(sd);
                for (int i = threadIdx.x; i < (int) (sub_b / 4u); i += NUM_THREADS)
                {
                    const int w = i % wd;
                    const int tile0 = i - w;
                    const int hl = 2 * w + 1, hh = 2 * w;
                    const int pl = 8 * (hl % q) + hl / q;
                    const int ph = 8 * (hh % q) + hh / q;
                    const u32 a = ss[tile0 + (pl >> 1)];
                    const u32 b = ss[tile0 + (ph >> 1)];
                    const u32 sel = (u32) (((pl & 1) ? 0x0032 : 0x0010) | ((ph & 1) ? 0x7600 : 0x5400));
                    dd[i] = rtc_byte_perm(a, b, sel);
                }
                continue;
            }
            const int bits = tile_b / 32;
            const int wd = tile_b / 4;
            const u32* ss = reinterpret_cast<const u32*>(src_base + sub_src);
            u32* dd = reinterpret_cast<u32*>(sd);
            for (int i = threadIdx.x; i < (int) (sub_b / 4u); i += NUM_THREADS)
            {
                const int w = i % wd;
                dd[i] = ss[(i - w) + 8 * (w % bits) + w / bits];
            }
        }
    }
}

#if KERNEL_KIND == 4

extern "C" __global__ __launch_bounds__(128)
void moe_unswizzle_rtc
(
    const u8* __restrict__ src,
    u8* __restrict__ dst,
    const u64 expert_stride_b,
    const u64 proj_off_b,
    const int tiles_k,
    const int tiles_n,
    const int runtime_tile_b,
    const int runtime_group,
    const int runtime_planar
)
{
    constexpr int Q = K_Q;
    const int tile_b = Q ? 16 * Q : runtime_tile_b;
    const int group = Q ? 2 : runtime_group;
    const int planar = Q ? 1 : runtime_planar;
    const int runs = tiles_n / 8;
    const int kt = (int) blockIdx.x / runs;
    const int r = (int) blockIdx.x % runs;
    const u64 base = (u64) blockIdx.y * expert_stride_b + proj_off_b;
    const u64 run_off = base + ((u64) kt * (u64) tiles_n + (u64) r * 8u) * (u64) tile_b;
    uint4* d = reinterpret_cast<uint4*>(dst + run_off);
    moe_unswizzle_restore_run<Q>(src + base, d, kt, r, tiles_k, tiles_n, tile_b, group, planar);
}

#else // KERNEL_KIND == 8

extern "C" __global__ __launch_bounds__(128)
void moe_unswizzle_nsplit_rtc
(
    const u8* __restrict__ src,
    u8* __restrict__ dst,
    const u64 dst_expert_stride_b,
    const u64 dst_proj_off_b,
    const int tiles_k,
    const int tiles_n,
    const int runtime_tile_b,
    const int runtime_group,
    const int runtime_planar,
    const NsplitDesc desc
)
{
    constexpr int Q = K_Q;
    const int tile_b = Q ? 16 * Q : runtime_tile_b;
    const int group = Q ? 2 : runtime_group;
    const int planar = Q ? 1 : runtime_planar;
    const int runs = tiles_n / 8;
    const int kt = (int) blockIdx.x / runs;
    const int r = (int) blockIdx.x % runs;
    const int coord = desc.split_along_k ? kt : (r * 8);
    int w = 0;
    for (int i = 0; i < desc.num_workers; ++i)
    {
        if (coord < desc.w_tile_start[i] + desc.w_tile_count[i]) { w = i; break; }
    }
    const u64 src_base = desc.w_base_b[w] + (u64) blockIdx.y * desc.w_expert_stride_b[w] + desc.w_proj_off_b[w];
    const u64 dst_base = (u64) blockIdx.y * dst_expert_stride_b + dst_proj_off_b;
    const u64 run_off = dst_base + ((u64) kt * (u64) tiles_n + (u64) r * 8u) * (u64) tile_b;
    uint4* d = reinterpret_cast<uint4*>(dst + run_off);
    if (desc.split_along_k)
        moe_unswizzle_restore_run<Q>(src + src_base, d, kt - desc.w_tile_start[w], r, desc.w_tile_count[w], tiles_n, tile_b, group, planar);
    else
        moe_unswizzle_restore_run<Q>(src + src_base, d, kt, r - (desc.w_tile_start[w] >> 3), tiles_k, desc.w_tile_count[w], tile_b, group, planar);
}

#endif

// ============================================================================================
// KERNEL_KIND 5: dequant_blocks_rtc
// ============================================================================================

#elif KERNEL_KIND == 5

#define DB_TILE_O 32
#define DB_TILE_I 64
#define DB_FMT_E4M3 0
#define DB_FMT_E2M1 1
#define DB_FMT_E5M2 2

RTC_INLINE float rtc_e2m1_to_float(u32 nib)
{
    const float lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float v = lut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

RTC_INLINE float rtc_e4m3_to_float(u32 b)
{
    u32 sign = b >> 7, exp = (b >> 3) & 0xfu, man = b & 7u;
    float v;
    if (exp == 0u) v = (float) man * (1.0f / 512.0f);
    else if (exp == 15u && man == 7u) v = rtc_int_as_float(0x7fc00000);
    else v = rtc_int_as_float(((i32) (exp + 120u) << 23) | ((i32) man << 20));
    return sign ? -v : v;
}

RTC_INLINE float rtc_e5m2_to_float(u32 b)
{
    u32 sign = b >> 7, exp = (b >> 2) & 0x1fu, man = b & 3u;
    float v;
    if (exp == 0u) v = (float) man * (1.0f / 65536.0f);
    else if (exp == 31u) v = man ? rtc_int_as_float(0x7fc00000) : rtc_int_as_float(0x7f800000);
    else v = rtc_int_as_float(((i32) (exp + 112u) << 23) | ((i32) man << 21));
    return sign ? -v : v;
}

RTC_INLINE float rtc_e8m0_to_float(u8 b)
{
    if (b == 0u) return rtc_int_as_float(0x00400000);  // 2^-127 (subnormal)
    return rtc_int_as_float((i32) ((u32) b << 23));    // 1..254 -> 2^(b-127), 255 -> +Inf (matches exp2f(255-127))
}

template <int FMT, bool SCALE_E8M0, bool HAS_SCALE, bool SRC_T>
RTC_INLINE void dequant_blocks_body
(
    const u8* __restrict__ packed,
    const void* __restrict__ scale,
    rtc_half* __restrict__ out,
    const int rows,
    const int cols,
    const int packed_stride,
    const int out_stride,
    const int col0,
    const int sc,
    const int br,
    const int bc,
    const float global_scale
)
{
    __shared__ rtc_half tile[DB_TILE_I][DB_TILE_O + 1];

    const int o0 = blockIdx.y * DB_TILE_O;
    const int i0 = blockIdx.x * DB_TILE_I;
    const int tx = threadIdx.x;   // 0..31
    const int ty = threadIdx.y;   // 0..7

    auto decode = [&] (int o, int i) -> float
    {
        u32 b;
        if constexpr (FMT == DB_FMT_E2M1)
        {
            b = packed[(u64) o * packed_stride + (i >> 1)];
            b = (i & 1) ? (b >> 4) : (b & 0xfu);
            return rtc_e2m1_to_float(b);
        }
        else
        {
            b = SRC_T ? packed[(u64) i * packed_stride + o] : packed[(u64) o * packed_stride + i];
            return FMT == DB_FMT_E4M3 ? rtc_e4m3_to_float(b) : rtc_e5m2_to_float(b);
        }
    };

    auto block_scale = [&] (int o, int i) -> float
    {
        if constexpr (!HAS_SCALE) return 1.0f;
        const int idx = (o / br) * sc + (i / bc);
        if constexpr (SCALE_E8M0) return rtc_e8m0_to_float(((const u8*) scale)[idx]);
        else return ((const float*) scale)[idx];
    };

    auto round_h = [&] (float v) -> rtc_half
    {
        rtc_half h = rtc_f_to_h(v);
        if (global_scale != 1.0f) h = rtc_f_to_h(rtc_h_to_f(h) * global_scale);
        return h;
    };

    for (int r = ty; r < DB_TILE_O; r += 8)
    {
        const int o = o0 + r;
        const int i = i0 + tx * 2;
        rtc_half h0 = rtc_h_from_u16(0u), h1 = h0;
        if (o < rows && i < cols)
        {
            h0 = round_h(decode(o, i) * block_scale(o, i));
            if (i + 1 < cols) h1 = round_h(decode(o, i + 1) * block_scale(o, i + 1));
        }
        tile[tx * 2][r] = h0;
        tile[tx * 2 + 1][r] = h1;
    }
    __syncthreads();

    for (int c = ty; c < DB_TILE_I; c += 8)
    {
        const int i = i0 + c;
        const int o = o0 + tx;
        if (i < cols && o < rows)
            out[(u64) i * out_stride + col0 + o] = tile[c][tx];
    }
}

extern "C" __global__ __launch_bounds__(256)
void dequant_blocks_rtc
(
    const u8* __restrict__ packed,
    const void* __restrict__ scale,
    rtc_half* __restrict__ out,
    const int rows,
    const int cols,
    const int packed_stride,
    const int out_stride,
    const int col0,
    const int sc,
    const int br,
    const int bc,
    const float global_scale
)
{
    dequant_blocks_body<K_FMT, (K_SCALE_E8M0 != 0), (K_HAS_SCALE != 0), (K_SRC_T != 0)>(
        packed, scale, out, rows, cols, packed_stride, out_stride, col0, sc, br, bc, global_scale);
}

// ============================================================================================
// KERNEL_KIND 6 & 7: ROCm narrow-N split-K hgemm (rocm/hgemm_narrow_rdna.cuh)
// ============================================================================================

#elif KERNEL_KIND == 6

#define HGEMM_NARROW_MAX_M 8
#define HGEMM_NARROW_THREADS 256

extern "C" __global__ __launch_bounds__(HGEMM_NARROW_THREADS)
void hgemm_narrow_partial_rtc
(
    const rtc_half* __restrict__ a,
    const rtc_half* __restrict__ b,
    float* __restrict__ ws,
    int size_m,
    int size_k,
    int size_n,
    int k_per_split
)
{
    __shared__ float red[HGEMM_NARROW_MAX_M][HGEMM_NARROW_THREADS];
    const int split = blockIdx.x;
    const int k0 = split * k_per_split;
    const int k1 = RTC_MIN(size_k, k0 + k_per_split);
    const int lanes = HGEMM_NARROW_THREADS / size_n;
    const int t = threadIdx.x;
    const int col = t % size_n;
    const int lane = t / size_n;

    float acc[HGEMM_NARROW_MAX_M];
    RTC_UNROLL
    for (int r = 0; r < HGEMM_NARROW_MAX_M; ++r) acc[r] = 0.0f;

    if (lane < lanes)
    {
        for (int k = k0 + lane; k < k1; k += lanes)
        {
            float bv = rtc_h_to_f(b[(i64) k * size_n + col]);
            RTC_UNROLL
            for (int r = 0; r < HGEMM_NARROW_MAX_M; ++r)
                if (r < size_m) acc[r] += rtc_h_to_f(a[(i64) r * size_k + k]) * bv;
        }
    }
    RTC_UNROLL
    for (int r = 0; r < HGEMM_NARROW_MAX_M; ++r) red[r][t] = acc[r];
    __syncthreads();

    if (t < size_n)
    {
        for (int r = 0; r < size_m; ++r)
        {
            float s = 0.0f;
            for (int l = 0; l < lanes; ++l) s += red[r][l * size_n + t];
            ws[((i64) split * size_m + r) * size_n + t] = s;
        }
    }
}

#elif KERNEL_KIND == 7

template <bool FP32>
RTC_INLINE void hgemm_narrow_reduce_body
(
    const float* __restrict__ ws,
    void* __restrict__ c,
    int size_m,
    int size_n,
    int splits,
    i64 c_stride_m
)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= size_m * size_n) return;
    const int r = i / size_n;
    const int col = i % size_n;
    float s = 0.0f;
    for (int sp = 0; sp < splits; ++sp) s += ws[((i64) sp * size_m + r) * size_n + col];
    if constexpr (FP32)
        ((float*) c)[(i64) r * c_stride_m + col] = s;
    else
        ((rtc_half*) c)[(i64) r * c_stride_m + col] = rtc_f_to_h(s);
}

extern "C" __global__ __launch_bounds__(256)
void hgemm_narrow_reduce_rtc
(
    const float* __restrict__ ws,
    void* __restrict__ c,
    int size_m,
    int size_n,
    int splits,
    i64 c_stride_m
)
{
    hgemm_narrow_reduce_body<(K_FP32 != 0)>(ws, c, size_m, size_n, splits, c_stride_m);
}

#endif
