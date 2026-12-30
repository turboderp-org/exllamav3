/*
 * MIT License
 *
 * Copyright (c) 2024 Adel Johar
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// Self-contained hipRTC port of rocm_wmma_gemm (ea3aa74) specialized for EXL3's hgemm contract:
//   A[M,K] fp16 row-major @ B[K,N] fp16 row-major -> C[M,N] fp32 or fp16 row-major, fp32 accumulate.
// Targets RDNA3 / RDNA3.5 (gfx1100, gfx1101, gfx1151) with zero system/STL headers.
//
// Compile-time defines:
//   K_OUT_FP32  (0=fp16, 1=fp32)
//   K_WM        (warps_m)
//   K_WN        (warps_n)
//   K_TM        (warp_tile_m)
//   K_TN        (warp_tile_n)
//   K_KS        (k_slices)
//   K_SB        (single_buffer: 0 or 1)
//   K_SW        (swizzle, kept for config parity)
//   K_BITS      (vector load/store bit width: 128 or 256)
//   K_AL        (is_aligned: 0 or 1)

#include "rtc_types.cuh"

#if RTC_ROCM

#ifndef K_OUT_FP32
    #define K_OUT_FP32 1
#endif
#ifndef K_WM
    #define K_WM 2
#endif
#ifndef K_WN
    #define K_WN 2
#endif
#ifndef K_TM
    #define K_TM 4
#endif
#ifndef K_TN
    #define K_TN 4
#endif
#ifndef K_KS
    #define K_KS 2
#endif
#ifndef K_SB
    #define K_SB 1
#endif
#ifndef K_SW
    #define K_SW 8
#endif
#ifndef K_BITS
    #define K_BITS 128
#endif
#ifndef K_AL
    #define K_AL 1
#endif

namespace wmma_gemm_rdna_rtc_ns
{

constexpr int WMMA_TILE = 16;
constexpr int WARP_SIZE = 32;
constexpr unsigned BUFFER_RSRC_CONFIG = 0x31004000u;

using f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using f32x8_t  = float    __attribute__((ext_vector_type(8)));

template <int I>
struct IntTag { static constexpr int value = I; };

template <int I, int N, class Fn>
RTC_INLINE void static_for(Fn&& fn)
{
    if constexpr (I < N)
    {
        fn(IntTag<I>{});
        static_for<I + 1, N>(fn);
    }
}

RTC_INLINE __amdgpu_buffer_rsrc_t make_buffer_rsrc(const void* ptr, u32 num_bytes)
{
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(ptr), 0, num_bytes, static_cast<int>(BUFFER_RSRC_CONFIG));
}

template <class V>
RTC_INLINE V buffer_load(__amdgpu_buffer_rsrc_t rsrc, int byte_offset)
{
    if constexpr (sizeof(V) == 32)
    {
        V result;
        char* res_ptr = reinterpret_cast<char*>(&result);
        using part_t = float __attribute__((ext_vector_type(4)));
        part_t raw0 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, byte_offset, 0, 0);
        part_t raw1 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, byte_offset + 16, 0, 0);
        __builtin_memcpy(res_ptr, &raw0, 16);
        __builtin_memcpy(res_ptr + 16, &raw1, 16);
        return result;
    }
    else if constexpr (sizeof(V) == 24)
    {
        V result;
        char* res_ptr = reinterpret_cast<char*>(&result);
        using part_t = float __attribute__((ext_vector_type(3)));
        part_t raw0 = __builtin_amdgcn_raw_buffer_load_b96(rsrc, byte_offset, 0, 0);
        part_t raw1 = __builtin_amdgcn_raw_buffer_load_b96(rsrc, byte_offset + 12, 0, 0);
        __builtin_memcpy(res_ptr, &raw0, 12);
        __builtin_memcpy(res_ptr + 12, &raw1, 12);
        return result;
    }
    else if constexpr (sizeof(V) == 16)
    {
        using payload_t = float __attribute__((ext_vector_type(4)));
        payload_t raw = __builtin_amdgcn_raw_buffer_load_b128(rsrc, byte_offset, 0, 0);
        V result;
        __builtin_memcpy(&result, &raw, 16);
        return result;
    }
    else if constexpr (sizeof(V) == 12)
    {
        using payload_t = float __attribute__((ext_vector_type(3)));
        payload_t raw = __builtin_amdgcn_raw_buffer_load_b96(rsrc, byte_offset, 0, 0);
        V result;
        __builtin_memcpy(&result, &raw, 12);
        return result;
    }
    else if constexpr (sizeof(V) == 8)
    {
        using payload_t = float __attribute__((ext_vector_type(2)));
        payload_t raw = __builtin_amdgcn_raw_buffer_load_b64(rsrc, byte_offset, 0, 0);
        V result;
        __builtin_memcpy(&result, &raw, 8);
        return result;
    }
    else
    {
        static_assert(sizeof(V) == 4);
        float raw = __builtin_amdgcn_raw_buffer_load_b32(rsrc, byte_offset, 0, 0);
        V result;
        __builtin_memcpy(&result, &raw, 4);
        return result;
    }
}

template <class V>
RTC_INLINE void buffer_store(__amdgpu_buffer_rsrc_t rsrc, int byte_offset, const V& value)
{
    if constexpr (sizeof(V) == 32)
    {
        using part_t = u32 __attribute__((ext_vector_type(4)));
        part_t p0, p1;
        const char* val_ptr = reinterpret_cast<const char*>(&value);
        __builtin_memcpy(&p0, val_ptr, 16);
        __builtin_memcpy(&p1, val_ptr + 16, 16);
        __builtin_amdgcn_raw_buffer_store_b128(p0, rsrc, byte_offset, 0, 0);
        __builtin_amdgcn_raw_buffer_store_b128(p1, rsrc, byte_offset + 16, 0, 0);
    }
    else if constexpr (sizeof(V) == 24)
    {
        using part_t = u32 __attribute__((ext_vector_type(3)));
        part_t p0, p1;
        const char* val_ptr = reinterpret_cast<const char*>(&value);
        __builtin_memcpy(&p0, val_ptr, 12);
        __builtin_memcpy(&p1, val_ptr + 12, 12);
        __builtin_amdgcn_raw_buffer_store_b96(p0, rsrc, byte_offset, 0, 0);
        __builtin_amdgcn_raw_buffer_store_b96(p1, rsrc, byte_offset + 12, 0, 0);
    }
    else if constexpr (sizeof(V) == 16)
    {
        using payload_t = u32 __attribute__((ext_vector_type(4)));
        payload_t p;
        __builtin_memcpy(&p, &value, 16);
        __builtin_amdgcn_raw_buffer_store_b128(p, rsrc, byte_offset, 0, 0);
    }
    else if constexpr (sizeof(V) == 12)
    {
        using payload_t = u32 __attribute__((ext_vector_type(3)));
        payload_t p;
        __builtin_memcpy(&p, &value, 12);
        __builtin_amdgcn_raw_buffer_store_b96(p, rsrc, byte_offset, 0, 0);
    }
    else if constexpr (sizeof(V) == 8)
    {
        using payload_t = u32 __attribute__((ext_vector_type(2)));
        payload_t p;
        __builtin_memcpy(&p, &value, 8);
        __builtin_amdgcn_raw_buffer_store_b64(p, rsrc, byte_offset, 0, 0);
    }
    else
    {
        static_assert(sizeof(V) == 4);
        u32 p;
        __builtin_memcpy(&p, &value, 4);
        __builtin_amdgcn_raw_buffer_store_b32(p, rsrc, byte_offset, 0, 0);
    }
}

template <class B, int W, bool IS_POW2 = ((W & (W - 1)) == 0)>
struct load_vector
{
    using type = B __attribute__((ext_vector_type(W)));
};

template <class B, int W>
struct load_vector<B, W, false>
{
    struct type
    {
        B data[W];
    };
};

constexpr int choose_vector_bytes(int block_m, int block_n, int elem_size, int max_bits)
{
    const int contig_bytes = block_n * elem_size;
    const int max_bytes = max_bits / 8;
    const bool is_non_pow2 = ((block_m & (block_m - 1)) != 0) || ((block_n & (block_n - 1)) != 0);
    auto fits = [&](int vb) -> bool { return vb <= max_bytes && (contig_bytes % vb) == 0; };
    if (is_non_pow2 && fits(24)) return 24;
    if (is_non_pow2 && fits(12)) return 12;
    if (fits(32)) return 32;
    if (fits(16)) return 16;
    if (fits(12)) return 12;
    if (fits(8))  return 8;
    if (fits(4))  return 4;
    return 2;
}

template <int MAX_BITS, int BLOCK_SIZE, int BLOCK_M, int BLOCK_N, int PADDING>
class prefetch_fragment_rm
{
    static constexpr int contig_dim = BLOCK_N;
    static constexpr int iter_dim = BLOCK_M;
    static constexpr int vector_bytes = choose_vector_bytes(BLOCK_M, BLOCK_N, sizeof(_Float16), MAX_BITS);
    static constexpr int vector_width = vector_bytes / sizeof(_Float16);

    static constexpr int total_elements = BLOCK_M * BLOCK_N;
    static constexpr int total_vectors = total_elements / vector_width;
    static constexpr int vectors_per_thread = (total_vectors + BLOCK_SIZE - 1) / BLOCK_SIZE;
    static constexpr int guaranteed_iters = total_vectors / BLOCK_SIZE;
    static constexpr int remainder_iters = vectors_per_thread - guaranteed_iters;

    using vector_type = typename load_vector<_Float16, vector_width>::type;
    vector_type regs[vectors_per_thread];

    static constexpr int step_elems = BLOCK_SIZE * vector_width;
    static constexpr int iter_inc = step_elems / contig_dim;
    static constexpr int off_inc = step_elems % contig_dim;
    static constexpr int lds_pitch = contig_dim + PADDING;

    __amdgpu_buffer_rsrc_t rsrc_;
    const _Float16* base_ptr_;

public:
    RTC_INLINE prefetch_fragment_rm(const _Float16* base, u32 alloc_elems)
        : rsrc_(make_buffer_rsrc(base, alloc_elems * (u32) sizeof(_Float16)))
        , base_ptr_(base)
    {}

    RTC_INLINE void advance_global(int lead, int& iter, int& off, int& curr)
    {
        curr += iter_inc * lead;
        iter += iter_inc;
        if constexpr (off_inc != 0)
        {
            off += off_inc;
            curr += off_inc;
            if (off >= contig_dim)
            {
                off -= contig_dim;
                iter += 1;
                curr += lead - contig_dim;
            }
        }
    }

    RTC_INLINE void load_global_unchecked(int tile_byte_offset, int reg, int lead, int& iter, int& off, int& curr)
    {
        const int byte_off = tile_byte_offset + curr * (int) sizeof(_Float16);
        regs[reg] = buffer_load<vector_type>(rsrc_, byte_off);
        advance_global(lead, iter, off, curr);
    }

    RTC_INLINE void load_global_checked(int tile_byte_offset, int reg, int lead, int& iter, int& off, int& curr)
    {
        if (iter < iter_dim)
        {
            const int byte_off = tile_byte_offset + curr * (int) sizeof(_Float16);
            regs[reg] = buffer_load<vector_type>(rsrc_, byte_off);
        }
        advance_global(lead, iter, off, curr);
    }

    RTC_INLINE void prefetch(const _Float16* input, int lead, int tid)
    {
        const int tile_byte_offset = (int) ((const char*) input - (const char*) base_ptr_);
        const int base_idx = tid * vector_width;
        int iter = base_idx / contig_dim;
        int off  = base_idx % contig_dim;
        int curr = iter * lead + off;

        static_for<0, guaranteed_iters>([&](auto idx) {
            load_global_unchecked(tile_byte_offset, decltype(idx)::value, lead, iter, off, curr);
        });
        static_for<0, remainder_iters>([&](auto idx) {
            load_global_checked(tile_byte_offset, guaranteed_iters + decltype(idx)::value, lead, iter, off, curr);
        });
    }

    template <int STEP, int TOTAL_STEPS>
    RTC_INLINE void partial_prefetch(const _Float16* input, int lead, int tid)
    {
        constexpr int vpt = vectors_per_thread;
        constexpr int loads_per_step = (vpt + TOTAL_STEPS - 1) / TOTAL_STEPS;
        constexpr int start = STEP * loads_per_step;
        constexpr int end   = (start + loads_per_step > vpt) ? vpt : (start + loads_per_step);
        constexpr int count = (end > start) ? (end - start) : 0;

        if constexpr (count > 0)
        {
            const int tile_byte_offset = (int) ((const char*) input - (const char*) base_ptr_);
            const int base_idx = tid * vector_width;
            const int seed = base_idx + start * step_elems;
            int iter = seed / contig_dim;
            int off  = seed % contig_dim;
            int curr = iter * lead + off;

            static_for<0, count>([&](auto idx) {
                constexpr int reg = start + decltype(idx)::value;
                if constexpr (reg < guaranteed_iters)
                    load_global_unchecked(tile_byte_offset, reg, lead, iter, off, curr);
                else
                    load_global_checked(tile_byte_offset, reg, lead, iter, off, curr);
            });
        }
    }

    RTC_INLINE void advance_lds(int& iter, int& off, int& curr)
    {
        curr += iter_inc * lds_pitch;
        iter += iter_inc;
        if constexpr (off_inc != 0)
        {
            off += off_inc;
            curr += off_inc;
            if (off >= contig_dim)
            {
                off -= contig_dim;
                iter += 1;
                curr += lds_pitch - contig_dim;
            }
        }
    }

    RTC_INLINE void store_lds_unchecked(_Float16* output, int reg, int& iter, int& off, int& curr)
    {
        *reinterpret_cast<vector_type*>(output + curr) = regs[reg];
        advance_lds(iter, off, curr);
    }

    RTC_INLINE void store_lds_checked(_Float16* output, int reg, int& iter, int& off, int& curr)
    {
        if (iter < iter_dim)
            *reinterpret_cast<vector_type*>(output + curr) = regs[reg];
        advance_lds(iter, off, curr);
    }

    RTC_INLINE void commit(_Float16* output, int tid)
    {
        const int base_idx = tid * vector_width;
        int iter = base_idx / contig_dim;
        int off  = base_idx % contig_dim;
        int curr = iter * lds_pitch + off;

        static_for<0, guaranteed_iters>([&](auto idx) {
            store_lds_unchecked(output, decltype(idx)::value, iter, off, curr);
        });
        static_for<0, remainder_iters>([&](auto idx) {
            store_lds_checked(output, guaranteed_iters + decltype(idx)::value, iter, off, curr);
        });
    }
};

template <int MAX_BITS, int BLOCK_SIZE, int BLOCK_M, int BLOCK_N, bool IS_ALIGNED, class TO>
class shared_to_global_store_rm
{
    static constexpr int contig_dim = BLOCK_N;
    static constexpr int iter_dim = BLOCK_M;
    static constexpr int vector_bytes = choose_vector_bytes(BLOCK_M, BLOCK_N, sizeof(TO), MAX_BITS);
    static constexpr int vector_width = vector_bytes / sizeof(TO);

    using vector_type = typename load_vector<TO, vector_width>::type;

    static constexpr int total_elements = BLOCK_M * BLOCK_N;
    static constexpr int total_vectors = total_elements / vector_width;
    static constexpr int vectors_per_thread = (total_vectors + BLOCK_SIZE - 1) / BLOCK_SIZE;
    static constexpr int guaranteed_iterations = total_vectors / BLOCK_SIZE;
    static constexpr int remainder_iterations = vectors_per_thread - guaranteed_iterations;

    static constexpr int step_elems = BLOCK_SIZE * vector_width;
    static constexpr int iter_inc = step_elems / contig_dim;
    static constexpr int off_inc = step_elems % contig_dim;

    __amdgpu_buffer_rsrc_t out_rsrc_;
    TO* output_;

public:
    RTC_INLINE shared_to_global_store_rm(TO* output, u32 alloc_elems)
        : out_rsrc_(make_buffer_rsrc(output, alloc_elems * (u32) sizeof(TO)))
        , output_(output)
    {}

    RTC_INLINE void store(const TO* input, int row, int col, int M, int N, int tid)
    {
        const int base_idx = tid * vector_width;
        int liter = base_idx / contig_dim;
        int lcontig = base_idx % contig_dim;
        int curr_sload = liter * contig_dim + lcontig;

        int grow = row + liter;
        int gcol = col + lcontig;
        int curr_gstore = grow * N + gcol;

        auto do_store = [&](int gstore, int sload, int local_grow, int local_gcol)
        {
            const auto& val = *reinterpret_cast<const vector_type*>(input + sload);
            const int byte_off = gstore * (int) sizeof(TO);
            if constexpr (IS_ALIGNED)
            {
                buffer_store<vector_type>(out_rsrc_, byte_off, val);
            }
            else if (local_grow < M && (local_gcol + vector_width - 1) < N)
            {
                buffer_store<vector_type>(out_rsrc_, byte_off, val);
            }
            else if (local_grow < M && local_gcol < N)
            {
                const int valid = N - local_gcol;
                RTC_UNROLL
                for (int v = 0; v < vector_width; ++v)
                    if (v < valid)
                        output_[gstore + v] = input[sload + v];
            }
        };

        auto advance = [&]()
        {
            curr_sload += iter_inc * contig_dim;
            curr_gstore += iter_inc * N;
            liter += iter_inc;
            if constexpr (off_inc != 0)
            {
                lcontig += off_inc;
                curr_sload += off_inc;
                curr_gstore += off_inc;
                if (lcontig >= contig_dim)
                {
                    lcontig -= contig_dim;
                    liter += 1;
                    curr_gstore += N - contig_dim;
                }
            }
        };

        static_for<0, guaranteed_iterations>([&](auto) {
            do_store(curr_gstore, curr_sload, row + liter, col + lcontig);
            advance();
        });
        static_for<0, remainder_iterations>([&](auto) {
            if (liter < iter_dim)
                do_store(curr_gstore, curr_sload, row + liter, col + lcontig);
            advance();
        });
    }
};

RTC_INLINE void load_matrix_a_rm(f16x16_t& frag, const _Float16* data)
{
    RTC_UNROLL
    for (int i = 0; i < 16; ++i)
        frag[i] = data[i];
}

RTC_INLINE void load_matrix_b_rm(f16x16_t& frag, const _Float16* data, int stride_n)
{
    RTC_UNROLL
    for (int i = 0; i < 16; ++i)
        frag[i] = data[i * stride_n];
}

template <class TO, bool USE_SHARED>
RTC_INLINE void store_matrix_rm(TO* data, const f32x8_t& frag, int row, int col, int M, int N)
{
    RTC_UNROLL
    for (int i = 0; i < 8; ++i)
    {
        const int r = row + i * 2;
        if constexpr (USE_SHARED)
        {
            data[r * N + col] = static_cast<TO>(frag[i]);
        }
        else
        {
            if (r < M && col < N)
                data[r * N + col] = static_cast<TO>(frag[i]);
        }
    }
}

constexpr int choose_chunk_multiple(int num_chunks, int chunk_unit_bytes, int available_bytes)
{
    for (int m = num_chunks; m >= 1; --m)
        if ((num_chunks % m) == 0 && m * chunk_unit_bytes <= available_bytes)
            return m;
    return 1;
}

template <bool WARP_M_MAJOR, int INNER_MAX>
constexpr int snake_wm(int i)
{
    const int w_o = i / INNER_MAX;
    const int w_i = i % INNER_MAX;
    const int w_i_s = (w_o & 1) ? (INNER_MAX - w_i - 1) : w_i;
    return WARP_M_MAJOR ? w_o : w_i_s;
}

template <bool WARP_M_MAJOR, int INNER_MAX>
constexpr int snake_wn(int i)
{
    const int w_o = i / INNER_MAX;
    const int w_i = i % INNER_MAX;
    const int w_i_s = (w_o & 1) ? (INNER_MAX - w_i - 1) : w_i;
    return WARP_M_MAJOR ? w_i_s : w_o;
}

}  // namespace wmma_gemm_rdna_rtc_ns

extern "C" __global__ __launch_bounds__(32 * K_WM * K_WN)
#if K_KS == 1
__attribute__((amdgpu_waves_per_eu(2, 8)))
#endif
__attribute__((target("cumode")))
void wmma_gemm_rdna_rtc
(
    void* __restrict__ C_void,
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ B,
    int M,
    int N,
    int K
)
{
    using namespace wmma_gemm_rdna_rtc_ns;

#if K_OUT_FP32
    using TO = float;
#else
    using TO = _Float16;
#endif
    TO* __restrict__ C = reinterpret_cast<TO*>(C_void);

    constexpr int warps_m = K_WM;
    constexpr int warps_n = K_WN;
    constexpr int warp_tile_m = K_TM;
    constexpr int warp_tile_n = K_TN;
    constexpr int k_slices = K_KS;
    constexpr bool use_single_buffer = (K_SB != 0);
    constexpr int bits = K_BITS;
    constexpr bool is_aligned = (K_AL != 0);

    static_assert(warps_m != 0 && warps_n != 0);
    static_assert((warp_tile_m * warp_tile_n) > 1);
    static_assert(k_slices > 0);

    constexpr int padding_a = 8;
    constexpr int padding_b = 0;

    constexpr int block_m = warps_m * warp_tile_m * WMMA_TILE;
    constexpr int block_n = warps_n * warp_tile_n * WMMA_TILE;
    constexpr int block_k = k_slices * WMMA_TILE;

    constexpr int stride_a = block_k + padding_a;
    constexpr int stride_b = block_k + padding_b;
    constexpr int lds_size = (block_m * stride_a) + (stride_b * block_n);
    constexpr int lds_buffers = use_single_buffer ? 1 : 2;

    const int grid_n = (N + block_n - 1) / block_n;
    const int tile_id = blockIdx.x;
    const int block_row = (tile_id / grid_n) * block_m;
    const int block_col = (tile_id % grid_n) * block_n;

    __shared__ _Float16 lds_mem[lds_buffers * lds_size];

    _Float16* a_tiles_0 = lds_mem;
    _Float16* b_tiles_0 = lds_mem + (block_m * stride_a);

    constexpr int full_block = WARP_SIZE * warps_m * warps_n;
    const int tid = threadIdx.x;

    A += blockIdx.y * M * K;
    B += blockIdx.y * K * N;
    C += blockIdx.y * M * N;

    const _Float16* A_base = A + block_row * K;
    const _Float16* B_base = B + block_col;

    const int warp_id = tid / WARP_SIZE;
    const int warp_row = warp_id / warps_n;
    const int warp_col = warp_id % warps_n;

    constexpr int half_warp = WARP_SIZE / 2;
    const int lane_id = tid % WARP_SIZE;
    const int half_warp_id = lane_id / half_warp;
    const int half_lane = tid % half_warp;

    const int warp_m_base = warp_row * warp_tile_m * WMMA_TILE;
    const int warp_n_base = warp_col * warp_tile_n * WMMA_TILE;

    constexpr int a_frag_size = k_slices * warp_tile_m;
    constexpr int b_frag_size = k_slices * warp_tile_n;

    f32x8_t  c_frags[warp_tile_m][warp_tile_n];
    f16x16_t a_frag[a_frag_size];
    f16x16_t b_frag[b_frag_size];

    RTC_UNROLL
    for (int m = 0; m < warp_tile_m; ++m)
        RTC_UNROLL
        for (int n = 0; n < warp_tile_n; ++n)
            c_frags[m][n] = {};

    prefetch_fragment_rm<bits, full_block, block_m, block_k, padding_a> regs_a(
        A, static_cast<u32>(M) * static_cast<u32>(K));
    prefetch_fragment_rm<bits, full_block, block_k, block_n, padding_b> regs_b(
        B, static_cast<u32>(K) * static_cast<u32>(N));

    const _Float16* A_tile_ptr = A_base;
    const _Float16* B_tile_ptr = B_base;

    const int global_mult_A = block_k;
    const int global_mult_B = block_k * N;

    constexpr int frag_offset_A = WMMA_TILE * stride_a;
    constexpr int frag_offset_B = WMMA_TILE;

    const int warp_offset_A = (warp_m_base + half_lane) * stride_a;
    const int warp_offset_B = (warp_n_base + half_lane);

    constexpr int slice_stride_A = WMMA_TILE;
    constexpr int slice_stride_B = WMMA_TILE * block_n;

    regs_a.prefetch(A_tile_ptr, K, tid);
    regs_b.prefetch(B_tile_ptr, N, tid);
    regs_a.commit(a_tiles_0, tid);
    regs_b.commit(b_tiles_0, tid);
    __syncthreads();

    _Float16* current_a = a_tiles_0;
    _Float16* current_b = b_tiles_0;
    _Float16* next_a = use_single_buffer ? a_tiles_0 : (lds_mem + lds_size);
    _Float16* next_b = use_single_buffer ? b_tiles_0 : (lds_mem + lds_size + (block_m * stride_a));

    constexpr bool warp_m_is_major = warp_tile_m >= warp_tile_n;
    constexpr int warp_inner_max = warp_m_is_major ? warp_tile_n : warp_tile_m;
    constexpr int warp_outer_max = k_slices * (warp_m_is_major ? warp_tile_m : warp_tile_n);
    constexpr int total_combos = warp_outer_max * warp_inner_max;
    constexpr int prefetch_steps = total_combos / 2;

    auto run_fold = [&](auto do_prefetch_tag, const _Float16* ca0, const _Float16* cb0,
                        const _Float16* next_A, const _Float16* next_B)
    {
        constexpr bool do_prefetch = (decltype(do_prefetch_tag)::value != 0);

        auto a_ptr_at = [&](int idx) -> const _Float16* {
            return ca0 + (idx / warp_tile_m) * slice_stride_A + (idx % warp_tile_m) * frag_offset_A;
        };
        auto b_ptr_at = [&](int idx) -> const _Float16* {
            return cb0 + (idx / warp_tile_n) * slice_stride_B + (idx % warp_tile_n) * frag_offset_B;
        };

        if constexpr (warp_m_is_major)
        {
            load_matrix_a_rm(a_frag[0], a_ptr_at(0));
            load_matrix_b_rm(b_frag[0], b_ptr_at(0), block_n);
        }
        else
        {
            load_matrix_b_rm(b_frag[0], b_ptr_at(0), block_n);
            load_matrix_a_rm(a_frag[0], a_ptr_at(0));
        }

        static_for<0, total_combos>([&](auto i_tag) {
            constexpr int i = decltype(i_tag)::value;

            if constexpr (do_prefetch)
            {
                constexpr int step = i / 2;
                if constexpr ((i % 2) == 0)
                    regs_a.template partial_prefetch<step, prefetch_steps>(next_A, K, tid);
                else
                    regs_b.template partial_prefetch<step, prefetch_steps>(next_B, N, tid);
            }

            constexpr int wm = snake_wm<warp_m_is_major, warp_inner_max>(i);
            constexpr int wn = snake_wn<warp_m_is_major, warp_inner_max>(i);

            constexpr int next_i = i + 1;
            if constexpr (next_i < total_combos)
            {
                constexpr int next_wm = snake_wm<warp_m_is_major, warp_inner_max>(next_i);
                constexpr int next_wn = snake_wn<warp_m_is_major, warp_inner_max>(next_i);
                if constexpr (warp_m_is_major)
                {
                    if constexpr (next_wm != wm)
                        load_matrix_a_rm(a_frag[next_wm], a_ptr_at(next_wm));
                    if constexpr (next_wm % warp_tile_m == 0)
                    {
                        constexpr int b_idx = next_wn + (next_wm / warp_tile_m) * warp_tile_n;
                        load_matrix_b_rm(b_frag[b_idx], b_ptr_at(b_idx), block_n);
                    }
                }
                else
                {
                    if constexpr (next_wn != wn)
                        load_matrix_b_rm(b_frag[next_wn], b_ptr_at(next_wn), block_n);
                    if constexpr (next_wn % warp_tile_n == 0)
                    {
                        constexpr int a_idx = next_wm + (next_wn / warp_tile_n) * warp_tile_m;
                        load_matrix_a_rm(a_frag[a_idx], a_ptr_at(a_idx));
                    }
                }
            }

            constexpr int a_slice = warp_m_is_major ? 0 : (wn / warp_tile_n);
            constexpr int b_slice = warp_m_is_major ? (wm / warp_tile_m) : 0;
            constexpr int a_wmma = wm + a_slice * warp_tile_m;
            constexpr int b_wmma = wn + b_slice * warp_tile_n;

            __builtin_amdgcn_s_setprio(1);
            c_frags[wm % warp_tile_m][wn % warp_tile_n] =
                __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    a_frag[a_wmma], b_frag[b_wmma], c_frags[wm % warp_tile_m][wn % warp_tile_n]);
            __builtin_amdgcn_s_setprio(0);
        });
    };

    for (int k_tile = 0; k_tile < K - block_k; k_tile += block_k)
    {
        const _Float16* ca0 = current_a + warp_offset_A;
        const _Float16* cb0 = current_b + warp_offset_B;
        const _Float16* next_A = A_tile_ptr + global_mult_A;
        const _Float16* next_B = B_tile_ptr + global_mult_B;

        run_fold(IntTag<1>{}, ca0, cb0, next_A, next_B);

        A_tile_ptr += global_mult_A;
        B_tile_ptr += global_mult_B;

        if constexpr (use_single_buffer)
        {
            __syncthreads();
            regs_a.commit(current_a, tid);
            regs_b.commit(current_b, tid);
            __syncthreads();
        }
        else
        {
            regs_a.commit(next_a, tid);
            regs_b.commit(next_b, tid);

            _Float16* temp_a = current_a;
            _Float16* temp_b = current_b;
            current_a = next_a;
            current_b = next_b;
            next_a = temp_a;
            next_b = temp_b;
            __syncthreads();
        }
    }

    run_fold(IntTag<0>{}, current_a + warp_offset_A, current_b + warp_offset_B, nullptr, nullptr);
    __syncthreads();

    if constexpr (use_single_buffer)
    {
        static_for<0, warp_tile_m>([&](auto wm_tag) {
            constexpr int wm = decltype(wm_tag)::value;
            static_for<0, warp_tile_n>([&](auto wn_tag) {
                constexpr int wn = decltype(wn_tag)::value;
                store_matrix_rm<TO, false>(
                    C,
                    c_frags[wm][wn],
                    block_row + warp_m_base + wm * WMMA_TILE + half_warp_id,
                    block_col + warp_n_base + wn * WMMA_TILE + half_lane,
                    M,
                    N);
            });
        });
    }
    else
    {
        constexpr int chunk_rows = WMMA_TILE;
        constexpr int num_chunks = warps_m * warp_tile_m;
        constexpr int available_bytes = lds_buffers * lds_size * (int) sizeof(_Float16);
        constexpr int chunk_unit_bytes = chunk_rows * block_n * (int) sizeof(TO);
        constexpr int chunk_multiple = choose_chunk_multiple(num_chunks, chunk_unit_bytes, available_bytes);
        constexpr int num_groups = num_chunks / chunk_multiple;
        constexpr int group_rows = chunk_multiple * chunk_rows;

        TO* c_buf = reinterpret_cast<TO*>(lds_mem);
        shared_to_global_store_rm<bits, full_block, group_rows, block_n, is_aligned, TO>
            store_c(C, static_cast<u32>(M) * static_cast<u32>(N));

        static_for<0, num_groups>([&](auto gi_tag) {
            constexpr int gi = decltype(gi_tag)::value;
            static_for<0, chunk_multiple>([&](auto li_tag) {
                constexpr int li = decltype(li_tag)::value;
                constexpr int ci = gi * chunk_multiple + li;
                constexpr int responsible_warp_row = ci / warp_tile_m;
                constexpr int wm_idx = ci % warp_tile_m;
                if (warp_row == responsible_warp_row)
                {
                    static_for<0, warp_tile_n>([&](auto wn_tag) {
                        constexpr int wn = decltype(wn_tag)::value;
                        store_matrix_rm<TO, true>(
                            c_buf,
                            c_frags[wm_idx][wn],
                            li * WMMA_TILE + half_warp_id,
                            warp_n_base + wn * WMMA_TILE + half_lane,
                            group_rows,
                            block_n);
                    });
                }
            });
            __syncthreads();
            store_c.store(c_buf, block_row + gi * group_rows, block_col, M, N, tid);
            __syncthreads();
        });
    }
}

#endif  // RTC_ROCM
