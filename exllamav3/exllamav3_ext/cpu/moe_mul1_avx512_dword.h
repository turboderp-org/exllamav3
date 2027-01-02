#pragma once

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_common.h"

namespace exl3_moe_cpu {

// Shared AVX-512F/BW dword state extraction helpers used by BW, VNNI, and VBMI banded kernels.

// Gather the two 32-bit word vectors covering row `row`'s 16-bit states (the permute stage of
// the extraction, split out so a row pair can share it -- see vnni_unpaired_accum / bw_band_rows)
template <int bits, bool hb, int row>
M1_TARGET_BW
inline void dword_gather(__m512i p0, __m512i p1, __m512i p2, __m512i p3, __m512i& a, __m512i& b)
{
    alignas(64) static constexpr auto i0d = make_row_indices<bits, hb, row, false>();
    alignas(64) static constexpr auto i1d = make_row_indices<bits, hb, row, true>();
    const __m512i i0 = _mm512_load_si512(i0d.data());
    const __m512i i1 = _mm512_load_si512(i1d.data());
    a = _mm512_permutex2var_epi32(p0, i0, p1);
    b = _mm512_permutex2var_epi32(p0, i1, p1);
    if constexpr (tile_words32(bits, hb) > 32)
    {
        // Up to 64 packed words: indices >= 32 select from the second register pair. vpermt2var
        // uses index bits [4:0], so the same index vectors address both pairs; constexpr masks
        // choose per lane
        constexpr __mmask16 hm0 = make_row_himask<bits, hb, row, false>();
        constexpr __mmask16 hm1 = make_row_himask<bits, hb, row, true>();
        if constexpr (hm0 != 0)
            a = _mm512_mask_blend_epi32(hm0, a, _mm512_permutex2var_epi32(p2, i0, p3));
        if constexpr (hm1 != 0)
            b = _mm512_mask_blend_epi32(hm1, b, _mm512_permutex2var_epi32(p2, i1, p3));
    }
}

// Shift-merge codes for `row` out of its gathered word vectors; delta = bits extracts row+1
// from row's own gather (valid when word_pair_ok). Vector shifts by >= 32 are well-defined
// zero, so the s' == 0 case needs no special path. The two half-rows generally need different
// shifts: one per-lane variable funnel shift (vpsrlvd/vpsllvd against compile-time count
// vectors) merges both in 4 uops (GCC fuses the or+and into vpternlogd), where two immediate
// funnel shifts plus a lane blend took 8.
template <int bits, bool hb, int row, int delta>
M1_TARGET_BW
inline __m512i dword_codes(__m512i a, __m512i b)
{
    constexpr int s0 = row_shift<bits, hb, row>(0) - delta;
    constexpr int s1 = row_shift<bits, hb, row>(8) - delta;
    static_assert(min_row_shift<bits, hb, row>() >= delta, "pairing delta exceeds shift headroom");
    if constexpr (hb)
    {
        alignas(64) static constexpr auto sh = make_col_shifts<bits, hb, row, delta, false>();
        alignas(64) static constexpr auto shc = make_col_shifts<bits, hb, row, delta, true>();
        const __m512i c = _mm512_or_si512(_mm512_srlv_epi32(b, _mm512_load_si512(sh.data())),
                                          _mm512_sllv_epi32(a, _mm512_load_si512(shc.data())));
        return _mm512_and_si512(c, _mm512_set1_epi32(0xffff));
    }
    else if constexpr (s0 == s1)
    {
        const __m512i c = _mm512_or_si512(_mm512_srli_epi32(b, s0), _mm512_slli_epi32(a, 32 - s0));
        return _mm512_and_si512(c, _mm512_set1_epi32(0xffff));
    }
    else
    {
        alignas(64) static constexpr auto sh = make_lane_shifts<s0, s1>();
        alignas(64) static constexpr auto shc = make_lane_shifts<32 - s0, 32 - s1>();
        const __m512i c = _mm512_or_si512(_mm512_srlv_epi32(b, _mm512_load_si512(sh.data())),
                                          _mm512_sllv_epi32(a, _mm512_load_si512(shc.data())));
        return _mm512_and_si512(c, _mm512_set1_epi32(0xffff));
    }
}

template <int bits, bool hb, int row>
M1_TARGET_BW
inline __m512i extract_row(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    __m512i a, b;
    dword_gather<bits, hb, row>(p0, p1, p2, p3, a, b);
    return dword_codes<bits, hb, row, 0>(a, b);
}

// Portable pointer barrier: keeps the base pointer in one GPR so GCC/Clang emits
// base+disp8 broadcasts instead of hoisting 8..32 lea addresses and spilling accumulators.
// Uses standard C++ intrinsics (no inline assembly instructions), portable across GCC/Clang/MSVC.
M1_TARGET_VNNI M1_ALWAYS_INLINE
const int32_t* avx512_ptr_barrier(const int32_t* p)
{
#if defined(__GNUC__)
    __asm__("" : "+r"(p));
#endif
    return p;
}

M1_TARGET_VNNI M1_ALWAYS_INLINE
__m512i dpwssd_bcst(__m512i acc, __m512i src, const int32_t* p)
{
    return _mm512_dpwssd_epi32(acc, src, _mm512_set1_epi32(*avx512_ptr_barrier(p)));
}

M1_TARGET_VNNI M1_ALWAYS_INLINE
__m512i dpbusd_bcst(__m512i acc, __m512i src, const int32_t* p)
{
    return _mm512_dpbusd_epi32(acc, src, _mm512_set1_epi32(*avx512_ptr_barrier(p)));
}

// Pack 16 int32 splat values (x[0..15] in [-127, 127]) into 8 int32 pairs
// ((int16_t)x[2p+1] << 16 | (uint16_t)(int16_t)x[2p]) in 3 AVX-512 instructions per row,
// matching PreparedIn::splat_pair bit-exactly when the active tier did not pre-populate it.
M1_TARGET_VNNI M1_ALWAYS_INLINE
void pack_splat_pairs(const int32_t* splat, int k, int rows, int32_t* dst)
{
#ifdef __GNUC__
    #pragma GCC unroll 4
#endif
    for (int i = 0; i < rows; ++i)
    {
        const __m512i v = _mm512_loadu_si512(splat + static_cast<size_t>(i) * k);
        const __m128i b8 = _mm512_cvtepi32_epi8(v);
        const __m256i p16 = _mm256_cvtepi8_epi16(b8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i * 8), p16);
    }
}

// Per-lane right/left shift counts for extracting two 16-bit states of a row pair into the
// low/high 16-bit halves of each 32-bit dword lane (feeding 16-bit multiply + vpdpwssd).
// Mode 0: (s < 0 ? s + 32 : s)          (low half from b)
// Mode 1: (s < 0 ? 32 : 32 - s)         (low half from a)
// Mode 3: (16 - s)                       (high half from b when s <= 16)
// Mode 4: (s < 0 ? 16 - s : s > 16 ? 48 - s : 32) (high half from a when s > 16 or s < 0)
template <int bits, bool hb, int row, int delta, int mode>
constexpr std::array<int32_t, 16> make_pair_shifts()
{
    std::array<int32_t, 16> v{};
    for (int col = 0; col < 16; ++col)
    {
        const int s = row_shift<bits, hb, row>(col) - delta;
        const int c = mode == 0 ? (s < 0 ? s + 32 : s)
                    : mode == 1 ? (s < 0 ? 32 : 32 - s)
                    : mode == 3 ? (16 - s)
                    : (s < 0 ? 16 - s : (s > 16 ? 48 - s : 32));
        v[col] = c < 0 ? 0 : (c > 31 ? 32 : c);
    }
    return v;
}

template <int bits, bool hb, int row, int delta>
constexpr std::pair<int, int> pair_shift_range()
{
    const auto s = make_pair_shifts<bits, hb, row, delta, 0>();
    int lo = 32, hi = 0;
    for (int c = 0; c < 16; ++c)
    {
        lo = s[c] < lo ? s[c] : lo;
        hi = s[c] > hi ? s[c] : hi;
    }
    return { lo, hi };
}

constexpr bool pair_shifts_uniform(const std::array<int32_t, 16>& v)
{
    for (int c = 1; c < 16; ++c)
        if (v[c] != v[0]) return false;
    return true;
}

template <int bits, bool hb, int row, int delta, int mode, bool left>
M1_TARGET_VNNI M1_ALWAYS_INLINE
__m512i pair_shift(__m512i v)
{
    alignas(64) static constexpr auto cnt = make_pair_shifts<bits, hb, row, delta, mode>();
    if constexpr (pair_shifts_uniform(cnt))
    {
        if constexpr (cnt[0] == 0) return v;
        else if constexpr (cnt[0] >= 32) return _mm512_setzero_si512();
        else if constexpr (left) return _mm512_slli_epi32(v, cnt[0]);
        else return _mm512_srli_epi32(v, cnt[0]);
    }
    else
    {
        const __m512i c = _mm512_load_si512(cnt.data());
        return left ? _mm512_sllv_epi32(v, c) : _mm512_srlv_epi32(v, c);
    }
}

template <int bits, bool hb, int row, bool second_word>
M1_TARGET_VNNI M1_ALWAYS_INLINE
__m512i dword_gather_word(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    alignas(64) static constexpr auto id = make_row_indices<bits, hb, row, second_word>();
    const __m512i i = _mm512_load_si512(id.data());
    if constexpr (tile_words32(bits, hb) <= 16)
    {
        (void) p1; (void) p2; (void) p3;
        return _mm512_permutexvar_epi32(i, p0);
    }
    else if constexpr (tile_words32(bits, hb) <= 32)
    {
        (void) p2; (void) p3;
        return _mm512_permutex2var_epi32(p0, i, p1);
    }
    else
    {
        constexpr __mmask16 hm = make_row_himask<bits, hb, row, second_word>();
        if constexpr (hm == 0)
        {
            (void) p2; (void) p3;
            return _mm512_permutex2var_epi32(p0, i, p1);
        }
        else
        {
            const __m512i w0 = _mm512_maskz_permutex2var_epi32(static_cast<__mmask16>(~hm), p0, i, p1);
            const __m512i w1 = _mm512_maskz_permutex2var_epi32(hm, p2, i, p3);
            return _mm512_or_si512(w0, w1);
        }
    }
}

template <int bits, bool hb, int row>
M1_TARGET_VNNI M1_ALWAYS_INLINE
__m512i dword_half_lo(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    constexpr auto r = pair_shift_range<bits, hb, row, 0>();
    const __m512i b = dword_gather_word<bits, hb, row, true>(p0, p1, p2, p3);
    __m512i lo = pair_shift<bits, hb, row, 0, 0, false>(b);
    if constexpr (r.second > 16)
    {
        const __m512i a = dword_gather_word<bits, hb, row, false>(p0, p1, p2, p3);
        lo = _mm512_or_si512(lo, pair_shift<bits, hb, row, 0, 1, true>(a));
    }
    return lo;
}

template <int bits, bool hb, int row>
M1_TARGET_VNNI M1_ALWAYS_INLINE
__m512i dword_half_hi(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    constexpr auto r = pair_shift_range<bits, hb, row, 0>();
    const __m512i b = dword_gather_word<bits, hb, row, true>(p0, p1, p2, p3);
    if constexpr (r.second <= 16)
        return pair_shift<bits, hb, row, 0, 3, true>(b);
    else
    {
        const __m512i sb = pair_shift<bits, hb, row, 0, 0, false>(b);
        __m512i v = _mm512_slli_epi32(sb, 16);
        const __m512i a = dword_gather_word<bits, hb, row, false>(p0, p1, p2, p3);
        return _mm512_or_si512(v, pair_shift<bits, hb, row, 0, 4, true>(a));
    }
}

template <int bits, bool hb, int P>
M1_TARGET_VNNI M1_ALWAYS_INLINE
__m512i dword_pair_states(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    constexpr int R = 2 * P;
    if constexpr (word_pair_ok<bits, hb, R>())
    {
        constexpr auto r0 = pair_shift_range<bits, hb, R, 0>();
        constexpr auto r1 = pair_shift_range<bits, hb, R + 1, 0>();
        const __m512i b = dword_gather_word<bits, hb, R, true>(p0, p1, p2, p3);
        __m512i lo = pair_shift<bits, hb, R, 0, 0, false>(b);
        __m512i a0;
        if constexpr (r0.second > 16)
        {
            a0 = dword_gather_word<bits, hb, R, false>(p0, p1, p2, p3);
            lo = _mm512_or_si512(lo, pair_shift<bits, hb, R, 0, 1, true>(a0));
        }
        __m512i hi;
        if constexpr (r1.second <= 16)
            hi = pair_shift<bits, hb, R + 1, 0, 3, true>(b);
        else
        {
            const __m512i sb = pair_shift<bits, hb, R + 1, 0, 0, false>(b);
            hi = _mm512_slli_epi32(sb, 16);
            constexpr auto a0_idx = make_row_indices<bits, hb, R, false>();
            constexpr auto a1_idx = make_row_indices<bits, hb, R + 1, false>();
            if constexpr (a0_idx == a1_idx)
                hi = _mm512_or_si512(hi, pair_shift<bits, hb, R + 1, 0, 4, true>(a0));
            else
            {
                const __m512i a1 = dword_gather_word<bits, hb, R + 1, false>(p0, p1, p2, p3);
                hi = _mm512_or_si512(hi, pair_shift<bits, hb, R + 1, 0, 4, true>(a1));
            }
        }
        return _mm512_mask_blend_epi16(0xAAAAAAAAu, lo, hi);
    }
    else
    {
        const __m512i lo = dword_half_lo<bits, hb, R>(p0, p1, p2, p3);
        const __m512i hi = dword_half_hi<bits, hb, R + 1>(p0, p1, p2, p3);
        return _mm512_mask_blend_epi16(0xAAAAAAAAu, lo, hi);
    }
}

struct PairConsts
{
    __m512i c1;
    __m512i c2;
    __m512i one8;
};

M1_TARGET_VNNI M1_ALWAYS_INLINE
PairConsts make_pair_consts()
{
    return {
        _mm512_set1_epi16(static_cast<short>(MUL1_MULT & 0xffff)),
        _mm512_set1_epi16(static_cast<short>(MUL1_MULT >> 16)),
        _mm512_set1_epi8(1)
    };
}

// 32-element 16-bit codebook multiply + byte-sum for a packed pair of states (even in [15:0],
// odd in [31:16]): replaces two 32-bit vpmulld with 16-bit vpmullw/vpmulhuw + vpmaddubsw.
M1_TARGET_VNNI M1_ALWAYS_INLINE
__m512i pair_bytesum(__m512i st, const PairConsts& C)
{
    const __m512i hl = _mm512_mullo_epi16(st, C.c1);
    const __m512i hh = _mm512_add_epi16(_mm512_mulhi_epu16(st, C.c1), _mm512_mullo_epi16(st, C.c2));
    return _mm512_add_epi16(_mm512_maddubs_epi16(hl, C.one8), _mm512_maddubs_epi16(hh, C.one8));
}

template <int bits, bool hb, int rows, int P>
M1_TARGET_VNNI M1_ALWAYS_INLINE
void dword_pair_accum
(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3,
    const int32_t* px, int kh, __m512i (&acc)[rows], const PairConsts& C
)
{
    if constexpr (P < 8)
    {
        const __m512i st = dword_pair_states<bits, hb, P>(p0, p1, p2, p3);
        const __m512i s = pair_bytesum(st, C);
#ifdef __GNUC__
        #pragma GCC unroll 4
#endif
        for (int i = 0; i < rows; ++i)
            acc[i] = dpwssd_bcst(acc[i], s, px + static_cast<size_t>(i) * kh + P);
        dword_pair_accum<bits, hb, rows, P + 1>(p0, p1, p2, p3, px, kh, acc, C);
    }
}

// Fixed-step (P = 0..7) unpaired dword VNNI accumulation. Always-inlined so the band loop has
// zero recursive calls, and fixed P-step avoids deep variable-stride template recursion.
template <int bits, bool hb, int rows, int P>
M1_TARGET_VNNI M1_ALWAYS_INLINE
void vnni_unpaired_accum
(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3,
    const int32_t* splat, int k, __m512i (&acc)[rows]
)
{
    if constexpr (P < 8)
    {
        constexpr int R = 2 * P;
        const __m512i mult = _mm512_set1_epi32(static_cast<int32_t>(MUL1_MULT));
        if constexpr (dword_pair_wins<bits, hb>())
        {
            __m512i a, wb;
            dword_gather<bits, hb, R>(p0, p1, p2, p3, a, wb);
            const __m512i code0 = dword_codes<bits, hb, R, 0>(a, wb);
            __m512i code1;
            if constexpr (word_pair_ok<bits, hb, R>())
                code1 = dword_codes<bits, hb, R, pair_delta(bits, hb)>(a, wb);
            else
            {
                dword_gather<bits, hb, R + 1>(p0, p1, p2, p3, a, wb);
                code1 = dword_codes<bits, hb, R + 1, 0>(a, wb);
            }
            const __m512i prod0 = _mm512_mullo_epi32(code0, mult);
            const __m512i prod1 = _mm512_mullo_epi32(code1, mult);
#ifdef __GNUC__
            #pragma GCC unroll 4
#endif
            for (int i = 0; i < rows; ++i)
            {
                acc[i] = dpbusd_bcst(acc[i], prod0, splat + static_cast<size_t>(i) * k + R);
                acc[i] = dpbusd_bcst(acc[i], prod1, splat + static_cast<size_t>(i) * k + R + 1);
            }
        }
        else
        {
            const __m512i code0 = extract_row<bits, hb, R>(p0, p1, p2, p3);
            const __m512i prod0 = _mm512_mullo_epi32(code0, mult);
#ifdef __GNUC__
            #pragma GCC unroll 4
#endif
            for (int i = 0; i < rows; ++i)
                acc[i] = dpbusd_bcst(acc[i], prod0, splat + static_cast<size_t>(i) * k + R);

            const __m512i code1 = extract_row<bits, hb, R + 1>(p0, p1, p2, p3);
            const __m512i prod1 = _mm512_mullo_epi32(code1, mult);
#ifdef __GNUC__
            #pragma GCC unroll 4
#endif
            for (int i = 0; i < rows; ++i)
                acc[i] = dpbusd_bcst(acc[i], prod1, splat + static_cast<size_t>(i) * k + R + 1);
        }
        vnni_unpaired_accum<bits, hb, rows, P + 1>(p0, p1, p2, p3, splat, k, acc);
    }
}

} // namespace exl3_moe_cpu

#endif
