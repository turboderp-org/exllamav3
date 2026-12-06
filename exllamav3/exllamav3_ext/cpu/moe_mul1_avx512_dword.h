#pragma once

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_common.h"

namespace exl3_moe_cpu {

// Shared AVX-512F/BW dword state extraction helpers used by both the VNNI and BW banded kernels.

// Gather the two 32-bit word vectors covering row `row`'s 16-bit states (the permute stage of
// the extraction, split out so a row pair can share it -- see vnni_band_rows / bw_band_rows)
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

} // namespace exl3_moe_cpu

#endif
