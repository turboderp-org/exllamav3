#pragma once

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_common.h"

namespace exl3_moe_cpu {

// Shared AVX2 planar-tile load and state extraction helpers used by both moe_mul1_avx2.cpp
// and moe_mul1_avx_vnni.cpp.

// Integer planes contain eight dwords; fractional planes contain eight chronological
// halfwords, widened once on load. Neither representation changes the tile byte count.
constexpr int avx2_planar_regs(int bits, bool hb) { return hb ? rate_k2(bits, true) : bits; }

template <int bits, bool hb>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_load_planar(const uint16_t* packed,
    __m256i (&preg)[avx2_planar_regs(bits, hb)])
{
    static_assert(!hb || (bits >= 1 && bits <= 3), "fractional planar rate");
    static_assert(tile_u16(bits, hb) == avx2_planar_regs(bits, hb) * (hb ? 8 : 16),
                  "planar loads exactly cover the tile");
    for (int i = 0; i < avx2_planar_regs(bits, hb); ++i)
    {
        if constexpr (hb)
            preg[i] = _mm256_cvtepu16_epi32(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(packed + i * 8)));
        else
            preg[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + i * 16));
    }
}

template <int bits, int row, bool second_word, int half>
constexpr std::array<int32_t, 8> make_halfword_indices()
{
    constexpr auto inv = make_tc_perm_inv();
    std::array<int32_t, 8> idx{};
    for (int c = 0; c < 8; ++c)
    {
        const int end = state_end(bits, true, inv[row * 16 + half * 8 + c]);
        idx[c] = ((end - (second_word ? 1 : 16)) / 16) % tile_u16(bits, true);
    }
    return idx;
}

template <int bits, int row, int half>
constexpr bool halfword_planar_ok()
{
    constexpr int q = rate_k2(bits, true);
    constexpr int count = tile_u16(bits, true);
    constexpr auto inv = make_tc_perm_inv();
    constexpr auto a = make_halfword_indices<bits, row, false, half>();
    constexpr auto b = make_halfword_indices<bits, row, true, half>();
    constexpr int shift = row_shift<bits, true, row>(half * 8) % 16;
    for (int c = 0; c < 8; ++c)
    {
        const int end = state_end(bits, true, inv[row * 16 + half * 8 + c]);
        if (a[c] < 0 || a[c] >= count || b[c] < 0 || b[c] >= count) return false;
        if (a[c] % q != a[0] % q || b[c] % q != b[0] % q) return false;
        if (a[c] / q != (a[0] / q + c) % 8 || b[c] / q != (b[0] / q + c) % 8) return false;
        if ((16 - end % 16) % 16 != shift ||
            row_shift<bits, true, row>(half * 8 + c) % 16 != shift) return false;
        if (a[c] != (b[c] + count - (shift != 0)) % count) return false;
    }
    return true;
}

// The loader stores packed[8*(j%Q)+j/Q] = native[j xor 1]. The xor corrects
// little-endian dword halfword order; the bytes within each halfword are unchanged.
template <int bits, int row, bool second_word, int half>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_gather_halfword_planar(const __m256i (&preg)[2 * bits + 1])
{
    static_assert(bits >= 1 && bits <= 3 && row >= 0 && row < 16 && half >= 0 && half < 2,
                  "fractional half-row bounds");
    static_assert(halfword_planar_ok<bits, row, half>(), "fractional plane, lane or shift mismatch");
    constexpr int q = rate_k2(bits, true);
    constexpr auto idx = make_halfword_indices<bits, row, second_word, half>();
    if constexpr (idx[0] / q == 0) return preg[idx[0] % q];
    const __m256i lane = _mm256_setr_epi32(idx[0] / q, idx[1] / q, idx[2] / q, idx[3] / q,
                                         idx[4] / q, idx[5] / q, idx[6] / q, idx[7] / q);
    return _mm256_permutevar8x32_epi32(preg[idx[0] % q], lane);
}

// Only the selected 16-bit half is meaningful, as in avx2_half_state_planar.
template <int bits, int row, int half, bool high>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_half_state_halfword(const __m256i (&preg)[2 * bits + 1])
{
    constexpr int shift = row_shift<bits, true, row>(half * 8) % 16;
    const __m256i b = avx2_gather_halfword_planar<bits, row, true, half>(preg);
    __m256i state = b;
    if constexpr (shift != 0)
    {
        const __m256i a = avx2_gather_halfword_planar<bits, row, false, half>(preg);
        state = _mm256_or_si256(_mm256_slli_epi32(a, 16 - shift), _mm256_srli_epi32(b, shift));
    }
    if constexpr (high) return _mm256_slli_epi32(state, 16);
    else return state;
}

// Register holding a half-row's source dwords under the planar order: the half-row's dword
// residue class mod bits. All 8 columns must agree (the orbit property); a disagreement is
// a layout bug, caught at compile time by the caller's static_assert.
template <int bits, int row, bool second_word, int half>
constexpr int planar_reg()
{
    constexpr auto idx = make_row_indices<bits, false, row, second_word>();
    const int r = idx[half * 8] % bits;
    for (int c = 1; c < 8; ++c)
        if (idx[half * 8 + c] % bits != r) return -1;
    return r;
}

// True when the half-row's lanes are already 0..7 inside the register: GCC does not fold an
// identity vpermd (it emits the permute plus its constant), so those slots must return the
// register directly.
template <int bits, int row, bool second_word, int half>
constexpr bool planar_identity()
{
    constexpr auto idx = make_row_indices<bits, false, row, second_word>();
    for (int c = 0; c < 8; ++c)
        if (idx[half * 8 + c] / bits != c) return false;
    return true;
}

// One vpermd replaces avx2_gather_half's register walk: native dword w of the tile lives at
// planar position 8 * (w % bits) + w / bits, i.e. in register w % bits at lane w / bits
template <int bits, int row, bool second_word, int half>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_gather_half_planar(const __m256i (&preg)[bits])
{
    static_assert(planar_reg<bits, row, second_word, half>() >= 0, "half-row words span registers");
    if constexpr (planar_identity<bits, row, second_word, half>())
        return preg[planar_reg<bits, row, second_word, half>()];
    constexpr auto idx = make_row_indices<bits, false, row, second_word>();
    const __m256i lane = _mm256_setr_epi32(
        idx[half * 8 + 0] / bits, idx[half * 8 + 1] / bits, idx[half * 8 + 2] / bits,
        idx[half * 8 + 3] / bits, idx[half * 8 + 4] / bits, idx[half * 8 + 5] / bits,
        idx[half * 8 + 6] / bits, idx[half * 8 + 7] / bits);
    return _mm256_permutevar8x32_epi32(preg[planar_reg<bits, row, second_word, half>()], lane);
}

template <int s>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_funnel_lo(__m256i a, __m256i b)   // state in bits 0..15
{
    if constexpr (s <= 16) { (void) a; return s ? _mm256_srli_epi32(b, s) : b; }
    else return _mm256_or_si256(_mm256_srli_epi32(b, s), _mm256_slli_epi32(a, 32 - s));
}

template <int s>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_funnel_hi(__m256i a, __m256i b)   // state in bits 16..31
{
    if constexpr (s < 16) { (void) a; return _mm256_slli_epi32(b, 16 - s); }
    else if constexpr (s == 16) { (void) a; return b; }
    else return _mm256_or_si256(_mm256_srli_epi32(b, s - 16), _mm256_slli_epi32(a, 48 - s));
}

template <int bits, int row, int half, bool high, bool hb = false>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_half_state_planar(const __m256i (&preg)[avx2_planar_regs(bits, hb)])
{
    if constexpr (hb)
        return avx2_half_state_halfword<bits, row, half, high>(preg);
    else
    {
        constexpr int sft = row_shift<bits, false, row>(half * 8);
        const __m256i b = avx2_gather_half_planar<bits, row, true, half>(preg);
        __m256i a = b;
        if constexpr (sft > 16) a = avx2_gather_half_planar<bits, row, false, half>(preg);
        if constexpr (high) return avx2_funnel_hi<sft>(a, b);
        else return avx2_funnel_lo<sft>(a, b);
    }
}

} // namespace exl3_moe_cpu

#endif
