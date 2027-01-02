#pragma once

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_common.h"

namespace exl3_moe_cpu {

// Shared AVX2 planar-tile load, state extraction, and paired-multiply helpers used by both
// moe_mul1_avx2.cpp and moe_mul1_avx_vnni.cpp.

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
    #pragma GCC unroll 8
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

// -------------------------------------------------------------------------------------------
//   Shared single-funnel pair gather for integer (K=1..8) and halfword (K=1.5, 2.5, 3.5) rates
//
//   All helpers use pure scalar template parameters (no class-type NTTPs) for full C++17
//   compatibility and to avoid GCC 11 constexpr std::array NTTP miscompilations.
// -------------------------------------------------------------------------------------------

template <int bits, int row, int row_off, bool second_word, int half>
constexpr bool pair_int_same_words()
{
    constexpr auto inv = make_tc_perm_inv();
    constexpr int words32 = tile_words32(bits, false);
    for (int c = 0; c < 8; ++c)
    {
        const int end_e = state_end(bits, false, inv[row * 16 + half * 8 + c]);
        const int end_o = state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + c]);
        const int w_e = (second_word ? (end_e - 1) : (end_e - 16)) / 32 % words32;
        const int w_o = (second_word ? (end_o - 1) : (end_o - 16)) / 32 % words32;
        if (w_e != w_o) return false;
    }
    return true;
}

template <int bits, int row, int row_off, bool second_word, int half>
constexpr int pair_int_reg()
{
    constexpr auto inv = make_tc_perm_inv();
    constexpr int words32 = tile_words32(bits, false);
    constexpr int n_lanes = words32 / bits;
    const int end0 = state_end(bits, false, inv[(row + row_off) * 16 + half * 8]);
    const int w0 = (second_word ? (end0 - 1) : (end0 - 16)) / 32 % words32;
    const int r = w0 % bits;
    const int l0 = w0 / bits;
    for (int c = 1; c < 8; ++c)
    {
        const int end = state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + c]);
        const int w = (second_word ? (end - 1) : (end - 16)) / 32 % words32;
        if (w % bits != r || w / bits != (l0 + c) % n_lanes) return -1;
    }
    return r;
}

template <int bits, int row, int row_off, bool second_word, int half>
constexpr bool pair_int_is_id()
{
    constexpr auto inv = make_tc_perm_inv();
    constexpr int words32 = tile_words32(bits, false);
    for (int c = 0; c < 8; ++c)
    {
        const int end = state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + c]);
        const int w = (second_word ? (end - 1) : (end - 16)) / 32 % words32;
        if (w / bits != c) return false;
    }
    return true;
}

template <int bits, int row, int row_off, bool second_word, int half>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_gather_pair_half_planar(const __m256i (&preg)[bits])
{
    constexpr int reg = pair_int_reg<bits, row, row_off, second_word, half>();
    static_assert(reg >= 0, "pair half-row words span planar registers");
    if constexpr (pair_int_is_id<bits, row, row_off, second_word, half>())
        return preg[reg];
    constexpr auto inv = make_tc_perm_inv();
    constexpr int words32 = tile_words32(bits, false);
    constexpr int w0 = (second_word ? (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 0]) - 1)
                                    : (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 0]) - 16)) / 32 % words32;
    constexpr int w1 = (second_word ? (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 1]) - 1)
                                    : (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 1]) - 16)) / 32 % words32;
    constexpr int w2 = (second_word ? (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 2]) - 1)
                                    : (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 2]) - 16)) / 32 % words32;
    constexpr int w3 = (second_word ? (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 3]) - 1)
                                    : (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 3]) - 16)) / 32 % words32;
    constexpr int w4 = (second_word ? (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 4]) - 1)
                                    : (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 4]) - 16)) / 32 % words32;
    constexpr int w5 = (second_word ? (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 5]) - 1)
                                    : (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 5]) - 16)) / 32 % words32;
    constexpr int w6 = (second_word ? (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 6]) - 1)
                                    : (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 6]) - 16)) / 32 % words32;
    constexpr int w7 = (second_word ? (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 7]) - 1)
                                    : (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + 7]) - 16)) / 32 % words32;
    const __m256i lane = _mm256_setr_epi32(
        w0 / bits, w1 / bits, w2 / bits, w3 / bits, w4 / bits, w5 / bits, w6 / bits, w7 / bits);
    return _mm256_permutevar8x32_epi32(preg[reg], lane);
}

// Always returns packed (state_{2p} in [0..15], state_{2p+1} in [16..31]) with zero vpshufb
// and zero redundant shift-by-16 instructions.
template <int bits, int row, int half>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_pair_state_planar(const __m256i (&preg)[bits])
{
    static_assert(row % 2 == 0, "pair row must be even");
    constexpr bool same_a = pair_int_same_words<bits, row, 1, false, half>();
    constexpr bool same_b = pair_int_same_words<bits, row, 1, true, half>();
    constexpr int s_e = row_shift<bits, false, row>(half * 8);
    constexpr int s_o = row_shift<bits, false, row + 1>(half * 8);
    const __m256i wb = avx2_gather_pair_half_planar<bits, row, 0, true, half>(preg);
    if constexpr (same_a && same_b)
    {
        constexpr bool need_wa = (s_e > 16) || (s_o > 16);
        const __m256i wa = need_wa ? avx2_gather_pair_half_planar<bits, row, 0, false, half>(preg) : wb;
        __m256i st_e;
        if constexpr (s_e == 32)
            st_e = wa;
        else if constexpr (s_e == 0)
            st_e = wb;
        else if constexpr (s_e == 16)
            st_e = _mm256_srli_epi32(wb, 16);
        else if constexpr (s_e < 16)
            st_e = _mm256_srli_epi32(wb, s_e);
        else
            st_e = _mm256_or_si256(_mm256_slli_epi32(wa, 32 - s_e), _mm256_srli_epi32(wb, s_e));

        __m256i st_o_hi;
        if constexpr (s_o == 16)
            st_o_hi = wb;
        else if constexpr (s_o == 0)
            st_o_hi = _mm256_slli_epi32(wb, 16);
        else if constexpr (s_o < 16)
            st_o_hi = _mm256_slli_epi32(wb, 16 - s_o);
        else
            st_o_hi = _mm256_or_si256(_mm256_slli_epi32(wa, 48 - s_o), _mm256_srli_epi32(wb, s_o - 16));

        return _mm256_blend_epi16(st_e, st_o_hi, 0xAA);
    }
    else if constexpr (!same_a)
    {
        static_assert(s_e > 16 && s_e <= 31 && s_o >= 0 && s_o <= 16, "case 2 shift invariants");
        const __m256i wa = avx2_gather_pair_half_planar<bits, row, 0, false, half>(preg);
        const __m256i st_e = _mm256_or_si256(_mm256_slli_epi32(wa, 32 - s_e), _mm256_srli_epi32(wb, s_e));
        const __m256i st_o_hi = (s_o == 0)
            ? _mm256_slli_epi32(wb, 16)
            : _mm256_slli_epi32(wb, 16 - s_o);
        return _mm256_blend_epi16(st_e, st_o_hi, 0xAA);
    }
    else
    {
        static_assert(s_e >= 0 && s_e <= 15 && s_o >= 17 && s_o <= 31, "case 3 shift invariants");
        const __m256i wbo = avx2_gather_pair_half_planar<bits, row, 1, true, half>(preg);
        const __m256i st_e = (s_e == 0) ? wb : _mm256_srli_epi32(wb, s_e);
        const __m256i st_o_hi = _mm256_or_si256(_mm256_slli_epi32(wb, 48 - s_o), _mm256_srli_epi32(wbo, s_o - 16));
        return _mm256_blend_epi16(st_e, st_o_hi, 0xAA);
    }
}

template <int bits, int row, int row_off, bool second_word, int half>
constexpr bool hb_pair_same_words()
{
    constexpr auto inv = make_tc_perm_inv();
    constexpr int count = tile_u16(bits, true);
    for (int c = 0; c < 8; ++c)
    {
        const int end_e = state_end(bits, true, inv[row * 16 + half * 8 + c]);
        const int end_o = state_end(bits, true, inv[(row + row_off) * 16 + half * 8 + c]);
        const int w_e = (second_word ? (end_e - 1) : (end_e - 16)) / 16 % count;
        const int w_o = (second_word ? (end_o - 1) : (end_o - 16)) / 16 % count;
        if (w_e != w_o) return false;
    }
    return true;
}

template <int bits, int row, int half>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_pair_state_halfword(const __m256i (&preg)[2 * bits + 1])
{
    static_assert(row % 2 == 0, "halfword pair row must be even");
    constexpr bool same_a = hb_pair_same_words<bits, row, 1, false, half>();
    constexpr bool same_b = hb_pair_same_words<bits, row, 1, true, half>();
    if constexpr (same_a && same_b)
    {
        constexpr int sh_e = (16 - state_end(bits, true, make_tc_perm_inv()[row * 16 + half * 8]) % 16) % 16;
        constexpr int sh_o = (16 - state_end(bits, true, make_tc_perm_inv()[(row + 1) * 16 + half * 8]) % 16) % 16;
        static_assert(sh_o >= 0 && sh_o <= sh_e, "halfword pair shift invariants");
        const __m256i hb_v = avx2_gather_halfword_planar<bits, row, true, half>(preg);
        __m256i st_e = hb_v;
        __m256i ha_v = hb_v;
        if constexpr (sh_e != 0)
        {
            ha_v = avx2_gather_halfword_planar<bits, row, false, half>(preg);
            st_e = _mm256_or_si256(_mm256_slli_epi32(ha_v, 16 - sh_e), _mm256_srli_epi32(hb_v, sh_e));
        }
        const __m256i st_o_hi = (sh_o == 0)
            ? _mm256_slli_epi32(hb_v, 16)
            : _mm256_or_si256(_mm256_slli_epi32(hb_v, 16 - sh_o), _mm256_slli_epi32(ha_v, 32 - sh_o));
        return _mm256_blend_epi16(st_e, st_o_hi, 0xAA);
    }
    else
    {
        const __m256i ev = avx2_half_state_halfword<bits, row, half, false>(preg);
        const __m256i od = avx2_half_state_halfword<bits, row + 1, half, true>(preg);
        return _mm256_blend_epi16(ev, od, 0xAA);
    }
}

// Paired 16-bit multiply constants and bytesum helper shared by AVX2 and AVX-VNNI-256 tiers.
struct Avx2PairConsts
{
    __m256i c1, c2, one8;
};

M1_TARGET_AVX2
M1_ALWAYS_INLINE Avx2PairConsts avx2_make_pair_consts()
{
    return Avx2PairConsts {
        _mm256_set1_epi16(static_cast<short>(MUL1_MULT & 0xffff)),
        _mm256_set1_epi16(static_cast<short>(MUL1_MULT >> 16)),
        _mm256_set1_epi8(1)
    };
}

// Load paired activation (u_{2p} in even i16 lanes, u_{2p+1} in odd i16 lanes) for row `row`,
// column-pair `p`. Uses compile-time HasPair to keep the inner loop completely branch-free.
template <bool HasPair>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_load_pair_x(const int32_t* px_tile, int px_stride, int row, int p)
{
    const int32_t* row_px = px_tile + static_cast<size_t>(row) * px_stride;
    if constexpr (HasPair)
        return _mm256_set1_epi32(row_px[p]);
    else
        return _mm256_unpacklo_epi16(_mm256_set1_epi32(row_px[2 * p]), _mm256_set1_epi32(row_px[2 * p + 1]));
}

// Bytesum of the mul1 hash of 16 16-bit states, one per i16 lane.
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_bytesum16(__m256i st, const Avx2PairConsts& C)
{
    const __m256i lo = _mm256_mullo_epi16(st, C.c1);
    const __m256i hi = _mm256_add_epi16(_mm256_mulhi_epu16(st, C.c1), _mm256_mullo_epi16(st, C.c2));
    return _mm256_add_epi16(_mm256_maddubs_epi16(lo, C.one8), _mm256_maddubs_epi16(hi, C.one8));
}

// Extract packed (state_{2P} in [0..15], state_{2P+1} in [16..31]) for one half-row of one row
// pair on band-2 planar layout (shared single-funnel gather on K=1..8 and hb K=1.5/2.5/3.5).
template <int bits, bool hb, int P, int Half>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_pair_state_planar_pair(const __m256i (&preg)[avx2_planar_regs(bits, hb)])
{
    if constexpr (hb)
        return avx2_pair_state_halfword<bits, 2 * P, Half>(preg);
    else
        return avx2_pair_state_planar<bits, 2 * P, Half>(preg);
}

// -------------------------------------------------------------------------------------------
//   Native (unswizzled) AVX2/AVX-VNNI gather and shared pair-state helpers
// -------------------------------------------------------------------------------------------

// Widen the last 1..N planes on load so native gather can use 32-bit vpermd uniformly.
constexpr int avx2_native_regs(int bits, bool hb) { return (tile_words32(bits, hb) + 7) / 8; }

template <int bits, bool hb, int row, bool second_word, int half, int Reg>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_native_lane_idx()
{
    constexpr auto idx = make_row_indices<bits, hb, row, second_word>();
    return _mm256_setr_epi32(
        idx[half * 8 + 0] - Reg * 8, idx[half * 8 + 1] - Reg * 8,
        idx[half * 8 + 2] - Reg * 8, idx[half * 8 + 3] - Reg * 8,
        idx[half * 8 + 4] - Reg * 8, idx[half * 8 + 5] - Reg * 8,
        idx[half * 8 + 6] - Reg * 8, idx[half * 8 + 7] - Reg * 8);
}

template <int bits, bool hb, int row, bool second_word, int half, int Reg>
constexpr uint8_t avx2_native_reg_mask()
{
    constexpr auto idx = make_row_indices<bits, hb, row, second_word>();
    uint8_t m = 0;
    for (int c = 0; c < 8; ++c)
    {
        const int w = idx[half * 8 + c];
        if (w / 8 == Reg) m |= uint8_t(1) << c;
    }
    return m;
}

template <int bits, bool hb, int row, bool second_word, int half, int Reg = 0>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_gather_half_native(const __m256i* preg)
{
    if constexpr (Reg >= avx2_native_regs(bits, hb))
    {
        (void)preg;
        return _mm256_setzero_si256();
    }
    else
    {
        constexpr uint8_t mask = avx2_native_reg_mask<bits, hb, row, second_word, half, Reg>();
        if constexpr (mask == 0)
            return avx2_gather_half_native<bits, hb, row, second_word, half, Reg + 1>(preg);
        else if constexpr (mask == 0xff)
            return _mm256_permutevar8x32_epi32(preg[Reg], avx2_native_lane_idx<bits, hb, row, second_word, half, Reg>());
        else
        {
            const __m256i rest = avx2_gather_half_native<bits, hb, row, second_word, half, Reg + 1>(preg);
            const __m256i take = _mm256_permutevar8x32_epi32(preg[Reg], avx2_native_lane_idx<bits, hb, row, second_word, half, Reg>());
            return _mm256_blend_epi32(rest, take, mask);
        }
    }
}

template <int bits, int row, int row_off, bool second_word, int half, int Reg>
constexpr uint8_t avx2_pair_native_reg_mask()
{
    constexpr auto inv = make_tc_perm_inv();
    constexpr int n = tile_words32(bits, false);
    uint8_t m = 0;
    for (int c = 0; c < 8; ++c)
    {
        const int end = state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + c]);
        const int w = (second_word ? (end - 1) : (end - 16)) / 32 % n;
        if (w / 8 == Reg) m |= uint8_t(1) << c;
    }
    return m;
}

template <int bits, int row, int row_off, bool second_word, int half, int Reg>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_pair_native_lane_idx()
{
    constexpr auto inv = make_tc_perm_inv();
    constexpr int n = tile_words32(bits, false);
    #define PAIR_LANE(C) \
        (((second_word ? (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + (C)]) - 1) \
                       : (state_end(bits, false, inv[(row + row_off) * 16 + half * 8 + (C)]) - 16)) / 32 % n) - Reg * 8)
    return _mm256_setr_epi32(
        PAIR_LANE(0), PAIR_LANE(1), PAIR_LANE(2), PAIR_LANE(3),
        PAIR_LANE(4), PAIR_LANE(5), PAIR_LANE(6), PAIR_LANE(7));
    #undef PAIR_LANE
}

template <int bits, int row, int row_off, bool second_word, int half, int Reg = 0>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_gather_pair_half_native(const __m256i* preg)
{
    if constexpr (Reg >= avx2_native_regs(bits, false))
    {
        (void)preg;
        return _mm256_setzero_si256();
    }
    else
    {
        constexpr uint8_t mask = avx2_pair_native_reg_mask<bits, row, row_off, second_word, half, Reg>();
        if constexpr (mask == 0)
            return avx2_gather_pair_half_native<bits, row, row_off, second_word, half, Reg + 1>(preg);
        else if constexpr (mask == 0xff)
            return _mm256_permutevar8x32_epi32(preg[Reg], avx2_pair_native_lane_idx<bits, row, row_off, second_word, half, Reg>());
        else
        {
            const __m256i rest = avx2_gather_pair_half_native<bits, row, row_off, second_word, half, Reg + 1>(preg);
            const __m256i take = _mm256_permutevar8x32_epi32(preg[Reg], avx2_pair_native_lane_idx<bits, row, row_off, second_word, half, Reg>());
            return _mm256_blend_epi32(rest, take, mask);
        }
    }
}

template <int bits, int row, int half>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_pair_state_native(const __m256i* preg)
{
    static_assert(row % 2 == 0, "native pair row must be even");
    constexpr bool same_a = pair_int_same_words<bits, row, 1, false, half>();
    constexpr bool same_b = pair_int_same_words<bits, row, 1, true, half>();
    constexpr int s_e = row_shift<bits, false, row>(half * 8);
    constexpr int s_o = row_shift<bits, false, row + 1>(half * 8);
    const __m256i wb = avx2_gather_pair_half_native<bits, row, 0, true, half>(preg);
    if constexpr (same_a && same_b)
    {
        constexpr bool need_wa = (s_e > 16) || (s_o > 16);
        const __m256i wa = need_wa ? avx2_gather_pair_half_native<bits, row, 0, false, half>(preg) : wb;
        __m256i st_e;
        if constexpr (s_e == 32)
            st_e = wa;
        else if constexpr (s_e == 0)
            st_e = wb;
        else if constexpr (s_e == 16)
            st_e = _mm256_srli_epi32(wb, 16);
        else if constexpr (s_e < 16)
            st_e = _mm256_srli_epi32(wb, s_e);
        else
            st_e = _mm256_or_si256(_mm256_slli_epi32(wa, 32 - s_e), _mm256_srli_epi32(wb, s_e));

        __m256i st_o_hi;
        if constexpr (s_o == 16)
            st_o_hi = wb;
        else if constexpr (s_o == 0)
            st_o_hi = _mm256_slli_epi32(wb, 16);
        else if constexpr (s_o < 16)
            st_o_hi = _mm256_slli_epi32(wb, 16 - s_o);
        else
            st_o_hi = _mm256_or_si256(_mm256_slli_epi32(wa, 48 - s_o), _mm256_srli_epi32(wb, s_o - 16));

        return _mm256_blend_epi16(st_e, st_o_hi, 0xAA);
    }
    else if constexpr (!same_a)
    {
        const __m256i wa = avx2_gather_pair_half_native<bits, row, 0, false, half>(preg);
        const __m256i st_e = _mm256_or_si256(_mm256_slli_epi32(wa, 32 - s_e), _mm256_srli_epi32(wb, s_e));
        const __m256i st_o_hi = (s_o == 0)
            ? _mm256_slli_epi32(wb, 16)
            : _mm256_slli_epi32(wb, 16 - s_o);
        return _mm256_blend_epi16(st_e, st_o_hi, 0xAA);
    }
    else
    {
        const __m256i wbo = avx2_gather_pair_half_native<bits, row, 1, true, half>(preg);
        const __m256i st_e = (s_e == 0) ? wb : _mm256_srli_epi32(wb, s_e);
        const __m256i st_o_hi = _mm256_or_si256(_mm256_slli_epi32(wb, 48 - s_o), _mm256_srli_epi32(wbo, s_o - 16));
        return _mm256_blend_epi16(st_e, st_o_hi, 0xAA);
    }
}

template <int bits, int row, int half>
constexpr int hb_native_max_shift()
{
    int mx = 0;
    for (int c = 0; c < 8; ++c)
    {
        const int s = row_shift<bits, true, row>(half * 8 + c);
        if (s > mx) mx = s;
    }
    return mx;
}

template <int bits, int row, int half>
M1_TARGET_AVX2
M1_ALWAYS_INLINE __m256i avx2_pair_state_hb_native(const __m256i* preg)
{
    static_assert(row % 2 == 0, "native hb pair row must be even");
    constexpr bool same_a = hb_pair_same_words<bits, row, 1, false, half>();
    constexpr bool same_b = hb_pair_same_words<bits, row, 1, true, half>();
    const __m256i lo_even = avx2_gather_half_native<bits, true, row, true, half>(preg);
    const __m256i a_even = avx2_gather_half_native<bits, true, row, false, half>(preg);
    const __m256i lo_odd = same_b ? lo_even : avx2_gather_half_native<bits, true, row + 1, true, half>(preg);
    const __m256i a_odd = same_a ? a_even : avx2_gather_half_native<bits, true, row + 1, false, half>(preg);
    constexpr auto sh_e = make_col_shifts<bits, true, row, 0, false>();
    constexpr auto shc_e = make_col_shifts<bits, true, row, 0, true>();
    constexpr auto sh_o = make_col_shifts<bits, true, row + 1, 0, false>();
    constexpr auto shc_o = make_col_shifts<bits, true, row + 1, 0, true>();
    __m256i ce;
    if constexpr (hb_native_max_shift<bits, row, half>() <= 16)
        ce = _mm256_srlv_epi32(lo_even, _mm256_setr_epi32(
            sh_e[half * 8 + 0], sh_e[half * 8 + 1], sh_e[half * 8 + 2], sh_e[half * 8 + 3],
            sh_e[half * 8 + 4], sh_e[half * 8 + 5], sh_e[half * 8 + 6], sh_e[half * 8 + 7]));
    else
        ce = _mm256_or_si256(
            _mm256_srlv_epi32(lo_even, _mm256_setr_epi32(
                sh_e[half * 8 + 0], sh_e[half * 8 + 1], sh_e[half * 8 + 2], sh_e[half * 8 + 3],
                sh_e[half * 8 + 4], sh_e[half * 8 + 5], sh_e[half * 8 + 6], sh_e[half * 8 + 7])),
            _mm256_sllv_epi32(a_even, _mm256_setr_epi32(
                shc_e[half * 8 + 0], shc_e[half * 8 + 1], shc_e[half * 8 + 2], shc_e[half * 8 + 3],
                shc_e[half * 8 + 4], shc_e[half * 8 + 5], shc_e[half * 8 + 6], shc_e[half * 8 + 7])));
    __m256i co;
    if constexpr (hb_native_max_shift<bits, row + 1, half>() <= 16)
        co = _mm256_srlv_epi32(lo_odd, _mm256_setr_epi32(
            sh_o[half * 8 + 0], sh_o[half * 8 + 1], sh_o[half * 8 + 2], sh_o[half * 8 + 3],
            sh_o[half * 8 + 4], sh_o[half * 8 + 5], sh_o[half * 8 + 6], sh_o[half * 8 + 7]));
    else
        co = _mm256_or_si256(
            _mm256_srlv_epi32(lo_odd, _mm256_setr_epi32(
                sh_o[half * 8 + 0], sh_o[half * 8 + 1], sh_o[half * 8 + 2], sh_o[half * 8 + 3],
                sh_o[half * 8 + 4], sh_o[half * 8 + 5], sh_o[half * 8 + 6], sh_o[half * 8 + 7])),
            _mm256_sllv_epi32(a_odd, _mm256_setr_epi32(
                shc_o[half * 8 + 0], shc_o[half * 8 + 1], shc_o[half * 8 + 2], shc_o[half * 8 + 3],
                shc_o[half * 8 + 4], shc_o[half * 8 + 5], shc_o[half * 8 + 6], shc_o[half * 8 + 7])));
    return _mm256_blend_epi16(ce, _mm256_slli_epi32(co, 16), 0xAA);
}

} // namespace exl3_moe_cpu

#endif
