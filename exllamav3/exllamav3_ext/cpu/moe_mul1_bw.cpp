#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_avx512_dword.h"

#include <utility>

namespace exl3_moe_cpu {

namespace {

// -------------------------------------------------------------------------------------------
//   AVX-512 BW banded kernel
//
//   AVX-512F/BW/VL without VNNI (Skylake-SP/X), which otherwise fell through to the AVX2 tier.
//   The VNNI kernel's dword extraction and k-major band structure (pure AVX-512F) with the AVX2
//   tier's accumulate in place of vpdpbusd: vpmaddubsw of the product bytes against 0x01 pairs
//   gives (b0+b1), (b2+b3) as i16 lanes (<= 510, cannot saturate), then one vpmaddwd per token
//   row against splat_dup (x8 in both 16-bit slots). Bit-exact with the AVX2 and VNNI tiers.
//   Separate functions rather than a template flag on the VNNI kernel: a function carries one
//   target attribute, and compiling this accumulate under the VNNI target would permit
//   contracting vpmaddwd+vpaddd into vpdpwssd.
// -------------------------------------------------------------------------------------------

// Force-inlined: GCC otherwise outlines the 16-row chain behind a call on every tile step, and
// with every zmm register caller-saved the band loop then reloads all of its live constants
// (index tables, multiplier, shift vectors) after each call (+8-9% inlined, Skylake-SP)
template <int bits, bool hb, int rows, int band, int R>
M1_TARGET_BW
M1_ALWAYS_INLINE void bw_band_rows
(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3, int b, const int32_t* splat_dup, int k,
    __m512i (&acc)[band][MAX_M]
)
{
    if constexpr (dword_pair_wins<bits, hb>())
    {
        if constexpr (R < 16) {
            const __m512i mult = _mm512_set1_epi32(static_cast<int32_t>(MUL1_MULT));
            const __m512i ones = _mm512_set1_epi32(0x01010101);
            __m512i a, wb;
            dword_gather<bits, hb, R>(p0, p1, p2, p3, a, wb);
            const __m512i code0 = dword_codes<bits, hb, R, 0>(a, wb);
            __m512i code1;
            if constexpr (word_pair_ok<bits, hb, R>())
            {
                code1 = dword_codes<bits, hb, R, pair_delta(bits, hb)>(a, wb);
            }
            else
            {
                dword_gather<bits, hb, R + 1>(p0, p1, p2, p3, a, wb);
                code1 = dword_codes<bits, hb, R + 1, 0>(a, wb);
            }
            const __m512i ps0 = _mm512_maddubs_epi16(_mm512_mullo_epi32(code0, mult), ones);
            const __m512i ps1 = _mm512_maddubs_epi16(_mm512_mullo_epi32(code1, mult), ones);
            for (int i = 0; i < rows; ++i)
            {
                const __m512i x0 = _mm512_set1_epi32(splat_dup[static_cast<size_t>(i) * k + R]);
                const __m512i x1 = _mm512_set1_epi32(splat_dup[static_cast<size_t>(i) * k + R + 1]);
                acc[b][i] = _mm512_add_epi32(acc[b][i], _mm512_madd_epi16(ps0, x0));
                acc[b][i] = _mm512_add_epi32(acc[b][i], _mm512_madd_epi16(ps1, x1));
            }
            bw_band_rows<bits, hb, rows, band, R + 2>(p0, p1, p2, p3, b, splat_dup, k, acc);
        }
    }
    else
    {
        if constexpr (R < 16) {
            const __m512i mult = _mm512_set1_epi32(static_cast<int32_t>(MUL1_MULT));
            const __m512i ones = _mm512_set1_epi32(0x01010101);
            const __m512i code = extract_row<bits, hb, R>(p0, p1, p2, p3);
            const __m512i ps = _mm512_maddubs_epi16(_mm512_mullo_epi32(code, mult), ones);
            for (int i = 0; i < rows; ++i)
                acc[b][i] = _mm512_add_epi32(acc[b][i], _mm512_madd_epi16(ps,
                    _mm512_set1_epi32(splat_dup[static_cast<size_t>(i) * k + R])));
            bw_band_rows<bits, hb, rows, band, R + 1>(p0, p1, p2, p3, b, splat_dup, k, acc);
        }
    }
}

template <int bits, bool hb, int rows, int band>
M1_TARGET_BW
void bw_band(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0)
{
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    constexpr int words32 = tile_words32(bits, hb);
    constexpr auto ld_mask = [](int n) -> __mmask16
    {
        return n >= 16 ? 0xffffu : (n <= 0 ? 0x0000u : static_cast<__mmask16>((1u << n) - 1u));
    };
    constexpr __mmask16 mask0 = ld_mask(words32 - 0);
    constexpr __mmask16 mask1 = ld_mask(words32 - 16);
    constexpr __mmask16 mask2 = ld_mask(words32 - 32);
    constexpr __mmask16 mask3 = ld_mask(words32 - 48);

    __m512i acc[band][MAX_M];
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
            acc[b][i] = _mm512_setzero_si512();

    // Layout and prefetch handling as in vnni_band (see the comments there); the host hands
    // this tier the swizzled layout too (exl3_moe_cpu_swizzle_group, group 8)
    const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
    const size_t pf_step = mat.swz ? static_cast<size_t>(8) * packed_size : row_stride;
    const uint16_t* packed_row = mat.trellis + static_cast<size_t>(n0) * packed_size;
    for (int tile_k = 0; tile_k < tiles_k; ++tile_k, packed_row += row_stride)
    {
        const int32_t* splat_dup = in.splat_dup + tile_k * 16;
        for (int b = 0; b < band; ++b)
        {
            const uint16_t* packed = mat.swz
                ? mat.trellis + (static_cast<size_t>(n0 / 8) * tiles_k * 8
                                 + static_cast<size_t>(tile_k) * 8 + (n0 % 8) + b) * packed_size
                : packed_row + b * packed_size;
            if (mat.swz && band == 8)
            {
                _mm_prefetch(reinterpret_cast<const char*>(packed + pf_step), _MM_HINT_T1);
            }
            else
            {
                constexpr int pf_lines = (packed_size * 2 + 63) / 64;
                constexpr int pf_dist = (bits == 6) ? 2 : 4;
                const char* pf = reinterpret_cast<const char*>(packed + pf_step * pf_dist);
                for (int l = 0; l < pf_lines; ++l)
                    _mm_prefetch(pf + l * 64, _MM_HINT_T0);
            }
            const uint32_t* pw = reinterpret_cast<const uint32_t*>(packed);
            const __m512i p0 = _mm512_maskz_loadu_epi32(mask0, pw);
            const __m512i p1 = _mm512_maskz_loadu_epi32(mask1, pw + 16);
            const __m512i p2 = mask2 ? _mm512_maskz_loadu_epi32(mask2, pw + 32) : _mm512_setzero_si512();
            const __m512i p3 = mask3 ? _mm512_maskz_loadu_epi32(mask3, pw + 48) : _mm512_setzero_si512();
            bw_band_rows<bits, hb, rows, band, 0>(p0, p1, p2, p3, b, splat_dup, mat.k, acc);
        }
    }
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
        {
            const float scale = mul1_k_inv() * in.q[i];
            const __m512 corr = _mm512_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
            const __m512 out = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[b][i]), _mm512_set1_ps(scale), corr);
            _mm512_storeu_ps(tout + static_cast<size_t>(i) * mat.n + (n0 + b) * 16, out);
        }
}

template <int bits, bool hb, int rows>
M1_TARGET_BW
void bw_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1)
{
    // Same band widths as vnni_tiles (one more live temporary per band step, same budget)
    constexpr int band_cap = 8;
    const int max_band = mat.swz ? (rows == 1 ? 8 : rows <= 3 ? 4 : 2)
                                 : (rows == 1 ? band_cap : (12 / rows < 8 ? 12 / rows : 8));
    int n0 = tn0;
    while (n0 < tn1)
    {
        const int band = std::min(tn1 - n0, max_band);
        switch (band)
        {
            case 1: bw_band<bits, hb, rows, 1>(mat, in, tout, n0); break;
            case 2: bw_band<bits, hb, rows, 2>(mat, in, tout, n0); break;
            case 3: bw_band<bits, hb, rows, 3>(mat, in, tout, n0); break;
            case 4: bw_band<bits, hb, rows, 4>(mat, in, tout, n0); break;
            case 5: bw_band<bits, hb, rows, 5>(mat, in, tout, n0); break;
            case 6: bw_band<bits, hb, rows, 6>(mat, in, tout, n0); break;
            case 7: bw_band<bits, hb, rows, 7>(mat, in, tout, n0); break;
            default: bw_band<bits, hb, rows, 8>(mat, in, tout, n0); break;
        }
        n0 += band;
    }
}

// Paired-row variant of the BW kernel, the AVX-512 counterpart of avx2_swz2_pair on the same
// layouts: tile rows 2p and 2p+1 share one register, row 2p's 16-bit state in the low and row
// 2p+1's in the high half of each column's dword, hashed with 16-bit multiplies into per-row
// bytesums (i16), and one vpmaddwd per token row against splat_pair's (x[2p], x[2p+1]) covers
// both k-rows. The dword extraction drops its 16-bit mask (the blend keeps only the half each
// state lands in) and prunes the first word wherever it cannot reach that half. Same integer
// sums, so the outputs match bw_tiles bitwise. Only this tier: with vpdpbusd the per-row
// accumulate already costs one instruction per k-row and token, and the 16-bit hash costs more
// than the pairing saves at up to four rows

// Per-column shift counts of the state at row_shift - delta: mode 0 = s, 1 = 32 - s, 2 = s - 16,
// 3 = 16 - s, 4 = 48 - s (2 and 3 clamped at zero)
template <int bits, bool hb, int row, int delta, int mode>
constexpr std::array<int32_t, 16> make_pair_shifts()
{
    std::array<int32_t, 16> v{};
    for (int col = 0; col < 16; ++col)
    {
        const int s = row_shift<bits, hb, row>(col) - delta;
        const int c = mode == 0 ? s : mode == 1 ? 32 - s : mode == 2 ? s - 16 : mode == 3 ? 16 - s : 48 - s;
        v[col] = c < 0 ? 0 : c;
    }
    return v;
}

template <int bits, bool hb, int row, int delta>
constexpr std::pair<int, int> pair_shift_range()
{
    const auto s = make_pair_shifts<bits, hb, row, delta, 0>();
    int lo = 32, hi = 0;
    for (int c = 0; c < 16; ++c) { lo = s[c] < lo ? s[c] : lo; hi = s[c] > hi ? s[c] : hi; }
    return { lo, hi };
}

constexpr bool all_equal(const std::array<int32_t, 16>& v)
{
    for (int c = 1; c < 16; ++c) if (v[c] != v[0]) return false;
    return true;
}

// v >> count (left = false) or v << count per column, immediate when the count is uniform
template <int bits, bool hb, int row, int delta, int mode, bool left>
M1_TARGET_BW
M1_ALWAYS_INLINE __m512i pair_shift(__m512i v)
{
    alignas(64) static constexpr auto cnt = make_pair_shifts<bits, hb, row, delta, mode>();
    if constexpr (all_equal(cnt))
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

// One of dword_gather's two word vectors
template <int bits, bool hb, int row, bool second_word>
M1_TARGET_BW
M1_ALWAYS_INLINE __m512i dword_gather_word(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    alignas(64) static constexpr auto id = make_row_indices<bits, hb, row, second_word>();
    const __m512i i = _mm512_load_si512(id.data());
    __m512i w = _mm512_permutex2var_epi32(p0, i, p1);
    if constexpr (tile_words32(bits, hb) > 32)
    {
        constexpr __mmask16 hm = make_row_himask<bits, hb, row, second_word>();
        if constexpr (hm != 0) w = _mm512_mask_blend_epi32(hm, w, _mm512_permutex2var_epi32(p2, i, p3));
    }
    else
    {
        (void) p2; (void) p3;
    }
    return w;
}

// The state of `row` at shift row_shift - delta from row's word gather, in bits 0..15 (high =
// false) or 16..31 (high = true) of each column's dword, the other half garbage. The first word
// only reaches the kept half where a column's shift exceeds 16
template <int bits, bool hb, int row, int delta, bool high>
M1_TARGET_BW
M1_ALWAYS_INLINE __m512i dword_half_state(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    constexpr auto range = pair_shift_range<bits, hb, row, delta>();
    const __m512i b = dword_gather_word<bits, hb, row, true>(p0, p1, p2, p3);
    __m512i v;
    if constexpr (!high)
        v = pair_shift<bits, hb, row, delta, 0, false>(b);
    else if constexpr (range.first >= 16)
        v = pair_shift<bits, hb, row, delta, 2, false>(b);
    else if constexpr (range.second <= 16)
        v = pair_shift<bits, hb, row, delta, 3, true>(b);
    else
        v = pair_shift<bits, hb, row, delta, 3, true>(pair_shift<bits, hb, row, delta, 2, false>(b));
    if constexpr (range.second > 16)
    {
        const __m512i a = dword_gather_word<bits, hb, row, false>(p0, p1, p2, p3);
        v = _mm512_or_si512(v, pair_shift<bits, hb, row, delta, high ? 4 : 1, true>(a));
    }
    return v;
}

struct BwPairConsts
{
    __m512i c1, c2, one8;
};

// Row pair P's bytesums, one per i16 lane (low: row 2P, high: row 2P+1). One word gather serves
// both rows where the odd row fits the even row's shift headroom (word_pair_ok). The 32-bit
// product's low half is lo16(s * c1), its high half hi16(s * c1) + lo16(s * c2)
template <int bits, bool hb, int P>
M1_TARGET_BW
M1_ALWAYS_INLINE __m512i bw_pair_sums(__m512i p0, __m512i p1, __m512i p2, __m512i p3, const BwPairConsts& C)
{
    constexpr int R = 2 * P;
    constexpr bool shared = word_pair_ok<bits, hb, R>();
    const __m512i lo = dword_half_state<bits, hb, R, 0, false>(p0, p1, p2, p3);
    const __m512i hi = dword_half_state<bits, hb, shared ? R : R + 1, shared ? pair_delta(bits, hb) : 0, true>(
        p0, p1, p2, p3);
    const __m512i st = _mm512_mask_blend_epi16(0xAAAAAAAAu, lo, hi);
    const __m512i hl = _mm512_mullo_epi16(st, C.c1);
    const __m512i hh = _mm512_add_epi16(_mm512_mulhi_epu16(st, C.c1), _mm512_mullo_epi16(st, C.c2));
    return _mm512_add_epi16(_mm512_maddubs_epi16(hl, C.one8), _mm512_maddubs_epi16(hh, C.one8));
}

// px: this tile's 8 pairs of the first token row, rows kh apart
template <int bits, bool hb, int rows, int band, int P>
M1_TARGET_BW
M1_ALWAYS_INLINE void bw_pair_rows
(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3, int b, const int32_t* px, int kh,
    __m512i (&acc)[band][MAX_M], const BwPairConsts& C
)
{
    if constexpr (P < 8)
    {
        const __m512i s = bw_pair_sums<bits, hb, P>(p0, p1, p2, p3, C);
        for (int i = 0; i < rows; ++i)
            acc[b][i] = _mm512_add_epi32(acc[b][i], _mm512_madd_epi16(s,
                _mm512_set1_epi32(px[static_cast<size_t>(i) * kh + P])));
        bw_pair_rows<bits, hb, rows, band, P + 1>(p0, p1, p2, p3, b, px, kh, acc, C);
    }
}

template <int bits, bool hb, int rows, int band>
M1_TARGET_BW
void bw_pair_band(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0)
{
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    const int kh = mat.k / 2;
    constexpr int packed_size = tile_u16(bits, hb);
    constexpr int words32 = tile_words32(bits, hb);
    constexpr auto ld_mask = [](int n) -> __mmask16
    {
        return n >= 16 ? 0xffffu : (n <= 0 ? 0x0000u : static_cast<__mmask16>((1u << n) - 1u));
    };
    constexpr __mmask16 mask0 = ld_mask(words32 - 0);
    constexpr __mmask16 mask1 = ld_mask(words32 - 16);
    constexpr __mmask16 mask2 = ld_mask(words32 - 32);
    constexpr __mmask16 mask3 = ld_mask(words32 - 48);
    const BwPairConsts C {
        _mm512_set1_epi16(static_cast<short>(MUL1_MULT & 0xffff)),
        _mm512_set1_epi16(static_cast<short>(MUL1_MULT >> 16)),
        _mm512_set1_epi8(1)
    };

    __m512i acc[band][MAX_M];
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
            acc[b][i] = _mm512_setzero_si512();

    // Layout and prefetch as in bw_band
    const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
    const size_t pf_step = mat.swz ? static_cast<size_t>(8) * packed_size : row_stride;
    const uint16_t* packed_row = mat.trellis + static_cast<size_t>(n0) * packed_size;
    for (int tile_k = 0; tile_k < tiles_k; ++tile_k, packed_row += row_stride)
    {
        const int32_t* px = in.splat_pair + tile_k * 8;
        for (int b = 0; b < band; ++b)
        {
            const uint16_t* packed = mat.swz
                ? mat.trellis + (static_cast<size_t>(n0 / 8) * tiles_k * 8
                                 + static_cast<size_t>(tile_k) * 8 + (n0 % 8) + b) * packed_size
                : packed_row + b * packed_size;
            if (mat.swz && band == 8)
            {
                _mm_prefetch(reinterpret_cast<const char*>(packed + pf_step), _MM_HINT_T1);
            }
            else
            {
                constexpr int pf_lines = (packed_size * 2 + 63) / 64;
                constexpr int pf_dist = (bits == 6) ? 2 : 4;
                const char* pf = reinterpret_cast<const char*>(packed + pf_step * pf_dist);
                for (int l = 0; l < pf_lines; ++l)
                    _mm_prefetch(pf + l * 64, _MM_HINT_T0);
            }
            const uint32_t* pw = reinterpret_cast<const uint32_t*>(packed);
            const __m512i p0 = _mm512_maskz_loadu_epi32(mask0, pw);
            const __m512i p1 = _mm512_maskz_loadu_epi32(mask1, pw + 16);
            const __m512i p2 = mask2 ? _mm512_maskz_loadu_epi32(mask2, pw + 32) : _mm512_setzero_si512();
            const __m512i p3 = mask3 ? _mm512_maskz_loadu_epi32(mask3, pw + 48) : _mm512_setzero_si512();
            bw_pair_rows<bits, hb, rows, band, 0>(p0, p1, p2, p3, b, px, kh, acc, C);
        }
    }
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
        {
            const float scale = mul1_k_inv() * in.q[i];
            const __m512 corr = _mm512_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
            const __m512 out = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[b][i]), _mm512_set1_ps(scale), corr);
            _mm512_storeu_ps(tout + static_cast<size_t>(i) * mat.n + (n0 + b) * 16, out);
        }
}

// Rows the paired kernel takes: from three rows at every rate (the per-token accumulate then
// dominates), and every row count at K1/K2, where most row pairs share one word gather
constexpr bool bw_pair_wins(int bits, bool hb, int rows) { return rows >= 3 || (!hb && bits <= 2); }

template <int bits, bool hb, int rows>
M1_TARGET_BW
void bw_pair_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1)
{
    // Same band widths as bw_tiles
    const int max_band = mat.swz ? (rows == 1 ? 8 : rows <= 3 ? 4 : 2)
                                 : (rows == 1 ? 8 : (12 / rows < 8 ? 12 / rows : 8));
    int n0 = tn0;
    while (n0 < tn1)
    {
        const int band = std::min(tn1 - n0, max_band);
        switch (band)
        {
            case 1: bw_pair_band<bits, hb, rows, 1>(mat, in, tout, n0); break;
            case 2: bw_pair_band<bits, hb, rows, 2>(mat, in, tout, n0); break;
            case 3: bw_pair_band<bits, hb, rows, 3>(mat, in, tout, n0); break;
            case 4: bw_pair_band<bits, hb, rows, 4>(mat, in, tout, n0); break;
            case 5: bw_pair_band<bits, hb, rows, 5>(mat, in, tout, n0); break;
            case 6: bw_pair_band<bits, hb, rows, 6>(mat, in, tout, n0); break;
            case 7: bw_pair_band<bits, hb, rows, 7>(mat, in, tout, n0); break;
            default: bw_pair_band<bits, hb, rows, 8>(mat, in, tout, n0); break;
        }
        n0 += band;
    }
}

// Per-row bw_tiles, or bw_pair_tiles where it wins (the caller checked splat_pair)
template <int bits, bool hb, int rows>
void bw_tiles_any(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1)
{
    if constexpr (bw_pair_wins(bits, hb, rows))
    {
        if (in.splat_pair) { bw_pair_tiles<bits, hb, rows>(mat, in, tout, tn0, tn1); return; }
    }
    bw_tiles<bits, hb, rows>(mat, in, tout, tn0, tn1);
}

} // namespace

void run_tiles_bw(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1)
{
    if (mat.hb)
    {
        switch (mat.bits * 4 + m - 1)
        {
            case 1 * 4 + 0: bw_tiles_any<1, true, 1>(mat, in, tout, tn0, tn1); return;
            case 1 * 4 + 1: bw_tiles_any<1, true, 2>(mat, in, tout, tn0, tn1); return;
            case 1 * 4 + 2: bw_tiles_any<1, true, 3>(mat, in, tout, tn0, tn1); return;
            case 1 * 4 + 3: bw_tiles_any<1, true, 4>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 0: bw_tiles_any<2, true, 1>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 1: bw_tiles_any<2, true, 2>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 2: bw_tiles_any<2, true, 3>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 3: bw_tiles_any<2, true, 4>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 0: bw_tiles_any<3, true, 1>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 1: bw_tiles_any<3, true, 2>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 2: bw_tiles_any<3, true, 3>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 3: bw_tiles_any<3, true, 4>(mat, in, tout, tn0, tn1); return;
        }
        return;
    }
    switch (mat.bits * 4 + m - 1)
    {
        case 1 * 4 + 0: bw_tiles_any<1, false, 1>(mat, in, tout, tn0, tn1); return;
        case 1 * 4 + 1: bw_tiles_any<1, false, 2>(mat, in, tout, tn0, tn1); return;
        case 1 * 4 + 2: bw_tiles_any<1, false, 3>(mat, in, tout, tn0, tn1); return;
        case 1 * 4 + 3: bw_tiles_any<1, false, 4>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 0: bw_tiles_any<2, false, 1>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 1: bw_tiles_any<2, false, 2>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 2: bw_tiles_any<2, false, 3>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 3: bw_tiles_any<2, false, 4>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 0: bw_tiles_any<3, false, 1>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 1: bw_tiles_any<3, false, 2>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 2: bw_tiles_any<3, false, 3>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 3: bw_tiles_any<3, false, 4>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 0: bw_tiles_any<4, false, 1>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 1: bw_tiles_any<4, false, 2>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 2: bw_tiles_any<4, false, 3>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 3: bw_tiles_any<4, false, 4>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 0: bw_tiles_any<5, false, 1>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 1: bw_tiles_any<5, false, 2>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 2: bw_tiles_any<5, false, 3>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 3: bw_tiles_any<5, false, 4>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 0: bw_tiles_any<6, false, 1>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 1: bw_tiles_any<6, false, 2>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 2: bw_tiles_any<6, false, 3>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 3: bw_tiles_any<6, false, 4>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 0: bw_tiles_any<7, false, 1>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 1: bw_tiles_any<7, false, 2>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 2: bw_tiles_any<7, false, 3>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 3: bw_tiles_any<7, false, 4>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 0: bw_tiles_any<8, false, 1>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 1: bw_tiles_any<8, false, 2>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 2: bw_tiles_any<8, false, 3>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 3: bw_tiles_any<8, false, 4>(mat, in, tout, tn0, tn1); return;
    }
}

} // namespace exl3_moe_cpu

#endif
