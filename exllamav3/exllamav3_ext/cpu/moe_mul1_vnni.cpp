#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_avx512_dword.h"

namespace exl3_moe_cpu {

namespace {

// -------------------------------------------------------------------------------------------
//   AVX-512 VNNI banded kernel
// -------------------------------------------------------------------------------------------

// Word-level row pairing (dword_pair_wins): AVX-512's 32 registers absorb the extra live values;
// on the dword path it only pays where the saved permutes beat the unchanged shift-merge epilogue:
// measured +7% K1/K2, +6% K5, -2..-5% K4/K6/K7 (7960X). Even the gated-off pair-step body costs
// ~2% on K4 (deferred dpbusd changes the dependency chains), so non-winning K keep the original
// row-by-row body verbatim.
template <int bits, bool hb, int rows, int band, int R>
M1_TARGET_VNNI
inline void vnni_band_rows
(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3, int b, const int32_t* splat, int k,
    __m512i (&acc)[band][MAX_M]
)
{
    if constexpr (dword_pair_wins<bits, hb>())
    {
        if constexpr (R < 16) {
            const __m512i mult = _mm512_set1_epi32(static_cast<int32_t>(MUL1_MULT));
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
            const __m512i prod0 = _mm512_mullo_epi32(code0, mult);
            const __m512i prod1 = _mm512_mullo_epi32(code1, mult);
            for (int i = 0; i < rows; ++i)
            {
                acc[b][i] = _mm512_dpbusd_epi32(acc[b][i], prod0,
                    _mm512_set1_epi32(splat[static_cast<size_t>(i) * k + R]));
                acc[b][i] = _mm512_dpbusd_epi32(acc[b][i], prod1,
                    _mm512_set1_epi32(splat[static_cast<size_t>(i) * k + R + 1]));
            }
            vnni_band_rows<bits, hb, rows, band, R + 2>(p0, p1, p2, p3, b, splat, k, acc);
        }
    }
    else
    {
        if constexpr (R < 16) {
            const __m512i code = extract_row<bits, hb, R>(p0, p1, p2, p3);
            const __m512i prod = _mm512_mullo_epi32(code, _mm512_set1_epi32(static_cast<int32_t>(MUL1_MULT)));
            for (int i = 0; i < rows; ++i)
                acc[b][i] = _mm512_dpbusd_epi32(acc[b][i], prod,
                    _mm512_set1_epi32(splat[static_cast<size_t>(i) * k + R]));
            vnni_band_rows<bits, hb, rows, band, R + 1>(p0, p1, p2, p3, b, splat, k, acc);
        }
    }
}

template <int bits, bool hb, int rows, int band>
M1_TARGET_VNNI
void vnni_band(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0)
{
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    constexpr int words32 = tile_words32(bits, hb);
    // The remaining-word count is computed at the call sites: MSVC rejects reading even a
    // constexpr local inside a capture-less lambda (C3493), unlike GCC/clang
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

    // Swizzled (band-contiguous) trellis layout: tile (kt, nt) lives at group nt/8, then kt,
    // then member nt%8, so a band's k-stream is (near-)sequential instead of packed_size-sized
    // runs strided by the full row. Requires band-aligned tile ranges (divisors of 8 within one
    // group; enforced by the band tables in *_tiles and the group-aligned splits in
    // forward_phase). Prefetch step differs accordingly.
    const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
    const size_t pf_step = mat.swz ? static_cast<size_t>(8) * packed_size : row_stride;
    const uint16_t* packed_row = mat.trellis + static_cast<size_t>(n0) * packed_size;
    for (int tile_k = 0; tile_k < tiles_k; ++tile_k, packed_row += row_stride)
    {
        const int32_t* splat = in.splat32 + tile_k * 16;
        for (int b = 0; b < band; ++b)
        {
            const uint16_t* packed = mat.swz
                ? mat.trellis + (static_cast<size_t>(n0 / 8) * tiles_k * 8
                                 + static_cast<size_t>(tile_k) * 8 + (n0 % 8) + b) * packed_size
                : packed_row + b * packed_size;
            if (mat.swz && band == 8)
            {
                // Whole-group band on the swizzled layout: the k-stream is sequential, one line
                // one step ahead is enough and the HW prefetcher follows the run (wider/farther
                // measured neutral on K4, 7960X)
                _mm_prefetch(reinterpret_cast<const char*>(packed + pf_step), _MM_HINT_T1);
            }
            else
            {
                // Strided stream: the native layout (K8, or VNNI-only CPUs where nothing is
                // swizzled) strides row_stride per step, and a partial-group band on the
                // swizzled layout (rows 3-4 at band 4) reads half a group then skips half; both
                // outrun the HW prefetcher, so touch every line of the tile row a few steps
                // ahead, as the AVX2 tier does (PR #331). +11% decode on K8 (7960X, four
                // order-alternated pairs, 60.9 -> 67.9 tok/s), prefill unchanged; bits == 6 keeps
                // the shorter distance that tier found necessary for its 96-byte rows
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
            vnni_band_rows<bits, hb, rows, band, 0>(p0, p1, p2, p3, b, splat, mat.k, acc);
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
M1_TARGET_VNNI
void vnni_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1)
{
    // m = 1 supports band widths up to 16 (16 zmm accumulators). Measured on the 7960X: 16 is
    // not better than 8 for decode-shape jobs (medians 1.01 vs 0.98 ms, interleaved A/B) -- the
    // prefetcher already covers 8-tile bursts and the extra accumulators cost load-scheduling
    // registers -- so 8 is fixed
    constexpr int band_cap = 8;

    // Swizzled layout requires bands that are divisors of 8 (whole or partial groups); the
    // VBMI tier widens these (see vbmi_tiles) but the dword scheme's extra live temporaries
    // don't leave the register headroom for that here
    const int max_band = mat.swz ? (rows == 1 ? 8 : rows <= 3 ? 4 : 2)
                                 : (rows == 1 ? band_cap : (12 / rows < 8 ? 12 / rows : 8));
    int n0 = tn0;
    while (n0 < tn1)
    {
        const int band = std::min(tn1 - n0, max_band);
        switch (band)
        {
            case 1: vnni_band<bits, hb, rows, 1>(mat, in, tout, n0); break;
            case 2: vnni_band<bits, hb, rows, 2>(mat, in, tout, n0); break;
            case 3: vnni_band<bits, hb, rows, 3>(mat, in, tout, n0); break;
            case 4: vnni_band<bits, hb, rows, 4>(mat, in, tout, n0); break;
            case 5: vnni_band<bits, hb, rows, 5>(mat, in, tout, n0); break;
            case 6: vnni_band<bits, hb, rows, 6>(mat, in, tout, n0); break;
            case 7: vnni_band<bits, hb, rows, 7>(mat, in, tout, n0); break;
            case 8: vnni_band<bits, hb, rows, 8>(mat, in, tout, n0); break;
            default:
                if constexpr (rows == 1)
                {
                    switch (band)
                    {
                        case 9: vnni_band<bits, hb, 1, 9>(mat, in, tout, n0); break;
                        case 10: vnni_band<bits, hb, 1, 10>(mat, in, tout, n0); break;
                        case 11: vnni_band<bits, hb, 1, 11>(mat, in, tout, n0); break;
                        case 12: vnni_band<bits, hb, 1, 12>(mat, in, tout, n0); break;
                        case 13: vnni_band<bits, hb, 1, 13>(mat, in, tout, n0); break;
                        case 14: vnni_band<bits, hb, 1, 14>(mat, in, tout, n0); break;
                        case 15: vnni_band<bits, hb, 1, 15>(mat, in, tout, n0); break;
                        default: vnni_band<bits, hb, 1, 16>(mat, in, tout, n0); break;
                    }
                }
                break;
        }
        n0 += band;
    }
}

} // namespace

void run_tiles_vnni(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1)
{
    if (mat.hb)
    {
        switch (mat.bits * 4 + m - 1)
        {
            case 1 * 4 + 0: vnni_tiles<1, true, 1>(mat, in, tout, tn0, tn1); return;
            case 1 * 4 + 1: vnni_tiles<1, true, 2>(mat, in, tout, tn0, tn1); return;
            case 1 * 4 + 2: vnni_tiles<1, true, 3>(mat, in, tout, tn0, tn1); return;
            case 1 * 4 + 3: vnni_tiles<1, true, 4>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 0: vnni_tiles<2, true, 1>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 1: vnni_tiles<2, true, 2>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 2: vnni_tiles<2, true, 3>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 3: vnni_tiles<2, true, 4>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 0: vnni_tiles<3, true, 1>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 1: vnni_tiles<3, true, 2>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 2: vnni_tiles<3, true, 3>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 3: vnni_tiles<3, true, 4>(mat, in, tout, tn0, tn1); return;
        }
        return;
    }
    switch (mat.bits * 4 + m - 1)
    {
        case 1 * 4 + 0: vnni_tiles<1, false, 1>(mat, in, tout, tn0, tn1); return;
        case 1 * 4 + 1: vnni_tiles<1, false, 2>(mat, in, tout, tn0, tn1); return;
        case 1 * 4 + 2: vnni_tiles<1, false, 3>(mat, in, tout, tn0, tn1); return;
        case 1 * 4 + 3: vnni_tiles<1, false, 4>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 0: vnni_tiles<2, false, 1>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 1: vnni_tiles<2, false, 2>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 2: vnni_tiles<2, false, 3>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 3: vnni_tiles<2, false, 4>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 0: vnni_tiles<3, false, 1>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 1: vnni_tiles<3, false, 2>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 2: vnni_tiles<3, false, 3>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 3: vnni_tiles<3, false, 4>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 0: vnni_tiles<4, false, 1>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 1: vnni_tiles<4, false, 2>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 2: vnni_tiles<4, false, 3>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 3: vnni_tiles<4, false, 4>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 0: vnni_tiles<5, false, 1>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 1: vnni_tiles<5, false, 2>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 2: vnni_tiles<5, false, 3>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 3: vnni_tiles<5, false, 4>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 0: vnni_tiles<6, false, 1>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 1: vnni_tiles<6, false, 2>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 2: vnni_tiles<6, false, 3>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 3: vnni_tiles<6, false, 4>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 0: vnni_tiles<7, false, 1>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 1: vnni_tiles<7, false, 2>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 2: vnni_tiles<7, false, 3>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 3: vnni_tiles<7, false, 4>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 0: vnni_tiles<8, false, 1>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 1: vnni_tiles<8, false, 2>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 2: vnni_tiles<8, false, 3>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 3: vnni_tiles<8, false, 4>(mat, in, tout, tn0, tn1); return;
    }
}

} // namespace exl3_moe_cpu

#endif
