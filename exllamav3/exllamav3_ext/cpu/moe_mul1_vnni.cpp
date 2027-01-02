#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_avx512_dword.h"

namespace exl3_moe_cpu {

namespace {

// -------------------------------------------------------------------------------------------
//   AVX-512 VNNI banded kernel
// -------------------------------------------------------------------------------------------

enum class VnniKind { Unpaired, DwordPair };

// Per-(bits, hb, rows) kernel selection:
// - DwordPair replaces two 32-bit vpmulld with 16-bit vpmullw/vpmulhuw + vpmaddubsw + vpdpwssd,
//   eliminating 32-bit multiply bottlenecks across K=1,2,4,7 and multi-row (rows >= 2/3) batches.
// - Unpaired keeps fixed-step (P = 0..7) always-inlined dword extraction with broadcast barriers
//   where single-row extraction already fits the 32-bit VNNI pipeline without on-the-fly pair packing.
template <int bits, bool hb, int rows>
constexpr VnniKind vnni_select()
{
    if constexpr (!hb && (bits == 1 || bits == 2 || bits == 4 || bits == 7 || bits == 8))
        return VnniKind::DwordPair;
    else if constexpr (!hb && (bits == 3 || bits == 5 || bits == 6))
        return rows == 1 ? VnniKind::Unpaired : VnniKind::DwordPair;
    else
        return rows <= 2 ? VnniKind::Unpaired : VnniKind::DwordPair;
}

template <int bits, bool hb, int rows, int band, bool SWZ>
M1_TARGET_VNNI
void vnni_band(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0)
{
    constexpr VnniKind kind = vnni_select<bits, hb, rows>();
    constexpr bool use_pair = (kind == VnniKind::DwordPair);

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

    __m512i acc[band][rows];
#ifdef __GNUC__
    #pragma GCC unroll 8
#endif
    for (int b = 0; b < band; ++b)
    {
#ifdef __GNUC__
        #pragma GCC unroll 4
#endif
        for (int i = 0; i < rows; ++i)
            acc[b][i] = _mm512_setzero_si512();
    }

    const PairConsts C = make_pair_consts();
    (void)C;

    alignas(64) int32_t pair_tmp[use_pair ? rows * 8 : 1];

    // Swizzled (band-contiguous) trellis layout: tile (kt, nt) lives at group nt/8, then kt,
    // then member nt%8, so a band's k-stream is (near-)sequential instead of packed_size-sized
    // runs strided by the full row. Requires band-aligned tile ranges (divisors of 8 within one
    // group; enforced by the band tables in vnni_tiles and the group-aligned splits in
    // forward_phase). Prefetch step differs accordingly.
    constexpr size_t group_stride = static_cast<size_t>(8) * packed_size;
    const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
    const size_t pf_step = SWZ ? group_stride : row_stride;
    const uint16_t* base_ptr = SWZ
        ? mat.trellis + (static_cast<size_t>(n0 / 8) * tiles_k * 8 + (n0 % 8)) * packed_size
        : mat.trellis + static_cast<size_t>(n0) * packed_size;

    for (int tile_k = 0; tile_k < tiles_k; ++tile_k)
    {
        const int32_t* splat = in.splat32 + static_cast<size_t>(tile_k) * 16;
        if constexpr (use_pair)
            pack_splat_pairs(splat, mat.k, rows, pair_tmp);
        const uint16_t* kbase = SWZ
            ? base_ptr + static_cast<size_t>(tile_k) * group_stride
            : base_ptr + static_cast<size_t>(tile_k) * row_stride;

#ifdef __GNUC__
        #pragma GCC unroll 8
#endif
        for (int b = 0; b < band; ++b)
        {
            const uint16_t* packed = kbase + static_cast<size_t>(b) * packed_size;
            if constexpr (SWZ && band == 8)
            {
                // Whole-group band on the swizzled layout: the k-stream is sequential, one line
                // one step ahead is enough and the HW prefetcher follows the run
                _mm_prefetch(reinterpret_cast<const char*>(packed + group_stride), _MM_HINT_T1);
            }
            else
            {
                // Strided stream: native layout (K8) or partial-group swizzled band (rows 3-4 at
                // band 4) reads a slice then skips, outrunning the HW prefetcher, so touch every
                // line of the tile row a few steps ahead.
                constexpr int pf_lines = (packed_size * 2 + 63) / 64;
                constexpr int pf_dist = (bits == 6) ? 2 : 4;
                const char* pf = reinterpret_cast<const char*>(packed + pf_step * pf_dist);
#ifdef __GNUC__
                #pragma GCC unroll 4
#endif
                for (int l = 0; l < pf_lines; ++l)
                    _mm_prefetch(pf + l * 64, _MM_HINT_T0);
            }
            const uint32_t* pw = reinterpret_cast<const uint32_t*>(packed);
            const __m512i p0 = _mm512_maskz_loadu_epi32(mask0, pw);
            const __m512i p1 = mask1 ? _mm512_maskz_loadu_epi32(mask1, pw + 16) : _mm512_setzero_si512();
            const __m512i p2 = mask2 ? _mm512_maskz_loadu_epi32(mask2, pw + 32) : _mm512_setzero_si512();
            const __m512i p3 = mask3 ? _mm512_maskz_loadu_epi32(mask3, pw + 48) : _mm512_setzero_si512();

            if constexpr (use_pair)
                dword_pair_accum<bits, hb, rows, 0>(p0, p1, p2, p3, pair_tmp, 8, acc[b], C);
            else
                vnni_unpaired_accum<bits, hb, rows, 0>(p0, p1, p2, p3, splat, mat.k, acc[b]);
        }
    }

    for (int b = 0; b < band; ++b)
    {
        for (int i = 0; i < rows; ++i)
        {
            const float scale = mul1_k_inv() * in.q[i];
            const __m512 corr = _mm512_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
            const __m512 out = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc[b][i]), _mm512_set1_ps(scale), corr);
            _mm512_storeu_ps(tout + static_cast<size_t>(i) * mat.n + (n0 + b) * 16, out);
        }
    }
}

template <int bits, bool hb, int rows, bool SWZ>
M1_TARGET_VNNI
void vnni_band_dispatch(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0, int band)
{
    switch (band)
    {
        case 1: vnni_band<bits, hb, rows, 1, SWZ>(mat, in, tout, n0); break;
        case 2: vnni_band<bits, hb, rows, 2, SWZ>(mat, in, tout, n0); break;
        case 3: vnni_band<bits, hb, rows, 3, SWZ>(mat, in, tout, n0); break;
        case 4: vnni_band<bits, hb, rows, 4, SWZ>(mat, in, tout, n0); break;
        case 5: vnni_band<bits, hb, rows, 5, SWZ>(mat, in, tout, n0); break;
        case 6: vnni_band<bits, hb, rows, 6, SWZ>(mat, in, tout, n0); break;
        case 7: vnni_band<bits, hb, rows, 7, SWZ>(mat, in, tout, n0); break;
        default: vnni_band<bits, hb, rows, 8, SWZ>(mat, in, tout, n0); break;
    }
}

template <int bits, bool hb, int rows>
M1_TARGET_VNNI
void vnni_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1)
{
    // Keep accumulator count within the ZMM budget: band 4 for K=8 (256B tiles, native strided
    // layout) at rows <= 2 and band 2 at rows == 4 avoids 4-stream strided DRAM & stack pressure.
    const int max_band = (rows <= 2)
        ? ((bits == 8 && !hb) ? 4 : 8)
        : ((rows == 4 && ((bits == 8 && !hb) || !mat.swz)) ? 2 : 4);
    int n0 = tn0;
    while (n0 < tn1)
    {
        const int band = std::min(tn1 - n0, max_band);
        if (mat.swz)
            vnni_band_dispatch<bits, hb, rows, true>(mat, in, tout, n0, band);
        else
            vnni_band_dispatch<bits, hb, rows, false>(mat, in, tout, n0, band);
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
