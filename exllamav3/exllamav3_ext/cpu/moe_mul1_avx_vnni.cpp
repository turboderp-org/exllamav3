#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_avx2_planar.h"

namespace exl3_moe_cpu {

#if M1_HAVE_AVX_VNNI

namespace {

// -------------------------------------------------------------------------------------------
//   256-bit VEX AVX-VNNI (Alder/Raptor/Meteor Lake, Zen 5): native vpdpbusd on band-2 planar
//   layout. Bit-identical to avx2_swz2 / avx2_swz2_pair (same exact integer dot product).
// -------------------------------------------------------------------------------------------

template <int bits, int Rows, int row = 0>
M1_TARGET_AVX_VNNI
M1_ALWAYS_INLINE void avx_vnni_rows_accum(
    const __m256i (&preg)[bits], const int32_t* splat32, int k, __m256i (&acc)[Rows][2],
    const __m256i& mult, const __m256i& mask16)
{
    if constexpr (row < 16)
    {
        const __m256i st_lo = avx2_half_state_planar<bits, row, 0, false, false>(preg);
        const __m256i st_hi = avx2_half_state_planar<bits, row, 1, false, false>(preg);
        __m256i codes_lo = st_lo;
        if constexpr (row_shift<bits, false, row>(0) != 16) codes_lo = _mm256_and_si256(st_lo, mask16);
        __m256i codes_hi = st_hi;
        if constexpr (row_shift<bits, false, row>(8) != 16) codes_hi = _mm256_and_si256(st_hi, mask16);
        const __m256i prod_lo = _mm256_mullo_epi32(codes_lo, mult);
        const __m256i prod_hi = _mm256_mullo_epi32(codes_hi, mult);
        #pragma GCC unroll 4
        for (int i = 0; i < Rows; ++i)
        {
            const __m256i xs = _mm256_set1_epi32(splat32[static_cast<size_t>(i) * k + row]);
#if defined(_MSC_VER) && !defined(__clang__)
            // MSVC requires the _avx_ intrinsic to emit VEX-encoded AVX-VNNI instead of EVEX AVX-512VL+VNNI
            acc[i][0] = _mm256_dpbusd_avx_epi32(acc[i][0], prod_lo, xs);
            acc[i][1] = _mm256_dpbusd_avx_epi32(acc[i][1], prod_hi, xs);
#else
            acc[i][0] = _mm256_dpbusd_epi32(acc[i][0], prod_lo, xs);
            acc[i][1] = _mm256_dpbusd_epi32(acc[i][1], prod_hi, xs);
#endif
        }
        avx_vnni_rows_accum<bits, Rows, row + 1>(preg, splat32, k, acc, mult, mask16);
    }
}

template <int bits, int Rows>
M1_TARGET_AVX_VNNI
void avx_vnni_swz2(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1,
                   const KSlice* ks = nullptr)
{
    const int tiles_k = mat.k / 16;
    const int kt0 = ks ? ks->kt0 : 0;
    const int kt1 = ks ? ks->kt1 : tiles_k;
    constexpr int packed_size = tile_u16(bits, false);
    const __m256i mult = _mm256_set1_epi32(static_cast<int32_t>(MUL1_MULT));
    const __m256i mask16 = _mm256_set1_epi32(0xffff);
    const size_t step = static_cast<size_t>(2) * packed_size;

    for (int pair = tn0; pair < tn1; pair += 2)
    {
        const uint16_t* pA0 = mat.trellis
            + static_cast<size_t>(pair >> 1) * tiles_k * 2 * packed_size
            + static_cast<size_t>(kt0) * step;
        const uint16_t* pB0 = pA0 + packed_size;
        if constexpr (Rows <= 2)
        {
            __m256i accA[Rows][2], accB[Rows][2];
            for (int i = 0; i < Rows; ++i)
            {
                accA[i][0] = _mm256_setzero_si256(); accA[i][1] = _mm256_setzero_si256();
                accB[i][0] = _mm256_setzero_si256(); accB[i][1] = _mm256_setzero_si256();
            }
            const uint16_t* pA = pA0;
            const uint16_t* pB = pB0;
            for (int tile_k = kt0; tile_k < kt1; ++tile_k, pA += step, pB += step)
            {
                const int32_t* sp = in.splat32 + tile_k * 16;
                __m256i preg[bits];
                avx2_load_planar<bits, false>(pA, preg);
                avx_vnni_rows_accum<bits, Rows>(preg, sp, mat.k, accA, mult, mask16);
                avx2_load_planar<bits, false>(pB, preg);
                avx_vnni_rows_accum<bits, Rows>(preg, sp, mat.k, accB, mult, mask16);
            }
            if (ks)
            {
                for (int i = 0; i < Rows; ++i)
                {
                    int32_t* dst = ks->raw + i * 128 + (pair - ks->n_base) * 16;
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0), accA[i][0]);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8), accA[i][1]);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16), accB[i][0]);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 24), accB[i][1]);
                }
            }
            else
            {
                for (int i = 0; i < Rows; ++i)
                {
                    const float scale = mul1_k_inv() * in.q[i];
                    const __m256 vscale = _mm256_set1_ps(scale);
                    const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
                    float* outA = tout + static_cast<size_t>(i) * mat.n + pair * 16;
                    float* outB = outA + 16;
                    _mm256_storeu_ps(outA, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accA[i][0]), vscale, corr));
                    _mm256_storeu_ps(outA + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accA[i][1]), vscale, corr));
                    _mm256_storeu_ps(outB, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accB[i][0]), vscale, corr));
                    _mm256_storeu_ps(outB + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(accB[i][1]), vscale, corr));
                }
            }
        }
        else
        {
            // Rows >= 3: single-column pass avoids 16-YMM accumulator spilling; second pass hits L1/L2
            for (int col = 0; col < 2; ++col)
            {
                __m256i acc[Rows][2];
                for (int i = 0; i < Rows; ++i)
                {
                    acc[i][0] = _mm256_setzero_si256();
                    acc[i][1] = _mm256_setzero_si256();
                }
                const uint16_t* p = col == 0 ? pA0 : pB0;
                for (int tile_k = kt0; tile_k < kt1; ++tile_k, p += step)
                {
                    const int32_t* sp = in.splat32 + tile_k * 16;
                    __m256i preg[bits];
                    avx2_load_planar<bits, false>(p, preg);
                    avx_vnni_rows_accum<bits, Rows>(preg, sp, mat.k, acc, mult, mask16);
                }
                for (int i = 0; i < Rows; ++i)
                {
                    const float scale = mul1_k_inv() * in.q[i];
                    const __m256 vscale = _mm256_set1_ps(scale);
                    const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
                    float* out = tout + static_cast<size_t>(i) * mat.n + (pair + col) * 16;
                    _mm256_storeu_ps(out, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][0]), vscale, corr));
                    _mm256_storeu_ps(out + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][1]), vscale, corr));
                }
            }
        }
    }
}

} // namespace

void run_tiles_avx_vnni(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
                        const KSlice* ks)
{
    if (mat.swz && !mat.hb)
    {
        #define AVX_VNNI_SWZ2_ROWS(B) \
            switch (m) { \
                case 1: avx_vnni_swz2<B, 1>(mat, in, tout, tn0, tn1, ks); return; \
                case 2: avx_vnni_swz2<B, 2>(mat, in, tout, tn0, tn1, ks); return; \
                case 3: avx_vnni_swz2<B, 3>(mat, in, tout, tn0, tn1, ks); return; \
                default: avx_vnni_swz2<B, 4>(mat, in, tout, tn0, tn1, ks); return; }
        switch (mat.bits)
        {
            case 1: AVX_VNNI_SWZ2_ROWS(1)
            case 2: AVX_VNNI_SWZ2_ROWS(2)
            case 3: AVX_VNNI_SWZ2_ROWS(3)
            case 4: AVX_VNNI_SWZ2_ROWS(4)
            case 5: AVX_VNNI_SWZ2_ROWS(5)
            case 6: AVX_VNNI_SWZ2_ROWS(6)
            case 7: AVX_VNNI_SWZ2_ROWS(7)
            default: AVX_VNNI_SWZ2_ROWS(8)
        }
        #undef AVX_VNNI_SWZ2_ROWS
    }
    // Unswizzled or fractional matrices fall back to the AVX2 kernels on the same layout rules
    run_tiles_avx2(mat, in, tout, m, tn0, tn1, ks);
}

#else

void run_tiles_avx_vnni(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
                        const KSlice* ks)
{
    run_tiles_avx2(mat, in, tout, m, tn0, tn1, ks);
}

#endif // M1_HAVE_AVX_VNNI

} // namespace exl3_moe_cpu

#endif
