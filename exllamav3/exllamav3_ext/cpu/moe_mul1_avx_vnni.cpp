#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_avx2_planar.h"

namespace exl3_moe_cpu {

#if M1_HAVE_AVX_VNNI

namespace {

// -------------------------------------------------------------------------------------------
//   256-bit VEX AVX-VNNI (Alder/Raptor/Meteor Lake, Zen 5): shared single-funnel gather +
//   16-bit paired multiply + VEX vpdpwssd on band-2 planar layout across all 11 rates
//   (K=1..8 and half-integer hb K=1.5, 2.5, 3.5). Bit-identical to avx2_swz2_pair.
// -------------------------------------------------------------------------------------------

template <int bits, bool hb, int Rows, bool HasPair = true, int P = 0>
M1_TARGET_AVX_VNNI
M1_ALWAYS_INLINE void avx_vnni_pair_accum(
    const __m256i (&preg)[avx2_planar_regs(bits, hb)],
    const int32_t* px_tile, int px_stride, __m256i (&acc)[Rows][2], const Avx2PairConsts& C)
{
    if constexpr (P < 8)
    {
        const __m256i s0 = avx2_bytesum16(avx2_pair_state_planar_pair<bits, hb, P, 0>(preg), C);
        const __m256i s1 = avx2_bytesum16(avx2_pair_state_planar_pair<bits, hb, P, 1>(preg), C);
        #pragma GCC unroll 4
        for (int i = 0; i < Rows; ++i)
        {
            const __m256i xs = avx2_load_pair_x<HasPair>(px_tile, px_stride, i, P);
#if defined(_MSC_VER) && !defined(__clang__)
            acc[i][0] = _mm256_dpwssd_avx_epi32(acc[i][0], s0, xs);
            acc[i][1] = _mm256_dpwssd_avx_epi32(acc[i][1], s1, xs);
#else
            acc[i][0] = _mm256_dpwssd_epi32(acc[i][0], s0, xs);
            acc[i][1] = _mm256_dpwssd_epi32(acc[i][1], s1, xs);
#endif
        }
        avx_vnni_pair_accum<bits, hb, Rows, HasPair, P + 1>(preg, px_tile, px_stride, acc, C);
    }
}

template <int bits, int Rows, bool hb = false, bool HasPair = true>
M1_TARGET_AVX_VNNI
void avx_vnni_swz2_pair(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1,
                        const KSlice* ks = nullptr)
{
    const int tiles_k = mat.k / 16;
    const int kt0 = ks ? ks->kt0 : 0;
    const int kt1 = ks ? ks->kt1 : tiles_k;
    constexpr int packed_size = tile_u16(bits, hb);
    const Avx2PairConsts C = avx2_make_pair_consts();
    const size_t step = static_cast<size_t>(2) * packed_size;
    const int32_t* px_src = HasPair ? in.splat_pair : in.splat_dup;
    const int px_stride = HasPair ? (mat.k / 2) : mat.k;
    const int px_tile_step = HasPair ? 8 : 16;
    constexpr bool dual_col = (Rows == 1) || (Rows == 2 && bits <= 3 && !hb);

    for (int pair = tn0; pair < tn1; pair += 2)
    {
        const uint16_t* pA0 = mat.trellis
            + static_cast<size_t>(pair >> 1) * tiles_k * 2 * packed_size
            + static_cast<size_t>(kt0) * step;
        const uint16_t* pB0 = pA0 + packed_size;
        if constexpr (dual_col)
        {
            __m256i accA[Rows][2], accB[Rows][2];
            #pragma GCC unroll 2
            for (int i = 0; i < Rows; ++i)
            {
                accA[i][0] = _mm256_setzero_si256(); accA[i][1] = _mm256_setzero_si256();
                accB[i][0] = _mm256_setzero_si256(); accB[i][1] = _mm256_setzero_si256();
            }
            const uint16_t* pA = pA0;
            const uint16_t* pB = pB0;
            for (int tile_k = kt0; tile_k < kt1; ++tile_k, pA += step, pB += step)
            {
                const int32_t* px_tile = px_src + static_cast<size_t>(tile_k) * px_tile_step;
                __m256i preg[avx2_planar_regs(bits, hb)];
                avx2_load_planar<bits, hb>(pA, preg);
                avx_vnni_pair_accum<bits, hb, Rows, HasPair>(preg, px_tile, px_stride, accA, C);
                avx2_load_planar<bits, hb>(pB, preg);
                avx_vnni_pair_accum<bits, hb, Rows, HasPair>(preg, px_tile, px_stride, accB, C);
            }
            if (ks)
            {
                #pragma GCC unroll 2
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
                #pragma GCC unroll 2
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
            // Single-column pass avoids YMM accumulator spilling; second pass hits L1/L2.
            for (int col = 0; col < 2; ++col)
            {
                __m256i acc[Rows][2];
                #pragma GCC unroll 4
                for (int i = 0; i < Rows; ++i)
                {
                    acc[i][0] = _mm256_setzero_si256();
                    acc[i][1] = _mm256_setzero_si256();
                }
                const uint16_t* p = col == 0 ? pA0 : pB0;
                for (int tile_k = kt0; tile_k < kt1; ++tile_k, p += step)
                {
                    const int32_t* px_tile = px_src + static_cast<size_t>(tile_k) * px_tile_step;
                    __m256i preg[avx2_planar_regs(bits, hb)];
                    avx2_load_planar<bits, hb>(p, preg);
                    avx_vnni_pair_accum<bits, hb, Rows, HasPair>(preg, px_tile, px_stride, acc, C);
                }
                if (ks)
                {
                    #pragma GCC unroll 4
                    for (int i = 0; i < Rows; ++i)
                    {
                        int32_t* dst = ks->raw + i * 128 + ((pair + col) - ks->n_base) * 16;
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0), acc[i][0]);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8), acc[i][1]);
                    }
                }
                else
                {
                    #pragma GCC unroll 4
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
}

template <int bits, bool hb, int Rows, bool HasPair = true, int P = 0>
M1_TARGET_AVX_VNNI
M1_ALWAYS_INLINE void avx_vnni_native_pair_accum(
    const __m256i* preg,
    const int32_t* px_tile, int px_stride, __m256i (&acc)[Rows][2], const Avx2PairConsts& C)
{
    if constexpr (P < 8)
    {
        const __m256i s0 = avx2_bytesum16(
            hb ? avx2_pair_state_hb_native<bits, 2 * P, 0>(preg)
               : avx2_pair_state_native<bits, 2 * P, 0>(preg), C);
        const __m256i s1 = avx2_bytesum16(
            hb ? avx2_pair_state_hb_native<bits, 2 * P, 1>(preg)
               : avx2_pair_state_native<bits, 2 * P, 1>(preg), C);
        #pragma GCC unroll 4
        for (int i = 0; i < Rows; ++i)
        {
            const __m256i xs = avx2_load_pair_x<HasPair>(px_tile, px_stride, i, P);
#if defined(_MSC_VER) && !defined(__clang__)
            acc[i][0] = _mm256_dpwssd_avx_epi32(acc[i][0], s0, xs);
            acc[i][1] = _mm256_dpwssd_avx_epi32(acc[i][1], s1, xs);
#else
            acc[i][0] = _mm256_dpwssd_epi32(acc[i][0], s0, xs);
            acc[i][1] = _mm256_dpwssd_epi32(acc[i][1], s1, xs);
#endif
        }
        avx_vnni_native_pair_accum<bits, hb, Rows, HasPair, P + 1>(preg, px_tile, px_stride, acc, C);
    }
}

template <int bits, bool hb, int Rows, bool HasPair = true>
M1_TARGET_AVX_VNNI
void avx_vnni_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1,
                    const KSlice* ks = nullptr)
{
    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    const int kt0 = ks ? ks->kt0 : 0;
    const int kt1 = ks ? ks->kt1 : tiles_k;
    constexpr int packed_size = tile_u16(bits, hb);
    const Avx2PairConsts C = avx2_make_pair_consts();

    constexpr int pf_lines = (packed_size * 2 + 63) / 64;
    constexpr int pf_dist = (bits == 6) ? 2 : 4;
    const int32_t* px_src = HasPair ? in.splat_pair : in.splat_dup;
    const int px_stride = HasPair ? (mat.k / 2) : mat.k;
    const int px_tile_step = HasPair ? 8 : 16;

    for (int tile_n = tn0; tile_n < tn1; ++tile_n)
    {
        __m256i acc[Rows][2];
        #pragma GCC unroll 4
        for (int i = 0; i < Rows; ++i)
        {
            acc[i][0] = _mm256_setzero_si256();
            acc[i][1] = _mm256_setzero_si256();
        }

        const uint16_t* packed = mat.trellis
            + static_cast<size_t>(tile_n) * packed_size
            + static_cast<size_t>(kt0) * tiles_n * packed_size;
        const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
        for (int tile_k = kt0; tile_k < kt1; ++tile_k, packed += row_stride)
        {
            const uint16_t* pf = packed + row_stride * pf_dist;
            for (int l = 0; l < pf_lines; ++l)
                _mm_prefetch(reinterpret_cast<const char*>(pf) + l * 64, _MM_HINT_T0);

            constexpr int nreg = avx2_native_regs(bits, hb);
            __m256i preg[nreg];
            for (int i = 0; i < nreg - 1; ++i)
                preg[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + i * 16));
            if constexpr (hb)
                preg[nreg - 1] = _mm256_zextsi128_si256(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(packed + (nreg - 1) * 16)));
            else
                preg[nreg - 1] = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(packed + (nreg - 1) * 16));
            const int32_t* px_tile = px_src + static_cast<size_t>(tile_k) * px_tile_step;
            avx_vnni_native_pair_accum<bits, hb, Rows, HasPair>(preg, px_tile, px_stride, acc, C);
        }

        if (ks)
        {
            #pragma GCC unroll 4
            for (int i = 0; i < Rows; ++i)
            {
                int32_t* dst = ks->raw + i * 128 + (tile_n - ks->n_base) * 16;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 0), acc[i][0]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 8), acc[i][1]);
            }
        }
        else
        {
            #pragma GCC unroll 4
            for (int i = 0; i < Rows; ++i)
            {
                const float scale = mul1_k_inv() * in.q[i];
                const __m256 vscale = _mm256_set1_ps(scale);
                const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
                float* out = tout + static_cast<size_t>(i) * mat.n + tile_n * 16;
                _mm256_storeu_ps(out, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][0]), vscale, corr));
                _mm256_storeu_ps(out + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[i][1]), vscale, corr));
            }
        }
    }
}

} // namespace

void run_tiles_avx_vnni(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
                        const KSlice* ks)
{
    if (mat.swz)
    {
        if (in.splat_pair)
        {
            if (mat.hb)
            {
                #define AVX_VNNI_HB_SWZ2_ROWS(B) \
                    switch (m) { \
                        case 1: avx_vnni_swz2_pair<B, 1, true, true>(mat, in, tout, tn0, tn1, ks); return; \
                        case 2: avx_vnni_swz2_pair<B, 2, true, true>(mat, in, tout, tn0, tn1, ks); return; \
                        case 3: avx_vnni_swz2_pair<B, 3, true, true>(mat, in, tout, tn0, tn1, ks); return; \
                        default: avx_vnni_swz2_pair<B, 4, true, true>(mat, in, tout, tn0, tn1, ks); return; }
                switch (mat.bits)
                {
                    case 1: AVX_VNNI_HB_SWZ2_ROWS(1)
                    case 2: AVX_VNNI_HB_SWZ2_ROWS(2)
                    default: AVX_VNNI_HB_SWZ2_ROWS(3)
                }
                #undef AVX_VNNI_HB_SWZ2_ROWS
            }
            #define AVX_VNNI_SWZ2_ROWS(B) \
                switch (m) { \
                    case 1: avx_vnni_swz2_pair<B, 1, false, true>(mat, in, tout, tn0, tn1, ks); return; \
                    case 2: avx_vnni_swz2_pair<B, 2, false, true>(mat, in, tout, tn0, tn1, ks); return; \
                    case 3: avx_vnni_swz2_pair<B, 3, false, true>(mat, in, tout, tn0, tn1, ks); return; \
                    default: avx_vnni_swz2_pair<B, 4, false, true>(mat, in, tout, tn0, tn1, ks); return; }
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
        if (mat.hb)
        {
            #define AVX_VNNI_HB_SWZ2_DUP(B) \
                switch (m) { \
                    case 1: avx_vnni_swz2_pair<B, 1, true, false>(mat, in, tout, tn0, tn1, ks); return; \
                    case 2: avx_vnni_swz2_pair<B, 2, true, false>(mat, in, tout, tn0, tn1, ks); return; \
                    case 3: avx_vnni_swz2_pair<B, 3, true, false>(mat, in, tout, tn0, tn1, ks); return; \
                    default: avx_vnni_swz2_pair<B, 4, true, false>(mat, in, tout, tn0, tn1, ks); return; }
            switch (mat.bits)
            {
                case 1: AVX_VNNI_HB_SWZ2_DUP(1)
                case 2: AVX_VNNI_HB_SWZ2_DUP(2)
                default: AVX_VNNI_HB_SWZ2_DUP(3)
            }
            #undef AVX_VNNI_HB_SWZ2_DUP
        }
        #define AVX_VNNI_SWZ2_DUP(B) \
            switch (m) { \
                case 1: avx_vnni_swz2_pair<B, 1, false, false>(mat, in, tout, tn0, tn1, ks); return; \
                case 2: avx_vnni_swz2_pair<B, 2, false, false>(mat, in, tout, tn0, tn1, ks); return; \
                case 3: avx_vnni_swz2_pair<B, 3, false, false>(mat, in, tout, tn0, tn1, ks); return; \
                default: avx_vnni_swz2_pair<B, 4, false, false>(mat, in, tout, tn0, tn1, ks); return; }
        switch (mat.bits)
        {
            case 1: AVX_VNNI_SWZ2_DUP(1)
            case 2: AVX_VNNI_SWZ2_DUP(2)
            case 3: AVX_VNNI_SWZ2_DUP(3)
            case 4: AVX_VNNI_SWZ2_DUP(4)
            case 5: AVX_VNNI_SWZ2_DUP(5)
            case 6: AVX_VNNI_SWZ2_DUP(6)
            case 7: AVX_VNNI_SWZ2_DUP(7)
            default: AVX_VNNI_SWZ2_DUP(8)
        }
        #undef AVX_VNNI_SWZ2_DUP
    }
    else
    {
        if (mat.hb)
        {
            if (in.splat_pair)
            {
                #define AVX_VNNI_HB_NAT_ROWS(B) \
                    switch (m) { \
                        case 1: avx_vnni_tiles<B, true, 1, true>(mat, in, tout, tn0, tn1, ks); return; \
                        case 2: avx_vnni_tiles<B, true, 2, true>(mat, in, tout, tn0, tn1, ks); return; \
                        case 3: avx_vnni_tiles<B, true, 3, true>(mat, in, tout, tn0, tn1, ks); return; \
                        default: avx_vnni_tiles<B, true, 4, true>(mat, in, tout, tn0, tn1, ks); return; }
                switch (mat.bits)
                {
                    case 1: AVX_VNNI_HB_NAT_ROWS(1)
                    case 2: AVX_VNNI_HB_NAT_ROWS(2)
                    default: AVX_VNNI_HB_NAT_ROWS(3)
                }
                #undef AVX_VNNI_HB_NAT_ROWS
            }
            #define AVX_VNNI_HB_NAT_DUP(B) \
                switch (m) { \
                    case 1: avx_vnni_tiles<B, true, 1, false>(mat, in, tout, tn0, tn1, ks); return; \
                    case 2: avx_vnni_tiles<B, true, 2, false>(mat, in, tout, tn0, tn1, ks); return; \
                    case 3: avx_vnni_tiles<B, true, 3, false>(mat, in, tout, tn0, tn1, ks); return; \
                    default: avx_vnni_tiles<B, true, 4, false>(mat, in, tout, tn0, tn1, ks); return; }
            switch (mat.bits)
            {
                case 1: AVX_VNNI_HB_NAT_DUP(1)
                case 2: AVX_VNNI_HB_NAT_DUP(2)
                default: AVX_VNNI_HB_NAT_DUP(3)
            }
            #undef AVX_VNNI_HB_NAT_DUP
            return;
        }
        if (in.splat_pair)
        {
            #define AVX_VNNI_NAT_ROWS(B) \
                switch (m) { \
                    case 1: avx_vnni_tiles<B, false, 1, true>(mat, in, tout, tn0, tn1, ks); return; \
                    case 2: avx_vnni_tiles<B, false, 2, true>(mat, in, tout, tn0, tn1, ks); return; \
                    case 3: avx_vnni_tiles<B, false, 3, true>(mat, in, tout, tn0, tn1, ks); return; \
                    default: avx_vnni_tiles<B, false, 4, true>(mat, in, tout, tn0, tn1, ks); return; }
            switch (mat.bits)
            {
                case 1: AVX_VNNI_NAT_ROWS(1)
                case 2: AVX_VNNI_NAT_ROWS(2)
                case 3: AVX_VNNI_NAT_ROWS(3)
                case 4: AVX_VNNI_NAT_ROWS(4)
                case 5: AVX_VNNI_NAT_ROWS(5)
                case 6: AVX_VNNI_NAT_ROWS(6)
                case 7: AVX_VNNI_NAT_ROWS(7)
                default: AVX_VNNI_NAT_ROWS(8)
            }
            #undef AVX_VNNI_NAT_ROWS
        }
        #define AVX_VNNI_NAT_DUP(B) \
            switch (m) { \
                case 1: avx_vnni_tiles<B, false, 1, false>(mat, in, tout, tn0, tn1, ks); return; \
                case 2: avx_vnni_tiles<B, false, 2, false>(mat, in, tout, tn0, tn1, ks); return; \
                case 3: avx_vnni_tiles<B, false, 3, false>(mat, in, tout, tn0, tn1, ks); return; \
                default: avx_vnni_tiles<B, false, 4, false>(mat, in, tout, tn0, tn1, ks); return; }
        switch (mat.bits)
        {
            case 1: AVX_VNNI_NAT_DUP(1)
            case 2: AVX_VNNI_NAT_DUP(2)
            case 3: AVX_VNNI_NAT_DUP(3)
            case 4: AVX_VNNI_NAT_DUP(4)
            case 5: AVX_VNNI_NAT_DUP(5)
            case 6: AVX_VNNI_NAT_DUP(6)
            case 7: AVX_VNNI_NAT_DUP(7)
            default: AVX_VNNI_NAT_DUP(8)
        }
        #undef AVX_VNNI_NAT_DUP
    }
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
