#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_avx2_planar.h"

namespace exl3_moe_cpu {

namespace {

template <int bits, bool hb, int Rows, bool HasPair = true, int P = 0>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_native_pair_accum(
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
            acc[i][0] = _mm256_add_epi32(acc[i][0], _mm256_madd_epi16(s0, xs));
            acc[i][1] = _mm256_add_epi32(acc[i][1], _mm256_madd_epi16(s1, xs));
        }
        avx2_native_pair_accum<bits, hb, Rows, HasPair, P + 1>(preg, px_tile, px_stride, acc, C);
    }
}

// -------------------------------------------------------------------------------------------
//   Native (unswizzled) AVX2 kernel: shared gather + 16-bit paired multiply + split-K
// -------------------------------------------------------------------------------------------

template <int bits, bool hb, int Rows, bool HasPair = true>
M1_TARGET_AVX2
void avx2_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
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
            avx2_native_pair_accum<bits, hb, Rows, HasPair>(preg, px_tile, px_stride, acc, C);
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
    (void) m;
}

template <int bits, bool hb, int Rows, bool HasPair = true, int P = 0>
M1_TARGET_AVX2
M1_ALWAYS_INLINE void avx2_planar_pair_accum(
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
            acc[i][0] = _mm256_add_epi32(acc[i][0], _mm256_madd_epi16(s0, xs));
            acc[i][1] = _mm256_add_epi32(acc[i][1], _mm256_madd_epi16(s1, xs));
        }
        avx2_planar_pair_accum<bits, hb, Rows, HasPair, P + 1>(preg, px_tile, px_stride, acc, C);
    }
}

// -------------------------------------------------------------------------------------------
//   AVX2 swizzle: band-2 kernel over the group-2 + planar layout (shared single-funnel gather)
// -------------------------------------------------------------------------------------------

template <int bits, int Rows, bool hb = false, bool HasPair = true>
M1_TARGET_AVX2
void avx2_swz2_pair(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1,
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
    // Dual-column pass keeps accA + accB + C + preg within 16 YMMs only for Rows == 1 or
    // low-bitrate Rows == 2; higher bitrates / Rows >= 3 use a single-column pass to avoid spilling.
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
                avx2_planar_pair_accum<bits, hb, Rows, HasPair>(preg, px_tile, px_stride, accA, C);
                avx2_load_planar<bits, hb>(pB, preg);
                avx2_planar_pair_accum<bits, hb, Rows, HasPair>(preg, px_tile, px_stride, accB, C);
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
                    avx2_planar_pair_accum<bits, hb, Rows, HasPair>(preg, px_tile, px_stride, acc, C);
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

} // namespace

M1_TARGET_AVX2
void finish_partials_avx2(const int32_t* raw, int parts, const PreparedIn& in, float* tout, int n, int n_base)
{
    for (int i = 0; i < in.rows; ++i)
    {
        const float scale = mul1_k_inv() * in.q[i];
        const __m256 vscale = _mm256_set1_ps(scale);
        const __m256 corr = _mm256_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
        for (int col = 0; col < 128; col += 8)
        {
            __m256i acc = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw + i * 128 + col));
            for (int part = 1; part < parts; ++part)
                acc = _mm256_add_epi32(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(raw + part * 256 + i * 128 + col)));
            const __m256 out = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), vscale, corr);
            _mm256_storeu_ps(tout + static_cast<size_t>(i) * n + n_base * 16 + col, out);
        }
    }
}

void run_tiles_avx2(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
                    const KSlice* ks)
{
    if (mat.swz)
    {
        if (in.splat_pair)
        {
            if (mat.hb)
            {
                #define AVX2_HB_SWZ2_ROWS(B) \
                    switch (m) { \
                        case 1: avx2_swz2_pair<B, 1, true, true>(mat, in, tout, tn0, tn1, ks); return; \
                        case 2: avx2_swz2_pair<B, 2, true, true>(mat, in, tout, tn0, tn1, ks); return; \
                        case 3: avx2_swz2_pair<B, 3, true, true>(mat, in, tout, tn0, tn1, ks); return; \
                        default: avx2_swz2_pair<B, 4, true, true>(mat, in, tout, tn0, tn1, ks); return; }
                switch (mat.bits)
                {
                    case 1: AVX2_HB_SWZ2_ROWS(1)
                    case 2: AVX2_HB_SWZ2_ROWS(2)
                    default: AVX2_HB_SWZ2_ROWS(3)
                }
                #undef AVX2_HB_SWZ2_ROWS
            }
            #define AVX2_SWZ2P_ROWS(B) \
                switch (m) { \
                    case 1: avx2_swz2_pair<B, 1, false, true>(mat, in, tout, tn0, tn1, ks); return; \
                    case 2: avx2_swz2_pair<B, 2, false, true>(mat, in, tout, tn0, tn1, ks); return; \
                    case 3: avx2_swz2_pair<B, 3, false, true>(mat, in, tout, tn0, tn1, ks); return; \
                    default: avx2_swz2_pair<B, 4, false, true>(mat, in, tout, tn0, tn1, ks); return; }
            switch (mat.bits)
            {
                case 1: AVX2_SWZ2P_ROWS(1)
                case 2: AVX2_SWZ2P_ROWS(2)
                case 3: AVX2_SWZ2P_ROWS(3)
                case 4: AVX2_SWZ2P_ROWS(4)
                case 5: AVX2_SWZ2P_ROWS(5)
                case 6: AVX2_SWZ2P_ROWS(6)
                case 7: AVX2_SWZ2P_ROWS(7)
                default: AVX2_SWZ2P_ROWS(8)
            }
            #undef AVX2_SWZ2P_ROWS
        }
        // splat_pair == nullptr fallback: pack pairs on the fly from splat_dup (still branch-free).
        if (mat.hb)
        {
            #define AVX2_HB_SWZ2_DUP(B) \
                switch (m) { \
                    case 1: avx2_swz2_pair<B, 1, true, false>(mat, in, tout, tn0, tn1, ks); return; \
                    case 2: avx2_swz2_pair<B, 2, true, false>(mat, in, tout, tn0, tn1, ks); return; \
                    case 3: avx2_swz2_pair<B, 3, true, false>(mat, in, tout, tn0, tn1, ks); return; \
                    default: avx2_swz2_pair<B, 4, true, false>(mat, in, tout, tn0, tn1, ks); return; }
            switch (mat.bits)
            {
                case 1: AVX2_HB_SWZ2_DUP(1)
                case 2: AVX2_HB_SWZ2_DUP(2)
                default: AVX2_HB_SWZ2_DUP(3)
            }
            #undef AVX2_HB_SWZ2_DUP
        }
        #define AVX2_SWZ2_DUP(B) \
            switch (m) { \
                case 1: avx2_swz2_pair<B, 1, false, false>(mat, in, tout, tn0, tn1, ks); return; \
                case 2: avx2_swz2_pair<B, 2, false, false>(mat, in, tout, tn0, tn1, ks); return; \
                case 3: avx2_swz2_pair<B, 3, false, false>(mat, in, tout, tn0, tn1, ks); return; \
                default: avx2_swz2_pair<B, 4, false, false>(mat, in, tout, tn0, tn1, ks); return; }
        switch (mat.bits)
        {
            case 1: AVX2_SWZ2_DUP(1)
            case 2: AVX2_SWZ2_DUP(2)
            case 3: AVX2_SWZ2_DUP(3)
            case 4: AVX2_SWZ2_DUP(4)
            case 5: AVX2_SWZ2_DUP(5)
            case 6: AVX2_SWZ2_DUP(6)
            case 7: AVX2_SWZ2_DUP(7)
            default: AVX2_SWZ2_DUP(8)
        }
        #undef AVX2_SWZ2_DUP
    }
    if (mat.hb)
    {
        if (in.splat_pair)
        {
            #define AVX2_HB_ROWS(B) \
                switch (m) { \
                    case 1: avx2_tiles<B, true, 1, true>(mat, in, tout, m, tn0, tn1, ks); return; \
                    case 2: avx2_tiles<B, true, 2, true>(mat, in, tout, m, tn0, tn1, ks); return; \
                    case 3: avx2_tiles<B, true, 3, true>(mat, in, tout, m, tn0, tn1, ks); return; \
                    default: avx2_tiles<B, true, 4, true>(mat, in, tout, m, tn0, tn1, ks); return; }
            switch (mat.bits)
            {
                case 1: AVX2_HB_ROWS(1)
                case 2: AVX2_HB_ROWS(2)
                default: AVX2_HB_ROWS(3)
            }
            #undef AVX2_HB_ROWS
        }
        #define AVX2_HB_ROWS_DUP(B) \
            switch (m) { \
                case 1: avx2_tiles<B, true, 1, false>(mat, in, tout, m, tn0, tn1, ks); return; \
                case 2: avx2_tiles<B, true, 2, false>(mat, in, tout, m, tn0, tn1, ks); return; \
                case 3: avx2_tiles<B, true, 3, false>(mat, in, tout, m, tn0, tn1, ks); return; \
                default: avx2_tiles<B, true, 4, false>(mat, in, tout, m, tn0, tn1, ks); return; }
        switch (mat.bits)
        {
            case 1: AVX2_HB_ROWS_DUP(1)
            case 2: AVX2_HB_ROWS_DUP(2)
            default: AVX2_HB_ROWS_DUP(3)
        }
        #undef AVX2_HB_ROWS_DUP
        return;
    }
    if (in.splat_pair)
    {
        #define AVX2_INT_ROWS(B) \
            switch (m) { \
                case 1: avx2_tiles<B, false, 1, true>(mat, in, tout, m, tn0, tn1, ks); return; \
                case 2: avx2_tiles<B, false, 2, true>(mat, in, tout, m, tn0, tn1, ks); return; \
                case 3: avx2_tiles<B, false, 3, true>(mat, in, tout, m, tn0, tn1, ks); return; \
                default: avx2_tiles<B, false, 4, true>(mat, in, tout, m, tn0, tn1, ks); return; }
        switch (mat.bits)
        {
            case 1: AVX2_INT_ROWS(1)
            case 2: AVX2_INT_ROWS(2)
            case 3: AVX2_INT_ROWS(3)
            case 4: AVX2_INT_ROWS(4)
            case 5: AVX2_INT_ROWS(5)
            case 6: AVX2_INT_ROWS(6)
            case 7: AVX2_INT_ROWS(7)
            default: AVX2_INT_ROWS(8)
        }
        #undef AVX2_INT_ROWS
    }
    #define AVX2_INT_ROWS_DUP(B) \
        switch (m) { \
            case 1: avx2_tiles<B, false, 1, false>(mat, in, tout, m, tn0, tn1, ks); return; \
            case 2: avx2_tiles<B, false, 2, false>(mat, in, tout, m, tn0, tn1, ks); return; \
            case 3: avx2_tiles<B, false, 3, false>(mat, in, tout, m, tn0, tn1, ks); return; \
            default: avx2_tiles<B, false, 4, false>(mat, in, tout, m, tn0, tn1, ks); return; }
    switch (mat.bits)
    {
        case 1: AVX2_INT_ROWS_DUP(1)
        case 2: AVX2_INT_ROWS_DUP(2)
        case 3: AVX2_INT_ROWS_DUP(3)
        case 4: AVX2_INT_ROWS_DUP(4)
        case 5: AVX2_INT_ROWS_DUP(5)
        case 6: AVX2_INT_ROWS_DUP(6)
        case 7: AVX2_INT_ROWS_DUP(7)
        default: AVX2_INT_ROWS_DUP(8)
    }
    #undef AVX2_INT_ROWS_DUP
}

} // namespace exl3_moe_cpu

#endif
