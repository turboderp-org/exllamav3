#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_avx512_dword.h"

namespace exl3_moe_cpu {

namespace {

// -------------------------------------------------------------------------------------------
//   AVX-512 VBMI banded kernel
//
//   Replaces the dword extraction's two 32-bit cross permutes + shift-merge with a single
//   byte-level permute (vpermb / vpermt2b): the 3 bytes covering each column's 16-bit state
//   are gathered directly into the dword lane, then one (even K) or two blended (odd K)
//   sub-byte right-shifts + mask produce the same codes bit-exactly.
//
//   Layout facts this relies on (from make_tc_perm; validated bit-exact against the dword
//   scheme for K1-8 x m1-4 in benchmarks/moe_mul1_bench):
//   - within a half-row (cols 0-7 / 8-15) the inverse-permutation index steps by 32 per
//     column, so bit offsets step by 32*bits and shift % 8 is uniform per half-row at every K
//   - the two half-rows differ by 4*bits bits: same shift % 8 for even K, +/-4 for odd K
//     (half-integer rates: 16 * (2 * bits + 1) per column, still a multiple of 8; the rows of a
//     pair differ by bits + 1)
//   - rows (2p, 2p+1) differ by exactly `bits` bits, so when shift % 8 >= bits for every
//     column of the even row, one gather serves both rows ("byte pairing": K1/K2/K4 all 8
//     pairs, K3/K6 rows 8-15 only, K5/K7/K8 never)
// -------------------------------------------------------------------------------------------

// For each column, byte indices (into the tile's 32*bits packed bytes) of the 3 bytes covering
// bits [shift, shift+16) of the (w0:w1) combined word window; 4th lane byte unused (index 0,
// never observed: shift%8 + 16 <= 23 keeps the value inside the low 3 bytes)
template <int bits, bool hb, int row>
constexpr std::array<uint8_t, 64> make_row_byte_indices()
{
    std::array<uint8_t, 64> idx{};
    const auto inv = make_tc_perm_inv();
    constexpr int words32 = tile_words32(bits, hb);
    for (int col = 0; col < 16; ++col)
    {
        const int t = inv[row * 16 + col];
        const int b1 = state_end(bits, hb, t);
        const int b0 = b1 - 16;
        const int w0 = (b0 / 32) % words32;          // high (earlier) word
        const int w1 = ((b1 - 1) / 32) % words32;    // low (later) word
        const int shift = ((b1 - 1) / 32 + 1) * 32 - b1;
        const int fb = shift / 8;
        for (int byte = 0; byte < 3; ++byte)
        {
            const int mb = fb + byte;
            const int src = mb < 4 ? w1 * 4 + mb : w0 * 4 + (mb - 4);
            idx[col * 4 + byte] = static_cast<uint8_t>(src);
        }
        idx[col * 4 + 3] = 0;
    }
    return idx;
}

// For bits > 4 (tile spans 4 zmms): which gathered bytes come from the (p2,p3) pair.
// vpermt2b consumes idx bits [6:0], so raw indices >= 128 address the high pair directly.
template <int bits, bool hb, int row>
constexpr uint64_t make_row_byte_himask()
{
    const auto idx = make_row_byte_indices<bits, hb, row>();
    uint64_t m = 0;
    for (int i = 0; i < 64; ++i)
        if (idx[i] >= 128) m |= uint64_t(1) << i;
    return m;
}

// Byte-level pairing is valid iff the odd row's value stays inside the even row's gathered
// byte window for every column, i.e. shift % 8 >= bits everywhere (stricter than the dword
// path's word_pair_ok, which only needs the full shift's headroom)
template <int bits, bool hb, int row>
constexpr bool byte_pair_ok()
{
    for (int col = 0; col < 16; ++col)
        if (row_shift<bits, hb, row>(col) % 8 < pair_delta(bits, hb)) return false;
    return true;
}

template <int bits, bool hb, int row>
M1_TARGET_VBMI M1_ALWAYS_INLINE
__m512i gather_row_bytes(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    alignas(64) static constexpr auto bidx = make_row_byte_indices<bits, hb, row>();
    const __m512i idx = _mm512_load_si512(bidx.data());
    if constexpr (tile_words32(bits, hb) <= 16)
    {
        (void) p1; (void) p2; (void) p3;
        return _mm512_permutexvar_epi8(idx, p0);
    }
    else if constexpr (tile_words32(bits, hb) <= 32)
    {
        (void) p2; (void) p3;
        return _mm512_permutex2var_epi8(p0, idx, p1);
    }
    else
    {
        constexpr uint64_t hm = make_row_byte_himask<bits, hb, row>();
        if constexpr (hm == 0)
        {
            (void) p2; (void) p3;
            return _mm512_permutex2var_epi8(p0, idx, p1);
        }
        else if constexpr (hm == ~uint64_t(0))
        {
            (void) p0; (void) p1;
            return _mm512_permutex2var_epi8(p2, idx, p3);
        }
        else
            return _mm512_mask_blend_epi8(static_cast<__mmask64>(hm),
                _mm512_permutex2var_epi8(p0, idx, p1),
                _mm512_permutex2var_epi8(p2, idx, p3));
    }
}

// delta = 0 extracts `row` itself; delta = bits extracts row+1 from row's gathered bytes
template <int bits, bool hb, int row, int delta>
M1_TARGET_VBMI M1_ALWAYS_INLINE
__m512i shift_mask_row(__m512i g)
{
    constexpr int s0 = row_shift<bits, hb, row>(0) % 8 - delta;
    constexpr int s1 = row_shift<bits, hb, row>(8) % 8 - delta;
    static_assert(s0 >= 0 && s1 >= 0, "pairing delta exceeds sub-byte shift headroom");
    if constexpr (s0 == s1)
        return _mm512_and_si512(s0 ? _mm512_srli_epi32(g, s0) : g, _mm512_set1_epi32(0xffff));
    else
        return _mm512_and_si512(_mm512_mask_blend_epi32(0xff00,
            _mm512_srli_epi32(g, s0), _mm512_srli_epi32(g, s1)), _mm512_set1_epi32(0xffff));
}

template <int bits, bool hb, int row, int delta, bool high>
M1_TARGET_VBMI M1_ALWAYS_INLINE
__m512i vbmi_half_state(__m512i g)
{
    constexpr int s0 = row_shift<bits, hb, row>(0) % 8 - delta;
    constexpr int s1 = row_shift<bits, hb, row>(8) % 8 - delta;
    static_assert(s0 >= 0 && s1 >= 0, "pairing delta exceeds sub-byte shift headroom");
    __m512i v;
    if constexpr (s0 == s1)
        v = s0 ? _mm512_srli_epi32(g, s0) : g;
    else
        v = _mm512_mask_blend_epi32(0xff00, _mm512_srli_epi32(g, s0), _mm512_srli_epi32(g, s1));
    if constexpr (high)
        v = _mm512_slli_epi32(v, 16);
    return v;
}

template <int bits, bool hb, int P>
M1_TARGET_VBMI M1_ALWAYS_INLINE
__m512i vbmi_pair_states(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    constexpr int R = 2 * P;
    __m512i lo, hi;
    if constexpr (byte_pair_ok<bits, hb, R>())
    {
        const __m512i g = gather_row_bytes<bits, hb, R>(p0, p1, p2, p3);
        lo = vbmi_half_state<bits, hb, R, 0, false>(g);
        hi = vbmi_half_state<bits, hb, R, pair_delta(bits, hb), true>(g);
    }
    else
    {
        lo = vbmi_half_state<bits, hb, R, 0, false>(gather_row_bytes<bits, hb, R>(p0, p1, p2, p3));
        hi = vbmi_half_state<bits, hb, R + 1, 0, true>(gather_row_bytes<bits, hb, R + 1>(p0, p1, p2, p3));
    }
    return _mm512_mask_blend_epi16(0xAAAAAAAAu, lo, hi);
}

// Fixed-step (P = 0..7) always-inlined VBMI unpaired accumulation.
template <int bits, bool hb, int rows, int P>
M1_TARGET_VBMI M1_ALWAYS_INLINE
void vbmi_unpaired_accum
(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3,
    const int32_t* splat, int k, __m512i (&acc)[rows]
)
{
    if constexpr (P < 8)
    {
        constexpr int R = 2 * P;
        const __m512i mult = _mm512_set1_epi32(static_cast<int32_t>(MUL1_MULT));
        __m512i prod0, prod1;
        if constexpr (byte_pair_ok<bits, hb, R>())
        {
            const __m512i g = gather_row_bytes<bits, hb, R>(p0, p1, p2, p3);
            prod0 = _mm512_mullo_epi32(shift_mask_row<bits, hb, R, 0>(g), mult);
            prod1 = _mm512_mullo_epi32(shift_mask_row<bits, hb, R, pair_delta(bits, hb)>(g), mult);
        }
        else
        {
            prod0 = _mm512_mullo_epi32(shift_mask_row<bits, hb, R, 0>(
                gather_row_bytes<bits, hb, R>(p0, p1, p2, p3)), mult);
            prod1 = _mm512_mullo_epi32(shift_mask_row<bits, hb, R + 1, 0>(
                gather_row_bytes<bits, hb, R + 1>(p0, p1, p2, p3)), mult);
        }
#ifdef __GNUC__
        #pragma GCC unroll 4
#endif
        for (int i = 0; i < rows; ++i)
        {
            acc[i] = dpbusd_bcst(acc[i], prod0, splat + static_cast<size_t>(i) * k + R);
            acc[i] = dpbusd_bcst(acc[i], prod1, splat + static_cast<size_t>(i) * k + R + 1);
        }
        vbmi_unpaired_accum<bits, hb, rows, P + 1>(p0, p1, p2, p3, splat, k, acc);
    }
}

// Fixed-step (P = 0..7) always-inlined VBMI state-paired vpdpwssd accumulation.
template <int bits, bool hb, int rows, int P>
M1_TARGET_VBMI M1_ALWAYS_INLINE
void vbmi_pair_accum
(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3,
    const int32_t* px, int kh, __m512i (&acc)[rows], const PairConsts& C
)
{
    if constexpr (P < 8)
    {
        const __m512i st = vbmi_pair_states<bits, hb, P>(p0, p1, p2, p3);
        const __m512i s = pair_bytesum(st, C);
#ifdef __GNUC__
        #pragma GCC unroll 4
#endif
        for (int i = 0; i < rows; ++i)
            acc[i] = dpwssd_bcst(acc[i], s, px + static_cast<size_t>(i) * kh + P);
        vbmi_pair_accum<bits, hb, rows, P + 1>(p0, p1, p2, p3, px, kh, acc, C);
    }
}

enum class VbmiKind { VnniUnpaired, DwordPair, VbmiUnpaired, VbmiPair };

// Per-(bits, hb, rows) kernel selection for the VBMI tier:
// - Where byte gather is a single vpermb/vpermt2b (K = 1, 2, 4), single-row uses unpaired VBMI
//   (lowest latency) and batched rows (rows >= 2) use VBMI byte-paired vpdpwssd.
// - Where vpermt2b is slower than vpermt2d or straddles register pairs (K = 3, 5, 6, 7, 8),
//   routing to dword-paired vpdpwssd or fixed-step dword VNNI avoids 2x slower byte permutes.
template <int bits, bool hb, int rows>
constexpr VbmiKind vbmi_select()
{
    if constexpr (!hb && (bits == 1 || bits == 2 || bits == 4))
        return rows == 1 ? VbmiKind::VbmiUnpaired : VbmiKind::VbmiPair;
    else if constexpr (hb && bits == 3)
        return rows <= 3 ? VbmiKind::VbmiUnpaired : VbmiKind::VbmiPair;
    else if constexpr (hb)
        return rows <= 2 ? VbmiKind::VbmiUnpaired : VbmiKind::VbmiPair;
    else if constexpr (bits == 3)
        return rows == 1 ? VbmiKind::VbmiUnpaired : VbmiKind::DwordPair;
    else if constexpr (bits == 5)
        return rows <= 2 ? VbmiKind::VnniUnpaired : VbmiKind::DwordPair;
    else if constexpr (bits == 6)
        return rows == 1 ? VbmiKind::VnniUnpaired
             : (rows == 2 ? VbmiKind::VbmiPair : VbmiKind::DwordPair);
    else if constexpr (bits == 7)
        return VbmiKind::DwordPair;
    else
        return rows <= 2 ? VbmiKind::VnniUnpaired : VbmiKind::DwordPair;
}

template <int bits, bool hb, int rows, int band, bool SWZ>
M1_TARGET_VBMI
void vbmi_band(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0, const KSlice* ks = nullptr)
{
    constexpr VbmiKind kind = vbmi_select<bits, hb, rows>();
    constexpr bool use_pair = (kind == VbmiKind::DwordPair || kind == VbmiKind::VbmiPair);

    const int tiles_k = mat.k / 16;
    const int tiles_n = mat.n / 16;
    constexpr int packed_size = tile_u16(bits, hb);
    constexpr int words32 = tile_words32(bits, hb);
    // Same MSVC-safe form as vnni_band (C3493: no constexpr locals read inside the lambda)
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

    constexpr size_t group_stride = static_cast<size_t>(8) * packed_size;
    const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
    const size_t pf_step = SWZ ? group_stride : row_stride;
    const int kt0 = ks ? ks->kt0 : 0;
    const int kt1 = ks ? ks->kt1 : tiles_k;
    const uint16_t* base_ptr = SWZ
        ? mat.trellis + (static_cast<size_t>(n0 / 8) * tiles_k * 8 + (n0 % 8)) * packed_size
        : mat.trellis + static_cast<size_t>(n0) * packed_size;

    for (int tile_k = kt0; tile_k < kt1; ++tile_k)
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
                // Strided stream: native layout or partial-group swizzled band (rows 3-4 at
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

            if constexpr (kind == VbmiKind::VnniUnpaired)
                vnni_unpaired_accum<bits, hb, rows, 0>(p0, p1, p2, p3, splat, mat.k, acc[b]);
            else if constexpr (kind == VbmiKind::DwordPair)
                dword_pair_accum<bits, hb, rows, 0>(p0, p1, p2, p3, pair_tmp, 8, acc[b], C);
            else if constexpr (kind == VbmiKind::VbmiUnpaired)
                vbmi_unpaired_accum<bits, hb, rows, 0>(p0, p1, p2, p3, splat, mat.k, acc[b]);
            else
                vbmi_pair_accum<bits, hb, rows, 0>(p0, p1, p2, p3, pair_tmp, 8, acc[b], C);
        }
    }

    if (ks)
    {
        for (int b = 0; b < band; ++b)
            for (int i = 0; i < rows; ++i)
                _mm512_storeu_si512(ks->raw + i * 128 + (n0 - ks->n_base + b) * 16, acc[b][i]);
        return;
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
M1_TARGET_VBMI
void vbmi_band_dispatch(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0, int band, const KSlice* ks)
{
    switch (band)
    {
        case 1: vbmi_band<bits, hb, rows, 1, SWZ>(mat, in, tout, n0, ks); break;
        case 2: vbmi_band<bits, hb, rows, 2, SWZ>(mat, in, tout, n0, ks); break;
        case 3: vbmi_band<bits, hb, rows, 3, SWZ>(mat, in, tout, n0, ks); break;
        case 4: vbmi_band<bits, hb, rows, 4, SWZ>(mat, in, tout, n0, ks); break;
        case 5: vbmi_band<bits, hb, rows, 5, SWZ>(mat, in, tout, n0, ks); break;
        case 6: vbmi_band<bits, hb, rows, 6, SWZ>(mat, in, tout, n0, ks); break;
        case 7: vbmi_band<bits, hb, rows, 7, SWZ>(mat, in, tout, n0, ks); break;
        default: vbmi_band<bits, hb, rows, 8, SWZ>(mat, in, tout, n0, ks); break;
    }
}

template <int bits, bool hb, int rows>
M1_TARGET_VBMI
void vbmi_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1, const KSlice* ks = nullptr)
{
    // Swizzled layout requires bands that are divisors of 8 (whole or partial groups):
    // band 8 for rows <= 2, band 4 for rows == 3 (and rows == 4 except K=6 where 4-ZMM tiles
    // benefit from band 2's smaller register/stack footprint).
    constexpr int max_band = (rows <= 2) ? 8 : ((rows == 4 && bits == 6 && !hb) ? 2 : 4);
    int n0 = tn0;
    while (n0 < tn1)
    {
        const int band = std::min(tn1 - n0, max_band);
        if (mat.swz)
            vbmi_band_dispatch<bits, hb, rows, true>(mat, in, tout, n0, band, ks);
        else
            vbmi_band_dispatch<bits, hb, rows, false>(mat, in, tout, n0, band, ks);
        n0 += band;
    }
}

} // namespace

// Sum a group's split-K partials (parts slices of 2 x 128 int32, see KSlice) and apply the
// band kernels' epilogue: the integer sum is exact, so the result matches an unsplit run
M1_TARGET_VBMI
void finish_partials(const int32_t* raw, int parts, const PreparedIn& in, float* tout, int n, int n_base)
{
    for (int i = 0; i < in.rows; ++i)
    {
        const float scale = mul1_k_inv() * in.q[i];
        const __m512 corr = _mm512_set1_ps(-510.0f * static_cast<float>(in.sum_x8[i]) * scale);
        for (int col = 0; col < 128; col += 16)
        {
            __m512i acc = _mm512_loadu_si512(raw + i * 128 + col);
            for (int part = 1; part < parts; ++part)
                acc = _mm512_add_epi32(acc, _mm512_loadu_si512(raw + part * 256 + i * 128 + col));
            const __m512 out = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(scale), corr);
            _mm512_storeu_ps(tout + static_cast<size_t>(i) * n + n_base * 16 + col, out);
        }
    }
}

void run_tiles_vbmi(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
                    const KSlice* ks)
{
    if (mat.hb)
    {
        switch (mat.bits * 4 + m - 1)
        {
            case 1 * 4 + 0: vbmi_tiles<1, true, 1>(mat, in, tout, tn0, tn1, ks); return;
            case 1 * 4 + 1: vbmi_tiles<1, true, 2>(mat, in, tout, tn0, tn1, ks); return;
            case 1 * 4 + 2: vbmi_tiles<1, true, 3>(mat, in, tout, tn0, tn1, ks); return;
            case 1 * 4 + 3: vbmi_tiles<1, true, 4>(mat, in, tout, tn0, tn1, ks); return;
            case 2 * 4 + 0: vbmi_tiles<2, true, 1>(mat, in, tout, tn0, tn1, ks); return;
            case 2 * 4 + 1: vbmi_tiles<2, true, 2>(mat, in, tout, tn0, tn1, ks); return;
            case 2 * 4 + 2: vbmi_tiles<2, true, 3>(mat, in, tout, tn0, tn1, ks); return;
            case 2 * 4 + 3: vbmi_tiles<2, true, 4>(mat, in, tout, tn0, tn1, ks); return;
            case 3 * 4 + 0: vbmi_tiles<3, true, 1>(mat, in, tout, tn0, tn1, ks); return;
            case 3 * 4 + 1: vbmi_tiles<3, true, 2>(mat, in, tout, tn0, tn1, ks); return;
            case 3 * 4 + 2: vbmi_tiles<3, true, 3>(mat, in, tout, tn0, tn1, ks); return;
            case 3 * 4 + 3: vbmi_tiles<3, true, 4>(mat, in, tout, tn0, tn1, ks); return;
        }
        return;
    }
    // K8: byte pairing impossible (shift % 8 == 0) and the byte windows straddle
    // the register pairs -- measured slower than the dword scheme, so route there
    if (mat.bits == 8)
    {
        run_tiles_vnni(mat, in, tout, m, tn0, tn1);
        return;
    }
    switch (mat.bits * 4 + m - 1)
    {
        case 1 * 4 + 0: vbmi_tiles<1, false, 1>(mat, in, tout, tn0, tn1, ks); return;
        case 1 * 4 + 1: vbmi_tiles<1, false, 2>(mat, in, tout, tn0, tn1, ks); return;
        case 1 * 4 + 2: vbmi_tiles<1, false, 3>(mat, in, tout, tn0, tn1, ks); return;
        case 1 * 4 + 3: vbmi_tiles<1, false, 4>(mat, in, tout, tn0, tn1, ks); return;
        case 2 * 4 + 0: vbmi_tiles<2, false, 1>(mat, in, tout, tn0, tn1, ks); return;
        case 2 * 4 + 1: vbmi_tiles<2, false, 2>(mat, in, tout, tn0, tn1, ks); return;
        case 2 * 4 + 2: vbmi_tiles<2, false, 3>(mat, in, tout, tn0, tn1, ks); return;
        case 2 * 4 + 3: vbmi_tiles<2, false, 4>(mat, in, tout, tn0, tn1, ks); return;
        case 3 * 4 + 0: vbmi_tiles<3, false, 1>(mat, in, tout, tn0, tn1, ks); return;
        case 3 * 4 + 1: vbmi_tiles<3, false, 2>(mat, in, tout, tn0, tn1, ks); return;
        case 3 * 4 + 2: vbmi_tiles<3, false, 3>(mat, in, tout, tn0, tn1, ks); return;
        case 3 * 4 + 3: vbmi_tiles<3, false, 4>(mat, in, tout, tn0, tn1, ks); return;
        case 4 * 4 + 0: vbmi_tiles<4, false, 1>(mat, in, tout, tn0, tn1, ks); return;
        case 4 * 4 + 1: vbmi_tiles<4, false, 2>(mat, in, tout, tn0, tn1, ks); return;
        case 4 * 4 + 2: vbmi_tiles<4, false, 3>(mat, in, tout, tn0, tn1, ks); return;
        case 4 * 4 + 3: vbmi_tiles<4, false, 4>(mat, in, tout, tn0, tn1, ks); return;
        case 5 * 4 + 0: vbmi_tiles<5, false, 1>(mat, in, tout, tn0, tn1, ks); return;
        case 5 * 4 + 1: vbmi_tiles<5, false, 2>(mat, in, tout, tn0, tn1, ks); return;
        case 5 * 4 + 2: vbmi_tiles<5, false, 3>(mat, in, tout, tn0, tn1, ks); return;
        case 5 * 4 + 3: vbmi_tiles<5, false, 4>(mat, in, tout, tn0, tn1, ks); return;
        case 6 * 4 + 0: vbmi_tiles<6, false, 1>(mat, in, tout, tn0, tn1, ks); return;
        case 6 * 4 + 1: vbmi_tiles<6, false, 2>(mat, in, tout, tn0, tn1, ks); return;
        case 6 * 4 + 2: vbmi_tiles<6, false, 3>(mat, in, tout, tn0, tn1, ks); return;
        case 6 * 4 + 3: vbmi_tiles<6, false, 4>(mat, in, tout, tn0, tn1, ks); return;
        case 7 * 4 + 0: vbmi_tiles<7, false, 1>(mat, in, tout, tn0, tn1, ks); return;
        case 7 * 4 + 1: vbmi_tiles<7, false, 2>(mat, in, tout, tn0, tn1, ks); return;
        case 7 * 4 + 2: vbmi_tiles<7, false, 3>(mat, in, tout, tn0, tn1, ks); return;
        case 7 * 4 + 3: vbmi_tiles<7, false, 4>(mat, in, tout, tn0, tn1, ks); return;
    }
}

} // namespace exl3_moe_cpu

#endif
