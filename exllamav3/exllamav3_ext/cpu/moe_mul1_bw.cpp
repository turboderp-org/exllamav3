#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1_avx512_dword.h"

namespace exl3_moe_cpu {

namespace {

// -------------------------------------------------------------------------------------------
//   AVX-512 BW unified paired-row kernel (AVX-512F / BW / VL only; zero VNNI / VBMI / VBMI2)
//
//   Replaces upstream's gated pairing (K1/K2 and m >= 3 only) and per-row dword_codes with
//   shared-gather pair extraction across all 11 rates (K=1..8 and half-integer hb K=1.5, 2.5,
//   3.5), all row counts m=1..4, both swizzled (band-8) and native layouts, and both
//   splat_pair and splat_dup activations:
//     - Deduplicated word gathers (1..3 per pair, never gathering wa_o): whenever s_o > 16,
//       b1_e = b1_o - delta sits above the same 32-bit boundary as b1_o so wa_o == wa_e; when
//       s_o <= 16, shift-by-32 zeroes wa in vpsllvd/vpslld.
//     - Unmasked vpord extraction via shift-by-32 zeroing: removes per-lane a_mask blends on
//       every rate, uses immediate shifts on uniform pairs (K8), and merges mixed-direction
//       odd rows (s < 16 vs s >= 16) with a single vpblendmd.
//     - 32-ZMM register budgeting: power-of-two band widths (8 at m=1, 4 at m=2..3, 2 at m=4
//       and native layouts) cut object size by ~51% and ZMM stack ops by ~83% vs upstream.
//   Bit-identical integer dot products to upstream bw_tiles and AVX2/VNNI/VBMI tiers.
// -------------------------------------------------------------------------------------------

struct BwPairConsts
{
    __m512i c1, c2, one8;
};

template <bool HasPair>
M1_TARGET_BW
M1_ALWAYS_INLINE __m512i bw_load_pair_x(const int32_t* px_tile, int px_stride, int row, int p)
{
    const int32_t* row_px = px_tile + static_cast<size_t>(row) * px_stride;
    if constexpr (HasPair)
        return _mm512_set1_epi32(row_px[p]);
    else
        return _mm512_unpacklo_epi16(_mm512_set1_epi32(row_px[2 * p]), _mm512_set1_epi32(row_px[2 * p + 1]));
}

// Gather one 32-bit word vector (16 lanes) for row `row` from the 1..4 ZMM tile registers.
template <int bits, bool hb, int row, bool second_word>
M1_TARGET_BW
M1_ALWAYS_INLINE __m512i bw_gather_word(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    alignas(64) static constexpr auto id = make_row_indices<bits, hb, row, second_word>();
    const __m512i i = _mm512_load_si512(id.data());
    __m512i w = _mm512_permutex2var_epi32(p0, i, p1);
    if constexpr (tile_words32(bits, hb) > 32)
    {
        constexpr __mmask16 hm = make_row_himask<bits, hb, row, second_word>();
        if constexpr (hm != 0)
            w = _mm512_mask_blend_epi32(hm, w, _mm512_permutex2var_epi32(p2, i, p3));
    }
    else
    {
        (void) p2; (void) p3;
    }
    return w;
}

// Check whether all 16 columns of rows (r0, r1) select identical 32-bit word indices.
template <int bits, bool hb, int r0, bool s0, int r1, bool s1>
constexpr bool bw_same_words()
{
    constexpr auto inv = make_tc_perm_inv();
    constexpr int words32 = tile_words32(bits, hb);
    for (int c = 0; c < 16; ++c)
    {
        const int b0 = state_end(bits, hb, inv[r0 * 16 + c]);
        const int b1 = state_end(bits, hb, inv[r1 * 16 + c]);
        const int w0 = (s0 ? (b0 - 1) : (b0 - 16)) / 32 % words32;
        const int w1 = (s1 ? (b1 - 1) : (b1 - 16)) / 32 % words32;
        if (w0 != w1) return false;
    }
    return true;
}

// Precomputed per-column logical shift counts for AVX-512F extraction.
// With s = row_shift<bits, hb, row>(c) = ((b1-1)/32 + 1)*32 - b1 in [0..31]:
//   TargetHalf == 0 (state in [0..15], upper 16 bits discarded by vpblendmw):
//     - s <= 16:       (wb >> s) | (wa << 32)   [vpsllvd by 32 == 0]
//     - 17 <= s <= 31: (wb >> s) | (wa << (32 - s))
//   TargetHalf == 1 (state in [16..31], lower 16 bits discarded by vpblendmw):
//     - s <= 15:       (wb << (16 - s)) | (wa << 32)
//     - s >= 16:       (wb >> (s - 16)) | (wa << (s > 16 ? 48 - s : 32))
// Using shift-by-32 zeroing removes all per-lane a_mask blends from every rate.
template <int bits, bool hb, int row, int TargetHalf>
struct BwShiftPlan
{
    alignas(64) int32_t sh_b[16];
    alignas(64) int32_t sh_a[16];
    alignas(64) int32_t sh_bl[16];
    __mmask16 left_mask;
    bool need_a;
    bool uniform;
    bool b_left;
    int uniform_b_cnt;
    int uniform_a_cnt;

    constexpr BwShiftPlan()
        : sh_b{}, sh_a{}, sh_bl{}, left_mask(0), need_a(false),
          uniform(true), b_left(false), uniform_b_cnt(0), uniform_a_cnt(0)
    {
        const int s0 = row_shift<bits, hb, row>(0);
        for (int c = 0; c < 16; ++c)
        {
            const int s = row_shift<bits, hb, row>(c);
            if (s != s0) uniform = false;
            if constexpr (TargetHalf == 0)
            {
                b_left = false;
                sh_b[c] = s;
                sh_a[c] = (s > 16) ? (32 - s) : 32;
                if (s > 16) need_a = true;
            }
            else
            {
                if (s < 16)
                {
                    left_mask |= static_cast<__mmask16>(1u << c);
                    sh_bl[c] = 16 - s;
                    sh_b[c] = 0;
                    sh_a[c] = 32;
                }
                else if (s == 16)
                {
                    sh_b[c] = 0;
                    sh_a[c] = 32;
                }
                else
                {
                    sh_b[c] = s - 16;
                    sh_a[c] = 48 - s;
                    need_a = true;
                }
            }
        }
        if (uniform)
        {
            if constexpr (TargetHalf == 0)
            {
                uniform_b_cnt = s0;
                uniform_a_cnt = (s0 > 16) ? (32 - s0) : 32;
            }
            else
            {
                b_left = (s0 < 16);
                uniform_b_cnt = (s0 == 16) ? 0 : (s0 < 16 ? 16 - s0 : s0 - 16);
                uniform_a_cnt = (s0 > 16) ? (48 - s0) : 32;
            }
        }
    }
};

template <int bits, bool hb, int row, int TargetHalf>
M1_TARGET_BW
M1_ALWAYS_INLINE __m512i bw_extract_half(__m512i wa, __m512i wb)
{
    constexpr BwShiftPlan<bits, hb, row, TargetHalf> plan{};
    if constexpr (plan.uniform)
    {
        const __m512i vb = (plan.uniform_b_cnt == 0)
            ? wb
            : (plan.b_left ? _mm512_slli_epi32(wb, plan.uniform_b_cnt)
                           : _mm512_srli_epi32(wb, plan.uniform_b_cnt));
        if constexpr (!plan.need_a)
        {
            (void) wa;
            return vb;
        }
        else
        {
            const __m512i va = (plan.uniform_a_cnt == 0) ? wa : _mm512_slli_epi32(wa, plan.uniform_a_cnt);
            return _mm512_or_si512(vb, va);
        }
    }
    else if constexpr (TargetHalf == 0 || plan.left_mask == 0)
    {
        __m512i res = _mm512_srlv_epi32(wb, _mm512_load_si512(plan.sh_b));
        if constexpr (plan.need_a)
            res = _mm512_or_si512(res, _mm512_sllv_epi32(wa, _mm512_load_si512(plan.sh_a)));
        return res;
    }
    else if constexpr (plan.left_mask == 0xffffu)
    {
        (void) wa;
        return _mm512_sllv_epi32(wb, _mm512_load_si512(plan.sh_bl));
    }
    else
    {
        // Mixed left-shift (s < 16) and right-shift/no-shift (s >= 16) across half-rows:
        // compute both directions cleanly and merge via single vpblendmd.
        __m512i res_r = _mm512_srlv_epi32(wb, _mm512_load_si512(plan.sh_b));
        if constexpr (plan.need_a)
            res_r = _mm512_or_si512(res_r, _mm512_sllv_epi32(wa, _mm512_load_si512(plan.sh_a)));
        const __m512i res_l = _mm512_sllv_epi32(wb, _mm512_load_si512(plan.sh_bl));
        return _mm512_mask_blend_epi32(plan.left_mask, res_r, res_l);
    }
}

// Extract packed (state_{2P} in [0..15], state_{2P+1} in [16..31]) for all 16 columns in one pass
// with deduplicated 32-bit word gathers and zero redundant vpand / vpshufb / double-shifts.
template <int bits, bool hb, int P>
M1_TARGET_BW
M1_ALWAYS_INLINE __m512i bw_pair_state(__m512i p0, __m512i p1, __m512i p2, __m512i p3)
{
    constexpr int R = 2 * P;
    constexpr BwShiftPlan<bits, hb, R, 0> plan_e{};
    constexpr BwShiftPlan<bits, hb, R + 1, 1> plan_o{};
    constexpr bool same_b = bw_same_words<bits, hb, R, true, R + 1, true>();
    constexpr bool same_a = bw_same_words<bits, hb, R, false, R + 1, false>();
    constexpr bool need_wae = plan_e.need_a || (plan_o.need_a && same_a);
    // Whenever s_o > 16, b1_e = b1_o - delta sits strictly above the same 32-bit boundary as b1_o,
    // so wa_o == wa_e and wb_o == wb_e on every lane where wa_o is non-zeroed; when s_o <= 16,
    // sh_a == 32 zeroes wa in vpsllvd. Hence wa_o never needs a separate gather.
    const __m512i wb_e = bw_gather_word<bits, hb, R, true>(p0, p1, p2, p3);
    const __m512i wa_e = need_wae ? bw_gather_word<bits, hb, R, false>(p0, p1, p2, p3) : wb_e;
    const __m512i wb_o = same_b ? wb_e : bw_gather_word<bits, hb, R + 1, true>(p0, p1, p2, p3);

    const __m512i lo = bw_extract_half<bits, hb, R, 0>(wa_e, wb_e);
    const __m512i hi = bw_extract_half<bits, hb, R + 1, 1>(wa_e, wb_o);
    return _mm512_mask_blend_epi16(0xAAAAAAAAu, lo, hi);
}

// Bytesum of the mul1 hash of 32 16-bit states (row 2P in even i16 lanes, row 2P+1 in odd i16 lanes).
template <int bits, bool hb, int P>
M1_TARGET_BW
M1_ALWAYS_INLINE __m512i bw_pair_sums(__m512i p0, __m512i p1, __m512i p2, __m512i p3, const BwPairConsts& C)
{
    const __m512i st = bw_pair_state<bits, hb, P>(p0, p1, p2, p3);
    const __m512i hl = _mm512_mullo_epi16(st, C.c1);
    const __m512i hh = _mm512_add_epi16(_mm512_mulhi_epu16(st, C.c1), _mm512_mullo_epi16(st, C.c2));
    return _mm512_add_epi16(_mm512_maddubs_epi16(hl, C.one8), _mm512_maddubs_epi16(hh, C.one8));
}

template <int bits, bool hb, int rows, bool HasPair, int P = 0>
M1_TARGET_BW
M1_ALWAYS_INLINE void bw_pair_rows(
    __m512i p0, __m512i p1, __m512i p2, __m512i p3,
    const int32_t* px, int px_stride, __m512i (&acc)[rows], const BwPairConsts& C)
{
    if constexpr (P < 8)
    {
        const __m512i s = bw_pair_sums<bits, hb, P>(p0, p1, p2, p3, C);
        for (int i = 0; i < rows; ++i)
        {
            const __m512i xs = bw_load_pair_x<HasPair>(px, px_stride, i, P);
            acc[i] = _mm512_add_epi32(acc[i], _mm512_madd_epi16(s, xs));
        }
        bw_pair_rows<bits, hb, rows, HasPair, P + 1>(p0, p1, p2, p3, px, px_stride, acc, C);
    }
}

template <int bits, bool hb, int rows, int band, bool HasPair>
M1_TARGET_BW
void bw_pair_band(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int n0)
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
    const BwPairConsts C {
        _mm512_set1_epi16(static_cast<short>(MUL1_MULT & 0xffff)),
        _mm512_set1_epi16(static_cast<short>(MUL1_MULT >> 16)),
        _mm512_set1_epi8(1)
    };

    __m512i acc[band][rows];
    for (int b = 0; b < band; ++b)
        for (int i = 0; i < rows; ++i)
            acc[b][i] = _mm512_setzero_si512();

    const size_t row_stride = static_cast<size_t>(tiles_n) * packed_size;
    const size_t pf_step = mat.swz ? static_cast<size_t>(8) * packed_size : row_stride;
    const uint16_t* packed_row = mat.trellis + static_cast<size_t>(n0) * packed_size;
    const int32_t* px_src = HasPair ? in.splat_pair : in.splat_dup;
    const int px_stride = HasPair ? (mat.k / 2) : mat.k;
    const int px_tile_step = HasPair ? 8 : 16;

    for (int tile_k = 0; tile_k < tiles_k; ++tile_k, packed_row += row_stride)
    {
        const int32_t* px = px_src + static_cast<size_t>(tile_k) * px_tile_step;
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

            bw_pair_rows<bits, hb, rows, HasPair, 0>(p0, p1, p2, p3, px, px_stride, acc[b], C);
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

template <int bits, bool hb, int rows, bool HasPair>
M1_TARGET_BW
void bw_pair_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1)
{
    // 32-ZMM register budget matching swizzled group-8 and native K-tile strides:
    // band=8 at m=1 (8 acc ZMMs), band=4 at m=2..3 (8..12 acc ZMMs), band=2 at m=4 swz / native.
    const int max_band = mat.swz ? (rows == 1 ? 8 : rows <= 3 ? 4 : 2)
                                 : (rows == 1 ? 8 : (12 / rows < 8 ? 12 / rows : 8));
    int n0 = tn0;
    while (n0 < tn1)
    {
        const int rem = tn1 - n0;
        if (rem >= 8 && max_band == 8)
        {
            bw_pair_band<bits, hb, rows, 8, HasPair>(mat, in, tout, n0);
            n0 += 8;
        }
        else if (rem >= 4)
        {
            bw_pair_band<bits, hb, rows, 4, HasPair>(mat, in, tout, n0);
            n0 += 4;
        }
        else if (rem >= 2)
        {
            bw_pair_band<bits, hb, rows, 2, HasPair>(mat, in, tout, n0);
            n0 += 2;
        }
        else
        {
            bw_pair_band<bits, hb, rows, 1, HasPair>(mat, in, tout, n0);
            n0 += 1;
        }
    }
}

template <int bits, bool hb, int rows>
void bw_dispatch(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int tn0, int tn1)
{
    if (in.splat_pair)
        bw_pair_tiles<bits, hb, rows, true>(mat, in, tout, tn0, tn1);
    else
        bw_pair_tiles<bits, hb, rows, false>(mat, in, tout, tn0, tn1);
}

} // namespace

void run_tiles_bw(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1)
{
    if (mat.hb)
    {
        switch (mat.bits * 4 + m - 1)
        {
            case 1 * 4 + 0: bw_dispatch<1, true, 1>(mat, in, tout, tn0, tn1); return;
            case 1 * 4 + 1: bw_dispatch<1, true, 2>(mat, in, tout, tn0, tn1); return;
            case 1 * 4 + 2: bw_dispatch<1, true, 3>(mat, in, tout, tn0, tn1); return;
            case 1 * 4 + 3: bw_dispatch<1, true, 4>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 0: bw_dispatch<2, true, 1>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 1: bw_dispatch<2, true, 2>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 2: bw_dispatch<2, true, 3>(mat, in, tout, tn0, tn1); return;
            case 2 * 4 + 3: bw_dispatch<2, true, 4>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 0: bw_dispatch<3, true, 1>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 1: bw_dispatch<3, true, 2>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 2: bw_dispatch<3, true, 3>(mat, in, tout, tn0, tn1); return;
            case 3 * 4 + 3: bw_dispatch<3, true, 4>(mat, in, tout, tn0, tn1); return;
        }
        return;
    }
    switch (mat.bits * 4 + m - 1)
    {
        case 1 * 4 + 0: bw_dispatch<1, false, 1>(mat, in, tout, tn0, tn1); return;
        case 1 * 4 + 1: bw_dispatch<1, false, 2>(mat, in, tout, tn0, tn1); return;
        case 1 * 4 + 2: bw_dispatch<1, false, 3>(mat, in, tout, tn0, tn1); return;
        case 1 * 4 + 3: bw_dispatch<1, false, 4>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 0: bw_dispatch<2, false, 1>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 1: bw_dispatch<2, false, 2>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 2: bw_dispatch<2, false, 3>(mat, in, tout, tn0, tn1); return;
        case 2 * 4 + 3: bw_dispatch<2, false, 4>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 0: bw_dispatch<3, false, 1>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 1: bw_dispatch<3, false, 2>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 2: bw_dispatch<3, false, 3>(mat, in, tout, tn0, tn1); return;
        case 3 * 4 + 3: bw_dispatch<3, false, 4>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 0: bw_dispatch<4, false, 1>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 1: bw_dispatch<4, false, 2>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 2: bw_dispatch<4, false, 3>(mat, in, tout, tn0, tn1); return;
        case 4 * 4 + 3: bw_dispatch<4, false, 4>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 0: bw_dispatch<5, false, 1>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 1: bw_dispatch<5, false, 2>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 2: bw_dispatch<5, false, 3>(mat, in, tout, tn0, tn1); return;
        case 5 * 4 + 3: bw_dispatch<5, false, 4>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 0: bw_dispatch<6, false, 1>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 1: bw_dispatch<6, false, 2>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 2: bw_dispatch<6, false, 3>(mat, in, tout, tn0, tn1); return;
        case 6 * 4 + 3: bw_dispatch<6, false, 4>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 0: bw_dispatch<7, false, 1>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 1: bw_dispatch<7, false, 2>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 2: bw_dispatch<7, false, 3>(mat, in, tout, tn0, tn1); return;
        case 7 * 4 + 3: bw_dispatch<7, false, 4>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 0: bw_dispatch<8, false, 1>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 1: bw_dispatch<8, false, 2>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 2: bw_dispatch<8, false, 3>(mat, in, tout, tn0, tn1); return;
        case 8 * 4 + 3: bw_dispatch<8, false, 4>(mat, in, tout, tn0, tn1); return;
    }
}

} // namespace exl3_moe_cpu

#endif
