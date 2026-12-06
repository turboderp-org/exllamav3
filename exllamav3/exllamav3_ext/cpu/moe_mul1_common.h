#pragma once

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1.h"
#include <c10/util/Half.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#ifndef __linux__
#include <intrin.h>
#endif

// Internal macros and shared definitions for the CPU MoE mul1 kernels.
//
// No generic lambdas inside target-attributed functions (GCC does not let lambdas inherit the
// target), hence the recursive-template row unrolling across the kernel TUs.

#if defined(__clang__)
#define M1_HAVE_AVX_VNNI (__clang_major__ >= 12)
#elif defined(__GNUC__)
#define M1_HAVE_AVX_VNNI (__GNUC__ >= 11)
#elif defined(_MSC_VER)
#define M1_HAVE_AVX_VNNI (_MSC_VER >= 1930)
#else
#define M1_HAVE_AVX_VNNI 0
#endif

#if defined(__clang__) || (defined(__GNUC__) && defined(__linux__))
#define M1_TARGET_AVX2 __attribute__((target("avx2,fma,f16c")))
#if M1_HAVE_AVX_VNNI
#define M1_TARGET_AVX_VNNI __attribute__((target("avx2,fma,f16c,avxvnni")))
#else
#define M1_TARGET_AVX_VNNI M1_TARGET_AVX2
#endif
#define M1_TARGET_BW __attribute__((target("avx512f,avx512bw,avx512vl,fma,f16c")))
#define M1_TARGET_VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma,f16c")))
#define M1_TARGET_VBMI __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,fma,f16c")))
#define M1_ALWAYS_INLINE __attribute__((always_inline)) inline
// Out of line and never specialized per call site: GCC's constant-propagated clones of the
// transform helpers contract their multiplies and adds differently, so the same input would
// round differently through the decode and batched paths
#ifdef __clang__
#define M1_NOINLINE __attribute__((noinline))
#else
#define M1_NOINLINE __attribute__((noipa))
#endif
#else
#define M1_TARGET_AVX2
#define M1_TARGET_AVX_VNNI
#define M1_TARGET_BW
#define M1_TARGET_VNNI
#define M1_TARGET_VBMI
#define M1_ALWAYS_INLINE __forceinline
#define M1_NOINLINE __declspec(noinline)
#endif

namespace exl3_moe_cpu {

constexpr uint32_t MUL1_MULT = 0x83DCD12Du;
constexpr float HAD_SCALE = 0.088388347648f;
constexpr int MAX_M = 4;

// int8 activations resolve a row in steps of 1/127 of its largest element. A row that is a few large
// elements over many small ones (inputs with a dominant component shared by all tokens, which the
// rotation confines to the blocks it lives in) loses the small ones altogether, and with them what
// tells one token from the next. Such a row is carried as two int8 rows, the high and low part of a
// 15-bit value, whose GEMV outputs add up (see prepare_rows, fold_rows). A chunk of MAX_M tokens
// therefore takes up to MAX_SLOTS GEMV rows, the ones past MAX_M in a second pass over the weights
constexpr int MAX_SLOTS = 2 * MAX_M;
constexpr int WIDE_LEVELS = 127 * 128;
// A row goes wide when more than 1 / WIDE_ZERO_DIV of its activations would round to zero
constexpr int WIDE_ZERO_DIV = 16;

inline void cpu_pause()
{
#ifdef __linux__
    __builtin_ia32_pause();
#else
    _mm_pause();
#endif
}

inline float half_to_float(at::Half h) { return static_cast<float>(h); }

inline float mul1_k_inv()
{
    // fp16 0x1eee
    static const float v = half_to_float(c10::Half(uint16_t(0x1eee), c10::Half::from_bits()));
    return v;
}

// -------------------------------------------------------------------------------------------
//   Format tables
// -------------------------------------------------------------------------------------------

// Matches tensor-core permutation baked into EXL3 tile storage format
constexpr std::array<uint16_t, 256> make_tc_perm()
{
    std::array<uint16_t, 256> p{};
    #pragma unroll
    for (int t = 0; t < 32; ++t)
    {
        const int r0 = (t % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
        const int c0 = t / 4, c1 = c0 + 8;
        p[t * 8 + 0] = r0 * 16 + c0; p[t * 8 + 1] = r1 * 16 + c0;
        p[t * 8 + 2] = r2 * 16 + c0; p[t * 8 + 3] = r3 * 16 + c0;
        p[t * 8 + 4] = r0 * 16 + c1; p[t * 8 + 5] = r1 * 16 + c1;
        p[t * 8 + 6] = r2 * 16 + c1; p[t * 8 + 7] = r3 * 16 + c1;
    }
    return p;
}

constexpr std::array<uint16_t, 256> make_tc_perm_inv()
{
    std::array<uint16_t, 256> inv{};
    const auto perm = make_tc_perm();
    for (int i = 0; i < 256; ++i) inv[perm[i]] = i;
    return inv;
}

// Bitrate of a tile: `bits` per weight, or bits + 0.5 with `hb` (the half-integer rates 1.5 / 2.5 / 3.5,
// where consecutive states advance bits and bits + 1 alternately). In half-bit units:
constexpr int rate_k2(int bits, bool hb) { return 2 * bits + (hb ? 1 : 0); }
// Packed size of one 256-weight tile, in u16 and in u32 words
constexpr int tile_u16(int bits, bool hb) { return 8 * rate_k2(bits, hb); }
constexpr int tile_words32(int bits, bool hb) { return 4 * rate_k2(bits, hb); }
// End of state t's 16-bit window in the tile's bit ring, biased by one ring length so the start
// stays non-negative
constexpr int state_end(int bits, bool hb, int t)
{
    return (((t + 1) * rate_k2(bits, hb)) >> 1) + 128 * rate_k2(bits, hb);
}
// Rows (2p, 2p + 1) hold consecutive states, even then odd: the odd row sits this many bits on
constexpr int pair_delta(int bits, bool hb) { return bits + (hb ? 1 : 0); }

template <int bits, bool hb, int row, bool second_word>
constexpr std::array<int32_t, 16> make_row_indices()
{
    std::array<int32_t, 16> idx{};
    const auto inv = make_tc_perm_inv();
    constexpr int words32 = tile_words32(bits, hb);
    for (int col = 0; col < 16; ++col) {
        const int t = inv[row * 16 + col];
        const int b1 = state_end(bits, hb, t);
        const int b0 = b1 - 16;
        idx[col] = (second_word ? (b1 - 1) / 32 : b0 / 32) % words32;
    }
    return idx;
}

template <int bits, bool hb, int row, bool second_word>
constexpr uint16_t make_row_himask()
{
    uint16_t mask = 0;
    const auto idx = make_row_indices<bits, hb, row, second_word>();
    for (int col = 0; col < 16; ++col)
        if (idx[col] >= 32) mask |= uint16_t(1) << col;
    return mask;
}

template <int bits, bool hb, int row>
constexpr int row_shift(int col)
{
    const auto inv = make_tc_perm_inv();
    const int t = inv[row * 16 + col];
    const int b1 = state_end(bits, hb, t);
    return ((b1 - 1) / 32 + 1) * 32 - b1;
}

// Per-lane shift counts for the funnel merge: cols 0-7 use s0, cols 8-15 use s1
template <int s0, int s1>
constexpr std::array<int32_t, 16> make_lane_shifts()
{
    std::array<int32_t, 16> v{};
    for (int i = 0; i < 16; ++i) v[i] = i < 8 ? s0 : s1;
    return v;
}

// Per-column shift counts (or their 32-complements) for the rates whose shift is not uniform over
// a half-row: a half-integer rate advances 16 * (2 * bits + 1) bits per column, so the shift
// alternates by 16 between neighbouring columns
template <int bits, bool hb, int row, int delta, bool complement>
constexpr std::array<int32_t, 16> make_col_shifts()
{
    std::array<int32_t, 16> v{};
    for (int col = 0; col < 16; ++col)
    {
        const int sh = row_shift<bits, hb, row>(col) - delta;
        v[col] = complement ? 32 - sh : sh;
    }
    return v;
}

template <int bits, bool hb, int row>
constexpr int min_row_shift()
{
    int m = 32;
    for (int col = 0; col < 16; ++col)
        m = row_shift<bits, hb, row>(col) < m ? row_shift<bits, hb, row>(col) : m;
    return m;
}

// Word-level row pairing: rows 2p/2p+1 differ by exactly `bits` in bit position, so when both
// half-row shifts of the even row have >= bits of headroom, one word gather serves both rows
// (the odd row is the same gather shifted by an extra `bits`).
template <int bits, bool hb, int row>
constexpr bool word_pair_ok()
{
    return min_row_shift<bits, hb, row>() >= pair_delta(bits, hb);
}

template <int bits, bool hb>
constexpr bool dword_pair_wins() { return !hb && (bits == 1 || bits == 2 || bits == 5); }

inline uint32_t load_u32_(const uint16_t* ptr, int index)
{
    uint32_t v;
    std::memcpy(&v, ptr + index * 2, sizeof(v));
    return v;
}

template <int bits, bool hb>
inline uint16_t decode_state_scalar(const uint16_t* packed, int t_offset)
{
    constexpr int words32 = tile_words32(bits, hb);
    const int b1 = state_end(bits, hb, t_offset);
    const int b0 = b1 - 16;
    const int shift = ((b1 - 1) / 32 + 1) * 32 - b1;
    const uint64_t merged = (static_cast<uint64_t>(load_u32_(packed, (b0 / 32) % words32)) << 32) |
                            load_u32_(packed, ((b1 - 1) / 32) % words32);
    return static_cast<uint16_t>(merged >> shift);
}

inline float decode_mul1_scalar(uint16_t state)
{
    const uint32_t x = static_cast<uint32_t>(state) * MUL1_MULT;
    const int sum = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24);
    return (static_cast<float>(sum) - 510.0f) * mul1_k_inv();
}

// -------------------------------------------------------------------------------------------
//   ISA capabilities, tier descriptors & prepared input structs
// -------------------------------------------------------------------------------------------

// Vbmi = Vnni + AVX512-VBMI (Zen4+, Ice Lake+); kept as a separate tier because Cascade/Cooper
// Lake have VNNI without VBMI. Bw = AVX-512F/BW/VL without VNNI (Skylake-SP/X): the dword kernel
// with the AVX2-style accumulate. AvxVnni = VEX 256-bit AVX-VNNI (Alder/Raptor/Meteor Lake, Zen5).
// *_Sk variants enable split-K along k for small-shape decode work balance.
enum class Isa
{
    Scalar    = 0,
    Avx2      = 1,
    Avx2Sk    = 2,
    AvxVnni   = 3,
    AvxVnniSk = 4,
    Bw        = 5,
    Vnni      = 6,
    Vbmi      = 7,
};
constexpr int NUM_ISAS = 8;

struct CpuFeatures
{
    bool avx2_fma = false;
    bool avx_vnni = false;
    bool avx512_bw = false;
    bool avx512_vnni = false;
    bool avx512_vbmi = false;
};

struct PreparedIn;
struct KSlice;

struct TierDesc
{
    Isa isa;
    const char* name;           // canonical short name: scalar, avx2, avx2_sk, avx_vnni, avx_vnni_sk, bw, vnni, vbmi
    const char* display_name;   // human-readable: scalar, avx2, avx2-splitk, avx-vnni, avx-vnni-splitk, avx512-*
    bool uses_avx2_prep;
    bool uses_avx2_swz_int;     // uses band-2 + planar integer swizzle (may skip redundant splat buffers)
    bool uses_vnni256_swz_int;  // reads splat32 (not splat_pair/dup) on swizzled integer matrices
    bool needs_splat32;
    bool needs_splat_dup;
    bool needs_splat_pair;
    bool (*supported)(const CpuFeatures&);
    bool (*supports_split_k)(const MoeCpuMatrix&);
    int (*swizzle_group)(double K, bool fractional_swizzle);
    int (*planar_layout)(double K, bool fractional_swizzle);
    void (*run_tiles)(const MoeCpuMatrix&, const PreparedIn&, float* tout, int m, int tn0, int tn1, const KSlice* ks);
    void (*finish_partials)(const int32_t* raw, int parts, const PreparedIn& in, float* tout, int n, int n_base);
};

extern Isa g_isa;
extern const bool g_wide_rows;
extern const bool g_fractional_swizzle;

const TierDesc& tier_desc(Isa isa);
const TierDesc& active_tier_desc();
const CpuFeatures& hw_features();
bool tier_is_allowed(Isa isa);
Isa heuristic_isa();
bool parse_isa_name(const std::string& raw, Isa& out);
bool has_live_layers();
// Direct forward on a caller-owned layer (used by moe_mul1_bench.cpp without touching g_layers)
void forward_layer_raw(const MoeCpuLayer* layer, const at::Half* x, const int32_t* sel,
                       const at::Half* wts, float* out, int rows, int topk, int threads,
                       bool allow_prof = true);

struct PreparedIn
{
    float* tin;         // m x k, transformed fp32 (scalar kernel)
    int32_t* splat32;   // m x k, int8 activation replicated x4
    // m x k, x8 (two's-complement, read as i16) in BOTH 16-bit slots of the dword. AVX2 / BW
    // bytesum-first accumulate: the product-byte pair sums (b0+b1, b2+b3, each <= 510) are
    // formed once per k-row with x OUTSIDE the pair (so no saturation at full +-127), then a
    // single vpmaddwd per token row against this pattern returns bytesum*x as one i32.
    // VNNI/VBMI ignore.
    int32_t* splat_dup;
    float q[MAX_SLOTS];
    int32_t sum_x8[MAX_SLOTS];
    // GEMV rows in use, and where each token's row (or pair of rows) starts
    int rows;
    uint8_t slot[MAX_M];
    uint8_t wide[MAX_M];
    // m x k/2, the paired kernels' layout (avx2_swz2_pair, bw_pair_tiles): x[2j] as i16 in the
    // low and x[2j+1] in the high 16 bits. Filled on the AVX2 and BW tiers when the caller
    // provides it
    int32_t* splat_pair = nullptr;
};

// Split-K slice of one 8-tile group (decode_phase): the band kernels run tile rows [kt0, kt1)
// only and store their raw int32 accumulators at raw + row * 128 + (tile - n_base) * 16 instead
// of the scaled output, for the worker completing the group to sum and finish (finish_partials)
struct KSlice
{
    int kt0, kt1;
    int n_base;
    int32_t* raw;
};

// -------------------------------------------------------------------------------------------
//   Internal cross-TU entry points
// -------------------------------------------------------------------------------------------

// moe_mul1_prep.cpp
void hadamard_128_scalar(float* v);
M1_TARGET_AVX2 void hadamard_128_avx2(float* v);
M1_TARGET_AVX2 M1_NOINLINE void prepare_block_avx2(const void* srcv, bool f16, const at::Half* suh, float* dst, int k);
int quantize_row(const float* dst, int k, PreparedIn& p, int r, int slot, bool swz_int = false);
void prepare_rows(const MoeCpuMatrix& mat, const at::Half* src_f16, const float* src_f32, int src_stride,
                  const int* token_idx, int m, PreparedIn& p);
void transform_out(const MoeCpuMatrix& mat, float* tout, int m);

// Kernel tier entry points (each compiled in its own TU)
void run_tiles_scalar(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1);
void run_tiles_avx2(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
                    const KSlice* ks = nullptr);
M1_TARGET_AVX2 void finish_partials_avx2(const int32_t* raw, int parts, const PreparedIn& in, float* tout, int n,
                                         int n_base);
void run_tiles_avx_vnni(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
                        const KSlice* ks = nullptr);
void run_tiles_bw(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1);
void run_tiles_vnni(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1);
void run_tiles_vbmi(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
                    const KSlice* ks);
M1_TARGET_VBMI void finish_partials(const int32_t* raw, int parts, const PreparedIn& in, float* tout, int n,
                                    int n_base);

} // namespace exl3_moe_cpu

#endif
