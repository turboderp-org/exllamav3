#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))
#include "moe_mul1.h"
#include "moe_mul1_common.h"
#include "moe_mul1_pool.h"
#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef __linux__
#include <cerrno>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#else
// min/max macro suppression is handled globally (-DNOMINMAX in setup.py): this TU uses
// std::min/max/clamp throughout
#include <intrin.h>
#include <windows.h>
#pragma comment(lib, "Synchronization.lib")   // WaitOnAddress / WakeByAddressAll (Pool)
#endif

// CPU MoE expert GEMM coordinator for mul1 EXL3 tensors.
//
// The mul1 codebook is affine in a byte-sum: w(s) = (bytesum(s * 0x83DCD12D) - 510) * k_inv with
// k_inv = fp16(0x1eee). With int8 activations x8 and one scale q per input row:
//   sum_k w_kn x_k = k_inv * q * ( sum_k bytesum(s_kn * M) * x8_k  -  510 * sum_k x8_k )
// Accuracy matches the GPU int8-GEMV mode-2 class (~0.9% per-call output RMS). i32 accumulators
// are safe for k up to ~8192.
//
// Per-ISA tile kernels, input/output transforms, and the spin-parked worker pool live in their
// own translation units under exllamav3_ext/cpu/:
//   moe_mul1_prep.cpp   -- Hadamard-128, prepare_rows, quantize_row, transform_out
//   moe_mul1_scalar.cpp -- Scalar fallback kernel
//   moe_mul1_avx2.cpp     -- AVX2 native + band-2 planar + paired + split-K + fractional kernels
//   moe_mul1_avx_vnni.cpp -- 256-bit VEX AVX-VNNI band-2 planar + split-K kernels
//   moe_mul1_bw.cpp       -- AVX-512 BW + paired-row banded kernels
//   moe_mul1_vnni.cpp     -- AVX-512 VNNI banded kernels
//   moe_mul1_vbmi.cpp     -- AVX-512 VBMI byte-permute + split-K kernels
//   moe_mul1_pool.cpp     -- Physical-core topology and persistent spin-parked Pool
//   moe_mul1_bench.cpp    -- Sub-1s mini-benchmark for automatic tier selection

namespace exl3_moe_cpu {

namespace {

bool detect_avx_vnni_cpuid()
{
#if !M1_HAVE_AVX_VNNI
    return false;
#elif defined(__linux__)
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0), "c"(0));
    if (eax < 7) return false;
    __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7), "c"(1));
    return (eax & (1u << 4)) != 0;
#else
    return false;
#endif
#elif defined(_WIN32)
    int l0[4] = {};
    __cpuid(l0, 0);
    if (l0[0] < 7) return false;
    int l7_1[4] = {};
    __cpuidex(l7_1, 7, 1);
    return (l7_1[0] & (1 << 4)) != 0;
#else
    return false;
#endif
}

CpuFeatures detect_hw_features()
{
    CpuFeatures f{};
#if defined(__GNUC__) && defined(__linux__)
    const bool fma = __builtin_cpu_supports("fma");
    f.avx2_fma = __builtin_cpu_supports("avx2") && fma;
    f.avx_vnni = f.avx2_fma && detect_avx_vnni_cpuid();
    f.avx512_bw = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                  __builtin_cpu_supports("avx512vl") && fma;
    f.avx512_vnni = f.avx512_bw && __builtin_cpu_supports("avx512vnni");
    f.avx512_vbmi = f.avx512_vnni && __builtin_cpu_supports("avx512vbmi");
#else
    // __builtin_cpu_supports checks OS state-saving internally; this branch must do it by hand:
    // CPUID feature bits report hardware capability only, so without OSXSAVE + XCR0 checks a
    // hypervisor/OS that doesn't context-switch YMM/ZMM state would pass detection and fault at
    // the first vector instruction. FMA (leaf 1) mirrors the Linux branch's avx2+fma gate.
    int l0[4];
    __cpuid(l0, 0);
    if (l0[0] >= 7)
    {
        int l1[4];
        __cpuid(l1, 1);
        const bool osxsave = (l1[2] & (1u << 27)) != 0;
        const bool fma = (l1[2] & (1u << 12)) != 0;
        const uint64_t xcr0 = osxsave ? _xgetbv(0) : 0;
        const bool ymm_os = (xcr0 & 0x06) == 0x06;          // XMM + YMM state
        const bool zmm_os = (xcr0 & 0xe6) == 0xe6;          // + opmask, ZMM_Hi256, Hi16_ZMM
        int info[4];
        __cpuidex(info, 7, 0);
        const bool avx512 = (info[1] & (1u << 16)) && (info[1] & (1u << 30)) && (info[1] & (1u << 31));
        const bool vnni = (info[2] & (1u << 11)) != 0;
        const bool vbmi = (info[2] & (1u << 1)) != 0;
        const bool avx2 = (info[1] & (1u << 5)) != 0;
        f.avx2_fma = avx2 && fma && ymm_os;
        f.avx_vnni = f.avx2_fma && detect_avx_vnni_cpuid();
        f.avx512_bw = avx512 && fma && zmm_os;
        f.avx512_vnni = f.avx512_bw && vnni;
        f.avx512_vbmi = f.avx512_vnni && vbmi;
    }
#endif
    return f;
}

bool sup_scalar(const CpuFeatures&) { return true; }
bool sup_avx2(const CpuFeatures& f) { return f.avx2_fma; }
bool sup_avx_vnni(const CpuFeatures& f) { return f.avx_vnni; }
bool sup_bw(const CpuFeatures& f) { return f.avx512_bw; }
bool sup_vnni(const CpuFeatures& f) { return f.avx512_vnni; }
bool sup_vbmi(const CpuFeatures& f) { return f.avx512_vbmi; }

bool split_k_none(const MoeCpuMatrix&) { return false; }
bool split_k_avx2(const MoeCpuMatrix& mat) { return mat.swz && !mat.hb; }
bool split_k_vbmi(const MoeCpuMatrix& mat) { return mat.hb || mat.bits < 8; }

int swz_none(double, bool) { return 0; }
int swz_avx2(double K, bool frac)
{
    const int bits = static_cast<int>(K);
    if (K == bits && bits >= 1 && bits <= 8) return 2;
    if (frac && K == bits + 0.5 && bits >= 1 && bits <= 3) return 2;
    return 0;
}
int swz_avx512(double K, bool)
{
    const int bits = static_cast<int>(K);
    return bits != 8 ? 8 : 0;
}

int planar_none(double, bool) { return 0; }
int planar_avx2(double K, bool frac) { return swz_avx2(K, frac) == 2 ? 1 : 0; }

void run_scalar_wrap(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1, const KSlice*)
{
    run_tiles_scalar(mat, in, tout, m, tn0, tn1);
}
void run_bw_wrap(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1, const KSlice*)
{
    run_tiles_bw(mat, in, tout, m, tn0, tn1);
}
void run_vnni_wrap(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1, const KSlice*)
{
    run_tiles_vnni(mat, in, tout, m, tn0, tn1);
}

constexpr TierDesc g_tiers[NUM_ISAS] = {
    // isa              name           display_name       prep   swz2   vnni256 s32    dup    pair   supported     split_k       swz         planar       run                 finish
    { Isa::Scalar,    "scalar",      "scalar",          false, false, false,  true,  false, false, sup_scalar,   split_k_none, swz_none,   planar_none, run_scalar_wrap,    nullptr              },
    { Isa::Avx2,      "avx2",        "avx2",            true,  true,  false,  false, true,  true,  sup_avx2,     split_k_none, swz_avx2,   planar_avx2, run_tiles_avx2,     nullptr              },
    { Isa::Avx2Sk,    "avx2_sk",     "avx2-splitk",     true,  true,  false,  false, true,  true,  sup_avx2,     split_k_avx2, swz_avx2,   planar_avx2, run_tiles_avx2,     finish_partials_avx2 },
    { Isa::AvxVnni,   "avx_vnni",    "avx-vnni",        true,  true,  true,   false, true,  true,  sup_avx_vnni, split_k_none, swz_avx2,   planar_avx2, run_tiles_avx_vnni, nullptr              },
    { Isa::AvxVnniSk, "avx_vnni_sk", "avx-vnni-splitk", true,  true,  true,   false, true,  true,  sup_avx_vnni, split_k_avx2, swz_avx2,   planar_avx2, run_tiles_avx_vnni, finish_partials_avx2 },
    { Isa::Bw,        "bw",          "avx512-bw",       true,  false, false,  false, true,  true,  sup_bw,       split_k_none, swz_avx512, planar_none, run_bw_wrap,        nullptr              },
    { Isa::Vnni,      "vnni",        "avx512-vnni",     true,  false, false,  true,  false, false, sup_vnni,     split_k_none, swz_avx512, planar_none, run_vnni_wrap,      nullptr              },
    { Isa::Vbmi,      "vbmi",        "avx512-vbmi",     true,  false, false,  true,  false, false, sup_vbmi,     split_k_vbmi, swz_avx512, planar_none, run_tiles_vbmi,     finish_partials      },
};

std::string normalize_tier_str(const std::string& raw)
{
    size_t a = 0, b = raw.size();
    while (a < b && std::isspace(static_cast<unsigned char>(raw[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(raw[b - 1]))) --b;
    std::string s = raw.substr(a, b - a);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

const CpuFeatures g_hw = detect_hw_features();

const Isa g_max_isa = []{
    if (const char* e = std::getenv("EXL3_MOE_CPU_MAX_ISA"))
    {
        Isa cap;
        if (parse_isa_name(e, cap))
        {
            // ISA-family ceilings: capping at avx2 allows avx2 + avx2_sk; capping at avx_vnni
            // allows up to avx_vnni_sk. heuristic_isa() still picks the non-splitk baseline.
            if (cap == Isa::Avx2) return Isa::Avx2Sk;
            if (cap == Isa::AvxVnni) return Isa::AvxVnniSk;
            return cap;
        }
    }
    return Isa::Vbmi;
}();

Isa init_isa()
{
    // EXL3_MOE_CPU_TIER=auto|heuristic|scalar|avx2|avx2_sk|avx_vnni|avx_vnni_sk|bw|vnni|vbmi:
    //   auto (default): starts at heuristic on module import; MoeCpuHost runs the sub-1s
    //                   mini-benchmark on worker startup to pick the fastest supported tier.
    //   heuristic:      keeps the static highest-supported ranking (vbmi > vnni > bw > avx_vnni > avx2 > scalar).
    //   <tier name>:    pins that tier directly (falls back to heuristic if unsupported).
    if (const char* e = std::getenv("EXL3_MOE_CPU_TIER"))
    {
        const std::string s = normalize_tier_str(e);
        if (!s.empty() && s != "auto" && s != "heuristic")
        {
            Isa req;
            if (parse_isa_name(s, req))
            {
                if (tier_is_allowed(req)) return req;
                std::fprintf(stderr,
                    " !! EXL3_MOE_CPU_TIER=%s is not supported on this CPU (or exceeds EXL3_MOE_CPU_MAX_ISA); "
                    "falling back to %s\n", s.c_str(), tier_desc(heuristic_isa()).name);
            }
            else
            {
                std::fprintf(stderr,
                    " !! EXL3_MOE_CPU_TIER=%s unrecognized "
                    "(expected auto|heuristic|scalar|avx2|avx2_sk|avx_vnni|avx_vnni_sk|bw|vnni|vbmi); "
                    "falling back to %s\n", s.c_str(), tier_desc(heuristic_isa()).name);
            }
        }
    }
    return heuristic_isa();
}

} // namespace

const TierDesc& tier_desc(Isa isa) { return g_tiers[static_cast<int>(isa)]; }
const TierDesc& active_tier_desc() { return g_tiers[static_cast<int>(g_isa)]; }
const CpuFeatures& hw_features() { return g_hw; }

bool tier_is_allowed(Isa isa)
{
    return tier_desc(isa).supported(g_hw) && static_cast<int>(isa) <= static_cast<int>(g_max_isa);
}

Isa heuristic_isa()
{
    // Classic non-split-K heuristic ranking (split-K variants are evaluated by the auto benchmark
    // or selected explicitly via EXL3_MOE_CPU_TIER).
    static constexpr Isa kOrder[] = {
        Isa::Vbmi, Isa::Vnni, Isa::Bw, Isa::AvxVnni, Isa::Avx2, Isa::Scalar
    };
    for (Isa isa : kOrder)
        if (tier_is_allowed(isa)) return isa;
    return Isa::Scalar;
}

bool parse_isa_name(const std::string& raw, Isa& out)
{
    const std::string s = normalize_tier_str(raw);
    if (s == "scalar") { out = Isa::Scalar; return true; }
    if (s == "avx2") { out = Isa::Avx2; return true; }
    if (s == "avx2_sk" || s == "avx2-sk" || s == "avx2-splitk" || s == "avx2_splitk") { out = Isa::Avx2Sk; return true; }
    if (s == "avx_vnni" || s == "avx-vnni" || s == "avxvnni") { out = Isa::AvxVnni; return true; }
    if (s == "avx_vnni_sk" || s == "avx-vnni-sk" || s == "avx-vnni-splitk" || s == "avxvnni_sk") { out = Isa::AvxVnniSk; return true; }
    if (s == "bw" || s == "avx512bw" || s == "avx512-bw") { out = Isa::Bw; return true; }
    if (s == "vnni" || s == "avx512" || s == "avx512vnni" || s == "avx512-vnni") { out = Isa::Vnni; return true; }
    if (s == "vbmi" || s == "avx512vbmi" || s == "avx512-vbmi") { out = Isa::Vbmi; return true; }
    return false;
}

// Layout policy for AVX2 fractional packing is immutable after extension load.
// Opt-in: its first streamed use can require the existing GPU inverse ring.
const bool g_fractional_swizzle = []{
    const char* e = std::getenv("EXL3_MOE_CPU_FRACTIONAL_SWIZZLE");
    const char* swz = std::getenv("EXL3_MOE_CPU_SWIZZLE");
    return e && std::strcmp(e, "1") == 0 && !(swz && std::strcmp(swz, "0") == 0);
}();

Isa g_isa = init_isa();

} // namespace exl3_moe_cpu

namespace {

using namespace exl3_moe_cpu;

std::atomic<bool> g_prof_enabled { false };

// ks (split-K slice, see KSlice): VBMI tier only and never K8, which that tier routes to the VNNI
// kernels; decode_phase checks split_k_ok first
void run_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
               const KSlice* ks = nullptr)
{
    if (tn0 >= tn1) return;
    active_tier_desc().run_tiles(mat, in, tout, m, tn0, tn1, ks);
}

// -------------------------------------------------------------------------------------------
//   MoE Layer registry
// -------------------------------------------------------------------------------------------

std::vector<MoeCpuLayer*> g_layers;
std::mutex g_layers_mutex;

// -------------------------------------------------------------------------------------------
//   Forward driver
// -------------------------------------------------------------------------------------------

struct Chunk
{
    int expert;
    int m;
    int token[MAX_M];
    float weight[MAX_M];
};

struct PaddedCounter
{
    alignas(64) std::atomic<int> v;
};

struct ForwardCtx
{
    const MoeCpuLayer* layer;
    const MoeCpuMatrix* gates = nullptr;
    const MoeCpuMatrix* ups = nullptr;
    const MoeCpuMatrix* downs = nullptr;
    const at::Half* x;
    float* out;
    int m_total;
    const Chunk* chunks = nullptr;
    int num_chunks = 0;

    // workspace, per chunk (pointers into the persistent per-thread arena below: fresh
    // allocations per call cost more in first-touch page faults than the small phases do work)
    float* tout_g;       // chunks x MAX_SLOTS x I (quant space, then folded and transformed in place)
    float* tout_u;
    float* tout_d;       // chunks x m x H
    std::vector<PreparedIn> prep_g, prep_u, prep_d;

    // Single-token decode (decode_phase): completed GEMV groups per (chunk, 128-column block
    // of I) and per 128-column block of H
    std::atomic<int>* blk_done = nullptr;
    std::atomic<int>* out_done = nullptr;
    // Split-K: completed slices per 8-tile group (gate/up groups, then down groups) and the
    // slices' raw accumulators, 2 x 128 int32 per slice
    std::atomic<int>* grp_done_gu = nullptr;
    std::atomic<int>* grp_done_d = nullptr;
    int32_t* partials = nullptr;
    // Per phase: split-K slices per group, units, and one cursor per worker (decode_phase)
    int parts[2] = { 1, 1 };
    int units[2] = { 0, 0 };
    PaddedCounter* cursor = nullptr;

    int phase = 0;
};

struct ForwardArena
{
    std::vector<float> tin_g, tin_u, tin_d;
    std::vector<int32_t> splat_g, splat_u, splat_d;
    std::vector<int32_t> splat_dup_g, splat_dup_u, splat_dup_d;
    std::vector<float> tout_g, tout_u, tout_d;
    std::vector<PreparedIn> prep_g, prep_u, prep_d;
    std::unique_ptr<std::atomic<int>[]> counters;
    size_t num_counters = 0;
    std::vector<int32_t> partials;
    std::unique_ptr<PaddedCounter[]> cursors;
    size_t num_cursors = 0;
    // Reusable routing buckets & chunk list (eliminates per-layer heap allocations)
    std::vector<std::vector<std::pair<int, float>>> per_expert;
    std::vector<int> touched_experts;
    std::vector<Chunk> chunks;

    static ForwardArena& get()
    {
        static thread_local ForwardArena arena;
        return arena;
    }
};

// Gated: act(g) * u into g; gateless: relu2 applied to u in place. One out-of-line copy, so the
// whole-row (batched) and per-block (decode) callers vectorize the same way and agree bitwise
M1_NOINLINE void apply_activation(const MoeCpuLayer& L, float* g, float* u, size_t count)
{
    // Nonzero act_limit clamps the up path symmetrically and the activated gate
    // from above, BEFORE the multiply (matching the GPU act_mul kernels). DS4
    // ships swiglu_limit = 10 with plain silu: hidden states deep into a long
    // context push |u| into the thousands, and skipping the clamp here made
    // offloaded experts diverge arbitrarily far from their GPU-resident twins
    const float lim = L.act_limit != 0.0f
        ? L.act_limit : std::numeric_limits<float>::infinity();
    // The exponent is bounded: past 88.7 exp() overflows, and the division by infinity
    // that follows does not survive the reciprocal the compiler makes of it (NaN out of
    // a pre-activation that should give zero)
    const float exp_max = 80.0f;
    switch (L.activation) {
        case 0:
            for (size_t i = 0; i < count; ++i) {
                const float gv = g[i];
                const float av = std::min(gv / (1.0f + std::exp(std::min(-gv, exp_max))), lim);
                g[i] = av * std::clamp(u[i], -lim, lim);
            }
            break;
        case 1:
            for (size_t i = 0; i < count; ++i) {
                const float gv = g[i];
                const float cdf = 0.5f * (1.0f + std::erf(gv * 0.70710678f));
                const float av = std::min(gv * cdf, lim);
                g[i] = av * std::clamp(u[i], -lim, lim);
            }
            break;
        case 3: {
            // gpt-oss clamped swiglu: g = min(g, limit); a = (clamp(u, -l, l) + 1) * g *
            // sigmoid(1.702 * g)
            const float lim = L.act_limit;
            for (size_t i = 0; i < count; ++i) {
                const float gv = std::min(g[i], lim);
                const float uv = std::clamp(u[i], -lim, lim);
                g[i] = (uv + 1.0f) * gv / (1.0f + std::exp(std::min(-1.702f * gv, exp_max)));
            }
            break;
        }
        case 5: {
            // Inkling2 softcapped swiglu: softcap(g) * sigmoid(g) * softcap(u) with softcap(x, c) =
            // c * tanh(x / c), c = act_limit for the gate and act_limit2 for the up path. The
            // sigmoid sees the raw gate (matching softcap_swiglu_kernel_* on the GPU)
            const float lg = L.act_limit, lu = L.act_limit2;
            const float rg = 1.0f / lg, ru = 1.0f / lu;
            for (size_t i = 0; i < count; ++i) {
                const float gv = g[i];
                const float gc = lg * std::tanh(gv * rg);
                const float uc = lu * std::tanh(u[i] * ru);
                g[i] = gc * uc / (1.0f + std::exp(std::min(-gv, exp_max)));
            }
            break;
        }
        default:
            for (size_t i = 0; i < count; ++i) {
                const float uv = u[i] > 0.0f ? u[i] : 0.0f;
                u[i] = uv * uv;
            }
            break;
    }
}

// The GEMV over every row of a chunk, MAX_M at a time
inline void run_rows(const MoeCpuMatrix& mat, const PreparedIn& p, float* tout, int tn0, int tn1)
{
    run_tiles(mat, p, tout, std::min(p.rows, MAX_M), tn0, tn1);
    if (p.rows <= MAX_M) return;
    PreparedIn rest = p;
    rest.tin += static_cast<size_t>(MAX_M) * mat.k;
    rest.splat32 += static_cast<size_t>(MAX_M) * mat.k;
    if (rest.splat_dup) rest.splat_dup += static_cast<size_t>(MAX_M) * mat.k;
    if (rest.splat_pair) rest.splat_pair += static_cast<size_t>(MAX_M) * (mat.k / 2);
    for (int i = 0; i < MAX_M; ++i)
    {
        rest.q[i] = p.q[MAX_M + i];
        rest.sum_x8[i] = p.sum_x8[MAX_M + i];
    }
    run_tiles(mat, rest, tout + static_cast<size_t>(MAX_M) * mat.n, p.rows - MAX_M, tn0, tn1);
}

// GEMV rows back to token rows, columns [c0, c1) of n: the two rows of a wide token add up
inline void fold_rows(float* tout, const PreparedIn& p, int m, int n, int c0, int c1)
{
    for (int r = 0; r < m; ++r)
    {
        float* dst = tout + static_cast<size_t>(r) * n;
        const float* a = tout + static_cast<size_t>(p.slot[r]) * n;
        if (p.wide[r])
        {
            const float* b = a + n;
            for (int col = c0; col < c1; ++col) dst[col] = a[col] + b[col];
        }
        else if (p.slot[r] != r)
            std::memmove(dst + c0, a + c0, static_cast<size_t>(c1 - c0) * sizeof(float));
    }
}

// Assign this worker its share of a phase's `total` GEMVs (all of one width, tiles_n tiles),
// calling gemv(j, t0, t1) per tile range. Few GEMVs (decode, small batches; each expert read
// once): the GEMVs' tiles form one flat range, split evenly across workers in 8-tile groups so
// no piece crosses a group of its GEMV (the swizzled band kernels' invariant; 8-tile groups are
// also 2-tile aligned, covering the AVX2 group-2 layout. n % 128 == 0
// makes every tiles_n a multiple of 8). Many GEMVs (prefill): whole GEMVs strided across workers,
// so all workers stream the same expert's chunks together and L3 serves the repeats.
constexpr int FLAT_MAX_GEMVS_PER_WORKER = 4;

template <typename Gemv>
inline void assign_gemvs(int worker, int num_workers, int total, int tiles_n, Gemv gemv)
{
    if (total > FLAT_MAX_GEMVS_PER_WORKER * num_workers)
    {
        for (int j = worker; j < total; j += num_workers) gemv(j, 0, tiles_n);
        return;
    }
    const int64_t groups = static_cast<int64_t>(total) * (tiles_n / 8);
    const int f0 = static_cast<int>(groups * worker / num_workers) * 8;
    const int f1 = static_cast<int>(groups * (worker + 1) / num_workers) * 8;
    for (int j = f0 / tiles_n; j * tiles_n < f1; ++j)
        gemv(j, std::max(f0 - j * tiles_n, 0), std::min(f1 - j * tiles_n, tiles_n));
}

struct DecodeScratch
{
    std::vector<float> tin_g, tin_u;
    std::vector<int32_t> splat_g, splat_u, splat_d, dup_g, dup_u, dup_d, pair_g, pair_u, pair_d;
    PreparedIn pg{}, pu{}, pd{};

    // A chunk's token rows, each of which may take two GEMV rows (wide)
    static DecodeScratch& get(int H, int I)
    {
        static thread_local DecodeScratch s;
        auto grow = [](auto& v, size_t n) { if (v.size() < n) v.resize(n); };
        const size_t sh = static_cast<size_t>(MAX_SLOTS) * H, si = static_cast<size_t>(MAX_SLOTS) * I;
        grow(s.tin_g, sh); grow(s.tin_u, sh);
        grow(s.splat_g, sh); grow(s.splat_u, sh); grow(s.splat_d, si);
        grow(s.dup_g, sh); grow(s.dup_u, sh); grow(s.dup_d, si);
        grow(s.pair_g, sh / 2); grow(s.pair_u, sh / 2); grow(s.pair_d, si / 2);
        s.pg.tin = s.tin_g.data(); s.pg.splat32 = s.splat_g.data(); s.pg.splat_dup = s.dup_g.data();
        s.pu.tin = s.tin_u.data(); s.pu.splat32 = s.splat_u.data(); s.pu.splat_dup = s.dup_u.data();
        s.pd.splat32 = s.splat_d.data(); s.pd.splat_dup = s.dup_d.data();
        s.pg.splat_pair = s.pair_g.data(); s.pu.splat_pair = s.pair_u.data(); s.pd.splat_pair = s.pair_d.data();
        return s;
    }
};

// One 128-column block of a matrix's output transform, on token row v
inline void transform_out_block(const MoeCpuMatrix& mat, float* v, int block)
{
    MoeCpuMatrix part = mat;
    part.n = 128;
    part.svh += block;
    if (part.bias) part.bias += block;
    transform_out(part, v + block, 1);
}

// Gate/up block complete: output transforms, activation, and the down input's transform for
// those columns (the down quantization needs the whole row, see decode_phase)
void decode_gu_block(ForwardCtx& c, int j, int block)
{
    const MoeCpuLayer& L = *c.layer;
    const int I = L.interm_size;
    const int e = c.chunks[j].expert;
    const bool gated = c.gates != nullptr;
    for (int r = 0; r < c.chunks[j].m; ++r)
    {
        const size_t ro = static_cast<size_t>(r) * I;
        float* g = c.tout_g + static_cast<size_t>(j) * MAX_SLOTS * I + ro;
        float* u = c.tout_u + static_cast<size_t>(j) * MAX_SLOTS * I + ro;
        if (gated) transform_out_block(c.gates[e], g, block);
        transform_out_block(c.ups[e], u, block);
        apply_activation(L, g + block, u + block, 128);
        const float* a = gated ? g : u;
        prepare_block_avx2(a + block, false, c.downs[e].suh + block, c.prep_d[j].tin + ro + block, 128);
    }
}

// Down block complete for every chunk: output transform and routing-weighted accumulate, chunks
// in order. Shared with the five-phase path, which folds the wide rows here (fold); the decode
// path folds them right after each GEMV
void decode_out_block(ForwardCtx& c, int block, bool fold)
{
    const MoeCpuLayer& L = *c.layer;
    const int H = L.hidden_size;
    const int nc = c.num_chunks;
    for (int j = 0; j < nc; ++j)
    {
        const Chunk& ch = c.chunks[j];
        const MoeCpuMatrix& mat = c.downs[ch.expert];
        float* d = c.tout_d + static_cast<size_t>(j) * MAX_SLOTS * H;
        if (fold) fold_rows(d, c.prep_d[j], ch.m, H, block, block + 128);
        for (int r = 0; r < ch.m; ++r)
        {
            float* v = d + static_cast<size_t>(r) * H;
            float* dst = c.out + static_cast<size_t>(ch.token[r]) * H;
            transform_out_block(mat, v, block);
            for (int col = 0; col < 128; ++col)
                dst[block + col] += ch.weight[r] * v[block + col];
        }
    }
}

void forward_phase(void* vctx, int worker, int num_workers)
{
    ForwardCtx& c = *static_cast<ForwardCtx*>(vctx);
    const MoeCpuLayer& L = *c.layer;
    const int nc = c.num_chunks;
    const int H = L.hidden_size;
    const int I = L.interm_size;

    switch (c.phase) {

        case 0:
        {
            // Prepare gate and up inputs, distributed over (chunk, gate/up)
            const int gu = c.gates == nullptr ? 1 : 2;
            for (int j = worker; j < nc * gu; j += num_workers)
            {
                const Chunk& ch = c.chunks[j / gu];
                const bool up = gu == 1 || (j % gu);
                const MoeCpuMatrix& mat = up ? c.ups[ch.expert] : c.gates[ch.expert];
                PreparedIn& p = (up ? c.prep_u : c.prep_g)[j / gu];
                prepare_rows(mat, c.x, nullptr, H, ch.token, ch.m, p);
            }
            break;
        }

        case 1:
        {
            // Gate + up GEMVs (see assign_gemvs)
            const int gu = c.gates == nullptr ? 1 : 2;
            assign_gemvs(worker, num_workers, nc * gu, I / 16, [&](int j, int t0, int t1)
            {
                const Chunk& ch = c.chunks[j / gu];
                const bool up = gu == 1 || (j % gu);
                const MoeCpuMatrix& mat = up ? c.ups[ch.expert] : c.gates[ch.expert];
                const PreparedIn& p = (up ? c.prep_u : c.prep_g)[j / gu];
                float* tout = (up ? c.tout_u : c.tout_g) + static_cast<size_t>(j / gu) * MAX_SLOTS * I;
                run_rows(mat, p, tout, t0, t1);
            });
            break;
        }

        case 2:
        {
            // Output transform for gate/up, activation, prepare down input; per chunk. Gated: act(g)
            // * u accumulated into g; gateless: relu2 applied to u in place
            const bool gated = c.gates != nullptr;
            for (int j = worker; j < nc; j += num_workers) {
                const Chunk& ch = c.chunks[j];
                float* g = c.tout_g + static_cast<size_t>(j) * MAX_SLOTS * I;
                float* u = c.tout_u + static_cast<size_t>(j) * MAX_SLOTS * I;
                if (gated)
                {
                    fold_rows(g, c.prep_g[j], ch.m, I, 0, I);
                    transform_out(c.gates[ch.expert], g, ch.m);
                }
                fold_rows(u, c.prep_u[j], ch.m, I, 0, I);
                transform_out(c.ups[ch.expert], u, ch.m);
                const size_t count = static_cast<size_t>(ch.m) * I;
                float* a = gated ? g : u;
                apply_activation(L, g, u, count);
                static const int idx4[MAX_M] = {0, 1, 2, 3};   // (token rows, after the fold)
                prepare_rows(c.downs[ch.expert], nullptr, a, I, idx4, ch.m, c.prep_d[j]);
            }
            break;
        }

        case 3:
        {
            // Down GEMVs
            assign_gemvs(worker, num_workers, nc, H / 16, [&](int j, int t0, int t1)
            {
                const Chunk& ch = c.chunks[j];
                float* tout = c.tout_d + static_cast<size_t>(j) * MAX_SLOTS * H;
                run_rows(c.downs[ch.expert], c.prep_d[j], tout, t0, t1);
            });
            break;
        }

        case 4:
        {
            // Single-token decode: each worker owns complete 128-column Hadamard blocks
            // and accumulates them directly. No other worker touches those output columns,
            // so phase 5 and its barrier are unnecessary. Keep the batched path below.
            if (c.m_total == 1)
            {
                const int b0 = (H / 128) * worker / num_workers;
                const int b1 = (H / 128) * (worker + 1) / num_workers;
                for (int block = b0 * 128; block < b1 * 128; block += 128)
                    decode_out_block(c, block, true);
                break;
            }
            // Down output transform (per chunk), then weighted accumulate into out, partitioned
            // over hidden columns so overlapping token rows are race-free
            for (int j = worker; j < nc; j += num_workers) {
                const Chunk& ch = c.chunks[j];
                float* d = c.tout_d + static_cast<size_t>(j) * MAX_SLOTS * H;
                fold_rows(d, c.prep_d[j], ch.m, H, 0, H);
                transform_out(c.downs[ch.expert], d, ch.m);
            }
            break;
        }

        case 5:
        {
            const int c0 = H * worker / num_workers;
            const int c1 = H * (worker + 1) / num_workers;
            for (int j = 0; j < nc; ++j) {
                const Chunk& ch = c.chunks[j];
                const float* d = c.tout_d + static_cast<size_t>(j) * MAX_SLOTS * H;
                for (int r = 0; r < ch.m; ++r) {
                    float* dst = c.out + static_cast<size_t>(ch.token[r]) * H;
                    const float* src = d + static_cast<size_t>(r) * H;
                    const float w = ch.weight[r];
                    for (int col = c0; col < c1; ++col)
                        dst[col] += w * src[col];
                }
            }
            break;
        }
    }
}

// A job in two dispatches, gate/up and down (see exl3_moe_cpu_forward_raw).
// Splitting the five-phase schedule into separate preparation phases handed every prepared
// input from the worker that wrote it to all the workers that read it, and most of those
// phases' time went to moving cache lines between cores rather than to arithmetic. Here
// each worker prepares the inputs of its own GEMVs in thread-private buffers (the gate/up
// preparation is repeated by each worker touching that expert, the down quantization reads
// the shared transformed row), and the block-local steps between the GEMVs (output
// transform, activation, the down input's transform; the final transform and accumulate)
// run on whichever worker completes a 128-column block last. Same arithmetic in the same
// order as the five-phase path, so the results agree bitwise
inline bool split_k_ok(const MoeCpuMatrix& mat) { return active_tier_desc().supports_split_k(mat); }

// Split-K slices per 8-tile group for a decode phase of `groups` groups on nw workers. Small
// jobs have fewer groups than workers, or a few more: whole groups would leave workers idle or
// give some of them one group more than the rest, so each group is split in P slices along k
// (KSlice), each a sequential run of the group's packed stream, summed exactly by whichever
// worker completes the group. P minimizes the busiest worker's share, with a small cost per
// slice
int decode_parts(int groups, int nw, bool split_ok)
{
    if (!split_ok) return 1;
    int best_p = 1;
    float best = 1e30f;
    for (int p = 1; p <= 4; p *= 2)
    {
        const int per_worker = (groups * p + nw - 1) / nw;
        const float cost = per_worker * (1.0f / p + 0.03f);
        if (cost < best) { best = cost; best_p = p; }
    }
    return best_p;
}

void decode_phase(void* vctx, int worker, int num_workers)
{
    ForwardCtx& c = *static_cast<ForwardCtx*>(vctx);
    const MoeCpuLayer& L = *c.layer;
    const int H = L.hidden_size;
    const int I = L.interm_size;
    DecodeScratch& s = DecodeScratch::get(H, I);

    // Units (a group, or one of its P split-K slices, see decode_parts) are split evenly over
    // the workers as one flat range, each worker taking its own from the front through its
    // cursor. Then it takes what is left of the others' ranges through theirs: the slowest
    // worker of a phase is a different one every job (memory-side stragglers), which no static
    // split can balance. A unit's result does not depend on who computes it
    const int P = c.parts[c.phase];
    const int total = c.units[c.phase];
    PaddedCounter* cur = c.cursor + c.phase * num_workers;
    auto end_of = [&](int w) { return static_cast<int>(static_cast<int64_t>(total) * (w + 1) / num_workers); };
    auto claim = [&](int w)
    {
        const int e = end_of(w);
        if (cur[w].v.load(std::memory_order_relaxed) >= e) return -1;
        const int u = cur[w].v.fetch_add(1, std::memory_order_relaxed);
        return u < e ? u : -1;
    };
    auto run_units = [&](auto&& unit)
    {
        for (int u; (u = claim(worker)) >= 0;) unit(u);
        for (int k = 1; k < num_workers; ++k)
            for (int u; (u = claim((worker + k) % num_workers)) >= 0;) unit(u);
    };

    if (c.phase == 0)
    {
        // Gate and up groups of a block are adjacent, so a worker usually completes both and
        // finishes the block itself
        const int gu = c.gates == nullptr ? 1 : 2;
        const int nb = I / 128;
        int prep_j[2] = { -1, -1 };
        run_units([&](int id)
        {
            const int gid = id / P;
            const int j = gid / (nb * gu);
            const int b = (gid % (nb * gu)) / gu;
            const bool up = gu == 1 || (gid % gu);
            const Chunk& ch = c.chunks[j];
            const MoeCpuMatrix& mat = up ? c.ups[ch.expert] : c.gates[ch.expert];
            PreparedIn& p = up ? s.pu : s.pg;
            if (prep_j[up] != j)
            {
                prepare_rows(mat, c.x, nullptr, H, ch.token, ch.m, p);
                prep_j[up] = j;
            }
            float* tout = (up ? c.tout_u : c.tout_g) + static_cast<size_t>(j) * MAX_SLOTS * I;
            if (P == 1)
                run_rows(mat, p, tout, b * 8, b * 8 + 8);
            else
            {
                const int tk = mat.k / 16;
                const int part = id % P;
                const KSlice ks { tk * part / P, tk * (part + 1) / P, b * 8, c.partials + static_cast<size_t>(id) * 256 };
                run_tiles(mat, p, nullptr, p.rows, b * 8, b * 8 + 8, &ks);
                if (c.grp_done_gu[gid].fetch_add(1, std::memory_order_acq_rel) != P - 1) return;
                active_tier_desc().finish_partials(c.partials + static_cast<size_t>(gid) * P * 256, P, p, tout, I, b * 8);
            }
            fold_rows(tout, p, ch.m, I, b * 128, b * 128 + 128);
            if (c.blk_done[j * nb + b].fetch_add(1, std::memory_order_acq_rel) == gu - 1)
                decode_gu_block(c, j, b * 128);
        });
    }
    else
    {
        const int nc = c.num_chunks;
        const int nb = H / 128;
        int prep_j = -1;
        run_units([&](int id)
        {
            const int gid = id / P;
            const int j = gid / nb;
            const int b = gid % nb;
            const Chunk& ch = c.chunks[j];
            const MoeCpuMatrix& mat = c.downs[ch.expert];
            if (prep_j != j)
            {
                s.pd.tin = c.prep_d[j].tin;
                int slot = 0;
                for (int r = 0; r < ch.m; ++r)
                    slot = quantize_row(s.pd.tin + static_cast<size_t>(r) * I, I, s.pd, r, slot, mat.swz && !mat.hb);
                s.pd.rows = slot;
                prep_j = j;
            }
            float* tout = c.tout_d + static_cast<size_t>(j) * MAX_SLOTS * H;
            if (P == 1)
                run_rows(mat, s.pd, tout, b * 8, b * 8 + 8);
            else
            {
                const int tk = mat.k / 16;
                const int part = id % P;
                const KSlice ks { tk * part / P, tk * (part + 1) / P, b * 8, c.partials + static_cast<size_t>(id) * 256 };
                run_tiles(mat, s.pd, nullptr, s.pd.rows, b * 8, b * 8 + 8, &ks);
                if (c.grp_done_d[gid].fetch_add(1, std::memory_order_acq_rel) != P - 1) return;
                active_tier_desc().finish_partials(c.partials + static_cast<size_t>(gid) * P * 256, P, s.pd, tout, H, b * 8);
            }
            fold_rows(tout, s.pd, ch.m, H, b * 128, b * 128 + 128);
            if (c.out_done[b].fetch_add(1, std::memory_order_acq_rel) == nc - 1)
                decode_out_block(c, b * 128, false);
        });
    }
}

} // namespace

static const MoeCpuLayer* get_layer(int64_t handle);

namespace {

std::mutex g_cold_fd_mu;
std::unordered_map<std::string, int> g_cold_fds;

int cold_get_fd(const std::string& path)
{
#ifdef __linux__
    std::lock_guard<std::mutex> lock(g_cold_fd_mu);
    auto it = g_cold_fds.find(path);
    if (it != g_cold_fds.end()) return it->second;
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    TORCH_CHECK(fd >= 0, "cold pool: failed to open ", path, " (errno=", errno, ")");
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    g_cold_fds.emplace(path, fd);
    return fd;
#else
    TORCH_CHECK(false, "cold pool disk streaming is only supported on Linux");
    return -1;
#endif
}

inline void pread_exact(int fd, void* dst, size_t bytes, int64_t offset, bool dontneed)
{
#ifdef __linux__
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes)
    {
        ssize_t r = ::pread(fd, p + done, bytes - done, static_cast<off_t>(offset + done));
        if (r < 0)
        {
            if (errno == EINTR) continue;
            TORCH_CHECK(false, "cold pool: pread failed (errno=", errno, ")");
        }
        TORCH_CHECK(r > 0, "cold pool: unexpected EOF at offset ", offset + static_cast<int64_t>(done));
        done += static_cast<size_t>(r);
    }
    if (dontneed && bytes >= 4096)
    {
        const off_t page_mask = ~static_cast<off_t>(4095);
        const off_t beg = (static_cast<off_t>(offset) + 4095) & page_mask;
        const off_t end = (static_cast<off_t>(offset + bytes)) & page_mask;
        if (end > beg)
            ::posix_fadvise(fd, beg, end - beg, POSIX_FADV_DONTNEED);
    }
#else
    (void) fd; (void) dst; (void) bytes; (void) offset; (void) dontneed;
    TORCH_CHECK(false, "cold pool disk streaming is only supported on Linux");
#endif
}

// Byte-for-byte C++ equivalent of _copy_repacked in moe_cpu_host.py.
void repack_trellis_cpu(uint16_t* dst, const uint16_t* src, int tk, int tn, int ps, int group, int planar)
{
    if (!group)
    {
        std::memcpy(dst, src, static_cast<size_t>(tk) * tn * ps * sizeof(uint16_t));
        return;
    }
    TORCH_CHECK(tn % group == 0, "repack_trellis_cpu: tn=", tn, " not divisible by group=", group);
    const size_t tile_elems = static_cast<size_t>(ps);
    if (!planar)
    {
        for (int kt = 0; kt < tk; ++kt)
        {
            for (int nt = 0; nt < tn; ++nt)
            {
                const int g = nt / group;
                const int m = nt % group;
                const uint16_t* st = src + (static_cast<size_t>(kt) * tn + nt) * tile_elems;
                uint16_t* dt = dst + ((static_cast<size_t>(g) * tk + kt) * group + m) * tile_elems;
                std::memcpy(dt, st, tile_elems * sizeof(uint16_t));
            }
        }
        return;
    }
    if (ps % 16 == 8)
    {
        TORCH_CHECK(group == 2, "repack_trellis_cpu: fractional planar layout requires group 2");
        const int q = ps / 8;
        for (int kt = 0; kt < tk; ++kt)
        {
            for (int nt = 0; nt < tn; ++nt)
            {
                const int g = nt / group;
                const int m = nt % group;
                const uint16_t* st = src + (static_cast<size_t>(kt) * tn + nt) * tile_elems;
                uint16_t* dt = dst + ((static_cast<size_t>(g) * tk + kt) * group + m) * tile_elems;
                for (int p = 0; p < q; ++p)
                    for (int l = 0; l < 8; ++l)
                        dt[p * 8 + l] = st[(l * q + p) ^ 1];
            }
        }
        return;
    }
    const int bits = ps / 16;
    for (int kt = 0; kt < tk; ++kt)
    {
        for (int nt = 0; nt < tn; ++nt)
        {
            const int g = nt / group;
            const int m = nt % group;
            const uint32_t* st = reinterpret_cast<const uint32_t*>(src + (static_cast<size_t>(kt) * tn + nt) * tile_elems);
            uint32_t* dt = reinterpret_cast<uint32_t*>(dst + ((static_cast<size_t>(g) * tk + kt) * group + m) * tile_elems);
            for (int lane = 0; lane < 8; ++lane)
                for (int pl = 0; pl < bits; ++pl)
                    dt[pl * 8 + lane] = st[lane * bits + pl];
        }
    }
}
struct StageCtx
{
    const MoeCpuLayer* layer;
    const uint32_t* ids;
    int count;
    uint8_t* dst;
};

inline size_t trellis_bytes(const MoeCpuMatrix& m)
{
    return static_cast<size_t>(m.k / 16) * (m.n / 16) * tile_u16(m.bits, m.hb != 0) * 2;
}

inline size_t align64_sz(size_t x) { return (x + 63) & ~size_t(63); }

void cold_load_proj(uint8_t* dst, const MoeCpuMatrix& m, const ColdProjSrc& src, std::vector<uint8_t>& raw, bool dontneed)
{
    const size_t bytes = trellis_bytes(m);
    TORCH_CHECK(src.fd >= 0 && src.bytes == bytes, "cold pool: mismatched bytesize expected ", bytes, " got ", src.bytes);
    const double K = m.bits + (m.hb ? 0.5 : 0.0);
    const int group = m.swz ? exl3_moe_cpu_swizzle_group(K) : 0;
    const int planar = group ? exl3_moe_cpu_planar_layout(K) : 0;
    if (!group)
    {
        pread_exact(src.fd, dst, bytes, src.offset, dontneed);
        return;
    }
    if (raw.size() < bytes) raw.resize(bytes);
    pread_exact(src.fd, raw.data(), bytes, src.offset, dontneed);
    const int ps = 16 * m.bits + (m.hb ? 8 : 0);
    repack_trellis_cpu(reinterpret_cast<uint16_t*>(dst), reinterpret_cast<const uint16_t*>(raw.data()),
                       m.k / 16, m.n / 16, ps, group, planar);
}

void cold_load_slot(ColdSlot& slot, const MoeCpuLayer* layer, int e, const ColdExpertEntry& ent, bool dontneed)
{
    const bool gated = ent.gated;
    const size_t gb = gated ? trellis_bytes(layer->gates[e]) : 0;
    const size_t ub = trellis_bytes(layer->ups[e]);
    const size_t db = trellis_bytes(layer->downs[e]);
    slot.off_g = 0;
    slot.off_u = gated ? align64_sz(gb) : 0;
    slot.off_d = align64_sz(slot.off_u + ub);
    const size_t need = slot.off_d + db;
    if (slot.buf.size() < need) slot.buf.resize(need);
    thread_local std::vector<uint8_t> tls_raw;
    if (gated) cold_load_proj(slot.buf.data() + slot.off_g, layer->gates[e], ent.g, tls_raw, dontneed);
    cold_load_proj(slot.buf.data() + slot.off_u, layer->ups[e], ent.u, tls_raw, dontneed);
    cold_load_proj(slot.buf.data() + slot.off_d, layer->downs[e], ent.d, tls_raw, dontneed);
}

void cold_stage_matrix(const MoeCpuLayer* layer, int e, int mi, const MoeCpuMatrix& m, uint8_t* dst)
{
    ColdPool* pool = layer->cold.get();
    const size_t bytes = trellis_bytes(m);
    const bool gated = !layer->gates.empty();
    int hit_slot = -1;
    {
        std::lock_guard<std::mutex> lk(pool->mu);
        for (int s = 0; s < static_cast<int>(pool->slots.size()); ++s)
        {
            if (pool->slots[s].expert_id == e)
            {
                pool->slots[s].pin_count++;
                hit_slot = s;
                break;
            }
        }
    }
    if (hit_slot >= 0)
    {
        const ColdSlot& sl = pool->slots[hit_slot];
        const size_t off = (gated && mi == 0) ? sl.off_g : (mi == (gated ? 1 : 0) ? sl.off_u : sl.off_d);
        std::memcpy(dst, sl.buf.data() + off, bytes);
        {
            std::lock_guard<std::mutex> lk(pool->mu);
            pool->slots[hit_slot].pin_count--;
        }
        pool->cv.notify_all();
        return;
    }
    ColdExpertEntry ent;
    {
        std::lock_guard<std::mutex> lk(pool->mu);
        TORCH_CHECK(static_cast<size_t>(e) < pool->entries.size() && pool->entries[e].active,
                    "cold pool: inactive cold expert ", e);
        ent = pool->entries[e];
    }
    const ColdProjSrc& src = (gated && mi == 0) ? ent.g : (mi == (gated ? 1 : 0) ? ent.u : ent.d);
    thread_local std::vector<uint8_t> tls_raw;
    cold_load_proj(dst, m, src, tls_raw, pool->dontneed);
}

void cold_acquire_wave(
    ColdPool* pool,
    const MoeCpuLayer* layer,
    const std::vector<int>& cold_ids,
    std::vector<int>& out_slots
)
{
    out_slots.resize(cold_ids.size());
    std::vector<std::pair<int, ColdExpertEntry>> to_load;
    {
        std::unique_lock<std::mutex> lk(pool->mu);
        for (size_t i = 0; i < cold_ids.size(); ++i)
        {
            const int e = cold_ids[i];
            int found = -1;
            for (int s = 0; s < static_cast<int>(pool->slots.size()); ++s)
            {
                if (pool->slots[s].expert_id == e)
                {
                    found = s;
                    break;
                }
            }
            if (found >= 0)
            {
                pool->slots[found].pin_count++;
                pool->slots[found].lru_tick = ++pool->tick;
                out_slots[i] = found;
                continue;
            }
            int victim = -1;
            while (victim < 0)
            {
                uint64_t best_tick = std::numeric_limits<uint64_t>::max();
                for (int s = 0; s < static_cast<int>(pool->slots.size()); ++s)
                {
                    if (pool->slots[s].pin_count == 0 && pool->slots[s].lru_tick < best_tick)
                    {
                        best_tick = pool->slots[s].lru_tick;
                        victim = s;
                    }
                }
                if (victim < 0) pool->cv.wait(lk);
            }
            pool->slots[victim].expert_id = -1;
            pool->slots[victim].pin_count = 1;
            pool->slots[victim].lru_tick = ++pool->tick;
            out_slots[i] = victim;
            TORCH_CHECK(static_cast<size_t>(e) < pool->entries.size() && pool->entries[e].active,
                        "cold pool: inactive cold expert ", e);
            to_load.emplace_back(static_cast<int>(i), pool->entries[e]);
        }
    }
    if (!to_load.empty())
    {
        for (const auto& item : to_load)
        {
            const int wi = item.first;
            const int e = cold_ids[wi];
            const int sidx = out_slots[wi];
            cold_load_slot(pool->slots[sidx], layer, e, item.second, pool->dontneed);
        }
        {
            std::lock_guard<std::mutex> lk(pool->mu);
            for (const auto& item : to_load)
                pool->slots[out_slots[item.first]].expert_id = cold_ids[item.first];
        }
        pool->cv.notify_all();
    }
}

void cold_release_wave(ColdPool* pool, const std::vector<int>& held_slots)
{
    if (!pool || held_slots.empty()) return;
    {
        std::lock_guard<std::mutex> lk(pool->mu);
        for (int sidx : held_slots)
        {
            if (sidx >= 0 && sidx < static_cast<int>(pool->slots.size()) && pool->slots[sidx].pin_count > 0)
                pool->slots[sidx].pin_count--;
        }
    }
    pool->cv.notify_all();
}

struct ColdPinGuard
{
    ColdPool* pool = nullptr;
    std::vector<int> held;
    ~ColdPinGuard() { cold_release_wave(pool, held); }
};

// Staged bytes are copied verbatim, packed or not: the GPU restores the native tile order (and
// in-tile dword/halfword order) after the DMA (moe_unswizzle_trellis), which is one read + one write at VRAM
// bandwidth instead of tiles_k * groups scattered memcpys here. Un-swizzling on the stager thread measured as the
// whole VBMI-vs-VNNI prefill gap on a fully streamed 119B model (~17% at 32K).
inline void stage_copy_trellis(uint8_t* dst, const MoeCpuMatrix& m)
{
    std::memcpy(dst, m.trellis, trellis_bytes(m));
}

void stage_phase(void* vctx, int worker, int num_workers)
{
    StageCtx& c = *static_cast<StageCtx*>(vctx);
    const bool gated = !c.layer->gates.empty();
    const int nmat = gated ? 3 : 2;
    // Each (expert, matrix) is one unit; offsets accumulate expert-major in g, u, d order
    const size_t gb = gated ? trellis_bytes(c.layer->gates[0]) : 0;
    const size_t ub = trellis_bytes(c.layer->ups[0]);
    const size_t db = trellis_bytes(c.layer->downs[0]);
    const size_t per_expert = gb + ub + db;
    for (int u = worker; u < c.count * nmat; u += num_workers)
    {
        const int e = c.ids[u / nmat];
        const int mi = u % nmat;
        size_t off = static_cast<size_t>(u / nmat) * per_expert;
        const MoeCpuMatrix* m;
        int mi_kind;
        if (gated && mi == 0)           { m = &c.layer->gates[e]; mi_kind = 0; }
        else if (mi == (gated ? 1 : 0)) { m = &c.layer->ups[e]; off += gb; mi_kind = 1; }
        else                            { m = &c.layer->downs[e]; off += gb + ub; mi_kind = 2; }
        if (c.layer->cold && static_cast<size_t>(e) < c.layer->is_cold.size() && c.layer->is_cold[e])
            cold_stage_matrix(c.layer, e, mi_kind, *m, c.dst + off);
        else
            stage_copy_trellis(c.dst + off, *m);
    }
}

} // namespace

static MoeCpuLayer* get_layer_mut(int64_t handle)
{
    std::lock_guard<std::mutex> lock(g_layers_mutex);
    TORCH_CHECK(handle >= 0 && handle < static_cast<int64_t>(g_layers.size()) && g_layers[handle], "invalid CPU MoE layer handle");
    return g_layers[handle];
}

static const MoeCpuLayer* get_layer(int64_t handle)
{
    return get_layer_mut(handle);
}

void exl3_moe_cpu_set_prof(bool enabled)
{
    g_prof_enabled.store(enabled, std::memory_order_relaxed);
}

void exl3_moe_cpu_stage_experts
(
    int64_t handle,
    const uint32_t* expert_ids,
    int count,
    uint8_t* dst,
    int threads
)
{
    // Runs on the worker's stager thread, concurrently with compute jobs on the pool: use
    // scratch threads, never the shared pool. A few threads saturate memcpy DRAM bandwidth.
    StageCtx ctx { get_layer(handle), expert_ids, count, dst };
    const bool gated = !ctx.layer->gates.empty();
    int units = count * (gated ? 3 : 2);
    int nt = std::min(threads > 0 ? threads : 1, units);
    if (nt <= 1)
    {
        stage_phase(&ctx, 0, 1);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(nt);
    for (int i = 0; i < nt; ++i)
        ts.emplace_back(stage_phase, &ctx, i, nt);
    for (auto& t : ts)
        t.join();
}

bool exl3_moe_cpu_has_avx2() { return g_isa != Isa::Scalar; }
bool exl3_moe_cpu_has_avx512_bw() { return g_isa >= Isa::Bw; }
bool exl3_moe_cpu_has_avx512_vnni() { return g_isa >= Isa::Vnni; }
bool exl3_moe_cpu_has_avx512_vbmi() { return g_isa == Isa::Vbmi; }

std::string exl3_moe_cpu_active_tier() { return active_tier_desc().name; }
std::string exl3_moe_cpu_active_tier_display() { return active_tier_desc().display_name; }

std::vector<std::string> exl3_moe_cpu_supported_tiers()
{
    std::vector<std::string> out;
    for (int i = 0; i < NUM_ISAS; ++i)
    {
        const Isa isa = static_cast<Isa>(i);
        if (tier_is_allowed(isa)) out.emplace_back(tier_desc(isa).name);
    }
    return out;
}

namespace exl3_moe_cpu {
bool has_live_layers()
{
    std::lock_guard<std::mutex> lock(g_layers_mutex);
    for (const MoeCpuLayer* l : g_layers)
        if (l != nullptr) return true;
    return false;
}
} // namespace exl3_moe_cpu

void exl3_moe_cpu_select_tier(const std::string& tier)
{
    std::lock_guard<std::mutex> lock(g_layers_mutex);
    for (const MoeCpuLayer* l : g_layers)
        TORCH_CHECK(l == nullptr, "exl3_moe_cpu_select_tier: cannot change tier while CPU MoE layers are registered");

    std::string s = tier;
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    s = s.substr(a, b - a);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    if (s == "heuristic")
    {
        g_isa = heuristic_isa();
        return;
    }
    Isa target;
    TORCH_CHECK(parse_isa_name(s, target),
                "exl3_moe_cpu_select_tier: unknown tier '", tier,
                "' (expected heuristic|scalar|avx2|avx2_sk|avx_vnni|avx_vnni_sk|bw|vnni|vbmi)");
    TORCH_CHECK(tier_is_allowed(target),
                "exl3_moe_cpu_select_tier: tier '", tier,
                "' is not supported on this CPU (or exceeds EXL3_MOE_CPU_MAX_ISA)");
    g_isa = target;
}

// Packed-layout rules (see moe_mul1.h). Band-8 feeds the AVX-512 band kernels (bw/vnni/vbmi
// share the structure); K8 is exempt (it routes to the dword kernel, which gains nothing);
// half rates ride the hb template instances there. Band-2 + planar feeds the AVX2 kernels
// (avx2_swz2_pair, avx2_swz2), which measure above native at every integer rate (see the
// avx2_swz2 header comment); half rates use chronological halfword planes only when opted in.
int exl3_moe_cpu_swizzle_group(double K)
{
    return active_tier_desc().swizzle_group(K, g_fractional_swizzle);
}

int exl3_moe_cpu_planar_layout(double K)
{
    return active_tier_desc().planar_layout(K, g_fractional_swizzle);
}

static MoeCpuMatrix make_matrix
(
    const at::Tensor& trellis,
    const at::Tensor& suh,
    const at::Tensor& svh,
    const at::Tensor* bias,
    bool swizzled
)
{
    const bool is_cold_stub = (trellis.dim() == 4 && trellis.size(0) == 0);
    TORCH_CHECK(trellis.device().is_cpu(), "trellis must be CPU");
    if (!is_cold_stub)
    {
        TORCH_CHECK(trellis.is_contiguous(), "trellis must be contiguous CPU");
        TORCH_CHECK(trellis.dim() == 3, "trellis must be [k/16, n/16, 16K], 16K + 8 at a half-integer rate");
    }
    MoeCpuMatrix m;
    m.trellis = is_cold_stub ? nullptr : reinterpret_cast<const uint16_t*>(trellis.data_ptr());
    m.suh = reinterpret_cast<const at::Half*>(suh.data_ptr());
    m.svh = reinterpret_cast<const at::Half*>(svh.data_ptr());
    m.bias = bias ? reinterpret_cast<const at::Half*>(bias->data_ptr()) : nullptr;
    m.k = static_cast<int>(trellis.size(is_cold_stub ? 1 : 0)) * 16;
    m.n = static_cast<int>(trellis.size(is_cold_stub ? 2 : 1)) * 16;
    const int tile_w = static_cast<int>(trellis.size(is_cold_stub ? 3 : 2));
    m.bits = tile_w / 16;
    m.hb = tile_w % 16 == 8 ? 1 : 0;
    TORCH_CHECK(tile_w % 16 == 0 || (m.hb && m.bits <= 3), "unsupported trellis tile width ", tile_w);
    // The caller repacks each tensor with the group exl3_moe_cpu_swizzle_group returns for
    // this matrix's rate; apply the same rule here so the flag matches the bytes per tensor
    m.swz = swizzled && exl3_moe_cpu_swizzle_group(tile_w / 16.0) ? 1 : 0;
    TORCH_CHECK(m.bits >= 1 && m.bits <= 8, "CPU MoE requires K in [1, 8]");
    TORCH_CHECK(m.k % 128 == 0 && m.n % 128 == 0, "dims must be divisible by 128");
    TORCH_CHECK(m.k > 0 && m.n > 0, "CPU MoE: empty expert weight dimension");
    TORCH_CHECK(m.k <= 8192, "k too large for i32 accumulation");
    return m;
}

int64_t exl3_moe_cpu_make_layer
(
    const std::vector<at::Tensor>& gate_trellis,
    const std::vector<at::Tensor>& gate_suh,
    const std::vector<at::Tensor>& gate_svh,
    const std::vector<at::Tensor>& up_trellis,
    const std::vector<at::Tensor>& up_suh,
    const std::vector<at::Tensor>& up_svh,
    const std::vector<at::Tensor>& down_trellis,
    const std::vector<at::Tensor>& down_suh,
    const std::vector<at::Tensor>& down_svh,
    const std::vector<at::Tensor>& gate_bias,
    const std::vector<at::Tensor>& up_bias,
    const std::vector<at::Tensor>& down_bias,
    int64_t activation,
    double act_limit,
    double act_limit2,
    int64_t swizzled
)
{
    auto layer_owner = std::make_unique<MoeCpuLayer>();
    MoeCpuLayer* layer = layer_owner.get();
    const bool swz = swizzled != 0;
    const size_t E = up_trellis.size();
    const bool gated = !gate_trellis.empty();
    TORCH_CHECK(E > 0, "exl3_moe_cpu_make_layer: no experts");
    TORCH_CHECK(down_trellis.size() == E && (!gated || gate_trellis.size() == E), "expert count mismatch");
    TORCH_CHECK(gated ? (activation == 0 || activation == 1 || activation == 3 || activation == 5) : activation == 2,
                "gated experts take silu/gelu/swiglu_oai/swiglu_softcap, gateless take relu2");
    TORCH_CHECK(activation != 5 || (act_limit > 0.0 && act_limit2 > 0.0), "swiglu_softcap: both limits must be positive");
    TORCH_CHECK(gate_bias.empty() || gate_bias.size() == E, "gate bias count mismatch");
    TORCH_CHECK(up_bias.empty() || up_bias.size() == E, "up bias count mismatch");
    TORCH_CHECK(down_bias.empty() || down_bias.size() == E, "down bias count mismatch");
    layer->num_experts = static_cast<int>(E);
    layer->activation = static_cast<int>(activation);
    layer->act_limit = static_cast<float>(act_limit);
    layer->act_limit2 = static_cast<float>(act_limit2);
    layer->is_cold.assign(E, 0);
    for (size_t e = 0; e < E; ++e) {
        if (gated) {
            layer->gates.push_back(make_matrix(gate_trellis[e], gate_suh[e], gate_svh[e],
                                               gate_bias.empty() ? nullptr : &gate_bias[e], swz));
            if (gate_trellis[e].numel() > 0) layer->refs.push_back(gate_trellis[e]);
            layer->refs.push_back(gate_suh[e]);
            layer->refs.push_back(gate_svh[e]);
            if (!gate_bias.empty()) layer->refs.push_back(gate_bias[e]);
        }
        layer->ups.push_back(make_matrix(up_trellis[e], up_suh[e], up_svh[e],
                                         up_bias.empty() ? nullptr : &up_bias[e], swz));
        layer->downs.push_back(make_matrix(down_trellis[e], down_suh[e], down_svh[e],
                                           down_bias.empty() ? nullptr : &down_bias[e], swz));
        if (up_trellis[e].numel() > 0) layer->refs.push_back(up_trellis[e]);
        if (down_trellis[e].numel() > 0) layer->refs.push_back(down_trellis[e]);
        for (auto& t : {up_suh[e], up_svh[e], down_suh[e], down_svh[e]})
            layer->refs.push_back(t);
        if (!up_bias.empty()) layer->refs.push_back(up_bias[e]);
        if (!down_bias.empty()) layer->refs.push_back(down_bias[e]);
    }
    layer->hidden_size = layer->ups[0].k;
    layer->interm_size = layer->ups[0].n;
    TORCH_CHECK(layer->downs[0].k == layer->interm_size && layer->downs[0].n == layer->hidden_size,
                "expert shape mismatch");

    std::lock_guard<std::mutex> lock(g_layers_mutex);
    for (size_t i = 0; i < g_layers.size(); ++i)
    {
        if (g_layers[i] == nullptr)
        {
            g_layers[i] = layer_owner.release();
            return static_cast<int64_t>(i);
        }
    }
    g_layers.push_back(layer_owner.release());
    return static_cast<int64_t>(g_layers.size() - 1);
}

void exl3_moe_cpu_free_layer(int64_t handle)
{
    std::lock_guard<std::mutex> lock(g_layers_mutex);
    if (handle >= 0 && handle < static_cast<int64_t>(g_layers.size()))
    {
        delete g_layers[handle];
        g_layers[handle] = nullptr;
        while (!g_layers.empty() && g_layers.back() == nullptr)
            g_layers.pop_back();
    }
}

void exl3_moe_cpu_repack_trellis(at::Tensor& dst, const at::Tensor& src, int64_t group, int64_t planar)
{
    TORCH_CHECK(dst.device().is_cpu() && src.device().is_cpu(), "repack_trellis: tensors must be CPU");
    TORCH_CHECK(dst.is_contiguous() && src.is_contiguous(), "repack_trellis: tensors must be contiguous");
    TORCH_CHECK(src.dim() == 3 && dst.sizes() == src.sizes(), "repack_trellis: matching 3D shapes required");
    TORCH_CHECK(src.element_size() == 2 && dst.element_size() == 2, "repack_trellis: uint16/int16 required");
    repack_trellis_cpu(
        reinterpret_cast<uint16_t*>(dst.data_ptr()),
        reinterpret_cast<const uint16_t*>(src.data_ptr()),
        static_cast<int>(src.size(0)),
        static_cast<int>(src.size(1)),
        static_cast<int>(src.size(2)),
        static_cast<int>(group),
        static_cast<int>(planar)
    );
}

void exl3_moe_cpu_attach_cold
(
    int64_t handle,
    const std::vector<int64_t>& expert_ids,
    const std::vector<std::string>& gate_paths,
    const std::vector<int64_t>& gate_offs,
    const std::vector<int64_t>& gate_bytes,
    const std::vector<std::string>& up_paths,
    const std::vector<int64_t>& up_offs,
    const std::vector<int64_t>& up_bytes,
    const std::vector<std::string>& down_paths,
    const std::vector<int64_t>& down_offs,
    const std::vector<int64_t>& down_bytes,
    const std::vector<at::Tensor>& gate_suh,
    const std::vector<at::Tensor>& gate_svh,
    const std::vector<at::Tensor>& gate_bias,
    const std::vector<at::Tensor>& up_suh,
    const std::vector<at::Tensor>& up_svh,
    const std::vector<at::Tensor>& up_bias,
    const std::vector<at::Tensor>& down_suh,
    const std::vector<at::Tensor>& down_svh,
    const std::vector<at::Tensor>& down_bias,
    int64_t cold_slots
)
{
    MoeCpuLayer* layer = get_layer_mut(handle);
    const bool gated = !layer->gates.empty();
    const size_t n = expert_ids.size();
    TORCH_CHECK(up_paths.size() == n && up_offs.size() == n && up_bytes.size() == n, "up cold spec mismatch");
    TORCH_CHECK(down_paths.size() == n && down_offs.size() == n && down_bytes.size() == n, "down cold spec mismatch");
    if (gated)
        TORCH_CHECK(gate_paths.size() == n && gate_offs.size() == n && gate_bytes.size() == n, "gate cold spec mismatch");

    const bool has_u_aux = !up_suh.empty();
    const bool has_g_aux = !gate_suh.empty();
    const bool has_d_aux = !down_suh.empty();
    if (has_u_aux) TORCH_CHECK(up_suh.size() == n && up_svh.size() == n && (up_bias.empty() || up_bias.size() == n), "up aux size mismatch");
    if (has_d_aux) TORCH_CHECK(down_suh.size() == n && down_svh.size() == n && (down_bias.empty() || down_bias.size() == n), "down aux size mismatch");
    if (gated && has_g_aux) TORCH_CHECK(gate_suh.size() == n && gate_svh.size() == n && (gate_bias.empty() || gate_bias.size() == n), "gate aux size mismatch");

    if (!layer->cold)
    {
        layer->cold = std::make_unique<ColdPool>();
        const char* dn_env = std::getenv("EXL3_MOE_COLD_DONTNEED");
        layer->cold->dontneed = !dn_env || dn_env[0] != '0';
        layer->cold->num_slots = std::max(1, static_cast<int>(cold_slots > 0 ? cold_slots : 16));
        layer->cold->slots.resize(layer->cold->num_slots);
        layer->cold->entries.resize(layer->num_experts);
    }
    else if (cold_slots > 0 && static_cast<int>(cold_slots) > layer->cold->num_slots)
    {
        std::lock_guard<std::mutex> lk(layer->cold->mu);
        layer->cold->num_slots = static_cast<int>(cold_slots);
        layer->cold->slots.resize(layer->cold->num_slots);
    }

    int max_e = layer->num_experts;
    for (int64_t eid : expert_ids)
    {
        TORCH_CHECK(eid >= 0, "negative cold expert id");
        if (static_cast<int>(eid) + 1 > max_e) max_e = static_cast<int>(eid) + 1;
    }

    if (max_e > layer->num_experts)
    {
        const MoeCpuMatrix g0 = gated ? layer->gates[0] : MoeCpuMatrix{};
        const MoeCpuMatrix u0 = layer->ups[0];
        const MoeCpuMatrix d0 = layer->downs[0];
        if (gated) layer->gates.resize(max_e, g0);
        layer->ups.resize(max_e, u0);
        layer->downs.resize(max_e, d0);
        layer->is_cold.resize(max_e, 0);
        layer->cold->entries.resize(max_e);
        layer->num_experts = max_e;
    }

    std::unique_lock<std::mutex> lk(layer->cold->mu);
    for (size_t i = 0; i < n; ++i)
    {
        const int e = static_cast<int>(expert_ids[i]);
        // Evict if already cached in a cold slot
        for (auto& sl : layer->cold->slots)
        {
            while (sl.expert_id == -1 && sl.pin_count > 0)
                layer->cold->cv.wait(lk);
            if (sl.expert_id == e)
            {
                while (sl.pin_count > 0)
                    layer->cold->cv.wait(lk);
                sl.expert_id = -1;
                sl.lru_tick = 0;
            }
        }
        ColdExpertEntry ent;
        ent.active = true;
        ent.gated = gated;
        if (gated)
        {
            ent.g = { cold_get_fd(gate_paths[i]), gate_offs[i], static_cast<size_t>(gate_bytes[i]) };
            layer->gates[e].trellis = nullptr;
            if (has_g_aux)
            {
                layer->gates[e].suh = reinterpret_cast<const at::Half*>(gate_suh[i].data_ptr());
                layer->gates[e].svh = reinterpret_cast<const at::Half*>(gate_svh[i].data_ptr());
                layer->gates[e].bias = !gate_bias.empty() && gate_bias[i].defined() && gate_bias[i].numel() > 0
                    ? reinterpret_cast<const at::Half*>(gate_bias[i].data_ptr()) : nullptr;
                layer->refs.push_back(gate_suh[i]);
                layer->refs.push_back(gate_svh[i]);
                if (!gate_bias.empty() && gate_bias[i].defined() && gate_bias[i].numel() > 0)
                    layer->refs.push_back(gate_bias[i]);
            }
        }
        ent.u = { cold_get_fd(up_paths[i]), up_offs[i], static_cast<size_t>(up_bytes[i]) };
        layer->ups[e].trellis = nullptr;
        if (has_u_aux)
        {
            layer->ups[e].suh = reinterpret_cast<const at::Half*>(up_suh[i].data_ptr());
            layer->ups[e].svh = reinterpret_cast<const at::Half*>(up_svh[i].data_ptr());
            layer->ups[e].bias = !up_bias.empty() && up_bias[i].defined() && up_bias[i].numel() > 0
                ? reinterpret_cast<const at::Half*>(up_bias[i].data_ptr()) : nullptr;
            layer->refs.push_back(up_suh[i]);
            layer->refs.push_back(up_svh[i]);
            if (!up_bias.empty() && up_bias[i].defined() && up_bias[i].numel() > 0)
                layer->refs.push_back(up_bias[i]);
        }
        ent.d = { cold_get_fd(down_paths[i]), down_offs[i], static_cast<size_t>(down_bytes[i]) };
        layer->downs[e].trellis = nullptr;
        if (has_d_aux)
        {
            layer->downs[e].suh = reinterpret_cast<const at::Half*>(down_suh[i].data_ptr());
            layer->downs[e].svh = reinterpret_cast<const at::Half*>(down_svh[i].data_ptr());
            layer->downs[e].bias = !down_bias.empty() && down_bias[i].defined() && down_bias[i].numel() > 0
                ? reinterpret_cast<const at::Half*>(down_bias[i].data_ptr()) : nullptr;
            layer->refs.push_back(down_suh[i]);
            layer->refs.push_back(down_svh[i]);
            if (!down_bias.empty() && down_bias[i].defined() && down_bias[i].numel() > 0)
                layer->refs.push_back(down_bias[i]);
        }
        layer->cold->entries[e] = ent;
        layer->is_cold[e] = 1;
    }
}

void exl3_moe_cpu_deactivate_cold(int64_t handle, const std::vector<int64_t>& expert_ids)
{
    MoeCpuLayer* layer = get_layer_mut(handle);
    if (!layer->cold) return;
    std::unique_lock<std::mutex> lk(layer->cold->mu);
    for (int64_t eid : expert_ids)
    {
        if (eid < 0 || eid >= layer->num_experts) continue;
        const int e = static_cast<int>(eid);
        layer->is_cold[e] = 0;
        if (static_cast<size_t>(e) < layer->cold->entries.size())
            layer->cold->entries[e].active = false;
        for (auto& sl : layer->cold->slots)
        {
            if (sl.expert_id == e)
            {
                while (sl.pin_count > 0)
                    layer->cold->cv.wait(lk);
                sl.expert_id = -1;
                sl.lru_tick = 0;
            }
        }
    }
}

void exl3_moe_cpu_close_cold_fds()
{
#ifdef __linux__
    std::lock_guard<std::mutex> lock(g_cold_fd_mu);
    for (auto& kv : g_cold_fds)
    {
        if (kv.second >= 0) ::close(kv.second);
    }
    g_cold_fds.clear();
#endif
}

namespace exl3_moe_cpu {

static void run_forward_wave(
    const MoeCpuLayer* layer,
    ForwardCtx& ctx,
    int rows,
    int threads,
    ForwardArena& ar,
    bool allow_prof,
    bool count_prof
)
{
    const int nc = ctx.num_chunks;
    if (!nc) return;
    const int H = layer->hidden_size;
    const int I = layer->interm_size;
    auto grow = [](auto& v, size_t n) { if (v.size() < n) v.resize(n); };
    grow(ar.tin_g, static_cast<size_t>(nc) * MAX_SLOTS * H);
    grow(ar.tin_u, static_cast<size_t>(nc) * MAX_SLOTS * H);
    grow(ar.tin_d, static_cast<size_t>(nc) * MAX_SLOTS * I);
    grow(ar.splat_g, static_cast<size_t>(nc) * MAX_SLOTS * H);
    grow(ar.splat_u, static_cast<size_t>(nc) * MAX_SLOTS * H);
    grow(ar.splat_d, static_cast<size_t>(nc) * MAX_SLOTS * I);
    grow(ar.splat_dup_g, static_cast<size_t>(nc) * MAX_SLOTS * H);
    grow(ar.splat_dup_u, static_cast<size_t>(nc) * MAX_SLOTS * H);
    grow(ar.splat_dup_d, static_cast<size_t>(nc) * MAX_SLOTS * I);
    grow(ar.tout_g, static_cast<size_t>(nc) * MAX_SLOTS * I);
    grow(ar.tout_u, static_cast<size_t>(nc) * MAX_SLOTS * I);
    grow(ar.tout_d, static_cast<size_t>(nc) * MAX_SLOTS * H);
    grow(ar.prep_g, nc); grow(ar.prep_u, nc); grow(ar.prep_d, nc);
    ctx.tout_g = ar.tout_g.data();
    ctx.tout_u = ar.tout_u.data();
    ctx.tout_d = ar.tout_d.data();
    ctx.prep_g = ar.prep_g; ctx.prep_u = ar.prep_u; ctx.prep_d = ar.prep_d;
    for (int j = 0; j < nc; ++j)
    {
        ctx.prep_g[j] = { ar.tin_g.data() + static_cast<size_t>(j) * MAX_SLOTS * H,
                          ar.splat_g.data() + static_cast<size_t>(j) * MAX_SLOTS * H,
                          ar.splat_dup_g.data() + static_cast<size_t>(j) * MAX_SLOTS * H, {}, {} };
        ctx.prep_u[j] = { ar.tin_u.data() + static_cast<size_t>(j) * MAX_SLOTS * H,
                          ar.splat_u.data() + static_cast<size_t>(j) * MAX_SLOTS * H,
                          ar.splat_dup_u.data() + static_cast<size_t>(j) * MAX_SLOTS * H, {}, {} };
        ctx.prep_d[j] = { ar.tin_d.data() + static_cast<size_t>(j) * MAX_SLOTS * I,
                          ar.splat_d.data() + static_cast<size_t>(j) * MAX_SLOTS * I,
                          ar.splat_dup_d.data() + static_cast<size_t>(j) * MAX_SLOTS * I, {}, {} };
    }

    std::lock_guard<std::mutex> lock(g_pool_mutex);
    g_pool.ensure(threads > 0 ? threads : 1);

    static const int small_cap = [](){
        const char* e = getenv("EXL3_MOE_CPU_SMALL_WORKERS");
        return e ? atoi(e) : 0;
    }();
    const int n_run = nc <= 2 ? small_cap : 0;

    // Per-phase wall time, reported every 512 jobs; enabled once at worker startup via
    // exl3_moe_cpu_set_prof (MoeCpuTuning.cpu_prof in moe_cpu_host.py, EXL3_MOE_CPU_PROF env)
    const bool prof = allow_prof && g_prof_enabled.load(std::memory_order_relaxed);
    static double phase_us[6] = {};
    static double phase_bytes[6] = {};
    static long prof_jobs = 0;

    // The SIMD tiers run every job as two dispatches (decode_phase), from single tokens through
    // speculative verification to prefill tails; the five-phase schedule remains for the scalar tier
    const bool decode = active_tier_desc().uses_avx2_prep;
    if (decode)
    {
        const size_t num_blk = static_cast<size_t>(nc) * (I / 128);
        const size_t num_grp_gu = num_blk * (ctx.gates == nullptr ? 1 : 2);
        const size_t num_grp_d = static_cast<size_t>(nc) * (H / 128);
        const size_t n = num_blk + H / 128 + num_grp_gu + num_grp_d;
        if (ar.num_counters < n)
        {
            ar.counters.reset(new std::atomic<int>[n]);
            ar.num_counters = n;
        }
        for (size_t i = 0; i < n; ++i) ar.counters[i].store(0, std::memory_order_relaxed);
        ctx.blk_done = ar.counters.get();
        ctx.out_done = ctx.blk_done + num_blk;
        ctx.grp_done_gu = ctx.out_done + H / 128;
        ctx.grp_done_d = ctx.grp_done_gu + num_grp_gu;

        const int nw = (n_run > 0 && n_run < g_pool.num_workers) ? n_run : g_pool.num_workers;
        bool ok_gu = true, ok_d = true;
        for (int j = 0; j < ctx.num_chunks; ++j)
        {
            const Chunk& ch = ctx.chunks[j];
            ok_gu = ok_gu && ch.m == 1 && split_k_ok(ctx.ups[ch.expert])
                          && (ctx.gates == nullptr || split_k_ok(ctx.gates[ch.expert]));
            ok_d = ok_d && ch.m == 1 && split_k_ok(ctx.downs[ch.expert]);
        }
        ctx.parts[0] = decode_parts(static_cast<int>(num_grp_gu), nw, ok_gu);
        ctx.parts[1] = decode_parts(static_cast<int>(num_grp_d), nw, ok_d);
        ctx.units[0] = static_cast<int>(num_grp_gu) * ctx.parts[0];
        ctx.units[1] = static_cast<int>(num_grp_d) * ctx.parts[1];
        if (ctx.parts[0] > 1 || ctx.parts[1] > 1)
        {
            grow(ar.partials, static_cast<size_t>(std::max(ctx.units[0], ctx.units[1])) * 256);
            ctx.partials = ar.partials.data();
        }
        if (ar.num_cursors < static_cast<size_t>(2 * nw))
        {
            ar.cursors.reset(new PaddedCounter[2 * nw]);
            ar.num_cursors = 2 * nw;
        }
        for (int ph = 0; ph < 2; ++ph)
            for (int w = 0; w < nw; ++w)
                ar.cursors[ph * nw + w].v.store(
                    static_cast<int>(static_cast<int64_t>(ctx.units[ph]) * w / nw), std::memory_order_relaxed);
        ctx.cursor = ar.cursors.get();
    }

    const int num_phases = decode ? 2 : (rows == 1 ? 5 : 6);
    const PoolFn phase_fn = decode ? &decode_phase : &forward_phase;
    for (int phase = 0; phase < num_phases; ++phase) {
        ctx.phase = phase;
        if (prof)
        {
            const int slot = decode ? 1 + 2 * phase : phase;
            double jb = 0;
            if (slot == 1)
                for (int j = 0; j < ctx.num_chunks; ++j)
                {
                    const Chunk& ch = ctx.chunks[j];
                    jb += trellis_bytes(ctx.ups[ch.expert])
                        + (ctx.gates == nullptr ? 0.0 : (double) trellis_bytes(ctx.gates[ch.expert]));
                }
            else if (slot == 3)
                for (int j = 0; j < ctx.num_chunks; ++j)
                    jb += trellis_bytes(ctx.downs[ctx.chunks[j].expert]);
            const auto t0 = std::chrono::steady_clock::now();
            g_pool.run(phase_fn, &ctx, n_run);
            phase_us[slot] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            phase_bytes[slot] += jb;
        }
        else
        {
            g_pool.run(phase_fn, &ctx, n_run);
        }
    }
    if (prof && count_prof && ++prof_jobs % 512 == 0)
    {
        printf(" -- moe_cpu prof (%ld jobs, us/job): prep_gu %.1f | gemv_gu %.1f (%.1f GB/s)"
               " | act+prep_d %.1f | gemv_d %.1f (%.1f GB/s) | tf_d/finish %.1f | accum %.1f\n",
               prof_jobs, phase_us[0] / prof_jobs, phase_us[1] / prof_jobs,
               phase_bytes[1] / phase_us[1] / 1000.0, phase_us[2] / prof_jobs,
               phase_us[3] / prof_jobs, phase_bytes[3] / phase_us[3] / 1000.0,
               phase_us[4] / prof_jobs, phase_us[5] / prof_jobs);
        fflush(stdout);
    }
}

void forward_layer_raw(
    const MoeCpuLayer* layer,
    const at::Half* x,
    const int32_t* sel,
    const at::Half* wts,
    float* out,
    int rows,
    int topk,
    int threads,
    bool allow_prof
)
{
    const int m_total = rows;
    const int top_k = topk;
    std::memset(out, 0, static_cast<size_t>(m_total) * layer->hidden_size * sizeof(float));

    // Group token assignments by expert using persistent thread-local arena (zero per-layer heap allocs on RAM path)
    ForwardArena& ar = ForwardArena::get();
    if (ar.per_expert.size() < static_cast<size_t>(layer->num_experts))
        ar.per_expert.resize(layer->num_experts);
    ar.touched_experts.clear();
    for (int t = 0; t < m_total; ++t)
        for (int j = 0; j < top_k; ++j)
        {
            const int32_t e = sel[static_cast<size_t>(t) * top_k + j];
            if (e >= 0 && e < layer->num_experts)
            {
                auto& lst = ar.per_expert[e];
                if (lst.empty()) ar.touched_experts.push_back(e);
                lst.emplace_back(t, half_to_float(wts[static_cast<size_t>(t) * top_k + j]));
            }
        }
    if (ar.touched_experts.empty()) return;
    std::sort(ar.touched_experts.begin(), ar.touched_experts.end());

    const bool has_cold_pool = layer->cold != nullptr;
    bool any_cold = false;
    if (has_cold_pool)
    {
        for (int e : ar.touched_experts)
        {
            if (static_cast<size_t>(e) < layer->is_cold.size() && layer->is_cold[e])
            {
                any_cold = true;
                break;
            }
        }
    }

    if (!any_cold)
    {
        ar.chunks.clear();
        for (int e : ar.touched_experts)
        {
            auto& lst = ar.per_expert[e];
            for (size_t i = 0; i < lst.size(); i += MAX_M)
            {
                Chunk ch;
                ch.expert = e;
                ch.m = static_cast<int>(std::min<size_t>(MAX_M, lst.size() - i));
                for (int r = 0; r < ch.m; ++r)
                {
                    ch.token[r] = lst[i + r].first;
                    ch.weight[r] = lst[i + r].second;
                }
                ar.chunks.push_back(ch);
            }
            lst.clear();
        }
        ForwardCtx ctx;
        ctx.layer = layer;
        ctx.gates = layer->gates.empty() ? nullptr : layer->gates.data();
        ctx.ups = layer->ups.data();
        ctx.downs = layer->downs.data();
        ctx.x = x;
        ctx.out = out;
        ctx.m_total = m_total;
        ctx.chunks = ar.chunks.data();
        ctx.num_chunks = static_cast<int>(ar.chunks.size());
        run_forward_wave(layer, ctx, rows, threads, ar, allow_prof, true);
        return;
    }

    std::vector<Chunk> ram_chunks;
    std::vector<int> cold_eids;
    std::vector<std::vector<Chunk>> cold_chunks;
    for (int e : ar.touched_experts)
    {
        auto& lst = ar.per_expert[e];
        const bool cold_e = static_cast<size_t>(e) < layer->is_cold.size() && layer->is_cold[e];
        std::vector<Chunk>* dst_vec = &ram_chunks;
        if (cold_e)
        {
            cold_eids.push_back(e);
            cold_chunks.emplace_back();
            dst_vec = &cold_chunks.back();
        }
        for (size_t i = 0; i < lst.size(); i += MAX_M)
        {
            Chunk ch;
            ch.expert = e;
            ch.m = static_cast<int>(std::min<size_t>(MAX_M, lst.size() - i));
            for (int r = 0; r < ch.m; ++r)
            {
                ch.token[r] = lst[i + r].first;
                ch.weight[r] = lst[i + r].second;
            }
            dst_vec->push_back(ch);
        }
        lst.clear();
    }

    const int max_wave = std::max(1, layer->cold->num_slots);
    const bool gated = !layer->gates.empty();
    std::vector<MoeCpuMatrix> eff_g = layer->gates;
    std::vector<MoeCpuMatrix> eff_u = layer->ups;
    std::vector<MoeCpuMatrix> eff_d = layer->downs;

    for (size_t c0 = 0; c0 < cold_eids.size(); c0 += max_wave)
    {
        const size_t c1 = std::min(cold_eids.size(), c0 + max_wave);
        std::vector<int> wave_ids(cold_eids.begin() + c0, cold_eids.begin() + c1);
        ColdPinGuard guard { layer->cold.get(), {} };
        cold_acquire_wave(layer->cold.get(), layer, wave_ids, guard.held);

        ar.chunks.clear();
        if (c0 == 0 && !ram_chunks.empty())
            ar.chunks.insert(ar.chunks.end(), ram_chunks.begin(), ram_chunks.end());

        for (size_t wi = 0; wi < wave_ids.size(); ++wi)
        {
            const int e = wave_ids[wi];
            const ColdSlot& sl = layer->cold->slots[guard.held[wi]];
            if (gated) eff_g[e].trellis = reinterpret_cast<const uint16_t*>(sl.buf.data() + sl.off_g);
            eff_u[e].trellis = reinterpret_cast<const uint16_t*>(sl.buf.data() + sl.off_u);
            eff_d[e].trellis = reinterpret_cast<const uint16_t*>(sl.buf.data() + sl.off_d);
            for (const Chunk& ch : cold_chunks[c0 + wi])
                ar.chunks.push_back(ch);
        }

        ForwardCtx ctx;
        ctx.layer = layer;
        ctx.gates = gated ? eff_g.data() : nullptr;
        ctx.ups = eff_u.data();
        ctx.downs = eff_d.data();
        ctx.x = x;
        ctx.out = out;
        ctx.m_total = m_total;
        ctx.chunks = ar.chunks.data();
        ctx.num_chunks = static_cast<int>(ar.chunks.size());
        run_forward_wave(layer, ctx, rows, threads, ar, allow_prof, c1 == cold_eids.size());
    }
}

} // namespace exl3_moe_cpu

void exl3_moe_cpu_forward_raw(
    int64_t handle,
    const at::Half* x,
    const int32_t* sel,
    const at::Half* wts,
    float* out,
    int rows,
    int topk,
    int threads
)
{
    exl3_moe_cpu::forward_layer_raw(get_layer(handle), x, sel, wts, out, rows, topk, threads, true);
}

void exl3_moe_cpu_forward
(
    int64_t handle,
    const at::Tensor& x,
    const at::Tensor& selected,
    const at::Tensor& weights,
    at::Tensor& out,
    int64_t num_threads
)
{
    TORCH_CHECK(x.device().is_cpu() && selected.device().is_cpu() && weights.device().is_cpu() && out.device().is_cpu(), "CPU MoE tensors must be on CPU");
    TORCH_CHECK(x.scalar_type() == at::kHalf && out.scalar_type() == at::kFloat, "dtype mismatch");
    TORCH_CHECK(weights.scalar_type() == at::kHalf, "weights must be float16");
    TORCH_CHECK(x.dim() == 2 && selected.dim() == 2 && selected.size(0) == x.size(0) && weights.sizes() == selected.sizes(),
                "exl3_moe_cpu_forward: x must be (rows, hidden), selected and weights (rows, top_k)");
    TORCH_CHECK(x.is_contiguous() && selected.is_contiguous() && weights.is_contiguous() && out.is_contiguous(),
                "exl3_moe_cpu_forward: tensors must be contiguous");
    const MoeCpuLayer* layer = get_layer(handle);
    TORCH_CHECK(x.size(1) == layer->hidden_size && out.sizes() == x.sizes(),
                "exl3_moe_cpu_forward: x and out must be (rows, hidden_size)");

    const int m_total = static_cast<int>(x.size(0));
    const int top_k = static_cast<int>(selected.size(-1));

    // Raw path takes int32 selection
    std::vector<int32_t> sel32(static_cast<size_t>(m_total) * top_k);
    if (selected.scalar_type() == at::kLong)
    {
        const int64_t* s = selected.data_ptr<int64_t>();
        for (size_t i = 0; i < sel32.size(); ++i) sel32[i] = static_cast<int32_t>(s[i]);
    }
    else
    {
        TORCH_CHECK(selected.scalar_type() == at::kInt, "selected must be int32 or int64");
        std::memcpy(sel32.data(), selected.data_ptr<int32_t>(), sel32.size() * 4);
    }

    exl3_moe_cpu_forward_raw
    (
        handle,
        reinterpret_cast<const at::Half*>(x.data_ptr()),
        sel32.data(),
        reinterpret_cast<const at::Half*>(weights.data_ptr()),
        out.data_ptr<float>(),
        m_total, top_k,
        static_cast<int>(num_threads)
    );
}

#else  // !x86: EXL3_AARCH64_STUB — CPU MoE offload kernels are AVX-only; stubbed on this architecture
#include "moe_mul1.h"
#include <torch/extension.h>
#define NO_MOE_CPU() TORCH_CHECK(false, "CPU MoE offload (moe_mul1) is not available on this CPU architecture (x86 AVX2/AVX-512 only)")
void exl3_moe_cpu_set_prof(bool) {}
void exl3_moe_cpu_pool_prime(int) {}
void exl3_moe_cpu_pool_pin_siblings() {}
int64_t exl3_moe_cpu_pool_stress(int, int, int, int) { NO_MOE_CPU(); return 0; }
std::pair<std::vector<int64_t>, int64_t> exl3_moe_cpu_core_order() { return { {}, 0 }; }
void exl3_moe_cpu_stage_experts(int64_t, const uint32_t*, int, uint8_t*, int) { NO_MOE_CPU(); }
bool exl3_moe_cpu_has_avx2() { return false; }
bool exl3_moe_cpu_has_avx512_bw() { return false; }
bool exl3_moe_cpu_has_avx512_vnni() { return false; }
bool exl3_moe_cpu_has_avx512_vbmi() { return false; }
std::string exl3_moe_cpu_active_tier() { return "scalar"; }
std::string exl3_moe_cpu_active_tier_display() { return "scalar"; }
std::vector<std::string> exl3_moe_cpu_supported_tiers() { return {}; }
void exl3_moe_cpu_select_tier(const std::string&) { NO_MOE_CPU(); }
std::pair<std::string, std::vector<std::pair<std::string, double>>> exl3_moe_cpu_benchmark_tiers(
    int64_t, int64_t, int64_t, double, bool, bool) { NO_MOE_CPU(); return { "scalar", {} }; }
int exl3_moe_cpu_swizzle_group(double) { return 0; }
int exl3_moe_cpu_planar_layout(double) { return 0; }
int64_t exl3_moe_cpu_make_layer(
    const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    int64_t, double, double, int64_t) { NO_MOE_CPU(); return 0; }
void exl3_moe_cpu_free_layer(int64_t) {}
void exl3_moe_cpu_repack_trellis(at::Tensor&, const at::Tensor&, int64_t, int64_t) { NO_MOE_CPU(); }
void exl3_moe_cpu_attach_cold(
    int64_t, const std::vector<int64_t>&,
    const std::vector<std::string>&, const std::vector<int64_t>&, const std::vector<int64_t>&,
    const std::vector<std::string>&, const std::vector<int64_t>&, const std::vector<int64_t>&,
    const std::vector<std::string>&, const std::vector<int64_t>&, const std::vector<int64_t>&,
    const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    int64_t) { NO_MOE_CPU(); }
void exl3_moe_cpu_deactivate_cold(int64_t, const std::vector<int64_t>&) {}
void exl3_moe_cpu_close_cold_fds() {}
void exl3_moe_cpu_forward_raw(int64_t, const at::Half*, const int32_t*, const at::Half*, float*, int, int, int) { NO_MOE_CPU(); }
void exl3_moe_cpu_forward(int64_t, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t) { NO_MOE_CPU(); }
#endif
