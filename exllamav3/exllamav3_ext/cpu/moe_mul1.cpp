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
#include <vector>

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
//   moe_mul1_avx2.cpp   -- AVX2 native + band-2 planar + paired + fractional kernels
//   moe_mul1_bw.cpp     -- AVX-512 BW + paired-row banded kernels
//   moe_mul1_vnni.cpp   -- AVX-512 VNNI banded kernels
//   moe_mul1_vbmi.cpp   -- AVX-512 VBMI byte-permute + split-K kernels
//   moe_mul1_pool.cpp   -- Physical-core topology and persistent spin-parked Pool

namespace exl3_moe_cpu {

namespace {

Isa detect_isa()
{
    Isa hw;
#if defined(__GNUC__) && defined(__linux__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma"))
    {
        if (__builtin_cpu_supports("avx512vnni"))
            hw = __builtin_cpu_supports("avx512vbmi") ? Isa::Vbmi : Isa::Vnni;
        else
            hw = Isa::Bw;
    }
    else if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        hw = Isa::Avx2;
    else
        hw = Isa::Scalar;
#else
    // __builtin_cpu_supports checks OS state-saving internally; this branch must do it by hand:
    // CPUID feature bits report hardware capability only, so without OSXSAVE + XCR0 checks a
    // hypervisor/OS that doesn't context-switch YMM/ZMM state would pass detection and fault at
    // the first vector instruction. FMA (leaf 1) mirrors the Linux branch's avx2+fma gate.
    int l0[4];
    __cpuid(l0, 0);
    if (l0[0] < 7)
    {
        hw = Isa::Scalar;
    }
    else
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
        hw = (avx512 && fma && zmm_os) ? (vnni ? (vbmi ? Isa::Vbmi : Isa::Vnni) : Isa::Bw)
           : (avx2 && fma && ymm_os)    ? Isa::Avx2
           :                              Isa::Scalar;
    }
#endif

    // EXL3_MOE_CPU_MAX_ISA=scalar|avx2|bw|vnni|vbmi: cap detection at a lower tier for testing
    // (e.g. exercising the AVX2 path on AVX512-VNNI hardware, or the dword scheme on VBMI
    // hardware). Never upgrades past what the CPU actually supports; an unrecognized value is
    // ignored.
    if (const char* e = std::getenv("EXL3_MOE_CPU_MAX_ISA"))
    {
        std::string s(e);
        for (char& c : s) c = (char) std::tolower((unsigned char) c);
        Isa cap;
        if (s == "scalar") cap = Isa::Scalar;
        else if (s == "avx2") cap = Isa::Avx2;
        else if (s == "bw" || s == "avx512bw") cap = Isa::Bw;
        else if (s == "vnni" || s == "avx512") cap = Isa::Vnni;
        else if (s == "vbmi") cap = Isa::Vbmi;
        else return hw;
        if (cap < hw) hw = cap;
    }
    return hw;
}

} // namespace

Isa g_isa = detect_isa();

} // namespace exl3_moe_cpu

namespace {

using namespace exl3_moe_cpu;

std::atomic<bool> g_prof_enabled { false };

// Layout policy is immutable after extension load, like the ISA cap. Fractional packing
// is opt-in: its first streamed use can require the existing GPU inverse ring.
const bool g_fractional_swizzle = []{
    const char* e = std::getenv("EXL3_MOE_CPU_FRACTIONAL_SWIZZLE");
    const char* swz = std::getenv("EXL3_MOE_CPU_SWIZZLE");
    return e && std::strcmp(e, "1") == 0 && !(swz && std::strcmp(swz, "0") == 0);
}();

// ks (split-K slice, see KSlice): VBMI tier only and never K8, which that tier routes to the VNNI
// kernels; decode_phase checks split_k_ok first
void run_tiles(const MoeCpuMatrix& mat, const PreparedIn& in, float* tout, int m, int tn0, int tn1,
               const KSlice* ks = nullptr)
{
    if (tn0 >= tn1) return;
    switch (g_isa) {
        case Isa::Vbmi:   run_tiles_vbmi(mat, in, tout, m, tn0, tn1, ks); return;
        case Isa::Vnni:   run_tiles_vnni(mat, in, tout, m, tn0, tn1); return;
        case Isa::Bw:     run_tiles_bw(mat, in, tout, m, tn0, tn1); return;
        case Isa::Avx2:   run_tiles_avx2(mat, in, tout, m, tn0, tn1); return;
        case Isa::Scalar: run_tiles_scalar(mat, in, tout, m, tn0, tn1); return;
    }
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
    const at::Half* x;
    float* out;
    int m_total;
    std::vector<Chunk> chunks;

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
    const bool gated = !L.gates.empty();
    for (int r = 0; r < c.chunks[j].m; ++r)
    {
        const size_t ro = static_cast<size_t>(r) * I;
        float* g = c.tout_g + static_cast<size_t>(j) * MAX_SLOTS * I + ro;
        float* u = c.tout_u + static_cast<size_t>(j) * MAX_SLOTS * I + ro;
        if (gated) transform_out_block(L.gates[e], g, block);
        transform_out_block(L.ups[e], u, block);
        apply_activation(L, g + block, u + block, 128);
        const float* a = gated ? g : u;
        prepare_block_avx2(a + block, false, L.downs[e].suh + block, c.prep_d[j].tin + ro + block, 128);
    }
}

// Down block complete for every chunk: output transform and routing-weighted accumulate, chunks
// in order. Shared with the five-phase path, which folds the wide rows here (fold); the decode
// path folds them right after each GEMV
void decode_out_block(ForwardCtx& c, int block, bool fold)
{
    const MoeCpuLayer& L = *c.layer;
    const int H = L.hidden_size;
    const int nc = static_cast<int>(c.chunks.size());
    for (int j = 0; j < nc; ++j)
    {
        const Chunk& ch = c.chunks[j];
        const MoeCpuMatrix& mat = L.downs[ch.expert];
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
    const int nc = static_cast<int>(c.chunks.size());
    const int H = L.hidden_size;
    const int I = L.interm_size;

    switch (c.phase) {

        case 0:
        {
            // Prepare gate and up inputs, distributed over (chunk, gate/up)
            const int gu = L.gates.empty() ? 1 : 2;
            for (int j = worker; j < nc * gu; j += num_workers)
            {
                const Chunk& ch = c.chunks[j / gu];
                const bool up = gu == 1 || (j % gu);
                const MoeCpuMatrix& mat = up ? L.ups[ch.expert] : L.gates[ch.expert];
                PreparedIn& p = (up ? c.prep_u : c.prep_g)[j / gu];
                prepare_rows(mat, c.x, nullptr, H, ch.token, ch.m, p);
            }
            break;
        }

        case 1:
        {
            // Gate + up GEMVs (see assign_gemvs)
            const int gu = L.gates.empty() ? 1 : 2;
            assign_gemvs(worker, num_workers, nc * gu, I / 16, [&](int j, int t0, int t1)
            {
                const Chunk& ch = c.chunks[j / gu];
                const bool up = gu == 1 || (j % gu);
                const MoeCpuMatrix& mat = up ? L.ups[ch.expert] : L.gates[ch.expert];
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
            const bool gated = !L.gates.empty();
            for (int j = worker; j < nc; j += num_workers) {
                const Chunk& ch = c.chunks[j];
                float* g = c.tout_g + static_cast<size_t>(j) * MAX_SLOTS * I;
                float* u = c.tout_u + static_cast<size_t>(j) * MAX_SLOTS * I;
                if (gated)
                {
                    fold_rows(g, c.prep_g[j], ch.m, I, 0, I);
                    transform_out(L.gates[ch.expert], g, ch.m);
                }
                fold_rows(u, c.prep_u[j], ch.m, I, 0, I);
                transform_out(L.ups[ch.expert], u, ch.m);
                const size_t count = static_cast<size_t>(ch.m) * I;
                float* a = gated ? g : u;
                apply_activation(L, g, u, count);
                static const int idx4[MAX_M] = {0, 1, 2, 3};   // (token rows, after the fold)
                prepare_rows(L.downs[ch.expert], nullptr, a, I, idx4, ch.m, c.prep_d[j]);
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
                run_rows(L.downs[ch.expert], c.prep_d[j], tout, t0, t1);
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
                transform_out(L.downs[ch.expert], d, ch.m);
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
inline bool split_k_ok(const MoeCpuMatrix& mat) { return g_isa == Isa::Vbmi && (mat.hb || mat.bits < 8); }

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
        const int gu = L.gates.empty() ? 1 : 2;
        const int nb = I / 128;
        int prep_j[2] = { -1, -1 };
        run_units([&](int id)
        {
            const int gid = id / P;
            const int j = gid / (nb * gu);
            const int b = (gid % (nb * gu)) / gu;
            const bool up = gu == 1 || (gid % gu);
            const Chunk& ch = c.chunks[j];
            const MoeCpuMatrix& mat = up ? L.ups[ch.expert] : L.gates[ch.expert];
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
                finish_partials(c.partials + static_cast<size_t>(gid) * P * 256, P, p, tout, I, b * 8);
            }
            fold_rows(tout, p, ch.m, I, b * 128, b * 128 + 128);
            if (c.blk_done[j * nb + b].fetch_add(1, std::memory_order_acq_rel) == gu - 1)
                decode_gu_block(c, j, b * 128);
        });
    }
    else
    {
        const int nc = static_cast<int>(c.chunks.size());
        const int nb = H / 128;
        int prep_j = -1;
        run_units([&](int id)
        {
            const int gid = id / P;
            const int j = gid / nb;
            const int b = gid % nb;
            const Chunk& ch = c.chunks[j];
            const MoeCpuMatrix& mat = L.downs[ch.expert];
            if (prep_j != j)
            {
                s.pd.tin = c.prep_d[j].tin;
                int slot = 0;
                for (int r = 0; r < ch.m; ++r)
                    slot = quantize_row(s.pd.tin + static_cast<size_t>(r) * I, I, s.pd, r, slot);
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
                finish_partials(c.partials + static_cast<size_t>(gid) * P * 256, P, s.pd, tout, H, b * 8);
            }
            fold_rows(tout, s.pd, ch.m, H, b * 128, b * 128 + 128);
            if (c.out_done[b].fetch_add(1, std::memory_order_acq_rel) == nc - 1)
                decode_out_block(c, b * 128, false);
        });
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
        if (gated && mi == 0)      { m = &c.layer->gates[e]; }
        else if (mi == (gated ? 1 : 0)) { m = &c.layer->ups[e]; off += gb; }
        else                       { m = &c.layer->downs[e]; off += gb + ub; }
        stage_copy_trellis(c.dst + off, *m);
    }
}

} // namespace

static const MoeCpuLayer* get_layer(int64_t handle)
{
    std::lock_guard<std::mutex> lock(g_layers_mutex);
    TORCH_CHECK(handle >= 0 && handle < static_cast<int64_t>(g_layers.size()) && g_layers[handle], "invalid CPU MoE layer handle");
    return g_layers[handle];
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

// Packed-layout rules (see moe_mul1.h). Band-8 feeds the AVX-512 band kernels (bw/vnni/vbmi
// share the structure); K8 is exempt (it routes to the dword kernel, which gains nothing);
// half rates ride the hb template instances there. Band-2 + planar feeds the AVX2 kernels
// (avx2_swz2_pair, avx2_swz2), which measure above native at every integer rate (see the
// avx2_swz2 header comment); half rates use chronological halfword planes only when opted in.
int exl3_moe_cpu_swizzle_group(double K)
{
    const int bits = static_cast<int>(K);
    if (g_isa >= Isa::Bw) return bits != 8 ? 8 : 0;
    if (g_isa == Isa::Avx2)
    {
        if (K == bits && bits >= 1 && bits <= 8) return 2;
        if (g_fractional_swizzle && K == bits + 0.5 && bits >= 1 && bits <= 3) return 2;
    }
    return 0;
}

int exl3_moe_cpu_planar_layout(double K)
{
    return g_isa == Isa::Avx2 && exl3_moe_cpu_swizzle_group(K) == 2 ? 1 : 0;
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
    TORCH_CHECK(trellis.device().is_cpu() && trellis.is_contiguous(), "trellis must be contiguous CPU");
    TORCH_CHECK(trellis.dim() == 3, "trellis must be [k/16, n/16, 16K], 16K + 8 at a half-integer rate");
    MoeCpuMatrix m;
    m.trellis = reinterpret_cast<const uint16_t*>(trellis.data_ptr());
    m.suh = reinterpret_cast<const at::Half*>(suh.data_ptr());
    m.svh = reinterpret_cast<const at::Half*>(svh.data_ptr());
    m.bias = bias ? reinterpret_cast<const at::Half*>(bias->data_ptr()) : nullptr;
    m.k = static_cast<int>(trellis.size(0)) * 16;
    m.n = static_cast<int>(trellis.size(1)) * 16;
    const int tile_w = static_cast<int>(trellis.size(2));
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
    for (size_t e = 0; e < E; ++e) {
        if (gated) {
            layer->gates.push_back(make_matrix(gate_trellis[e], gate_suh[e], gate_svh[e],
                                               gate_bias.empty() ? nullptr : &gate_bias[e], swz));
            for (auto& t : {gate_trellis[e], gate_suh[e], gate_svh[e]})
                layer->refs.push_back(t);
            if (!gate_bias.empty()) layer->refs.push_back(gate_bias[e]);
        }
        layer->ups.push_back(make_matrix(up_trellis[e], up_suh[e], up_svh[e],
                                         up_bias.empty() ? nullptr : &up_bias[e], swz));
        layer->downs.push_back(make_matrix(down_trellis[e], down_suh[e], down_svh[e],
                                           down_bias.empty() ? nullptr : &down_bias[e], swz));
        for (auto& t : {up_trellis[e], up_suh[e], up_svh[e], down_trellis[e], down_suh[e], down_svh[e]})
            layer->refs.push_back(t);
        if (!up_bias.empty()) layer->refs.push_back(up_bias[e]);
        if (!down_bias.empty()) layer->refs.push_back(down_bias[e]);
    }
    layer->hidden_size = layer->ups[0].k;
    layer->interm_size = layer->ups[0].n;
    TORCH_CHECK(layer->downs[0].k == layer->interm_size && layer->downs[0].n == layer->hidden_size,
                "expert shape mismatch");

    std::lock_guard<std::mutex> lock(g_layers_mutex);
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
    }
}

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
    const MoeCpuLayer* layer = get_layer(handle);
    const int m_total = rows;
    const int top_k = topk;

    ForwardCtx ctx;
    ctx.layer = layer;
    ctx.x = x;
    ctx.out = out;
    ctx.m_total = m_total;
    std::memset(ctx.out, 0, static_cast<size_t>(m_total) * layer->hidden_size * sizeof(float));

    // Group token assignments by expert, then split into chunks of MAX_M rows
    std::vector<std::vector<std::pair<int, float>>> per_expert(layer->num_experts);
    for (int t = 0; t < m_total; ++t)
        for (int j = 0; j < top_k; ++j)
        {
            const int32_t e = sel[static_cast<size_t>(t) * top_k + j];
            if (e >= 0 && e < layer->num_experts)
                per_expert[e].emplace_back(t, half_to_float(wts[static_cast<size_t>(t) * top_k + j]));
        }
    for (int e = 0; e < layer->num_experts; ++e)
    {
        auto& lst = per_expert[e];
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
            ctx.chunks.push_back(ch);
        }
    }
    const int nc = static_cast<int>(ctx.chunks.size());
    if (!nc) return;

    // Workspace: persistent per-thread arena, grown but never shrunk
    const int H = layer->hidden_size;
    const int I = layer->interm_size;
    ForwardArena& ar = ForwardArena::get();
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

    // Small-job worker cap (see Pool::run): enough cores to saturate RAM bandwidth on a
    // couple of expert GEMVs, few enough to keep the phase barriers tight
    static const int small_cap = [](){
        const char* e = getenv("EXL3_MOE_CPU_SMALL_WORKERS");
        return e ? atoi(e) : 0;
    }();
    const int n_run = nc <= 2 ? small_cap : 0;

    // Per-phase wall time, reported every 512 jobs; enabled once at worker startup via
    // exl3_moe_cpu_set_prof (MoeCpuTuning.cpu_prof in moe_cpu_host.py, EXL3_MOE_CPU_PROF env)
    const bool prof = g_prof_enabled.load(std::memory_order_relaxed);
    static double phase_us[6] = {};
    static double phase_bytes[6] = {};
    static long prof_jobs = 0;

    // The SIMD tiers run every job as two dispatches (decode_phase), from single tokens through
    // speculative verification to prefill tails; the five-phase schedule remains for the scalar tier
    const bool decode = g_isa != Isa::Scalar;
    if (decode)
    {
        const size_t num_blk = static_cast<size_t>(nc) * (I / 128);
        const size_t num_grp_gu = num_blk * (layer->gates.empty() ? 1 : 2);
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

        // Participants as Pool::run counts them
        const int nw = (n_run > 0 && n_run < g_pool.num_workers) ? n_run : g_pool.num_workers;
        // Split-K partials hold the two GEMV rows of one token (KSlice)
        bool ok_gu = true, ok_d = true;
        for (const Chunk& ch : ctx.chunks)
        {
            ok_gu = ok_gu && ch.m == 1 && split_k_ok(layer->ups[ch.expert])
                          && (layer->gates.empty() || split_k_ok(layer->gates[ch.expert]));
            ok_d = ok_d && ch.m == 1 && split_k_ok(layer->downs[ch.expert]);
        }
        ctx.parts[0] = decode_parts(static_cast<int>(num_grp_gu), nw, ok_gu);
        ctx.parts[1] = decode_parts(static_cast<int>(num_grp_d), nw, ok_d);
        ctx.units[0] = static_cast<int>(num_grp_gu) * ctx.parts[0];
        ctx.units[1] = static_cast<int>(num_grp_d) * ctx.parts[1];
        // Split-K slices' raw accumulators, indexed by unit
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
            // Trellis bytes the GEMV phases must stream (per-job, summed over chunks): the
            // GB/s below says whether a phase runs at the machine's read-bandwidth wall
            // (only byte-reducing levers remain) or well under it (job structure still costs).
            // Decode's two dispatches report as the two GEMV phases
            const int slot = decode ? 1 + 2 * phase : phase;
            double jb = 0;
            if (slot == 1)
                for (const Chunk& ch : ctx.chunks)
                    jb += trellis_bytes(layer->ups[ch.expert])
                        + (layer->gates.empty() ? 0.0 : (double) trellis_bytes(layer->gates[ch.expert]));
            else if (slot == 3)
                for (const Chunk& ch : ctx.chunks)
                    jb += trellis_bytes(layer->downs[ch.expert]);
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
    if (prof && ++prof_jobs % 512 == 0)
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
int exl3_moe_cpu_swizzle_group(double) { return 0; }
int exl3_moe_cpu_planar_layout(double) { return 0; }
int64_t exl3_moe_cpu_make_layer(
    const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    int64_t, double, double, int64_t) { NO_MOE_CPU(); return 0; }
void exl3_moe_cpu_free_layer(int64_t) {}
void exl3_moe_cpu_forward_raw(int64_t, const at::Half*, const int32_t*, const at::Half*, float*, int, int, int) { NO_MOE_CPU(); }
void exl3_moe_cpu_forward(int64_t, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t) { NO_MOE_CPU(); }
#endif
