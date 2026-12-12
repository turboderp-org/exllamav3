#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86))

#include "moe_mul1.h"
#include "moe_mul1_common.h"
#include "moe_mul1_pool.h"

#include <c10/util/Exception.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#else
#include <windows.h>
#endif

namespace exl3_moe_cpu {

namespace {

// Deterministic xorshift64* PRNG for fast synthetic trellis initialization
inline uint64_t xorshift64(uint64_t& s)
{
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ull;
}

// CPU-side trellis repacker matching _copy_repacked in moe_cpu_host.py bit-for-bit:
//   group == 0:              native tile order [tk, tn, ps]
//   group > 0, !planar:      band-g tile order [tn/g, tk, g, ps]
//   group == 2, planar, !hb: band-2 + integer dword planar (dword w -> 8*(w%bits) + w/bits)
//   group == 2, planar, hb:  band-2 + fractional halfword planar (j -> 8*(j%Q) + j/Q from native[j^1])
void repack_trellis_cpu(
    uint16_t* dst,
    const uint16_t* src,
    int tk,
    int tn,
    int bits,
    bool hb,
    int group,
    bool planar
)
{
    const int ps = tile_u16(bits, hb);
    if (group == 0)
    {
        std::memcpy(dst, src, static_cast<size_t>(tk) * tn * ps * sizeof(uint16_t));
        return;
    }
    for (int kt = 0; kt < tk; ++kt)
    {
        for (int nt = 0; nt < tn; ++nt)
        {
            const uint16_t* st = src + (static_cast<size_t>(kt) * tn + nt) * ps;
            uint16_t* dt = dst + ((static_cast<size_t>(nt / group) * tk + kt) * group + (nt % group)) * ps;
            if (!planar)
            {
                std::memcpy(dt, st, static_cast<size_t>(ps) * sizeof(uint16_t));
            }
            else if (hb)
            {
                const int q = rate_k2(bits, true);
                for (int j = 0; j < ps; ++j)
                    dt[8 * (j % q) + (j / q)] = st[j ^ 1];
            }
            else
            {
                const uint32_t* sw = reinterpret_cast<const uint32_t*>(st);
                uint32_t* dw = reinterpret_cast<uint32_t*>(dt);
                const int nw = ps / 2;
                for (int w = 0; w < nw; ++w)
                    dw[8 * (w % bits) + (w / bits)] = sw[w];
            }
        }
    }
}

struct FillCtx
{
    uint64_t* dst;
    size_t n_u64;
};

void fill_trellis_worker(void* vctx, int worker, int num_workers)
{
    auto& c = *static_cast<FillCtx*>(vctx);
    const size_t a = c.n_u64 * static_cast<size_t>(worker) / static_cast<size_t>(num_workers);
    const size_t b = c.n_u64 * static_cast<size_t>(worker + 1) / static_cast<size_t>(num_workers);
    uint64_t st = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(worker + 1) * 0xbf58476d1ce4e5b9ull);
    for (size_t i = a; i < b; ++i)
        c.dst[i] = xorshift64(st);
}

struct CopyCtx
{
    uint64_t* dst;
    const uint64_t* src;
    size_t n_u64;
};

void copy_trellis_worker(void* vctx, int worker, int num_workers)
{
    auto& c = *static_cast<CopyCtx*>(vctx);
    const size_t a = c.n_u64 * static_cast<size_t>(worker) / static_cast<size_t>(num_workers);
    const size_t b = c.n_u64 * static_cast<size_t>(worker + 1) / static_cast<size_t>(num_workers);
    if (b > a)
        std::memcpy(c.dst + a, c.src + a, (b - a) * sizeof(uint64_t));
}

struct RepackJob
{
    uint16_t* dst;
    const uint16_t* src;
    int tk;
    int tn;
};

struct RepackCtx
{
    const RepackJob* jobs;
    int num_jobs;
    int bits;
    bool hb;
    int group;
    bool planar;
};

void repack_worker(void* vctx, int worker, int num_workers)
{
    auto& c = *static_cast<RepackCtx*>(vctx);
    for (int i = worker; i < c.num_jobs; i += num_workers)
        repack_trellis_cpu(c.jobs[i].dst, c.jobs[i].src, c.jobs[i].tk, c.jobs[i].tn,
                           c.bits, c.hb, c.group, c.planar);
}

struct LayoutKey
{
    int group;
    int planar;
    bool operator==(const LayoutKey& o) const { return group == o.group && planar == o.planar; }
};

struct BenchLayerHolder
{
    LayoutKey key;
    std::unique_ptr<uint16_t[]> trellis_buf;
    MoeCpuLayer layer;
};

struct IsaRestoreGuard
{
    Isa saved;
    bool active = true;
    explicit IsaRestoreGuard(Isa s) : saved(s) {}
    ~IsaRestoreGuard() { if (active) g_isa = saved; }
};

// Pool::ensure() pins its caller (worker 0) to core_order[0]. Restore the caller's thread
// affinity after benchmarking so the worker's loader thread (and any threads it spawns to
// read/repack layers) does not stay confined to a single core.
struct CallerAffinityGuard
{
#ifdef __linux__
    cpu_set_t saved{};
    bool valid = false;
    CallerAffinityGuard()
    {
        CPU_ZERO(&saved);
        valid = (pthread_getaffinity_np(pthread_self(), sizeof(saved), &saved) == 0);
    }
    ~CallerAffinityGuard()
    {
        if (valid) pthread_setaffinity_np(pthread_self(), sizeof(saved), &saved);
    }
#else
    GROUP_AFFINITY saved{};
    bool valid = false;
    CallerAffinityGuard()
    {
        valid = (GetThreadGroupAffinity(GetCurrentThread(), &saved) != 0);
    }
    ~CallerAffinityGuard()
    {
        if (valid) SetThreadGroupAffinity(GetCurrentThread(), &saved, nullptr);
    }
#endif
};

std::mutex g_bench_mutex;

} // namespace

} // namespace exl3_moe_cpu

std::pair<std::string, std::vector<std::pair<std::string, double>>> exl3_moe_cpu_benchmark_tiers(
    int64_t threads,
    int64_t k,
    int64_t n,
    double K,
    bool swizzled,
    bool select_best
)
{
    using namespace exl3_moe_cpu;

    std::lock_guard<std::mutex> bench_lock(g_bench_mutex);
    TORCH_CHECK(!has_live_layers(),
                "exl3_moe_cpu_benchmark_tiers: cannot benchmark tiers while CPU MoE layers are registered");

    // Gather all hardware-supported SIMD tiers (post EXL3_MOE_CPU_MAX_ISA cap)
    std::vector<Isa> candidates;
    for (int i = static_cast<int>(Isa::Avx2); i < NUM_ISAS; ++i)
    {
        const Isa isa = static_cast<Isa>(i);
        if (tier_is_allowed(isa)) candidates.push_back(isa);
    }

    if (candidates.empty())
    {
        if (select_best) g_isa = Isa::Scalar;
        return { "scalar", {} };
    }
    if (candidates.size() == 1)
    {
        if (select_best) g_isa = candidates[0];
        return { tier_desc(candidates[0]).name, {} };
    }

    // Sanitize benchmark shape & bitrate
    const int nt = std::max<int>(1, static_cast<int>(threads > 0 ? threads : 1));
    int H = static_cast<int>(k > 0 ? k : 2048);
    int I = static_cast<int>(n > 0 ? n : 1024);
    H = std::clamp(((H + 127) / 128) * 128, 128, 8192);
    I = std::clamp(((I + 127) / 128) * 128, 128, 8192);

    int bits = static_cast<int>(std::floor(K));
    bool hb = std::fabs(K - (bits + 0.5)) < 1e-6 && bits >= 1 && bits <= 3;
    if (bits < 1 || bits > 8 || (hb && bits > 3))
    {
        bits = 4;
        hb = false;
        K = 4.0;
    }
    else
    {
        K = bits + (hb ? 0.5 : 0.0);
    }

    const int ps = tile_u16(bits, hb);
    const size_t mat_u16 = static_cast<size_t>(H / 16) * (I / 16) * ps;
    const size_t expert_u16 = 3 * mat_u16;     // gated: gate + up + down
    const size_t expert_bytes = expert_u16 * sizeof(uint16_t);

    // Build a cold-enough working set (~48 MiB) so L2/small-L3 caching doesn't distort real
    // offloaded expert behavior while keeping setup & total runtime comfortably sub-1s.
    constexpr int TOPK = 4;
    constexpr size_t TARGET_BYTES = 48ull << 20;
    int E = static_cast<int>((TARGET_BYTES + expert_bytes - 1) / expert_bytes);
    E = std::clamp(E, TOPK, 24);
    E = ((E + TOPK - 1) / TOPK) * TOPK;
    const int num_sets = E / TOPK;

    // Shared small aux tensors (realistic EXL3 suh ~ 0.015, svh ~ 1.0, alternating signs)
    std::vector<at::Half> suh_h(H), svh_i(I), suh_i(I), svh_h(H);
    for (int i = 0; i < H; ++i)
    {
        const float s = (i & 1) ? -1.0f : 1.0f;
        suh_h[i] = static_cast<at::Half>(s * 0.015f);
        svh_h[i] = static_cast<at::Half>(s * 1.0f);
    }
    for (int i = 0; i < I; ++i)
    {
        const float s = (i & 1) ? -1.0f : 1.0f;
        suh_i[i] = static_cast<at::Half>(s * 0.015f);
        svh_i[i] = static_cast<at::Half>(s * 1.0f);
    }

    // Native trellis buffer initialized in parallel (default-initialized allocation avoids
    // single-threaded zero-fill that would let helper pool threads go idle before warmup)
    CallerAffinityGuard affinity_guard;
    const size_t total_u16 = static_cast<size_t>(E) * expert_u16;
    const size_t total_u64 = (total_u16 * sizeof(uint16_t)) / 8;
    std::unique_ptr<uint16_t[]> native_buf(new uint16_t[total_u16]);
    {
        std::lock_guard<std::mutex> pool_lock(g_pool_mutex);
        g_pool.ensure(nt);
        FillCtx fctx { reinterpret_cast<uint64_t*>(native_buf.get()), total_u64 };
        g_pool.run(&fill_trellis_worker, &fctx);
    }

    // Deduplicate packed layouts across candidate tiers (e.g. bw/vnni/vbmi share band-8)
    std::vector<LayoutKey> layouts;
    std::vector<int> cand_layout(candidates.size(), -1);
    for (size_t ci = 0; ci < candidates.size(); ++ci)
    {
        const TierDesc& td = tier_desc(candidates[ci]);
        const int grp = swizzled ? td.swizzle_group(K, g_fractional_swizzle) : 0;
        const int pln = grp ? td.planar_layout(K, g_fractional_swizzle) : 0;
        const LayoutKey lk { grp, pln };
        int idx = -1;
        for (size_t li = 0; li < layouts.size(); ++li)
            if (layouts[li] == lk) { idx = static_cast<int>(li); break; }
        if (idx < 0)
        {
            idx = static_cast<int>(layouts.size());
            layouts.push_back(lk);
        }
        cand_layout[ci] = idx;
    }

    std::vector<BenchLayerHolder> holders(layouts.size());
    for (size_t li = 0; li < layouts.size(); ++li)
    {
        BenchLayerHolder& h = holders[li];
        h.key = layouts[li];
        const uint16_t* base_ptr = nullptr;
        if (h.key.group == 0)
        {
            if (layouts.size() == 1)
            {
                // Single native layout: take ownership without copying
                h.trellis_buf = std::move(native_buf);
            }
            else
            {
                h.trellis_buf.reset(new uint16_t[total_u16]);
                std::lock_guard<std::mutex> pool_lock(g_pool_mutex);
                CopyCtx cctx {
                    reinterpret_cast<uint64_t*>(h.trellis_buf.get()),
                    reinterpret_cast<const uint64_t*>(native_buf.get()),
                    total_u64
                };
                g_pool.run(&copy_trellis_worker, &cctx);
            }
            base_ptr = h.trellis_buf.get();
        }
        else
        {
            h.trellis_buf.reset(new uint16_t[total_u16]);
            std::vector<RepackJob> jobs;
            jobs.reserve(static_cast<size_t>(E) * 3);
            for (int e = 0; e < E; ++e)
            {
                const size_t eoff = static_cast<size_t>(e) * expert_u16;
                jobs.push_back({ h.trellis_buf.get() + eoff,                 native_buf.get() + eoff,                 H / 16, I / 16 });
                jobs.push_back({ h.trellis_buf.get() + eoff + mat_u16,       native_buf.get() + eoff + mat_u16,       H / 16, I / 16 });
                jobs.push_back({ h.trellis_buf.get() + eoff + 2 * mat_u16,   native_buf.get() + eoff + 2 * mat_u16,   I / 16, H / 16 });
            }
            std::lock_guard<std::mutex> pool_lock(g_pool_mutex);
            RepackCtx rctx { jobs.data(), static_cast<int>(jobs.size()), bits, hb, h.key.group, h.key.planar != 0 };
            g_pool.run(&repack_worker, &rctx);
            base_ptr = h.trellis_buf.get();
        }

        h.layer.num_experts = E;
        h.layer.hidden_size = H;
        h.layer.interm_size = I;
        h.layer.activation = 0;   // silu
        h.layer.act_limit = 0.0f;
        h.layer.act_limit2 = 0.0f;
        h.layer.gates.resize(E);
        h.layer.ups.resize(E);
        h.layer.downs.resize(E);
        const int swz_flag = h.key.group != 0 ? 1 : 0;
        for (int e = 0; e < E; ++e)
        {
            const size_t eoff = static_cast<size_t>(e) * expert_u16;
            h.layer.gates[e] = { base_ptr + eoff,               suh_h.data(), svh_i.data(), nullptr, H, I, bits, hb ? 1 : 0, swz_flag };
            h.layer.ups[e]   = { base_ptr + eoff + mat_u16,     suh_h.data(), svh_i.data(), nullptr, H, I, bits, hb ? 1 : 0, swz_flag };
            h.layer.downs[e] = { base_ptr + eoff + 2 * mat_u16, suh_i.data(), svh_h.data(), nullptr, I, H, bits, hb ? 1 : 0, swz_flag };
        }
    }
    // Release native buffer early once all packed variants are built
    native_buf.reset();

    // Inputs: 4 rows of smooth pseudo-random activations; routing cycles disjoint groups of TOPK experts
    std::vector<at::Half> x_buf(static_cast<size_t>(MAX_M) * H);
    {
        uint64_t st = 0x123456789abcdef0ull;
        for (size_t i = 0; i < x_buf.size(); ++i)
        {
            const float u = static_cast<float>(static_cast<int32_t>(xorshift64(st) & 0xffff) - 32768) * (1.0f / 32768.0f);
            x_buf[i] = static_cast<at::Half>(u);
        }
    }
    std::vector<at::Half> wts_buf(static_cast<size_t>(MAX_M) * TOPK, static_cast<at::Half>(1.0f / TOPK));
    std::vector<std::vector<int32_t>> sel_sets(num_sets, std::vector<int32_t>(static_cast<size_t>(MAX_M) * TOPK));
    for (int s = 0; s < num_sets; ++s)
        for (int r = 0; r < MAX_M; ++r)
            for (int j = 0; j < TOPK; ++j)
                sel_sets[s][static_cast<size_t>(r) * TOPK + j] = s * TOPK + j;
    std::vector<float> out_buf(static_cast<size_t>(MAX_M) * H, 0.0f);

    // One benchmark unit: 2 x single-token decode (m=1) + 1 x batched/speculative (m=4).
    // Streaming 2:1 decode-to-batched measures real DRAM-bound single-token decode while also
    // breaking DRAM-roofline ties via multi-row compute throughput (m=4) and catching AVX-512
    // downclocking under sustained multi-core load.
    const double unit_bytes = 3.0 * static_cast<double>(TOPK) * static_cast<double>(expert_bytes);

    auto run_unit = [&](size_t ci, int& cursor)
    {
        const MoeCpuLayer* layer = &holders[cand_layout[ci]].layer;
        for (int rep = 0; rep < 2; ++rep)
        {
            const int s = cursor++ % num_sets;
            forward_layer_raw(layer, x_buf.data(), sel_sets[s].data(), wts_buf.data(), out_buf.data(), 1, TOPK, nt, false);
        }
        {
            const int s = cursor++ % num_sets;
            forward_layer_raw(layer, x_buf.data(), sel_sets[s].data(), wts_buf.data(), out_buf.data(), MAX_M, TOPK, nt, false);
        }
    };

    IsaRestoreGuard guard(g_isa);
    int cursor = 0;

    // Warmup passes: stabilizes pool threads, page faults, turbo clocks, and AVX-512 frequency
    // license. Repeat quick passes up to ~30 ms so fast CPUs finish frequency ramp-up before
    // timing, while slow CPUs only pay a single pass. Track the fastest pass so a transient
    // spike during the final warmup pass cannot deflate target_reps.
    constexpr double WARMUP_MIN_MS = 30.0;
    const auto warmup_t0 = std::chrono::steady_clock::now();
    double min_unit_ms = 1e9;
    for (int pass = 0; pass < 32; ++pass)
    {
        double pass_min_ms = 1e9;
        for (size_t ci = 0; ci < candidates.size(); ++ci)
        {
            g_isa = candidates[ci];
            const auto t0 = std::chrono::steady_clock::now();
            run_unit(ci, cursor);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            if (ms < pass_min_ms) pass_min_ms = ms;
        }
        if (pass_min_ms < min_unit_ms) min_unit_ms = pass_min_ms;
        const double warmup_elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - warmup_t0).count();
        if (warmup_elapsed_ms >= WARMUP_MIN_MS) break;
    }

    // Adaptive repetition count across 8 interleaved sweeps (alternating forward/reverse with
    // cyclic starting offsets so no tier runs back-to-back across sweep boundaries):
    //   - Budgets ~420 ms total measurement across all candidate tiers so each tier is sampled
    //     at 8 distinct time windows, preventing transient background bursts from polluting
    //     half of any tier's samples while giving enough samples for a stable Q2 mean.
    //   - Hard per-tier sweep cap keeps slow CPUs comfortably bounded.
    constexpr int NUM_SWEEPS = 8;
    const double per_tier_total_ms = std::clamp(420.0 / static_cast<double>(candidates.size()), 60.0, 120.0);
    const double per_tier_sweep_ms = per_tier_total_ms / static_cast<double>(NUM_SWEEPS);
    const int target_reps = std::clamp(
        static_cast<int>(std::ceil(per_tier_sweep_ms / std::max(min_unit_ms, 0.05))),
        3,
        64
    );
    const bool settle_unit = (min_unit_ms <= 2.5);
    constexpr double MAX_SWEEP_MS = 30.0;

    std::vector<std::vector<double>> unit_samples(candidates.size());
    for (auto& sv : unit_samples)
        sv.reserve(static_cast<size_t>(NUM_SWEEPS) * target_reps);

    const size_t n_c = candidates.size();
    size_t last_ci = n_c;
    for (int sweep = 0; sweep < NUM_SWEEPS; ++sweep)
    {
        const bool rev = (sweep & 1) != 0;
        size_t offset = (static_cast<size_t>(sweep) * (n_c / 2 + 1)) % n_c;
        const size_t first_ci = rev ? ((n_c - 1 + offset) % n_c) : offset;
        if (first_ci == last_ci)
            offset = (offset + 1) % n_c;

        for (size_t k_idx = 0; k_idx < n_c; ++k_idx)
        {
            const size_t ci = rev
                ? ((n_c - 1 - k_idx + offset) % n_c)
                : ((k_idx + offset) % n_c);
            last_ci = ci;
            g_isa = candidates[ci];
            // Untimed transition unit absorbs layout cache switch and AVX-512 <-> AVX2 clock
            // license transitions before recording samples for this tier.
            if (settle_unit)
                run_unit(ci, cursor);
            const auto sweep_t0 = std::chrono::steady_clock::now();
            int ran = 0;
            for (int r = 0; r < target_reps; ++r)
            {
                const auto u0 = std::chrono::steady_clock::now();
                run_unit(ci, cursor);
                const double u_sec =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - u0).count();
                unit_samples[ci].push_back(u_sec);
                ++ran;
                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sweep_t0).count();
                if (ran >= 2 && elapsed_ms >= MAX_SWEEP_MS) break;
            }
        }
    }

    struct Score
    {
        Isa isa;
        double gbps;
    };
    std::vector<Score> scores;
    scores.reserve(candidates.size());
    for (size_t ci = 0; ci < candidates.size(); ++ci)
    {
        auto& sv = unit_samples[ci];
        std::sort(sv.begin(), sv.end());
        const size_t n_s = sv.size();
        double rep_sec = 0.0;
        if (n_s > 0)
        {
            // Mean of the second quartile [25%, 50%) of sorted per-unit durations: discards the
            // fastest 25% (warm-cache / brief boost outliers) and the slowest 50% (OS preemption,
            // scheduler hiccups, and background process interference).
            const size_t q1 = n_s / 4;
            const size_t q2 = std::max(q1 + 1, (n_s + 1) / 2);
            double sum_sec = 0.0;
            for (size_t i = q1; i < q2; ++i)
                sum_sec += sv[i];
            rep_sec = sum_sec / static_cast<double>(q2 - q1);
        }
        const double gbps = (rep_sec > 0.0) ? (unit_bytes / rep_sec / 1e9) : 0.0;
        scores.push_back({ candidates[ci], gbps });
    }
    std::sort(scores.begin(), scores.end(), [](const Score& a, const Score& b) { return a.gbps > b.gbps; });

    const Isa best_isa = scores[0].isa;
    if (select_best)
    {
        g_isa = best_isa;
        guard.active = false;
    }

    std::vector<std::pair<std::string, double>> results;
    results.reserve(scores.size());
    for (const Score& sc : scores)
        results.emplace_back(tier_desc(sc.isa).name, sc.gbps);

    return { tier_desc(best_isa).name, results };
}

#endif
